use crate::error::GenerationError;
use crate::{isa_base::ISABase, riscv_impls::RiscVImpl, riscv_impls_vec::RiscVImplVec};
use rand::Rng as _;
use rand::seq::SliceRandom;
use riscv_instruction::separated_instructions::*;
use riscv_instruction_types::RegisterConfig;
use riscv_instruction_types::{InstructionSequence, RandomConfig, RandomGenerationError};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

use log::warn;
use std::fmt::Debug;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum GenerationOrder {
    Sequential,
    RandomShuffle,
}

fn generate_sequences_for_extensions<E, R, F>(
    counts: &HashMap<E, usize>,
    order: GenerationOrder,
    rng: &mut R,
    config: &RandomConfig,
    mut gen_fn: F,
) -> Result<Vec<InstructionSequence<RiscvInstruction>>, RandomGenerationError>
where
    E: Copy + Eq + std::hash::Hash + Debug,
    R: rand::Rng,
    F: FnMut(
        E,
        &mut R,
        &RandomConfig,
    ) -> Result<InstructionSequence<RiscvInstruction>, RandomGenerationError>,
{
    let mut instructions = Vec::new();

    for (&ext, &count) in counts {
        let mut generated_for_ext = 0usize;

        for attempt in 0..count {
            match gen_fn(ext, rng, config) {
                Ok(instr) => {
                    instructions.push(instr);
                    generated_for_ext += 1;
                }
                Err(err) => {
                    warn!(
                        "Random instruction generation failed for extension {:?} on attempt {} of {}: {:?}. Skipping remaining instructions for this extension.",
                        ext,
                        attempt + 1,
                        count,
                        err
                    );
                    break;
                }
            }
        }

        if generated_for_ext < count {
            warn!(
                "Generated {} out of {} instructions for extension {:?} due to generation errors.",
                generated_for_ext, count, ext
            );
        }
    }

    if order == GenerationOrder::RandomShuffle {
        instructions.shuffle(rng);
    }

    Ok(instructions)
}

pub fn generate_sequences_rv64<R: rand::Rng>(
    counts: &HashMap<RV64Extensions, usize>,
    order: GenerationOrder,
    rng: &mut R,
    config: &RandomConfig,
) -> Result<Vec<InstructionSequence<RiscvInstruction>>, RandomGenerationError> {
    generate_sequences_for_extensions(counts, order, rng, config, |ext, rng, config| {
        ext.random_sequence_with_rng(rng, config)
    })
}

pub fn generate_sequences_rv32<R: rand::Rng>(
    counts: &HashMap<RV32Extensions, usize>,
    order: GenerationOrder,
    rng: &mut R,
    config: &RandomConfig,
) -> Result<Vec<InstructionSequence<RiscvInstruction>>, RandomGenerationError> {
    generate_sequences_for_extensions(counts, order, rng, config, |ext, rng, config| {
        ext.random_sequence_with_rng(rng, config)
    })
}

/// 生成随机初始化指令
///
/// 为测试提供初始化指令，包括：
/// 1. 整数寄存器初始化
/// 2. 浮点寄存器初始化（如果支持）
/// 3. 内存初始化
pub fn generate_initialization_instructions_for_vec(
    riscv_impl_vec: &RiscVImplVec,
    isa_base: ISABase,
    mem_range: &HashMap<RiscVImpl, (u64, u64)>,
    register_config: &RegisterConfig,
    temp_register_num_range: (u8, u8),
) -> Result<HashMap<RiscVImpl, Vec<String>>, GenerationError> {
    let mut rng = rand::rng();
    let extension_map = riscv_impl_vec.extension_map();

    // 生成共享的随机寄存器值
    let int_values: Vec<u64> = {
        let (int_start, int_end) = register_config.integer_register_range;
        (int_start..=int_end)
            .map(|_| match isa_base {
                ISABase::Rv32 => rng.random::<u32>() as u64,
                ISABase::Rv64 => rng.random::<u64>(),
            })
            .collect()
    };

    let fp_values: Vec<u64> = if extension_map.support_float(&isa_base) {
        let (fp_start, fp_end) = register_config.floating_point_register_range;
        (fp_start..=fp_end)
            .map(|_| match isa_base {
                ISABase::Rv32 => rng.random::<u32>() as u64,
                ISABase::Rv64 => rng.random::<u64>(),
            })
            .collect()
    } else {
        Vec::new()
    };

    // 从 mem_range 中获取一个实现的范围来确定初始化数据量
    // 所有实现的内存大小相同（闭区间），只是基地址不同
    let word_size = isa_base.word_size() as u64;
    let word_count = mem_range
        .values()
        .next()
        .map(|(start, end)| (end - start + 1) / word_size)
        .ok_or(GenerationError::EmptyMemRange)?;

    // 生成共享的内存初始化数据（所有实现使用相同的数据值序列）
    let mem_data: Vec<u64> = (0..word_count)
        .map(|_| match isa_base {
            ISABase::Rv32 => rng.random::<u32>() as u64,
            ISABase::Rv64 => rng.random::<u64>(),
        })
        .collect();

    // 为每个实现生成对应的初始化指令
    let mut result = HashMap::new();

    // 获取临时寄存器编号
    let (temp_reg_start, temp_reg_end) = temp_register_num_range;
    let temp_regs: Vec<u8> = (temp_reg_start..=temp_reg_end).collect();

    // 确保至少有3个临时寄存器可用
    if temp_regs.len() < 3 {
        return Err(GenerationError::InsufficientTempRegisters {
            required: 3,
            available: temp_regs.len(),
        });
    }

    let temp_reg0 = temp_regs[0]; // 用于浮点初始化
    let temp_reg1 = temp_regs[1]; // 用于内存基地址
    let temp_reg2 = temp_regs[2]; // 用于内存数据

    for impl_ref in riscv_impl_vec.iter() {
        let mut insts = Vec::new();

        // 1. 初始化整数寄存器
        let (int_start, _) = register_config.integer_register_range;
        for (i, &value) in int_values.iter().enumerate() {
            let reg_num = int_start + i as u8;
            insts.push(format!("li x{}, {:#x}", reg_num, value as i64));
        }

        // 2. 初始化浮点寄存器
        let (fp_start, _) = register_config.floating_point_register_range;
        for (i, &value) in fp_values.iter().enumerate() {
            let reg_num = fp_start + i as u8;
            insts.push(format!("li x{}, {:#x}", temp_reg0, value as i64));

            match isa_base {
                ISABase::Rv32 => {
                    insts.push(format!("fmv.w.x f{}, x{}", reg_num, temp_reg0));
                }
                ISABase::Rv64 => {
                    insts.push(format!("fmv.d.x f{}, x{}", reg_num, temp_reg0));
                }
            }
        }

        // 3. 初始化内存（闭区间 [start, end]）
        if !mem_data.is_empty() {
            let (start, _end) =
                mem_range
                    .get(impl_ref)
                    .ok_or_else(|| GenerationError::MemRangeNotFound {
                        impl_name: format!("{:?}", impl_ref),
                    })?;

            // 优化：加载基地址一次，然后使用偏移存储，减少指令数
            insts.push(format!("li x{}, {:#x}", temp_reg1, *start as i64));

            // 遍历每个要初始化的字
            for (i, &data) in mem_data.iter().enumerate() {
                let offset = (i as u64) * word_size;
                insts.push(format!("li x{}, {:#x}", temp_reg2, data as i64));

                match isa_base {
                    ISABase::Rv32 => {
                        insts.push(format!("sw x{}, {}(x{})", temp_reg2, offset, temp_reg1));
                    }
                    ISABase::Rv64 => {
                        insts.push(format!("sd x{}, {}(x{})", temp_reg2, offset, temp_reg1));
                    }
                }
            }
        }

        for &temp_reg in &temp_regs {
            insts.push(format!("li x{}, 0", temp_reg));
        }

        result.insert(*impl_ref, insts);
    }

    Ok(result)
}

/// 根据寄存器上文生成恢复指令，方便在重现场景时还原寄存器状态
pub fn generate_register_context_restore_instructions(
    register_context: &HashMap<String, u64>,
    isa_base: ISABase,
    temp_register_num_range: (u8, u8),
) -> Result<Vec<String>, GenerationError> {
    if register_context.is_empty() {
        return Ok(Vec::new());
    }

    let (temp_start, temp_end) = temp_register_num_range;
    let temp_registers: Vec<u8> = (temp_start..=temp_end).collect();

    let needs_float_helper = register_context.keys().any(|name| name.starts_with('f'));
    if needs_float_helper && temp_registers.is_empty() {
        return Err(GenerationError::InsufficientTempRegisters {
            required: 1,
            available: 0,
        });
    }

    let float_helper = temp_registers.get(0).copied();

    let mut entries: Vec<(&String, &u64)> = register_context.iter().collect();
    entries.sort_by(|(left, _), (right, _)| {
        fn reg_key(name: &str) -> (char, u8) {
            let mut chars = name.chars();
            if let Some(prefix) = chars.next() {
                if let Ok(index) = chars.as_str().parse::<u8>() {
                    return (prefix, index);
                }
                return (prefix, 0);
            }
            ('~', 0)
        }

        reg_key(left).cmp(&reg_key(right))
    });

    let mut instructions = Vec::new();

    for (name, &value) in entries {
        let mut chars = name.chars();
        let prefix = match chars.next() {
            Some(p) => p,
            None => continue,
        };

        let digits = chars.as_str();
        let parsed_index = digits.parse::<u8>();

        match prefix {
            'x' => {
                let reg_index = match parsed_index {
                    Ok(idx) => idx,
                    Err(err) => {
                        warn!(
                            "skip register context '{}' due to parse error: {}",
                            name, err
                        );
                        continue;
                    }
                };

                if reg_index == 0 {
                    // x0 恒为 0，无需恢复
                    continue;
                }

                let signed_value = if matches!(isa_base, ISABase::Rv32) {
                    (value as u32) as i64
                } else {
                    value as i64
                };

                instructions.push(format!("li x{}, {:#x}", reg_index, signed_value));
            }
            'f' => {
                let helper = match float_helper {
                    Some(reg) => reg,
                    None => {
                        return Err(GenerationError::InsufficientTempRegisters {
                            required: 1,
                            available: 0,
                        });
                    }
                };

                let reg_index = match parsed_index {
                    Ok(idx) => idx,
                    Err(err) => {
                        warn!("skip float context '{}' due to parse error: {}", name, err);
                        continue;
                    }
                };

                let signed_value = if matches!(isa_base, ISABase::Rv32) {
                    (value as u32) as i64
                } else {
                    value as i64
                };

                instructions.push(format!("li x{}, {:#x}", helper, signed_value));
                match isa_base {
                    ISABase::Rv32 => {
                        instructions.push(format!("fmv.w.x f{}, x{}", reg_index, helper));
                    }
                    ISABase::Rv64 => {
                        instructions.push(format!("fmv.d.x f{}, x{}", reg_index, helper));
                    }
                }
            }
            'v' => {
                // 目前还没有简洁的方法来恢复向量寄存器，先跳过并记录日志
                warn!(
                    "skip vector register '{}' while generating context recovery instructions",
                    name
                );
            }
            _ => {
                warn!(
                    "skip unsupported register '{}' while generating context recovery instructions",
                    name
                );
            }
        }
    }

    Ok(instructions)
}

/// 根据内存上文生成恢复指令，使用临时寄存器将字节写回目标内存
pub fn generate_memory_context_restore_instructions(
    memory_context: &BTreeMap<u64, u8>,
    mem_start: u64,
    temp_register_num_range: (u8, u8),
) -> Result<Vec<String>, GenerationError> {
    if memory_context.is_empty() {
        return Ok(Vec::new());
    }

    let (temp_start, temp_end) = temp_register_num_range;
    let temp_registers: Vec<u8> = (temp_start..=temp_end).collect();

    if temp_registers.len() < 2 {
        return Err(GenerationError::InsufficientTempRegisters {
            required: 2,
            available: temp_registers.len(),
        });
    }

    let addr_reg = temp_registers[0];
    let value_reg = temp_registers[1];
    let mut instructions = Vec::new();

    for (&offset, &byte_value) in memory_context {
        let absolute_addr =
            mem_start
                .checked_add(offset)
                .ok_or(GenerationError::MemoryAddressOutOfRange {
                    addr: mem_start.saturating_add(offset),
                })?;

        instructions.push(format!("li x{}, {:#x}", addr_reg, absolute_addr as i64));
        instructions.push(format!(
            "li x{}, {:#x}",
            value_reg,
            i64::from(byte_value as i8)
        ));
        instructions.push(format!("sb x{}, 0(x{})", value_reg, addr_reg));
    }

    Ok(instructions)
}

pub fn remove_special_instructions(
    instructions: Vec<InstructionSequence<RiscvInstruction>>,
) -> Vec<InstructionSequence<RiscvInstruction>> {
    instructions
        .into_iter()
        .filter(|instruction| {
            match &instruction.instruction {
                RiscvInstruction::RV32(rv32_instr) => {
                    match rv32_instr {
                        // RV32指令集按扩展分组，然后匹配特定指令
                        RV32Instruction::I(instr) => {
                            match instr {
                                RV32IInstructions::JAL(_)
                                | RV32IInstructions::JALR(_)
                                | RV32IInstructions::BEQ(_)
                                | RV32IInstructions::BNE(_)
                                | RV32IInstructions::BLT(_)
                                | RV32IInstructions::BGE(_)
                                | RV32IInstructions::BLTU(_)
                                | RV32IInstructions::BGEU(_)
                                | RV32IInstructions::ECALL(_)
                                | RV32IInstructions::EBREAK(_)
                                | RV32IInstructions::MRET(_)
                                // 加一个 WFI 指令，虽然它不直接跳转，但通常用于等待事件或中断
                                | RV32IInstructions::WFI(_)
                                |RV32IInstructions::AUIPC(_)
                                 => false,
                                _ => true, // 保留 RV32I 中其他非跳转指令
                            }
                        }
                        RV32Instruction::C(instr) => {
                            match instr {
                                RV32CInstructions::C_J(_)
                                | RV32CInstructions::C_JAL(_)
                                | RV32CInstructions::C_JR(_)
                                | RV32CInstructions::C_JALR(_)
                                | RV32CInstructions::C_BEQZ(_)
                                | RV32CInstructions::C_BNEZ(_) => false,
                                _ => true, // 保留 RV32C 中其他非跳转指令
                            }
                        }
                        RV32Instruction::S(instr) => {
                            match instr {
                                RV32SInstructions::SRET(_) => false,
                                RV32SInstructions::SFENCE_VMA(_) => false, // 间接影响控制流
                            }
                        }
                        RV32Instruction::Sdext(instr) => match instr {
                            RV32SdextInstructions::DRET(_) => false,
                        },
                        RV32Instruction::Smrnmi(instr) => match instr {
                            RV32SmrnmiInstructions::MNRET(_) => false,
                        },
                        RV32Instruction::Zalrsc(instr) => {
                            // LR/SC 虽然不直接跳转，但通常与分支结合实现原子操作的重试
                            match instr {
                                RV32ZalrscInstructions::LR_W(_)
                                | RV32ZalrscInstructions::SC_W(_) => false,
                            }
                        }
                        RV32Instruction::V(instr) => {
                            // VSETVLI, VSETVL, VSETIVLI 改变向量配置，影响指令流
                            match instr {
                                RV32VInstructions::VSETVLI(_)
                                | RV32VInstructions::VSETVL(_)
                                | RV32VInstructions::VSETIVLI(_) => false,
                                _ => true, // 保留 RV32V 中其他指令
                            }
                        }
                        // 处理其他可能间接影响控制流的指令
                        RV32Instruction::Svinval(instr) => {
                            // Svinval 指令，用于TLB/缓存失效，间接影响指令获取
                            match instr {
                                RV32SvinvalInstructions::SFENCE_W_INVAL(_)
                                | RV32SvinvalInstructions::HINVAL_VVMA(_)
                                | RV32SvinvalInstructions::SFENCE_INVAL_IR(_)
                                | RV32SvinvalInstructions::HINVAL_GVMA(_)
                                | RV32SvinvalInstructions::SINVAL_VMA(_) => false,
                            }
                        }
                        RV32Instruction::H(instr) => {
                            // H 指令，用于管理虚拟内存，间接影响指令获取
                            match instr {
                                RV32HInstructions::HFENCE_GVMA(_)
                                | RV32HInstructions::HFENCE_VVMA(_) => false,
                                _ => true,
                            }
                        }
                        RV32Instruction::Zawrs(instr) => {
                            // Zawrs 指令，用于等待保留集，可能暂停执行
                            match instr {
                                RV32ZawrsInstructions::WRS_STO(_)
                                | RV32ZawrsInstructions::WRS_NTO(_) => false,
                            }
                        }
                        // 其他扩展（Zicond, Zicfilp, Zicbom, Zicboz, Zcmop, Zimop, Zcmp, Zvbb, Zvks, Zvkned, Zvknha, Zbkx, Zbb, Zbc, Zabha, Zacas, Zknh, Zks, Zkne, Zfbfmin, Zvfbfwma, Zcd, F, D, Q, B）
                        // 包含的指令通常不直接导致程序计数器跳转，因此默认保留。
                        // 如果需要更细致的过滤，可以为每个扩展添加匹配逻辑。
                        _ => true, // 默认保留其他所有 RV32 扩展的指令
                    }
                }
                RiscvInstruction::RV64(rv64_instr) => {
                    match rv64_instr {
                        // RV64指令集按扩展分组，然后匹配特定指令
                        RV64Instruction::I(instr) => {
                            match instr {
                                RV64IInstructions::JAL(_)
                                | RV64IInstructions::JALR(_)
                                | RV64IInstructions::BEQ(_)
                                | RV64IInstructions::BNE(_)
                                | RV64IInstructions::BLT(_)
                                | RV64IInstructions::BGE(_)
                                | RV64IInstructions::BLTU(_)
                                | RV64IInstructions::BGEU(_)
                                | RV64IInstructions::ECALL(_)
                                | RV64IInstructions::EBREAK(_)
                                | RV64IInstructions::MRET(_)
                                | RV64IInstructions::WFI(_)
                                | RV64IInstructions::AUIPC(_) => false,
                                _ => true, // 保留 RV64I 中其他非跳转指令
                            }
                        }
                        RV64Instruction::C(instr) => {
                            match instr {
                                RV64CInstructions::C_J(_)
                                | RV64CInstructions::C_JALR(_)
                                | RV64CInstructions::C_JR(_)
                                | RV64CInstructions::C_BEQZ(_)
                                | RV64CInstructions::C_BNEZ(_) => false,
                                // RV64CInstructions 中的 C_LDSP, C_LD, C_SDSP, C_SD 虽是加载/存储，但间接影响堆栈，这里不作为跳转过滤
                                _ => true, // 保留 RV64C 中其他非跳转指令
                            }
                        }
                        RV64Instruction::S(instr) => {
                            match instr {
                                RV64SInstructions::SRET(_) => false,
                                RV64SInstructions::SFENCE_VMA(_) => false, // 间接影响控制流
                            }
                        }
                        RV64Instruction::Sdext(instr) => match instr {
                            RV64SdextInstructions::DRET(_) => false,
                        },
                        RV64Instruction::Smrnmi(instr) => match instr {
                            RV64SmrnmiInstructions::MNRET(_) => false,
                        },
                        RV64Instruction::Zalrsc(instr) => {
                            // LR/SC 同样处理
                            match instr {
                                RV64ZalrscInstructions::LR_W(_)
                                | RV64ZalrscInstructions::SC_W(_)
                                | RV64ZalrscInstructions::LR_D(_)
                                | RV64ZalrscInstructions::SC_D(_) => false,
                            }
                        }
                        RV64Instruction::V(instr) => {
                            // VSETVLI, VSETVL, VSETIVLI 改变向量配置，影响指令流
                            match instr {
                                RV64VInstructions::VSETVLI(_)
                                | RV64VInstructions::VSETVL(_)
                                | RV64VInstructions::VSETIVLI(_) => false,
                                _ => true, // 保留 RV64V 中其他指令
                            }
                        }
                        // 处理其他可能间接影响控制流的指令
                        RV64Instruction::Svinval(instr) => {
                            // Svinval 指令
                            match instr {
                                RV64SvinvalInstructions::SFENCE_W_INVAL(_)
                                | RV64SvinvalInstructions::HINVAL_VVMA(_)
                                | RV64SvinvalInstructions::SFENCE_INVAL_IR(_)
                                | RV64SvinvalInstructions::HINVAL_GVMA(_)
                                | RV64SvinvalInstructions::SINVAL_VMA(_) => false,
                            }
                        }
                        RV64Instruction::H(instr) => {
                            // H 指令
                            match instr {
                                RV64HInstructions::HFENCE_GVMA(_)
                                | RV64HInstructions::HFENCE_VVMA(_) => false,
                                _ => true,
                            }
                        }
                        RV64Instruction::Zawrs(instr) => {
                            // Zawrs 指令
                            match instr {
                                RV64ZawrsInstructions::WRS_STO(_)
                                | RV64ZawrsInstructions::WRS_NTO(_) => false,
                            }
                        }
                        // 其他扩展默认保留
                        _ => true, // 默认保留其他所有 RV64 扩展的指令
                    }
                }
            }
        })
        .collect()
}
