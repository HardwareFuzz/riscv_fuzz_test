//! 初始化阶段的校验逻辑。
//! Initialization-stage verification.
//!
//! 在分析 testcase 指令之前，归约器要求所有核心先对初始化前缀的效果达成一致。
//! Before reasoning about testcase instructions, the reducer requires every core to
//! agree on the effects of the initialization prefix.
//! 如果初始化阶段已经分叉，后续写差异/异常差异分析就不再可信，因此必须立即失败。
//! If init diverges, later write/exception analysis is not trustworthy and the run fails
//! immediately.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use riscv_fuzz_plugin_api::canonicalize_register_name;
use riscv_fuzz_testcase_engine::testcase::GeneratedTestCase;
use riscv_instruction::{RegisterBank, RiscvInstruction, RuntimeOperandAccess};
use riscv_instruction_types::PseudoInstruction;

use super::normalize::{
    MemoryWriteSet, PhaseInstructionLocation, RegisterWriteSet, init_instruction_locations,
    logical_instruction_at_location, logical_instruction_effects_for_diff_with_view,
    logical_instruction_effects_unfiltered,
};
use super::types::DiffAnalysisError;
use super::view::DiffExecutionView;

#[derive(Debug, Clone)]
pub(crate) struct InitializationSummary {
    pub(crate) init_instruction_count: usize,
}

#[derive(Debug)]
pub(crate) struct InitializationMismatchData {
    pub(crate) instruction_index: usize,
    pub(crate) reason: String,
    pub(crate) per_impl_registers: BTreeMap<String, RegisterWriteSet>,
    pub(crate) per_impl_memory: BTreeMap<String, MemoryWriteSet>,
}

#[derive(Clone)]
struct InitEffect {
    registers: RegisterWriteSet,
    memory: MemoryWriteSet,
}

type InitEffectMaps = (
    BTreeMap<String, RegisterWriteSet>,
    BTreeMap<String, MemoryWriteSet>,
);

fn initialization_instruction_effects_for_diff(
    instruction: &riscv_fuzz_plugin_api::context::LogicalInstructionContextOutput,
    testcase: &GeneratedTestCase,
    output: &DiffExecutionView,
) -> Result<InitEffect, DiffAnalysisError> {
    let (mut registers, mut memory) =
        logical_instruction_effects_for_diff_with_view(testcase, output, instruction)?;

    // Initialization can contain provider-local bootstrap code that loads a
    // generated linker symbol (for example the shared-hart ready flag) with
    // `lla`. Its numeric address moves with the provider's program layout, so
    // compare the symbolic target identity here instead of rejecting a run
    // before the test stream starts. This is address/layout normalization;
    // it does not predict or validate an instruction result.
    if let RiscvInstruction::Pseudo(PseudoInstruction::LoadLabelAddress { rd, label }) =
        &instruction.instruction
    {
        let destination = format!("x{}", rd.physical_index());
        let normalized_symbol = (1_u128 << 127) | u128::from(stable_fnv1a_64(label));
        for (name, value) in &mut registers {
            if canonicalize_register_name(name).as_deref() == Some(destination.as_str()) {
                *value = normalized_symbol;
            }
        }
    }

    // A following initialization load/store may use that provider-local
    // symbol address as its base register. Compare the observed byte writes
    // relative to the loaded symbol so different ELF layouts do not become
    // false initialization failures. The byte offset comes from the observed
    // address and raw LLA result; a differing offset or byte value stays
    // visible to the normal cross-provider comparison.
    if let Some((symbol, raw_base)) = preceding_symbolic_address_base(instruction, output) {
        let memory_operands = instruction.instruction.memory_operands();
        let single_integer_base = (memory_operands.len() == 1)
            .then(|| memory_operands[0].base_register.as_ref())
            .flatten()
            .filter(|base| base.register.bank == RegisterBank::Integer);
        if single_integer_base.is_some() {
            let label_base = canonical_symbol_address(&symbol, output.isa_base);
            let (_, raw_memory) = logical_instruction_effects_unfiltered(instruction);
            memory = raw_memory
                .into_iter()
                .map(|(address, value)| {
                    let displacement = match output.isa_base {
                        riscv_fuzz_plugin_api::ISABase::Rv32 => {
                            (address as u32).wrapping_sub(raw_base as u32) as i32 as i64
                        }
                        riscv_fuzz_plugin_api::ISABase::Rv64 => {
                            address.wrapping_sub(raw_base) as i64
                        }
                    };
                    let address = add_signed_address(label_base, displacement).unwrap_or(address);
                    (address, value)
                })
                .collect();
        }
    }
    Ok(InitEffect { registers, memory })
}

fn preceding_symbolic_address_base(
    instruction: &riscv_fuzz_plugin_api::context::LogicalInstructionContextOutput,
    output: &DiffExecutionView,
) -> Option<(String, u64)> {
    let memory_operand = instruction.instruction.memory_operands();
    if memory_operand.len() != 1 {
        return None;
    }
    let base = memory_operand[0].base_register.as_ref()?;
    if base.register.bank != RegisterBank::Integer {
        return None;
    }
    let base_number = base.register.physical_number;
    let mut bases = BTreeMap::<u8, (String, u64)>::new();
    let mut preceding = output
        .logical_view
        .iter()
        .filter(|candidate| {
            candidate.hart_id == instruction.hart_id
                && candidate.local_instruction_index < instruction.local_instruction_index
        })
        .collect::<Vec<_>>();
    preceding.sort_by_key(|candidate| candidate.local_instruction_index);
    for candidate in preceding {
        for write in &candidate.register_writes {
            if let Some(number) = integer_register_index(&write.name) {
                bases.remove(&number);
            }
        }
        if let RiscvInstruction::Pseudo(PseudoInstruction::LoadLabelAddress { rd, label }) =
            &candidate.instruction
        {
            let destination = rd.physical_index();
            if let Some(value) = candidate.register_writes.iter().find_map(|write| {
                (integer_register_index(&write.name) == Some(destination)).then_some(write.value)
            }) {
                let value = match output.isa_base {
                    riscv_fuzz_plugin_api::ISABase::Rv32 => u64::from(value as u32),
                    riscv_fuzz_plugin_api::ISABase::Rv64 => value as u64,
                };
                bases.insert(destination, (label.clone(), value));
            }
        }
    }
    bases.get(&base_number).cloned()
}

fn integer_register_index(name: &str) -> Option<u8> {
    canonicalize_register_name(name)?
        .strip_prefix('x')?
        .parse::<u8>()
        .ok()
}

fn canonical_symbol_address(symbol: &str, isa_base: riscv_fuzz_plugin_api::ISABase) -> u64 {
    let hash = stable_fnv1a_64(symbol);
    match isa_base {
        riscv_fuzz_plugin_api::ISABase::Rv32 => {
            u64::from(0xf000_0000_u32 | ((hash as u32) & 0x0fff_fff0))
        }
        riscv_fuzz_plugin_api::ISABase::Rv64 => {
            0xffff_0000_0000_0000 | (hash & 0x0000_ffff_ffff_fff0)
        }
    }
}

fn add_signed_address(address: u64, displacement: i64) -> Option<u64> {
    if displacement >= 0 {
        address.checked_add(displacement as u64)
    } else {
        address.checked_sub(displacement.unsigned_abs())
    }
}

fn collect_init_effect_maps_at(
    impl_order: &[String],
    testcase: &GeneratedTestCase,
    outputs: &HashMap<String, DiffExecutionView>,
    location: PhaseInstructionLocation,
) -> InitEffectMaps {
    let mut per_impl_registers = BTreeMap::new();
    let mut per_impl_memory = BTreeMap::new();

    for impl_ref in impl_order {
        if let Some((output, instruction)) = outputs.get(impl_ref).and_then(|output| {
            logical_instruction_at_location(output, location)
                .map(|instruction| (output, instruction))
        }) {
            let effect = initialization_instruction_effects_for_diff(instruction, testcase, output)
                .unwrap_or_else(|_| {
                    let (registers, memory) = logical_instruction_effects_unfiltered(instruction);
                    InitEffect { registers, memory }
                });
            per_impl_registers.insert(impl_ref.clone(), effect.registers);
            per_impl_memory.insert(impl_ref.clone(), effect.memory);
        }
    }

    (per_impl_registers, per_impl_memory)
}

pub(crate) fn initialization_effect_at_location(
    testcase: &GeneratedTestCase,
    output: &DiffExecutionView,
    location: PhaseInstructionLocation,
) -> Result<Option<(RegisterWriteSet, MemoryWriteSet)>, DiffAnalysisError> {
    let effect = match logical_instruction_at_location(output, location) {
        Some(instruction) if !instruction.asm_instruction_indices.is_empty() => {
            initialization_instruction_effects_for_diff(instruction, testcase, output)?
        }
        // The logical view contains the static instruction identity but no
        // retired provider row. Treat that as an absent architectural effect;
        // comparing it with another provider's observed write exposes the
        // execution difference without reconstructing protocol outcomes.
        Some(_) => InitEffect {
            registers: Vec::new(),
            memory: Vec::new(),
        },
        None => return Ok(None),
    };
    Ok(Some((effect.registers, effect.memory)))
}

#[derive(Clone)]
pub(crate) struct InitializationBugMarker {
    pub(crate) tag: &'static str,
    pub(crate) fingerprint: String,
}

pub(crate) fn classify_initialization_mismatch(
    mismatch: &InitializationMismatchData,
) -> InitializationBugMarker {
    // 指纹需要跨运行保持稳定，即便消息里带有具体寄存器编号之类的数值噪声。
    // Fingerprints should stay stable across run-to-run numeric noise such as concrete register
    // indices in messages.
    // 同时它又要能够区分实质上不同的 mismatch 形态。
    // At the same time, they still need to distinguish materially different mismatch shapes.
    let tag = classify_initialization_reason_tag(&mismatch.reason);
    let mut signature = String::new();
    signature.push_str("tag=");
    signature.push_str(tag);
    signature.push('|');
    signature.push_str("reason=");
    signature.push_str(&normalize_text_for_fingerprint(&mismatch.reason));
    signature.push('|');

    let mut impls = BTreeSet::new();
    impls.extend(mismatch.per_impl_registers.keys().cloned());
    impls.extend(mismatch.per_impl_memory.keys().cloned());

    for impl_ref in impls {
        signature.push_str("impl=");
        signature.push_str(&impl_ref.to_string());
        signature.push(';');

        let regs = mismatch
            .per_impl_registers
            .get(&impl_ref)
            .expect("initialization mismatch fingerprint missing register entry for core");
        let mut reg_names = regs
            .iter()
            .map(|(name, _)| normalize_text_for_fingerprint(name))
            .collect::<Vec<_>>();
        reg_names.sort();
        reg_names.dedup();
        signature.push_str("reg_names=");
        signature.push_str(&reg_names.join(","));
        signature.push(';');
        signature.push_str("reg_count=");
        signature.push_str(&regs.len().to_string());
        signature.push(';');

        let mem_count = mismatch
            .per_impl_memory
            .get(&impl_ref)
            .expect("initialization mismatch fingerprint missing memory entry for core")
            .len();
        signature.push_str("mem_count=");
        signature.push_str(&mem_count.to_string());
        signature.push('|');
    }

    let hash = stable_fnv1a_64(&signature);
    InitializationBugMarker {
        tag,
        fingerprint: format!("{tag}-{hash:016x}"),
    }
}

fn classify_initialization_reason_tag(reason: &str) -> &'static str {
    if reason.contains("多个 hart 最终 GPR 初态不一致") {
        "INIT_CROSS_HART_GPR_MISMATCH"
    } else if reason.contains("多个 hart CSR 初始化读回不一致") {
        "INIT_CROSS_HART_CSR_MISMATCH"
    } else if reason.contains("多个实现的 CSR 初始化读回不一致") {
        "INIT_CSR_READBACK_MISMATCH"
    } else if reason.contains("缺少 CSR") && reason.contains("初始化读回") {
        "INIT_CSR_READBACK_MISSING"
    } else if reason.contains("多个实现的最终 GPR 初态不一致") {
        "INIT_FINAL_GPR_MISMATCH"
    } else if reason.contains("缺少完整的 x1..x31 最终初始化状态") {
        "INIT_FINAL_GPR_STATE_MISSING"
    } else if reason.contains("寄存器与内存写入不一致") {
        "INIT_REG_MEM_OVERLAP_MISMATCH"
    } else if reason.contains("寄存器写入不一致") {
        "INIT_REG_OVERLAP_MISMATCH"
    } else if reason.contains("内存写入不一致") {
        "INIT_MEM_OVERLAP_MISMATCH"
    } else if reason.contains("初始化执行数据长度不足") {
        "INIT_TRACE_LENGTH_SHORT"
    } else if reason.contains("缺少") && reason.contains("执行输出") {
        "INIT_MISSING_EXECUTION_OUTPUT"
    } else if reason.contains("缺少") && reason.contains("初始化指令") {
        "INIT_MISSING_INIT_INSTRUCTIONS"
    } else {
        "INIT_OTHER_MISMATCH"
    }
}

fn normalize_text_for_fingerprint(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_digit = false;
    for ch in input.chars() {
        if ch.is_ascii_digit() {
            if !in_digit {
                out.push('#');
                in_digit = true;
            }
        } else {
            in_digit = false;
            out.push(ch.to_ascii_lowercase());
        }
    }
    out
}

fn stable_fnv1a_64(input: &str) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x100000001b3;
    let mut hash = OFFSET_BASIS;
    for byte in input.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

pub(crate) fn verify_initialization(
    impl_order: &[String],
    testcase: &GeneratedTestCase,
    outputs: &HashMap<String, DiffExecutionView>,
) -> Result<InitializationSummary, InitializationMismatchData> {
    verify_initialization_impl(impl_order, testcase, outputs)
}

/// Verify initialization effects for a streaming snapshot that was trimmed at
/// the first reportable divergence.
///
/// The streaming executor deliberately discards every trace row after its
/// first frontier (apart from narrowly retained peer-memory evidence needed
/// to prove an already accepted race).  Running the *whole-testcase* protocol
/// validator on that intentionally partial view is unsound: a retained
/// memory-write row can belong to a later LR/SC retry while its earlier
/// attempts and address setup rows were correctly trimmed.  Treating that
/// partial sequence as a complete execution manufactures an initialization
/// failure and masks the actual first divergence.
///
/// Initialization itself is still compared instruction-by-instruction below;
/// this helper uses the same mechanical projection as a completed snapshot.
pub(crate) fn verify_initialization_at_streaming_frontier(
    impl_order: &[String],
    testcase: &GeneratedTestCase,
    outputs: &HashMap<String, DiffExecutionView>,
) -> Result<InitializationSummary, InitializationMismatchData> {
    verify_initialization_impl(impl_order, testcase, outputs)
}

fn verify_initialization_impl(
    impl_order: &[String],
    testcase: &GeneratedTestCase,
    outputs: &HashMap<String, DiffExecutionView>,
) -> Result<InitializationSummary, InitializationMismatchData> {
    if impl_order.is_empty() {
        return Err(InitializationMismatchData {
            instruction_index: 0,
            reason: "没有可用于初始化验证的 RISC-V 核心".to_string(),
            per_impl_registers: BTreeMap::new(),
            per_impl_memory: BTreeMap::new(),
        });
    }

    let init_locations = init_instruction_locations(impl_order, testcase).map_err(|err| {
        InitializationMismatchData {
            instruction_index: 0,
            reason: err.to_string(),
            per_impl_registers: BTreeMap::new(),
            per_impl_memory: BTreeMap::new(),
        }
    })?;
    let init_len = init_locations.len();
    let mut effects_per_impl: Vec<(String, Vec<InitEffect>)> = Vec::new();

    for impl_ref in impl_order {
        let rendered_len = testcase
            .init_rendered_line_count_of(impl_ref)
            .ok_or_else(|| InitializationMismatchData {
                instruction_index: 0,
                reason: format!("缺少 {} 的初始化指令", impl_ref),
                per_impl_registers: BTreeMap::new(),
                per_impl_memory: BTreeMap::new(),
            })?;
        if rendered_len != init_len {
            return Err(InitializationMismatchData {
                instruction_index: 0,
                reason: format!(
                    "{} 的初始化指令数量为 {}，但期望 {}",
                    impl_ref, rendered_len, init_len
                ),
                per_impl_registers: BTreeMap::new(),
                per_impl_memory: BTreeMap::new(),
            });
        }

        let ctx = outputs
            .get(impl_ref)
            .ok_or_else(|| InitializationMismatchData {
                instruction_index: 0,
                reason: format!("缺少 {} 的执行输出", impl_ref),
                per_impl_registers: BTreeMap::new(),
                per_impl_memory: BTreeMap::new(),
            })?;

        let mut effects = Vec::with_capacity(init_len);
        for location in &init_locations {
            let Some(instruction) = logical_instruction_at_location(ctx, *location) else {
                return Err(InitializationMismatchData {
                    instruction_index: location.phase_index,
                    reason: format!(
                        "核心 {} 缺少初始化指令 {} 的执行数据：hart {} local {}",
                        impl_ref,
                        location.phase_index,
                        location.hart_id,
                        location.hart_local_instruction_index
                    ),
                    per_impl_registers: BTreeMap::new(),
                    per_impl_memory: BTreeMap::new(),
                });
            };
            if instruction.asm_instruction_indices.is_empty() {
                effects.push(InitEffect {
                    registers: Vec::new(),
                    memory: Vec::new(),
                });
                continue;
            }
            let effect = initialization_instruction_effects_for_diff(instruction, testcase, ctx)
                .map_err(|error| InitializationMismatchData {
                    instruction_index: location.phase_index,
                    reason: error.to_string(),
                    per_impl_registers: BTreeMap::new(),
                    per_impl_memory: BTreeMap::new(),
                })?;
            effects.push(effect);
        }

        effects_per_impl.push((impl_ref.clone(), effects));
    }

    for idx in 0..init_len {
        let (reference_impl, reference_effects) = effects_per_impl
            .first()
            .expect("effects_per_impl is non-empty; qed");
        let reference = &reference_effects[idx];
        // 这里用第一个核心作为稳定参考进行比较，
        // Compare against the first core as a stable reference,
        // 但错误里仍然携带所有核心的写入映射，以保证报告是对称且可审计的。
        // but include the full per-core write maps in the error so reports remain
        // symmetric and auditable.
        for (impl_item, item_effects) in effects_per_impl.iter().skip(1) {
            let effect = &item_effects[idx];
            let registers_diff = effect.registers != reference.registers;
            let memory_diff = effect.memory != reference.memory;
            if !registers_diff && !memory_diff {
                continue;
            }

            let reason = match (registers_diff, memory_diff) {
                (true, true) => format!(
                    "核心 {} 的寄存器与内存写入不一致（参考核心 {}）",
                    impl_item, reference_impl
                ),
                (true, false) => {
                    format!(
                        "核心 {} 的寄存器写入不一致（参考核心 {}）",
                        impl_item, reference_impl
                    )
                }
                (false, true) => {
                    format!(
                        "核心 {} 的内存写入不一致（参考核心 {}）",
                        impl_item, reference_impl
                    )
                }
                (false, false) => unreachable!(),
            };

            let mut per_impl_registers = BTreeMap::new();
            let mut per_impl_memory = BTreeMap::new();
            for (core_id, impl_effects) in &effects_per_impl {
                let impl_effect = &impl_effects[idx];
                per_impl_registers.insert(core_id.clone(), impl_effect.registers.clone());
                per_impl_memory.insert(core_id.clone(), impl_effect.memory.clone());
            }

            return Err(InitializationMismatchData {
                instruction_index: idx,
                reason,
                per_impl_registers,
                per_impl_memory,
            });
        }
    }

    Ok(InitializationSummary {
        init_instruction_count: init_len,
    })
}

pub(crate) fn verify_initialization_at_location(
    impl_order: &[String],
    testcase: &GeneratedTestCase,
    outputs: &HashMap<String, DiffExecutionView>,
    location: PhaseInstructionLocation,
) -> Result<(), InitializationMismatchData> {
    if impl_order.is_empty() {
        return Err(InitializationMismatchData {
            instruction_index: location.phase_index,
            reason: "没有可用于初始化验证的 RISC-V 核心".to_string(),
            per_impl_registers: BTreeMap::new(),
            per_impl_memory: BTreeMap::new(),
        });
    }

    let mut effects_per_impl = Vec::with_capacity(impl_order.len());
    for impl_ref in impl_order {
        let ctx = outputs
            .get(impl_ref)
            .ok_or_else(|| InitializationMismatchData {
                instruction_index: location.phase_index,
                reason: format!("缺少 {} 的执行输出", impl_ref),
                per_impl_registers: BTreeMap::new(),
                per_impl_memory: BTreeMap::new(),
            })?;
        let Some((registers, memory)) = initialization_effect_at_location(testcase, ctx, location)
            .map_err(|error| InitializationMismatchData {
                instruction_index: location.phase_index,
                reason: error.to_string(),
                per_impl_registers: BTreeMap::new(),
                per_impl_memory: BTreeMap::new(),
            })?
        else {
            let (per_impl_registers, per_impl_memory) =
                collect_init_effect_maps_at(impl_order, testcase, outputs, location);
            return Err(InitializationMismatchData {
                instruction_index: location.phase_index,
                reason: format!(
                    "核心 {} 缺少初始化指令 {} 的执行数据：hart {} local {}",
                    impl_ref,
                    location.phase_index,
                    location.hart_id,
                    location.hart_local_instruction_index
                ),
                per_impl_registers,
                per_impl_memory,
            });
        };
        effects_per_impl.push((impl_ref.clone(), InitEffect { registers, memory }));
    }

    let (reference_impl, reference_effect) = effects_per_impl
        .first()
        .expect("effects_per_impl is non-empty; qed");
    for (impl_ref, effect) in effects_per_impl.iter().skip(1) {
        let registers_diff = effect.registers != reference_effect.registers;
        let memory_diff = effect.memory != reference_effect.memory;
        if !registers_diff && !memory_diff {
            continue;
        }

        let reason = match (registers_diff, memory_diff) {
            (true, true) => format!(
                "核心 {} 的寄存器与内存写入不一致（参考核心 {}）",
                impl_ref, reference_impl
            ),
            (true, false) => format!(
                "核心 {} 的寄存器写入不一致（参考核心 {}）",
                impl_ref, reference_impl
            ),
            (false, true) => format!(
                "核心 {} 的内存写入不一致（参考核心 {}）",
                impl_ref, reference_impl
            ),
            (false, false) => unreachable!(),
        };

        let mut per_impl_registers = BTreeMap::new();
        let mut per_impl_memory = BTreeMap::new();
        for (core_id, impl_effect) in &effects_per_impl {
            per_impl_registers.insert(core_id.clone(), impl_effect.registers.clone());
            per_impl_memory.insert(core_id.clone(), impl_effect.memory.clone());
        }

        return Err(InitializationMismatchData {
            instruction_index: location.phase_index,
            reason,
            per_impl_registers,
            per_impl_memory,
        });
    }

    Ok(())
}

