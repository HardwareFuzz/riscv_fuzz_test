use std::{
    collections::{BTreeMap, HashMap},
    convert::TryFrom,
};

use crate::{
    GenerationError,
    testcase::{MulticoreSyncConfig, StructuredTestInstructions},
};
use riscv_fuzz_plugin_api::{ISABase, IsaExtensions};
use riscv_instruction::{
    AsmDecodeWithContext, IsaDecodeContext, RV32_F_FMV_W_X, RV32_I_SB, RV32_I_SW,
    RV32_Zvl32b_VMV_V_X, RV32_Zvl32b_VSETVLI, RV32Extensions, RV32FInstructions, RV32IInstructions,
    RV32Instruction, RV32Zvl32bInstructions, RV64_D_FMV_D_X, RV64_I_SB, RV64_I_SD,
    RV64_Zvl32b_VMV_V_X, RV64_Zvl32b_VSETVLI, RV64DInstructions, RV64Extensions, RV64IInstructions,
    RV64Instruction, RV64Zvl32bInstructions, RiscvInstruction,
};
use riscv_instruction_types::{
    BaseAddressRegister, FloatingPointRegister, Immediate, IntegerRegister, IsaProfile,
    LoadImmediatePurpose, PseudoInstruction, RegisterSegments, ValidatedValue, VectorRegister,
    VectorTypeImmediate, XLenAddress, XLenImmediate,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FloatInitTransfer {
    Single,
    Double,
}

fn float_init_transfer(extensions: &IsaExtensions, isa_base: ISABase) -> FloatInitTransfer {
    match isa_base {
        ISABase::Rv32 => FloatInitTransfer::Single,
        ISABase::Rv64 => {
            if extensions.contains_rv64(RV64Extensions::D) {
                FloatInitTransfer::Double
            } else {
                FloatInitTransfer::Single
            }
        }
    }
}

fn x_reg(reg: u8) -> IntegerRegister {
    IntegerRegister::new(reg).expect("valid integer register")
}

fn base_reg(reg: u8) -> BaseAddressRegister {
    BaseAddressRegister::new(reg).expect("valid base address register")
}

fn f_reg(reg: u8) -> FloatingPointRegister {
    FloatingPointRegister::new(reg).expect("valid floating-point register")
}

fn v_reg(reg: u8) -> VectorRegister {
    VectorRegister::new(reg).expect("valid vector register")
}

fn isa_profile(isa_base: ISABase) -> IsaProfile {
    IsaProfile::new(
        match isa_base {
            ISABase::Rv32 => riscv_instruction_types::XLen::X32,
            ISABase::Rv64 => riscv_instruction_types::XLen::X64,
        },
        None,
    )
}

fn li_value_pseudo(
    rd: u8,
    immediate: i64,
    purpose: LoadImmediatePurpose,
    isa_base: ISABase,
) -> PseudoInstruction {
    PseudoInstruction::LoadImmediate {
        rd: x_reg(rd),
        immediate: XLenImmediate::from_i64_for(isa_profile(isa_base), immediate)
            .expect("load-immediate value must fit active xlen"),
        purpose,
    }
}

fn li_bits_pseudo(
    rd: u8,
    immediate: u64,
    purpose: LoadImmediatePurpose,
    isa_base: ISABase,
) -> PseudoInstruction {
    PseudoInstruction::LoadImmediate {
        rd: x_reg(rd),
        immediate: XLenImmediate::from_unsigned_bits_for(isa_profile(isa_base), immediate),
        purpose,
    }
}

fn li_word_pseudo(
    rd: u8,
    value: u64,
    purpose: LoadImmediatePurpose,
    isa_base: ISABase,
) -> PseudoInstruction {
    match isa_base {
        ISABase::Rv32 => li_bits_pseudo(rd, value & u32::MAX as u64, purpose, isa_base),
        ISABase::Rv64 => li_bits_pseudo(rd, value, purpose, isa_base),
    }
}

fn li_address_pseudo(
    rd: u8,
    address: u64,
    purpose: LoadImmediatePurpose,
    isa_base: ISABase,
) -> PseudoInstruction {
    let address = XLenAddress::from_u64_for(isa_profile(isa_base), address)
        .expect("load-immediate address must fit active xlen");
    PseudoInstruction::LoadImmediate {
        rd: x_reg(rd),
        immediate: XLenImmediate::from_address(address),
        purpose,
    }
}

fn rv32_sw(rs2: u8, offset: i64, rs1: u8) -> RiscvInstruction {
    RiscvInstruction::RV32(RV32Instruction::I(RV32IInstructions::SW(RV32_I_SW {
        xs2: x_reg(rs2),
        xs1: base_reg(rs1),
        imm: Immediate::<12, true>::new(offset as i32).expect("valid SW offset"),
    })))
}

fn rv64_sd(rs2: u8, offset: i64, rs1: u8) -> RiscvInstruction {
    RiscvInstruction::RV64(RV64Instruction::I(RV64IInstructions::SD(RV64_I_SD {
        xs2: IntegerRegister::new(rs2).expect("valid SD source register"),
        xs1: base_reg(rs1),
        imm: Immediate::<12, true>::new(offset as i32).expect("valid SD offset"),
    })))
}

fn rv32_fmv_w_x(fd: u8, rs1: u8) -> RiscvInstruction {
    RiscvInstruction::RV32(RV32Instruction::F(RV32FInstructions::FMV_W_X(
        RV32_F_FMV_W_X {
            xs1: x_reg(rs1),
            fd: f_reg(fd),
        },
    )))
}

fn rv64_fmv_d_x(fd: u8, rs1: u8) -> RiscvInstruction {
    RiscvInstruction::RV64(RV64Instruction::D(RV64DInstructions::FMV_D_X(
        RV64_D_FMV_D_X {
            xs1: x_reg(rs1),
            fd: f_reg(fd),
        },
    )))
}

fn rv32_sb(rs2: u8, offset: i64, rs1: u8) -> RiscvInstruction {
    RiscvInstruction::RV32(RV32Instruction::I(RV32IInstructions::SB(RV32_I_SB {
        xs2: x_reg(rs2),
        xs1: base_reg(rs1),
        imm: Immediate::<12, true>::new(offset as i32).expect("valid SB offset"),
    })))
}

fn rv64_sb(rs2: u8, offset: i64, rs1: u8) -> RiscvInstruction {
    RiscvInstruction::RV64(RV64Instruction::I(RV64IInstructions::SB(RV64_I_SB {
        xs2: x_reg(rs2),
        xs1: base_reg(rs1),
        imm: Immediate::<12, true>::new(offset as i32).expect("valid SB offset"),
    })))
}

fn vector_vtype_immediate() -> VectorTypeImmediate {
    // e8,m1,tu,mu is valid for every ratified vector base. In particular,
    // VLMUL=0b100 is reserved; the old RV64 value encoded that reserved mode
    // and set vill instead of initializing the vector register file.
    VectorTypeImmediate::new(0).expect("e8,m1 is a valid vsetvli immediate")
}

fn rv32_vsetvli(rd: u8, rs1: u8) -> RiscvInstruction {
    RiscvInstruction::RV32(RV32Instruction::Zvl32b(RV32Zvl32bInstructions::VSETVLI(
        RV32_Zvl32b_VSETVLI {
            xd: x_reg(rd),
            xs1: x_reg(rs1),
            vtypei: vector_vtype_immediate(),
        },
    )))
}

fn rv64_vsetvli(rd: u8, rs1: u8) -> RiscvInstruction {
    RiscvInstruction::RV64(RV64Instruction::Zvl32b(RV64Zvl32bInstructions::VSETVLI(
        RV64_Zvl32b_VSETVLI {
            xd: x_reg(rd),
            xs1: x_reg(rs1),
            vtypei: vector_vtype_immediate(),
        },
    )))
}

fn rv32_vmv_v_x(vd: u8, rs1: u8) -> RiscvInstruction {
    RiscvInstruction::RV32(RV32Instruction::Zvl32b(RV32Zvl32bInstructions::VMV_V_X(
        RV32_Zvl32b_VMV_V_X {
            xs1: x_reg(rs1),
            vd: v_reg(vd),
        },
    )))
}

fn rv64_vmv_v_x(vd: u8, rs1: u8) -> RiscvInstruction {
    RiscvInstruction::RV64(RV64Instruction::Zvl32b(RV64Zvl32bInstructions::VMV_V_X(
        RV64_Zvl32b_VMV_V_X {
            xs1: x_reg(rs1),
            vd: v_reg(vd),
        },
    )))
}

fn enable_vector_state(rs1: u8, isa_base: ISABase) -> RiscvInstruction {
    let context = match isa_base {
        ISABase::Rv32 => IsaDecodeContext::RV32,
        ISABase::Rv64 => IsaDecodeContext::RV64,
    };
    RiscvInstruction::decode_asm_with_context(&format!("csrrs x0, mstatus, x{rs1}"), context)
        .expect("mstatus.VS initialization must decode for both ISA bases")
}

fn push_pseudo_to_hart(
    program: &mut StructuredTestInstructions,
    hart_idx: usize,
    pseudo: PseudoInstruction,
) {
    program.push_pseudo_to_hart(hart_idx, pseudo);
}

fn push_instruction_to_hart(
    program: &mut StructuredTestInstructions,
    hart_idx: usize,
    instruction: RiscvInstruction,
) {
    program.push_instruction_to_hart(hart_idx, instruction);
}

fn offset_init_program_base_addresses(program: &mut StructuredTestInstructions, offset: i64) {
    if offset == 0 {
        return;
    }

    for hart in &mut program.harts {
        for instruction in hart {
            if let RiscvInstruction::Pseudo(PseudoInstruction::LoadImmediate {
                immediate,
                purpose,
                ..
            }) = instruction
                && *purpose == LoadImmediatePurpose::BaseAddress
            {
                let next = immediate.as_i64().saturating_add(offset);
                *immediate = match immediate {
                    XLenImmediate::X32(_) => XLenImmediate::X32(next as i32),
                    XLenImmediate::X64(_) => XLenImmediate::X64(next),
                };
            }
        }
    }
}

pub fn generate_initialization_instructions(
    extensions: &IsaExtensions,
    isa_base: ISABase,
    mem_size: u64,
    random_config: &riscv_instruction_types::RandomConfig,
) -> Result<StructuredTestInstructions, GenerationError> {
    let mut rng = rand::rng();
    generate_initialization_instructions_for_harts_with_rng(
        extensions,
        isa_base,
        mem_size,
        random_config,
        1,
        None,
        &mut rng,
    )
}

fn memory_base_registers(
    memory_access_config: &riscv_instruction_types::MemoryAccessConfig,
) -> Vec<u8> {
    memory_access_config
        .memory_base_register_number_ranges
        .numbers()
        .filter(|&reg| reg != 0)
        .collect()
}

fn ensure_memory_base_registers(
    memory_access_config: &riscv_instruction_types::MemoryAccessConfig,
    required: usize,
) -> Result<Vec<u8>, GenerationError> {
    let helper_regs = memory_base_registers(memory_access_config);
    if helper_regs.len() < required {
        return Err(GenerationError::InsufficientMemoryBaseRegisters {
            required,
            available: helper_regs.len(),
        });
    }
    Ok(helper_regs)
}

fn memory_initialization_helper_register_requirement(isa_base: ISABase, mem_size: u64) -> usize {
    let needs_memory_helpers = usize::from(mem_size / (isa_base.word_size() as u64) > 0) * 2;
    needs_memory_helpers
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct NonIntegerInitializationValues {
    floating: Vec<u64>,
    vector: Vec<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CsrInitializationValue {
    name: &'static str,
    value: u64,
    verify_readback: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CsrInitializationValues {
    machine: Vec<CsrInitializationValue>,
    extension_state: Vec<CsrInitializationValue>,
}

fn extensions_have_zicsr(extensions: &IsaExtensions) -> bool {
    match extensions {
        IsaExtensions::Rv32(enabled) => enabled.contains(&RV32Extensions::Zicsr),
        IsaExtensions::Rv64(enabled) => enabled.contains(&RV64Extensions::Zicsr),
    }
}

fn extensions_have_supervisor_mode(extensions: &IsaExtensions) -> bool {
    match extensions {
        IsaExtensions::Rv32(enabled) => enabled.contains(&RV32Extensions::S),
        IsaExtensions::Rv64(enabled) => enabled.contains(&RV64Extensions::S),
    }
}

fn sample_integer_initialization_values<R: rand::Rng>(
    isa_base: ISABase,
    random_config: &riscv_instruction_types::RandomConfig,
    rng: &mut R,
) -> Vec<(u8, u64)> {
    // The generated extension enums currently expose the I base only. If E is
    // added later, its reduced register file must become an explicit ISA-base
    // property rather than being inferred from an unrelated extension.
    (1..=31)
        .filter(|register| {
            !random_config
                .register_operand_config
                .integer_register_is_record_only(*register)
        })
        .map(|register| {
            let value = match isa_base {
                ISABase::Rv32 => riscv_instruction_types::sample_signed_value(
                    rng,
                    i32::MIN as i64,
                    i32::MAX as i64,
                    32,
                    random_config,
                ) as u64,
                ISABase::Rv64 => riscv_instruction_types::sample_signed_value(
                    rng,
                    i64::MIN,
                    i64::MAX,
                    64,
                    random_config,
                ) as u64,
            };
            (register, value)
        })
        .collect()
}

/// Bounded random initialization values used by fixed-trace multi-hart inputs.
/// Keeping each value in signed 12-bit range avoids long RV64 `li` expansions;
/// paired-fragment bodies seed the full live register state again before use.
fn sample_compact_integer_initialization_values<R: rand::Rng>(
    isa_base: ISABase,
    random_config: &riscv_instruction_types::RandomConfig,
    rng: &mut R,
) -> Vec<(u8, u64)> {
    (1..=31)
        .filter(|register| {
            !random_config
                .register_operand_config
                .integer_register_is_record_only(*register)
        })
        .map(|register| {
            let value =
                riscv_instruction_types::sample_signed_value(rng, -2048, 2047, 12, random_config);
            let bits = match isa_base {
                ISABase::Rv32 => value as i32 as u32 as u64,
                ISABase::Rv64 => value as u64,
            };
            (register, bits)
        })
        .collect()
}

fn sample_non_integer_initialization_values<R: rand::Rng>(
    extensions: &IsaExtensions,
    isa_base: ISABase,
    random_config: &riscv_instruction_types::RandomConfig,
    rng: &mut R,
) -> NonIntegerInitializationValues {
    let float_transfer = float_init_transfer(extensions, isa_base);
    let floating = if extensions.has_enabled_float() {
        (0..32)
            .map(|_| match float_transfer {
                FloatInitTransfer::Single => {
                    riscv_instruction_types::sample_float_bits(rng, 32, random_config)
                }
                FloatInitTransfer::Double => {
                    riscv_instruction_types::sample_float_bits(rng, 64, random_config)
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    let vector = if extensions.has_enabled_vector() {
        (0..32)
            .map(|_| match isa_base {
                ISABase::Rv32 => {
                    riscv_instruction_types::sample_vector_pattern(rng, 32, random_config)
                }
                ISABase::Rv64 => {
                    riscv_instruction_types::sample_vector_pattern(rng, 64, random_config)
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    NonIntegerInitializationValues { floating, vector }
}

fn choose_u8<R: rand::Rng>(rng: &mut R, values: &[u8], fallback: u8) -> u8 {
    if values.is_empty() {
        fallback
    } else {
        values[rng.random_range(0..values.len())]
    }
}

fn sample_csr_initialization_values<R: rand::Rng>(
    extensions: &IsaExtensions,
    random_config: &riscv_instruction_types::RandomConfig,
    rng: &mut R,
) -> CsrInitializationValues {
    let mut machine = Vec::new();
    let mut extension_state = Vec::new();
    if extensions_have_zicsr(extensions) {
        let mut mstatus = 0u64;
        if extensions.has_enabled_float() {
            mstatus |= 0x6000;
        }
        if extensions.has_enabled_vector() {
            mstatus |= 0x0600;
        }
        machine.push(CsrInitializationValue {
            name: "mstatus",
            value: mstatus,
            // mstatus contains implementation-defined/read-only capability
            // fields. Controlled bits are written deterministically, but raw
            // full-register equality is not a valid cross-core requirement.
            verify_readback: false,
        });
        // mie/mepc are writable on every core in the diff matrix. mcause and
        // mtval are WARL per the spec, but VexRiscv implements them read-only
        // and traps on a write (illegal-instruction). Emitting their init
        // write makes the target core trap on an instruction the reference
        // core retires, which the streaming diff engine then (correctly)
        // reports as an init-phase divergence and aborts into a spurious
        // INIT_MISSING_INIT_INSTRUCTIONS. Their reset value (0) is identical
        // on all cores and trap handling overwrites them anyway, so the
        // write+readback pair is dropped rather than gated per-core.
        let mut exact_zero_csrs = vec!["mie", "mepc"];
        if extensions_have_supervisor_mode(extensions) {
            // medeleg/mcounteren are supervisor CSRs. Spike only implements
            // mcounteren when S-mode is present; emitting its init write in a
            // U-without-S config makes the reference core trap on an
            // instruction the target core retires, which the streaming diff
            // engine then (correctly) reports as an init-phase divergence and
            // aborts into a spurious INIT_MISSING_INIT_INSTRUCTIONS.
            exact_zero_csrs.extend(["medeleg", "mcounteren"]);
            // mideleg is a supervisor CSR (its write traps without S-mode,
            // so it stays gated on S) but is NOT readback-verified. With the
            // H extension enabled the delegation CSR forces the hypervisor
            // interrupt-delegation bits: spike ORs in MIDELEG_FORCED_MASK
            // (VS soft/timer/external = 0x444 plus SGEIP = 0x1000 -> 0x1444),
            // an RVH=1 RTL without SGEIP (cva6) forces only 0x444, and an
            // RVH=0 core (rocket, boom, cv32a6) reads 0 after a 0 write.
            // These are implementation-defined forced bits, so raw full-
            // register equality is not a valid cross-core requirement — same
            // treatment as mstatus.
            machine.push(CsrInitializationValue {
                name: "mideleg",
                value: 0,
                verify_readback: false,
            });
        }
        machine.extend(
            exact_zero_csrs
                .into_iter()
                .map(|name| CsrInitializationValue {
                    name,
                    value: 0,
                    verify_readback: true,
                }),
        );
    }
    if extensions.has_enabled_float() && extensions_have_zicsr(extensions) {
        let floating = &random_config.floating_point_execution_config;
        let fflags = choose_u8(rng, &floating.fflags_initial_values, 0) & 0x1f;
        let frm = choose_u8(rng, &floating.dynamic_rounding_modes, 0) & 0x7;
        extension_state.push(CsrInitializationValue {
            name: "fcsr",
            value: u64::from((frm << 5) | fflags),
            verify_readback: true,
        });
    }
    if extensions.has_enabled_vector() && random_config.csr_execution_config.vector_state_enabled {
        let vector = &random_config.vector_execution_config;
        extension_state.push(CsrInitializationValue {
            name: "vstart",
            value: 0,
            verify_readback: true,
        });
        extension_state.push(CsrInitializationValue {
            name: "vxrm",
            value: u64::from(choose_u8(rng, &vector.vxrm_values, 0) & 0x3),
            verify_readback: true,
        });
        let vxsat = if vector.vxsat_values.is_empty() {
            false
        } else {
            vector.vxsat_values[rng.random_range(0..vector.vxsat_values.len())]
        };
        extension_state.push(CsrInitializationValue {
            name: "vxsat",
            value: u64::from(vxsat),
            verify_readback: true,
        });
    }
    CsrInitializationValues {
        machine,
        extension_state,
    }
}

fn sample_memory_initialization_values<R: rand::Rng>(
    isa_base: ISABase,
    mem_size: u64,
    random_config: &riscv_instruction_types::RandomConfig,
    rng: &mut R,
) -> Vec<u64> {
    let word_size = isa_base.word_size() as u64;
    (0..mem_size / word_size)
        .map(|_| match isa_base {
            ISABase::Rv32 => riscv_instruction_types::sample_unsigned_value(
                rng,
                0,
                u32::MAX as u64,
                32,
                random_config,
            ),
            ISABase::Rv64 => {
                riscv_instruction_types::sample_unsigned_value(rng, 0, u64::MAX, 64, random_config)
            }
        })
        .collect()
}

/// Compact counterpart for fixed-trace multi-hart memory initialization.
fn sample_compact_memory_initialization_values<R: rand::Rng>(
    isa_base: ISABase,
    mem_size: u64,
    random_config: &riscv_instruction_types::RandomConfig,
    rng: &mut R,
) -> Vec<u64> {
    let word_size = isa_base.word_size() as u64;
    (0..mem_size / word_size)
        .map(|_| {
            let value =
                riscv_instruction_types::sample_signed_value(rng, -2048, 2047, 12, random_config);
            match isa_base {
                ISABase::Rv32 => value as i32 as u32 as u64,
                ISABase::Rv64 => value as u64,
            }
        })
        .collect()
}

fn append_non_integer_operand_register_initialization(
    program: &mut StructuredTestInstructions,
    hart_idx: usize,
    extensions: &IsaExtensions,
    isa_base: ISABase,
    values: &NonIntegerInitializationValues,
    helper_regs: &[u8],
) {
    let support_vector = extensions.has_enabled_vector();
    let float_transfer = float_init_transfer(extensions, isa_base);

    let helper_reg = helper_regs
        .first()
        .copied()
        .expect("non-integer initialization requires a helper integer register");

    for (reg_num, &value) in values.floating.iter().enumerate() {
        let reg_num = reg_num as u8;
        push_pseudo_to_hart(
            program,
            hart_idx,
            li_bits_pseudo(helper_reg, value, LoadImmediatePurpose::Generic, isa_base),
        );

        match float_transfer {
            FloatInitTransfer::Single => {
                push_instruction_to_hart(program, hart_idx, rv32_fmv_w_x(reg_num, helper_reg));
            }
            FloatInitTransfer::Double => {
                push_instruction_to_hart(program, hart_idx, rv64_fmv_d_x(reg_num, helper_reg));
            }
        }
    }

    if support_vector && !values.vector.is_empty() {
        // Explicitly enable vector state before the first vector instruction.
        // mstatus.VS=Dirty (0b11) is bits 10:9, hence 0x600. The helper is
        // overwritten by vsetvli immediately afterwards and is randomized
        // again by ordinary integer-register initialization later.
        push_pseudo_to_hart(
            program,
            hart_idx,
            li_value_pseudo(helper_reg, 0x600, LoadImmediatePurpose::CsrValue, isa_base),
        );
        push_instruction_to_hart(program, hart_idx, enable_vector_state(helper_reg, isa_base));

        // rd must be nonzero when rs1=x0 to request VLMAX. The old x0/x0
        // form preserves the incoming vl, which is normally zero at reset and
        // silently turned every following initialization move into a no-op.
        match isa_base {
            ISABase::Rv32 => {
                push_instruction_to_hart(program, hart_idx, rv32_vsetvli(helper_reg, 0))
            }
            ISABase::Rv64 => {
                push_instruction_to_hart(program, hart_idx, rv64_vsetvli(helper_reg, 0))
            }
        }

        for (vreg_num, &value) in values.vector.iter().enumerate() {
            let vreg_num = vreg_num as u8;
            push_pseudo_to_hart(
                program,
                hart_idx,
                li_word_pseudo(helper_reg, value, LoadImmediatePurpose::Generic, isa_base),
            );
            match isa_base {
                ISABase::Rv32 => {
                    push_instruction_to_hart(program, hart_idx, rv32_vmv_v_x(vreg_num, helper_reg))
                }
                ISABase::Rv64 => {
                    push_instruction_to_hart(program, hart_idx, rv64_vmv_v_x(vreg_num, helper_reg))
                }
            }
        }
    }
}

fn append_integer_operand_register_initialization(
    program: &mut StructuredTestInstructions,
    hart_idx: usize,
    isa_base: ISABase,
    values: &[(u8, u64)],
) {
    for &(reg_num, value) in values {
        push_pseudo_to_hart(
            program,
            hart_idx,
            li_bits_pseudo(reg_num, value, LoadImmediatePurpose::Generic, isa_base),
        );
    }
}

fn append_memory_initialization(
    program: &mut StructuredTestInstructions,
    hart_idx: usize,
    isa_base: ISABase,
    mem_data: &[u64],
    memory_base_regs: &[u8],
) {
    let word_size = isa_base.word_size() as u64;
    if mem_data.is_empty() {
        return;
    }

    let addr_reg = memory_base_regs[0];
    let value_reg = memory_base_regs[1];

    push_pseudo_to_hart(
        program,
        hart_idx,
        li_address_pseudo(addr_reg, 0, LoadImmediatePurpose::BaseAddress, isa_base),
    );

    for (i, &data) in mem_data.iter().enumerate() {
        let offset = (i as u64) * word_size;
        push_pseudo_to_hart(
            program,
            hart_idx,
            li_bits_pseudo(value_reg, data, LoadImmediatePurpose::Generic, isa_base),
        );

        match isa_base {
            ISABase::Rv32 => {
                let offset_i64 = i64::try_from(offset).ok();
                push_instruction_to_hart(
                    program,
                    hart_idx,
                    rv32_sw(value_reg, offset_i64.expect("offset fits in i64"), addr_reg),
                );
            }
            ISABase::Rv64 => {
                let offset_i64 = i64::try_from(offset).ok();
                push_instruction_to_hart(
                    program,
                    hart_idx,
                    rv64_sd(value_reg, offset_i64.expect("offset fits in i64"), addr_reg),
                );
            }
        }
    }
}

fn decode_instruction(asm: &str, isa_base: ISABase) -> RiscvInstruction {
    RiscvInstruction::decode_asm_with_context(
        asm,
        match isa_base {
            ISABase::Rv32 => IsaDecodeContext::RV32,
            ISABase::Rv64 => IsaDecodeContext::RV64,
        },
    )
    .unwrap_or_else(|error| panic!("initialization instruction `{asm}` must decode: {error}"))
}

fn append_csr_initialization_values(
    program: &mut StructuredTestInstructions,
    hart_idx: usize,
    isa_base: ISABase,
    helper_register: u8,
    values: &[CsrInitializationValue],
) {
    for value in values {
        push_pseudo_to_hart(
            program,
            hart_idx,
            li_bits_pseudo(
                helper_register,
                value.value,
                LoadImmediatePurpose::CsrValue,
                isa_base,
            ),
        );
        push_instruction_to_hart(
            program,
            hart_idx,
            decode_instruction(
                &format!("csrrw x0, {}, x{helper_register}", value.name),
                isa_base,
            ),
        );
        if value.verify_readback {
            push_instruction_to_hart(
                program,
                hart_idx,
                decode_instruction(
                    &format!("csrrs x{helper_register}, {}, x0", value.name),
                    isa_base,
                ),
            );
        }
    }
}

fn append_multihart_initialization_boundary(
    program: &mut StructuredTestInstructions,
    hart_idx: usize,
    hart_count: u32,
    _isa_base: ISABase,
    random_config: &riscv_instruction_types::RandomConfig,
    poll_budget: u32,
    label_nonce: u64,
) -> Result<(), GenerationError> {
    let generated = riscv_instruction::multihart::build_bounded_multihart_initialization_boundary(
        random_config,
        hart_count,
        poll_budget,
        label_nonce,
    )?;
    let hart = generated
        .get(hart_idx)
        .ok_or_else(|| GenerationError::RandomSequence {
            source: riscv_instruction_types::RandomGenerationError::new(
                "multihart initialization boundary",
                format!("instruction crate did not return hart {hart_idx}"),
            ),
        })?;
    for sequence in hart {
        for instruction in sequence
            .pre_instructions
            .iter()
            .chain(std::iter::once(&sequence.instruction))
            .chain(sequence.post_instructions.iter())
        {
            push_instruction_to_hart(program, hart_idx, instruction.clone());
        }
    }
    Ok(())
}

pub fn generate_initialization_instructions_for_harts(
    extensions: &IsaExtensions,
    isa_base: ISABase,
    mem_size: u64,
    random_config: &riscv_instruction_types::RandomConfig,
    hart_count: u32,
) -> Result<StructuredTestInstructions, GenerationError> {
    let mut rng = rand::rng();
    generate_initialization_instructions_for_harts_with_rng(
        extensions,
        isa_base,
        mem_size,
        random_config,
        hart_count,
        None,
        &mut rng,
    )
}

/// Generate the complete architectural initialization prefix from the caller's RNG.
///
/// Testcase generation must use this entrypoint so `TestCaseConfig::seed` controls integer,
/// floating-point, vector, and memory initialization as well as the target instruction stream.
/// The non-RNG wrapper remains available for callers that explicitly request fresh entropy.
pub fn generate_initialization_instructions_for_harts_with_rng<R: rand::Rng>(
    extensions: &IsaExtensions,
    isa_base: ISABase,
    mem_size: u64,
    random_config: &riscv_instruction_types::RandomConfig,
    hart_count: u32,
    multihart_config: Option<&MulticoreSyncConfig>,
    rng: &mut R,
) -> Result<StructuredTestInstructions, GenerationError> {
    generate_initialization_instructions_for_harts_with_rng_and_memory_size(
        extensions,
        isa_base,
        mem_size,
        mem_size,
        random_config,
        hart_count,
        multihart_config,
        rng,
        false,
    )
}

/// Generate initialization with a logical target window and a possibly larger
/// mapped initialization range.
///
/// Private multi-hart cases use one logical `mem_size` slice per hart.  Hart 0
/// still performs the initialization, but it writes the complete effective
/// range so every hart-local target slice starts from defined bytes.
pub(crate) fn generate_initialization_instructions_for_harts_with_rng_and_memory_size<
    R: rand::Rng,
>(
    extensions: &IsaExtensions,
    isa_base: ISABase,
    logical_mem_size: u64,
    memory_initialization_size: u64,
    random_config: &riscv_instruction_types::RandomConfig,
    hart_count: u32,
    multihart_config: Option<&MulticoreSyncConfig>,
    rng: &mut R,
    fixed_trace_private_hart_windows: bool,
) -> Result<StructuredTestInstructions, GenerationError> {
    if !(1..=64).contains(&hart_count) {
        return Err(GenerationError::InvalidInitializationHartCount { hart_count });
    }
    random_config.validate()?;
    if extensions.has_enabled_vector() && !random_config.csr_execution_config.vector_state_enabled {
        return Err(GenerationError::VectorExecutionContractMissing);
    }

    // Initialization leases the highest non-record-only architectural GPR
    // until the final GPR pass. The record-only range is never initialized or
    // used as helper input.
    let non_integer_helper_regs = if extensions.has_enabled_float()
        || extensions.has_enabled_vector()
        || extensions_have_zicsr(extensions)
    {
        vec![
            (1..=31)
                .rev()
                .find(|register| {
                    !random_config
                        .register_operand_config
                        .integer_register_is_record_only(*register)
                })
                .expect("x1-x4 remain outside every valid record-only range"),
        ]
    } else {
        Vec::new()
    };
    let per_hart_fixed_trace = fixed_trace_private_hart_windows && hart_count > 1;
    let local_memory_initialization_size = if per_hart_fixed_trace {
        logical_mem_size
    } else {
        memory_initialization_size
    };
    let memory_base_regs = ensure_memory_base_registers(
        &random_config.memory_access_config,
        memory_initialization_helper_register_requirement(
            isa_base,
            local_memory_initialization_size,
        ),
    )?;
    let mut program = StructuredTestInstructions::default();
    // Strict multi-hart ASMs have a 400-machine-instruction cap across both
    // hart streams. Compact random INIT values preserve variation and exact
    // comparison while leaving most of that bound available to test fragments.
    let integer_values = if per_hart_fixed_trace {
        sample_compact_integer_initialization_values(isa_base, random_config, rng)
    } else {
        sample_integer_initialization_values(isa_base, random_config, rng)
    };
    let non_integer_values = if per_hart_fixed_trace {
        NonIntegerInitializationValues {
            floating: Vec::new(),
            vector: Vec::new(),
        }
    } else {
        sample_non_integer_initialization_values(extensions, isa_base, random_config, rng)
    };
    let csr_values = if per_hart_fixed_trace {
        CsrInitializationValues {
            machine: Vec::new(),
            extension_state: Vec::new(),
        }
    } else {
        sample_csr_initialization_values(extensions, random_config, rng)
    };
    let memory_values = if per_hart_fixed_trace {
        sample_compact_memory_initialization_values(
            isa_base,
            local_memory_initialization_size,
            random_config,
            rng,
        )
    } else {
        sample_memory_initialization_values(
            isa_base,
            local_memory_initialization_size,
            random_config,
            rng,
        )
    };
    let non_integer_helper = non_integer_helper_regs.first().copied();
    let boundary_parameters = if hart_count > 1 && !per_hart_fixed_trace {
        let poll_range = if let Some(config) = multihart_config {
            config.validate()?;
            config.poll_budget_range
        } else {
            (4096, 4096)
        };
        Some((
            rng.random_range(poll_range.0..=poll_range.1),
            rng.random::<u64>(),
        ))
    } else {
        None
    };

    for hart_idx in 0..hart_count as usize {
        if !per_hart_fixed_trace && let Some(helper) = non_integer_helper {
            append_csr_initialization_values(
                &mut program,
                hart_idx,
                isa_base,
                helper,
                &csr_values.machine,
            );
        }
        if !per_hart_fixed_trace
            && (extensions.has_enabled_float() || extensions.has_enabled_vector())
        {
            append_non_integer_operand_register_initialization(
                &mut program,
                hart_idx,
                extensions,
                isa_base,
                &non_integer_values,
                &non_integer_helper_regs,
            );
        }
        if !per_hart_fixed_trace && let Some(helper) = non_integer_helper {
            append_csr_initialization_values(
                &mut program,
                hart_idx,
                isa_base,
                helper,
                &csr_values.extension_state,
            );
        }
        if per_hart_fixed_trace || hart_idx == 0 {
            append_memory_initialization(
                &mut program,
                hart_idx,
                isa_base,
                &memory_values,
                &memory_base_regs,
            );
        }
        if hart_count > 1 && !per_hart_fixed_trace {
            let (poll_budget, label_nonce) =
                boundary_parameters.expect("multi-hart boundary parameters were constructed");
            append_multihart_initialization_boundary(
                &mut program,
                hart_idx,
                hart_count,
                isa_base,
                random_config,
                poll_budget,
                label_nonce,
            )?;
        }
        append_integer_operand_register_initialization(
            &mut program,
            hart_idx,
            isa_base,
            &integer_values,
        );
    }

    Ok(program)
}

pub fn generate_initialization_instructions_for_impls(
    impls: &[String],
    extensions: &IsaExtensions,
    isa_base: ISABase,
    mem_range: &BTreeMap<String, (u64, u64)>,
    random_config: &riscv_instruction_types::RandomConfig,
) -> Result<HashMap<String, StructuredTestInstructions>, GenerationError> {
    let canonical = generate_initialization_instructions(
        extensions,
        isa_base,
        mem_range
            .values()
            .next()
            .map(|(start, end)| end.saturating_sub(*start).saturating_add(1))
            .ok_or(GenerationError::EmptyMemRange)?,
        random_config,
    )?;

    let mut result = HashMap::new();
    for impl_ref in impls {
        let (start, _end) =
            mem_range
                .get(impl_ref)
                .ok_or_else(|| GenerationError::MemRangeNotFound {
                    core_id: format!("{:?}", impl_ref),
                })?;
        let offset = i64::try_from(*start)
            .map_err(|_| GenerationError::MemoryAddressOutOfRange { addr: *start })?;
        let mut program = canonical.clone();
        offset_init_program_base_addresses(&mut program, offset);
        result.insert(impl_ref.clone(), program);
    }

    Ok(result)
}

pub fn generate_register_context_restore_instructions(
    register_context: &HashMap<String, u64>,
    isa_base: ISABase,
    integer_register_segments: &RegisterSegments,
    record_only_integer_segments: &RegisterSegments,
) -> Result<Vec<RiscvInstruction>, GenerationError> {
    if register_context.is_empty() {
        return Ok(Vec::new());
    }

    let helper_registers: Vec<u8> = integer_register_segments
        .numbers()
        .filter(|&reg| reg != 0)
        .filter(|reg| !record_only_integer_segments.contains(*reg))
        .collect();

    let needs_float_helper = register_context.keys().any(|name| name.starts_with('f'));
    if needs_float_helper && helper_registers.is_empty() {
        return Err(GenerationError::InsufficientIntegerHelperRegisters {
            required: 1,
            available: 0,
        });
    }

    let float_helper = helper_registers.first().copied();

    let mut registers: Vec<(&String, &u64)> = register_context.iter().collect();
    registers.sort_by(|(left, _), (right, _)| {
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

    for (name, &value) in registers {
        let mut chars = name.chars();
        let Some(prefix) = chars.next() else {
            continue;
        };
        let digits = chars.as_str();
        let parsed_index = digits.parse::<u8>();

        match prefix {
            'x' => {
                let reg_index = match parsed_index {
                    Ok(idx) => idx,
                    Err(err) => {
                        log::warn!(
                            "skip register context '{}' due to parse error: {}",
                            name,
                            err
                        );
                        continue;
                    }
                };

                if reg_index == 0 {
                    continue;
                }
                if record_only_integer_segments.contains(reg_index) {
                    continue;
                }
                instructions.push(
                    li_word_pseudo(reg_index, value, LoadImmediatePurpose::Generic, isa_base)
                        .into(),
                );
            }
            'f' => {
                let Some(helper) = float_helper else {
                    return Err(GenerationError::InsufficientIntegerHelperRegisters {
                        required: 1,
                        available: 0,
                    });
                };

                let reg_index = match parsed_index {
                    Ok(idx) => idx,
                    Err(err) => {
                        log::warn!("skip float context '{}' due to parse error: {}", name, err);
                        continue;
                    }
                };
                instructions.push(
                    li_word_pseudo(helper, value, LoadImmediatePurpose::Generic, isa_base).into(),
                );
                instructions.push(match isa_base {
                    ISABase::Rv32 => rv32_fmv_w_x(reg_index, helper),
                    ISABase::Rv64 => rv64_fmv_d_x(reg_index, helper),
                });
            }
            'v' => {
                log::warn!(
                    "skip vector register '{}' while generating context recovery instructions",
                    name
                );
            }
            _ => {
                log::warn!(
                    "skip unsupported register '{}' while generating context recovery instructions",
                    name
                );
            }
        }
    }

    Ok(instructions)
}

pub fn generate_memory_context_restore_instructions(
    memory_context: &BTreeMap<u64, u8>,
    mem_start: u64,
    isa_base: ISABase,
    memory_base_register_segments: &RegisterSegments,
) -> Result<Vec<RiscvInstruction>, GenerationError> {
    if memory_context.is_empty() {
        return Ok(Vec::new());
    }

    let helper_registers: Vec<u8> = memory_base_register_segments
        .numbers()
        .filter(|&reg| reg != 0)
        .collect();

    if helper_registers.len() < 2 {
        return Err(GenerationError::InsufficientMemoryBaseRegisters {
            required: 2,
            available: helper_registers.len(),
        });
    }

    let addr_reg = helper_registers[0];
    let value_reg = helper_registers[1];
    let mut instructions = Vec::new();

    for (&offset, &byte_value) in memory_context {
        let absolute_addr =
            mem_start
                .checked_add(offset)
                .ok_or(GenerationError::MemoryAddressOutOfRange {
                    addr: mem_start.saturating_add(offset),
                })?;
        let absolute_addr =
            i64::try_from(absolute_addr).map_err(|_| GenerationError::MemoryAddressOutOfRange {
                addr: absolute_addr,
            })?;

        instructions.push(
            li_address_pseudo(
                addr_reg,
                absolute_addr as u64,
                LoadImmediatePurpose::BaseAddress,
                isa_base,
            )
            .into(),
        );
        instructions.push(
            li_value_pseudo(
                value_reg,
                i64::from(byte_value as i8),
                LoadImmediatePurpose::Generic,
                isa_base,
            )
            .into(),
        );
        instructions.push(match isa_base {
            ISABase::Rv32 => rv32_sb(value_reg, 0, addr_reg),
            ISABase::Rv64 => rv64_sb(value_reg, 0, addr_reg),
        });
    }

    Ok(instructions)
}
