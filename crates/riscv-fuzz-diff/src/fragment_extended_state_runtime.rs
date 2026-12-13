//! Catalog-family classification for FP, Vector and aliased CSR state.
//!
//! This module records architectural state access classes only. It deliberately
//! does not evaluate floating-point values, accrued exception bits, vector
//! lanes, or implementation-selected AVL/VTYPE results. Callers must retain
//! observed writes and must reject a family that is not classified here.

use std::collections::{BTreeMap, BTreeSet};

use riscv_instruction::march_util::InstructionMetadataLookup;
use riscv_instruction::{RiscvInstruction, RuntimeOperandAccess};
use riscv_instruction_types::{RegisterBank, RuntimeOperandUsage};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ExtendedStateField {
    Fflags,
    Frm,
    Vstart,
    Vxsat,
    Vxrm,
    Vl,
    Vtype,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ExtendedStateAccess {
    Preserve,
    Read,
    PotentialWrite,
    ReadWritePotential,
    WriteOnNormalCompletion,
    Write,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) struct ExtendedStateClassification {
    pub(super) fields: BTreeMap<ExtendedStateField, BTreeSet<ExtendedStateAccess>>,
    pub(super) aliases: BTreeMap<String, ExtendedStateAccess>,
    pub(super) unsupported: bool,
    pub(super) vector_registers: bool,
    pub(super) vector_group_dynamic: bool,
}

fn mnemonic(instruction: &RiscvInstruction) -> String {
    instruction
        .to_string()
        .split([' ', ',', '\t'])
        .find(|token| !token.is_empty())
        .unwrap_or_default()
        .to_ascii_lowercase()
}

fn put(
    result: &mut ExtendedStateClassification,
    field: ExtendedStateField,
    access: ExtendedStateAccess,
) {
    result.fields.entry(field).or_default().insert(access);
}

/// Classify a raw, independently decoded CSR address and operation. `writes`
/// is a potential architectural write; callers pass `write_suppressed=true`
/// for the Zicsr zero-source CSRRS/CSRRC forms. Component aliases remain
/// explicit so runtime trace aliases can be normalized without inventing
/// missing values.
pub(super) fn classify_csr_alias(
    address: u16,
    reads: bool,
    writes: bool,
    write_suppressed: bool,
) -> ExtendedStateClassification {
    use ExtendedStateAccess::{PotentialWrite, Preserve, Read, ReadWritePotential};
    use ExtendedStateField::{Fflags, Frm, Vl, Vstart, Vtype, Vxrm, Vxsat};

    let mut result = ExtendedStateClassification::default();
    let fields: &[ExtendedStateField] = match address {
        0x001 => &[Fflags],
        0x002 => &[Frm],
        0x003 => &[Fflags, Frm],
        0x008 => &[Vstart],
        0x009 => &[Vxsat],
        0x00a => &[Vxrm],
        0x00f => &[Vxsat, Vxrm],
        0xc20 => &[Vl],
        0xc21 => &[Vtype],
        _ => return result,
    };
    for field in fields {
        let access = match (reads, writes && !write_suppressed) {
            (true, true) => ReadWritePotential,
            (true, false) => Read,
            (false, true) => PotentialWrite,
            (false, false) => Preserve,
        };
        put(&mut result, *field, access);
        if !writes || write_suppressed {
            put(&mut result, *field, Preserve);
        }
    }
    if let Some(alias) = match address {
        0x001..=0x003 => Some("fcsr"),
        0x009 | 0x00a | 0x00f => Some("vcsr"),
        _ => None,
    } {
        let access = match (reads, writes && !write_suppressed) {
            (true, true) => ReadWritePotential,
            (true, false) => Read,
            (false, true) => PotentialWrite,
            (false, false) => Preserve,
        };
        result.aliases.insert(alias.to_string(), access);
    }
    for field in [Fflags, Frm, Vstart, Vxsat, Vxrm, Vl, Vtype] {
        result.fields.entry(field).or_default().insert(Preserve);
    }
    result
}

fn scalar_fp_state(instruction: &RiscvInstruction, result: &mut ExtendedStateClassification) {
    use ExtendedStateAccess::{Preserve, Read, ReadWritePotential};
    use ExtendedStateField::{Fflags, Frm};

    let name = mnemonic(instruction);
    let base = name.split('.').next().unwrap_or_default();
    let may_accrue_flags = matches!(
        base,
        "fadd"
            | "fsub"
            | "fmul"
            | "fdiv"
            | "fsqrt"
            | "fmadd"
            | "fmsub"
            | "fnmadd"
            | "fnmsub"
            | "fcvt"
            | "fcvtmod"
            | "feq"
            | "flt"
            | "fle"
            | "fleq"
            | "fltq"
            | "fmin"
            | "fmax"
            | "fminm"
            | "fmaxm"
            | "fround"
            | "froundnx"
    );
    let preserves_flags = matches!(
        base,
        "fclass"
            | "fli"
            | "fmv"
            | "fmvh"
            | "fmvp"
            | "fsgnj"
            | "fsgnjn"
            | "fsgnjx"
            | "flh"
            | "flw"
            | "fld"
            | "flq"
            | "fsh"
            | "fsw"
            | "fsd"
            | "fsq"
    );
    if may_accrue_flags {
        put(result, Fflags, ReadWritePotential);
    } else if preserves_flags {
        put(result, Fflags, Preserve);
    } else {
        result.unsupported = true;
    }

    // A dynamic rm field reads FRM. Static legal rounding encodings do not.
    // The final-image decoder binds the field value; this typed runtime layer
    // only identifies whether an instruction family has an rm operand.
    let has_rounding_mode = instruction.to_string().split([' ', ',', '\t']).any(|token| {
        matches!(token.to_ascii_lowercase().as_str(), "rne" | "rtz" | "rdn" | "rup" | "rmm" | "dyn")
    });
    if has_rounding_mode {
        let text = instruction.to_string();
        let token = text
            .split([' ', ',', '\t'])
            .filter(|token| !token.is_empty())
            .last();
        match token.map(str::to_ascii_lowercase).as_deref() {
            Some("dyn") => put(result, Frm, Read),
            Some("rne" | "rtz" | "rdn" | "rup" | "rmm") => put(result, Frm, Preserve),
            _ => result.unsupported = true,
        }
    } else {
        put(result, Frm, Preserve);
    }
    if result
        .fields
        .get(&Fflags)
        .is_some_and(|accesses| accesses.contains(&ReadWritePotential))
    {
        result
            .aliases
            .insert("fcsr".to_string(), ReadWritePotential);
    } else {
        result.aliases.insert("fcsr".to_string(), Preserve);
    }
}

fn vector_fixed_point_family(base: &str) -> bool {
    [
        "vaadd",
        "vaaddu",
        "vasub",
        "vasubu",
        "vsmul",
        "vssrl",
        "vssra",
        "vnclip",
        "vnclipu",
    ]
    .iter()
    .any(|prefix| base.starts_with(prefix))
}

fn vector_saturating_family(base: &str) -> bool {
    [
        "vsaddu",
        "vsadd",
        "vssubu",
        "vssub",
        "vsmul",
        "vnclip",
        "vnclipu",
    ]
    .iter()
    .any(|prefix| base.starts_with(prefix))
}

/// Exact catalog operation families whose implicit vector-state effects and
/// destination-register geometry are currently modeled below.  This list is
/// deliberately independent of the broad `touches_vector_registers` catalog
/// bit: catalog presence alone is not an architectural effect contract.
/// Vector memory operations, crypto extensions, and future catalog additions
/// remain visible to the other effect verifiers but cannot earn complete
/// extended-state observation through this family model.
fn vector_register_family_is_modeled(instruction: &RiscvInstruction) -> bool {
    const MODELED_BASES: &[&str] = &[
        "vaadd", "vaaddu", "vadc", "vadd", "vand", "vasub", "vasubu", "vcompress",
        "vcpop", "vdiv", "vdivu", "vfadd", "vfclass", "vfcvt", "vfdiv", "vfirst",
        "vfmacc", "vfmadd", "vfmax", "vfmerge", "vfmin", "vfmsac", "vfmsub", "vfmul",
        "vfmv", "vfncvt", "vfnmacc", "vfnmadd", "vfnmsac", "vfnmsub", "vfrdiv", "vfrec7",
        "vfredmax", "vfredmin", "vfredosum", "vfredusum", "vfrsqrt7", "vfrsub",
        "vfsgnj", "vfsgnjn", "vfsgnjx", "vfslide1down", "vfslide1up", "vfsqrt", "vfsub",
        "vfwadd", "vfwcvt", "vfwmacc", "vfwmsac", "vfwmul", "vfwnmacc", "vfwnmsac",
        "vfwredosum", "vfwredusum", "vfwsub", "vid", "viota", "vmacc", "vmadc", "vmadd",
        "vmand", "vmandn", "vmax", "vmaxu", "vmerge", "vmfeq", "vmfge", "vmfgt", "vmfle",
        "vmflt", "vmfne", "vmin", "vminu", "vmnand", "vmnor", "vmor", "vmorn", "vmsbc",
        "vmsbf", "vmseq", "vmsgt", "vmsgtu", "vmsif", "vmsof", "vmul", "vmulh", "vmulhsu",
        "vmulhu", "vmv", "vmv1r", "vmv2r", "vmv4r", "vmv8r", "vmxnor", "vmxor", "vnclip",
        "vnclipu", "vnmsac", "vnmsub", "vnsra", "vnsrl", "vor", "vredand", "vredmax",
        "vredmaxu", "vredmin", "vredminu", "vredor", "vredsum", "vredxor", "vrem", "vremu",
        "vrgather", "vrgatherei16", "vrsub", "vsadd", "vsaddu", "vsbc", "vsext", "vslide1down",
        "vslide1up", "vslidedown", "vslideup", "vsll", "vsmul", "vsra", "vsrl", "vssra",
        "vssrl", "vssub", "vssubu", "vsub", "vsetivli", "vsetvl", "vsetvli", "vwadd",
        "vwaddu", "vwmacc", "vwmaccsu", "vwmaccu", "vwmaccus", "vwmul", "vwmulsu", "vwmulu",
        "vwredsum", "vwredsumu", "vwsub", "vwsubu", "vxor", "vzext",
    ];

    let name = mnemonic(instruction);
    let base = name.split('.').next().unwrap_or_default();
    let Some(metadata) = instruction.instruction_metadata() else {
        return false;
    };
    // The scalar V 1.0 families below have a bounded group rule. Optional
    // crypto/bitmanip/half/bfloat extensions carry additional operand or
    // state rules and are kept outside this admission subset until registered.
    metadata.extension_name() == "V"
        && instruction.memory_operands().is_empty()
        && MODELED_BASES.contains(&base)
}

fn vector_fp_preserves_flags(base: &str) -> bool {
    matches!(base, "vfmv" | "vfclass" | "vfrec7" | "vfrsqrt7")
}

fn vector_fp_family(base: &str) -> bool {
    base.starts_with("vf") || base.starts_with("vmf")
}

fn vector_fp_rounding_family(base: &str) -> bool {
    matches!(
        base,
        "vfadd"
            | "vfsub"
            | "vfrsub"
            | "vfmul"
            | "vfdiv"
            | "vfrdiv"
            | "vfsqrt"
            | "vfmacc"
            | "vfnmacc"
            | "vfmsac"
            | "vfnmsac"
            | "vfmadd"
            | "vfnmadd"
            | "vfmsub"
            | "vfnmsub"
            | "vfwadd"
            | "vfwsub"
            | "vfwmul"
            | "vfwmacc"
            | "vfwmsac"
            | "vfwnmacc"
            | "vfwnmsac"
            | "vfcvt"
            | "vfncvt"
            | "vfwcvt"
            | "vfredosum"
            | "vfredusum"
            | "vfwredosum"
            | "vfwredusum"
    )
}

fn vector_mask_result_family(operation: &str) -> bool {
    operation.starts_with("vmf")
        || [
            "vmseq", "vmsne", "vmslt", "vmsle", "vmsgt", "vmsge", "vmsbf", "vmsif",
            "vmsof", "vmadc", "vmsbc", "vmand", "vmnand", "vmandn", "vmxor", "vmor",
            "vmnor", "vmorn", "vmxnor",
        ]
        .iter()
        .any(|prefix| operation.starts_with(prefix))
}

fn vector_state(instruction: &RiscvInstruction, result: &mut ExtendedStateClassification) {
    use ExtendedStateAccess::{Preserve, Read, ReadWritePotential, Write, WriteOnNormalCompletion};
    use ExtendedStateField::{Fflags, Frm, Vl, Vstart, Vtype, Vxrm, Vxsat};

    let name = mnemonic(instruction);
    let base = name.split('.').next().unwrap_or_default();
    let is_configuration = matches!(base, "vsetvli" | "vsetivli" | "vsetvl");
    if !vector_register_family_is_modeled(instruction) {
        result.unsupported = true;
    }
    result.vector_registers = instruction
        .register_operands()
        .iter()
        .any(|operand| operand.register.bank == riscv_instruction_types::RegisterBank::Vector);
    result.vector_group_dynamic = result.vector_registers;

    if is_configuration {
        put(result, Vl, Write);
        put(result, Vtype, Write);
        put(result, Vstart, Preserve);
        put(result, Vxsat, Preserve);
        put(result, Vxrm, Preserve);
        put(result, Frm, Preserve);
        put(result, Fflags, Preserve);
        result.aliases.insert("vcsr".to_string(), Preserve);
        result.aliases.insert("fcsr".to_string(), Preserve);
        return;
    }

    // Every vector-register operation consults the active vector length/type
    // and restart point. A normally completed vector instruction clears
    // VSTART; this module never predicts lane values or the other CSR values.
    put(result, Vl, Read);
    put(result, Vtype, Read);
    put(result, Vstart, Read);
    put(result, Vstart, WriteOnNormalCompletion);

    if vector_fixed_point_family(base) {
        put(result, Vxrm, Read);
    } else {
        put(result, Vxrm, Preserve);
    }
    if vector_saturating_family(base) {
        put(result, Vxsat, ReadWritePotential);
    } else {
        put(result, Vxsat, Preserve);
    }

    if vector_fp_family(base) {
        if vector_fp_preserves_flags(base) {
            put(result, Fflags, Preserve);
        } else {
            put(result, Fflags, ReadWritePotential);
        }
    } else {
        put(result, Fflags, Preserve);
    }
    if vector_fp_rounding_family(base)
        && !name
            .split('.')
            .any(|component| component.eq_ignore_ascii_case("rtz"))
    {
        put(result, Frm, Read);
    } else {
        put(result, Frm, Preserve);
    }
    if vector_saturating_family(base) {
        result
            .aliases
            .insert("vcsr".to_string(), ReadWritePotential);
    } else if vector_fixed_point_family(base) {
        result.aliases.insert("vcsr".to_string(), Read);
    } else {
        result.aliases.insert("vcsr".to_string(), Preserve);
    }
    result.aliases.insert("fcsr".to_string(), Preserve);

    if !result.vector_registers {
        // Scalar vector queries such as vcpop/vfirst have different explicit
        // effects and do not use the vector-register operation transfer.
        // They remain outside this register-family admission path until their
        // precise scalar-result contract is bound.
        result.unsupported = true;
    }
}

/// Classify state accesses from the checked-in typed catalog instruction that
/// was bound to the final linked word. This is deliberately a family-level
/// effect model: exact FP flags, arithmetic results, vector lanes, and dynamic
/// VTYPE/VL values remain sourced from provider observations.
pub(super) fn classify(instruction: &RiscvInstruction) -> ExtendedStateClassification {
    let name = mnemonic(instruction);
    let metadata = instruction.instruction_metadata();
    let has_vector_register = instruction
        .register_operands()
        .iter()
        .any(|operand| operand.register.bank == riscv_instruction_types::RegisterBank::Vector);
    let is_vector_configuration = matches!(name.as_str(), "vsetvli" | "vsetivli" | "vsetvl");
    let has_fp_register = instruction
        .register_operands()
        .iter()
        .any(|operand| operand.register.bank == riscv_instruction_types::RegisterBank::FloatingPoint);
    let scalar_fp_family = !has_vector_register
        && (has_fp_register
            || metadata.is_some_and(|record| record.touches_floating_point())
            || name.starts_with('f') && !name.starts_with("fence"));
    let vector_family = has_vector_register
        || is_vector_configuration
        || metadata.is_some_and(|record| record.touches_vector_registers());
    let mut result = ExtendedStateClassification::default();

    if scalar_fp_family {
        scalar_fp_state(instruction, &mut result);
        for field in [
            ExtendedStateField::Vstart,
            ExtendedStateField::Vxsat,
            ExtendedStateField::Vxrm,
            ExtendedStateField::Vl,
            ExtendedStateField::Vtype,
        ] {
            result
                .fields
                .entry(field)
                .or_default()
                .insert(ExtendedStateAccess::Preserve);
        }
    }
    if vector_family {
        vector_state(instruction, &mut result);
    }

    // Keep this exhaustive family set explicit. A new F/V spelling must be
    // reviewed instead of being promoted through a prefix heuristic.
    if (scalar_fp_family || vector_family) && result.fields.is_empty() {
        result.unsupported = true;
    }
    result
}

/// Resolve the architectural vector destination register group from the
/// provider-observed VTYPE. `None` means the instruction has no vector
/// destination. Unknown/illegal VTYPE and vector families with a nonstandard
/// group shape are rejected instead of assuming a one-register result.
pub(super) fn vector_destination_group_registers(
    instruction: &RiscvInstruction,
    observed_vtype: u128,
    xlen_bits: u8,
    common_vlen_bits: u32,
    common_elen_bits: u16,
) -> Result<Option<std::collections::BTreeSet<u8>>, String> {
    if !matches!(xlen_bits, 32 | 64) {
        return Err(format!("unsupported vector VTYPE XLEN {xlen_bits}"));
    }
    let name = mnemonic(instruction);
    let operation = name.split('.').next().unwrap_or_default();
    let destinations = instruction
        .register_operands()
        .into_iter()
        .filter(|operand| {
            operand.register.bank == RegisterBank::Vector
                && operand.usage == RuntimeOperandUsage::Destination
        })
        .map(|operand| operand.register.physical_number)
        .collect::<Vec<_>>();
    if destinations.is_empty() {
        return Ok(None);
    }
    if !vector_register_family_is_modeled(instruction) {
        return Err(format!(
            "vector destination group for '{name}' is outside the audited vector-register family"
        ));
    }
    if !common_vlen_bits.is_power_of_two()
        || !(128..=4096).contains(&common_vlen_bits)
        || !common_elen_bits.is_power_of_two()
        || common_elen_bits < 32
        || u32::from(common_elen_bits) > common_vlen_bits
    {
        return Err(format!(
            "vector destination group for '{name}' has unsupported common VLEN/ELEN geometry {common_vlen_bits}/{common_elen_bits}"
        ));
    }
    let vill_mask = 1u128 << (xlen_bits - 1);
    if observed_vtype & vill_mask != 0 || observed_vtype >> 8 != 0 {
        return Err(format!(
            "vector destination group for '{name}' has an illegal or unrepresentable observed VTYPE"
        ));
    }
    let vlmul = (observed_vtype & 0x7) as u8;
    let vsew = ((observed_vtype >> 3) & 0x7) as u8;
    if vsew > 3 {
        return Err(format!(
            "vector destination group for '{name}' has unsupported VSEW encoding {vsew}"
        ));
    }
    let sew_bits = 1u32 << (u32::from(vsew) + 3);
    if sew_bits > u32::from(common_elen_bits) {
        return Err(format!(
            "vector destination group for '{name}' uses SEW={sew_bits} above the common ELEN={common_elen_bits}"
        ));
    }
    let (lmul_numerator, lmul_denominator) = match vlmul {
        0 => (1u32, 1u32),
        1 => (2, 1),
        2 => (4, 1),
        3 => (8, 1),
        5 => (1, 8),
        6 => (1, 4),
        7 => (1, 2),
        _ => {
            return Err(format!(
                "vector destination group for '{name}' has reserved VLMUL encoding {vlmul}"
            ));
        }
    };
    let vlmax = common_vlen_bits
        .checked_mul(lmul_numerator)
        .and_then(|bits| bits.checked_div(sew_bits.checked_mul(lmul_denominator)?));
    if vlmax.is_none_or(|vlmax| vlmax == 0) {
        return Err(format!(
            "vector destination group for '{name}' has VTYPE with zero VLMAX under VLEN={common_vlen_bits}"
        ));
    }
    let lmul_registers: u8 = match vlmul {
        0 => 1,
        1 => 2,
        2 => 4,
        3 => 8,
        5..=7 => 1,
        _ => {
            return Err(format!(
                "vector destination group for '{name}' has reserved VLMUL encoding {vlmul}"
            ));
        }
    };
    let group_registers = if operation.contains("red")
        || vector_mask_result_family(operation)
        || operation.starts_with("vmv") && operation.contains('r')
        || name.split('.').nth(1) == Some("s")
    {
        [
            ("vmv1r", 1u8),
            ("vmv2r", 2u8),
            ("vmv4r", 4u8),
            ("vmv8r", 8u8),
        ]
        .iter()
        .find_map(|(prefix, count)| operation.starts_with(prefix).then_some(*count))
        .unwrap_or(1)
    } else if operation.starts_with("vqmacc") || operation.starts_with("vqmadd") {
        return Err(format!(
            "quad-widening vector destination group for '{name}' is not modeled"
        ));
    } else if operation.starts_with("vw") || operation.starts_with("vfw") {
        if matches!(vlmul, 5..=7) {
            1
        } else {
            lmul_registers.checked_mul(2).ok_or_else(|| {
                format!("widening vector destination group for '{name}' overflows")
            })?
        }
    } else {
        lmul_registers
    };
    if group_registers == 0 || group_registers > 8 || !group_registers.is_power_of_two() {
        return Err(format!(
            "vector destination group for '{name}' has unsupported register count {group_registers}"
        ));
    }
    let mut registers = std::collections::BTreeSet::new();
    for base in destinations {
        if u16::from(base) % u16::from(group_registers) != 0
            || u16::from(base) + u16::from(group_registers) > 32
        {
            return Err(format!(
                "vector destination v{base} for '{name}' violates its {group_registers}-register group alignment or range"
            ));
        }
        for member in base..base + group_registers {
            registers.insert(member);
        }
    }
    Ok(Some(registers))
}
