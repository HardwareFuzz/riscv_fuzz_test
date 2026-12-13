use riscv_fuzz_plugin_api::{ISABase, IsaExtensions};
use riscv_instruction::{
    RiscvInstruction,
    fragments::FragmentProgramRequest,
    march_util::{
        InstructionBase, InstructionMetadataLookup, expand_enabled_rv32_extension_names,
        expand_enabled_rv64_extension_names,
    },
};
use riscv_instruction_types::{
    AsmDecodeWithContext, FLen, InstructionSequence, IsaDecodeContext, IsaProfile,
    PseudoInstruction, XLen,
};
use std::collections::BTreeSet;

pub fn validate_instruction_extension_requirements(
    instructions: &[InstructionSequence<RiscvInstruction>],
    extensions: &IsaExtensions,
    isa_base: ISABase,
) -> Result<(), String> {
    let allowed = normalized_extension_names(extensions);

    for sequence in instructions {
        let Some(metadata) = sequence.instruction.instruction_metadata() else {
            continue;
        };
        if !metadata.is_supported_by_extensions(&allowed, instruction_base(isa_base)) {
            return Err(format!(
                "generated target `{}` belongs to `{}` and requires {:?} for {isa_base:?}, but the explicit extension set is {:?}",
                metadata.mnemonic(),
                metadata.extension_name(),
                metadata.required_extensions_for(instruction_base(isa_base)),
                allowed,
            ));
        }
    }
    Ok(())
}

/// Canonical, sorted names of the exact persisted execution ISA selection.
///
/// This deliberately keeps aggregate and modular selections distinct. The
/// instruction-support check may recognize architectural aliases, but those
/// aliases cannot change which configuration a persisted manifest certifies.
pub fn normalized_extension_names(extensions: &IsaExtensions) -> BTreeSet<String> {
    match extensions {
        IsaExtensions::Rv32(values) => expand_enabled_rv32_extension_names(values),
        IsaExtensions::Rv64(values) => expand_enabled_rv64_extension_names(values),
    }
}

/// Validate every setup, target and observation instruction in execution order.
///
/// Unlike the legacy target-only check, this also validates typed helper
/// widths, known pseudo expansions and dormant code-version artifacts. Real
/// instructions must retain the selected RV32/RV64 identity and have catalog
/// metadata. Architectural aggregate aliases use the same support helper as
/// fragment admission; platform and observation requirements remain separate.
pub fn validate_complete_instruction_extension_requirements(
    sequences: &[InstructionSequence<RiscvInstruction>],
    extensions: &IsaExtensions,
    isa_base: ISABase,
) -> Result<(), String> {
    if extensions.isa_base() != isa_base {
        return Err(format!(
            "execution ISA extension base {:?} differs from the instruction stream base {isa_base:?}",
            extensions.isa_base(),
        ));
    }
    let xlen = match isa_base {
        ISABase::Rv32 => XLen::X32,
        ISABase::Rv64 => XLen::X64,
    };
    // Use the library's architectural support rules without manufacturing a
    // platform, PMA or fragment-shape capability for this instruction stream.
    let mut support = FragmentProgramRequest::dual_hart(xlen, 0);
    support.enabled_extensions = normalized_extension_names(extensions);
    let flen = if support.enabled_extensions.contains("Q") {
        Some(FLen::F128)
    } else if support.enabled_extensions.contains("D") {
        Some(FLen::F64)
    } else if support.enabled_extensions.contains("F") {
        Some(FLen::F32)
    } else {
        None
    };
    let profile = IsaProfile::new(xlen, flen);

    for (slot, sequence) in sequences.iter().enumerate() {
        for (phase, instructions) in [
            ("pre", sequence.pre_instructions.as_slice()),
            ("target", std::slice::from_ref(&sequence.instruction)),
            ("post", sequence.post_instructions.as_slice()),
        ] {
            for (ordinal, instruction) in instructions.iter().enumerate() {
                validate_complete_instruction(instruction, &support, profile, isa_base)
                    .map_err(|details| format!("sequence {slot} {phase}[{ordinal}]: {details}"))?;
            }
        }
    }
    Ok(())
}

fn validate_complete_instruction(
    instruction: &RiscvInstruction,
    support: &FragmentProgramRequest,
    profile: IsaProfile,
    isa_base: ISABase,
) -> Result<(), String> {
    let pseudo = match instruction {
        RiscvInstruction::RV32(_) if isa_base == ISABase::Rv32 => None,
        RiscvInstruction::RV64(_) if isa_base == ISABase::Rv64 => None,
        RiscvInstruction::Pseudo(pseudo) => Some(pseudo),
        _ => {
            return Err(format!(
                "instruction `{}` retains a different XLEN identity from {isa_base:?}",
                instruction.canonical_mnemonic(),
            ));
        }
    };
    let Some(pseudo) = pseudo else {
        let metadata = instruction.instruction_metadata().ok_or_else(|| {
            format!(
                "executable instruction `{}` has no catalog metadata",
                instruction.canonical_mnemonic(),
            )
        })?;
        return require_supported_mnemonic(metadata.mnemonic(), support, isa_base);
    };
    pseudo
        .validate_for_profile(profile)
        .map_err(|error| error.to_string())?;

    match pseudo {
        // These typed entries emit labels, data, comments or assembler state,
        // rather than an architectural instruction. Code artifacts below are
        // different: their embedded executable words still need admission.
        PseudoInstruction::Label { name }
        | PseudoInstruction::SymbolAddress { symbol: name, .. } => {
            validate_assembly_symbol_text(name)
        }
        PseudoInstruction::OptionPush
        | PseudoInstruction::OptionPop
        | PseudoInstruction::OptionRvc
        | PseudoInstruction::OptionNoRvc
        | PseudoInstruction::OptionNoRelax
        | PseudoInstruction::Align { .. }
        | PseudoInstruction::ZeroFill { .. }
        | PseudoInstruction::PushSyncDataSection
        | PseudoInstruction::PushJvtSection
        | PseudoInstruction::PopSection
        | PseudoInstruction::MultihartExecutionProgressBound { .. }
        | PseudoInstruction::LiteralBytes { .. } => Ok(()),
        PseudoInstruction::FragmentCodeArtifact {
            symbol,
            instructions,
        } => {
            validate_assembly_symbol_text(symbol)?;
            let context = match isa_base {
                ISABase::Rv32 => IsaDecodeContext::RV32,
                ISABase::Rv64 => IsaDecodeContext::RV64,
            };
            if instructions.is_empty() {
                return Err(format!("code artifact `{symbol}` has no instructions"));
            }
            for (index, text) in instructions.iter().enumerate() {
                let decoded = RiscvInstruction::decode_asm_with_context(text, context)
                    .map_err(|error| format!("code artifact `{symbol}` word {index}: {error}"))?;
                if matches!(decoded, RiscvInstruction::Pseudo(_)) || decoded.to_string() != *text {
                    return Err(format!(
                        "code artifact `{symbol}` word {index} must be one canonical real ISA instruction",
                    ));
                }
                validate_complete_instruction(&decoded, support, profile, isa_base).map_err(
                    |details| format!("code artifact `{symbol}` word {index}: {details}"),
                )?;
            }
            Ok(())
        }
        PseudoInstruction::LoadAddress { .. }
        | PseudoInstruction::LoadImmediate { .. }
        | PseudoInstruction::Move { .. }
        | PseudoInstruction::Nop => require_supported_mnemonic("addi", support, isa_base),
        PseudoInstruction::LoadLabelAddress { label, .. } => {
            validate_assembly_symbol_text(label)?;
            require_supported_mnemonic("auipc", support, isa_base)?;
            require_supported_mnemonic("addi", support, isa_base)
        }
        PseudoInstruction::BranchNotZero { label, .. }
        | PseudoInstruction::BranchNotEqual { label, .. } => {
            validate_assembly_symbol_text(label)?;
            require_supported_mnemonic("bne", support, isa_base)
        }
        PseudoInstruction::ConditionalBranch {
            mnemonic, label, ..
        } => {
            validate_assembly_symbol_text(label)?;
            require_supported_mnemonic(mnemonic, support, isa_base)
        }
        PseudoInstruction::Jump { label } => {
            validate_assembly_symbol_text(label)?;
            require_supported_mnemonic("jal", support, isa_base)
        }
        PseudoInstruction::JumpRegister { .. } | PseudoInstruction::Return => {
            require_supported_mnemonic("jalr", support, isa_base)
        }
        PseudoInstruction::Call { symbol } | PseudoInstruction::Tail { symbol } => {
            validate_assembly_symbol_text(symbol)?;
            require_supported_mnemonic("auipc", support, isa_base)?;
            require_supported_mnemonic("jalr", support, isa_base)
        }
        PseudoInstruction::ReadFflags { .. } => {
            require_supported_mnemonic("csrrs", support, isa_base)
        }
    }
}

fn require_supported_mnemonic(
    mnemonic: &str,
    support: &FragmentProgramRequest,
    isa_base: ISABase,
) -> Result<(), String> {
    let metadata = riscv_instruction::march_util::lookup_instruction_metadata(mnemonic)
        .ok_or_else(|| format!("executable instruction `{mnemonic}` has no catalog metadata"))?;
    if !support.supports_instruction(metadata.mnemonic()) {
        return Err(format!(
            "instruction `{}` belongs to `{}` and requires {:?} for {isa_base:?}, but the persisted extension set is {:?}",
            metadata.mnemonic(),
            metadata.primary_extension_for(instruction_base(isa_base)),
            metadata.required_extensions_for(instruction_base(isa_base)),
            support.enabled_extensions,
        ));
    }
    Ok(())
}

fn validate_assembly_symbol_text(symbol: &str) -> Result<(), String> {
    let mut bytes = symbol.bytes();
    if !bytes
        .next()
        .is_some_and(|byte| byte.is_ascii_alphabetic() || matches!(byte, b'_' | b'.' | b'$'))
        || !bytes.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'$'))
    {
        return Err("symbolic helper must contain one ASCII assembler symbol identifier".into());
    }
    Ok(())
}

fn instruction_base(isa_base: ISABase) -> InstructionBase {
    match isa_base {
        ISABase::Rv32 => InstructionBase::RV32,
        ISABase::Rv64 => InstructionBase::RV64,
    }
}

