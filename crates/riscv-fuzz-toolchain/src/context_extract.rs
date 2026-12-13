use std::collections::{BTreeMap, HashMap};

use regex::Regex;
use riscv_fuzz_plugin_api::context::{
    MemoryContext, MemoryContextEntry, MemoryValueWidth, RegisterContext, RegisterContextEntry,
};
use riscv_fuzz_plugin_api::{ISABase, MemoryObservationRegions, canonicalize_register_name};
use riscv_instruction::{RegisterBank, RiscvInstruction, RuntimeMemoryBase, RuntimeOperandAccess};
use riscv_instruction_types::InstructionSequenceHints;
use thiserror::Error;

/// Regex construction failures while extracting instruction contexts.
#[derive(Debug, Error)]
pub enum RegexError {
    #[error("failed to compile regex pattern '{pattern}': {source}")]
    CompilationFailed {
        pattern: String,
        #[source]
        source: regex::Error,
    },
}

/// Failures while deriving register/memory context from an instruction.
#[derive(Debug, Error)]
pub enum ContextExtractionError {
    #[error(transparent)]
    Regex(#[from] RegexError),

    #[error("failed to parse memory offset '{text}': {source}")]
    OffsetParseError {
        text: String,
        #[source]
        source: std::num::ParseIntError,
    },

    #[error("memory base register {name} value 0x{value:x} does not fit a 64-bit address")]
    MemoryBaseValueOutOfRange { name: String, value: u128 },
}

pub fn extract_register_context(
    instruction: &RiscvInstruction,
    registers: &HashMap<String, u128>,
) -> Result<Option<RegisterContext>, ContextExtractionError> {
    let mut reg_names = instruction
        .register_operands()
        .into_iter()
        .map(|operand| {
            runtime_register_name(operand.register.bank, operand.register.physical_number)
        })
        .collect::<Vec<_>>();
    for memory_operand in instruction.memory_operands() {
        if let Some(RuntimeMemoryBase::Register(register)) = memory_operand.fixed_base {
            reg_names.push(runtime_register_name(
                register.bank,
                register.physical_number,
            ));
        }
    }
    // Both compressed SP materializers have an implicit fixed x2 source and
    // therefore do not expose that operand through RuntimeOperandAccess. Keep
    // the incoming SP in the context so the diff layer can validate the exact
    // XLEN-wrapped adjustment before canonicalizing provider-local stack bases.
    // This is a typed catalog hint, not a register-range exemption.
    if matches!(
        instruction.sequence_catalog_instruction_name(),
        Some("c.addi16sp" | "c.addi4spn")
    ) {
        reg_names.push("x2".to_string());
    }
    reg_names.sort();
    reg_names.dedup();

    if reg_names.is_empty() {
        return Ok(None);
    }

    let mut entries = Vec::new();
    for reg in reg_names {
        if let Some(&value) = registers.get(&reg) {
            entries.push(RegisterContextEntry { name: reg, value });
        }
    }

    if entries.is_empty() {
        Ok(None)
    } else {
        Ok(Some(RegisterContext { entries }))
    }
}

pub fn extract_memory_context(
    instruction: &RiscvInstruction,
    offset_hint: Option<i64>,
    registers_before: &HashMap<String, u128>,
    memory_before: &BTreeMap<u64, u8>,
    isa_base: ISABase,
    program_mem_range: (u64, u64),
) -> Result<Option<MemoryContext>, ContextExtractionError> {
    let Ok(regions) = MemoryObservationRegions::for_program_memory(program_mem_range) else {
        // Preserve the compatibility wrapper's historical behavior for a
        // reversed program range: it simply has no observable memory.
        return Ok(None);
    };
    extract_memory_context_with_regions(
        instruction,
        offset_hint,
        registers_before,
        memory_before,
        isa_base,
        &regions,
    )
}

pub fn extract_memory_context_with_regions(
    instruction: &RiscvInstruction,
    offset_hint: Option<i64>,
    registers_before: &HashMap<String, u128>,
    memory_before: &BTreeMap<u64, u8>,
    isa_base: ISABase,
    regions: &MemoryObservationRegions,
) -> Result<Option<MemoryContext>, ContextExtractionError> {
    let Some(memory_operand) = instruction.memory_operands().into_iter().next() else {
        return Ok(None);
    };

    let base_name = if let Some(base_register) = memory_operand.base_register.as_ref() {
        runtime_register_name(
            base_register.register.bank,
            base_register.register.physical_number,
        )
    } else if let Some(RuntimeMemoryBase::Register(register)) = memory_operand.fixed_base {
        runtime_register_name(register.bank, register.physical_number)
    } else {
        return Ok(None);
    };

    let base_val = if let Some(val) = registers_before.get(&base_name) {
        u64::try_from(*val).map_err(|_| ContextExtractionError::MemoryBaseValueOutOfRange {
            name: base_name.clone(),
            value: *val,
        })?
    } else {
        return Ok(None);
    };

    let offset = offset_hint.or(memory_operand.offset_value).unwrap_or(0);

    let effective_addr = if offset >= 0 {
        let Some(address) = base_val.checked_add(offset as u64) else {
            return Ok(None);
        };
        address
    } else {
        let Some(address) = base_val.checked_sub(offset.unsigned_abs()) else {
            return Ok(None);
        };
        address
    };

    let Some(base_region) = regions.region_containing_absolute_address(base_val) else {
        return Ok(None);
    };
    let Some(effective_region) = regions.region_containing_absolute_address(effective_addr) else {
        return Ok(None);
    };
    // A base in one named object must not be allowed to reach into an adjacent
    // canonical object by arithmetic. Such a cross-object access has no
    // declared observation contract.
    if base_region.name() != effective_region.name() {
        return Ok(None);
    }

    let Some(normalized_base) = effective_region.canonicalize_address(effective_addr) else {
        return Ok(None);
    };
    let Some(base_offset) = base_region.canonicalize_address(base_val) else {
        return Ok(None);
    };
    let max_offset = effective_region.canonical_range().1;

    let mut entries = Vec::new();

    fn gather_width(
        width: usize,
        normalized_base: u64,
        max_offset: u64,
        memory_before: &BTreeMap<u64, u8>,
        kind: MemoryValueWidth,
    ) -> Option<MemoryContextEntry> {
        if width == 0 {
            return None;
        }

        let mut collected = Vec::with_capacity(width);
        for i in 0..width {
            let addr = normalized_base.checked_add(i as u64)?;
            if addr > max_offset {
                return None;
            }
            let byte = *memory_before.get(&addr)?;
            collected.push((byte, addr));
        }

        let mut value = 0u64;
        for (idx, (byte, _)) in collected.iter().enumerate() {
            value |= (*byte as u64) << (idx * 8);
        }

        let addresses = collected.into_iter().map(|(_, addr)| addr).collect();

        Some(MemoryContextEntry {
            width: kind,
            addresses,
            value,
        })
    }

    if let Some(entry) = gather_width(
        1,
        normalized_base,
        max_offset,
        memory_before,
        MemoryValueWidth::Byte,
    ) {
        entries.push(entry);
    }

    if let Some(entry) = gather_width(
        2,
        normalized_base,
        max_offset,
        memory_before,
        MemoryValueWidth::Half,
    ) {
        entries.push(entry);
    }

    if let Some(entry) = gather_width(
        4,
        normalized_base,
        max_offset,
        memory_before,
        MemoryValueWidth::Word,
    ) {
        entries.push(entry);
    }

    if isa_base == ISABase::Rv64
        && let Some(entry) = gather_width(
            8,
            normalized_base,
            max_offset,
            memory_before,
            MemoryValueWidth::Dword,
        )
    {
        entries.push(entry);
    }

    if entries.is_empty() {
        Ok(None)
    } else {
        Ok(Some(MemoryContext {
            base_register: base_name,
            base_offset,
            entries,
        }))
    }
}

fn get_reg_pattern() -> Result<Regex, ContextExtractionError> {
    Regex::new(r"\b([xf]\d+|zero|ra|sp|gp|tp|t[0-6]|s(?:[0-9]|1[01])|a[0-7]|fp)\b")
        .map_err(|source| RegexError::CompilationFailed {
            pattern: r"\b([xf]\d+|zero|ra|sp|gp|tp|t[0-6]|s(?:[0-9]|1[01])|a[0-7]|fp)\b"
                .to_string(),
            source,
        })
        .map_err(ContextExtractionError::from)
}

fn normalize_register_name(name: &str) -> String {
    canonicalize_register_name(name).unwrap_or_else(|| name.to_string())
}

/// Canonical physical register name (`x12`, `f3`, `v7`) for a register bank and
/// physical number, matching how the diff harness canonicalizes register names.
pub fn runtime_register_name(bank: RegisterBank, physical_number: u8) -> String {
    match bank {
        RegisterBank::Integer => format!("x{}", physical_number),
        RegisterBank::FloatingPoint => format!("f{}", physical_number),
        RegisterBank::Vector => format!("v{}", physical_number),
    }
}

pub fn extract_registers_from_instruction(
    instruction: &str,
) -> Result<Vec<String>, ContextExtractionError> {
    let reg_pattern = get_reg_pattern()?;

    let mut registers = Vec::new();
    for cap in reg_pattern.captures_iter(instruction) {
        if let Some(reg) = cap.get(1) {
            let reg_name = normalize_register_name(reg.as_str());
            if !registers.contains(&reg_name) {
                registers.push(reg_name);
            }
        }
    }

    Ok(registers)
}

