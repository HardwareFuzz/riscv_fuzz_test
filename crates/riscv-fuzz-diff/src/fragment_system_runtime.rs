//! Runtime evidence for optional fixed-VA, code-version and expected-trap
//! fragments. The existing handler and executor remain authoritative; this
//! adapter checks actual input state, retirement bytes and architectural writes.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use riscv_fuzz_plugin_api::{
    ArchitecturalMemoryAddressDomain, AsmInstructionExecution, ExecutionOutput,
    canonicalize_register_name,
};
use riscv_fuzz_testcase_engine::testcase::GeneratedTestCase;
use riscv_instruction::RuntimeOperandAccess;
use riscv_instruction::fragments::{
    FragmentProgramRequest, FragmentRandomization, FragmentSystemProfile,
};
use riscv_instruction_types::{
    FragmentInstanceRecord, FragmentPlanRecord, RegisterBank, RuntimeOperandUsage,
};

use super::fragment_physical::{
    PhysicalS19TrapHandlerBaseline, PhysicalSite, ProviderPhysicalManifest,
};
use super::fragment_runtime::{
    FragmentDynamicCodeProviderBindingEvidence, FragmentDynamicCodeSlotRuntimeEvidence,
    FRAGMENT_POLL_PROTOCOL_FAULT, RAW_REGISTER_MISMATCH, RegisterObservation,
    ordinary_register_frame,
};
use super::types::DiffAnalysisError;

fn fault(message: impl Into<String>) -> DiffAnalysisError {
    DiffAnalysisError::ComparisonEvidence {
        details: format!(
            "{FRAGMENT_POLL_PROTOCOL_FAULT}: system fragment: {}",
            message.into()
        ),
    }
}
fn mismatch(message: impl Into<String>) -> DiffAnalysisError {
    DiffAnalysisError::ComparisonEvidence {
        details: format!(
            "{RAW_REGISTER_MISMATCH}: system fragment: {}",
            message.into()
        ),
    }
}

type Site = (u32, usize);
type DynamicCodeSiteKey = (u64, u32, usize, usize);

#[derive(Debug, Clone)]
struct DynamicCodeSlotDescriptor {
    scenario: String,
    installation_hart: u32,
    execution_hart: u32,
    artifact_symbol: String,
    call_source_ordinal: usize,
    instruction_index: usize,
    installation_source_ordinal: usize,
    mnemonic: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct SystemTestRuntimeEvidence {
    pub(crate) emitted_instruction_count: usize,
    pub(crate) normally_retired_instruction_count: usize,
    pub(crate) not_normally_retired_instruction_count: usize,
    pub(crate) unknown_instruction_count: usize,
    pub(crate) complete_effect_observation_instruction_count: usize,
    pub(crate) unknown_effect_observation_instruction_count: usize,
    pub(crate) observed_gpr_write_event_count: usize,
    pub(crate) dynamic_code_slots: Vec<FragmentDynamicCodeSlotRuntimeEvidence>,
    pub(crate) s19_trap_csr_baselines: Vec<S19TrapCsrProviderEvidence>,
    pub(crate) s19_trap_csr_baseline_complete: Option<bool>,
    pub(crate) runtime_exercised: Option<bool>,
    pub(crate) evidence_limitation: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct S19TrapCsrProviderEvidence {
    pub(crate) provider: String,
    pub(crate) hart_id: u32,
    pub(crate) final_elf_fingerprint: String,
    pub(crate) handler_entry_pc: u64,
    pub(crate) handler_mret_pc: u64,
    pub(crate) mepc_entry_read_pc: u64,
    pub(crate) mepc_entry_read_encoding: u32,
    pub(crate) observed_mepc_fault_value: u64,
    pub(crate) mcause_entry_read_pc: u64,
    pub(crate) mcause_entry_read_encoding: u32,
    pub(crate) observed_mcause_fault_value: u64,
    pub(crate) mtval_entry_read_pc: u64,
    pub(crate) mtval_entry_read_encoding: u32,
    pub(crate) observed_mtval_fault_value: u64,
    pub(crate) mepc_write_pc: u64,
    pub(crate) mepc_write_encoding: u32,
    pub(crate) observed_mepc_resume_value: u64,
    pub(crate) mcause_zero_write_pc: u64,
    pub(crate) mcause_zero_write_encoding: u32,
    pub(crate) observed_mcause_baseline_value: u64,
    pub(crate) mtval_zero_write_pc: u64,
    pub(crate) mtval_zero_write_encoding: u32,
    pub(crate) observed_mtval_baseline_value: u64,
    pub(crate) done_mepc_value_from_write_history: u64,
    pub(crate) done_mcause_value_from_write_history: u64,
    pub(crate) done_mtval_value_from_write_history: u64,
    pub(crate) no_trap_csr_writes_after_handler_through_done: bool,
}

struct Evidence<'a> {
    rows: BTreeMap<Site, Vec<(usize, &'a AsmInstructionExecution)>>,
    /// Actual GPR pre-state at source sites that need address/trap evidence.
    before: BTreeMap<Site, BTreeMap<u8, u128>>,
}

fn source_site(
    record: &FragmentPlanRecord,
    fragment: &FragmentInstanceRecord,
    hart: u32,
    local: usize,
    physical: &ProviderPhysicalManifest,
) -> Result<usize, DiffAnalysisError> {
    let index = hart as usize;
    let start = *fragment
        .start_ordinals
        .get(index)
        .ok_or_else(|| fault("system record has no hart start"))?;
    let count = *fragment
        .traceable_instructions
        .get(index)
        .ok_or_else(|| fault("system record has no hart length"))?;
    if hart >= record.hart_count || local >= count {
        return Err(fault("system ordinal escapes its instance"));
    }
    let init = physical
        .harts
        .get(&hart)
        .ok_or_else(|| fault("system hart has no linked program"))?
        .iter()
        .find(|(_, site)| site.instance_id.is_some())
        .map(|(ordinal, _)| *ordinal)
        .ok_or_else(|| fault("system hart has no fragment entry"))?;
    init.checked_add(start)
        .and_then(|base| base.checked_add(local))
        .ok_or_else(|| fault("system ordinal overflow"))
}

fn dynamic_code_slot_descriptors(
    record: &FragmentPlanRecord,
) -> Result<BTreeMap<DynamicCodeSiteKey, DynamicCodeSlotDescriptor>, DiffAnalysisError> {
    let mut slots = BTreeMap::new();
    for fragment in &record.fragments {
        let scenario = match fragment.variant.as_str() {
            "code-version-publish" => "S17",
            "leaf-pte-publish" => "S18",
            "expected-page-fault" => "S19",
            _ => continue,
        };
        let Some(system) = &fragment.system else {
            continue;
        };
        for version in &system.code_versions {
            if version.mode != riscv_instruction_types::FragmentCodeVersionMode::Random {
                continue;
            }
            for call in &version.calls {
                if call.hart_id != version.execution_hart {
                    return Err(fault("random code-version call names the wrong execution hart"));
                }
                for instruction_index in 0..version.random_alu_instruction_count {
                    let installation_source_ordinal = *version
                        .installation_ordinals
                        .get(instruction_index)
                        .ok_or_else(|| {
                            fault("random code-version ALU site has no installation source ordinal")
                        })?;
                    let mnemonic = version
                        .instructions
                        .get(instruction_index)
                        .and_then(|source| source.split_whitespace().next())
                        .filter(|mnemonic| !mnemonic.is_empty())
                        .ok_or_else(|| fault("random code-version ALU source is malformed"))?
                        .to_string();
                    let key = (
                        fragment.instance_id,
                        version.version,
                        call.call_ordinal,
                        instruction_index,
                    );
                    let descriptor = DynamicCodeSlotDescriptor {
                        scenario: scenario.to_string(),
                        installation_hart: version.installation_hart,
                        execution_hart: version.execution_hart,
                        artifact_symbol: version.artifact_symbol.clone(),
                        call_source_ordinal: call.call_ordinal,
                        instruction_index,
                        installation_source_ordinal,
                        mnemonic,
                    };
                    if slots.insert(key, descriptor).is_some() {
                        return Err(fault(
                            "multiple random code-version calls alias one dynamic ALU slot identity",
                        ));
                    }
                }
            }
        }
    }
    Ok(slots)
}

fn gather<'a>(output: &'a ExecutionOutput, interesting: &BTreeSet<Site>) -> Evidence<'a> {
    let mut rows: BTreeMap<Site, Vec<(usize, &'a AsmInstructionExecution)>> = BTreeMap::new();
    let mut before = BTreeMap::new();
    for (&hart, stream) in &output.per_hart {
        let mut registers = BTreeMap::from([(0u8, 0u128)]);
        for (order, row) in stream.instructions.iter().enumerate() {
            if let Some(id) = row.trace_inst_id {
                let key = (hart, id.local_index);
                rows.entry(key).or_default().push((order, row));
                if interesting.contains(&key) {
                    before.entry(key).or_insert_with(|| registers.clone());
                }
            }
            for write in &row.register_writes {
                if let Some(register) = canonicalize_register_name(&write.name)
                    .and_then(|name| name.strip_prefix('x')?.parse::<u8>().ok())
                {
                    if register != 0 {
                        registers.insert(register, write.value);
                    }
                }
            }
        }
    }
    Evidence { rows, before }
}

fn one<'a>(
    evidence: &'a Evidence<'a>,
    hart: u32,
    site: usize,
) -> Result<(usize, &'a AsmInstructionExecution), DiffAnalysisError> {
    let rows = evidence
        .rows
        .get(&(hart, site))
        .ok_or_else(|| fault(format!("hart {hart} system site {site} has no retirement")))?;
    let [row] = rows.as_slice() else {
        return Err(fault(format!(
            "hart {hart} system site {site} is not exactly one machine instruction"
        )));
    };
    Ok(*row)
}

fn trap_csr_name(name: &str) -> Option<&'static str> {
    let lower = name.trim().to_ascii_lowercase();
    let suffix = lower.rsplit('_').next().unwrap_or(lower.as_str());
    match suffix {
        "mepc" | "c341" | "0x341" => Some("mepc"),
        "mcause" | "c342" | "0x342" => Some("mcause"),
        "mtval" | "c343" | "0x343" => Some("mtval"),
        _ => None,
    }
}

fn attest_s19_trap_csr_baseline(
    record: &FragmentPlanRecord,
    fragment: &FragmentInstanceRecord,
    trap: &riscv_instruction_types::FragmentExpectedTrapRecord,
    provider: &str,
    evidence: &Evidence<'_>,
    output: &ExecutionOutput,
    manifest: &ProviderPhysicalManifest,
) -> Result<S19TrapCsrProviderEvidence, DiffAnalysisError> {
    let bindings = manifest
        .s19_trap_handler_baselines
        .iter()
        .filter(|binding| {
            binding.instance_id == fragment.instance_id && binding.hart_id == trap.hart_id
        })
        .collect::<Vec<&PhysicalS19TrapHandlerBaseline>>();
    let [binding] = bindings.as_slice() else {
        return Err(fault(format!(
            "{provider}: S19 has no unique final-ELF trap-handler baseline binding for instance {} hart {}",
            fragment.instance_id, trap.hart_id
        )));
    };
    if manifest.final_elf.fingerprint.is_empty()
        || binding.instructions.is_empty()
        || binding.instructions.first().is_none_or(|instruction| {
            instruction.pc != binding.entry_pc
        })
        || binding.instructions.last().is_none_or(|instruction| {
            instruction.pc != binding.mret.pc
        })
    {
        return Err(fault(format!(
            "{provider}: S19 final-ELF trap-handler binding is incomplete"
        )));
    }

    let fault_site = source_site(record, fragment, trap.hart_id, trap.instruction_ordinal, manifest)?;
    let resume_site = source_site(record, fragment, trap.hart_id, trap.resume_ordinal, manifest)?;
    let (fault_order, fault_row) = one(evidence, trap.hart_id, fault_site)?;
    let (resume_order, _resume_row) = one(evidence, trap.hart_id, resume_site)?;
    let fault_instruction = linked(manifest, trap.hart_id, fault_site)?
        .instructions
        .first()
        .ok_or_else(|| fault("S19 expected-fault instruction has no final-ELF machine binding"))?;
    let resume_instruction = linked(manifest, trap.hart_id, resume_site)?
        .instructions
        .first()
        .ok_or_else(|| fault("S19 resume instruction has no final-ELF machine binding"))?;
    if fault_instruction.length_bytes != trap.instruction_bytes
        || fault_instruction.pc.checked_add(u64::from(trap.instruction_bytes))
            != Some(resume_instruction.pc)
        || resume_order <= fault_order
    {
        return Err(fault(format!(
            "{provider}: S19 final-ELF fault and resume PCs do not match the sealed four-byte continuation"
        )));
    }
    let seal = fragment
        .seals
        .get(trap.hart_id as usize)
        .ok_or_else(|| fault("S19 expected-trap hart has no seal"))?;
    let final_ordinal = seal
        .end
        .checked_sub(1)
        .ok_or_else(|| fault("S19 sealed stream has no DONE boundary"))?;
    let done_site = source_site(record, fragment, trap.hart_id, final_ordinal, manifest)?;
    let (done_order, done_row) = one(evidence, trap.hart_id, done_site)?;
    if done_order < resume_order || !done_row.exceptions.is_empty() {
        return Err(fault(format!(
            "{provider}: S19 hart {} did not reach its sealed DONE boundary after handler return",
            trap.hart_id
        )));
    }

    let stream = &output
        .per_hart
        .get(&trap.hart_id)
        .ok_or_else(|| fault(format!("{provider}: S19 trap hart is missing from raw output")))?
        .instructions;
    let handler_rows = stream
        .iter()
        .enumerate()
        .take(resume_order)
        .skip(fault_order + 1)
        .collect::<Vec<_>>();
    let physical_by_pc = binding
        .instructions
        .iter()
        .map(|instruction| (instruction.pc, instruction))
        .collect::<BTreeMap<_, _>>();
    if handler_rows.is_empty()
        || handler_rows
            .first()
            .is_none_or(|(_, row)| row.pc != binding.entry_pc)
        || handler_rows
            .last()
            .is_none_or(|(_, row)| row.pc != binding.mret.pc)
    {
        return Err(fault(format!(
            "{provider}: S19 runtime handler path does not enter the final-ELF vector at its symbol and leave through the bound mret"
        )));
    }
    for (_, row) in &handler_rows {
        if row.trace_inst_id.is_some() || !row.exceptions.is_empty() {
            return Err(fault(format!(
                "{provider}: S19 trap handler entered a testcase source site or trapped again"
            )));
        }
        let physical = physical_by_pc.get(&row.pc).ok_or_else(|| {
            fault(format!(
                "{provider}: S19 handler PC 0x{:x} is absent from the final-ELF handler binding",
                row.pc
            ))
        })?;
        let observed_instruction = row.instruction.to_string();
        let linked_instruction = physical.instruction.to_string();
        if observed_instruction.trim() != linked_instruction.trim()
            || row.machine_encoding.is_some_and(|encoding| {
                !encoding.is_well_formed()
                    || encoding.word != physical.encoding
                    || encoding.size_bytes != physical.length_bytes
            })
        {
            return Err(fault(format!(
                "{provider}: S19 runtime handler instruction at 0x{:x} differs from its final-ELF encoding/decoding",
                row.pc
            )));
        }
    }

    let fault_entry_cause = fault_row
        .exceptions
        .first()
        .ok_or_else(|| fault("S19 fault row has no expected exception event"))?;
    if fault_entry_cause.code != trap.cause || fault_entry_cause.tval != Some(trap.tval) {
        return Err(fault(format!(
            "{provider}: S19 trap-entry report does not match its sealed cause and mtval"
        )));
    }
    let expected_entry_reads = [
        (
            &binding.mepc_entry_read,
            u64::try_from(fault_instruction.pc)
                .map_err(|_| fault("S19 fault PC exceeds the supported CSR value width"))?,
        ),
        (
            &binding.mcause_entry_read,
            fault_entry_cause.code,
        ),
        (&binding.mtval_entry_read, trap.tval),
    ];
    let mut observed_entry_values = BTreeMap::new();
    for (read_site, expected_value) in expected_entry_reads {
        let read_rows = handler_rows
            .iter()
            .filter(|(_, row)| row.pc == read_site.pc)
            .collect::<Vec<_>>();
        let [(_, read_row)] = read_rows.as_slice() else {
            return Err(fault(format!(
                "{provider}: S19 handler did not execute final-ELF CSR read at 0x{:x} exactly once",
                read_site.pc
            )));
        };
        let destination = ((read_site.encoding >> 7) & 0x1f) as u8;
        let destination_name = format!("x{destination}");
        let values = read_row
            .register_writes
            .iter()
            .filter(|write| {
                canonicalize_register_name(&write.name).as_deref()
                    == Some(destination_name.as_str())
            })
            .map(|write| write.value)
            .collect::<Vec<_>>();
        let [observed] = values.as_slice() else {
            return Err(fault(format!(
                "{provider}: S19 handler CSR read at 0x{:x} has no unique raw GPR destination writeback for {destination_name}",
                read_site.pc
            )));
        };
        let observed = u64::try_from(*observed)
            .map_err(|_| fault("S19 handler CSR readback exceeds the supported value width"))?;
        if observed != expected_value {
            return Err(fault(format!(
                "{provider}: S19 handler CSR readback at 0x{:x} returned 0x{observed:x}, expected fault-entry value 0x{expected_value:x}",
                read_site.pc
            )));
        }
        observed_entry_values.insert(read_site.pc, observed);
    }

    let expected_handler_writes = [
        (
            "mepc",
            binding.mepc_resume_write.pc,
            u128::from(resume_instruction.pc),
        ),
        ("mcause", binding.mcause_zero_write.pc, 0),
        ("mtval", binding.mtval_zero_write.pc, 0),
    ];
    for (csr, expected_pc, expected_value) in expected_handler_writes {
        let values = handler_rows
            .iter()
            .flat_map(|(_, row)| {
                row.register_writes.iter().filter_map(move |write| {
                    (trap_csr_name(&write.name) == Some(csr))
                        .then_some((row.pc, write.value))
                })
            })
            .collect::<Vec<_>>();
        if values.as_slice() != [(expected_pc, expected_value)] {
            return Err(fault(format!(
                "{provider}: S19 raw handler trace does not show exactly one {csr} baseline write at final-ELF PC 0x{expected_pc:x} with value 0x{expected_value:x}"
            )));
        }
    }

    let mut later_trap_csr_writes = Vec::new();
    for (_, row) in stream
        .iter()
        .enumerate()
        .take(done_order + 1)
        .skip(resume_order)
    {
        later_trap_csr_writes.extend(row.register_writes.iter().filter_map(|write| {
            trap_csr_name(&write.name).map(|csr| (row.pc, csr.to_string(), write.value))
        }));
    }
    if !later_trap_csr_writes.is_empty() {
        return Err(fault(format!(
            "{provider}: S19 wrote a trap CSR after recovery and before DONE: {later_trap_csr_writes:?}"
        )));
    }

    Ok(S19TrapCsrProviderEvidence {
        provider: provider.to_string(),
        hart_id: trap.hart_id,
        final_elf_fingerprint: manifest.final_elf.fingerprint.clone(),
        handler_entry_pc: binding.entry_pc,
        handler_mret_pc: binding.mret.pc,
        mepc_entry_read_pc: binding.mepc_entry_read.pc,
        mepc_entry_read_encoding: binding.mepc_entry_read.encoding,
        observed_mepc_fault_value: observed_entry_values[&binding.mepc_entry_read.pc],
        mcause_entry_read_pc: binding.mcause_entry_read.pc,
        mcause_entry_read_encoding: binding.mcause_entry_read.encoding,
        observed_mcause_fault_value: observed_entry_values[&binding.mcause_entry_read.pc],
        mtval_entry_read_pc: binding.mtval_entry_read.pc,
        mtval_entry_read_encoding: binding.mtval_entry_read.encoding,
        observed_mtval_fault_value: observed_entry_values[&binding.mtval_entry_read.pc],
        mepc_write_pc: binding.mepc_resume_write.pc,
        mepc_write_encoding: binding.mepc_resume_write.encoding,
        observed_mepc_resume_value: resume_instruction.pc,
        mcause_zero_write_pc: binding.mcause_zero_write.pc,
        mcause_zero_write_encoding: binding.mcause_zero_write.encoding,
        observed_mcause_baseline_value: 0,
        mtval_zero_write_pc: binding.mtval_zero_write.pc,
        mtval_zero_write_encoding: binding.mtval_zero_write.encoding,
        observed_mtval_baseline_value: 0,
        done_mepc_value_from_write_history: resume_instruction.pc,
        done_mcause_value_from_write_history: 0,
        done_mtval_value_from_write_history: 0,
        no_trap_csr_writes_after_handler_through_done: true,
    })
}

fn linked<'a>(
    physical: &'a ProviderPhysicalManifest,
    hart: u32,
    site: usize,
) -> Result<&'a PhysicalSite, DiffAnalysisError> {
    physical
        .harts
        .get(&hart)
        .and_then(|sites| sites.get(&site))
        .ok_or_else(|| fault("system site lacks physical source identity"))
}

fn register_before(
    evidence: &Evidence<'_>,
    hart: u32,
    site: usize,
    register: u8,
) -> Result<u64, DiffAnalysisError> {
    let value = evidence
        .before
        .get(&(hart, site))
        .and_then(|state| state.get(&register))
        .copied()
        .ok_or_else(|| {
            fault(format!(
                "hart {hart} site {site} has no actual pre-state for x{register}"
            ))
        })?;
    u64::try_from(value).map_err(|_| fault("system address/pre-state exceeds RV64"))
}

fn byte_write(
    row: &AsmInstructionExecution,
    address: u64,
    expected: &[u8],
) -> Result<(), DiffAnalysisError> {
    let mut writes = row
        .memory_writes
        .iter()
        .map(|write| (write.addr, write.value))
        .collect::<Vec<_>>();
    writes.sort_unstable();
    let reference = expected
        .iter()
        .enumerate()
        .map(|(index, byte)| {
            address
                .checked_add(index as u64)
                .map(|address| (address, *byte))
                .ok_or_else(|| fault("system byte address overflow"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if writes != reference {
        return Err(fault(
            "system install/restoration write differs in address, byte mask or data",
        ));
    }
    Ok(())
}

fn collected_data_address(
    profile: &FragmentSystemProfile,
    domain: ArchitecturalMemoryAddressDomain,
    offset: u64,
) -> Result<u64, DiffAnalysisError> {
    let base = match domain {
        ArchitecturalMemoryAddressDomain::Virtual => profile.data_virtual_address,
        ArchitecturalMemoryAddressDomain::Physical => profile.data_physical_address,
    };
    base.checked_add(offset)
        .ok_or_else(|| fault("system memory-domain address overflow"))
}

fn assert_fence(
    physical: &ProviderPhysicalManifest,
    hart: u32,
    site: usize,
    expected: &str,
) -> Result<(), DiffAnalysisError> {
    let linked = linked(physical, hart, site)?;
    if linked.instructions.len() != 1 || linked.instructions[0].instruction.to_string() != expected
    {
        return Err(fault(
            "system synchronization instruction lost its exact typed operands",
        ));
    }
    Ok(())
}

fn assert_runtime_final_elf_retirement(
    physical: &ProviderPhysicalManifest,
    hart: u32,
    site: usize,
    row: &AsmInstructionExecution,
) -> Result<(), DiffAnalysisError> {
    let source = linked(physical, hart, site)?;
    let [machine] = source.instructions.as_slice() else {
        return Err(fault(
            "system restoration does not map to exactly one final-ELF machine instruction",
        ));
    };
    let observed = row.machine_encoding.ok_or_else(|| {
        fault("system restoration retirement lacks observed final-ELF machine bits")
    })?;
    if row.pc != machine.pc
        || !observed.is_well_formed()
        || observed.word != machine.encoding
        || observed.size_bytes != machine.length_bytes
        || (row.instruction != source.source && row.instruction != machine.instruction)
    {
        return Err(fault(
            "system restoration retirement differs from its exact final-ELF PC, encoding or instruction identity",
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct RestoredObjectWord {
    owner_hart: u32,
    start: u64,
    end: u64,
    restore_site: usize,
    restore_order: usize,
}

fn validate_no_post_restore_environment_writes(
    record: &FragmentPlanRecord,
    fragment: &FragmentInstanceRecord,
    output: &ExecutionOutput,
    physical: &ProviderPhysicalManifest,
    restored_words: &[RestoredObjectWord],
) -> Result<(), DiffAnalysisError> {
    for hart in 0..record.hart_count {
        let stream = output
            .per_hart
            .get(&hart)
            .ok_or_else(|| fault("restoration hart trace is missing"))?;
        let instance_orders = stream
            .instructions
            .iter()
            .enumerate()
            .filter_map(|(order, row)| {
                let id = row.trace_inst_id?;
                physical
                    .harts
                    .get(&hart)?
                    .get(&id.local_index)
                    .filter(|site| site.instance_id == Some(fragment.instance_id))
                    .map(|_| order)
            })
            .collect::<Vec<_>>();
        let first_instance_order = instance_orders
            .iter()
            .copied()
            .min()
            .ok_or_else(|| fault("system fragment has no runtime rows"))?;
        let last_instance_order = instance_orders
            .iter()
            .copied()
            .max()
            .ok_or_else(|| fault("system fragment has no runtime rows to DONE"))?;
        for word in restored_words {
            for (order, row) in stream
                .instructions
                .iter()
                .enumerate()
                .take(last_instance_order + 1)
            {
                let source_belongs_to_fragment = row.trace_inst_id.is_some_and(|id| {
                    physical
                        .harts
                        .get(&hart)
                        .and_then(|sites| sites.get(&id.local_index))
                        .is_some_and(|site| site.instance_id == Some(fragment.instance_id))
                });
                // Unmapped handler/dynamic rows between this fragment's
                // source sites are in its runtime interval as well. The
                // generic sealed trace checker separately rejects any such
                // row that cannot be assigned to a declared window.
                let unmapped_inside_fragment = row.trace_inst_id.is_none()
                    && order >= first_instance_order
                    && order <= last_instance_order;
                if !source_belongs_to_fragment && !unmapped_inside_fragment {
                    continue;
                }
                let overlaps = row.memory_writes.iter().any(|write| {
                    write.addr >= word.start && write.addr < word.end
                });
                if !overlaps {
                    continue;
                }
                let is_the_restore = hart == word.owner_hart
                    && order == word.restore_order
                    && row.trace_inst_id.is_some_and(|id| id.local_index == word.restore_site);
                if !is_the_restore
                    && (hart != word.owner_hart || order > word.restore_order)
                {
                    return Err(fault(
                        "a system environment byte is written by a non-owner or after its baseline restore before DONE",
                    ));
                }
            }
        }
    }
    Ok(())
}

fn is_system_state_control_effect(instruction: &str) -> bool {
    let mnemonic = instruction
        .split(|character: char| character.is_whitespace() || character == ',')
        .find(|token| !token.is_empty())
        .unwrap_or_default()
        .to_ascii_lowercase();
    mnemonic.starts_with("csr")
        || mnemonic.starts_with("hfence.")
        || matches!(
            mnemonic.as_str(),
            "mret" | "sret" | "dret" | "sfence.vma" | "sfence.inval.ir" | "fence.i"
        )
}

fn validate_no_post_restore_system_state_effects(
    record: &FragmentPlanRecord,
    fragment: &FragmentInstanceRecord,
    system: &riscv_instruction_types::FragmentSystemRecord,
    evidence: &Evidence<'_>,
    output: &ExecutionOutput,
    physical: &ProviderPhysicalManifest,
) -> Result<(), DiffAnalysisError> {
    for hart in 0..record.hart_count {
        let last_restore = system
            .restoration
            .iter()
            .filter(|restore| restore.hart_id == hart)
            .map(|restore| restore.instruction_ordinal)
            .max()
            .ok_or_else(|| fault("system hart has no required restoration before DONE"))?;
        let seal = fragment
            .seals
            .get(hart as usize)
            .ok_or_else(|| fault("system state suffix has no hart seal"))?;
        if last_restore >= seal.body_end || seal.body_end > seal.end {
            return Err(fault(
                "system restoration does not precede the sealed DONE suffix",
            ));
        }
        for local in last_restore + 1..seal.end {
            let site = source_site(record, fragment, hart, local, physical)?;
            for machine in &linked(physical, hart, site)?.instructions {
                if is_system_state_control_effect(&machine.instruction.to_string()) {
                    return Err(fault(
                        "final ELF contains a privilege, CSR, translation-fence or instruction-visibility effect after system restoration",
                    ));
                }
            }
        }

        let restore_site = source_site(record, fragment, hart, last_restore, physical)?;
        let (restore_order, _) = one(evidence, hart, restore_site)?;
        let stream = output
            .per_hart
            .get(&hart)
            .ok_or_else(|| fault("system state suffix trace is missing"))?;
        let last_instance_order = stream
            .instructions
            .iter()
            .enumerate()
            .filter_map(|(order, row)| {
                let id = row.trace_inst_id?;
                physical
                    .harts
                    .get(&hart)?
                    .get(&id.local_index)
                    .filter(|site| site.instance_id == Some(fragment.instance_id))
                    .map(|_| order)
            })
            .max()
            .ok_or_else(|| fault("system state suffix has no runtime rows through DONE"))?;
        if restore_order >= last_instance_order {
            return Err(fault(
                "system restoration has no normally retired runtime suffix through DONE",
            ));
        }
        if stream
            .instructions
            .iter()
            .enumerate()
            .take(last_instance_order + 1)
            .skip(restore_order + 1)
            .any(|(_, row)| is_system_state_control_effect(&row.instruction.to_string()))
        {
            return Err(fault(
                "runtime trace contains a privilege, CSR, translation-fence or instruction-visibility effect after restoration and before DONE",
            ));
        }
    }
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
struct SystemFrame {
    instruction: String,
    pc: u64,
    registers: Vec<(String, RegisterObservation)>,
    memory: Vec<(u64, u8)>,
    exceptions: Vec<(u64, Option<u64>)>,
}

fn frame(
    testcase: &GeneratedTestCase,
    provider: &str,
    row: &AsmInstructionExecution,
) -> Result<SystemFrame, DiffAnalysisError> {
    // A handler save is an architectural store even when it saves TEMP. Its
    // register writes also remain visible, so this frame grants no TEMP waiver.
    let registers =
        ordinary_register_frame(testcase, provider, &row.register_writes, &BTreeSet::new())?;
    let mut memory = row
        .memory_writes
        .iter()
        .map(|write| (write.addr, write.value))
        .collect::<Vec<_>>();
    memory.sort_unstable();
    Ok(SystemFrame {
        instruction: row.instruction.to_string(),
        pc: row.pc,
        registers,
        memory,
        exceptions: row
            .exceptions
            .iter()
            .map(|cause| (cause.code, cause.tval))
            .collect(),
    })
}

/// Compare handler and dynamic slot events independently for each hart. There
/// is no cross-hart commit-order requirement and no manufactured source site.
pub(crate) fn validate_system_fragments(
    testcase: &GeneratedTestCase,
    impl_order: &[String],
    outputs: &HashMap<String, ExecutionOutput>,
    physical: &BTreeMap<String, ProviderPhysicalManifest>,
) -> Result<BTreeMap<u64, SystemTestRuntimeEvidence>, DiffAnalysisError> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_contract())
    else {
        return Ok(BTreeMap::new());
    };
    if record
        .fragments
        .iter()
        .all(|fragment| fragment.system.is_none())
    {
        return Ok(BTreeMap::new());
    }
    let has_s19 = record.fragments.iter().any(|fragment| {
        fragment.kind == riscv_instruction_types::FragmentKind::OrderedShared
            && fragment.variant == "expected-page-fault"
    });
    let request: FragmentProgramRequest = serde_json::from_str(&record.generator_request)
        .map_err(|error| fault(error.to_string()))?;
    let randomized_s19 = has_s19
        && request.randomization == FragmentRandomization::On
        && request.body_length_range.max > 0;
    let profile = request
        .execution_profile
        .system
        .as_ref()
        .ok_or_else(|| fault("system fragment has no fixed execution profile"))?;
    let contract = testcase
        .config
        .fragment_provider_contract
        .as_ref()
        .ok_or_else(|| fault("system fragment has no bound provider evidence"))?;
    if randomized_s19
        && (!profile.trap_csr_baseline_observable
            || !contract.common_complete_trap_csr_write_events
            || !contract.common_complete_trap_csr_readback_events
            || !contract.common_trap_handler_recovery_baseline
            || !contract.s19_trap_csr_capability.positive_budget_capable)
    {
        return Err(fault(
            "positive-budget randomized S19 lacks the provider-intersection trap-CSR baseline capability",
        ));
    }
    let mut baseline: BTreeMap<(u64, u32, String), (String, Vec<SystemFrame>)> = BTreeMap::new();
    let mut validated_slot_evidence: Option<BTreeMap<u64, SystemTestRuntimeEvidence>> = None;
    let expected_dynamic_slots = dynamic_code_slot_descriptors(record)?;
    let mut dynamic_slot_evidence =
        BTreeMap::<DynamicCodeSiteKey, FragmentDynamicCodeSlotRuntimeEvidence>::new();
    for provider in impl_order {
        let provider_evidence = contract.providers.get(provider).ok_or_else(|| {
            fault(format!("{provider}: system provider capability evidence is missing"))
        })?;
        if randomized_s19
            && (!provider_evidence.complete_trap_csr_write_events
                || !provider_evidence.complete_trap_csr_readback_events
                || !provider_evidence.trap_handler_establishes_recovery_baseline)
        {
            return Err(fault(format!(
                "{provider}: S19 requires complete raw trap-CSR events and a declared recovery-baseline handler"
            )));
        }
        let facts = contract
            .providers
            .get(provider)
            .and_then(|provider| provider.system_environment.as_ref())
            .ok_or_else(|| {
                fault(format!(
                    "{provider}: system collector/environment facts are unknown"
                ))
            })?;
        let provided_profile: FragmentSystemProfile =
            serde_json::from_str(&facts.profile_json).map_err(|error| fault(error.to_string()))?;
        if &provided_profile != profile
            || !facts.complete_architectural_effects
            || !facts.handler_effects_visible
            || !facts.environment_restore
        {
            return Err(fault(format!(
                "{provider}: actual fixed system environment differs from its sealed request"
            )));
        }
        let memory_domain = facts.architectural_memory_address_domain.ok_or_else(|| {
            fault(format!(
                "{provider}: architectural memory address domain is unknown"
            ))
        })?;
        let output = outputs
            .get(provider)
            .ok_or_else(|| fault("system fragment raw output is missing"))?;
        let manifest = physical
            .get(provider)
            .ok_or_else(|| fault("system fragment linked manifest is missing"))?;
        if manifest.final_elf.fingerprint.is_empty() {
            return Err(fault(format!(
                "{provider}: final ELF has no identity for dynamic code-slot binding"
            )));
        }
        let mut final_elf_artifact_pcs = BTreeMap::<u64, String>::new();
        for (symbol, artifact) in &manifest.code_artifacts {
            for instruction in artifact {
                if let Some(previous) = final_elf_artifact_pcs.insert(instruction.pc, symbol.clone()) {
                    return Err(fault(format!(
                        "{provider}: final-ELF code artifact symbol `{previous}` duplicates or aliases PC 0x{:x} with `{symbol}`",
                        instruction.pc
                    )));
                }
            }
        }
        if manifest.data_base != profile.data_virtual_address {
            return Err(fault(format!(
                "{provider}: independently linked data VA differs from the platform-established mapping"
            )));
        }
        let mut interesting = BTreeSet::new();
        for fragment in &record.fragments {
            let Some(system) = &fragment.system else {
                continue;
            };
            for access in &system.access_bindings {
                interesting.insert((
                    access.hart_id,
                    source_site(
                        record,
                        fragment,
                        access.hart_id,
                        access.instruction_ordinal,
                        manifest,
                    )?,
                ));
            }
            for trap in &system.expected_traps {
                interesting.insert((
                    trap.hart_id,
                    source_site(
                        record,
                        fragment,
                        trap.hart_id,
                        trap.instruction_ordinal,
                        manifest,
                    )?,
                ));
                if randomized_s19
                    && fragment.kind == riscv_instruction_types::FragmentKind::OrderedShared
                    && fragment.variant == "expected-page-fault"
                {
                    let seal = fragment
                        .seals
                        .get(trap.hart_id as usize)
                        .ok_or_else(|| fault("S19 trap hart has no sealed DONE boundary"))?;
                    let last = seal
                        .end
                        .checked_sub(1)
                        .ok_or_else(|| fault("S19 trap hart has an empty sealed stream"))?;
                    interesting.insert((
                        trap.hart_id,
                        source_site(record, fragment, trap.hart_id, last, manifest)?,
                    ));
                }
                interesting.insert((
                    trap.hart_id,
                    source_site(
                        record,
                        fragment,
                        trap.hart_id,
                        trap.resume_ordinal,
                        manifest,
                    )?,
                ));
                if let Some(producer_ordinal) = trap.value_producer_ordinal {
                    interesting.insert((
                        trap.hart_id,
                        source_site(
                            record,
                            fragment,
                            trap.hart_id,
                            producer_ordinal,
                            manifest,
                        )?,
                    ));
                }
            }
            for version in &system.code_versions {
                for call in &version.calls {
                    interesting.insert((
                        call.hart_id,
                        source_site(record, fragment, call.hart_id, call.call_ordinal, manifest)?,
                    ));
                }
            }
        }
        let evidence = gather(output, &interesting);
        let mut legal_dynamic_rows = BTreeSet::new();
        let mut provider_slot_evidence = BTreeMap::<u64, SystemTestRuntimeEvidence>::new();
        let mut provider_dynamic_slots =
            BTreeMap::<DynamicCodeSiteKey, FragmentDynamicCodeProviderBindingEvidence>::new();
        for fragment in &record.fragments {
            let Some(system) = &fragment.system else {
                continue;
            };
            provider_slot_evidence
                .entry(fragment.instance_id)
                .or_insert_with(|| SystemTestRuntimeEvidence {
                    evidence_limitation: "no randomized installed-code instructions were emitted".into(),
                    runtime_exercised: Some(false),
                    ..SystemTestRuntimeEvidence::default()
                });
            for access in &system.access_bindings {
                let site = source_site(
                    record,
                    fragment,
                    access.hart_id,
                    access.instruction_ordinal,
                    manifest,
                )?;
                let (_, row) = one(&evidence, access.hart_id, site)?;
                let instruction = &linked(manifest, access.hart_id, site)?.source;
                let memory = instruction.memory_operands();
                let [operand] = memory.as_slice() else {
                    return Err(fault("system scalar access lost its single memory operand"));
                };
                let base = operand
                    .base_register
                    .as_ref()
                    .filter(|base| base.register.bank == RegisterBank::Integer)
                    .ok_or_else(|| fault("system scalar access has no integer base"))?;
                let value = register_before(
                    &evidence,
                    access.hart_id,
                    site,
                    base.register.physical_number,
                )?;
                if operand.effective_address_from_base_value(value) != Some(access.virtual_address)
                {
                    return Err(fault(format!(
                        "{provider}: system access used an actual VA other than its declared mapping"
                    )));
                }
                if !row.memory_writes.is_empty() {
                    let addresses = row
                        .memory_writes
                        .iter()
                        .map(|write| write.addr)
                        .collect::<BTreeSet<_>>();
                    let actual_base = match memory_domain {
                        ArchitecturalMemoryAddressDomain::Virtual => access.virtual_address,
                        ArchitecturalMemoryAddressDomain::Physical => {
                            collected_data_address(profile, memory_domain, access.byte_offset)?
                        }
                    };
                    let expected = (0..u64::from(access.width_bytes))
                        .map(|offset| actual_base.checked_add(offset))
                        .collect::<Option<BTreeSet<_>>>()
                        .ok_or_else(|| fault("system access VA overflow"))?;
                    if addresses != expected || row.memory_writes.len() != expected.len() {
                        return Err(fault(
                            "system access architectural write address/mask differs from actual VA",
                        ));
                    }
                }
            }
            for trap in &system.expected_traps {
                if !facts.expected_trap_trace {
                    return Err(fault(
                        "provider has no exact expected-trap/handler retirement evidence",
                    ));
                }
                let site = source_site(
                    record,
                    fragment,
                    trap.hart_id,
                    trap.instruction_ordinal,
                    manifest,
                )?;
                let resume = source_site(
                    record,
                    fragment,
                    trap.hart_id,
                    trap.resume_ordinal,
                    manifest,
                )?;
                let (fault_order, fault_row) = one(&evidence, trap.hart_id, site)?;
                let (resume_order, _) = one(&evidence, trap.hart_id, resume)?;
                let expected = match request.xlen {
                    riscv_instruction_types::XLen::X32 => u64::from(trap.old_value as u32),
                    riscv_instruction_types::XLen::X64 => trap.old_value as u64,
                };
                if register_before(&evidence, trap.hart_id, site, trap.destination_register)?
                    != expected
                    || register_before(&evidence, trap.hart_id, resume, trap.destination_register)?
                        != expected
                    || resume_order <= fault_order + 1
                {
                    return Err(fault(
                        "expected exception lacks preserved old destination or actual handler interval",
                    ));
                }
                if let Some(producer_ordinal) = trap.value_producer_ordinal {
                    if producer_ordinal.checked_add(1) != Some(trap.instruction_ordinal) {
                        return Err(fault(
                            "S19 fault-value producer is not the source instruction immediately before the expected fault",
                        ));
                    }
                    let producer_site = source_site(
                        record,
                        fragment,
                        trap.hart_id,
                        producer_ordinal,
                        manifest,
                    )?;
                    let (producer_order, producer_row) =
                        one(&evidence, trap.hart_id, producer_site)?;
                    let producer_source = linked(manifest, trap.hart_id, producer_site)?;
                    let [producer_machine] = producer_source.instructions.as_slice() else {
                        return Err(fault(
                            "S19 fault-value producer does not resolve to one final-ELF machine instruction",
                        ));
                    };
                    let mnemonic = producer_machine
                        .instruction
                        .to_string()
                        .split_whitespace()
                        .next()
                        .unwrap_or_default()
                        .to_ascii_lowercase();
                    let operands = producer_machine.instruction.register_operands();
                    let destinations = operands
                        .iter()
                        .filter(|operand| operand.usage == RuntimeOperandUsage::Destination)
                        .filter(|operand| operand.register.bank == RegisterBank::Integer)
                        .map(|operand| operand.register.physical_number)
                        .collect::<BTreeSet<_>>();
                    let sources = operands
                        .iter()
                        .filter(|operand| operand.usage == RuntimeOperandUsage::Source)
                        .filter(|operand| operand.register.bank == RegisterBank::Integer)
                        .map(|operand| operand.register.physical_number)
                        .collect::<BTreeSet<_>>();
                    let machine_encoding = producer_row.machine_encoding.ok_or_else(|| {
                        fault("S19 producer retirement lacks observed final-ELF machine bits")
                    })?;
                    let observed_destination = format!("x{}", trap.destination_register);
                    let observed_instruction = producer_row.instruction.to_string();
                    let observed_writes = producer_row
                        .register_writes
                        .iter()
                        .filter_map(|write| {
                            canonicalize_register_name(&write.name)
                                .map(|name| (name, write.value))
                        })
                        .collect::<Vec<_>>();
                    if producer_order.checked_add(1) != Some(fault_order)
                        || producer_row.pc != producer_machine.pc
                        || (observed_instruction != producer_source.source.to_string()
                            && observed_instruction != producer_machine.instruction.to_string())
                        || !machine_encoding.is_well_formed()
                        || machine_encoding.word != producer_machine.encoding
                        || machine_encoding.size_bytes != producer_machine.length_bytes
                        || !matches!(mnemonic.as_str(), "addi" | "ori" | "xori")
                        || producer_machine.instruction.memory_operands().len() != 0
                        || destinations != BTreeSet::from([trap.destination_register])
                        || sources != BTreeSet::from([0])
                        || producer_row.exceptions.len() != 0
                        || !producer_row.memory_writes.is_empty()
                        || observed_writes.len() != 1
                        || observed_writes[0].0 != observed_destination
                        || observed_writes[0].1 != u128::from(expected)
                        || fault_row.register_writes.iter().any(|write| {
                            canonicalize_register_name(&write.name).as_deref()
                                == Some(observed_destination.as_str())
                        })
                    {
                        return Err(fault(
                            "S19 final-ELF producer retirement does not establish the exact preserved old destination value",
                        ));
                    }
                }
                let stream = &output
                    .per_hart
                    .get(&trap.hart_id)
                    .ok_or_else(|| fault("expected exception hart is missing"))?
                    .instructions;
                let mut frames = Vec::new();
                for (order, row) in stream
                    .iter()
                    .enumerate()
                    .take(resume_order)
                    .skip(fault_order + 1)
                {
                    if row.trace_inst_id.is_some() || !row.exceptions.is_empty() {
                        return Err(fault(
                            "handler interval entered another source site or trapped again",
                        ));
                    }
                    legal_dynamic_rows.insert((trap.hart_id, order));
                    frames.push(frame(testcase, provider, row)?);
                }
                compare_frames(
                    &mut baseline,
                    (
                        fragment.instance_id,
                        trap.hart_id,
                        format!("trap:{}", trap.instruction_ordinal),
                    ),
                    provider,
                    frames,
                )?;
                if randomized_s19
                    && fragment.kind == riscv_instruction_types::FragmentKind::OrderedShared
                    && fragment.variant == "expected-page-fault"
                {
                    let trap_csr_baseline = attest_s19_trap_csr_baseline(
                        record,
                        fragment,
                        trap,
                        provider,
                        &evidence,
                        output,
                        manifest,
                    )?;
                    let slot_evidence = provider_slot_evidence
                        .entry(fragment.instance_id)
                        .or_default();
                    slot_evidence
                        .s19_trap_csr_baselines
                        .push(trap_csr_baseline);
                    slot_evidence.s19_trap_csr_baseline_complete = Some(true);
                    slot_evidence.evidence_limitation =
                        "S19 final-ELF handler PCs/encodings, mepc resume write, mcause/mtval zero writes, and no-write-through-DONE history were checked from every provider raw trace".into();
                }
            }
            let mut restored_words = Vec::new();
            for restore in &system.restoration {
                let site = source_site(
                    record,
                    fragment,
                    restore.hart_id,
                    restore.instruction_ordinal,
                    manifest,
                )?;
                let (restore_order, row) = one(&evidence, restore.hart_id, site)?;
                let seal = fragment
                    .seals
                    .get(restore.hart_id as usize)
                    .ok_or_else(|| fault("restoration has no hart seal"))?;
                let source_role = fragment
                    .instruction_roles
                    .get(restore.hart_id as usize)
                    .and_then(|roles| roles.get(restore.instruction_ordinal));
                if restore.instruction_ordinal >= seal.body_end
                    || source_role
                        != Some(&riscv_instruction_types::FragmentInstructionRole::RequiredStep)
                    || linked(manifest, restore.hart_id, site)?.role
                        != Some(riscv_instruction_types::FragmentInstructionRole::RequiredStep)
                    || !row.exceptions.is_empty()
                {
                    return Err(fault("restoration did not complete before DONE"));
                }
                assert_runtime_final_elf_retirement(manifest, restore.hart_id, site, row)?;
                match restore.operation.as_str() {
                    "fence.i" => assert_fence(manifest, restore.hart_id, site, "fence.i")?,
                    "sfence.vma-all" => {
                        assert_fence(manifest, restore.hart_id, site, "sfence.vma x0, x0")?
                    }
                    "leaf-pte-baseline-store" | "parent-pte-baseline-store" => {
                        let offset = restore
                            .byte_offset
                            .ok_or_else(|| fault("PTE restoration has no address"))?;
                        let address = collected_data_address(
                            profile,
                            memory_domain,
                            offset,
                        )?;
                        byte_write(
                            row,
                            address,
                            &restore
                                .value
                                .ok_or_else(|| fault("PTE restoration has no full old encoding"))?
                                .to_le_bytes(),
                        )?;
                        restored_words.push(RestoredObjectWord {
                            owner_hart: restore.hart_id,
                            start: address,
                            end: address
                                .checked_add(8)
                                .ok_or_else(|| fault("PTE restore range overflow"))?,
                            restore_site: site,
                            restore_order,
                        });
                    }
                    "code-baseline-store" => {
                        let baseline_versions = system
                            .code_versions
                            .iter()
                            .filter(|version| version.restores_baseline)
                            .collect::<Vec<_>>();
                        let [baseline] = baseline_versions.as_slice() else {
                            return Err(fault("code restore has no unique baseline version"));
                        };
                        let index = baseline
                            .installation_ordinals
                            .iter()
                            .position(|ordinal| *ordinal == restore.instruction_ordinal)
                            .ok_or_else(|| {
                                fault("code baseline restoration is absent from its install map")
                            })?;
                        let start = index
                            .checked_mul(4)
                            .ok_or_else(|| fault("code baseline restore index overflow"))?;
                        let expected = baseline
                            .bytes
                            .get(start..start + 4)
                            .ok_or_else(|| fault("code baseline restore escapes its artifact"))?;
                        let offset = restore
                            .byte_offset
                            .ok_or_else(|| fault("code restoration has no byte offset"))?;
                        let address = collected_data_address(profile, memory_domain, offset)?;
                        byte_write(row, address, expected)?;
                        restored_words.push(RestoredObjectWord {
                            owner_hart: restore.hart_id,
                            start: address,
                            end: address
                                .checked_add(4)
                                .ok_or_else(|| fault("code restore range overflow"))?,
                            restore_site: site,
                            restore_order,
                        });
                    }
                    _ => return Err(fault("unknown environment restoration operation")),
                }
            }
            validate_no_post_restore_environment_writes(
                record,
                fragment,
                output,
                manifest,
                &restored_words,
            )?;
            validate_no_post_restore_system_state_effects(
                record,
                fragment,
                system,
                &evidence,
                output,
                manifest,
            )?;
            for version in &system.code_versions {
                if !facts.dynamic_code_retirement {
                    return Err(fault(
                        "provider does not expose actual dynamic code retirement bytes",
                    ));
                }
                let artifact = manifest
                    .code_artifacts
                    .get(&version.artifact_symbol)
                    .ok_or_else(|| {
                        fault("code version lacks independently linked typed artifact")
                    })?;
                let verified_artifacts = manifest
                    .elf_verification
                    .linked_code_artifacts
                    .iter()
                    .filter(|linked| linked.artifact_symbol == version.artifact_symbol)
                    .collect::<Vec<_>>();
                let [verified_artifact] = verified_artifacts.as_slice() else {
                    return Err(fault(
                        "code version does not resolve to exactly one final-ELF artifact symbol",
                    ));
                };
                if artifact.is_empty()
                    || verified_artifact.start_pc != artifact[0].pc
                    || verified_artifact.machine_sites.len() != artifact.len()
                    || artifact.iter().zip(&verified_artifact.machine_sites).any(
                        |(physical, verified)| {
                            physical.pc != verified.pc
                                || physical.encoding != verified.encoding
                                || physical.length_bytes != verified.byte_len
                        },
                    )
                {
                    return Err(fault(
                        "provider final-ELF symbol/PC/encoding manifest disagrees with the dynamic code artifact map",
                    ));
                }
                let slot = manifest
                    .data_base
                    .checked_add(version.slot_offset)
                    .ok_or_else(|| fault("code slot address overflow"))?;
                let physical_versions = manifest
                    .code_versions
                    .iter()
                    .filter(|physical| {
                        physical.instance_id == fragment.instance_id
                            && physical.version == version.version
                    })
                    .collect::<Vec<_>>();
                let [physical_version] = physical_versions.as_slice() else {
                    return Err(fault(
                        "code version has missing or duplicate provider-specific runtime-slot binding",
                    ));
                };
                if physical_version.execution_hart != version.execution_hart
                    || physical_version.artifact_symbol != version.artifact_symbol
                    || physical_version.slot_pc != slot
                    || physical_version.instructions.len() != artifact.len()
                    || physical_version
                        .instructions
                        .iter()
                        .zip(artifact)
                        .enumerate()
                        .any(|(index, (runtime, linked))| {
                            runtime.pc != slot + index as u64 * 4
                                || runtime.encoding != linked.encoding
                                || runtime.instruction != linked.instruction
                        })
                {
                    return Err(fault(
                        "provider dynamic slot does not match its version, installer image, artifact symbol and linked runtime PCs",
                    ));
                }
                if version.mode == riscv_instruction_types::FragmentCodeVersionMode::Random {
                    if version.random_alu_instruction_count != 0 {
                        let slot_evidence = provider_slot_evidence
                            .entry(fragment.instance_id)
                            .or_default();
                        slot_evidence.runtime_exercised = Some(false);
                        slot_evidence.evidence_limitation = "random installed-code body is emitted; dynamic retirement is being bound to the active artifact".into();
                    }
                }
                if artifact.len() != version.installation_ordinals.len() {
                    return Err(fault(
                        "code version lacks one full word store per artifact instruction",
                    ));
                }
                for (index, &local) in version.installation_ordinals.iter().enumerate() {
                    let site =
                        source_site(record, fragment, version.installation_hart, local, manifest)?;
                    let (_, row) = one(&evidence, version.installation_hart, site)?;
                    byte_write(
                        row,
                        collected_data_address(
                            profile,
                            memory_domain,
                            version
                                .slot_offset
                                .checked_add(index as u64 * 4)
                                .ok_or_else(|| fault("code slot store overflow"))?,
                        )?,
                        &artifact[index].encoding.to_le_bytes(),
                    )?;
                }
                let fence_site = source_site(
                    record,
                    fragment,
                    version.execution_hart,
                    version.fence_i_ordinal,
                    manifest,
                )?;
                let (fence_order, _) = one(&evidence, version.execution_hart, fence_site)?;
                assert_fence(manifest, version.execution_hart, fence_site, "fence.i")?;
                for call in &version.calls {
                    if version.mode == riscv_instruction_types::FragmentCodeVersionMode::Random {
                        let slot_evidence = provider_slot_evidence
                            .entry(fragment.instance_id)
                            .or_default();
                        slot_evidence.emitted_instruction_count = slot_evidence
                            .emitted_instruction_count
                            .checked_add(version.random_alu_instruction_count)
                            .ok_or_else(|| {
                                fault("random installed-code dynamic-slot count overflow")
                            })?;
                    }
                    let call_site =
                        source_site(record, fragment, call.hart_id, call.call_ordinal, manifest)?;
                    let resume_site = source_site(
                        record,
                        fragment,
                        call.hart_id,
                        call.resume_ordinal,
                        manifest,
                    )?;
                    let (call_order, call_row) = one(&evidence, call.hart_id, call_site)?;
                    let (resume_order, resume_row) = one(&evidence, call.hart_id, resume_site)?;
                    let return_value = call_row
                        .register_writes
                        .iter()
                        .find(|write| {
                            canonicalize_register_name(&write.name)
                                == Some(format!("x{}", call.return_register))
                        })
                        .map(|write| write.value);
                    if call.hart_id != version.execution_hart
                        || fence_order >= call_order
                        || return_value != Some(u128::from(resume_row.pc))
                        || call_row.pc.checked_add(4) != Some(resume_row.pc)
                        || resume_order.checked_sub(call_order) != Some(artifact.len() + 1)
                    {
                        return Err(fault(
                            "dynamic call lost its local fence, exact link value or fixed return path",
                        ));
                    }
                    let call_instruction = &linked(manifest, call.hart_id, call_site)?.source;
                    let source = call_instruction
                        .register_operands()
                        .into_iter()
                        .find(|operand| {
                            operand.usage == RuntimeOperandUsage::Source
                                && operand.register.bank == RegisterBank::Integer
                        })
                        .ok_or_else(|| fault("code call has no exact address source"))?;
                    if register_before(
                        &evidence,
                        call.hart_id,
                        call_site,
                        source.register.physical_number,
                    )? != slot
                    {
                        return Err(fault(
                            "dynamic code call used the wrong actual slot address",
                        ));
                    }
                    let stream = &output
                        .per_hart
                        .get(&call.hart_id)
                        .ok_or_else(|| fault("code execution hart missing"))?
                        .instructions;
                    let mut frames = Vec::new();
                    for (index, expected) in artifact.iter().enumerate() {
                        let order = call_order
                            .checked_add(1 + index)
                            .ok_or_else(|| fault("dynamic code trace order overflow"))?;
                        let row = stream.get(order).ok_or_else(|| {
                            fault("dynamic code instruction is absent from the complete hart trace")
                        })?;
                        let runtime_pc = slot
                            .checked_add(index as u64 * 4)
                            .ok_or_else(|| fault("dynamic code runtime PC overflow"))?;
                        let encoding = row.machine_encoding.ok_or_else(|| {
                            fault("dynamic slot instruction lacks observed machine bytes")
                        })?;
                        if row.trace_inst_id.is_some()
                            || row.pc != runtime_pc
                            || !encoding.is_well_formed()
                            || encoding.word != expected.encoding
                            || encoding.size_bytes != expected.length_bytes
                            || !row.exceptions.is_empty()
                            || !row.memory_writes.is_empty()
                        {
                            return Err(fault(
                                "dynamic slot retirement differs from its active version, width, PC or fixed effects",
                            ));
                        }
                        let expected_registers = expected
                            .instruction
                            .register_operands()
                            .into_iter()
                            .filter(|operand| {
                                operand.usage == RuntimeOperandUsage::Destination
                                    && operand.register.physical_number != 0
                            })
                            .map(|operand| format!("x{}", operand.register.physical_number))
                            .collect::<BTreeSet<_>>();
                        let observed_registers = row
                            .register_writes
                            .iter()
                            .filter_map(|write| canonicalize_register_name(&write.name))
                            .collect::<Vec<_>>();
                        if observed_registers.len() != row.register_writes.len()
                            || observed_registers.len() != expected_registers.len()
                            || observed_registers.iter().collect::<BTreeSet<_>>()
                                != expected_registers.iter().collect::<BTreeSet<_>>()
                        {
                            return Err(fault(
                                "dynamic slot instruction has missing/extra architectural register writes",
                            ));
                        }
                        legal_dynamic_rows.insert((call.hart_id, order));
                        if version.mode == riscv_instruction_types::FragmentCodeVersionMode::Random
                            && index < version.random_alu_instruction_count
                        {
                            if expected_registers.len() != 1 || row.register_writes.len() != 1 {
                                return Err(fault(
                                    "random installed-code ALU slot lacks exactly one complete ordinary GPR destination event",
                                ));
                            }
                            let key = (
                                fragment.instance_id,
                                version.version,
                                call.call_ordinal,
                                index,
                            );
                            let descriptor = expected_dynamic_slots.get(&key).ok_or_else(|| {
                                fault("random installed-code instruction has no unique dynamic slot descriptor")
                            })?;
                            let installation_source_ordinal = version
                                .installation_ordinals
                                .get(index)
                                .copied()
                                .ok_or_else(|| {
                                    fault("dynamic code ALU instruction has no exact installer source ordinal")
                                })?;
                            let expected_mnemonic = expected
                                .instruction
                                .to_string()
                                .split_whitespace()
                                .next()
                                .unwrap_or_default()
                                .to_string();
                            if descriptor.installation_hart != version.installation_hart
                                || descriptor.execution_hart != call.hart_id
                                || descriptor.artifact_symbol != version.artifact_symbol
                                || descriptor.call_source_ordinal != call.call_ordinal
                                || descriptor.instruction_index != index
                                || descriptor.installation_source_ordinal
                                    != installation_source_ordinal
                                || descriptor.mnemonic != expected_mnemonic
                            {
                                return Err(fault(
                                    "dynamic ALU slot descriptor aliases a different version, installer, executor, artifact or instruction",
                                ));
                            }
                            let provider_binding = FragmentDynamicCodeProviderBindingEvidence {
                                provider: provider.clone(),
                                final_elf_fingerprint: manifest.final_elf.fingerprint.clone(),
                                artifact_symbol: version.artifact_symbol.clone(),
                                artifact_pc: expected.pc,
                                runtime_pc,
                                encoding: expected.encoding,
                                installation_hart: version.installation_hart,
                                installation_source_ordinal,
                                execution_hart: call.hart_id,
                                call_source_ordinal: call.call_ordinal,
                                normally_retired: true,
                                complete_gpr_write_observation: true,
                                observed_gpr_write_event_count: row.register_writes.len(),
                            };
                            if provider_dynamic_slots.insert(key, provider_binding).is_some() {
                                return Err(fault(
                                    "multiple dynamic trace rows alias one code-version ALU slot",
                                ));
                            }
                            let slot_evidence = provider_slot_evidence
                                .entry(fragment.instance_id)
                                .or_default();
                            slot_evidence.normally_retired_instruction_count = slot_evidence
                                .normally_retired_instruction_count
                                .checked_add(1)
                                .ok_or_else(|| {
                                    fault("random installed-code retirement count overflow")
                                })?;
                            slot_evidence.complete_effect_observation_instruction_count =
                                slot_evidence
                                    .complete_effect_observation_instruction_count
                                    .checked_add(1)
                                    .ok_or_else(|| {
                                        fault("dynamic write-observation count overflow")
                                    })?;
                            slot_evidence.observed_gpr_write_event_count = slot_evidence
                                .observed_gpr_write_event_count
                                .checked_add(row.register_writes.len())
                                .ok_or_else(|| fault("dynamic GPR write-event count overflow"))?;
                        }
                        let mut observed = frame(testcase, provider, row)?;
                        // The identity comes from observed bytes checked against
                        // the independent linked artifact. Placeholder text is
                        // never compared as if it were a typed executed opcode.
                        observed.instruction = expected.instruction.to_string();
                        frames.push(observed);
                    }
                    compare_frames(
                        &mut baseline,
                        (
                            fragment.instance_id,
                            call.hart_id,
                            format!("code:{}:{}", version.version, call.call_ordinal),
                        ),
                        provider,
                        frames,
                    )?;
                }
            }
        }
        let provider_dynamic_keys = provider_dynamic_slots.keys().copied().collect::<BTreeSet<_>>();
        let expected_dynamic_keys = expected_dynamic_slots.keys().copied().collect::<BTreeSet<_>>();
        if provider_dynamic_keys != expected_dynamic_keys {
            return Err(fault(format!(
                "{provider}: dynamic trace is missing, duplicating or aliasing a randomized installed-code ALU slot"
            )));
        }
        for (key, provider_binding) in provider_dynamic_slots {
            let descriptor = expected_dynamic_slots
                .get(&key)
                .ok_or_else(|| fault("provider produced an unplanned dynamic code slot"))?;
            let slot = dynamic_slot_evidence.entry(key).or_insert_with(|| {
                FragmentDynamicCodeSlotRuntimeEvidence {
                    logical_slot_id: format!(
                        "{}::instance-{}::v{}::h{}::call-{}::word-{}",
                        descriptor.scenario,
                        key.0,
                        key.1,
                        descriptor.execution_hart,
                        key.2,
                        key.3
                    ),
                    instance_id: key.0,
                    scenario: descriptor.scenario.clone(),
                    version: key.1,
                    randomization_planned: true,
                    randomization_emitted: true,
                    randomization_exercised: None,
                    installation_hart: descriptor.installation_hart,
                    execution_hart: descriptor.execution_hart,
                    artifact_symbol: descriptor.artifact_symbol.clone(),
                    call_source_ordinal: descriptor.call_source_ordinal,
                    instruction_index: descriptor.instruction_index,
                    installation_source_ordinal: Some(descriptor.installation_source_ordinal),
                    mnemonic: Some(descriptor.mnemonic.clone()),
                    provider_bindings: Vec::new(),
                    normally_retired_on_all_providers: None,
                    complete_gpr_write_observation_on_all_providers: None,
                    observed_gpr_write_event_count: None,
                    evidence_limitation: "dynamic slot is awaiting complete provider/hart evidence".into(),
                }
            });
            if slot
                .provider_bindings
                .iter()
                .any(|binding| binding.provider.as_str() == provider.as_str())
            {
                return Err(fault(format!(
                    "{provider}: duplicate provider binding for one randomized dynamic code slot"
                )));
            }
            slot.provider_bindings.push(provider_binding);
        }
        for slot_evidence in provider_slot_evidence.values_mut() {
            slot_evidence.not_normally_retired_instruction_count = 0;
            slot_evidence.unknown_instruction_count = 0;
            slot_evidence.unknown_effect_observation_instruction_count = 0;
            if slot_evidence.emitted_instruction_count == 0 {
                slot_evidence.runtime_exercised = Some(false);
                slot_evidence.complete_effect_observation_instruction_count = 0;
                slot_evidence.observed_gpr_write_event_count = 0;
                slot_evidence.evidence_limitation =
                    "no randomized installed-code instructions were emitted".into();
            } else {
                if slot_evidence.normally_retired_instruction_count
                    != slot_evidence.emitted_instruction_count
                    || slot_evidence.complete_effect_observation_instruction_count
                        != slot_evidence.emitted_instruction_count
                {
                    return Err(fault(format!(
                        "{provider}: randomized dynamic code slot lacks a one-to-one normal-retirement and complete GPR-write map"
                    )));
                }
                slot_evidence.runtime_exercised = Some(
                    slot_evidence.normally_retired_instruction_count
                        == slot_evidence.emitted_instruction_count,
                );
                slot_evidence.evidence_limitation = if slot_evidence.runtime_exercised == Some(true)
                {
                    "every emitted randomized installed-code ALU slot was bound to a unique provider final-ELF symbol/PC/encoding, normally retired, and exposed its complete GPR write event".into()
                } else {
                    "the complete dynamic trace did not retire and fully observe every randomized installed-code ALU slot".into()
                };
            }
        }
        if let Some(expected) = &mut validated_slot_evidence {
            let mut expected_common = expected.clone();
            let mut provider_common = provider_slot_evidence.clone();
            for row in expected_common.values_mut() {
                row.s19_trap_csr_baselines.clear();
            }
            for row in provider_common.values_mut() {
                row.s19_trap_csr_baselines.clear();
            }
            if expected_common != provider_common {
                return Err(mismatch(format!(
                    "{provider}: randomized installed-code retirement evidence differs from other providers"
                )));
            }
            for (instance_id, provider_row) in provider_slot_evidence {
                let aggregate = expected
                    .get_mut(&instance_id)
                    .ok_or_else(|| mismatch("provider S19 baseline evidence names a new instance"))?;
                aggregate
                    .s19_trap_csr_baselines
                    .extend(provider_row.s19_trap_csr_baselines);
                aggregate.s19_trap_csr_baselines.sort_by(|left, right| {
                    (&left.provider, left.hart_id).cmp(&(&right.provider, right.hart_id))
                });
            }
        } else {
            validated_slot_evidence = Some(provider_slot_evidence);
        }
        // No unmapped write or instruction inside the sealed test stream can
        // disappear via the ordinary source projection. Every accepted hole is
        // an explicitly validated handler interval or dynamic version call.
        for (&hart, stream) in &output.per_hart {
            let mut first = None;
            let mut last = None;
            for (order, row) in stream.instructions.iter().enumerate() {
                if row.trace_inst_id.is_some_and(|id| {
                    manifest
                        .harts
                        .get(&hart)
                        .and_then(|sites| sites.get(&id.local_index))
                        .is_some_and(|site| site.instance_id.is_some())
                }) {
                    first.get_or_insert(order);
                    last = Some(order);
                }
            }
            if let (Some(first), Some(last)) = (first, last) {
                for (order, row) in stream
                    .instructions
                    .iter()
                    .enumerate()
                    .take(last + 1)
                    .skip(first)
                {
                    if row.trace_inst_id.is_none() && !legal_dynamic_rows.contains(&(hart, order)) {
                        return Err(fault(format!(
                            "{provider} hart {hart}: unmapped retirement at raw row {order} escapes declared handler/code windows"
                        )));
                    }
                }
            }
        }
    }
    if !expected_dynamic_slots.is_empty() && impl_order.is_empty() {
        return Err(fault(
            "randomized dynamic code slots have no provider/hart traces for runtime binding",
        ));
    }
    if dynamic_slot_evidence.len() != expected_dynamic_slots.len() {
        return Err(fault(
            "one or more randomized code artifact ALU instructions lack a dynamic slot evidence row",
        ));
    }
    let expected_provider_names = impl_order.iter().cloned().collect::<BTreeSet<_>>();
    if expected_provider_names.len() != impl_order.len() {
        return Err(fault(
            "provider order contains duplicate names for dynamic code-slot evidence",
        ));
    }
    let mut result = validated_slot_evidence.unwrap_or_default();
    for slot in dynamic_slot_evidence.values_mut() {
        slot.provider_bindings
            .sort_by(|left, right| left.provider.cmp(&right.provider));
        let provider_names = slot
            .provider_bindings
            .iter()
            .map(|binding| binding.provider.clone())
            .collect::<BTreeSet<_>>();
        if provider_names != expected_provider_names
            || slot.provider_bindings.iter().any(|binding| {
                !binding.normally_retired
                    || !binding.complete_gpr_write_observation
                    || binding.observed_gpr_write_event_count != 1
            })
        {
            return Err(fault(
                "dynamic code slot lacks unique normal-retirement and complete GPR-write evidence from every provider",
            ));
        }
        slot.normally_retired_on_all_providers = Some(true);
        slot.complete_gpr_write_observation_on_all_providers = Some(true);
        slot.randomization_exercised = Some(true);
        slot.observed_gpr_write_event_count = Some(
            slot.provider_bindings
                .iter()
                .map(|binding| binding.observed_gpr_write_event_count)
                .sum(),
        );
        slot.evidence_limitation = "each provider's final ELF artifact symbol, artifact PC/encoding, installed runtime PC, installer source store and executor trace row are uniquely bound; all providers normally retired the slot and exposed exactly one ordinary GPR write event".into();
        result
            .entry(slot.instance_id)
            .or_default()
            .dynamic_code_slots
            .push(slot.clone());
    }
    for evidence in result.values_mut() {
        evidence.dynamic_code_slots.sort_by_key(|slot| {
            (
                slot.version,
                slot.call_source_ordinal,
                slot.instruction_index,
            )
        });
    }
    Ok(result)
}

fn compare_frames(
    baseline: &mut BTreeMap<(u64, u32, String), (String, Vec<SystemFrame>)>,
    key: (u64, u32, String),
    provider: &str,
    frames: Vec<SystemFrame>,
) -> Result<(), DiffAnalysisError> {
    if let Some((first, expected)) = baseline.get(&key) {
        if expected != &frames {
            return Err(mismatch(format!(
                "instance {} hart {} {}: {first} observed {expected:?}; {provider} observed {frames:?}",
                key.0, key.1, key.2
            )));
        }
    } else {
        baseline.insert(key, (provider.into(), frames));
    }
    Ok(())
}
