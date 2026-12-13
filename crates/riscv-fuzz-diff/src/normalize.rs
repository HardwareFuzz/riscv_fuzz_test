//! diff-analysis 共享的规范化辅助函数。
//! Shared normalization helpers for diff-analysis.
//!
//! crate 其余部分只比较 traceable 的测试指令，以及 testcase 可见范围内的写入。
//! The rest of the crate compares only traceable testcase instructions and only writes inside the
//! testcase-visible scope.
//! 把这套策略收敛在这里，可以避免每个阶段各自发明一套“同一条指令”或“同一组写入”的定义。
//! Keeping that policy here avoids each stage inventing its own notion of "same instruction" or
//! "same write set".

use std::collections::BTreeSet;

use riscv_fuzz_plugin_api::{
    MemValue, MemoryObservationRegions, RegisterValue, TraceInstId, canonicalize_register_name,
    context::LogicalInstructionContextOutput, parse_register_name,
};
use riscv_fuzz_testcase_engine::memory_observation::trace_inst_id_for_effect_location;
use riscv_fuzz_testcase_engine::testcase::{GeneratedTestCase, HartPhase, TestCaseConfig};
use riscv_fuzz_toolchain::context_extract::runtime_register_name;
use riscv_instruction::{
    RegisterBank, RiscvInstruction, RuntimeOperandAccess,
    multihart::integer_destination_registers as typed_integer_destination_registers,
};
use riscv_instruction_types::{
    LoadImmediatePurpose, MultihartComparisonEffect, MultihartDerivedRegisterOperand,
    MultihartDerivedRegisterSemantic, MultihartRecordOnlyReason, MultihartSequenceEffectPhase,
    PseudoInstruction, RuntimeOperandUsage,
};

use super::{types::DiffAnalysisError, view::DiffExecutionView};

pub(crate) type RegisterWriteSet = Vec<(String, u128)>;
pub(crate) type MemoryWriteSet = Vec<(u64, u8)>;
pub(crate) type WriteEffect = (RegisterWriteSet, MemoryWriteSet);

/// Classification shared by buffered and streaming exception comparison.
///
/// A trigger mismatch means that at least one implementation did not trap;
/// a cause mismatch means every implementation trapped but their sorted cause
/// sets differ.  Keeping this distinction in the normalization layer avoids
/// the streaming path inventing a second exception comparison policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExceptionMismatchKind {
    Trigger,
    Cause,
}

pub(crate) fn exception_outcome_mismatch(
    instructions: &[&LogicalInstructionContextOutput],
) -> Option<ExceptionMismatchKind> {
    if instructions.is_empty() {
        return None;
    }

    let saw_empty = instructions
        .iter()
        .any(|instruction| instruction.exceptions.is_empty());
    let saw_non_empty = instructions
        .iter()
        .any(|instruction| !instruction.exceptions.is_empty());
    if !saw_non_empty {
        return None;
    }

    let mut baseline_codes = None;
    let causes_differ = instructions.iter().any(|instruction| {
        let mut codes = instruction
            .exceptions
            .iter()
            .map(|cause| cause.code)
            .collect::<Vec<_>>();
        codes.sort_unstable();
        match &baseline_codes {
            Some(baseline) => baseline != &codes,
            None => {
                baseline_codes = Some(codes);
                false
            }
        }
    });
    if !causes_differ {
        return None;
    }

    Some(if saw_empty {
        ExceptionMismatchKind::Trigger
    } else {
        ExceptionMismatchKind::Cause
    })
}

fn ensure_impl_order_non_empty(impl_order: &[String]) -> Result<(), DiffAnalysisError> {
    if impl_order.is_empty() {
        return Err(DiffAnalysisError::TestInstructionCountMismatch {
            details: "no RISC-V implementations available".to_string(),
        });
    }
    Ok(())
}

fn determine_phase_length(
    impl_order: &[String],
    testcase: &GeneratedTestCase,
    phase: HartPhase,
) -> Result<usize, DiffAnalysisError> {
    ensure_impl_order_non_empty(impl_order)?;
    Ok(match phase {
        HartPhase::Init => testcase.init_traceable_len(),
        HartPhase::Test => testcase.test_traceable_len(),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PhaseInstructionLocation {
    pub(crate) phase_index: usize,
    pub(crate) global_index: usize,
    pub(crate) hart_id: u32,
    pub(crate) hart_local_instruction_index: usize,
}

pub(crate) fn phase_instruction_locations(
    testcase: &GeneratedTestCase,
    phase: HartPhase,
) -> Vec<PhaseInstructionLocation> {
    let mut phase_index = 0usize;
    let mut hart_base_index = 0usize;
    let mut locations = Vec::new();

    for hart in &testcase.harts {
        let init_len: usize = hart.init.iter().map(traceable_sequence_len).sum();
        let test_len: usize = hart.test.iter().map(traceable_sequence_len).sum();
        let hart_local_base = match phase {
            HartPhase::Init => 0,
            HartPhase::Test => init_len,
        };
        let mut hart_local_instruction_index = hart_local_base;
        for sequence in hart.sequences(phase) {
            let traceable_len = traceable_sequence_len(sequence);
            for _ in 0..traceable_len {
                locations.push(PhaseInstructionLocation {
                    phase_index,
                    global_index: hart_base_index + hart_local_instruction_index,
                    hart_id: hart.hart_id,
                    hart_local_instruction_index,
                });
                phase_index += 1;
                hart_local_instruction_index += 1;
            }
        }
        hart_base_index += init_len + test_len;
    }

    locations
}

fn traceable_sequence_len(
    sequence: &riscv_instruction_types::InstructionSequence<riscv_instruction::RiscvInstruction>,
) -> usize {
    sequence
        .pre_instructions
        .iter()
        .chain(std::iter::once(&sequence.instruction))
        .chain(sequence.post_instructions.iter())
        .filter(|instruction| {
            riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(
                &instruction.to_string(),
            )
        })
        .count()
}

pub(crate) fn phase_instruction_location_by_hart_local(
    testcase: &GeneratedTestCase,
    phase: HartPhase,
    hart_id: u32,
    hart_local_instruction_index: usize,
) -> Option<PhaseInstructionLocation> {
    phase_instruction_locations(testcase, phase)
        .into_iter()
        .find(|location| {
            location.hart_id == hart_id
                && location.hart_local_instruction_index == hart_local_instruction_index
        })
}

pub(crate) fn test_instruction_locations(
    impl_order: &[String],
    testcase: &GeneratedTestCase,
) -> Result<Vec<PhaseInstructionLocation>, DiffAnalysisError> {
    ensure_impl_order_non_empty(impl_order)?;
    Ok(phase_instruction_locations(testcase, HartPhase::Test))
}

pub(crate) fn test_instruction_location(
    impl_order: &[String],
    testcase: &GeneratedTestCase,
    test_index: usize,
) -> Result<PhaseInstructionLocation, DiffAnalysisError> {
    test_instruction_locations(impl_order, testcase)?
        .get(test_index)
        .copied()
        .ok_or_else(|| DiffAnalysisError::TestInstructionCountMismatch {
            details: format!("missing traceable test instruction {test_index}"),
        })
}

pub(crate) fn init_instruction_locations(
    impl_order: &[String],
    testcase: &GeneratedTestCase,
) -> Result<Vec<PhaseInstructionLocation>, DiffAnalysisError> {
    ensure_impl_order_non_empty(impl_order)?;
    Ok(phase_instruction_locations(testcase, HartPhase::Init))
}

pub(crate) fn logical_instruction_at_location(
    output: &DiffExecutionView,
    location: PhaseInstructionLocation,
) -> Option<&LogicalInstructionContextOutput> {
    output
        .logical_instruction_by_hart_local(location.hart_id, location.hart_local_instruction_index)
}

pub(crate) fn determine_test_length(
    impl_order: &[String],
    testcase: &GeneratedTestCase,
) -> Result<usize, DiffAnalysisError> {
    // traceable 指令是 testcase 生成、执行报告和后续定位之间共享的索引契约。
    // Traceable instructions are the shared indexing contract between testcase generation,
    // execution reports, and later localization.
    // 指令块里的指令标记行和注释行不算作可执行测试步骤。
    // Directive/comment lines inside the block do not count as executable test steps.
    determine_phase_length(impl_order, testcase, HartPhase::Test)
}

fn canonicalize_register_changes(
    changes: &[RegisterValue],
    mut include: impl FnMut(&RegisterValue) -> bool,
) -> Vec<(String, u128)> {
    let mut entries = changes
        .iter()
        .filter(|entry| include(entry))
        .flat_map(|entry| {
            let name = canonicalize_register_name(&entry.name)
                .unwrap_or_else(|| entry.name.trim().to_string());
            let mut values = vec![(name.clone(), entry.value)];
            if let Some(bits) = &entry.observed_bits
                && bits.width_bits > 128
            {
                // Keep the established scalar write-set/report type while
                // preserving every observed wide-register bit. These named
                // chunks are comparison evidence, never synthetic GPR writes.
                values.push((format!("@width:{name}"), u128::from(bits.width_bits)));
                for (index, bytes) in bits.little_endian.chunks(16).enumerate().skip(1) {
                    let value = bytes.iter().enumerate().fold(0, |value, (offset, byte)| {
                        value | (u128::from(*byte) << (offset * 8))
                    });
                    values.push((format!("@bits:{name}:{}", index * 128), value));
                }
            }
            values
        })
        .collect::<Vec<_>>();
    // Canonicalize register ordering across providers while preserving the
    // observed order of repeated writes to the same register. Those writes
    // are distinct architectural events and must not collapse into one final
    // value when a source instruction executes repeatedly.
    entries.sort_by(|left, right| left.0.cmp(&right.0));
    entries
}

pub(crate) fn canonicalize_register_changes_for_diff(
    changes: &[RegisterValue],
    config: &TestCaseConfig,
) -> Vec<(String, u128)> {
    // The generator's Record Only GPR interval is the sole register filter.
    // All other reported registers remain visible, including writes outside
    // the generator's sampled operand range.
    canonicalize_register_changes(changes, |entry| {
        register_in_observable_write_scope(&entry.name, config)
    })
    .into_iter()
    .collect()
}

pub(crate) fn canonicalize_register_changes_unfiltered(
    changes: &[RegisterValue],
) -> Vec<(String, u128)> {
    canonicalize_register_changes(changes, |_| true)
}

fn register_in_observable_write_scope(name: &str, config: &TestCaseConfig) -> bool {
    let Some(parsed) = parse_register_name(name) else {
        // Unknown names are still provider output and must not disappear
        // before the providers are compared.
        return true;
    };

    match parsed.bank {
        RegisterBank::Integer => !config
            .random_config
            .register_operand_config
            .integer_register_is_record_only(parsed.index),
        RegisterBank::FloatingPoint | RegisterBank::Vector => true,
    }
}

pub(crate) fn canonicalize_memory_changes(changes: &[MemValue]) -> Vec<(u64, u8)> {
    // Canonicalize addresses across providers. The stable sort preserves the
    // observed order and multiplicity of repeated writes to one byte.
    let mut entries = changes
        .iter()
        .map(|entry| (entry.addr, entry.value))
        .collect::<Vec<_>>();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    entries
}

/// Build an instruction's comparable effects while carrying the one piece of
/// sequence metadata that cannot be reconstructed from the decoded CSR
/// instruction alone: whether this pure read has an explicit, typed seed
/// capsule in the testcase.
///
/// `CsrSequenceOperand::access_result_portability` deliberately requires an
/// exact common seed for an otherwise exact-storage CSR (for example
/// `mscratch`).  The serialized main instruction only retains the CSR and the
/// zero source; it does not retain the runtime decision that caused the
/// generator to prepend `CsrPureReadSeed`.  Callers that have the testcase
/// must pass the structural witness returned by
/// [`csr_pure_read_seed_witness`].  The default helper above remains
/// fail-closed for callers that only have a decoded instruction.
fn logical_instruction_effects_for_diff_with_csr_seed_witness(
    instruction: &LogicalInstructionContextOutput,
    config: &TestCaseConfig,
    _exact_common_seed_installed: bool,
) -> WriteEffect {
    let registers = register_effects_before_record_only_filter(instruction, config);
    (
        registers,
        canonicalize_memory_changes(&instruction.memory_writes),
    )
}

fn register_effects_before_record_only_filter(
    instruction: &LogicalInstructionContextOutput,
    config: &TestCaseConfig,
) -> RegisterWriteSet {
    canonicalize_register_changes_for_diff(&instruction.register_writes, config)
}

/// A source-mapped `lla` can be observed one architectural component at a
/// time while the streaming comparator is rebuilding a partial context. The
/// usual AUIPC+ADDI expansion gives both rows the same logical TraceInstId, so
/// an odd component count may mean the latest attempt stopped after AUIPC.
/// The linker can also relax the whole pseudo to one absolute ADDI; that row
/// is already complete. Partial AUIPC values are provider-PC-relative and
/// must wait for the terminal ADDI, while every completed shape still passes
/// through the strict relocated-address validator below.
pub(crate) fn relocated_address_effect_is_incomplete_for_streaming(
    view: &DiffExecutionView,
    instruction: &LogicalInstructionContextOutput,
    destination_register: u8,
) -> bool {
    if !matches!(
        instruction.instruction,
        RiscvInstruction::Pseudo(PseudoInstruction::LoadLabelAddress { rd, .. })
            if rd.physical_index() == destination_register
    ) {
        return false;
    }
    let Some(hart) = view.per_hart.get(&instruction.hart_id) else {
        return true;
    };
    let row_count = instruction
        .asm_instruction_indices
        .iter()
        .filter(|index| hart.instructions.get(**index).is_some())
        .count();
    // Most `lla` instances have an AUIPC+ADDI pair, so an empty/odd partial
    // row count means the stream may have stopped after AUIPC.  Linker
    // relaxation can also materialize a complete `lla` as one absolute
    // `addi rd, x0, imm`; that instruction is already a terminal witness and
    // must not wait for a row that will never exist.  Recognize that narrow
    // shape from the actual typed trace rows, rather than assuming that every
    // one-row `lla` is incomplete.
    (row_count < 2 || row_count % 2 == 1)
        && !relocated_address_is_single_absolute_addi(view, instruction, destination_register)
}

/// Whether every observed raw component for this typed `lla` is the same
/// single-instruction absolute materialization (`addi rd, x0, imm`).  This
/// proves completion even when linker relaxation removes the AUIPC+ADDI pair.
/// A partial unrelaxed expansion cannot pass: its first component is AUIPC,
/// while its terminal ADDI reads `rd`, not `x0`.
fn relocated_address_is_single_absolute_addi(
    view: &DiffExecutionView,
    instruction: &LogicalInstructionContextOutput,
    destination_register: u8,
) -> bool {
    let rows = raw_rows_for_logical_instruction(view, instruction);
    if rows.is_empty() {
        return false;
    }
    let mut pcs = BTreeSet::new();
    rows.into_iter().all(|row| {
        pcs.insert(row.pc);
        let operands = row.instruction.register_operands();
        let destinations = operands
            .iter()
            .filter(|operand| operand.usage == RuntimeOperandUsage::Destination)
            .collect::<Vec<_>>();
        let sources = operands
            .iter()
            .filter(|operand| operand.usage == RuntimeOperandUsage::Source)
            .collect::<Vec<_>>();
        row.instruction.to_string().split_whitespace().next() == Some("addi")
            && destinations.len() == 1
            && sources.len() == 1
            && destinations[0].register.bank == RegisterBank::Integer
            && destinations[0].register.physical_number == destination_register
            && sources[0].register.bank == RegisterBank::Integer
            && sources[0].register.physical_number == 0
    }) && pcs.len() == 1
}

/// Return whether a source-mapped `lla` at this exact TraceInstId still lacks
/// provider-independent relocation evidence in a partial stream.
///
/// The comparison effect is keyed by the logical TraceInstId, not by the
/// provider's dynamic PC.  A partial context may therefore contain a complete
/// AUIPC+ADDI pair on one provider while the peer's last attempt ends after
/// AUIPC.  Streaming normalization intentionally drops the relocated
/// destination on the latter side; that makes a direct write-set comparison
/// look divergent even though the completed snapshot can select an earlier
/// terminal ADDI.  Callers use this predicate as a completion barrier and
/// retain the strict (`require_terminal_witness = true`) path for the final
/// decision.
pub(crate) fn relocated_address_effect_needs_streaming_barrier(
    view: &DiffExecutionView,
    instruction: &LogicalInstructionContextOutput,
) -> bool {
    // Single-hart testcases do not carry a comparison-plan record for every
    // relocation.  A source-mapped `lla` still needs the same completion
    // barrier while its raw AUIPC+ADDI pair is only partially visible.
    if let RiscvInstruction::Pseudo(PseudoInstruction::LoadLabelAddress { rd, .. }) =
        &instruction.instruction
        && relocated_address_effect_is_incomplete_for_streaming(
            view,
            instruction,
            rd.physical_index(),
        )
    {
        return true;
    }
    view.comparison_environment
        .comparison_effects
        .effects_for_trace_inst_id(instruction.trace_inst_id)
        .iter()
        .any(|record| {
            let MultihartComparisonEffect::RelocatedAddress { symbol, .. } = &record.effect else {
                return false;
            };
            let Some(destination_register) = record.destination_register else {
                // The testcase/effect validator owns malformed metadata.  Do
                // not manufacture a streaming exemption for an effect that
                // cannot name an architectural destination.
                return false;
            };
            view.comparison_environment.symbol_anchor(symbol).is_none()
                || relocated_address_effect_is_incomplete_for_streaming(
                    view,
                    instruction,
                    destination_register,
                )
        })
}

fn raw_rows_for_logical_instruction<'a>(
    view: &'a DiffExecutionView,
    instruction: &LogicalInstructionContextOutput,
) -> Vec<&'a riscv_fuzz_plugin_api::context::AsmInstructionContextOutput> {
    let Some(hart) = view.per_hart.get(&instruction.hart_id) else {
        return Vec::new();
    };
    let mut rows = instruction
        .asm_instruction_indices
        .iter()
        .filter_map(|index| hart.instructions.get(*index))
        .filter(|row| row.trace_inst_id == Some(instruction.trace_inst_id))
        .collect::<Vec<_>>();
    if rows.is_empty() {
        rows = hart
            .instructions
            .iter()
            .filter(|row| row.trace_inst_id == Some(instruction.trace_inst_id))
            .collect();
    }
    rows
}

/// Normalize one provider's observations for cross-provider comparison.
///
/// Register values and memory bytes remain provider observations. Address
/// values are translated only when the generated input identifies the value
/// as an address (`BaseAddress` or `LoadLabelAddress`); arithmetic, CSR, AMO,
/// shared-memory, and protocol results are never predicted or validated here.
/// Record Only GPR filtering comes from the configured register interval.
pub(crate) fn logical_instruction_effects_for_diff_with_view(
    testcase: &GeneratedTestCase,
    view: &DiffExecutionView,
    instruction: &LogicalInstructionContextOutput,
) -> Result<WriteEffect, DiffAnalysisError> {
    logical_instruction_effects_for_diff_with_view_mode(testcase, view, instruction, true)
}

/// Return provider-observed values for state replay without address mapping.
///
/// The comparison projection may map an explicitly marked relocated address
/// to a provider-independent address identity. State compensation instead
/// needs the raw observed value so a removed instruction leaves the same
/// architectural state for the retained suffix.
pub(crate) fn logical_instruction_effects_for_compensation_with_view(
    testcase: &GeneratedTestCase,
    view: &DiffExecutionView,
    instruction: &LogicalInstructionContextOutput,
) -> Result<WriteEffect, DiffAnalysisError> {
    logical_instruction_effects_for_diff_with_view_mode(testcase, view, instruction, false)
}

/// Use the same comparison projection while consuming a provider's stream.
pub(crate) fn logical_instruction_effects_for_streaming_with_view(
    testcase: &GeneratedTestCase,
    view: &DiffExecutionView,
    instruction: &LogicalInstructionContextOutput,
) -> Result<WriteEffect, DiffAnalysisError> {
    logical_instruction_effects_for_diff_with_view_mode(testcase, view, instruction, true)
}

fn logical_instruction_effects_for_diff_with_view_mode(
    testcase: &GeneratedTestCase,
    view: &DiffExecutionView,
    instruction: &LogicalInstructionContextOutput,
    canonicalize_layout_addresses: bool,
) -> Result<WriteEffect, DiffAnalysisError> {
    for write in &instruction.register_writes {
        if let Some(bits) = &write.observed_bits
            && (!bits.is_well_formed() || bits.low_u128() != write.value)
        {
            return Err(DiffAnalysisError::ComparisonEvidence {
                details: format!(
                    "{} exposes malformed or inconsistent complete register bytes",
                    write.name
                ),
            });
        }
    }
    let (mut registers, mut memory) = logical_instruction_effects_for_diff_with_csr_seed_witness(
        instruction,
        &testcase.config,
        false,
    );
    // The configured Record Only GPR interval is the usual allocation domain,
    // but a few architectural destinations cannot be moved into that interval
    // (notably x2 for c.addi16sp and the compressed-register destinations of
    // c.addi4spn). Consume the generator's exact per-output classification for
    // those values here so their raw provider-relative addresses stay visible
    // in diagnostics without entering the differential verdict.
    if canonicalize_layout_addresses {
        let typed_record_only_destinations =
            typed_record_only_destinations(testcase, view, instruction);
        registers.retain(|(name, _)| {
            !parse_register_name(name).is_some_and(|parsed| {
                parsed.bank == RegisterBank::Integer
                    && typed_record_only_destinations.contains(&parsed.index)
            })
        });
    }
    // Normalize a GPR as an address only when the generated input explicitly
    // marks that exact destination as a relocated address. A data result that
    // happens to numerically fall inside a mapped memory region remains raw.
    // Memory write addresses are addresses by construction, so their explicit
    // provider memory map is always applied.
    if canonicalize_layout_addresses {
        for (name, value) in &mut registers {
            let Some(parsed) = parse_register_name(name) else {
                continue;
            };
            if parsed.bank != RegisterBank::Integer {
                continue;
            }
            let explicit_base_address = matches!(
                &instruction.instruction,
                RiscvInstruction::Pseudo(PseudoInstruction::LoadImmediate {
                    rd,
                    purpose: LoadImmediatePurpose::BaseAddress,
                    ..
                }) if rd.physical_index() == parsed.index
            );
            if explicit_base_address {
                if let Ok(address) = u64::try_from(*value)
                    && let Some(canonical) = canonicalize_typed_base_address(
                        address,
                        &view.memory_observation_regions,
                        base_address_normalization_margin(testcase),
                        view.isa_base,
                    )
                {
                    *value = u128::from(canonical);
                }
                continue;
            }
            let Some(address_root) = provider_layout_address_root(
                testcase,
                view,
                instruction.trace_inst_id,
                parsed.index,
            ) else {
                continue;
            };
            let canonical = match address_root {
                ProviderLayoutAddressRoot::InstructionPc(root_trace_inst_id) => view
                    .comparison_environment
                    .instruction_start_pc(root_trace_inst_id)
                    .and_then(|pc| {
                        canonicalize_pc_relative_address_observation(*value, pc, view.isa_base)
                    }),
                ProviderLayoutAddressRoot::Symbol(symbol) => {
                    let Ok(address) = u64::try_from(*value) else {
                        continue;
                    };
                    if matches!(view.isa_base, riscv_fuzz_plugin_api::ISABase::Rv32)
                        && address > u64::from(u32::MAX)
                    {
                        // A high-bit RV32 result is an observed implementation
                        // output, not a relocatable address to repair.
                        continue;
                    }
                    view.memory_observation_regions
                        .canonicalize_address(address)
                        .map(u128::from)
                        .or_else(|| {
                            view.comparison_environment
                                .canonicalize_relocated_observation(
                                    &symbol,
                                    name,
                                    *value,
                                    view.isa_base,
                                )
                                .ok()
                        })
                }
            };
            if let Some(canonical) = canonical {
                *value = canonical;
            }
        }

        for (address, _) in &mut memory {
            if let Some(canonical) = view
                .memory_observation_regions
                .canonicalize_address(*address)
            {
                *address = canonical;
            }
        }
        memory.sort_unstable();
    }
    Ok((registers, memory))
}

fn typed_record_only_destinations(
    testcase: &GeneratedTestCase,
    view: &DiffExecutionView,
    instruction: &LogicalInstructionContextOutput,
) -> BTreeSet<u8> {
    let mut destinations = BTreeSet::new();
    for record in view
        .comparison_environment
        .comparison_effects
        .effects_for_trace_inst_id(instruction.trace_inst_id)
    {
        let MultihartComparisonEffect::RecordOnlyRegister { reason } = &record.effect else {
            continue;
        };
        let reason = *reason;
        let Some(destination) = record.destination_register else {
            continue;
        };

        let destination_is_in_record_only_pool = testcase
            .config
            .random_config
            .register_operand_config
            .integer_register_is_record_only(destination);
        let provider_relative_stack_result = reason
            == MultihartRecordOnlyReason::ProviderRelativeStackAddress
            && record.location.phase == MultihartSequenceEffectPhase::Target
            && matches!(
                instruction
                    .instruction
                    .to_string()
                    .split_whitespace()
                    .next(),
                Some("c.addi4spn" | "c.addi16sp")
            );
        // The configured GPR intervals define the ordinary comparison
        // projection. Metadata must not turn an ordinary output into an
        // evidence failure (or hide its mismatch); only consume this typed
        // destination when it is in the Record Only interval, or when the
        // architecture forces a stack-relative compressed destination such
        // as x2 outside that interval.
        // Stale or malformed metadata for ordinary-range destinations is
        // ignored, so it cannot preempt comparison of the actual GPR outputs.
        // A typed exception is applied only when it names an actual
        // destination of the stack-relative instruction.
        if (destination_is_in_record_only_pool || provider_relative_stack_result)
            && record_only_destination_matches_instruction(instruction, destination)
        {
            destinations.insert(destination);
        }
    }
    destinations
}

/// The typed `BaseAddress` pseudo is an address observation even when its
/// value is just outside an observed memory interval.  The next load/store's
/// immediate can bring that pointer into the interval (for example, a base
/// at `region_start - 4` followed by a load with offset 12).  Translate the
/// observed displacement relative to the nearest mapped region, retaining the
/// displacement so a bad base value remains a comparison difference.
fn canonicalize_typed_base_address(
    address: u64,
    regions: &MemoryObservationRegions,
    max_displacement: u64,
    isa_base: riscv_fuzz_plugin_api::ISABase,
) -> Option<u64> {
    let mut best: Option<(u64, u64)> = None;
    for region in regions.regions() {
        let (absolute_start, absolute_end) = region.absolute_range();
        let (canonical_start, canonical_end) = region.canonical_range();
        let (distance, canonical) = if address < absolute_start {
            let distance = absolute_start - address;
            (distance, canonical_start.wrapping_sub(distance))
        } else if address > absolute_end {
            let distance = address - absolute_end;
            (distance, canonical_end.wrapping_add(distance))
        } else {
            (0, region.canonicalize_address(address)?)
        };
        if distance > max_displacement {
            continue;
        }
        match best {
            None => best = Some((distance, canonical)),
            Some((best_distance, _)) if distance < best_distance => {
                best = Some((distance, canonical));
            }
            Some((best_distance, best_canonical)) if distance == best_distance => {
                if canonical != best_canonical {
                    return None;
                }
            }
            Some(_) => {}
        }
    }
    let (_, canonical) = best?;
    Some(match isa_base {
        riscv_fuzz_plugin_api::ISABase::Rv32 => u64::from(canonical as u32),
        riscv_fuzz_plugin_api::ISABase::Rv64 => canonical,
    })
}

fn base_address_normalization_margin(testcase: &GeneratedTestCase) -> u64 {
    let (minimum_offset, maximum_offset) = testcase
        .config
        .random_config
        .memory_access_config
        .memory_offset_immediate_range;
    testcase
        .config
        .mem_size
        .max(minimum_offset.unsigned_abs())
        .max(maximum_offset.unsigned_abs())
}

/// Keep a provider-observed PC-relative address while removing the provider's
/// absolute ELF layout from the comparison value.  The low XLEN bits retain
/// the observed displacement from this logical instruction's start PC; a
/// wrong link value therefore remains different after normalization.
fn canonicalize_pc_relative_address_observation(
    observed: u128,
    instruction_pc: u64,
    isa_base: riscv_fuzz_plugin_api::ISABase,
) -> Option<u128> {
    let displacement = match isa_base {
        riscv_fuzz_plugin_api::ISABase::Rv32 => {
            let observed = u32::try_from(observed).ok()?;
            u64::from(observed.wrapping_sub(instruction_pc as u32))
        }
        riscv_fuzz_plugin_api::ISABase::Rv64 => {
            let observed = u64::try_from(observed).ok()?;
            observed.wrapping_sub(instruction_pc)
        }
    };
    Some((1_u128 << 127) | u128::from(displacement))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ProviderLayoutAddressRoot {
    Symbol(String),
    InstructionPc(TraceInstId),
}

/// Find the exact provider-layout root for one generated address output.
/// Derived effects carry register provenance back to a relocated symbol or a
/// PC-relative link. This follows only that typed provenance; it does not
/// calculate the instruction's expected result or validate the CPU's output.
fn provider_layout_address_root(
    testcase: &GeneratedTestCase,
    view: &DiffExecutionView,
    trace_inst_id: TraceInstId,
    destination_register: u8,
) -> Option<ProviderLayoutAddressRoot> {
    fn resolve(
        testcase: &GeneratedTestCase,
        view: &DiffExecutionView,
        trace_inst_id: TraceInstId,
        destination_register: u8,
        visited: &mut Vec<(TraceInstId, u8)>,
    ) -> Option<ProviderLayoutAddressRoot> {
        if visited.contains(&(trace_inst_id, destination_register)) {
            return None;
        }
        visited.push((trace_inst_id, destination_register));
        let record = view
            .comparison_environment
            .comparison_effects
            .effects_for_trace_inst_id(trace_inst_id)
            .iter()
            .find(|record| record.destination_register == Some(destination_register))?;
        match &record.effect {
            MultihartComparisonEffect::RelocatedAddress { symbol, .. } => {
                Some(ProviderLayoutAddressRoot::Symbol(symbol.clone()))
            }
            MultihartComparisonEffect::ProgramCounterRelativeAddress => {
                Some(ProviderLayoutAddressRoot::InstructionPc(trace_inst_id))
            }
            MultihartComparisonEffect::DerivedRegister {
                expression,
                semantic: MultihartDerivedRegisterSemantic::Address,
                ..
            } => {
                let mut root = None;
                for operand in &expression.operands {
                    let candidate = match operand {
                        MultihartDerivedRegisterOperand::Register { register, producer } => {
                            let producer_trace =
                                trace_inst_id_for_effect_location(testcase, *producer)?;
                            resolve(testcase, view, producer_trace, *register, visited)
                        }
                        MultihartDerivedRegisterOperand::SymbolAddress { symbol, .. } => {
                            Some(ProviderLayoutAddressRoot::Symbol(symbol.clone()))
                        }
                        MultihartDerivedRegisterOperand::InstructionStartPc {
                            location, ..
                        } => Some(ProviderLayoutAddressRoot::InstructionPc(
                            trace_inst_id_for_effect_location(testcase, *location)?,
                        )),
                        MultihartDerivedRegisterOperand::Immediate { .. } => None,
                    };
                    let Some(candidate) = candidate else {
                        continue;
                    };
                    if root.as_ref().is_some_and(|previous| previous != &candidate) {
                        return None;
                    }
                    root = Some(candidate);
                }
                root
            }
            _ => None,
        }
    }

    resolve(
        testcase,
        view,
        trace_inst_id,
        destination_register,
        &mut Vec::new(),
    )
}

pub(crate) fn logical_instruction_effects_unfiltered(
    instruction: &LogicalInstructionContextOutput,
) -> WriteEffect {
    (
        canonicalize_register_changes_unfiltered(&instruction.register_writes),
        canonicalize_memory_changes(&instruction.memory_writes),
    )
}

fn integer_destination_register_name(instruction: &RiscvInstruction) -> Option<String> {
    instruction
        .register_operands()
        .into_iter()
        .find(|operand| {
            operand.usage == RuntimeOperandUsage::Destination
                && operand.register.bank == RegisterBank::Integer
        })
        .map(|operand| {
            runtime_register_name(operand.register.bank, operand.register.physical_number)
        })
}

fn record_only_destination_matches_instruction(
    instruction: &LogicalInstructionContextOutput,
    destination_register: u8,
) -> bool {
    (1..=31).contains(&destination_register)
        && (typed_integer_destination_registers(&instruction.instruction)
            .contains(&destination_register)
            || (destination_register == 2
                && instruction
                    .instruction
                    .to_string()
                    .split_whitespace()
                    .next()
                    == Some("c.addi16sp")))
}
