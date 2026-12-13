use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    convert::TryFrom,
    fs,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

use log::info;
use rand::{SeedableRng as _, rngs::StdRng};
use riscv_fuzz_plugin_api::context::ExecutionContextOutput;
use riscv_fuzz_plugin_api::metadata::FloatExtension;
use riscv_fuzz_plugin_api::{
    AlignmentMode, CoverageMode, ExecutionOutput, ISABase, IsaExtensions, OwnedExecuteRequest,
};
use riscv_fuzz_plugin_manager::PluginManager;
use riscv_fuzz_toolchain::execution_context::{
    ContextBuildError, build_execution_context_output, build_partial_execution_context_output,
};
use riscv_instruction::{
    AsmDecodeWithContext, InstructionSequenceHints, RiscvInstruction,
    generate_sequences_with_rng_filtered,
    march_util::{InstructionMetadataLookup, lookup_instruction_metadata},
    multihart::{integer_source_registers, materialize_multihart_comparison_effects_with_xlen},
};
use riscv_instruction_schema::MemoryConcurrencyClass;
use riscv_instruction_types::{
    CsrReadResultPortability, InstructionSequence, InstructionStreamGenerationConstraints,
    IsaDecodeContext, MultihartComparisonEffect, MultihartComparisonEffectLocation,
    MultihartComparisonEffectRecord, MultihartInstructionProgram, MultihartRecordOnlyReason,
    MultihartSequenceEffectPhase, MultihartSequencePlan, MultihartTargetRole, RandomConfig,
    RegisterBank, RuntimeMemoryAccess, RuntimeOperandAccess, RuntimeOperandUsage, ValidatedValue,
    XLen,
};

use crate::{
    GenerationError, MemRangeError,
    generation_policy::{
        DifferentialComparisonOracle, DifferentialGenerationPolicy, csr_pure_read_seed_is_present,
        is_typed_memory_result_oracle, portable_exact_catalog_extension_allowed,
        portable_forbidden_generation_extension, sequence_contains_store_conditional,
    },
    instruction::generate_initialization_instructions_for_harts_with_rng_and_memory_size,
    memory_observation::build_execution_comparison_environment,
    sequence_filter::validate_instruction_extension_requirements,
    sequence_plan::{
        build_rv32_generation_counts, build_rv64_generation_counts,
        ordered_generation_plan_with_required_instructions,
    },
    testcase::{
        GeneratedTestCase, HartProgram, LrScReservationSetStrategy, MulticoreSyncConfig,
        RequiredMultihartFamilyTarget, StructuredTestInstructions, TestCaseConfig,
    },
};

#[derive(Debug, Clone, Copy)]
pub(crate) struct MemoryAccessWindow {
    pub register_min: u64,
    pub register_max: u64,
    pub offset_min: i64,
    pub offset_max: i64,
    pub max_access_width: u64,
}

fn normalize_sequence_alignment(
    mut sequences: Vec<InstructionSequence<RiscvInstruction>>,
    isa_base: ISABase,
    strict_base_alignment: Option<u64>,
) -> Vec<InstructionSequence<RiscvInstruction>> {
    for sequence in &mut sequences {
        let align = strict_base_alignment
            .filter(|align| *align > 1)
            .or_else(|| sequence_natural_alignment_requirement(sequence, isa_base));
        if let Some(align) = align.filter(|align| *align > 1) {
            crate::instruction_layout::align_mem_base_immediates(sequence, align);
        }
    }

    sequences
}

fn validate_generated_instruction_capabilities(
    sequences: &[InstructionSequence<RiscvInstruction>],
    extensions: &IsaExtensions,
    isa_base: ISABase,
) -> Result<(), GenerationError> {
    // Only the extension-requirement check remains: per-core capability
    // filtering was removed because the profile-extension intersection gates
    // generation, so unsupported mnemonics never enter the candidate set.
    validate_instruction_extension_requirements(sequences, extensions, isa_base)
        .map_err(|details| GenerationError::GeneratedInstructionCapabilityMismatch { details })
}

/// Attach the same typed relocation/derived-value evidence to a single-hart
/// stream that the multi-hart generator materializes for its coupled streams.
///
/// Provider text bases and linker-assigned labels can differ even when there
/// is only one hart.  Without a persisted comparison plan, an indirect jump's
/// `lla`/`addi` setup or a PC-relative link write is observed as a raw register
/// difference before the target instruction is reached.  Reusing the
/// instruction crate's materializer keeps the policy identical: only exact
/// source-mapped relocation/derived chains are canonicalized, while missing or
/// malformed evidence remains reportable.  A one-hart plan carries no peer
/// topology, so it cannot enable any cross-hart race exemption.
fn materialize_single_hart_comparison_plan(
    sequences: Vec<InstructionSequence<RiscvInstruction>>,
    isa_base: ISABase,
    random_config: &RandomConfig,
) -> Result<
    (
        Vec<InstructionSequence<RiscvInstruction>>,
        MultihartSequencePlan,
    ),
    GenerationError,
> {
    let slot_count = sequences.len();
    let xlen = match isa_base {
        ISABase::Rv32 => XLen::X32,
        ISABase::Rv64 => XLen::X64,
    };
    let mut program = MultihartInstructionProgram {
        harts: vec![sequences],
        plan: MultihartSequencePlan {
            hart_count: 1,
            original_slot_counts: vec![slot_count],
            final_slot_counts: vec![slot_count],
            shared_base_address_sequence_indices: vec![BTreeSet::new()],
            protected_sequence_indices: vec![BTreeSet::new()],
            // The plan validator requires this contract bit even though a
            // single-hart stream contains no generated peer polling loop.
            generator_loops_are_bounded: true,
            ..MultihartSequencePlan::default()
        },
    };
    materialize_multihart_comparison_effects_with_xlen(&mut program, xlen).map_err(|error| {
        GenerationError::GeneratedInstructionCapabilityMismatch {
            details: format!("single-hart comparison-effect materialization failed: {error}"),
        }
    })?;
    materialize_generic_csr_comparison_effects(&mut program, random_config)?;
    let sequences = program
        .harts
        .pop()
        .expect("single-hart comparison program always contains hart zero");
    Ok((sequences, program.plan))
}

/// Recover the typed result contract for generic CSR capsules after the
/// instruction stream has crossed the assembly boundary.
///
/// CSR generation deliberately routes ambient, WARL/WLRL, counter, and
/// effective-write results into the configured record-only register pool, but
/// that allocator hint is not encoded in a decoded `RiscvInstruction`.  The
/// generic multihart materializer therefore cannot reconstruct it on its own:
/// it has no `RandomConfig`.  This pass runs at the testcase-engine boundary,
/// where the same config is available, and adds a destination-scoped effect
/// for every routed CSR result.  Pre-phase CSR saves are upgraded to a
/// `PrivateScaffold` only when the exact later `csrrw x0, csr, xN` restore is
/// present.  A malformed or unpaired helper remains a `CsrResultObservation`
/// so its raw value is still excluded from equality while the instruction and
/// its destination stay visible to the execution oracle.
fn materialize_generic_csr_comparison_effects(
    program: &mut MultihartInstructionProgram<RiscvInstruction>,
    random_config: &RandomConfig,
) -> Result<(), GenerationError> {
    let mut additions = Vec::<MultihartComparisonEffectRecord>::new();
    let mut next_restore_group = 1u32;

    for (hart_id, stream) in program.harts.iter().enumerate() {
        for (sequence_slot, sequence) in stream.iter().enumerate() {
            fn traceable_phase<'a>(
                hart_id: u32,
                sequence_slot: usize,
                phase: MultihartSequenceEffectPhase,
                instructions: &'a [RiscvInstruction],
            ) -> Vec<(MultihartComparisonEffectLocation, &'a RiscvInstruction)> {
                instructions
                    .iter()
                    .filter(|instruction| {
                        riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(
                            &instruction.to_string(),
                        )
                    })
                    .enumerate()
                    .map(|(traceable_ordinal, instruction)| {
                        (
                            MultihartComparisonEffectLocation {
                                hart_id,
                                sequence_slot,
                                phase,
                                traceable_ordinal,
                            },
                            instruction,
                        )
                    })
                    .collect()
            }

            let mut instructions = traceable_phase(
                hart_id as u32,
                sequence_slot,
                MultihartSequenceEffectPhase::Pre,
                &sequence.pre_instructions,
            );
            instructions.extend(traceable_phase(
                hart_id as u32,
                sequence_slot,
                MultihartSequenceEffectPhase::Target,
                std::slice::from_ref(&sequence.instruction),
            ));
            instructions.extend(traceable_phase(
                hart_id as u32,
                sequence_slot,
                MultihartSequenceEffectPhase::Post,
                &sequence.post_instructions,
            ));

            let mut sequence_additions = Vec::<MultihartComparisonEffectRecord>::new();
            let restore_group = next_restore_group;
            next_restore_group = next_restore_group.checked_add(1).ok_or_else(|| {
                GenerationError::GeneratedInstructionCapabilityMismatch {
                    details: "generic CSR restoration group overflowed u32".to_string(),
                }
            })?;

            for (index, (location, instruction)) in instructions.iter().enumerate() {
                let Some(setup) = instruction.sequence_csr_write_setup() else {
                    continue;
                };
                let Some(destination) =
                    instruction
                        .register_operands()
                        .into_iter()
                        .find_map(|operand| {
                            (operand.usage
                                == riscv_instruction_types::RuntimeOperandUsage::Destination
                                && operand.register.bank == RegisterBank::Integer
                                && operand.register.physical_number != 0)
                                .then_some(operand.register.physical_number)
                        })
                else {
                    continue;
                };
                if !random_config
                    .register_operand_config
                    .integer_register_is_record_only(destination)
                {
                    continue;
                }

                // A protocol annotator may already have attached a more
                // precise contract (initial mtvec relocation, wait/shadow
                // scaffold, active-SATP observation, ...). Preserve it and
                // avoid reporting a duplicate effect for the same write.
                if program.plan.comparison_effects.iter().any(|record| {
                    record.location == *location && record.destination_register == Some(destination)
                }) || sequence_additions.iter().any(|record| {
                    record.location == *location && record.destination_register == Some(destination)
                }) {
                    continue;
                }

                let write_attempted =
                    setup.access_kind.always_writes() || !setup.write_source_is_zero;
                let is_target = location.phase == MultihartSequenceEffectPhase::Target;
                let exact_common_seed_installed =
                    is_target && csr_pure_read_seed_is_present(sequence, &setup, random_config);
                let result_is_record_only = setup
                    .csr
                    .access_result_portability(write_attempted, exact_common_seed_installed)
                    == CsrReadResultPortability::RecordOnly;

                if !result_is_record_only {
                    return Err(GenerationError::GeneratedInstructionCapabilityMismatch {
                        details: format!(
                            "CSR instruction `{instruction}` writes record-only x{destination}, but its typed result is comparable; allocator/materializer contract is inconsistent"
                        ),
                    });
                }

                // Only pre-phase reads/writes that look like an ambient-state
                // save may receive a restoration witness. A target CSRRW
                // followed by the normal capsule restore is still the target
                // result and must remain a CsrResultObservation.
                let save_candidate = location.phase == MultihartSequenceEffectPhase::Pre;
                let restore_witness = save_candidate
                    .then(|| {
                        find_csr_restore_witness_after(
                            &instructions,
                            index,
                            setup.csr.name().as_str(),
                            destination,
                        )
                    })
                    .flatten();
                let effect = if let Some(restore_witness) = restore_witness {
                    MultihartComparisonEffect::PrivateScaffold {
                        restore_group: Some(restore_group),
                        restored_state: Some(setup.csr.name()),
                        restore_witness: Some(restore_witness),
                    }
                } else {
                    MultihartComparisonEffect::RecordOnlyRegister {
                        reason: MultihartRecordOnlyReason::CsrResultObservation,
                    }
                };
                sequence_additions.push(MultihartComparisonEffectRecord {
                    location: *location,
                    destination_register: Some(destination),
                    effect,
                });
            }
            additions.extend(sequence_additions);
        }
    }

    program.plan.comparison_effects.extend(additions);
    Ok(())
}

fn find_csr_restore_witness_after(
    instructions: &[(MultihartComparisonEffectLocation, &RiscvInstruction)],
    save_index: usize,
    csr: &str,
    saved_register: u8,
) -> Option<MultihartComparisonEffectLocation> {
    let expected = [
        "csrrw".to_string(),
        "x0".to_string(),
        csr.to_ascii_lowercase(),
        format!("x{saved_register}"),
    ];
    instructions
        .iter()
        .skip(save_index + 1)
        .find_map(|(location, instruction)| {
            let tokens = instruction
                .to_string()
                .replace(',', " ")
                .split_whitespace()
                .map(str::to_ascii_lowercase)
                .collect::<Vec<_>>();
            (tokens == expected).then_some(*location)
        })
}

fn apply_instruction_crate_stream_dependencies<R: rand::Rng>(
    sequences: &mut Vec<InstructionSequence<RiscvInstruction>>,
    config: &RandomConfig,
    rng: &mut R,
) -> Result<(), GenerationError> {
    riscv_instruction::dependency::apply_instruction_stream_register_dependencies_with_rng(
        sequences, config, rng,
    )
    .map(|_| ())
    .map_err(|error| GenerationError::RandomSequence {
        source: riscv_instruction_types::RandomGenerationError::new(
            "instruction stream register dependency plan",
            error.to_string(),
        ),
    })
}

fn sequence_natural_alignment_requirement(
    sequence: &InstructionSequence<RiscvInstruction>,
    isa_base: ISABase,
) -> Option<u64> {
    let mnemonic = normalized_instruction_mnemonic(&sequence.instruction);
    if !(mnemonic.starts_with("amo") || mnemonic.starts_with("lr") || mnemonic.starts_with("sc")) {
        return None;
    }
    inferred_memory_access_width_bytes(&mnemonic, isa_base).map(|width| width as u64)
}

fn testcase_rng(seed: Option<u64>) -> StdRng {
    if let Some(seed) = seed {
        info!("testcase generation: using explicit seed={seed}");
        StdRng::seed_from_u64(seed)
    } else {
        StdRng::from_os_rng()
    }
}

fn sequence_traceable_instruction_count(sequence: &InstructionSequence<RiscvInstruction>) -> usize {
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

fn sequences_traceable_instruction_count(
    sequences: &[InstructionSequence<RiscvInstruction>],
) -> usize {
    sequences
        .iter()
        .map(sequence_traceable_instruction_count)
        .sum()
}

fn log_generated_instruction_counts(
    isa_base: ISABase,
    requested_sequences_per_hart: usize,
    hart_sequences: &[Vec<InstructionSequence<RiscvInstruction>>],
) {
    let hart_count = hart_sequences.len();
    let requested_sequences_total = requested_sequences_per_hart * hart_count as usize;
    let retained_sequences_total = hart_sequences.iter().map(Vec::len).sum::<usize>();
    let traceable = hart_sequences
        .iter()
        .map(|stream| sequences_traceable_instruction_count(stream))
        .collect::<Vec<_>>();
    let retained_traceable_total = traceable.iter().sum::<usize>();
    let per_hart = hart_sequences
        .iter()
        .zip(traceable)
        .enumerate()
        .map(|(hart_id, (stream, traceable))| {
            format!(
                "h{hart_id}:sequences={},traceable={traceable}",
                stream.len()
            )
        })
        .collect::<Vec<_>>()
        .join(";");
    info!(
        "Generated {:?} test workload after filters: hart_count={}, requested_target_sequences_per_hart={}, requested_target_sequences_total={}, retained_target_sequences_total={}, retained_traceable_test_instructions_total={}, per_hart=[{}]",
        isa_base,
        hart_count,
        requested_sequences_per_hart,
        requested_sequences_total,
        retained_sequences_total,
        retained_traceable_total,
        per_hart,
    );
}

fn validate_multicore_sync_config(config: &MulticoreSyncConfig) -> Result<(), GenerationError> {
    for (field, value) in [
        ("interaction_slot_ratio", config.interaction_slot_ratio),
        ("shared_address_ratio", config.shared_address_ratio),
        (
            "correlated_register_slot_ratio",
            config.correlated_register_slot_ratio,
        ),
    ] {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(GenerationError::InvalidMulticoreSyncRatio { field, value });
        }
    }
    config.validate()?;
    Ok(())
}

fn extension_intersection_contains(extensions: &IsaExtensions, extension: &str) -> bool {
    match (extensions, extension) {
        (IsaExtensions::Rv32(values), "Zalrsc") => {
            values.contains(&riscv_instruction::RV32Extensions::Zalrsc)
        }
        (IsaExtensions::Rv32(values), "Zaamo") => {
            values.contains(&riscv_instruction::RV32Extensions::Zaamo)
        }
        (IsaExtensions::Rv32(values), "Za64rs") => {
            values.contains(&riscv_instruction::RV32Extensions::Za64rs)
        }
        (IsaExtensions::Rv32(values), "Za128rs") => {
            values.contains(&riscv_instruction::RV32Extensions::Za128rs)
        }
        (IsaExtensions::Rv32(values), "Zawrs") => {
            values.contains(&riscv_instruction::RV32Extensions::Zawrs)
        }
        (IsaExtensions::Rv32(values), "Zicsr") => {
            values.contains(&riscv_instruction::RV32Extensions::Zicsr)
        }
        (IsaExtensions::Rv32(values), "Zifencei") => {
            values.contains(&riscv_instruction::RV32Extensions::Zifencei)
        }
        (IsaExtensions::Rv32(values), "Zimop") => {
            values.contains(&riscv_instruction::RV32Extensions::Zimop)
        }
        (IsaExtensions::Rv32(values), "Zicfiss") => {
            values.contains(&riscv_instruction::RV32Extensions::Zicfiss)
        }
        (IsaExtensions::Rv32(values), "S") => {
            values.contains(&riscv_instruction::RV32Extensions::S)
        }
        (IsaExtensions::Rv32(values), "H") => {
            values.contains(&riscv_instruction::RV32Extensions::H)
        }
        (IsaExtensions::Rv32(values), "Svinval") => {
            values.contains(&riscv_instruction::RV32Extensions::Svinval)
        }
        (IsaExtensions::Rv64(values), "Zalrsc") => {
            values.contains(&riscv_instruction::RV64Extensions::Zalrsc)
        }
        (IsaExtensions::Rv64(values), "Zaamo") => {
            values.contains(&riscv_instruction::RV64Extensions::Zaamo)
        }
        (IsaExtensions::Rv64(values), "Za64rs") => {
            values.contains(&riscv_instruction::RV64Extensions::Za64rs)
        }
        (IsaExtensions::Rv64(values), "Za128rs") => {
            values.contains(&riscv_instruction::RV64Extensions::Za128rs)
        }
        (IsaExtensions::Rv64(values), "Zawrs") => {
            values.contains(&riscv_instruction::RV64Extensions::Zawrs)
        }
        (IsaExtensions::Rv64(values), "Zicsr") => {
            values.contains(&riscv_instruction::RV64Extensions::Zicsr)
        }
        (IsaExtensions::Rv64(values), "Zifencei") => {
            values.contains(&riscv_instruction::RV64Extensions::Zifencei)
        }
        (IsaExtensions::Rv64(values), "Zimop") => {
            values.contains(&riscv_instruction::RV64Extensions::Zimop)
        }
        (IsaExtensions::Rv64(values), "Zicfiss") => {
            values.contains(&riscv_instruction::RV64Extensions::Zicfiss)
        }
        (IsaExtensions::Rv64(values), "S") => {
            values.contains(&riscv_instruction::RV64Extensions::S)
        }
        (IsaExtensions::Rv64(values), "H") => {
            values.contains(&riscv_instruction::RV64Extensions::H)
        }
        (IsaExtensions::Rv64(values), "Svinval") => {
            values.contains(&riscv_instruction::RV64Extensions::Svinval)
        }
        _ => false,
    }
}

fn validate_cross_hart_lr_sc_config(
    testcase_config: &TestCaseConfig,
    extensions: &IsaExtensions,
) -> Result<(), GenerationError> {
    let Some(sync) = testcase_config.multicore_sync_config() else {
        return Ok(());
    };
    let scenario_domain_is_empty = sync.cross_hart_lr_sc_scenarios.is_empty();
    if (sync.cross_hart_lr_sc_pair_count == 0) != scenario_domain_is_empty {
        return Err(GenerationError::CrossHartLrScScenarioCountMismatch {
            pair_count: sync.cross_hart_lr_sc_pair_count,
            scenario_count: sync.cross_hart_lr_sc_scenarios.len(),
        });
    }
    if sync.lr_sc_reservation_set_strategy == Some(LrScReservationSetStrategy::Unknown) {
        return Err(GenerationError::CrossHartLrScUnknownReservationSetStrategy);
    }
    if sync.cross_hart_lr_sc_pair_count == 0 {
        return Ok(());
    }

    let mut seen = HashSet::new();
    for &scenario in &sync.cross_hart_lr_sc_scenarios {
        if !seen.insert(scenario) {
            return Err(GenerationError::DuplicateCrossHartLrScScenario { scenario });
        }
    }

    let extension = "Zalrsc";
    if !testcase_config.extension_counts.contains_key(extension) {
        return Err(GenerationError::CrossHartLrScExtensionNotExplicit { extension });
    }
    if !extension_intersection_contains(extensions, extension) {
        return Err(GenerationError::CrossHartLrScExtensionUnsupported { extension });
    }

    if sync
        .cross_hart_lr_sc_scenarios
        .iter()
        .any(|scenario| scenario.uses_amo_writer())
    {
        let extension = "Zaamo";
        if !testcase_config.extension_counts.contains_key(extension) {
            return Err(GenerationError::CrossHartLrScExtensionNotExplicit { extension });
        }
        if !extension_intersection_contains(extensions, extension) {
            return Err(GenerationError::CrossHartLrScExtensionUnsupported { extension });
        }
    }

    if let Some(&store_conditional_scenario) = sync
        .cross_hart_lr_sc_scenarios
        .iter()
        .find(|scenario| scenario.uses_store_conditional_writer())
    {
        for (capability, available) in [
            (
                "eventuality_region",
                testcase_config
                    .random_config
                    .lr_sc_execution_config
                    .eventuality_region,
            ),
            (
                "reservation_set_has_no_external_writers",
                testcase_config
                    .random_config
                    .lr_sc_execution_config
                    .reservation_set_has_no_external_writers,
            ),
        ] {
            if !available {
                return Err(GenerationError::CrossHartLrScCapabilityMissing {
                    scenario: store_conditional_scenario,
                    capability,
                });
            }
        }
    }

    // Cross-hart finite-retry capsules use the same architectural eventuality
    // contract as the local constrained-success loop.  The peer may have
    // completed its one invalidating write before the retry phase, but the
    // retry region itself must still be free of external writers and have a
    // finite progress guarantee.  Checking only a peer SC-writer scenario
    // above left `ExternalStoreThenFiniteRetry` and
    // `NoExternalWriterFiniteRetry` able to generate an unproven retry loop;
    // such cases later surfaced as execution/evidence failures rather than a
    // configuration error.
    if let Some(&finite_retry_scenario) = sync
        .cross_hart_lr_sc_scenarios
        .iter()
        .find(|scenario| scenario.uses_finite_victim_retry())
    {
        for (capability, available) in [
            (
                "eventuality_region",
                testcase_config
                    .random_config
                    .lr_sc_execution_config
                    .eventuality_region,
            ),
            (
                "reservation_set_has_no_external_writers",
                testcase_config
                    .random_config
                    .lr_sc_execution_config
                    .reservation_set_has_no_external_writers,
            ),
        ] {
            if !available {
                return Err(GenerationError::CrossHartLrScCapabilityMissing {
                    scenario: finite_retry_scenario,
                    capability,
                });
            }
        }
    }

    if let Some(&scenario) = sync
        .cross_hart_lr_sc_scenarios
        .iter()
        .find(|scenario| scenario.writes_different_address_within_reservation_set())
    {
        if !matches!(
            sync.lr_sc_reservation_set_strategy,
            Some(LrScReservationSetStrategy::NaturallyAligned64Bytes)
                | Some(LrScReservationSetStrategy::NaturallyAligned128Bytes)
        ) {
            return Err(
                GenerationError::CrossHartLrScReservationSetStrategyUnavailable {
                    scenario,
                    strategy: sync.lr_sc_reservation_set_strategy,
                },
            );
        }
    }

    let required_shape_extensions: &[&str] = match sync.lr_sc_reservation_set_strategy {
        None
        | Some(LrScReservationSetStrategy::Unknown)
        | Some(LrScReservationSetStrategy::ExactAccess) => &[],
        Some(LrScReservationSetStrategy::NaturallyAligned64Bytes) => &["Za64rs", "Za128rs"],
        Some(LrScReservationSetStrategy::NaturallyAligned128Bytes) => &["Za128rs"],
    };
    for &extension in required_shape_extensions {
        if !testcase_config.extension_counts.contains_key(extension) {
            return Err(GenerationError::CrossHartLrScExtensionNotExplicit { extension });
        }
    }
    for &extension in required_shape_extensions {
        if !extension_intersection_contains(extensions, extension) {
            return Err(GenerationError::CrossHartLrScExtensionUnsupported { extension });
        }
    }
    if sync.lr_sc_reservation_set_strategy
        == Some(LrScReservationSetStrategy::NaturallyAligned128Bytes)
        && (testcase_config.extension_counts.contains_key("Za64rs")
            || extension_intersection_contains(extensions, "Za64rs"))
    {
        return Err(
            GenerationError::CrossHartLrScReservationSetStrategyConflict {
                strategy: LrScReservationSetStrategy::NaturallyAligned128Bytes,
                extension: "Za64rs",
            },
        );
    }

    Ok(())
}

fn validate_cross_hart_lr_sc_runtime_strategy(
    testcase_config: &TestCaseConfig,
    impls: &[String],
) -> Result<(), GenerationError> {
    let Some(requested) = testcase_config
        .multicore_sync_config()
        .and_then(|sync| sync.lr_sc_reservation_set_strategy)
    else {
        return Ok(());
    };
    let plugin_manager = PluginManager::global();
    for core_id in impls {
        let actual = plugin_manager
            .isa_profile(core_id, testcase_config.isa_base)
            .lr_sc_reservation_set_strategy;
        if actual != requested {
            return Err(
                GenerationError::CrossHartLrScReservationSetStrategyUnsupportedByImplementation {
                    core_id: core_id.clone(),
                    requested,
                    actual,
                },
            );
        }
    }
    Ok(())
}

fn normalized_instruction_mnemonic(instruction: &RiscvInstruction) -> String {
    normalized_text_mnemonic(&instruction.to_string())
}

fn inferred_instruction_memory_access_width_bytes(
    instruction: &RiscvInstruction,
    isa_base: ISABase,
) -> Option<usize> {
    inferred_memory_access_width_bytes(&normalized_instruction_mnemonic(instruction), isa_base)
}

fn inferred_memory_access_width_bytes(mnemonic: &str, isa_base: ISABase) -> Option<usize> {
    let mnemonic = mnemonic.to_ascii_lowercase().replace('.', "");
    if mnemonic.starts_with("amo") || mnemonic.starts_with("lr") || mnemonic.starts_with("sc") {
        let atomic_mnemonic = mnemonic
            .strip_suffix("aqrl")
            .or_else(|| mnemonic.strip_suffix("aq"))
            .or_else(|| mnemonic.strip_suffix("rl"))
            .unwrap_or(&mnemonic);
        return Some(
            if isa_base == ISABase::Rv64 && atomic_mnemonic.ends_with('q') {
                16
            } else if atomic_mnemonic.ends_with('d') {
                8
            } else {
                4
            },
        );
    }

    let is_one_of = |candidates: &[&str]| candidates.contains(&mnemonic.as_str());

    if is_one_of(&["lb", "lbu", "sb", "flb", "fsb", "clb", "clbu", "csb"]) {
        return Some(1);
    }
    if is_one_of(&["lh", "lhu", "sh", "flh", "fsh", "clh", "clhu", "csh"]) {
        return Some(2);
    }
    if is_one_of(&[
        "lw", "lwu", "sw", "flw", "fsw", "clw", "csw", "clwsp", "cswsp",
    ]) {
        return Some(4);
    }
    if is_one_of(&["ld", "sd", "fld", "fsd", "cld", "csd", "cldsp", "csdsp"]) {
        return Some(8);
    }

    None
}

fn filter_extensions_for_float_mode(
    extensions: IsaExtensions,
    float_extension: FloatExtension,
) -> IsaExtensions {
    riscv_fuzz_plugin_api::filter_extensions_for_float_choice(extensions, float_extension)
}

fn standard_float_chain(extensions: &IsaExtensions) -> (bool, bool, bool) {
    match extensions {
        IsaExtensions::Rv32(values) => (
            values.contains(&riscv_instruction::RV32Extensions::F),
            values.contains(&riscv_instruction::RV32Extensions::D),
            values.contains(&riscv_instruction::RV32Extensions::Q),
        ),
        IsaExtensions::Rv64(values) => (
            values.contains(&riscv_instruction::RV64Extensions::F),
            values.contains(&riscv_instruction::RV64Extensions::D),
            values.contains(&riscv_instruction::RV64Extensions::Q),
        ),
    }
}

pub fn extensions_for_config(
    impls: &[String],
    testcase_config: &TestCaseConfig,
) -> Result<IsaExtensions, GenerationError> {
    let plugin_manager = PluginManager::global();
    let isa_profile = plugin_manager.isa_profile(&impls[0], testcase_config.isa_base);

    match testcase_config.float_extension {
        FloatExtension::None => {}
        FloatExtension::F => {
            if !isa_profile.supports_float_choice(FloatExtension::F) {
                return Err(GenerationError::RequestedFloatUnsupported {
                    isa_base: testcase_config.isa_base,
                    choice: FloatExtension::F,
                });
            }
        }
        FloatExtension::FD => {
            if !isa_profile.supports_float_choice(FloatExtension::FD) {
                return Err(GenerationError::RequestedDoubleUnsupported {
                    isa_base: testcase_config.isa_base,
                });
            }
        }
        FloatExtension::FDQ => {
            if !isa_profile.supports_float_choice(FloatExtension::FDQ) {
                return Err(GenerationError::RequestedQuadUnsupported {
                    isa_base: testcase_config.isa_base,
                });
            }
        }
    }

    let extensions = filter_extensions_for_float_mode(
        plugin_manager.extensions_for_impls(impls, testcase_config.isa_base),
        testcase_config.float_extension,
    );
    // Keep the provider capability intersection available to planning and
    // metadata, but do not pass GNU-unspellable metadata extensions into the
    // executable testcase.  Otherwise an unrelated strategy cell can fail
    // before execution solely because the assembler rejects (for example)
    // Smdbltrp/Zalasr in its -march string.  Directed cells that explicitly
    // request such an extension still fail closed later when their required
    // target cannot be materialized.
    let extensions = riscv_fuzz_toolchain::march::filter_extensions_for_gnu_assembler(extensions);
    let (has_f, has_d, has_q) = standard_float_chain(&extensions);
    match testcase_config.float_extension {
        FloatExtension::None => {}
        FloatExtension::F if !has_f => {
            return Err(GenerationError::RequestedFloatUnsupported {
                isa_base: testcase_config.isa_base,
                choice: FloatExtension::F,
            });
        }
        FloatExtension::FD if !(has_f && has_d) => {
            return Err(GenerationError::RequestedDoubleUnsupported {
                isa_base: testcase_config.isa_base,
            });
        }
        FloatExtension::FDQ if !(has_f && has_d && has_q) => {
            return Err(GenerationError::RequestedQuadUnsupported {
                isa_base: testcase_config.isa_base,
            });
        }
        FloatExtension::F | FloatExtension::FD | FloatExtension::FDQ => {}
    }
    Ok(extensions)
}

/// Resolve the executable extension set for a public generation convenience
/// API.  Ordinary single-hart generation follows the requested float mode.
/// Sealed multi-hart generation first validates that explicit request, then
/// keeps every assembler-usable extension in the selected providers'
/// intersection so a fully observed FP/vector fragment is not accidentally
/// hidden by an ordinary random-workload count setting.
fn provider_generation_extensions_for_config(
    impls: &[String],
    testcase_config: &TestCaseConfig,
) -> Result<IsaExtensions, GenerationError> {
    let requested_extensions = extensions_for_config(impls, testcase_config)?;
    if !testcase_config.is_multihart() {
        return Ok(requested_extensions);
    }

    let generation_config = crate::generation_policy::config_for_generation_policy(
        DifferentialGenerationPolicy::PortableDeterministic,
        testcase_config,
    );
    let provider_extensions =
        PluginManager::global().extensions_for_impls(impls, testcase_config.isa_base);
    Ok(crate::generation_policy::extensions_for_generation_policy(
        DifferentialGenerationPolicy::PortableDeterministic,
        &generation_config,
        provider_extensions,
    ))
}

/// 为给定的 isa_base 和请求的内存大小，计算所有实现共同可用的内存范围
///
/// # 参数要求
/// 1. 请求的内存大小能放入所有实现程序内存范围的交集
/// 2. 请求的内存大小是字对齐的(是word_size的整数倍)
/// 3. 请求的内存大小大于等于该isa_base最大指令访问宽度
///
/// # 保证
/// 1. 所有实现得到完全相同的物理起止地址和内存大小
/// 2. 内存范围对齐且有效。RV32 的程序内存起点按 8 字节对齐，以覆盖
///    RV32 Zacas AMOCAS.D 和双精度 fixed-width access；RV64 按 16 字节对齐，
///    以覆盖 AMOCAS.Q（以及同宽的其它 fixed-width memory access）。
/// 3. 内存范围足够大，可以执行任何指令
///
/// # 注意
/// 使用者需要确保指令访问的地址在范围内。例如，如果范围是闭区间 [0x80000000, 0x8000001F]（大小32字节），
/// 指令 `LW x1, 0(x2)` 中 x2 的值应该在 [0x80000000, 0x8000001C] 范围内，这样访问地址
/// 0x8000001C + 4 = 0x80000020 才不会越界。
/// 这个限制通过 `MemoryAccessConfig::memory_base_address_range` 来保证。
///
/// # 返回值
/// BTreeMap 的值是闭区间 [start, end]，即 start 和 end 都是合法的可访问地址。
/// 所有 map 项的值相同，以保证同一测试在不同 provider 上使用相同地址。
pub fn mem_range(
    impls: &[String],
    isa_base: ISABase,
    mem_size: u64,
) -> Result<BTreeMap<String, (u64, u64)>, MemRangeError> {
    let plugin_manager = PluginManager::global();
    if impls.is_empty() {
        return Err(MemRangeError::NoImplementations);
    }

    // Relocating the same logical BaseAddress independently to
    // each provider's high end changes ordinary initialization writes (and
    // the addresses used by the program) before the diff can compare the
    // executions.  Use the intersection of all advertised program-memory
    // ranges so every provider receives the exact same physical window.
    let mut common_start = 0u64;
    let mut common_end = u64::MAX;
    let mut common_ranges = vec![(0u64, u64::MAX)];
    for impl_ref in impls {
        let Some((start, end)) = plugin_manager.try_program_mem_range(impl_ref) else {
            return Err(MemRangeError::NoImplementations);
        };
        common_start = common_start.max(start);
        common_end = common_end.min(end);
        // A provider's program-memory range can be an envelope around
        // disjoint RAM windows (Spike also maps low-address DUT RAM). Never
        // allocate into a gap merely because it is inside that envelope.
        let plugin = plugin_manager
            .try_plugin(impl_ref)
            .ok_or(MemRangeError::NoImplementations)?;
        let declared_ram = plugin
            .metadata()
            .strict_multihart_facts
            .as_ref()
            .filter(|facts| !facts.ordinary_ram_ranges.is_empty());
        let provider_ranges = match declared_ram {
            Some(facts) => facts
                .ordinary_ram_ranges
                .iter()
                .filter_map(|&(ram_start, ram_end)| {
                    let ram_end = ram_end.checked_sub(1)?;
                    let lower = start.max(ram_start);
                    let upper = end.min(ram_end);
                    (lower <= upper).then_some((lower, upper))
                })
                .collect::<Vec<_>>(),
            None => vec![(start, end)],
        };
        common_ranges = common_ranges
            .iter()
            .flat_map(|&(common_lower, common_upper)| {
                provider_ranges.iter().filter_map(move |&(lower, upper)| {
                    let lower = lower.max(common_lower);
                    let upper = upper.min(common_upper);
                    (lower <= upper).then_some((lower, upper))
                })
            })
            .collect();
        common_ranges.sort_unstable();
        common_ranges.dedup();
    }
    if common_start > common_end {
        return Err(MemRangeError::NoCommonMemoryRange {
            start: common_start,
            end: common_end,
        });
    }
    if common_ranges.is_empty() {
        return Err(MemRangeError::NoCommonOrdinaryRamRange {
            providers: impls.to_vec(),
        });
    }

    let program_memory_alignment =
        program_memory_alignment(isa_base, isa_base.word_size() as u64);
    let available = common_ranges
        .iter()
        .filter_map(|&(start, end)| {
            align_up(start, program_memory_alignment)
                .filter(|start| *start <= end)
                .and_then(|start| end.checked_sub(start))
                .map(|span| span.saturating_add(1))
        })
        .max()
        .unwrap_or(0);
    if mem_size > available {
        return Err(MemRangeError::MemorySizeExceedsAvailable {
            requested: mem_size,
            available,
        });
    }

    let word_size = isa_base.word_size() as u64;
    if !mem_size.is_multiple_of(word_size) {
        return Err(MemRangeError::MemoryNotWordAligned {
            size: mem_size,
            word_size,
        });
    }

    let max_access_width = isa_base.instruction_max_access_width() as u64;
    if mem_size < max_access_width {
        return Err(MemRangeError::MemorySizeTooSmall {
            size: mem_size,
            width: max_access_width,
        });
    }

    // The logical stream normalizer aligns AMOCAS.Q/other 16-byte fixed
    // accesses relative to the testcase window.  Its common physical base
    // must carry that alignment too.  Place the requested window as high as
    // possible inside the common interval, with the same physical range for
    // every provider.
    let common_window_start = common_ranges
        .iter()
        .filter_map(|&(start, end)| {
            let last_possible_start = end.checked_sub(mem_size - 1)?;
            let aligned = (last_possible_start / program_memory_alignment)
                * program_memory_alignment;
            (aligned >= start).then_some(aligned)
        })
        .max()
        .ok_or(MemRangeError::MemorySizeExceedsAvailable {
            requested: mem_size,
            available,
        })?;
    let common_window_end = common_window_start + (mem_size - 1);
    let mut result = BTreeMap::new();
    for impl_ref in impls {
        result.insert(
            impl_ref.clone(),
            (common_window_start, common_window_end),
        );
    }

    for (start, end) in result.values() {
        let actual_size = end - start + 1;
        if actual_size != mem_size {
            return Err(MemRangeError::MemoryRangeSizeMismatch {
                actual: actual_size,
                expected: mem_size,
            });
        }
    }

    Ok(result)
}

fn align_up(value: u64, alignment: u64) -> Option<u64> {
    if alignment <= 1 {
        return Some(value);
    }
    let remainder = value % alignment;
    if remainder == 0 {
        Some(value)
    } else {
        value.checked_add(alignment - remainder)
    }
}

/// Alignment of the provider-specific base added to every logical testcase
/// address.  The instruction generator may select a 16-byte natural address
/// for AMOCAS.Q or another 16-byte fixed access; the physical translation
/// must preserve that phase.
fn program_memory_alignment(isa_base: ISABase, word_size: u64) -> u64 {
    match isa_base {
        ISABase::Rv32 => word_size.max(8),
        ISABase::Rv64 => 16,
    }
}

pub(crate) fn base_memory_access_window(
    testcase_config: &TestCaseConfig,
) -> Result<MemoryAccessWindow, GenerationError> {
    let max_access_width = testcase_config.isa_base.instruction_max_access_width() as u64;
    let (offset_min, offset_max) = testcase_config
        .random_config
        .memory_access_config
        .memory_offset_immediate_range;
    let register_min = if offset_min < 0 {
        let neg = offset_min
            .checked_neg()
            .ok_or(GenerationError::InvalidMemAccessOffset {
                min: offset_min,
                max: offset_max,
                mem_size: testcase_config.mem_size,
                width: max_access_width,
            })?;
        u64::try_from(neg).map_err(|_| GenerationError::InvalidMemAccessOffset {
            min: offset_min,
            max: offset_max,
            mem_size: testcase_config.mem_size,
            width: max_access_width,
        })?
    } else {
        0
    };
    let mem_upper_limit =
        testcase_config
            .mem_size
            .checked_sub(1)
            .ok_or(GenerationError::InvalidMemAccessOffset {
                min: offset_min,
                max: offset_max,
                mem_size: testcase_config.mem_size,
                width: max_access_width,
            })?;
    let access_limit_i128 = i128::from(testcase_config.mem_size)
        - i128::from(max_access_width)
        - i128::from(offset_max);
    if access_limit_i128 < 0 {
        return Err(GenerationError::InvalidMemAccessOffset {
            min: offset_min,
            max: offset_max,
            mem_size: testcase_config.mem_size,
            width: max_access_width,
        });
    }
    let register_max_i128 = access_limit_i128.min(i128::from(mem_upper_limit));
    if register_max_i128 < i128::from(register_min) {
        return Err(GenerationError::InvalidMemAccessOffset {
            min: offset_min,
            max: offset_max,
            mem_size: testcase_config.mem_size,
            width: max_access_width,
        });
    }

    Ok(MemoryAccessWindow {
        register_min,
        register_max: register_max_i128 as u64,
        offset_min,
        offset_max,
        max_access_width,
    })
}

pub(crate) fn random_config_for_window(
    testcase_config: &TestCaseConfig,
    register_min: u64,
    register_max: u64,
) -> RandomConfig {
    let mut config = testcase_config.random_config.clone();
    let xlen = match testcase_config.isa_base {
        ISABase::Rv32 => riscv_instruction_types::XLen::X32,
        ISABase::Rv64 => riscv_instruction_types::XLen::X64,
    };
    let flen = match testcase_config.float_extension {
        FloatExtension::None => None,
        FloatExtension::F => Some(riscv_instruction_types::FLen::F32),
        FloatExtension::FD => Some(riscv_instruction_types::FLen::F64),
        FloatExtension::FDQ => Some(riscv_instruction_types::FLen::F128),
    };
    config.isa_profile = riscv_instruction_types::IsaProfile::new(xlen, flen);
    config.memory_access_config.memory_base_address_range = (register_min, register_max);
    config
}

const MAX_RUNTIME_MEMORY_FOOTPRINT_BYTES: u64 = 16;

fn reserve_floating_point_source_scratch(
    testcase_config: &TestCaseConfig,
    hart_count: u32,
    mem_window: MemoryAccessWindow,
    register_min: u64,
    register_max: &mut u64,
) -> Result<(), GenerationError> {
    let Some((scratch_start, scratch_end)) = testcase_config
        .random_config
        .floating_point_execution_config
        .source_scratch_memory_address_range
    else {
        return Ok(());
    };
    let required_bytes = 16u64.checked_mul(u64::from(hart_count)).ok_or(
        GenerationError::InvalidFloatingPointSourceScratch {
            start: scratch_start,
            end: scratch_end,
            mem_size: testcase_config.mem_size,
            required_bytes: u64::MAX,
            hart_count,
        },
    )?;
    let available_bytes = scratch_end
        .checked_sub(scratch_start)
        .and_then(|difference| difference.checked_add(1));
    if scratch_end >= testcase_config.mem_size
        || available_bytes.is_none_or(|available| available < required_bytes)
    {
        return Err(GenerationError::InvalidFloatingPointSourceScratch {
            start: scratch_start,
            end: scratch_end,
            mem_size: testcase_config.mem_size,
            required_bytes,
            hart_count,
        });
    }

    let ordinary_max = i128::from(scratch_start)
        - i128::from(MAX_RUNTIME_MEMORY_FOOTPRINT_BYTES)
        - i128::from(mem_window.offset_max);
    if ordinary_max < i128::from(register_min) {
        return Err(
            GenerationError::FloatingPointSourceScratchConsumesMemoryWindow {
                scratch_start,
                offset_min: mem_window.offset_min,
                offset_max: mem_window.offset_max,
                width: MAX_RUNTIME_MEMORY_FOOTPRINT_BYTES,
            },
        );
    }
    *register_max = (*register_max).min(ordinary_max as u64);
    Ok(())
}

fn reserve_vector_operand_scratch(
    testcase_config: &TestCaseConfig,
    hart_count: u32,
    mem_window: MemoryAccessWindow,
    register_min: u64,
    register_max: &mut u64,
) -> Result<(), GenerationError> {
    let vector = &testcase_config.random_config.vector_execution_config;
    let Some((scratch_start, scratch_end)) = vector.operand_scratch_memory_address_range else {
        return Ok(());
    };
    let bytes_per_hart = u64::from(vector.vlen_bits / 8);
    let required_bytes = if vector.state_enabled {
        bytes_per_hart.checked_mul(u64::from(hart_count)).ok_or(
            GenerationError::InvalidVectorOperandScratch {
                start: scratch_start,
                end: scratch_end,
                mem_size: testcase_config.mem_size,
                required_bytes: u64::MAX,
                hart_count,
                vlen_bits: vector.vlen_bits,
            },
        )?
    } else {
        // The configured operand patterns still require a non-overlapping range for
        // RandomConfig validation, but a disabled vector execution domain consumes no
        // per-hart VLEN-sized runtime slices.
        1
    };
    let available_bytes = scratch_end
        .checked_sub(scratch_start)
        .and_then(|difference| difference.checked_add(1));
    if (vector.state_enabled && bytes_per_hart == 0)
        || scratch_end >= testcase_config.mem_size
        || available_bytes.is_none_or(|available| available < required_bytes)
    {
        return Err(GenerationError::InvalidVectorOperandScratch {
            start: scratch_start,
            end: scratch_end,
            mem_size: testcase_config.mem_size,
            required_bytes,
            hart_count,
            vlen_bits: vector.vlen_bits,
        });
    }

    let ordinary_max = i128::from(scratch_start)
        - i128::from(MAX_RUNTIME_MEMORY_FOOTPRINT_BYTES)
        - i128::from(mem_window.offset_max);
    if ordinary_max < i128::from(register_min) {
        return Err(GenerationError::VectorOperandScratchConsumesMemoryWindow {
            scratch_start,
            offset_min: mem_window.offset_min,
            offset_max: mem_window.offset_max,
            width: MAX_RUNTIME_MEMORY_FOOTPRINT_BYTES,
        });
    }
    *register_max = (*register_max).min(ordinary_max as u64);
    Ok(())
}

pub fn generate_random_testcase(
    impls: &[String],
    testcase_config: TestCaseConfig,
) -> Result<GeneratedTestCase, GenerationError> {
    let extensions = provider_generation_extensions_for_config(impls, &testcase_config)?;
    let policy = testcase_config
        .is_multihart()
        .then_some(DifferentialGenerationPolicy::General);
    generate_random_testcase_with_extensions_for_policy(impls, testcase_config, extensions, policy)
}

pub fn generate_random_testcase_with_extensions(
    impls: &[String],
    testcase_config: TestCaseConfig,
    extensions: IsaExtensions,
) -> Result<GeneratedTestCase, GenerationError> {
    let policy = testcase_config
        .is_multihart()
        .then_some(DifferentialGenerationPolicy::General);
    generate_random_testcase_with_extensions_for_policy(impls, testcase_config, extensions, policy)
}

/// Generate a testcase for an explicitly selected internal generation policy.
///
/// The ordinary public generation entry points use the broad generator and
/// leave result comparison to the multi-provider runner. Specialized policy
/// values remain available to callers that explicitly request them.
pub fn generate_random_testcase_for_policy(
    impls: &[String],
    testcase_config: TestCaseConfig,
    policy: DifferentialGenerationPolicy,
) -> Result<GeneratedTestCase, GenerationError> {
    generate_random_testcase_for_policy_with_coverage_slot(impls, testcase_config, policy, None)
}

/// Policy-aware generation using the implementation-derived extension
/// intersection and an internal exact-shared coverage slot.
pub fn generate_random_testcase_for_policy_with_coverage_slot(
    impls: &[String],
    testcase_config: TestCaseConfig,
    policy: DifferentialGenerationPolicy,
    exact_shared_coverage_slot: Option<u64>,
) -> Result<GeneratedTestCase, GenerationError> {
    generate_random_testcase_for_policy_with_coverage_slot_and_atomic_pma(
        impls,
        testcase_config,
        policy,
        exact_shared_coverage_slot,
        crate::atomic_pma::ExactAtomicPmaEligibility::unrestricted(),
    )
}

pub fn generate_random_testcase_for_policy_with_coverage_slot_and_atomic_pma(
    impls: &[String],
    mut testcase_config: TestCaseConfig,
    policy: DifferentialGenerationPolicy,
    exact_shared_coverage_slot: Option<u64>,
    atomic_pma_eligibility: crate::atomic_pma::ExactAtomicPmaEligibility,
) -> Result<GeneratedTestCase, GenerationError> {
    let requested_config = testcase_config.clone();
    if matches!(policy, DifferentialGenerationPolicy::ConcurrencyLitmus) {
        crate::generation_policy::validate_generation_policy_with_oracle(
            policy,
            Some(DifferentialComparisonOracle::LegalVariation),
            &testcase_config,
        )?;
    }
    if matches!(policy, DifferentialGenerationPolicy::PortableDeterministic) {
        testcase_config = crate::generation_policy::config_for_generation_policy(
            DifferentialGenerationPolicy::PortableDeterministic,
            &testcase_config,
        );
    }
    let extensions = provider_generation_extensions_for_config(impls, &requested_config)?;
    generate_random_testcase_with_extensions_for_policy_and_coverage_slot_and_atomic_pma(
        impls,
        testcase_config,
        extensions,
        Some(policy),
        exact_shared_coverage_slot,
        atomic_pma_eligibility,
    )
}

/// Generate a testcase while applying the candidate-domain restrictions of a
/// differential generation policy before the instruction crate samples a
/// target.
///
/// `policy` is optional for ordinary callers. A multi-hart call with `None`
/// uses `General`: generation does not predict cross-hart results or reject
/// inputs based on a locally modelled schedule or memory outcome.
/// The single product entry point for multi-hart differential input generation.
///
/// A multi-hart input is built around exactly one typed shared-interaction
/// capsule per hart chosen from the instruction crates' strict unique-output
/// protocol domain.  The per-hart ordinary instruction stream is restricted to
/// protocol scaffolding, so the complete normalized comparison projection has
/// one architecturally specified result: the two harts cannot race on a value
/// whose winner would otherwise be free to differ between implementations.
///
/// `atomic_pma_eligibility` must come from the selected providers' declared
/// platform facts.  When a fact is missing the affected protocol is simply not
/// materialized, and if no protocol is admissible the call fails closed with a
/// platform-contract error instead of guessing a device layout.
pub fn generate_protocol_multihart_testcase(
    impls: &[String],
    testcase_config: TestCaseConfig,
    exact_shared_coverage_slot: Option<u64>,
    atomic_pma_eligibility: crate::atomic_pma::ExactAtomicPmaEligibility,
) -> Result<GeneratedTestCase, GenerationError> {
    let extensions = provider_generation_extensions_for_config(impls, &testcase_config)?;
    let generation_config = crate::generation_policy::config_for_generation_policy(
        DifferentialGenerationPolicy::PortableDeterministic,
        &testcase_config,
    );
    generate_protocol_multihart_testcase_with_extensions(
        impls,
        generation_config,
        extensions,
        exact_shared_coverage_slot,
        atomic_pma_eligibility,
    )
}

/// Generate a sealed multi-hart testcase using the caller's final provider ISA
/// intersection after generation-policy adjustment. Passing the extension set
/// through this boundary keeps fragment admission, provider initialization and
/// the persisted testcase march on the same architecture contract.
pub fn generate_protocol_multihart_testcase_with_extensions(
    impls: &[String],
    testcase_config: TestCaseConfig,
    extensions: IsaExtensions,
    exact_shared_coverage_slot: Option<u64>,
    atomic_pma_eligibility: crate::atomic_pma::ExactAtomicPmaEligibility,
) -> Result<GeneratedTestCase, GenerationError> {
    generate_protocol_multihart_testcase_with_extensions_and_coverage_snapshot(
        impls,
        testcase_config,
        extensions,
        exact_shared_coverage_slot,
        atomic_pma_eligibility,
        &riscv_instruction::fragments::FragmentCoverageSnapshot::default(),
    )
}

/// Provider-bound multi-hart generation using persisted run-level coverage
/// feedback. The snapshot is a generation input only; callers update it after
/// observing execution stages, never when a target is merely selected.
pub fn generate_protocol_multihart_testcase_with_extensions_and_coverage_snapshot(
    impls: &[String],
    testcase_config: TestCaseConfig,
    extensions: IsaExtensions,
    exact_shared_coverage_slot: Option<u64>,
    atomic_pma_eligibility: crate::atomic_pma::ExactAtomicPmaEligibility,
    coverage_snapshot: &riscv_instruction::fragments::FragmentCoverageSnapshot,
) -> Result<GeneratedTestCase, GenerationError> {
    generate_protocol_multihart_testcase_with_extensions_and_coverage_snapshot_and_scheduler_state(
        impls,
        testcase_config,
        extensions,
        exact_shared_coverage_slot,
        atomic_pma_eligibility,
        coverage_snapshot,
        None,
    )
}

/// Provider-bound multi-hart generation with both execution feedback and
/// caller-owned cross-call target rotation state. The state is advanced by
/// scheduling, not by testcase execution; callers should persist it even when
/// a selected target fails its bounded construction attempts.
pub fn generate_protocol_multihart_testcase_with_extensions_and_coverage_snapshot_and_scheduler_state(
    impls: &[String],
    testcase_config: TestCaseConfig,
    extensions: IsaExtensions,
    exact_shared_coverage_slot: Option<u64>,
    atomic_pma_eligibility: crate::atomic_pma::ExactAtomicPmaEligibility,
    coverage_snapshot: &riscv_instruction::fragments::FragmentCoverageSnapshot,
    scheduler_state: Option<&mut riscv_instruction::fragments::FragmentCoverageSchedulerState>,
) -> Result<GeneratedTestCase, GenerationError> {
    if !testcase_config.is_multihart() {
        return Err(GenerationError::GenerationPolicyViolation {
            policy: DifferentialGenerationPolicy::PortableDeterministic
                .as_str()
                .to_string(),
            details: "paired-fragment generation requires a multi-hart testcase".to_string(),
        });
    }
    if extensions.isa_base() != testcase_config.isa_base {
        return Err(GenerationError::ComparisonOracleUnsupported {
            details: "multi-hart fragment ISA extensions do not match the testcase ISA base".into(),
        });
    }
    generate_random_testcase_with_extensions_for_policy_and_coverage_slot_and_atomic_pma_and_fragment_coverage_and_scheduler_state(
        impls,
        testcase_config,
        extensions,
        Some(DifferentialGenerationPolicy::PortableDeterministic),
        exact_shared_coverage_slot,
        atomic_pma_eligibility,
        Some(coverage_snapshot),
        scheduler_state,
    )
}

pub fn generate_random_testcase_with_extensions_for_policy(
    impls: &[String],
    testcase_config: TestCaseConfig,
    extensions: IsaExtensions,
    policy: Option<DifferentialGenerationPolicy>,
) -> Result<GeneratedTestCase, GenerationError> {
    generate_random_testcase_with_extensions_for_policy_and_coverage_slot(
        impls,
        testcase_config,
        extensions,
        policy,
        None,
    )
}

/// Policy-aware testcase generation with an internal deterministic coverage
/// slot.  The slot is intentionally separate from [`TestCaseConfig`]: it is
/// runner bookkeeping, not a persisted/user-visible generation option.
pub fn generate_random_testcase_with_extensions_for_policy_and_coverage_slot(
    impls: &[String],
    testcase_config: TestCaseConfig,
    extensions: IsaExtensions,
    policy: Option<DifferentialGenerationPolicy>,
    exact_shared_coverage_slot: Option<u64>,
) -> Result<GeneratedTestCase, GenerationError> {
    generate_random_testcase_with_extensions_for_policy_and_coverage_slot_and_atomic_pma(
        impls,
        testcase_config,
        extensions,
        policy,
        exact_shared_coverage_slot,
        crate::atomic_pma::ExactAtomicPmaEligibility::unrestricted(),
    )
}

/// Policy-aware generation with an internal provider-pair atomic-PMA gate.
/// `atomic_pma_eligibility` is runner-derived metadata, not a user-facing
/// switch.  When false, only the ordinary exact shared families are sampled;
/// no AMO/CAS/LRSC capsule is materialized.
pub fn generate_random_testcase_with_extensions_for_policy_and_coverage_slot_and_atomic_pma(
    impls: &[String],
    testcase_config: TestCaseConfig,
    extensions: IsaExtensions,
    policy: Option<DifferentialGenerationPolicy>,
    exact_shared_coverage_slot: Option<u64>,
    atomic_pma_eligibility: crate::atomic_pma::ExactAtomicPmaEligibility,
) -> Result<GeneratedTestCase, GenerationError> {
    generate_random_testcase_with_extensions_for_policy_and_coverage_slot_and_atomic_pma_and_fragment_coverage(
        impls,
        testcase_config,
        extensions,
        policy,
        exact_shared_coverage_slot,
        atomic_pma_eligibility,
        None,
    )
}

/// Internal variant that threads a caller-maintained fragment coverage
/// snapshot through the existing generator. Non-multi-hart callers ignore it.
pub fn generate_random_testcase_with_extensions_for_policy_and_coverage_slot_and_atomic_pma_and_fragment_coverage(
    impls: &[String],
    testcase_config: TestCaseConfig,
    extensions: IsaExtensions,
    policy: Option<DifferentialGenerationPolicy>,
    exact_shared_coverage_slot: Option<u64>,
    atomic_pma_eligibility: crate::atomic_pma::ExactAtomicPmaEligibility,
    fragment_coverage_snapshot: Option<&riscv_instruction::fragments::FragmentCoverageSnapshot>,
) -> Result<GeneratedTestCase, GenerationError> {
    generate_random_testcase_with_extensions_for_policy_and_coverage_slot_and_atomic_pma_and_fragment_coverage_and_scheduler_state(
        impls,
        testcase_config,
        extensions,
        policy,
        exact_shared_coverage_slot,
        atomic_pma_eligibility,
        fragment_coverage_snapshot,
        None,
    )
}

/// Internal variant that also threads caller-maintained scheduler rotation
/// state through multi-hart composition. Non-multi-hart callers ignore it.
pub fn generate_random_testcase_with_extensions_for_policy_and_coverage_slot_and_atomic_pma_and_fragment_coverage_and_scheduler_state(
    impls: &[String],
    mut testcase_config: TestCaseConfig,
    extensions: IsaExtensions,
    policy: Option<DifferentialGenerationPolicy>,
    exact_shared_coverage_slot: Option<u64>,
    atomic_pma_eligibility: crate::atomic_pma::ExactAtomicPmaEligibility,
    fragment_coverage_snapshot: Option<&riscv_instruction::fragments::FragmentCoverageSnapshot>,
    scheduler_state: Option<&mut riscv_instruction::fragments::FragmentCoverageSchedulerState>,
) -> Result<GeneratedTestCase, GenerationError> {
    let policy = policy.or_else(|| {
        testcase_config
            .is_multihart()
            .then_some(DifferentialGenerationPolicy::General)
    });
    // Multi-hart differential generation uses the strict unique-output
    // protocol domain built by the instruction crates. Required opcode targets
    // are routed into its request-derived exact scene slots below; typed
    // multi-hart family targets use their existing exact family builder.
    let is_multihart_input = testcase_config.is_multihart();
    if is_multihart_input {
        testcase_config.private_memory_per_hart = true;
        normalize_multihart_generation_for_unique_outputs(&mut testcase_config);
        if matches!(
            policy,
            Some(DifferentialGenerationPolicy::ConcurrencyLitmus)
        ) {
            return Err(GenerationError::GenerationPolicyViolation {
                policy: DifferentialGenerationPolicy::ConcurrencyLitmus
                    .as_str()
                    .to_string(),
                details: "multi-hart inputs are generated only from the strict unique-output protocol domain; a litmus input domain is no longer generated"
                    .to_string(),
            });
        }
    }
    // Keep the policy-aware generator fail-closed even when a library caller
    // bypasses the CLI/runner normalization step.  Ordinary multi-hart calls
    // arrive here with the deterministic policy automatically selected.  We
    // normalize that domain before validating it so a broad legacy sync
    // struct cannot force callers to learn a second set of policy switches.
    if matches!(
        policy,
        Some(DifferentialGenerationPolicy::PortableDeterministic)
    ) {
        testcase_config = crate::generation_policy::config_for_generation_policy(
            DifferentialGenerationPolicy::PortableDeterministic,
            &testcase_config,
        );
    }
    let extensions = match policy {
        Some(DifferentialGenerationPolicy::PortableDeterministic) => {
            crate::generation_policy::extensions_for_generation_policy(
                DifferentialGenerationPolicy::PortableDeterministic,
                &testcase_config,
                extensions,
            )
        }
        _ => extensions,
    };
    if is_multihart_input {
        crate::fragment_provider::bind_fragment_provider_contract(
            impls,
            &extensions,
            &mut testcase_config,
        )?;
    }
    let keep_complete_vector = testcase_config
        .fragment_provider_contract
        .as_ref()
        .and_then(|contract| contract.common_vlen_bits)
        .is_some();
    let extensions = if is_multihart_input && !keep_complete_vector {
        crate::generation_policy::extensions_for_multihart(extensions)
    } else {
        extensions
    };
    if matches!(
        policy,
        Some(DifferentialGenerationPolicy::PortableDeterministic)
    ) {
        // Every multi-hart input is built from the instruction crates' strict
        // protocol domain, so there is no separate ordinary-stream coverage
        // pass here: the protocol capsule carries the compared outputs.
        crate::generation_policy::validate_generation_policy_with_oracle(
            DifferentialGenerationPolicy::PortableDeterministic,
            None,
            &testcase_config,
        )?;
    }
    if let Some(sync) = testcase_config.multicore_sync_config() {
        validate_multicore_sync_config(sync)?;
    }
    if !matches!(policy, Some(DifferentialGenerationPolicy::General)) {
        validate_cross_hart_lr_sc_config(&testcase_config, &extensions)?;
        validate_cross_hart_lr_sc_runtime_strategy(&testcase_config, impls)?;
    }

    let mut rng = testcase_rng(testcase_config.seed);
    let hart_count = testcase_config.hart_count();
    let is_multihart = testcase_config.is_multihart();

    // Persist the complete protocol memory window in both testcase config and
    // instruction-crate config. Stateful strict validators need the full window
    // even when ordinary memory-base sampling uses a narrower interval.
    if is_multihart {
        let protocol_memory_address_range = Some((0, testcase_config.mem_size.saturating_sub(1)));
        if let crate::testcase::HartConfig::Multi { sync, .. } = &mut testcase_config.hart_config {
            if sync.protocol_memory_address_range.is_none() {
                sync.protocol_memory_address_range = protocol_memory_address_range;
            }

            // The vector-memory adapter observes only the scalar peer byte.
            // A masked vector target can update an implementation-dependent
            // subset of lanes, so it cannot be assigned the same typed result
            // contract without a lane-level oracle.  Keep the original typed
            // opcode and make this strategy domain deterministic by requiring
            // unmasked vector targets whenever the adapter is enabled.  The
            // adapter still rejects a masked target defensively; this setting
            // prevents seed-dependent generation failures before it is called.
            if sync.cross_hart_vector_memory_config.is_some() {
                testcase_config
                    .random_config
                    .vector_execution_config
                    .masked_operation_probability = 0.0;
            }
        }
    }

    let effective_mem_size = testcase_config.effective_memory_size_bytes()?;
    let mem_range = mem_range(impls, testcase_config.isa_base, effective_mem_size)?;

    let mem_window = base_memory_access_window(&testcase_config)?;
    // Strict generation receives the testcase's complete logical memory slice,
    // independently of the narrower address-base sampling interval. Runtime
    // materialization maps one copy per hart and applies each private stride.
    let mut register_min = mem_window.register_min;
    let mut register_max = mem_window.register_max;

    configure_execution_capsule_contracts(&mut testcase_config.random_config, &extensions, impls);
    // Reserve configured staging ranges before generating any stream. This
    // keeps ordinary memory bases outside floating/vector operand scratch space.
    reserve_floating_point_source_scratch(
        &testcase_config,
        hart_count,
        mem_window,
        register_min,
        &mut register_max,
    )?;
    reserve_vector_operand_scratch(
        &testcase_config,
        hart_count,
        mem_window,
        register_min,
        &mut register_max,
    )?;

    // If unaligned accesses are disallowed, force base registers onto a conservative
    // alignment boundary so loads/stores/AMOs don't spuriously trap.
    if testcase_config.unaligned_access_required == Some(false) {
        let align = mem_window.max_access_width.max(1);
        register_min = register_min.div_ceil(align).saturating_mul(align);
        register_max = (register_max / align).saturating_mul(align);
        if register_max < register_min {
            return Err(GenerationError::InvalidMemAccessOffset {
                min: mem_window.offset_min,
                max: mem_window.offset_max,
                mem_size: testcase_config.mem_size,
                width: mem_window.max_access_width,
            });
        }
    }

    let strict_base_alignment = (testcase_config.unaligned_access_required == Some(false))
        .then(|| testcase_config.isa_base.instruction_max_access_width() as u64);
    let stream_constraints = InstructionStreamGenerationConstraints {
        required_memory_alignment_bytes: strict_base_alignment.map(|bytes| bytes as u16),
        // A relocatable memory-base register must not also carry the random
        // target's data/destination value.  With overlapping configured
        // register windows, the old setup order loaded the provider-relative
        // address over that value and made a false cross-provider diff.  This
        // applies to single-hart streams as well: Spike and a DUT can map the
        // same logical window at different raw addresses even without a peer.
        // Rewrite the base before topology selection, then run the shared
        // cross-sequence repair after the complete testcase is materialized.
        avoid_memory_base_data_aliases: true,
    };

    let config = random_config_for_window(&testcase_config, register_min, register_max);

    if !testcase_config.required_multihart_family_targets.is_empty() {
        let testcase = generate_required_multihart_family_testcase(
            &mut rng,
            is_multihart_input,
            testcase_config,
            &extensions,
            mem_range,
            &config,
            impls,
        )?;
        // Required-family generation uses the typed instruction-crate path
        // and therefore bypasses the ordinary random candidate callback.
        // Apply the same realized policy/oracle gate before returning it so a
        // direct library caller cannot use a MOP, table-jump, shadow-stack,
        // CSR, or other family target without its owning protocol witness.
        if let Some(policy) =
            policy.filter(|policy| *policy != DifferentialGenerationPolicy::General)
        {
            let oracle = match policy {
                DifferentialGenerationPolicy::PortableDeterministic => {
                    Some(DifferentialComparisonOracle::Exact)
                }
                DifferentialGenerationPolicy::General
                | DifferentialGenerationPolicy::ConcurrencyLitmus => {
                    Some(DifferentialComparisonOracle::LegalVariation)
                }
            };
            crate::generation_policy::validate_generated_testcase_policy_with_oracle(
                policy, oracle, &testcase,
            )?;
        }
        return Ok(testcase);
    }

    // Every multi-hart differential input uses the strict unique-output
    // protocol capsule. Return before per-ISA sampling so no ordinary random
    // stream can introduce a schedule-dependent architectural result.
    if is_multihart_input {
        return build_fragment_only_multihart_testcase(
            &mut rng,
            testcase_config,
            &extensions,
            mem_range,
            &config,
            effective_mem_size,
            exact_shared_coverage_slot,
            &atomic_pma_eligibility,
            fragment_coverage_snapshot,
            scheduler_state,
        );
    }

    match testcase_config.isa_base {
        ISABase::Rv32 => {
            info!(
                "Extensions for RV32: {:?}",
                extensions
                    .as_rv32()
                    .expect("RV32 extensions expected for RV32 testcase")
            );
            let enabled_extensions = extensions
                .as_rv32()
                .expect("RV32 extensions expected for RV32 testcase");
            let counts = build_rv32_generation_counts(enabled_extensions, &testcase_config)?;
            let requested_sequences_per_hart = counts.values().sum::<usize>()
                + testcase_config
                    .required_instruction_targets
                    .values()
                    .map(Vec::len)
                    .sum::<usize>();
            let plan = ordered_generation_plan_with_required_instructions(
                testcase_config.isa_base,
                &counts,
                enabled_extensions,
                &testcase_config.extension_counts,
                &testcase_config.required_instruction_targets,
            )?;

            // The generator interface requires a candidate filter.  The
            // profile extension intersection covers ISA capability, while a
            // few wrappers have a narrower trap contract than Spike.  Keep
            // those wrapper-only trap instructions out of ordinary streams.
            let candidate_filter = candidate_filter_for_policy(impls, policy);
            let (hart_sequences, comparison_plan) = {
                let generated = generate_sequences_with_rng_filtered(
                    &mut rng,
                    &plan,
                    &config,
                    &candidate_filter,
                )?;
                validate_generated_instruction_capabilities(
                    &generated,
                    &extensions,
                    testcase_config.isa_base,
                )?;
                let mut generated = normalize_sequence_alignment(
                    generated,
                    testcase_config.isa_base,
                    strict_base_alignment,
                );
                riscv_instruction::multihart::apply_instruction_stream_generation_constraints(
                    &mut generated,
                    &config,
                    stream_constraints,
                )?;
                apply_instruction_crate_stream_dependencies(&mut generated, &config, &mut rng)?;
                let (generated, comparison_plan) = materialize_single_hart_comparison_plan(
                    generated,
                    testcase_config.isa_base,
                    &config,
                )?;
                (vec![generated], comparison_plan)
            };
            log_generated_instruction_counts(
                testcase_config.isa_base,
                requested_sequences_per_hart,
                &hart_sequences,
            );
            let init_program =
                generate_initialization_instructions_for_harts_with_rng_and_memory_size(
                    &extensions,
                    testcase_config.isa_base,
                    testcase_config.mem_size,
                    effective_mem_size,
                    &config,
                    hart_count,
                    None,
                    &mut rng,
                    false,
                )?;
            let harts = canonical_hart_programs_from_sequences(
                &init_program,
                hart_sequences,
                &comparison_plan.shared_base_address_sequence_indices,
            );

            let mut testcase = GeneratedTestCase {
                config: testcase_config,
                harts,
                mem_range,
                extensions: extensions.clone(),
                // The one-hart path also carries the typed comparison plan so
                // provider-relative relocation and derived PC values use the
                // same evidence gate as multi-hart streams.  Its empty peer
                // topology cannot enable a race exemption.
                multihart_sequence_plan: Some(comparison_plan),
            };
            testcase.repair_multihart_address_data_aliases();
            // Candidate filtering happens inside the instruction crate, but
            // stream constraints, dependency materialization, and address
            // repair run afterwards.  Recheck the final emitted test stream
            // at the engine boundary so a provider-specific trace surface
            // cannot re-enter through one of those post-generation paths.
            for hart in &testcase.harts {
                validate_provider_candidate_filter(&hart.test, &candidate_filter)?;
            }
            if let Some(policy) =
                policy.filter(|policy| *policy != DifferentialGenerationPolicy::General)
            {
                let oracle = match policy {
                    DifferentialGenerationPolicy::PortableDeterministic => {
                        Some(DifferentialComparisonOracle::Exact)
                    }
                    DifferentialGenerationPolicy::General
                    | DifferentialGenerationPolicy::ConcurrencyLitmus => {
                        Some(DifferentialComparisonOracle::LegalVariation)
                    }
                };
                crate::generation_policy::validate_generated_testcase_policy_with_oracle(
                    policy, oracle, &testcase,
                )?;
            }
            Ok(testcase)
        }
        ISABase::Rv64 => {
            info!(
                "Extensions for RV64: {:?}",
                extensions
                    .as_rv64()
                    .expect("RV64 extensions expected for RV64 testcase")
            );
            let enabled_extensions = extensions
                .as_rv64()
                .expect("RV64 extensions expected for RV64 testcase");
            let counts = build_rv64_generation_counts(enabled_extensions, &testcase_config)?;
            let requested_sequences_per_hart = counts.values().sum::<usize>()
                + testcase_config
                    .required_instruction_targets
                    .values()
                    .map(Vec::len)
                    .sum::<usize>();
            let plan = ordered_generation_plan_with_required_instructions(
                testcase_config.isa_base,
                &counts,
                enabled_extensions,
                &testcase_config.extension_counts,
                &testcase_config.required_instruction_targets,
            )?;

            // The generator interface requires a candidate filter.  The
            // profile extension intersection covers ISA capability, while a
            // few wrappers have a narrower trap contract than Spike.  Keep
            // those wrapper-only trap instructions out of ordinary streams.
            let candidate_filter = candidate_filter_for_policy(impls, policy);
            let (hart_sequences, comparison_plan) = {
                let generated = generate_sequences_with_rng_filtered(
                    &mut rng,
                    &plan,
                    &config,
                    &candidate_filter,
                )?;
                validate_generated_instruction_capabilities(
                    &generated,
                    &extensions,
                    testcase_config.isa_base,
                )?;
                let mut generated = normalize_sequence_alignment(
                    generated,
                    testcase_config.isa_base,
                    strict_base_alignment,
                );
                riscv_instruction::multihart::apply_instruction_stream_generation_constraints(
                    &mut generated,
                    &config,
                    stream_constraints,
                )?;
                apply_instruction_crate_stream_dependencies(&mut generated, &config, &mut rng)?;
                let (generated, comparison_plan) = materialize_single_hart_comparison_plan(
                    generated,
                    testcase_config.isa_base,
                    &config,
                )?;
                (vec![generated], comparison_plan)
            };
            log_generated_instruction_counts(
                testcase_config.isa_base,
                requested_sequences_per_hart,
                &hart_sequences,
            );
            let init_program =
                generate_initialization_instructions_for_harts_with_rng_and_memory_size(
                    &extensions,
                    testcase_config.isa_base,
                    testcase_config.mem_size,
                    effective_mem_size,
                    &config,
                    hart_count,
                    None,
                    &mut rng,
                    false,
                )?;
            let harts = canonical_hart_programs_from_sequences(
                &init_program,
                hart_sequences,
                &comparison_plan.shared_base_address_sequence_indices,
            );

            let mut testcase = GeneratedTestCase {
                config: testcase_config,
                harts,
                mem_range,
                extensions,
                multihart_sequence_plan: Some(comparison_plan),
            };
            testcase.repair_multihart_address_data_aliases();
            // Candidate filtering happens inside the instruction crate, but
            // stream constraints, dependency materialization, and address
            // repair run afterwards.  Recheck the final emitted test stream
            // at the engine boundary so a provider-specific trace surface
            // cannot re-enter through one of those post-generation paths.
            for hart in &testcase.harts {
                validate_provider_candidate_filter(&hart.test, &candidate_filter)?;
            }
            if let Some(policy) =
                policy.filter(|policy| *policy != DifferentialGenerationPolicy::General)
            {
                let oracle = match policy {
                    DifferentialGenerationPolicy::PortableDeterministic => {
                        Some(DifferentialComparisonOracle::Exact)
                    }
                    DifferentialGenerationPolicy::General
                    | DifferentialGenerationPolicy::ConcurrencyLitmus => {
                        Some(DifferentialComparisonOracle::LegalVariation)
                    }
                };
                crate::generation_policy::validate_generated_testcase_policy_with_oracle(
                    policy, oracle, &testcase,
                )?;
            }
            Ok(testcase)
        }
    }
}

fn configure_execution_capsule_contracts(
    config: &mut RandomConfig,
    extensions: &IsaExtensions,
    impls: &[String],
) {
    let spike_only = impls.len() == 1 && impls[0] == "spike";
    let (machine_mode_csr_access, rnmi_return, debug_return, bounded_wait) = match &extensions {
        IsaExtensions::Rv32(enabled) => {
            let has = |extension| enabled.contains(&extension);
            (
                has(riscv_instruction::RV32Extensions::Zicsr),
                has(riscv_instruction::RV32Extensions::Sm)
                    && has(riscv_instruction::RV32Extensions::Smrnmi)
                    && has(riscv_instruction::RV32Extensions::Zicsr),
                has(riscv_instruction::RV32Extensions::Sdext) && spike_only,
                has(riscv_instruction::RV32Extensions::Sm)
                    && has(riscv_instruction::RV32Extensions::S)
                    && has(riscv_instruction::RV32Extensions::U)
                    && has(riscv_instruction::RV32Extensions::Zicsr),
            )
        }
        IsaExtensions::Rv64(enabled) => {
            let has = |extension| enabled.contains(&extension);
            (
                has(riscv_instruction::RV64Extensions::Zicsr),
                has(riscv_instruction::RV64Extensions::Sm)
                    && has(riscv_instruction::RV64Extensions::Smrnmi)
                    && has(riscv_instruction::RV64Extensions::Zicsr),
                has(riscv_instruction::RV64Extensions::Sdext) && spike_only,
                has(riscv_instruction::RV64Extensions::Sm)
                    && has(riscv_instruction::RV64Extensions::S)
                    && has(riscv_instruction::RV64Extensions::U)
                    && has(riscv_instruction::RV64Extensions::Zicsr),
            )
        }
    };
    config.privileged_return_config.machine_mode_csr_access = machine_mode_csr_access;
    config
        .privileged_return_config
        .software_constructed_rnmi_context = rnmi_return;
    config.privileged_return_config.external_debug_mode = debug_return;
    // The bounded wait capsule enters S-mode and therefore needs an explicit
    // executable PMP mapping on implementations whose reset PMP policy denies
    // unmatched lower-privilege fetches.  Keep this provider contract separate
    // from ordinary random PMP-CSR generation: Spike and the XiangShan harness
    // both expose an unlocked entry zero that the capsule may save and restore.
    let wait_pmp_entry0_unlocked = bounded_wait
        && impls
            .iter()
            .all(|implementation| matches!(implementation.as_str(), "spike" | "xiangshan"));
    config.wait_config.supervisor_tw_trap = bounded_wait && wait_pmp_entry0_unlocked;
    config.wait_config.supervisor_pmp_entry0_unlocked = wait_pmp_entry0_unlocked;
    let instruction_fetch_fault_resume = machine_mode_csr_access && spike_only;
    config
        .instruction_fetch_fault_config
        .machine_mode_csr_access = instruction_fetch_fault_resume;
    config
        .instruction_fetch_fault_config
        .inaccessible_target_address = instruction_fetch_fault_resume.then_some(0);

    // Every execution template enters the generated stream in M-mode.  `Sm*`
    // names describe privileged-architecture version/features; they are not a
    // prerequisite for executing Zicsr machine-CSR instructions in the
    // already-established M-mode harness.  Keep that execution contract
    // separate from extension dependency validation so a provider that
    // explicitly advertises Zicsr does not lose its entire CSR target bucket.
    config.csr_execution_config.machine_mode_access = machine_mode_csr_access;
    // The common CSR initialization prefix writes mstatus with MIE clear and
    // writes zero to mie before entering every generated instruction stream.
    config
        .csr_execution_config
        .machine_interrupts_initially_disabled = true;
    config.csr_execution_config.debug_mode_access = false;
    // Every provider template that advertises F/D initializes mstatus.FS before
    // entering the typed stream. Floating execution therefore does not depend
    // on enabling the separate generic machine-CSR operand domain.
    config.csr_execution_config.floating_state_enabled = extensions.has_enabled_float();
    let vector_state_enabled = machine_mode_csr_access && extensions.has_enabled_vector();
    config.csr_execution_config.vector_state_enabled = vector_state_enabled;
    let mut vector_config = std::mem::take(&mut config.vector_execution_config);
    if vector_state_enabled {
        let elen_bits = match extensions {
            IsaExtensions::Rv32(enabled) => {
                let has = |extension| enabled.contains(&extension);
                if has(riscv_instruction::RV32Extensions::V)
                    || has(riscv_instruction::RV32Extensions::Zve64x)
                    || has(riscv_instruction::RV32Extensions::Zve64f)
                    || has(riscv_instruction::RV32Extensions::Zve64d)
                {
                    64
                } else {
                    32
                }
            }
            IsaExtensions::Rv64(enabled) => {
                let has = |extension| enabled.contains(&extension);
                if has(riscv_instruction::RV64Extensions::V)
                    || has(riscv_instruction::RV64Extensions::Zve64x)
                    || has(riscv_instruction::RV64Extensions::Zve64f)
                    || has(riscv_instruction::RV64Extensions::Zve64d)
                {
                    64
                } else {
                    32
                }
            }
        };
        let floating_sew_bits = match extensions {
            IsaExtensions::Rv32(enabled) => {
                let has = |extension| enabled.contains(&extension);
                let mut widths = Vec::new();
                if has(riscv_instruction::RV32Extensions::Zvfh)
                    && has(riscv_instruction::RV32Extensions::F)
                {
                    widths.push(16);
                }
                if (has(riscv_instruction::RV32Extensions::V)
                    || has(riscv_instruction::RV32Extensions::Zve32f)
                    || has(riscv_instruction::RV32Extensions::Zve64f)
                    || has(riscv_instruction::RV32Extensions::Zve64d))
                    && has(riscv_instruction::RV32Extensions::F)
                {
                    widths.push(32);
                }
                if (has(riscv_instruction::RV32Extensions::V)
                    || has(riscv_instruction::RV32Extensions::Zve64d))
                    && has(riscv_instruction::RV32Extensions::D)
                {
                    widths.push(64);
                }
                widths
            }
            IsaExtensions::Rv64(enabled) => {
                let has = |extension| enabled.contains(&extension);
                let mut widths = Vec::new();
                if has(riscv_instruction::RV64Extensions::Zvfh)
                    && has(riscv_instruction::RV64Extensions::F)
                {
                    widths.push(16);
                }
                if (has(riscv_instruction::RV64Extensions::V)
                    || has(riscv_instruction::RV64Extensions::Zve32f)
                    || has(riscv_instruction::RV64Extensions::Zve64f)
                    || has(riscv_instruction::RV64Extensions::Zve64d))
                    && has(riscv_instruction::RV64Extensions::F)
                {
                    widths.push(32);
                }
                if (has(riscv_instruction::RV64Extensions::V)
                    || has(riscv_instruction::RV64Extensions::Zve64d))
                    && has(riscv_instruction::RV64Extensions::D)
                {
                    widths.push(64);
                }
                widths
            }
        };
        vector_config.state_enabled = true;
        // The Spike plugin uses Spike's default v1.0 vector architecture,
        // whose VLEN is fixed at 128 bits unless a non-default --varch is
        // supplied. Widths are provider/extension capabilities; value,
        // restart, mask, memory, and LMUL strategy domains remain exactly what
        // the testcase caller supplied.
        vector_config.vlen_bits = 128;
        vector_config.elen_bits = elen_bits;
        vector_config.sew_bits = if elen_bits == 64 {
            vec![8, 16, 32, 64]
        } else {
            vec![8, 16, 32]
        };
        vector_config.floating_sew_bits = floating_sew_bits;
    } else {
        vector_config.state_enabled = false;
        vector_config.vlen_bits = 0;
        vector_config.elen_bits = 0;
        vector_config.sew_bits.clear();
        vector_config.floating_sew_bits.clear();
    }
    config.vector_execution_config = vector_config;
    config.csr_execution_config.linearize_writes = machine_mode_csr_access;
    config.csr_execution_config.pmp_entries_unlocked = machine_mode_csr_access
        && spike_only
        && config.csr_selection_config.pmp_csr_operands_enabled;
    // The CSR operand sampler gates defined-by-extension CSRs on this set, so
    // only CSRs whose defining extension is in the effective ISA intersection
    // are admitted. This replaces the old post-generation sequence filter with
    // a generation-time gate; each core profile must advertise the extensions
    // its RTL actually implements for its CSR surface to be reachable.
    config.csr_selection_config.enabled_defining_extensions = extension_names(extensions);

    // The catalog's generic machine-CSR domain is intentionally architectural
    // rather than implementation-specific: `Sm` admits names such as
    // mvendorid, menvcfg, mcycle, and mtinst together.  Several shipped
    // providers implement only a strict subset of that domain, so retain the
    // valid machine CSR coverage while excluding only the known absent names.
    for name in provider_unsupported_machine_csr_names(impls) {
        if !config
            .csr_selection_config
            .unsupported_csr_names
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(name))
        {
            config
                .csr_selection_config
                .unsupported_csr_names
                .push(name.to_string());
        }
    }
}

fn provider_unsupported_machine_csr_names(impls: &[String]) -> Vec<&'static str> {
    let has_impl = |name: &str| impls.iter().any(|implementation| implementation == name);
    let mut names = Vec::new();
    if has_impl("kronos") {
        names.extend([
            "mvendorid",
            "marchid",
            "mimpid",
            "mhartid",
            "misa",
            "mcountinhibit",
            "menvcfg",
            "menvcfgh",
        ]);
    }
    if has_impl("openc910") {
        names.extend(["menvcfg", "menvcfgh", "mcountinhibit"]);
    }
    if has_impl("vex") {
        names.extend([
            "mcycle",
            "mcycleh",
            "minstret",
            "minstreth",
            "mcountinhibit",
            "menvcfg",
            "menvcfgh",
        ]);
    }
    names
}

fn candidate_filter_for_impls(impls: &[String]) -> impl Fn(&str) -> bool {
    let pico_wrapper = impls
        .iter()
        .any(|implementation| implementation.eq_ignore_ascii_case("picorv32"));
    // Ibex's RTL trace vocabulary does not expose the Ztso-only
    // `fence.tso` spelling.  The instruction catalog keeps that mnemonic in
    // the I bucket for decoding compatibility, so an ISA-intersection check
    // alone would still let it into a Spike-vs-Ibex stream and fail only
    // after the provider was launched.  Keep the provider boundary here;
    // typed litmus runs against a provider that advertises the spelling (for
    // example Spike) remain available.
    let ibex_wrapper = impls
        .iter()
        .any(|implementation| implementation.eq_ignore_ascii_case("ibex"));
    let openc910_wrapper = impls
        .iter()
        .any(|implementation| implementation.eq_ignore_ascii_case("openc910"));
    move |mnemonic: &str| {
        let mnemonic = mnemonic.to_ascii_lowercase();
        if pico_wrapper && matches!(mnemonic.as_str(), "ecall" | "ebreak" | "c.ebreak") {
            return false;
        }
        if ibex_wrapper && matches!(mnemonic.as_str(), "fencetso" | "fence.tso") {
            return false;
        }
        // The OpenC910 RTL trace endpoint aborts when a scalar `fcvt.*`
        // conversion is decoded as a folded/split terminal (``split-last
        // unexpectedly folded``).  The ISA metadata advertises these
        // instructions, but the provider's trace contract cannot represent
        // the conversion family reliably.  Keep the gate at that precise
        // provider surface boundary: FP arithmetic, loads/stores, and raw
        // moves remain valuable coverage and are not blanket-suppressed.
        if openc910_wrapper && mnemonic.starts_with("fcvt.") {
            return false;
        }
        if openc910_wrapper && mnemonic == "fmv.x.h" {
            return false;
        }
        true
    }
}

fn portable_deterministic_candidate_allowed(mnemonic: &str) -> bool {
    let name = mnemonic
        .split_ascii_whitespace()
        .next()
        .unwrap_or_default()
        .trim_end_matches(',')
        .to_ascii_lowercase();
    // The instruction catalog and the provider trace adapters use two
    // spellings for the same opcode family.  Compressed instructions are
    // commonly rendered without the separating dot (`clui`, `cjr`, `csw`),
    // while the catalog lookup may receive the dotted spelling (`c.lui`,
    // `c.jr`, `c.sw`).  The strict multi-hart domain intentionally uses a
    // scalar, cross-provider trace vocabulary, so reject the whole compressed
    // family at this boundary.  This also catches compressed helpers inserted
    // by stream materialization instead of allowing them to fail only in the
    // post-generation provider-contract audit.
    let canonical_name = name.replace('.', "");
    if name.starts_with('c') || canonical_name.starts_with('c') {
        return false;
    }

    // Private-memory AMO/CAS operations are architecturally deterministic,
    // but their trace spellings and width/extension aliases are not uniform
    // across the shipped provider adapters.  Ordinary exact sweeps should
    // spend their denominator on instructions every selected provider can
    // expose identically; typed atomic protocols remain available through the
    // internal audit route.  Match both dotted and normalized LR/SC/AMO forms.
    if canonical_name.starts_with("amo")
        || canonical_name.starts_with("lr")
        || canonical_name.starts_with("sc")
    {
        return false;
    }

    // `fence.i` is deterministic architecturally, but several provider trace
    // contracts expose it as the normalized `fencei` pseudo spelling and do
    // not accept that row in a generic exact stream.  Remote FENCE.I has its
    // own typed record-only protocol; ordinary strict generation does not
    // need this instruction.
    if canonical_name == "fencei" {
        return false;
    }

    // AUIPC always produces a value derived from the instruction's absolute
    // PC.  Provider link layouts are allowed to differ, so a random AUIPC
    // target would consume a record-only sink in an otherwise exact stream.
    // Label-address setup remains available through its typed
    // `RelocatedAddress` prelude; this filter only removes the unowned random
    // target and keeps ordinary multi-hart samples focused on equal results.
    if canonical_name == "auipc" {
        return false;
    }

    // A few providers currently lack trace rows for otherwise deterministic
    // Zba/Zbb aliases.  Keep the strict common denominator explicit until
    // those adapters expose canonical rows; typed extension audits can still
    // request the instructions outside this route.
    if matches!(canonical_name.as_str(), "slliuw" | "sexth" | "zexth") {
        return false;
    }

    if matches!(
        name.as_str(),
        "ecall"
            | "ebreak"
            | "c.ebreak"
            | "mret"
            | "sret"
            | "mnret"
            | "dret"
            | "wfi"
            | "fence.tso"
            | "wrs.nto"
            | "wrs.sto"
            | "rdcycle"
            | "rdtime"
            | "rdinstret"
            | "rdcycleh"
            | "rdtimeh"
            | "rdinstreth"
            // `frflags` lowers to a read of the floating-point `fflags` CSR,
            // but is represented as a pseudo instruction and therefore may
            // not carry the catalog CSR metadata used by the later gate.
            | "frflags"
    ) {
        return false;
    }
    if name.starts_with("csr")
        || name.starts_with("sfence")
        || name.starts_with("hfence")
        || name.starts_with("sinval")
        || name.starts_with("hinval")
        || name.starts_with("cbo.")
        || name.starts_with("cm.jt")
        || name.starts_with("cm.jalt")
        || name.starts_with("cm.push")
        || name.starts_with("cm.pop")
        // These compressed arithmetic forms consume the provider startup
        // stack pointer even without a memory operand. Their raw result is
        // provider-relative unless a dedicated stack relocation oracle is
        // selected, so keep them out of the strict exact candidate domain;
        // the realized validator remains the backstop for explicit targets.
        || matches!(name.as_str(), "c.addi16sp" | "c.addi4spn")
        || name.starts_with("lr.")
        || name.starts_with("sc.")
    {
        return false;
    }

    // Scalar floating-point and vector mnemonics are outside the strict
    // scalar contract even if a caller accidentally leaves their count at
    // zero while a provider capability keeps the extension in the enabled
    // set.  Preserve the three fence spellings, whose leading character is
    // not a floating-point instruction.
    if name.starts_with('v')
        || name.starts_with("c.f")
        || (name.starts_with('f') && !matches!(name.as_str(), "fence" | "fence.i" | "fence.tso"))
    {
        return false;
    }

    // The strict domain is intentionally closed over the catalog.  A missing
    // metadata entry is not evidence that an instruction is harmless: it can
    // mean that a newly added, implementation-defined, or otherwise
    // unclassified instruction has escaped the catalog backstop.  Letting it
    // through here would defer the decision until provider execution, where a
    // pair of conforming implementations could legally disagree.  Such a
    // target must receive an explicit catalog/oracle review first.
    let Some(metadata) = lookup_instruction_metadata(&name) else {
        return false;
    };
    // The extension owner is a stronger boundary than mnemonic spelling.  It
    // catches catalog families whose behavior is only partially represented
    // by concurrency metadata (for example Zicfiss `ssrdp`, Zicfilp `lpad`,
    // and Zimop/Zcmop MOP operations), and it also protects required targets
    // that are accidentally keyed under the wrong extension bucket.
    if portable_forbidden_generation_extension(metadata.extension_name())
        || !portable_exact_catalog_extension_allowed(metadata.extension_name())
    {
        return false;
    }
    if metadata.reads_csr() || metadata.writes_csr() {
        return false;
    }
    !metadata.concurrency_semantics().is_some_and(|semantics| {
        matches!(
            semantics.class,
            MemoryConcurrencyClass::LoadReserved
                | MemoryConcurrencyClass::StoreConditional
                | MemoryConcurrencyClass::ReservationWait
                | MemoryConcurrencyClass::CacheBlockOperation
                | MemoryConcurrencyClass::PrefetchHint
                | MemoryConcurrencyClass::NonTemporalHint
                | MemoryConcurrencyClass::ShadowStackAtomic
                | MemoryConcurrencyClass::ShadowStackLoad
                | MemoryConcurrencyClass::ShadowStackStore
                | MemoryConcurrencyClass::StackFrameLoad
                | MemoryConcurrencyClass::StackFrameStore
                | MemoryConcurrencyClass::TableJumpRead
                | MemoryConcurrencyClass::ProcessorWait
                | MemoryConcurrencyClass::SpinLoopHint
        )
    })
}

/// Candidate filter for the legacy instruction-stream path (currently used
/// for single-hart generation). The paired multi-hart fragment path derives
/// its ISA candidates from the final XLEN/extension request and must not pass
/// through this generic portable-domain mnemonic list.
fn candidate_filter_for_policy<'a>(
    impls: &'a [String],
    policy: Option<DifferentialGenerationPolicy>,
) -> impl Fn(&str) -> bool + 'a {
    let provider_filter = candidate_filter_for_impls(impls);
    move |mnemonic: &str| {
        provider_filter(mnemonic)
            && (!matches!(
                policy,
                Some(DifferentialGenerationPolicy::PortableDeterministic)
            ) || portable_deterministic_candidate_allowed(mnemonic))
    }
}

/// Return whether an instruction uses the provider's startup stack as an
/// implicit memory object.
///
/// The compressed stack load/store forms encode `sp` instead of a relocatable
/// `BaseAddress` setup.  Their addresses are consequently provider-relative;
/// in a generic multi-hart stream a peer AMO or store can alias that address
/// without appearing in the declared interaction graph.  CM.PUSH/POP are
/// intentionally included here because they are the only stack accesses that
/// have a typed `StackFrameSequenceSetup` contract and are admitted by the
/// explicit cross-hart stack-frame strategy.
fn is_implicit_stack_memory_candidate(mnemonic: &str) -> bool {
    matches!(
        mnemonic.to_ascii_lowercase().as_str(),
        "c.lwsp"
            | "c.ldsp"
            | "c.swsp"
            | "c.sdsp"
            | "c.flwsp"
            | "c.fswsp"
            | "c.fldsp"
            | "c.fsdsp"
            | "cm.push"
            | "cm.pop"
            | "cm.popret"
            | "cm.popretz"
    )
}

/// Build the generic multi-hart candidate filter.
///
/// An explicit stack-frame protocol supplies a typed stack base and an exact
/// byte-level witness for CM.PUSH/POP.  Other implicit stack accesses remain
/// outside the generic candidate domain even when that protocol is enabled.
#[allow(dead_code)]
fn multihart_candidate_filter<'a>(
    impls: &'a [String],
    allow_typed_stack_frame: bool,
) -> impl Fn(&str) -> bool + 'a {
    multihart_candidate_filter_for_policy(impls, allow_typed_stack_frame, false, Vec::new(), None)
}

fn multihart_candidate_filter_for_policy<'a>(
    impls: &'a [String],
    _allow_typed_stack_frame: bool,
    _allow_typed_fence: bool,
    _typed_vector_memory_targets: Vec<String>,
    _policy: Option<DifferentialGenerationPolicy>,
) -> impl Fn(&str) -> bool + 'a {
    // Multi-hart ISA support comes from the paired-fragment request's actual
    // XLEN and provider extension intersection. Scene admission then applies
    // only the capabilities needed by that scene, and the finalized manifest
    // checks the emitted instructions/effects. Keep only hard provider trace
    // limitations here; do not apply the single-hart portable mnemonic list.
    candidate_filter_for_impls(impls)
}

/// Fail closed if a generic multi-hart stream contains an implicit stack
/// memory access without a realized typed stack-frame protocol for that target.
///
/// The candidate filter catches catalog targets before sampling.  This second
/// check covers explicit required instructions and later adapter rewrites,
/// including an ordinary `ld/sw (sp)` whose mnemonic does not identify the
/// compressed stack form.  A CM.PUSH/POP sequence is allowed only when the
/// instruction crate attached a matching protocol record. The opcode's
/// `StackFrameSequenceSetup` describes its layout even for a bare instruction;
/// it does not prove a relocated stack or a cross-hart observation contract.
fn validate_multihart_stack_memory_isolation(
    harts: &[Vec<InstructionSequence<RiscvInstruction>>],
    plan: &MultihartSequencePlan,
) -> Result<(), GenerationError> {
    for (hart_id, stream) in harts.iter().enumerate() {
        for (sequence_slot, sequence) in stream.iter().enumerate() {
            let typed_stack_frame = sequence
                .instruction
                .sequence_stack_frame_setup()
                .is_some_and(|setup| {
                    plan.cross_hart_stack_frame_protocols.iter().any(|record| {
                        record.stack_hart_id == hart_id as u32
                            && record.stack_slot == sequence_slot
                            && record.stack_operation == setup.operation
                            && sequence.instruction.sequence_catalog_instruction_name()
                                == Some(record.original_typed_stack_opcode.as_str())
                    })
                });
            let uses_implicit_stack_memory =
                sequence.instruction.sequence_stack_frame_setup().is_some()
                    || sequence
                        .pre_instructions
                        .iter()
                        .chain(std::iter::once(&sequence.instruction))
                        .chain(sequence.post_instructions.iter())
                        .any(|instruction| {
                            instruction.memory_operands().into_iter().any(|memory| {
                                memory.base_register.is_some_and(|base| {
                                    base.register.bank == RegisterBank::Integer
                                        && base.register.physical_number == 2
                                }) || matches!(
                                    memory.fixed_base,
                                    Some(riscv_instruction_types::RuntimeMemoryBase::Register(base))
                                        if base.bank == RegisterBank::Integer
                                            && base.physical_number == 2
                                )
                            })
                        });
            if uses_implicit_stack_memory && !typed_stack_frame {
                let mnemonic = sequence
                    .instruction
                    .sequence_catalog_instruction_name()
                    .unwrap_or("unknown")
                    .to_string();
                return Err(GenerationError::ComparisonOracleUnsupported {
                    details: format!(
                        "generic multi-hart stream hart {hart_id} slot {sequence_slot} uses implicit stack memory `{mnemonic}` without a typed stack-frame contract; refusing an unmodeled cross-hart alias"
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Return whether a plan-owned endpoint writes a symbolic object that lives
/// outside the ordinary logical memory window.
///
/// The generic scalar footprint resolver intentionally understands only a
/// `LoadImmediate { purpose: BaseAddress }` setup. Several bounded protocol
/// builders must instead use a linker label (a page table, JVT entry,
/// shadow-stack object, or LR/SC object), or the architectural stack pointer.
/// Such an endpoint is therefore represented by `None` even though its
/// address is fully owned by the protocol. Treating every unresolved writer
/// as a possible ordinary-memory alias is conservative for arbitrary
/// generated code, but wrong for these exact plan endpoints: it turns a
/// disjoint protocol object into a spurious missing-oracle failure.
///
/// Keep this list endpoint-scoped. In particular, vector-memory endpoints
/// are deliberately absent: their active element can overlap ordinary scalar
/// memory and the vector validator owns that footprint contract. A plan
/// record by itself is not enough; the caller only uses this predicate when
/// the realized scalar footprint is actually unresolved.
pub(crate) fn multihart_protocol_symbolic_memory_writer(
    plan: &MultihartSequencePlan,
    hart_id: u32,
    slot: usize,
) -> bool {
    plan.cross_hart_lr_sc_protocols.iter().any(|record| {
        record.memory_object.is_some()
            && ((record.victim_hart_id, record.victim_slot) == (hart_id, slot)
                || (record.aggressor_hart_id, record.aggressor_slot) == (hart_id, slot))
    }) || plan.cross_hart_shadow_stack_protocols.iter().any(|record| {
        ((record.hart_a_id, record.hart_a_slot) == (hart_id, slot)
            && record.hart_a_access_width_bytes > 0)
            || ((record.hart_b_id, record.hart_b_slot) == (hart_id, slot)
                && record.hart_b_access_width_bytes > 0)
    }) || plan
        .cross_hart_translation_fence_protocols
        .iter()
        .any(|record| (record.writer_hart_id, record.writer_slot) == (hart_id, slot))
        || plan.cross_hart_active_satp_protocols.iter().any(|record| {
            // Both active-SATP endpoints own symbolic memory accesses.
            // The writer sequence contains the PTE update itself, while
            // the invalidator sequence carries the page-table/data pages,
            // request/ack words, and trap continuation capsule in its
            // pre/postlude.  Neither footprint can be recovered by the
            // generic BaseAddress resolver because those accesses use
            // linker labels; the active-SATP validator owns their exact
            // labels, widths, and completion evidence.  Treating only
            // `writer_slot` as owned leaves the invalidator's synthetic
            // stores in the generic unresolved-writer set and rejects a
            // valid active-SATP testcase before its typed validator runs.
            (record.writer_hart_id, record.writer_slot) == (hart_id, slot)
                || (record.invalidator_hart_id, record.invalidator_slot) == (hart_id, slot)
        })
        || plan
            .cross_hart_table_jump_protocols
            .iter()
            .any(|record| (record.writer_hart_id, record.writer_slot) == (hart_id, slot))
        || plan
            .cross_hart_stack_frame_protocols
            .iter()
            .any(|record| (record.stack_hart_id, record.stack_slot) == (hart_id, slot))
}

/// Return whether a target SC status is owned by a validated LR/SC capsule.
///
/// An SC writes a reservation status (zero on success, nonzero on failure),
/// rather than an old memory value.  The narrow memory-result oracle below
/// must therefore not treat a typed LR/SC status as an ordinary AMO/CAS
/// observation.  The exemption is deliberately endpoint-scoped: it requires
/// both an exact `LrScStatus` effect at the target location and the persisted
/// cross-hart/local protocol record that owns that effect.  A stale schedule
/// property attached to an unrelated SC, or to an ordinary reader/writer,
/// cannot use this helper to hide an unmodelled alias.
fn target_has_typed_lr_sc_status_oracle(
    plan: &MultihartSequencePlan,
    hart_id: u32,
    sequence_slot: usize,
    instruction: &RiscvInstruction,
) -> bool {
    if !matches!(
        instruction.sequence_lr_sc_operation(),
        Some(
            riscv_instruction_types::LrScSequenceOperation::StoreConditionalWord
                | riscv_instruction_types::LrScSequenceOperation::StoreConditionalDoubleword
        )
    ) {
        return false;
    }
    let location = MultihartComparisonEffectLocation {
        hart_id,
        sequence_slot,
        phase: MultihartSequenceEffectPhase::Target,
        traceable_ordinal: 0,
    };
    let target_destinations = instruction
        .register_operands()
        .into_iter()
        .filter_map(|operand| {
            (operand.usage == riscv_instruction_types::RuntimeOperandUsage::Destination
                && operand.register.bank == RegisterBank::Integer
                && operand.register.physical_number != 0)
                .then_some(operand.register.physical_number)
        })
        .collect::<BTreeSet<_>>();
    let Some(protocol) = plan.comparison_effects.iter().find_map(|record| {
        if record.location != location
            || !record
                .destination_register
                .is_some_and(|destination| target_destinations.contains(&destination))
        {
            return None;
        }
        match &record.effect {
            MultihartComparisonEffect::ScheduleProperty {
                property:
                    riscv_instruction_types::MultihartScheduleProperty::LrScStatus { protocol, .. },
            } => Some(*protocol),
            _ => None,
        }
    }) else {
        return false;
    };

    match protocol.family {
        riscv_instruction_types::MultihartComparisonProtocolFamily::LrSc => {
            plan.cross_hart_lr_sc_protocols.iter().any(|record| {
                record.pair_index == protocol.instance_index
                    && ((record.victim_hart_id, record.victim_slot) == (hart_id, sequence_slot)
                        || (record.aggressor_hart_id, record.aggressor_slot)
                            == (hart_id, sequence_slot))
                    && record.memory_object.is_some()
            })
        }
        riscv_instruction_types::MultihartComparisonProtocolFamily::LocalLrSc => {
            plan.local_lr_sc_retry_protocols.iter().any(|record| {
                record.instance_index == protocol.instance_index
                    && record.status_location == location
            })
        }
        _ => false,
    }
}

/// A writer alias also makes AMO/CAS old values and unresolved vector/FP
/// observations variable. The scalar reader alias gate cannot cover these
/// targets. Inspect the final addresses, including bases inherited by typed
/// families, and require an explicit result oracle before returning a case.
fn validate_multihart_memory_result_oracles(
    testcase: &GeneratedTestCase,
) -> Result<(), GenerationError> {
    validate_multihart_hotspot_atomic_oracle_contract(testcase)?;
    if testcase.config.hart_count() <= 1 || testcase.config.private_memory_per_hart {
        return Ok(());
    }
    let mut targets = Vec::new();
    for hart in &testcase.harts {
        let mut bases = BTreeMap::new();
        for (slot, sequence) in hart.test.iter().enumerate() {
            for (instruction, is_target) in sequence
                .pre_instructions
                .iter()
                .map(|instruction| (instruction, false))
                .chain(std::iter::once((&sequence.instruction, true)))
                .chain(
                    sequence
                        .post_instructions
                        .iter()
                        .map(|instruction| (instruction, false)),
                )
            {
                if let RiscvInstruction::Pseudo(
                    riscv_instruction_types::PseudoInstruction::LoadImmediate {
                        rd,
                        immediate,
                        purpose: riscv_instruction_types::LoadImmediatePurpose::BaseAddress,
                    },
                ) = instruction
                {
                    bases.insert(rd.get(), i128::from(immediate.as_i64()));
                    continue;
                }
                let memories = instruction.memory_operands();
                if is_target && !memories.is_empty() {
                    let footprint = match memories.as_slice() {
                        [memory]
                            if memory.index_register.is_none()
                                && memory.index_register_operand_name.is_none() =>
                        {
                            match (memory.access, memory.base_register.as_ref()) {
                                (RuntimeMemoryAccess::Fixed { bytes }, Some(base))
                                    if bytes > 0 && base.register.bank == RegisterBank::Integer =>
                                {
                                    bases.get(&base.register.physical_number).map(|base| {
                                        let start =
                                            base + i128::from(memory.offset_value.unwrap_or(0));
                                        (start, start + i128::from(bytes) - 1)
                                    })
                                }
                                _ => None,
                            }
                        }
                        _ => None,
                    };
                    let class = instruction
                        .instruction_metadata()
                        .and_then(|metadata| metadata.concurrency_semantics())
                        .map(|semantics| semantics.class);
                    // A target LR carries an implicit clearing SC in its
                    // postlude.  Its target-only metadata says
                    // `LoadReserved`, but the complete sequence still writes
                    // the reservation object and can perturb a peer reader.
                    // Use the same phase-aware helper as alias isolation so
                    // replayed plans cannot hide this writer behind a
                    // LoadReserved classification.
                    let writer = sequence_contains_store_conditional(sequence)
                        || !matches!(
                            class,
                            Some(
                                MemoryConcurrencyClass::PlainLoad
                                    | MemoryConcurrencyClass::AcquireLoad
                                    | MemoryConcurrencyClass::LoadReserved
                                    | MemoryConcurrencyClass::PrefetchHint
                                    | MemoryConcurrencyClass::ShadowStackLoad
                                    | MemoryConcurrencyClass::StackFrameLoad
                                    | MemoryConcurrencyClass::TableJumpRead
                            )
                        );
                    targets.push((hart.hart_id, slot, instruction, footprint, writer));
                }
                for operand in instruction.register_operands() {
                    if operand.usage == riscv_instruction_types::RuntimeOperandUsage::Destination
                        && operand.register.bank == RegisterBank::Integer
                    {
                        bases.remove(&operand.register.physical_number);
                    }
                }
            }
        }
    }
    for &(hart_id, slot, instruction, footprint, _) in &targets {
        let result_destinations = instruction
            .register_operands()
            .into_iter()
            .filter_map(|operand| {
                (operand.usage == riscv_instruction_types::RuntimeOperandUsage::Destination
                    && operand.register.bank == RegisterBank::Integer
                    && operand.register.physical_number != 0)
                    .then_some(operand.register.physical_number)
            })
            .collect::<BTreeSet<_>>();
        let has_result = instruction.register_operands().iter().any(|operand| {
            operand.usage == riscv_instruction_types::RuntimeOperandUsage::Destination
                && (operand.register.bank != RegisterBank::Integer
                    || operand.register.physical_number != 0)
        });
        if !has_result {
            continue;
        }
        let has_oracle = testcase
            .multihart_sequence_plan
            .as_ref()
            .is_some_and(|plan| {
                // LR/SC status is not an old memory value.  Its legal
                // success/failure variation is checked by the exact typed
                // protocol record and `LrScStatus` effect, so admit this
                // endpoint before applying the generic memory-result gate.
                // The helper is intentionally narrower than the ordinary
                // reader predicate: a stale schedule property cannot bless
                // an unrelated SC or hide a third-hart writer.
                if target_has_typed_lr_sc_status_oracle(plan, hart_id, slot, instruction) {
                    return true;
                }
                // A typed memory-result effect is destination-scoped.  A
                // stale ScheduleProperty/RecordOnly annotation at the same
                // target location cannot explain this instruction merely
                // because it names a memory-observation property: it must
                // name one of the target's actual integer result registers.
                // This is especially important for AMO/LRSC targets, where a
                // copied handshake property could otherwise suppress the
                // peer-writer oracle gate and turn two legal schedules into
                // an unexamined exact comparison.
                let materialized_result_oracle = plan.comparison_effects.iter().any(|record| {
                    record.location.hart_id == hart_id
                        && record.location.sequence_slot == slot
                        && record.location.phase == MultihartSequenceEffectPhase::Target
                        && record.location.traceable_ordinal == 0
                        && record
                            .destination_register
                            .is_some_and(|destination| result_destinations.contains(&destination))
                        && is_typed_memory_result_oracle(&record.effect)
                });
                if materialized_result_oracle {
                    return true;
                }

                // A ShadowStack endpoint has a private, protocol-owned backing
                // object.  Its architectural memory operand is only the source
                // address used while entering the capsule; it is not the address
                // of the shadow-stack word observed by the provider.  The typed
                // record is therefore the result oracle for an ssamoswap result,
                // even though no ordinary RecordOnlyRegister effect is emitted.
                let shadow_stack_oracle =
                    plan.cross_hart_shadow_stack_protocols.iter().any(|record| {
                        ((record.hart_a_id, record.hart_a_slot) == (hart_id, slot)
                            && Some(record.hart_a_original_typed_opcode.as_str())
                                == instruction.sequence_catalog_instruction_name()
                            && record.hart_a_access_width_bytes > 0)
                            || ((record.hart_b_id, record.hart_b_slot) == (hart_id, slot)
                                && Some(record.hart_b_original_typed_opcode.as_str())
                                    == instruction.sequence_catalog_instruction_name()
                                && record.hart_b_access_width_bytes > 0)
                    });
                if shadow_stack_oracle {
                    return true;
                }

                // CMO observer loads are typed endpoints as well.  Their value is
                // intentionally exit-only: a CBO operation has no architectural
                // value guarantee that can be compared against the load.  The
                // CMO record binds the exact observer slot/opcode, so admitting
                // this endpoint does not hide an unrelated generic load alias.
                plan.cross_hart_cmo_protocols.iter().any(|record| {
                    (record.observer_hart_id, record.observer_slot) == (hart_id, slot)
                        && Some(record.original_typed_observer_opcode.as_str())
                            == instruction.sequence_catalog_instruction_name()
                })
            });
        if has_oracle {
            continue;
        }
        for &(peer_hart, peer_slot, _, peer_footprint, writer) in &targets {
            if peer_hart == hart_id || !writer {
                continue;
            }
            // Cross-hart LR/SC aggressors address a named protocol object via
            // `LoadLabelAddress`, so their scalar footprint is intentionally
            // unresolved in the generic BaseAddress resolver.  The object is
            // emitted in the typed synchronization section and is disjoint
            // from the ordinary logical memory window.  Do not treat the
            // unresolved symbolic endpoint as an arbitrary writer that may
            // alias every ordinary target; doing so converts a valid exact
            // AMO/load observation into a spurious generation rejection.
            if peer_footprint.is_none()
                && testcase
                    .multihart_sequence_plan
                    .as_ref()
                    .is_some_and(|plan| {
                        multihart_protocol_symbolic_memory_writer(plan, peer_hart, peer_slot)
                    })
            {
                continue;
            }
            if let (Some((start, end)), Some((peer_start, peer_end))) = (footprint, peer_footprint)
                && (end < peer_start || peer_end < start)
            {
                continue;
            }
            return Err(GenerationError::ComparisonOracleUnsupported {
                details: format!(
                    "memory result `{instruction}` at hart {hart_id} slot {slot} may alias writer hart {peer_hart} slot {peer_slot} without a typed memory observation oracle"
                ),
            });
        }
    }
    Ok(())
}

/// Generation-time contract for the restricted N-way AMO/CAS oracle.
///
/// A hotspot may contain several atomic endpoints, but the merged execution
/// view retains only one aggregate row per source instruction.  The diff
/// layer can therefore establish a serial order only for a SameAddress,
/// same-width group whose other members are read-only and whose target runs
/// once.  Reject the remaining atomic hotspot domains before launching a
/// provider; otherwise each endpoint could be accepted independently and an
/// impossible tuple could be hidden as a legal schedule difference.
fn validate_multihart_hotspot_atomic_oracle_contract(
    testcase: &GeneratedTestCase,
) -> Result<(), GenerationError> {
    let Some(plan) = testcase.multihart_sequence_plan.as_ref() else {
        return Ok(());
    };
    for group in &plan.hotspot_groups {
        let atomic_members = group
            .members
            .iter()
            .filter(|member| {
                matches!(
                    member.memory_class,
                    riscv_instruction_types::MultihartMemoryAccessClass::AtomicRmw
                        | riscv_instruction_types::MultihartMemoryAccessClass::CompareAndSwap
                )
            })
            .collect::<Vec<_>>();
        if atomic_members.len() < 2 {
            continue;
        }
        let unsupported =
            |details: String| Err(GenerationError::ComparisonOracleUnsupported { details });
        if group.topology != riscv_instruction_types::MultihartHotspotTopology::SameAddress {
            return unsupported(format!(
                "hotspot group {} has {} atomic endpoints at {:?}; N-way serial AMO/CAS oracle requires SameAddress",
                group.group_index,
                atomic_members.len(),
                group.topology
            ));
        }
        if group.members.iter().any(|member| {
            !matches!(
                member.memory_class,
                riscv_instruction_types::MultihartMemoryAccessClass::AtomicRmw
                    | riscv_instruction_types::MultihartMemoryAccessClass::CompareAndSwap
                    | riscv_instruction_types::MultihartMemoryAccessClass::PlainLoad
                    | riscv_instruction_types::MultihartMemoryAccessClass::AcquireLoad
            )
        }) {
            return unsupported(format!(
                "hotspot group {} mixes multiple AMO/CAS endpoints with a writer or unsupported memory class; no N-way serial oracle",
                group.group_index
            ));
        }
        if group
            .members
            .iter()
            .any(|member| member.access_width_bytes == 0)
            || atomic_members
                .iter()
                .map(|member| member.access_width_bytes)
                .collect::<BTreeSet<_>>()
                .len()
                != 1
        {
            return unsupported(format!(
                "hotspot group {} has missing or mixed-width AMO/CAS metadata; no N-way serial oracle",
                group.group_index
            ));
        }
        if plan.hotspot_rendezvous.iter().any(|rendezvous| {
            rendezvous.group_index == group.group_index && rendezvous.target_epoch_count > 1
        }) {
            return unsupported(format!(
                "hotspot group {} executes AMO/CAS targets for multiple epochs; merged trace cannot establish one N-way serial tuple",
                group.group_index
            ));
        }
        if atomic_members.len() > 8 {
            return unsupported(format!(
                "hotspot group {} has {} atomic endpoints, exceeding the bounded N-way serial oracle",
                group.group_index,
                atomic_members.len()
            ));
        }
        for member in atomic_members {
            let Some(sequence) = testcase
                .harts
                .iter()
                .find(|hart| hart.hart_id == member.hart_id)
                .and_then(|hart| hart.test.get(member.slot))
            else {
                return unsupported(format!(
                    "hotspot group {} atomic endpoint ({}, {}) is missing",
                    group.group_index, member.hart_id, member.slot
                ));
            };
            let destinations = sequence
                .instruction
                .register_operands()
                .into_iter()
                .filter(|operand| {
                    operand.usage == RuntimeOperandUsage::Destination
                        && operand.register.bank == RegisterBank::Integer
                        && operand.register.physical_number != 0
                })
                .map(|operand| operand.register.physical_number)
                .collect::<Vec<_>>();
            if destinations.len() != 1 {
                return unsupported(format!(
                    "hotspot group {} atomic endpoint ({}, {}) has {} nonzero integer destinations; N-way oracle needs one observed old value",
                    group.group_index,
                    member.hart_id,
                    member.slot,
                    destinations.len()
                ));
            }
            let expected_reason = match member.memory_class {
                riscv_instruction_types::MultihartMemoryAccessClass::AtomicRmw => {
                    MultihartRecordOnlyReason::AtomicOldValue
                }
                riscv_instruction_types::MultihartMemoryAccessClass::CompareAndSwap => {
                    MultihartRecordOnlyReason::CompareAndSwapObservation
                }
                _ => unreachable!("atomic member filtered above"),
            };
            let location = MultihartComparisonEffectLocation {
                hart_id: member.hart_id,
                sequence_slot: member.slot,
                phase: MultihartSequenceEffectPhase::Target,
                traceable_ordinal: 0,
            };
            if !plan.comparison_effects.iter().any(|record| {
                record.location == location
                    && record.destination_register == Some(destinations[0])
                    && record.effect
                        == MultihartComparisonEffect::RecordOnlyRegister {
                            reason: expected_reason,
                        }
            }) {
                return unsupported(format!(
                    "hotspot group {} atomic endpoint ({}, {}) lacks its typed {:?} effect",
                    group.group_index, member.hart_id, member.slot, expected_reason
                ));
            }
        }
    }
    Ok(())
}

/// Apply the same provider trace-contract filter to explicit typed-family
/// requests that is used by ordinary random candidate generation.  Typed
/// batches are intentionally built by the instruction crate without a random
/// candidate callback, so checking the resulting sequence here closes that
/// otherwise separate capability path.
fn validate_provider_candidate_filter<F: Fn(&str) -> bool + ?Sized>(
    sequences: &[InstructionSequence<RiscvInstruction>],
    candidate_filter: &F,
) -> Result<(), GenerationError> {
    for sequence in sequences {
        let mnemonic = normalized_instruction_mnemonic(&sequence.instruction);
        if !candidate_filter(&mnemonic) {
            return Err(GenerationError::GeneratedInstructionCapabilityMismatch {
                details: format!(
                    "provider trace contract rejected explicit instruction `{mnemonic}`"
                ),
            });
        }
    }
    Ok(())
}

/// PascalCase extension names of the effective ISA intersection, matching the
/// `defined_by_extensions` spellings in the checked-in CSR catalog (e.g.
/// `"Sm"`, `"S"`, `"Zicntr"`, `"Zihpm"`). Drives the sampler-side defined-by
/// gate in `riscv-instruction-types`.
fn extension_names(extensions: &IsaExtensions) -> Vec<String> {
    match extensions {
        IsaExtensions::Rv32(values) => values.iter().map(|e| format!("{e:?}")).collect(),
        IsaExtensions::Rv64(values) => values.iter().map(|e| format!("{e:?}")).collect(),
    }
}

pub async fn execute<P: AsRef<Path>>(
    testcase: &GeneratedTestCase,
    run_dir: P,
    coverage_mode: CoverageMode,
) -> Result<HashMap<String, ExecutionOutput>, Box<dyn std::error::Error + Send + Sync>> {
    testcase.validate_hart_layout()?;
    let plugin_manager = PluginManager::global();
    let run_root = run_dir.as_ref().to_path_buf();
    let allow_unaligned = testcase.config.unaligned_access_required.unwrap_or(false);
    let alignment_mode = if allow_unaligned {
        AlignmentMode::AllowUnaligned
    } else {
        AlignmentMode::RequireAligned
    };

    let impl_refs: Vec<String> = testcase.impl_refs().to_vec();
    let mut typed_inputs = HashMap::new();
    for impl_ref in &impl_refs {
        let per_hart_typed = testcase
            .combined_typed_sequences_per_hart_of(impl_ref)
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!(
                        "Combined instruction block missing for implementation: {:?}",
                        impl_ref
                    ),
                )
            })?;
        typed_inputs.insert(impl_ref.clone(), per_hart_typed);
    }

    // Pre-flight validation (sequential — cheap).
    for impl_ref in &impl_refs {
        let per_hart_typed = typed_inputs.get(impl_ref).expect(
            "typed input map must contain every implementation collected during testcase materialization",
        );
        let dir = run_root.join(impl_ref);
        plugin_manager
            .validate_with_request(
                impl_ref.clone(),
                OwnedExecuteRequest {
                    run_root: dir,
                    isa_base: testcase.config.isa_base,
                    hart_inputs: per_hart_typed.clone(),
                    extension_override: Some(testcase.extensions.clone()),
                    float_mode_override: None,
                    alignment_mode,
                    coverage_mode,
                    testcase_ram_range: testcase.mem_range.get(impl_ref).copied(),
                },
            )
            .await?;
    }

    // Execute all implementations concurrently. The current plugin ABI is
    // synchronous, so PluginManager isolates those calls on Tokio's blocking pool.
    let testcase_arc = Arc::new(testcase.clone());
    let typed_inputs_arc = Arc::new(typed_inputs);

    type WorkerResult = (
        String,
        Duration,
        Result<ExecutionOutput, Box<dyn std::error::Error + Send + Sync>>,
    );

    let handles: Vec<tokio::task::JoinHandle<WorkerResult>> = impl_refs
        .into_iter()
        .map(|impl_ref| {
            let tc = Arc::clone(&testcase_arc);
            let typed_inputs = Arc::clone(&typed_inputs_arc);
            let root = run_root.clone();
            tokio::spawn(async move {
                let plugin_manager = PluginManager::global();
                let per_hart_typed = match typed_inputs.get(&impl_ref) {
                    Some(v) => v,
                    None => {
                        return (
                            impl_ref.clone(),
                            Duration::ZERO,
                            Err(Box::new(std::io::Error::new(
                                std::io::ErrorKind::NotFound,
                                format!(
                                    "Combined typed sequences missing for implementation: {:?}",
                                    impl_ref
                                ),
                            ))
                                as Box<dyn std::error::Error + Send + Sync>),
                        );
                    }
                };
                let start = Instant::now();
                let request = OwnedExecuteRequest {
                    run_root: root.join(&impl_ref),
                    isa_base: tc.config.isa_base,
                    hart_inputs: per_hart_typed.clone(),
                    extension_override: Some(tc.extensions.clone()),
                    float_mode_override: None,
                    alignment_mode,
                    coverage_mode,
                    testcase_ram_range: tc.mem_range.get(&impl_ref).copied(),
                };
                let mut output = match plugin_manager
                    .execute_with_request(impl_ref.clone(), request)
                    .await
                {
                    Ok(output) => output,
                    Err(e) => {
                        return (
                            impl_ref.clone(),
                            start.elapsed(),
                            Err(Box::new(e) as Box<dyn std::error::Error + Send + Sync>),
                        );
                    }
                };
                let elapsed = start.elapsed();
                let memory_base_segments = &tc
                    .config
                    .random_config
                    .memory_access_config
                    .memory_base_register_number_ranges;
                let temp_register_range = memory_base_segments
                    .min()
                    .zip(memory_base_segments.max())
                    .unwrap_or((0, 0));
                let comparison_environment =
                    match build_execution_comparison_environment(&tc, &impl_ref, &output) {
                        Ok(environment) => environment,
                        Err(e) => {
                            return (
                                impl_ref.clone(),
                                elapsed,
                                Err(Box::new(e) as Box<dyn std::error::Error + Send + Sync>),
                            );
                        }
                    };
                if let Err(e) = output.normalize_with_memory_observation_regions(
                    &comparison_environment.memory_regions,
                    &tc.config.random_config.register_operand_config,
                    temp_register_range,
                ) {
                    return (
                        impl_ref.clone(),
                        elapsed,
                        Err(Box::new(e) as Box<dyn std::error::Error + Send + Sync>),
                    );
                }
                (impl_ref, elapsed, Ok(output))
            })
        })
        .collect();

    let mut result = HashMap::new();
    let mut durations: Vec<(String, Duration)> = Vec::new();
    let mut first_err: Option<Box<dyn std::error::Error + Send + Sync>> = None;

    for handle in handles {
        match handle.await {
            Ok((impl_ref, elapsed, Ok(output))) => {
                result.insert(impl_ref.clone(), output);
                durations.push((impl_ref, elapsed));
            }
            Ok((impl_ref, _, Err(e))) => {
                if first_err.is_none() {
                    first_err = Some(Box::new(std::io::Error::other(format!("{impl_ref}: {e}"))));
                }
            }
            Err(err) => {
                if first_err.is_none() {
                    first_err = Some(Box::new(std::io::Error::other(format!(
                        "worker task failed: {err}"
                    ))));
                }
            }
        }
    }

    if let Some(err) = first_err {
        return Err(err);
    }

    if !durations.is_empty() {
        durations.sort_by_key(|(impl_ref, _)| impl_ref.clone());
        let mut report = String::from(
            "# Execution Timings\n\n| Implementation | Duration (s) |\n| --- | --- |\n",
        );
        for (impl_ref, duration) in durations {
            report.push_str(&format!(
                "| {} | {:.3} |\n",
                impl_ref,
                duration.as_secs_f64()
            ));
        }
        let timing_path = run_root.join("execution_timings.md");
        fs::write(timing_path, report)?;
    }

    Ok(result)
}

pub(crate) fn build_execution_context_output_with_weak_fallback(
    output: ExecutionOutput,
    mem_range: (u64, u64),
    per_hart_input_instructions: &[(u32, Vec<InstructionSequence<RiscvInstruction>>)],
) -> Result<ExecutionContextOutput, ContextBuildError> {
    match build_execution_context_output(output.clone(), mem_range, per_hart_input_instructions) {
        Ok(context) => Ok(context),
        Err(ContextBuildError::MissingLogicalInstructionExecution { .. }) => {
            build_partial_execution_context_output(output, mem_range, per_hart_input_instructions)
        }
        Err(error) => Err(error),
    }
}

fn normalized_text_mnemonic(text: &str) -> String {
    text.split_whitespace()
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase()
        .replace('.', "")
}

fn family_request(
    target: &RequiredMultihartFamilyTarget,
) -> riscv_instruction::multihart::MultihartFamilyVariantRequest {
    riscv_instruction::multihart::MultihartFamilyVariantRequest {
        family_kind: target.family_kind.clone(),
        family_name: target.family_name.clone(),
        variant_key: target.variant_key.clone(),
    }
}

/// Concrete memory footprint used by the typed family router.
///
/// Family plans are assembled with the fixed setup values x14 = 0, x15 = 64,
/// and x2 = 128 on every hart.  A family can nevertheless contain more than
/// one logical object, so a writer on another hart is not evidence that every
/// reader or AMO result is variable.  Keep the footprint calculation local to
/// the catalog path and compare the realized byte ranges before allocating a
/// record-only destination.
#[derive(Debug, Clone, Copy)]
struct FamilyMemoryFootprint {
    base_register: u8,
    offset: i64,
    anchor: Option<i128>,
    width_bytes: Option<u16>,
}

fn family_memory_footprint(instruction: &RiscvInstruction) -> Option<FamilyMemoryFootprint> {
    let memories = instruction.memory_operands();
    let [memory] = memories.as_slice() else {
        return None;
    };
    let base_register = memory.base_register.as_ref()?.register;
    if base_register.bank != RegisterBank::Integer || memory.index_register.is_some() {
        return None;
    }
    let offset = memory.offset_value.unwrap_or(0);
    let base_value = match base_register.physical_number {
        14 => Some(0_i128),
        15 => Some(64_i128),
        2 => Some(128_i128),
        _ => None,
    };
    let anchor = base_value.and_then(|base| base.checked_add(i128::from(offset)));
    let width_bytes = match memory.access {
        RuntimeMemoryAccess::Fixed { bytes } if bytes != 0 => Some(bytes),
        RuntimeMemoryAccess::Vector | RuntimeMemoryAccess::CacheBlock => None,
        RuntimeMemoryAccess::Prefetch => Some(0),
        RuntimeMemoryAccess::Fixed { .. } => None,
    };
    Some(FamilyMemoryFootprint {
        base_register: base_register.physical_number,
        offset,
        anchor,
        width_bytes,
    })
}

fn family_memory_footprints_overlap(
    left: FamilyMemoryFootprint,
    right: FamilyMemoryFootprint,
) -> bool {
    match (
        left.anchor,
        right.anchor,
        left.width_bytes,
        right.width_bytes,
    ) {
        (Some(left_start), Some(right_start), Some(left_width), Some(right_width)) => {
            let left_end = left_start + i128::from(left_width) - 1;
            let right_end = right_start + i128::from(right_width) - 1;
            left_start <= right_end && right_start <= left_end
        }
        // A vector/cache-block access has a typed base but no scalar width in
        // this catalog.  Same-anchor overlap is enough to trigger the
        // existing fail-closed lane oracle path; do not infer overlap from a
        // different object merely because another hart writes somewhere.
        (Some(left_start), Some(right_start), _, _) => left_start == right_start,
        _ => left.base_register == right.base_register && left.offset == right.offset,
    }
}

fn family_target_is_writer(role: &MultihartTargetRole) -> bool {
    matches!(
        role,
        MultihartTargetRole::Writer
            | MultihartTargetRole::AtomicRmw { .. }
            | MultihartTargetRole::CompareAndSwap { .. }
            | MultihartTargetRole::StoreConditional { .. }
    )
}

fn family_target_record_only_reason(
    role: &MultihartTargetRole,
) -> Option<MultihartRecordOnlyReason> {
    match role {
        MultihartTargetRole::Reader => Some(MultihartRecordOnlyReason::SharedLoadObservation),
        MultihartTargetRole::AtomicRmw { .. } => Some(MultihartRecordOnlyReason::AtomicOldValue),
        MultihartTargetRole::CompareAndSwap { .. } => {
            Some(MultihartRecordOnlyReason::CompareAndSwapObservation)
        }
        _ => None,
    }
}

/// Return the single integer register written by a family target.
///
/// The explicit family router can only describe a variable result with the
/// typed integer `RecordOnlyRegister` effect.  Keep this check in the family
/// entrypoint instead of allowing the generic router to silently accept a
/// floating point or destination-less observation and leave it in the exact
/// projection.
fn family_target_integer_destination(
    program: &MultihartInstructionProgram<RiscvInstruction>,
    hart_id: u32,
    sequence_slot: usize,
) -> Option<u8> {
    let sequence = program
        .harts
        .get(hart_id as usize)
        .and_then(|hart| hart.get(sequence_slot))?;
    let destinations = sequence
        .instruction
        .register_operands()
        .into_iter()
        .filter(|operand| {
            operand.usage == riscv_instruction_types::RuntimeOperandUsage::Destination
                && operand.register.bank == RegisterBank::Integer
                && operand.register.physical_number != 0
        })
        .map(|operand| operand.register.physical_number)
        .collect::<Vec<_>>();
    match destinations.as_slice() {
        [destination] => Some(*destination),
        _ => None,
    }
}

/// Check whether a variable family result is read by the same hart after the
/// target writes it.
///
/// Family targets are assembled into one architectural stream, while the
/// generic explicit router has a broader contract: it may move a producer to
/// a record-only register and let a later source keep reading the old
/// deterministic register value.  That repair is safe for an ordinary stream,
/// but it severs a data, control, address, or atomic dependency declared by a
/// typed family.  A family has no symbolic value-propagation oracle at this
/// layer, so reject the candidate before routing rather than silently changing
/// the later input.
fn family_target_has_later_result_consumer(
    program: &MultihartInstructionProgram<RiscvInstruction>,
    hart_id: u32,
    sequence_slot: usize,
    destination: u8,
    random_config: &RandomConfig,
) -> bool {
    let Some(hart) = program.harts.get(hart_id as usize) else {
        return true;
    };
    let Some(target) = hart.get(sequence_slot) else {
        return true;
    };
    let consumes = |instruction: &RiscvInstruction| {
        // Family routing has no symbolic value-propagation oracle.  Include
        // every typed integer read here, including AMOCAS's hidden compare
        // input, Zcmp compound operands, and memory operands whose address
        // register is exposed only through `memory_operands()`.  Otherwise a
        // variable family result could be rewritten away from an ordinary
        // source while still changing a later atomic/control/address input.
        integer_source_registers(instruction, random_config).contains(&destination)
    };

    // The target's own source operands are read before its destination is
    // written and therefore are not consumers of the new variable result.
    // Its post capsule runs after the write and must be checked.
    if target.post_instructions.iter().any(consumes) {
        return true;
    }
    hart.iter()
        .skip(sequence_slot.saturating_add(1))
        .flat_map(|sequence| {
            sequence
                .pre_instructions
                .iter()
                .chain(std::iter::once(&sequence.instruction))
                .chain(sequence.post_instructions.iter())
        })
        .any(consumes)
}

fn generate_required_multihart_family_testcase<R: rand::Rng>(
    rng: &mut R,
    fixed_trace_private_hart_windows: bool,
    testcase_config: TestCaseConfig,
    extensions: &IsaExtensions,
    mem_range: BTreeMap<String, (u64, u64)>,
    random_config: &RandomConfig,
    _impls: &[String],
) -> Result<GeneratedTestCase, GenerationError> {
    let hart_count = testcase_config.hart_count();
    if hart_count < 2 {
        return Err(GenerationError::RequiredMultihartFamilyNeedsMultipleHarts { hart_count });
    }
    if !testcase_config.required_instruction_targets.is_empty()
        || testcase_config
            .extension_counts
            .values()
            .any(|count| *count != 0)
    {
        return Err(GenerationError::RequiredMultihartFamilyMixedWithRandomTargets);
    }

    let xlen = match testcase_config.isa_base {
        ISABase::Rv32 => riscv_instruction_types::XLen::X32,
        ISABase::Rv64 => riscv_instruction_types::XLen::X64,
    };
    let configured_extensions = testcase_config
        .extension_counts
        .keys()
        .map(|extension| extension.to_ascii_lowercase())
        .collect::<BTreeSet<_>>();
    let requests = testcase_config
        .required_multihart_family_targets
        .iter()
        .map(family_request)
        .collect::<Vec<_>>();
    for (target, request) in testcase_config
        .required_multihart_family_targets
        .iter()
        .zip(&requests)
    {
        let resolved =
            riscv_instruction::multihart::resolve_multihart_family_variant(request, xlen)?;
        if resolved.hart_count() as u32 != hart_count {
            return Err(GenerationError::RequiredMultihartFamilyHartCountMismatch {
                required_hart_count: resolved.hart_count() as u32,
                configured_hart_count: hart_count,
            });
        }
        for required in resolved.exact_requested_extension_set() {
            if !configured_extensions.contains(&required.to_ascii_lowercase()) {
                return Err(
                    GenerationError::RequiredMultihartFamilyExtensionNotExplicit {
                        family_kind: target.family_kind.clone(),
                        family_name: target.family_name.clone(),
                        variant_key: target.variant_key.clone(),
                        extension: required.clone(),
                    },
                );
            }
        }
    }

    let mut program =
        riscv_instruction::multihart::build_multihart_family_instruction_program(&requests, xlen)?;
    riscv_instruction::multihart::materialize_multihart_address_normalization_effects(&mut program)
        .map_err(
            |error| GenerationError::GeneratedInstructionCapabilityMismatch {
                details: format!("family address-normalization metadata failed: {error}"),
            },
        )?;
    for hart in &program.harts {
        validate_generated_instruction_capabilities(hart, extensions, testcase_config.isa_base)?;
    }
    let init_program = generate_initialization_instructions_for_harts_with_rng_and_memory_size(
        extensions,
        testcase_config.isa_base,
        testcase_config.mem_size,
        testcase_config.effective_memory_size_bytes()?,
        random_config,
        hart_count,
        testcase_config.multicore_sync_config(),
        rng,
        fixed_trace_private_hart_windows,
    )?;
    let harts = canonical_hart_programs_from_sequences(
        &init_program,
        program.harts,
        &program.plan.shared_base_address_sequence_indices,
    );
    let mut testcase = GeneratedTestCase {
        config: testcase_config,
        harts,
        mem_range,
        extensions: extensions.clone(),
        multihart_sequence_plan: Some(program.plan),
    };
    testcase.repair_multihart_address_data_aliases();
    validate_multihart_asm_instruction_budget(&testcase)?;
    Ok(testcase)
}

/// Keep every generated hart ASM within the bounded execution size. Count the
/// finalized INIT and TEST streams and conservatively expand source pseudos,
/// so specialized required-family paths cannot bypass the fragment budget.
fn validate_multihart_asm_instruction_budget(
    testcase: &GeneratedTestCase,
) -> Result<(), GenerationError> {
    if !testcase.config.is_multihart() {
        return Ok(());
    }
    let xlen = match testcase.config.isa_base {
        ISABase::Rv32 => riscv_instruction_types::XLen::X32,
        ISABase::Rv64 => riscv_instruction_types::XLen::X64,
    };
    let limit = riscv_instruction::fragments::MAX_ASM_INSTRUCTIONS_PER_PROGRAM;
    for hart in &testcase.harts {
        let count = hart
            .init
            .iter()
            .chain(&hart.test)
            .flat_map(|sequence| {
                sequence
                    .pre_instructions
                    .iter()
                    .chain(std::iter::once(&sequence.instruction))
                    .chain(sequence.post_instructions.iter())
            })
            .map(|instruction| {
                riscv_instruction::fragments::machine_instruction_upper_bound(
                    std::slice::from_ref(instruction),
                    xlen,
                )
            })
            .sum::<usize>();
        if count > limit {
            return Err(GenerationError::RandomSequence {
                source: riscv_instruction_types::RandomGenerationError::new(
                    "multi-hart ASM instruction budget",
                    format!(
                        "hart {} requires at most {count} machine instructions, above the per-ASM limit of {limit}",
                        hart.hart_id
                    ),
                ),
            });
        }
    }
    Ok(())
}

/// Verify the provider-reported physical mappings before instruction sampling
/// and again on the finalized testcase. The instruction-crates contract uses
/// logical per-hart offsets; this check ties it to the larger runtime mapping
/// that reserves one `mem_size` slice for each hart.
fn validate_multihart_provider_memory_layout(
    config: &TestCaseConfig,
    mem_ranges: &BTreeMap<String, (u64, u64)>,
) -> Result<(), GenerationError> {
    let fail = |details: String| GenerationError::RandomSequence {
        source: riscv_instruction_types::RandomGenerationError::new(
            "unique multi-hart runtime memory layout",
            details,
        ),
    };
    let expected_mapped_size = config.effective_memory_size_bytes()?;
    if config.hart_count() < 2 || !config.private_memory_per_hart || mem_ranges.is_empty() {
        return Err(fail(
            "strict generation requires multiple harts, private per-hart windows, and provider mappings".to_string(),
        ));
    }
    if mem_ranges.values().any(|(start, end)| {
        end.checked_sub(*start)
            .and_then(|span| span.checked_add(1))
            .is_none_or(|mapped_size| mapped_size < expected_mapped_size)
    }) {
        return Err(fail(format!(
            "provider memory mappings do not cover the complete private-hart layout of {expected_mapped_size} bytes"
        )));
    }
    Ok(())
}

fn validate_multihart_physical_windows(
    provider: &str,
    mapping_start: u64,
    mapping_end_inclusive: u64,
    hart_count: u32,
    hart_window_size: u64,
    hart_stride: u64,
    required_alignment: u64,
) -> Result<(), String> {
    if hart_count < 2 || hart_window_size == 0 || required_alignment == 0 {
        return Err(format!(
            "provider `{provider}` strict layout has invalid hart count, window size, or alignment"
        ));
    }
    if hart_stride < hart_window_size {
        return Err(format!(
            "provider `{provider}` private stride {hart_stride} is smaller than hart window {hart_window_size}"
        ));
    }
    if mapping_start % required_alignment != 0 {
        return Err(format!(
            "provider `{provider}` physical program-memory base 0x{mapping_start:x} is not aligned to {required_alignment} bytes"
        ));
    }
    for hart_id in 0..hart_count {
        let hart_offset = hart_stride.checked_mul(u64::from(hart_id)).ok_or_else(|| {
            format!("provider `{provider}` private-memory offset overflows for hart {hart_id}")
        })?;
        let hart_start = mapping_start.checked_add(hart_offset).ok_or_else(|| {
            format!("provider `{provider}` physical base overflows for hart {hart_id}")
        })?;
        let hart_end = hart_start
            .checked_add(hart_window_size - 1)
            .ok_or_else(|| {
                format!("provider `{provider}` physical end overflows for hart {hart_id}")
            })?;
        if hart_start % required_alignment != 0 {
            return Err(format!(
                "provider `{provider}` physical base 0x{hart_start:x} for hart {hart_id} is not aligned to {required_alignment} bytes; private stride {hart_stride} changes its alignment phase"
            ));
        }
        if hart_end > mapping_end_inclusive {
            return Err(format!(
                "provider `{provider}` physical window for hart {hart_id} ends at 0x{hart_end:x}, past mapped end 0x{mapping_end_inclusive:x}"
            ));
        }
    }
    Ok(())
}

/// Provider-neutral test for a PMA domain that is ordinary cacheable main
/// memory.  Domains that need a platform agent (MMIO, shared executable text,
/// page tables) are excluded and stay behind an explicit provider attestation.
fn is_ordinary_ram_domain(pma: riscv_instruction_types::MultihartPmaDomain) -> bool {
    matches!(
        pma,
        riscv_instruction_types::MultihartPmaDomain::CacheableCoherentMainMemory
            | riscv_instruction_types::MultihartPmaDomain::CacheableNonCoherentMemory
    )
}

/// True when the half-open interval `[start, start + size)` lies inside one of
/// the supplied half-open provider ranges.
fn intervals_cover(ranges: &[(u64, u64)], start: u64, size: u64) -> bool {
    let Some(end) = start.checked_add(size) else {
        return false;
    };
    size != 0
        && ranges.iter().any(|(range_start, range_end)| {
            *range_start < *range_end && *range_start <= start && end <= *range_end
        })
}

/// Validate a memory object's final address against the provider mapping.
/// Symbol-only objects cannot be certified at this boundary: their linked
/// address must be supplied by a post-link inspection before execution.
fn validate_multihart_physical_object_mapping(
    provider: &str,
    object: &riscv_instruction_types::MultihartMemoryObject,
    mapping_start: u64,
    mapping_end_inclusive: u64,
    ordinary_ram_ranges: &[(u64, u64)],
    hart_count: u32,
    hart_stride: u64,
    accesses: &[(u64, u16, u32)],
    system: Option<&riscv_instruction::fragments::FragmentSystemProfile>,
) -> Result<(), String> {
    use riscv_instruction_types::{MultihartMemoryOwnership, MultihartPmaDomain};

    if !matches!(
        object.pma,
        MultihartPmaDomain::CacheableCoherentMainMemory
            | MultihartPmaDomain::CacheableNonCoherentMemory
    ) {
        return Err(format!(
            "provider `{provider}` cannot certify the physical range for `{}` in PMA domain {:?}",
            object.object_id, object.pma,
        ));
    }
    // A provider mapping is only meaningful for an object whose final address is
    // already known.  The harness-placed protocol objects (the emitted shared
    // data and flag images) are addressed by symbol at generation time, so this
    // boundary cannot name their final address.  It can still certify that they
    // are placeable: the extent must fit inside one hart window of a range the
    // caller has already proven to be provider ordinary RAM, with a satisfiable
    // alignment.  Their concrete address is resolved after linking and reaches
    // the comparison through ordinary mechanical normalization; it is never
    // invented here from a provider name or a default layout.
    let mut symbol_placed = false;
    let (physical_address, object_end) = match (object.virtual_address, object.physical_address) {
        (Some(virtual_address), Some(physical_address)) => {
            let provider_bound_system = system.is_some_and(|system| {
                virtual_address == system.data_virtual_address
                    && physical_address == system.data_physical_address
                    && object.object_id == riscv_instruction::fragments::DATA_SYMBOL
            });
            if virtual_address != physical_address && !provider_bound_system {
                return Err(format!(
                    "memory object `{}` uses VA 0x{virtual_address:x} and PA 0x{physical_address:x}, but provider `{provider}` supplies no VA-to-PA mapping contract",
                    object.object_id,
                ));
            }
            if physical_address % u64::from(object.alignment_bytes) != 0 {
                return Err(format!(
                    "memory object `{}` physical base 0x{physical_address:x} violates its {}-byte alignment",
                    object.object_id, object.alignment_bytes,
                ));
            }
            let object_end = physical_address
                .checked_add(object.size_bytes)
                .ok_or_else(|| {
                    format!(
                        "memory object `{}` physical end overflows",
                        object.object_id
                    )
                })?;
            let mapping_end_exclusive = mapping_end_inclusive.checked_add(1).ok_or_else(|| {
                format!(
                    "provider `{provider}` mapped end cannot be represented as an exclusive bound"
                )
            })?;
            if !provider_bound_system
                && (physical_address < mapping_start || object_end > mapping_end_exclusive)
            {
                return Err(format!(
                    "memory object `{}` physical interval [0x{physical_address:x},0x{object_end:x}) lies outside provider `{provider}` mapping [0x{mapping_start:x},0x{mapping_end_exclusive:x})",
                    object.object_id,
                ));
            }
            if !ordinary_ram_ranges.iter().any(|&(ram_start, ram_end)| {
                ram_start < ram_end && ram_start <= physical_address && object_end <= ram_end
            }) {
                return Err(format!(
                    "memory object `{}` physical interval [0x{physical_address:x},0x{object_end:x}) is not covered by provider `{provider}` ordinary RAM",
                    object.object_id,
                ));
            }
            (physical_address, object_end)
        }
        (None, None) => {
            symbol_placed = true;
            let alignment = u64::from(object.alignment_bytes);
            if alignment == 0 || !alignment.is_power_of_two() {
                return Err(format!(
                    "memory object `{}` declares a non-power-of-two {}-byte alignment",
                    object.object_id, object.alignment_bytes,
                ));
            }
            // The linker places this symbol inside the guest program image
            // (`.data.riscv_fuzz_sync` where the provider linker script keeps
            // that section, otherwise the ordinary data image) and assigns the
            // final address there.  Nothing in this contract names that base:
            // the image origin is a provider linker-script fact and is not part
            // of the relocation window this boundary is given.  Trying to
            // predict the address from the window base rejected extents that in
            // fact link and run, for example the 256-byte shared image under a
            // 256-byte private stride, because an aligned slot of that size
            // cannot fit in a single hart window of the relocation range.
            //
            // Placeability of a symbol-placed extent is a link-time fact: the
            // build fails when the image cannot hold it, and the linked ELF is
            // re-checked by the toolchain's sync-section inspection before the
            // comparison observes the resolved symbol range.  This boundary
            // only rejects contracts no linker could satisfy.
            if object.size_bytes == 0 {
                return Err(format!(
                    "memory object `{}` declares a zero-byte extent",
                    object.object_id,
                ));
            }
            // The remaining checks are object-relative: the concrete base is
            // supplied by the linker after generation.
            (0, object.size_bytes)
        }
        (virtual_address, physical_address) => {
            return Err(format!(
                "memory object `{}` supplies an inconsistent address pair (VA {virtual_address:?}, PA {physical_address:?})",
                object.object_id,
            ));
        }
    };

    if object.ownership == MultihartMemoryOwnership::HartLocal {
        let owner_hart = object.owner_hart.ok_or_else(|| {
            format!(
                "hart-local memory object `{}` has no owner hart",
                object.object_id
            )
        })?;
        if owner_hart >= hart_count {
            return Err(format!(
                "hart-local memory object `{}` names absent owner hart {owner_hart}",
                object.object_id,
            ));
        }
        let owner_start = mapping_start
            .checked_add(
                hart_stride
                    .checked_mul(u64::from(owner_hart))
                    .ok_or_else(|| {
                        format!(
                            "memory object `{}` owner-hart offset overflows",
                            object.object_id
                        )
                    })?,
            )
            .ok_or_else(|| {
                format!(
                    "memory object `{}` owner-hart base overflows",
                    object.object_id
                )
            })?;
        let owner_end = owner_start.checked_add(hart_stride).ok_or_else(|| {
            format!(
                "memory object `{}` owner-hart end overflows",
                object.object_id
            )
        })?;
        // A harness-placed object carries no concrete base yet; the extent check
        // above already bounds it to a single hart window, so the owner-window
        // interval check applies only to objects with a finalized address.
        if !symbol_placed && (physical_address < owner_start || object_end > owner_end) {
            return Err(format!(
                "hart-local memory object `{}` lies outside owner hart {owner_hart}'s physical window [0x{owner_start:x},0x{owner_end:x})",
                object.object_id,
            ));
        }
    }

    for &(offset, width, hart_id) in accesses {
        if !matches!(width, 1 | 2 | 4 | 8 | 16) {
            return Err(format!(
                "memory object `{}` has unsupported typed access width {width} bytes",
                object.object_id,
            ));
        }
        if hart_id >= hart_count {
            return Err(format!(
                "memory object `{}` access names absent hart {hart_id}",
                object.object_id,
            ));
        }
        let access_address = physical_address.checked_add(offset).ok_or_else(|| {
            format!(
                "memory object `{}` access address overflows",
                object.object_id
            )
        })?;
        let access_end = access_address
            .checked_add(u64::from(width))
            .ok_or_else(|| format!("memory object `{}` access end overflows", object.object_id))?;
        if access_end > object_end {
            return Err(format!(
                "{width}-byte access at object `{}` offset 0x{offset:x} exceeds its {}-byte extent",
                object.object_id, object.size_bytes,
            ));
        }
        if access_address % u64::from(width) != 0 {
            return Err(format!(
                "{width}-byte access to object `{}` at physical address 0x{access_address:x} is misaligned",
                object.object_id,
            ));
        }
        if object.ownership == MultihartMemoryOwnership::HartLocal
            && object.owner_hart != Some(hart_id)
        {
            return Err(format!(
                "hart {hart_id} accesses hart-local object `{}` owned by {:?}",
                object.object_id, object.owner_hart,
            ));
        }
    }

    Ok(())
}

/// Revalidate a persisted strict multi-hart testcase against the currently
/// selected provider profiles and physical program-memory mappings immediately
/// before replay or execution. Generation-time validation alone is not enough:
/// callers can deserialize, edit, reduce, or directly construct a testcase
/// after the original certificate was issued.
///
/// This boundary accepts only inputs that can be recertified from their actual
/// initialization and target streams. It also binds the stored relocation
/// ranges to the current provider metadata, verifies the hart stride preserves
/// the maximum supported access alignment, and rejects typed memory objects
/// whose required platform facts are not available from provider metadata.
pub fn validate_multihart_provider_input(
    testcase: &GeneratedTestCase,
    impls: &[String],
) -> Result<(), GenerationError> {
    crate::fragment_provider::validate_fragment_provider_contract(testcase, impls)?;
    let fail = |details: String| GenerationError::RandomSequence {
        source: riscv_instruction_types::RandomGenerationError::new(
            "multi-hart provider-boundary validation",
            details,
        ),
    };
    let config = &testcase.config;
    if config.mem_size == 0 {
        return Err(fail("testcase memory window is empty".to_string()));
    }
    if impls.is_empty() {
        return Err(fail(
            "strict execution requires at least one selected provider".to_string(),
        ));
    }
    if config.hart_count() < 2 || !config.private_memory_per_hart {
        return Err(fail(
            "strict multi-hart execution requires at least two harts with private per-hart memory windows".to_string(),
        ));
    }
    if testcase.harts.len() != config.hart_count() as usize {
        return Err(fail(format!(
            "testcase contains {} hart streams but its config declares {}",
            testcase.harts.len(),
            config.hart_count(),
        )));
    }
    for hart in &testcase.harts {
        let sequences = hart
            .init
            .iter()
            .chain(&hart.test)
            .cloned()
            .collect::<Vec<_>>();
        crate::sequence_filter::validate_complete_instruction_extension_requirements(
            &sequences,
            &testcase.extensions,
            config.isa_base,
        )
        .map_err(|details| {
            fail(format!(
                "hart {} contains an instruction outside the persisted execution ISA: {details}",
                hart.hart_id,
            ))
        })?;
    }
    let execution_profile = crate::fragment_request::execution_profile_for_testcase(config);
    if !execution_profile.admits_poll() {
        return Err(fail(
            "persisted/provider-bound execution configuration does not guarantee disabled interrupts and deterministic handler state at fragment entry".to_string(),
        ));
    }

    let effective_memory_size = config.effective_memory_size_bytes()?;
    let expected_provider_ranges = mem_range(impls, config.isa_base, effective_memory_size)?;
    if testcase.mem_range != expected_provider_ranges {
        return Err(fail(format!(
            "persisted provider memory relocation does not match the current provider layout; testcase={:?}, current={:?}",
            testcase.mem_range, expected_provider_ranges,
        )));
    }
    validate_multihart_provider_memory_layout(config, &expected_provider_ranges)?;

    let max_access_width = config.isa_base.instruction_max_access_width() as u64;
    let mapping_alignment =
        program_memory_alignment(config.isa_base, config.isa_base.word_size() as u64);
    if config.mem_size % mapping_alignment != 0 {
        return Err(fail(format!(
            "per-hart memory stride {} is not a multiple of required provider relocation alignment {}",
            config.mem_size, mapping_alignment,
        )));
    }
    if config.mem_size < max_access_width {
        return Err(fail(format!(
            "per-hart memory window {} is smaller than the ISA's maximum access width {}",
            config.mem_size, max_access_width,
        )));
    }
    for (provider, &(mapping_start, mapping_end)) in &expected_provider_ranges {
        validate_multihart_physical_windows(
            provider,
            mapping_start,
            mapping_end,
            config.hart_count(),
            config.mem_size,
            config.private_memory_stride_bytes(),
            mapping_alignment,
        )
        .map_err(&fail)?;
    }

    let plugin_manager = PluginManager::global();
    let plan = testcase
        .multihart_sequence_plan
        .as_ref()
        .ok_or_else(|| fail("strict testcase has no multi-hart sequence plan".to_string()))?;
    plan.validate_execution_contracts().map_err(|details| {
        fail(format!(
            "persisted multi-hart plan has invalid execution contracts: {details}"
        ))
    })?;
    let fragment_has_unaligned_access = plan.fragment_plan.as_ref().is_some_and(|record| {
        record
            .fragments
            .iter()
            .flat_map(|fragment| fragment.accesses.iter())
            .any(|access| u64::from(access.byte_offset) % u64::from(access.width_bytes) != 0)
    });
    if fragment_has_unaligned_access
        && !config.fragment_execution_profile.architectural_byte_effects
    {
        return Err(fail("fragment contains an unaligned access without the complete architectural byte-effects contract".to_string()));
    }
    let mut memory_object_accesses = BTreeMap::<String, Vec<(u64, u16, u32)>>::new();
    for record in &plan.comparison_effects {
        let MultihartComparisonEffect::DerivedRegister { witnesses, .. } = &record.effect else {
            continue;
        };
        for witness in witnesses {
            let riscv_instruction_types::MultihartDerivedRegisterWitness::MemoryLoad {
                location,
                width_bytes,
                symbol,
                symbol_addend,
                ..
            } = witness
            else {
                continue;
            };
            let offset = u64::try_from(*symbol_addend).map_err(|_| {
                fail(format!(
                    "memory-load witness for `{symbol}` has negative symbol offset {symbol_addend}"
                ))
            })?;
            memory_object_accesses
                .entry(symbol.clone())
                .or_default()
                .push((offset, *width_bytes, location.hart_id));
        }
    }
    let mut atomic_requirements = Vec::<(u16, MemoryConcurrencyClass)>::new();
    for impl_ref in impls {
        let profile = plugin_manager.isa_profile(impl_ref, config.isa_base);
        if !profile.supported {
            return Err(fail(format!(
                "provider `{impl_ref}` no longer advertises the testcase ISA base {:?}",
                config.isa_base,
            )));
        }
        if profile.effective_max_hart_count() < config.hart_count() {
            return Err(fail(format!(
                "provider `{impl_ref}` supports at most {} harts for {:?}, testcase requests {}",
                profile.effective_max_hart_count(),
                config.isa_base,
                config.hart_count(),
            )));
        }
        if !profile.unaligned_access_support.aligned {
            return Err(fail(format!(
                "provider `{impl_ref}` does not declare naturally aligned memory accesses supported for {:?}",
                config.isa_base,
            )));
        }
        if fragment_has_unaligned_access && !profile.unaligned_access_support.unaligned {
            return Err(fail(format!(
                "provider `{impl_ref}` does not declare normally-completing unaligned accesses supported for {:?}",
                config.isa_base,
            )));
        }
        if !isa_extensions_are_subset(&testcase.extensions, &profile.extensions) {
            return Err(fail(format!(
                "persisted testcase ISA extensions are not a subset of provider `{impl_ref}`'s current {:?} profile",
                config.isa_base,
            )));
        }

        let plugin = plugin_manager.try_plugin(impl_ref).ok_or_else(|| {
            fail(format!(
                "selected provider `{impl_ref}` is no longer loaded"
            ))
        })?;
        let declared_facts = plugin.metadata().strict_multihart_facts.clone();
        if let Some(facts) = declared_facts.as_ref()
            && !facts.is_well_formed()
        {
            return Err(fail(format!(
                "provider `{impl_ref}` has malformed strict multi-hart execution facts"
            )));
        }
        // Ordinary RAM is a provider-owned fact.  A provider that declares an
        // explicit strict-execution RAM window is taken at its word.  A
        // provider that declares none is still bound by the program memory
        // range it already publishes, because the testcase mapping above is
        // derived from exactly that range.  No third source is invented and
        // the two are never mixed.
        let mut ordinary_ram_ranges = match declared_facts.as_ref() {
            Some(facts) if !facts.ordinary_ram_ranges.is_empty() => {
                facts.ordinary_ram_ranges.clone()
            }
            _ => {
                let (provider_start, provider_end) = plugin_manager
                    .try_program_mem_range(impl_ref)
                    .ok_or_else(|| {
                        fail(format!(
                            "provider `{impl_ref}` declares no program memory range"
                        ))
                    })?;
                vec![(provider_start, provider_end.saturating_add(1))]
            }
        };
        ordinary_ram_ranges.sort_unstable();
        let (mapping_start, _) = expected_provider_ranges[impl_ref];
        if !intervals_cover(&ordinary_ram_ranges, mapping_start, effective_memory_size) {
            return Err(fail(format!(
                "provider `{impl_ref}` does not cover the complete testcase mapping [0x{mapping_start:x}, +0x{effective_memory_size:x}) with its declared ordinary RAM"
            )));
        }

        // Privilege and interrupt state at the generated target entry only
        // change the normalized observation of a protocol that actually
        // reaches a device or a privileged resource.  Those protocols stay
        // fail-closed on an explicit provider attestation.  A purely
        // ordinary-RAM protocol is not blocked on an attestation its compared
        // output does not depend on; the missing attestation is recorded in
        // the generation contract instead of being turned into a match.
        let requires_privileged_attestation = execution_profile.system.is_some()
            || plan.memory_layout_contract.mmio_agent
            || plan
                .memory_objects
                .iter()
                .any(|object| !is_ordinary_ram_domain(object.pma));
        if requires_privileged_attestation {
            let Some(facts) = declared_facts.as_ref() else {
                return Err(fail(format!(
                    "provider `{impl_ref}` declares no strict multi-hart execution facts, so its device or privileged platform facts cannot be certified"
                )));
            };
            match execution_profile
                .system
                .as_ref()
                .map(|system| system.entry_privilege)
                .unwrap_or(riscv_instruction::fragments::FragmentPrivilege::Machine)
            {
                riscv_instruction::fragments::FragmentPrivilege::Machine => {
                    if facts.machine_mode_at_target_entry != Some(true)
                        || facts.machine_interrupts_disabled_at_target_entry != Some(true)
                    {
                        return Err(fail(format!(
                            "provider `{impl_ref}` does not attest machine entry with disabled machine interrupts"
                        )));
                    }
                }
                riscv_instruction::fragments::FragmentPrivilege::Supervisor => {
                    let system_facts = facts.system_environment.as_ref().ok_or_else(|| fail(format!("provider `{impl_ref}` supplies no fixed supervisor entry/root/handler environment")))?;
                    if facts.machine_mode_at_target_entry != Some(false)
                        || !system_facts.supervisor_mode_at_target_entry
                        || !system_facts.supervisor_interrupts_disabled_at_target_entry
                        || system_facts.fixed_satp_at_target_entry
                            != execution_profile
                                .system
                                .as_ref()
                                .and_then(|system| system.fixed_satp)
                    {
                        return Err(fail(format!(
                            "provider `{impl_ref}` does not attest the exact supervisor entry, immutable satp and disabled interrupts"
                        )));
                    }
                }
            }
            if execution_profile.system.is_some()
                && facts
                    .system_environment
                    .as_ref()
                    .is_none_or(|system| system.architectural_memory_address_domain.is_none())
            {
                return Err(fail(format!(
                    "provider `{impl_ref}` supplies no exact architectural store address domain"
                )));
            }
        }

        let (mapping_start, mapping_end) = expected_provider_ranges[impl_ref];
        for object in &plan.memory_objects {
            let accesses = memory_object_accesses
                .get(&object.object_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            validate_multihart_physical_object_mapping(
                impl_ref,
                object,
                mapping_start,
                mapping_end,
                &ordinary_ram_ranges,
                config.hart_count(),
                config.private_memory_stride_bytes(),
                accesses,
                execution_profile.system.as_ref(),
            )
            .map_err(&fail)?;
        }

        // Shared-memory coherence is a provider fact.  A provider that
        // explicitly denies coherence is rejected, because the protocol then
        // has no single normalized result.  A provider that is silent is not
        // rejected: the compared outputs are the ones the guest actually
        // computed, and inventing a coherence model on the provider's behalf
        // is exactly the kind of CPU-internal assumption this project does not
        // make.  `strict_multihart_input_validation.json` records the missing
        // attestation.
        if declared_facts
            .as_ref()
            .and_then(|facts| facts.shared_main_memory_coherent)
            == Some(false)
        {
            return Err(fail(format!(
                "provider `{impl_ref}` confirms shared ordinary main memory is not coherent, so no single normalized result exists"
            )));
        }

        for hart in &testcase.harts {
            for sequence in hart.init.iter().chain(&hart.test) {
                for instruction in sequence
                    .pre_instructions
                    .iter()
                    .chain(std::iter::once(&sequence.instruction))
                    .chain(sequence.post_instructions.iter())
                {
                    let Some(concurrency) = instruction
                        .instruction_metadata()
                        .and_then(|metadata| metadata.concurrency_semantics())
                    else {
                        continue;
                    };
                    if !matches!(
                        concurrency.class,
                        MemoryConcurrencyClass::AtomicRmw
                            | MemoryConcurrencyClass::CompareAndSwap
                            | MemoryConcurrencyClass::LoadReserved
                            | MemoryConcurrencyClass::StoreConditional
                            | MemoryConcurrencyClass::ShadowStackAtomic
                    ) {
                        continue;
                    }
                    let Some(width) = concurrency.access_width_bytes else {
                        return Err(fail(format!(
                            "atomic instruction `{}` has no catalogued access width, so provider PMA cannot be checked",
                            instruction.canonical_mnemonic(),
                        )));
                    };
                    let requirement = (width, concurrency.class);
                    if !atomic_requirements.contains(&requirement) {
                        atomic_requirements.push(requirement);
                    }
                }
            }
        }

        if !atomic_requirements.is_empty() {
            let Some(pma) = profile.sync_atomic_pma.as_ref() else {
                return Err(fail(format!(
                    "provider `{impl_ref}` has no explicit atomic-PMA declaration for the testcase's atomic operations"
                )));
            };
            if !pma.is_well_formed() {
                return Err(fail(format!(
                    "provider `{impl_ref}` has malformed atomic-PMA metadata"
                )));
            }
            for &(width, class) in &atomic_requirements {
                let Ok(width_u8) = u8::try_from(width) else {
                    return Err(fail(format!(
                        "provider `{impl_ref}` cannot attest unsupported atomic access width {width} bytes"
                    )));
                };
                match class {
                    MemoryConcurrencyClass::CompareAndSwap if !pma.supports_cas => {
                        return Err(fail(format!(
                            "provider `{impl_ref}` does not declare CAS support in its atomic PMA"
                        )));
                    }
                    MemoryConcurrencyClass::LoadReserved
                    | MemoryConcurrencyClass::StoreConditional
                        if !pma.supports_lrsc =>
                    {
                        return Err(fail(format!(
                            "provider `{impl_ref}` does not declare LR/SC support in its atomic PMA"
                        )));
                    }
                    _ => {}
                }
                if !pma.widths_bytes.contains(&width_u8) {
                    return Err(fail(format!(
                        "provider `{impl_ref}` does not declare {width}-byte atomic accesses in its PMA"
                    )));
                }
                for (hart_id, hart) in testcase.harts.iter().enumerate() {
                    let (mapping_start, _) = expected_provider_ranges[impl_ref];
                    let hart_start = mapping_start
                        .checked_add(
                            config
                                .private_memory_stride_bytes()
                                .checked_mul(hart.hart_id.into())
                                .ok_or_else(|| {
                                    fail(format!(
                                        "provider `{impl_ref}` atomic-PMA window offset overflows for hart {hart_id}"
                                    ))
                                })?,
                        )
                        .ok_or_else(|| {
                            fail(format!(
                                "provider `{impl_ref}` atomic-PMA address overflows for hart {hart_id}"
                            ))
                        })?;
                    if !pma.covers(hart_start, config.mem_size, width_u8) {
                        return Err(fail(format!(
                            "provider `{impl_ref}` atomic PMA does not cover the complete private memory window for hart {hart_id} at width {width}"
                        )));
                    }
                }
            }
        }
    }

    // Validate architectural support against the provider intersection.
    // GNU-assembler spelling is an execution-toolchain concern handled at
    // the assembler boundary; filtering here would reject supported catalog
    // instructions such as Spike's lowered Zalasr forms after generation.
    let common_extensions = plugin_manager.extensions_for_impls(impls, config.isa_base);
    if !isa_extensions_are_subset(&testcase.extensions, &common_extensions) {
        return Err(fail(
            "persisted testcase ISA extensions are not supported by every selected provider"
                .to_string(),
        ));
    }

    // A paired-fragment program carries its own contract. Its generator
    // re-derives every fragment's byte accesses from the emitted code, so the
    // exact-capsule certificate (which assumes a straight-line, poll-free
    // capsule) does not apply.
    let Some(record) = plan.fragment_plan.as_ref() else {
        return Err(fail(
            "multi-hart testcase has no paired-fragment contract".to_string(),
        ));
    };
    riscv_instruction_types::fragments::validate_fragment_plan_record(record, config.hart_count())
        .map_err(|details| fail(format!("fragment plan revalidation failed: {details}")))?;
    // The metadata pass above only checks the record against itself. Rebuild
    // the finalized streams and revalidate the exact instruction manifest, so
    // a rewritten instruction or a dropped fragment cannot keep the
    // certificate.
    crate::fragment_manifest::validate_fragment_manifest(testcase, record)
        .map_err(|details| fail(format!("fragment manifest revalidation failed: {details}")))?;

    Ok(())
}

fn isa_extensions_are_subset(candidate: &IsaExtensions, supported: &IsaExtensions) -> bool {
    match (candidate, supported) {
        (IsaExtensions::Rv32(candidate), IsaExtensions::Rv32(supported)) => candidate
            .iter()
            .all(|extension| supported.contains(extension)),
        (IsaExtensions::Rv64(candidate), IsaExtensions::Rv64(supported)) => candidate
            .iter()
            .all(|extension| supported.contains(extension)),
        _ => false,
    }
}

/// Keep broad per-hart ISA sampling, while moving all incidental shared
/// traffic out of the ordinary random instruction streams.  Shared data
/// traffic for these testcases is added afterward from a typed scenario plan.
fn normalize_multihart_generation_for_unique_outputs(config: &mut TestCaseConfig) {
    let xlen = match config.isa_base {
        ISABase::Rv32 => XLen::X32,
        ISABase::Rv64 => XLen::X64,
    };
    let flen = match config.float_extension {
        FloatExtension::None => None,
        FloatExtension::F => Some(riscv_instruction_types::FLen::F32),
        FloatExtension::FD => Some(riscv_instruction_types::FLen::F64),
        FloatExtension::FDQ => Some(riscv_instruction_types::FLen::F128),
    };
    // The persisted testcase config is rechecked by instruction-crates after
    // initialization and stream materialization. Keep its architectural width
    // in lockstep with the effective per-window RandomConfig used for sampling.
    config.random_config.isa_profile = riscv_instruction_types::IsaProfile::new(xlen, flen);
    config
        .random_config
        .vector_execution_config
        .tail_agnostic_probability = 0.0;
    config
        .random_config
        .vector_execution_config
        .mask_agnostic_probability = 0.0;
    let crate::testcase::HartConfig::Multi { sync, .. } = &mut config.hart_config else {
        return;
    };
    sync.interaction_slot_ratio = 0.0;
    sync.exact_interaction_pair_count = Some(0);
    sync.shared_address_ratio = 0.0;
    sync.correlated_register_slot_ratio = 0.0;
    sync.coupled_target_rendezvous_ratio = 0.0;
    sync.address_topologies.clear();
    sync.memory_interaction_scenarios.clear();
    sync.prefer_writer_pressure = false;
    sync.hotspot_config = None;
    sync.cross_hart_non_temporal_hint_config = None;
    sync.cross_hart_instruction_fetch_config = None;
    sync.cross_hart_table_jump_config = None;
    sync.cross_hart_shadow_stack_config = None;
    sync.cross_hart_fence_config = None;
    sync.cross_hart_translation_fence_config = None;
    sync.cross_hart_active_satp_config = None;
    sync.cross_hart_zawrs_config = None;
    sync.cross_hart_cmo_config = None;
    sync.cross_hart_vector_memory_config = None;
    sync.cross_hart_stack_frame_config = None;
    sync.cross_hart_lr_sc_scenarios.clear();
    sync.cross_hart_lr_sc_pair_count = 0;
    sync.lr_sc_reservation_set_strategy = None;
    sync.lr_sc_progress_contract = None;
}

#[derive(Debug, Clone)]
struct RequiredFragmentInstructionTarget {
    extension: String,
    mnemonic: String,
    focus: RequiredFragmentTargetFocus,
}

#[derive(Debug, Clone)]
enum RequiredFragmentTargetFocus {
    Alu(String),
    Amo(String),
    Memory(String),
    FloatingPoint(String),
    Vector(String),
    Branch(String),
    Scenario(riscv_instruction::fragments::FragmentScenario),
}

/// Resolve caller-required targets against the final request-derived scene
/// domain. Merely having an opcode in a wider ISA catalogue does not make it
/// available to a strict multi-hart slot.
fn resolve_required_fragment_targets(
    config: &TestCaseConfig,
    extensions: &IsaExtensions,
    request: &riscv_instruction::fragments::FragmentProgramRequest,
) -> Result<Vec<RequiredFragmentInstructionTarget>, GenerationError> {
    if config.required_instruction_targets.is_empty() {
        return Ok(Vec::new());
    }
    if request.randomization == riscv_instruction::fragments::FragmentRandomization::Off
        || request.body_length_range.max == 0
    {
        return Err(GenerationError::ComparisonOracleUnsupported {
            details: "required multi-hart opcode targets need a positive randomized fragment slot; enable fragment_randomization and a nonzero BODY budget".into(),
        });
    }

    // Reuse the ordinary generator's extension parser and explicit-support
    // checks. Zero instruction counts still leave explicitly enabled
    // extensions available for a caller's exact target.
    let validation = match (config.isa_base, extensions) {
        (ISABase::Rv32, IsaExtensions::Rv32(enabled)) => {
            let counts: HashMap<riscv_instruction::RV32Extensions, usize> = HashMap::new();
            ordered_generation_plan_with_required_instructions(
                config.isa_base,
                &counts,
                enabled,
                &config.extension_counts,
                &config.required_instruction_targets,
            )
            .map(|_| ())
        }
        (ISABase::Rv64, IsaExtensions::Rv64(enabled)) => {
            let counts: HashMap<riscv_instruction::RV64Extensions, usize> = HashMap::new();
            ordered_generation_plan_with_required_instructions(
                config.isa_base,
                &counts,
                enabled,
                &config.extension_counts,
                &config.required_instruction_targets,
            )
            .map(|_| ())
        }
        _ => Err(GenerationError::ComparisonOracleUnsupported {
            details: "required multi-hart instruction targets use an ISA extension set whose XLEN differs from the configured testcase".into(),
        }),
    };
    validation?;

    let mut resolved = Vec::new();
    for (extension, mnemonics) in &config.required_instruction_targets {
        for mnemonic in mnemonics {
            let normalized = mnemonic.trim().to_ascii_lowercase();
            let isa_base = match config.isa_base {
                ISABase::Rv32 => riscv_instruction::march_util::InstructionBase::RV32,
                ISABase::Rv64 => riscv_instruction::march_util::InstructionBase::RV64,
            };
            let Some(metadata) = lookup_instruction_metadata(&normalized) else {
                return Err(unsupported_fragment_target(
                    config.isa_base,
                    extension,
                    mnemonic,
                    "the requested name is not a concrete instruction in the embedded ISA catalog"
                        .into(),
                ));
            };
            let primary_extension = metadata.primary_extension_for(isa_base);
            if !primary_extension.eq_ignore_ascii_case(extension) {
                return Err(GenerationError::ComparisonOracleUnsupported {
                    details: format!(
                        "required multi-hart target `{mnemonic}` is owned by `{primary_extension}` for {:?}, not by configured extension `{extension}`",
                        config.isa_base
                    ),
                });
            }
            let focus = if request
                .alu_ops
                .iter()
                .any(|candidate| candidate.eq_ignore_ascii_case(&normalized))
                && riscv_instruction::fragments::FragmentScenario::B0.is_available(request)
            {
                RequiredFragmentTargetFocus::Alu(normalized.clone())
            } else if request
                .supported_amo_opcodes()
                .iter()
                .any(|candidate| candidate.eq_ignore_ascii_case(&normalized))
                && riscv_instruction::fragments::FragmentScenario::B1.is_available(request)
            {
                RequiredFragmentTargetFocus::Amo(normalized.clone())
            } else if request
                .supported_scalar_memory_opcodes()
                .iter()
                .any(|candidate| candidate.eq_ignore_ascii_case(&normalized))
                && riscv_instruction::fragments::FragmentScenario::B1.is_available(request)
            {
                RequiredFragmentTargetFocus::Memory(normalized.clone())
            } else if request
                .supported_fp_opcodes()
                .iter()
                .any(|candidate| candidate.eq_ignore_ascii_case(&normalized))
                && riscv_instruction::fragments::FragmentScenario::S21.is_available(request)
            {
                RequiredFragmentTargetFocus::FloatingPoint(normalized.clone())
            } else if request
                .supported_vector_opcodes()
                .iter()
                .any(|candidate| candidate.eq_ignore_ascii_case(&normalized))
                && riscv_instruction::fragments::FragmentScenario::S22.is_available(request)
            {
                RequiredFragmentTargetFocus::Vector(normalized.clone())
            } else if request
                .supported_conditional_branch_opcodes()
                .iter()
                .any(|candidate| candidate.eq_ignore_ascii_case(&normalized))
                && riscv_instruction::fragments::selectable_variants_for_request(request)
                    .iter()
                    .any(|(kind, shape)| {
                        *kind == riscv_instruction_types::FragmentKind::Reg
                            && matches!(shape.name, "dependent-branch" | "forward-diamond")
                    })
            {
                RequiredFragmentTargetFocus::Branch(normalized.clone())
            } else if matches!(normalized.as_str(), "lr.w" | "sc.w")
                && request.supports_instruction(&normalized)
                && riscv_instruction::fragments::FragmentScenario::S15.is_available(request)
            {
                RequiredFragmentTargetFocus::Scenario(
                    riscv_instruction::fragments::FragmentScenario::S15,
                )
            } else if matches!(normalized.as_str(), "amocas.w" | "amocas.d")
                && request.supports_instruction(&normalized)
                && riscv_instruction::fragments::FragmentScenario::S16.is_available(request)
            {
                let required_width = if normalized == "amocas.w" { 4u8 } else { 8u8 };
                if request.capabilities.cas_width_bytes != required_width {
                    return Err(unsupported_fragment_target(
                        config.isa_base,
                        extension,
                        mnemonic,
                        format!(
                            "the available guaranteed-CAS scene has width {} bytes, while this target requires {required_width}",
                            request.capabilities.cas_width_bytes
                        ),
                    ));
                }
                RequiredFragmentTargetFocus::Scenario(
                    riscv_instruction::fragments::FragmentScenario::S16,
                )
            } else {
                return Err(unsupported_fragment_target(
                    config.isa_base,
                    extension,
                    mnemonic,
            "no currently admitted paired-fragment scene has an exact target slot for this mnemonic (including closed conditional-branch sites)".into(),
                ));
            };

            resolved.push(RequiredFragmentInstructionTarget {
                extension: extension.clone(),
                mnemonic: normalized,
                focus,
            });
        }
    }
    Ok(resolved)
}

fn unsupported_fragment_target(
    isa_base: ISABase,
    extension: &str,
    instruction: &str,
    reason: String,
) -> GenerationError {
    GenerationError::ComparisonOracleUnsupported {
        details: format!(
            "required multi-hart target `{instruction}` from `{extension}` is unsupported for {isa_base:?}: {reason}; current exact target slots are request-admitted GPR ALU, scalar load/store, ordinary AMO, FP/vector arithmetic, LR/SC retry, and guaranteed-success CAS scenes"
        ),
    }
}

fn apply_required_fragment_target_focus(
    request: &mut riscv_instruction::fragments::FragmentProgramRequest,
    target: &RequiredFragmentInstructionTarget,
) {
    request.focus_variant = None;
    request.focus_alu_opcode = None;
    request.focus_amo_opcode = None;
    request.focus_memory_opcode = None;
    request.focus_fp_opcode = None;
    request.focus_vector_opcode = None;
    request.focus_branch_opcode = None;
    request.focus_dataflow_relation = None;
    let scenario = match &target.focus {
        RequiredFragmentTargetFocus::Alu(mnemonic) => {
            request.focus_alu_opcode = Some(mnemonic.clone());
            riscv_instruction::fragments::FragmentScenario::B0
        }
        RequiredFragmentTargetFocus::Amo(mnemonic) => {
            request.focus_amo_opcode = Some(mnemonic.clone());
            riscv_instruction::fragments::FragmentScenario::B1
        }
        RequiredFragmentTargetFocus::Memory(mnemonic) => {
            request.focus_memory_opcode = Some(mnemonic.clone());
            riscv_instruction::fragments::FragmentScenario::B1
        }
        RequiredFragmentTargetFocus::FloatingPoint(mnemonic) => {
            request.focus_fp_opcode = Some(mnemonic.clone());
            riscv_instruction::fragments::FragmentScenario::S21
        }
        RequiredFragmentTargetFocus::Vector(mnemonic) => {
            request.focus_vector_opcode = Some(mnemonic.clone());
            riscv_instruction::fragments::FragmentScenario::S22
        }
        RequiredFragmentTargetFocus::Branch(mnemonic) => {
            request.focus_branch_opcode = Some(mnemonic.clone());
            let domain = riscv_instruction::fragments::selectable_variants_for_request(request);
            let (kind, shape) = domain
                .iter()
                .copied()
                .find(|(kind, shape)| {
                    *kind == riscv_instruction_types::FragmentKind::Reg
                        && shape.name == "dependent-branch"
                })
                .or_else(|| {
                    domain.iter().copied().find(|(kind, shape)| {
                        *kind == riscv_instruction_types::FragmentKind::Reg
                            && shape.name == "forward-diamond"
                    })
                })
                .expect("required branch targets were resolved against a branch scene");
            request.focus_variant = Some(format!("{}::{}", kind.as_str(), shape.name));
            return;
        }
        RequiredFragmentTargetFocus::Scenario(scenario) => *scenario,
    };
    let (kind, variant) = scenario.shape();
    request.focus_variant = Some(format!("{}::{variant}", kind.as_str()));
}

fn fragment_program_instruction_counts(
    program: &riscv_instruction::fragments::ComposedFragmentProgram,
    isa_base: ISABase,
) -> BTreeMap<(u32, String, String), usize> {
    let catalog_isa = match isa_base {
        ISABase::Rv32 => riscv_instruction::march_util::InstructionBase::RV32,
        ISABase::Rv64 => riscv_instruction::march_util::InstructionBase::RV64,
    };
    let mut counts = BTreeMap::<(u32, String, String), usize>::new();
    for (hart_id, hart) in program.harts.iter().enumerate() {
        for instruction in hart
            .pre_instructions
            .iter()
            .chain(std::iter::once(&hart.instruction))
            .chain(hart.post_instructions.iter())
        {
            let Some(mnemonic) = instruction
                .to_string()
                .split_whitespace()
                .next()
                .map(str::to_ascii_lowercase)
            else {
                continue;
            };
            let Some(metadata) = lookup_instruction_metadata(&mnemonic) else {
                // Pseudos and non-catalog directives cannot satisfy an exact
                // architectural instruction target.
                continue;
            };
            let extension = metadata
                .primary_extension_for(catalog_isa)
                .to_ascii_uppercase();
            *counts
                .entry((hart_id as u32, extension, mnemonic))
                .or_default() += 1;
        }
    }
    counts
}

/// The fragment request schema carries one exact opcode focus. Rotate that
/// focus across the mandatory set and accept only a candidate whose emitted
/// typed stream contains every requested target. A missing target never
/// degrades to best-effort random coverage.
fn generate_fragment_program_with_required_targets(
    request: &riscv_instruction::fragments::FragmentProgramRequest,
    targets: &[RequiredFragmentInstructionTarget],
) -> Result<riscv_instruction::fragments::ComposedFragmentProgram, GenerationError> {
    if targets.is_empty() {
        return Err(GenerationError::RandomSequence {
            source: riscv_instruction_types::RandomGenerationError::new(
                "required multi-hart instruction targets",
                "mandatory target construction requires at least one exact target",
            ),
        });
    }
    let legacy_attempt_limit = if targets.len() <= 1 {
        1
    } else {
        targets.len().saturating_mul(8).clamp(8, 64)
    };
    let max_attempts = request
        .required_target_candidate_attempt_limit
        .map(|limit| limit as usize)
        .unwrap_or(legacy_attempt_limit);
    let max_no_progress_attempts = request
        .required_target_no_progress_limit
        .map(|limit| limit as usize)
        .unwrap_or(max_attempts)
        .min(max_attempts);
    // Validation at request construction enforces these limits. Keep this
    // boundary fail-closed too because this helper is also used by internal
    // callers that may hold hand-built requests.
    if max_attempts == 0 || max_no_progress_attempts == 0 || max_attempts > 64 {
        return Err(GenerationError::RandomSequence {
            source: riscv_instruction_types::RandomGenerationError::new(
                "required multi-hart instruction targets",
                "candidate-attempt and no-progress limits must be within 1..=64",
            ),
        });
    }
    let isa_base = match request.xlen {
        XLen::X32 => ISABase::Rv32,
        XLen::X64 => ISABase::Rv64,
    };
    let mut required_counts = BTreeMap::<(u32, String, String), usize>::new();
    for hart_id in 0..request.hart_count {
        for target in targets {
            *required_counts
                .entry((
                    hart_id,
                    target.extension.to_ascii_uppercase(),
                    target.mnemonic.to_ascii_lowercase(),
                ))
                .or_default() += 1;
        }
    }
    let mut last_generation_error = None;
    let mut last_missing = Vec::new();
    let mut best_covered_required_targets = BTreeSet::new();
    let mut consecutive_no_progress = 0usize;
    for attempt in 0..max_attempts {
        let target = &targets[attempt % targets.len()];
        let mut focused = request.clone();
        apply_required_fragment_target_focus(&mut focused, target);
        focused.seed = request
            .seed
            .wrapping_add((attempt as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let program = match riscv_instruction::fragments::generate_fragment_program(&focused) {
            Ok(program) => program,
            Err(error) => {
                last_generation_error = Some(error.to_string());
                consecutive_no_progress = consecutive_no_progress.saturating_add(1);
                if consecutive_no_progress >= max_no_progress_attempts {
                    break;
                }
                continue;
            }
        };
        let emitted = fragment_program_instruction_counts(&program, isa_base);
        let mut covered_required_targets = BTreeSet::new();
        for ((hart_id, extension, mnemonic), required) in &required_counts {
            if emitted
                .get(&(*hart_id, extension.clone(), mnemonic.clone()))
                .copied()
                .unwrap_or_default()
                >= *required
            {
                covered_required_targets.insert((
                    *hart_id,
                    extension.clone(),
                    mnemonic.clone(),
                ));
            }
        }
        last_missing = required_counts
            .iter()
            .filter_map(|((hart_id, extension, mnemonic), required)| {
                let actual = emitted
                    .get(&(*hart_id, extension.clone(), mnemonic.clone()))
                    .copied()
                    .unwrap_or_default();
                (actual < *required).then(|| {
                    format!(
                        "hart{hart_id}:{extension}::{mnemonic} (required {required}, emitted {actual})"
                    )
                })
            })
            .collect();
        let made_progress = covered_required_targets
            .iter()
            .any(|identity| best_covered_required_targets.insert(identity.clone()));
        if made_progress {
            consecutive_no_progress = 0;
        } else {
            consecutive_no_progress = consecutive_no_progress.saturating_add(1);
        }
        if last_missing.is_empty() {
            // An exact GPR target is useful interaction coverage only when
            // its emitted value enters a later, non-x0 architectural result.
            // Retiring the requested mnemonic by itself is not a producer →
            // target → consumer chain.
            let target_xlen = request.xlen;
            let explicitly_focused_alu = focused.focus_alu_opcode.as_deref();
            let missing_value_flow = targets.iter().find_map(|target| {
                let RequiredFragmentTargetFocus::Alu(mnemonic) = &target.focus else {
                    return None;
                };
                if explicitly_focused_alu
                    .is_none_or(|focused| !focused.eq_ignore_ascii_case(mnemonic))
                {
                    return None;
                }
                (!focused_alu_target_has_value_flow(&program, mnemonic, target_xlen)).then(|| {
                    format!(
                        "{}::{} has no confirmed focused GPR value flow",
                        target.extension, mnemonic
                    )
                })
            });
            if let Some(missing) = missing_value_flow {
                last_missing = vec![missing];
                if made_progress {
                    consecutive_no_progress = 1;
                }
                if consecutive_no_progress >= max_no_progress_attempts {
                    break;
                }
                continue;
            }
            return Ok(program);
        }
        if consecutive_no_progress >= max_no_progress_attempts {
            break;
        }
    }

    let detail = if last_missing.is_empty() {
        format!(
            "no required-target candidate was constructed within {max_attempts} attempts (no-progress limit {max_no_progress_attempts}); last generator error: {}",
            last_generation_error
                .as_deref()
                .unwrap_or("no candidate was generated")
        )
    } else {
        format!(
            "no generated candidate contained the complete requested set within {max_attempts} focused attempts (no-progress limit {max_no_progress_attempts}; this does not prove the set is unsupported or cannot fit); missing: {}{}",
            last_missing.join(", "),
            last_generation_error
                .as_deref()
                .map(|error| format!("; last generator error: {error}"))
                .unwrap_or_default()
        )
    };
    Err(GenerationError::RandomSequence {
        source: riscv_instruction_types::RandomGenerationError::new(
            "required multi-hart instruction targets",
            detail,
        ),
    })
}

fn relation_site_has_role(roles: &str, expected: &str) -> bool {
    roles.split('+').any(|role| role == expected)
}

/// Decode the final fragment source manifest in the exact ordinal space used
/// by Scene IR and the runtime manifest. Coverage annotations alone are not a
/// value-flow proof: they establish that two source sites were linked, while
/// the decoded operands below establish that the earlier site's value is
/// actually read by the later instruction and was not overwritten first.
fn decode_fragment_traceable_streams(
    fragment: &riscv_instruction_types::FragmentInstanceRecord,
    request: &riscv_instruction::fragments::FragmentProgramRequest,
) -> Option<Vec<Vec<RiscvInstruction>>> {
    let decode_context = match request.xlen {
        XLen::X32 => IsaDecodeContext::RV32,
        XLen::X64 => IsaDecodeContext::RV64,
    };
    if fragment.instruction_manifest.len() != 2 {
        return None;
    }
    fragment
        .instruction_manifest
        .iter()
        .map(|stream| {
            stream
                .iter()
                .filter(|assembly| {
                    riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(
                        assembly,
                    )
                })
                .map(|assembly| {
                    RiscvInstruction::decode_asm_with_context(assembly, decode_context).ok()
                })
                .collect::<Option<Vec<_>>>()
        })
        .collect()
}

fn integer_registers_with_usage(
    instruction: &RiscvInstruction,
    usage: RuntimeOperandUsage,
) -> BTreeSet<u8> {
    instruction
        .register_operands()
        .into_iter()
        .filter(|operand| {
            operand.register.bank == RegisterBank::Integer
                && operand.register.physical_number != 0
                && (operand.usage == usage
                    || (usage == RuntimeOperandUsage::Source
                        && operand.usage == RuntimeOperandUsage::MemoryBase))
        })
        .map(|operand| operand.register.physical_number)
        .collect()
}

/// Return true only for a real, version-preserving GPR edge in the decoded
/// stream. The producer must write a nonzero GPR that the consumer reads, and
/// no instruction in between may replace that version.
fn decoded_gpr_value_edge(
    stream: &[RiscvInstruction],
    producer_ordinal: usize,
    consumer_ordinal: usize,
) -> bool {
    if producer_ordinal >= consumer_ordinal || consumer_ordinal >= stream.len() {
        return false;
    }
    let written =
        integer_registers_with_usage(&stream[producer_ordinal], RuntimeOperandUsage::Destination);
    let read = integer_registers_with_usage(&stream[consumer_ordinal], RuntimeOperandUsage::Source);
    written.iter().any(|register| {
        read.contains(register)
            && stream[producer_ordinal + 1..consumer_ordinal]
                .iter()
                .all(|instruction| {
                    !integer_registers_with_usage(instruction, RuntimeOperandUsage::Destination)
                        .contains(register)
                })
    })
}

fn actual_same_hart_relation_edge(
    left_hart_id: u32,
    left_ordinal: usize,
    left_role: &str,
    right_hart_id: u32,
    right_ordinal: usize,
    right_role: &str,
    streams: &[Vec<RiscvInstruction>],
) -> Option<(u32, usize, usize)> {
    if left_hart_id != right_hart_id {
        return None;
    }
    let (producer_ordinal, producer_role, consumer_ordinal, consumer_role) =
        if left_ordinal < right_ordinal {
            (left_ordinal, left_role, right_ordinal, right_role)
        } else {
            (right_ordinal, right_role, left_ordinal, left_role)
        };
    if !relation_site_has_role(producer_role, "Producer")
        || !relation_site_has_role(consumer_role, "Consumer")
    {
        return None;
    }
    let stream = streams.get(left_hart_id as usize)?;
    decoded_gpr_value_edge(stream, producer_ordinal, consumer_ordinal).then_some((
        left_hart_id,
        producer_ordinal,
        consumer_ordinal,
    ))
}

fn decoded_waw_value_chain(
    stream: &[RiscvInstruction],
    body_start: usize,
    body_end: usize,
    actual_edges: &BTreeSet<(usize, usize)>,
) -> bool {
    let body_end = body_end.min(stream.len());
    if body_start >= body_end {
        return false;
    }
    for older in body_start..body_end {
        let older_destinations =
            integer_registers_with_usage(&stream[older], RuntimeOperandUsage::Destination);
        for younger in older + 1..body_end {
            let younger_destinations =
                integer_registers_with_usage(&stream[younger], RuntimeOperandUsage::Destination);
            let same_destinations = older_destinations
                .intersection(&younger_destinations)
                .copied()
                .collect::<BTreeSet<_>>();
            if same_destinations.is_empty() || !actual_edges.contains(&(older, younger)) {
                continue;
            }
            for consumer in younger + 1..body_end {
                if integer_registers_with_usage(&stream[consumer], RuntimeOperandUsage::Destination)
                    .is_empty()
                {
                    continue;
                }
                if actual_edges.contains(&(younger, consumer))
                    && same_destinations.iter().any(|register| {
                        integer_registers_with_usage(&stream[consumer], RuntimeOperandUsage::Source)
                            .contains(register)
                    })
                {
                    return true;
                }
                // Once the younger write is overwritten, no later consumer
                // can demonstrate use of the version selected by the WAW.
                if same_destinations.iter().any(|register| {
                    integer_registers_with_usage(
                        &stream[consumer],
                        RuntimeOperandUsage::Destination,
                    )
                    .contains(register)
                }) {
                    break;
                }
            }
        }
    }
    false
}

/// Check a request-focused GPR ALU target as a real value-flow node. A target
/// that only appears in the source manifest is not counted as a constructed
/// producer/target/consumer chain: each hart must have a concrete focused
/// site, a normal destination, and a later ordinary GPR consumer of that exact
/// destination version. Sourceful targets must also read a value established
/// by an earlier instruction in this fragment; source-free constructors such
/// as LUI are allowed as producers but still need a real consumer.
fn focused_alu_target_has_value_flow(
    program: &riscv_instruction::fragments::ComposedFragmentProgram,
    mnemonic: &str,
    xlen: XLen,
) -> bool {
    let request = match serde_json::from_str::<riscv_instruction::fragments::FragmentProgramRequest>(
        &program.record.generator_request,
    ) {
        Ok(request) => request,
        Err(_) => return false,
    };
    if request.xlen != xlen {
        return false;
    }
    // When the request pins a scene shape, the focused ALU instruction must
    // be materialized by that shape. In particular, coverage slots route
    // binary ALU targets through REG::dataflow-mesh; accepting a matching
    // opcode from a different REG fragment would certify the wrong target.
    let focused_shape = match request.focus_variant.as_deref() {
        Some(value) => {
            let Some((kind, variant)) = value.split_once("::") else {
                return false;
            };
            let Some(kind) = riscv_instruction_types::FragmentKind::ALL
                .into_iter()
                .find(|candidate| candidate.as_str() == kind)
            else {
                return false;
            };
            Some((kind, variant))
        }
        None => None,
    };
    let target_fragments = program.record.fragments.iter().filter(|fragment| {
        focused_shape
            .is_none_or(|(kind, variant)| fragment.kind == kind && fragment.variant == variant)
    });
    for fragment in target_fragments {
        let Some(streams) = decode_fragment_traceable_streams(fragment, &request) else {
            continue;
        };
        let Some(scene_json) = fragment.scene_ir_json.as_deref() else {
            continue;
        };
        let Ok(scene) = serde_json::from_str::<serde_json::Value>(scene_json) else {
            continue;
        };
        let Some(sites) = scene
            .get("dataflow_sites")
            .and_then(serde_json::Value::as_array)
        else {
            continue;
        };
        let mut fragment_harts = BTreeSet::new();
        for hart_id in 0..2u32 {
            let Some(seal) = fragment.seals.get(hart_id as usize) else {
                continue;
            };
            let Some(stream) = streams.get(hart_id as usize) else {
                continue;
            };
            let mut candidates = sites.iter().filter_map(|site| {
                let is_focused = site
                    .get("roles")
                    .and_then(serde_json::Value::as_array)
                    .is_some_and(|roles| {
                        roles
                            .iter()
                            .any(|role| role.as_str() == Some("FocusedTarget"))
                    });
                let matches_site = site.get("hart_id").and_then(serde_json::Value::as_u64)
                    == Some(u64::from(hart_id))
                    && site
                        .get("mnemonic")
                        .and_then(serde_json::Value::as_str)
                        .is_some_and(|name| name.eq_ignore_ascii_case(mnemonic));
                if !is_focused || !matches_site {
                    return None;
                }
                site.get("ordinal")
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|ordinal| usize::try_from(ordinal).ok())
            });
            let Some(target_ordinal) = candidates.next() else {
                continue;
            };
            // Multiple focused sites on one hart would make a single target
            // record ambiguous; reject rather than choosing the convenient one.
            if candidates.next().is_some()
                || target_ordinal >= stream.len()
                || target_ordinal < seal.body_start
                || target_ordinal >= seal.body_end
            {
                return false;
            }
            let target = &stream[target_ordinal];
            let target_text = target.to_string();
            let target_name = target_text.split_whitespace().next().unwrap_or_default();
            let destinations =
                integer_registers_with_usage(target, RuntimeOperandUsage::Destination);
            if !target_name.eq_ignore_ascii_case(mnemonic) || destinations.len() != 1 {
                return false;
            }
            let destination = *destinations.iter().next().expect("one destination checked");
            let sources = integer_registers_with_usage(target, RuntimeOperandUsage::Source);
            // Every non-x0 source must have a preceding architectural writer.
            // The x0-only/source-free constructor case is intentionally valid.
            if sources.iter().any(|source| {
                !stream[..target_ordinal].iter().any(|instruction| {
                    integer_registers_with_usage(instruction, RuntimeOperandUsage::Destination)
                        .contains(source)
                })
            }) {
                return false;
            }
            let mut consumed = false;
            for instruction in &stream[target_ordinal + 1..seal.body_end.min(stream.len())] {
                let reads_target =
                    integer_registers_with_usage(instruction, RuntimeOperandUsage::Source)
                        .contains(&destination);
                if reads_target
                    && (!integer_registers_with_usage(
                        instruction,
                        RuntimeOperandUsage::Destination,
                    )
                    .is_empty()
                        || !instruction.memory_operands().is_empty())
                {
                    consumed = true;
                    break;
                }
                if integer_registers_with_usage(instruction, RuntimeOperandUsage::Destination)
                    .contains(&destination)
                {
                    break;
                }
            }
            if !consumed {
                return false;
            }
            fragment_harts.insert(hart_id);
        }
        if fragment_harts.len() == 2 {
            return true;
        }
    }
    false
}

/// Confirm that the scheduler's selected target is represented by the exact
/// request and the composed fragment manifest before carrying its selection
/// evidence into the testcase.
fn verify_scheduled_fragment_target(
    program: &riscv_instruction::fragments::ComposedFragmentProgram,
    target: &riscv_instruction::fragments::FragmentCoverageTarget,
) -> Result<(), GenerationError> {
    use riscv_instruction::fragments::{
        DataflowRelationGoal, FragmentCoverageReport, FragmentCoverageScheduler,
        FragmentCoverageTarget, FragmentInstructionGenerationCatalog, InstructionRandomSlotFamily,
    };
    use riscv_instruction_types::FragmentKind;

    let reject = |details: String| GenerationError::RandomSequence {
        source: riscv_instruction_types::RandomGenerationError::new(
            "paired-fragment scheduled target validation",
            format!("{}: {details}", target.stable_id()),
        ),
    };
    if program.record.fragments.is_empty() {
        return Err(reject(
            "composed manifest contains no fragment instances".to_string(),
        ));
    }
    let request: riscv_instruction::fragments::FragmentProgramRequest =
        serde_json::from_str(&program.record.generator_request)
            .map_err(|error| reject(format!("generator request is malformed: {error}")))?;
    let requested_focus_matches = match target {
        FragmentCoverageTarget::Scenario { scenario } => {
            let (kind, variant) = scenario.shape();
            let expected_focus = format!("{}::{variant}", kind.as_str());
            request.focus_variant.as_deref() == Some(expected_focus.as_str())
        }
        FragmentCoverageTarget::ScenarioAluOpcode { scenario, mnemonic } => {
            let (kind, variant) = scenario.shape();
            let expected_focus = format!("{}::{variant}", kind.as_str());
            request.focus_variant.as_deref() == Some(expected_focus.as_str())
                && request.focus_alu_opcode.as_deref() == Some(mnemonic.as_str())
        }
        FragmentCoverageTarget::Variant { kind, variant } => {
            let expected_focus = format!("{}::{variant}", kind.as_str());
            request.focus_variant.as_deref() == Some(expected_focus.as_str())
        }
        FragmentCoverageTarget::Opcode { family, mnemonic }
        | FragmentCoverageTarget::InstructionForm {
            family, mnemonic, ..
        } => match family {
            InstructionRandomSlotFamily::IntegerAlu => {
                request.focus_alu_opcode.as_deref() == Some(mnemonic.as_str())
            }
            InstructionRandomSlotFamily::OrdinaryAmo => {
                request.focus_amo_opcode.as_deref() == Some(mnemonic.as_str())
            }
            InstructionRandomSlotFamily::ScalarMemory => {
                request.focus_memory_opcode.as_deref() == Some(mnemonic.as_str())
            }
            InstructionRandomSlotFamily::FpArithmetic => {
                request.focus_fp_opcode.as_deref() == Some(mnemonic.as_str())
            }
            InstructionRandomSlotFamily::VectorArithmetic => {
                request.focus_vector_opcode.as_deref() == Some(mnemonic.as_str())
            }
            InstructionRandomSlotFamily::ConditionalBranch => {
                request.focus_branch_opcode.as_deref() == Some(mnemonic.as_str())
            }
        },
        FragmentCoverageTarget::DataflowRelation { goal, opcode } => {
            request.focus_dataflow_relation == Some(*goal)
                && if *goal == DataflowRelationGoal::WidthStateTransition {
                    request.focus_alu_opcode.as_ref() == opcode.as_ref()
                } else {
                    opcode.is_none() || request.focus_memory_opcode.as_ref() == opcode.as_ref()
                }
        }
        FragmentCoverageTarget::PeerRoundtrip => {
            request.focus_variant.as_deref() == Some("ORDERED_SHARED::warm-handoff")
                && request.randomization == riscv_instruction::fragments::FragmentRandomization::On
                && request.body_length_range.max > 0
                && matches!(
                    riscv_instruction::fragments::FragmentCoverageScheduler::available_targets(
                        &request
                    ),
                    Ok(targets) if targets.contains(&FragmentCoverageTarget::PeerRoundtrip)
                )
        }
        FragmentCoverageTarget::B4PeerRoundtrip => {
            request.focus_variant.as_deref() == Some("ORDERED_SHARED::bidirectional-snapshot")
                && request.randomization == riscv_instruction::fragments::FragmentRandomization::On
                && request.body_length_range.max > 0
                && matches!(
                    riscv_instruction::fragments::FragmentCoverageScheduler::available_targets(
                        &request
                    ),
                    Ok(targets) if targets.contains(&FragmentCoverageTarget::B4PeerRoundtrip)
                )
        }
    };
    if !requested_focus_matches {
        return Err(reject(
            "persisted generator request does not name the selected focus".to_string(),
        ));
    }

    // A mnemonic focus can only stand in for one exact catalog form when the
    // active XLEN/extension profile has exactly one supported form with that
    // canonical mnemonic. Keep this check request-derived so a persisted
    // target cannot claim a different form than the emitter was able to bind.
    let target_form_entry = if let FragmentCoverageTarget::InstructionForm {
        mnemonic,
        catalog_form_id,
        ..
    } = target
    {
        let catalog =
            FragmentInstructionGenerationCatalog::for_request(&request).map_err(|error| {
                reject(format!("instruction catalog could not be derived: {error}"))
            })?;
        let supported_forms = catalog
            .entries
            .iter()
            .filter(|entry| {
                entry.canonical_mnemonic.eq_ignore_ascii_case(mnemonic)
                    && entry.metadata.supported_by_request
            })
            .collect::<Vec<_>>();
        let entry = catalog.entries.iter().find(|entry| {
            entry.catalog_form_id == *catalog_form_id
                && entry.canonical_mnemonic.eq_ignore_ascii_case(mnemonic)
                && entry.metadata.supported_by_request
        });
        let available = matches!(
            FragmentCoverageScheduler::available_targets(&request),
            Ok(targets) if targets.contains(target)
        );
        if supported_forms.len() != 1 || entry.is_none() || !available {
            return Err(reject(
                "catalog form is not uniquely supported and sampleable for the persisted request"
                    .to_string(),
            ));
        }
        entry.map(|entry| entry.catalog_indices.clone())
    } else {
        None
    };

    let coverage = FragmentCoverageReport::for_program(program)
        .map_err(|error| reject(format!("manifest coverage could not be derived: {error}")))?;
    let materialized = match target {
        FragmentCoverageTarget::Scenario { scenario } => {
            let (kind, variant) = scenario.shape();
            coverage.shapes.iter().any(|shape| {
                shape.scenario == Some(*scenario)
                    && shape.kind == kind
                    && shape.variant == variant
                    && shape.emitted_instances > 0
            })
        }
        FragmentCoverageTarget::ScenarioAluOpcode { scenario, mnemonic } => {
            let (kind, variant) = scenario.shape();
            // Keep the mnemonic evidence tied to an emitted instance of the
            // selected shape. A program-wide mnemonic aggregate could be
            // satisfied by an unrelated companion fragment.
            program.record.fragments.iter().any(|fragment| {
                fragment.kind == kind
                    && fragment.variant == variant
                    && fragment
                        .instruction_manifest
                        .iter()
                        .flatten()
                        .any(|assembly| {
                            riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(
                                assembly,
                            ) && assembly
                                .split_whitespace()
                                .next()
                                .is_some_and(|source_mnemonic| {
                                    source_mnemonic.eq_ignore_ascii_case(mnemonic)
                                })
                        })
            })
        }
        FragmentCoverageTarget::Variant { kind, variant } => coverage.shapes.iter().any(|shape| {
            shape.kind == *kind
                && shape.variant.as_str() == variant.as_str()
                && shape.emitted_instances > 0
        }),
        FragmentCoverageTarget::Opcode { mnemonic, .. } => {
            coverage.instructions.iter().any(|instruction| {
                instruction.mnemonic.eq_ignore_ascii_case(mnemonic)
                    && instruction.explicitly_focused_target
                    && instruction.emitted_source_count > 0
            })
        }
        FragmentCoverageTarget::InstructionForm { mnemonic, .. } => {
            let Some(catalog_indices) = target_form_entry.as_ref() else {
                return Err(reject(
                    "catalog form metadata was not retained for materialization validation"
                        .to_string(),
                ));
            };
            coverage.instructions.iter().any(|instruction| {
                instruction.mnemonic.eq_ignore_ascii_case(mnemonic)
                    && instruction
                        .catalog_index
                        .is_some_and(|index| catalog_indices.contains(&index))
                    && instruction.explicitly_focused_target
                    && instruction.emitted_source_count > 0
            })
        }
        FragmentCoverageTarget::DataflowRelation { goal, opcode } => {
            let goal_name = match goal {
                DataflowRelationGoal::Chain => "chain",
                DataflowRelationGoal::FanIn => "fan_in",
                DataflowRelationGoal::FanOut => "fan_out",
                DataflowRelationGoal::WriteAfterWrite => "write_after_write",
                DataflowRelationGoal::AddressLate => "address_late",
                DataflowRelationGoal::DataLate => "data_late",
                DataflowRelationGoal::WidthStateTransition => "width_state_transition",
            };
            let relation = &coverage.dataflow_relation_coverage;
            let goal_materialized = if matches!(
                goal,
                DataflowRelationGoal::AddressLate | DataflowRelationGoal::DataLate
            ) {
                relation.requested_memory_goal_materialized == Some(true)
                    && relation.materialized_memory_targets.iter().any(|target| {
                        target.goal == goal_name
                            && opcode.as_ref().is_none_or(|mnemonic| {
                                target.target_mnemonic.eq_ignore_ascii_case(mnemonic)
                            })
                    })
            } else if *goal == DataflowRelationGoal::WidthStateTransition {
                relation.requested_width_goal_materialized == Some(true)
                    && opcode.as_ref().is_some_and(|mnemonic| {
                        relation
                            .materialized_width_targets
                            .iter()
                            .any(|target| target.target_mnemonic.eq_ignore_ascii_case(mnemonic))
                    })
            } else {
                // Generic relation pairs are aggregated over the whole
                // program, so an edge in an unrelated fragment must not
                // satisfy a focused topology request. Resolve the required
                // shape to its emitted instance(s), then require concrete
                // Scene IR relation sites from both harts in that instance.
                let (required_kind, required_variant) = match goal {
                    DataflowRelationGoal::Chain => (FragmentKind::Reg, "register-chain"),
                    DataflowRelationGoal::FanIn | DataflowRelationGoal::FanOut => {
                        (FragmentKind::Reg, "dataflow-mesh")
                    }
                    DataflowRelationGoal::WriteAfterWrite => (FragmentKind::Reg, "waw-chain"),
                    DataflowRelationGoal::AddressLate | DataflowRelationGoal::DataLate => {
                        unreachable!("memory dataflow goals were handled above")
                    }
                    DataflowRelationGoal::WidthStateTransition => {
                        (FragmentKind::Reg, "register-chain")
                    }
                };
                let target_instances = program
                    .record
                    .fragments
                    .iter()
                    .filter(|fragment| {
                        fragment.kind == required_kind && fragment.variant == required_variant
                    })
                    .map(|fragment| fragment.instance_id)
                    .collect::<BTreeSet<_>>();
                // Reconstruct source streams from the persisted final source
                // manifest, then intersect Scene IR edges with decoded GPR
                // operands. A related-site annotation or role count by itself
                // must never certify an actual dependency.
                let decoded_by_instance = program
                    .record
                    .fragments
                    .iter()
                    .filter(|fragment| target_instances.contains(&fragment.instance_id))
                    .filter_map(|fragment| {
                        decode_fragment_traceable_streams(fragment, &request)
                            .map(|streams| (fragment.instance_id, streams))
                    })
                    .collect::<BTreeMap<_, _>>();
                let mut actual_edges = BTreeMap::<(u64, u32), BTreeSet<(usize, usize)>>::new();
                for site in relation.materialized_relation_sites.iter().filter(|site| {
                    target_instances.contains(&site.instance_id)
                        && site.kind == required_kind
                        && site.variant == required_variant
                        && site.left_hart_id == site.right_hart_id
                }) {
                    let Some(streams) = decoded_by_instance.get(&site.instance_id) else {
                        continue;
                    };
                    if let Some((hart_id, producer, consumer)) = actual_same_hart_relation_edge(
                        site.left_hart_id,
                        site.left_ordinal,
                        &site.left_role,
                        site.right_hart_id,
                        site.right_ordinal,
                        &site.right_role,
                        streams,
                    ) {
                        actual_edges
                            .entry((site.instance_id, hart_id))
                            .or_default()
                            .insert((producer, consumer));
                    }
                }
                if matches!(
                    goal,
                    DataflowRelationGoal::FanIn | DataflowRelationGoal::FanOut
                ) {
                    // A generic related-site edge proves only that some
                    // dependency exists. FanIn and FanOut need degree on one
                    // concrete node, independently on each hart, within the
                    // same target instance. Relation endpoints are
                    // canonicalized by ordinal; the earlier annotated
                    // Producer and later annotated Consumer identify the
                    // direction of this straight-line GPR dependency.
                    let mut producers_by_target =
                        BTreeMap::<(u64, u32, usize), BTreeSet<usize>>::new();
                    let mut consumers_by_producer =
                        BTreeMap::<(u64, u32, usize), BTreeSet<usize>>::new();
                    for ((instance_id, hart_id), edges) in &actual_edges {
                        for (producer_ordinal, consumer_ordinal) in edges {
                            producers_by_target
                                .entry((*instance_id, *hart_id, *consumer_ordinal))
                                .or_default()
                                .insert(*producer_ordinal);
                            consumers_by_producer
                                .entry((*instance_id, *hart_id, *producer_ordinal))
                                .or_default()
                                .insert(*consumer_ordinal);
                        }
                    }
                    target_instances.iter().any(|instance_id| {
                        [0, 1].into_iter().all(|hart_id| match goal {
                            DataflowRelationGoal::FanIn => producers_by_target.iter().any(
                                |((instance, hart, _), producers)| {
                                    instance == instance_id
                                        && *hart == hart_id
                                        && producers.len() >= 2
                                },
                            ),
                            DataflowRelationGoal::FanOut => consumers_by_producer.iter().any(
                                |((instance, hart, _), consumers)| {
                                    instance == instance_id
                                        && *hart == hart_id
                                        && consumers.len() >= 2
                                },
                            ),
                            _ => unreachable!("only fan-in/out goals use topology validation"),
                        })
                    })
                } else {
                    match goal {
                        DataflowRelationGoal::Chain => target_instances.iter().any(|instance_id| {
                            [0, 1].into_iter().all(|hart_id| {
                                actual_edges
                                    .get(&(*instance_id, hart_id))
                                    .is_some_and(|edges| !edges.is_empty())
                            })
                        }),
                        DataflowRelationGoal::WriteAfterWrite => {
                            program.record.fragments.iter().any(|fragment| {
                                if !target_instances.contains(&fragment.instance_id) {
                                    return false;
                                }
                                let Some(streams) = decoded_by_instance.get(&fragment.instance_id)
                                else {
                                    return false;
                                };
                                [0, 1].into_iter().all(|hart_id| {
                                    let Some(stream) = streams.get(hart_id as usize) else {
                                        return false;
                                    };
                                    let Some(seal) = fragment.seals.get(hart_id as usize) else {
                                        return false;
                                    };
                                    let edges = actual_edges
                                        .get(&(fragment.instance_id, hart_id))
                                        .cloned()
                                        .unwrap_or_default();
                                    decoded_waw_value_chain(
                                        stream,
                                        seal.body_start,
                                        seal.body_end,
                                        &edges,
                                    )
                                })
                            })
                        }
                        _ => false,
                    }
                }
            };
            relation.requested_dataflow_goal.as_deref() == Some(goal_name) && goal_materialized
        }
        FragmentCoverageTarget::PeerRoundtrip => {
            let relation_sites = &coverage
                .dataflow_relation_coverage
                .materialized_relation_sites;
            let request_payload_load = relation_sites.iter().find_map(|site| {
                if site.kind != FragmentKind::OrderedShared
                    || site.variant != "warm-handoff"
                    || !site_cross_hart_stage_edge(
                        site.left_hart_id,
                        site.left_stage_id.as_deref(),
                        &site.left_role,
                        site.right_hart_id,
                        site.right_stage_id.as_deref(),
                        &site.right_role,
                        (0, "request-publish"),
                        (1, "request-acquire"),
                    )
                {
                    return None;
                }
                Some((site.instance_id, site.right_ordinal))
            });
            let response_payload_load = relation_sites.iter().find_map(|site| {
                if site.kind != FragmentKind::OrderedShared
                    || site.variant != "warm-handoff"
                    || !site_cross_hart_stage_edge(
                        site.left_hart_id,
                        site.left_stage_id.as_deref(),
                        &site.left_role,
                        site.right_hart_id,
                        site.right_stage_id.as_deref(),
                        &site.right_role,
                        (1, "response-publish"),
                        (0, "response-acquire"),
                    )
                {
                    return None;
                }
                Some((site.instance_id, site.left_ordinal))
            });
            match (request_payload_load, response_payload_load) {
                (
                    Some((request_id, request_load_ordinal)),
                    Some((response_id, response_load_ordinal)),
                ) if request_id == response_id => program.record.fragments.iter().any(|fragment| {
                    fragment.instance_id == request_id
                        && fragment.kind == FragmentKind::OrderedShared
                        && fragment.variant == "warm-handoff"
                        && fragment.scene_ir_json.as_deref().is_some_and(|scene_json| {
                            serde_json::from_str::<serde_json::Value>(scene_json)
                                .ok()
                                .is_some_and(|scene| {
                                    peer_roundtrip_consumer_materialized(
                                        &scene,
                                        fragment,
                                        &request,
                                        "request-consumer",
                                        1,
                                        request_load_ordinal,
                                    ) && peer_roundtrip_consumer_materialized(
                                        &scene,
                                        fragment,
                                        &request,
                                        "response-consumer",
                                        0,
                                        response_load_ordinal,
                                    )
                                })
                        })
                }),
                _ => false,
            }
        }
        FragmentCoverageTarget::B4PeerRoundtrip => {
            let relation_sites = &coverage
                .dataflow_relation_coverage
                .materialized_relation_sites;
            let handoffs = [
                ("payload-producer", 0, "acquire", 1, "consumer"),
                ("payload-producer", 1, "acquire", 0, "consumer"),
                (
                    "response-publish",
                    0,
                    "response-acquire",
                    1,
                    "response-consumer",
                ),
                (
                    "response-publish",
                    1,
                    "response-acquire",
                    0,
                    "response-consumer",
                ),
            ];
            let matches = handoffs
                .iter()
                .map(
                    |(producer_stage, producer_hart, acquire_stage, consumer_hart, _)| {
                        let edges = relation_sites
                            .iter()
                            .filter(|site| {
                                site.kind == FragmentKind::OrderedShared
                                    && site.variant == "bidirectional-snapshot"
                                    && site_cross_hart_stage_edge(
                                        site.left_hart_id,
                                        site.left_stage_id.as_deref(),
                                        &site.left_role,
                                        site.right_hart_id,
                                        site.right_stage_id.as_deref(),
                                        &site.right_role,
                                        (*producer_hart, producer_stage),
                                        (*consumer_hart, acquire_stage),
                                    )
                            })
                            .collect::<Vec<_>>();
                        let [edge] = edges.as_slice() else {
                            return None;
                        };
                        let acquire_ordinal = if edge.left_hart_id == *consumer_hart
                            && edge.left_stage_id.as_deref() == Some(*acquire_stage)
                        {
                            edge.left_ordinal
                        } else if edge.right_hart_id == *consumer_hart
                            && edge.right_stage_id.as_deref() == Some(*acquire_stage)
                        {
                            edge.right_ordinal
                        } else {
                            return None;
                        };
                        Some((edge.instance_id, acquire_ordinal))
                    },
                )
                .collect::<Option<Vec<_>>>();
            matches.is_some_and(|matches| {
                let Some((instance_id, _)) = matches.first().copied() else {
                    return false;
                };
                matches.iter().all(|(id, _)| *id == instance_id)
                    && program.record.fragments.iter().any(|fragment| {
                        fragment.instance_id == instance_id
                            && fragment.kind == FragmentKind::OrderedShared
                            && fragment.variant == "bidirectional-snapshot"
                            && fragment.scene_ir_json.as_deref().is_some_and(|scene_json| {
                                serde_json::from_str::<serde_json::Value>(scene_json)
                                    .ok()
                                    .is_some_and(|scene| {
                                        handoffs.iter().zip(matches.iter()).all(
                                            |(
                                                (_, _, _, consumer_hart, consumer_stage),
                                                (_, load),
                                            )| {
                                                peer_roundtrip_consumer_materialized(
                                                    &scene,
                                                    fragment,
                                                    &request,
                                                    consumer_stage,
                                                    *consumer_hart,
                                                    *load,
                                                )
                                            },
                                        )
                                    })
                            })
                    })
            })
        }
    };
    if !materialized {
        let details = match target {
            FragmentCoverageTarget::PeerRoundtrip | FragmentCoverageTarget::B4PeerRoundtrip => {
                "constructed manifest does not contain the required peer-payload handoffs and complete binary consumer chains for the focused round trip"
                    .to_string()
            }
            _ => "constructed manifest does not contain the focused target".to_string(),
        };
        return Err(reject(details));
    }
    let focused_gpr_alu = match target {
        FragmentCoverageTarget::Opcode {
            family: InstructionRandomSlotFamily::IntegerAlu,
            mnemonic,
        }
        | FragmentCoverageTarget::InstructionForm {
            family: InstructionRandomSlotFamily::IntegerAlu,
            mnemonic,
            ..
        } => Some(mnemonic.as_str()),
        _ => None,
    };
    if focused_gpr_alu
        .is_some_and(|mnemonic| !focused_alu_target_has_value_flow(program, mnemonic, request.xlen))
    {
        return Err(reject(
            "focused GPR ALU opcode is present but its value is not consumed by a later ordinary instruction on both harts".to_string(),
        ));
    }
    Ok(())
}

fn site_cross_hart_stage_edge(
    left_hart_id: u32,
    left_stage_id: Option<&str>,
    left_role: &str,
    right_hart_id: u32,
    right_stage_id: Option<&str>,
    right_role: &str,
    producer: (u32, &str),
    consumer: (u32, &str),
) -> bool {
    left_hart_id != right_hart_id
        && ((left_hart_id == producer.0
            && left_stage_id == Some(producer.1)
            && relation_site_has_role(left_role, "Producer")
            && right_hart_id == consumer.0
            && right_stage_id == Some(consumer.1)
            && relation_site_has_role(right_role, "Consumer"))
            || (right_hart_id == producer.0
                && right_stage_id == Some(producer.1)
                && relation_site_has_role(right_role, "Producer")
                && left_hart_id == consumer.0
                && left_stage_id == Some(consumer.1)
                && relation_site_has_role(left_role, "Consumer")))
}

fn peer_roundtrip_consumer_materialized(
    scene: &serde_json::Value,
    fragment: &riscv_instruction_types::FragmentInstanceRecord,
    request: &riscv_instruction::fragments::FragmentProgramRequest,
    stage_id: &str,
    hart_id: u32,
    payload_load_ordinal: usize,
) -> bool {
    let Some(instruction_manifest) = fragment.instruction_manifest.get(hart_id as usize) else {
        return false;
    };
    // Emission ordinals count traceable instructions, while the persisted
    // textual manifest also contains labels and directives.
    let instructions = instruction_manifest
        .iter()
        .filter(|instruction| {
            riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(instruction)
        })
        .collect::<Vec<_>>();
    let Some(stages) = scene
        .get("logical_stages")
        .and_then(serde_json::Value::as_array)
    else {
        return false;
    };
    let Some(emission) = stages
        .iter()
        .find(|stage| stage.get("id").and_then(serde_json::Value::as_str) == Some(stage_id))
        .and_then(|stage| stage.get("emissions"))
        .and_then(serde_json::Value::as_array)
        .and_then(|emissions| {
            emissions.iter().find(|emission| {
                emission.get("hart_id").and_then(serde_json::Value::as_u64)
                    == Some(u64::from(hart_id))
            })
        })
    else {
        return false;
    };
    let Some(first_ordinal) = emission
        .get("first_ordinal")
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
    else {
        return false;
    };
    let Some(end_ordinal) = emission
        .get("end_ordinal")
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
    else {
        return false;
    };
    if first_ordinal >= end_ordinal || payload_load_ordinal >= instructions.len() {
        return false;
    }

    // The emitted executable-slot plan is derived from the descriptor's
    // positive-weight binary opcode domain. Requiring every consumer mnemonic
    // here mirrors the generator's `weight > 0` rule, including the default
    // weight of 1 for an opcode without an explicit descriptor entry.
    let peer_consumer_plan = scene
        .get("executable_slot_plans")
        .and_then(serde_json::Value::as_array)
        .and_then(|plans| {
            plans.iter().find(|plan| {
                plan.get("slot_kind").and_then(serde_json::Value::as_str)
                    == Some("PeerPayloadConsumer")
                    && plan
                        .get("contract")
                        .and_then(|contract| contract.get("id"))
                        .and_then(serde_json::Value::as_str)
                        == Some("scene.peer-payload.binary-consumer")
            })
        });
    let (operation_budget, peer_consumer_domain) = if let Some(plan) = peer_consumer_plan {
        let Some(contract) = plan.get("contract") else {
            return false;
        };
        let budget = contract
            .get("operation_budget")
            .and_then(serde_json::Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .unwrap_or(1);
        let Some(domain) = contract
            .get("opcode_domain")
            .and_then(serde_json::Value::as_array)
        else {
            return false;
        };
        let domain = domain
            .iter()
            .filter_map(serde_json::Value::as_str)
            .map(str::to_ascii_lowercase)
            .collect::<BTreeSet<_>>();
        (budget, domain)
    } else {
        // Fixed/off randomization retains the original single `add` consumer.
        (1, BTreeSet::new())
    };
    if operation_budget == 0 || (peer_consumer_plan.is_some() && peer_consumer_domain.is_empty()) {
        return false;
    }

    let Some(dataflow_sites) = scene
        .get("dataflow_sites")
        .and_then(serde_json::Value::as_array)
    else {
        return false;
    };
    let mut consumer_sites = dataflow_sites
        .iter()
        .filter(|site| {
            site.get("hart_id").and_then(serde_json::Value::as_u64) == Some(u64::from(hart_id))
                && site.get("stage_id").and_then(serde_json::Value::as_str) == Some(stage_id)
                && site
                    .get("roles")
                    .and_then(serde_json::Value::as_array)
                    .is_some_and(|roles| roles.iter().any(|role| role.as_str() == Some("Consumer")))
        })
        .collect::<Vec<_>>();
    consumer_sites.sort_by_key(|site| site.get("ordinal").and_then(serde_json::Value::as_u64));
    if consumer_sites.len() != operation_budget {
        return false;
    }
    let consumer_ordinals = consumer_sites
        .iter()
        .map(|site| {
            site.get("ordinal")
                .and_then(serde_json::Value::as_u64)
                .and_then(|value| usize::try_from(value).ok())
        })
        .collect::<Option<Vec<_>>>();
    let Some(consumer_ordinals) = consumer_ordinals else {
        return false;
    };
    if consumer_ordinals
        .iter()
        .any(|ordinal| !(first_ordinal..end_ordinal).contains(ordinal))
        || consumer_ordinals
            .first()
            .is_none_or(|ordinal| *ordinal <= payload_load_ordinal)
        || consumer_ordinals
            .windows(2)
            .any(|pair| pair[1] != pair[0] + 1)
    {
        return false;
    }

    let decode_context = match request.xlen {
        XLen::X32 => IsaDecodeContext::RV32,
        XLen::X64 => IsaDecodeContext::RV64,
    };
    let Some(load_instruction) = instructions.get(payload_load_ordinal).and_then(|assembly| {
        RiscvInstruction::decode_asm_with_context(assembly, decode_context).ok()
    }) else {
        return false;
    };
    let load_destinations = load_instruction
        .register_operands()
        .into_iter()
        .filter(|operand| {
            operand.register.bank == RegisterBank::Integer
                && operand.register.physical_number != 0
                && operand.usage == RuntimeOperandUsage::Destination
        })
        .map(|operand| operand.register.physical_number)
        .collect::<BTreeSet<_>>();
    if load_destinations.len() != 1 {
        return false;
    }
    let loaded_register = *load_destinations
        .iter()
        .next()
        .expect("one destination checked");
    let mut accumulator_register = None;
    for (index, (site, ordinal)) in consumer_sites.iter().zip(&consumer_ordinals).enumerate() {
        let Some(mnemonic) = site
            .get("mnemonic")
            .and_then(serde_json::Value::as_str)
            .map(str::to_ascii_lowercase)
        else {
            return false;
        };
        if !request
            .alu_ops
            .iter()
            .any(|candidate| candidate.eq_ignore_ascii_case(&mnemonic))
            || (!peer_consumer_domain.is_empty() && !peer_consumer_domain.contains(&mnemonic))
        {
            return false;
        }
        let Some(instruction) = instructions.get(*ordinal).and_then(|assembly| {
            RiscvInstruction::decode_asm_with_context(assembly, decode_context).ok()
        }) else {
            return false;
        };
        let operands = instruction.register_operands();
        let sources = operands
            .iter()
            .filter(|operand| {
                operand.register.bank == RegisterBank::Integer
                    && operand.usage == RuntimeOperandUsage::Source
            })
            .map(|operand| operand.register.physical_number)
            .collect::<Vec<_>>();
        let destinations = operands
            .iter()
            .filter(|operand| {
                operand.register.bank == RegisterBank::Integer
                    && operand.register.physical_number != 0
                    && operand.usage == RuntimeOperandUsage::Destination
            })
            .map(|operand| operand.register.physical_number)
            .collect::<BTreeSet<_>>();
        if sources.len() != 2 || destinations.len() != 1 {
            return false;
        }
        let destination = *destinations.iter().next().expect("one destination checked");
        if destination == loaded_register
            || !sources.contains(&loaded_register)
            || !sources.contains(&destination)
            || accumulator_register.is_some_and(|previous| previous != destination)
        {
            return false;
        }
        if index == 0 {
            accumulator_register = Some(destination);
            let source_registers = BTreeSet::from([loaded_register, destination]);
            if !(payload_load_ordinal + 1..*ordinal).all(|between| {
                instructions
                    .get(between)
                    .and_then(|assembly| {
                        RiscvInstruction::decode_asm_with_context(assembly, decode_context).ok()
                    })
                    .is_some_and(|instruction| {
                        !instruction.register_operands().iter().any(|operand| {
                            operand.register.bank == RegisterBank::Integer
                                && operand.usage == RuntimeOperandUsage::Destination
                                && source_registers.contains(&operand.register.physical_number)
                        })
                    })
            }) {
                return false;
            }
        } else {
            let Some(related_sites) = site
                .get("related_sites")
                .and_then(serde_json::Value::as_array)
            else {
                return false;
            };
            if !related_sites.iter().any(|related| {
                related.get("hart_id").and_then(serde_json::Value::as_u64)
                    == Some(u64::from(hart_id))
                    && related.get("ordinal").and_then(serde_json::Value::as_u64)
                        == u64::try_from(consumer_ordinals[index - 1]).ok()
            }) {
                return false;
            }
        }
    }
    true
}

/// Construct the complete multi-hart differential input from the instruction
/// crates' paired-fragment generator.
///
/// A fragment program is a joint sequence of paired fragments. Each fragment
/// supplies code for both harts and declares the byte ranges it may touch; the
/// composer shuffles whole fragments jointly, inserts a full synchronization
/// boundary only where a real cross-hart conflict requires one, and rejects
/// any program whose emitted accesses contradict its declared interleaving
/// guarantee. The compared projection is therefore the program itself: a
/// conforming CPU's per-hart ordinary register writes, memory writes and
/// comparable instruction sequence are fixed, whatever the two harts' relative
/// speed. Nothing here computes a target instruction's result.
fn build_fragment_only_multihart_testcase<R: rand::Rng>(
    rng: &mut R,
    mut testcase_config: TestCaseConfig,
    extensions: &IsaExtensions,
    mem_range: BTreeMap<String, (u64, u64)>,
    config: &RandomConfig,
    effective_mem_size: u64,
    exact_shared_coverage_slot: Option<u64>,
    atomic_pma_eligibility: &crate::atomic_pma::ExactAtomicPmaEligibility,
    fragment_coverage_snapshot: Option<&riscv_instruction::fragments::FragmentCoverageSnapshot>,
    scheduler_state: Option<&mut riscv_instruction::fragments::FragmentCoverageSchedulerState>,
) -> Result<GeneratedTestCase, GenerationError> {
    let hart_count = testcase_config.hart_count();
    let xlen = match testcase_config.isa_base {
        ISABase::Rv32 => XLen::X32,
        ISABase::Rv64 => XLen::X64,
    };
    let seed = if let Some(slot) = exact_shared_coverage_slot {
        // A coverage slot must map to a stable program: the slot already
        // selects the width/round/role cell, so re-deriving the fragment seed
        // from it keeps a retry on the same structural input.
        slot
    } else {
        rng.random::<u64>()
    };
    let mut request = crate::fragment_request::request_for_testcase(
        &testcase_config,
        xlen,
        hart_count,
        seed,
        extensions,
        atomic_pma_eligibility,
    )?;
    if request.capabilities.code_patch
        && request.randomization == riscv_instruction::fragments::FragmentRandomization::On
        && request.body_length_range.max > 0
    {
        let randomized_versions = riscv_fuzz_toolchain::assemble_randomized_fragment_code_versions(
            &request, seed, extensions,
        )
        .map_err(|error| GenerationError::RandomSequence {
            source: riscv_instruction_types::RandomGenerationError::new(
                "paired-fragment randomized S17 code versions",
                error.to_string(),
            ),
        })?;
        let Some(versions) = randomized_versions else {
            let slot_size = request
                .execution_profile
                .system
                .as_ref()
                .and_then(|system| system.code_slot.as_ref())
                .map(|slot| slot.size_bytes)
                .unwrap_or_default();
            let reason = riscv_instruction::fragments::random_code_patch_fallback_reason(
                &request, slot_size,
            )
            .unwrap_or_else(|| {
                "positive-budget random code construction returned no artifact".into()
            });
            return Err(GenerationError::RandomSequence {
                source: riscv_instruction_types::RandomGenerationError::new(
                    "paired-fragment randomized S17 code versions",
                    format!("randomized code candidate rejected: {reason}"),
                ),
            });
        };
        let Some(slot) = request
            .execution_profile
            .system
            .as_mut()
            .and_then(|system| system.code_slot.as_mut())
        else {
            return Err(GenerationError::RandomSequence {
                source: riscv_instruction_types::RandomGenerationError::new(
                    "paired-fragment randomized S17 code versions",
                    "code-patch capability has no bound code slot",
                ),
            });
        };
        slot.versions = versions.clone();
        let Some(config_slot) = testcase_config
            .fragment_execution_profile
            .system
            .as_mut()
            .and_then(|system| system.code_slot.as_mut())
        else {
            return Err(GenerationError::RandomSequence {
                source: riscv_instruction_types::RandomGenerationError::new(
                    "paired-fragment randomized S17 code versions",
                    "testcase profile has no bound code slot",
                ),
            });
        };
        config_slot.versions = versions;
        request
            .validate()
            .map_err(|details| GenerationError::RandomSequence {
                source: riscv_instruction_types::RandomGenerationError::new(
                    "paired-fragment randomized S17 request validation",
                    details,
                ),
            })?;
    }
    let required_scene_targets =
        resolve_required_fragment_targets(&testcase_config, extensions, &request)?;
    if required_scene_targets.is_empty() {
        if let Some(slot) = exact_shared_coverage_slot {
            // A coverage slot names one schedulable shape. Pin it so the case that
            // runs is the case the ledger scheduled, chosen from the shapes this
            // request can actually admit rather than from the whole domain.
            // Resolve every coordinate from the same unfocused snapshot: the
            // request's admitted opcode/shape domain can narrow after any one
            // focus field is set, which otherwise shifts later family offsets
            // and can accidentally focus two targets at a boundary slot.
            let slot_request = request.clone();
            let focus_variant =
                crate::fragment_request::focus_variant_for_slot(&slot_request, slot);
            let focus_alu_opcode =
                crate::fragment_request::focus_alu_opcode_for_slot(&slot_request, slot);
            let focus_amo_opcode =
                crate::fragment_request::focus_amo_opcode_for_slot(&slot_request, slot);
            let focus_memory_opcode =
                crate::fragment_request::focus_memory_opcode_for_slot(&slot_request, slot);
            let focus_fp_opcode =
                crate::fragment_request::focus_fp_opcode_for_slot(&slot_request, slot);
            let focus_vector_opcode =
                crate::fragment_request::focus_vector_opcode_for_slot(&slot_request, slot);
            let focus_branch_opcode =
                crate::fragment_request::focus_branch_opcode_for_slot(&slot_request, slot);
            let focus_dataflow_relation =
                crate::fragment_request::focus_dataflow_relation_for_slot(&slot_request, slot);
            request.focus_variant = focus_variant;
            request.focus_alu_opcode = focus_alu_opcode;
            request.focus_amo_opcode = focus_amo_opcode;
            request.focus_memory_opcode = focus_memory_opcode;
            request.focus_fp_opcode = focus_fp_opcode;
            request.focus_vector_opcode = focus_vector_opcode;
            request.focus_branch_opcode = focus_branch_opcode;
            request.focus_dataflow_relation = focus_dataflow_relation;

            // Exact coverage inputs already get a separate testcase for every
            // admitted scene and focused opcode/relation. Keep a small mixed
            // companion set around the pinned target instead of constructing
            // every unrelated scene for each exact target; the sweep still
            // covers every scene/opcode in its own scheduled case. The normal
            // unfocused production path retains its full candidate diversity.
            request.fragment_count =
                riscv_instruction::fragments::selectable_variants_for_request(&request)
                    .len()
                    .min(8)
                    .max(1);
            request.max_control_words = crate::fragment_request::control_capacity_for_request(
                &request,
                request.fragment_count,
            );
        }
    }

    let init_program = generate_initialization_instructions_for_harts_with_rng_and_memory_size(
        extensions,
        testcase_config.isa_base,
        testcase_config.mem_size,
        effective_mem_size,
        config,
        hart_count,
        testcase_config.multicore_sync_config(),
        rng,
        true,
    )?;

    // Reserve the largest per-hart INIT stream before composing BODY. Each
    // hart has a separate ASM region and each region must fit the configured
    // hard limit after assembler-expanded pseudos are accounted for.
    let (largest_init_hart, init_instruction_count) = init_program
        .harts
        .iter()
        .enumerate()
        .map(|(hart_id, instructions)| {
            let count = instructions
                .iter()
                .map(|instruction| {
                    riscv_instruction::fragments::machine_instruction_upper_bound(
                        std::slice::from_ref(instruction),
                        xlen,
                    )
                })
                .sum::<usize>();
            (hart_id, count)
        })
        .max_by_key(|(_, count)| *count)
        .unwrap_or((0, 0));
    // The composer counts typed input and pseudo expansions conservatively,
    // while providers may add a few executable markers inside their testcase
    // labels and assemblers can expand provider macros differently. Leave a
    // small linked-code margin; the CLI still checks each real ELF region.
    const LINKED_ASSEMBLER_HEADROOM: usize = 16;
    request.max_instruction_count = riscv_instruction::fragments::MAX_ASM_INSTRUCTIONS_PER_PROGRAM
        .saturating_sub(init_instruction_count)
        .saturating_sub(LINKED_ASSEMBLER_HEADROOM);
    if request.max_instruction_count == 0 {
        return Err(GenerationError::RandomSequence {
            source: riscv_instruction_types::RandomGenerationError::new(
                "paired-fragment ASM budget",
                format!(
                    "hart {largest_init_hart}'s INIT stream alone requires at least {init_instruction_count} machine instructions, exceeding the {}-instruction per-ASM limit",
                    riscv_instruction::fragments::MAX_ASM_INSTRUCTIONS_PER_PROGRAM
                ),
            ),
        });
    }

    let program = if required_scene_targets.is_empty() && exact_shared_coverage_slot.is_none() {
        // Use the instruction crate's architecture-derived scheduler for the
        // ordinary default path. The caller supplies only previously observed
        // feedback; selected or constructed targets are never counted here.
        // Existing required-target and exact-slot paths remain authoritative.
        let selection_seed = request.seed;
        let empty_snapshot = riscv_instruction::fragments::FragmentCoverageSnapshot::default();
        let snapshot = fragment_coverage_snapshot.unwrap_or(&empty_snapshot);
        let scheduled_report = match scheduler_state {
            Some(state) => riscv_instruction::fragments::FragmentCoverageScheduler::generate_batch_report_with_state(
                &request,
                snapshot,
                state,
                1,
                selection_seed,
            ),
            None => riscv_instruction::fragments::FragmentCoverageScheduler::generate_batch_report(
                &request,
                snapshot,
                1,
                selection_seed,
            ),
        };
        match scheduled_report {
            Ok(report) if !report.failures.is_empty() => {
                return Err(GenerationError::FragmentTargetConstructionFailures {
                    failures: report.failures,
                });
            }
            Ok(mut report) => match report.generated.pop() {
                Some(scheduled) => {
                    if scheduled.program.record.fragments.is_empty() {
                        return Err(GenerationError::RandomSequence {
                            source: riscv_instruction_types::RandomGenerationError::new(
                                "paired-fragment coverage target",
                                format!(
                                    "selected target `{}` constructed no manifest fragment",
                                    scheduled.target.stable_id()
                                ),
                            ),
                        });
                    }
                    verify_scheduled_fragment_target(&scheduled.program, &scheduled.target)?;
                    info!(
                        "Selected paired-fragment coverage target {} (previous count {}, selection seed {}, request seed {})",
                        scheduled.target.stable_id(),
                        scheduled.previous_count,
                        selection_seed,
                        scheduled.request_seed,
                    );
                    scheduled.program
                }
                None => riscv_instruction::fragments::generate_fragment_program(&request).map_err(
                    |error| GenerationError::RandomSequence {
                        source: riscv_instruction_types::RandomGenerationError::new(
                            "paired-fragment multihart generation",
                            error.to_string(),
                        ),
                    },
                )?,
            },
            Err(schedule_error) => {
                // `generate_batch_report` selected an architecture-supported target.
                // Treat that target as mandatory for this generated case so a
                // failed candidate cannot silently turn into an unrelated
                // ordinary composition with misleading coverage evidence.
                return Err(GenerationError::RandomSequence {
                    source: riscv_instruction_types::RandomGenerationError::new(
                        "paired-fragment scheduled target",
                        schedule_error.to_string(),
                    ),
                });
            }
        }
    } else if required_scene_targets.is_empty() {
        riscv_instruction::fragments::generate_fragment_program(&request).map_err(|error| {
            GenerationError::RandomSequence {
                source: riscv_instruction_types::RandomGenerationError::new(
                    "paired-fragment multihart generation",
                    error.to_string(),
                ),
            }
        })?
    } else {
        generate_fragment_program_with_required_targets(&request, &required_scene_targets)?
    };

    let mut harts = Vec::with_capacity(hart_count as usize);
    for (hart_index, streams) in init_program.harts.iter().enumerate() {
        let init = streams
            .iter()
            .cloned()
            .map(InstructionSequence::new)
            .collect::<Vec<_>>();
        let Some(stream) = program.harts.get(hart_index) else {
            return Err(GenerationError::RandomSequence {
                source: riscv_instruction_types::RandomGenerationError::new(
                    "paired-fragment multihart generation",
                    format!("generated program is missing a stream for hart {hart_index}"),
                ),
            });
        };
        harts.push(HartProgram {
            hart_id: hart_index as u32,
            init,
            test: vec![InstructionSequence {
                pre_instructions: stream.pre_instructions.clone(),
                instruction: stream.instruction.clone(),
                post_instructions: stream.post_instructions.clone(),
            }],
            shared_init_sequence_indices: BTreeSet::new(),
            shared_test_sequence_indices: BTreeSet::new(),
        });
    }

    let plan = MultihartSequencePlan {
        hart_count,
        original_slot_counts: vec![1; hart_count as usize],
        final_slot_counts: vec![1; hart_count as usize],
        // A sealed fragment polls a peer's one-shot flag until it observes the
        // publication, so the loop is bounded by the peer's progress, not by a
        // generator-inserted countdown. Reporting the bounded-loop contract
        // here would claim a proof the generator does not have.
        generator_loops_are_bounded: false,
        comparison_effects: program.comparison_effects.clone(),
        memory_objects: program.record.objects.clone(),
        fragment_plan: Some(program.record.clone()),
        ..Default::default()
    };

    let testcase = GeneratedTestCase {
        config: testcase_config,
        harts,
        mem_range,
        extensions: extensions.clone(),
        multihart_sequence_plan: Some(plan),
    };
    validate_multihart_asm_instruction_budget(&testcase)?;
    for hart in &testcase.harts {
        let sequences = hart
            .init
            .iter()
            .chain(&hart.test)
            .cloned()
            .collect::<Vec<_>>();
        crate::sequence_filter::validate_complete_instruction_extension_requirements(
            &sequences,
            &testcase.extensions,
            testcase.config.isa_base,
        )
        .map_err(|details| GenerationError::RandomSequence {
            source: riscv_instruction_types::RandomGenerationError::new(
                "paired-fragment multi-hart ISA validation",
                format!("hart {}: {details}", hart.hart_id),
            ),
        })?;
    }
    validate_fragment_multihart_testcase(&testcase, &program.record)?;
    Ok(testcase)
}

/// Revalidate the finalized fragment testcase against its persisted contract.
///
/// This runs on the materialized input, not on the request, so an engine step
/// that changed the ordering or dropped a fragment cannot keep the certificate.
fn validate_fragment_multihart_testcase(
    testcase: &GeneratedTestCase,
    record: &riscv_instruction_types::FragmentPlanRecord,
) -> Result<(), GenerationError> {
    let fail = |details: String| GenerationError::RandomSequence {
        source: riscv_instruction_types::RandomGenerationError::new(
            "paired-fragment finalized testcase",
            details,
        ),
    };
    let config = &testcase.config;
    if config.hart_count() < 2 {
        return Err(fail(
            "a fragment multi-hart input needs at least two harts".to_string(),
        ));
    }
    if testcase.harts.len() != config.hart_count() as usize {
        return Err(fail(format!(
            "testcase has {} hart streams but config declares {}",
            testcase.harts.len(),
            config.hart_count(),
        )));
    }
    if testcase.harts.iter().any(|hart| hart.test.len() != 1) {
        return Err(fail(
            "every hart must carry exactly one fragment capsule".to_string(),
        ));
    }
    riscv_instruction_types::fragments::validate_fragment_plan_record(record, config.hart_count())
        .map_err(fail)?;
    crate::fragment_manifest::validate_fragment_manifest(testcase, record).map_err(fail)?;
    let Some(plan) = testcase.multihart_sequence_plan.as_ref() else {
        return Err(fail(
            "finalized testcase has no multi-hart plan".to_string(),
        ));
    };
    if plan.comparison_effects.is_empty() {
        return Err(fail(
            "the finalized fragment plan carries no comparison effect".to_string(),
        ));
    }
    if plan.memory_objects.is_empty() {
        return Err(fail(
            "the finalized fragment plan declares no memory object".to_string(),
        ));
    }
    Ok(())
}

fn canonical_hart_programs_from_sequences(
    init_program: &StructuredTestInstructions,
    test_sequences: Vec<Vec<InstructionSequence<RiscvInstruction>>>,
    shared_slots: &[BTreeSet<usize>],
) -> Vec<HartProgram> {
    let init_sequences = init_program
        .harts
        .iter()
        .map(|hart| {
            hart.iter()
                .cloned()
                .map(InstructionSequence::new)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let hart_count = test_sequences.len().max(init_sequences.len());
    let mut harts = Vec::with_capacity(hart_count);
    for hart_id in 0..hart_count {
        let init = init_sequences
            .get(hart_id as usize)
            .cloned()
            .unwrap_or_default();
        let test = test_sequences.get(hart_id).cloned().unwrap_or_default();
        let shared_test_sequence_indices = shared_slots.get(hart_id).cloned().unwrap_or_default();
        harts.push(HartProgram {
            hart_id: hart_id as u32,
            init,
            test,
            shared_init_sequence_indices: BTreeSet::new(),
            shared_test_sequence_indices,
        });
    }
    harts
}

