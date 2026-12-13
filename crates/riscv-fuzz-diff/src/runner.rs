//! diff-analysis 的顶层收敛循环。
//! Top-level convergence loop for diff-analysis.
//!
//! 这条流水线是严格模式：
//! The pipeline is strict:
//! - 先验证初始化写入。
//!   First, verify initialization writes.
//! - 每轮先做普通 streaming diff，停在第一个异常触发或写入差异处。
//!   Each round starts with normal streaming diff and stops at the first exception-trigger
//!   or write difference.
//! - 如果第一个异常触发差异包含 `0x2` illegal instruction，只删除该目标的结构胶囊；
//!   不继续扫描已分歧执行的后续指令。
//!   An illegal-instruction trigger removes only the first target's structural capsule;
//!   later instructions from the diverged execution are not scanned.
//! - 异常原因分歧也是严格的首个分歧边界；报告后不再分析本次执行的后续写入。
//!   Cause-only exception disagreements are also strict first-divergence boundaries; once
//!   reported, no later writes from that execution are analyzed.
//! - 每个归约 pass 都使用新的 testcase 做一次独立执行，绝不是前一 pass 的续跑。
//!   Every reduction pass independently executes its newly reduced testcase; it is never a
//!   continuation of the preceding pass.
//! - 不允许弱轨迹或静默跳过；任何失败都必须向上传播为错误。
//!   The runner does not tolerate weak traces or silent skips; failures propagate as errors.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs,
    io::ErrorKind,
};

use riscv_fuzz_plugin_api::{ExecutionOutput, IsaExtensions, canonicalize_register_name};
use riscv_fuzz_plugin_manager::PluginManager;
use riscv_fuzz_testcase_engine::{
    DifferentialComparisonOracle, DifferentialGenerationPolicy, DifferentialRunMode,
    GenerationError,
    memory_observation::{
        build_execution_comparison_environment, trace_inst_id_for_effect_location,
    },
    testcase::{
        FragmentAluChainReductionMetadata, GeneratedTestCase, HartPhase, TestCaseConfig,
    },
};
use riscv_instruction_types::{FragmentRandomStreamRecord, MultihartComparisonEffect};

use super::{
    dedup::{
        ExceptionDedupKind, record_exception_difference, record_initialization_mismatch,
        record_write_difference,
    },
    detection::{ExceptionDifference, WriteDifference, detect_unique_exceptions_at_location},
    localization::record_first_exception_localization,
    normalize::{
        PhaseInstructionLocation, init_instruction_locations,
        phase_instruction_location_by_hart_local, test_instruction_locations,
    },
    pass::{
        cleanup_successful_pass_outputs, clear_partial_streaming_trace_artifacts, next_report_path,
        pass_directory, pass_summary_path, persist_pass_testcase,
        persist_unavailable_execution_trace_archive, run_pass_detailed,
    },
    reporting::{
        ExecutionSummaryInitialization, write_exception_cause_report, write_exception_report,
        write_exception_trigger_report, write_execution_state_report, write_final_summary,
        write_write_report,
    },
    types::{
        DiffAnalysisConfig, DiffAnalysisError, DiffAnalysisResult, ReplayArtifactIdentity,
        ReplayExecutionBinding,
    },
    verification::{
        InitializationMismatchData, classify_initialization_mismatch, verify_initialization,
        verify_initialization_at_location, verify_initialization_at_streaming_frontier,
    },
    view::{
        DiffExecutionView, build_diff_execution_view_with_weak_fallback_and_comparison_environment,
    },
};

use serde::Serialize;

use crate::fragment_coverage_feedback::{
    FragmentCoverageFeedbackEvent, FragmentCoverageSchedulerStateFileLock,
    fragment_coverage_state_root, load_feedback,
    load_fragment_coverage_scheduler_state as load_scheduler_state,
    lock_fragment_coverage_scheduler_state, persist_feedback_event,
    persist_fragment_coverage_scheduler_state as persist_scheduler_state,
    persist_generation_failure_event,
};

const ILLEGAL_INSTRUCTION_EXCEPTION_CODE: u64 = 2;

/// Legacy compatibility hook retained for CLI callers. Ordinary diff runs do
/// not discard generated workloads based on inferred shared-memory, schedule,
/// or result-oracle rules.
pub fn retryable_generation_rejection_reason(_error: &GenerationError) -> Option<&'static str> {
    None
}

#[derive(Serialize)]
struct GenerationContractArtifact {
    schema_version: u32,
    generation_policy: String,
    run_mode: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    comparison_oracle: Option<String>,
    hart_count: u32,
    private_memory_per_hart: bool,
    logical_memory_size_bytes: u64,
    effective_memory_size_bytes: u64,
    private_memory_stride_bytes: u64,
    shared_memory: bool,
    cross_hart_protocols: bool,
    /// The paired-fragment kinds the generated program actually contains, in
    /// final joint order, when the fragment composer produced it.
    fragment_kinds: Vec<String>,
    /// The concrete `KIND::shape` slots the generated program actually
    /// contains. A coverage ledger measures its gap against this, so a kind
    /// that is present in the domain but never materialized reads as a gap
    /// rather than as covered.
    fragment_variants: Vec<String>,
    /// The persisted fragment-plan schema the program was validated against.
    fragment_plan_schema: Option<u32>,
    lr_sc: bool,
    natural_alignment_only: bool,
    floating_nan_inputs: bool,
    valid_nan_boxing_only: bool,
    vector_agnostic_state: bool,
    csr_probe_domain: &'static str,
    schedule: &'static str,
}

#[derive(Serialize)]
struct StrictMultihartInputValidationArtifact {
    schema_version: u32,
    status: &'static str,
    provider_portability_attested: bool,
    validator: &'static str,
    testcase_fingerprint_algorithm: &'static str,
    testcase_fingerprint: String,
    provider_contract_fingerprint_algorithm: &'static str,
    provider_contract_fingerprint: String,
    providers: Vec<String>,
    isa_base: riscv_fuzz_plugin_api::ISABase,
    hart_count: u32,
    logical_memory_size_bytes: u64,
    effective_mapped_memory_size_bytes: u64,
    private_memory_stride_bytes: u64,
    required_physical_mapping_alignment_bytes: u64,
    testcase_extensions: riscv_fuzz_plugin_api::IsaExtensions,
    common_provider_extensions: riscv_fuzz_plugin_api::IsaExtensions,
    provider_isa_profiles: BTreeMap<String, riscv_fuzz_plugin_api::metadata::IsaExecutionProfile>,
    provider_strict_multihart_facts:
        BTreeMap<String, Option<riscv_fuzz_plugin_api::metadata::StrictMultihartExecutionFacts>>,
    provider_program_memory_ranges: BTreeMap<String, (u64, u64)>,
    materialized_program_memory_ranges: BTreeMap<String, (u64, u64)>,
    ordinary_ram_contract: &'static str,
    execution_environment_contract: &'static str,
    unresolved_provider_facts: Vec<String>,
    shared_main_memory_coherence_provider_facts: BTreeMap<String, Option<bool>>,
    shared_memory_objects: Vec<String>,
    comparable_register_effect_count: usize,
    record_only_register_effect_count: usize,
}

#[derive(Serialize)]
struct RecordOnlyRegisterObservation {
    hart_id: u32,
    local_instruction_index: usize,
    register: String,
    instruction: String,
    classifications: Vec<String>,
    values_by_provider: BTreeMap<String, Vec<String>>,
    provider_value_sets_differ: bool,
    provider_observation_sequences_differ: bool,
    provider_observation_counts_differ: bool,
}

#[derive(Serialize)]
struct RecordOnlyRegisterComparisonReport {
    schema_version: u32,
    comparison_role: &'static str,
    affects_diff_verdict: bool,
    providers: Vec<String>,
    observations: Vec<RecordOnlyRegisterObservation>,
}

#[derive(Serialize)]
struct ComparisonOutcomeArtifact {
    schema_version: u32,
    outcome: &'static str,
    comparison_basis: &'static str,
    providers: Vec<String>,
}

fn persist_comparison_outcome(
    run_root: &std::path::Path,
    pass_dir: &std::path::Path,
    _testcase: &GeneratedTestCase,
    impl_order: &[String],
    outputs: &HashMap<String, DiffExecutionView>,
) -> Result<(), DiffAnalysisError> {
    for impl_ref in impl_order {
        if !outputs.contains_key(impl_ref) {
            return Err(DiffAnalysisError::MissingInstructions {
                core_id: impl_ref.clone(),
            });
        }
    }

    // This compatibility sidecar describes only the completed cross-provider
    // comparison. It does not classify any output as architecturally expected,
    // legal, exact, or schedule-dependent.
    let artifact = ComparisonOutcomeArtifact {
        schema_version: 2,
        outcome: "MATCHED",
        comparison_basis: "normalized_observed_provider_outputs",
        providers: impl_order.to_vec(),
    };
    let bytes = serde_json::to_vec_pretty(&artifact)?;
    fs::write(run_root.join("comparison_outcome.json"), &bytes)?;
    fs::write(pass_dir.join("comparison_outcome.json"), bytes)?;
    Ok(())
}

/// Write a raw Record Only GPR comparison for inspection. This report is
/// deliberately advisory: failure to build or write it must not change the
/// execution result, stop reduction, or turn a clean run into a diff failure.
fn persist_record_only_register_comparison_report_advisory(
    run_root: &std::path::Path,
    pass_dir: &std::path::Path,
    testcase: &GeneratedTestCase,
    impl_order: &[String],
    raw_outputs: &HashMap<String, ExecutionOutput>,
) {
    let register_config = &testcase.config.random_config.register_operand_config;
    let mut typed_classifications = BTreeMap::<(u32, usize, String), BTreeSet<String>>::new();
    if let Some(plan) = testcase.multihart_sequence_plan.as_ref() {
        for effect in &plan.comparison_effects {
            let MultihartComparisonEffect::RecordOnlyRegister { reason } = &effect.effect else {
                continue;
            };
            let (Some(destination), Some(trace_inst_id)) = (
                effect.destination_register,
                trace_inst_id_for_effect_location(testcase, effect.location),
            ) else {
                continue;
            };
            typed_classifications
                .entry((
                    trace_inst_id.hart_id,
                    trace_inst_id.local_index,
                    format!("x{destination}"),
                ))
                .or_default()
                .insert(format!("typed:{reason:?}"));
        }
    }
    let mut grouped = BTreeMap::<
        (u32, usize, String),
        (String, BTreeSet<String>, BTreeMap<String, Vec<String>>),
    >::new();

    for impl_ref in impl_order {
        let Some(output) = raw_outputs.get(impl_ref) else {
            continue;
        };
        for hart in output.per_hart.values() {
            for instruction in &hart.instructions {
                let Some(trace_inst_id) = instruction.trace_inst_id else {
                    continue;
                };
                for write in &instruction.register_writes {
                    let Some(register) = canonicalize_register_name(&write.name) else {
                        continue;
                    };
                    let Some(number) = register
                        .strip_prefix('x')
                        .and_then(|number| number.parse::<u8>().ok())
                    else {
                        continue;
                    };
                    if !(1..=31).contains(&number) {
                        continue;
                    }

                    let key = (
                        trace_inst_id.hart_id,
                        trace_inst_id.local_index,
                        register.clone(),
                    );
                    let configured_record_only =
                        register_config.integer_register_is_record_only(number);
                    let typed_reasons = typed_classifications.get(&key);
                    if !configured_record_only && typed_reasons.is_none() {
                        continue;
                    }
                    let observation = grouped.entry(key).or_insert_with(|| {
                        (
                            instruction.instruction.to_string(),
                            BTreeSet::new(),
                            BTreeMap::new(),
                        )
                    });
                    if configured_record_only {
                        observation
                            .1
                            .insert("configured_record_only_interval".to_string());
                    }
                    if let Some(typed_reasons) = typed_reasons {
                        observation.1.extend(typed_reasons.iter().cloned());
                    }
                    observation
                        .2
                        .entry(impl_ref.clone())
                        .or_default()
                        .push(format!("0x{:x}", write.value));
                }
            }
        }
    }

    let observations = grouped
        .into_iter()
        .map(
            |(
                (hart_id, local_instruction_index, register),
                (instruction, classifications, observed),
            )| {
                let values_by_provider = impl_order
                    .iter()
                    .map(|impl_ref| {
                        (
                            impl_ref.clone(),
                            observed.get(impl_ref).cloned().unwrap_or_default(),
                        )
                    })
                    .collect::<BTreeMap<_, _>>();
                let distinct_value_sets = values_by_provider
                    .values()
                    .map(|values| values.iter().cloned().collect::<BTreeSet<_>>())
                    .collect::<BTreeSet<_>>();
                let distinct_observation_counts = values_by_provider
                    .values()
                    .map(Vec::len)
                    .collect::<BTreeSet<_>>();
                let distinct_observation_sequences = values_by_provider
                    .values()
                    .cloned()
                    .collect::<BTreeSet<_>>();

                RecordOnlyRegisterObservation {
                    hart_id,
                    local_instruction_index,
                    register,
                    instruction,
                    classifications: classifications.into_iter().collect(),
                    values_by_provider,
                    provider_value_sets_differ: distinct_value_sets.len() > 1,
                    provider_observation_sequences_differ: distinct_observation_sequences.len() > 1,
                    provider_observation_counts_differ: distinct_observation_counts.len() > 1,
                }
            },
        )
        .collect::<Vec<_>>();
    let report = RecordOnlyRegisterComparisonReport {
        schema_version: 1,
        comparison_role: "diagnostic_only",
        affects_diff_verdict: false,
        providers: impl_order.to_vec(),
        observations,
    };

    let result = (|| -> Result<(), String> {
        let json = serde_json::to_vec_pretty(&report)
            .map_err(|error| format!("serialize JSON report: {error}"))?;
        let mut markdown = String::from(
            "# Record Only GPR comparison\n\n\
This report compares raw provider observations for diagnosis only. It does not affect the diff verdict, testcase reduction, or pass/fail classification. Classifications show whether a value came from the configured Record Only interval or a typed per-output effect.\n\n\
",
        );
        markdown.push_str(&format!("- Providers: {}\n", impl_order.join(", ")));
        markdown.push_str(&format!(
            "- Observations: {}\n\n",
            report.observations.len()
        ));
        markdown.push_str(
            "| Hart | Local instruction | Register | Classification | Instruction | Provider values | Value sets differ | Sequences differ | Counts differ |\n|---:|---:|---|---|---|---|---|---|---|\n",
        );
        for observation in &report.observations {
            let provider_values = observation
                .values_by_provider
                .iter()
                .map(|(provider, values)| {
                    let values = if values.is_empty() {
                        "<not observed>".to_string()
                    } else {
                        values.join(", ")
                    };
                    format!("{provider}: {values}")
                })
                .collect::<Vec<_>>()
                .join("<br>");
            let instruction = observation
                .instruction
                .replace('|', "\\|")
                .replace('\n', " ");
            markdown.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                observation.hart_id,
                observation.local_instruction_index,
                observation.register,
                observation.classifications.join(", "),
                instruction,
                provider_values,
                observation.provider_value_sets_differ,
                observation.provider_observation_sequences_differ,
                observation.provider_observation_counts_differ,
            ));
        }

        for directory in [run_root, pass_dir] {
            fs::write(
                directory.join("record_only_register_comparison.json"),
                &json,
            )
            .map_err(|error| format!("write {}: {error}", directory.display()))?;
            fs::write(
                directory.join("record_only_register_comparison.md"),
                &markdown,
            )
            .map_err(|error| format!("write {}: {error}", directory.display()))?;
        }
        Ok(())
    })();

    if let Err(error) = result {
        eprintln!(
            "warning: advisory Record Only GPR comparison report could not be written; diff processing continues: {error}"
        );
    }
}

fn persist_generation_contract(
    run_root: &std::path::Path,
    policy: riscv_fuzz_testcase_engine::DifferentialGenerationPolicy,
    run_mode: riscv_fuzz_testcase_engine::DifferentialRunMode,
    comparison_oracle: Option<riscv_fuzz_testcase_engine::DifferentialComparisonOracle>,
    testcase: &GeneratedTestCase,
) -> Result<(), DiffAnalysisError> {
    let plan = testcase.multihart_sequence_plan.as_ref();
    let fragment_plan = plan.and_then(|plan| plan.fragment_plan.as_ref());
    // A fragment program always publishes a shared data object, and every
    // sealed instance owns a cross-hart READY/DONE rendezvous — including the
    // register and private-memory kinds, whose declared shared access is
    // `None` but whose shell still waits on a peer flag. The persisted
    // instances are therefore the authority, not the kinds alone; the retired
    // capsule counters below are only consulted for programs the fragment
    // composer did not produce.
    let fragment_shared = fragment_plan.is_some_and(|record| {
        record.objects.iter().any(|object| {
            object.ownership == riscv_instruction_types::MultihartMemoryOwnership::Shared
        })
    });
    let fragment_protocols = fragment_plan.is_some_and(|record| {
        !record.fragments.is_empty()
            || record.fragments.iter().any(|fragment| {
                !matches!(
                    fragment.shared_access,
                    riscv_instruction_types::FragmentSharedAccess::None
                )
            })
    });
    let shared_memory = fragment_shared
        || plan.is_some_and(|plan| {
            plan.target_interaction_count != 0
                || plan.realized_shared_memory_count != 0
                || plan.realized_partial_overlap_count != 0
                || plan.realized_false_sharing_count != 0
                || plan.target_hotspot_group_count != 0
                || !plan.coupled_slots.is_empty()
                || !plan.hotspot_groups.is_empty()
        });
    let cross_hart_protocols = fragment_protocols
        || plan.is_some_and(|plan| {
            !plan.cross_hart_non_temporal_hint_protocols.is_empty()
                || !plan.cross_hart_instruction_fetch_protocols.is_empty()
                || !plan.cross_hart_table_jump_protocols.is_empty()
                || !plan.cross_hart_shadow_stack_protocols.is_empty()
                || !plan.cross_hart_fence_protocols.is_empty()
                || !plan.cross_hart_translation_fence_protocols.is_empty()
                || !plan.cross_hart_active_satp_protocols.is_empty()
                || !plan.cross_hart_zawrs_protocols.is_empty()
                || !plan.cross_hart_cmo_protocols.is_empty()
                || !plan.cross_hart_vector_memory_protocols.is_empty()
                || !plan.cross_hart_stack_frame_protocols.is_empty()
                || !plan.coupled_target_rendezvous.is_empty()
                || !plan.hotspot_rendezvous.is_empty()
                || !plan.cross_hart_lr_sc_protocols.is_empty()
        });
    let lr_sc = fragment_plan.is_some_and(|record| {
        record
            .fragments
            .iter()
            .any(|fragment| !fragment.retries.is_empty())
    }) || plan.is_some_and(|plan| !plan.cross_hart_lr_sc_protocols.is_empty());
    let floating = &testcase
        .config
        .random_config
        .floating_point_execution_config;
    let floating_nan_inputs = fragment_plan.is_none()
        && floating
            .source_value_patterns
            .iter()
            .any(|pattern| pattern.is_nan());
    let valid_nan_boxing_only = fragment_plan.is_some()
        || floating.source_boxing_patterns.iter().all(|pattern| {
            matches!(
                pattern,
                riscv_instruction_types::ScalarFloatingPointBoxingPattern::Valid
            )
        });
    let vector = &testcase.config.random_config.vector_execution_config;
    let vector_agnostic_state = fragment_plan.is_none()
        && (vector.tail_agnostic_probability != 0.0
            || vector.mask_agnostic_probability != 0.0
            || vector.masked_operation_probability != 0.0);
    let csr = &testcase.config.random_config.csr_selection_config;
    let csr_enabled = csr.catalog_read_probes_enabled
        || csr.machine_csr_operands_enabled
        || csr.pmp_csr_operands_enabled
        || csr.supervisor_csr_operands_enabled
        || csr.indirect_csr_operands_enabled
        || csr.hypervisor_csr_operands_enabled
        || csr.virtual_supervisor_csr_operands_enabled
        || csr.rnmi_csr_operands_enabled
        || csr.floating_csr_operands_enabled
        || csr.vector_csr_operands_enabled
        || csr.debug_csr_operands_enabled
        || csr.table_jump_csr_operands_enabled;
    let zero_delay_schedule = plan.is_none_or(|plan| {
        plan.schedule.epoch_count == 1
            && plan
                .schedule
                .points
                .iter()
                .all(|point| point.delay_count == 0)
    });
    let artifact = GenerationContractArtifact {
        schema_version: 5,
        generation_policy: policy.to_string(),
        run_mode: run_mode.to_string(),
        comparison_oracle: comparison_oracle.map(|oracle| oracle.to_string()),
        hart_count: testcase.config.hart_count(),
        private_memory_per_hart: testcase.config.private_memory_per_hart,
        logical_memory_size_bytes: testcase.config.mem_size,
        effective_memory_size_bytes: testcase.config.effective_memory_size_bytes()?,
        private_memory_stride_bytes: testcase.config.private_memory_stride_bytes(),
        shared_memory,
        cross_hart_protocols,
        fragment_kinds: fragment_plan
            .map(|record| {
                record
                    .fragments
                    .iter()
                    .map(|fragment| fragment.kind.as_str().to_string())
                    .collect()
            })
            .unwrap_or_default(),
        fragment_variants: fragment_plan
            .map(|record| {
                record
                    .fragments
                    .iter()
                    .map(|fragment| format!("{}::{}", fragment.kind.as_str(), fragment.variant))
                    .collect()
            })
            .unwrap_or_default(),
        fragment_plan_schema: fragment_plan.map(|record| record.schema_version),
        lr_sc,
        natural_alignment_only: fragment_plan.map_or(
            testcase.config.unaligned_access_required == Some(false),
            |record| {
                record
                    .fragments
                    .iter()
                    .flat_map(|fragment| &fragment.accesses)
                    .all(|access| {
                        access.width_bytes != 0
                            && u64::from(access.byte_offset) % u64::from(access.width_bytes) == 0
                    })
            },
        ),
        floating_nan_inputs,
        valid_nan_boxing_only,
        vector_agnostic_state,
        csr_probe_domain: if let Some(record) = fragment_plan {
            if record.fragments.iter().any(|fragment| {
                matches!(fragment.variant.as_str(), "fp-rounding" | "vector-frozen")
            }) {
                "fixed_fragment_state"
            } else {
                "disabled"
            }
        } else if csr_enabled {
            "enabled"
        } else {
            "disabled"
        },
        schedule: if zero_delay_schedule {
            "zero_delay_single_epoch"
        } else {
            "finite_perturbed"
        },
    };
    fs::write(
        run_root.join("generation_contract.json"),
        serde_json::to_vec_pretty(&artifact)?,
    )?;
    Ok(())
}

/// Persist the strict input certificate after recomputing it from the exact
/// testcase that is about to execute. The certificate is diagnostic metadata;
/// every pass re-runs validation and never trusts this file as authority.
fn persist_strict_multihart_input_validation(
    run_root: &std::path::Path,
    pass_dir: &std::path::Path,
    testcase: &GeneratedTestCase,
    providers: &[String],
) -> Result<(), DiffAnalysisError> {
    let plugin_manager = PluginManager::global();
    let mut provider_isa_profiles = BTreeMap::new();
    let mut provider_strict_multihart_facts = BTreeMap::new();
    let mut provider_program_memory_ranges = BTreeMap::new();
    for provider in providers {
        provider_isa_profiles.insert(
            provider.clone(),
            plugin_manager.isa_profile(provider, testcase.config.isa_base),
        );
        provider_program_memory_ranges
            .insert(provider.clone(), plugin_manager.program_mem_range(provider));
        provider_strict_multihart_facts.insert(
            provider.clone(),
            plugin_manager
                .try_plugin(provider)
                .and_then(|plugin| plugin.metadata().strict_multihart_facts.clone()),
        );
    }
    let mut common_provider_extensions =
        plugin_manager.extensions_for_impls(providers, testcase.config.isa_base);
    common_provider_extensions = riscv_fuzz_toolchain::march::filter_extensions_for_gnu_assembler(
        common_provider_extensions,
    );

    let testcase_fingerprint = stable_serde_fingerprint(testcase)?;
    let provider_contract_fingerprint = stable_serde_fingerprint(&(
        &provider_isa_profiles,
        &provider_strict_multihart_facts,
        &provider_program_memory_ranges,
        &common_provider_extensions,
    ))?;
    let shared_main_memory_coherence_provider_facts = provider_strict_multihart_facts
        .iter()
        .map(|(provider, facts)| {
            (
                provider.clone(),
                facts
                    .as_ref()
                    .and_then(|facts| facts.shared_main_memory_coherent),
            )
        })
        .collect();
    let plan = testcase.multihart_sequence_plan.as_ref();
    let comparable_register_effect_count = plan
        .map(|plan| {
            plan.comparison_effects
                .iter()
                .filter(|record| {
                    matches!(
                        &record.effect,
                        MultihartComparisonEffect::ComparableRegister { .. }
                    )
                })
                .count()
        })
        .unwrap_or_default();
    let record_only_register_effect_count = plan
        .map(|plan| {
            plan.comparison_effects
                .iter()
                .filter(|record| {
                    matches!(
                        &record.effect,
                        MultihartComparisonEffect::RecordOnlyRegister { .. }
                    )
                })
                .count()
        })
        .unwrap_or_default();
    let shared_memory_objects = plan
        .into_iter()
        .flat_map(|plan| plan.memory_objects.iter())
        .filter(|object| {
            object.ownership == riscv_instruction_types::MultihartMemoryOwnership::Shared
        })
        .map(|object| object.object_id.clone())
        .collect::<Vec<_>>();
    let mut unresolved_provider_facts = Vec::new();
    for (provider, facts) in &provider_strict_multihart_facts {
        match facts {
            None => unresolved_provider_facts.push(format!(
                "{provider}: strict ordinary-RAM/coherence/entry facts are not declared"
            )),
            Some(facts) => {
                if facts.ordinary_ram_ranges.is_empty() {
                    unresolved_provider_facts.push(format!(
                        "{provider}: ordinary RAM uses the published program-memory range without an additional RAM attestation"
                    ));
                }
                for (name, fact) in [
                    (
                        "machine_mode_at_target_entry",
                        facts.machine_mode_at_target_entry,
                    ),
                    (
                        "machine_interrupts_disabled_at_target_entry",
                        facts.machine_interrupts_disabled_at_target_entry,
                    ),
                    (
                        "shared_main_memory_coherent",
                        facts.shared_main_memory_coherent,
                    ),
                ] {
                    if fact.is_none() {
                        unresolved_provider_facts.push(format!("{provider}: {name} is unknown"));
                    }
                }
            }
        }
    }
    let provider_portability_attested = unresolved_provider_facts.is_empty()
        && provider_strict_multihart_facts.values().all(|facts| {
            facts.as_ref().is_some_and(|facts| {
                facts.machine_interrupts_disabled_at_target_entry == Some(true)
                    && facts.shared_main_memory_coherent == Some(true)
            })
        });
    let artifact = StrictMultihartInputValidationArtifact {
        schema_version: 2,
        status: "revalidated_before_provider_execution",
        provider_portability_attested,
        validator: "riscv_instruction_types::fragments::validate_fragment_plan_record + riscv_instruction::fragments::validate_fragment_program_manifest",
        testcase_fingerprint_algorithm: "fnv1a64_over_serde_json_testcase",
        testcase_fingerprint,
        provider_contract_fingerprint_algorithm: "fnv1a64_over_provider_profiles_facts_and_memory_ranges",
        provider_contract_fingerprint,
        providers: providers.to_vec(),
        isa_base: testcase.config.isa_base,
        hart_count: testcase.config.hart_count(),
        logical_memory_size_bytes: testcase.config.mem_size,
        effective_mapped_memory_size_bytes: testcase.config.effective_memory_size_bytes()?,
        private_memory_stride_bytes: testcase.config.private_memory_stride_bytes(),
        required_physical_mapping_alignment_bytes: match testcase.config.isa_base {
            riscv_fuzz_plugin_api::ISABase::Rv32 => {
                (testcase.config.isa_base.word_size() as u64).max(8)
            }
            riscv_fuzz_plugin_api::ISABase::Rv64 => 16,
        },
        testcase_extensions: testcase.extensions.clone(),
        common_provider_extensions,
        provider_isa_profiles,
        provider_strict_multihart_facts,
        provider_program_memory_ranges,
        materialized_program_memory_ranges: testcase.mem_range.clone(),
        ordinary_ram_contract: "the complete testcase mapping is covered by declared ordinary-RAM ranges, or the provider's published program-memory range when an additional RAM attestation is unavailable",
        execution_environment_contract: "the finalized initialization disables asynchronous machine interrupts; optional fragment environments and collectors require matching provider contracts",
        unresolved_provider_facts,
        shared_main_memory_coherence_provider_facts,
        shared_memory_objects,
        comparable_register_effect_count,
        record_only_register_effect_count,
    };
    let bytes = serde_json::to_vec_pretty(&artifact)?;
    for directory in [run_root, pass_dir] {
        fs::write(
            directory.join("strict_multihart_input_validation.json"),
            &bytes,
        )?;
    }
    Ok(())
}

fn stable_serde_fingerprint<T: Serialize>(value: &T) -> Result<String, DiffAnalysisError> {
    let bytes = serde_json::to_vec(value)?;
    // FNV-1a is used only as a compact artifact identity, never as a trust or
    // security primitive. Runtime acceptance always comes from fresh
    // structural/provider validation.
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    Ok(format!("fnv1a64:{hash:016x}"))
}

/// 归约 pass 循环的总墙钟预算。
/// Overall wall-clock budget for the reduction pass loop.
///
/// This is intentionally much longer than a single DUT execution watchdog. First-difference
/// reduction performs one full rerun per root cause, and a healthy heavy-core case may need many
/// such reruns. A separate streaming event-gap timeout below is responsible for a DUT that stops
/// producing output.
/// Wall-clock override helper: read a budget from env (seconds), falling back to `default_secs`.
fn wall_clock_override(name: &str, default_secs: u64) -> std::time::Duration {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(std::time::Duration::from_secs)
        .unwrap_or_else(|| std::time::Duration::from_secs(default_secs))
}

/// Reduction wall-clock budget (default 24h). Override:
/// `RISCV_FUZZ_REDUCTION_WALL_CLOCK_SECS`.
fn reduction_wall_clock_budget() -> std::time::Duration {
    wall_clock_override("RISCV_FUZZ_REDUCTION_WALL_CLOCK_SECS", 86_400)
}

// Fragment BODY budgets are validated to a maximum of 256. Search at most
// three statically eligible candidates, and share one total composition cap
// across those searches so a candidate after the first budget page remains
// reachable without making reduction unbounded.
const FRAGMENT_BODY_REDUCTION_BUDGET_MAX: usize = 256;
const FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES: usize = 3;
const FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS: usize =
    FRAGMENT_BODY_REDUCTION_BUDGET_MAX * FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES;
// Whole-instance reduction reruns complete provider passes for each proposal.
// Keep the delta-debugging search bounded independently of the successful-edit
// round limit, while still allowing several partition refinements.
const FRAGMENT_INSTANCE_REDUCTION_RUNTIME_CANDIDATES: usize = 64;

#[derive(Clone, Copy)]
enum StreamingDivergencePhase {
    Init(PhaseInstructionLocation),
    Test(PhaseInstructionLocation),
}

struct CheckedPass {
    pass_dir: std::path::PathBuf,
    outputs: HashMap<String, DiffExecutionView>,
    raw_outputs: HashMap<String, ExecutionOutput>,
    streaming_divergence: Option<StreamingDivergencePhase>,
    fragment_runtime: Option<crate::fragment_runtime::FragmentRuntimeReport>,
    fragment_schedule: Option<riscv_instruction_types::MultihartCoverageScheduleRecord>,
}

#[derive(Serialize)]
struct FragmentScheduleExecutionReport {
    schema_version: u32,
    report_type: &'static str,
    schedule: riscv_instruction_types::MultihartCoverageScheduleRecord,
    /// Lifecycle for this exact stable target ID, joined to the same testcase,
    /// final ELF manifests and provider execution reports as the schedule.
    target_lifecycle: crate::fragment_coverage_feedback::FragmentTargetLifecycleEvidence,
    /// Differential comparison completion is separate from the sealed
    /// fragment protocol's normal completion and from randomized body traps.
    comparison_complete: Option<bool>,
    protocol_normal_completion: Option<bool>,
    /// Per-provider/hart RANDOM_BODY sites that trapped and were skipped by
    /// the existing handler. `None` means runtime skip evidence is unavailable;
    /// an empty vector for a hart means no such sites were reported there.
    random_body_trap_or_skip_sites_by_provider_hart:
        Option<BTreeMap<String, BTreeMap<u32, Vec<usize>>>>,
    /// Counts provider/hart observations, so the same source site may appear
    /// more than once when multiple providers trap at it.
    random_body_trap_or_skip_observation_count: Option<usize>,
    /// Bind plan/runtime coverage evidence back to the exact persisted input
    /// and independently linked physical manifests for this pass. These are
    /// content fingerprints for artifact identity, not trust primitives.
    artifact_bindings: FragmentScheduleArtifactBindings,
    runtime: Option<crate::fragment_runtime::FragmentRuntimeReport>,
    execution_outcome: &'static str,
    timeout_kind: Option<String>,
    both_harts_emitted_test_trace_rows: Option<bool>,
    /// Retrospective per-provider/hart trace and fragment-site progress. These
    /// statuses do not claim to identify a hart that is currently runnable or
    /// blocked: provider traces have no shared event clock.
    per_provider_hart_progress:
        BTreeMap<String, BTreeMap<u32, FragmentHartProgressEvidence>>,
    concurrent_scheduler_fairness_verified: bool,
    fairness_limitation: &'static str,
    /// Runner event delivery is separately measured in this additive sidecar.
    /// It certifies round-robin draining of runner queues, not hart scheduling
    /// inside any CPU/provider.
    runner_delivery_fairness_verified: bool,
    runner_stream_progress_artifact: &'static str,
    runner_stream_progress_artifact_available: bool,
}

#[derive(Serialize)]
struct FragmentHartProgressEvidence {
    /// `complete`, `hart_sites_complete_provider_incomplete`,
    /// `incomplete_with_test_trace_progress`, `no_test_rows_observed`, or
    /// `runtime_evidence_unavailable`.
    status: &'static str,
    trace_evidence_available: bool,
    provider_complete: Option<bool>,
    hart_sites_complete: Option<bool>,
    expected_test_sites: Option<usize>,
    observed_test_rows: Option<usize>,
    normally_retired_sites: Option<usize>,
    missing_test_sites: Option<usize>,
    trapped_test_sites: Option<usize>,
    missing_write_sites: Option<usize>,
    skipped_random_sites: Option<usize>,
}

#[derive(Serialize)]
struct FragmentScheduleArtifactBindings {
    testcase_artifact: &'static str,
    testcase_fingerprint_algorithm: &'static str,
    testcase_fingerprint: Option<String>,
    provider_physical_manifests: BTreeMap<String, PhysicalManifestArtifactBinding>,
    /// Canonical testcase × hart × provider binding to byte-identical final
    /// ELF images, emitted before strict fragment comparison is released.
    canonical_final_image_binding: Option<CanonicalFinalImageBindingArtifact>,
    /// Each report contains the provider's per-hart trace rows, including
    /// architectural register and byte writes used by runtime relation checks.
    /// Missing files remain explicit so runtime evidence is never silently
    /// treated as bound to an unavailable trace artifact.
    provider_execution_reports: BTreeMap<String, ProviderExecutionReportBinding>,
}

#[derive(Serialize)]
struct PhysicalManifestArtifactBinding {
    artifact: String,
    fingerprint_algorithm: &'static str,
    fingerprint: String,
}

#[derive(Serialize)]
struct CanonicalFinalImageBindingArtifact {
    artifact: &'static str,
    fingerprint_algorithm: &'static str,
    fingerprint: Option<String>,
}

#[derive(Serialize)]
struct ProviderExecutionReportBinding {
    artifact: String,
    fingerprint_algorithm: &'static str,
    fingerprint: Option<String>,
}

#[derive(Serialize)]
struct FragmentCoverageFeedbackSnapshotReport {
    schema_version: u32,
    report_type: &'static str,
    profile_id: String,
    snapshot_stage: &'static str,
    previous_target_counts: Vec<riscv_instruction_types::MultihartCoverageCountRecord>,
    previous_target_failure_counts: Vec<riscv_instruction_types::MultihartCoverageCountRecord>,
    target_lifecycle_by_id: BTreeMap<
        String,
        crate::fragment_coverage_feedback::FragmentTargetLifecycleCounters,
    >,
    interaction_target_counters: BTreeMap<
        String,
        crate::fragment_coverage_feedback::InteractionTargetCoverageCounters,
    >,
    interaction_edge_coverage_by_endpoint_signature:
        Vec<crate::fragment_coverage_feedback::InteractionEdgeCoverageRecord>,
    generation_failure_events: u64,
    selected_target_programs: u64,
    fully_observed_target_programs: u64,
    opcode_target_normally_retired_programs: u64,
    opcode_target_not_normally_retired_programs: u64,
    opcode_target_retirement_unknown_programs: u64,
    opcode_target_write_effects_fully_observed_programs: u64,
    opcode_target_write_effects_not_fully_observed_programs: u64,
    opcode_target_write_effects_unknown_programs: u64,
    relation_planned_programs: u64,
    relation_empty_plan_programs: u64,
    relation_plan_unbound_programs: u64,
    relation_plan_unknown_programs: u64,
    relation_endpoint_progress_programs: u64,
    relation_write_effects_fully_observed_programs: u64,
    relation_write_effects_not_fully_observed_programs: u64,
    relation_write_effects_unknown_programs: u64,
    relation_value_flow_observed_programs: u64,
    relation_value_flow_not_observed_programs: u64,
    relation_value_flow_unknown_programs: u64,
    relation_read_from_required_programs: u64,
    relation_read_from_observed_programs: u64,
    relation_read_from_not_observed_programs: u64,
    relation_read_from_unknown_programs: u64,
    relation_exercise_not_established_programs: u64,
    relation_exercised_programs: u64,
    compared_matches: u64,
    compared_mismatches: u64,
    scenario_slot_runtime_counters: BTreeMap<
        String,
        crate::fragment_coverage_feedback::ScenarioSlotRuntimeFeedbackCounters,
    >,
    shared_table_read_runtime_counters:
        crate::fragment_coverage_feedback::SharedTableReadRuntimeFeedbackCounters,
    relation_exercise_evidence: &'static str,
}

fn testcase_fragment_schedule(
    testcase: &GeneratedTestCase,
) -> Option<riscv_instruction_types::MultihartCoverageScheduleRecord> {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_contract())
        .and_then(|record| record.coverage_schedule.clone())
}

fn scheduled_target_lifecycle(
    schedule: &riscv_instruction_types::MultihartCoverageScheduleRecord,
    runtime: Option<&crate::fragment_runtime::FragmentRuntimeReport>,
    execution_failed: bool,
) -> crate::fragment_coverage_feedback::FragmentTargetLifecycleEvidence {
    use crate::fragment_coverage_feedback::FragmentTargetLifecycleTerminalState as Terminal;
    use riscv_instruction::fragments::FragmentCoverageTarget as Target;

    let target = Target::from_stable_id(&schedule.target_id);
    let opcode_target = matches!(
        target.as_ref(),
        Some(Target::Opcode { .. } | Target::InstructionForm { .. } | Target::ScenarioAluOpcode { .. })
    );
    let relation_target = matches!(
        target.as_ref(),
        Some(Target::DataflowRelation { .. } | Target::PeerRoundtrip | Target::B4PeerRoundtrip)
    );
    let shape_target = matches!(
        target.as_ref(),
        Some(Target::Scenario { .. } | Target::Variant { .. })
    );
    let shape_runtime_evidence = runtime
        .and_then(|runtime| runtime.scheduled_shape_target_runtime_evidence.as_ref())
        .filter(|evidence| evidence.target_id == schedule.target_id);
    let provider_observation_complete = if shape_target {
        shape_runtime_evidence.map(|evidence| {
            let expected_rows = runtime.map_or(0, |runtime| runtime.providers.len() * 2);
            if evidence.selected_scene_binding == Some(false) {
                Some(false)
            } else if evidence.selected_scene_binding == Some(true)
                && expected_rows > 0
                && evidence.provider_harts.len() == expected_rows
                && evidence.executed == Some(true)
                && evidence.provider_harts.iter().all(|row| {
                    matches!(
                        (row.sealed_source_site_count, row.final_elf_bound_source_site_count),
                        (Some(expected), Some(bound)) if expected == bound
                    )
                })
            {
                Some(true)
            } else if evidence.executed == Some(false) {
                Some(false)
            } else {
                None
            }
        })
        .flatten()
        .or_else(|| execution_failed.then_some(false))
    } else {
        runtime
            .map(|runtime| {
                !runtime.providers.is_empty()
                    && runtime.providers.values().all(|provider| {
                        provider.complete
                            && provider.harts.len() == 2
                            && (0..2u32).all(|hart| provider.harts.contains_key(&hart))
                    })
            })
            .or_else(|| execution_failed.then_some(false))
    };
    let executed = runtime.and_then(|runtime| {
        if opcode_target {
            runtime.scheduled_opcode_target_executed
        } else if relation_target {
            runtime
                .scheduled_interaction_retirement
                .as_ref()
                .and_then(|evidence| evidence.all_endpoints_executed)
        } else if shape_target {
            shape_runtime_evidence.and_then(|evidence| evidence.executed)
        } else {
            None
        }
    });
    let (normal_completed, expected_trap_observed, unexpected_trap_observed) =
        if opcode_target {
            (
                runtime.and_then(|runtime| runtime.scheduled_opcode_target_retired),
                runtime.and_then(|runtime| runtime.scheduled_opcode_target_expected_trap_observed),
                runtime.and_then(|runtime| runtime.scheduled_opcode_target_unexpected_trap_observed),
            )
        } else if relation_target {
            let interaction = runtime
                .and_then(|runtime| runtime.scheduled_interaction_retirement.as_ref());
            (
                interaction.and_then(|evidence| evidence.all_endpoints_normally_retired),
                interaction.and_then(|evidence| evidence.expected_trap_observed),
                interaction.and_then(|evidence| evidence.unexpected_trap_observed),
            )
        } else if shape_target {
            (
                shape_runtime_evidence.and_then(|evidence| evidence.normal_completed),
                shape_runtime_evidence.and_then(|evidence| evidence.expected_trap_observed),
                shape_runtime_evidence.and_then(|evidence| evidence.unexpected_trap_observed),
            )
        } else {
            // `schedule.normal_completed` describes completion of the sealed
            // fragment protocol, not the selected target. Preserve unknown
            // target completion for kinds without an exact runtime join.
            (schedule.retired, None, None)
        };
    let fully_observed = runtime.and_then(|runtime| {
        if opcode_target {
            runtime.scheduled_opcode_target_write_effects_fully_observed
        } else if relation_target {
            runtime
                .scheduled_interaction_retirement
                .as_ref()
                .and_then(|evidence| evidence.all_edge_write_effects_fully_observed)
        } else if shape_target {
            shape_runtime_evidence.and_then(|evidence| evidence.fully_observed)
        } else {
            None
        }
    });
    let terminal_state = if schedule.constructed == false {
        Terminal::GenerationFailure
    } else if schedule.emitted == Some(false) {
        Terminal::NotEmitted
    } else if provider_observation_complete == Some(false) {
        Terminal::ProviderObservationIncomplete
    } else if executed == Some(false) {
        Terminal::NotExecuted
    } else if unexpected_trap_observed == Some(true) {
        Terminal::UnexpectedTrap
    } else if expected_trap_observed == Some(true) {
        Terminal::ExpectedTrap
    } else if executed == Some(true) && normal_completed == Some(false) {
        Terminal::NotRetired
    } else if fully_observed == Some(false) {
        Terminal::ProviderObservationIncomplete
    } else if fully_observed == Some(true)
        && schedule.compared == Some(true)
        && schedule.comparison_match == Some(true)
    {
        Terminal::FullyObservedComparisonMatch
    } else if fully_observed == Some(true)
        && schedule.compared == Some(true)
        && schedule.comparison_match == Some(false)
    {
        Terminal::FullyObservedComparisonMismatch
    } else {
        Terminal::PendingOrUnknown
    };

    crate::fragment_coverage_feedback::FragmentTargetLifecycleEvidence {
        target_id: schedule.target_id.clone(),
        // Preserve the full pre-selection request-derived candidate set for
        // lifecycle feedback. The selected target's eligibility follows from
        // successful scheduler selection; the inventory supplies eligibility
        // for every other candidate without promoting any later stage.
        eligible_target_ids: schedule
            .eligible_target_inventory
            .as_ref()
            .map(|inventory| inventory.target_ids.clone())
            .unwrap_or_default(),
        eligible: Some(true),
        selected: Some(schedule.selected),
        constructed: Some(schedule.constructed),
        emitted: schedule.emitted,
        executed,
        normal_completed,
        expected_trap_observed,
        unexpected_trap_observed,
        provider_observation_complete,
        fully_observed,
        compared: schedule.compared,
        comparison_match: schedule.comparison_match,
        terminal_state,
    }
}

fn persist_fragment_schedule_execution_report(
    pass_dir: &std::path::Path,
    impl_order: &[String],
    schedule: &riscv_instruction_types::MultihartCoverageScheduleRecord,
    runtime: Option<&crate::fragment_runtime::FragmentRuntimeReport>,
    failure: Option<&DiffAnalysisError>,
) -> Result<(), DiffAnalysisError> {
    let path = pass_dir.join("fragment_schedule.json");
    let random_body_trap_or_skip_sites_by_provider_hart = runtime.and_then(|runtime| {
        if runtime.providers.is_empty()
            || runtime
                .providers
                .values()
                .all(|provider| provider.harts.is_empty())
        {
            return None;
        }
        Some(
            runtime
                .providers
                .iter()
                .map(|(provider, report)| {
                    (
                        provider.clone(),
                        report
                            .harts
                            .iter()
                            .map(|(hart, evidence)| (*hart, evidence.skipped_random_sites.clone()))
                            .collect::<BTreeMap<_, _>>(),
                    )
                })
                .collect::<BTreeMap<_, _>>(),
        )
    });
    let random_body_trap_or_skip_observation_count: Option<usize> =
        random_body_trap_or_skip_sites_by_provider_hart
            .as_ref()
            .map(|providers| {
                providers
                    .values()
                    .flat_map(|harts| harts.values())
                    .map(Vec::len)
                    .sum()
            });
    let timeout_kind = failure
        .and_then(DiffAnalysisError::timeout_kind)
        .map(|kind| kind.to_string());
    let execution_outcome = if timeout_kind.is_some() {
        "timed_out"
    } else if failure.is_some() {
        "execution_or_validation_failed"
    } else if schedule
        .reason
        .as_deref()
        .is_some_and(|reason| reason.contains("streaming divergence truncated"))
    {
        "truncated_by_differential_divergence"
    } else if schedule.compared == Some(true) {
        "comparison_completed"
    } else if runtime.is_some_and(|runtime| {
        runtime
            .providers
            .values()
            .any(|provider| !provider.complete)
    }) {
        "fragment_runtime_incomplete"
    } else if schedule.normal_completed == Some(true) {
        "normal_completion_pending_comparison"
    } else if schedule.emitted == Some(true) {
        "execution_pending_or_unclassified"
    } else {
        "not_started_or_pending"
    };
    let both_harts_emitted_test_trace_rows = runtime.map(|runtime| {
        !runtime.providers.is_empty()
            && runtime.providers.values().all(|provider| {
                (0..2u32).all(|hart| {
                    provider
                        .harts
                        .get(&hart)
                        .is_some_and(|evidence| evidence.observed_test_rows > 0)
                })
            })
    });
    let per_provider_hart_progress = impl_order
        .iter()
        .map(|provider| {
            let provider_report = runtime.and_then(|runtime| runtime.providers.get(provider));
            let harts = (0..2u32)
                .map(|hart| {
                    let hart_report = provider_report.and_then(|report| report.harts.get(&hart));
                    let evidence = match hart_report {
                        Some(hart_report) => {
                            let hart_sites_complete = hart_report.missing_sites.is_empty()
                                && hart_report.trapped_sites.is_empty()
                                && hart_report.missing_write_sites.is_empty();
                            let status = if provider_report
                                .is_some_and(|provider_report| provider_report.complete)
                                && hart_sites_complete
                            {
                                "complete"
                            } else if hart_sites_complete {
                                "hart_sites_complete_provider_incomplete"
                            } else if hart_report.observed_test_rows > 0 {
                                "incomplete_with_test_trace_progress"
                            } else {
                                // No test row is evidence of no observed
                                // progress, not proof that the hart was never
                                // started or is currently stalled.
                                "no_test_rows_observed"
                            };
                            FragmentHartProgressEvidence {
                                status,
                                trace_evidence_available: true,
                                provider_complete: provider_report.map(|report| report.complete),
                                hart_sites_complete: Some(hart_sites_complete),
                                expected_test_sites: Some(hart_report.expected_test_sites),
                                observed_test_rows: Some(hart_report.observed_test_rows),
                                normally_retired_sites: Some(hart_report.normally_retired_sites),
                                missing_test_sites: Some(hart_report.missing_sites.len()),
                                trapped_test_sites: Some(hart_report.trapped_sites.len()),
                                missing_write_sites: Some(hart_report.missing_write_sites.len()),
                                skipped_random_sites: Some(hart_report.skipped_random_sites.len()),
                            }
                        }
                        None => FragmentHartProgressEvidence {
                            status: "runtime_evidence_unavailable",
                            trace_evidence_available: false,
                            provider_complete: provider_report.map(|report| report.complete),
                            hart_sites_complete: None,
                            expected_test_sites: None,
                            observed_test_rows: None,
                            normally_retired_sites: None,
                            missing_test_sites: None,
                            trapped_test_sites: None,
                            missing_write_sites: None,
                            skipped_random_sites: None,
                        },
                    };
                    (hart, evidence)
                })
                .collect::<BTreeMap<_, _>>();
            (provider.clone(), harts)
        })
        .collect::<BTreeMap<_, _>>();
    let runner_stream_progress_artifact = "runner_stream_progress.json";
    let runner_stream_progress_artifact_available =
        pass_dir.join(runner_stream_progress_artifact).is_file();
    super::report_io::write_json_report(
        &path,
        &FragmentScheduleExecutionReport {
            schema_version: 9,
            report_type: "fragment_schedule",
            schedule: schedule.clone(),
            target_lifecycle: scheduled_target_lifecycle(schedule, runtime, failure.is_some()),
            comparison_complete: schedule.compared,
            protocol_normal_completion: schedule.normal_completed,
            random_body_trap_or_skip_sites_by_provider_hart,
            random_body_trap_or_skip_observation_count,
            artifact_bindings: fragment_schedule_artifact_bindings(pass_dir, impl_order),
            runtime: runtime.cloned(),
            execution_outcome,
            timeout_kind,
            both_harts_emitted_test_trace_rows,
            per_provider_hart_progress,
            // Provider traces have no shared event clock, so CPU-side hart
            // scheduling fairness remains unverified. Runner queue service is
            // reported independently in the additive progress artifact.
            concurrent_scheduler_fairness_verified: false,
            fairness_limitation: "provider/hart traces have no common provider-side event clock; CPU scheduler fairness remains unknown even when runner event delivery is fair",
            runner_delivery_fairness_verified: runner_stream_progress_artifact_available,
            runner_stream_progress_artifact,
            runner_stream_progress_artifact_available,
        },
    )
}

/// Join the human-facing schedule report to its exact testcase and linked
/// manifests. The manifests themselves remain provider-local artifacts; this
/// index makes it possible to establish which concrete image each coverage
/// result describes, including on replay and reduction passes.
fn fragment_schedule_artifact_bindings(
    pass_dir: &std::path::Path,
    impl_order: &[String],
) -> FragmentScheduleArtifactBindings {
    let testcase_fingerprint = [
        "pass_identity.json",
        "strict_multihart_input_validation.json",
    ]
    .into_iter()
    .find_map(|name| {
        fs::read(pass_dir.join(name))
            .ok()
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
            .and_then(|value| {
                value
                    .get("testcase_fingerprint")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned)
            })
    });
    let mut provider_physical_manifests = BTreeMap::new();
    let mut provider_execution_reports = BTreeMap::new();
    for provider in impl_order {
        let path = pass_dir
            .join(provider)
            .join("fragment_physical_manifest.json");
        if let Ok(bytes) = fs::read(&path) {
            provider_physical_manifests.insert(
                provider.clone(),
                PhysicalManifestArtifactBinding {
                    artifact: format!("{provider}/fragment_physical_manifest.json"),
                    fingerprint_algorithm: "fnv1a64_over_exact_manifest_file_bytes",
                    fingerprint: stable_bytes_fingerprint(&bytes),
                },
            );
        }

        let artifact = format!("{provider}/execution_report.json");
        let fingerprint = fs::read(pass_dir.join(&artifact))
            .ok()
            .map(|bytes| stable_bytes_fingerprint(&bytes));
        provider_execution_reports.insert(
            provider.clone(),
            ProviderExecutionReportBinding {
                artifact,
                fingerprint_algorithm: "fnv1a64_over_exact_execution_report_file_bytes",
                fingerprint,
            },
        );
    }
    FragmentScheduleArtifactBindings {
        testcase_artifact: "testcase.json",
        testcase_fingerprint_algorithm: "fnv1a64_over_serde_json_testcase",
        testcase_fingerprint,
        provider_physical_manifests,
        canonical_final_image_binding: Some(CanonicalFinalImageBindingArtifact {
            artifact: "strict_fragment_image_binding.json",
            fingerprint_algorithm: "fnv1a64_over_exact_binding_artifact_file_bytes",
            fingerprint: fs::read(pass_dir.join("strict_fragment_image_binding.json"))
                .ok()
                .map(|bytes| stable_bytes_fingerprint(&bytes)),
        }),
        provider_execution_reports,
    }
}

fn evidence_state(value: Option<bool>) -> &'static str {
    match value {
        Some(true) => "observed",
        Some(false) => "not_observed",
        None => "unknown",
    }
}

fn completion_state(value: Option<bool>) -> &'static str {
    match value {
        Some(true) => "complete",
        Some(false) => "incomplete",
        None => "unknown_or_pending",
    }
}

fn random_body_skip_summary(
    runtime: Option<&crate::fragment_runtime::FragmentRuntimeReport>,
) -> String {
    let Some(runtime) = runtime else {
        return "RANDOM_BODY traps/skips=unknown (runtime evidence unavailable)".to_string();
    };
    if runtime.providers.is_empty()
        || runtime
            .providers
            .values()
            .all(|provider| provider.harts.is_empty())
    {
        return "RANDOM_BODY traps/skips=unknown (no provider/hart runtime observations)"
            .to_string();
    }
    let sites = runtime
        .providers
        .iter()
        .flat_map(|(provider, report)| {
            report.harts.iter().filter_map(move |(hart, evidence)| {
                (!evidence.skipped_random_sites.is_empty())
                    .then(|| format!("{provider}/hart{hart}:{:?}", evidence.skipped_random_sites))
            })
        })
        .collect::<Vec<_>>();
    if sites.is_empty() {
        "RANDOM_BODY traps/skips=none reported".to_string()
    } else {
        format!("RANDOM_BODY traps/skips={}", sites.join(", "))
    }
}

fn schedule_completion_summary(
    schedule: &riscv_instruction_types::MultihartCoverageScheduleRecord,
    runtime: Option<&crate::fragment_runtime::FragmentRuntimeReport>,
) -> String {
    let comparison = if schedule.compared == Some(true) {
        format!(
            "comparison complete (match={})",
            schedule
                .comparison_match
                .map_or("unknown", |matched| if matched { "true" } else { "false" })
        )
    } else {
        format!("comparison {}", completion_state(schedule.compared))
    };
    format!(
        "{comparison}; protocol normal completion={}; {}",
        completion_state(schedule.normal_completed),
        random_body_skip_summary(runtime),
    )
}

fn value_flow_inference_state(value: Option<bool>) -> &'static str {
    match value {
        Some(true) => "inferred_proven",
        Some(false) => "inferred_not_exercised",
        None => "unknown",
    }
}

fn scheduled_interaction_evidence_summary(
    evidence: Option<&crate::fragment_runtime::ScheduledInteractionRetirement>,
) -> String {
    let Some(evidence) = evidence else {
        return "exact interaction binding and runtime evidence are unknown".to_string();
    };
    let b4_summary = if evidence.b4_request_roundtrip_paths.is_empty() {
        String::new()
    } else {
        let paths = evidence
            .b4_request_roundtrip_paths
            .iter()
            .map(|path| {
                format!(
                    "h{}[request-read={},request-consumer={},response-store={},response-read={},response-consumer={},closed={}]",
                    path.hart_id,
                    value_flow_inference_state(path.peer_payload_read_from_observed),
                    value_flow_inference_state(path.consumer_chain_value_flow_observed),
                    value_flow_inference_state(path.response_store_data_observed),
                    value_flow_inference_state(path.peer_response_read_from_observed),
                    value_flow_inference_state(path.response_consumer_chain_value_flow_observed),
                    value_flow_inference_state(path.exercised),
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        format!("; B4 request/response runtime paths={paths}")
    };
    format!(
        "endpoint retirement={}, endpoint write effects={}, same-hart GPR value-flow inference={}, peer-memory read-from={}",
        evidence_state(evidence.all_endpoints_normally_retired),
        evidence_state(evidence.all_edge_write_effects_fully_observed),
        value_flow_inference_state(evidence.dynamic_value_flow_observed),
        evidence_state(evidence.read_from_observed),
    ) + &b4_summary
}

fn shared_table_read_evidence_summary(
    runtime: &crate::fragment_runtime::FragmentRuntimeReport,
) -> Option<String> {
    let rows = &runtime.shared_table_read_runtime_evidence;
    if rows.is_empty() {
        return None;
    }
    let exercised = rows.iter().filter(|row| row.exercised == Some(true)).count();
    let not_exercised = rows.iter().filter(|row| row.exercised == Some(false)).count();
    let unknown = rows.iter().filter(|row| row.exercised.is_none()).count();
    Some(format!(
        "B2 shared-table dynamic-load chains: exercised={exercised}, not_exercised={not_exercised}, unknown={unknown}"
    ))
}

fn stable_bytes_fingerprint(bytes: &[u8]) -> String {
    // This is an artifact-link checksum, not a security or authenticity
    // primitive. Validation still recomputes the source/ELF mapping.
    let hash = stable_fnv1a64(bytes);
    format!("fnv1a64:{hash:016x}")
}

fn stable_fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn persist_fragment_coverage_feedback_snapshot(
    run_root: &std::path::Path,
    profile_id: &str,
    feedback: &crate::fragment_coverage_feedback::LoadedFeedback,
) -> Result<(), DiffAnalysisError> {
    fs::create_dir_all(run_root)?;
    let report = FragmentCoverageFeedbackSnapshotReport {
        schema_version: 7,
        report_type: "fragment_coverage_feedback_snapshot",
        profile_id: profile_id.to_owned(),
        snapshot_stage: "scheduler_progress_target_lifecycle_construction_failures_per_scene_slot_retirement_and_per_endpoint_interaction_evidence",
        previous_target_counts: feedback
            .snapshot
            .counts()
            .iter()
            .map(
                |(target, count)| riscv_instruction_types::MultihartCoverageCountRecord {
                    target_id: target.stable_id(),
                    count: *count,
                },
            )
            .collect(),
        previous_target_failure_counts: feedback
            .snapshot
            .failure_counts()
            .iter()
            .map(
                |(target, count)| riscv_instruction_types::MultihartCoverageCountRecord {
                    target_id: target.stable_id(),
                    count: *count,
                },
            )
            .collect(),
        target_lifecycle_by_id: feedback.target_lifecycle_by_id.clone(),
        interaction_target_counters: feedback.interaction_target_counters.clone(),
        interaction_edge_coverage_by_endpoint_signature: feedback
            .interaction_edge_counters
            .iter()
            .map(|(key, counters)| {
                crate::fragment_coverage_feedback::InteractionEdgeCoverageRecord {
                    key: key.clone(),
                    counters: counters.clone(),
                }
            })
            .collect(),
        generation_failure_events: feedback.generation_failure_events,
        selected_target_programs: feedback.selected_target_programs,
        fully_observed_target_programs: feedback.fully_observed_target_programs,
        opcode_target_normally_retired_programs: feedback.opcode_target_normally_retired_programs,
        opcode_target_not_normally_retired_programs: feedback
            .opcode_target_not_normally_retired_programs,
        opcode_target_retirement_unknown_programs: feedback
            .opcode_target_retirement_unknown_programs,
        opcode_target_write_effects_fully_observed_programs: feedback
            .opcode_target_write_effects_fully_observed_programs,
        opcode_target_write_effects_not_fully_observed_programs: feedback
            .opcode_target_write_effects_not_fully_observed_programs,
        opcode_target_write_effects_unknown_programs: feedback
            .opcode_target_write_effects_unknown_programs,
        relation_planned_programs: feedback.relation_planned_programs,
        relation_empty_plan_programs: feedback.relation_empty_plan_programs,
        relation_plan_unbound_programs: feedback.relation_plan_unbound_programs,
        relation_plan_unknown_programs: feedback.relation_plan_unknown_programs,
        relation_endpoint_progress_programs: feedback.relation_endpoint_progress_programs,
        relation_write_effects_fully_observed_programs: feedback
            .relation_write_effects_fully_observed_programs,
        relation_write_effects_not_fully_observed_programs: feedback
            .relation_write_effects_not_fully_observed_programs,
        relation_write_effects_unknown_programs: feedback.relation_write_effects_unknown_programs,
        relation_value_flow_observed_programs: feedback.relation_value_flow_observed_programs,
        relation_value_flow_not_observed_programs: feedback
            .relation_value_flow_not_observed_programs,
        relation_value_flow_unknown_programs: feedback.relation_value_flow_unknown_programs,
        relation_read_from_required_programs: feedback.relation_read_from_required_programs,
        relation_read_from_observed_programs: feedback.relation_read_from_observed_programs,
        relation_read_from_not_observed_programs: feedback.relation_read_from_not_observed_programs,
        relation_read_from_unknown_programs: feedback.relation_read_from_unknown_programs,
        relation_exercise_not_established_programs: feedback
            .relation_exercise_not_established_programs,
        relation_exercised_programs: feedback.relation_exercised_programs,
        compared_matches: feedback.compared_matches,
        compared_mismatches: feedback.compared_mismatches,
        scenario_slot_runtime_counters: feedback.scenario_slot_runtime_counters.clone(),
        shared_table_read_runtime_counters: feedback.shared_table_read_runtime_counters.clone(),
        relation_exercise_evidence: "selected and bound relation plans, normal endpoint retirement, checked architectural write effects, value-flow evidence, required load read-from, and fully exercised relations are separate counters. Endpoint retirement advances scheduler progress only. Same-hart ordinary GPR flows are proven from final linked operand bindings, complete normal retirement, and absence of an intervening write. Cross-hart load read-from remains unknown because AsmInstructionExecution does not identify the source store",
    };
    super::report_io::write_json_report(
        &run_root.join("fragment_coverage_feedback_snapshot.json"),
        &report,
    )
}

/// The one reportable frontier selected from one independent provider execution.
///
/// The variants are intentionally mutually exclusive. In particular, an exception-cause
/// mismatch prevents the runner from asking write detection about that instruction or any later
/// instruction from the same pass.
enum StrictTestDivergence {
    ExceptionTrigger(ExceptionDifference),
    ExceptionCause(ExceptionDifference),
    Write(WriteDifference),
}

#[derive(Serialize)]
struct PassExecutionIdentityReport {
    schema_version: u32,
    pass_index: usize,
    pass_id: String,
    execution_semantics: &'static str,
    testcase_relation: &'static str,
    previous_pass_index: Option<usize>,
    testcase_artifact: &'static str,
    testcase_fingerprint_algorithm: &'static str,
    testcase_fingerprint: String,
    test_traceable_instruction_count: usize,
}

#[derive(Serialize)]
struct FragmentReductionAttemptReport {
    schema_version: u32,
    report_type: &'static str,
    reduction_scope: &'static str,
    outcome: &'static str,
    pass_index: usize,
    attempt_index: usize,
    testcase_fingerprint_algorithm: &'static str,
    original_testcase_fingerprint: String,
    candidate_testcase_fingerprint: String,
    candidate_traceable_instruction_count: usize,
    candidate_fragment_plan_schema: Option<u32>,
    candidate_fragment_instance_ids: Vec<u64>,
    candidate_hart_count: usize,
    candidate_test_capsule_counts: BTreeMap<u32, usize>,
    candidate_has_paired_sealed_shape: bool,
    sealed_scene_and_lifecycle_contract: &'static str,
    original_seed_provenance: ReductionSeedProvenance,
    candidate_seed_provenance: ReductionSeedProvenance,
    focused_alu_chain: Option<FragmentAluChainReductionMetadata>,
    candidate_artifacts: BTreeMap<String, Option<FailureArtifactReference>>,
    detail: Option<String>,
}

#[derive(Serialize)]
struct ReductionSeedProvenance {
    testcase_seed: Option<u64>,
    fragment_request_seed: Option<u64>,
    fragment_request_seed_status: &'static str,
    descriptor_planning_seed: Option<u64>,
    joint_shuffle_seed: Option<u64>,
    coverage_selection_seed: Option<u64>,
    coverage_candidate_request_seed: Option<u64>,
    coverage_root_seed: Option<u64>,
    coverage_candidate_attempt: Option<u32>,
    instance_seeds: Vec<ReductionInstanceSeedEvidence>,
    instance_stream_ledger_status: &'static str,
    stream_ledger_scope: &'static str,
}

#[derive(Serialize)]
struct ReductionInstanceSeedEvidence {
    instance_id: u64,
    kind: String,
    variant: String,
    descriptor_seed: u64,
    random_streams: Option<Vec<FragmentRandomStreamRecord>>,
}

fn reduction_seed_provenance(testcase: &GeneratedTestCase) -> ReductionSeedProvenance {
    let record = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref());
    let parsed_request = record
        .and_then(|record| serde_json::from_str::<serde_json::Value>(&record.generator_request).ok());
    let fragment_request_seed = parsed_request
        .as_ref()
        .and_then(|request| request.get("seed"))
        .and_then(serde_json::Value::as_u64);
    let fragment_request_seed_status = if record.is_none() {
        "fragment_plan_missing"
    } else if parsed_request.is_none() {
        "invalid_generator_request"
    } else if fragment_request_seed.is_none() {
        "request_seed_missing"
    } else {
        "available"
    };
    let schedule = record.and_then(|record| record.coverage_schedule.as_ref());
    let instance_seeds = record
        .map(|record| {
            record
                .fragments
                .iter()
                .map(|fragment| ReductionInstanceSeedEvidence {
                    instance_id: fragment.instance_id,
                    kind: fragment.kind.as_str().to_string(),
                    variant: fragment.variant.clone(),
                    descriptor_seed: fragment.seed,
                    random_streams: fragment.random_streams.clone(),
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let instance_stream_ledger_status = if record.is_none() {
        "fragment_plan_missing"
    } else if instance_seeds.is_empty() {
        "no_fragment_instances"
    } else if instance_seeds
        .iter()
        .all(|instance| instance.random_streams.is_some())
    {
        "complete_for_recorded_context_rng_constructor_calls"
    } else if instance_seeds
        .iter()
        .all(|instance| instance.random_streams.is_none())
    {
        "unavailable_for_legacy_manifest"
    } else {
        "partial_legacy_and_recorded_fragment_builder_streams"
    };
    ReductionSeedProvenance {
        testcase_seed: testcase.config.seed,
        fragment_request_seed,
        fragment_request_seed_status,
        descriptor_planning_seed: record.map(|record| record.descriptor_seed),
        joint_shuffle_seed: record.map(|record| record.shuffle_seed),
        coverage_selection_seed: schedule.map(|schedule| schedule.selection_seed),
        coverage_candidate_request_seed: schedule.map(|schedule| schedule.request_seed),
        coverage_root_seed: schedule.and_then(|schedule| schedule.root_seed),
        coverage_candidate_attempt: schedule.and_then(|schedule| schedule.candidate_attempt),
        instance_seeds,
        instance_stream_ledger_status,
        stream_ledger_scope: "records calls through FragmentBuildContext RNG constructors, including legacy salt and isolated slot constructors; composer descriptor/layout/shuffle seeds are separately listed; helper-local RNG constructors outside that context are not claimed",
    }
}

#[derive(Serialize)]
struct FailureArtifactReference {
    path: String,
    fingerprint_algorithm: &'static str,
    fingerprint: String,
}

#[derive(Serialize)]
struct FailureProviderTraceReferences {
    trace_completeness: &'static str,
    raw_trace: Option<FailureArtifactReference>,
    adapted_trace: Option<FailureArtifactReference>,
    provider_report_json: Option<FailureArtifactReference>,
}

#[derive(Serialize)]
struct FailureProviderElfSite {
    mapping_status: &'static str,
    hart_id: Option<u32>,
    source_ordinal: Option<usize>,
    logical_site_id: Option<String>,
    source_instruction: Option<String>,
    machine_sites: Vec<FailureElfMachineSite>,
}

#[derive(Serialize)]
struct FailureElfMachineSite {
    pc: u64,
    encoding: u32,
    byte_len: u8,
    disassembly: String,
}

#[derive(Serialize)]
struct FailureLogicalCoordinate {
    phase: Option<&'static str>,
    logical_instruction_index: Option<usize>,
    global_instruction_index: Option<usize>,
    hart_id: Option<u32>,
    hart_local_instruction_index: Option<usize>,
    instruction: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fragment_instance_id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fragment_instruction_ordinal: Option<usize>,
}

#[derive(Serialize)]
struct FailureProviderCoordinate {
    cpu: String,
    phase: Option<&'static str>,
    hart_id: Option<u32>,
    logical_instruction_index: Option<usize>,
    global_instruction_index: Option<usize>,
    hart_local_instruction_index: Option<usize>,
}

#[derive(Serialize)]
struct FailureContextArtifact {
    schema_version: u32,
    report_type: &'static str,
    failure_category: String,
    pass_id: String,
    failure_summary: Option<String>,
    testcase_artifact: &'static str,
    testcase_fingerprint_algorithm: &'static str,
    testcase_fingerprint: String,
    profile_id: Option<String>,
    root_seed: Option<u64>,
    root_seed_source: Option<&'static str>,
    fragment_descriptor_seed: u64,
    fragment_instance_ids: Vec<u64>,
    failure_site: FailureLogicalCoordinate,
    provider_coordinates: Vec<FailureProviderCoordinate>,
    provider_elf_sites: BTreeMap<String, FailureProviderElfSite>,
    artifact_index: &'static str,
    report: Option<FailureArtifactReference>,
    provider_traces: BTreeMap<String, FailureProviderTraceReferences>,
    linked_artifacts: Vec<FailureArtifactReference>,
    evidence_limitations: Vec<&'static str>,
}

#[derive(Serialize)]
struct PassArtifactIndex {
    schema_version: u32,
    report_type: &'static str,
    fingerprint_algorithm: &'static str,
    fingerprint_note: &'static str,
    files: Vec<PassArtifactIndexEntry>,
    /// Inline the structured per-provider/hart trace provenance in addition
    /// to the ordinary file list, so a copied pass index still explains what
    /// came from the provider API, what was archived, and what was unavailable.
    #[serde(skip_serializing_if = "Option::is_none")]
    execution_trace_archive: Option<serde_json::Value>,
}

#[derive(Serialize)]
struct PassArtifactIndexEntry {
    path: String,
    size_bytes: usize,
    fingerprint: String,
}

#[derive(Serialize)]
struct AdaptedFailureTrace<'a> {
    schema_version: u32,
    trace_type: &'static str,
    provider: &'a str,
    comparison_projection: &'static str,
    logical_instructions: &'a [riscv_fuzz_plugin_api::context::LogicalInstructionContextOutput],
    framework_rows_by_hart:
        &'a BTreeMap<u32, riscv_fuzz_plugin_api::context::HartExecutionContextOutput>,
}

fn failure_artifact_reference(
    pass_dir: &std::path::Path,
    relative_path: &str,
) -> Option<FailureArtifactReference> {
    let bytes = fs::read(pass_dir.join(relative_path)).ok()?;
    Some(FailureArtifactReference {
        path: relative_path.to_string(),
        fingerprint_algorithm: "fnv1a64_over_exact_file_bytes",
        fingerprint: stable_bytes_fingerprint(&bytes),
    })
}

fn archived_provider_trace_completeness(
    pass_dir: &std::path::Path,
    provider: &str,
) -> Option<&'static str> {
    let bytes = fs::read(pass_dir.join("execution_trace_archive.json")).ok()?;
    let archive: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    let traces = archive.get("traces")?.as_array()?;
    let provider_records = traces
        .iter()
        .filter(|trace| {
            trace.get("trace_kind").and_then(serde_json::Value::as_str)
                == Some("raw_provider_hart_trace")
                && trace
                    .pointer("/identity/provider")
                    .and_then(serde_json::Value::as_str)
                    == Some(provider)
        })
        .collect::<Vec<_>>();
    if provider_records.iter().any(|trace| {
        trace.get("completeness").and_then(serde_json::Value::as_str)
            == Some("partial_at_provider_execution_error")
    }) {
        Some("partial_at_provider_execution_error")
    } else if provider_records.iter().any(|trace| {
        trace.get("completeness").and_then(serde_json::Value::as_str)
            == Some("partial_or_unknown_after_streaming_divergence")
    }) {
        Some("partial_at_first_streaming_divergence")
    } else {
        None
    }
}

fn collect_pass_artifact_index_entries(
    pass_dir: &std::path::Path,
    directory: &std::path::Path,
    entries: &mut Vec<PassArtifactIndexEntry>,
) -> Result<(), DiffAnalysisError> {
    for item in fs::read_dir(directory)? {
        let item = item?;
        let file_type = item.file_type()?;
        let path = item.path();
        if file_type.is_dir() {
            collect_pass_artifact_index_entries(pass_dir, &path, entries)?;
        } else if file_type.is_file() {
            let relative = path
                .strip_prefix(pass_dir)
                .map_err(|error| DiffAnalysisError::Report(Box::new(error)))?;
            let relative = relative.to_string_lossy().replace('\\', "/");
            if relative == "artifact_index.json" {
                continue;
            }
            let bytes = fs::read(&path)?;
            entries.push(PassArtifactIndexEntry {
                path: relative,
                size_bytes: bytes.len(),
                fingerprint: stable_bytes_fingerprint(&bytes),
            });
        }
    }
    Ok(())
}

fn persist_pass_artifact_index(pass_dir: &std::path::Path) -> Result<(), DiffAnalysisError> {
    let mut files = Vec::new();
    collect_pass_artifact_index_entries(pass_dir, pass_dir, &mut files)?;
    files.sort_by(|left, right| left.path.cmp(&right.path));
    let trace_archive_path = pass_dir.join("execution_trace_archive.json");
    let execution_trace_archive: Option<serde_json::Value> = if trace_archive_path.is_file() {
        Some(serde_json::from_slice(&fs::read(&trace_archive_path)?)?)
    } else {
        None
    };
    let index = PassArtifactIndex {
        schema_version: 1,
        report_type: "pass_artifact_index",
        fingerprint_algorithm: "fnv1a64_over_exact_file_bytes",
        fingerprint_note: "FNV-1a-64 is an identity checksum, not a cryptographic hash or authenticity proof",
        files,
        execution_trace_archive,
    };
    fs::write(
        pass_dir.join("artifact_index.json"),
        serde_json::to_vec_pretty(&index)?,
    )?;
    Ok(())
}

fn reduction_attempt_directory(
    config: &DiffAnalysisConfig,
    pass_index: usize,
    attempt_index: usize,
) -> std::path::PathBuf {
    config.run_root.join(format!(
        "pass_{pass_index:03}_reduction_attempt_{attempt_index:03}"
    ))
}

fn fragment_candidate_has_paired_sealed_shape(testcase: &GeneratedTestCase) -> bool {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return false;
    };
    record.hart_count as usize == testcase.harts.len()
        && testcase.harts.len() >= 2
        && testcase.harts.iter().all(|hart| hart.test.len() == 1)
        && testcase
            .harts
            .iter()
            .enumerate()
            .all(|(index, hart)| hart.hart_id == index as u32)
}

/// Persist the exact proposed testcase and its sealed-program evidence beside
/// every runtime reduction attempt, including attempts rejected by execution.
/// The testcase transform has already rebuilt and revalidated the paired
/// Scene/slot contracts; the pass artifacts show which final provider ELF
/// manifests were actually available for this proposal.
fn persist_fragment_reduction_attempt(
    config: &DiffAnalysisConfig,
    testcase: &GeneratedTestCase,
    original_testcase: &GeneratedTestCase,
    impl_order: &[String],
    pass_index: usize,
    attempt_index: usize,
    reduction_scope: &'static str,
    outcome: &'static str,
    focused_alu_chain: Option<FragmentAluChainReductionMetadata>,
    detail: Option<String>,
) -> Result<(), DiffAnalysisError> {
    let pass_dir = reduction_attempt_directory(config, pass_index, attempt_index);
    fs::create_dir_all(&pass_dir)?;
    fs::write(
        pass_dir.join("testcase.json"),
        serde_json::to_vec_pretty(testcase)?,
    )?;
    fs::write(
        pass_dir.join("seed_provenance.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "schema_version": 1,
            "report_type": "fragment_reduction_seed_provenance",
            "original": reduction_seed_provenance(original_testcase),
            "candidate": reduction_seed_provenance(testcase),
        }))?,
    )?;

    let plan = testcase.multihart_sequence_plan.as_ref();
    let record = plan.and_then(|plan| plan.fragment_plan.as_ref());
    let candidate_test_capsule_counts = testcase
        .harts
        .iter()
        .map(|hart| (hart.hart_id, hart.test.len()))
        .collect::<BTreeMap<_, _>>();
    let candidate_has_paired_sealed_shape = fragment_candidate_has_paired_sealed_shape(testcase);

    let mut candidate_artifacts = BTreeMap::new();
    for relative in [
        "testcase.json",
        "seed_provenance.json",
        "pass_identity.json",
        "failure_context.json",
        "fragment_schedule.json",
        "strict_fragment_image_binding.json",
        "canonical_final_image.elf",
        "strict_multihart_input_validation.json",
        "execution_trace_archive.json",
    ] {
        candidate_artifacts.insert(
            relative.to_string(),
            failure_artifact_reference(&pass_dir, relative),
        );
    }
    for provider in impl_order {
        for name in [
            "program.elf",
            "program.dump",
            "execution_output.json",
            "streaming_partial_execution_output.json",
            "streaming_partial_trace_status.json",
            "adapted_trace.json",
            "execution_report.json",
            "fragment_elf_verification.json",
            "fragment_physical_manifest.json",
        ] {
            let relative = format!("{provider}/{name}");
            candidate_artifacts.insert(
                relative.clone(),
                failure_artifact_reference(&pass_dir, &relative),
            );
        }
    }

    let report = FragmentReductionAttemptReport {
        schema_version: 1,
        report_type: "sealed_fragment_reduction_attempt",
        reduction_scope,
        outcome,
        pass_index,
        attempt_index,
        testcase_fingerprint_algorithm: "fnv1a64_over_serde_json_testcase",
        original_testcase_fingerprint: stable_serde_fingerprint(original_testcase)?,
        candidate_testcase_fingerprint: stable_serde_fingerprint(testcase)?,
        candidate_traceable_instruction_count: testcase.test_traceable_len(),
        candidate_fragment_plan_schema: record.map(|record| record.schema_version),
        candidate_fragment_instance_ids: record
            .map(|record| {
                record
                    .fragments
                    .iter()
                    .map(|fragment| fragment.instance_id)
                    .collect()
            })
            .unwrap_or_default(),
        candidate_hart_count: testcase.harts.len(),
        candidate_test_capsule_counts,
        candidate_has_paired_sealed_shape,
        sealed_scene_and_lifecycle_contract: if candidate_has_paired_sealed_shape {
            "passed testcase-engine sealed fragment transform validation; INIT/READY/BODY/RESTORE/DONE Scene contracts and final per-hart source manifests were rebuilt together"
        } else {
            "candidate did not retain a validated paired sealed-fragment shape"
        },
        original_seed_provenance: reduction_seed_provenance(original_testcase),
        candidate_seed_provenance: reduction_seed_provenance(testcase),
        focused_alu_chain,
        candidate_artifacts,
        detail,
    };
    fs::write(
        pass_dir.join("fragment_reduction_attempt.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    persist_pass_artifact_index(&pass_dir)?;
    Ok(())
}

fn link_pass_artifact_index_in_report(
    pass_dir: &std::path::Path,
    report_relative_path: &str,
) -> Result<(), DiffAnalysisError> {
    let report_path = pass_dir.join(report_relative_path);
    match report_path.extension().and_then(|extension| extension.to_str()) {
        Some("md") => {
            let mut report = fs::read_to_string(&report_path)?;
            const LINK_MARKER: &str = "<!-- pass-artifact-index-link -->";
            if !report.contains(LINK_MARKER) {
                report.push_str(
                    "\n## Pass artifacts\n\n[artifact_index.json](artifact_index.json)\n\n",
                );
                report.push_str(LINK_MARKER);
                report.push('\n');
                fs::write(report_path, report)?;
            }
        }
        Some("json") => {
            let bytes = fs::read(&report_path)?;
            let mut report: serde_json::Value = serde_json::from_slice(&bytes)?;
            let Some(object) = report.as_object_mut() else {
                return Err(DiffAnalysisError::Report(Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("JSON report {} is not an object", report_relative_path),
                ))));
            };
            object.insert(
                "artifact_index".to_string(),
                serde_json::Value::String("artifact_index.json".to_string()),
            );
            fs::write(report_path, serde_json::to_vec_pretty(&report)?)?;
        }
        _ => {
            return Err(DiffAnalysisError::Report(Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unsupported report type for artifact index link: {report_relative_path}"),
            ))));
        }
    }
    Ok(())
}

fn testcase_instruction_at_phase_index(
    testcase: &GeneratedTestCase,
    phase: HartPhase,
    instruction_index: usize,
) -> Option<String> {
    let mut traceable_index = 0usize;
    for hart in &testcase.harts {
        let sequences = match phase {
            HartPhase::Init => &hart.init,
            HartPhase::Test => &hart.test,
        };
        for sequence in sequences {
            for instruction in sequence
                .pre_instructions
                .iter()
                .chain(std::iter::once(&sequence.instruction))
                .chain(sequence.post_instructions.iter())
            {
                if !riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(
                    &instruction.to_string(),
                ) {
                    continue;
                }
                if traceable_index == instruction_index {
                    return Some(instruction.to_string());
                }
                traceable_index += 1;
            }
        }
    }
    None
}

/// Resolve the logical failure coordinate to the final linked ELF source site
/// for each provider. TEST hart-local indices already include the traceable
/// INIT prefix (see `phase_instruction_locations`), matching the final ELF
/// verifier's per-hart source ordinal. Early failures or incomplete physical
/// manifests remain explicitly unavailable instead of guessing a PC.
fn failure_provider_elf_site(
    pass_dir: &std::path::Path,
    provider: &str,
    site: &FailureLogicalCoordinate,
) -> FailureProviderElfSite {
    let Some(hart_id) = site.hart_id else {
        return FailureProviderElfSite {
            mapping_status: "failure_hart_unavailable",
            hart_id: None,
            source_ordinal: None,
            logical_site_id: None,
            source_instruction: None,
            machine_sites: Vec::new(),
        };
    };
    let Some(source_ordinal) = site.hart_local_instruction_index else {
        return FailureProviderElfSite {
            mapping_status: "failure_instruction_coordinate_unavailable",
            hart_id: Some(hart_id),
            source_ordinal: None,
            logical_site_id: None,
            source_instruction: None,
            machine_sites: Vec::new(),
        };
    };
    let verification_path = pass_dir.join(provider).join("fragment_elf_verification.json");
    let Ok(bytes) = fs::read(verification_path) else {
        return FailureProviderElfSite {
            mapping_status: "final_elf_verification_unavailable",
            hart_id: Some(hart_id),
            source_ordinal: Some(source_ordinal),
            logical_site_id: None,
            source_instruction: None,
            machine_sites: Vec::new(),
        };
    };
    let Ok(report) = serde_json::from_slice::<
        riscv_fuzz_toolchain::FragmentElfVerificationReport,
    >(&bytes)
    else {
        return FailureProviderElfSite {
            mapping_status: "final_elf_verification_unreadable",
            hart_id: Some(hart_id),
            source_ordinal: Some(source_ordinal),
            logical_site_id: None,
            source_instruction: None,
            machine_sites: Vec::new(),
        };
    };
    let mut matches = report.linked_sites.iter().filter(|linked| {
        linked.hart_id == hart_id as usize && linked.source_ordinal == source_ordinal
    });
    let Some(linked) = matches.next() else {
        return FailureProviderElfSite {
            mapping_status: "logical_site_not_present_in_final_elf_manifest",
            hart_id: Some(hart_id),
            source_ordinal: Some(source_ordinal),
            logical_site_id: None,
            source_instruction: None,
            machine_sites: Vec::new(),
        };
    };
    if matches.next().is_some() {
        return FailureProviderElfSite {
            mapping_status: "logical_site_mapping_ambiguous",
            hart_id: Some(hart_id),
            source_ordinal: Some(source_ordinal),
            logical_site_id: None,
            source_instruction: None,
            machine_sites: Vec::new(),
        };
    }
    FailureProviderElfSite {
        mapping_status: "mapped_to_final_elf",
        hart_id: Some(hart_id),
        source_ordinal: Some(source_ordinal),
        logical_site_id: Some(linked.logical_site_id.clone()),
        source_instruction: Some(linked.source_instruction.clone()),
        machine_sites: linked
            .machine_sites
            .iter()
            .map(|machine| FailureElfMachineSite {
                pc: machine.pc,
                encoding: machine.encoding,
                byte_len: machine.byte_len,
                disassembly: machine.disassembly.clone(),
            })
            .collect(),
    }
}

/// Final linked images exist independently of whether a DUT run completed.
/// Attempt to certify their source-to-PC map on the provider-error path too,
/// and always persist an explicit outcome so failure bundles distinguish a
/// missing ELF from an ELF that failed physical-manifest validation.
fn persist_physical_manifest_attempt_after_execution_failure(
    testcase: &GeneratedTestCase,
    impl_order: &[String],
    pass_dir: &std::path::Path,
) -> Result<(), DiffAnalysisError> {
    let has_fragment_plan = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .is_some();
    if !has_fragment_plan {
        return Ok(());
    }

    let validation = crate::fragment_physical::certify_fragment_physical_artifacts(
        testcase,
        impl_order,
        pass_dir,
    );
    let (validation_status, validation_error) = match validation {
        Ok(manifests) if manifests.len() == impl_order.len() => {
            ("certified", None)
        }
        Ok(manifests) => (
            "incomplete",
            Some(format!(
                "physical manifest certification returned {} of {} provider manifests",
                manifests.len(),
                impl_order.len()
            )),
        ),
        Err(error) => ("unavailable_or_rejected", Some(error.to_string())),
    };
    let provider_artifacts = impl_order
        .iter()
        .map(|provider| {
            let prefix = format!("{provider}/");
            let artifacts = [
                "program.elf",
                "program.dump",
                "fragment_elf_verification.json",
                "fragment_physical_manifest.json",
            ]
            .into_iter()
            .filter_map(|name| {
                let relative = format!("{prefix}{name}");
                failure_artifact_reference(pass_dir, &relative).and_then(|reference| {
                    serde_json::to_value(reference)
                        .ok()
                        .map(|value| (name.to_string(), value))
                })
            })
            .collect::<serde_json::Map<_, _>>();
            (provider.clone(), serde_json::Value::Object(artifacts))
        })
        .collect::<serde_json::Map<_, _>>();
    let artifact = serde_json::json!({
        "schema_version": 1,
        "report_type": "physical_manifest_attempt_after_provider_execution_failure",
        "validation_status": validation_status,
        "validation_error": validation_error,
        "provider_artifacts": provider_artifacts,
        "limitation": "physical manifest evidence is reconstructed from linked provider ELF/disassembly and does not imply successful or complete runtime execution"
    });
    fs::write(
        pass_dir.join("fragment_physical_validation_on_failure.json"),
        serde_json::to_vec_pretty(&artifact)?,
    )?;
    Ok(())
}

/// Persist failure-only raw and comparison-projection traces for a sealed
/// fragment divergence, then bind them and the existing reports to the exact
/// pass/testcase identity. A partial streaming trace stays explicitly partial.
fn persist_fragment_failure_context(
    pass_dir: &std::path::Path,
    pass_index: usize,
    testcase: &GeneratedTestCase,
    impl_order: &[String],
    raw_outputs: &HashMap<String, ExecutionOutput>,
    outputs: &HashMap<String, DiffExecutionView>,
    report_path: Option<&std::path::Path>,
    failure_category: &str,
    failure_summary: Option<String>,
    phase: Option<HartPhase>,
    phase_instruction_index: Option<usize>,
    streaming_truncated: bool,
) -> Result<(), DiffAnalysisError> {
    let Some(fragment_plan) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        // Keep an index for non-fragment diff passes too. There is no
        // fragment-specific failure context to write, but the pass directory
        // still contains useful reproduction artifacts.
        persist_pass_artifact_index(pass_dir)?;
        return Ok(());
    };

    // Validation can fail before `run_pass_detailed` writes testcase.json.
    // Keep the exact in-memory input available for those early failure paths.
    let testcase_path = pass_dir.join("testcase.json");
    if !testcase_path.exists() {
        fs::write(&testcase_path, serde_json::to_vec_pretty(testcase)?)?;
    }

    for provider in impl_order {
        fs::create_dir_all(pass_dir.join(provider))?;
        if let Some(raw) = raw_outputs.get(provider) {
            // A complete provider result is retained even when the user did
            // not request routine traces. The raw JSON remains the source of
            // truth; the adapted projection below is a separate derived view.
            let provider_dir = pass_dir.join(provider);
            riscv_fuzz_toolchain::write_raw_execution_output_json(
                raw,
                provider_dir.join("execution_output.json"),
            )
            .map_err(|error| DiffAnalysisError::Report(Box::new(error)))?;
            riscv_fuzz_toolchain::generate_execution_report_json(
                raw,
                provider_dir.join("execution_report.json"),
            )
            .map_err(|error| DiffAnalysisError::Report(Box::new(error)))?;
        }
        if let Some(view) = outputs.get(provider) {
            let adapted = AdaptedFailureTrace {
                schema_version: 1,
                trace_type: "diff_comparison_projection",
                provider,
                comparison_projection: "DiffExecutionView.logical_view",
                logical_instructions: &view.logical_view,
                framework_rows_by_hart: &view.framework_per_hart,
            };
            fs::write(
                pass_dir.join(provider).join("adapted_trace.json"),
                serde_json::to_vec_pretty(&adapted)?,
            )?;
        }
    }

    // Fragment failure capture also persists raw provider output regardless
    // of the routine-output setting. Reflect that exact current-pass source in
    // the archive manifest, but only for hart rows returned by this execution.
    let trace_archive_path = pass_dir.join("execution_trace_archive.json");
    if trace_archive_path.is_file() {
        let mut trace_archive: serde_json::Value =
            serde_json::from_slice(&fs::read(&trace_archive_path)?)?;
        if let Some(traces) = trace_archive
            .get_mut("traces")
            .and_then(serde_json::Value::as_array_mut)
        {
            for trace in traces {
                if trace.get("trace_kind").and_then(serde_json::Value::as_str)
                    != Some("raw_provider_hart_trace")
                {
                    continue;
                }
                let Some(identity) = trace.get("identity") else {
                    continue;
                };
                let Some(provider) = identity
                    .get("provider")
                    .and_then(serde_json::Value::as_str)
                else {
                    continue;
                };
                let Some(hart_id) = identity
                    .get("hart_id")
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|hart| u32::try_from(hart).ok())
                else {
                    continue;
                };
                if !raw_outputs
                    .get(provider)
                    .is_some_and(|output| output.per_hart.contains_key(&hart_id))
                {
                    continue;
                }
                let source_path = format!("{provider}/execution_output.json#/per_hart/{hart_id}");
                if pass_dir.join(format!("{provider}/execution_output.json")).is_file() {
                    trace["source_artifact_path"] = serde_json::Value::String(source_path);
                    trace["source_path_unavailable_reason"] = serde_json::Value::Null;
                }
            }
        }
        fs::write(
            trace_archive_path,
            serde_json::to_vec_pretty(&trace_archive)?,
        )?;
    }

    let locations = match phase {
        Some(HartPhase::Init) => init_instruction_locations(impl_order, testcase)?,
        Some(HartPhase::Test) => test_instruction_locations(impl_order, testcase)?,
        None => Vec::new(),
    };
    let location = phase_instruction_index
        .map(|index| {
            if phase.is_none() {
                return Err(DiffAnalysisError::TestInstructionCountMismatch {
                    details: "failure context has an instruction index but no execution phase"
                        .to_string(),
                });
            }
            locations.get(index).copied().ok_or_else(|| {
                DiffAnalysisError::TestInstructionCountMismatch {
                    details: format!(
                        "failure context references missing {phase:?} instruction {index}"
                    ),
                }
            })
        })
        .transpose()?;
    let owner = if phase == Some(HartPhase::Test) {
        phase_instruction_index.and_then(|index| fragment_bug_site(testcase, index))
    } else {
        None
    };
    let failure_site = FailureLogicalCoordinate {
        phase: phase.map(|phase| match phase {
            HartPhase::Init => "INIT",
            HartPhase::Test => "TEST",
        }),
        logical_instruction_index: phase_instruction_index,
        global_instruction_index: location.map(|location| location.global_index),
        hart_id: location.map(|location| location.hart_id),
        hart_local_instruction_index: location
            .map(|location| location.hart_local_instruction_index),
        instruction: phase
            .zip(phase_instruction_index)
            .and_then(|(phase, index)| testcase_instruction_at_phase_index(testcase, phase, index)),
        fragment_instance_id: owner.map(|site| site.instance_id),
        fragment_instruction_ordinal: owner.map(|site| site.ordinal),
    };
    let provider_coordinates = impl_order
        .iter()
        .map(|provider| FailureProviderCoordinate {
            cpu: provider.clone(),
            phase: failure_site.phase,
            hart_id: failure_site.hart_id,
            logical_instruction_index: failure_site.logical_instruction_index,
            global_instruction_index: failure_site.global_instruction_index,
            hart_local_instruction_index: failure_site.hart_local_instruction_index,
        })
        .collect();
    let provider_elf_sites: BTreeMap<String, FailureProviderElfSite> = impl_order
        .iter()
        .map(|provider| {
            (
                provider.clone(),
                failure_provider_elf_site(pass_dir, provider, &failure_site),
            )
        })
        .collect();
    let mut provider_traces = BTreeMap::new();
    for provider in impl_order {
        let prefix = format!("{provider}/");
        let raw_trace = failure_artifact_reference(
            pass_dir,
            &format!("{prefix}execution_output.json"),
        );
        let adapted_trace =
            failure_artifact_reference(pass_dir, &format!("{prefix}adapted_trace.json"));
        let provider_report_json =
            failure_artifact_reference(pass_dir, &format!("{prefix}execution_report.json"));
        let trace_completeness = if let Some(completeness) =
            archived_provider_trace_completeness(pass_dir, provider)
        {
            completeness
        } else if raw_outputs.contains_key(provider) && streaming_truncated {
            "partial_at_first_streaming_divergence"
        } else if raw_outputs.contains_key(provider) {
            "provider_output_returned_completion_not_asserted_here"
        } else if raw_trace.is_some()
            || adapted_trace.is_some()
            || provider_report_json.is_some()
        {
            "trace_artifact_exists_but_execution_completeness_is_unknown"
        } else {
            "raw_and_adapted_trace_unavailable"
        };
        provider_traces.insert(
            provider.clone(),
            FailureProviderTraceReferences {
                trace_completeness,
                raw_trace,
                adapted_trace,
                provider_report_json,
            },
        );
    }

    let report_relative_path = report_path
        .and_then(|path| path.strip_prefix(pass_dir).ok())
        .map(|path| path.to_string_lossy().replace('\\', "/"))
        .or_else(|| {
            ["fragment_schedule.json", "report_00_summary.md"]
                .into_iter()
                .find(|path| pass_dir.join(path).is_file())
                .map(str::to_owned)
        });
    if let Some(path) = report_relative_path.as_deref() {
        link_pass_artifact_index_in_report(pass_dir, path)?;
    }

    let mut linked_artifacts = Vec::new();
    let reduction_attempt = pass_dir
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.contains("_reduction_attempt_"));
    for relative_path in [
        "testcase.json",
        "pass_identity.json",
        "report_00_summary.md",
        "fragment_schedule.json",
        "strict_fragment_image_binding.json",
        "canonical_final_image.elf",
        "strict_multihart_input_validation.json",
        "record_only_register_comparison.json",
        "comparison_outcome.json",
        "execution_trace_archive.json",
        "seed_provenance.json",
        "runner_stream_progress.json",
        "fragment_physical_validation_on_failure.json",
    ] {
        if let Some(reference) = failure_artifact_reference(pass_dir, relative_path) {
            linked_artifacts.push(reference);
        }
    }
    // A reduction attempt executes a transformed testcase with its own plan,
    // source and provider ELFs. The run-root generation artifacts describe the
    // original input, so linking those beside candidate evidence would falsely
    // imply that they identify the reduced program.
    if !reduction_attempt {
        // Bind the archived replay bytes and their provenance directly to
        // this failure context. The execution-binding report names their
        // semantic role, but a direct checksum prevents the pass record from
        // depending on a separate root index to identify the exact inputs.
        for relative_path in [
            "../replay_execution_binding.json",
            "../replay_input/testcase.json",
            "../replay_input/replay_input_provenance.json",
            "../replay_input/generation_bundle.json",
            "../generation_contract.json",
            "../fragment_plan.json",
            "../generation_summary.json",
            "../generation_bundle.json",
            "../hart_sources.json",
            "../final_manifest.json",
            "../fragment_coverage_feedback_snapshot.json",
        ] {
            if let Some(reference) = failure_artifact_reference(pass_dir, relative_path) {
                linked_artifacts.push(reference);
            }
        }
    }
    for provider in impl_order {
        for name in [
            "execution_output.json",
            "streaming_partial_execution_output.json",
            "streaming_partial_trace_status.json",
            "program.elf",
            "program.dump",
            "fragment_elf_verification.json",
            "fragment_physical_manifest.json",
            "execution_report.json",
            "execution_report.md",
        ] {
            let relative_path = format!("{provider}/{name}");
            if let Some(reference) = failure_artifact_reference(pass_dir, &relative_path) {
                linked_artifacts.push(reference);
            }
        }
    }
    let report = report_relative_path
        .as_deref()
        .and_then(|path| failure_artifact_reference(pass_dir, path));
    if let Some(reference) = report.as_ref() {
        linked_artifacts.push(FailureArtifactReference {
            path: reference.path.clone(),
            fingerprint_algorithm: reference.fingerprint_algorithm,
            fingerprint: reference.fingerprint.clone(),
        });
    }
    let schedule = fragment_plan.coverage_schedule.as_ref();
    let (root_seed, root_seed_source) = if let Some(seed) = schedule.and_then(|s| s.root_seed) {
        (Some(seed), Some("coverage_schedule.root_seed"))
    } else if let Some(seed) = testcase.config.seed {
        (Some(seed), Some("testcase.config.seed"))
    } else {
        (None, None)
    };
    let mut evidence_limitations = if streaming_truncated {
        vec![
            "provider traces end at the first streaming divergence and are not complete executions",
            "the artifact fingerprint is an identity checksum, not a trust or authenticity proof",
        ]
    } else {
        vec!["the artifact fingerprint is an identity checksum, not a trust or authenticity proof"]
    };
    if provider_elf_sites
        .values()
        .any(|site| site.mapping_status != "mapped_to_final_elf")
    {
        evidence_limitations.push(
            "at least one provider failure coordinate could not be resolved uniquely to a final ELF site",
        );
    }
    let artifact = FailureContextArtifact {
        schema_version: 1,
        report_type: "paired_fragment_failure_context",
        failure_category: failure_category.to_string(),
        pass_id: pass_dir
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| format!("pass_{pass_index:03}")),
        failure_summary,
        testcase_artifact: "testcase.json",
        testcase_fingerprint_algorithm: "fnv1a64_over_serde_json_testcase",
        testcase_fingerprint: stable_serde_fingerprint(testcase)?,
        profile_id: schedule.and_then(|schedule| schedule.coverage_profile_id.clone()),
        root_seed,
        root_seed_source,
        fragment_descriptor_seed: fragment_plan.descriptor_seed,
        fragment_instance_ids: fragment_plan
            .fragments
            .iter()
            .map(|fragment| fragment.instance_id)
            .collect(),
        failure_site,
        provider_coordinates,
        provider_elf_sites,
        artifact_index: "artifact_index.json",
        report,
        provider_traces,
        linked_artifacts,
        evidence_limitations,
    };
    fs::write(
        pass_dir.join("failure_context.json"),
        serde_json::to_vec_pretty(&artifact)?,
    )?;
    persist_pass_artifact_index(pass_dir)?;
    Ok(())
}

/// Persist an explicit pass boundary before providers start.
///
/// `pass_001` and later contain a newly reduced testcase and launch fresh provider processes.
/// Keeping that fact in both machine-readable and human-readable artifacts prevents downstream
/// reports from being interpreted as a continuation of `pass_000`'s dynamic execution.
fn persist_pass_execution_identity(
    pass_dir: &std::path::Path,
    pass_index: usize,
    testcase: &GeneratedTestCase,
    reduction_attempt_index: Option<usize>,
) -> Result<(), DiffAnalysisError> {
    fs::create_dir_all(pass_dir)?;
    let pass_id = reduction_attempt_index.map_or_else(
        || format!("pass_{pass_index:03}"),
        |attempt_index| format!("pass_{pass_index:03}_reduction_attempt_{attempt_index:03}"),
    );
    let testcase_fingerprint = stable_serde_fingerprint(testcase)?;
    let report = PassExecutionIdentityReport {
        schema_version: 2,
        pass_index,
        pass_id: pass_id.clone(),
        execution_semantics: "fresh_independent_execution",
        testcase_relation: if pass_index == 0 {
            "initial_testcase"
        } else {
            "new_reduced_testcase_from_previous_pass"
        },
        previous_pass_index: pass_index.checked_sub(1),
        testcase_artifact: "testcase.json",
        testcase_fingerprint_algorithm: "fnv1a64_over_serde_json_testcase",
        testcase_fingerprint,
        test_traceable_instruction_count: testcase.test_traceable_len(),
    };
    fs::write(
        pass_dir.join("pass_identity.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    let previous = report
        .previous_pass_index
        .map(|index| format!("pass_{index:03}"))
        .unwrap_or_else(|| "none (initial testcase)".to_string());
    fs::write(
        pass_dir.join("pass_identity.md"),
        format!(
            "# Diff pass execution identity\n\n\
- Pass: `{pass_id}`\n\
- Execution semantics: `fresh_independent_execution`\n\
- Testcase relation: `{}`\n\
- Previous pass: `{previous}`\n\
- Testcase artifact: `testcase.json`\n\
- Testcase fingerprint: `{}` (`{}`)\n\
- Traceable test instructions: {}\n\n\
This pass launches a new provider execution for its own testcase. It does not continue, append to, or reuse the dynamic execution of the previous pass.\n",
            report.testcase_relation,
            report.testcase_fingerprint,
            report.testcase_fingerprint_algorithm,
            report.test_traceable_instruction_count,
        ),
    )?;
    Ok(())
}

/// Find the strict first reportable divergence in logical testcase order.
///
/// Exception trigger, exception cause, and write effects share one frontier.  In particular,
/// detecting a cause mismatch returns immediately without evaluating writes at that location or
/// any later location.  A streaming frontier is only an upper bound: streaming comparison does
/// not classify differing exception causes, so an earlier cause mismatch can otherwise be hidden
/// by a later write mismatch that stopped provider execution.
fn detect_strict_first_test_divergence(
    impl_order: &[String],
    testcase: &GeneratedTestCase,
    outputs: &HashMap<String, DiffExecutionView>,
    streaming_frontier: Option<PhaseInstructionLocation>,
) -> Result<Option<StrictTestDivergence>, DiffAnalysisError> {
    let frontier_index = streaming_frontier.map(|location| location.phase_index);
    for location in test_instruction_locations(impl_order, testcase)? {
        if frontier_index.is_some_and(|frontier| location.phase_index > frontier) {
            break;
        }

        let exceptions =
            detect_unique_exceptions_at_location(impl_order, testcase, outputs, location)?;
        if let Some(difference) = exceptions.trigger_mismatches.into_iter().next() {
            return Ok(Some(StrictTestDivergence::ExceptionTrigger(difference)));
        }
        if let Some(difference) = exceptions.cause_mismatches.into_iter().next() {
            return Ok(Some(StrictTestDivergence::ExceptionCause(difference)));
        }
        if let Some(difference) = super::detection::detect_first_unique_writes_at_location(
            impl_order, testcase, outputs, location,
        )?
        .into_iter()
        .next()
        {
            return Ok(Some(StrictTestDivergence::Write(difference)));
        }
    }

    Ok(None)
}

fn streaming_divergence_phase(
    testcase: &GeneratedTestCase,
    divergence: Option<super::streaming_execution::StreamDivergencePoint>,
) -> Result<Option<StreamingDivergencePhase>, DiffAnalysisError> {
    let Some(divergence) = divergence else {
        return Ok(None);
    };
    if let Some(location) = phase_instruction_location_by_hart_local(
        testcase,
        HartPhase::Test,
        divergence.hart_id,
        divergence.local_index,
    ) {
        return Ok(Some(StreamingDivergencePhase::Test(location)));
    }
    if let Some(location) = phase_instruction_location_by_hart_local(
        testcase,
        HartPhase::Init,
        divergence.hart_id,
        divergence.local_index,
    ) {
        return Ok(Some(StreamingDivergencePhase::Init(location)));
    }
    Err(DiffAnalysisError::TestInstructionCountMismatch {
        details: format!(
            "streaming divergence points at missing testcase instruction hart {} local {}",
            divergence.hart_id, divergence.local_index
        ),
    })
}

fn initialization_mismatch_error(mismatch: &InitializationMismatchData) -> DiffAnalysisError {
    let marker = classify_initialization_mismatch(mismatch);
    DiffAnalysisError::InitializationMismatch {
        instruction_index: mismatch.instruction_index,
        details: format!(
            "[BUGCAT:{}][BUGFP:{}] {}",
            marker.tag, marker.fingerprint, mismatch.reason
        ),
    }
}

fn exception_difference_contains_code(diff: &ExceptionDifference, code: u64) -> bool {
    diff.per_impl
        .values()
        .any(|causes| causes.iter().any(|cause| cause.code == code))
}

fn initialization_exception_mismatch(
    difference: ExceptionDifference,
    kind: &'static str,
) -> InitializationMismatchData {
    let causes = difference
        .per_impl
        .iter()
        .map(|(impl_ref, causes)| {
            let codes = causes
                .iter()
                .map(|cause| format!("0x{:x}", cause.code))
                .collect::<Vec<_>>()
                .join(",");
            format!("{impl_ref}=[{codes}]")
        })
        .collect::<Vec<_>>()
        .join("; ");
    InitializationMismatchData {
        instruction_index: difference.test_index,
        reason: format!(
            "初始化阶段异常{kind}不一致（global {}）：{causes}",
            difference.global_index
        ),
        per_impl_registers: BTreeMap::new(),
        per_impl_memory: BTreeMap::new(),
    }
}

/// Detect the first initialization divergence with the same trigger → cause → write ordering
/// used for testcase instructions.
fn detect_strict_first_init_divergence(
    impl_order: &[String],
    testcase: &GeneratedTestCase,
    outputs: &HashMap<String, DiffExecutionView>,
    streaming_frontier: Option<PhaseInstructionLocation>,
) -> Result<Option<InitializationMismatchData>, DiffAnalysisError> {
    let frontier_index = streaming_frontier.map(|location| location.phase_index);
    for location in init_instruction_locations(impl_order, testcase)? {
        if frontier_index.is_some_and(|frontier| location.phase_index > frontier) {
            break;
        }
        let exceptions =
            detect_unique_exceptions_at_location(impl_order, testcase, outputs, location)?;
        if let Some(difference) = exceptions.trigger_mismatches.into_iter().next() {
            return Ok(Some(initialization_exception_mismatch(
                difference,
                "触发状态",
            )));
        }
        if let Some(difference) = exceptions.cause_mismatches.into_iter().next() {
            return Ok(Some(initialization_exception_mismatch(difference, "原因")));
        }
        if let Err(mismatch) =
            verify_initialization_at_location(impl_order, testcase, outputs, location)
        {
            return Ok(Some(mismatch));
        }
    }
    Ok(None)
}

fn persist_initialization_failure(
    config: &DiffAnalysisConfig,
    impl_order: &[String],
    testcase: &GeneratedTestCase,
    summary_path: &std::path::Path,
    outputs: &HashMap<String, DiffExecutionView>,
    timings: &HashMap<String, std::time::Duration>,
    mismatch: &InitializationMismatchData,
) -> Result<(), DiffAnalysisError> {
    let dedup_outcome = record_initialization_mismatch(
        &config.dedup,
        &config.run_root,
        summary_path,
        mismatch,
        impl_order,
        testcase,
    )?;
    write_execution_state_report(
        summary_path,
        testcase,
        outputs,
        impl_order,
        Some(timings),
        Some(ExecutionSummaryInitialization::Failed {
            mismatch,
            dedup_outcome: dedup_outcome.as_ref(),
        }),
    )?;
    Ok(())
}

fn verify_and_write_pass_summary(
    config: &DiffAnalysisConfig,
    impl_order: &[String],
    testcase: &GeneratedTestCase,
    pass_dir: &std::path::Path,
    pass_index: usize,
    raw_outputs: &HashMap<String, ExecutionOutput>,
    outputs: &HashMap<String, DiffExecutionView>,
    timings: &HashMap<String, std::time::Duration>,
    streaming_divergence: Option<StreamingDivergencePhase>,
) -> Result<(), DiffAnalysisError> {
    let summary_path = pass_summary_path(pass_dir);
    let streaming_init_frontier = match streaming_divergence {
        Some(StreamingDivergencePhase::Init(location)) => Some(location),
        _ => None,
    };
    if let Some(mismatch) =
        detect_strict_first_init_divergence(impl_order, testcase, outputs, streaming_init_frontier)?
    {
        persist_initialization_failure(
            config,
            impl_order,
            testcase,
            &summary_path,
            outputs,
            timings,
            &mismatch,
        )?;
        persist_fragment_failure_context(
            pass_dir,
            pass_index,
            testcase,
            impl_order,
            raw_outputs,
            outputs,
            Some(&summary_path),
            "initialization_mismatch",
            Some(initialization_mismatch_error(&mismatch).to_string()),
            Some(HartPhase::Init),
            Some(mismatch.instruction_index),
            streaming_divergence.is_some(),
        )?;
        return Err(initialization_mismatch_error(&mismatch));
    }
    if streaming_init_frontier.is_some() {
        // Streaming snapshots may temporarily disagree while one provider has
        // not yet delivered a late initialization row.  The complete outputs
        // are authoritative; if they verify, the early hint is stale rather
        // than a reason to panic or fail the completed execution.
    }

    // A streaming divergence trims each provider snapshot at the first
    // reportable frontier. Compare the initialization prefix normally; no
    // protocol-specific completion oracle is needed for either partial or
    // complete output comparison.
    let init_summary = match if streaming_divergence.is_some() {
        verify_initialization_at_streaming_frontier(impl_order, testcase, outputs)
    } else {
        verify_initialization(impl_order, testcase, outputs)
    } {
        Ok(summary) => summary,
        Err(mismatch) => {
            persist_initialization_failure(
                config,
                impl_order,
                testcase,
                &summary_path,
                outputs,
                timings,
                &mismatch,
            )?;
            persist_fragment_failure_context(
                pass_dir,
                pass_index,
                testcase,
                impl_order,
                raw_outputs,
                outputs,
                Some(&summary_path),
                "initialization_mismatch",
                Some(initialization_mismatch_error(&mismatch).to_string()),
                Some(HartPhase::Init),
                Some(mismatch.instruction_index),
                streaming_divergence.is_some(),
            )?;
            return Err(initialization_mismatch_error(&mismatch));
        }
    };

    write_execution_state_report(
        &summary_path,
        testcase,
        outputs,
        impl_order,
        Some(timings),
        Some(ExecutionSummaryInitialization::Verified(&init_summary)),
    )?;

    Ok(())
}

async fn run_checked_diff_pass(
    testcase: &GeneratedTestCase,
    impl_order: &[String],
    config: &DiffAnalysisConfig,
    pass_index: usize,
    strict_multihart_input: bool,
    reduction_attempt_index: Option<usize>,
) -> Result<CheckedPass, DiffAnalysisError> {
    let pass_dir = reduction_attempt_index.map_or_else(
        || pass_directory(&config.run_root, pass_index),
        |attempt_index| {
            config.run_root.join(format!(
                "pass_{pass_index:03}_reduction_attempt_{attempt_index:03}"
            ))
        },
    );
    clear_partial_streaming_trace_artifacts(&pass_dir, impl_order)?;
    persist_pass_execution_identity(&pass_dir, pass_index, testcase, reduction_attempt_index)?;
    persist_pass_testcase(testcase, &pass_dir)?;
    persist_unavailable_execution_trace_archive(
        &pass_dir,
        testcase,
        impl_order,
        "validation and provider execution have not completed",
    )?;
    let mut fragment_schedule = testcase_fragment_schedule(testcase);
    if let Some(schedule) = fragment_schedule.as_mut() {
        schedule.reason = Some("execution has not started".to_string());
        persist_fragment_schedule_execution_report(&pass_dir, impl_order, schedule, None, None)?;
    }
    if strict_multihart_input {
        if let Err(error) =
            riscv_fuzz_testcase_engine::impls::validate_multihart_provider_input(testcase, impl_order)
        {
            let error = DiffAnalysisError::TestcaseGeneration(error);
            persist_fragment_failure_context(
                &pass_dir,
                pass_index,
                testcase,
                impl_order,
                &HashMap::new(),
                &HashMap::new(),
                None,
                "multihart_input_validation",
                Some(error.to_string()),
                None,
                None,
                false,
            )?;
            return Err(error);
        }
        persist_strict_multihart_input_validation(
            &config.run_root,
            &pass_dir,
            testcase,
            impl_order,
        )?;
    }
    let pass_execution = run_pass_detailed(
        testcase,
        impl_order,
        &pass_dir,
        config.coverage_mode,
        config.emit_execution_output_json,
        config.emit_execution_report_md,
        strict_multihart_input,
    )
    .await;
    let pass_execution = match pass_execution {
        Ok(pass_execution) => {
            if let Some(schedule) = fragment_schedule.as_mut() {
                // A pass may return successful partial outputs after the
                // streaming comparator has cancelled providers at the first
                // divergence. Defer a positive completion result until the
                // fragment runtime contract confirms all required sites.
                schedule.normal_completed = None;
                schedule.reason = Some(
                    "providers returned execution outputs; normal completion is pending terminal and fragment evidence"
                        .to_string(),
                );
                persist_fragment_schedule_execution_report(
                    &pass_dir, impl_order, schedule, None, None,
                )?;
            }
            pass_execution
        }
        Err(error) => {
            if let Some(schedule) = fragment_schedule.as_mut() {
                schedule.normal_completed = Some(false);
                schedule.fully_observed = Some(false);
                schedule.reason = Some(format!("provider execution did not complete: {error}"));
                persist_fragment_schedule_execution_report(
                    &pass_dir,
                    impl_order,
                    schedule,
                    None,
                    Some(&error),
                )?;
            }
            persist_physical_manifest_attempt_after_execution_failure(
                testcase,
                impl_order,
                &pass_dir,
            )?;
            persist_fragment_failure_context(
                &pass_dir,
                pass_index,
                testcase,
                impl_order,
                &HashMap::new(),
                &HashMap::new(),
                None,
                "provider_execution",
                Some(error.to_string()),
                None,
                None,
                false,
            )?;
            return Err(error);
        }
    };
    // Retain the complete linked program, including sites an early divergence
    // did not execute. Strict fragment streaming has comparison cancellation
    // disabled, so this certification sees every provider's completed image.
    // Certification uses ELF/disassembly, never DUT writes.
    let fragment_physical = if let Some(manifests) = pass_execution.physical_manifests.clone() {
        manifests
    } else {
        match crate::fragment_physical::certify_fragment_physical_artifacts(
            testcase,
            impl_order,
            &pass_dir,
        ) {
            Ok(manifests) => manifests,
            Err(error) => {
                if let Some(schedule) = fragment_schedule.as_mut() {
                    schedule.emitted = Some(false);
                    schedule.normal_completed = Some(false);
                    schedule.fully_observed = Some(false);
                    schedule.reason = Some(format!(
                        "linked fragment physical validation failed: {error}"
                    ));
                    persist_fragment_schedule_execution_report(
                        &pass_dir,
                        impl_order,
                        schedule,
                        None,
                        Some(&error),
                    )?;
                }
                persist_fragment_failure_context(
                    &pass_dir,
                    pass_index,
                    testcase,
                    impl_order,
                    &pass_execution.raw_outputs,
                    &pass_execution.outputs,
                    None,
                    "fragment_physical_validation",
                    Some(error.to_string()),
                    None,
                    None,
                    pass_execution.first_divergence.is_some(),
                )?;
                return Err(error);
            }
        }
    };
    let strict_fragment_route = strict_multihart_input
        && testcase
            .multihart_sequence_plan
            .as_ref()
            .and_then(|plan| plan.fragment_plan.as_ref())
            .is_some();
    if strict_fragment_route
        && impl_order.len() > 1
        && pass_execution.physical_manifests.is_none()
    {
        if let Err(error) = crate::fragment_physical::certify_strict_fragment_image_binding(
            testcase,
            impl_order,
            &pass_dir,
            &fragment_physical,
        ) {
            if let Some(schedule) = fragment_schedule.as_mut() {
                schedule.emitted = Some(true);
                schedule.compared = None;
                schedule.comparison_match = None;
                schedule.reason = Some(format!(
                    "strict comparison was withheld because provider final-image identity is unknown or mismatched: {error}"
                ));
                persist_fragment_schedule_execution_report(
                    &pass_dir,
                    impl_order,
                    schedule,
                    None,
                    Some(&error),
                )?;
            }
            persist_fragment_failure_context(
                &pass_dir,
                pass_index,
                testcase,
                impl_order,
                &pass_execution.raw_outputs,
                &pass_execution.outputs,
                None,
                "strict_fragment_image_identity",
                Some(error.to_string()),
                None,
                None,
                false,
            )?;
            return Err(error);
        }
    }
    persist_record_only_register_comparison_report_advisory(
        &config.run_root,
        &pass_dir,
        testcase,
        impl_order,
        &pass_execution.raw_outputs,
    );
    if let Some(schedule) = fragment_schedule.as_mut() {
        schedule.emitted = Some(true);
        schedule.reason = Some(
            "linked instructions were mapped to the persisted fragment source manifest; runtime trace evidence is pending"
                .to_string(),
        );
        persist_fragment_schedule_execution_report(&pass_dir, impl_order, schedule, None, None)?;
    }
    let execution_had_streaming_divergence = pass_execution.first_divergence.is_some();
    let streaming_divergence =
        streaming_divergence_phase(testcase, pass_execution.first_divergence)?;
    let mut fragment_runtime = None;
    if streaming_divergence.is_none() && !execution_had_streaming_divergence {
        let runtime_result = crate::fragment_runtime::validate_fragment_poll_runtime(
            testcase,
            impl_order,
            &pass_execution.raw_outputs,
            &pass_dir,
            &fragment_physical,
        );
        match runtime_result {
            Ok(Some(report)) => {
                let complete = report.providers.len() == impl_order.len()
                    && report.providers.values().all(|provider| provider.complete);
                if let Some(schedule) = fragment_schedule.as_mut() {
                    schedule.normal_completed = Some(complete);
                    // This is target-specific evidence only when the runtime
                    // validator bound the scheduled opcode to its exact
                    // Scene/Slot source sites and every provider/hart exposed
                    // their retirement outcome. Relation endpoint evidence
                    // is reported separately. Same-hart ordinary GPR flows
                    // can be inferred from final linked operands and complete
                    // retirement; peer-memory read-from remains unavailable.
                    schedule.retired = report.scheduled_opcode_target_retired;
                    schedule.fully_observed = Some(complete);
                    let interaction_target = schedule.target_id.starts_with("relation:")
                        || matches!(
                            schedule.target_id.as_str(),
                            "interaction:peer_roundtrip" | "interaction:b4_peer_roundtrip"
                        );
                    let completion_summary = schedule_completion_summary(schedule, Some(&report));
                    schedule.reason = Some(if interaction_target {
                        if !complete {
                            format!(
                                "{completion_summary}; sealed fragment runtime report is incomplete"
                            )
                        } else {
                            format!(
                                "{completion_summary}; sealed fragment protocol completed; {}",
                                scheduled_interaction_evidence_summary(
                                    report.scheduled_interaction_retirement.as_ref()
                                )
                            )
                        }
                    } else {
                        match (complete, schedule.retired) {
                            (true, Some(true)) => format!(
                                "{completion_summary}; exact scheduled opcode retired normally on both harts for every provider"
                            ),
                            (true, Some(false)) => format!(
                                "{completion_summary}; complete trace evidence showed that at least one provider/hart did not normally retire a focused opcode candidate"
                            ),
                            (true, None) => format!(
                                "{completion_summary}; exact scheduled-target retirement is unknown because this target kind or its identity/trace evidence is not fully bound"
                            ),
                            (false, _) => format!(
                                "{completion_summary}; sealed fragment runtime report is incomplete"
                            ),
                        }
                    });
                    persist_fragment_schedule_execution_report(
                        &pass_dir,
                        impl_order,
                        schedule,
                        Some(&report),
                        None,
                    )?;
                }
                fragment_runtime = Some(report.clone());
                if !complete {
                    let incomplete = report
                        .providers
                        .iter()
                        .filter(|(_, provider)| !provider.complete)
                        .flat_map(|(provider, evidence)| {
                            evidence.harts.iter().map(move |(hart, evidence)| {
                                let polls = evidence
                                    .poll_retirements
                                    .iter()
                                    .map(|(site, poll)| {
                                        (*site, poll.load_distinct_pcs, poll.retirements)
                                    })
                                    .collect::<Vec<_>>();
                                format!(
                                    "{provider} hart {hart}: expected={}, observed={}, missing={:?}, missing_writes={:?}, trapped={:?}, random_skipped={:?}, expanded={:?}, polls={polls:?}",
                                    evidence.expected_test_sites,
                                    evidence.observed_test_rows,
                                    evidence.missing_sites,
                                    evidence.missing_write_sites,
                                    evidence.trapped_sites,
                                    evidence.skipped_random_sites,
                                    evidence.expanded_sites
                                )
                            })
                        })
                        .collect::<Vec<_>>()
                        .join("; ");
                    let error = DiffAnalysisError::ComparisonEvidence {
                        details: format!(
                            "{}: incomplete sealed execution cannot be a clean match: {incomplete}",
                            crate::fragment_runtime::FRAGMENT_POLL_PROTOCOL_FAULT
                        ),
                    };
                    persist_fragment_failure_context(
                        &pass_dir,
                        pass_index,
                        testcase,
                        impl_order,
                        &pass_execution.raw_outputs,
                        &pass_execution.outputs,
                        None,
                        "fragment_runtime_incomplete",
                        Some(error.to_string()),
                        None,
                        None,
                        false,
                    )?;
                    return Err(error);
                }
            }
            Ok(None) => {
                if let Some(schedule) = fragment_schedule.as_mut() {
                    schedule.reason = Some(
                        "fragment runtime validator returned no paired-fragment evidence"
                            .to_string(),
                    );
                    persist_fragment_schedule_execution_report(
                        &pass_dir, impl_order, schedule, None, None,
                    )?;
                }
            }
            Err(error) => {
                if let Some(schedule) = fragment_schedule.as_mut() {
                    schedule.normal_completed = Some(false);
                    schedule.fully_observed = Some(false);
                    schedule.reason = Some(format!("fragment runtime validation failed: {error}"));
                    persist_fragment_schedule_execution_report(
                        &pass_dir,
                        impl_order,
                        schedule,
                        None,
                        Some(&error),
                    )?;
                }
                persist_fragment_failure_context(
                    &pass_dir,
                    pass_index,
                    testcase,
                    impl_order,
                    &pass_execution.raw_outputs,
                    &pass_execution.outputs,
                    None,
                    "fragment_runtime_validation",
                    Some(error.to_string()),
                    None,
                    None,
                    false,
                )?;
                return Err(error);
            }
        }
    } else if let Some(schedule) = fragment_schedule.as_mut() {
        schedule.normal_completed = Some(false);
        schedule.fully_observed = Some(false);
        schedule.reason = Some(
            "streaming divergence truncated this pass before complete fragment runtime observation"
                .to_string(),
        );
        persist_fragment_schedule_execution_report(&pass_dir, impl_order, schedule, None, None)?;
    }
    verify_and_write_pass_summary(
        config,
        impl_order,
        testcase,
        &pass_dir,
        pass_index,
        &pass_execution.raw_outputs,
        &pass_execution.outputs,
        &pass_execution.timings,
        streaming_divergence,
    )?;

    // This is the completed checked-pass snapshot. The outer diff loop may
    // later add comparison or reducer artifacts, so it refreshes the index at
    // each final pass boundary as well.
    persist_pass_artifact_index(&pass_dir)?;

    Ok(CheckedPass {
        pass_dir,
        outputs: pass_execution.outputs,
        raw_outputs: pass_execution.raw_outputs,
        streaming_divergence,
        fragment_runtime,
        fragment_schedule,
    })
}

/// Verify that all selected cores agree on the effects of the testcase initialization
/// prefix.
///
/// The returned value is the number of traceable initialization instructions that were checked.
/// Any mismatch is surfaced as a strict `InitializationMismatch` error with a stable diff marker.
pub fn verify_initialization_consistency(
    impl_order: &[String],
    testcase: &GeneratedTestCase,
    outputs: &HashMap<String, ExecutionOutput>,
) -> Result<usize, DiffAnalysisError> {
    let mut views = HashMap::new();
    for impl_ref in impl_order {
        let output =
            outputs
                .get(impl_ref)
                .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                    core_id: impl_ref.clone(),
                })?;
        let mem_range = testcase.mem_range.get(impl_ref).copied().ok_or_else(|| {
            DiffAnalysisError::MissingInstructions {
                core_id: impl_ref.clone(),
            }
        })?;
        let per_hart_typed = testcase
            .combined_typed_sequences_per_hart_of(impl_ref)
            .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                core_id: impl_ref.clone(),
            })?;
        let comparison_environment =
            build_execution_comparison_environment(testcase, impl_ref, output)
                .map_err(|err| DiffAnalysisError::Execution(Box::new(err)))?;
        let view = build_diff_execution_view_with_weak_fallback_and_comparison_environment(
            output.clone(),
            mem_range,
            &comparison_environment,
            &per_hart_typed,
        )
        .map_err(|err| DiffAnalysisError::Execution(Box::new(err)))?;
        views.insert(impl_ref.clone(), view);
    }

    match verify_initialization(impl_order, testcase, &views) {
        Ok(summary) => Ok(summary.init_instruction_count),
        Err(mismatch) => Err(initialization_mismatch_error(&mismatch)),
    }
}

fn apply_execution_extensions_override(
    testcase: &mut GeneratedTestCase,
    execution_extensions_override: Option<&IsaExtensions>,
) {
    if let Some(extensions) = execution_extensions_override {
        testcase.extensions = extensions.clone();
    }
}

/// Resolve the contract for the ordinary diff runner.
///
/// The config/CLI crate applies the same rule before constructing
/// [`DiffAnalysisConfig`], but this crate also exposes the runner as a public
/// library API. An explicit portable policy controls testcase generation;
/// comparison still uses the generated testcase's normalized provider
/// outputs, without checking an instruction-result prediction.
fn effective_ordinary_diff_contract(
    testcase: &TestCaseConfig,
    configured_policy: DifferentialGenerationPolicy,
    configured_mode: DifferentialRunMode,
    configured_oracle: Option<DifferentialComparisonOracle>,
) -> (
    DifferentialGenerationPolicy,
    DifferentialRunMode,
    Option<DifferentialComparisonOracle>,
) {
    riscv_fuzz_testcase_engine::effective_multihart_contract(
        testcase,
        configured_policy,
        configured_mode,
        configured_oracle,
    )
}

/// Every multi-hart input is validated as a strict unique-output input.
///
/// The generation route only admits protocol templates whose complete
/// normalized comparison projection has one architecturally specified result,
/// so the strict structural validation is a property of the input, not of the
/// policy triple that happened to select the run.  Letting a policy value skip
/// the validation would let an unvalidated multi-hart input be compared and
/// reported as a CPU difference.
fn is_strict_multihart_input(testcase: &GeneratedTestCase) -> bool {
    testcase.config.is_multihart()
}

pub fn fragment_coverage_profile_id(
    core_ids: &[String],
    config: &TestCaseConfig,
    extensions: &IsaExtensions,
    atomic_pma: &riscv_fuzz_testcase_engine::atomic_pma::ExactAtomicPmaEligibility,
    provider_contract: &riscv_fuzz_testcase_engine::fragment_provider::FragmentProviderContract,
) -> Result<String, serde_json::Error> {
    let mut providers = core_ids.to_vec();
    providers.sort();
    let mut extension_names = match extensions {
        IsaExtensions::Rv32(values) => {
            riscv_instruction::march_util::expand_enabled_rv32_extension_names(values)
        }
        IsaExtensions::Rv64(values) => {
            riscv_instruction::march_util::expand_enabled_rv64_extension_names(values)
        }
    }
    .into_iter()
    .map(|name| name.to_ascii_lowercase())
    .collect::<Vec<_>>();
    extension_names.sort();
    extension_names.dedup();
    let mut profile_config = config.clone();
    // Per-case seed is the replay anchor, not part of a provider capability
    // profile; keeping it out lets adjacent deterministic seeds share real
    // execution feedback.
    profile_config.seed = None;

    // Keep feedback isolated by provider pair, XLEN, the exact final extension
    // intersection, provider-bound execution facts (including FP, Vector, and
    // system-environment availability), and atomic facts that affect the
    // request's target domain. The provider contract uses ordered maps and
    // normalized common facts, so the canonical JSON string is deterministic.
    serde_json::to_string(&serde_json::json!({
        "schema_version": 2,
        "providers": providers,
        "isa_base": config.isa_base.as_ref(),
        "extensions": extension_names,
        "testcase_config": profile_config,
        "fragment_provider_contract": provider_contract,
        "atomic_pma": {
            "enabled": atomic_pma.enabled,
            "widths_bytes": atomic_pma.widths_bytes,
            "supports_lrsc": atomic_pma.supports_lrsc,
            "supports_cas": atomic_pma.supports_cas,
        },
    }))
}

fn fragment_feedback_root(
    config: &DiffAnalysisConfig,
    stateful_profile: bool,
) -> Result<std::path::PathBuf, DiffAnalysisError> {
    if stateful_profile {
        fragment_coverage_state_root().map_err(|error| {
            DiffAnalysisError::Report(Box::new(std::io::Error::other(format!(
                "failed to resolve stable paired-fragment state root: {error}"
            ))))
        })
    } else {
        // Legacy/non-multihart paths do not depend on the durable scheduler
        // store and retain their output-local behavior.
        Ok(config.run_root.clone())
    }
}

/// Materialize one testcase for the selected providers.
///
/// Multi-hart inputs carry the provider platform facts derived from the same
/// declarations the coverage manifest reads, so generation never falls back to
/// an "unrestricted" assumption about device mapping or atomic PMA support.
fn generate_and_validate_testcase_with_retry(
    core_ids: &[String],
    config: &DiffAnalysisConfig,
    generation_extensions: Option<&IsaExtensions>,
    exact_shared_coverage_slot: Option<u64>,
    atomic_pma_eligibility: riscv_fuzz_testcase_engine::atomic_pma::ExactAtomicPmaEligibility,
    fragment_coverage_snapshot: &riscv_instruction::fragments::FragmentCoverageSnapshot,
    scheduler_state: Option<&mut riscv_instruction::fragments::FragmentCoverageSchedulerState>,
) -> Result<GeneratedTestCase, DiffAnalysisError> {
    let generated = if config.testcase_config.is_multihart() {
        let extensions = match generation_extensions {
            Some(extensions) => extensions.clone(),
            None => {
                // Multi-hart fragments are admitted from provider capabilities
                // and their observation contracts. Keep supported extensions
                // such as F/D available even when the ordinary random-workload
                // float selector is None; fragment binding decides whether a
                // complete, comparable extended-state scenario is usable.
                riscv_fuzz_plugin_manager::PluginManager::global()
                    .extensions_for_impls(core_ids, config.testcase_config.isa_base)
            }
        };
        match scheduler_state {
            Some(state) => riscv_fuzz_testcase_engine::impls::generate_protocol_multihart_testcase_with_extensions_and_coverage_snapshot_and_scheduler_state(
                core_ids,
                config.testcase_config.clone(),
                extensions,
                // The exact shared-coverage ledger schedules a concrete
                // request-derived shape/opcode/relation slot. Pass that slot
                // through so the generated fragment matches the family the
                // ledger records; otherwise the persisted feedback scheduler
                // can select a different target and make the ledger's schedule
                // label misleading.
                exact_shared_coverage_slot,
                atomic_pma_eligibility,
                fragment_coverage_snapshot,
                Some(state),
            )?,
            None => riscv_fuzz_testcase_engine::impls::generate_protocol_multihart_testcase_with_extensions_and_coverage_snapshot(
                core_ids,
                config.testcase_config.clone(),
                extensions,
                exact_shared_coverage_slot,
                atomic_pma_eligibility,
                fragment_coverage_snapshot,
            )?,
        }
    } else {
        match generation_extensions {
            Some(extensions) => {
                riscv_fuzz_testcase_engine::impls::generate_random_testcase_with_extensions_for_policy_and_coverage_slot_and_atomic_pma(
                    core_ids,
                    config.testcase_config.clone(),
                    extensions.clone(),
                    Some(config.generation_policy),
                    exact_shared_coverage_slot,
                    atomic_pma_eligibility,
                )
            }
            None => {
                riscv_fuzz_testcase_engine::impls::generate_random_testcase_for_policy_with_coverage_slot_and_atomic_pma(
                    core_ids,
                    config.testcase_config.clone(),
                    config.generation_policy,
                    exact_shared_coverage_slot,
                    atomic_pma_eligibility,
                )
            }
        }?
    };
    if generated.config.is_multihart() {
        riscv_fuzz_testcase_engine::impls::validate_multihart_provider_input(&generated, core_ids)?;
    }
    Ok(generated)
}

/// Generate the initial testcase and persist failed focused-fragment attempts
/// before returning the original generation error. Keeping the synchronous
/// persistence work out of the async runner's state also avoids carrying
/// non-Send diagnostic error values across its later execution await.
fn generate_and_validate_testcase_with_feedback(
    core_ids: &[String],
    config: &DiffAnalysisConfig,
    generation_extensions: Option<&IsaExtensions>,
    exact_shared_coverage_slot: Option<u64>,
    atomic_pma_eligibility: riscv_fuzz_testcase_engine::atomic_pma::ExactAtomicPmaEligibility,
    fragment_coverage_snapshot: &riscv_instruction::fragments::FragmentCoverageSnapshot,
    scheduler_state: Option<&mut riscv_instruction::fragments::FragmentCoverageSchedulerState>,
    feedback_root: &std::path::Path,
    profile_id: Option<&str>,
    scheduler_file_guard: Option<&FragmentCoverageSchedulerStateFileLock>,
) -> Result<GeneratedTestCase, DiffAnalysisError> {
    let error = match generate_and_validate_testcase_with_retry(
        core_ids,
        config,
        generation_extensions,
        exact_shared_coverage_slot,
        atomic_pma_eligibility,
        fragment_coverage_snapshot,
        scheduler_state,
    ) {
        Ok(generated) => return Ok(generated),
        Err(error) => error,
    };

    if let (
        Some(profile_id),
        DiffAnalysisError::TestcaseGeneration(
            GenerationError::FragmentTargetConstructionFailures { failures },
        ),
    ) = (profile_id, &error)
    {
        let scheduler_file_guard = scheduler_file_guard.ok_or_else(|| {
            DiffAnalysisError::Report(Box::new(std::io::Error::other(
                "cannot persist paired-fragment generation feedback without the provider-profile lock",
            )))
        })?;
        let case_label = config
            .run_root
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "generation_failure".to_string());
        let case_id = crate::fragment_coverage_feedback::with_run_root_identity(
            &config.run_root,
            &case_label,
        );
        for failure in failures {
            persist_generation_failure_event(
                feedback_root,
                profile_id,
                &case_id,
                failure,
                scheduler_file_guard,
            )
            .map_err(|persist_error| {
                DiffAnalysisError::Report(Box::new(std::io::Error::other(format!(
                    "failed to persist paired-fragment construction failure: {persist_error}"
                ))))
            })?;
        }
        let updated_feedback = load_feedback(feedback_root, profile_id, scheduler_file_guard)
            .map_err(|load_error| {
                DiffAnalysisError::Report(Box::new(std::io::Error::other(format!(
                    "failed to reload paired-fragment feedback after construction failure: {load_error}"
                ))))
            })?;
        persist_fragment_coverage_feedback_snapshot(
            &config.run_root,
            profile_id,
            &updated_feedback,
        )?;
    }
    Err(error)
}

pub(crate) fn prepare_exception_reduction(
    testcase: &GeneratedTestCase,
    target_index: usize,
    max_reduction_rounds: Option<usize>,
) -> (GeneratedTestCase, usize) {
    if max_reduction_rounds == Some(0) {
        return (testcase.clone(), 0);
    }
    // A sealed fragment program has no generic removable instruction spans.
    // The caller first proposes a whole paired-instance edit using the
    // persisted `instance_id` of the owner; the transactional fragment
    // reducer may later try validated BODY-budget recomposition.
    if testcase
        .multihart_sequence_plan
        .as_ref()
        .is_some_and(|plan| plan.fragment_plan.is_some())
    {
        let Some(site) = fragment_bug_site(testcase, target_index) else {
            return (testcase.clone(), 0);
        };
        return prepare_fragment_instance_reduction(testcase, site.instance_id);
    }
    let removal_indices = testcase.test_sequence_removal_closure(&BTreeSet::from([target_index]));
    (
        testcase.without_test_indices(&removal_indices),
        removal_indices.len(),
    )
}

/// Propose a smaller sealed program that still contains the reported bug.
///
/// A reduction must preserve the divergence it is minimizing, so the instance
/// that owns the reported site is the one thing that must survive: the proposal
/// keeps that instance and deletes the others. The caller then reruns the
/// proposal and keeps it only when the same category is observed at the same
/// retained instance. When the site cannot be attributed, or nothing else can
/// be removed, the original case is returned with no removal.
fn prepare_fragment_instance_reduction(
    testcase: &GeneratedTestCase,
    owner_id: u64,
) -> (GeneratedTestCase, usize) {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return (testcase.clone(), 0);
    };
    // The proposed deletion must actually keep the reported bug's instance.
    if !record
        .fragments
        .iter()
        .any(|fragment| fragment.instance_id == owner_id)
    {
        return (testcase.clone(), 0);
    }
    let removal_ids = record
        .fragments
        .iter()
        .map(|fragment| fragment.instance_id)
        .filter(|instance_id| *instance_id != owner_id)
        .collect::<BTreeSet<_>>();
    if removal_ids.is_empty() {
        return (testcase.clone(), 0);
    }
    match testcase.without_fragment_instances(&removal_ids) {
        Ok(reduced) => (reduced, removal_ids.len()),
        Err(_) => (testcase.clone(), 0),
    }
}

/// Identity of the retained bug a reduction must reproduce.
///
/// The category is the mismatch kind, and the site is the retained instance,
/// hart and instruction ordinal. The origin is deliberately the traceable
/// ordinal within the hart (plus the instance it belongs to), never the numeric
/// global index: reduction rebases global indices, so requiring an unchanged
/// global index would reject every legal reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RetainedBugIdentity {
    category: &'static str,
    hart_id: u32,
    instance_id: u64,
    ordinal: usize,
}

impl RetainedBugIdentity {
    fn with_category(self, category: &'static str) -> Self {
        Self { category, ..self }
    }
}

/// Record why a system-scene owner-local reducer did not produce a proposal.
/// The artifact binds the decision to the exact retained testcase, failure
/// coordinate, sealed owner/Scene/system evidence and the inputs already
/// archived beside the failing pass. The pass index is refreshed after the
/// report is written so it is included in the pass-local inventory.
fn persist_fragment_reduction_dispatch(
    run_root: &std::path::Path,
    pass_index: usize,
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
    shape: &str,
    reason_code: &str,
    reason: &str,
    profile_gate: Option<serde_json::Value>,
) -> Result<(), DiffAnalysisError> {
    let pass_dir = pass_directory(run_root, pass_index);
    fs::create_dir_all(&pass_dir)?;

    let fragment_plan = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref());
    let owner = fragment_plan.and_then(|record| {
        record
            .fragments
            .iter()
            .find(|fragment| fragment.instance_id == expected.instance_id)
    });
    let scene_evidence = owner.map(|owner| {
        let parsed = owner
            .scene_ir_json
            .as_deref()
            .and_then(|json| serde_json::from_str::<serde_json::Value>(json).ok());
        serde_json::json!({
            "present": owner.scene_ir_json.is_some(),
            "raw_fingerprint_algorithm": "fnv1a64_over_exact_scene_json_bytes",
            "raw_fingerprint": owner.scene_ir_json.as_deref().map(|json| stable_bytes_fingerprint(json.as_bytes())),
            "parsed": parsed.is_some(),
            "parsed_fingerprint": parsed.as_ref().and_then(|value| stable_serde_fingerprint(value).ok()),
            "schema_version": parsed.as_ref().and_then(|value| value.get("schema_version").cloned()),
        })
    });
    let system_evidence = owner.map(|owner| {
        serde_json::json!({
            "present": owner.system.is_some(),
            "fingerprint_algorithm": "fnv1a64_over_serde_json_system_record",
            "fingerprint": owner.system.as_ref().and_then(|system| stable_serde_fingerprint(system).ok()),
            "access_binding_count": owner.system.as_ref().map(|system| system.access_bindings.len()),
            "code_version_count": owner.system.as_ref().map(|system| system.code_versions.len()),
            "expected_trap_count": owner.system.as_ref().map(|system| system.expected_traps.len()),
            "restoration_count": owner.system.as_ref().map(|system| system.restoration.len()),
        })
    });

    let mut linked_artifacts = Vec::new();
    for relative in [
        "testcase.json",
        "failure_context.json",
        "pass_identity.json",
        "fragment_schedule.json",
        "strict_fragment_image_binding.json",
        "canonical_final_image.elf",
        "execution_trace_archive.json",
        "fragment_physical_validation_on_failure.json",
        "../fragment_plan.json",
        "../final_manifest.json",
    ] {
        if let Some(reference) = failure_artifact_reference(&pass_dir, relative) {
            linked_artifacts.push(reference);
        }
    }
    if let Ok(entries) = fs::read_dir(&pass_dir) {
        for entry in entries.flatten() {
            if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                continue;
            }
            let provider = entry.file_name().to_string_lossy().into_owned();
            for name in [
                "program.elf",
                "program.dump",
                "fragment_elf_verification.json",
                "fragment_physical_manifest.json",
                "execution_report.json",
            ] {
                let relative = format!("{provider}/{name}");
                if let Some(reference) = failure_artifact_reference(&pass_dir, &relative) {
                    linked_artifacts.push(reference);
                }
            }
        }
    }

    let artifact = serde_json::json!({
        "schema_version": 1,
        "report_type": "fragment_reduction_dispatch",
        "stage": "owner_local_candidate_construction",
        "status": "deferred",
        "candidate_status": "no_candidate_constructed",
        "owner_shape": shape,
        "reason": {
            "code": reason_code,
            "details": reason,
        },
        "profile_gate": profile_gate,
        "testcase_identity": {
            "fingerprint_algorithm": "fnv1a64_over_serde_json_testcase",
            "fingerprint": stable_serde_fingerprint(testcase)?,
        },
        "failure_site": {
            "category": expected.category,
            "hart_id": expected.hart_id,
            "instance_id": expected.instance_id,
            "instruction_ordinal": expected.ordinal,
        },
        "owner_evidence": owner.map(|owner| serde_json::json!({
            "instance_id": owner.instance_id,
            "kind": owner.kind,
            "variant": owner.variant,
            "body_length": owner.body_length,
            "record_fingerprint_algorithm": "fnv1a64_over_serde_json_fragment_instance_record",
            "record_fingerprint": stable_serde_fingerprint(owner).ok(),
            "descriptor_fingerprint_algorithm": "fnv1a64_over_exact_descriptor_json_bytes",
            "descriptor_fingerprint": stable_bytes_fingerprint(owner.descriptor_json.as_bytes()),
            "scene": scene_evidence,
            "system": system_evidence,
            "s17_typed_artifact_evidence_available": (owner.variant == "code-version-publish")
                .then(|| s17_code_publish_evidence(owner).is_some()),
            "s18_relation_evidence_present": (owner.variant == "leaf-pte-publish")
                .then(|| owner.scene_ir_json.as_deref()
                    .and_then(|json| serde_json::from_str::<serde_json::Value>(json).ok())
                    .and_then(|scene| scene.get("s18_leaf_pte_publish_relation").cloned())
                    .is_some_and(|relation| !relation.is_null())),
        })),
        "linked_artifact_references": linked_artifacts,
        "artifact_index": "artifact_index.json",
        "identity_note": "FNV-1a fingerprints bind local artifacts for replay; they are identity checksums, not authenticity proofs.",
    });
    fs::write(
        pass_dir.join("fragment_reduction_dispatch.json"),
        serde_json::to_vec_pretty(&artifact)?,
    )?;
    persist_pass_artifact_index(&pass_dir)?;
    Ok(())
}

/// Transactional reduction for sealed fragment programs.
///
/// A fragment program is still edited only through the instruction crate's
/// validated transforms: bounded request-wide BODY-budget recomposition and
/// whole paired-instance removal. BODY candidates are tried first because
/// their persisted request still describes every original instance. A budget
/// candidate is accepted only when the bug-owning instance keeps the exact
/// static instruction and an independent checked pass reproduces the same
/// mismatch there. Its ordinal may be rebased when earlier randomized work is
/// removed. A smaller program that merely matches, times out, or faults the
/// poll protocol is never accepted.
async fn reduce_fragment_instances_transactional(
    config: &DiffAnalysisConfig,
    testcase: &GeneratedTestCase,
    impl_order: &[String],
    strict_multihart_input: bool,
    expected: RetainedBugIdentity,
    difference_detected: &mut bool,
    reduction_started_at: Option<std::time::Instant>,
    exception_round: &mut usize,
    reduction_rounds_applied: &mut usize,
    pass_index: &mut usize,
    reduction_attempt_index: &mut usize,
) -> Result<Option<(GeneratedTestCase, CheckedPass)>, DiffAnalysisError> {
    // Try a locally focused producer/target/consumer chain first, followed by
    // request-wide BODY recomposition and complete paired-instance removal.
    // The persisted request keeps its original fragment count after a whole-
    // instance edit, so recomposing that reduced program could otherwise
    // recreate instances that were deliberately removed. Every proposal must
    // keep the static owner site and pass a fresh checked execution.
    let s09_owner = fragment_owner_is_s09_corr(testcase, expected.instance_id);
    let s12_owner = fragment_owner_is_s12_ppo13(testcase, expected.instance_id);
    let s13_owner = fragment_owner_is_s13_ppo12(testcase, expected.instance_id);
    let s08_owner = fragment_owner_is_s08_warm_handoff(testcase, expected.instance_id);
    let s10_owner = fragment_owner_is_s10_data_dependency(testcase, expected.instance_id);
    let s11_owner = fragment_owner_is_s11_control_dependency(testcase, expected.instance_id);
    let s14_owner = fragment_owner_is_s14_control_amo(testcase, expected.instance_id);
    let s15_owner = fragment_owner_is_s15_lrsc(testcase, expected.instance_id);
    let s17_owner = fragment_owner_is_s17_code_publish(testcase, expected.instance_id);
    let s18_owner = fragment_owner_is_s18_leaf_pte(testcase, expected.instance_id);
    let s19_owner = fragment_owner_is_s19_expected_page_fault(testcase, expected.instance_id);
    let s20_owner = fragment_owner_is_s20_cmo_preserve(testcase, expected.instance_id);
    let s01_owner = fragment_owner_is_s01_byte_lane(testcase, expected.instance_id);
    let s02_owner = fragment_owner_is_s02_store_merge(testcase, expected.instance_id);
    let b2_shared_table_read_owner =
        fragment_owner_is_b2_shared_table_read(testcase, expected.instance_id);
    let s04_static_alias_owner = fragment_owner_is_s04_static_alias(testcase, expected.instance_id);
    let s06_owner = fragment_owner_is_s06_false_sharing(testcase, expected.instance_id);
    let s03_owner = fragment_owner_is_s03_forwarding_guard(testcase, expected.instance_id);
    let b1_address_late_owner =
        fragment_owner_is_b1_address_late(testcase, expected.instance_id);
    let b1_private_memory_mix_owner =
        fragment_owner_is_b1_private_memory_mix(testcase, expected.instance_id);
    let s05_split_access_owner =
        fragment_owner_is_s05_split_access(testcase, expected.instance_id);
    let s07_known_image_owner =
        fragment_owner_is_s07_known_image(testcase, expected.instance_id);
    let b3_stable_update_consumer_owner =
        fragment_owner_is_b3_stable_update_consumer(testcase, expected.instance_id);
    let s21_fp_rounding_owner = fragment_owner_is_s21_fp_rounding(testcase, expected.instance_id);
    let s22_vector_frozen_owner = fragment_owner_is_s22_vector_frozen(testcase, expected.instance_id);
    let b4_roundtrip_owner = fragment_owner_is_b4_bidirectional(testcase, expected.instance_id);
    let s16_owner = fragment_owner_is_s16_cas(testcase, expected.instance_id);
    if !s09_owner
        && !s13_owner
        && !s10_owner
        && !s11_owner
        && !s12_owner
        && !s08_owner
        && !s14_owner
        && !s15_owner
        && !s17_owner
        && !s18_owner
        && !s19_owner
        && !s20_owner
        && !s01_owner
        && !s02_owner
        && !b2_shared_table_read_owner
        && !s04_static_alias_owner
        && !s06_owner
        && !s03_owner
        && !b1_address_late_owner
        && !b1_private_memory_mix_owner
        && !s05_split_access_owner
        && !s07_known_image_owner
        && !b3_stable_update_consumer_owner
        && !s21_fp_rounding_owner
        && !s22_vector_frozen_owner
        // Bidirectional B4 has a dedicated paired payload/read-from reducer.
        // Do not let the generic focused-ALU recomposition run before it.
        && !b4_roundtrip_owner
        // S16 has a dedicated guaranteed-CAS relation reducer below. A
        // focused ALU producer/target/consumer reduction can otherwise run
        // first and accept a recomposed candidate without the S16 relation
        // predicate.
        && !s16_owner
    {
        for (candidate, candidate_site, metadata) in
            prepare_fragment_alu_chain_candidate(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "focused-alu-producer-target-consumer-chain",
                Some(metadata),
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    }

    if b3_stable_update_consumer_owner {
        // B3's INIT-established shared image, READY protocol, and invariant
        // update stream form one protected relation. The typed B3 reducer
        // shortens only the paired post-update GPR consumer prefix and remaps
        // its retained failure site before the normal fresh checked pass.
        for (candidate, candidate_site) in
            prepare_fragment_b3_stable_update_consumer_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-b3-stable-update-consumer-prefix-reduction",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s07_known_image_owner {
        // Only complete paired tail iterations are removable. The typed
        // reducer checks the fixed K image, all retained invariant access
        // events and the producer -> AMOOR -> ordinary consumer chain. The
        // runner then remaps the exact retained failure instruction and
        // subjects every candidate to the usual fresh checked pass.
        for (candidate, candidate_site) in
            prepare_fragment_s07_known_image_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s07-known-image-complete-iteration-reduction",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s21_fp_rounding_owner {
        // S21 has a narrow per-instance target-prefix reducer. It retains at
        // least one FP target and its typed V29 conversion/GPR consumer, then
        // remaps only a uniquely retained failure site before the fresh pass.
        for (candidate, candidate_site) in
            prepare_fragment_s21_fp_rounding_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s21-fp-target-consumer-prefix-reduction",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s22_vector_frozen_owner {
        // The typed S22 reducer changes only the explicitly sealed post-restore
        // GPR tail. It rejects any candidate whose vector targets, V15 byte
        // source, access set, restore record, or ordinal mapping is uncertain.
        for (candidate, candidate_site) in
            prepare_fragment_s22_vector_frozen_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s22-vector-frozen-post-restore-consumer-tail-reduction",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s16_owner {
        for (candidate, candidate_site) in
            prepare_fragment_s16_cas_relation_budget_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s16-guaranteed-cas-relation-budget-recomposition",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if b1_address_late_owner {
        // Only complete paired per-access B1 units may be removed. The typed
        // reducer preserves the selector/address relation, dynamic envelope,
        // every retained access and any load consumer; each proposal still
        // needs the normal fresh checked execution below.
        for (candidate, candidate_site) in
            prepare_fragment_b1_address_late_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-b1-address-late-complete-access-unit-reduction",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if b1_private_memory_mix_owner {
        // Ordinary B1 mixes are reduced only through their own complete
        // private-memory access iterations. If the typed path cannot preserve
        // INIT and the retained owner contract, do not substitute a request-
        // wide BODY budget change.
        for (candidate, candidate_site) in
            prepare_fragment_b1_private_memory_mix_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-b1-private-memory-mix-complete-iteration-reduction",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s05_split_access_owner {
        // Only complete paired tail access iterations are eligible. The
        // typed reducer preserves fixed INIT/restore, byte trajectories and
        // the full-readback consumer relation; every proposal still needs an
        // unambiguous failure-site remap and a fresh checked pass.
        for (candidate, candidate_site) in
            prepare_fragment_s05_access_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s05-complete-access-iteration-reduction",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s10_owner {
        for (candidate, candidate_site) in
            prepare_fragment_s10_data_dependency_relation_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s10-data-dependency-relation-recomposition",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s11_owner {
        for (candidate, candidate_site) in prepare_fragment_owner_relation_body_candidate(
            testcase,
            expected,
            riscv_instruction::fragments::OwnerRandomBodyReductionShape::S11ControlDependency,
        ) {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s11-control-dependency-owner-local-reduction",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s14_owner {
        let owner_local = prepare_fragment_owner_relation_body_candidate(
            testcase,
            expected,
            riscv_instruction::fragments::OwnerRandomBodyReductionShape::S14ControlAmo,
        );
        for (candidate, candidate_site) in owner_local.into_iter().chain(
            prepare_fragment_s14_control_amo_relation_candidates(testcase, expected),
        ) {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s14-control-amo-readback-consumer-relation-recomposition",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s09_owner {
        for (candidate, candidate_site) in
            prepare_fragment_s09_corr_relation_budget_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s09-corr-relation-budget-recomposition",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s12_owner {
        let owner_local = prepare_fragment_owner_relation_body_candidate(
            testcase,
            expected,
            riscv_instruction::fragments::OwnerRandomBodyReductionShape::S12Ppo13,
        );
        for (candidate, candidate_site) in owner_local {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s12-ppo13-consumer-only-owner-local-reduction",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s13_owner {
        for (candidate, candidate_site) in
            prepare_fragment_s13_ppo12_relation_budget_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s13-ppo12-relation-preserving-budget-recomposition",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s08_owner {
        for (candidate, candidate_site) in
            prepare_fragment_s08_warm_handoff_relation_budget_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s08-warm-handoff-relation-budget-recomposition",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if b4_roundtrip_owner {
        for (candidate, candidate_site) in
            prepare_fragment_b4_roundtrip_relation_budget_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-b4-bidirectional-roundtrip-relation-budget-recomposition",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s17_owner {
        let candidates = prepare_fragment_s17_code_publish_candidates(testcase, expected);
        if candidates.is_empty() {
            let request = testcase
                .multihart_sequence_plan
                .as_ref()
                .and_then(|plan| plan.fragment_plan.as_ref())
                .and_then(|record| serde_json::from_str::<serde_json::Value>(&record.generator_request).ok())
                .unwrap_or(serde_json::Value::Null);
            persist_fragment_reduction_dispatch(
                &config.run_root,
                *pass_index,
                testcase,
                expected,
                "s17_code_publish",
                "s17_no_owner_local_candidate",
                "The owner-local builder produced no proposal retaining the typed installed-code artifact envelope, publication/poll/fence.i/restoration relation and a unique retained failure site. The body may have no reducible work, or every lower-budget candidate may have failed one of those checks.",
                Some(serde_json::json!({
                    "rng_scheme": request.get("rng_scheme"),
                    "randomization": request.get("randomization"),
                    "body_length_range": request.get("body_length_range"),
                    "code_patch_capability": request.pointer("/capabilities/code_patch"),
                })),
            )?;
        }
        for (candidate, candidate_site) in candidates {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s17-code-publish-artifact-envelope-recomposition",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s15_owner {
        for (candidate, candidate_site) in
            prepare_fragment_s15_lrsc_retry_unit_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s15-lrsc-complete-successful-unit-reduction",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
        for (candidate, candidate_site) in
            prepare_fragment_s15_lrsc_auxiliary_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s15-lrsc-auxiliary-body-budget-recomposition",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s18_owner {
        let candidates = prepare_fragment_s18_leaf_pte_candidates(testcase, expected);
        if candidates.is_empty() {
            let request = testcase
                .multihart_sequence_plan
                .as_ref()
                .and_then(|plan| plan.fragment_plan.as_ref())
                .and_then(|record| serde_json::from_str::<serde_json::Value>(&record.generator_request).ok())
                .unwrap_or(serde_json::Value::Null);
            persist_fragment_reduction_dispatch(
                &config.run_root,
                *pass_index,
                testcase,
                expected,
                "s18_leaf_pte",
                "s18_no_owner_local_candidate",
                "The owner-local builder produced no proposal preserving the typed PTE versions, targeted invalidations, translated load consumers, restoration and a unique retained failure site. The body may have no reducible work, or every lower-budget candidate may have failed the lifecycle relation checker.",
                Some(serde_json::json!({
                    "rng_scheme": request.get("rng_scheme"),
                    "randomization": request.get("randomization"),
                    "body_length_range": request.get("body_length_range"),
                    "translation_capability": request.pointer("/capabilities/translation"),
                })),
            )?;
        }
        for (candidate, candidate_site) in candidates {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s18-leaf-pte-translation-lifecycle-recomposition",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s19_owner {
        let candidates = prepare_fragment_s19_expected_fault_candidates(testcase, expected);
        if candidates.is_empty() {
            let request = testcase
                .multihart_sequence_plan
                .as_ref()
                .and_then(|plan| plan.fragment_plan.as_ref())
                .and_then(|record| serde_json::from_str::<serde_json::Value>(&record.generator_request).ok())
                .unwrap_or(serde_json::Value::Null);
            let randomized_positive_budget = request.get("randomization").and_then(serde_json::Value::as_str)
                == Some("on")
                && request
                    .pointer("/body_length_range/max")
                    .and_then(serde_json::Value::as_u64)
                    .is_some_and(|budget| budget > 0);
            let (reason_code, reason) = if randomized_positive_budget {
                (
                    "s19_profile_lacks_provider_trap_csr_baseline_restore_contract",
                    "S19 randomized recovery reduction is unsupported by the current shared profile because provider-observable trap-CSR entry baseline and restoration evidence is unavailable; the fault lifecycle remains locked.",
                )
            } else {
                (
                    "s19_has_no_randomized_body_to_reduce",
                    "This S19 request has randomization disabled or a zero BODY budget, so there is no optional randomized BODY to shrink.",
                )
            };
            persist_fragment_reduction_dispatch(
                &config.run_root,
                *pass_index,
                testcase,
                expected,
                "s19_expected_page_fault",
                reason_code,
                reason,
                Some(serde_json::json!({
                    "randomization": request.get("randomization"),
                    "body_length_range": request.get("body_length_range"),
                    "positive_budget_admitted": false,
                    "unsupported_contract": "provider_observable_trap_csr_entry_baseline_and_restore",
                })),
            )?;
        }
        for (candidate, candidate_site) in candidates {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s19-expected-fault-recovery-lifecycle-recomposition",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s20_owner {
        for (candidate, candidate_site) in
            prepare_fragment_s20_cmo_relation_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s20-cmo-image-readback-lifecycle-recomposition",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s01_owner {
        for (candidate, candidate_site) in
            prepare_fragment_s01_byte_lane_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s01-byte-lane-join-consumer-recomposition",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s03_owner {
        for (candidate, candidate_site) in
            prepare_fragment_s03_forwarding_guard_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s03-forwarding-guard-readback-consumer-recomposition",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if b2_shared_table_read_owner {
        // B2 failures are reduced only by deleting complete paired table-read
        // and ordinary-consumer iterations from the designated owner. Its
        // initialized shared table, request-wide BODY range and protocol
        // remain fixed, and the exact retained instruction is remapped before
        // the normal fresh checked pass.
        for (candidate, candidate_site) in
            prepare_fragment_b2_shared_table_read_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-b2-shared-table-read-complete-iteration-reduction",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s02_owner {
        // S02 uses its typed relation reducer. It only accepts a candidate
        // when complete suffix iterations disappear on both harts and the
        // retained byte-source/readback/consumer prefix and fixed core remain
        // identical. Whole paired-instance removal of unrelated fragments
        // is still attempted after this dispatch.
        for (candidate, candidate_site) in
            prepare_fragment_s02_store_merge_relation_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s02-owner-local-paired-iteration-reduction",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s04_static_alias_owner {
        // S04 aliases are one owner-local paired iteration unit. Preserve the
        // final VA-to-PA bindings, the VA0/VA1/VA0 access order and every
        // retained producer/readback-consumer relation before replaying a
        // uniquely remapped failure site.
        for (candidate, candidate_site) in
            prepare_fragment_s04_static_alias_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s04-static-va-alias-complete-iteration-reduction",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s06_owner {
        // S06 uses a narrow per-instance budget override. Only complete paired
        // tail pressure iterations are eligible; the request-wide BODY range,
        // other fragment budgets, fixed JOIN and cross-hart consumer remain
        // unchanged and are revalidated before the fresh checked pass.
        for (candidate, candidate_site) in
            prepare_fragment_s06_false_sharing_relation_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-s06-false-sharing-pressure-relation-preserving-reduction",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    } else if s07_known_image_owner || s15_owner {
        // S07 owner-local reduction was handled by the complete-iteration
        // candidate path above. S15's typed retry-unit and auxiliary paths
        // also own that scene. Never fall through to request-wide BODY
        // recomposition, which could change K, the mirror events, the LR/SC
        // success trace, or which iteration carries the retained failure.
    } else if s05_split_access_owner {
        // S05 owner-local reduction was handled by the complete-access-unit
        // candidate path above. Generic BODY recomposition could alter the
        // boundary access trajectory or its fault/restore and readback chain.
    } else {
        for (candidate, candidate_site) in
            prepare_fragment_owner_random_body_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "sealed-b0-owner-local-random-body-reduction",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
        for (candidate, candidate_site) in
            prepare_fragment_body_budget_candidates(testcase, expected)
        {
            if let Some(reduced) = verify_fragment_reduction_candidate(
                config,
                testcase,
                candidate,
                impl_order,
                strict_multihart_input,
                candidate_site,
                difference_detected,
                reduction_started_at,
                exception_round,
                reduction_rounds_applied,
                pass_index,
                reduction_attempt_index,
                "request-wide-randomized-body-budget-recomposition",
                None,
            )
            .await?
            {
                return Ok(Some(reduced));
            }
        }
    }

    // First try removing every non-owner instance, preserving the prior
    // one-shot behavior. If that loses the bug, refine the removal into smaller
    // paired-instance chunks so required cross-instance interactions can stay
    // while unrelated instances are still removed. Every proposal is rebuilt
    // by the testcase transform and accepted only after a fresh checked pass.
    for removals in prepare_fragment_instance_removals(testcase, expected.instance_id) {
        let Ok(candidate) = testcase.without_fragment_instances(&removals) else {
            continue;
        };
        if let Some(reduced) = verify_fragment_reduction_candidate(
            config,
            testcase,
            candidate,
            impl_order,
            strict_multihart_input,
            expected,
            difference_detected,
            reduction_started_at,
            exception_round,
            reduction_rounds_applied,
            pass_index,
            reduction_attempt_index,
            "whole-paired-fragment-instance-removal",
            None,
        )
        .await?
        {
            return Ok(Some(reduced));
        }
    }
    Ok(None)
}

/// Propose a Scene-validated local producer/target/consumer reduction for the
/// exact focused ALU target that owns the current bug. The underlying fragment
/// reducer can only operate on requests carrying `focus_alu_opcode`; generic
/// BODY families are deliberately not edited by raw instruction deletion.
fn prepare_fragment_alu_chain_candidate(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Option<(
    GeneratedTestCase,
    RetainedBugIdentity,
    FragmentAluChainReductionMetadata,
)> {
    let record = testcase
        .multihart_sequence_plan
        .as_ref()?
        .fragment_plan
        .as_ref()?;
    let request: serde_json::Value = serde_json::from_str(&record.generator_request).ok()?;
    let focused_opcode = request.get("focus_alu_opcode")?.as_str()?;
    let expected_instruction = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )?;
    let observed_mnemonic = expected_instruction.split_whitespace().next()?;
    if !observed_mnemonic.eq_ignore_ascii_case(focused_opcode) {
        return None;
    }

    let mut candidate_site = None;
    let (candidate, metadata) = testcase
        .with_reduced_fragment_alu_chain(
            FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS,
            |program| {
                if !same_fragment_identities(record, &program.record) {
                    return false;
                }
                let Some(site) = remap_fragment_bug_site(
                    record,
                    &program.record,
                    expected,
                    expected_instruction,
                ) else {
                    return false;
                };
                candidate_site = Some(site);
                true
            },
        )
        .ok()?;
    if metadata.focused_opcode != focused_opcode
        || metadata.reduced_chain_site_count >= metadata.original_chain_site_count
        || candidate.test_traceable_len() >= testcase.test_traceable_len()
    {
        return None;
    }
    Some((candidate, candidate_site?, metadata))
}

/// Build bounded, progressively finer proposals that remove only complete
/// paired fragment instances while keeping the instance that owns the failure.
/// The empty-instance complement is first, matching the old one-shot reducer;
/// subsequent candidates remove chunks of the non-owner instances at
/// increasingly fine granularities.
fn prepare_fragment_instance_removals(
    testcase: &GeneratedTestCase,
    owner_id: u64,
) -> Vec<BTreeSet<u64>> {
    fn add_proposal(
        remove: Vec<u64>,
        seen_removals: &mut BTreeSet<Vec<u64>>,
        proposals: &mut Vec<BTreeSet<u64>>,
    ) {
        if remove.is_empty() || !seen_removals.insert(remove.clone()) {
            return;
        }
        proposals.push(remove.into_iter().collect());
    }

    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !record
        .fragments
        .iter()
        .any(|fragment| fragment.instance_id == owner_id)
    {
        return Vec::new();
    }

    let removable_ids = record
        .fragments
        .iter()
        .map(|fragment| fragment.instance_id)
        .filter(|instance_id| *instance_id != owner_id)
        .collect::<Vec<_>>();
    if removable_ids.is_empty() {
        return Vec::new();
    }

    let mut proposals = Vec::new();
    let mut seen_removals = BTreeSet::<Vec<u64>>::new();

    // Preserve the existing strongest proposal before trying smaller chunks.
    add_proposal(removable_ids.clone(), &mut seen_removals, &mut proposals);

    let mut granularity = 2usize;
    while proposals.len() < FRAGMENT_INSTANCE_REDUCTION_RUNTIME_CANDIDATES
        && granularity <= removable_ids.len()
    {
        let chunk_size = removable_ids.len().div_ceil(granularity);
        for chunk in removable_ids.chunks(chunk_size) {
            if proposals.len() >= FRAGMENT_INSTANCE_REDUCTION_RUNTIME_CANDIDATES {
                break;
            }
            add_proposal(chunk.to_vec(), &mut seen_removals, &mut proposals);
        }
        if granularity == removable_ids.len() {
            break;
        }
        granularity = granularity.saturating_mul(2).min(removable_ids.len());
    }
    proposals
}

#[derive(Clone, Debug, serde::Deserialize)]
struct S16CasPayloadChainEvidence {
    slot_id: String,
    width_bytes: u8,
    folded_value: u64,
    hart_relations: Vec<S16CasHartRelationEvidence>,
}

#[derive(Clone, Debug, serde::Deserialize)]
struct S16CasHartRelationEvidence {
    hart_id: u32,
    producer_first_ordinal: usize,
    producer_end_ordinal: usize,
    producer_seed_ordinals: Vec<usize>,
    producer_step_ranges: Vec<(usize, usize)>,
    accumulator_step_writers: Vec<usize>,
    xor_fold_ordinal: usize,
    known_value_fold_ordinal: usize,
    replacement_copy_ordinal: usize,
    cas_ordinals: Vec<usize>,
    result_consumer_ranges: Vec<(usize, usize)>,
    result_consumer_writers: Vec<usize>,
    readback_consumer_ranges: Vec<(usize, usize)>,
    readback_consumer_writers: Vec<usize>,
}

/// Whether the retained failure belongs to a B4 bidirectional-snapshot scene.
fn fragment_owner_is_b4_bidirectional(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::OrderedShared
                && fragment.variant == "bidirectional-snapshot"
        })
}

/// Whether the retained failure belongs to the S08 warm-handoff protocol.
/// S08 must use its own relation-aware reducer so request-wide budget changes
/// cannot silently discard the warm JOIN or either published payload edge.
fn fragment_owner_is_s08_warm_handoff(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::OrderedShared
                && fragment.variant == "warm-handoff"
        })
}

/// Whether the retained failure belongs to the paired S09/CoRR scene. Its
/// fixed same-address poll/read/publication relation and nonempty supported
/// post-observation consumer require a dedicated relation-aware reducer.
fn fragment_owner_is_s09_corr(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::OrderedShared
                && fragment.variant == "corr"
        })
}

/// Whether the retained failure belongs to an S12/PPO13 dependency scene.
/// Such an owner uses the typed X-load/fold/address/Probe reducer so generic
/// budget reduction cannot silently fall back to a legacy fold or remove the
/// correlated post-Probe consumer sites.
fn fragment_owner_is_s12_ppo13(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::OrderedShared
                && fragment.variant == "ppo13"
        })
}

/// Whether the retained failure belongs to the paired S13/PPO12 dependency
/// scene. Its load-to-store-data edge and designated store-to-load source
/// relation must remain intact during reduction.
fn fragment_owner_is_s13_ppo12(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::OrderedShared
                && fragment.variant == "ppo12"
        })
}

/// Whether the retained failure belongs to an S16 guaranteed-CAS scene.
/// Such an owner must use the relation-aware reducer below; the generic BODY
/// reducer could otherwise shrink the request while silently replacing the
/// CAS's producer/return/readback evidence.
fn fragment_owner_is_s16_cas(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::StableUpdate
                && fragment.variant == "guaranteed-cas"
        })
}

/// Whether the retained failure belongs to an S14 AMOSWAP control-dependency
/// scene. The randomized read-back consumer is its only safe budget-reduction
/// scope; generic focused-ALU or request-wide reduction could change the
/// fixed AMO/read-back proof or its imported GPR versions.
fn fragment_owner_is_s14_control_amo(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::OrderedShared
                && fragment.variant == "control-amo"
        })
}

/// Whether the retained failure belongs to the S10 data-dependency cycle.
/// Its load/producer/fold/store chain and H1 reads-from edge require the typed
/// S10 relation gate; generic budget reduction can otherwise rebuild them.
fn fragment_owner_is_s10_data_dependency(
    testcase: &GeneratedTestCase,
    owner_id: u64,
) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::OrderedShared
                && fragment.variant == "data-dependency-cycle"
        })
}

/// Whether the retained failure belongs to the S11 load/control-dependency
/// cycle. Its exact load -> BNEZ -> publication store and the three linked
/// producer/consumer chains must be preserved by a relation-aware candidate;
/// generic focused-ALU and request-wide budget reduction are too broad.
fn fragment_owner_is_s11_control_dependency(
    testcase: &GeneratedTestCase,
    owner_id: u64,
) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::OrderedShared
                && fragment.variant == "control-dependency-cycle"
        })
}

/// Whether the retained failure belongs to the constrained S15 LR/SC retry
/// scene. Its retry-unit count and optional ALU producer/consumer work share a
/// request budget, so generic request-wide budget recomposition cannot safely
/// reduce the latter while preserving the former.
fn fragment_owner_is_s15_lrsc(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::PrivateMem
                && fragment.variant == "lr-sc-retry"
        })
}

/// Build S12 proposals only after checking that the owner has a request-gated
/// sealed V17+ zero-fold relation. The instruction crate then verifies that
/// every lower-budget candidate retains the exact X-load version and fixed
/// Probe address chain while reducing this owner's correlated post-Probe
/// consumer BODY sites. Candidates that do not meet both conditions never
/// reach the fresh checked pass.
/// Build S10 candidates through bounded full-request recomposition. The
/// instruction-crate checker retains nonempty producer/fold/store and peer
/// reads-from relations, while requiring the owner's linked RandomBody
/// producer/consumer site count to shrink.
fn prepare_fragment_s10_data_dependency_relation_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_s10_data_dependency(testcase, expected.instance_id) {
        return Vec::new();
    }
    let Some(original_budget) = fragment_body_budget_max(&record.generator_request) else {
        return Vec::new();
    };
    if original_budget == 0 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut candidates = Vec::new();
    let mut last_budget = None;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut original_program = None;
        let mut selected_budget = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_body_budget(
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    original_program = Some(program.clone());
                    return true;
                }
                let Some(candidate_budget) =
                    fragment_body_budget_max(&program.record.generator_request)
                else {
                    return false;
                };
                if candidate_budget >= original_budget
                    || last_budget.is_some_and(|last| candidate_budget <= last)
                    || !same_fragment_identities(record, &program.record)
                {
                    return false;
                }
                let Some(original_program) = original_program.as_ref() else {
                    return false;
                };
                if !riscv_instruction::fragments::s10_data_dependency_relation_candidate_preserves(
                    original_program,
                    program,
                    expected.instance_id,
                )
                .unwrap_or(false)
                {
                    return false;
                }
                let Some(candidate_site) = remap_fragment_bug_site(
                    record,
                    &program.record,
                    expected,
                    &expected_instruction,
                ) else {
                    return false;
                };
                selected_budget = Some(candidate_budget);
                selected_site = Some(candidate_site);
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions =
            remaining_recompositions.saturating_sub(metadata.candidate_attempts);
        let Some(candidate_budget) = selected_budget else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_budget = Some(candidate_budget);
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

/// Propose only fully recomposed and independently Scene-validated S14
/// candidates. The instruction-crate relation checker keeps each fixed
/// AMOSWAP/readback window and the exact consumer-chain prefix, while requiring
/// the owner to lose randomized linked sites before a fresh checked pass.
fn prepare_fragment_s14_control_amo_relation_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_s14_control_amo(testcase, expected.instance_id) {
        return Vec::new();
    }
    let Some(original_budget) = fragment_body_budget_max(&record.generator_request) else {
        return Vec::new();
    };
    if original_budget == 0 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut candidates = Vec::new();
    let mut last_budget = None;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut original_program = None;
        let mut selected_budget = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_body_budget(
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    original_program = Some(program.clone());
                    return true;
                }
                let Some(candidate_budget) =
                    fragment_body_budget_max(&program.record.generator_request)
                else {
                    return false;
                };
                if candidate_budget >= original_budget
                    || last_budget.is_some_and(|last| candidate_budget <= last)
                    || !same_fragment_identities(record, &program.record)
                {
                    return false;
                }
                let Some(original_program) = original_program.as_ref() else {
                    return false;
                };
                if !riscv_instruction::fragments::s14_control_amo_relation_candidate_preserves(
                    original_program,
                    program,
                    expected.instance_id,
                )
                .unwrap_or(false)
                {
                    return false;
                }
                let Some(candidate_site) = remap_fragment_bug_site(
                    record,
                    &program.record,
                    expected,
                    &expected_instruction,
                ) else {
                    return false;
                };
                selected_budget = Some(candidate_budget);
                selected_site = Some(candidate_site);
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions =
            remaining_recompositions.saturating_sub(metadata.candidate_attempts);
        let Some(candidate_budget) = selected_budget else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_budget = Some(candidate_budget);
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

/// Recompose a smaller S13/PPO12 random BODY only after the instruction
/// library has rebuilt and revalidated the paired store-forwarding relation.
/// The failure site must map uniquely into the same sealed fragment set;
/// candidates are still subjected to a fresh checked execution by the caller.
fn prepare_fragment_s13_ppo12_relation_budget_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_s13_ppo12(testcase, expected.instance_id) {
        return Vec::new();
    }
    let Some(original_budget) = fragment_body_budget_max(&record.generator_request) else {
        return Vec::new();
    };
    if original_budget <= 1 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut candidates = Vec::new();
    let mut last_budget = None;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut original_program = None;
        let mut selected_budget = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_s13_ppo12_relation_budget(
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    original_program = Some(program.clone());
                    return true;
                }
                let Some(candidate_budget) =
                    fragment_body_budget_max(&program.record.generator_request)
                else {
                    return false;
                };
                if candidate_budget >= original_budget
                    || last_budget.is_some_and(|last| candidate_budget <= last)
                    || !same_fragment_identities(record, &program.record)
                {
                    return false;
                }
                // The reducer only invokes this closure for candidates whose
                // complete typed S13 relation has already been reconstructed
                // and preserved. Keep the failure identity pinned to one
                // unique retained instruction before the runner's fresh pass.
                let Some(_original_program) = original_program.as_ref() else {
                    return false;
                };
                let Some(candidate_site) = remap_fragment_bug_site(
                    record,
                    &program.record,
                    expected,
                    &expected_instruction,
                ) else {
                    return false;
                };
                selected_budget = Some(candidate_budget);
                selected_site = Some(candidate_site);
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions =
            remaining_recompositions.saturating_sub(metadata.candidate_attempts);
        let Some(candidate_budget) = selected_budget else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_budget = Some(candidate_budget);
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

/// Build S09 proposals only after the instruction crate revalidates the
/// paired CoRR owner, its fixed publication/poll/same-address read relation,
/// and a nonempty typed post-observation consumer. Request-wide BODY budgets
/// also control the protected load-loop count, so the sealed relation checker
/// permits only candidates that retain the complete minimum observation
/// pattern; all optional RandomBody sites may shrink, with a strict reduction
/// required in the failure-owning instance.
fn prepare_fragment_s09_corr_relation_budget_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_s09_corr(testcase, expected.instance_id) {
        return Vec::new();
    }
    let Some(original_budget) = fragment_body_budget_max(&record.generator_request) else {
        return Vec::new();
    };
    if original_budget == 0 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut candidates = Vec::new();
    let mut last_budget = None;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut original_program = None;
        let mut selected_budget = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_body_budget(
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    original_program = Some(program.clone());
                    return true;
                }
                let Some(candidate_budget) =
                    fragment_body_budget_max(&program.record.generator_request)
                else {
                    return false;
                };
                if candidate_budget >= original_budget
                    || last_budget.is_some_and(|last| candidate_budget <= last)
                    || !same_fragment_identities(record, &program.record)
                {
                    return false;
                }
                let Some(original_program) = original_program.as_ref() else {
                    return false;
                };
                if !riscv_instruction::fragments::s09_corr_relation_candidate_preserves(
                    original_program,
                    program,
                    expected.instance_id,
                )
                .unwrap_or(false)
                {
                    return false;
                }
                let Some(candidate_site) = remap_fragment_bug_site(
                    record,
                    &program.record,
                    expected,
                    &expected_instruction,
                ) else {
                    return false;
                };
                selected_budget = Some(candidate_budget);
                selected_site = Some(candidate_site);
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions =
            remaining_recompositions.saturating_sub(metadata.candidate_attempts);
        let Some(candidate_budget) = selected_budget else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_budget = Some(candidate_budget);
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

/// Build an owner-local B4 reduction. The per-instance override keeps the
/// request-wide budget, peer BODY streams, INIT image, and protocol objects
/// fixed; sealed relation validation and exact failure remapping both precede
/// the standard fresh checked execution.
fn prepare_fragment_b4_roundtrip_relation_budget_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_b4_bidirectional(testcase, expected.instance_id) {
        return Vec::new();
    }
    prepare_fragment_owner_relation_body_candidate(
        testcase,
        expected,
        riscv_instruction::fragments::OwnerRandomBodyReductionShape::B4Roundtrip,
    )
}

/// Reject request-wide B4 budget recompositions unless the sealed candidate
/// changes only the selected B4 instance's randomized BODY streams. A smaller
/// request budget can otherwise silently rewrite peer instances, INIT data,
/// control objects, or the surrounding comparison contract.
fn b4_roundtrip_owner_locality_candidate_preserves(
    original: &riscv_instruction_types::FragmentPlanRecord,
    candidate: &riscv_instruction_types::FragmentPlanRecord,
    owner_instance_id: u64,
) -> bool {
    if !same_fragment_identities(original, candidate)
        || !b4_request_differs_only_in_body_budget(
            &original.generator_request,
            &candidate.generator_request,
        )
        || original.schema_version != candidate.schema_version
        || original.xlen != candidate.xlen
        || original.hart_count != candidate.hart_count
        || original.shuffle_seed != candidate.shuffle_seed
        || original.descriptor_seed != candidate.descriptor_seed
        || original.coverage_schedule != candidate.coverage_schedule
        || original.boundaries != candidate.boundaries
        || original.objects != candidate.objects
        || original.initial_data != candidate.initial_data
        || original.control_word_count != candidate.control_word_count
        || original.control_base != candidate.control_base
        || original.control_word_stride != candidate.control_word_stride
        || original.temp_registers != candidate.temp_registers
        || original.hart_programs != candidate.hart_programs
        || original.comparison_effects != candidate.comparison_effects
    {
        return false;
    }

    let mut found_owner = false;
    for (before, after) in original.fragments.iter().zip(&candidate.fragments) {
        if before.instance_id != owner_instance_id {
            let mut normalized_before = before.clone();
            normalized_before.start_ordinals = after.start_ordinals.clone();
            if &normalized_before != after {
                return false;
            }
            continue;
        }

        found_owner = true;
        if before.kind != riscv_instruction_types::FragmentKind::OrderedShared
            || before.variant != "bidirectional-snapshot"
            || after.kind != before.kind
            || after.variant != before.variant
            || after.instance_id != before.instance_id
            || after.order_index != before.order_index
            || after.body_length >= before.body_length
            || after.seed != before.seed
            || after.random_streams != before.random_streams
            || after.private_bases != before.private_bases
            || after.shared_rw_base != before.shared_rw_base
            || after.shared_rw_size != before.shared_rw_size
            || after.shared_access != before.shared_access
            || after.interleaving != before.interleaving
            || after.internal_join != before.internal_join
            || after.control_words != before.control_words
            || after.ready_words != before.ready_words
            || after.done_words != before.done_words
            || after.writable_registers != before.writable_registers
            || after.readonly_registers != before.readonly_registers
            || after.temp_registers != before.temp_registers
            || !b4_owner_random_body_prefix_preserved(before, after)
        {
            return false;
        }
    }
    found_owner
}

fn b4_request_differs_only_in_body_budget(original: &str, candidate: &str) -> bool {
    let (Ok(mut original), Ok(mut candidate)) = (
        serde_json::from_str::<serde_json::Value>(original),
        serde_json::from_str::<serde_json::Value>(candidate),
    ) else {
        return false;
    };
    let (Some(original), Some(candidate)) = (original.as_object_mut(), candidate.as_object_mut())
    else {
        return false;
    };
    let original_budget = original.remove("body_length_range");
    let candidate_budget = candidate.remove("body_length_range");
    original_budget.is_some() && candidate_budget.is_some() && original == candidate
}

/// Compare the owner stream as fixed anchors separated by RandomBody runs.
/// Every retained run must be an exact prefix, while all required protocol,
/// INIT, and restore instructions stay in the same order and retain the same
/// source text. The B4 relation checker separately proves the request and
/// response producer/consumer edges across both harts.
fn b4_owner_random_body_prefix_preserved(
    original: &riscv_instruction_types::FragmentInstanceRecord,
    candidate: &riscv_instruction_types::FragmentInstanceRecord,
) -> bool {
    use riscv_instruction_types::FragmentInstructionRole::RandomBody;

    if original.instruction_manifest.len() != 2
        || candidate.instruction_manifest.len() != 2
        || original.instruction_roles.len() != 2
        || candidate.instruction_roles.len() != 2
        || original.seals.len() != 2
        || candidate.seals.len() != 2
    {
        return false;
    }

    let mut original_random_count = 0usize;
    let mut candidate_random_count = 0usize;
    let mut shortened_run_count = 0usize;
    for hart in 0..2usize {
        let before_text = original.instruction_manifest[hart]
            .iter()
            .filter(|instruction| {
                riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(
                    instruction,
                )
            })
            .map(String::as_str)
            .collect::<Vec<_>>();
        let after_text = candidate.instruction_manifest[hart]
            .iter()
            .filter(|instruction| {
                riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(
                    instruction,
                )
            })
            .map(String::as_str)
            .collect::<Vec<_>>();
        let before_roles = &original.instruction_roles[hart];
        let after_roles = &candidate.instruction_roles[hart];
        let before_seal = &original.seals[hart];
        let after_seal = &candidate.seals[hart];
        if before_text.len() != before_roles.len()
            || after_text.len() != after_roles.len()
            || before_seal.init_end != after_seal.init_end
            || before_seal.body_start != after_seal.body_start
            || before_seal.body_end <= after_seal.body_end
            || before_seal.end.saturating_sub(before_seal.body_end)
                != after_seal.end.saturating_sub(after_seal.body_end)
            || !before_seal.must_not_retire_paths.is_empty()
            || !after_seal.must_not_retire_paths.is_empty()
            || before_text.get(..before_seal.body_start)
                != after_text.get(..after_seal.body_start)
            || before_roles.get(..before_seal.body_start)
                != after_roles.get(..after_seal.body_start)
            || before_text.get(before_seal.body_end..before_seal.end)
                != after_text.get(after_seal.body_end..after_seal.end)
            || before_roles.get(before_seal.body_end..before_seal.end)
                != after_roles.get(after_seal.body_end..after_seal.end)
        {
            return false;
        }

        let mut before_index = 0usize;
        let mut after_index = 0usize;
        while before_index < before_text.len() && after_index < after_text.len() {
            let before_role = before_roles[before_index];
            let after_role = after_roles[after_index];
            if before_role == RandomBody {
                let before_end = before_roles[before_index..]
                    .iter()
                    .position(|role| *role != RandomBody)
                    .map_or(before_roles.len(), |offset| before_index + offset);
                let after_end = if after_role == RandomBody {
                    after_roles[after_index..]
                        .iter()
                        .position(|role| *role != RandomBody)
                        .map_or(after_roles.len(), |offset| after_index + offset)
                } else {
                    after_index
                };
                let before_run = &before_text[before_index..before_end];
                let after_run = &after_text[after_index..after_end];
                if after_run.len() > before_run.len()
                    || before_run.get(..after_run.len()) != Some(after_run)
                {
                    return false;
                }
                original_random_count = original_random_count.saturating_add(before_run.len());
                candidate_random_count = candidate_random_count.saturating_add(after_run.len());
                shortened_run_count += usize::from(after_run.len() < before_run.len());
                before_index = before_end;
                after_index = after_end;
                continue;
            }
            if after_role == RandomBody
                || before_role != after_role
                || before_text[before_index] != after_text[after_index]
            {
                return false;
            }
            before_index += 1;
            after_index += 1;
        }
        if before_index != before_text.len() || after_index != after_text.len() {
            return false;
        }
    }

    candidate_random_count > 0
        && candidate_random_count < original_random_count
        && shortened_run_count > 0
}

/// Build an owner-local S08 reduction only when the warm producer, JOIN, both
/// published payload reads-from edges, both consumer chains, and a unique
/// failure-site remap survive sealed validation.
fn prepare_fragment_s08_warm_handoff_relation_budget_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_s08_warm_handoff(testcase, expected.instance_id) {
        return Vec::new();
    }
    prepare_fragment_owner_relation_body_candidate(
        testcase,
        expected,
        riscv_instruction::fragments::OwnerRandomBodyReductionShape::S08WarmHandoff,
    )
}

/// Recompose one B4/S08/S11/S12/S14 owner at a time. The adapter invokes the instruction
/// crate's checked per-instance reducer; this predicate rechecks the typed
/// cross-hart relation and requires the original failing instruction to map
/// uniquely before the candidate can reach the fresh execution pass.
fn prepare_fragment_owner_relation_body_candidate(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
    shape: riscv_instruction::fragments::OwnerRandomBodyReductionShape,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    let Some(owner) = record
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)
    else {
        return Vec::new();
    };
    let (expected_kind, expected_variant) = shape.binding();
    if owner.kind != expected_kind || owner.variant != expected_variant || owner.body_length <= 1 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut original_program = None;
    let mut selected_site = None;
    let reduced = testcase.with_reduced_fragment_owner_scene_body(
        expected.instance_id,
        shape,
        FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS,
        |program| {
            if program.record.generator_request == original_request {
                original_program = Some(program.clone());
                selected_site = remap_fragment_bug_site(
                    record,
                    &program.record,
                    expected,
                    &expected_instruction,
                );
                return selected_site.is_some();
            }
            let Some(original_program) = original_program.as_ref() else {
                return false;
            };
            let relation_preserved = match shape {
                riscv_instruction::fragments::OwnerRandomBodyReductionShape::B4Roundtrip => {
                    riscv_instruction::fragments::b4_roundtrip_relation_candidate_preserves(
                        original_program,
                        program,
                        expected.instance_id,
                    )
                    .unwrap_or(false)
                }
                riscv_instruction::fragments::OwnerRandomBodyReductionShape::S08WarmHandoff => {
                    riscv_instruction::fragments::s08_warm_handoff_relation_candidate_preserves(
                        original_program,
                        program,
                        expected.instance_id,
                    )
                    .unwrap_or(false)
                }
                riscv_instruction::fragments::OwnerRandomBodyReductionShape::S11ControlDependency => {
                    riscv_instruction::fragments::s11_control_dependency_relation_candidate_preserves(
                        original_program,
                        program,
                        expected.instance_id,
                    )
                    .unwrap_or(false)
                }
                riscv_instruction::fragments::OwnerRandomBodyReductionShape::S14ControlAmo => {
                    riscv_instruction::fragments::s14_control_amo_relation_candidate_preserves(
                        original_program,
                        program,
                        expected.instance_id,
                    )
                    .unwrap_or(false)
                }
                riscv_instruction::fragments::OwnerRandomBodyReductionShape::S12Ppo13 => {
                    riscv_instruction::fragments::s12_ppo13_relation_candidate_preserves(
                        original_program,
                        program,
                        expected.instance_id,
                    )
                    .unwrap_or(false)
                }
                riscv_instruction::fragments::OwnerRandomBodyReductionShape::S17CodePublish => {
                    let before = s17_code_publish_evidence_by_instance(&original_program.record);
                    let after = s17_code_publish_evidence_by_instance(&program.record);
                    before.zip(after).is_some_and(|(before, after)| {
                        riscv_instruction::fragments::owner_random_body_candidate_preserves(
                            original_program,
                            program,
                            expected.instance_id,
                        )
                        .unwrap_or(false)
                            && s17_code_publish_contract_preserved(
                                &before,
                                &after,
                                expected.instance_id,
                            )
                    })
                }
                riscv_instruction::fragments::OwnerRandomBodyReductionShape::S18LeafPte => {
                    riscv_instruction::fragments::owner_random_body_candidate_preserves(
                        original_program,
                        program,
                        expected.instance_id,
                    )
                    .unwrap_or(false)
                }
                riscv_instruction::fragments::OwnerRandomBodyReductionShape::RegisterChain => {
                    return false;
                }
            };
            if !relation_preserved || !same_fragment_identities(record, &program.record) {
                return false;
            }
            let Some(candidate_site) = remap_fragment_bug_site(
                record,
                &program.record,
                expected,
                &expected_instruction,
            ) else {
                return false;
            };
            selected_site = Some(candidate_site);
            true
        },
    );
    let Ok((candidate, metadata)) = reduced else {
        return Vec::new();
    };
    if metadata.owner_instance_id != expected.instance_id
        || metadata.shape != expected_variant
        || metadata.reduced_body_length >= metadata.original_body_length
        || candidate.test_traceable_len() >= testcase.test_traceable_len()
    {
        return Vec::new();
    }
    selected_site
        .map(|site| vec![(candidate, site)])
        .unwrap_or_default()
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct S17CodePublishAccessEvidence {
    hart_id: u32,
    instruction: String,
    byte_offset: u64,
    width_bytes: u8,
    write: bool,
    poll: bool,
    invariant: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct S17CodePublishPollEvidence {
    hart_id: u32,
    byte_offset: u64,
    width_bytes: u8,
    destination_register: u8,
    published_value: u64,
    load_instruction: String,
    branch_instruction: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct S17CodePublishRestoreEvidence {
    hart_id: u32,
    operation: String,
    byte_offset: Option<u64>,
    value: Option<u64>,
    instruction: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct S17CodePublishCallEvidence {
    hart_id: u32,
    return_register: u8,
    result_register: u8,
    call_instruction: String,
    consumer_instruction: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct S17CodePublishVersionEvidence {
    version: u32,
    mode: riscv_instruction_types::FragmentCodeVersionMode,
    random_alu_instruction_count: usize,
    randomization_fallback_reason: Option<String>,
    slot_offset: u64,
    size_bytes: u32,
    instructions: Vec<String>,
    bytes: Vec<u8>,
    toolchain_fingerprint: String,
    artifact_symbol: String,
    installation_hart: u32,
    installation_sites: Vec<S17CodePublishAccessEvidence>,
    execution_hart: u32,
    fence_i_instruction: String,
    calls: Vec<S17CodePublishCallEvidence>,
    restores_baseline: bool,
}

/// Ordinal-independent evidence for the S17 installed-code artifact and its
/// source-level protocol envelope. BODY budget recomposition may shift local
/// ordinals, so this deliberately records logical order and instruction/access
/// identity rather than using old ordinals as edit coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
struct S17CodePublishEvidence {
    fixed_phase_instructions: Vec<Vec<Vec<String>>>,
    random_body_sites_by_hart: Vec<usize>,
    accesses: Vec<S17CodePublishAccessEvidence>,
    polls: Vec<S17CodePublishPollEvidence>,
    restorations: Vec<S17CodePublishRestoreEvidence>,
    versions: Vec<S17CodePublishVersionEvidence>,
}

fn fragment_owner_is_s17_code_publish(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::OrderedShared
                && fragment.variant == "code-version-publish"
        })
}

/// Whether the retained failure belongs to the active S18 leaf-PTE
/// translation lifecycle. Generic BODY reduction could otherwise alter its
/// page-data producer, PTE version, targeted invalidation, or translated
/// load/consumer phase before the retained mismatch is rechecked.
fn fragment_owner_is_s18_leaf_pte(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::OrderedShared
                && fragment.variant == "leaf-pte-publish"
        })
}

/// Whether the retained failure belongs to the active S19 expected page-fault
/// recovery scene. Its exact fault/resume witness and peer-mediated parent-PTE
/// repair must survive any optional post-recovery BODY reduction.
fn fragment_owner_is_s19_expected_page_fault(
    testcase: &GeneratedTestCase,
    owner_id: u64,
) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::OrderedShared
                && fragment.variant == "expected-page-fault"
        })
}

/// Whether the retained failure belongs to an active S20 CMO preservation
/// lifecycle. Its byte image, CMO envelope, publication and full peer snapshot
/// must remain intact while optional randomized update chains shrink.
fn fragment_owner_is_s20_cmo_preserve(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::OrderedShared
                && fragment.variant == "cmo-preserve"
        })
}

/// Whether the retained failure belongs to the active S01 byte-lane scene.
/// Its lane ownership, join snapshot and post-join consumer must remain
/// materialized while repeated byte-lane iterations shrink.
fn fragment_owner_is_s01_byte_lane(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::SharedRead
                && fragment.variant == "byte-lane-split"
        })
}

/// Whether the retained failure belongs to S02's partial-store-forwarding
/// merge. The three per-hart stores, merged load, byte-source graph, and live
/// consumer form one protected relation and must not enter generic ALU or
/// request-wide BODY recomposition.
fn fragment_owner_is_s02_store_merge(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::PrivateMem
                && fragment.variant == "store-merge"
        })
}

/// Whether the retained failure belongs to B2's owner-local shared-table
/// reader. The table-load/ordinary-consumer iterations are reduced as a
/// paired prefix while the frozen shared table and protocol stay fixed.
fn fragment_owner_is_b2_shared_table_read(
    testcase: &GeneratedTestCase,
    owner_id: u64,
) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::SharedRead
                && fragment.variant == "shared-table-read"
        })
}

/// Whether the retained failure belongs to S04's static VA alias owner. The
/// final VA/PA relation and both harts' iteration prefixes must be reduced as
/// one closed fragment, never by generic ALU or request-wide BODY rewriting.
fn fragment_owner_is_s04_static_alias(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::OrderedShared
                && fragment.variant == "static-va-alias"
        })
}

/// Whether the retained failure belongs to the B1 AddressLate producer-to-
/// access relation. Detection uses both the persisted request and the
/// per-instance Scene claim so older records with either one available still
/// bypass generic focused-ALU and request-wide BODY recomposition.
fn fragment_owner_is_b1_address_late(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    let Some(fragment) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
    else {
        return false;
    };
    if fragment.kind != riscv_instruction_types::FragmentKind::PrivateMem
        || fragment.variant != "private-memory-mix"
    {
        return false;
    }

    let request_claims_address_late = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| serde_json::from_str::<serde_json::Value>(&record.generator_request).ok())
        .and_then(|request| {
            request
                .get("focus_dataflow_relation")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        })
        .is_some_and(|goal| goal == "address_late");
    let scene_claims_address_late = fragment
        .scene_ir_json
        .as_deref()
        .and_then(|scene| serde_json::from_str::<serde_json::Value>(scene).ok())
        .and_then(|scene| {
            scene
                .get("memory_dataflow_relation")
                .and_then(|relation| relation.get("goal"))
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        })
        .is_some_and(|goal| goal == "address_late");
    request_claims_address_late || scene_claims_address_late
}

/// Whether a retained failure belongs to an ordinary, unfocused B1
/// `PrivateMem/private-memory-mix` instance. AddressLate has its own typed
/// access-unit reducer and must not be routed through this shape.
fn fragment_owner_is_b1_private_memory_mix(
    testcase: &GeneratedTestCase,
    owner_id: u64,
) -> bool {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return false;
    };
    let Some(fragment) = record
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == owner_id)
    else {
        return false;
    };
    let request_is_unfocused = serde_json::from_str::<riscv_instruction::fragments::FragmentProgramRequest>(
        &record.generator_request,
    )
    .is_ok_and(|request| {
        request.focus_alu_opcode.is_none()
            && request.focus_amo_opcode.is_none()
            && request.focus_memory_opcode.is_none()
            && request.focus_fp_opcode.is_none()
            && request.focus_vector_opcode.is_none()
            && request.focus_branch_opcode.is_none()
            && request.focus_variant.is_none()
            && request.focus_dataflow_relation.is_none()
    });
    fragment.kind == riscv_instruction_types::FragmentKind::PrivateMem
        && fragment.variant == "private-memory-mix"
        && !fragment_owner_is_b1_address_late(testcase, owner_id)
        && request_is_unfocused
}

/// Whether the retained failure belongs to a private split-access contract.
/// S05 is persisted as `cross-page-access`; the related PRIVATE_MEM stress
/// shape is persisted as `split-access`. Both require complete grouped access
/// units and must not fall through to request-wide BODY recomposition.
fn fragment_owner_is_s05_split_access(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::PrivateMem
                && matches!(fragment.variant.as_str(), "split-access" | "cross-page-access")
        })
}

/// Whether the retained failure belongs to S07's known shared-byte image.
/// The scenario is emitted as StableUpdate/known-image-mirror; its fixed K,
/// invariant AMO updates, and optional random AMOOR consumer are protected
/// together from generic budget recomposition.
fn fragment_owner_is_s07_known_image(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::StableUpdate
                && fragment.variant == "known-image-mirror"
        })
}

/// Whether the retained failure belongs to a B3 stable-update variant with a
/// paired post-update GPR consumer span. The reducer leaves the shared-image
/// initializer, invariant write stream, and fixed protocol untouched.
fn fragment_owner_is_b3_stable_update_consumer(
    testcase: &GeneratedTestCase,
    owner_id: u64,
) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::StableUpdate
                && matches!(
                    fragment.variant.as_str(),
                    "runtime-init-invariant"
                        | "invariant-shared-update"
                        | "mixed-width-mirror"
                        | "same-value-echo"
                )
        })
}

/// Whether the retained failure belongs to S21's ordered FP-rounding capsule.
/// The final FP target, conversion/consumer and FP-CSR restoration are a
/// single versioned relation for reducer dispatch purposes.
fn fragment_owner_is_s21_fp_rounding(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::OrderedShared
                && fragment.variant == "fp-rounding"
        })
}

/// Whether the retained failure belongs to S22's frozen-vector probe
/// capsule. Its selected vector geometry, full-register memory round-trip,
/// and system-state restoration must remain bound together.
fn fragment_owner_is_s22_vector_frozen(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::OrderedShared
                && fragment.variant == "vector-frozen"
        })
}

/// Whether the retained failure belongs to S06's false-sharing scene. Its
/// two private-lane owners, common-line JOIN, peer-owned word snapshots and
/// pre-JOIN pressure steps form one cross-hart relation.
fn fragment_owner_is_s06_false_sharing(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::OrderedShared
                && fragment.variant == "false-sharing"
        })
}

/// Independently recheck the typed S06 per-instance tail-iteration transform.
fn s06_false_sharing_relation_candidate_preserves(
    original: &riscv_instruction::fragments::ComposedFragmentProgram,
    candidate: &riscv_instruction::fragments::ComposedFragmentProgram,
    owner_instance_id: u64,
) -> bool {
    riscv_instruction::fragments::s06_false_sharing_candidate_preserves(
        original,
        candidate,
        owner_instance_id,
    )
    .unwrap_or(false)
}

/// Independently recheck the sealed B1 AddressLate access-unit transform.
fn b1_address_late_candidate_preserves(
    original: &riscv_instruction::fragments::ComposedFragmentProgram,
    candidate: &riscv_instruction::fragments::ComposedFragmentProgram,
    owner_instance_id: u64,
) -> bool {
    riscv_instruction::fragments::b1_address_late_candidate_preserves(
        original,
        candidate,
        owner_instance_id,
    )
    .unwrap_or(false)
}

/// Offer success-preserving reductions that remove only a paired suffix of
/// complete B1 AddressLate access units. Each proposal keeps its static
/// failure instruction uniquely remappable and carries the normal fresh-pass
/// validation requirements.
fn prepare_fragment_b1_address_late_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_b1_address_late(testcase, expected.instance_id) {
        return Vec::new();
    }
    let Some(owner) = record
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)
    else {
        return Vec::new();
    };
    if owner.body_length <= 1 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut candidates = Vec::new();
    let mut last_retained_units = 0usize;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut original_program = None;
        let mut selected_units = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_b1_address_late_access_units(
            expected.instance_id,
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    original_program = Some(program.clone());
                    return true;
                }
                let Some(original_program) = original_program.as_ref() else {
                    return false;
                };
                if !same_fragment_identities(record, &program.record)
                    || !b1_address_late_candidate_preserves(
                        original_program,
                        program,
                        expected.instance_id,
                    )
                {
                    return false;
                }
                let Some(candidate_owner) = program
                    .record
                    .fragments
                    .iter()
                    .find(|fragment| fragment.instance_id == expected.instance_id)
                else {
                    return false;
                };
                if candidate_owner.body_length <= last_retained_units {
                    return false;
                }
                let Some(candidate_site) = remap_fragment_bug_site(
                    record,
                    &program.record,
                    expected,
                    &expected_instruction,
                ) else {
                    return false;
                };
                selected_units = Some(candidate_owner.body_length);
                selected_site = Some(candidate_site);
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions =
            remaining_recompositions.saturating_sub(metadata.candidate_attempts);
        let Some(retained_units) = selected_units else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_retained_units = retained_units;
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

/// Independently recheck the ordinary B1 private-memory-mix owner transform.
fn b1_private_memory_mix_candidate_preserves(
    original: &riscv_instruction::fragments::ComposedFragmentProgram,
    candidate: &riscv_instruction::fragments::ComposedFragmentProgram,
    owner_instance_id: u64,
) -> bool {
    riscv_instruction::fragments::b1_private_memory_mix_candidate_preserves(
        original,
        candidate,
        owner_instance_id,
    )
    .unwrap_or(false)
}

/// Offer owner-local reductions that remove only complete ordinary B1
/// private-memory-mix iterations. INIT, resources, peers, fixed protocol and
/// the request-wide budget stay fixed; every proposal must preserve a uniquely
/// remappable failure site before the standard fresh checked pass.
fn prepare_fragment_b1_private_memory_mix_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_b1_private_memory_mix(testcase, expected.instance_id) {
        return Vec::new();
    }
    let Some(owner) = record
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)
    else {
        return Vec::new();
    };
    if owner.body_length <= 1 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut candidates = Vec::new();
    let mut last_retained_iterations = 0usize;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut original_program = None;
        let mut selected_iterations = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_b1_private_memory_mix(
            expected.instance_id,
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    original_program = Some(program.clone());
                    return true;
                }
                let Some(original_program) = original_program.as_ref() else {
                    return false;
                };
                if !same_fragment_identities(record, &program.record)
                    || !b1_private_memory_mix_candidate_preserves(
                        original_program,
                        program,
                        expected.instance_id,
                    )
                {
                    return false;
                }
                let Some(candidate_owner) = program
                    .record
                    .fragments
                    .iter()
                    .find(|fragment| fragment.instance_id == expected.instance_id)
                else {
                    return false;
                };
                if candidate_owner.body_length <= last_retained_iterations
                    || candidate_owner.body_length >= owner.body_length
                {
                    return false;
                }
                let Some(candidate_site) = remap_fragment_owner_random_body_bug_site(
                    record,
                    &program.record,
                    expected,
                    &expected_instruction,
                ) else {
                    return false;
                };
                selected_iterations = Some(candidate_owner.body_length);
                selected_site = Some(candidate_site);
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions =
            remaining_recompositions.saturating_sub(metadata.candidate_attempts);
        let Some(retained_iterations) = selected_iterations else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_retained_iterations = retained_iterations;
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

/// Offer success-preserving reductions that remove only complete paired tail
/// iterations from the S07 known-image mirror. The retained failure site must
/// map uniquely, and the typed reducer independently checks the fixed K
/// image, invariant access events, random AMOOR consumer chain and every
/// non-owner fragment before a candidate is proposed.
fn prepare_fragment_s07_known_image_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_s07_known_image(testcase, expected.instance_id) {
        return Vec::new();
    }
    let Some(owner) = record
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)
    else {
        return Vec::new();
    };
    if owner.body_length <= 1 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut candidates = Vec::new();
    let mut last_retained_iterations = 0usize;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut original_program = None;
        let mut selected_iterations = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_s07_known_image_iterations(
            expected.instance_id,
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    original_program = Some(program.clone());
                    return true;
                }
                let Some(original_program) = original_program.as_ref() else {
                    return false;
                };
                if !same_fragment_identities(record, &program.record)
                    || !riscv_instruction::fragments::s07_known_image_candidate_preserves(
                        original_program,
                        program,
                        expected.instance_id,
                    )
                    .unwrap_or(false)
                {
                    return false;
                }
                let Some(candidate_owner) = program
                    .record
                    .fragments
                    .iter()
                    .find(|fragment| fragment.instance_id == expected.instance_id)
                else {
                    return false;
                };
                if candidate_owner.body_length <= last_retained_iterations {
                    return false;
                }
                let Some(candidate_site) = remap_fragment_bug_site(
                    record,
                    &program.record,
                    expected,
                    &expected_instruction,
                ) else {
                    return false;
                };
                selected_iterations = Some(candidate_owner.body_length);
                selected_site = Some(candidate_site);
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions =
            remaining_recompositions.saturating_sub(metadata.candidate_attempts);
        let Some(retained_iterations) = selected_iterations else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_retained_iterations = retained_iterations;
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

/// Offer success-preserving S21 candidates by shortening only the owning
/// `fp-rounding` target prefix. The instruction-crate gate retains schema-30
/// V29 target/conversion/GPR-consumer evidence and unchanged fixed FP/CSR
/// setup, cleanup and accesses; the failure site must still remap uniquely.
fn prepare_fragment_s21_fp_rounding_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_s21_fp_rounding(testcase, expected.instance_id) {
        return Vec::new();
    }
    let Some(owner) = record
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)
    else {
        return Vec::new();
    };
    if owner.body_length <= 1 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut candidates = Vec::new();
    let mut last_target_count = 0usize;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut original_program = None;
        let mut selected_target_count = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_s21_fp_rounding(
            expected.instance_id,
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    original_program = Some(program.clone());
                    return true;
                }
                let Some(original_program) = original_program.as_ref() else {
                    return false;
                };
                if !same_fragment_identities(record, &program.record)
                    || !riscv_instruction::fragments::s21_fp_rounding_candidate_preserves(
                        original_program,
                        program,
                        expected.instance_id,
                    )
                    .unwrap_or(false)
                {
                    return false;
                }
                let Some(candidate_owner) = program
                    .record
                    .fragments
                    .iter()
                    .find(|fragment| fragment.instance_id == expected.instance_id)
                else {
                    return false;
                };
                if candidate_owner.body_length <= last_target_count {
                    return false;
                }
                let Some(candidate_site) = remap_fragment_bug_site(
                    record,
                    &program.record,
                    expected,
                    &expected_instruction,
                ) else {
                    return false;
                };
                selected_target_count = Some(candidate_owner.body_length);
                selected_site = Some(candidate_site);
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions =
            remaining_recompositions.saturating_sub(metadata.candidate_attempts);
        let Some(target_count) = selected_target_count else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_target_count = target_count;
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

/// Return S22's paired post-restore consumer budget from schema-34 Scene
/// evidence. Missing, uneven, duplicate, or malformed spans are not candidates.
fn s22_vector_frozen_consumer_budget(
    fragment: &riscv_instruction_types::FragmentInstanceRecord,
) -> Option<usize> {
    let scene: serde_json::Value = serde_json::from_str(fragment.scene_ir_json.as_deref()?).ok()?;
    if scene
        .get("scene_ir_schema_version")
        .and_then(serde_json::Value::as_u64)?
        < 34
    {
        return None;
    }
    let spans = scene.get("emitter_spans")?.as_array()?;
    let mut selected = spans
        .iter()
        .filter(|span| {
            span.get("slot_id").and_then(serde_json::Value::as_str)
                == Some("vector-post-restore-gpr-consumer")
        })
        .map(|span| -> Option<(u64, usize)> {
            let hart = span.get("hart_id")?.as_u64()?;
            let first = span.get("first_ordinal")?.as_u64()? as usize;
            let end = span.get("end_ordinal")?.as_u64()? as usize;
            (end > first).then_some((hart, end - first))
        })
        .collect::<Option<Vec<_>>>()?;
    selected.sort_unstable();
    if selected.len() != 2
        || selected[0].0 != 0
        || selected[1].0 != 1
        || selected[0].1 == 0
        || selected[0].1 != selected[1].1
    {
        return None;
    }
    Some(selected[0].1)
}

/// Offer owner-local S22 candidates that shorten only the paired GPR tail
/// after vector-state restoration. The typed reducer preserves the vector
/// probe, V15 full-register byte relation, all accesses and CSR restoration;
/// the retained failure site must still remap uniquely before a fresh pass.
fn prepare_fragment_s22_vector_frozen_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_s22_vector_frozen(testcase, expected.instance_id) {
        return Vec::new();
    }
    let Some(owner) = record
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)
    else {
        return Vec::new();
    };
    let Some(original_consumer_budget) = s22_vector_frozen_consumer_budget(owner) else {
        return Vec::new();
    };
    if original_consumer_budget <= 1 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut candidates = Vec::new();
    let mut last_budget = 0usize;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut original_program = None;
        let mut selected_budget = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_s22_vector_frozen_consumer_tail(
            expected.instance_id,
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    original_program = Some(program.clone());
                    return true;
                }
                let Some(original_program) = original_program.as_ref() else {
                    return false;
                };
                if !same_fragment_identities(record, &program.record)
                    || !riscv_instruction::fragments::s22_vector_frozen_consumer_candidate_preserves(
                        original_program,
                        program,
                        expected.instance_id,
                    )
                    .unwrap_or(false)
                {
                    return false;
                }
                let Some(candidate_owner) = program
                    .record
                    .fragments
                    .iter()
                    .find(|fragment| fragment.instance_id == expected.instance_id)
                else {
                    return false;
                };
                let Some(candidate_budget) =
                    s22_vector_frozen_consumer_budget(candidate_owner)
                else {
                    return false;
                };
                if candidate_budget >= original_consumer_budget || candidate_budget <= last_budget
                {
                    return false;
                }
                let Some(candidate_site) = remap_fragment_bug_site(
                    record,
                    &program.record,
                    expected,
                    &expected_instruction,
                ) else {
                    return false;
                };
                selected_budget = Some(candidate_budget);
                selected_site = Some(candidate_site);
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions =
            remaining_recompositions.saturating_sub(metadata.candidate_attempts);
        let Some(budget) = selected_budget else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_budget = budget;
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

/// Return B3's paired recursive-result-consumer budget from the persisted
/// emitter spans. Missing, duplicate, uneven, or malformed evidence is not a
/// reduction candidate.
fn b3_stable_update_consumer_budget(
    fragment: &riscv_instruction_types::FragmentInstanceRecord,
) -> Option<usize> {
    let scene: serde_json::Value = serde_json::from_str(fragment.scene_ir_json.as_deref()?).ok()?;
    if scene
        .get("scene_ir_schema_version")
        .and_then(serde_json::Value::as_u64)?
        < 29
    {
        return None;
    }
    let slot_id = match fragment.variant.as_str() {
        "runtime-init-invariant" => "b3-runtime-init-result-consumer",
        "invariant-shared-update" | "mixed-width-mirror" | "same-value-echo" => {
            "b3-stable-update-result-consumer"
        }
        _ => return None,
    };
    let spans = scene.get("emitter_spans")?.as_array()?;
    let mut selected = spans
        .iter()
        .filter(|span| {
            span.get("slot_id").and_then(serde_json::Value::as_str)
                == Some(slot_id)
        })
        .map(|span| -> Option<(u64, usize)> {
            let hart = span.get("hart_id")?.as_u64()?;
            let first = span.get("first_ordinal")?.as_u64()? as usize;
            let end = span.get("end_ordinal")?.as_u64()? as usize;
            (end > first).then_some((hart, end - first))
        })
        .collect::<Option<Vec<_>>>()?;
    selected.sort_unstable();
    if selected.len() != 2
        || selected[0] != (0, selected[0].1)
        || selected[1] != (1, selected[0].1)
    {
        return None;
    }
    Some(selected[0].1)
}

/// Offer owner-local B3 candidates that shorten only the recursive
/// update-result consumer chain. The instruction-crate validator independently
/// checks the paired span, dataflow edges, INIT/shared image, and unchanged
/// access manifest before the retained failure site is remapped.
fn prepare_fragment_b3_stable_update_consumer_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_b3_stable_update_consumer(testcase, expected.instance_id) {
        return Vec::new();
    }
    let Some(owner) = record
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)
    else {
        return Vec::new();
    };
    let Some(original_consumer_budget) = b3_stable_update_consumer_budget(owner) else {
        return Vec::new();
    };
    if original_consumer_budget <= 1 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut candidates = Vec::new();
    let mut last_budget = 0usize;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut original_program = None;
        let mut selected_budget = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_b3_stable_update_consumer(
            expected.instance_id,
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    original_program = Some(program.clone());
                    return true;
                }
                let Some(original_program) = original_program.as_ref() else {
                    return false;
                };
                if !same_fragment_identities(record, &program.record)
                    || !riscv_instruction::fragments::b3_stable_update_consumer_candidate_preserves(
                        original_program,
                        program,
                        expected.instance_id,
                    )
                    .unwrap_or(false)
                {
                    return false;
                }
                let Some(candidate_owner) = program
                    .record
                    .fragments
                    .iter()
                    .find(|fragment| fragment.instance_id == expected.instance_id)
                else {
                    return false;
                };
                let Some(candidate_budget) = b3_stable_update_consumer_budget(candidate_owner) else {
                    return false;
                };
                if candidate_budget >= original_consumer_budget || candidate_budget <= last_budget {
                    return false;
                }
                let Some(candidate_site) = remap_fragment_bug_site(
                    record,
                    &program.record,
                    expected,
                    &expected_instruction,
                ) else {
                    return false;
                };
                selected_budget = Some(candidate_budget);
                selected_site = Some(candidate_site);
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions = remaining_recompositions
            .saturating_sub(metadata.candidate_attempts);
        let Some(consumer_budget) = selected_budget else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_budget = consumer_budget;
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

/// Offer success-preserving reductions that remove complete paired tail
/// iterations from the S05 split-access or cross-page-access owner. Candidate
/// spans, byte trajectories, full readback consumers and fixed skeleton are
/// checked independently before the original failure ordinal is remapped.
fn prepare_fragment_s05_access_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_s05_split_access(testcase, expected.instance_id) {
        return Vec::new();
    }
    let Some(owner) = record
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)
    else {
        return Vec::new();
    };
    if owner.body_length <= 1 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut candidates = Vec::new();
    let mut last_retained_iterations = 0usize;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut original_program = None;
        let mut selected_iterations = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_s05_access_iterations(
            expected.instance_id,
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    original_program = Some(program.clone());
                    return true;
                }
                let Some(original_program) = original_program.as_ref() else {
                    return false;
                };
                if !same_fragment_identities(record, &program.record)
                    || !riscv_instruction::fragments::s05_access_candidate_preserves(
                        original_program,
                        program,
                        expected.instance_id,
                    )
                    .unwrap_or(false)
                {
                    return false;
                }
                let Some(candidate_owner) = program
                    .record
                    .fragments
                    .iter()
                    .find(|fragment| fragment.instance_id == expected.instance_id)
                else {
                    return false;
                };
                if candidate_owner.body_length <= last_retained_iterations {
                    return false;
                }
                let Some(candidate_site) = remap_fragment_bug_site(
                    record,
                    &program.record,
                    expected,
                    &expected_instruction,
                ) else {
                    return false;
                };
                selected_iterations = Some(candidate_owner.body_length);
                selected_site = Some(candidate_site);
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions =
            remaining_recompositions.saturating_sub(metadata.candidate_attempts);
        let Some(retained_iterations) = selected_iterations else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_retained_iterations = retained_iterations;
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

fn prepare_fragment_s06_false_sharing_relation_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_s06_false_sharing(testcase, expected.instance_id) {
        return Vec::new();
    }
    let Some(owner) = record
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)
    else {
        return Vec::new();
    };
    if owner.body_length <= 1 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };
    let original_request = record.generator_request.clone();
    let original_iterations = owner.body_length;
    let mut candidates = Vec::new();
    let mut last_iterations = original_iterations;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut original_program = None;
        let mut selected_iterations = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_s06_false_sharing_budget(
            expected.instance_id,
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    original_program = Some(program.clone());
                    return true;
                }
                let Some(original_program) = original_program.as_ref() else {
                    return false;
                };
                if !same_fragment_identities(record, &program.record)
                    || !s06_false_sharing_relation_candidate_preserves(
                        original_program,
                        program,
                        expected.instance_id,
                    )
                {
                    return false;
                }
                let Some(candidate_owner) = program
                    .record
                    .fragments
                    .iter()
                    .find(|fragment| fragment.instance_id == expected.instance_id)
                else {
                    return false;
                };
                if candidate_owner.body_length >= last_iterations {
                    return false;
                }
                let Some(candidate_site) = remap_fragment_bug_site(
                    record,
                    &program.record,
                    expected,
                    &expected_instruction,
                ) else {
                    return false;
                };
                selected_iterations = Some(candidate_owner.body_length);
                selected_site = Some(candidate_site);
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions = remaining_recompositions
            .saturating_sub(metadata.candidate_attempts);
        let Some(candidate_iterations) = selected_iterations else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_iterations = candidate_iterations;
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

/// Build owner-local S02 proposals by removing complete optional paired merge
/// iterations after the fixed first iteration. The instruction crate
/// recomposes and independently validates each candidate relation; this
/// runner uses its typed ordinal remap and forwards only the same retained
/// failure site in a strictly smaller sealed program.
fn prepare_fragment_s02_store_merge_relation_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_s02_store_merge(testcase, expected.instance_id) {
        return Vec::new();
    }
    let Some(original_iterations) = record
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)
        .map(|fragment| fragment.body_length)
    else {
        return Vec::new();
    };
    if original_iterations <= 1 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut candidates = Vec::new();
    let mut last_iterations = None;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut original_program = None;
        let mut selected_iterations = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_s02_store_merge_iterations(
            expected.instance_id,
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    original_program = Some(program.clone());
                    return true;
                }
                let Some(candidate_iterations) = program
                    .record
                    .fragments
                    .iter()
                    .find(|fragment| fragment.instance_id == expected.instance_id)
                    .map(|fragment| fragment.body_length)
                else {
                    return false;
                };
                if candidate_iterations >= original_iterations
                    || last_iterations.is_some_and(|last| candidate_iterations <= last)
                    || !same_fragment_identities(record, &program.record)
                {
                    return false;
                }
                let Some(original_program) = original_program.as_ref() else {
                    return false;
                };
                if !riscv_instruction::fragments::s02_store_merge_candidate_preserves(
                    original_program,
                    program,
                    expected.instance_id,
                )
                .unwrap_or(false)
                {
                    return false;
                }
                let Ok(Some(candidate_ordinal)) =
                    riscv_instruction::fragments::s02_store_merge_remap_ordinal(
                        original_program,
                        program,
                        expected.instance_id,
                        expected.hart_id,
                        expected.ordinal,
                    )
                else {
                    return false;
                };
                if fragment_instruction_at_site(
                    &program.record,
                    expected.instance_id,
                    expected.hart_id,
                    candidate_ordinal,
                ) != Some(expected_instruction.as_str())
                {
                    return false;
                }
                selected_iterations = Some(candidate_iterations);
                selected_site = Some(RetainedBugIdentity {
                    ordinal: candidate_ordinal,
                    ..expected
                });
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions = remaining_recompositions
            .saturating_sub(metadata.candidate_attempts);
        let Some(candidate_iteration_count) = selected_iterations else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_iterations = Some(candidate_iteration_count);
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

/// Build B2 proposals by removing only a complete paired prefix suffix of
/// shared-table reads and their ordinary GPR consumers. The instruction
/// crate proves table-load/consumer span preservation and supplies the exact
/// ordinal remap used to retain the original failing instruction.
fn prepare_fragment_b2_shared_table_read_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_b2_shared_table_read(testcase, expected.instance_id) {
        return Vec::new();
    }
    let Some(original_iterations) = record
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)
        .map(|fragment| fragment.body_length)
    else {
        return Vec::new();
    };
    if original_iterations <= 1 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut candidates = Vec::new();
    let mut last_iterations = None;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut original_program = None;
        let mut selected_iterations = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_shared_table_read(
            expected.instance_id,
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    original_program = Some(program.clone());
                    return true;
                }
                let Some(candidate_iterations) = program
                    .record
                    .fragments
                    .iter()
                    .find(|fragment| fragment.instance_id == expected.instance_id)
                    .map(|fragment| fragment.body_length)
                else {
                    return false;
                };
                if candidate_iterations >= original_iterations
                    || last_iterations.is_some_and(|last| candidate_iterations <= last)
                    || !same_fragment_identities(record, &program.record)
                {
                    return false;
                }
                let Some(original_program) = original_program.as_ref() else {
                    return false;
                };
                if !riscv_instruction::fragments::shared_table_read_candidate_preserves(
                    original_program,
                    program,
                    expected.instance_id,
                )
                .unwrap_or(false)
                {
                    return false;
                }
                let Ok(Some(candidate_ordinal)) =
                    riscv_instruction::fragments::shared_table_read_remap_ordinal(
                        original_program,
                        program,
                        expected.instance_id,
                        expected.hart_id,
                        expected.ordinal,
                    )
                else {
                    return false;
                };
                if fragment_instruction_at_site(
                    &program.record,
                    expected.instance_id,
                    expected.hart_id,
                    candidate_ordinal,
                ) != Some(expected_instruction.as_str())
                {
                    return false;
                }
                selected_iterations = Some(candidate_iterations);
                selected_site = Some(RetainedBugIdentity {
                    ordinal: candidate_ordinal,
                    ..expected
                });
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions = remaining_recompositions
            .saturating_sub(metadata.candidate_attempts);
        let Some(candidate_iterations) = selected_iterations else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_iterations = Some(candidate_iterations);
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

/// Build S04 proposals by shrinking only the owner-local suffix of complete
/// static-alias iterations. The instruction crate remaps the failure through
/// sealed H0 iteration spans and H1 randomized/fixed source-site streams.
fn prepare_fragment_s04_static_alias_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_s04_static_alias(testcase, expected.instance_id) {
        return Vec::new();
    }
    let Some(original_iterations) = record
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)
        .map(|fragment| fragment.body_length)
    else {
        return Vec::new();
    };
    if original_iterations <= 1 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut candidates = Vec::new();
    let mut last_iterations = None;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut original_program = None;
        let mut selected_iterations = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_s04_static_alias_iterations(
            expected.instance_id,
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    original_program = Some(program.clone());
                    return true;
                }
                let Some(candidate_iterations) = program
                    .record
                    .fragments
                    .iter()
                    .find(|fragment| fragment.instance_id == expected.instance_id)
                    .map(|fragment| fragment.body_length)
                else {
                    return false;
                };
                if candidate_iterations >= original_iterations
                    || last_iterations.is_some_and(|last| candidate_iterations <= last)
                    || !same_fragment_identities(record, &program.record)
                {
                    return false;
                }
                let Some(original_program) = original_program.as_ref() else {
                    return false;
                };
                if !riscv_instruction::fragments::s04_static_alias_candidate_preserves(
                    original_program,
                    program,
                    expected.instance_id,
                )
                .unwrap_or(false)
                {
                    return false;
                }
                let Ok(Some(candidate_ordinal)) =
                    riscv_instruction::fragments::s04_static_alias_remap_ordinal(
                        original_program,
                        program,
                        expected.instance_id,
                        expected.hart_id,
                        expected.ordinal,
                    )
                else {
                    return false;
                };
                if fragment_instruction_at_site(
                    &program.record,
                    expected.instance_id,
                    expected.hart_id,
                    candidate_ordinal,
                ) != Some(expected_instruction.as_str())
                {
                    return false;
                }
                selected_iterations = Some(candidate_iterations);
                selected_site = Some(RetainedBugIdentity {
                    ordinal: candidate_ordinal,
                    ..expected
                });
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions = remaining_recompositions
            .saturating_sub(metadata.candidate_attempts);
        let Some(candidate_iteration_count) = selected_iterations else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_iterations = Some(candidate_iteration_count);
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

/// Whether the retained failure belongs to S03's active forwarding-guard
/// producer/store/readback/consumer relation.
fn fragment_owner_is_s03_forwarding_guard(testcase: &GeneratedTestCase, owner_id: u64) -> bool {
    testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
        .and_then(|record| {
            record
                .fragments
                .iter()
                .find(|fragment| fragment.instance_id == owner_id)
        })
        .is_some_and(|fragment| {
            fragment.kind == riscv_instruction_types::FragmentKind::PrivateMem
                && fragment.variant == "forwarding-guard"
        })
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize)]
struct S03RunnerIterationEvidence {
    hart_id: u32,
    iteration: usize,
    write_store_ordinal: usize,
    write_store_version_id: String,
    write_store_data_register: u8,
    write_store_data_producer_ordinal: usize,
    writeback_load_ordinal: Option<usize>,
    writeback_load_source_store_version_id: Option<String>,
    writeback_load_source_byte_count: Option<u8>,
    writeback_load_destination_register: Option<u8>,
    writeback_load_consumer_ordinal: Option<usize>,
    writeback_load_consumer_mnemonic: Option<String>,
    writeback_load_accumulator_writer_ordinal: Option<usize>,
    guard_load_ordinal: usize,
    guard_load_byte_offset: u64,
    guard_load_width_bytes: u8,
    guard_load_source_store_ordinal: usize,
    guard_load_source_store_version: u64,
    guard_load_source_byte_count: u8,
    guard_load_destination_register: u8,
    accumulator_register: u8,
    accumulator_input_writer_ordinal: Option<usize>,
    guard_load_consumer_ordinal: usize,
    guard_load_consumer_mnemonic: String,
    consumer_requires_both_inputs: bool,
}

#[derive(Clone, Debug)]
struct S03RunnerLifecycleEvidence {
    init_instructions_by_hart: Vec<Vec<String>>,
    random_body_instructions_by_hart: Vec<Vec<String>>,
    iterations_by_hart: Vec<Vec<S03RunnerIterationEvidence>>,
}

/// Rebuild the runner-side S03 lifecycle facts needed by the reduction gate.
/// This deliberately consumes the persisted Scene and access manifest rather
/// than trusting the reducer's candidate metadata alone.
fn s03_runner_lifecycle_evidence(
    fragment: &riscv_instruction_types::FragmentInstanceRecord,
) -> Option<S03RunnerLifecycleEvidence> {
    let scene: serde_json::Value =
        serde_json::from_str(fragment.scene_ir_json.as_deref()?).ok()?;
    if scene
        .get("scene_ir_schema_version")
        .and_then(serde_json::Value::as_u64)?
        < 15
    {
        return None;
    }
    let plans = scene
        .get("executable_slot_plans")
        .and_then(serde_json::Value::as_array)?;
    let private_plans = plans
        .iter()
        .filter(|plan| {
            plan.get("slot_kind").and_then(serde_json::Value::as_str)
                == Some("PrivateMemory")
        })
        .collect::<Vec<_>>();
    let [private_plan] = private_plans.as_slice() else {
        return None;
    };
    let contract = private_plan.get("contract")?;
    if contract.get("id").and_then(serde_json::Value::as_str)
        != Some("scene.private-memory.scalar-and-amo")
        || contract
            .get("operation_budget")
            .and_then(serde_json::Value::as_u64)?
            != fragment.body_length as u64
    {
        return None;
    }
    let raw_iterations = contract
        .get("forwarding_guard_iterations")
        .and_then(serde_json::Value::as_array)?;
    if raw_iterations.len() != fragment.body_length.checked_mul(2)?
        || fragment.seals.len() != 2
        || fragment.instruction_roles.len() != 2
        || fragment.instruction_manifest.len() != 2
    {
        return None;
    }

    let mut init_instructions_by_hart = Vec::with_capacity(2);
    let mut random_body_instructions_by_hart = Vec::with_capacity(2);
    for hart in 0..2usize {
        let traceable = fragment.instruction_manifest[hart]
            .iter()
            .filter(|instruction| {
                riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(
                    instruction,
                )
            })
            .cloned()
            .collect::<Vec<_>>();
        let seal = &fragment.seals[hart];
        let roles = &fragment.instruction_roles[hart];
        if traceable.len() != seal.end
            || roles.len() != seal.end
            || seal.init_end > seal.body_start
            || seal.body_start >= seal.body_end
            || seal.body_end > seal.end
        {
            return None;
        }
        init_instructions_by_hart.push(traceable[..seal.init_end].to_vec());
        random_body_instructions_by_hart.push(
            (seal.body_start..seal.body_end)
                .filter(|ordinal| {
                    roles[*ordinal]
                        == riscv_instruction_types::FragmentInstructionRole::RandomBody
                })
                .map(|ordinal| traceable[ordinal].clone())
                .collect(),
        );
    }

    let mut iterations_by_hart = vec![Vec::new(), Vec::new()];
    for raw in raw_iterations {
        let iteration: S03RunnerIterationEvidence =
            serde_json::from_value(raw.clone()).ok()?;
        let hart = usize::try_from(iteration.hart_id).ok()?;
        iterations_by_hart.get_mut(hart)?.push(iteration);
    }
    for (hart, iterations) in iterations_by_hart.iter_mut().enumerate() {
        iterations.sort_by_key(|iteration| iteration.iteration);
        if iterations.len() != fragment.body_length
            || iterations.iter().enumerate().any(|(index, iteration)| {
                iteration.hart_id != hart as u32 || iteration.iteration != index
            })
        {
            return None;
        }
    }

    let access_at = |hart_id: u32, ordinal: usize, write: bool| {
        let mut matches = fragment.accesses.iter().filter(|access| {
            access.hart_id == hart_id
                && access.traceable_ordinal == ordinal
                && access.write == write
                && !access.poll
        });
        let access = matches.next()?;
        matches.next().is_none().then_some(access)
    };
    for (hart, iterations) in iterations_by_hart.iter().enumerate() {
        let seal = &fragment.seals[hart];
        let roles = &fragment.instruction_roles[hart];
        let is_random = |ordinal: usize| {
            ordinal >= seal.body_start
                && ordinal < seal.body_end
                && roles.get(ordinal)
                    == Some(&riscv_instruction_types::FragmentInstructionRole::RandomBody)
        };
        let is_required = |ordinal: usize| {
            ordinal >= seal.body_start
                && ordinal < seal.body_end
                && roles.get(ordinal)
                    == Some(&riscv_instruction_types::FragmentInstructionRole::RequiredStep)
        };
        for iteration in iterations {
            let writeback_load = iteration.writeback_load_ordinal?;
            let writeback_source = iteration
                .writeback_load_source_store_version_id
                .as_deref()?;
            let writeback_bytes = iteration.writeback_load_source_byte_count?;
            let writeback_consumer = iteration.writeback_load_consumer_ordinal?;
            let writeback_mnemonic = iteration
                .writeback_load_consumer_mnemonic
                .as_deref()?;
            let accumulator_writer = iteration.writeback_load_accumulator_writer_ordinal?;
            if iteration.write_store_data_register == 0
                || iteration.guard_load_destination_register == 0
                || iteration.writeback_load_destination_register == Some(0)
                || iteration.write_store_version_id.is_empty()
                || iteration.guard_load_source_byte_count != iteration.guard_load_width_bytes
                || writeback_source != iteration.write_store_version_id
                || writeback_mnemonic.is_empty()
                || iteration.guard_load_consumer_mnemonic.is_empty()
                || iteration.write_store_data_producer_ordinal >= iteration.write_store_ordinal
                || iteration.write_store_ordinal >= writeback_load
                || writeback_load >= writeback_consumer
                || writeback_consumer >= iteration.guard_load_ordinal
                || iteration.guard_load_ordinal >= iteration.guard_load_consumer_ordinal
                || !is_random(iteration.write_store_data_producer_ordinal)
                || !is_required(iteration.write_store_ordinal)
                || !is_required(writeback_load)
                || !is_random(writeback_consumer)
                || !is_random(accumulator_writer)
                || !is_required(iteration.guard_load_ordinal)
                || !is_random(iteration.guard_load_consumer_ordinal)
                || iteration.consumer_requires_both_inputs
                    != iteration.accumulator_input_writer_ordinal.is_some()
                || iteration
                    .accumulator_input_writer_ordinal
                    .is_some_and(|ordinal| !is_random(ordinal))
                || writeback_bytes == 0
            {
                return None;
            }
            let store = access_at(hart as u32, iteration.write_store_ordinal, true)?;
            let readback = access_at(hart as u32, writeback_load, false)?;
            let guard = access_at(hart as u32, iteration.guard_load_ordinal, false)?;
            let source = access_at(
                hart as u32,
                iteration.guard_load_source_store_ordinal,
                true,
            )?;
            let guard_end = iteration
                .guard_load_byte_offset
                .checked_add(u64::from(iteration.guard_load_width_bytes))?;
            let source_end = source
                .byte_offset
                .checked_add(u64::from(source.width_bytes))?;
            let store_end = store
                .byte_offset
                .checked_add(u64::from(store.width_bytes))?;
            let readback_end = readback
                .byte_offset
                .checked_add(u64::from(readback.width_bytes))?;
            if store.width_bytes == 0
                || iteration.guard_load_width_bytes == 0
                || readback.width_bytes != store.width_bytes
                || readback.byte_offset != store.byte_offset
                || readback.object_id != store.object_id
                || writeback_bytes != store.width_bytes
                || readback_end != store_end
                || guard.byte_offset != iteration.guard_load_byte_offset
                || guard.width_bytes != iteration.guard_load_width_bytes
                || guard.object_id != store.object_id
                || guard.object_id != source.object_id
                || source.hart_id != hart as u32
                || source.traceable_ordinal >= seal.init_end
                || fragment.instruction_roles[hart]
                    .get(iteration.guard_load_source_store_ordinal)
                    != Some(&riscv_instruction_types::FragmentInstructionRole::RequiredStep)
                || source.byte_offset > iteration.guard_load_byte_offset
                || source_end < guard_end
                || store.byte_offset.checked_add(64) != Some(guard.byte_offset)
            {
                return None;
            }

            // Each guard byte must have exactly one INIT writer, and it must
            // be the typed RequiredStep source on this hart. BODY stores from
            // either hart may not alias any byte in the guard footprint.
            for byte in iteration.guard_load_byte_offset..guard_end {
                let mut init_writers = fragment.accesses.iter().filter(|access| {
                    let writer_hart = access.hart_id as usize;
                    access.write
                        && !access.poll
                        && access.object_id == source.object_id
                        && fragment.seals.get(writer_hart).is_some_and(|writer_seal| {
                            access.traceable_ordinal < writer_seal.init_end
                        })
                        && access.byte_offset <= byte
                        && access
                            .byte_offset
                            .checked_add(u64::from(access.width_bytes))
                            .is_some_and(|end| byte < end)
                });
                let unique = init_writers.next()?;
                if unique.hart_id != hart as u32
                    || unique.traceable_ordinal != iteration.guard_load_source_store_ordinal
                    || init_writers.next().is_some()
                {
                    return None;
                }
            }
            for access in fragment.accesses.iter().filter(|access| {
                let writer_hart = access.hart_id as usize;
                access.write
                    && !access.poll
                    && fragment.seals.get(writer_hart).is_some_and(|writer_seal| {
                        access.traceable_ordinal >= writer_seal.body_start
                            && access.traceable_ordinal < writer_seal.body_end
                    })
            }) {
                let end = access
                    .byte_offset
                    .checked_add(u64::from(access.width_bytes))?;
                if access.object_id == guard.object_id
                    && access.byte_offset < guard_end
                    && iteration.guard_load_byte_offset < end
                {
                    return None;
                }
            }
        }
    }

    Some(S03RunnerLifecycleEvidence {
        init_instructions_by_hart,
        random_body_instructions_by_hart,
        iterations_by_hart,
    })
}

/// Runner-side fail-closed check for an S03 budget candidate. Only complete
/// forwarding iterations may disappear from the tail: both harts retain
/// exact INIT and RandomBody prefixes, the producer/store/readback/consumer
/// records remain exact prefixes, guard bytes keep one INIT source, the
/// write-area-to-guard spacing stays fixed, and no hart gains ownership of a
/// protected byte. The instruction-crate relation checker remains an
/// independent second gate.
fn s03_runner_candidate_preserves(
    original: &riscv_instruction_types::FragmentInstanceRecord,
    candidate: &riscv_instruction_types::FragmentInstanceRecord,
) -> bool {
    if original.kind != riscv_instruction_types::FragmentKind::PrivateMem
        || candidate.kind != riscv_instruction_types::FragmentKind::PrivateMem
        || original.variant != "forwarding-guard"
        || candidate.variant != original.variant
        || original.instance_id != candidate.instance_id
    {
        return false;
    }
    let (Some(before), Some(after)) = (
        s03_runner_lifecycle_evidence(original),
        s03_runner_lifecycle_evidence(candidate),
    ) else {
        return false;
    };
    if candidate.body_length >= original.body_length {
        return false;
    }
    (0..2).all(|hart| {
        before.init_instructions_by_hart[hart] == after.init_instructions_by_hart[hart]
            && after.random_body_instructions_by_hart[hart].len()
                < before.random_body_instructions_by_hart[hart].len()
            && before.random_body_instructions_by_hart[hart]
                .starts_with(&after.random_body_instructions_by_hart[hart])
            && after.iterations_by_hart[hart].len() < before.iterations_by_hart[hart].len()
            && before.iterations_by_hart[hart].starts_with(&after.iterations_by_hart[hart])
    })
}

fn s17_instruction_at<'a>(
    instructions: &'a [String],
    ordinal: usize,
) -> Option<&'a str> {
    instructions.get(ordinal).map(String::as_str)
}

fn s17_mnemonic(instruction: &str) -> &str {
    instruction.split_whitespace().next().unwrap_or("")
}

fn s17_result_consumer_reads(instruction: &str, result_register: u8) -> bool {
    let operands = instruction
        .split_once(char::is_whitespace)
        .filter(|(mnemonic, _)| *mnemonic == "addi")
        .map(|(_, operands)| {
            operands
                .split(',')
                .map(str::trim)
                .collect::<Vec<_>>()
        });
    let Some(operands) = operands else {
        return false;
    };
    if operands.len() != 3 {
        return false;
    }
    let Some(destination) = operands[0].strip_prefix('x') else {
        return false;
    };
    let Some(source) = operands[1].strip_prefix('x') else {
        return false;
    };
    destination.parse::<u8>().is_ok_and(|register| register != 0)
        && source.parse::<u8>().ok() == Some(result_register)
        && operands[2] == "1"
}

/// Rebuild the S17 reduction evidence from the typed per-instance manifest.
/// Missing or malformed artifact, install, call, poll, access, or restoration
/// records make the specialized reducer unavailable; the sealed transform
/// remains the authority for the complete system instruction semantics.
fn s17_code_publish_evidence(
    fragment: &riscv_instruction_types::FragmentInstanceRecord,
) -> Option<S17CodePublishEvidence> {
    use riscv_instruction_types::FragmentInstructionRole;

    if fragment.kind != riscv_instruction_types::FragmentKind::OrderedShared
        || fragment.variant != "code-version-publish"
        || fragment.instruction_manifest.len() != 2
        || fragment.instruction_roles.len() != 2
        || fragment.seals.len() != 2
        || !fragment.dynamic_accesses.is_empty()
    {
        return None;
    }
    let system = fragment.system.as_ref()?;
    if system.code_versions.len() != 3 {
        return None;
    }

    let mut traceable_by_hart = Vec::with_capacity(2);
    let mut fixed_phase_instructions = Vec::with_capacity(2);
    let mut random_body_sites_by_hart = Vec::with_capacity(2);
    for hart in 0..2 {
        let instructions = fragment.instruction_manifest[hart]
            .iter()
            .filter(|instruction| {
                riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(
                    instruction,
                )
            })
            .cloned()
            .collect::<Vec<_>>();
        let roles = &fragment.instruction_roles[hart];
        let seal = &fragment.seals[hart];
        if instructions.len() != roles.len()
            || instructions.len() != seal.end
            || seal.init_end > seal.body_start
            || seal.body_start > seal.body_end
            || seal.body_end > seal.end
        {
            return None;
        }
        let phase_ranges = [
            (0, seal.init_end),
            (seal.init_end, seal.body_start),
            (seal.body_start, seal.body_end),
            (seal.body_end, seal.end),
        ];
        let phase_projection = phase_ranges
            .into_iter()
            .map(|(start, end)| {
                (start..end)
                    .filter(|ordinal| roles[*ordinal] != FragmentInstructionRole::RandomBody)
                    .map(|ordinal| instructions[ordinal].clone())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        random_body_sites_by_hart.push(
            roles
                .iter()
                .filter(|role| **role == FragmentInstructionRole::RandomBody)
                .count(),
        );
        traceable_by_hart.push(instructions);
        fixed_phase_instructions.push(phase_projection);
    }

    let mut accesses = Vec::with_capacity(fragment.accesses.len());
    for access in &fragment.accesses {
        let hart = usize::try_from(access.hart_id).ok()?;
        let instruction = s17_instruction_at(traceable_by_hart.get(hart)?, access.traceable_ordinal)?;
        accesses.push(S17CodePublishAccessEvidence {
            hart_id: access.hart_id,
            instruction: instruction.to_string(),
            byte_offset: access.byte_offset,
            width_bytes: access.width_bytes,
            write: access.write,
            poll: access.poll,
            invariant: access.invariant,
        });
    }

    let mut polls = Vec::with_capacity(fragment.polls.len());
    for poll in &fragment.polls {
        let hart = usize::try_from(poll.hart_id).ok()?;
        let instructions = traceable_by_hart.get(hart)?;
        let load_instruction = s17_instruction_at(instructions, poll.load_ordinal)?;
        let branch_instruction = s17_instruction_at(instructions, poll.branch_ordinal)?;
        if s17_mnemonic(load_instruction) != "lw"
            || !matches!(s17_mnemonic(branch_instruction), "beq" | "bne")
            || poll.width_bytes != 4
        {
            return None;
        }
        polls.push(S17CodePublishPollEvidence {
            hart_id: poll.hart_id,
            byte_offset: poll.byte_offset,
            width_bytes: poll.width_bytes,
            destination_register: poll.destination_register,
            published_value: poll.published_value,
            load_instruction: load_instruction.to_string(),
            branch_instruction: branch_instruction.to_string(),
        });
    }
    polls.sort_by(|left, right| {
        (left.hart_id, left.byte_offset, left.destination_register)
            .cmp(&(right.hart_id, right.byte_offset, right.destination_register))
    });
    if polls.len() != 5
        || polls.iter().filter(|poll| poll.hart_id == 0).count() != 2
        || polls.iter().filter(|poll| poll.hart_id == 1).count() != 3
    {
        return None;
    }

    let mut restorations = Vec::with_capacity(system.restoration.len());
    for restore in &system.restoration {
        let hart = usize::try_from(restore.hart_id).ok()?;
        let instruction = s17_instruction_at(
            traceable_by_hart.get(hart)?,
            restore.instruction_ordinal,
        )?;
        match restore.operation.as_str() {
            "code-baseline-store" if s17_mnemonic(instruction) == "sw" => {}
            "fence.i" if instruction.trim() == "fence.i" => {}
            _ => return None,
        }
        restorations.push(S17CodePublishRestoreEvidence {
            hart_id: restore.hart_id,
            operation: restore.operation.clone(),
            byte_offset: restore.byte_offset,
            value: restore.value,
            instruction: instruction.to_string(),
        });
    }
    let code_store_count = system
        .restoration
        .iter()
        .filter(|restore| restore.operation == "code-baseline-store")
        .count();
    if code_store_count != system.code_versions[2].size_bytes as usize / 4
        || system
            .restoration
            .iter()
            .filter(|restore| restore.operation == "fence.i")
            .count()
            != 2
    {
        return None;
    }

    let mut versions = Vec::with_capacity(3);
    for (index, version) in system.code_versions.iter().enumerate() {
        let installs_word_count = version.size_bytes as usize / 4;
        if version.version != index as u32
            || version.mode != riscv_instruction_types::FragmentCodeVersionMode::Random
            || version.random_alu_instruction_count == 0
            || version.randomization_fallback_reason.is_some()
            || version.bytes.len() != version.size_bytes as usize
            || version.bytes.len() % 4 != 0
            || version.installation_ordinals.len() != installs_word_count
            || version.installation_ordinals.windows(2).any(|pair| pair[0] >= pair[1])
            || version.installation_hart != 0
            || version.execution_hart != 1
            || version.restores_baseline != (index == 2)
        {
            return None;
        }
        let expected_symbol = format!(
            "riscv_fragment_{}_code_v{}",
            fragment.instance_id,
            if index == 2 { 0 } else { index }
        );
        if version.artifact_symbol != expected_symbol {
            return None;
        }

        let mut installation_sites = Vec::with_capacity(installs_word_count);
        for (word, ordinal) in version.installation_ordinals.iter().copied().enumerate() {
            let instruction = s17_instruction_at(&traceable_by_hart[0], ordinal)?;
            let expected_offset = version
                .slot_offset
                .checked_add(u64::try_from(word).ok()?.checked_mul(4)?)?;
            let matching_accesses = fragment
                .accesses
                .iter()
                .filter(|access| access.hart_id == 0 && access.traceable_ordinal == ordinal)
                .collect::<Vec<_>>();
            let [access] = matching_accesses.as_slice() else {
                return None;
            };
            if s17_mnemonic(instruction) != "sw"
                || fragment.instruction_roles[0][ordinal]
                    != FragmentInstructionRole::RequiredStep
                || access.byte_offset != expected_offset
                || access.width_bytes != 4
                || !access.write
                || access.poll
                || access.invariant
            {
                return None;
            }
            installation_sites.push(S17CodePublishAccessEvidence {
                hart_id: 0,
                instruction: instruction.to_string(),
                byte_offset: access.byte_offset,
                width_bytes: access.width_bytes,
                write: access.write,
                poll: access.poll,
                invariant: access.invariant,
            });
        }

        let fence_i_instruction = s17_instruction_at(
            &traceable_by_hart[1],
            version.fence_i_ordinal,
        )?;
        if fence_i_instruction.trim() != "fence.i"
            || fragment.instruction_roles[1][version.fence_i_ordinal]
                != FragmentInstructionRole::RequiredStep
        {
            return None;
        }
        let expected_call_count = if index < 2 { 1 } else { 0 };
        if version.calls.len() != expected_call_count {
            return None;
        }
        let mut calls = Vec::with_capacity(version.calls.len());
        for call in &version.calls {
            let call_instruction = s17_instruction_at(&traceable_by_hart[1], call.call_ordinal)?;
            let consumer_instruction =
                s17_instruction_at(&traceable_by_hart[1], call.resume_ordinal)?;
            if call.hart_id != 1
                || call.resume_ordinal != call.call_ordinal.checked_add(1)?
                || version.fence_i_ordinal >= call.call_ordinal
                || s17_mnemonic(call_instruction) != "jalr"
                || fragment.instruction_roles[1][call.call_ordinal]
                    != FragmentInstructionRole::RequiredStep
                || fragment.instruction_roles[1][call.resume_ordinal]
                    != FragmentInstructionRole::RequiredStep
                || !s17_result_consumer_reads(consumer_instruction, call.result_register)
            {
                return None;
            }
            calls.push(S17CodePublishCallEvidence {
                hart_id: call.hart_id,
                return_register: call.return_register,
                result_register: call.result_register,
                call_instruction: call_instruction.to_string(),
                consumer_instruction: consumer_instruction.to_string(),
            });
        }
        versions.push(S17CodePublishVersionEvidence {
            version: version.version,
            mode: version.mode,
            random_alu_instruction_count: version.random_alu_instruction_count,
            randomization_fallback_reason: version.randomization_fallback_reason.clone(),
            slot_offset: version.slot_offset,
            size_bytes: version.size_bytes,
            instructions: version.instructions.clone(),
            bytes: version.bytes.clone(),
            toolchain_fingerprint: version.toolchain_fingerprint.clone(),
            artifact_symbol: version.artifact_symbol.clone(),
            installation_hart: version.installation_hart,
            installation_sites,
            execution_hart: version.execution_hart,
            fence_i_instruction: fence_i_instruction.to_string(),
            calls,
            restores_baseline: version.restores_baseline,
        });
    }
    if versions[0].instructions != versions[2].instructions
        || versions[0].bytes != versions[2].bytes
        || versions[0].toolchain_fingerprint != versions[2].toolchain_fingerprint
        || versions[0].artifact_symbol != versions[2].artifact_symbol
        || versions[0].slot_offset != versions[1].slot_offset
        || versions[0].slot_offset != versions[2].slot_offset
        || versions[0].size_bytes != versions[1].size_bytes
        || versions[0].size_bytes != versions[2].size_bytes
        || versions[0].installation_sites != versions[2].installation_sites
        || versions[0].bytes == versions[1].bytes
        || versions[0].artifact_symbol == versions[1].artifact_symbol
        || versions[0].calls.len() != 1
        || versions[1].calls.len() != 1
        || !versions[2].calls.is_empty()
        || versions[0].calls[0].hart_id != versions[1].calls[0].hart_id
        || versions[0].calls[0].return_register != versions[1].calls[0].return_register
        || versions[0].calls[0].result_register != versions[1].calls[0].result_register
        || versions[0].calls[0].call_instruction
            != versions[1].calls[0].call_instruction
        || versions[0].calls[0].consumer_instruction
            != versions[1].calls[0].consumer_instruction
    {
        return None;
    }

    Some(S17CodePublishEvidence {
        fixed_phase_instructions,
        random_body_sites_by_hart,
        accesses,
        polls,
        restorations,
        versions,
    })
}

fn s17_code_publish_evidence_by_instance(
    record: &riscv_instruction_types::FragmentPlanRecord,
) -> Option<BTreeMap<u64, S17CodePublishEvidence>> {
    let mut evidence = BTreeMap::new();
    for fragment in &record.fragments {
        if fragment.variant != "code-version-publish" {
            continue;
        }
        let evidence_for_instance = s17_code_publish_evidence(fragment)?;
        if evidence
            .insert(fragment.instance_id, evidence_for_instance)
            .is_some()
        {
            return None;
        }
    }
    (!evidence.is_empty()).then_some(evidence)
}

fn s17_code_publish_contract_preserved(
    original: &BTreeMap<u64, S17CodePublishEvidence>,
    candidate: &BTreeMap<u64, S17CodePublishEvidence>,
    owner_id: u64,
) -> bool {
    if original.len() != candidate.len() || !original.contains_key(&owner_id) {
        return false;
    }
    original.iter().all(|(instance_id, before)| {
        let Some(after) = candidate.get(instance_id) else {
            return false;
        };
        before.fixed_phase_instructions == after.fixed_phase_instructions
            && before.accesses == after.accesses
            && before.polls == after.polls
            && before.restorations == after.restorations
            && before.versions == after.versions
            && before.random_body_sites_by_hart.len()
                == after.random_body_sites_by_hart.len()
            && before
                .random_body_sites_by_hart
                .iter()
                .zip(&after.random_body_sites_by_hart)
                .all(|(old_count, new_count)| new_count <= old_count)
    }) && original.get(&owner_id).zip(candidate.get(&owner_id)).is_some_and(
        |(before, after)| {
            before
                .random_body_sites_by_hart
                .iter()
                .sum::<usize>()
                > after
                    .random_body_sites_by_hart
                    .iter()
                    .sum::<usize>()
        },
    )
}

/// Build S17 proposals by shrinking only the failure owner's randomized BODY.
/// The typed S17 artifact evidence and instruction-crate owner-local checker
/// keep the installed code bytes, protocol, resources and restoration fixed.
fn prepare_fragment_s17_code_publish_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    prepare_fragment_owner_relation_body_candidate(
        testcase,
        expected,
        riscv_instruction::fragments::OwnerRandomBodyReductionShape::S17CodePublish,
    )
}

/// Rebuild relation evidence from each S16 Scene annotation and cross-check
/// every ordinal against the owner's sealed traceable instruction manifest.
/// Scene reconstruction is independently validated when the candidate is
/// composed; this runner-side binding prevents stale/malformed annotation
/// ordinals from being treated as a reduction contract.
fn s16_cas_relations_from_record(
    record: &riscv_instruction_types::FragmentPlanRecord,
) -> Option<BTreeMap<u64, (S16CasPayloadChainEvidence, usize)>> {
    let mut relations = BTreeMap::new();
    let mut found_s16 = false;
    for fragment in &record.fragments {
        if fragment.kind != riscv_instruction_types::FragmentKind::StableUpdate
            || fragment.variant != "guaranteed-cas"
        {
            continue;
        }
        found_s16 = true;
        let scene: serde_json::Value =
            serde_json::from_str(fragment.scene_ir_json.as_deref()?).ok()?;
        let raw_relation = scene
            .get("s16_cas_payload_chain")
            .filter(|value| !value.is_null())?;
        let relation: S16CasPayloadChainEvidence =
            serde_json::from_value(raw_relation.clone()).ok()?;
        let linked_sites = validate_s16_relation_against_manifest(fragment, &relation)?;
        if relations
            .insert(fragment.instance_id, (relation, linked_sites))
            .is_some()
        {
            return None;
        }
    }
    (found_s16 && !relations.is_empty()).then_some(relations)
}

fn validate_s16_relation_against_manifest(
    fragment: &riscv_instruction_types::FragmentInstanceRecord,
    relation: &S16CasPayloadChainEvidence,
) -> Option<usize> {
    if relation.slot_id != "s16-cas-payload-producer"
        || !matches!(relation.width_bytes, 4 | 8)
        || !(1..=2047).contains(&relation.folded_value)
        || relation.hart_relations.len() != 2
        || fragment.instruction_manifest.len() != 2
    {
        return None;
    }

    let mut linked_site_count = 0usize;
    for (hart_index, hart) in relation.hart_relations.iter().enumerate() {
        if hart.hart_id != hart_index as u32 {
            return None;
        }
        let traceable = fragment.instruction_manifest[hart_index]
            .iter()
            .filter(|instruction| {
                riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(
                    instruction,
                )
            })
            .collect::<Vec<_>>();
        let in_stream = |ordinal: usize| ordinal < traceable.len();
        let valid_range = |(first, end): (usize, usize)| {
            first < end && end <= traceable.len()
        };
        if hart.producer_end_ordinal <= hart.producer_first_ordinal
            || hart.producer_seed_ordinals.len() != 2
            || hart.producer_seed_ordinals[0] != hart.producer_first_ordinal
            || hart.producer_first_ordinal.checked_add(1)
                != Some(hart.producer_seed_ordinals[1])
            || hart.producer_step_ranges.is_empty()
            || hart.accumulator_step_writers.len() != hart.producer_step_ranges.len()
            || hart.cas_ordinals.len() != hart.producer_step_ranges.len()
            || hart.result_consumer_ranges.len() != hart.producer_step_ranges.len()
            || hart.result_consumer_writers.len() != hart.result_consumer_ranges.len()
            || hart.readback_consumer_ranges.len() != hart.producer_step_ranges.len()
            || hart.readback_consumer_writers.len() != hart.readback_consumer_ranges.len()
            || !in_stream(hart.producer_first_ordinal)
            || !in_stream(hart.producer_end_ordinal)
            || !in_stream(hart.xor_fold_ordinal)
            || !in_stream(hart.known_value_fold_ordinal)
            || !in_stream(hart.replacement_copy_ordinal)
        {
            return None;
        }

        let mut producer_cursor = hart.producer_first_ordinal.checked_add(2)?;
        for (range, writer) in hart
            .producer_step_ranges
            .iter()
            .zip(&hart.accumulator_step_writers)
        {
            if !valid_range(*range)
                || range.0 != producer_cursor
                || *writer < range.0
                || *writer >= range.1
            {
                return None;
            }
            producer_cursor = range.1;
        }
        if producer_cursor != hart.xor_fold_ordinal
            || hart.xor_fold_ordinal.checked_add(1) != Some(hart.known_value_fold_ordinal)
            || hart.known_value_fold_ordinal.checked_add(1)
                != Some(hart.replacement_copy_ordinal)
            || hart.replacement_copy_ordinal.checked_add(1) != Some(hart.producer_end_ordinal)
            || hart.cas_ordinals.first().copied() != Some(hart.producer_end_ordinal)
            || hart.cas_ordinals.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return None;
        }
        let expected_cas_width = if relation.width_bytes == 4 { "w" } else { "d" };
        for ordinal in &hart.cas_ordinals {
            if !in_stream(*ordinal) {
                return None;
            }
            let mnemonic = traceable[*ordinal]
                .split_whitespace()
                .next()?
                .to_ascii_lowercase();
            let mut parts = mnemonic.split('.');
            if parts.next() != Some("amocas") || parts.next() != Some(expected_cas_width) {
                return None;
            }
        }

        let final_readback = hart.result_consumer_ranges.first()?.0.checked_sub(1)?;
        if hart.cas_ordinals.last().is_some_and(|ordinal| *ordinal >= final_readback) {
            return None;
        }
        let mut consumer_cursor = hart.result_consumer_ranges.first()?.0;
        for (range, writer) in hart
            .result_consumer_ranges
            .iter()
            .zip(&hart.result_consumer_writers)
        {
            if !valid_range(*range) || range.0 != consumer_cursor || *writer < range.0 || *writer >= range.1
            {
                return None;
            }
            consumer_cursor = range.1;
        }
        for (range, writer) in hart
            .readback_consumer_ranges
            .iter()
            .zip(&hart.readback_consumer_writers)
        {
            if !valid_range(*range) || range.0 != consumer_cursor || *writer < range.0 || *writer >= range.1
            {
                return None;
            }
            consumer_cursor = range.1;
        }

        let producer_sites = hart
            .producer_end_ordinal
            .checked_sub(hart.producer_first_ordinal)?;
        let cas_and_readback_sites = hart.cas_ordinals.len().checked_mul(2)?;
        let consumer_sites = hart
            .result_consumer_ranges
            .iter()
            .chain(&hart.readback_consumer_ranges)
            .try_fold(0usize, |sum, (first, end)| {
                sum.checked_add(end.checked_sub(*first)?)
            })?;
        linked_site_count = linked_site_count
            .checked_add(producer_sites)?
            .checked_add(cas_and_readback_sites)?
            .checked_add(consumer_sites)?;
    }
    Some(linked_site_count)
}

fn s16_relation_contract_preserved(
    original: &BTreeMap<u64, (S16CasPayloadChainEvidence, usize)>,
    candidate: &BTreeMap<u64, (S16CasPayloadChainEvidence, usize)>,
) -> bool {
    if original.len() != candidate.len() {
        return false;
    }
    original.iter().all(|(instance_id, (before, _))| {
        let Some((after, _)) = candidate.get(instance_id) else {
            return false;
        };
        before.slot_id == after.slot_id
            && before.width_bytes == after.width_bytes
            && before.folded_value == after.folded_value
            && before.hart_relations.len() == after.hart_relations.len()
            && before
                .hart_relations
                .iter()
                .zip(&after.hart_relations)
                .all(|(old, new)| {
                    new.hart_id == old.hart_id
                        && !new.producer_step_ranges.is_empty()
                        && new.producer_step_ranges.len() <= old.producer_step_ranges.len()
                        && !new.cas_ordinals.is_empty()
                        && new.cas_ordinals.len() <= old.cas_ordinals.len()
                        && !new.result_consumer_ranges.is_empty()
                        && new.result_consumer_ranges.len() <= old.result_consumer_ranges.len()
                        && !new.readback_consumer_ranges.is_empty()
                        && new.readback_consumer_ranges.len() <= old.readback_consumer_ranges.len()
                })
    })
}

/// Build progressively lower-budget proposals for a bug-owning S16 instance.
/// Only candidates that keep the same S16 instance set, width and K, retain a
/// sealed CAS/result/readback consumer chain on both harts, strictly shrink
/// the owner's linked instruction count, and preserve the exact static bug
/// instruction are eligible for the existing fresh checked pass.
fn prepare_fragment_s16_cas_relation_budget_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    let Some(original_relations) = s16_cas_relations_from_record(record) else {
        return Vec::new();
    };
    let Some((_, original_linked_sites)) = original_relations.get(&expected.instance_id) else {
        return Vec::new();
    };
    if *original_linked_sites == 0 {
        return Vec::new();
    }
    let Some(original_budget) = fragment_body_budget_max(&record.generator_request) else {
        return Vec::new();
    };
    if original_budget == 0 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut candidates = Vec::new();
    let mut last_budget = None;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut selected_budget = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_body_budget(
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    return true;
                }
                let Some(candidate_budget) =
                    fragment_body_budget_max(&program.record.generator_request)
                else {
                    return false;
                };
                if candidate_budget >= original_budget
                    || last_budget.is_some_and(|last| candidate_budget <= last)
                    || !same_fragment_identities(record, &program.record)
                {
                    return false;
                }
                let Some(candidate_relations) = s16_cas_relations_from_record(&program.record)
                else {
                    return false;
                };
                if !s16_relation_contract_preserved(&original_relations, &candidate_relations)
                    || candidate_relations
                        .get(&expected.instance_id)
                        .is_none_or(|(_, linked_sites)| linked_sites >= original_linked_sites)
                {
                    return false;
                }
                let Some(candidate_site) = remap_fragment_bug_site(
                    record,
                    &program.record,
                    expected,
                    &expected_instruction,
                ) else {
                    return false;
                };
                selected_budget = Some(candidate_budget);
                selected_site = Some(candidate_site);
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions =
            remaining_recompositions.saturating_sub(metadata.candidate_attempts);
        let Some(candidate_budget) = selected_budget else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_budget = Some(candidate_budget);
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

/// Build V28 S15 candidates by lowering only the request's independent
/// auxiliary budget. The instruction-crate relation checker requires typed
/// prelude/consumer spans, the exact original retry/readback unit contract on
/// both harts, unchanged BODY range and all other request fields, and a strict
/// reduction in the failure owner's linked RandomBody sites.
fn prepare_fragment_s15_lrsc_retry_unit_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_s15_lrsc(testcase, expected.instance_id) {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut original_program = None;
    let mut selected_site = None;
    let reduced = testcase.with_reduced_fragment_s15_lrsc_retry_units(
        expected.instance_id,
        FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS,
        |program| {
            if program.record.generator_request == original_request {
                original_program = Some(program.clone());
                return true;
            }
            let Some(original_program) = original_program.as_ref() else {
                return false;
            };
            if !same_fragment_identities(record, &program.record)
                || !riscv_instruction::fragments::s15_lrsc_retry_candidate_preserves(
                    original_program,
                    program,
                    expected.instance_id,
                )
                .unwrap_or(false)
            {
                return false;
            }
            let Some(candidate_site) = remap_s15_lrsc_retry_unit_bug_site(
                record,
                &program.record,
                expected,
                &expected_instruction,
            ) else {
                return false;
            };
            selected_site = Some(candidate_site);
            true
        },
    );
    let Ok((candidate, _metadata)) = reduced else {
        return Vec::new();
    };
    let Some(candidate_site) = selected_site else {
        return Vec::new();
    };
    if candidate.test_traceable_len() >= testcase.test_traceable_len() {
        return Vec::new();
    }
    vec![(candidate, candidate_site)]
}

fn prepare_fragment_s15_lrsc_auxiliary_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_s15_lrsc(testcase, expected.instance_id) {
        return Vec::new();
    }
    let Some(original_budget) = fragment_lrsc_auxiliary_budget(&record.generator_request) else {
        return Vec::new();
    };
    if original_budget <= 1 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut candidates = Vec::new();
    let mut last_budget = None;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut original_program = None;
        let mut selected_budget = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_s15_lrsc_auxiliary_budget(
            expected.instance_id,
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    original_program = Some(program.clone());
                    return true;
                }
                let Some(candidate_budget) =
                    fragment_lrsc_auxiliary_budget(&program.record.generator_request)
                else {
                    return false;
                };
                if candidate_budget >= original_budget
                    || last_budget.is_some_and(|last| candidate_budget <= last)
                    || !same_fragment_identities(record, &program.record)
                {
                    return false;
                }
                let Some(original_program) = original_program.as_ref() else {
                    return false;
                };
                if !riscv_instruction::fragments::s15_lrsc_auxiliary_candidate_preserves(
                    original_program,
                    program,
                    expected.instance_id,
                )
                .unwrap_or(false)
                {
                    return false;
                }
                let Some(candidate_site) = remap_s15_lrsc_bug_site(
                    record,
                    &program.record,
                    expected,
                    &expected_instruction,
                ) else {
                    return false;
                };
                selected_budget = Some(candidate_budget);
                selected_site = Some(candidate_site);
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions =
            remaining_recompositions.saturating_sub(metadata.candidate_attempts);
        let Some(candidate_budget) = selected_budget else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_budget = Some(candidate_budget);
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

/// Build S18 proposals by shrinking only the failure owner's random BODY.
/// The typed relation checker retains the INIT payloads, PTE versions,
/// handoffs, targeted SFENCE.VMA operations, load consumers and restoration.
fn prepare_fragment_s18_leaf_pte_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    prepare_fragment_owner_relation_body_candidate(
        testcase,
        expected,
        riscv_instruction::fragments::OwnerRandomBodyReductionShape::S18LeafPte,
    )
}

/// S19 randomized recovery is explicitly excluded by the current profile
/// gate: provider-observed trap-CSR entry/restoration is not available, so a
/// positive randomized S19 request cannot produce a valid sealed fragment.
/// Keep this helper as an explicit no-candidate endpoint for legacy records;
/// never substitute request-wide BODY recomposition for the fault lifecycle.
fn prepare_fragment_s19_expected_fault_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let _ = (testcase, expected);
    Vec::new()
}

/// Build S20 proposals by shortening only the failure owner's update tail.
/// Other instances keep their exact sealed records, and the candidate must
/// retain the initialized image, CMO lifecycle, handoff and full peer snapshot.
fn prepare_fragment_s20_cmo_relation_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_s20_cmo_preserve(testcase, expected.instance_id) {
        return Vec::new();
    }
    let Some(original_owner_body_length) = record
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)
        .map(|fragment| fragment.body_length)
    else {
        return Vec::new();
    };
    if original_owner_body_length <= 1 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut candidates = Vec::new();
    let mut last_body_length = None;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut original_program = None;
        let mut selected_budget = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_s20_cmo_relation_budget(
            expected.instance_id,
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    original_program = Some(program.clone());
                    return true;
                }
                let Some(candidate_body_length) = program
                    .record
                    .fragments
                    .iter()
                    .find(|fragment| fragment.instance_id == expected.instance_id)
                    .map(|fragment| fragment.body_length)
                else {
                    return false;
                };
                if candidate_body_length >= original_owner_body_length
                    || last_body_length.is_some_and(|last| candidate_body_length <= last)
                    || !same_fragment_identities(record, &program.record)
                {
                    return false;
                }
                let Some(original_program) = original_program.as_ref() else {
                    return false;
                };
                if !riscv_instruction::fragments::s20_cmo_relation_candidate_preserves(
                    original_program,
                    program,
                    expected.instance_id,
                )
                .unwrap_or(false)
                {
                    return false;
                }
                let Some(candidate_site) = remap_fragment_bug_site(
                    record,
                    &program.record,
                    expected,
                    &expected_instruction,
                ) else {
                    return false;
                };
                selected_budget = Some(candidate_body_length);
                selected_site = Some(candidate_site);
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions =
            remaining_recompositions.saturating_sub(metadata.candidate_attempts);
        let Some(candidate_budget) = selected_budget else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_body_length = Some(candidate_budget);
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

/// Build S01 proposals by lowering the request BODY ceiling. Each candidate
/// must retain all owned byte lanes and their producer/store/readback/consumer
/// links, both sides of the one-shot JOIN, and the joined-word consumer on
/// each hart. The final candidate is always subjected to a fresh checked pass.
fn prepare_fragment_s01_byte_lane_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_s01_byte_lane(testcase, expected.instance_id) {
        return Vec::new();
    }
    let Some(original_budget) = fragment_body_budget_max(&record.generator_request) else {
        return Vec::new();
    };
    if original_budget <= 1 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut candidates = Vec::new();
    let mut last_budget = None;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut original_program = None;
        let mut selected_budget = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_s01_byte_lane_budget(
            expected.instance_id,
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    original_program = Some(program.clone());
                    return true;
                }
                let Some(candidate_budget) =
                    fragment_body_budget_max(&program.record.generator_request)
                else {
                    return false;
                };
                if candidate_budget >= original_budget
                    || last_budget.is_some_and(|last| candidate_budget <= last)
                    || !same_fragment_identities(record, &program.record)
                {
                    return false;
                }
                let Some(original_program) = original_program.as_ref() else {
                    return false;
                };
                if !riscv_instruction::fragments::s01_byte_lane_candidate_preserves(
                    original_program,
                    program,
                    expected.instance_id,
                )
                .unwrap_or(false)
                {
                    return false;
                }
                let Some(candidate_site) = remap_fragment_bug_site(
                    record,
                    &program.record,
                    expected,
                    &expected_instruction,
                ) else {
                    return false;
                };
                selected_budget = Some(candidate_budget);
                selected_site = Some(candidate_site);
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions = remaining_recompositions
            .saturating_sub(metadata.candidate_attempts);
        let Some(candidate_budget) = selected_budget else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_budget = Some(candidate_budget);
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

/// Build S03 proposals by lowering the request BODY ceiling. The schema-15
/// relation checker retains exact per-hart RandomBody prefixes, unchanged
/// guard INIT bytes, and every same-address write-area readback/consumer link.
fn prepare_fragment_s03_forwarding_guard_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    if !fragment_owner_is_s03_forwarding_guard(testcase, expected.instance_id) {
        return Vec::new();
    }
    let Some(original_budget) = fragment_body_budget_max(&record.generator_request) else {
        return Vec::new();
    };
    if original_budget <= 1 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut candidates = Vec::new();
    let mut last_budget = None;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut original_program = None;
        let mut selected_budget = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_s03_forwarding_guard_budget(
            expected.instance_id,
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    original_program = Some(program.clone());
                    return true;
                }
                let Some(candidate_budget) =
                    fragment_body_budget_max(&program.record.generator_request)
                else {
                    return false;
                };
                if candidate_budget >= original_budget
                    || last_budget.is_some_and(|last| candidate_budget <= last)
                    || !same_fragment_identities(record, &program.record)
                {
                    return false;
                }
                let Some(original_program) = original_program.as_ref() else {
                    return false;
                };
                if !riscv_instruction::fragments::s03_forwarding_guard_candidate_preserves(
                    original_program,
                    program,
                    expected.instance_id,
                )
                .unwrap_or(false)
                {
                    return false;
                }
                let Some(original_owner) = record
                    .fragments
                    .iter()
                    .find(|fragment| fragment.instance_id == expected.instance_id)
                else {
                    return false;
                };
                let Some(candidate_owner) = program
                    .record
                    .fragments
                    .iter()
                    .find(|fragment| fragment.instance_id == expected.instance_id)
                else {
                    return false;
                };
                if !s03_runner_candidate_preserves(original_owner, candidate_owner) {
                    return false;
                }
                let Some(candidate_site) = remap_fragment_bug_site(
                    record,
                    &program.record,
                    expected,
                    &expected_instruction,
                ) else {
                    return false;
                };
                selected_budget = Some(candidate_budget);
                selected_site = Some(candidate_site);
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions = remaining_recompositions
            .saturating_sub(metadata.candidate_attempts);
        let Some(candidate_budget) = selected_budget else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_budget = Some(candidate_budget);
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

/// Return bounded BODY-budget candidates whose static bug site is unchanged.
/// Recomposition is deterministic for the stored request seed. The callback
/// passed to the instruction crate therefore rejects lower budgets that move
/// or replace the trigger instruction, then selects the next eligible budget
/// after each candidate has been tried by the runtime.
/// Offer owner-local reductions for the ordinary B0 register-chain slot. The
/// instruction-crate transform rebuilds the sealed pair, preserves every
/// peer instance, and proves the owner's RandomBody prefix before this runner
/// attempts a fresh checked execution.
fn prepare_fragment_owner_random_body_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    let Some(owner) = record
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)
    else {
        return Vec::new();
    };
    if owner.kind != riscv_instruction_types::FragmentKind::Reg
        || owner.variant != "register-chain"
        || owner.body_length <= 1
    {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned)
    else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let original_body_length = owner.body_length;
    let mut candidates = Vec::new();
    let mut last_body_length = 0usize;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut original_program = None;
        let mut selected_body_length = None;
        let mut selected_site = None;
        let reduced = testcase.with_reduced_fragment_owner_random_body(
            expected.instance_id,
            remaining_recompositions,
            |program| {
                if program.record.generator_request == original_request {
                    original_program = Some(program.clone());
                    return true;
                }
                let Some(original_program) = original_program.as_ref() else {
                    return false;
                };
                if !riscv_instruction::fragments::owner_random_body_candidate_preserves(
                    original_program,
                    program,
                    expected.instance_id,
                )
                .unwrap_or(false)
                {
                    return false;
                }
                let Some(candidate_owner) = program
                    .record
                    .fragments
                    .iter()
                    .find(|fragment| fragment.instance_id == expected.instance_id)
                else {
                    return false;
                };
                if candidate_owner.body_length <= last_body_length
                    || candidate_owner.body_length >= original_body_length
                {
                    return false;
                }
                let Some(candidate_site) = remap_fragment_owner_random_body_bug_site(
                    record,
                    &program.record,
                    expected,
                    &expected_instruction,
                ) else {
                    return false;
                };
                selected_body_length = Some(candidate_owner.body_length);
                selected_site = Some(candidate_site);
                true
            },
        );
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions =
            remaining_recompositions.saturating_sub(metadata.candidate_attempts);
        let Some(body_length) = selected_body_length else {
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_body_length = body_length;
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

/// Rebase an owner-local site by its ordinal among instructions with the same
/// sealed role. The B0 reducer proves both role streams' non-RandomBody text
/// and the retained RandomBody prefix, so this avoids ambiguous text-only
/// matching when an ALU instruction repeats in the chain.
fn remap_fragment_owner_random_body_bug_site(
    original: &riscv_instruction_types::FragmentPlanRecord,
    candidate: &riscv_instruction_types::FragmentPlanRecord,
    expected: RetainedBugIdentity,
    expected_instruction: &str,
) -> Option<RetainedBugIdentity> {
    let original_fragment = original
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)?;
    let candidate_fragment = candidate
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)?;
    let hart = usize::try_from(expected.hart_id).ok()?;
    let old_text = original_fragment.instruction_manifest.get(hart)?;
    let new_text = candidate_fragment.instruction_manifest.get(hart)?;
    let old_roles = original_fragment.instruction_roles.get(hart)?;
    let new_roles = candidate_fragment.instruction_roles.get(hart)?;
    if old_text.len() != old_roles.len() || new_text.len() != new_roles.len() {
        return None;
    }
    let old_sites = old_text
        .iter()
        .zip(old_roles)
        .filter(|(text, _)| {
            riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(text)
        })
        .collect::<Vec<_>>();
    let new_sites = new_text
        .iter()
        .zip(new_roles)
        .filter(|(text, _)| {
            riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(text)
        })
        .collect::<Vec<_>>();
    let (old_instruction, old_role) = old_sites.get(expected.ordinal).copied()?;
    if old_instruction.as_str() != expected_instruction {
        return None;
    }
    let role_rank = old_sites[..=expected.ordinal]
        .iter()
        .filter(|(_, role)| *role == old_role)
        .count()
        .checked_sub(1)?;
    let mut candidate_role_rank = 0usize;
    for (ordinal, (instruction, role)) in new_sites.iter().enumerate() {
        if *role != old_role {
            continue;
        }
        if candidate_role_rank == role_rank {
            if instruction.as_str() != expected_instruction {
                return None;
            }
            return Some(RetainedBugIdentity { ordinal, ..expected });
        }
        candidate_role_rank += 1;
    }
    None
}

fn prepare_fragment_body_budget_candidates(
    testcase: &GeneratedTestCase,
    expected: RetainedBugIdentity,
) -> Vec<(GeneratedTestCase, RetainedBugIdentity)> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_plan.as_ref())
    else {
        return Vec::new();
    };
    let Some(original_budget) = fragment_body_budget_max(&record.generator_request) else {
        return Vec::new();
    };
    if original_budget == 0 {
        return Vec::new();
    }
    let Some(expected_instruction) = fragment_instruction_at_site(
        record,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    )
    .map(str::to_owned) else {
        return Vec::new();
    };

    let original_request = record.generator_request.clone();
    let mut candidates = Vec::new();
    let mut last_budget = None;
    let mut remaining_recompositions = FRAGMENT_BODY_REDUCTION_TOTAL_RECOMPOSITIONS;
    for _ in 0..FRAGMENT_BODY_REDUCTION_RUNTIME_CANDIDATES {
        if remaining_recompositions == 0 {
            break;
        }
        let mut selected_budget = None;
        let mut selected_site = None;
        let reduced =
            testcase.with_reduced_fragment_body_budget(remaining_recompositions, |program| {
                // The reducer first asks whether its input is a failing case.
                // Runtime confirmation happens immediately after selection.
                if program.record.generator_request == original_request {
                    return true;
                }
                let Some(candidate_budget) =
                    fragment_body_budget_max(&program.record.generator_request)
                else {
                    return false;
                };
                if candidate_budget >= original_budget
                    || last_budget.is_some_and(|last| candidate_budget <= last)
                    || !same_fragment_identities(record, &program.record)
                {
                    return false;
                }
                let Some(candidate_site) = remap_fragment_bug_site(
                    record,
                    &program.record,
                    expected,
                    &expected_instruction,
                ) else {
                    return false;
                };
                selected_budget = Some(candidate_budget);
                selected_site = Some(candidate_site);
                true
            });
        let Ok((candidate, metadata)) = reduced else {
            break;
        };
        remaining_recompositions =
            remaining_recompositions.saturating_sub(metadata.candidate_attempts);
        let Some(candidate_budget) = selected_budget else {
            // No lower-budget composition retained the exact site.
            break;
        };
        let Some(candidate_site) = selected_site else {
            break;
        };
        last_budget = Some(candidate_budget);
        if candidate.test_traceable_len() < testcase.test_traceable_len() {
            candidates.push((candidate, candidate_site));
        }
    }
    candidates
}

fn fragment_body_budget_max(generator_request: &str) -> Option<u64> {
    serde_json::from_str::<serde_json::Value>(generator_request)
        .ok()?
        .get("body_length_range")?
        .get("max")?
        .as_u64()
}

fn fragment_lrsc_auxiliary_budget(generator_request: &str) -> Option<usize> {
    serde_json::from_str::<serde_json::Value>(generator_request)
        .ok()?
        .get("lrsc_auxiliary_body_budget")?
        .as_u64()?
        .try_into()
        .ok()
}

fn same_fragment_identities(
    left: &riscv_instruction_types::FragmentPlanRecord,
    right: &riscv_instruction_types::FragmentPlanRecord,
) -> bool {
    left.fragments.len() == right.fragments.len()
        && left
            .fragments
            .iter()
            .zip(&right.fragments)
            .all(|(left, right)| {
                left.instance_id == right.instance_id
                    && left.kind == right.kind
                    && left.variant == right.variant
            })
}

fn fragment_instruction_at_site(
    record: &riscv_instruction_types::FragmentPlanRecord,
    instance_id: u64,
    hart_id: u32,
    ordinal: usize,
) -> Option<&str> {
    let fragment = record
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == instance_id)?;
    fragment
        .instruction_manifest
        .get(hart_id as usize)?
        .iter()
        .filter(|instruction| {
            riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(instruction)
        })
        .nth(ordinal)
        .map(String::as_str)
}

fn remap_fragment_bug_site(
    original: &riscv_instruction_types::FragmentPlanRecord,
    candidate: &riscv_instruction_types::FragmentPlanRecord,
    expected: RetainedBugIdentity,
    expected_instruction: &str,
) -> Option<RetainedBugIdentity> {
    // A duplicate assembly line is ambiguous after removing instructions from
    // before it. Fail closed instead of accidentally pinning the mismatch to
    // another occurrence of the same opcode and operands.
    let fragment = candidate
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)?;
    let mut matching_ordinals = fragment
        .instruction_manifest
        .get(expected.hart_id as usize)?
        .iter()
        .filter(|instruction| {
            riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(instruction)
        })
        .enumerate()
        .filter(|(_, instruction)| instruction.as_str() == expected_instruction)
        .map(|(ordinal, _)| ordinal);
    let ordinal = matching_ordinals.next()?;
    if matching_ordinals.next().is_some() {
        return None;
    }
    // Also ensure the source site was taken from the claimed original instance;
    // this guards callers that accidentally pair an ordinal with another hart.
    (fragment_instruction_at_site(
        original,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    ) == Some(expected_instruction))
    .then_some(RetainedBugIdentity {
        ordinal,
        ..expected
    })
}

/// Remap an S15 failure through the changed V28 prelude length. Instructions
/// inside the protected retry/readback core keep their relative sealed
/// ordinal, even when repeated LR/SC assembly lines would make a global text
/// search ambiguous. Sites outside that core use the usual unique-text
/// remapper and fail closed if the auxiliary chain made the site ambiguous.
fn remap_s15_lrsc_bug_site(
    original: &riscv_instruction_types::FragmentPlanRecord,
    candidate: &riscv_instruction_types::FragmentPlanRecord,
    expected: RetainedBugIdentity,
    expected_instruction: &str,
) -> Option<RetainedBugIdentity> {
    let original_fragment = original
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)?;
    let candidate_fragment = candidate
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)?;
    let hart_index = expected.hart_id as usize;
    let original_retries = original_fragment
        .retries
        .iter()
        .filter(|retry| retry.hart_id == expected.hart_id)
        .collect::<Vec<_>>();
    let candidate_retries = candidate_fragment
        .retries
        .iter()
        .filter(|retry| retry.hart_id == expected.hart_id)
        .collect::<Vec<_>>();
    if original_retries.len() != candidate_retries.len() || original_retries.is_empty() {
        return None;
    }
    let core_range = |fragment: &riscv_instruction_types::FragmentInstanceRecord,
                      retries: &[&riscv_instruction_types::FragmentRetryRecord]| {
        let roles = fragment.instruction_roles.get(hart_index)?;
        let seal = fragment.seals.get(hart_index)?;
        let core_start = retries.iter().map(|retry| retry.lr_ordinal).min()?;
        let readback_end = fragment
            .accesses
            .iter()
            .filter(|access| {
                access.hart_id == expected.hart_id
                    && !access.write
                    && !access.poll
                    && access.traceable_ordinal >= seal.body_start
                    && access.traceable_ordinal < seal.body_end
                    && roles.get(access.traceable_ordinal)
                        == Some(&riscv_instruction_types::FragmentInstructionRole::RequiredStep)
            })
            .map(|access| access.traceable_ordinal.checked_add(1))
            .collect::<Option<Vec<_>>>()?
            .into_iter()
            .max()?;
        Some(core_start..readback_end)
    };
    let original_core = core_range(original_fragment, &original_retries)?;
    let candidate_core = core_range(candidate_fragment, &candidate_retries)?;
    if original_core.contains(&expected.ordinal) {
        let original_lines = original_fragment
            .instruction_manifest
            .get(hart_index)?
            .iter()
            .filter(|instruction| {
                riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(instruction)
            })
            .skip(original_core.start)
            .take(original_core.end.checked_sub(original_core.start)?)
            .collect::<Vec<_>>();
        let candidate_lines = candidate_fragment
            .instruction_manifest
            .get(hart_index)?
            .iter()
            .filter(|instruction| {
                riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(instruction)
            })
            .skip(candidate_core.start)
            .take(candidate_core.end.checked_sub(candidate_core.start)?)
            .collect::<Vec<_>>();
        if original_lines != candidate_lines {
            return None;
        }
        let relative = expected.ordinal.checked_sub(original_core.start)?;
        let ordinal = candidate_core.start.checked_add(relative)?;
        if ordinal >= candidate_core.end
            || fragment_instruction_at_site(
                candidate,
                expected.instance_id,
                expected.hart_id,
                ordinal,
            ) != Some(expected_instruction)
        {
            return None;
        }
        return Some(RetainedBugIdentity { ordinal, ..expected });
    }
    remap_fragment_bug_site(original, candidate, expected, expected_instruction)
}

fn fragment_s15_emitter_span(
    record: &riscv_instruction_types::FragmentPlanRecord,
    instance_id: u64,
    hart_id: u32,
    slot_id: &str,
) -> Option<(usize, usize)> {
    let fragment = record
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == instance_id)?;
    let scene: serde_json::Value =
        serde_json::from_str(fragment.scene_ir_json.as_deref()?).ok()?;
    let spans = scene.get("emitter_spans")?.as_array()?;
    let mut matching = spans.iter().filter(|span| {
        span.get("slot_id").and_then(serde_json::Value::as_str) == Some(slot_id)
            && span.get("hart_id").and_then(serde_json::Value::as_u64)
                == Some(u64::from(hart_id))
    });
    let span = matching.next()?;
    if matching.next().is_some() {
        return None;
    }
    let first = usize::try_from(
        span.get("first_ordinal")?
            .as_u64()?,
    )
    .ok()?;
    let end = usize::try_from(span.get("end_ordinal")?.as_u64()?).ok()?;
    (first <= end).then_some((first, end))
}

/// Remap a failure through an S15 owner-local retry-unit reduction. A failure
/// inside a retained reservation unit follows the same unit index and local
/// ordinal. The V28 auxiliary spans retain their contents but move when the
/// retry prefix shrinks, so their sealed span-relative offsets are used. Any
/// other site must remain textually unique in the candidate manifest.
fn remap_s15_lrsc_retry_unit_bug_site(
    original: &riscv_instruction_types::FragmentPlanRecord,
    candidate: &riscv_instruction_types::FragmentPlanRecord,
    expected: RetainedBugIdentity,
    expected_instruction: &str,
) -> Option<RetainedBugIdentity> {
    if fragment_instruction_at_site(
        original,
        expected.instance_id,
        expected.hart_id,
        expected.ordinal,
    ) != Some(expected_instruction)
    {
        return None;
    }
    let original_fragment = original
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)?;
    let candidate_fragment = candidate
        .fragments
        .iter()
        .find(|fragment| fragment.instance_id == expected.instance_id)?;
    let mut original_retries = original_fragment
        .retries
        .iter()
        .filter(|retry| retry.hart_id == expected.hart_id)
        .collect::<Vec<_>>();
    let mut candidate_retries = candidate_fragment
        .retries
        .iter()
        .filter(|retry| retry.hart_id == expected.hart_id)
        .collect::<Vec<_>>();
    original_retries.sort_by_key(|retry| retry.lr_ordinal);
    candidate_retries.sort_by_key(|retry| retry.lr_ordinal);
    if original_retries.is_empty() || candidate_retries.is_empty()
        || candidate_retries.len() >= original_retries.len()
    {
        return None;
    }

    let mut containing_unit = None;
    for (unit_index, retry) in original_retries.iter().enumerate() {
        let end = retry.exit_ordinal.checked_add(2)?;
        if (retry.lr_ordinal..end).contains(&expected.ordinal) {
            if containing_unit.replace(unit_index).is_some() {
                return None;
            }
        }
    }
    if let Some(unit_index) = containing_unit {
        let candidate_retry = candidate_retries.get(unit_index)?;
        let original_retry = original_retries.get(unit_index)?;
        let relative = expected.ordinal.checked_sub(original_retry.lr_ordinal)?;
        let ordinal = candidate_retry.lr_ordinal.checked_add(relative)?;
        if ordinal >= candidate_retry.exit_ordinal.checked_add(2)?
            || fragment_instruction_at_site(
                candidate,
                expected.instance_id,
                expected.hart_id,
                ordinal,
            ) != Some(expected_instruction)
        {
            return None;
        }
        return Some(RetainedBugIdentity { ordinal, ..expected });
    }

    for slot_id in ["s15-lrsc-aux-prelude", "s15-lrsc-aux-consumer"] {
        let Some((original_first, original_end)) = fragment_s15_emitter_span(
            original,
            expected.instance_id,
            expected.hart_id,
            slot_id,
        ) else {
            continue;
        };
        if !(original_first..original_end).contains(&expected.ordinal) {
            continue;
        }
        let (candidate_first, candidate_end) = fragment_s15_emitter_span(
            candidate,
            expected.instance_id,
            expected.hart_id,
            slot_id,
        )?;
        let relative = expected.ordinal.checked_sub(original_first)?;
        let ordinal = candidate_first.checked_add(relative)?;
        if ordinal >= candidate_end
            || fragment_instruction_at_site(
                candidate,
                expected.instance_id,
                expected.hart_id,
                ordinal,
            ) != Some(expected_instruction)
        {
            return None;
        }
        return Some(RetainedBugIdentity { ordinal, ..expected });
    }

    remap_fragment_bug_site(original, candidate, expected, expected_instruction)
}

/// Run a proposed fragment edit as a fresh checked pass and commit it only if
/// the exact mismatch identity survives. Rejected candidates leave all caller
/// state untouched.
async fn verify_fragment_reduction_candidate(
    config: &DiffAnalysisConfig,
    testcase: &GeneratedTestCase,
    candidate: GeneratedTestCase,
    impl_order: &[String],
    strict_multihart_input: bool,
    expected: RetainedBugIdentity,
    difference_detected: &mut bool,
    reduction_started_at: Option<std::time::Instant>,
    exception_round: &mut usize,
    reduction_rounds_applied: &mut usize,
    pass_index: &mut usize,
    reduction_attempt_index: &mut usize,
    reduction_scope: &'static str,
    focused_alu_chain: Option<FragmentAluChainReductionMetadata>,
) -> Result<Option<(GeneratedTestCase, CheckedPass)>, DiffAnalysisError> {
    if candidate.test_traceable_len() >= testcase.test_traceable_len() {
        return Ok(None);
    }
    if reduction_started_at
        .expect("reduction budget clock starts after the initial full run")
        .elapsed()
        >= reduction_wall_clock_budget()
    {
        return Err(DiffAnalysisError::ReductionWallClockExceeded(
            reduction_wall_clock_budget(),
        ));
    }
    if let Some(limit) = config.max_reduction_rounds
        && *reduction_rounds_applied >= limit
    {
        return Err(DiffAnalysisError::ReductionLimitReached(limit));
    }

    let rerun_index = *pass_index + 1;
    let attempt_index = *reduction_attempt_index;
    *reduction_attempt_index += 1;
    if !fragment_candidate_has_paired_sealed_shape(&candidate) {
        persist_fragment_reduction_attempt(
            config,
            &candidate,
            testcase,
            impl_order,
            rerun_index,
            attempt_index,
            reduction_scope,
            "candidate_shape_rejected",
            focused_alu_chain,
            Some("candidate does not contain one validated sealed capsule per hart".into()),
        )?;
        return Ok(None);
    }
    // The rerun is an independent checked pass with fresh providers. A failed
    // run, missing evidence, or a different first divergence simply rejects
    // this proposal and preserves the prior testcase and report.
    let rerun = match run_checked_diff_pass(
        &candidate,
        impl_order,
        config,
        rerun_index,
        strict_multihart_input,
        Some(attempt_index),
    )
    .await
    {
        Ok(rerun) => rerun,
        Err(error) => {
            persist_fragment_reduction_attempt(
                config,
                &candidate,
                testcase,
                impl_order,
                rerun_index,
                attempt_index,
                reduction_scope,
                "candidate_execution_or_validation_failed",
                focused_alu_chain,
                Some(error.to_string()),
            )?;
            return Ok(None);
        }
    };
    let rerun_frontier = match rerun.streaming_divergence {
        Some(StreamingDivergencePhase::Test(location)) => Some(location),
        _ => None,
    };
    let observed = match detect_strict_first_test_divergence(
        impl_order,
        &candidate,
        &rerun.outputs,
        rerun_frontier,
    ) {
        Err(error) => {
            persist_fragment_reduction_attempt(
                config,
                &candidate,
                testcase,
                impl_order,
                rerun_index,
                attempt_index,
                reduction_scope,
                "candidate_evidence_error",
                focused_alu_chain,
                Some(error.to_string()),
            )?;
            return Err(error);
        }
        Ok(observed) => observed,
    };
    if let Some((failure_category, failure_test_index)) = observed.as_ref().map(|failure| {
        match failure {
            StrictTestDivergence::ExceptionTrigger(difference) => {
                ("exception_trigger", difference.test_index)
            }
            StrictTestDivergence::ExceptionCause(difference) => {
                ("exception_cause", difference.test_index)
            }
            StrictTestDivergence::Write(difference) => ("write", difference.test_index),
        }
    }) {
        // A checked candidate can return successfully while still reproducing
        // an architectural mismatch: strict divergence selection happens
        // after `run_checked_diff_pass`. Save the same raw/adapted evidence
        // used by ordinary passes before classifying the reduction outcome.
        persist_fragment_failure_context(
            &rerun.pass_dir,
            rerun_index,
            &candidate,
            impl_order,
            &rerun.raw_outputs,
            &rerun.outputs,
            None,
            failure_category,
            Some("reduction candidate produced a reportable strict test divergence".into()),
            Some(HartPhase::Test),
            Some(failure_test_index),
            rerun.streaming_divergence.is_some(),
        )?;
    }
    let observed = match observed {
        Some(StrictTestDivergence::ExceptionTrigger(difference)) => {
            let Some(site) = fragment_bug_site(&candidate, difference.test_index) else {
                persist_fragment_reduction_attempt(
                    config,
                    &candidate,
                    testcase,
                    impl_order,
                    rerun_index,
                    attempt_index,
                    reduction_scope,
                    "candidate_failure_site_unresolved",
                    focused_alu_chain,
                    Some("exception trigger could not be mapped to a sealed fragment site".into()),
                )?;
                return Ok(None);
            };
            RetainedBugIdentity {
                category: "exception_trigger",
                ..site
            }
        }
        Some(StrictTestDivergence::ExceptionCause(_)) => {
            persist_fragment_reduction_attempt(
                config,
                &candidate,
                testcase,
                impl_order,
                rerun_index,
                attempt_index,
                reduction_scope,
                "candidate_changed_failure_category",
                focused_alu_chain,
                Some("candidate produced an exception-cause divergence rather than the retained trigger/write category".into()),
            )?;
            return Ok(None);
        }
        Some(StrictTestDivergence::Write(difference)) => {
            let Some(site) = fragment_bug_site(&candidate, difference.test_index) else {
                persist_fragment_reduction_attempt(
                    config,
                    &candidate,
                    testcase,
                    impl_order,
                    rerun_index,
                    attempt_index,
                    reduction_scope,
                    "candidate_failure_site_unresolved",
                    focused_alu_chain,
                    Some("ordinary write divergence could not be mapped to a sealed fragment site".into()),
                )?;
                return Ok(None);
            };
            RetainedBugIdentity {
                category: "write",
                ..site
            }
        }
        None => {
            persist_fragment_reduction_attempt(
                config,
                &candidate,
                testcase,
                impl_order,
                rerun_index,
                attempt_index,
                reduction_scope,
                "candidate_did_not_reproduce_failure",
                focused_alu_chain,
                None,
            )?;
            return Ok(None);
        }
    };
    if observed.category != expected.category
        || observed.hart_id != expected.hart_id
        || observed.instance_id != expected.instance_id
        || observed.ordinal != expected.ordinal
    {
        persist_fragment_reduction_attempt(
            config,
            &candidate,
            testcase,
            impl_order,
            rerun_index,
            attempt_index,
            reduction_scope,
            "candidate_changed_failure_site",
            focused_alu_chain,
            Some(format!(
                "expected category={} hart={} instance={} ordinal={}, observed category={} hart={} instance={} ordinal={}",
                expected.category,
                expected.hart_id,
                expected.instance_id,
                expected.ordinal,
                observed.category,
                observed.hart_id,
                observed.instance_id,
                observed.ordinal,
            )),
        )?;
        return Ok(None);
    }

    // The reduced program reproduces the bug at the same retained site. The
    // caller adopts it and records its checked execution as a new pass.
    persist_fragment_reduction_attempt(
        config,
        &candidate,
        testcase,
        impl_order,
        rerun_index,
        attempt_index,
        reduction_scope,
        "accepted_same_failure_site",
        focused_alu_chain,
        None,
    )?;
    *pass_index = rerun_index;
    *exception_round += 1;
    *reduction_rounds_applied += 1;
    *difference_detected = true;
    Ok(Some((candidate, rerun)))
}

/// Resolve a global test index in a reduced case to the retained instance, hart
/// and within-instance ordinal that own it.
///
/// The ordinal is deliberately measured from the owning instance's
/// `start_ordinals`, not from the hart's test-phase base and not from the
/// numeric global index. Deleting other instances rebases both of those, so an
/// identity that survived reduction must be anchored to the instance itself.
fn fragment_bug_site(
    testcase: &GeneratedTestCase,
    test_index: usize,
) -> Option<RetainedBugIdentity> {
    let record = testcase
        .multihart_sequence_plan
        .as_ref()?
        .fragment_plan
        .as_ref()?;
    let mut base = 0usize;
    for hart in &testcase.harts {
        let test_len = hart_test_traceable_len(hart);
        if test_index < base + test_len {
            let local = test_index - base;
            let fragment = record.fragments.iter().find(|fragment| {
                fragment
                    .start_ordinals
                    .get(hart.hart_id as usize)
                    .zip(fragment.traceable_instructions.get(hart.hart_id as usize))
                    .is_some_and(|(start, count)| *start <= local && local < *start + *count)
            })?;
            return Some(RetainedBugIdentity {
                category: "",
                hart_id: hart.hart_id,
                instance_id: fragment.instance_id,
                ordinal: local - fragment.start_ordinals[hart.hart_id as usize],
            });
        }
        base += test_len;
    }
    None
}

/// Traceable instructions in one hart's test phase, matching the ordinal space
/// the fragment plan is numbered in.
fn hart_test_traceable_len(hart: &riscv_fuzz_testcase_engine::testcase::HartProgram) -> usize {
    hart.test
        .iter()
        .flat_map(|sequence| {
            sequence
                .pre_instructions
                .iter()
                .chain(std::iter::once(&sequence.instruction))
                .chain(sequence.post_instructions.iter())
        })
        .filter(|instruction| {
            riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(
                &instruction.to_string(),
            )
        })
        .count()
}

pub async fn run_diff_analysis(
    core_ids: &[String],
    mut config: DiffAnalysisConfig,
) -> Result<DiffAnalysisResult, DiffAnalysisError> {
    let (generation_policy, run_mode, comparison_oracle) = effective_ordinary_diff_contract(
        &config.testcase_config,
        config.generation_policy,
        config.run_mode,
        config.comparison_oracle,
    );
    config.settings.generation_policy = generation_policy;
    config.settings.run_mode = run_mode;
    config.settings.comparison_oracle = comparison_oracle;
    // Use the same requested testcase configuration for all providers. The
    // portable policy constrains only generation so ordinary compared values
    // have one architectural result; it does not supply expected values to
    // the comparator. ISA extensions still come from the selected provider
    // intersection so each provider receives the same assemblable input.
    let generation_extensions = match &config.generation_extensions_override {
        Some(extensions) => Some(
            riscv_fuzz_testcase_engine::extensions_for_generation_policy(
                config.generation_policy,
                &config.testcase_config,
                extensions.clone(),
            ),
        ),
        None if matches!(
            config.generation_policy,
            riscv_fuzz_testcase_engine::DifferentialGenerationPolicy::PortableDeterministic
        ) =>
        {
            Some(
                riscv_fuzz_testcase_engine::extensions_for_generation_policy(
                    config.generation_policy,
                    &config.testcase_config,
                    // Use the unfiltered capability intersection here.  The
                    // strict generator decides which extensions may emit
                    // random instructions, while provider-family extensions
                    // (notably F/FD wrappers) still need to remain available
                    // at execution time for an integer-only workload.
                    PluginManager::global()
                        .extensions_for_impls(core_ids, config.testcase_config.isa_base),
                ),
            )
        }
        None => Some(
            riscv_fuzz_testcase_engine::extensions_for_generation_policy(
                config.generation_policy,
                &config.testcase_config,
                riscv_fuzz_testcase_engine::impls::extensions_for_config(
                    core_ids,
                    &config.testcase_config,
                )?,
            ),
        ),
    };
    let atomic_pma_eligibility = if config.testcase_config.is_multihart() {
        crate::provider_pair_atomic_pma_eligibility(
            PluginManager::global(),
            core_ids,
            config.testcase_config.isa_base,
        )
    } else {
        riscv_fuzz_testcase_engine::atomic_pma::ExactAtomicPmaEligibility::disabled()
    };
    let profile_id = if config.testcase_config.is_multihart() {
        let profile_extensions = generation_extensions.as_ref().ok_or_else(|| {
            DiffAnalysisError::TestInstructionCountMismatch {
                details: "multi-hart fragment generation has no final provider extension set"
                    .to_string(),
            }
        })?;
        // Derive the same normalized metadata contract consumed by generation
        // before loading feedback. Different provider facts can change the
        // fragment scene/target domain even when the ISA extension set matches.
        let mut ordered_providers = core_ids.to_vec();
        ordered_providers.sort();
        let provider_contract =
            riscv_fuzz_testcase_engine::fragment_provider::provider_contract_for_impls(
                &ordered_providers,
                profile_extensions,
            )?;
        Some(fragment_coverage_profile_id(
            core_ids,
            &config.testcase_config,
            profile_extensions,
            &atomic_pma_eligibility,
            &provider_contract,
        )?)
    } else {
        None
    };
    let feedback_root = fragment_feedback_root(&config, profile_id.is_some())?;
    let mut loaded_fragment_feedback = Default::default();
    let mut initial_testcase = if let Some(profile_id) = profile_id.as_deref() {
        // Multiple CLI case workers and ordinary `exec generate` invocations
        // can target the same provider profile. The shared profile guard keeps
        // snapshot loading, state loading, scheduling, and persistence in one
        // process- and cross-process-safe critical section.
        let scheduler_file_guard =
            lock_fragment_coverage_scheduler_state(&feedback_root, profile_id).map_err(|error| {
                DiffAnalysisError::Report(Box::new(std::io::Error::other(format!(
                    "failed to lock paired-fragment scheduler state for provider profile: {error}"
                ))))
            })?;
        loaded_fragment_feedback = load_feedback(&feedback_root, profile_id, &scheduler_file_guard)
            .map_err(|error| {
            DiffAnalysisError::Report(Box::new(std::io::Error::other(format!(
                "failed to load paired-fragment feedback for provider profile: {error}"
            ))))
            })?;
        persist_fragment_coverage_feedback_snapshot(
            &config.run_root,
            profile_id,
            &loaded_fragment_feedback,
        )?;
        let mut scheduler_state = load_scheduler_state(
            &feedback_root,
            profile_id,
            &scheduler_file_guard,
        )
        .map_err(|error| {
            DiffAnalysisError::Report(Box::new(std::io::Error::other(format!(
                "failed to load paired-fragment scheduler state for provider profile: {error}"
            ))))
        })?;
        let generated = generate_and_validate_testcase_with_feedback(
            core_ids,
            &config,
            generation_extensions.as_ref(),
            config.generation_coverage_slot,
            atomic_pma_eligibility,
            &loaded_fragment_feedback.snapshot,
            Some(&mut scheduler_state),
            &feedback_root,
            Some(profile_id),
            Some(&scheduler_file_guard),
        );
        persist_scheduler_state(
            &feedback_root,
            profile_id,
            &scheduler_state,
            &scheduler_file_guard,
        )
        .map_err(|error| {
            DiffAnalysisError::Report(Box::new(std::io::Error::other(format!(
                "failed to persist paired-fragment scheduler state for provider profile: {error}"
            ))))
        })?;
        generated?
    } else {
        generate_and_validate_testcase_with_feedback(
            core_ids,
            &config,
            generation_extensions.as_ref(),
            config.generation_coverage_slot,
            atomic_pma_eligibility,
            &loaded_fragment_feedback.snapshot,
            None,
            &feedback_root,
            None,
            None,
        )?
    };
    if let Some(profile_id) = profile_id
        && let Some(schedule) = initial_testcase
            .multihart_sequence_plan
            .as_mut()
            .and_then(|plan| plan.fragment_plan.as_mut())
            .and_then(|record| record.coverage_schedule.as_mut())
    {
        schedule.coverage_profile_id = Some(profile_id);
        // Opcode targets require exact normal retirement. Relation targets
        // count manifest-bound endpoints that retired normally as scheduler
        // progress; runtime traces currently cannot prove dynamic value flow
        // or peer-memory read-from. Scenario targets retain the fully observed
        // program shape signal.
        schedule.feedback_snapshot_stage = Some(
            "selected_planned_retired_write_effects_observed_dynamic_value_flow_read_from_exercised_and_comparison_are_separate_v5"
                .to_string(),
        );
        schedule.prior_fully_observed_target_program_count =
            Some(loaded_fragment_feedback.fully_observed_target_programs);
        schedule.prior_compared_match_count = Some(loaded_fragment_feedback.compared_matches);
        schedule.prior_compared_mismatch_count = Some(loaded_fragment_feedback.compared_mismatches);
    }
    fs::create_dir_all(&config.run_root)?;
    persist_generation_contract(
        &config.run_root,
        config.generation_policy,
        config.run_mode,
        config.comparison_oracle,
        &initial_testcase,
    )?;
    apply_execution_extensions_override(
        &mut initial_testcase,
        config.execution_extensions_override.as_ref(),
    );
    // This testcase was generated in-process from the active request. It is
    // not an externally replayed testcase, so it has no archived generation
    // bundle/final-ELF provenance sidecar to bind.
    run_diff_analysis_with_testcase_route(
        core_ids,
        config,
        initial_testcase,
        false,
        None,
        true,
    )
    .await
}

pub async fn run_diff_analysis_with_testcase(
    core_ids: &[String],
    config: DiffAnalysisConfig,
    initial_testcase: GeneratedTestCase,
) -> Result<DiffAnalysisResult, DiffAnalysisError> {
    run_diff_analysis_with_testcase_route(
        core_ids,
        config,
        initial_testcase,
        false,
        None,
        false,
    )
    .await
}

/// Replay a sealed testcase under the exact provider/profile/manifest binding
/// archived with its generation bundle. No generator is invoked on this path.
pub async fn run_diff_analysis_with_replay_binding(
    core_ids: &[String],
    config: DiffAnalysisConfig,
    initial_testcase: GeneratedTestCase,
    replay_binding: ReplayExecutionBinding,
) -> Result<DiffAnalysisResult, DiffAnalysisError> {
    run_diff_analysis_with_testcase_route(
        core_ids,
        config,
        initial_testcase,
        false,
        Some(replay_binding),
        false,
    )
    .await
}

/// Backward-compatible replay entry point for previously named litmus runs.
/// The saved input is executed as-is and compared by its observed outputs;
/// no legal-result oracle or schedule model is applied.
pub async fn run_litmus_audit_replay_with_testcase(
    core_ids: &[String],
    mut config: DiffAnalysisConfig,
    initial_testcase: GeneratedTestCase,
) -> Result<DiffAnalysisResult, DiffAnalysisError> {
    config.settings.generation_policy = DifferentialGenerationPolicy::General;
    config.settings.run_mode = DifferentialRunMode::Strict;
    config.settings.comparison_oracle = None;
    config.settings.max_reduction_rounds = Some(0);

    run_diff_analysis_with_testcase_route(
        core_ids,
        config,
        initial_testcase,
        true,
        None,
        false,
    )
    .await
}

fn replay_binding_error(details: impl Into<String>) -> DiffAnalysisError {
    DiffAnalysisError::Report(Box::new(std::io::Error::new(
        ErrorKind::InvalidData,
        details.into(),
    )))
}

fn verify_replay_artifact_identity(
    identity: &ReplayArtifactIdentity,
) -> Result<Vec<u8>, DiffAnalysisError> {
    if identity.fingerprint_algorithm != "fnv1a64_over_exact_file_bytes" {
        return Err(replay_binding_error(format!(
            "unsupported replay artifact fingerprint algorithm '{}' for {}",
            identity.fingerprint_algorithm,
            identity.archived_path.display()
        )));
    }
    let bytes = fs::read(&identity.archived_path)?;
    let fingerprint = format!("fnv1a64:{:016x}", stable_fnv1a64(&bytes));
    if bytes.len() as u64 != identity.size_bytes || fingerprint != identity.fingerprint {
        return Err(replay_binding_error(format!(
            "archived replay artifact is missing or mismatched: {}",
            identity.archived_path.display()
        )));
    }
    Ok(bytes)
}

fn validate_replay_execution_binding(
    core_ids: &[String],
    testcase: &GeneratedTestCase,
    binding: &ReplayExecutionBinding,
) -> Result<(), DiffAnalysisError> {
    if !testcase.config.is_multihart() {
        return Err(replay_binding_error(
            "an archived multi-hart replay binding was supplied for a non-multihart testcase",
        ));
    }
    let required = PluginManager::normalize_impls(binding.required_provider_ids.clone());
    let selected = PluginManager::normalize_impls(core_ids.to_vec());
    let testcase_providers = PluginManager::normalize_impls(testcase.impl_refs());
    if required.is_empty() || required != selected || required != testcase_providers {
        return Err(replay_binding_error(format!(
            "replay required providers {:?} do not exactly match selected providers {:?} and testcase providers {:?}",
            required, selected, testcase_providers
        )));
    }

    let bundle_bytes = verify_replay_artifact_identity(&binding.generation_bundle_identity)?;
    let bundle: serde_json::Value = serde_json::from_slice(&bundle_bytes)?;
    if bundle != binding.generation_bundle {
        return Err(replay_binding_error(
            "archived generation bundle content changed after replay binding was built",
        ));
    }
    let manifest_bytes = verify_replay_artifact_identity(&binding.final_manifest_identity)?;
    let manifest: serde_json::Value = serde_json::from_slice(&manifest_bytes)?;
    if manifest != binding.final_manifest {
        return Err(replay_binding_error(
            "archived final ELF manifest changed after replay binding was built",
        ));
    }
    let plan_bytes = verify_replay_artifact_identity(&binding.fragment_plan_identity)?;
    let fragment_plan: serde_json::Value = serde_json::from_slice(&plan_bytes)?;
    if fragment_plan != binding.fragment_plan {
        return Err(replay_binding_error(
            "archived fragment plan changed after replay binding was built",
        ));
    }
    let testcase_bytes = verify_replay_artifact_identity(&binding.testcase_identity)?;
    let archived_testcase: serde_json::Value = serde_json::from_slice(&testcase_bytes)?;
    if archived_testcase != serde_json::to_value(testcase)? {
        return Err(replay_binding_error(
            "archived replay testcase does not match the testcase passed to the diff runner",
        ));
    }

    let bundle_provider_ids = bundle
        .get("required_provider_ids")
        .and_then(serde_json::Value::as_array)
        .map(|ids| {
            ids.iter()
                .filter_map(serde_json::Value::as_str)
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let expected_config = serde_json::to_value(&testcase.config)?;
    let expected_isa = serde_json::to_value(testcase.config.isa_base)?;
    let expected_plan = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_contract())
        .map(serde_json::to_value)
        .transpose()?
        .ok_or_else(|| replay_binding_error("replay testcase has no sealed fragment plan"))?;
    let profile_value = binding
        .generation_profile
        .get("value")
        .filter(|_| {
            binding
                .generation_profile
                .get("status")
                .and_then(serde_json::Value::as_str)
                == Some("available")
        })
        .ok_or_else(|| replay_binding_error("archived replay profile is unavailable"))?;
    if bundle.get("report_type").and_then(serde_json::Value::as_str)
        != Some("generation_bundle_index")
        || bundle.get("schema_version").and_then(serde_json::Value::as_u64).unwrap_or_default() < 4
        || bundle_provider_ids != binding.required_provider_ids
        || bundle.get("hart_count").and_then(serde_json::Value::as_u64)
            != Some(testcase.harts.len() as u64)
        || bundle.get("isa_base") != Some(&expected_isa)
        || bundle.get("profile") != Some(&binding.generation_profile)
        || profile_value.get("testcase_config") != Some(&expected_config)
        || fragment_plan.get("plan") != Some(&expected_plan)
        || manifest.get("report_type").and_then(serde_json::Value::as_str)
            != Some("final_linked_manifest")
        || manifest.get("isa_base") != Some(&expected_isa)
        || manifest.get("seed")
            != Some(&serde_json::to_value(testcase.config.seed)?)
    {
        return Err(replay_binding_error(
            "archived generation bundle/profile/plan/final manifest does not match the testcase identity",
        ));
    }
    Ok(())
}

/// Preserve a rejected library-level replay preflight as a self-contained
/// run-root artifact.  The CLI normally archives the original testcase and
/// provenance before calling the runner, but callers of the public replay API
/// need the same useful failure evidence even when they bypass that CLI path.
fn persist_replay_binding_validation_failure(
    run_root: &std::path::Path,
    testcase: &GeneratedTestCase,
    binding: &ReplayExecutionBinding,
    reason: &str,
) -> Result<(), DiffAnalysisError> {
    let replay_input_dir = run_root.join("replay_input");
    fs::create_dir_all(&replay_input_dir)?;

    // Keep the runner's semantic input separately from a CLI-provided raw
    // testcase archive. Never overwrite the caller's exact source bytes.
    let runner_testcase_path = replay_input_dir.join("runner_testcase.json");
    fs::write(&runner_testcase_path, serde_json::to_vec_pretty(testcase)?)?;

    let binding_path = run_root.join("replay_execution_binding.json");
    fs::write(&binding_path, serde_json::to_vec_pretty(binding)?)?;

    let identities = [
        ("testcase", &binding.testcase_identity),
        ("generation_bundle", &binding.generation_bundle_identity),
        ("fragment_plan", &binding.fragment_plan_identity),
        ("final_manifest", &binding.final_manifest_identity),
    ];
    let archived_inputs = identities
        .into_iter()
        .map(|(role, identity)| {
            let observed = match fs::read(&identity.archived_path) {
                Ok(bytes) => {
                    let fingerprint = format!("fnv1a64:{:016x}", stable_fnv1a64(&bytes));
                    serde_json::json!({
                        "status": if bytes.len() as u64 == identity.size_bytes
                            && fingerprint == identity.fingerprint
                        {
                            "matches_binding"
                        } else {
                            "identity_mismatch"
                        },
                        "size_bytes": bytes.len(),
                        "fingerprint_algorithm": "fnv1a64_over_exact_file_bytes",
                        "fingerprint": fingerprint,
                    })
                }
                Err(error) => serde_json::json!({
                    "status": "unreadable",
                    "error": error.to_string(),
                }),
            };
            serde_json::json!({
                "role": role,
                "expected": {
                    "path": identity.archived_path,
                    "size_bytes": identity.size_bytes,
                    "fingerprint_algorithm": identity.fingerprint_algorithm,
                    "fingerprint": identity.fingerprint,
                },
                "observed": observed,
            })
        })
        .collect::<Vec<_>>();

    let runner_testcase_reference = failure_artifact_reference(run_root, "replay_input/runner_testcase.json");
    let binding_reference = failure_artifact_reference(run_root, "replay_execution_binding.json");
    let report = serde_json::json!({
        "schema_version": 1,
        "report_type": "replay_binding_validation_failure",
        "stage": "validate_replay_execution_binding",
        "status": "rejected_before_provider_execution",
        "provider_execution_started": false,
        "reason": reason,
        "required_provider_ids": binding.required_provider_ids,
        "archived_inputs": archived_inputs,
        "runner_testcase_artifact": runner_testcase_reference,
        "binding_artifact": binding_reference,
        "artifact_index_note": "Each reference uses an exact-byte FNV-1a identity checksum; this is not an authenticity proof.",
    });
    fs::write(
        run_root.join("replay_binding_validation_failure.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(())
}

/// Preserve an unbound multi-hart fragment testcase rejected at the public
/// in-memory API boundary. The CLI normally supplies the archived binding;
/// direct library callers must not turn a serialized testcase into an
/// unproven replay by choosing the lower-level testcase entry point.
fn persist_missing_fragment_replay_binding_failure(
    run_root: &std::path::Path,
    testcase: &GeneratedTestCase,
    reason: &str,
) -> Result<(), DiffAnalysisError> {
    let replay_input_dir = run_root.join("replay_input");
    fs::create_dir_all(&replay_input_dir)?;
    let runner_testcase_path = replay_input_dir.join("runner_testcase.json");
    fs::write(&runner_testcase_path, serde_json::to_vec_pretty(testcase)?)?;
    let testcase_reference = failure_artifact_reference(run_root, "replay_input/runner_testcase.json");
    let report = serde_json::json!({
        "schema_version": 1,
        "report_type": "replay_binding_validation_failure",
        "stage": "require_external_replay_binding",
        "status": "rejected_before_provider_execution",
        "provider_execution_started": false,
        "reason": reason,
        "testcase_artifact": testcase_reference,
        "testcase_fingerprint_algorithm": "fnv1a64_over_serde_json_testcase",
        "testcase_fingerprint": stable_serde_fingerprint(testcase)?,
        "limitation": "the direct Rust API received an in-memory testcase without source-file bytes; the archived artifact is the exact serialized testcase value"
    });
    fs::write(
        run_root.join("replay_binding_validation_failure.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    persist_pass_artifact_index(run_root)?;
    Ok(())
}

/// Save malformed in-memory testcases rejected by the public runner before a
/// pass directory exists. CLI deserialization rejects most such inputs first,
/// but direct library callers otherwise lose the exact object and rejection
/// point when hart-layout validation fails.
fn persist_testcase_layout_validation_failure(
    run_root: &std::path::Path,
    testcase: &GeneratedTestCase,
    reason: &str,
) -> Result<(), DiffAnalysisError> {
    let input_dir = run_root.join("preflight_input");
    fs::create_dir_all(&input_dir)?;
    let testcase_path = input_dir.join("testcase.json");
    fs::write(&testcase_path, serde_json::to_vec_pretty(testcase)?)?;
    let report = serde_json::json!({
        "schema_version": 1,
        "report_type": "testcase_layout_preflight_failure",
        "stage": "validate_hart_layout",
        "status": "rejected_before_provider_execution",
        "provider_execution_started": false,
        "reason": reason,
        "testcase_artifact": failure_artifact_reference(run_root, "preflight_input/testcase.json"),
        "testcase_fingerprint_algorithm": "fnv1a64_over_serde_json_testcase",
        "testcase_fingerprint": stable_serde_fingerprint(testcase)?,
    });
    fs::write(
        run_root.join("testcase_layout_preflight_failure.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(())
}

async fn run_diff_analysis_with_testcase_route(
    core_ids: &[String],
    mut config: DiffAnalysisConfig,
    initial_testcase: GeneratedTestCase,
    _preserve_explicit_litmus_audit: bool,
    replay_binding: Option<ReplayExecutionBinding>,
    allow_fresh_generated_without_replay_binding: bool,
) -> Result<DiffAnalysisResult, DiffAnalysisError> {
    // The serde replay path validates this invariant while deserializing, but
    // this public library entry point also accepts an in-memory testcase.
    // Check it here so a manually constructed or reduced testcase cannot get
    // as far as provider execution and be reported as an execution failure.
    fs::create_dir_all(&config.run_root)?;
    if let Err(error) = initial_testcase.validate_hart_layout() {
        let failure = DiffAnalysisError::TestcaseGeneration(
            GenerationError::GenerationPolicyViolation {
            policy: config.generation_policy.as_str().to_string(),
            details: format!("invalid persisted hart layout: {error}"),
            },
        );
        persist_testcase_layout_validation_failure(
            &config.run_root,
            &initial_testcase,
            &failure.to_string(),
        )?;
        return Err(failure);
    }

    let is_sealed_multihart_fragment = initial_testcase.config.is_multihart()
        && initial_testcase
            .multihart_sequence_plan
            .as_ref()
            .and_then(|plan| plan.fragment_contract())
            .is_some();
    if is_sealed_multihart_fragment
        && replay_binding.is_none()
        && !allow_fresh_generated_without_replay_binding
    {
        let reason = "sealed multi-hart testcase has no archived generation-bundle, fragment-plan, and final-ELF replay binding; use run_diff_analysis_with_replay_binding for external replay";
        persist_missing_fragment_replay_binding_failure(
            &config.run_root,
            &initial_testcase,
            reason,
        )?;
        return Err(replay_binding_error(reason));
    }

    if let Some(binding) = replay_binding.as_ref() {
        if let Err(error) = validate_replay_execution_binding(core_ids, &initial_testcase, binding)
        {
            persist_replay_binding_validation_failure(
                &config.run_root,
                &initial_testcase,
                binding,
                &error.to_string(),
            )?;
            return Err(error);
        }
        fs::write(
            config.run_root.join("replay_execution_binding.json"),
            serde_json::to_vec_pretty(binding)?,
        )?;
    }

    let (generation_policy, run_mode, comparison_oracle) = effective_ordinary_diff_contract(
        &initial_testcase.config,
        config.generation_policy,
        config.run_mode,
        config.comparison_oracle,
    );
    config.settings.generation_policy = generation_policy;
    config.settings.run_mode = run_mode;
    config.settings.comparison_oracle = comparison_oracle;
    let strict_multihart_input = is_strict_multihart_input(&initial_testcase);
    // Preserve the testcase exactly as generated or replayed. Typed effects
    // are available to normalize provider-relative addresses, but they are
    // not a second semantic oracle for multi-hart register or memory values.
    persist_generation_contract(
        &config.run_root,
        config.generation_policy,
        config.run_mode,
        config.comparison_oracle,
        &initial_testcase,
    )?;

    let impl_order: Vec<String> = core_ids.to_vec();
    if impl_order.is_empty() {
        return Err(DiffAnalysisError::TestInstructionCountMismatch {
            details: "no RISC-V cores available".to_string(),
        });
    }

    let mut testcase = initial_testcase.clone();

    let mut pass_index = 0usize;
    let mut report_counters: HashMap<usize, usize> = HashMap::new();
    // 归约 pass 循环的起点时刻，用于施加总墙钟预算。
    // 注意：initial full run（第一次 diff pass）不算入预算——xiangshan 等
    // heavy 核心单次全量重跑约 220s，若把初跑计入，归约预算会在进入循环
    // 前就被吃光（与 screening 300s 预算同款的起点问题）。预算在第一次
    // diff pass 完成之后才起算。
    let mut reduction_started_at: Option<std::time::Instant> = None;
    let mut exception_round = 0usize;
    // Write-removal reduction is retired, so this counter is permanently zero.
    let write_round = 0usize;
    // Count full reruns that actually applied one first-difference removal.
    // `exception_round` counts reported removal operations; this separate
    // counter is the safety cap on completed verification passes.
    let mut reduction_rounds_applied = 0usize;
    let mut reduction_attempt_index = 0usize;
    let mut pending_checked_pass: Option<CheckedPass> = None;
    let mut difference_detected = false;
    let mut raw_outputs: Option<HashMap<String, ExecutionOutput>>;

    loop {
        let pass_testcase = testcase.clone();
        let diff_pass = match pending_checked_pass.take() {
            Some(checked_pass) => checked_pass,
            None => {
                run_checked_diff_pass(
                    &testcase,
                    &impl_order,
                    &config,
                    pass_index,
                    strict_multihart_input,
                    None,
                )
                .await?
            }
        };
        raw_outputs = Some(diff_pass.raw_outputs.clone());
        // Initial full run done; the reduction wall-clock budget starts from here
        // (see the note at `reduction_started_at`).
        reduction_started_at.get_or_insert_with(std::time::Instant::now);

        // Trigger, cause, and write mismatches share one strict logical frontier.  The streaming
        // location is an upper bound rather than the only location inspected because a
        // cause-only exception mismatch does not itself stop the lower-level streaming compare.
        let streaming_test_frontier = match diff_pass.streaming_divergence {
            Some(StreamingDivergencePhase::Test(location)) => Some(location),
            _ => None,
        };
        let first_divergence = detect_strict_first_test_divergence(
            &impl_order,
            &testcase,
            &diff_pass.outputs,
            streaming_test_frontier,
        )?;
        if let Some(mut schedule) = diff_pass
            .fragment_schedule
            .clone()
            .or_else(|| testcase_fragment_schedule(&testcase))
        {
            let comparison_match = first_divergence.is_none();
            schedule.compared = Some(true);
            schedule.comparison_match = Some(comparison_match);
            let interaction_target = schedule.target_id.starts_with("relation:")
                || matches!(
                    schedule.target_id.as_str(),
                    "interaction:peer_roundtrip" | "interaction:b4_peer_roundtrip"
                );
            let completion_summary =
                schedule_completion_summary(&schedule, diff_pass.fragment_runtime.as_ref());
            schedule.reason = Some(if interaction_target {
                let comparison = if comparison_match {
                    "all providers agreed on the compared testcase projection"
                } else {
                    "the completed comparison found a provider divergence"
                };
                let evidence = diff_pass
                    .fragment_runtime
                    .as_ref()
                    .and_then(|runtime| runtime.scheduled_interaction_retirement.as_ref());
                format!(
                    "{completion_summary}; {comparison}; {}",
                    scheduled_interaction_evidence_summary(evidence)
                )
            } else {
                let target_evidence = match (comparison_match, schedule.retired) {
                    (true, Some(true)) => "the exact scheduled opcode retired normally",
                    (true, Some(false)) => {
                        "the exact scheduled opcode did not retire normally on every provider/hart"
                    }
                    (true, None) => "exact scheduled-target retirement remains unknown",
                    (false, Some(true)) => "exact scheduled-opcode retirement was observed",
                    (false, Some(false)) => {
                        "the exact scheduled opcode did not retire normally on every provider/hart"
                    }
                    (false, None) => "exact scheduled-target retirement remains unknown",
                };
                let comparison = if comparison_match {
                    "all providers agreed on the compared testcase projection"
                } else {
                    "the completed comparison found a provider divergence"
                };
                format!("{completion_summary}; {comparison}; {target_evidence}")
            });
            if let Some(runtime) = diff_pass.fragment_runtime.as_ref()
                && let Some(summary) = shared_table_read_evidence_summary(runtime)
            {
                schedule.reason = schedule
                    .reason
                    .take()
                    .map(|reason| format!("{reason}; {summary}"));
            }
            persist_fragment_schedule_execution_report(
                &diff_pass.pass_dir,
                &impl_order,
                &schedule,
                diff_pass.fragment_runtime.as_ref(),
                None,
            )?;
            // Count only the initial generated testcase once. Whole-program
            // observation remains a separate diagnostic; opcode scheduler
            // counts use the exact per-site `target_retired` evidence below.
            if pass_index == 0
                && let Some(profile_id) = schedule.coverage_profile_id.as_deref()
            {
                let target_program_fully_observed_without_random_skips = schedule.fully_observed
                    == Some(true)
                    && diff_pass.fragment_runtime.as_ref().is_some_and(|runtime| {
                        !runtime.providers.is_empty()
                            && runtime.providers.values().all(|provider| {
                                provider.complete
                                    && provider
                                        .harts
                                        .values()
                                        .all(|hart| hart.skipped_random_sites.is_empty())
                            })
                    });
                let feedback_root = fragment_feedback_root(&config, true)?;
                let case_id = config
                    .run_root
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "case".to_string());
                let case_id = crate::fragment_coverage_feedback::with_run_root_identity(
                    &config.run_root,
                    &case_id,
                );
                let interaction = diff_pass
                    .fragment_runtime
                    .as_ref()
                    .and_then(|runtime| runtime.scheduled_interaction_retirement.as_ref());
                let artifact_bindings =
                    fragment_schedule_artifact_bindings(&diff_pass.pass_dir, &impl_order);
                let canonical_final_image_binding_fingerprint = artifact_bindings
                    .canonical_final_image_binding
                    .as_ref()
                    .and_then(|binding| binding.fingerprint.clone());
                let interaction_evidence = interaction.map(serde_json::to_value).transpose()?;
                let event = FragmentCoverageFeedbackEvent {
                    schema_version: 17,
                    profile_id: profile_id.to_string(),
                    case_id,
                    recorded_at_unix_nanos: None,
                    expected_providers: impl_order.clone(),
                    testcase_fingerprint: artifact_bindings.testcase_fingerprint,
                    provider_manifest_fingerprints: artifact_bindings
                        .provider_physical_manifests
                        .into_iter()
                        .map(|(provider, binding)| (provider, binding.fingerprint))
                        .collect(),
                    canonical_final_image_binding_fingerprint,
                    provider_execution_report_fingerprints: artifact_bindings
                        .provider_execution_reports
                        .into_iter()
                        .filter_map(|(provider, binding)| {
                            binding
                                .fingerprint
                                .map(|fingerprint| (provider, fingerprint))
                        })
                        .collect(),
                    coverage_slot: config.generation_coverage_slot,
                    target_id: schedule.target_id.clone(),
                    target_lifecycle: Some(scheduled_target_lifecycle(
                        &schedule,
                        diff_pass.fragment_runtime.as_ref(),
                        false,
                    )),
                    target_program_fully_observed_without_random_skips,
                    target_retired: schedule.retired,
                    target_exception_observed: diff_pass
                        .fragment_runtime
                        .as_ref()
                        .and_then(|runtime| runtime.scheduled_opcode_target_exception_observed),
                    target_write_effects_fully_observed: diff_pass
                        .fragment_runtime
                        .as_ref()
                        .and_then(|runtime| {
                            runtime.scheduled_opcode_target_write_effects_fully_observed
                        }),
                    relation_sites_normally_retired: interaction
                        .and_then(|evidence| evidence.all_endpoints_normally_retired),
                    relation_plan_bound: interaction
                        .and_then(|evidence| evidence.relation_plan_bound),
                    relation_edge_count: interaction
                        .and_then(|evidence| evidence.planned_edge_count),
                    relation_write_effects_fully_observed: interaction
                        .and_then(|evidence| evidence.all_edge_write_effects_fully_observed),
                    relation_edges_exercised: interaction
                        .and_then(|evidence| evidence.exercised_edge_count),
                    relation_fully_exercised: interaction
                        .and_then(|evidence| evidence.all_edges_exercised),
                    dynamic_value_flow_observed: interaction
                        .and_then(|evidence| evidence.dynamic_value_flow_observed),
                    read_from_observed: interaction
                        .and_then(|evidence| evidence.read_from_observed),
                    interaction_evidence,
                    b4_request_roundtrip_paths: interaction.and_then(|evidence| {
                        (!evidence.b4_request_roundtrip_paths.is_empty())
                            .then(|| evidence.b4_request_roundtrip_paths.clone())
                    }),
                    scenario_slot_runtime_evidence: diff_pass
                        .fragment_runtime
                        .as_ref()
                        .map(|runtime| runtime.scenario_slot_runtime_evidence.clone()),
                    dynamic_code_slot_runtime_evidence: diff_pass
                        .fragment_runtime
                        .as_ref()
                        .map(|runtime| runtime.dynamic_code_slot_runtime_evidence.clone()),
                    emitter_span_runtime_evidence: diff_pass
                        .fragment_runtime
                        .as_ref()
                        .map(|runtime| runtime.emitter_span_runtime_evidence.clone()),
                    shared_table_read_runtime_evidence: diff_pass
                        .fragment_runtime
                        .as_ref()
                        .map(|runtime| runtime.shared_table_read_runtime_evidence.clone()),
                    comparison_match: schedule.comparison_match,
                };
                // Serialize publication with the scheduler's feedback read.
                // Event files are individually atomic and append-only by case,
                // but without the profile lock a concurrent generation could
                // aggregate its snapshot between event construction and rename.
                let scheduler_file_guard = lock_fragment_coverage_scheduler_state(
                    &feedback_root,
                    profile_id,
                )
                .map_err(|error| {
                    DiffAnalysisError::Report(Box::new(std::io::Error::other(format!(
                        "failed to lock paired-fragment feedback for provider profile: {error}"
                    ))))
                })?;
                persist_feedback_event(&feedback_root, &event, &scheduler_file_guard).map_err(
                    |error| {
                        DiffAnalysisError::Report(Box::new(std::io::Error::other(format!(
                            "failed to persist paired-fragment feedback event: {error}"
                        ))))
                    },
                )?;
            }
        }
        difference_detected |= first_divergence.is_some();

        let difference = match first_divergence {
            Some(StrictTestDivergence::ExceptionTrigger(first_trigger)) => {
                let report_kind = if exception_difference_contains_code(
                    &first_trigger,
                    ILLEGAL_INSTRUCTION_EXCEPTION_CODE,
                ) {
                    "exception_removal"
                } else {
                    "exception_trigger_diff"
                };
                let report_path = next_report_path(
                    &mut report_counters,
                    pass_index,
                    &diff_pass.pass_dir,
                    report_kind,
                );
                let dedup_outcome = record_exception_difference(
                    &config.dedup,
                    &config.run_root,
                    &report_path,
                    &first_trigger,
                    &impl_order,
                    &pass_testcase,
                    ExceptionDedupKind::Trigger,
                )?;
                let reported_differences = vec![(first_trigger.clone(), dedup_outcome)];
                if report_kind == "exception_trigger_diff" {
                    write_exception_trigger_report(
                        &report_path,
                        &pass_testcase,
                        &reported_differences,
                        &impl_order,
                    )?;
                    persist_fragment_failure_context(
                        &diff_pass.pass_dir,
                        pass_index,
                        &pass_testcase,
                        &impl_order,
                        &diff_pass.raw_outputs,
                        &diff_pass.outputs,
                        Some(&report_path),
                        "exception_trigger",
                        None,
                        Some(HartPhase::Test),
                        Some(first_trigger.test_index),
                        diff_pass.streaming_divergence.is_some(),
                    )?;
                    // A paired-fragment program has no removable slots, so the
                    // generic slot path below cannot apply. Reduce it by whole
                    // instances under the same transactional contract: the
                    // reduced program must reproduce this same trigger at the
                    // same retained site, otherwise the original case stays.
                    if config.max_reduction_rounds != Some(0)
                        && testcase
                            .multihart_sequence_plan
                            .as_ref()
                            .is_some_and(|plan| plan.fragment_plan.is_some())
                    {
                        let Some(site) = fragment_bug_site(&testcase, first_trigger.test_index)
                        else {
                            persist_pass_artifact_index(&diff_pass.pass_dir)?;
                            break;
                        };
                        let expected = site.with_category("exception_trigger");
                        let reduced_result = reduce_fragment_instances_transactional(
                            &config,
                            &testcase,
                            &impl_order,
                            strict_multihart_input,
                            expected,
                            &mut difference_detected,
                            reduction_started_at,
                            &mut exception_round,
                            &mut reduction_rounds_applied,
                            &mut pass_index,
                            &mut reduction_attempt_index,
                        )
                        .await;
                        // Reducer attempts may produce additional linked pass
                        // artifacts. Seal this pass only after they finish.
                        persist_pass_artifact_index(&diff_pass.pass_dir)?;
                        let reduced = reduced_result?;
                        let Some((reduced_testcase, checked_pass)) = reduced else {
                            break;
                        };
                        testcase = reduced_testcase;
                        pending_checked_pass = Some(checked_pass);
                        continue;
                    }
                    persist_pass_artifact_index(&diff_pass.pass_dir)?;
                    break;
                }

                // Stop this execution at the first removable trigger.  A later pass launches new
                // providers for the reduced testcase and is recorded as an independent run.
                let reductions_disabled = config.max_reduction_rounds == Some(0);
                if reductions_disabled {
                    write_exception_report(
                        &report_path,
                        &pass_testcase,
                        &pass_testcase,
                        &reported_differences,
                        0,
                        &impl_order,
                    )?;
                    persist_fragment_failure_context(
                        &diff_pass.pass_dir,
                        pass_index,
                        &pass_testcase,
                        &impl_order,
                        &diff_pass.raw_outputs,
                        &diff_pass.outputs,
                        Some(&report_path),
                        "exception_removal",
                        None,
                        Some(HartPhase::Test),
                        Some(first_trigger.test_index),
                        diff_pass.streaming_divergence.is_some(),
                    )?;
                    persist_pass_artifact_index(&diff_pass.pass_dir)?;
                    break;
                }
                let (trimmed_testcase, removed_count) = prepare_exception_reduction(
                    &testcase,
                    first_trigger.test_index,
                    config.max_reduction_rounds,
                );
                if removed_count > 0 {
                    exception_round += 1;
                    reduction_rounds_applied += 1;
                }
                write_exception_report(
                    &report_path,
                    &pass_testcase,
                    &trimmed_testcase,
                    &reported_differences,
                    removed_count,
                    &impl_order,
                )?;
                persist_fragment_failure_context(
                    &diff_pass.pass_dir,
                    pass_index,
                    &pass_testcase,
                    &impl_order,
                    &diff_pass.raw_outputs,
                    &diff_pass.outputs,
                    Some(&report_path),
                    "exception_removal",
                    None,
                    Some(HartPhase::Test),
                    Some(first_trigger.test_index),
                    diff_pass.streaming_divergence.is_some(),
                )?;
                persist_pass_artifact_index(&diff_pass.pass_dir)?;
                // No slot capsule contained the reported site, so removing it
                // would rerun an identical testcase and only rediscover the
                // same divergence. Stop with the original case and its report.
                if removed_count == 0 {
                    persist_pass_artifact_index(&diff_pass.pass_dir)?;
                    break;
                }
                testcase = trimmed_testcase;
                record_first_exception_localization();
                if testcase.test_traceable_len() == 0 {
                    persist_pass_artifact_index(&diff_pass.pass_dir)?;
                    break;
                }
                if reduction_started_at
                    .expect("reduction budget clock starts after the initial full run")
                    .elapsed()
                    >= reduction_wall_clock_budget()
                {
                    persist_pass_artifact_index(&diff_pass.pass_dir)?;
                    return Err(DiffAnalysisError::ReductionWallClockExceeded(
                        reduction_wall_clock_budget(),
                    ));
                }
                if let Some(limit) = config.max_reduction_rounds
                    && reduction_rounds_applied >= limit
                {
                    persist_pass_artifact_index(&diff_pass.pass_dir)?;
                    return Err(DiffAnalysisError::ReductionLimitReached(limit));
                }
                persist_pass_artifact_index(&diff_pass.pass_dir)?;
                pass_index += 1;
                continue;
            }
            Some(StrictTestDivergence::ExceptionCause(first_cause)) => {
                let failure_test_index = first_cause.test_index;
                let report_path = next_report_path(
                    &mut report_counters,
                    pass_index,
                    &diff_pass.pass_dir,
                    "exception_cause_diff",
                );
                let dedup_outcome = record_exception_difference(
                    &config.dedup,
                    &config.run_root,
                    &report_path,
                    &first_cause,
                    &impl_order,
                    &pass_testcase,
                    ExceptionDedupKind::Cause,
                )?;
                write_exception_cause_report(
                    &report_path,
                    &pass_testcase,
                    &[(first_cause, dedup_outcome)],
                    &impl_order,
                )?;
                persist_fragment_failure_context(
                    &diff_pass.pass_dir,
                    pass_index,
                    &pass_testcase,
                    &impl_order,
                    &diff_pass.raw_outputs,
                    &diff_pass.outputs,
                    Some(&report_path),
                    "exception_cause",
                    None,
                    Some(HartPhase::Test),
                    Some(failure_test_index),
                    diff_pass.streaming_divergence.is_some(),
                )?;
                persist_pass_artifact_index(&diff_pass.pass_dir)?;
                // A cause mismatch is a final reportable boundary for this execution.  Do not
                // inspect a write at the same instruction or any later instruction.
                break;
            }
            Some(StrictTestDivergence::Write(difference)) => difference,
            None => {
                // This legacy sidecar is diagnostic only. Its typed-effect
                // summary must never override the direct provider comparison
                // above or turn a matched output into a failed run.
                let _ = persist_comparison_outcome(
                    &config.run_root,
                    &diff_pass.pass_dir,
                    &testcase,
                    &impl_order,
                    &diff_pass.outputs,
                );
                if config.cleanup_successful_pass_artifacts {
                    cleanup_successful_pass_outputs(&diff_pass.pass_dir, &impl_order)
                        .map_err(DiffAnalysisError::Io)?;
                }
                persist_pass_artifact_index(&diff_pass.pass_dir)?;
                break;
            }
        };

        // Write-removal reduction is retired for generic slot programs. A write
        // difference is still reported and deduplicated for this execution; a
        // sealed fragment program is additionally reducible by whole instances,
        // under the same contract as a reported exception trigger below.
        let first_difference = difference;
        let write_site = first_difference.test_index;
        let report_path = next_report_path(
            &mut report_counters,
            pass_index,
            &diff_pass.pass_dir,
            "write_diff",
        );
        let dedup_outcome = record_write_difference(
            &config.dedup,
            &config.run_root,
            &report_path,
            &first_difference,
            &impl_order,
            &testcase,
        )?;
        let diff_report = vec![(first_difference, dedup_outcome)];

        write_write_report(
            &report_path,
            &testcase,
            &testcase,
            &diff_report,
            0,
            &impl_order,
        )?;
        persist_fragment_failure_context(
            &diff_pass.pass_dir,
            pass_index,
            &pass_testcase,
            &impl_order,
            &diff_pass.raw_outputs,
            &diff_pass.outputs,
            Some(&report_path),
            "write",
            None,
            Some(HartPhase::Test),
            Some(write_site),
            diff_pass.streaming_divergence.is_some(),
        )?;
        if config.max_reduction_rounds != Some(0)
            && testcase
                .multihart_sequence_plan
                .as_ref()
                .is_some_and(|plan| plan.fragment_plan.is_some())
            && let Some(site) = fragment_bug_site(&testcase, write_site)
        {
            let expected = site.with_category("write");
            let reduced_result = reduce_fragment_instances_transactional(
                &config,
                &testcase,
                &impl_order,
                strict_multihart_input,
                expected,
                &mut difference_detected,
                reduction_started_at,
                &mut exception_round,
                &mut reduction_rounds_applied,
                &mut pass_index,
                &mut reduction_attempt_index,
            )
            .await;
            persist_pass_artifact_index(&diff_pass.pass_dir)?;
            let reduced = reduced_result?;
            if let Some((reduced_testcase, checked_pass)) = reduced {
                testcase = reduced_testcase;
                pending_checked_pass = Some(checked_pass);
                continue;
            }
        }
        persist_pass_artifact_index(&diff_pass.pass_dir)?;
        break;
    }

    let final_raw_outputs = raw_outputs.unwrap_or_default();
    let final_summary_path = config.run_root.join("final_report.md");
    write_final_summary(
        &final_summary_path,
        &initial_testcase,
        &testcase,
        &final_raw_outputs,
        &impl_order,
        exception_round,
        write_round,
        difference_detected,
    )?;

    let result = DiffAnalysisResult {
        initial_testcase,
        final_testcase: testcase.clone(),
        final_outputs: final_raw_outputs.clone(),
        exception_removal_rounds: exception_round,
        write_removal_rounds: write_round,
        difference_detected,
        output_root: config.run_root.clone(),
    };

    if config.cleanup_successful_diff_run && !difference_detected {
        match fs::remove_dir_all(&config.run_root) {
            Ok(_) => {}
            Err(err) if err.kind() == ErrorKind::NotFound => {}
            Err(err) => return Err(DiffAnalysisError::Io(err)),
        }
    }

    Ok(result)
}

