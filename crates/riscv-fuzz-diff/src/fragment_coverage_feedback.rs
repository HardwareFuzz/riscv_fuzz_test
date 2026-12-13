//! Per-provider-profile, append-free execution feedback for paired fragments.
//!
//! Each completed case writes one atomic event file named from its unique
//! case directory. Readers sort those files and aggregate only events from the
//! exact profile. This avoids a process-global map and concurrent JSONL
//! read/modify/write races. Stateful profile reads and writes also require the
//! matching process- and cross-process lock guard.

use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    fs, io,
    path::{Path, PathBuf},
    sync::{Condvar, Mutex, OnceLock},
};

use riscv_instruction::fragments::{
    FragmentCoverageSchedulerState, FragmentCoverageSnapshot, FragmentCoverageTarget,
};
use serde::{Deserialize, Serialize};

const FEEDBACK_DIR: &str = "fragment_coverage_feedback";

/// Return the stable user-level root shared by diff runs and CLI generation.
///
/// Output directories are deliberately excluded from this location so the
/// same provider/request profile keeps one feedback history and one target
/// rotation across separate invocations. Set
/// `RISCV_FUZZ_FRAGMENT_COVERAGE_DIR` to select an explicit absolute directory.
/// Otherwise the platform state directory is used. Stateful generation fails
/// closed when no stable absolute location can be determined.
pub fn fragment_coverage_state_root() -> io::Result<PathBuf> {
    if let Some(path) = env::var_os("RISCV_FUZZ_FRAGMENT_COVERAGE_DIR") {
        let path = PathBuf::from(path);
        if !path.is_absolute() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "RISCV_FUZZ_FRAGMENT_COVERAGE_DIR must be an absolute path",
            ));
        }
        return Ok(path);
    }

    let state_home = if let Some(path) = env::var_os("XDG_STATE_HOME") {
        let path = PathBuf::from(path);
        if !path.is_absolute() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "XDG_STATE_HOME must be an absolute path",
            ));
        }
        path
    } else if cfg!(windows) {
        env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    "neither XDG_STATE_HOME nor an absolute LOCALAPPDATA is available for paired-fragment state",
                )
            })?
    } else {
        let home = env::var_os("HOME").map(PathBuf::from).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                "neither XDG_STATE_HOME nor HOME is available for paired-fragment state",
            )
        })?;
        if !home.is_absolute() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "HOME must be an absolute path to persist paired-fragment state",
            ));
        }
        home.join(".local").join("state")
    };

    Ok(state_home
        .join("riscv-fuzz-test")
        .join("fragment-coverage"))
}

/// Preserve a readable case label while making its sidecar identity unique
/// across independent output directories with the same basename.
pub(crate) fn with_run_root_identity(run_root: &Path, case_label: &str) -> String {
    let stable_path = run_root
        .canonicalize()
        .unwrap_or_else(|_| run_root.to_path_buf());
    let identity = stable_path.to_string_lossy();
    format!("{case_label}_{:016x}", stable_hash(identity.as_bytes()))
}

#[derive(Debug, Serialize, Deserialize)]
struct FragmentCoverageSchedulerStateRecord {
    schema_version: u32,
    record_type: String,
    profile_id: String,
    state: FragmentCoverageSchedulerState,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct LoadedFeedback {
    /// Scheduler progress ledger. Relation endpoint retirement can advance
    /// this ledger to avoid repeatedly selecting an unobservable relation;
    /// inspect the stage counters below for actual exercise evidence.
    pub(crate) snapshot: FragmentCoverageSnapshot,
    /// Number of recognized scheduled target programs in the feedback log.
    /// Selection/planning is not execution coverage.
    pub(crate) selected_target_programs: u64,
    pub(crate) fully_observed_target_programs: u64,
    /// Exact scheduled opcode/form targets with normal retirement evidence.
    pub(crate) opcode_target_normally_retired_programs: u64,
    pub(crate) opcode_target_not_normally_retired_programs: u64,
    pub(crate) opcode_target_retirement_unknown_programs: u64,
    /// Exact target-site exception observations, kept separate from normal
    /// retirement and from whole-program exception-handler behavior.
    pub(crate) opcode_target_exception_observed_programs: u64,
    pub(crate) opcode_target_no_exception_observed_programs: u64,
    pub(crate) opcode_target_exception_unknown_programs: u64,
    pub(crate) opcode_target_write_effects_fully_observed_programs: u64,
    pub(crate) opcode_target_write_effects_not_fully_observed_programs: u64,
    pub(crate) opcode_target_write_effects_unknown_programs: u64,
    /// Relation targets with a bound, non-empty static Scene/Slot edge plan.
    pub(crate) relation_planned_programs: u64,
    /// Relation targets with a bound but explicitly empty Scene/Slot plan.
    pub(crate) relation_empty_plan_programs: u64,
    /// Relation targets whose persisted plan was explicitly not bindable.
    pub(crate) relation_plan_unbound_programs: u64,
    /// Relation targets for which the persisted event cannot establish
    /// whether exact Scene/Slot edges were bound.
    pub(crate) relation_plan_unknown_programs: u64,
    /// A conservative subset of normally retired relation plans for which
    /// the runtime also reported whole-program completeness and no random
    /// BODY skips. The runtime's sealed-stream checker validates declared
    /// architectural write effects before producing that signal.
    pub(crate) relation_write_effects_fully_observed_programs: u64,
    /// Relation targets for which write-effect completeness could not be
    /// established from the persisted event.
    pub(crate) relation_write_effects_unknown_programs: u64,
    /// Relation targets whose new-schema event explicitly says the planned
    /// endpoint write effects were not all observed.
    pub(crate) relation_write_effects_not_fully_observed_programs: u64,
    /// Relation endpoints that retired are useful scheduling progress, but
    /// are not counted as dynamic relation exercise.
    pub(crate) relation_endpoint_progress_programs: u64,
    /// Independently persisted dynamic value-flow evidence. Same-hart
    /// ordinary GPR edges can be inferred from linked operand bindings,
    /// complete normal retirement, and no intervening overwrite. `None`
    /// remains unknown and is never promoted from endpoint retirement alone.
    pub(crate) relation_value_flow_observed_programs: u64,
    pub(crate) relation_value_flow_not_observed_programs: u64,
    pub(crate) relation_value_flow_unknown_programs: u64,
    /// Independently persisted load read-from evidence (where relevant).
    pub(crate) relation_read_from_required_programs: u64,
    pub(crate) relation_read_from_observed_programs: u64,
    pub(crate) relation_read_from_not_observed_programs: u64,
    pub(crate) relation_read_from_unknown_programs: u64,
    pub(crate) relation_exercise_not_established_programs: u64,
    /// Number of relation programs with separately established dynamic
    /// value-flow/read-from evidence. Same-hart ordinary GPR flows can be
    /// established from final linked operands plus complete normal retirement;
    /// cross-hart memory read-from remains unknown with the current trace ABI.
    pub(crate) relation_exercised_programs: u64,
    pub(crate) compared_matches: u64,
    pub(crate) compared_mismatches: u64,
    /// Number of target construction-failure events retained in this profile.
    pub(crate) generation_failure_events: u64,
    /// Target-id keyed lifecycle stages. Planned relation metadata is never
    /// promoted into execution or exercise counts here; the selected target's
    /// persisted runtime evidence is the only source for those stages.
    pub(crate) target_lifecycle_by_id: BTreeMap<String, FragmentTargetLifecycleCounters>,
    /// Exact runtime interaction edge rows grouped by target and endpoint
    /// signature. Missing/malformed per-run edge evidence is accounted for in
    /// `interaction_target_counters` and does not create an edge row.
    pub(crate) interaction_edge_counters: BTreeMap<
        InteractionEdgeCoverageKey,
        InteractionEdgeCoverageCounters,
    >,
    /// Per-target evidence availability, including events with no usable edge
    /// report. This preserves unknowns instead of treating an absent edge list
    /// as a proven empty interaction.
    pub(crate) interaction_target_counters:
        BTreeMap<String, InteractionTargetCoverageCounters>,
    /// Per-scenario/category slot retirement evidence aggregated from runtime
    /// events. Unknown observations are counted separately from explicit
    /// non-exercise so older or incomplete traces cannot look like misses.
    pub(crate) scenario_slot_runtime_counters:
        BTreeMap<String, ScenarioSlotRuntimeFeedbackCounters>,
    /// Per-word randomized installed-code runtime evidence. Keys distinguish
    /// code version, execution call and ALU word independently of ordinary
    /// source-ordinal slots.
    pub(crate) dynamic_code_slot_runtime_counters:
        BTreeMap<String, DynamicCodeSlotRuntimeFeedbackCounters>,
    /// Per-emitter-span runtime exercise and ordinary-write evidence. Keys
    /// include hart and source range so a reused Scene slot name cannot merge
    /// distinct emitted steps.
    pub(crate) emitter_span_runtime_counters:
        BTreeMap<String, EmitterSpanRuntimeFeedbackCounters>,
    /// B2 per-load address/dataflow evidence. Each edge stage has separate
    /// exercised, not-exercised and unknown counts so a missing trace cannot
    /// be collapsed into a negative result.
    pub(crate) shared_table_read_runtime_counters: SharedTableReadRuntimeFeedbackCounters,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct SharedTableReadRuntimeFeedbackCounters {
    pub(crate) access_observations: u64,
    pub(crate) exercised_accesses: u64,
    pub(crate) not_exercised_accesses: u64,
    pub(crate) unknown_accesses: u64,
    pub(crate) table_initialized_frozen_observed: u64,
    pub(crate) table_initialized_frozen_not_observed: u64,
    pub(crate) table_initialized_frozen_unknown: u64,
    pub(crate) address_flow_observed: u64,
    pub(crate) address_flow_not_observed: u64,
    pub(crate) address_flow_unknown: u64,
    pub(crate) load_result_observed: u64,
    pub(crate) load_result_not_observed: u64,
    pub(crate) load_result_unknown: u64,
    pub(crate) consumer_dependency_observed: u64,
    pub(crate) consumer_dependency_not_observed: u64,
    pub(crate) consumer_dependency_unknown: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ScenarioSlotRuntimeFeedbackCounters {
    pub(crate) case_observations: u64,
    pub(crate) exercised_cases: u64,
    pub(crate) not_exercised_cases: u64,
    pub(crate) unknown_cases: u64,
    pub(crate) emitted_instructions: u64,
    pub(crate) normally_retired_source_sites: u64,
    pub(crate) not_normally_retired_source_sites: u64,
    pub(crate) unknown_source_sites: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct DynamicCodeSlotRuntimeFeedbackCounters {
    pub(crate) observations: u64,
    #[serde(default)]
    pub(crate) randomization_planned: u64,
    #[serde(default)]
    pub(crate) randomization_emitted: u64,
    #[serde(default)]
    pub(crate) randomization_exercised: u64,
    #[serde(default)]
    pub(crate) randomization_not_exercised: u64,
    #[serde(default)]
    pub(crate) randomization_exercise_unknown: u64,
    pub(crate) normally_retired: u64,
    pub(crate) not_normally_retired: u64,
    pub(crate) retirement_unknown: u64,
    pub(crate) gpr_write_observation_complete: u64,
    pub(crate) gpr_write_observation_unknown: u64,
    pub(crate) observed_gpr_write_events: u64,
    pub(crate) provider_bindings: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct EmitterSpanRuntimeFeedbackCounters {
    pub(crate) case_observations: u64,
    pub(crate) observed_cases: u64,
    pub(crate) unobserved_cases: u64,
    pub(crate) unknown_cases: u64,
    pub(crate) emitted_random_body_instructions: u64,
    pub(crate) normally_retired_random_body_instructions: u64,
    pub(crate) not_normally_retired_random_body_instructions: u64,
    pub(crate) unknown_random_body_instructions: u64,
    pub(crate) ordinary_write_event_observations: u64,
    pub(crate) ordinary_write_events: u64,
    pub(crate) required_observation_complete_cases: u64,
    pub(crate) required_observation_incomplete_cases: u64,
    pub(crate) required_observation_unknown_cases: u64,
    pub(crate) gpr_write_event_observations: u64,
    pub(crate) gpr_write_events: u64,
    pub(crate) fpr_write_event_observations: u64,
    pub(crate) fpr_write_events: u64,
    pub(crate) vector_register_write_event_observations: u64,
    pub(crate) vector_register_write_events: u64,
    pub(crate) fp_csr_write_event_observations: u64,
    pub(crate) fp_csr_write_events: u64,
    pub(crate) vector_csr_write_event_observations: u64,
    pub(crate) vector_csr_write_events: u64,
    pub(crate) other_csr_write_event_observations: u64,
    pub(crate) other_csr_write_events: u64,
    pub(crate) memory_write_event_observations: u64,
    pub(crate) memory_write_events: u64,
    pub(crate) other_register_write_event_observations: u64,
    pub(crate) other_register_write_events: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum FragmentTargetLifecycleTerminalState {
    GenerationFailure,
    NotEmitted,
    NotExecuted,
    NotRetired,
    ExpectedTrap,
    UnexpectedTrap,
    ProviderObservationIncomplete,
    FullyObservedComparisonMatch,
    FullyObservedComparisonMismatch,
    #[default]
    PendingOrUnknown,
}

/// One lifecycle observation for the exact stable scheduler target ID. The
/// optional booleans preserve the distinction between a proven miss and a
/// stage that has not produced evidence. For relation targets, `executed`
/// means every bound endpoint had a matching trace row (including a trapping
/// row), while `normal_completed` means every endpoint retired normally. This
/// does not by itself prove that the dynamic relation was exercised.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct FragmentTargetLifecycleEvidence {
    pub(crate) target_id: String,
    /// Complete request-eligible set captured before scheduler selection.
    /// This lets profile feedback credit unselected eligible targets without
    /// inferring the eligible denominator from the chosen target alone.
    #[serde(default)]
    pub(crate) eligible_target_ids: Vec<String>,
    pub(crate) eligible: Option<bool>,
    pub(crate) selected: Option<bool>,
    pub(crate) constructed: Option<bool>,
    pub(crate) emitted: Option<bool>,
    pub(crate) executed: Option<bool>,
    /// Target-specific normal retirement. Whole-fragment protocol completion
    /// is reported separately in the schedule artifact.
    pub(crate) normal_completed: Option<bool>,
    pub(crate) expected_trap_observed: Option<bool>,
    pub(crate) unexpected_trap_observed: Option<bool>,
    pub(crate) provider_observation_complete: Option<bool>,
    pub(crate) fully_observed: Option<bool>,
    pub(crate) compared: Option<bool>,
    pub(crate) comparison_match: Option<bool>,
    pub(crate) terminal_state: FragmentTargetLifecycleTerminalState,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct FragmentTargetLifecycleStageCounts {
    #[serde(default)]
    pub(crate) yes: u64,
    #[serde(default)]
    pub(crate) no: u64,
    #[serde(default)]
    pub(crate) unknown: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct FragmentTargetLifecycleCounters {
    #[serde(default)]
    pub(crate) observations: u64,
    #[serde(default)]
    pub(crate) eligible: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) selected: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) constructed: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) emitted: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) executed: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) normal_completed: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) expected_trap_observed: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) unexpected_trap_observed: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) provider_observation_complete: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) fully_observed: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) compared: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) comparison_match: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) terminal_states: BTreeMap<FragmentTargetLifecycleTerminalState, u64>,
}

/// Aggregated lifecycle for interaction edges grouped by the selected
/// scheduler target and exact endpoint signature. This is intentionally
/// separate from whole-program and target-level counters: an edge row only
/// receives positive execution/exercise credit when that exact row carries
/// the corresponding runtime evidence.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub(crate) struct InteractionEdgeCoverageCounters {
    #[serde(default)]
    pub(crate) observations: u64,
    /// The edge row exists in the runtime interaction report. This establishes
    /// a materialized source-relation record, not final-ELF binding by itself.
    #[serde(default)]
    pub(crate) runtime_edge_record_present: FragmentTargetLifecycleStageCounts,
    /// The selected relation target's emitted stage, copied without inferring
    /// it from a static Scene edge.
    #[serde(default)]
    pub(crate) target_emitted: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) both_executed: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) both_normally_retired: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) expected_trap_observed: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) unexpected_trap_observed: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) write_effects_fully_observed: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) dynamic_value_flow_observed: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) exercised: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) read_from_observed: FragmentTargetLifecycleStageCounts,
    /// Comparison is testcase-wide. These counters associate that completed
    /// comparison result with the selected edge signature, but do not claim a
    /// separate per-edge oracle.
    #[serde(default)]
    pub(crate) compared: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) comparison_match: FragmentTargetLifecycleStageCounts,
}

/// Endpoint signature retained in the feedback snapshot. The scheduler target
/// ID carries the relation class (chain, fan-in, address-late, peer roundtrip,
/// and so on); endpoint hart and mnemonic fields retain the observed pair.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(crate) struct InteractionEdgeCoverageKey {
    pub(crate) target_id: String,
    pub(crate) left_hart_id: u32,
    pub(crate) left_mnemonic: String,
    pub(crate) right_hart_id: u32,
    pub(crate) right_mnemonic: String,
}

/// Per-target accounting for whether runtime edge detail was available. A
/// missing or malformed edge payload contributes unknown/no positive edge
/// coverage; it is never reconstructed from the static plan.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub(crate) struct InteractionTargetCoverageCounters {
    #[serde(default)]
    pub(crate) observations: u64,
    #[serde(default)]
    pub(crate) relation_plan_bound: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) target_emitted: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) edge_report_available: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) compared: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) comparison_match: FragmentTargetLifecycleStageCounts,
    #[serde(default)]
    pub(crate) planned_edge_count_observations: u64,
    #[serde(default)]
    pub(crate) planned_edge_count_total: u64,
    #[serde(default)]
    pub(crate) planned_edge_count_unknown_observations: u64,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct InteractionEdgeCoverageRecord {
    pub(crate) key: InteractionEdgeCoverageKey,
    pub(crate) counters: InteractionEdgeCoverageCounters,
}

#[derive(Debug, Deserialize)]
struct PersistedInteractionEvidence {
    edges: Vec<PersistedInteractionEdge>,
}

#[derive(Debug, Deserialize)]
struct PersistedInteractionEdge {
    instance_id: u64,
    left_hart: u32,
    left_ordinal: usize,
    left_mnemonic: String,
    #[serde(default)]
    both_executed: Option<bool>,
    both_normally_retired: Option<bool>,
    #[serde(default)]
    left_expected_trap_observed: Option<bool>,
    #[serde(default)]
    left_unexpected_trap_observed: Option<bool>,
    #[serde(default)]
    right_expected_trap_observed: Option<bool>,
    #[serde(default)]
    right_unexpected_trap_observed: Option<bool>,
    #[serde(default)]
    write_effects_fully_observed: Option<bool>,
    #[serde(default)]
    exercised: Option<bool>,
    #[serde(default)]
    dynamic_value_flow_observed: Option<bool>,
    #[serde(default)]
    read_from_observed: Option<bool>,
    right_hart: u32,
    right_ordinal: usize,
    right_mnemonic: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FragmentCoverageGenerationFailureEvent {
    schema_version: u32,
    record_type: String,
    profile_id: String,
    case_id: String,
    target_id: String,
    recorded_at_unix_nanos: u64,
    selection_seed: u64,
    previous_count: u64,
    previous_failure_count: u64,
    failure_penalty: u64,
    scheduling_score: u64,
    attempts: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    target_lifecycle: Option<FragmentTargetLifecycleEvidence>,
}

/// One observation from the initial execution of a scheduled testcase.
/// Opcode targets are counted only when their exact source-to-linked-image
/// sites retire normally. Relation targets use normal retirement of every
/// bound edge endpoint as the scheduler's execution-progress signal. Dynamic
/// same-hart GPR value-flow and peer read-from remain separately reported
/// evidence; endpoint retirement alone must not be presented as proof of
/// either.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct FragmentCoverageFeedbackEvent {
    pub(crate) schema_version: u32,
    pub(crate) profile_id: String,
    pub(crate) case_id: String,
    /// Wall-clock order for merging generation failures and completed runs.
    /// Older events omit this field and are treated as historical entries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) recorded_at_unix_nanos: Option<u64>,
    /// Providers expected to contribute a final physical manifest for this
    /// execution. Missing in older event schemas.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) expected_providers: Vec<String>,
    /// Fingerprints bind this feedback event to the persisted input and the
    /// provider-specific final linked manifests. They are artifact identities,
    /// not security primitives. Missing in older event schemas.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) testcase_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub(crate) provider_manifest_fingerprints: BTreeMap<String, String>,
    /// Fingerprint of the testcase × hart × provider final-image binding used
    /// to authorize this strict comparison. Missing in historical events.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) canonical_final_image_binding_fingerprint: Option<String>,
    /// Exact execution-report artifacts that contain the per-hart trace rows
    /// used by runtime retirement, write-effect and relation checks. This
    /// identity link is diagnostic only; it does not upgrade any evidence
    /// stage or make an unobserved relation exercised.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub(crate) provider_execution_report_fingerprints: BTreeMap<String, String>,
    pub(crate) coverage_slot: Option<u64>,
    pub(crate) target_id: String,
    /// Exact selected target lifecycle, retained alongside manifest and
    /// provider-trace fingerprints below. Missing in older feedback events.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) target_lifecycle: Option<FragmentTargetLifecycleEvidence>,
    /// Whole target-bearing program completed runtime observation and no
    /// RANDOM_BODY site was skipped by the exception handler. This remains a
    /// program-level observation stage; it must not be used as proof that an
    /// exact opcode retired or a relation's dynamic value flow was exercised.
    pub(crate) target_program_fully_observed_without_random_skips: bool,
    /// Exact scheduled opcode/width-target retirement outcome from
    /// source-to-linked-image trace evidence. For width-state transitions
    /// this includes both the focused target and its separately bound
    /// consumer. Missing in schema-1 events and unknown for other target kinds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) target_retired: Option<bool>,
    /// Precisely bound scheduled target raised an architectural exception in
    /// any complete provider/hart trace. This is independent from retirement
    /// and does not classify the handler action or exception expectation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) target_exception_observed: Option<bool>,
    /// Exact scheduled opcode/form write-effect observation, separate from
    /// retirement and program-level completeness. Missing in older schemas.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) target_write_effects_fully_observed: Option<bool>,
    /// For relation and peer-roundtrip targets, true only when both endpoints
    /// of every concrete Scene/Slot relation edge retired normally across all
    /// participating provider/hart traces. This does not prove that runtime
    /// source values flowed along an edge or that a shared load read from the
    /// intended peer store.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) relation_sites_normally_retired: Option<bool>,
    /// Whether the runtime bound a nonempty or explicitly empty exact
    /// Scene/Slot relation plan. Missing in older schemas or when unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) relation_plan_bound: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) relation_edge_count: Option<usize>,
    /// True only when every planned relation edge endpoint's declared
    /// architectural write effects were observed and checked. This is
    /// distinct from normal retirement and dynamic input/read-from evidence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) relation_write_effects_fully_observed: Option<bool>,
    /// Number of edges whose dynamic dependency/read-from was established.
    /// `None` is unknown, not a zero count and not successful exercise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) relation_edges_exercised: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) relation_fully_exercised: Option<bool>,
    /// Same-hart ordinary GPR edges may be proven from linked operands and
    /// normal retirement. Other edges remain unknown until their actual value
    /// flow is observable; cross-hart load read-from is reported separately.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) dynamic_value_flow_observed: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) read_from_observed: Option<bool>,
    /// Exact per-edge plan and runtime evidence from the pass report. Keeping
    /// this alongside aggregate counters makes feedback independently
    /// auditable and prevents planned edges from being confused with exercised
    /// edges. Missing in older event schemas.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) interaction_evidence: Option<serde_json::Value>,
    /// Per-provider B4 request-load → request consumers → response-store →
    /// response-load → response consumers closure evidence. Missing in events
    /// before schema 13 and for other interaction targets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) b4_request_roundtrip_paths:
        Option<Vec<crate::fragment_runtime::B4PeerRoundtripRuntimeEvidence>>,
    /// Per-scene/category runtime slot evidence reconstructed from exact
    /// source ordinals, complete linked manifests and provider/hart traces.
    /// Absent in event schemas before 8.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) scenario_slot_runtime_evidence:
        Option<Vec<crate::fragment_runtime::FragmentScenarioSlotRuntimeEvidence>>,
    /// Per-instruction dynamic installed-code slots, including provider final
    /// ELF symbol/PC/encoding and runtime write-event bindings. Missing in
    /// older event schemas; unknown rows are retained for incomplete traces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) dynamic_code_slot_runtime_evidence:
        Option<Vec<crate::fragment_runtime::FragmentDynamicCodeSlotRuntimeEvidence>>,
    /// Exact Scene emitter-span retirement/write-event joins. Missing in
    /// events before schema 10; unknown rows remain present rather than being
    /// reconstructed from static emission data.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) emitter_span_runtime_evidence:
        Option<Vec<crate::fragment_runtime::FragmentEmitterSpanRuntimeEvidence>>,
    /// Exact B2 producer/address/load/consumer evidence; absent in earlier
    /// events and omitted for fragments without dynamic shared-table reads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) shared_table_read_runtime_evidence:
        Option<Vec<crate::fragment_runtime::SharedTableReadRuntimeEvidence>>,
    /// Final differential classification, stored independently from execution
    /// coverage and never used as a retirement count.
    pub(crate) comparison_match: Option<bool>,
}

pub(crate) fn load_feedback(
    run_root: &Path,
    profile_id: &str,
    lock: &FragmentCoverageSchedulerStateFileLock,
) -> Result<LoadedFeedback, Box<dyn std::error::Error + Send + Sync>> {
    validate_profile_lock(run_root, profile_id, lock)?;
    let profile_dir = profile_dir(run_root, profile_id);
    let paths = match fs::read_dir(&profile_dir) {
        Ok(entries) => entries
            .map(|entry| entry.map(|entry| entry.path()))
            .collect::<Result<Vec<_>, _>>()?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(LoadedFeedback::default());
        }
        Err(error) => return Err(Box::new(error)),
    };
    let mut records = paths
        .into_iter()
        .filter(|path| path.extension().is_some_and(|e| e == "json"))
        .map(|path| {
            let value: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
            let timestamp = value
                .get("recorded_at_unix_nanos")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            Ok((timestamp, path, value))
        })
        .collect::<Result<Vec<_>, Box<dyn std::error::Error + Send + Sync>>>()?;
    records.sort_by(|(left_time, left_path, _), (right_time, right_path, _)| {
        left_time
            .cmp(right_time)
            .then_with(|| left_path.cmp(right_path))
    });

    let mut feedback = LoadedFeedback::default();
    for (_, event_path, value) in records {
        if value.get("record_type").and_then(serde_json::Value::as_str)
            == Some("generation_failure")
        {
            let event: FragmentCoverageGenerationFailureEvent = serde_json::from_value(value)?;
            if !matches!(event.schema_version, 1..=2) {
                return Err(invalid_feedback_record(
                    &event_path,
                    format!("unsupported generation-failure schema {}", event.schema_version),
                ));
            }
            if event.record_type != "generation_failure" {
                return Err(invalid_feedback_record(
                    &event_path,
                    "record type does not match generation-failure payload",
                ));
            }
            if event.profile_id != profile_id {
                return Err(invalid_feedback_record(
                    &event_path,
                    "generation-failure profile does not match the locked profile",
                ));
            }
            let Some(target) = FragmentCoverageTarget::from_stable_id(&event.target_id) else {
                return Err(invalid_feedback_record(
                    &event_path,
                    format!("unknown generation-failure target ID `{}`", event.target_id),
                ));
            };
            if event
                .target_lifecycle
                .as_ref()
                .is_some_and(|lifecycle| lifecycle.target_id != event.target_id)
            {
                return Err(invalid_feedback_record(
                    &event_path,
                    "generation-failure lifecycle target does not match its selected target",
                ));
            }
            feedback.snapshot.record_failure(target);
            feedback.generation_failure_events =
                feedback.generation_failure_events.saturating_add(1);
            if let Some(lifecycle) = event.target_lifecycle.as_ref() {
                record_target_lifecycle(&mut feedback.target_lifecycle_by_id, lifecycle);
            }
            continue;
        }
        if value.get("record_type").is_some() {
            return Err(invalid_feedback_record(
                &event_path,
                "unsupported record type in feedback event directory",
            ));
        }
        let event: FragmentCoverageFeedbackEvent = serde_json::from_value(value)?;
        if !matches!(event.schema_version, 1..=17) {
            return Err(invalid_feedback_record(
                &event_path,
                format!("unsupported feedback schema {}", event.schema_version),
            ));
        }
        if event.profile_id != profile_id {
            return Err(invalid_feedback_record(
                &event_path,
                "feedback profile does not match the locked profile",
            ));
        }
        // Schema 6+ events are only accepted as scheduler feedback when their
        // testcase and linked-manifest bindings are present. Schema 7 also
        // binds the execution-report trace artifacts used for runtime evidence.
        // Older schemas remain readable with their historical evidence level.
        if event.schema_version >= 6 {
            let expected_providers = event
                .expected_providers
                .iter()
                .map(String::as_str)
                .collect::<BTreeSet<_>>();
            let manifest_providers = event
                .provider_manifest_fingerprints
                .keys()
                .map(String::as_str)
                .collect::<BTreeSet<_>>();
            if event
                .testcase_fingerprint
                .as_deref()
                .is_none_or(str::is_empty)
                || event.expected_providers.is_empty()
                || expected_providers.len() != event.expected_providers.len()
                || event
                    .expected_providers
                    .iter()
                    .any(|provider| provider.trim().is_empty())
                || event.provider_manifest_fingerprints.is_empty()
                || event
                    .provider_manifest_fingerprints
                    .iter()
                    .any(|(provider, fingerprint)| {
                        provider.trim().is_empty() || fingerprint.is_empty()
                    })
                || expected_providers != manifest_providers
            {
                return Err(invalid_feedback_record(
                    &event_path,
                    "schema-6 feedback is missing valid testcase/provider-manifest identity",
                ));
            }
        }
        if event.schema_version >= 7 {
            let execution_report_providers = event
                .provider_execution_report_fingerprints
                .keys()
                .map(String::as_str)
                .collect::<BTreeSet<_>>();
            let expected_providers = event
                .expected_providers
                .iter()
                .map(String::as_str)
                .collect::<BTreeSet<_>>();
            if execution_report_providers != expected_providers
                || event
                    .provider_execution_report_fingerprints
                    .values()
                    .any(String::is_empty)
            {
                return Err(invalid_feedback_record(
                    &event_path,
                    "schema-7 feedback provider trace artifacts do not match expected providers",
                ));
            }
        }
        let Some(target) = FragmentCoverageTarget::from_stable_id(&event.target_id) else {
            return Err(invalid_feedback_record(
                &event_path,
                format!("unknown feedback target ID `{}`", event.target_id),
            ));
        };
        if event.schema_version >= 15
            && event
                .target_lifecycle
                .as_ref()
                .is_none_or(|lifecycle| lifecycle.target_id != event.target_id)
        {
            return Err(invalid_feedback_record(
                &event_path,
                "schema-15+ feedback lifecycle does not bind the selected target",
            ));
        }
        let mut normalized_lifecycle = event.target_lifecycle.clone();
        if let Some(lifecycle) = normalized_lifecycle.as_mut() {
            if event.schema_version < 16 {
                // Before schema 16, `normal_completed` copied whole-fragment
                // protocol completion. Relation `executed` also meant normal
                // retirement, and non-opcode `fully_observed` copied provider
                // completion. Do not mix those older meanings into the new
                // target-specific lifecycle counters.
                lifecycle.normal_completed = None;
                let is_opcode_target = lifecycle.target_id.starts_with("opcode:")
                    || lifecycle.target_id.starts_with("instruction_form:")
                    || lifecycle.target_id.starts_with("scenario_alu_opcode:");
                let is_relation_target = lifecycle.target_id.starts_with("relation:")
                    || matches!(
                        lifecycle.target_id.as_str(),
                        "interaction:peer_roundtrip" | "interaction:b4_peer_roundtrip"
                    );
                if is_relation_target {
                    lifecycle.executed = None;
                    lifecycle.expected_trap_observed = None;
                    lifecycle.unexpected_trap_observed = None;
                } else if !is_opcode_target {
                    lifecycle.executed = None;
                    lifecycle.expected_trap_observed = None;
                    lifecycle.unexpected_trap_observed = None;
                    lifecycle.fully_observed = None;
                }
            }
            record_target_lifecycle(&mut feedback.target_lifecycle_by_id, lifecycle);
        }
        record_interaction_edge_coverage(
            &mut feedback,
            &event,
            &target,
            normalized_lifecycle.as_ref(),
        );
        if event.schema_version >= 8 {
            for slot in event.scenario_slot_runtime_evidence.as_deref().unwrap_or_default() {
                let key = format!("{}::{:?}", slot.scenario, slot.category);
                let counters = feedback
                    .scenario_slot_runtime_counters
                    .entry(key)
                    .or_default();
                counters.case_observations = counters.case_observations.saturating_add(1);
                match slot.runtime_exercised {
                    Some(true) => {
                        counters.exercised_cases = counters.exercised_cases.saturating_add(1);
                    }
                    Some(false) => {
                        counters.not_exercised_cases =
                            counters.not_exercised_cases.saturating_add(1);
                    }
                    None => {
                        counters.unknown_cases = counters.unknown_cases.saturating_add(1);
                    }
                }
                counters.emitted_instructions = counters
                    .emitted_instructions
                    .saturating_add(slot.emitted_instruction_count.unwrap_or_default() as u64)
                    .saturating_add(
                        slot.emitted_dynamic_instruction_count
                            .unwrap_or_default() as u64,
                    );
                counters.normally_retired_source_sites = counters
                    .normally_retired_source_sites
                    .saturating_add(
                        slot.normally_retired_source_site_count.unwrap_or_default() as u64,
                    );
                counters.not_normally_retired_source_sites = counters
                    .not_normally_retired_source_sites
                    .saturating_add(
                        slot.not_normally_retired_source_site_count.unwrap_or_default() as u64,
                    );
                counters.unknown_source_sites = counters
                    .unknown_source_sites
                    .saturating_add(slot.unknown_source_site_count.unwrap_or_default() as u64);
            }
        }
        if event.schema_version >= 14 {
            for slot in event
                .dynamic_code_slot_runtime_evidence
                .as_deref()
                .unwrap_or_default()
            {
                let key = format!(
                    "{}::v{}::h{}::call-{}::word-{}",
                    slot.scenario,
                    slot.version,
                    slot.execution_hart,
                    slot.call_source_ordinal,
                    slot.instruction_index,
                );
                let counters = feedback
                    .dynamic_code_slot_runtime_counters
                    .entry(key)
                    .or_default();
                counters.observations = counters.observations.saturating_add(1);
                if slot.randomization_planned {
                    counters.randomization_planned =
                        counters.randomization_planned.saturating_add(1);
                }
                if slot.randomization_planned && slot.randomization_emitted {
                    counters.randomization_emitted =
                        counters.randomization_emitted.saturating_add(1);
                }
                match (
                    slot.randomization_planned && slot.randomization_emitted,
                    slot.randomization_exercised,
                ) {
                    (true, Some(true)) => {
                        counters.randomization_exercised =
                            counters.randomization_exercised.saturating_add(1)
                    }
                    (true, Some(false)) => {
                        counters.randomization_not_exercised = counters
                            .randomization_not_exercised
                            .saturating_add(1)
                    }
                    _ => {
                        counters.randomization_exercise_unknown = counters
                            .randomization_exercise_unknown
                            .saturating_add(1)
                    }
                }
                match (
                    slot.randomization_planned && slot.randomization_emitted,
                    slot.normally_retired_on_all_providers,
                ) {
                    (true, Some(true)) => {
                        counters.normally_retired = counters.normally_retired.saturating_add(1)
                    }
                    (true, Some(false)) => {
                        counters.not_normally_retired =
                            counters.not_normally_retired.saturating_add(1)
                    }
                    _ => {
                        counters.retirement_unknown = counters.retirement_unknown.saturating_add(1)
                    }
                }
                match (
                    slot.randomization_planned && slot.randomization_emitted,
                    slot.complete_gpr_write_observation_on_all_providers,
                ) {
                    (true, Some(true)) => {
                        counters.gpr_write_observation_complete = counters
                            .gpr_write_observation_complete
                            .saturating_add(1)
                    }
                    _ => {
                        counters.gpr_write_observation_unknown = counters
                            .gpr_write_observation_unknown
                            .saturating_add(1)
                    }
                }
                if let Some(events) = slot.observed_gpr_write_event_count {
                    counters.observed_gpr_write_events = counters
                        .observed_gpr_write_events
                        .saturating_add(events as u64);
                }
                counters.provider_bindings = counters
                    .provider_bindings
                    .saturating_add(slot.provider_bindings.len() as u64);
            }
        }
        if event.schema_version >= 10 {
            for span in event
                .emitter_span_runtime_evidence
                .as_deref()
                .unwrap_or_default()
            {
                let key = format!(
                    "{}::{}::h{}::{}..{}",
                    span.scenario,
                    span.slot_id.as_deref().unwrap_or("<unknown>"),
                    span.hart_id
                        .map(|hart| hart.to_string())
                        .unwrap_or_else(|| "?".to_string()),
                    span.first_ordinal
                        .map(|ordinal| ordinal.to_string())
                        .unwrap_or_else(|| "?".to_string()),
                    span.end_ordinal
                        .map(|ordinal| ordinal.to_string())
                        .unwrap_or_else(|| "?".to_string()),
                );
                let counters = feedback
                    .emitter_span_runtime_counters
                    .entry(key)
                    .or_default();
                counters.case_observations = counters.case_observations.saturating_add(1);
                let observation_contract_complete = event.schema_version >= 11
                    && span.required_observation_complete == Some(true);
                match (observation_contract_complete, span.runtime_exercised) {
                    (true, Some(true)) => {
                        counters.observed_cases = counters.observed_cases.saturating_add(1);
                    }
                    (true, Some(false)) => {
                        counters.unobserved_cases = counters.unobserved_cases.saturating_add(1);
                    }
                    _ => {
                        counters.unknown_cases = counters.unknown_cases.saturating_add(1);
                    }
                }
                counters.emitted_random_body_instructions = counters
                    .emitted_random_body_instructions
                    .saturating_add(
                        span.emitted_random_body_instruction_count.unwrap_or_default() as u64,
                    );
                counters.normally_retired_random_body_instructions = counters
                    .normally_retired_random_body_instructions
                    .saturating_add(
                        span.normally_retired_random_body_instruction_count
                            .unwrap_or_default() as u64,
                    );
                counters.not_normally_retired_random_body_instructions = counters
                    .not_normally_retired_random_body_instructions
                    .saturating_add(
                        span.not_normally_retired_random_body_instruction_count
                            .unwrap_or_default() as u64,
                    );
                counters.unknown_random_body_instructions = counters
                    .unknown_random_body_instructions
                    .saturating_add(
                        span.unknown_random_body_instruction_count.unwrap_or_default() as u64,
                    );
                if let Some(write_count) = span.ordinary_write_event_count {
                    counters.ordinary_write_event_observations = counters
                        .ordinary_write_event_observations
                        .saturating_add(1);
                    counters.ordinary_write_events = counters
                        .ordinary_write_events
                        .saturating_add(write_count as u64);
                }
                if event.schema_version >= 11 {
                    match span.required_observation_complete {
                        Some(true) => {
                            counters.required_observation_complete_cases = counters
                                .required_observation_complete_cases
                                .saturating_add(1);
                        }
                        Some(false) => {
                            counters.required_observation_incomplete_cases = counters
                                .required_observation_incomplete_cases
                                .saturating_add(1);
                        }
                        None => {
                            counters.required_observation_unknown_cases = counters
                                .required_observation_unknown_cases
                                .saturating_add(1);
                        }
                    }
                } else {
                    // Schema 10 did not distinguish complete extended-state
                    // observation from ordinary write-event presence.
                    counters.required_observation_unknown_cases = counters
                        .required_observation_unknown_cases
                        .saturating_add(1);
                }
                accumulate_optional_event_count(
                    &mut counters.gpr_write_event_observations,
                    &mut counters.gpr_write_events,
                    span.gpr_write_event_count,
                );
                accumulate_optional_event_count(
                    &mut counters.fpr_write_event_observations,
                    &mut counters.fpr_write_events,
                    span.fpr_write_event_count,
                );
                accumulate_optional_event_count(
                    &mut counters.vector_register_write_event_observations,
                    &mut counters.vector_register_write_events,
                    span.vector_register_write_event_count,
                );
                accumulate_optional_event_count(
                    &mut counters.fp_csr_write_event_observations,
                    &mut counters.fp_csr_write_events,
                    span.fp_csr_write_event_count,
                );
                accumulate_optional_event_count(
                    &mut counters.vector_csr_write_event_observations,
                    &mut counters.vector_csr_write_events,
                    span.vector_csr_write_event_count,
                );
                accumulate_optional_event_count(
                    &mut counters.other_csr_write_event_observations,
                    &mut counters.other_csr_write_events,
                    span.other_csr_write_event_count,
                );
                accumulate_optional_event_count(
                    &mut counters.memory_write_event_observations,
                    &mut counters.memory_write_events,
                    span.memory_write_event_count,
                );
                accumulate_optional_event_count(
                    &mut counters.other_register_write_event_observations,
                    &mut counters.other_register_write_events,
                    span.other_register_write_event_count,
                );
            }
        }
        if event.schema_version >= 12 {
            for evidence in event
                .shared_table_read_runtime_evidence
                .as_deref()
                .unwrap_or_default()
            {
                let counters = &mut feedback.shared_table_read_runtime_counters;
                counters.access_observations = counters.access_observations.saturating_add(1);
                accumulate_evidence_stage(
                    evidence.exercised,
                    &mut counters.exercised_accesses,
                    &mut counters.not_exercised_accesses,
                    &mut counters.unknown_accesses,
                );
                accumulate_evidence_stage(
                    evidence.table_initialized_and_frozen,
                    &mut counters.table_initialized_frozen_observed,
                    &mut counters.table_initialized_frozen_not_observed,
                    &mut counters.table_initialized_frozen_unknown,
                );
                accumulate_evidence_stage(
                    evidence.address_value_flow_observed,
                    &mut counters.address_flow_observed,
                    &mut counters.address_flow_not_observed,
                    &mut counters.address_flow_unknown,
                );
                accumulate_evidence_stage(
                    evidence.load_result_observed,
                    &mut counters.load_result_observed,
                    &mut counters.load_result_not_observed,
                    &mut counters.load_result_unknown,
                );
                accumulate_evidence_stage(
                    evidence.consumer_dependency_observed,
                    &mut counters.consumer_dependency_observed,
                    &mut counters.consumer_dependency_not_observed,
                    &mut counters.consumer_dependency_unknown,
                );
            }
        }
        feedback.selected_target_programs = feedback.selected_target_programs.saturating_add(1);
        if event.target_program_fully_observed_without_random_skips {
            feedback.fully_observed_target_programs =
                feedback.fully_observed_target_programs.saturating_add(1);
        }
        let opcode_target = matches!(
            &target,
            FragmentCoverageTarget::Opcode { .. }
                | FragmentCoverageTarget::InstructionForm { .. }
                | FragmentCoverageTarget::ScenarioAluOpcode { .. }
        );
        if opcode_target {
            match (event.schema_version >= 2, event.target_retired) {
                (true, Some(true)) => {
                    feedback.opcode_target_normally_retired_programs = feedback
                        .opcode_target_normally_retired_programs
                        .saturating_add(1);
                }
                (true, Some(false)) => {
                    feedback.opcode_target_not_normally_retired_programs = feedback
                        .opcode_target_not_normally_retired_programs
                        .saturating_add(1);
                }
                _ => {
                    feedback.opcode_target_retirement_unknown_programs = feedback
                        .opcode_target_retirement_unknown_programs
                        .saturating_add(1);
                }
            }
            match (
                event.schema_version >= 9,
                event.target_exception_observed,
            ) {
                (true, Some(true)) => {
                    feedback.opcode_target_exception_observed_programs = feedback
                        .opcode_target_exception_observed_programs
                        .saturating_add(1);
                }
                (true, Some(false)) => {
                    feedback.opcode_target_no_exception_observed_programs = feedback
                        .opcode_target_no_exception_observed_programs
                        .saturating_add(1);
                }
                _ => {
                    feedback.opcode_target_exception_unknown_programs = feedback
                        .opcode_target_exception_unknown_programs
                        .saturating_add(1);
                }
            }
            match (
                event.schema_version >= 5,
                event.target_write_effects_fully_observed,
            ) {
                (true, Some(true)) if event.target_retired == Some(true) => {
                    feedback.opcode_target_write_effects_fully_observed_programs = feedback
                        .opcode_target_write_effects_fully_observed_programs
                        .saturating_add(1);
                }
                (true, Some(false)) if event.target_retired != Some(true) => {
                    feedback.opcode_target_write_effects_not_fully_observed_programs = feedback
                        .opcode_target_write_effects_not_fully_observed_programs
                        .saturating_add(1);
                }
                _ => {
                    feedback.opcode_target_write_effects_unknown_programs = feedback
                        .opcode_target_write_effects_unknown_programs
                        .saturating_add(1);
                }
            }
        }
        // Opcode counts represent proven normal retirement of exact focus
        // sites. Relationship targets count normally retired, manifest-bound
        // edges as scheduler progress so unavailable source-read/read-from
        // tracing cannot leave every relation target permanently at zero and
        // dominate future batches. This means the annotated endpoints
        // executed; it does not prove dynamic value flow or peer read-from. If
        // a future trace ABI can observe those relations and reports an
        // explicit failure, keep that target eligible for more exploration.
        // Scenario shapes retain whole-program observation as a shape signal.
        // Legacy events are never upgraded to evidence they did not persist.
        let relation_target = matches!(
            &target,
            FragmentCoverageTarget::DataflowRelation { .. }
                | FragmentCoverageTarget::PeerRoundtrip
                | FragmentCoverageTarget::B4PeerRoundtrip
        );
        let relation_plan_bound = relation_target
            && if event.schema_version >= 5 {
                event.relation_plan_bound == Some(true)
            } else {
                event.schema_version >= 3 && event.relation_edge_count.is_some()
            };
        let relation_has_bound_edges =
            relation_plan_bound && event.relation_edge_count.is_some_and(|count| count > 0);
        if relation_has_bound_edges {
            feedback.relation_planned_programs =
                feedback.relation_planned_programs.saturating_add(1);
        } else if relation_target {
            if relation_plan_bound && event.relation_edge_count == Some(0) {
                feedback.relation_empty_plan_programs =
                    feedback.relation_empty_plan_programs.saturating_add(1);
            } else if event.schema_version >= 5 && event.relation_plan_bound == Some(false) {
                feedback.relation_plan_unbound_programs =
                    feedback.relation_plan_unbound_programs.saturating_add(1);
            } else {
                feedback.relation_plan_unknown_programs =
                    feedback.relation_plan_unknown_programs.saturating_add(1);
            }
        }
        let relation_endpoints_retired =
            relation_has_bound_edges && event.relation_sites_normally_retired == Some(true);
        if relation_endpoints_retired {
            feedback.relation_endpoint_progress_programs = feedback
                .relation_endpoint_progress_programs
                .saturating_add(1);
        }
        if relation_has_bound_edges {
            match (
                event.schema_version >= 5,
                event.relation_write_effects_fully_observed,
            ) {
                (true, Some(true)) if relation_endpoints_retired => {
                    feedback.relation_write_effects_fully_observed_programs = feedback
                        .relation_write_effects_fully_observed_programs
                        .saturating_add(1);
                }
                (true, Some(false)) => {
                    feedback.relation_write_effects_not_fully_observed_programs = feedback
                        .relation_write_effects_not_fully_observed_programs
                        .saturating_add(1);
                }
                _ => {
                    // A missing retirement, absent older-schema field, or
                    // unavailable trace can leave effect observation unknown.
                    feedback.relation_write_effects_unknown_programs = feedback
                        .relation_write_effects_unknown_programs
                        .saturating_add(1);
                }
            }
        }
        let read_from_required = match &target {
            FragmentCoverageTarget::PeerRoundtrip | FragmentCoverageTarget::B4PeerRoundtrip => true,
            FragmentCoverageTarget::DataflowRelation { goal, .. } => {
                matches!(
                    goal,
                    riscv_instruction::fragments::DataflowRelationGoal::DataLate
                )
            }
            _ => false,
        };
        if relation_target {
            let value_flow = if relation_has_bound_edges {
                event.dynamic_value_flow_observed
            } else {
                None
            };
            match value_flow {
                Some(true) => {
                    feedback.relation_value_flow_observed_programs = feedback
                        .relation_value_flow_observed_programs
                        .saturating_add(1);
                }
                Some(false) => {
                    feedback.relation_value_flow_not_observed_programs = feedback
                        .relation_value_flow_not_observed_programs
                        .saturating_add(1);
                }
                None => {
                    feedback.relation_value_flow_unknown_programs = feedback
                        .relation_value_flow_unknown_programs
                        .saturating_add(1);
                }
            }
            if read_from_required {
                feedback.relation_read_from_required_programs = feedback
                    .relation_read_from_required_programs
                    .saturating_add(1);
                let read_from = if relation_has_bound_edges {
                    event.read_from_observed
                } else {
                    None
                };
                match read_from {
                    Some(true) => {
                        feedback.relation_read_from_observed_programs = feedback
                            .relation_read_from_observed_programs
                            .saturating_add(1);
                    }
                    Some(false) => {
                        feedback.relation_read_from_not_observed_programs = feedback
                            .relation_read_from_not_observed_programs
                            .saturating_add(1);
                    }
                    None => {
                        feedback.relation_read_from_unknown_programs = feedback
                            .relation_read_from_unknown_programs
                            .saturating_add(1);
                    }
                }
            }
        }
        let relation_exercised = relation_target
            && event.schema_version >= 5
            && event.target_program_fully_observed_without_random_skips
            && event.relation_plan_bound == Some(true)
            && event.relation_write_effects_fully_observed == Some(true)
            && event.relation_fully_exercised == Some(true)
            && event.relation_edge_count.is_some_and(|planned| {
                planned > 0 && event.relation_edges_exercised == Some(planned)
            })
            && event.relation_sites_normally_retired == Some(true)
            && event.dynamic_value_flow_observed == Some(true)
            && (!read_from_required || event.read_from_observed == Some(true));
        if relation_exercised {
            feedback.relation_exercised_programs =
                feedback.relation_exercised_programs.saturating_add(1);
        } else if relation_target {
            feedback.relation_exercise_not_established_programs = feedback
                .relation_exercise_not_established_programs
                .saturating_add(1);
        }
        let relation_scheduler_progress = relation_target
            && relation_has_bound_edges
            && event.relation_sites_normally_retired == Some(true);
        let target_observed = if opcode_target {
            event.schema_version >= 2 && event.target_retired == Some(true)
        } else if relation_target {
            // Do not promote statically planned or normally retired endpoints
            // to exercised relation coverage. Endpoint-only progress still
            // informs the separately documented scheduler progress policy.
            relation_exercised
        } else {
            event.target_program_fully_observed_without_random_skips
        };
        if target_observed || relation_scheduler_progress {
            // The snapshot is also the scheduler's progress ledger. Relation
            // endpoint retirement may advance that ledger so the scheduler
            // can explore other targets, but is never exposed as exercised
            // relation coverage in reports or feedback counters.
            feedback.snapshot.record(target);
        }
        match event.comparison_match {
            Some(true) => {
                feedback.compared_matches = feedback.compared_matches.saturating_add(1);
            }
            Some(false) => {
                feedback.compared_mismatches = feedback.compared_mismatches.saturating_add(1);
            }
            None => {}
        }
    }
    Ok(feedback)
}

fn accumulate_evidence_stage(
    value: Option<bool>,
    observed: &mut u64,
    not_observed: &mut u64,
    unknown: &mut u64,
) {
    match value {
        Some(true) => *observed = observed.saturating_add(1),
        Some(false) => *not_observed = not_observed.saturating_add(1),
        None => *unknown = unknown.saturating_add(1),
    }
}

fn invalid_feedback_record(
    path: &Path,
    reason: impl std::fmt::Display,
) -> Box<dyn std::error::Error + Send + Sync> {
    Box::new(io::Error::new(
        io::ErrorKind::InvalidData,
        format!(
            "invalid fragment coverage feedback record at {}: {reason}",
            path.display()
        ),
    ))
}

fn accumulate_optional_event_count(observations: &mut u64, total: &mut u64, count: Option<usize>) {
    if let Some(count) = count {
        *observations = observations.saturating_add(1);
        *total = total.saturating_add(count as u64);
    }
}

/// Load the validated scheduler snapshot from the same provider-profile event
/// sidecar used by diff runs. This deliberately delegates schema, profile-ID,
/// and legacy-event handling to `load_feedback`; a missing profile directory
/// therefore produces the default empty snapshot.
pub fn load_fragment_coverage_scheduler_snapshot(
    run_root: &Path,
    profile_id: &str,
    lock: &FragmentCoverageSchedulerStateFileLock,
) -> Result<FragmentCoverageSnapshot, Box<dyn std::error::Error + Send + Sync>> {
    load_feedback(run_root, profile_id, lock).map(|feedback| feedback.snapshot)
}

/// Load the persisted target-rotation state for one stable provider profile.
/// The `.state` extension keeps this control record out of `load_feedback`'s
/// execution-event scan while retaining a human-readable JSON payload.
pub fn load_fragment_coverage_scheduler_state(
    run_root: &Path,
    profile_id: &str,
    lock: &FragmentCoverageSchedulerStateFileLock,
) -> Result<FragmentCoverageSchedulerState, Box<dyn std::error::Error + Send + Sync>> {
    validate_profile_lock(run_root, profile_id, lock)?;
    let path = scheduler_state_path(run_root, profile_id);
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(FragmentCoverageSchedulerState::default());
        }
        Err(error) => return Err(Box::new(error)),
    };
    let record: FragmentCoverageSchedulerStateRecord = serde_json::from_slice(&bytes)?;
    if record.schema_version != 1
        || record.record_type != "fragment_coverage_scheduler_state"
        || record.profile_id != profile_id
    {
        return Err(Box::new(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "invalid fragment coverage scheduler state at {}",
                path.display()
            ),
        )));
    }
    Ok(record.state)
}

/// Hold the profile lock for a scheduler-state/feedback read-modify-write
/// cycle. The file lock serializes separate processes; the mutex is required
/// because Unix fcntl locks are process-associated and do not serialize
/// threads in one process.
/// The lock has its own stable inode: the state itself is atomically replaced
/// on persist, so locking the state file directly would let another process
/// lock the replacement inode while this process still held the old one.
/// Every profile read/write API takes this guard and validates its canonical
/// profile directory so callers cannot accidentally split the transaction.
/// Waiting has no wall-clock cutoff: generation is part of the read/modify/
/// write transaction, so a queued same-profile request must wait for the
/// current owner rather than fail after an arbitrary short deadline.
#[derive(Debug)]
pub struct FragmentCoverageSchedulerStateFileLock {
    #[cfg(unix)]
    _file: fs::File,
    _process_guard: SchedulerStateProcessGuard,
    _profile_dir: PathBuf,
}

#[derive(Debug)]
struct SchedulerStateProcessGuard {
    profile_dir: PathBuf,
}

impl Drop for SchedulerStateProcessGuard {
    fn drop(&mut self) {
        let (active_profiles, available) = scheduler_state_process_locks();
        match active_profiles.lock() {
            Ok(mut active) => {
                if !active.remove(&self.profile_dir) {
                    eprintln!(
                        "fragment scheduler process lock marker was missing while releasing {:?}",
                        self.profile_dir
                    );
                }
                available.notify_all();
            }
            Err(_) => {
                // Keep the poisoned table fail-closed; future acquisition
                // reports the poison instead of allowing overlapping updates.
                eprintln!(
                    "fragment scheduler process lock table was poisoned while releasing {:?}",
                    self.profile_dir
                );
            }
        }
    }
}

static SCHEDULER_STATE_PROCESS_LOCKS:
    OnceLock<(Mutex<BTreeSet<PathBuf>>, Condvar)> = OnceLock::new();

fn scheduler_state_process_locks() -> &'static (Mutex<BTreeSet<PathBuf>>, Condvar) {
    SCHEDULER_STATE_PROCESS_LOCKS.get_or_init(|| (Mutex::new(BTreeSet::new()), Condvar::new()))
}

fn acquire_scheduler_state_process_lock(
    profile_dir: &Path,
) -> io::Result<SchedulerStateProcessGuard> {
    let (active_profiles, available) = scheduler_state_process_locks();
    let mut active = active_profiles.lock().map_err(|_| {
        io::Error::new(
            io::ErrorKind::Other,
            "fragment scheduler process lock table is poisoned; refusing state access",
        )
    })?;
    while active.contains(profile_dir) {
        active = available.wait(active).map_err(|_| {
            io::Error::new(
                io::ErrorKind::Other,
                "fragment scheduler process lock table is poisoned; refusing state access",
            )
        })?;
    }
    active.insert(profile_dir.to_path_buf());
    Ok(SchedulerStateProcessGuard {
        profile_dir: profile_dir.to_path_buf(),
    })
}

#[must_use = "hold this guard until the scheduler state has been persisted"]
pub fn lock_fragment_coverage_scheduler_state(
    run_root: &Path,
    profile_id: &str,
) -> Result<FragmentCoverageSchedulerStateFileLock, Box<dyn std::error::Error + Send + Sync>> {
    let profile_dir = profile_dir(run_root, profile_id);
    fs::create_dir_all(&profile_dir)?;
    let profile_dir = fs::canonicalize(profile_dir)?;
    let process_guard = acquire_scheduler_state_process_lock(&profile_dir)?;
    let lock_path = profile_dir.join("scheduler_rotation.lock");
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)?;

    if !file.metadata()?.file_type().is_file() {
        return Err(Box::new(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "fragment scheduler lock is not a regular file: {}",
                lock_path.display()
            ),
        )));
    }
    acquire_scheduler_state_file_lock(&file)?;
    verify_scheduler_state_lock_path(&lock_path, &file)?;

    #[cfg(unix)]
    {
        Ok(FragmentCoverageSchedulerStateFileLock {
            _file: file,
            _process_guard: process_guard,
            _profile_dir: profile_dir,
        })
    }
    #[cfg(not(unix))]
    {
        let _ = file;
        let _ = process_guard;
        Err(Box::new(io::Error::new(
            io::ErrorKind::Unsupported,
            "cross-process fragment scheduler locking is unavailable on this platform",
        )))
    }
}

#[cfg(unix)]
fn verify_scheduler_state_lock_path(path: &Path, file: &fs::File) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt;

    let opened = file.metadata()?;
    let linked = fs::symlink_metadata(path)?;
    if !linked.file_type().is_file() || opened.dev() != linked.dev() || opened.ino() != linked.ino()
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "fragment scheduler lock path changed while acquiring the profile lock",
        ));
    }
    Ok(())
}

#[cfg(not(unix))]
fn verify_scheduler_state_lock_path(_path: &Path, _file: &fs::File) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "cross-process fragment scheduler lock identity cannot be verified on this platform",
    ))
}

#[cfg(all(
    unix,
    not(any(
        target_os = "emscripten",
        target_os = "espidf",
        target_os = "fuchsia",
        target_os = "horizon",
        target_os = "redox",
        target_os = "vita",
        target_os = "wasi"
    ))
))]
fn acquire_scheduler_state_file_lock(file: &fs::File) -> io::Result<()> {
    // Use the blocking lock operation so cross-process profile transactions
    // queue without losing their scheduler-state read/modify/write update.
    // Interrupted waits are retried; all other OS lock errors remain fatal.
    rustix::io::retry_on_intr(|| {
        rustix::fs::fcntl_lock(file, rustix::fs::FlockOperation::LockExclusive)
    })
    .map_err(io::Error::from)
}

#[cfg(all(
    unix,
    any(
        target_os = "emscripten",
        target_os = "espidf",
        target_os = "fuchsia",
        target_os = "horizon",
        target_os = "redox",
        target_os = "vita",
        target_os = "wasi"
    )
))]
fn acquire_scheduler_state_file_lock(_file: &fs::File) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "cross-process fragment scheduler locking is unavailable on this platform",
    ))
}

#[cfg(not(unix))]
fn acquire_scheduler_state_file_lock(_file: &fs::File) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "cross-process fragment scheduler locking is unavailable on this platform",
    ))
}

/// Persist target rotation separately from execution feedback. A target
/// selection advances this state even if its bounded construction attempt
/// fails, so callers should write it after every generation attempt.
pub fn persist_fragment_coverage_scheduler_state(
    run_root: &Path,
    profile_id: &str,
    state: &FragmentCoverageSchedulerState,
    lock: &FragmentCoverageSchedulerStateFileLock,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    validate_profile_lock(run_root, profile_id, lock)?;
    let path = scheduler_state_path(run_root, profile_id);
    let parent = path.parent().expect("scheduler state path has a parent");
    fs::create_dir_all(parent)?;
    let file_name = path
        .file_name()
        .expect("scheduler state path has a filename")
        .to_string_lossy();
    let temporary = parent.join(format!(".{file_name}.{}.tmp", std::process::id()));
    let record = FragmentCoverageSchedulerStateRecord {
        schema_version: 1,
        record_type: "fragment_coverage_scheduler_state".to_string(),
        profile_id: profile_id.to_string(),
        state: state.clone(),
    };
    fs::write(&temporary, serde_json::to_vec_pretty(&record)?)?;
    fs::rename(&temporary, &path)?;
    Ok(())
}

pub(crate) fn persist_feedback_event(
    run_root: &Path,
    event: &FragmentCoverageFeedbackEvent,
    lock: &FragmentCoverageSchedulerStateFileLock,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    validate_profile_lock(run_root, &event.profile_id, lock)?;
    let profile_dir = profile_dir(run_root, &event.profile_id);
    fs::create_dir_all(&profile_dir)?;
    // The feedback store is shared across output directories. Include the
    // artifact identities in the event filename so two independent runs that
    // happen to use the same output-directory basename cannot overwrite each
    // other's observation. Identical replays remain idempotent.
    let mut identity = event.case_id.clone();
    identity.push('\0');
    identity.push_str(event.testcase_fingerprint.as_deref().unwrap_or("unknown"));
    for (provider, fingerprint) in &event.provider_manifest_fingerprints {
        identity.push('\0');
        identity.push_str(provider);
        identity.push('\0');
        identity.push_str(fingerprint);
    }
    for (provider, fingerprint) in &event.provider_execution_report_fingerprints {
        identity.push('\0');
        identity.push_str(provider);
        identity.push('\0');
        identity.push_str(fingerprint);
    }
    let file_name = format!(
        "{}_{}",
        safe_component(&event.case_id),
        stable_hash(identity.as_bytes())
    );
    let path = profile_dir.join(format!("{file_name}.json"));
    let temporary = profile_dir.join(format!(".{file_name}.{}.tmp", std::process::id()));
    let mut event = event.clone();
    event
        .recorded_at_unix_nanos
        .get_or_insert_with(unix_time_nanos);
    let json = serde_json::to_vec_pretty(&event)?;
    fs::write(&temporary, json)?;
    fs::rename(&temporary, &path)?;
    Ok(())
}

pub(crate) fn persist_generation_failure_event(
    run_root: &Path,
    profile_id: &str,
    case_id: &str,
    failure: &riscv_instruction::fragments::ScheduledFragmentGenerationFailure,
    lock: &FragmentCoverageSchedulerStateFileLock,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    validate_profile_lock(run_root, profile_id, lock)?;
    let profile_dir = profile_dir(run_root, profile_id);
    fs::create_dir_all(&profile_dir)?;
    let target_id = failure.target.stable_id();
    let legacy_suffix =
        stable_hash(format!("{case_id}:{target_id}:{}", failure.selection_seed).as_bytes());
    let legacy_file_name = format!(
        "failure_{}_{}_{}",
        safe_component(case_id),
        safe_component(&target_id),
        legacy_suffix,
    );
    let legacy_path = profile_dir.join(format!("{legacy_file_name}.json"));

    // A replay of the same failed request must not refresh its timestamp.
    // Feedback is folded in timestamp order, so rewriting an old failure
    // after a later success would otherwise resurrect a failure streak even
    // though no new deterministic attempt occurred. Keep the original path
    // for compatibility with already persisted failure events. If the same
    // case/target/selection seed produces different diagnostics (for example
    // after a generator change), retain that as a distinct event instead of
    // overwriting the previous evidence.
    if let Some(existing) = read_generation_failure_event(
        &legacy_path,
        profile_id,
        case_id,
        &target_id,
        failure.selection_seed,
    )? {
        if existing.attempts == failure.attempts {
            return Ok(());
        }
    }

    let path = if legacy_path.exists() {
        let mut replay_identity = format!(
            "{case_id}:{target_id}:{}:attempts",
            failure.selection_seed
        );
        for attempt in &failure.attempts {
            replay_identity.push('\0');
            replay_identity.push_str(attempt);
        }
        let replay_suffix = stable_hash(replay_identity.as_bytes());
        let file_name = format!(
            "failure_{}_{}_detail_{}",
            safe_component(case_id),
            safe_component(&target_id),
            replay_suffix,
        );
        profile_dir.join(format!("{file_name}.json"))
    } else {
        legacy_path
    };
    let file_name = path
        .file_stem()
        .expect("generation-failure path has a file stem")
        .to_string_lossy();
    if let Some(existing) = read_generation_failure_event(
        &path,
        profile_id,
        case_id,
        &target_id,
        failure.selection_seed,
    )? {
        if existing.attempts == failure.attempts {
            return Ok(());
        }
        return Err(invalid_feedback_record(
            &path,
            "generation-failure event identity collides with different attempt diagnostics",
        ));
    }

    let event = FragmentCoverageGenerationFailureEvent {
        schema_version: 2,
        record_type: "generation_failure".to_string(),
        profile_id: profile_id.to_string(),
        case_id: case_id.to_string(),
        target_id: target_id.clone(),
        recorded_at_unix_nanos: unix_time_nanos(),
        selection_seed: failure.selection_seed,
        previous_count: failure.previous_count,
        previous_failure_count: failure.previous_failure_count,
        failure_penalty: failure.failure_penalty,
        scheduling_score: failure.scheduling_score,
        attempts: failure.attempts.clone(),
        target_lifecycle: Some(FragmentTargetLifecycleEvidence {
            target_id: target_id.clone(),
            eligible_target_ids: failure.eligible_target_inventory.target_ids.clone(),
            eligible: Some(true),
            selected: Some(true),
            constructed: Some(false),
            emitted: Some(false),
            executed: Some(false),
            normal_completed: None,
            expected_trap_observed: None,
            unexpected_trap_observed: None,
            provider_observation_complete: None,
            fully_observed: None,
            compared: None,
            comparison_match: None,
            terminal_state: FragmentTargetLifecycleTerminalState::GenerationFailure,
        }),
    };
    let temporary = profile_dir.join(format!(".{file_name}.{}.tmp", std::process::id()));
    let json = serde_json::to_vec_pretty(&event)?;
    fs::write(&temporary, json)?;
    fs::rename(&temporary, &path)?;
    Ok(())
}

fn read_generation_failure_event(
    path: &Path,
    profile_id: &str,
    case_id: &str,
    target_id: &str,
    selection_seed: u64,
) -> Result<Option<FragmentCoverageGenerationFailureEvent>, Box<dyn std::error::Error + Send + Sync>> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(Box::new(error)),
    };
    let event: FragmentCoverageGenerationFailureEvent = serde_json::from_slice(&bytes)
        .map_err(|error| invalid_feedback_record(path, error))?;
    if !matches!(event.schema_version, 1..=2)
        || event.record_type != "generation_failure"
        || event.profile_id != profile_id
        || event.case_id != case_id
        || event.target_id != target_id
        || event.selection_seed != selection_seed
    {
        return Err(invalid_feedback_record(
            path,
            "generation-failure path contains a different event identity",
        ));
    }
    Ok(Some(event))
}

/// Persist failed focused-target construction from a generator that runs
/// outside the diff runner (for example `exec generate`). The case identity
/// includes the canonical output root, so an exact replay is idempotent while
/// separate output directories retain independent failure events. The caller
/// must keep the matching provider-profile lock for the entire operation.
pub fn persist_fragment_coverage_generation_failures(
    state_root: &Path,
    profile_id: &str,
    case_root: &Path,
    case_label: &str,
    failures: &[riscv_instruction::fragments::ScheduledFragmentGenerationFailure],
    lock: &FragmentCoverageSchedulerStateFileLock,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    validate_profile_lock(state_root, profile_id, lock)?;
    let case_id = with_run_root_identity(case_root, case_label);
    for failure in failures {
        persist_generation_failure_event(state_root, profile_id, &case_id, failure, lock)?;
    }
    Ok(())
}

fn record_target_lifecycle(
    by_target: &mut BTreeMap<String, FragmentTargetLifecycleCounters>,
    evidence: &FragmentTargetLifecycleEvidence,
) {
    let mut eligible_target_ids = evidence
        .eligible_target_ids
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>();
    // The selected target must remain represented for old schedule records
    // that do not carry an eligible inventory, and for malformed inventories
    // that omit the target they claim was selected.
    eligible_target_ids.insert(evidence.target_id.clone());

    for target_id in eligible_target_ids {
        let is_selected_target = target_id == evidence.target_id;
        let counters = by_target.entry(target_id).or_default();
        counters.observations = counters.observations.saturating_add(1);
        record_lifecycle_stage(
            &mut counters.eligible,
            if is_selected_target {
                evidence.eligible.or(Some(true))
            } else {
                Some(true)
            },
        );
        if is_selected_target {
            record_lifecycle_stage(&mut counters.selected, evidence.selected);
            record_lifecycle_stage(&mut counters.constructed, evidence.constructed);
            record_lifecycle_stage(&mut counters.emitted, evidence.emitted);
            record_lifecycle_stage(&mut counters.executed, evidence.executed);
            record_lifecycle_stage(&mut counters.normal_completed, evidence.normal_completed);
            record_lifecycle_stage(
                &mut counters.expected_trap_observed,
                evidence.expected_trap_observed,
            );
            record_lifecycle_stage(
                &mut counters.unexpected_trap_observed,
                evidence.unexpected_trap_observed,
            );
            record_lifecycle_stage(
                &mut counters.provider_observation_complete,
                evidence.provider_observation_complete,
            );
            record_lifecycle_stage(&mut counters.fully_observed, evidence.fully_observed);
            record_lifecycle_stage(&mut counters.compared, evidence.compared);
            record_lifecycle_stage(&mut counters.comparison_match, evidence.comparison_match);
            let terminal_count = counters
                .terminal_states
                .entry(evidence.terminal_state)
                .or_default();
            *terminal_count = terminal_count.saturating_add(1);
        } else {
            // These targets were eligible but were not selected for this
            // scheduled program. Later lifecycle stages remain unknown; they
            // are neither construction failures nor execution misses.
            record_lifecycle_stage(&mut counters.selected, Some(false));
            record_lifecycle_stage(&mut counters.constructed, None);
            record_lifecycle_stage(&mut counters.emitted, None);
            record_lifecycle_stage(&mut counters.executed, None);
            record_lifecycle_stage(&mut counters.normal_completed, None);
            record_lifecycle_stage(&mut counters.expected_trap_observed, None);
            record_lifecycle_stage(&mut counters.unexpected_trap_observed, None);
            record_lifecycle_stage(&mut counters.provider_observation_complete, None);
            record_lifecycle_stage(&mut counters.fully_observed, None);
            record_lifecycle_stage(&mut counters.compared, None);
            record_lifecycle_stage(&mut counters.comparison_match, None);
            let terminal_count = counters
                .terminal_states
                .entry(FragmentTargetLifecycleTerminalState::PendingOrUnknown)
                .or_default();
            *terminal_count = terminal_count.saturating_add(1);
        }
    }
}

fn record_interaction_edge_coverage(
    feedback: &mut LoadedFeedback,
    event: &FragmentCoverageFeedbackEvent,
    target: &FragmentCoverageTarget,
    lifecycle: Option<&FragmentTargetLifecycleEvidence>,
) {
    if !matches!(
        target,
        FragmentCoverageTarget::DataflowRelation { .. }
            | FragmentCoverageTarget::PeerRoundtrip
            | FragmentCoverageTarget::B4PeerRoundtrip
    ) {
        return;
    }

    let compared = lifecycle
        .and_then(|lifecycle| lifecycle.compared)
        .or_else(|| event.comparison_match.map(|_| true));
    let comparison_match = if compared == Some(true) {
        event.comparison_match
    } else {
        None
    };
    let target_emitted = lifecycle.and_then(|lifecycle| lifecycle.emitted);

    let target_counters = feedback
        .interaction_target_counters
        .entry(event.target_id.clone())
        .or_default();
    target_counters.observations = target_counters.observations.saturating_add(1);
    record_lifecycle_stage(
        &mut target_counters.relation_plan_bound,
        event.relation_plan_bound,
    );
    record_lifecycle_stage(&mut target_counters.target_emitted, target_emitted);
    record_lifecycle_stage(&mut target_counters.compared, compared);
    record_lifecycle_stage(
        &mut target_counters.comparison_match,
        comparison_match,
    );
    if let Some(count) = event.relation_edge_count {
        target_counters.planned_edge_count_observations = target_counters
            .planned_edge_count_observations
            .saturating_add(1);
        target_counters.planned_edge_count_total = target_counters
            .planned_edge_count_total
            .saturating_add(count as u64);
    } else {
        target_counters.planned_edge_count_unknown_observations = target_counters
            .planned_edge_count_unknown_observations
            .saturating_add(1);
    }

    let Some(raw_evidence) = event.interaction_evidence.as_ref() else {
        record_lifecycle_stage(&mut target_counters.edge_report_available, None);
        return;
    };
    let Ok(evidence) = serde_json::from_value::<PersistedInteractionEvidence>(raw_evidence.clone())
    else {
        // An older or malformed payload is unknown evidence. It contributes
        // no positive edge stages and must not be reconstructed from the
        // source manifest or aggregate lifecycle fields.
        record_lifecycle_stage(&mut target_counters.edge_report_available, Some(false));
        return;
    };
    if event.relation_plan_bound == Some(false)
        || event
            .relation_edge_count
            .is_some_and(|planned| planned != evidence.edges.len())
    {
        record_lifecycle_stage(&mut target_counters.edge_report_available, Some(false));
        return;
    }

    // Reject a contradictory edge payload as a unit. Partially accepting it
    // could turn duplicate or malformed endpoint evidence into coverage.
    let mut edge_ids = BTreeSet::new();
    let has_malformed_edge = evidence.edges.iter().any(|edge| {
        edge.left_mnemonic.trim().is_empty()
            || edge.right_mnemonic.trim().is_empty()
            || !edge_ids.insert((
                edge.instance_id,
                edge.left_hart,
                edge.left_ordinal,
                edge.right_hart,
                edge.right_ordinal,
            ))
    });
    if has_malformed_edge {
        record_lifecycle_stage(&mut target_counters.edge_report_available, Some(false));
        return;
    }
    record_lifecycle_stage(&mut target_counters.edge_report_available, Some(true));

    for edge in evidence.edges {
        let key = InteractionEdgeCoverageKey {
            target_id: event.target_id.clone(),
            left_hart_id: edge.left_hart,
            left_mnemonic: edge.left_mnemonic.to_ascii_lowercase(),
            right_hart_id: edge.right_hart,
            right_mnemonic: edge.right_mnemonic.to_ascii_lowercase(),
        };
        let counters = feedback.interaction_edge_counters.entry(key).or_default();
        counters.observations = counters.observations.saturating_add(1);
        record_lifecycle_stage(&mut counters.runtime_edge_record_present, Some(true));
        record_lifecycle_stage(&mut counters.target_emitted, target_emitted);
        record_lifecycle_stage(&mut counters.both_executed, edge.both_executed);
        record_lifecycle_stage(
            &mut counters.both_normally_retired,
            edge.both_normally_retired,
        );
        record_lifecycle_stage(
            &mut counters.expected_trap_observed,
            merge_endpoint_observation(
                edge.left_expected_trap_observed,
                edge.right_expected_trap_observed,
            ),
        );
        record_lifecycle_stage(
            &mut counters.unexpected_trap_observed,
            merge_endpoint_observation(
                edge.left_unexpected_trap_observed,
                edge.right_unexpected_trap_observed,
            ),
        );
        record_lifecycle_stage(
            &mut counters.write_effects_fully_observed,
            edge.write_effects_fully_observed,
        );
        record_lifecycle_stage(
            &mut counters.dynamic_value_flow_observed,
            edge.dynamic_value_flow_observed,
        );
        record_lifecycle_stage(&mut counters.exercised, edge.exercised);
        record_lifecycle_stage(
            &mut counters.read_from_observed,
            edge.read_from_observed,
        );
        record_lifecycle_stage(&mut counters.compared, compared);
        record_lifecycle_stage(&mut counters.comparison_match, comparison_match);
    }
}

fn merge_endpoint_observation(left: Option<bool>, right: Option<bool>) -> Option<bool> {
    match (left, right) {
        (Some(true), _) | (_, Some(true)) => Some(true),
        (Some(false), Some(false)) => Some(false),
        _ => None,
    }
}

fn record_lifecycle_stage(
    counts: &mut FragmentTargetLifecycleStageCounts,
    value: Option<bool>,
) {
    let counter = match value {
        Some(true) => &mut counts.yes,
        Some(false) => &mut counts.no,
        None => &mut counts.unknown,
    };
    *counter = counter.saturating_add(1);
}

fn unix_time_nanos() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos().min(u128::from(u64::MAX)) as u64)
        .unwrap_or(0)
}

fn profile_dir(run_root: &Path, profile_id: &str) -> std::path::PathBuf {
    run_root
        .join(FEEDBACK_DIR)
        .join(format!("{:016x}", stable_hash(profile_id.as_bytes())))
}

fn validate_profile_lock(
    run_root: &Path,
    profile_id: &str,
    lock: &FragmentCoverageSchedulerStateFileLock,
) -> io::Result<()> {
    let expected_profile_dir = profile_dir(run_root, profile_id).canonicalize()?;
    if expected_profile_dir != lock._profile_dir {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "fragment coverage operation received a lock for a different provider profile",
        ));
    }
    Ok(())
}

fn scheduler_state_path(run_root: &Path, profile_id: &str) -> std::path::PathBuf {
    profile_dir(run_root, profile_id).join("scheduler_rotation.state")
}

fn safe_component(value: &str) -> String {
    let cleaned = value
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '-' | '_') {
                character
            } else {
                '_'
            }
        })
        .collect::<String>();
    if cleaned.is_empty() {
        format!("case_{:016x}", stable_hash(value.as_bytes()))
    } else {
        cleaned
    }
}

fn stable_hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}
