use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    env,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use serde::Serialize;

use riscv_fuzz_plugin_api::{
    AlignmentMode, CoverageMode, ExecutionOutput, HartExecutionOutput, InstructionEvent,
    OwnedExecuteRequest, PreparedExecution, StreamingCollector, typed_instruction_signature,
    validate_dynamic_execution_identity, validate_typed_execution_output,
};
use riscv_fuzz_plugin_manager::PluginManager;
use riscv_fuzz_testcase_engine::{
    memory_observation::{
        ExecutionComparisonEnvironment, build_execution_comparison_environment,
        build_partial_execution_comparison_environment,
    },
    testcase::{GeneratedTestCase, HartPhase},
};

use super::{
    normalize::{
        WriteEffect, exception_outcome_mismatch, logical_instruction_effects_for_diff_with_view,
        logical_instruction_effects_for_streaming_with_view,
        phase_instruction_location_by_hart_local, relocated_address_effect_needs_streaming_barrier,
    },
    types::DiffAnalysisError,
    verification::initialization_effect_at_location,
    view::{
        DiffExecutionView, build_diff_execution_view_with_comparison_environment,
        build_partial_diff_execution_view_with_comparison_environment,
    },
};
use riscv_fuzz_toolchain::ContextBuildError;

enum WorkerMessage {
    Event {
        impl_ref: String,
        event: InstructionEvent,
    },
    Finished {
        impl_ref: String,
        elapsed: Duration,
        result: Result<(), String>,
    },
}

struct WorkerStreamReceiver {
    impl_ref: String,
    rx: tokio::sync::mpsc::Receiver<WorkerMessage>,
    closed: bool,
}

/// A runner-side liveness artifact. It reports delivery/consumption by the
/// host collector and deliberately makes no claim about provider CPU
/// scheduling: provider timestamps are local to a hart (or absent), and the
/// streaming ABI has no common provider/hart event clock.
#[derive(Debug, Serialize)]
struct RunnerStreamProgressArtifact {
    schema_version: u32,
    report_type: &'static str,
    observation_scope: &'static str,
    dispatch_contract: RunnerDispatchContract,
    providers: BTreeMap<String, RunnerProviderProgressEvidence>,
}

#[derive(Debug, Serialize)]
struct RunnerDispatchContract {
    policy: &'static str,
    configured_total_queue_capacity: usize,
    per_provider_queue_capacity: usize,
    provider_count: usize,
    effective_total_queue_capacity: usize,
    maximum_other_provider_messages_before_a_ready_provider_is_served: usize,
    applied: bool,
    verified_for_collected_messages: bool,
    cpu_scheduler_fairness_verified: bool,
    limitation: &'static str,
}

#[derive(Debug, Serialize)]
struct RunnerProviderProgressEvidence {
    terminal_state: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    terminal_reason: Option<String>,
    received_message_count: usize,
    received_instruction_event_count: usize,
    received_progress_signal_count: usize,
    received_completed_signal_count: usize,
    received_failed_signal_count: usize,
    last_runner_receive_order: Option<u64>,
    first_runner_receive_elapsed_micros: Option<u64>,
    last_runner_receive_elapsed_micros: Option<u64>,
    harts: BTreeMap<u32, RunnerHartProgressEvidence>,
}

impl Default for RunnerProviderProgressEvidence {
    fn default() -> Self {
        Self {
            terminal_state: "",
            terminal_reason: None,
            received_message_count: 0,
            received_instruction_event_count: 0,
            received_progress_signal_count: 0,
            received_completed_signal_count: 0,
            received_failed_signal_count: 0,
            last_runner_receive_order: None,
            first_runner_receive_elapsed_micros: None,
            last_runner_receive_elapsed_micros: None,
            harts: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Serialize)]
struct RunnerHartProgressEvidence {
    /// `progress` means at least one architectural instruction event for this
    /// hart reached the runner; `stall` is only a provider-wide stream-gap
    /// observation for a hart with no received instruction row; `unknown`
    /// means the stream cannot identify this hart's live execution state.
    status: &'static str,
    reason: String,
    expected_static_instruction_count: usize,
    received_instruction_event_count: usize,
    last_runner_receive_order: Option<u64>,
    first_runner_receive_elapsed_micros: Option<u64>,
    last_runner_receive_elapsed_micros: Option<u64>,
}

#[derive(Debug, Default)]
struct RunnerHartProgressCounter {
    instruction_events: usize,
    last_receive_order: Option<u64>,
    first_receive_elapsed_micros: Option<u64>,
    last_receive_elapsed_micros: Option<u64>,
}

#[derive(Debug, Default)]
struct RunnerProviderProgressCounter {
    evidence: RunnerProviderProgressEvidence,
    harts: BTreeMap<u32, RunnerHartProgressCounter>,
}

#[derive(Debug)]
struct RunnerStreamProgressCollector {
    providers: BTreeMap<String, RunnerProviderProgressCounter>,
    receive_order: u64,
    provider_gap_stall_reasons: BTreeMap<String, String>,
    provider_count: usize,
    configured_total_queue_capacity: usize,
    per_provider_queue_capacity: usize,
}

impl RunnerStreamProgressCollector {
    fn new(
        impl_order: &[String],
        layouts: &HashMap<String, HartIndexLayout>,
        configured_total_queue_capacity: usize,
        per_provider_queue_capacity: usize,
    ) -> Self {
        let providers = impl_order
            .iter()
            .map(|impl_ref| {
                let mut provider = RunnerProviderProgressCounter::default();
                if let Some(layout) = layouts.get(impl_ref) {
                    for hart_id in layout.hart_instruction_counts.keys() {
                        provider.harts.entry(*hart_id).or_default();
                    }
                }
                (impl_ref.clone(), provider)
            })
            .collect();
        Self {
            providers,
            receive_order: 0,
            provider_gap_stall_reasons: BTreeMap::new(),
            provider_count: impl_order.len(),
            configured_total_queue_capacity,
            per_provider_queue_capacity,
        }
    }

    fn record(&mut self, message: &WorkerMessage, received_elapsed: Duration) {
        self.receive_order = self.receive_order.saturating_add(1);
        let elapsed_micros = received_elapsed.as_micros().min(u128::from(u64::MAX)) as u64;
        let (impl_ref, event) = match message {
            WorkerMessage::Event { impl_ref, event } => (impl_ref, Some(event)),
            WorkerMessage::Finished { impl_ref, result, .. } => {
                let Some(provider) = self.providers.get_mut(impl_ref) else {
                    return;
                };
                provider.evidence.received_message_count =
                    provider.evidence.received_message_count.saturating_add(1);
                provider.evidence.last_runner_receive_order = Some(self.receive_order);
                provider
                    .evidence
                    .first_runner_receive_elapsed_micros
                    .get_or_insert(elapsed_micros);
                provider.evidence.last_runner_receive_elapsed_micros = Some(elapsed_micros);
                match result {
                    Ok(()) => {
                        provider.evidence.terminal_state = "completed";
                        provider.evidence.terminal_reason = None;
                    }
                    Err(reason) => {
                        provider.evidence.terminal_state = "failed";
                        provider.evidence.terminal_reason = Some(reason.clone());
                    }
                }
                return;
            }
        };
        let Some(provider) = self.providers.get_mut(impl_ref) else {
            return;
        };
        provider.evidence.received_message_count =
            provider.evidence.received_message_count.saturating_add(1);
        provider.evidence.last_runner_receive_order = Some(self.receive_order);
        provider
            .evidence
            .first_runner_receive_elapsed_micros
            .get_or_insert(elapsed_micros);
        provider.evidence.last_runner_receive_elapsed_micros = Some(elapsed_micros);
        let Some(event) = event else {
            return;
        };
        match event {
            InstructionEvent::Instruction { hart_id, .. } => {
                provider.evidence.received_instruction_event_count = provider
                    .evidence
                    .received_instruction_event_count
                    .saturating_add(1);
                let hart = provider.harts.entry(*hart_id).or_default();
                hart.instruction_events = hart.instruction_events.saturating_add(1);
                hart.last_receive_order = Some(self.receive_order);
                hart.first_receive_elapsed_micros
                    .get_or_insert(elapsed_micros);
                hart.last_receive_elapsed_micros = Some(elapsed_micros);
            }
            InstructionEvent::Progress { .. } => {
                provider.evidence.received_progress_signal_count = provider
                    .evidence
                    .received_progress_signal_count
                    .saturating_add(1);
            }
            InstructionEvent::Completed { .. } => {
                provider.evidence.received_completed_signal_count = provider
                    .evidence
                    .received_completed_signal_count
                    .saturating_add(1);
            }
            InstructionEvent::Failed { .. } => {
                provider.evidence.received_failed_signal_count = provider
                    .evidence
                    .received_failed_signal_count
                    .saturating_add(1);
            }
        }
    }

    fn record_provider_gap_stall(&mut self, impl_ref: String, reason: String) {
        self.provider_gap_stall_reasons.insert(impl_ref, reason);
    }

    fn artifact(&self, layouts: &HashMap<String, HartIndexLayout>) -> RunnerStreamProgressArtifact {
        let providers = self
            .providers
            .iter()
            .map(|(impl_ref, provider)| {
                let mut evidence = RunnerProviderProgressEvidence {
                    terminal_state: if provider.evidence.terminal_state.is_empty() {
                        "incomplete_or_cancelled"
                    } else {
                        provider.evidence.terminal_state
                    },
                    terminal_reason: provider.evidence.terminal_reason.clone(),
                    received_message_count: provider.evidence.received_message_count,
                    received_instruction_event_count: provider
                        .evidence
                        .received_instruction_event_count,
                    received_progress_signal_count: provider
                        .evidence
                        .received_progress_signal_count,
                    received_completed_signal_count: provider
                        .evidence
                        .received_completed_signal_count,
                    received_failed_signal_count: provider.evidence.received_failed_signal_count,
                    last_runner_receive_order: provider.evidence.last_runner_receive_order,
                    first_runner_receive_elapsed_micros: provider
                        .evidence
                        .first_runner_receive_elapsed_micros,
                    last_runner_receive_elapsed_micros: provider
                        .evidence
                        .last_runner_receive_elapsed_micros,
                    harts: BTreeMap::new(),
                };
                let layout = layouts.get(impl_ref);
                let mut hart_ids = provider.harts.keys().copied().collect::<BTreeSet<_>>();
                if let Some(layout) = layout {
                    hart_ids.extend(layout.hart_instruction_counts.keys().copied());
                }
                for hart_id in hart_ids {
                    let counter = provider.harts.get(&hart_id);
                    let received = counter.map_or(0, |counter| counter.instruction_events);
                    let expected = layout
                        .and_then(|layout| layout.hart_instruction_counts.get(&hart_id))
                        .copied()
                        .unwrap_or(0);
                    let (status, reason) = if received > 0 {
                        (
                            "progress",
                            format!(
                                "runner consumed {received} instruction event(s) for this hart; this proves delivery only, not CPU scheduler fairness"
                            ),
                        )
                    } else if let Some(stall_reason) =
                        self.provider_gap_stall_reasons.get(impl_ref)
                    {
                        (
                            "stall",
                            format!(
                                "no instruction event for this hart was consumed before the provider-wide stream gap: {stall_reason}; no per-hart provider clock is available"
                            ),
                        )
                    } else if expected == 0 {
                        (
                            "unknown",
                            "no static traceable instruction is expected for this hart; no scheduler conclusion is available".to_string(),
                        )
                    } else if provider.evidence.terminal_state == "completed" {
                        (
                            "unknown",
                            "provider worker completed without a runner-observed instruction event for this hart; provider/hart scheduling state is unavailable".to_string(),
                        )
                    } else {
                        (
                            "unknown",
                            "no instruction event for this hart was consumed; provider/hart scheduling state and emission time are unavailable".to_string(),
                        )
                    };
                    evidence.harts.insert(
                        hart_id,
                        RunnerHartProgressEvidence {
                            status,
                            reason,
                            expected_static_instruction_count: expected,
                            received_instruction_event_count: received,
                            last_runner_receive_order: counter
                                .and_then(|counter| counter.last_receive_order),
                            first_runner_receive_elapsed_micros: counter
                                .and_then(|counter| counter.first_receive_elapsed_micros),
                            last_runner_receive_elapsed_micros: counter
                                .and_then(|counter| counter.last_receive_elapsed_micros),
                        },
                    );
                }
                (impl_ref.clone(), evidence)
            })
            .collect();
        RunnerStreamProgressArtifact {
            schema_version: 1,
            report_type: "runner_stream_progress",
            observation_scope: "runner_event_queue_delivery_only",
            dispatch_contract: RunnerDispatchContract {
                policy: "bounded_per_provider_fifo_queues_with_round_robin_drain_of_ready_providers",
                configured_total_queue_capacity: self.configured_total_queue_capacity,
                per_provider_queue_capacity: self.per_provider_queue_capacity,
                provider_count: self.provider_count,
                effective_total_queue_capacity: self
                    .per_provider_queue_capacity
                    .saturating_mul(self.provider_count),
                maximum_other_provider_messages_before_a_ready_provider_is_served: self
                    .provider_count
                    .saturating_sub(1),
                applied: true,
                verified_for_collected_messages: true,
                cpu_scheduler_fairness_verified: false,
                limitation: "the provider streaming ABI has no common provider/hart event clock; host receive order proves only that accepted runner events are drained with bounded round-robin service",
            },
            providers,
        }
    }
}

async fn publish_worker_message(
    tx: &tokio::sync::mpsc::Sender<WorkerMessage>,
    wake_tx: &tokio::sync::mpsc::Sender<()>,
    message: WorkerMessage,
) -> bool {
    tx.send(message).await.is_ok()
        && match wake_tx.try_send(()) {
            Ok(()) | Err(tokio::sync::mpsc::error::TrySendError::Full(())) => true,
            Err(tokio::sync::mpsc::error::TrySendError::Closed(())) => false,
        }
}

async fn next_round_robin_worker_message(
    receivers: &mut [WorkerStreamReceiver],
    wake_rx: &mut tokio::sync::mpsc::Receiver<()>,
    cursor: &mut usize,
) -> Option<WorkerMessage> {
    loop {
        if receivers.is_empty() {
            return None;
        }
        let mut closed_provider = None;
        let len = receivers.len();
        for offset in 0..len {
            let index = (*cursor + offset) % len;
            if receivers[index].closed {
                continue;
            }
            match receivers[index].rx.try_recv() {
                Ok(message) => {
                    if matches!(&message, WorkerMessage::Finished { .. }) {
                        // A provider emits its terminal message only after its
                        // callback has stopped sending events; FIFO ordering
                        // makes this channel drained for the remainder of the
                        // run and prevents a duplicate synthetic terminal.
                        receivers[index].closed = true;
                    }
                    *cursor = (index + 1) % len;
                    return Some(message);
                }
                Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {}
                Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                    receivers[index].closed = true;
                    closed_provider.get_or_insert_with(|| receivers[index].impl_ref.clone());
                }
            }
        }
        if let Some(impl_ref) = closed_provider {
            if let Some(index) = receivers.iter().position(|receiver| receiver.impl_ref == impl_ref)
            {
                *cursor = (index + 1) % len;
            }
            return Some(WorkerMessage::Finished {
                impl_ref,
                elapsed: Duration::ZERO,
                result: Err("streaming worker channel closed before a terminal message".to_string()),
            });
        }
        if wake_rx.recv().await.is_none() {
            // All worker wake senders are gone. Re-scan the provider queues
            // once more so queued terminal messages are drained before closed
            // channels are surfaced as synthetic worker failures.
            continue;
        }
    }
}

#[derive(Default)]
struct ImplStreamState {
    collector: StreamingCollector,
    progress_by_hart: BTreeMap<u32, HartStreamingProgress>,
    raw_output: Option<ExecutionOutput>,
    context: Option<DiffExecutionView>,
    /// Comparison metadata captured before the collector is trimmed at the
    /// first divergence.  Named protocol regions (in particular LR/SC
    /// target objects) may be anchored by setup rows that occur before the
    /// retained frontier.  Rebuilding the environment from the trimmed
    /// output would lose those anchors and can turn a real successful SC
    /// write into an evidence failure.
    pre_trim_comparison_environment: Option<ExecutionComparisonEnvironment>,
    /// `(hart_id, local_instruction_index)` -> position in `context.logical_view`.
    ///
    /// Built once per `refresh_context` from `DiffExecutionView::logical_instruction_index`
    /// so the streaming comparison can probe the frontier row in O(1) instead of a
    /// linear scan of a view that can grow to tens of thousands of entries.
    logical_index: HashMap<(u32, usize), usize>,
    /// Per-hart sparse-ready upper bound the cached context was built from.
    ///
    /// A partial view (`build_partial_diff_execution_view`) still carries an empty
    /// placeholder entry for every input local index, so `logical_index` cannot tell
    /// which rows are real.  This field records how far each hart's sparse-ready rows
    /// were covered at the last build; the comparison sweep must not advance past it
    /// without a rebuild, otherwise it would compare an unobserved placeholder before
    /// the provider's lookahead has elapsed.
    context_covered_sealed: BTreeMap<u32, usize>,
    context_dirty: bool,
    /// Strict fragment identity binding requires every provider's terminal
    /// event before output comparison can be released.
    provider_completed_event_seen: bool,
    /// A V2 provider has a large dynamic event stream for a comparatively
    /// small static testcase.  Such streams can safely use a wider context
    /// refresh batch; legacy providers retain the small batch needed by the
    /// first-divergence unit tests and low-volume traces.
    dynamic_identity_seen: bool,
    finished: bool,
    elapsed: Option<Duration>,
}

#[derive(Debug, Default, Clone)]
struct HartStreamingProgress {
    seen_trace_local_indices: BTreeSet<usize>,
    last_observed_local_index: Option<usize>,
    /// Highest static local index observed so far.  The streaming frontier is
    /// intentionally sparse: a control-flow path may legitimately skip a
    /// static source row (for example, a rendezvous polling branch).  Requiring
    /// every lower TraceInstId to be present would then hold the comparator
    /// forever even though later rows from the same execution are available.
    /// `sealed_local_prefix_len` is retained as the existing field name/API,
    /// but means "sparse-ready upper bound" rather than a contiguous proof.
    sealed_local_prefix_len: usize,
    last_non_traceable_pc: Option<u64>,
    repeated_non_traceable_pc_count: usize,
    non_traceable_spin_detected: bool,
}

#[derive(Debug, Default, Clone)]
struct HartIndexLayout {
    hart_instruction_counts: BTreeMap<u32, usize>,
    /// The generated testcase must render the same static input for each
    /// provider so their observed outputs can be aligned by hart/local index.
    hart_instruction_signatures: BTreeMap<u32, Vec<String>>,
}

impl PartialEq for HartIndexLayout {
    fn eq(&self, other: &Self) -> bool {
        self.hart_instruction_counts == other.hart_instruction_counts
            && self.hart_instruction_signatures == other.hart_instruction_signatures
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct StreamDivergencePoint {
    pub(super) hart_id: u32,
    pub(super) local_index: usize,
}

pub(super) struct StreamingDiffExecutionResult {
    pub(super) outputs: HashMap<String, DiffExecutionView>,
    pub(super) raw_outputs: HashMap<String, ExecutionOutput>,
    pub(super) first_divergence: Option<StreamDivergencePoint>,
    pub(super) timings: HashMap<String, Duration>,
    pub(super) physical_manifests:
        Option<BTreeMap<String, crate::fragment_physical::ProviderPhysicalManifest>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamingStopMode {
    None,
    AnyDivergence,
}

type TypedSequencesPerHart = Vec<(
    u32,
    Vec<riscv_instruction_types::InstructionSequence<riscv_instruction::RiscvInstruction>>,
)>;

#[derive(Clone)]
struct StreamingExecutionCase {
    testcase: GeneratedTestCase,
    per_hart_typed: TypedSequencesPerHart,
}

pub(super) async fn execute_testcase_streaming_diff_detailed(
    testcase: &GeneratedTestCase,
    impl_order: &[String],
    run_dir: &Path,
    coverage_mode: CoverageMode,
    defer_comparison_until_completion: bool,
) -> Result<StreamingDiffExecutionResult, DiffAnalysisError> {
    let mut cases = HashMap::new();
    for impl_ref in impl_order {
        let per_hart_typed = testcase
            .combined_typed_sequences_per_hart_of(impl_ref)
            .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                core_id: impl_ref.clone(),
            })?;
        cases.insert(
            impl_ref.clone(),
            StreamingExecutionCase {
                testcase: testcase.clone(),
                per_hart_typed,
            },
        );
    }
    if defer_comparison_until_completion {
        // A strict sealed-fragment pass must retain complete provider runs so
        // the linked final ELF identities can be bound before any architectural
        // difference is classified. The regular strict comparator runs on the
        // completed outputs after the runner validates those image bindings.
        execute_streaming_diff_cases_with_mode(
            testcase,
            impl_order,
            run_dir,
            coverage_mode,
            cases,
            StreamingStopMode::None,
            true,
        )
        .await
    } else {
        execute_streaming_diff_cases(testcase, impl_order, run_dir, coverage_mode, cases).await
    }
}

pub(super) async fn execute_per_impl_testcases_streaming_diff(
    canonical_testcase: &GeneratedTestCase,
    per_impl_testcases: &HashMap<String, GeneratedTestCase>,
    impl_order: &[String],
    run_dir: &Path,
    coverage_mode: CoverageMode,
) -> Result<StreamingDiffExecutionResult, DiffAnalysisError> {
    let mut cases = HashMap::new();
    for impl_ref in impl_order {
        let testcase = per_impl_testcases.get(impl_ref).ok_or_else(|| {
            DiffAnalysisError::MissingInstructions {
                core_id: impl_ref.clone(),
            }
        })?;
        let per_hart_typed = testcase
            .combined_typed_sequences_per_hart_of(impl_ref)
            .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                core_id: impl_ref.clone(),
            })?;
        cases.insert(
            impl_ref.clone(),
            StreamingExecutionCase {
                testcase: testcase.clone(),
                per_hart_typed,
            },
        );
    }
    execute_streaming_diff_cases(
        canonical_testcase,
        impl_order,
        run_dir,
        coverage_mode,
        cases,
    )
    .await
}

pub(super) async fn execute_per_impl_testcases_streaming_full(
    canonical_testcase: &GeneratedTestCase,
    per_impl_testcases: &HashMap<String, GeneratedTestCase>,
    impl_order: &[String],
    run_dir: &Path,
    coverage_mode: CoverageMode,
) -> Result<StreamingDiffExecutionResult, DiffAnalysisError> {
    let mut cases = HashMap::new();
    for impl_ref in impl_order {
        let testcase = per_impl_testcases.get(impl_ref).ok_or_else(|| {
            DiffAnalysisError::MissingInstructions {
                core_id: impl_ref.clone(),
            }
        })?;
        let per_hart_typed = testcase
            .combined_typed_sequences_per_hart_of(impl_ref)
            .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                core_id: impl_ref.clone(),
            })?;
        cases.insert(
            impl_ref.clone(),
            StreamingExecutionCase {
                testcase: testcase.clone(),
                per_hart_typed,
            },
        );
    }
    execute_streaming_diff_cases_with_mode(
        canonical_testcase,
        impl_order,
        run_dir,
        coverage_mode,
        cases,
        StreamingStopMode::None,
        false,
    )
    .await
}

async fn execute_streaming_diff_cases(
    compare_testcase: &GeneratedTestCase,
    impl_order: &[String],
    run_dir: &Path,
    coverage_mode: CoverageMode,
    cases: HashMap<String, StreamingExecutionCase>,
) -> Result<StreamingDiffExecutionResult, DiffAnalysisError> {
    execute_streaming_diff_cases_with_mode(
        compare_testcase,
        impl_order,
        run_dir,
        coverage_mode,
        cases,
        StreamingStopMode::AnyDivergence,
        false,
    )
    .await
}

async fn execute_streaming_diff_cases_with_mode(
    compare_testcase: &GeneratedTestCase,
    impl_order: &[String],
    run_dir: &Path,
    coverage_mode: CoverageMode,
    cases: HashMap<String, StreamingExecutionCase>,
    stop_mode: StreamingStopMode,
    require_provider_terminal: bool,
) -> Result<StreamingDiffExecutionResult, DiffAnalysisError> {
    let plugin_manager = PluginManager::global();
    let mut hart_layouts = HashMap::new();
    for impl_ref in impl_order {
        let case = cases
            .get(impl_ref)
            .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                core_id: impl_ref.clone(),
            })?;
        let layout = hart_index_layout(&case.per_hart_typed);
        hart_layouts.insert(impl_ref.clone(), layout);
    }
    let reference_hart_instruction_counts = impl_order
        .first()
        .and_then(|impl_ref| hart_layouts.get(impl_ref))
        .map(|layout| layout.hart_instruction_counts.clone())
        .unwrap_or_default();
    let (early_compare_enabled, compare_hart_instruction_counts) = match stop_mode {
        StreamingStopMode::None => (false, reference_hart_instruction_counts),
        StreamingStopMode::AnyDivergence => {
            // A TraceInstId is a static (hart, local-index) identity, not a
            // dynamic retirement timestamp.  The streaming comparator can
            // therefore only establish a safe frontier when every provider
            // and the canonical testcase expose exactly the same per-hart
            // static layout.  If they do not, continuing to collect a full
            // trace and asking the batch detector for a "first" difference
            // would silently compare misaligned rows.
            let canonical_layout = impl_order.first().map(|impl_ref| {
                compare_testcase
                    .combined_typed_sequences_per_hart_of(impl_ref)
                    .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                        core_id: impl_ref.clone(),
                    })
                    .map(|typed| hart_index_layout(&typed))
            });
            let canonical_layout = canonical_layout.transpose()?;
            (
                true,
                comparable_hart_instruction_counts(
                    impl_order,
                    &hart_layouts,
                    canonical_layout.as_ref(),
                )?,
            )
        }
    };
    let init_hart_instruction_counts = hart_init_instruction_counts(compare_testcase);
    let seal_lookahead = streaming_logical_completion_lookahead();

    // Pre-flight validation before starting worker tasks, so capability errors
    // fail deterministically and do not race with partially emitted traces.
    let mut requests = HashMap::new();
    for impl_ref in impl_order {
        let dir = run_dir.join(impl_ref);
        let case = cases
            .get(impl_ref)
            .expect("cases was populated for every impl");
        let alignment_mode = alignment_mode_for(&case.testcase)?;
        let request = OwnedExecuteRequest {
            run_root: dir,
            isa_base: case.testcase.config.isa_base,
            hart_inputs: case.per_hart_typed.clone(),
            extension_override: Some(case.testcase.extensions.clone()),
            float_mode_override: None,
            alignment_mode,
            coverage_mode,
            testcase_ram_range: case.testcase.mem_range.get(impl_ref).copied(),
        };
        plugin_manager
            .validate_with_request(impl_ref.clone(), request.clone())
            .await
            .map_err(|err| DiffAnalysisError::Execution(Box::new(err)))?;
        requests.insert(impl_ref.clone(), request);
    }

    // Strict sealed fragments build every provider image first. The host then
    // reconstructs each hart map from the committed ELF and checks exact image
    // and map equality before any worker can start a simulator.
    let mut prepared = BTreeMap::<String, PreparedExecution>::new();
    let mut preflight_physical_manifests = None;
    if require_provider_terminal {
        for impl_ref in impl_order {
            let request = requests
                .get(impl_ref)
                .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                    core_id: impl_ref.clone(),
                })?
                .clone();
            let committed = plugin_manager
                .prepare_execution_with_request(impl_ref.clone(), request)
                .await
                .map_err(|err| DiffAnalysisError::Execution(Box::new(err)))?;
            prepared.insert(impl_ref.clone(), committed);
        }
        let physical = crate::fragment_physical::certify_fragment_physical_artifacts(
            compare_testcase,
            impl_order,
            run_dir,
        )?;
        crate::fragment_physical::validate_prepared_physical_manifests(
            impl_order,
            &prepared,
            &physical,
        )?;
        crate::fragment_physical::certify_strict_fragment_image_binding(
            compare_testcase,
            impl_order,
            run_dir,
            &physical,
        )?;
        preflight_physical_manifests = Some(physical);
    }

    // The receiver performs context rebuilds and frontier comparison, so an
    // unbounded queue lets a fast provider enqueue an entire trace before the
    // first divergence is observed. Give each provider its own bounded FIFO
    // and drain one ready message per provider in round-robin order. A silent
    // provider cannot hold the receiver while another provider has queued
    // work; callbacks still apply bounded backpressure.
    let configured_total_queue_capacity = streaming_event_queue_capacity();
    let provider_count = impl_order.len().max(1);
    let per_provider_queue_capacity = configured_total_queue_capacity
        .div_ceil(provider_count)
        .max(1);
    // One coalescing wake token is enough because the receiver always scans
    // provider queues before sleeping. This keeps liveness signaling bounded
    // even when providers emit very long traces.
    let (wake_tx, mut wake_rx) = tokio::sync::mpsc::channel::<()>(1);
    let mut worker_senders = HashMap::new();
    let mut worker_receivers = Vec::with_capacity(impl_order.len());
    for impl_ref in impl_order {
        let (worker_tx, worker_rx) =
            tokio::sync::mpsc::channel::<WorkerMessage>(per_provider_queue_capacity);
        worker_senders.insert(impl_ref.clone(), worker_tx);
        worker_receivers.push(WorkerStreamReceiver {
            impl_ref: impl_ref.clone(),
            rx: worker_rx,
            closed: false,
        });
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let cases_arc = Arc::new(cases);
    let prepared_arc = Arc::new(prepared);
    let run_dir = run_dir.to_path_buf();
    let mut handles = Vec::with_capacity(impl_order.len());

    for impl_ref in impl_order.iter().cloned() {
        let tx = worker_senders
            .get(&impl_ref)
            .expect("provider stream sender was initialized")
            .clone();
        let worker_wake_tx = wake_tx.clone();
        let cancel = Arc::clone(&cancel);
        let cases = Arc::clone(&cases_arc);
        let prepared = Arc::clone(&prepared_arc);
        let root = run_dir.clone();
        handles.push(tokio::spawn(async move {
            let started = Instant::now();
            let plugin_manager = PluginManager::global();
            let case = match cases.get(&impl_ref) {
                Some(v) => v,
                None => {
                    let _ = publish_worker_message(
                        &tx,
                        &worker_wake_tx,
                        WorkerMessage::Finished {
                            impl_ref,
                            elapsed: started.elapsed(),
                            result: Err("missing typed inputs for streaming worker".to_string()),
                        },
                    )
                    .await;
                    return;
                }
            };
            let alignment_mode =
                match alignment_mode_for(&case.testcase).map_err(|err| err.to_string()) {
                    Ok(mode) => mode,
                    Err(error_message) => {
                        let _ = publish_worker_message(
                            &tx,
                            &worker_wake_tx,
                            WorkerMessage::Finished {
                                impl_ref,
                                elapsed: started.elapsed(),
                                result: Err(error_message),
                            },
                        )
                        .await;
                        return;
                    }
                };
            let request = OwnedExecuteRequest {
                run_root: root.join(&impl_ref),
                isa_base: case.testcase.config.isa_base,
                hart_inputs: case.per_hart_typed.clone(),
                extension_override: Some(case.testcase.extensions.clone()),
                float_mode_override: None,
                alignment_mode,
                coverage_mode,
                testcase_ram_range: case.testcase.mem_range.get(&impl_ref).copied(),
            };

            let event_impl_ref = impl_ref.clone();
            let event_tx = tx.clone();
            let event_wake_tx = worker_wake_tx.clone();
            let event_cancel = Arc::clone(&cancel);
            let prepared_execution = prepared.get(&impl_ref).cloned();
            let result = if let Some(prepared_execution) = prepared_execution {
                plugin_manager
                    .execute_prepared_streaming_with_request(
                        impl_ref.clone(),
                        request,
                        prepared_execution,
                        move |event| {
                            if event_cancel.load(Ordering::SeqCst) {
                                return false;
                            }
                            let delivered = event_tx
                                .blocking_send(WorkerMessage::Event {
                                    impl_ref: event_impl_ref.clone(),
                                    event,
                                })
                                .is_ok();
                            let notified = delivered
                                && match event_wake_tx.try_send(()) {
                                    Ok(())
                                    | Err(tokio::sync::mpsc::error::TrySendError::Full(())) => {
                                        true
                                    }
                                    Err(tokio::sync::mpsc::error::TrySendError::Closed(())) => {
                                        false
                                    }
                                };
                            notified && !event_cancel.load(Ordering::SeqCst)
                        },
                    )
                    .await
                    .map_err(|err| err.to_string())
            } else {
                plugin_manager
                    .execute_streaming_with_request(impl_ref.clone(), request, move |event| {
                    if event_cancel.load(Ordering::SeqCst) {
                        return false;
                    }
                    let delivered = event_tx
                        .blocking_send(WorkerMessage::Event {
                            impl_ref: event_impl_ref.clone(),
                            event,
                        })
                        .is_ok();
                    let notified = delivered
                        && match event_wake_tx.try_send(()) {
                            Ok(())
                            | Err(tokio::sync::mpsc::error::TrySendError::Full(())) => true,
                            Err(tokio::sync::mpsc::error::TrySendError::Closed(())) => false,
                        };
                    notified && !event_cancel.load(Ordering::SeqCst)
                    })
                    .await
                    .map_err(|err| err.to_string())
            };

            let _ = publish_worker_message(
                &tx,
                &worker_wake_tx,
                WorkerMessage::Finished {
                    impl_ref,
                    elapsed: started.elapsed(),
                    result,
                },
            )
            .await;
        }));
    }
    drop(worker_senders);
    drop(wake_tx);

    let mut states = impl_order
        .iter()
        .cloned()
        .map(|impl_ref| (impl_ref, ImplStreamState::default()))
        .collect::<HashMap<_, _>>();
    // All fallible work after workers start goes through this shared
    // finalizer. This keeps collector prefixes available even when an
    // internal comparison/context helper fails before the ordinary terminal
    // error branch is reached.
    macro_rules! fail_with_partial_trace {
        ($error:expr) => {{
            let error = $error;
            let reason = error.to_string();
            persist_partial_streaming_outputs(
                &run_dir,
                impl_order,
                &cases_arc,
                &states,
                &reason,
            )?;
            return Err(error);
        }};
    }
    macro_rules! with_partial_trace {
        ($result:expr) => {{
            match $result {
                Ok(value) => value,
                Err(error) => fail_with_partial_trace!(error),
            }
        }};
    }
    let mut first_error: Option<String> = None;
    let mut first_divergence: Option<StreamDivergencePoint> = None;
    // A relocated-address mismatch can be transient while one provider has
    // emitted only the first half of its PC-relative expansion. Defer only
    // that mechanical normalization case until its terminal write arrives.
    let mut pending_evidence: Option<StreamDivergencePoint> = None;
    let mut next_compare_by_hart = compare_hart_instruction_counts
        .keys()
        .copied()
        .map(|hart_id| (hart_id, 0usize))
        .collect::<BTreeMap<_, _>>();
    let mut finished_count = 0usize;
    let event_gap_timeout = streaming_event_gap_timeout_for(compare_testcase);
    let overall_timeout = streaming_overall_timeout_for(compare_testcase);
    let run_started_at = Instant::now();
    let mut stream_progress = RunnerStreamProgressCollector::new(
        impl_order,
        &hart_layouts,
        configured_total_queue_capacity,
        per_provider_queue_capacity,
    );
    let mut round_robin_cursor = 0usize;
    // Start the no-event watchdog at worker launch, not at the first event. A
    // DUT that never emits its first row must fail as a stall after the short
    // gap timeout rather than waiting for the long overall execution budget.
    let mut last_event_at = impl_order
        .iter()
        .cloned()
        .map(|impl_ref| (impl_ref, run_started_at))
        .collect::<HashMap<_, _>>();
    let mut traceable_execution_complete = false;
    let mut allow_missing_after_traceable_completion = false;
    let mut wait_for_perf_after_traceable_completion = false;

    while finished_count < impl_order.len() {
        let use_poll_timeout = event_gap_timeout.is_some() || overall_timeout.is_some();
        let message = match use_poll_timeout {
            true => match tokio::time::timeout(
                Duration::from_millis(50),
                next_round_robin_worker_message(
                    &mut worker_receivers,
                    &mut wake_rx,
                    &mut round_robin_cursor,
                ),
            )
            .await
            {
                Ok(Some(message)) => message,
                Ok(None) => break,
                Err(_) => {
                    if first_divergence.is_none()
                        && first_error.is_none()
                        && let Some(timeout) = overall_timeout
                    {
                        let elapsed = run_started_at.elapsed();
                        if elapsed >= timeout {
                            cancel.store(true, Ordering::SeqCst);
                            first_error = Some(format!(
                                "streaming overall timeout after {:.3}s (limit {:.3}s)",
                                elapsed.as_secs_f64(),
                                timeout.as_secs_f64()
                            ));
                            let _ = persist_runner_stream_progress(
                                &run_dir,
                                &stream_progress.artifact(&hart_layouts),
                            );
                        }
                    }
                    if first_divergence.is_none()
                        && first_error.is_none()
                        && let Some((impl_ref, gap, limit)) =
                            expired_streaming_gap_with_pending_queues(
                                &states,
                                &last_event_at,
                                event_gap_timeout,
                                &worker_receivers,
                            )
                    {
                        cancel.store(true, Ordering::SeqCst);
                        stream_progress.record_provider_gap_stall(
                            impl_ref.clone(),
                            format!(
                                "streaming event gap timeout after {:.3}s (limit {:.3}s)",
                                gap.as_secs_f64(),
                                limit.as_secs_f64()
                            ),
                        );
                        // Persist the provider-level stall observation before
                        // waiting for workers to acknowledge cancellation. A
                        // provider that is silent may not emit another event
                        // from which the final report could be reconstructed.
                        let _ = persist_runner_stream_progress(
                            &run_dir,
                            &stream_progress.artifact(&hart_layouts),
                        );
                        if first_error.is_none() {
                            first_error = Some(format!(
                                "{impl_ref}: streaming event gap timeout after {:.3}s (limit {:.3}s)",
                                gap.as_secs_f64(),
                                limit.as_secs_f64()
                            ));
                        }
                    }
                    continue;
                }
            },
            false => match next_round_robin_worker_message(
                &mut worker_receivers,
                &mut wake_rx,
                &mut round_robin_cursor,
            )
            .await
            {
                Some(message) => message,
                None => break,
            },
        };

        stream_progress.record(&message, run_started_at.elapsed());
        match &message {
            WorkerMessage::Event { impl_ref, .. } => {
                refresh_stream_event_timestamp(&mut last_event_at, impl_ref);
            }
            WorkerMessage::Finished { impl_ref, .. } => {
                if let Some(state) = states.get_mut(impl_ref) {
                    state.finished = true;
                }
            }
        }
        // Check every provider's own event gap after each received message,
        // not only when the whole receiver goes quiet. Otherwise a busy
        // provider could mask another provider's stalled stream indefinitely.
        if first_divergence.is_none()
            && first_error.is_none()
            && let Some((impl_ref, gap, limit)) =
                expired_streaming_gap_with_pending_queues(
                    &states,
                    &last_event_at,
                    event_gap_timeout,
                    &worker_receivers,
                )
        {
            cancel.store(true, Ordering::SeqCst);
            stream_progress.record_provider_gap_stall(
                impl_ref.clone(),
                format!(
                    "streaming event gap timeout after {:.3}s (limit {:.3}s)",
                    gap.as_secs_f64(),
                    limit.as_secs_f64()
                ),
            );
            let _ = persist_runner_stream_progress(
                &run_dir,
                &stream_progress.artifact(&hart_layouts),
            );
            first_error = Some(format!(
                "{impl_ref}: streaming event gap timeout after {:.3}s (limit {:.3}s)",
                gap.as_secs_f64(),
                limit.as_secs_f64()
            ));
        }

        if first_divergence.is_none()
            && first_error.is_none()
            && let Some(timeout) = overall_timeout
        {
            let elapsed = run_started_at.elapsed();
            if elapsed >= timeout {
                cancel.store(true, Ordering::SeqCst);
                first_error = Some(format!(
                    "streaming overall timeout after {:.3}s (limit {:.3}s)",
                    elapsed.as_secs_f64(),
                    timeout.as_secs_f64()
                ));
                let _ = persist_runner_stream_progress(
                    &run_dir,
                    &stream_progress.artifact(&hart_layouts),
                );
                continue;
            }
        }

        match message {
            WorkerMessage::Event { impl_ref, event } => {
                // Once the first reportable frontier is locked, queued rows
                // are no longer part of this comparison.  Continue receiving
                // only so blocked providers can observe the bounded-channel
                // cancellation path and publish their terminal message; do
                // not append a post-frontier flood to the states.
                if first_divergence.is_some() {
                    continue;
                }
                let layout = hart_layouts
                    .get(&impl_ref)
                    .expect("hart_layouts was populated for every impl");
                let validated = {
                    let state = states
                        .get(&impl_ref)
                        .expect("state was initialized for every impl");
                    validate_streaming_instruction_event(&event, layout, state)
                };
                let validated = match validated {
                    Ok(validated) => validated,
                    Err(message) => {
                        cancel.store(true, Ordering::SeqCst);
                        if first_error.is_none() {
                            first_error = Some(format!("{impl_ref}: {message}"));
                        }
                        continue;
                    }
                };
                let state = states
                    .get_mut(&impl_ref)
                    .expect("state was initialized for every impl");
                update_non_traceable_progress(state, &event, streaming_exit_spin_threshold());
                if let InstructionEvent::Instruction { instruction, .. } = &event
                    && instruction.timing.token.is_some()
                {
                    state.dynamic_identity_seen = true;
                }
                state.provider_completed_event_seen |=
                    matches!(&event, InstructionEvent::Completed { .. });
                let keep_going = state.collector.push(event);
                if let Some(validated) = validated {
                    let _ = update_progress_for_instruction(
                        state,
                        validated.hart_id,
                        validated.local_index,
                        layout,
                        seal_lookahead,
                    );
                    rewind_compare_after_late_update(&mut next_compare_by_hart, validated);
                    state.context_dirty = true;
                }
                if let Some(error) = state.collector.error.as_ref() {
                    cancel.store(true, Ordering::SeqCst);
                    if first_error.is_none() {
                        first_error = Some(format!("{impl_ref}: {error}"));
                    }
                    continue;
                }
                if !keep_going {
                    state.finished = true;
                }
                if first_error.is_none()
                    && first_divergence.is_none()
                    && pending_evidence.is_none()
                    && early_compare_enabled
                    && let Some(diverged_at) = with_partial_trace!(advance_streaming_compare(
                        compare_testcase,
                        impl_order,
                        cases_arc.as_ref(),
                        &mut states,
                        &mut next_compare_by_hart,
                        &compare_hart_instruction_counts,
                        &init_hart_instruction_counts,
                        stop_mode,
                    ))
                {
                    if candidate_needs_relocated_address_evidence(&impl_order, &states, diverged_at)
                    {
                        pending_evidence = Some(diverged_at);
                    } else {
                        cache_current_comparison_environments(&mut states, impl_order);
                        first_divergence = Some(diverged_at);
                        cancel.store(true, Ordering::SeqCst);
                    }
                }
                if first_error.is_none()
                    && first_divergence.is_none()
                    && pending_evidence.is_none()
                    && !traceable_execution_complete
                    && let Some(completion) = trace_completion_status(
                        &states,
                        impl_order,
                        &compare_hart_instruction_counts,
                        &init_hart_instruction_counts,
                        require_provider_terminal,
                    )
                {
                    let wait_for_perf = v2_instruction_timing_observed(&states, impl_order);
                    // Keep the worker alive through its terminal `Completed`
                    // event.  CX Trace V2 ROI metrics are derived from the
                    // begin/end marker rows, which deliberately are not
                    // caller-traceable instructions.  Cancelling as soon as
                    // the payload rows arrived raced the provider's final
                    // snapshot: especially for two-hart runs, instruction
                    // rows filled the event queue before `Completed`, leaving
                    // an otherwise successful report with empty ROI fields.
                    // A non-traceable exit spin is the one intentional early
                    // completion fallback: that execution cannot reach a
                    // provider terminal event, so preserve its bounded-stop
                    // behavior.
                    record_trace_completion(
                        completion,
                        wait_for_perf,
                        require_provider_terminal,
                        &mut traceable_execution_complete,
                        &mut allow_missing_after_traceable_completion,
                        &mut wait_for_perf_after_traceable_completion,
                        &cancel,
                    );
                }
            }
            WorkerMessage::Finished {
                impl_ref,
                elapsed,
                result,
            } => {
                finished_count += 1;
                let state = states
                    .get_mut(&impl_ref)
                    .expect("state was initialized for every impl");
                state.finished = true;
                state.elapsed = Some(elapsed);
                let layout = hart_layouts
                    .get(&impl_ref)
                    .expect("hart_layouts was populated for every impl");
                let flushed_indices = flush_finished_impl_progress(state, layout);
                if !flushed_indices.is_empty() {
                    state.context_dirty = true;
                }
                if let Err(err) = result
                    && first_divergence.is_none()
                    && first_error.is_none()
                    && (!traceable_execution_complete
                        || wait_for_perf_after_traceable_completion
                        || require_provider_terminal)
                    && !allow_missing_after_traceable_completion
                {
                    cancel.store(true, Ordering::SeqCst);
                    first_error = Some(format!("{impl_ref}: {err}"));
                }
                if first_error.is_none()
                    && first_divergence.is_none()
                    && pending_evidence.is_none()
                    && early_compare_enabled
                    && let Some(diverged_at) = with_partial_trace!(advance_streaming_compare(
                        compare_testcase,
                        impl_order,
                        cases_arc.as_ref(),
                        &mut states,
                        &mut next_compare_by_hart,
                        &compare_hart_instruction_counts,
                        &init_hart_instruction_counts,
                        stop_mode,
                    ))
                {
                    if candidate_needs_relocated_address_evidence(&impl_order, &states, diverged_at)
                    {
                        pending_evidence = Some(diverged_at);
                    } else {
                        cache_current_comparison_environments(&mut states, impl_order);
                        first_divergence = Some(diverged_at);
                        cancel.store(true, Ordering::SeqCst);
                    }
                }
                if first_error.is_none()
                    && first_divergence.is_none()
                    && pending_evidence.is_none()
                    && !traceable_execution_complete
                    && let Some(completion) = trace_completion_status(
                        &states,
                        impl_order,
                        &compare_hart_instruction_counts,
                        &init_hart_instruction_counts,
                        require_provider_terminal,
                    )
                {
                    let wait_for_perf = v2_instruction_timing_observed(&states, impl_order);
                    record_trace_completion(
                        completion,
                        wait_for_perf,
                        require_provider_terminal,
                        &mut traceable_execution_complete,
                        &mut allow_missing_after_traceable_completion,
                        &mut wait_for_perf_after_traceable_completion,
                        &cancel,
                    );
                }
            }
        }
    }

    for handle in handles {
        if let Err(err) = handle.await
            && first_error.is_none()
        {
            first_error = Some(format!("streaming worker task failed: {err}"));
        }
    }

    with_partial_trace!(persist_runner_stream_progress(
        &run_dir,
        &stream_progress.artifact(&hart_layouts),
    ));

    if require_provider_terminal && first_error.is_none() {
        let missing_terminal_providers = impl_order
            .iter()
            .filter(|impl_ref| {
                !states
                    .get(*impl_ref)
                    .is_some_and(|state| state.provider_completed_event_seen)
            })
            .cloned()
            .collect::<Vec<_>>();
        if !missing_terminal_providers.is_empty() {
            fail_with_partial_trace!(DiffAnalysisError::ComparisonEvidence {
                details: format!(
                    "strict fragment output comparison requires terminal Completed events from every provider; missing from {:?}",
                    missing_terminal_providers
                ),
            });
        }
    }

    // Strict streaming bypasses the manager's buffered finalizer. Apply the
    // same dynamic-row identity gate here after every provider has completed.
    // In particular, untimed legacy rows at a repeated PC must remain visible
    // as ambiguous rows rather than having been merged into one apparent
    // instruction with a partial write set.
    if require_provider_terminal && first_error.is_none() {
        for impl_ref in impl_order {
            let case = cases_arc
                .get(impl_ref)
                .expect("cases was populated for every impl");
            let state = states
                .get(impl_ref)
                .expect("state was initialized for every impl");
            let output = ExecutionOutput {
                per_hart: state.collector.per_hart.clone(),
                core_id: impl_ref.clone(),
                isa_base: case.testcase.config.isa_base,
                perf: state.collector.perf.clone().unwrap_or_default(),
            };
            if let Err(error) = validate_dynamic_execution_identity(&output) {
                fail_with_partial_trace!(DiffAnalysisError::Execution(Box::new(error)));
            }
        }
    }

    // Resolve a pending relocated-address candidate after all providers have
    // emitted their terminal rows, so normalization can compare the complete
    // architectural address result.
    if first_error.is_none()
        && first_divergence.is_none()
        && let Some(candidate) = pending_evidence.take()
    {
        with_partial_trace!(refresh_ready_contexts(
            &cases_arc,
            &mut states,
            impl_order,
        ));
        let candidate_diverges = with_partial_trace!(contexts_match_completed_stop_condition_at(
            compare_testcase,
            impl_order,
            &states,
            candidate.hart_id,
            candidate.local_index,
            stop_mode,
        ));
        if candidate_diverges {
            cache_current_comparison_environments(&mut states, impl_order);
            first_divergence = Some(candidate);
        } else {
            // The candidate normalized to equal outputs. Continue from the
            // next static row against the now-complete provider views.
            if let Some(next_local_index) = next_compare_by_hart.get_mut(&candidate.hart_id) {
                *next_local_index = next_local_index.saturating_add(1);
            }
            if let Some(diverged_at) = with_partial_trace!(advance_streaming_compare(
                compare_testcase,
                impl_order,
                &cases_arc,
                &mut states,
                &mut next_compare_by_hart,
                &compare_hart_instruction_counts,
                &init_hart_instruction_counts,
                stop_mode,
            )) {
                cache_current_comparison_environments(&mut states, impl_order);
                first_divergence = Some(diverged_at);
            }
        }
    } else if pending_evidence.is_some() && first_divergence.is_none() {
        // A worker error prevents completion of the address normalization.
        // Retain the pending frontier; the provider execution error is
        // returned below and remains the primary failure.
        cache_current_comparison_environments(&mut states, impl_order);
        first_divergence = pending_evidence.take();
    }

    if let Some(error) = first_error {
        // A provider error or runner watchdog used to discard every row that
        // had already reached the bounded event collectors.  Persist that
        // exact prefix before returning the error so pass-level failure
        // artifacts can bind it to the testcase and mark it partial.  This is
        // intentionally a separate filename from the provider's successful
        // execution_output.json contract.
        fail_with_partial_trace!(DiffAnalysisError::Execution(Box::new(
            std::io::Error::other(error),
        )));
    }

    let allow_missing_final_trace_rows = if let Some(diverged_at) = first_divergence {
        let keep_by_hart = compared_prefix_keep_limits(&next_compare_by_hart, diverged_at);

        // The comparison environment was cached when this divergence was
        // locked, before queued post-frontier events could be considered.
        // The final output is intentionally trimmed at the first divergence,
        // but its memory-region metadata must remain the same metadata that
        // was used to validate the compared prefix.  Otherwise a successful
        // LR/SC write can be discarded as an unknown address when the target
        // `lla` rows fall beyond a per-hart keep limit.
        for impl_ref in impl_order {
            let state = states
                .get_mut(impl_ref)
                .expect("state was initialized for every impl");
            trim_stream_state_after_divergence(state, &keep_by_hart);
        }
        true
    } else {
        allow_missing_after_traceable_completion
    };

    for impl_ref in impl_order {
        let state = states
            .get_mut(impl_ref)
            .expect("state was initialized for every impl");
        let case = cases_arc
            .get(impl_ref)
            .expect("cases was populated for every impl");
        let pre_trim_environment = state.pre_trim_comparison_environment.clone();
        with_partial_trace!(refresh_context_with_environment(
            &case.testcase,
            impl_ref,
            &case.per_hart_typed,
            state,
            allow_missing_final_trace_rows,
            pre_trim_environment.as_ref(),
        ));
    }

    let mut timings = HashMap::new();
    for impl_ref in impl_order {
        let elapsed = states
            .get(impl_ref)
            .and_then(|state| state.elapsed)
            .unwrap_or_default();
        timings.insert(impl_ref.clone(), elapsed);
    }
    let mut outputs = HashMap::new();
    let mut raw_outputs = HashMap::new();
    for impl_ref in impl_order {
        let state = states
            .get(impl_ref)
            .expect("state was initialized for every impl");
        let raw_output = with_partial_trace!(state.raw_output.clone().ok_or_else(|| {
            DiffAnalysisError::MissingInstructions {
                core_id: impl_ref.clone(),
            }
        }));
        let context = with_partial_trace!(state.context.clone().ok_or_else(|| {
            DiffAnalysisError::MissingInstructions {
                core_id: impl_ref.clone(),
            }
        }));
        raw_outputs.insert(impl_ref.clone(), raw_output);
        outputs.insert(impl_ref.clone(), context);
    }
    Ok(StreamingDiffExecutionResult {
        outputs,
        raw_outputs,
        first_divergence,
        timings,
        physical_manifests: preflight_physical_manifests,
    })
}

fn persist_partial_streaming_outputs(
    run_dir: &Path,
    impl_order: &[String],
    cases: &HashMap<String, StreamingExecutionCase>,
    states: &HashMap<String, ImplStreamState>,
    failure_reason: &str,
) -> Result<(), DiffAnalysisError> {
    #[derive(Serialize)]
    struct PartialTraceStatus<'a> {
        schema_version: u32,
        report_type: &'static str,
        trace_status: &'static str,
        source: &'static str,
        failure_reason: &'a str,
    }

    for impl_ref in impl_order {
        let Some(case) = cases.get(impl_ref) else {
            continue;
        };
        let Some(state) = states.get(impl_ref) else {
            continue;
        };

        let mut per_hart = state.collector.per_hart.clone();
        let mut perf = state.collector.perf.clone().unwrap_or_default();
        for (hart_id, _) in &case.per_hart_typed {
            per_hart
                .entry(*hart_id)
                .or_insert_with(|| HartExecutionOutput::empty(*hart_id));
            perf.per_hart.entry(*hart_id).or_default();
        }
        let output = ExecutionOutput {
            per_hart,
            core_id: impl_ref.clone(),
            isa_base: case.testcase.config.isa_base,
            perf,
        };

        let provider_dir = run_dir.join(impl_ref);
        std::fs::create_dir_all(&provider_dir)?;
        riscv_fuzz_toolchain::write_raw_execution_output_json(
            &output,
            provider_dir.join("streaming_partial_execution_output.json"),
        )
        .map_err(|error| DiffAnalysisError::Report(Box::new(error)))?;
        let status = PartialTraceStatus {
            schema_version: 1,
            report_type: "partial_streaming_trace_status",
            trace_status: "partial_prefix_after_streaming_error",
            source: "runner StreamingCollector rows accepted before cancellation or provider failure",
            failure_reason,
        };
        std::fs::write(
            provider_dir.join("streaming_partial_trace_status.json"),
            serde_json::to_vec_pretty(&status)?,
        )?;
    }
    Ok(())
}

fn persist_runner_stream_progress(
    run_dir: &Path,
    artifact: &RunnerStreamProgressArtifact,
) -> Result<(), DiffAnalysisError> {
    let path = run_dir.join("runner_stream_progress.json");
    let encoded = serde_json::to_vec_pretty(artifact)?;
    std::fs::write(path, encoded)?;
    Ok(())
}

const MULTIHART_STREAMING_TIMEOUT_FLOOR_SECS: u64 = 600;
const MIN_MULTIHART_STREAMING_TIMEOUT_MULTIPLIER: u64 = 4;
/// Short watchdog for a DUT that stops emitting streaming events.
const DEFAULT_DUT_STALL_TIMEOUT_SECS: u64 = 600;
/// Long wall-clock backstop for one healthy but slow DUT execution.
const DEFAULT_STREAMING_OVERALL_TIMEOUT_SECS: u64 = 86_400;
/// Maximum number of worker messages buffered ahead of the comparator.
///
/// This is deliberately small enough that a provider cannot flood an entire
/// testcase before the first sparse-ready frontier is inspected.  Full/probe
/// mode still receives every event; the bound only applies backpressure.
const DEFAULT_STREAMING_EVENT_QUEUE_CAPACITY: usize = 64;

fn streaming_event_queue_capacity() -> usize {
    env::var("RISCV_FUZZ_STREAM_EVENT_QUEUE_CAPACITY")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|capacity| *capacity > 0)
        .unwrap_or(DEFAULT_STREAMING_EVENT_QUEUE_CAPACITY)
}

fn multihart_streaming_timeout(base: Duration, testcase: &GeneratedTestCase) -> Duration {
    let multiplier = u64::from(testcase.config.hart_count())
        .saturating_mul(2)
        .max(MIN_MULTIHART_STREAMING_TIMEOUT_MULTIPLIER);
    Duration::from_secs(
        base.as_secs()
            .saturating_mul(multiplier)
            .max(MULTIHART_STREAMING_TIMEOUT_FLOOR_SECS),
    )
}

fn env_timeout_secs(var: &str) -> Option<u64> {
    env::var(var)
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|secs| *secs > 0)
}

fn execution_timeout_from_env() -> Option<Duration> {
    env_timeout_secs("RISCV_FUZZ_EXEC_TIMEOUT_SECS").map(Duration::from_secs)
}

fn streaming_event_gap_timeout_for(testcase: &GeneratedTestCase) -> Option<Duration> {
    if let Some(explicit) = env_timeout_secs("RISCV_FUZZ_STREAM_EVENT_TIMEOUT_SECS") {
        return Some(Duration::from_secs(explicit));
    }

    // Preserve the legacy execution-timeout override when callers provide it,
    // but never let a missing configuration disable the DUT-stall watchdog.
    let Some(base) = execution_timeout_from_env() else {
        return Some(Duration::from_secs(DEFAULT_DUT_STALL_TIMEOUT_SECS));
    };
    if !testcase.config.is_multihart() {
        return Some(base);
    }

    Some(multihart_streaming_timeout(base, testcase))
}

fn streaming_overall_timeout_for(testcase: &GeneratedTestCase) -> Option<Duration> {
    if let Some(explicit) = env_timeout_secs("RISCV_FUZZ_STREAM_OVERALL_TIMEOUT_SECS") {
        return Some(Duration::from_secs(explicit));
    }

    // A configured legacy execution timeout remains a compatibility fallback.
    // Normal CLI commands install the explicit long overall timeout, separating
    // a healthy slow pass from the short no-event watchdog above.
    let Some(base) = execution_timeout_from_env() else {
        return Some(Duration::from_secs(DEFAULT_STREAMING_OVERALL_TIMEOUT_SECS));
    };
    if !testcase.config.is_multihart() {
        return Some(base);
    }

    Some(multihart_streaming_timeout(base, testcase))
}

fn alignment_mode_for(testcase: &GeneratedTestCase) -> Result<AlignmentMode, DiffAnalysisError> {
    let allow_unaligned = testcase.config.unaligned_access_required.unwrap_or(false);
    Ok(if allow_unaligned {
        AlignmentMode::AllowUnaligned
    } else {
        AlignmentMode::RequireAligned
    })
}

fn expired_streaming_gap(
    states: &HashMap<String, ImplStreamState>,
    last_event_at: &HashMap<String, Instant>,
    timeout: Option<Duration>,
) -> Option<(String, Duration, Duration)> {
    let timeout = timeout?;
    let now = Instant::now();
    states.iter().find_map(|(impl_ref, state)| {
        if state.finished {
            return None;
        }
        let last_event = last_event_at.get(impl_ref)?;
        let gap = now.saturating_duration_since(*last_event);
        (gap >= timeout).then(|| (impl_ref.clone(), gap, timeout))
    })
}

fn expired_streaming_gap_with_pending_queues(
    states: &HashMap<String, ImplStreamState>,
    last_event_at: &HashMap<String, Instant>,
    timeout: Option<Duration>,
    receivers: &[WorkerStreamReceiver],
) -> Option<(String, Duration, Duration)> {
    let timeout = timeout?;
    let now = Instant::now();
    states.iter().find_map(|(impl_ref, state)| {
        if state.finished
            || receivers
                .iter()
                .find(|receiver| receiver.impl_ref.as_str() == impl_ref.as_str())
                .is_some_and(|receiver| !receiver.rx.is_empty())
        {
            return None;
        }
        let last_event = last_event_at.get(impl_ref)?;
        let gap = now.saturating_duration_since(*last_event);
        (gap >= timeout).then(|| (impl_ref.clone(), gap, timeout))
    })
}

fn refresh_stream_event_timestamp(last_event_at: &mut HashMap<String, Instant>, impl_ref: &str) {
    last_event_at.insert(impl_ref.to_string(), Instant::now());
}

fn sequence_traceable_len(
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

fn hart_index_layout(per_hart_typed: &TypedSequencesPerHart) -> HartIndexLayout {
    let mut hart_instruction_counts = BTreeMap::new();
    let mut hart_instruction_signatures = BTreeMap::new();
    for (hart_id, seqs) in per_hart_typed {
        let signatures = seqs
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
            .map(typed_instruction_signature)
            .collect::<Vec<_>>();
        let count = signatures.len();
        hart_instruction_counts.insert(*hart_id, count);
        hart_instruction_signatures.insert(*hart_id, signatures);
    }
    HartIndexLayout {
        hart_instruction_counts,
        hart_instruction_signatures,
    }
}

fn static_phase_indices_for_hart_local(
    testcase: &GeneratedTestCase,
    phase: HartPhase,
    target_hart_id: u32,
    target_local_index: usize,
) -> Option<(usize, usize)> {
    let mut phase_index = 0usize;
    let mut hart_base_index = 0usize;

    for hart in &testcase.harts {
        let init_len = hart.init.iter().map(sequence_traceable_len).sum::<usize>();
        let test_len = hart.test.iter().map(sequence_traceable_len).sum::<usize>();
        let (local_base, phase_len) = match phase {
            HartPhase::Init => (0, init_len),
            HartPhase::Test => (init_len, test_len),
        };

        if hart.hart_id == target_hart_id {
            let relative_index = target_local_index.checked_sub(local_base)?;
            if relative_index >= phase_len {
                return None;
            }
            return Some((
                phase_index + relative_index,
                hart_base_index + target_local_index,
            ));
        }

        phase_index += phase_len;
        hart_base_index += init_len + test_len;
    }

    None
}

/// Return the only per-hart static layout for which stop-first streaming
/// comparison is sound.
///
/// Streaming rows carry a [`TraceInstId`] whose local index identifies a
/// static source instruction within one hart.  It does not identify a global
/// dynamic retirement order.  Consequently, a layout mismatch cannot be
/// repaired by scanning all rows and selecting whichever row happens to sort
/// first: that would turn an unaligned comparison into a fabricated frontier.
/// Ordinary diff execution must fail closed in that situation.  Full-stream
/// probe execution deliberately does not call this helper because it is meant
/// to retain the complete trace for localization.
fn comparable_hart_instruction_counts(
    impl_order: &[String],
    hart_layouts: &HashMap<String, HartIndexLayout>,
    canonical_layout: Option<&HartIndexLayout>,
) -> Result<BTreeMap<u32, usize>, DiffAnalysisError> {
    let Some(reference_impl) = impl_order.first() else {
        return Ok(BTreeMap::new());
    };
    let reference =
        hart_layouts
            .get(reference_impl)
            .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                core_id: reference_impl.clone(),
            })?;

    let mut mismatches = Vec::new();
    for impl_ref in impl_order.iter().skip(1) {
        let Some(layout) = hart_layouts.get(impl_ref) else {
            return Err(DiffAnalysisError::MissingInstructions {
                core_id: impl_ref.clone(),
            });
        };
        if layout != reference {
            mismatches.push(format!(
                "{impl_ref}: {}",
                first_hart_layout_mismatch(reference, layout)
            ));
        }
    }
    if let Some(canonical_layout) = canonical_layout
        && canonical_layout != reference
    {
        mismatches.push(format!(
            "canonical: {}",
            first_hart_layout_mismatch(reference, canonical_layout)
        ));
    }

    if !mismatches.is_empty() {
        return Err(DiffAnalysisError::TestInstructionCountMismatch {
            details: format!(
                "NoComparableFrontier: stop-first streaming comparison requires identical per-hart static TraceInstId layouts; reference {reference_impl}={:?}; mismatches: {}",
                reference.hart_instruction_counts,
                mismatches.join(", ")
            ),
        });
    }

    Ok(reference.hart_instruction_counts.clone())
}

fn first_hart_layout_mismatch(reference: &HartIndexLayout, candidate: &HartIndexLayout) -> String {
    let hart_ids = reference
        .hart_instruction_counts
        .keys()
        .chain(candidate.hart_instruction_counts.keys())
        .copied()
        .collect::<BTreeSet<_>>();

    for hart_id in hart_ids {
        let reference_count = reference
            .hart_instruction_counts
            .get(&hart_id)
            .copied()
            .unwrap_or(0);
        let candidate_count = candidate
            .hart_instruction_counts
            .get(&hart_id)
            .copied()
            .unwrap_or(0);
        if reference_count != candidate_count {
            return format!("hart {hart_id} count {candidate_count} != {reference_count}");
        }

        let reference_signatures = reference
            .hart_instruction_signatures
            .get(&hart_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let candidate_signatures = candidate
            .hart_instruction_signatures
            .get(&hart_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if reference_signatures != candidate_signatures {
            let mismatch = reference_signatures
                .iter()
                .zip(candidate_signatures)
                .position(|(left, right)| left != right)
                .unwrap_or(reference_signatures.len().min(candidate_signatures.len()));
            return format!(
                "hart {hart_id} generated input at local {mismatch} differs: reference {:?}, candidate {:?}",
                reference_signatures.get(mismatch),
                candidate_signatures.get(mismatch)
            );
        }
    }

    format!(
        "hart instruction counts {:?} != {:?}",
        candidate.hart_instruction_counts, reference.hart_instruction_counts
    )
}

fn hart_init_instruction_counts(testcase: &GeneratedTestCase) -> BTreeMap<u32, usize> {
    testcase
        .harts
        .iter()
        .map(|hart| {
            (
                hart.hart_id,
                hart.init.iter().map(sequence_traceable_len).sum::<usize>(),
            )
        })
        .collect()
}

fn streaming_logical_completion_lookahead() -> usize {
    env::var("RISCV_FUZZ_STREAM_TRACE_LOOKAHEAD")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(2)
}

fn streaming_exit_spin_threshold() -> usize {
    env::var("RISCV_FUZZ_STREAM_EXIT_SPIN_THRESHOLD")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|count| *count > 0)
        .unwrap_or(128)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ValidatedStreamInstruction {
    hart_id: u32,
    local_index: usize,
}

fn validate_streaming_instruction_event(
    event: &InstructionEvent,
    hart_layout: &HartIndexLayout,
    _state: &ImplStreamState,
) -> Result<Option<ValidatedStreamInstruction>, String> {
    let InstructionEvent::Instruction {
        hart_id,
        instruction,
    } = event
    else {
        return Ok(None);
    };
    let Some(trace_inst_id) = instruction.trace_inst_id else {
        return Ok(None);
    };
    if trace_inst_id.hart_id != *hart_id {
        return Err(format!(
            "streaming row at pc 0x{:x} for hart {} points at hart {}",
            instruction.pc, hart_id, trace_inst_id.hart_id
        ));
    }
    let Some(instruction_count) = hart_layout.hart_instruction_counts.get(hart_id).copied() else {
        return Err(format!(
            "streaming row at pc 0x{:x} references missing hart {}",
            instruction.pc, hart_id
        ));
    };
    if trace_inst_id.local_index >= instruction_count {
        return Err(format!(
            "streaming row at pc 0x{:x} for hart {} points at missing trace instruction {} (available={})",
            instruction.pc, hart_id, trace_inst_id.local_index, instruction_count
        ));
    }
    // Keep only the hart and trace-index checks needed to align observations.
    // The provider's reported opcode is output evidence and must not be
    // rejected against the local instruction model before CPU comparison.
    Ok(Some(ValidatedStreamInstruction {
        hart_id: *hart_id,
        local_index: trace_inst_id.local_index,
    }))
}

fn update_progress_for_instruction(
    state: &mut ImplStreamState,
    hart_id: u32,
    local_index: usize,
    hart_layout: &HartIndexLayout,
    lookahead: usize,
) -> Vec<usize> {
    let progress = state.progress_by_hart.entry(hart_id).or_default();
    progress.last_observed_local_index = Some(
        progress
            .last_observed_local_index
            .map_or(local_index, |last| last.max(local_index)),
    );
    progress.seen_trace_local_indices.insert(local_index);
    seal_progress_indices(progress, hart_id, hart_layout, lookahead, false)
}

fn flush_finished_impl_progress(
    state: &mut ImplStreamState,
    hart_layout: &HartIndexLayout,
) -> Vec<usize> {
    let mut flushed = Vec::new();
    for hart_id in hart_layout
        .hart_instruction_counts
        .keys()
        .copied()
        .collect::<Vec<_>>()
    {
        let Some(progress) = state.progress_by_hart.get_mut(&hart_id) else {
            continue;
        };
        flushed.extend(seal_progress_indices(
            progress,
            hart_id,
            hart_layout,
            0,
            true,
        ));
    }
    flushed
}

fn observed_contiguous_prefix_len(progress: &HartStreamingProgress) -> usize {
    let mut contiguous_seen = 0usize;
    while progress.seen_trace_local_indices.contains(&contiguous_seen) {
        contiguous_seen += 1;
    }
    contiguous_seen
}

fn update_non_traceable_progress(
    state: &mut ImplStreamState,
    event: &InstructionEvent,
    spin_threshold: usize,
) {
    let InstructionEvent::Instruction {
        hart_id,
        instruction,
    } = event
    else {
        return;
    };
    let progress = state.progress_by_hart.entry(*hart_id).or_default();
    if progress.last_non_traceable_pc == Some(instruction.pc) {
        progress.repeated_non_traceable_pc_count =
            progress.repeated_non_traceable_pc_count.saturating_add(1);
    } else {
        progress.last_non_traceable_pc = Some(instruction.pc);
        progress.repeated_non_traceable_pc_count = 1;
    }
    if progress.repeated_non_traceable_pc_count >= spin_threshold {
        progress.non_traceable_spin_detected = true;
    }
}

#[derive(Clone, Copy)]
struct TraceCompletionStatus {
    allow_missing_trace_rows: bool,
}

fn record_trace_completion(
    completion: TraceCompletionStatus,
    wait_for_perf: bool,
    require_provider_terminal: bool,
    traceable_execution_complete: &mut bool,
    allow_missing_after_traceable_completion: &mut bool,
    wait_for_perf_after_traceable_completion: &mut bool,
    cancel: &AtomicBool,
) {
    *traceable_execution_complete = true;
    *allow_missing_after_traceable_completion =
        completion.allow_missing_trace_rows && !require_provider_terminal;
    *wait_for_perf_after_traceable_completion =
        wait_for_perf && !*allow_missing_after_traceable_completion;
    if !require_provider_terminal && (completion.allow_missing_trace_rows || !wait_for_perf) {
        cancel.store(true, Ordering::SeqCst);
    }
}

fn v2_instruction_timing_observed(
    states: &HashMap<String, ImplStreamState>,
    impl_order: &[String],
) -> bool {
    impl_order.iter().any(|impl_ref| {
        states.get(impl_ref).is_some_and(|state| {
            state.collector.per_hart.values().any(|hart| {
                hart.instructions
                    .iter()
                    .any(|instruction| instruction.timing.is_v2())
            })
        })
    })
}

fn trace_completion_status(
    states: &HashMap<String, ImplStreamState>,
    impl_order: &[String],
    compare_hart_instruction_counts: &BTreeMap<u32, usize>,
    init_hart_instruction_counts: &BTreeMap<u32, usize>,
    require_provider_terminal: bool,
) -> Option<TraceCompletionStatus> {
    let mut allow_missing_trace_rows = false;
    for impl_ref in impl_order {
        let Some(state) = states.get(impl_ref) else {
            return None;
        };
        if require_provider_terminal && !state.provider_completed_event_seen {
            return None;
        }
        for (&hart_id, &instruction_count) in compare_hart_instruction_counts {
            let progress = state.progress_by_hart.get(&hart_id)?;
            let observed_prefix = observed_contiguous_prefix_len(progress);
            // TraceInstId is a static source identity.  A taken branch may
            // legitimately omit an interior source row, so a contiguous
            // prefix is not a completion proof once the provider has emitted
            // its terminal event and flushed the sparse frontier.  Only use
            // the sparse-ready bound in that terminal state; while the worker
            // is live, retain the contiguous check so a high row cannot make
            // us cancel before a lower row is either observed or ruled out by
            // the normal frontier comparison.
            let sparse_frontier_complete =
                state.finished && progress.sealed_local_prefix_len >= instruction_count;
            if observed_prefix >= instruction_count || sparse_frontier_complete {
                continue;
            }
            let init_count = init_hart_instruction_counts
                .get(&hart_id)
                .copied()
                .unwrap_or(0);
            if progress.non_traceable_spin_detected && observed_prefix >= init_count {
                allow_missing_trace_rows = true;
                continue;
            }
            return None;
        }
    }
    Some(TraceCompletionStatus {
        allow_missing_trace_rows,
    })
}

fn seal_progress_indices(
    progress: &mut HartStreamingProgress,
    hart_id: u32,
    hart_layout: &HartIndexLayout,
    lookahead: usize,
    flush_tail: bool,
) -> Vec<usize> {
    let Some(hart_instruction_count) = hart_layout.hart_instruction_counts.get(&hart_id).copied()
    else {
        return Vec::new();
    };
    // TraceInstId is a static source identity, not a dynamic retirement
    // counter.  While a provider is still running, an unobserved row below a
    // higher observed index may be a late out-of-order event rather than a
    // branch skip.  Sealing across that gap could let the comparator advance
    // past the real first divergence and then discard the late row after a
    // later divergence had already been reported.  Keep the live frontier
    // contiguous (with a small lookahead); only a terminal provider event is
    // strong enough to flush a sparse tail and classify the gap as skipped.
    let observed_end = progress
        .last_observed_local_index
        .map_or(0, |last| last.saturating_add(1));
    let target = if flush_tail {
        observed_end
    } else {
        observed_contiguous_prefix_len(progress).saturating_sub(lookahead)
    }
    .min(hart_instruction_count);
    let newly_sealed = (progress.sealed_local_prefix_len..target).collect::<Vec<_>>();
    progress.sealed_local_prefix_len = target;
    newly_sealed
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SparseFrontierRow {
    /// Every provider has emitted the static row and its lookahead has made
    /// the row stable enough to compare.
    ObservedByAll,
    /// A static row was emitted by only one provider. Compare the observed
    /// architectural effects against the missing side's empty row; this
    /// advances branch skips without hiding a real write/trap.
    ComparableWithMissingPeer,
    /// No provider has emitted the static row, but every provider has passed
    /// it in the sparse frontier.  This is the normal representation of a
    /// taken branch which skipped source rows 144/145 in one execution.
    SkippedByAll,
    /// At least one provider may still emit the row, or the row has not yet
    /// reached the configured lookahead in every provider.
    Pending,
}

/// Classify one static source row at the current streaming frontier.
///
/// `TraceInstId::local_index` is a static identity, not a dynamic retirement
/// counter.  Consequently, requiring `seen_trace_local_indices` to be a
/// contiguous set is incorrect: a conditional branch can legitimately omit
/// a block of static instructions.  At the same time, a row seen by only one
/// implementation is never silently discarded. Once every provider has
/// finished, compare a one-sided row against the missing side's empty
/// placeholder. A row is advanced without comparison only when every provider
/// skipped it.
fn sparse_frontier_row(
    states: &HashMap<String, ImplStreamState>,
    impl_order: &[String],
    hart_id: u32,
    local_index: usize,
) -> SparseFrontierRow {
    let mut seen_by_all = true;
    let mut seen_by_any = false;
    let mut ready_by_all = true;

    for impl_ref in impl_order {
        let Some(progress) = states
            .get(impl_ref)
            .and_then(|state| state.progress_by_hart.get(&hart_id))
        else {
            return SparseFrontierRow::Pending;
        };
        let seen = progress.seen_trace_local_indices.contains(&local_index);
        seen_by_all &= seen;
        seen_by_any |= seen;
        ready_by_all &= progress.sealed_local_prefix_len > local_index;
    }

    if !ready_by_all {
        return SparseFrontierRow::Pending;
    }
    if seen_by_all {
        SparseFrontierRow::ObservedByAll
    } else if !seen_by_any {
        SparseFrontierRow::SkippedByAll
    } else if impl_order
        .iter()
        .all(|impl_ref| states.get(impl_ref).is_some_and(|state| state.finished))
    {
        // A test-phase row emitted by only one provider may be a late row, a
        // control-flow divergence, or a genuinely skipped static instruction.
        // Do not manufacture an empty peer while either provider is still
        // running: doing so can advance past the first divergence and let all
        // later state-dependent writes contaminate the report. Once every
        // provider has finished, the canonical empty placeholder is safe for
        // the final coverage sweep; a real write/trap on the observed side is
        // still compared and reported at this earliest available location.
        SparseFrontierRow::ComparableWithMissingPeer
    } else {
        // A static row emitted by one provider but absent from another is not
        // a hole that may be skipped while execution is live. Wait for both
        // providers to finish instead of manufacturing a placeholder match or
        // allowing a late update to move the comparison frontier past it.
        SparseFrontierRow::Pending
    }
}

fn initialization_phase_fully_compared(
    next_compare_by_hart: &BTreeMap<u32, usize>,
    init_hart_instruction_counts: &BTreeMap<u32, usize>,
) -> bool {
    init_hart_instruction_counts
        .iter()
        .all(|(&hart_id, &init_count)| {
            next_compare_by_hart.get(&hart_id).copied().unwrap_or(0) >= init_count
        })
}

/// Select the next static comparison frontier in testcase order.
///
/// A streaming trace is published in dynamic hart order, but `TraceInstId`
/// identifies a static `(hart, local_index)` row.  Keeping one independent
/// cursor per hart therefore is not sufficient for a global first-divergence
/// contract: a fast high-numbered hart could otherwise be compared while a
/// lower-numbered hart still has an unobserved earlier static row.  The
/// frontier is consequently the smallest `phase_index` among all pending
/// rows, and callers must wait for that row before considering any later hart.
fn next_global_compare_frontier(
    compare_testcase: &GeneratedTestCase,
    next_compare_by_hart: &BTreeMap<u32, usize>,
    compare_hart_instruction_counts: &BTreeMap<u32, usize>,
    init_hart_instruction_counts: &BTreeMap<u32, usize>,
    init_phase_complete: bool,
) -> Result<Option<(u32, usize)>, DiffAnalysisError> {
    let phase = if init_phase_complete {
        HartPhase::Test
    } else {
        HartPhase::Init
    };
    let mut frontier: Option<(usize, usize, u32, usize)> = None;

    for (&hart_id, &instruction_count) in compare_hart_instruction_counts {
        let Some(&next_local_index) = next_compare_by_hart.get(&hart_id) else {
            continue;
        };
        let compare_limit = if init_phase_complete {
            instruction_count
        } else {
            init_hart_instruction_counts
                .get(&hart_id)
                .copied()
                .unwrap_or(0)
                .min(instruction_count)
        };
        if next_local_index >= compare_limit {
            continue;
        }

        let (phase_index, global_index) = static_phase_indices_for_hart_local(
            compare_testcase,
            phase,
            hart_id,
            next_local_index,
        )
        .ok_or_else(|| DiffAnalysisError::TestInstructionCountMismatch {
            details: format!(
                "missing static {phase:?} frontier location for hart {hart_id} local {next_local_index}"
            ),
        })?;
        let candidate = (phase_index, global_index, hart_id, next_local_index);
        if frontier.is_none_or(|current| candidate < current) {
            frontier = Some(candidate);
        }
    }

    Ok(frontier.map(|(_, _, hart_id, local_index)| (hart_id, local_index)))
}

/// How many freshly observed local instructions accumulate before the streaming
/// comparison rebuilds its execution context.
///
/// Each rebuild is O(cumulative collector rows) because it clones, normalizes and
/// validates the whole `ExecutionOutput` and re-derives the logical view.  A
/// provider that floods many events (cva6 emits ~32k CXTRACE v2 rows for a
/// couple of thousand traceable instructions) would otherwise force one full
/// rebuild per traceable event, turning streaming into O(N^2).  Batching the
/// rebuild amortizes it: only every `STREAMING_CONTEXT_REFRESH_BATCH` observed
/// rows triggers one, while every individual row is still compared exactly once
/// (the sweep is O(1) per row via the logical-view index).  The tail of a
/// partial batch is always flushed so completion and the final sweep still run.
const STREAMING_CONTEXT_REFRESH_BATCH: usize = 64;
const STREAMING_CONTEXT_REFRESH_BATCH_DYNAMIC: usize = 512;

fn streaming_context_refresh_batch(
    states: &HashMap<String, ImplStreamState>,
    impl_order: &[String],
) -> usize {
    if impl_order.iter().any(|impl_ref| {
        states
            .get(impl_ref)
            .is_some_and(|state| state.dynamic_identity_seen)
    }) {
        STREAMING_CONTEXT_REFRESH_BATCH_DYNAMIC
    } else {
        STREAMING_CONTEXT_REFRESH_BATCH
    }
}

fn advance_streaming_compare(
    compare_testcase: &GeneratedTestCase,
    impl_order: &[String],
    cases: &HashMap<String, StreamingExecutionCase>,
    states: &mut HashMap<String, ImplStreamState>,
    next_compare_by_hart: &mut BTreeMap<u32, usize>,
    compare_hart_instruction_counts: &BTreeMap<u32, usize>,
    init_hart_instruction_counts: &BTreeMap<u32, usize>,
    stop_mode: StreamingStopMode,
) -> Result<Option<StreamDivergencePoint>, DiffAnalysisError> {
    let init_phase_complete =
        initialization_phase_fully_compared(next_compare_by_hart, init_hart_instruction_counts);
    loop {
        let Some((hart_id, local_index)) = next_global_compare_frontier(
            compare_testcase,
            next_compare_by_hart,
            compare_hart_instruction_counts,
            init_hart_instruction_counts,
            init_phase_complete,
        )?
        else {
            break;
        };

        // A required loop instruction can trap before the lookahead reaches
        // its exit. Compare the already witnessed loop sites in order so that
        // a one-sided exception reaches the ordinary diff even if the faulty
        // hart remains spinning in that loop afterward.
        if let Some((start, end, _)) = fragment_loop_frontier(
            compare_testcase,
            init_hart_instruction_counts,
            hart_id,
            local_index,
        ) && fragment_loop_has_exception(states, impl_order, hart_id, start, end)
            && impl_order.iter().all(|impl_ref| {
                states.get(impl_ref).is_some_and(|state| {
                    state.finished
                        || state
                            .progress_by_hart
                            .get(&hart_id)
                            .is_some_and(|progress| {
                                progress.seen_trace_local_indices.contains(&local_index)
                            })
                })
            })
        {
            refresh_ready_contexts(cases, states, impl_order)?;
            if contexts_match_stop_condition_at(
                compare_testcase,
                impl_order,
                states,
                hart_id,
                local_index,
                stop_mode,
            )? {
                return Ok(Some(StreamDivergencePoint {
                    hart_id,
                    local_index,
                }));
            }
            if let Some(next_local_index) = next_compare_by_hart.get_mut(&hart_id) {
                *next_local_index += 1;
            }
            continue;
        }

        // Do not let a high-numbered hart leap over an earlier static row.  It
        // is valid for providers to publish harts in different dynamic orders,
        // but an unready lower frontier is not evidence that the later row is
        // the first global divergence.  A row absent from every provider may
        // be a branch-skipped static instruction; advance over that hole only
        // after every provider's sparse lookahead has passed it.
        match sparse_frontier_row(states, impl_order, hart_id, local_index) {
            SparseFrontierRow::Pending => break,
            SparseFrontierRow::SkippedByAll => {
                if let Some(next_local_index) = next_compare_by_hart.get_mut(&hart_id) {
                    *next_local_index += 1;
                }
                continue;
            }
            SparseFrontierRow::ObservedByAll | SparseFrontierRow::ComparableWithMissingPeer => {}
        }

        // Seeing each static loop site once does not seal its logical effect:
        // one provider can still be on a failed SC while the peer has already
        // performed the one successful write. Keep receiving both harts while
        // waiting for the declared exit, then rebuild any context captured
        // during an earlier attempt. A trapped attempt stays immediately
        // eligible for the ordinary exception diff.
        if let Some((start, end, exit)) = fragment_loop_frontier(
            compare_testcase,
            init_hart_instruction_counts,
            hart_id,
            local_index,
        ) {
            if !fragment_loop_frontier_ready(states, impl_order, hart_id, start, end, exit) {
                break;
            }
            if impl_order.iter().any(|impl_ref| {
                states
                    .get(impl_ref)
                    .is_some_and(|state| state.context_dirty)
            }) {
                refresh_ready_contexts(cases, states, impl_order)?;
            }
        }

        let compare_limit = if init_phase_complete {
            compare_hart_instruction_counts
                .get(&hart_id)
                .copied()
                .unwrap_or(0)
        } else {
            init_hart_instruction_counts
                .get(&hart_id)
                .copied()
                .unwrap_or(0)
                .min(
                    compare_hart_instruction_counts
                        .get(&hart_id)
                        .copied()
                        .unwrap_or(0),
                )
        };

        if !contexts_cover_hart_local(states, impl_order, hart_id, local_index) {
            // The cached contexts do not cover the frontier row.  Rebuild
            // lazily — not per event — so a provider flooding many events
            // cannot force an O(cumulative) full rebuild per traceable row.
            // Rebuild once a batch of new sparse-ready rows is pending, or when
            // the sparse-ready tail is in reach (flush) so completion and the final
            // sweep still run even for a partial final batch.
            let sealed = sealed_prefix_across_impls(states, impl_order, hart_id);
            let batch_pending = sealed.saturating_sub(local_index)
                >= streaming_context_refresh_batch(states, impl_order);
            // Flush the (possibly partial) final batch once every worker has
            // terminated, so a provider that retires fewer traceable rows than
            // its peer still gets its last frontier row compared instead of
            // silently stalling the sweep.
            let all_finished = impl_order
                .iter()
                .all(|impl_ref| states.get(impl_ref).is_some_and(|state| state.finished));
            let tail_flush = all_finished || sealed >= compare_limit;
            if !batch_pending && !tail_flush {
                // Not enough new sealed rows to amortize a full rebuild; wait
                // for more events instead of rebuilding per row.
                break;
            }
            refresh_ready_contexts(cases, states, impl_order)?;
            if !contexts_cover_hart_local(states, impl_order, hart_id, local_index) {
                // The collector is still missing rows for this frontier
                // (e.g. a late out-of-order publication). Wait for them.
                break;
            }
        }
        let matches = contexts_match_stop_condition_at(
            compare_testcase,
            impl_order,
            states,
            hart_id,
            local_index,
            stop_mode,
        )?;
        if matches {
            return Ok(Some(StreamDivergencePoint {
                hart_id,
                local_index,
            }));
        }
        if let Some(next_local_index) = next_compare_by_hart.get_mut(&hart_id) {
            *next_local_index += 1;
        }
    }
    Ok(None)
}

/// Source ordinals whose aggregate stays live until a poll/retry unit exits.
/// Only explicitly certified loops gain this scheduling barrier; all ordinary
/// effects and every exception remain under the standard comparator.
fn fragment_loop_frontier(
    testcase: &GeneratedTestCase,
    init_counts: &BTreeMap<u32, usize>,
    hart: u32,
    site: usize,
) -> Option<(usize, usize, usize)> {
    let record = testcase
        .multihart_sequence_plan
        .as_ref()?
        .fragment_contract()?;
    let init_count = *init_counts.get(&hart)?;
    for instance in &record.fragments {
        let base = init_count.checked_add(*instance.start_ordinals.get(hart as usize)?)?;
        for poll in instance.polls.iter().filter(|poll| poll.hart_id == hart) {
            let start = base.checked_add(poll.load_ordinal)?;
            let end = base.checked_add(poll.branch_ordinal)?;
            if start <= site && site <= end {
                return Some((start, end, end.checked_add(1)?));
            }
        }
        for retry in instance
            .retries
            .iter()
            .filter(|retry| retry.hart_id == hart)
        {
            let start = base.checked_add(retry.lr_ordinal)?;
            let end = base.checked_add(retry.branch_ordinal)?;
            if start <= site && site <= end {
                return Some((start, end, base.checked_add(retry.exit_ordinal)?));
            }
        }
    }
    None
}

fn fragment_loop_frontier_ready(
    states: &HashMap<String, ImplStreamState>,
    impl_order: &[String],
    hart: u32,
    start: usize,
    end: usize,
    exit: usize,
) -> bool {
    // A key exception must not disappear behind a completion requirement the
    // fault made impossible. Releasing the frontier here still compares the
    // observed causes through the existing exception machinery.
    if fragment_loop_has_exception(states, impl_order, hart, start, end) {
        return true;
    }
    impl_order.iter().all(|impl_ref| {
        states.get(impl_ref).is_some_and(|state| {
            state.finished
                || state
                    .progress_by_hart
                    .get(&hart)
                    .is_some_and(|progress| progress.seen_trace_local_indices.contains(&exit))
        })
    })
}

fn fragment_loop_has_exception(
    states: &HashMap<String, ImplStreamState>,
    impl_order: &[String],
    hart: u32,
    start: usize,
    end: usize,
) -> bool {
    impl_order.iter().any(|impl_ref| {
        states
            .get(impl_ref)
            .and_then(|state| state.collector.per_hart.get(&hart))
            .is_some_and(|output| {
                output.instructions.iter().any(|row| {
                    !row.exceptions.is_empty()
                        && row.trace_inst_id.is_some_and(|id| {
                            id.hart_id == hart && start <= id.local_index && id.local_index <= end
                        })
                })
            })
    })
}

/// True when every implementation's cached context was built through the
/// sparse-ready row at `(hart_id, local_index)`, so the frontier row can be
/// probed without a rebuild.
///
/// This uses the sparse-ready frontier recorded at build time, not `logical_index`:
/// a partial view contains an empty placeholder entry for every input local
/// index, so an index-key presence check would let the sweep compare an
/// unobserved placeholder before the provider's lookahead has elapsed.
fn contexts_cover_hart_local(
    states: &HashMap<String, ImplStreamState>,
    impl_order: &[String],
    hart_id: u32,
    local_index: usize,
) -> bool {
    impl_order.iter().all(|impl_ref| {
        states.get(impl_ref).is_some_and(|state| {
            state
                .context_covered_sealed
                .get(&hart_id)
                .copied()
                .unwrap_or(0)
                > local_index
        })
    })
}

/// Return whether an output difference may disappear after completing a
/// provider-relative address expansion. This is only a scheduling decision;
/// it never waives a difference in the completed normalized outputs.
fn candidate_needs_relocated_address_evidence(
    impl_order: &[String],
    states: &HashMap<String, ImplStreamState>,
    divergence: StreamDivergencePoint,
) -> bool {
    impl_order.iter().any(|impl_ref| {
        let Some(state) = states.get(impl_ref) else {
            return false;
        };
        let Some(view) = state.context.as_ref() else {
            return false;
        };
        let Some(position) = state
            .logical_index
            .get(&(divergence.hart_id, divergence.local_index))
            .copied()
        else {
            return false;
        };
        let Some(instruction) = view.logical_view.get(position) else {
            return false;
        };
        relocated_address_effect_needs_streaming_barrier(view, instruction)
    })
}

/// The number of sparse-ready local instructions for `hart_id` that every
/// implementation has reached (the minimum across implementations).
fn sealed_prefix_across_impls(
    states: &HashMap<String, ImplStreamState>,
    impl_order: &[String],
    hart_id: u32,
) -> usize {
    impl_order
        .iter()
        .map(|impl_ref| {
            states
                .get(impl_ref)
                .and_then(|state| state.progress_by_hart.get(&hart_id))
                .map_or(0, |progress| progress.sealed_local_prefix_len)
        })
        .min()
        .unwrap_or(0)
}

fn rewind_compare_after_late_update(
    next_compare_by_hart: &mut BTreeMap<u32, usize>,
    instruction: ValidatedStreamInstruction,
) {
    if let Some(next_local_index) = next_compare_by_hart.get_mut(&instruction.hart_id)
        && instruction.local_index < *next_local_index
    {
        *next_local_index = instruction.local_index;
    }
}

fn refresh_ready_contexts(
    cases: &HashMap<String, StreamingExecutionCase>,
    states: &mut HashMap<String, ImplStreamState>,
    impl_order: &[String],
) -> Result<(), DiffAnalysisError> {
    for impl_ref in impl_order {
        let state = states
            .get_mut(impl_ref)
            .expect("state was initialized for every impl");
        if state.context.is_some() && !state.context_dirty {
            continue;
        }
        let case = cases
            .get(impl_ref)
            .expect("cases was populated for every impl");
        refresh_context(&case.testcase, impl_ref, &case.per_hart_typed, state, true)?;
        state.context_dirty = false;
    }
    Ok(())
}

/// Preserve comparison metadata at the instant the first reportable
/// divergence is locked.  The collector may still contain queued events from
/// after that frontier, so rebuilding the environment later would violate
/// stop-first semantics and could let a downstream malformed row mask the
/// original difference.
fn cache_current_comparison_environments(
    states: &mut HashMap<String, ImplStreamState>,
    impl_order: &[String],
) {
    for impl_ref in impl_order {
        let state = states
            .get_mut(impl_ref)
            .expect("state was initialized for every impl");
        state.pre_trim_comparison_environment = state
            .context
            .as_ref()
            .map(|context| context.comparison_environment.clone());
    }
}

fn compared_prefix_keep_limits(
    next_compare_by_hart: &BTreeMap<u32, usize>,
    divergence: StreamDivergencePoint,
) -> BTreeMap<u32, Option<usize>> {
    next_compare_by_hart
        .iter()
        .map(|(&hart_id, &next_local_index)| {
            let keep_through = if hart_id == divergence.hart_id {
                Some(divergence.local_index)
            } else {
                next_local_index.checked_sub(1)
            };
            (hart_id, keep_through)
        })
        .collect()
}

fn trim_stream_state_after_divergence(
    state: &mut ImplStreamState,
    keep_through_by_hart: &BTreeMap<u32, Option<usize>>,
) {
    for (&hart_id, hart_output) in &mut state.collector.per_hart {
        hart_output.instructions.retain(|instruction| {
            let Some(trace_inst_id) = instruction.trace_inst_id else {
                return true;
            };
            if trace_inst_id.hart_id != hart_id {
                return false;
            }
            let within_compared_prefix = keep_through_by_hart
                .get(&hart_id)
                .and_then(|limit| *limit)
                .is_some_and(|limit| trace_inst_id.local_index <= limit);
            if within_compared_prefix {
                return true;
            }

            false
        });
    }
    state.raw_output = None;
    state.context = None;
    state.logical_index.clear();
    state.context_covered_sealed.clear();
    state.context_dirty = true;
}

fn build_validated_execution_output(
    testcase: &GeneratedTestCase,
    impl_ref: &str,
    per_hart_typed: &TypedSequencesPerHart,
    state: &ImplStreamState,
    allow_missing_trace_rows: bool,
    comparison_environment_override: Option<&ExecutionComparisonEnvironment>,
) -> Result<(ExecutionOutput, ExecutionComparisonEnvironment), DiffAnalysisError> {
    let mut per_hart = state.collector.per_hart.clone();
    for (hart_id, _) in per_hart_typed {
        per_hart
            .entry(*hart_id)
            .or_insert_with(|| HartExecutionOutput::empty(*hart_id));
    }
    let mut perf = state.collector.perf.clone().unwrap_or_default();
    for (hart_id, _) in per_hart_typed {
        perf.per_hart.entry(*hart_id).or_default();
    }
    let mut output = ExecutionOutput {
        per_hart,
        core_id: impl_ref.to_string(),
        isa_base: testcase.config.isa_base,
        perf,
    };
    let memory_base_segments = &testcase
        .config
        .random_config
        .memory_access_config
        .memory_base_register_number_ranges;
    let temp_register_range = memory_base_segments
        .min()
        .zip(memory_base_segments.max())
        .unwrap_or((0, 0));
    let comparison_environment = if let Some(environment) = comparison_environment_override {
        environment.clone()
    } else if allow_missing_trace_rows {
        build_partial_execution_comparison_environment(testcase, impl_ref, &output)
            .map_err(|err| DiffAnalysisError::Execution(Box::new(err)))?
    } else {
        build_execution_comparison_environment(testcase, impl_ref, &output)
            .map_err(|err| DiffAnalysisError::Execution(Box::new(err)))?
    };
    output
        .normalize_with_memory_observation_regions(
            &comparison_environment.memory_regions,
            &testcase.config.random_config.register_operand_config,
            temp_register_range,
        )
        .map_err(|err| DiffAnalysisError::Execution(Box::new(err)))?;
    let typed_by_hart = per_hart_typed
        .iter()
        .map(|(hart_id, sequences)| (*hart_id, sequences.as_slice()))
        .collect::<Vec<_>>();
    validate_typed_execution_output(&mut output, typed_by_hart.as_slice())
        .map_err(|err| DiffAnalysisError::Execution(Box::new(err)))?;
    Ok((output, comparison_environment))
}

fn refresh_context(
    testcase: &GeneratedTestCase,
    impl_ref: &str,
    per_hart_typed: &TypedSequencesPerHart,
    state: &mut ImplStreamState,
    allow_missing_trace_rows: bool,
) -> Result<(), DiffAnalysisError> {
    refresh_context_with_environment(
        testcase,
        impl_ref,
        per_hart_typed,
        state,
        allow_missing_trace_rows,
        None,
    )
}

fn refresh_context_with_environment(
    testcase: &GeneratedTestCase,
    impl_ref: &str,
    per_hart_typed: &TypedSequencesPerHart,
    state: &mut ImplStreamState,
    allow_missing_trace_rows: bool,
    comparison_environment_override: Option<&ExecutionComparisonEnvironment>,
) -> Result<(), DiffAnalysisError> {
    let (output, comparison_environment) = build_validated_execution_output(
        testcase,
        impl_ref,
        per_hart_typed,
        state,
        allow_missing_trace_rows,
        comparison_environment_override,
    )?;
    let range = testcase.mem_range.get(impl_ref).copied().ok_or_else(|| {
        DiffAnalysisError::MissingInstructions {
            core_id: impl_ref.to_string(),
        }
    })?;
    state.raw_output = Some(output.clone());
    let has_any_trace_rows = output.per_hart.values().any(|hart| {
        hart.instructions
            .iter()
            .any(|instruction| instruction.trace_inst_id.is_some())
    });
    let context = if allow_missing_trace_rows {
        build_partial_diff_execution_view_with_comparison_environment(
            output,
            range,
            &comparison_environment,
            per_hart_typed,
        )
    } else {
        match build_diff_execution_view_with_comparison_environment(
            output.clone(),
            range,
            &comparison_environment,
            per_hart_typed,
        ) {
            Ok(context) => Ok(context),
            Err(ContextBuildError::MissingLogicalInstructionExecution { .. })
                if has_any_trace_rows =>
            {
                build_partial_diff_execution_view_with_comparison_environment(
                    output,
                    range,
                    &comparison_environment,
                    per_hart_typed,
                )
            }
            Err(err) => Err(err),
        }
    }
    .map_err(|err| DiffAnalysisError::Execution(Box::new(err)))?;
    state.logical_index = context.logical_instruction_index();
    state.context_covered_sealed = state
        .progress_by_hart
        .iter()
        .map(|(&hart_id, progress)| (hart_id, progress.sealed_local_prefix_len))
        .collect();
    state.context = Some(context);
    state.context_dirty = false;
    Ok(())
}

fn contexts_match_stop_condition_at(
    testcase: &GeneratedTestCase,
    impl_order: &[String],
    states: &HashMap<String, ImplStreamState>,
    hart_id: u32,
    local_index: usize,
    stop_mode: StreamingStopMode,
) -> Result<bool, DiffAnalysisError> {
    let mut instructions = Vec::with_capacity(impl_order.len());

    for impl_ref in impl_order {
        let state = states
            .get(impl_ref)
            .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                core_id: impl_ref.clone(),
            })?;
        let context =
            state
                .context
                .as_ref()
                .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                    core_id: impl_ref.clone(),
                })?;
        // O(1) probe via the index built at view construction. The coverage
        // gate in `advance_streaming_compare` guarantees the frontier row is
        // present before we reach this point.
        let position = state
            .logical_index
            .get(&(hart_id, local_index))
            .copied()
            .ok_or_else(|| DiffAnalysisError::TestInstructionCountMismatch {
                details: format!(
                    "missing streaming execution context for hart {hart_id} instruction {local_index} in {impl_ref}"
                ),
            })?;
        let instruction = context
            .logical_view
            .get(position)
            .ok_or_else(|| DiffAnalysisError::TestInstructionCountMismatch {
                details: format!(
                    "missing streaming execution context for hart {hart_id} instruction {local_index} in {impl_ref}"
                ),
            })?;

        instructions.push(instruction);
    }

    if stop_mode != StreamingStopMode::AnyDivergence {
        return Ok(false);
    }

    if exception_outcome_mismatch(&instructions).is_some() {
        return Ok(true);
    }

    if let Some(location) =
        phase_instruction_location_by_hart_local(testcase, HartPhase::Init, hart_id, local_index)
    {
        let mut baseline_effect: Option<WriteEffect> = None;
        for impl_ref in impl_order {
            let context = states
                .get(impl_ref)
                .and_then(|state| state.context.as_ref())
                .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                    core_id: impl_ref.clone(),
                })?;
            let Some(effect) = initialization_effect_at_location(testcase, context, location)?
            else {
                // A sealed streaming prefix can still be represented by a
                // partial context while a provider is publishing late rows.
                // Missing data is not proof of divergence; the completed
                // snapshot remains subject to strict initialization checking.
                return Ok(false);
            };
            if let Some(baseline) = &baseline_effect {
                if baseline != &effect {
                    return Ok(true);
                }
            } else {
                baseline_effect = Some(effect);
            }
        }
        return Ok(false);
    }

    if phase_instruction_location_by_hart_local(testcase, HartPhase::Test, hart_id, local_index)
        .is_none()
    {
        // The frontier row is not part of the realized test layout.  Treat it
        // as malformed comparison metadata rather than accepting a filtered
        // record-only write without a location-scoped contract.
        return Ok(true);
    };

    // Build the canonical streaming write effects once and compare each
    // provider's ordinary register and memory outputs directly.
    let views = impl_order
        .iter()
        .map(|impl_ref| {
            states
                .get(impl_ref)
                .and_then(|state| state.context.as_ref())
                .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                    core_id: impl_ref.clone(),
                })
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut streaming_writes = Vec::with_capacity(instructions.len());
    for (instruction, view) in instructions.iter().zip(&views) {
        let (regs, mems) =
            logical_instruction_effects_for_streaming_with_view(testcase, view, instruction)?;
        streaming_writes.push((regs, mems));
    }

    let writes_diverge = streaming_writes
        .windows(2)
        .any(|window| window[0].0 != window[1].0 || window[0].1 != window[1].1);

    if writes_diverge {
        return Ok(true);
    }

    Ok(false)
}

/// Recheck a pending provider-relative address candidate against completed
/// rows. The regular streaming normalizer defers an incomplete relocation;
/// the completed normalizer can now compare its architectural output.
fn contexts_match_completed_stop_condition_at(
    testcase: &GeneratedTestCase,
    impl_order: &[String],
    states: &HashMap<String, ImplStreamState>,
    hart_id: u32,
    local_index: usize,
    stop_mode: StreamingStopMode,
) -> Result<bool, DiffAnalysisError> {
    if stop_mode != StreamingStopMode::AnyDivergence {
        return Ok(false);
    }

    let mut instructions = Vec::with_capacity(impl_order.len());
    let mut views = Vec::with_capacity(impl_order.len());
    for impl_ref in impl_order {
        let state = states
            .get(impl_ref)
            .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                core_id: impl_ref.clone(),
            })?;
        let view =
            state
                .context
                .as_ref()
                .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                    core_id: impl_ref.clone(),
                })?;
        let position = state
            .logical_index
            .get(&(hart_id, local_index))
            .copied()
            .ok_or_else(|| DiffAnalysisError::TestInstructionCountMismatch {
                details: format!(
                    "missing completed streaming context for hart {hart_id} instruction {local_index} in {impl_ref}"
                ),
            })?;
        let instruction = view
            .logical_view
            .get(position)
            .ok_or_else(|| DiffAnalysisError::TestInstructionCountMismatch {
                details: format!(
                    "missing completed streaming context for hart {hart_id} instruction {local_index} in {impl_ref}"
                ),
            })?;
        views.push(view);
        instructions.push(instruction);
    }

    if exception_outcome_mismatch(&instructions).is_some() {
        return Ok(true);
    }

    let mut baseline = None;
    for (view, instruction) in views.into_iter().zip(instructions) {
        let effect = logical_instruction_effects_for_diff_with_view(testcase, view, instruction)?;
        if baseline
            .as_ref()
            .is_some_and(|baseline| baseline != &effect)
        {
            return Ok(true);
        }
        baseline.get_or_insert(effect);
    }
    Ok(false)
}

