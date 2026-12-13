//! 多实现 RISC-V testcase 归约的差分分析流水线。
//! Differential-analysis reduction pipeline for multi-implementation RISC-V testcases.
//!
//! 对外 API 故意保持很小：
//! The public API is intentionally small:
//! - `compare` 暴露给测试和调用方使用的精确输出/性能对比器。
//!   `compare` exposes exact output/perf comparators used by tests and callers.
//! - 其余模块实现内部归约循环，持续裁剪 testcase：先批量筛掉异常触发分叉，再定位写差异。
//!   The remaining modules implement the internal reduction loop that trims a testcase until
//!   exception-trigger splits are batch-filtered and write differences are localized.

mod compare;
mod dedup;
mod destination;
mod detection;
mod fragment_coverage_feedback;
mod fragment_evidence;
mod fragment_extended_state_runtime;
mod fragment_physical;
mod fragment_retry_runtime;
mod fragment_runtime;
mod fragment_system_runtime;
mod localization;
mod multihart_facts;
mod normalize;
mod pass;
mod report_io;
mod reporting;
mod runner;
mod rvwmo_uniqueness;
mod streaming_execution;
mod types;
mod verification;
mod view;

pub use compare::{
    OutputMismatch, collect_perf_collection_issue_notes, compare_execution_views,
    compare_perf_metrics,
};
pub use destination::{
    SideEffectDestinationComparison, SideEffectDestinationMismatch,
    SideEffectDestinationMismatchKind, SideEffectDestinationObservation, TrapIgnoredInstruction,
    compare_side_effect_destinations, compare_side_effect_destinations_for_expected,
    compare_side_effect_destinations_for_expected_subset,
};
pub use fragment_coverage_feedback::{
    FragmentCoverageSchedulerStateFileLock, load_fragment_coverage_scheduler_snapshot,
    fragment_coverage_state_root, load_fragment_coverage_scheduler_state,
    lock_fragment_coverage_scheduler_state, persist_fragment_coverage_generation_failures,
    persist_fragment_coverage_scheduler_state,
};
pub use localization::{LocalizationTiming, localization_probe_get, localization_probe_reset};
pub use multihart_facts::provider_pair_atomic_pma_eligibility;
pub use runner::{
    fragment_coverage_profile_id, retryable_generation_rejection_reason, run_diff_analysis,
    run_diff_analysis_with_replay_binding, run_diff_analysis_with_testcase,
    run_litmus_audit_replay_with_testcase,
    verify_initialization_consistency,
};
pub use rvwmo_uniqueness::{
    BuiltInRvwmoExactEvidence, FinalizedHartWindow, FinalizedRvwmoWindow,
    RvwmoCandidateDisposition, RvwmoExactAddressSpace, RvwmoExactEnvironment,
    RvwmoExactHartProgram,
    RvwmoExactInstruction, RvwmoExactMemoryObject, RvwmoExactMemoryRole,
    RvwmoExactSourceManifest, RvwmoFeature,
    RvwmoModelRelation, RvwmoObservationKind, RvwmoQueryStatus, RvwmoSatWitnessStrength,
    RvwmoSmtConstantScope, RvwmoSolverResult,
    RvwmoSingleExecutionModel, RvwmoSmtConstant, RvwmoSmtObservation, RvwmoSmtSolver,
    RvwmoUniquenessReport, RVWMO_SPEC_REVISION, persist_rvwmo_query_artifacts,
    query_finalized_rvwmo_window, query_finalized_rvwmo_window_builtin_exact,
};
pub use types::{
    DiffAnalysisConfig, DiffAnalysisError, DiffAnalysisResult, DiffAnalysisSettings, DiffCategory,
    DiffDedupSettings, ReplayArtifactIdentity, ReplayExecutionBinding,
};
pub use view::DiffExecutionView;
