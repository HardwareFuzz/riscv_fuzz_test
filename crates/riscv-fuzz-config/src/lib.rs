//! Unified configuration for riscv-fuzz experiments.
//!
//! This crate owns the operator-facing configuration schema (`ExperimentConfig`),
//! its default values, cross-field validation, and the file/overlay/CLI
//! merge logic. Engine and CLI crates consume the validated `ExperimentConfig`
//! and never parse TOML themselves.

pub mod defaults;
pub mod loader;
pub mod schema;
pub mod validate;

pub use loader::{
    CliOverrides, ConfigError, load_diff_run_config, load_diff_spike_run_config,
    load_experiment_config, load_matrix_config, load_replay_run_config, parse_diff_run_config,
    parse_diff_spike_run_config, parse_experiment_config, parse_matrix_config,
    parse_replay_run_config,
};
pub use riscv_fuzz_testcase_engine::testcase::{
    CrossHartActivePteGlobality, CrossHartActiveSatpConfig, CrossHartActiveSatpScenario,
    CrossHartActiveSatpTarget, CrossHartCmoConfig, CrossHartCmoScenario, CrossHartFenceConfig,
    CrossHartFenceScenario, CrossHartInstructionFetchConfig, CrossHartInstructionFetchScenario,
    CrossHartLrScScenario, CrossHartNonTemporalHintConfig, CrossHartNonTemporalHintScenario,
    CrossHartRemoteShootdownIpiConfig, CrossHartScPolicy, CrossHartShadowStackConfig,
    CrossHartShadowStackScenario, CrossHartStackFrameConfig, CrossHartStackFrameScenario,
    CrossHartTableJumpConfig, CrossHartTableJumpScenario, CrossHartTranslationExecutionContext,
    CrossHartTranslationFenceConfig, CrossHartTranslationFenceScenario,
    CrossHartTranslationFenceScope, CrossHartTranslationFenceTarget, CrossHartVectorMemoryConfig,
    CrossHartVectorMemoryScenario, CrossHartZawrsConfig, CrossHartZawrsContinuationPolicy,
    CrossHartZawrsReservationState, CrossHartZawrsScenario, ExtensionCounts, HartConfig,
    LrScReservationSetStrategy, MulticoreSyncConfig, MultihartAddressTopology,
    MultihartHotspotConfig, MultihartHotspotScenario, MultihartHotspotTopology,
    MultihartInteractionGraph, MultihartMemoryInteractionScenario, TestCaseConfig,
};
pub use schema::{
    CoresConfig, DiffConfig, DiffRunConfig, DiffRunnerOptions, DiffSpikeConfig, DiffSpikeRunConfig,
    DiffSpikeRunnerOptions, DiffSpikeTargetsConfig, ExperimentConfig, I64Range, MatrixConfig,
    MatrixProfile, ReplayConfig, ReplayRunConfig, ReplayRuntimeConfig, ReportingConfig, RunKind,
    RunnerConfig, RunnerMode, U8Range, UsizeRange,
};
pub use validate::{
    ValidationError, validate_against_runtime_metadata, validate_core_runtime_requirements,
    validate_diff_run_config, validate_diff_spike_run_config, validate_for_run_kind,
    validate_matrix_config, validate_replay_run_config, validate_structural,
};

// Re-export the upstream enums so consumers don't need to depend on
// riscv-fuzz-plugin-api just to name the values used in the schema.
pub use riscv_fuzz_plugin_api::{ISABase, coverage::CoverageMode, metadata::FloatExtension};
pub use riscv_fuzz_testcase_engine::{
    DifferentialComparisonOracle, DifferentialGenerationPolicy, DifferentialRunMode,
};

/// Return the generation and comparison contract associated with an explicit
/// runner route.
///
/// A replay or matrix orchestrator does not have enough information to infer
/// this contract from the persisted testcase alone.  Keeping the mapping in
/// the configuration crate gives the CLI binary and the library runtime the
/// same fail closed defaults: strict means portable deterministic generation
/// with an exact oracle, while the broader shared-state route must opt in to
/// the litmus audit/legal variation pair.
pub fn differential_route_for_run_mode(
    run_mode: DifferentialRunMode,
) -> (
    DifferentialGenerationPolicy,
    DifferentialRunMode,
    Option<DifferentialComparisonOracle>,
) {
    match run_mode {
        DifferentialRunMode::Strict => (
            DifferentialGenerationPolicy::PortableDeterministic,
            DifferentialRunMode::Strict,
            Some(DifferentialComparisonOracle::Exact),
        ),
        DifferentialRunMode::LitmusAudit => (
            DifferentialGenerationPolicy::General,
            DifferentialRunMode::LitmusAudit,
            Some(DifferentialComparisonOracle::LegalVariation),
        ),
    }
}

/// Resolve the operator-facing contract for one testcase.
///
/// Resolve the input-generation policy and mechanical comparison mode for a
/// normal diff run. A requested portable policy narrows generated multi-hart
/// inputs to a deterministic domain; the runner still compares the actual
/// provider outputs directly and does not compute expected instruction
/// results.
pub fn effective_differential_contract(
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

/// Resolve the explicitly typed litmus route for internal strategy/audit
/// callers.  This is intentionally separate from
/// [`effective_differential_contract`]: operator-facing config and CLI paths
/// must remain deterministic/exact even when they read a legacy
/// `run_mode = "litmus_audit"` field, while the typed strategy API still has
/// a way to request its legal-result oracle without reusing the ordinary
/// route.
#[doc(hidden)]
pub fn effective_litmus_contract(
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
