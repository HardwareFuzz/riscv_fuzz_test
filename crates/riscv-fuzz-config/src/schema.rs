//! Unified experiment configuration schema.
//!
//! All TOML the operator writes deserializes into [`ExperimentConfig`] and its
//! sub-tables. Field names are explicit about units (`region_size_kib`,
//! `execution_timeout_seconds`, `access_offset_range_bytes`) and avoid project
//! jargon. Cross-field validation lives in [`crate::validate_structural`]; this module
//! only defines the data shape and per-field defaults.
//!
//! Every section has a stable, snake_case TOML key. `[runner]` stores
//! per-runner knobs, but the selected run kind is chosen explicitly by the
//! caller (CLI subcommand / web API route), not by the config file. All
//! optional fields fall back to compile-time defaults from [`crate::defaults`],
//! so a minimal experiment file only needs to set the values it actually wants
//! to deviate from.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use riscv_fuzz_plugin_api::coverage::CoverageMode;
use riscv_fuzz_testcase_engine::{
    DifferentialComparisonOracle, DifferentialGenerationPolicy, DifferentialRunMode,
    testcase::TestCaseConfig,
};
use serde::{Deserialize, Serialize};

use crate::defaults;

// =====================================================================
// Range helpers — TOML accepts `[min, max]`; we store as a struct for
// easier field access and good Display.
// =====================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct U8Range {
    pub min: u8,
    pub max: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct UsizeRange {
    pub min: usize,
    pub max: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct I64Range {
    pub min: i64,
    pub max: i64,
}

macro_rules! impl_pair_deserialize {
    ($t:ident, $inner:ty) => {
        impl<'de> Deserialize<'de> for $t {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                #[derive(Deserialize)]
                #[serde(untagged)]
                enum Repr {
                    Pair([$inner; 2]),
                    Single($inner),
                }
                let repr = Repr::deserialize(deserializer)?;
                let (min, max) = match repr {
                    Repr::Pair([a, b]) => (a, b),
                    Repr::Single(v) => (v, v),
                };
                Ok($t { min, max })
            }
        }
    };
}
impl_pair_deserialize!(U8Range, u8);
impl_pair_deserialize!(UsizeRange, usize);
impl_pair_deserialize!(I64Range, i64);

// =====================================================================
// Top-level experiment
// =====================================================================

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExperimentConfig {
    #[serde(default)]
    pub testcase_config: TestCaseConfig,
    #[serde(default)]
    pub runner: RunnerConfig,
    #[serde(default)]
    pub reporting: ReportingConfig,
    #[serde(default)]
    pub cores: CoresConfig,
}

impl ExperimentConfig {
    /// Resolve the effective RNG seed for runners that need one.
    ///
    /// Runner-level `seed` overrides the testcase seed so users can replay a
    /// specific run without disturbing the testcase-shaped default.
    pub fn effective_seed(&self) -> Option<u64> {
        self.runner.seed.or(self.testcase_config.seed)
    }

    pub fn diff_config(&self) -> DiffConfig {
        self.runner.diff.unwrap_or_default()
    }

    pub fn diff_spike_config(&self) -> DiffSpikeConfig {
        self.runner.diff_spike.unwrap_or_default()
    }

    pub fn replay_testcase_path(&self) -> Option<&Path> {
        self.runner
            .replay
            .as_ref()
            .map(|config| config.testcase_path.as_path())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiffRunConfig {
    #[serde(default)]
    pub testcase_config: TestCaseConfig,
    #[serde(default)]
    pub runner: DiffRunnerOptions,
    #[serde(default)]
    pub reporting: ReportingConfig,
    #[serde(default)]
    pub cores: CoresConfig,
}

impl Default for DiffRunConfig {
    fn default() -> Self {
        Self {
            testcase_config: TestCaseConfig::default(),
            runner: DiffRunnerOptions::default(),
            reporting: ReportingConfig::default(),
            cores: CoresConfig::default(),
        }
    }
}

impl DiffRunConfig {
    pub fn effective_seed(&self) -> Option<u64> {
        self.runner.seed.or(self.testcase_config.seed)
    }

    pub fn as_experiment_config(&self) -> ExperimentConfig {
        ExperimentConfig {
            testcase_config: self.testcase_config.clone(),
            runner: RunnerConfig {
                mode: None,
                seed: self.runner.seed,
                replay: None,
                diff: Some(self.runner.diff),
                diff_spike: None,
            },
            reporting: self.reporting.clone(),
            cores: self.cores.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiffSpikeRunConfig {
    #[serde(default)]
    pub testcase_config: TestCaseConfig,
    #[serde(default)]
    pub runner: DiffSpikeRunnerOptions,
    #[serde(default)]
    pub reporting: ReportingConfig,
    #[serde(default)]
    pub targets: DiffSpikeTargetsConfig,
}

impl Default for DiffSpikeRunConfig {
    fn default() -> Self {
        Self {
            testcase_config: TestCaseConfig::default(),
            runner: DiffSpikeRunnerOptions::default(),
            reporting: ReportingConfig::default(),
            targets: DiffSpikeTargetsConfig::default(),
        }
    }
}

impl DiffSpikeRunConfig {
    pub fn effective_seed(&self) -> Option<u64> {
        self.runner.seed.or(self.testcase_config.seed)
    }

    pub fn as_experiment_config(&self) -> ExperimentConfig {
        ExperimentConfig {
            testcase_config: self.testcase_config.clone(),
            runner: RunnerConfig {
                mode: None,
                seed: self.runner.seed,
                replay: None,
                diff: None,
                diff_spike: Some(self.runner.diff_spike),
            },
            reporting: self.reporting.clone(),
            cores: CoresConfig {
                selected: self.targets.selected.clone(),
                concurrency: self.targets.concurrency,
                execution_timeout_seconds: self.targets.execution_timeout_seconds,
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayRunConfig {
    #[serde(default)]
    pub replay: ReplayConfig,
    #[serde(default)]
    pub reporting: ReportingConfig,
    #[serde(default)]
    pub runtime: ReplayRuntimeConfig,
}

impl Default for ReplayRunConfig {
    fn default() -> Self {
        Self {
            replay: ReplayConfig {
                testcase_path: PathBuf::new(),
                ..ReplayConfig::default()
            },
            reporting: ReportingConfig::default(),
            runtime: ReplayRuntimeConfig::default(),
        }
    }
}

impl ReplayRunConfig {
    pub fn as_experiment_config(&self) -> ExperimentConfig {
        ExperimentConfig {
            testcase_config: TestCaseConfig::default(),
            runner: RunnerConfig {
                mode: None,
                seed: None,
                replay: Some(self.replay.clone()),
                diff: None,
                diff_spike: None,
            },
            reporting: self.reporting.clone(),
            cores: CoresConfig {
                selected: Vec::new(),
                concurrency: 1,
                execution_timeout_seconds: self.runtime.execution_timeout_seconds,
            },
        }
    }
}

// =====================================================================
// Runner — drives case generation and diff reduction passes. Mode-exclusive subtables.
// =====================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunnerMode {
    Replay,
    Diff,
    DiffSpike,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunKind {
    Diff,
    DiffSpike,
    Replay,
}

impl RunKind {
    pub fn slug(self) -> &'static str {
        match self {
            Self::Diff => "diff",
            Self::DiffSpike => "diff-spike",
            Self::Replay => "replay",
        }
    }

    pub fn runner_section(self) -> &'static str {
        match self {
            Self::Diff => "diff",
            Self::DiffSpike => "diff_spike",
            Self::Replay => "replay",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Diff => "diff",
            Self::DiffSpike => "diff-spike",
            Self::Replay => "replay",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunnerConfig {
    /// Deprecated compatibility field from the old single-`run` CLI. New
    /// callers select the run kind explicitly and should leave this absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<RunnerMode>,
    /// RNG seed for the runner driver (corpus selection, mutation choice,
    /// worker partitioning). Testcase generation has its own seed under
    /// `[testcase_config].seed`.
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub replay: Option<ReplayConfig>,
    #[serde(default)]
    pub diff: Option<DiffConfig>,
    #[serde(default)]
    pub diff_spike: Option<DiffSpikeConfig>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiffRunnerOptions {
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub diff: DiffConfig,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiffSpikeRunnerOptions {
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub diff_spike: DiffSpikeConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiffSpikeTargetsConfig {
    /// Fixed reference core for diff-spike comparisons.
    #[serde(default = "defaults::diff_spike_reference_core")]
    pub reference_core: String,
    /// Target cores compared against the fixed reference core. Empty means
    /// "all discovered non-reference cores compatible with the workload".
    #[serde(default)]
    pub selected: Vec<String>,
    #[serde(default = "defaults::cores_concurrency")]
    pub concurrency: usize,
    #[serde(default = "defaults::cores_execution_timeout_seconds")]
    pub execution_timeout_seconds: u64,
}

impl Default for DiffSpikeTargetsConfig {
    fn default() -> Self {
        Self {
            reference_core: defaults::diff_spike_reference_core(),
            selected: Vec::new(),
            concurrency: defaults::cores_concurrency(),
            execution_timeout_seconds: defaults::cores_execution_timeout_seconds(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayConfig {
    /// Path to a previously generated `testcase.json` to replay.
    pub testcase_path: PathBuf,
    /// Route used to compare the replayed testcase. Replays default to the
    /// strict exact route; a legal-variation replay must opt in explicitly
    /// with `litmus_audit` so a broad multi-hart testcase cannot silently be
    /// counted as an exact CPU-vs-CPU result.
    #[serde(default)]
    pub run_mode: DifferentialRunMode,
}

impl Default for ReplayConfig {
    fn default() -> Self {
        Self {
            testcase_path: PathBuf::new(),
            run_mode: DifferentialRunMode::Strict,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayRuntimeConfig {
    #[serde(default = "defaults::cores_execution_timeout_seconds")]
    pub execution_timeout_seconds: u64,
}

impl Default for ReplayRuntimeConfig {
    fn default() -> Self {
        Self {
            execution_timeout_seconds: defaults::cores_execution_timeout_seconds(),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiffConfig {
    #[serde(default = "defaults::diff_max_cases")]
    pub max_cases: usize,
    #[serde(default = "defaults::diff_max_reduction_rounds")]
    pub max_reduction_rounds: usize,
    /// Skip history-dependent-diff localization when the testcase is already at
    /// or below this many traceable test instructions.
    #[serde(default = "defaults::diff_history_dependent_diff_min_test_instructions")]
    pub history_dependent_diff_min_test_instructions: usize,
    /// Internal generation contract used by the differential runner.  For a
    /// multi-hart testcase the route resolver derives the deterministic
    /// contract from `run_mode`; single-hart workloads retain their historical
    /// broad generation domain.
    #[serde(default)]
    pub generation_policy: DifferentialGenerationPolicy,
    /// Entry route for this differential run.  Ordinary multi-hart diff is
    /// strict by default; shared-state legal-variation workloads must opt in
    /// to `litmus_audit` explicitly.
    #[serde(default)]
    pub run_mode: DifferentialRunMode,
    /// Explicit result oracle for legal multi-hart variation.  `None` is
    /// fail-closed: generated shared/schedule-dependent effects are rejected
    /// unless the realized plan is entirely exact.
    #[serde(default)]
    pub comparison_oracle: Option<DifferentialComparisonOracle>,
}

impl Default for DiffConfig {
    fn default() -> Self {
        Self {
            max_cases: defaults::diff_max_cases(),
            max_reduction_rounds: defaults::diff_max_reduction_rounds(),
            history_dependent_diff_min_test_instructions:
                defaults::diff_history_dependent_diff_min_test_instructions(),
            generation_policy: DifferentialGenerationPolicy::General,
            run_mode: DifferentialRunMode::Strict,
            comparison_oracle: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiffSpikeConfig {
    #[serde(default = "defaults::diff_max_cases")]
    pub max_cases: usize,
    #[serde(default = "defaults::diff_max_reduction_rounds")]
    pub max_reduction_rounds: usize,
    #[serde(default = "defaults::diff_history_dependent_diff_min_test_instructions")]
    pub history_dependent_diff_min_test_instructions: usize,
    /// Internal generation contract used by the Spike differential runner.
    /// Multi-hart runs derive the deterministic or audit contract from the
    /// route; single-hart workloads retain the broad historical domain.
    #[serde(default)]
    pub generation_policy: DifferentialGenerationPolicy,
    /// Entry route for this differential run.  Ordinary multi-hart diff-spike
    /// is strict by default; shared-state legal-variation workloads must opt
    /// in to `litmus_audit` explicitly.
    #[serde(default)]
    pub run_mode: DifferentialRunMode,
    /// Explicit result oracle for legal multi-hart variation.  `None` is
    /// fail-closed: generated shared/schedule-dependent effects are rejected
    /// unless the realized plan is entirely exact.
    #[serde(default)]
    pub comparison_oracle: Option<DifferentialComparisonOracle>,
}

impl Default for DiffSpikeConfig {
    fn default() -> Self {
        Self {
            max_cases: defaults::diff_max_cases(),
            max_reduction_rounds: defaults::diff_max_reduction_rounds(),
            history_dependent_diff_min_test_instructions:
                defaults::diff_history_dependent_diff_min_test_instructions(),
            generation_policy: DifferentialGenerationPolicy::General,
            run_mode: DifferentialRunMode::Strict,
            comparison_oracle: None,
        }
    }
}

// =====================================================================
// Reporting
// =====================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReportingConfig {
    /// Coverage collection level requested from each core plugin.
    #[serde(default = "defaults::reporting_coverage_collection")]
    pub coverage_collection: CoverageMode,
    #[serde(default = "defaults::reporting_emit_execution_json")]
    pub emit_execution_json: bool,
    #[serde(default = "defaults::reporting_emit_execution_markdown")]
    pub emit_execution_markdown: bool,
    #[serde(default = "defaults::reporting_delete_successful_pass_artifacts")]
    pub delete_successful_pass_artifacts: bool,
    #[serde(default = "defaults::reporting_delete_successful_run_artifacts")]
    pub delete_successful_run_artifacts: bool,
    #[serde(default)]
    pub dedup: DiffDedupConfig,
}

impl Default for ReportingConfig {
    fn default() -> Self {
        Self {
            coverage_collection: defaults::reporting_coverage_collection(),
            emit_execution_json: defaults::reporting_emit_execution_json(),
            emit_execution_markdown: defaults::reporting_emit_execution_markdown(),
            delete_successful_pass_artifacts: defaults::reporting_delete_successful_pass_artifacts(
            ),
            delete_successful_run_artifacts: defaults::reporting_delete_successful_run_artifacts(),
            dedup: DiffDedupConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiffDedupConfig {
    /// Enable automatic diff labels and local persistent de-duplication.
    #[serde(default = "defaults::diff_dedup_enabled")]
    pub enabled: bool,
    /// Optional JSONL store path. Set this, or pass `--dedup-db`, to share one
    /// persistent store across separate temp/batch runs. When omitted, diff
    /// runs place the store next to the directory containing per-run artifacts.
    #[serde(default)]
    pub database_path: Option<PathBuf>,
}

impl Default for DiffDedupConfig {
    fn default() -> Self {
        Self {
            enabled: defaults::diff_dedup_enabled(),
            database_path: None,
        }
    }
}

// =====================================================================
// Cores — selection and execution knobs for RISC-V cores.
// =====================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoresConfig {
    /// Core ids to include (e.g. `["spike", "rocket"]`). Empty means
    /// "every core whose metadata is compatible with the workload".
    #[serde(default)]
    pub selected: Vec<String>,
    /// Number of parallel workers. Must be 1 when
    /// The active runner may still require this to be `1` depending on its
    /// core, but the schema no longer reserves a dedicated
    /// single-shot mode.
    #[serde(default = "defaults::cores_concurrency")]
    pub concurrency: usize,
    /// Per-execution wall-clock timeout, in seconds.
    #[serde(default = "defaults::cores_execution_timeout_seconds")]
    pub execution_timeout_seconds: u64,
}

impl Default for CoresConfig {
    fn default() -> Self {
        Self {
            selected: Vec::new(),
            concurrency: defaults::cores_concurrency(),
            execution_timeout_seconds: defaults::cores_execution_timeout_seconds(),
        }
    }
}

// =====================================================================
// Matrix — declarative batch diff-spike orchestration.
//
// A matrix runs one diff-spike pairing per (profile, case) cell, replacing
// the hand-written `xargs -P` shell scripts. The per-cell testcase seed is
// injected into the rendered per-cell config's `[testcase_config] seed`
// (the only seed that reaches generation) rather than the no-op
// `runner.seed`. See the `matrix run` CLI subcommand.
// =====================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MatrixConfig {
    /// Optional matrix name, echoed into the report.
    #[serde(default)]
    pub name: Option<String>,
    /// Explicit (label, core, config) profile entries. Each profile spawns
    /// `cases` cells; the matrix is the Cartesian product.
    #[serde(default)]
    pub profiles: Vec<MatrixProfile>,
    /// Overlay TOML files merged into every profile config. Only diff-spike
    /// sections are allowed (`[testcase_config]`, `[runner]`, `[reporting]`,
    /// `[targets]`). Declaring `[testcase_config]`/`[reporting]` here would
    /// be overridden by the matrix's injected seed / keep-artifacts settings
    /// anyway (the parent renders the merged config and passes the child no
    /// overlays), so it is safe but pointless.
    #[serde(default)]
    pub overlays: Vec<PathBuf>,
    /// Optional per-core extra environment variables applied to each cell's
    /// child process, e.g. `{ rocket = { CX_RISCV_CORES_ROCKET_CHIP_RV32F_1C
    /// = "<path>" } }` for single-hart RV32FD wrapper aliases.
    #[serde(default)]
    pub core_overlay: BTreeMap<String, BTreeMap<String, String>>,
    /// Number of cases per profile (cell rows per profile).
    #[serde(default = "defaults::matrix_default_cases")]
    pub cases: usize,
    /// Number of concurrent cell workers (child processes).
    #[serde(default = "defaults::matrix_default_parallel")]
    pub parallel: usize,
    /// Base seed for the per-cell testcase seed formula
    /// `seed = seed_base + profile_index * seed_stride + case_index`
    /// (case_index is 1-based). Written into `[testcase_config] seed`.
    #[serde(default = "defaults::matrix_default_seed_base")]
    pub seed_base: u64,
    /// Per-profile seed stride; separates profiles in the seed space so a
    /// given (profile, case) always maps to a distinct seed across matrices.
    #[serde(default = "defaults::matrix_default_seed_stride")]
    pub seed_stride: u64,
    /// Root directory for all cell artifacts (`<run_dir>/<label>/case_NN`).
    /// CLI `--run-dir` overrides this.
    #[serde(default)]
    pub run_dir: Option<PathBuf>,
    /// Number of diff cases per cell (`--max-cases`). Defaults to 1 — one
    /// reduced testcase per cell.
    #[serde(default = "defaults::matrix_default_max_cases")]
    pub max_cases: usize,
    /// Override `max_reduction_rounds` for each cell. When absent, the
    /// profile config's own value is kept.
    #[serde(default)]
    pub max_reduction_rounds: Option<usize>,
    /// Per-cell wall-clock timeout, in seconds. Must exceed the diff runner's
    /// internal reduction budgets (600s + 300s).
    #[serde(default = "defaults::matrix_default_execution_timeout_seconds")]
    pub execution_timeout_seconds: u64,
    /// Optional shared dedup JSONL store across all cells. When omitted, each
    /// profile keeps its own default store at `<run_dir>/<label>/`.
    #[serde(default)]
    pub dedup_db: Option<PathBuf>,
}

impl Default for MatrixConfig {
    fn default() -> Self {
        Self {
            name: None,
            profiles: Vec::new(),
            overlays: Vec::new(),
            core_overlay: BTreeMap::new(),
            cases: defaults::matrix_default_cases(),
            parallel: defaults::matrix_default_parallel(),
            seed_base: defaults::matrix_default_seed_base(),
            seed_stride: defaults::matrix_default_seed_stride(),
            run_dir: None,
            max_cases: defaults::matrix_default_max_cases(),
            max_reduction_rounds: None,
            execution_timeout_seconds: defaults::matrix_default_execution_timeout_seconds(),
            dedup_db: None,
        }
    }
}

/// One profile of a matrix: a (label, core, config) triple. The profile's
/// diff-spike config is loaded once, then rendered per cell with the cell's
/// seed injected.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MatrixProfile {
    /// Short name used for the cell directory (`<run_dir>/<label>/case_NN`)
    /// and the report. Must be unique within the matrix.
    pub label: String,
    /// Target core id passed as `--core` (e.g. `vex`). `spike` is the fixed
    /// reference and must not be listed here.
    pub core: String,
    /// Path to the profile's diff-spike experiment config TOML.
    pub config: PathBuf,
}
