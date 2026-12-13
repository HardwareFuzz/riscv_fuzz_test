//! Command-line entry point for riscv-fuzz.
//!
//! After the configuration refactor, the CLI surface is intentionally small:
//! every nontrivial invocation loads a single `experiment.toml` (optionally
//! layered with overlay files), then runs an explicit subcommand. The config
//! carries workload, reporting, and runner-specific knobs, but it no longer
//! selects the run kind.
//!
//! Subcommands:
//!
//! - `diff`      — generate and diff many cases across compatible cores
//! - `diff-spike` — diff each selected non-Spike core against Spike
//! - `replay`           — replay a specific testcase JSON through the diff pipeline
//! - `generate`         — produce program.S/.elf for one core, no execution
//! - `render-timeline`  — pure post-processing; no config file needed
//! - `rvwmo-query`      — query two executions of a finalized paired window
//! - `plugin {catalog,doctor}` — plugin diagnostics

use std::env;
use std::error::Error as StdError;
use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use riscv_fuzz_config::{
    CliOverrides, DiffRunConfig, DiffSpikeRunConfig, DifferentialRunMode, ExperimentConfig,
    ReplayRunConfig, RunKind, differential_route_for_run_mode, effective_differential_contract,
    load_diff_run_config, load_diff_spike_run_config, load_experiment_config,
    load_replay_run_config, validate_diff_run_config, validate_diff_spike_run_config,
    validate_replay_run_config,
};
use riscv_fuzz_diff::{DiffAnalysisSettings, DiffDedupSettings};
use riscv_fuzz_plugin_api::ISABase;

mod batch;
#[path = "cli_core_selection.rs"]
mod cli_core_selection;
mod handlers_diff;
mod handlers_exec_compare_budget;
mod handlers_exec_generate;
mod handlers_matrix;
mod handlers_plugins;
mod handlers_rvwmo_query;
mod handlers_visualize;
mod paths;

pub(crate) use cli_core_selection::{format_rejected_cores, select_compatible_cores};
use handlers_diff::{run_diff_spike_unified, run_diff_unified, run_replay_unified};
use handlers_exec_generate::run_generate_unified;
use handlers_matrix::run_matrix_command;
use handlers_plugins::{run_plugin_catalog_mode, run_plugin_doctor_mode};
use handlers_visualize::run_render_timeline_mode;
use paths::{absolutize_optional_path, absolutize_path};

pub(crate) type Result<T> = std::result::Result<T, CliError>;
const EXEC_TIMEOUT_ENV: &str = "RISCV_FUZZ_EXEC_TIMEOUT_SECS";

#[derive(Debug)]
pub(crate) struct CliError {
    message: String,
    source: Option<Box<dyn StdError + Send + Sync>>,
}

impl CliError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            source: None,
        }
    }

    pub(crate) fn with_source<E>(message: impl Into<String>, source: E) -> Self
    where
        E: StdError + Send + Sync + 'static,
    {
        Self {
            message: message.into(),
            source: Some(Box::new(source)),
        }
    }
}

impl std::fmt::Display for CliError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl StdError for CliError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        self.source
            .as_ref()
            .map(|src| src.as_ref() as &(dyn StdError + 'static))
    }
}

trait ResultExt<T> {
    fn with_context<F, M>(self, f: F) -> Result<T>
    where
        F: FnOnce() -> M,
        M: Into<String>;

    fn context<M>(self, message: M) -> Result<T>
    where
        M: Into<String>;
}

impl<T, E> ResultExt<T> for std::result::Result<T, E>
where
    E: StdError + Send + Sync + 'static,
{
    fn with_context<F, M>(self, f: F) -> Result<T>
    where
        F: FnOnce() -> M,
        M: Into<String>,
    {
        self.map_err(|err| CliError::with_source(f().into(), err))
    }

    fn context<M>(self, message: M) -> Result<T>
    where
        M: Into<String>,
    {
        self.map_err(|err| CliError::with_source(message.into(), err))
    }
}

#[derive(Parser)]
#[command(
    version,
    about = "Generate, execute, and differential-test RISC-V programs",
    long_about = "Drive the workspace via TOML config files plus explicit subcommands. The config carries workload and reporting knobs for generation, differential execution, replay, and reporting."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Args)]
struct DiffRunArgs {
    /// Path to the base config TOML.
    #[arg(long)]
    config: PathBuf,

    /// Optional overlay TOML files. Each overlay replaces the matching
    /// top-level section wholesale (no deep merge); allowed sections depend on
    /// the active subcommand.
    #[arg(long = "overlay", num_args = 0.., value_delimiter = ',')]
    overlays: Vec<PathBuf>,

    /// Directory under which all run artifacts are written.
    #[arg(long = "run-dir")]
    run_dir: PathBuf,

    /// Override the selected core list in the active run config. Pass comma-separated ids.
    #[arg(long = "core", num_args = 0.., value_delimiter = ',')]
    cores: Vec<String>,

    /// Override the concurrency field in the active run config.
    #[arg(long)]
    concurrency: Option<usize>,

    /// Override the active diff runner's `max_cases`.
    #[arg(long = "max-cases")]
    max_cases: Option<usize>,

    /// Override the active diff runner's `max_reduction_rounds`.
    #[arg(long = "max-reduction-rounds")]
    max_reduction_rounds: Option<usize>,

    /// Legacy compatibility override for directed litmus profiles. Ordinary
    /// multi-hart diff always resolves to the deterministic/exact contract.
    /// This option is hidden from the normal operator help; use a dedicated
    /// litmus profile when an allowed-result audit is intentional.
    #[arg(long = "run-mode", value_enum, hide = true)]
    run_mode: Option<DifferentialRunModeArg>,

    /// Override `runner.seed`.
    #[arg(long)]
    seed: Option<u64>,

    /// Override `reporting.dedup.database_path`.
    #[arg(long = "dedup-db")]
    dedup_database_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum DifferentialRunModeArg {
    #[value(name = "strict")]
    Strict,
    #[value(name = "litmus-audit", alias = "litmus_audit")]
    LitmusAudit,
}

impl From<DifferentialRunModeArg> for DifferentialRunMode {
    fn from(value: DifferentialRunModeArg) -> Self {
        match value {
            DifferentialRunModeArg::Strict => Self::Strict,
            DifferentialRunModeArg::LitmusAudit => Self::LitmusAudit,
        }
    }
}

#[derive(Debug, Args)]
struct ReplayRunArgs {
    /// Path to the base replay config TOML.
    #[arg(long)]
    config: PathBuf,

    /// Optional overlay TOML files. Replay overlays may declare [replay],
    /// [reporting], and/or [runtime], and replace the matching section
    /// wholesale (no deep merge).
    #[arg(long = "overlay", num_args = 0.., value_delimiter = ',')]
    overlays: Vec<PathBuf>,

    /// Directory under which all run artifacts are written.
    #[arg(long = "run-dir")]
    run_dir: PathBuf,

    /// Override `[replay].testcase_path`.
    #[arg(long = "testcase")]
    testcase_path: Option<PathBuf>,

    /// Override `reporting.dedup.database_path`.
    #[arg(long = "dedup-db")]
    dedup_database_path: Option<PathBuf>,

    /// Legacy compatibility override for directed litmus replays. Ordinary
    /// multi-hart replay is strict exact. Hidden from normal operator help.
    #[arg(long = "run-mode", value_enum, hide = true)]
    run_mode: Option<DifferentialRunModeArg>,
}

#[derive(Debug, Subcommand)]
enum Command {
    #[command(
        name = "diff",
        about = "Load an experiment config and run the diff pipeline",
        long_about = "Loads --config (with optional overlays merged on top), validates the workload, then runs diff using [runner.diff] defaults/overrides."
    )]
    Diff(DiffRunArgs),

    #[command(
        name = "diff-spike",
        about = "Load an experiment config and diff non-Spike cores against Spike",
        long_about = "Loads --config (with optional overlays merged on top), validates the workload, then runs Spike-vs-target comparisons using [runner.diff_spike] and [targets] defaults/overrides."
    )]
    DiffSpike(DiffRunArgs),

    #[command(
        name = "replay",
        about = "Load an experiment config and replay a testcase through the diff pipeline",
        long_about = "Loads --config (with optional overlays merged on top), validates replay inputs, then replays one testcase JSON using [replay] or --testcase."
    )]
    Replay(ReplayRunArgs),

    #[command(
        name = "generate",
        about = "Generate program.S/.elf for one core without executing",
        long_about = "Reads the testcase_config section of --config, generates a program targeted at --core, and writes program.S, ELF binaries, and (unless --minimal-artifacts) testcase.json under --run-dir."
    )]
    Generate {
        /// Path to the base experiment TOML. Only the [testcase_config] section is consumed.
        #[arg(long)]
        config: PathBuf,

        /// Optional overlay files. The generic experiment loader replaces
        /// matching top-level sections wholesale (no deep merge).
        #[arg(long = "overlay", num_args = 0.., value_delimiter = ',')]
        overlays: Vec<PathBuf>,

        /// Target core id (e.g. `spike`, `rocket`).
        #[arg(long)]
        core: String,

        /// Optional override for workload.isa_base.
        #[arg(long, value_enum)]
        isa: Option<ISABase>,

        /// Output directory for generated artifacts.
        #[arg(long = "run-dir")]
        run_dir: PathBuf,

        /// Emit only program.S/.s and ELF; skip testcase.json + instruction snapshot.
        #[arg(long = "minimal-artifacts")]
        minimal_artifacts: bool,

        /// Deterministically focus one supported multi-hart fragment shape.
        /// Consecutive slots rotate through the XLEN/extension/provider-derived domain.
        #[arg(long = "fragment-coverage-slot")]
        fragment_coverage_slot: Option<u64>,
    },

    #[command(
        name = "compare-fragment-budget",
        about = "Generate a same-profile randomized versus fixed/off sealed-fragment pair",
        long_about = "Generates randomized and legacy fixed/off sealed-fragment artifacts with one root seed, one pinned coverage slot, and the same requested per-fragment BODY operation budget. It writes paired_budget_comparison.json with source/ELF counts and memory-access density; it does not execute DUTs. Equal requested operation budgets do not imply equal total instruction counts."
    )]
    CompareFragmentBudget(handlers_exec_compare_budget::BudgetComparisonArgs),

    #[command(
        name = "render-timeline",
        about = "Render an execution timeline SVG from an existing execution JSON",
        long_about = "Reads execution JSON produced by an earlier run and renders execution_timeline.svg without re-executing the simulator."
    )]
    RenderTimeline {
        #[arg(long = "execution-output")]
        execution_output: PathBuf,

        #[arg(long = "output")]
        output: PathBuf,
    },

    #[command(
        name = "rvwmo-query",
        about = "Run a bounded two-execution SMT query for a finalized dual-hart window",
        long_about = "Loads a finalized window and either a caller-supplied one-execution SMT model (UNSAT remains model-scoped) or --builtin-exact with a hashed source manifest and final ELF. The built-in exact mode supports only the documented RV32/64I private/frozen-memory subset and persists all query inputs and evidence."
    )]
    RvwmoQuery(handlers_rvwmo_query::RvwmoQueryArgs),

    #[command(
        name = "plugin",
        alias = "plugins",
        about = "Inspect plugin discovery, loaded plugins, and plugin metadata",
        long_about = "Diagnose RISC-V core plugin discovery (env vars, search paths, candidate libraries, registry contents)."
    )]
    Plugin {
        #[command(subcommand)]
        command: PluginCommand,
    },

    #[command(
        name = "matrix",
        about = "Batch-run diff-spike across profile x case cells",
        long_about = "Runs one Spike-vs-target diff-spike pairing per (profile, case) cell from a declarative matrix TOML, with a deterministic per-cell testcase seed injected into the rendered config, per-cell wall-clock timeout, resume markers, and an auto-generated exception/write difference table."
    )]
    Matrix {
        #[command(subcommand)]
        command: MatrixCommand,
    },
}

#[derive(Debug, Subcommand)]
enum MatrixCommand {
    #[command(
        name = "run",
        about = "Run the full matrix described by --matrix",
        long_about = "Loads the declarative matrix TOML, plans one diff-spike cell per (profile, case), executes cells as isolated subprocesses (N workers), and writes matrix.json + matrix.md including the auto-generated exception/write difference table."
    )]
    Run(MatrixRunArgs),
}

#[derive(Debug, Args)]
struct MatrixRunArgs {
    /// Path to the declarative matrix config TOML.
    #[arg(long)]
    matrix: PathBuf,

    /// Override the matrix file's run_dir (root of all cell artifacts).
    #[arg(long = "run-dir")]
    run_dir: Option<PathBuf>,

    /// Override the matrix file's parallel worker count.
    #[arg(long)]
    parallel: Option<usize>,

    /// Re-run all cells, ignoring resume markers.
    #[arg(long)]
    force: bool,

    /// Development limiter. Zero executes the complete planned cell set.
    #[arg(long, default_value_t = 0)]
    max_cells: usize,

    /// Legacy compatibility override for a directed litmus matrix. Normal
    /// matrix cells use the deterministic/exact contract. Hidden from normal
    /// operator help.
    #[arg(long = "run-mode", value_enum, hide = true)]
    run_mode: Option<DifferentialRunModeArg>,
}

#[derive(Debug, Subcommand)]
enum PluginCommand {
    #[command(
        name = "catalog",
        visible_alias = "list",
        alias = "plugin-catalog",
        about = "Render a structured catalog of every dynamically loaded plugin"
    )]
    Catalog {
        /// Optional output path for the generated plugin catalog.
        #[arg(long)]
        output: Option<PathBuf>,

        /// Report format. JSON is the default so web clients can consume it directly.
        #[arg(long, value_enum, default_value_t = PluginReportFormat::Json)]
        format: PluginReportFormat,
    },
    #[command(
        name = "doctor",
        about = "Diagnose plugin environment variables, discovery paths, and load results"
    )]
    Doctor {
        #[arg(long)]
        output: Option<PathBuf>,

        /// Report format. JSON is the default so web clients can consume it directly.
        #[arg(long, value_enum, default_value_t = PluginReportFormat::Json)]
        format: PluginReportFormat,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum PluginReportFormat {
    Json,
    Markdown,
}

pub(crate) fn diff_settings_from_experiment_for(
    cfg: &ExperimentConfig,
    run_kind: RunKind,
) -> DiffAnalysisSettings {
    let testcase_config = cfg.testcase_config.clone();
    let (max_reduction_rounds, history) = match run_kind {
        RunKind::Diff => {
            let config = cfg.diff_config();
            (
                Some(config.max_reduction_rounds),
                Some(config.history_dependent_diff_min_test_instructions),
            )
        }
        RunKind::DiffSpike => {
            let config = cfg.diff_spike_config();
            (
                Some(config.max_reduction_rounds),
                Some(config.history_dependent_diff_min_test_instructions),
            )
        }
        RunKind::Replay => (None, None),
    };

    let (replay_policy, replay_mode, replay_oracle) = cfg
        .runner
        .replay
        .as_ref()
        .map(|replay| differential_route_for_run_mode(replay.run_mode))
        .unwrap_or_else(|| differential_route_for_run_mode(DifferentialRunMode::Strict));

    let (generation_policy, run_mode, comparison_oracle) = match run_kind {
        RunKind::Diff => {
            let config = cfg.diff_config();
            effective_differential_contract(
                &testcase_config,
                config.generation_policy,
                config.run_mode,
                config.comparison_oracle,
            )
        }
        RunKind::DiffSpike => {
            let config = cfg.diff_spike_config();
            effective_differential_contract(
                &testcase_config,
                config.generation_policy,
                config.run_mode,
                config.comparison_oracle,
            )
        }
        RunKind::Replay => (replay_policy, replay_mode, replay_oracle),
    };

    DiffAnalysisSettings {
        testcase_config,
        generation_policy,
        run_mode,
        comparison_oracle,
        coverage_mode: cfg.reporting.coverage_collection,
        execution_timeout_seconds: cfg.cores.execution_timeout_seconds,
        max_reduction_rounds,
        history_dependent_diff_test_threshold: history,
        emit_execution_output_json: cfg.reporting.emit_execution_json,
        emit_execution_report_md: true,
        cleanup_successful_pass_artifacts: cfg.reporting.delete_successful_pass_artifacts,
        cleanup_successful_diff_run: cfg.reporting.delete_successful_run_artifacts,
        dedup: DiffDedupSettings {
            enabled: cfg.reporting.dedup.enabled,
            database_path: cfg.reporting.dedup.database_path.clone(),
        },
        generation_extensions_override: None,
        execution_extensions_override: None,
        generation_coverage_slot: None,
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct CliApp;

impl CliApp {
    pub(crate) async fn run(self) -> Result<()> {
        env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
            .try_init()
            .map_err(|err| CliError::new(format!("failed to initialize logger: {err}")))?;

        let cli = Cli::parse();
        self.dispatch(cli.command).await
    }

    async fn dispatch(&self, command: Command) -> Result<()> {
        match command {
            Command::Plugin { command } => match command {
                PluginCommand::Catalog { output, format } => {
                    run_plugin_catalog_mode(absolutize_optional_path(output)?, format)
                }
                PluginCommand::Doctor { output, format } => {
                    run_plugin_doctor_mode(absolutize_optional_path(output)?, format)
                }
            },
            Command::Matrix { command } => match command {
                MatrixCommand::Run(args) => run_matrix_command(args),
            },
            Command::Diff(args) => {
                let overrides = diff_run_overrides(&args);
                let run_dir = absolutize_path(args.run_dir.clone())?;
                let DiffRunArgs {
                    config, overlays, ..
                } = args;
                let cfg = load_diff_with_overrides(config, overlays, overrides)?;
                run_diff_command(&cfg, run_dir).await
            }
            Command::DiffSpike(args) => {
                let overrides = diff_run_overrides(&args);
                let run_dir = absolutize_path(args.run_dir.clone())?;
                let DiffRunArgs {
                    config, overlays, ..
                } = args;
                let cfg = load_diff_spike_with_overrides(config, overlays, overrides)?;
                run_diff_spike_command(&cfg, run_dir).await
            }
            Command::Replay(args) => {
                let overrides = replay_run_overrides(&args);
                let run_dir = absolutize_path(args.run_dir.clone())?;
                let ReplayRunArgs {
                    config, overlays, ..
                } = args;
                let cfg = load_replay_with_overrides(config, overlays, overrides)?;
                run_replay_command(&cfg, run_dir).await
            }
            Command::Generate {
                config,
                overlays,
                core,
                isa,
                run_dir,
                minimal_artifacts,
                fragment_coverage_slot,
            } => {
                let config_sources = std::iter::once(config.clone())
                    .chain(overlays.iter().cloned())
                    .map(absolutize_path)
                    .collect::<Result<Vec<_>>>()?;
                let cfg = load_with_overrides(config, overlays, CliOverrides::default())?;
                run_generate_unified(
                    &cfg,
                    absolutize_path(run_dir)?,
                    core,
                    isa,
                    minimal_artifacts,
                    fragment_coverage_slot,
                    config_sources,
                )
                .await
            }
            Command::CompareFragmentBudget(args) => {
                let cfg = load_with_overrides(
                    args.config.clone(),
                    args.overlays.clone(),
                    CliOverrides::default(),
                )?;
                handlers_exec_compare_budget::run_budget_comparison(cfg, args).await
            }
            Command::RenderTimeline {
                execution_output,
                output,
            } => run_render_timeline_command(
                absolutize_path(execution_output)?,
                absolutize_path(output)?,
            ),
            Command::RvwmoQuery(args) => handlers_rvwmo_query::run_rvwmo_query(args),
        }
    }
}

struct EnvVarGuard {
    key: &'static str,
    previous: Option<std::ffi::OsString>,
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        match &self.previous {
            Some(value) => unsafe { env::set_var(self.key, value) },
            None => unsafe { env::remove_var(self.key) },
        }
    }
}

fn set_env_var(key: &'static str, value: &str) -> EnvVarGuard {
    let previous = env::var_os(key);
    unsafe { env::set_var(key, value) };
    EnvVarGuard { key, previous }
}

fn load_with_overrides(
    config: PathBuf,
    overlays: Vec<PathBuf>,
    overrides: CliOverrides,
) -> Result<ExperimentConfig> {
    let config = absolutize_path(config)?;
    let overlays = overlays
        .into_iter()
        .map(absolutize_path)
        .collect::<Result<Vec<_>>>()?;
    load_experiment_config(&config, &overlays, &overrides)
        .map_err(|err| CliError::new(err.to_string()))
}

fn load_diff_with_overrides(
    config: PathBuf,
    overlays: Vec<PathBuf>,
    overrides: CliOverrides,
) -> Result<DiffRunConfig> {
    let config = absolutize_path(config)?;
    let overlays = overlays
        .into_iter()
        .map(absolutize_path)
        .collect::<Result<Vec<_>>>()?;
    load_diff_run_config(&config, &overlays, &overrides)
        .map_err(|err| CliError::new(err.to_string()))
}

fn load_diff_spike_with_overrides(
    config: PathBuf,
    overlays: Vec<PathBuf>,
    overrides: CliOverrides,
) -> Result<DiffSpikeRunConfig> {
    let config = absolutize_path(config)?;
    let overlays = overlays
        .into_iter()
        .map(absolutize_path)
        .collect::<Result<Vec<_>>>()?;
    load_diff_spike_run_config(&config, &overlays, &overrides)
        .map_err(|err| CliError::new(err.to_string()))
}

fn load_replay_with_overrides(
    config: PathBuf,
    overlays: Vec<PathBuf>,
    overrides: CliOverrides,
) -> Result<ReplayRunConfig> {
    let config = absolutize_path(config)?;
    let overlays = overlays
        .into_iter()
        .map(absolutize_path)
        .collect::<Result<Vec<_>>>()?;
    load_replay_run_config(&config, &overlays, &overrides)
        .map_err(|err| CliError::new(err.to_string()))
}

fn diff_run_overrides(args: &DiffRunArgs) -> CliOverrides {
    CliOverrides {
        cores: if args.cores.is_empty() {
            None
        } else {
            Some(args.cores.clone())
        },
        concurrency: args.concurrency,
        max_cases: args.max_cases,
        max_reduction_rounds: args.max_reduction_rounds,
        run_mode: args.run_mode.map(Into::into),
        seed: args.seed,
        dedup_database_path: args.dedup_database_path.clone(),
        run_dir: Some(args.run_dir.clone()),
        replay_testcase_path: None,
    }
}

fn replay_run_overrides(args: &ReplayRunArgs) -> CliOverrides {
    CliOverrides {
        dedup_database_path: args.dedup_database_path.clone(),
        run_dir: Some(args.run_dir.clone()),
        replay_testcase_path: args.testcase_path.clone(),
        run_mode: args.run_mode.map(Into::into),
        ..CliOverrides::default()
    }
}

pub(crate) async fn run_diff_command(cfg: &DiffRunConfig, run_dir: PathBuf) -> Result<()> {
    let _timeout_guard = set_env_var(
        EXEC_TIMEOUT_ENV,
        &cfg.cores.execution_timeout_seconds.to_string(),
    );
    validate_diff_run_config(cfg).map_err(|err| CliError::new(err.to_string()))?;
    let experiment = cfg.as_experiment_config();
    run_diff_unified(&experiment, run_dir).await
}

pub(crate) async fn run_diff_spike_command(
    cfg: &DiffSpikeRunConfig,
    run_dir: PathBuf,
) -> Result<()> {
    let _timeout_guard = set_env_var(
        EXEC_TIMEOUT_ENV,
        &cfg.targets.execution_timeout_seconds.to_string(),
    );
    validate_diff_spike_run_config(cfg).map_err(|err| CliError::new(err.to_string()))?;
    let experiment = cfg.as_experiment_config();
    run_diff_spike_unified(&experiment, run_dir).await
}

pub(crate) async fn run_replay_command(cfg: &ReplayRunConfig, run_dir: PathBuf) -> Result<()> {
    let _timeout_guard = set_env_var(
        EXEC_TIMEOUT_ENV,
        &cfg.runtime.execution_timeout_seconds.to_string(),
    );
    validate_replay_run_config(cfg).map_err(|err| CliError::new(err.to_string()))?;
    let experiment = cfg.as_experiment_config();
    run_replay_unified(&experiment, run_dir).await
}

pub(crate) fn run_render_timeline_command(
    execution_output: PathBuf,
    output: PathBuf,
) -> Result<()> {
    run_render_timeline_mode(execution_output, output)
}

