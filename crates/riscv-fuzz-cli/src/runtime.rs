use std::env;
use std::error::Error as StdError;
use std::path::PathBuf;

use riscv_fuzz_config::{
    DiffRunConfig, DiffSpikeRunConfig, ExperimentConfig, ReplayRunConfig, RunKind,
    differential_route_for_run_mode, effective_differential_contract, validate_diff_run_config,
    validate_diff_spike_run_config, validate_replay_run_config,
};
use riscv_fuzz_diff::{DiffAnalysisSettings, DiffDedupSettings};

#[path = "cli_core_selection.rs"]
mod cli_core_selection;
#[path = "cli_main_impl/handlers_diff.rs"]
mod handlers_diff;
#[path = "cli_main_impl/handlers_visualize.rs"]
mod handlers_visualize;

pub(crate) use cli_core_selection::{format_rejected_cores, select_compatible_cores};
use handlers_diff::{run_diff_spike_unified, run_diff_unified, run_replay_unified};
use handlers_visualize::run_render_timeline_mode;

type Result<T> = std::result::Result<T, CliError>;

const EXEC_TIMEOUT_ENV: &str = "RISCV_FUZZ_EXEC_TIMEOUT_SECS";
const STREAM_EVENT_TIMEOUT_ENV: &str = "RISCV_FUZZ_STREAM_EVENT_TIMEOUT_SECS";
const STREAM_OVERALL_TIMEOUT_ENV: &str = "RISCV_FUZZ_STREAM_OVERALL_TIMEOUT_SECS";
const DEFAULT_DUT_STALL_TIMEOUT_SECS: &str = "600";
const DEFAULT_STREAM_OVERALL_TIMEOUT_SECS: &str = "86400";

#[derive(Debug)]
struct CliError {
    message: String,
    source: Option<Box<dyn StdError + Send + Sync>>,
}

impl CliError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            source: None,
        }
    }

    fn with_source<E>(message: impl Into<String>, source: E) -> Self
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
    fn context<M>(self, message: M) -> Result<T>
    where
        M: Into<String>;

    fn with_context<F, M>(self, f: F) -> Result<T>
    where
        F: FnOnce() -> M,
        M: Into<String>;
}

impl<T, E> ResultExt<T> for std::result::Result<T, E>
where
    E: StdError + Send + Sync + 'static,
{
    fn context<M>(self, message: M) -> Result<T>
    where
        M: Into<String>,
    {
        self.map_err(|err| CliError::with_source(message.into(), err))
    }

    fn with_context<F, M>(self, f: F) -> Result<T>
    where
        F: FnOnce() -> M,
        M: Into<String>,
    {
        self.map_err(|err| CliError::with_source(f().into(), err))
    }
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
        .unwrap_or_else(|| {
            differential_route_for_run_mode(riscv_fuzz_testcase_engine::DifferentialRunMode::Strict)
        });

    // Keep the public library runtime on the same route resolver as the
    // binary CLI. Portable generation narrows inputs to the deterministic
    // domain; provider outputs themselves remain the comparison evidence.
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

fn set_env_var_if_absent(key: &'static str, value: &str) -> Option<EnvVarGuard> {
    if env::var_os(key).is_some() {
        None
    } else {
        Some(set_env_var(key, value))
    }
}

fn install_stream_timeout_defaults() -> (Option<EnvVarGuard>, Option<EnvVarGuard>) {
    (
        set_env_var_if_absent(STREAM_EVENT_TIMEOUT_ENV, DEFAULT_DUT_STALL_TIMEOUT_SECS),
        set_env_var_if_absent(
            STREAM_OVERALL_TIMEOUT_ENV,
            DEFAULT_STREAM_OVERALL_TIMEOUT_SECS,
        ),
    )
}

async fn run_diff_command(cfg: &DiffRunConfig, run_dir: PathBuf) -> Result<()> {
    let _timeout_guard = set_env_var(
        EXEC_TIMEOUT_ENV,
        &cfg.cores.execution_timeout_seconds.to_string(),
    );
    let _stream_timeout_guards = install_stream_timeout_defaults();
    validate_diff_run_config(cfg).map_err(|err| CliError::new(err.to_string()))?;
    let experiment = cfg.as_experiment_config();
    run_diff_unified(&experiment, run_dir).await
}

async fn run_diff_spike_command(cfg: &DiffSpikeRunConfig, run_dir: PathBuf) -> Result<()> {
    let _timeout_guard = set_env_var(
        EXEC_TIMEOUT_ENV,
        &cfg.targets.execution_timeout_seconds.to_string(),
    );
    let _stream_timeout_guards = install_stream_timeout_defaults();
    validate_diff_spike_run_config(cfg).map_err(|err| CliError::new(err.to_string()))?;
    let experiment = cfg.as_experiment_config();
    run_diff_spike_unified(&experiment, run_dir).await
}

async fn run_replay_command(cfg: &ReplayRunConfig, run_dir: PathBuf) -> Result<()> {
    let _timeout_guard = set_env_var(
        EXEC_TIMEOUT_ENV,
        &cfg.runtime.execution_timeout_seconds.to_string(),
    );
    let _stream_timeout_guards = install_stream_timeout_defaults();
    validate_replay_run_config(cfg).map_err(|err| CliError::new(err.to_string()))?;
    let experiment = cfg.as_experiment_config();
    run_replay_unified(&experiment, run_dir).await
}

pub async fn run_diff(config: &DiffRunConfig, run_dir: PathBuf) -> std::result::Result<(), String> {
    run_diff_command(config, run_dir)
        .await
        .map_err(|error| error.to_string())
}

pub async fn run_diff_spike(
    config: &DiffSpikeRunConfig,
    run_dir: PathBuf,
) -> std::result::Result<(), String> {
    run_diff_spike_command(config, run_dir)
        .await
        .map_err(|error| error.to_string())
}

pub async fn run_replay(
    config: &ReplayRunConfig,
    run_dir: PathBuf,
) -> std::result::Result<(), String> {
    run_replay_command(config, run_dir)
        .await
        .map_err(|error| error.to_string())
}

pub fn render_timeline(
    execution_output: PathBuf,
    output: PathBuf,
) -> std::result::Result<(), String> {
    run_render_timeline_mode(execution_output, output).map_err(|error| error.to_string())
}
