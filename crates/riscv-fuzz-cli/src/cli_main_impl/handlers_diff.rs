use std::{
    env,
    fmt::Write as _,
    fs,
    io::{self, Write as IoWrite},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use log::{error, info, warn};
use riscv_fuzz_config::{ExperimentConfig, RunKind};
use riscv_fuzz_diff::{
    DiffAnalysisError, DiffAnalysisSettings, DiffCategory, DiffDedupSettings,
    retryable_generation_rejection_reason, run_diff_analysis,
    run_diff_analysis_with_replay_binding, run_diff_analysis_with_testcase,
};
use riscv_fuzz_plugin_api::ISABase;
use riscv_fuzz_plugin_manager::PluginManager;
use riscv_fuzz_testcase_engine::{GenerationError, testcase::GeneratedTestCase};
use riscv_fuzz_toolchain::write_string_file;
use serde::{Deserialize, Serialize};

#[path = "handlers_diff/exact_shared_coverage.rs"]
mod exact_shared_coverage;
#[path = "handlers_diff/replay_provenance.rs"]
mod replay_provenance;
use exact_shared_coverage::CoverageLedger;

use super::{
    CliError, Result, ResultExt, diff_settings_from_experiment_for, format_rejected_cores,
    select_compatible_cores,
};

macro_rules! bail {
    ($($arg:tt)*) => {
        return Err(CliError::new(format!($($arg)*)));
    };
}

const SPIKE_CORE_ID: &str = "spike";
const CORE_ENV_PREFIX: &str = "CX_RISCV_CORES_";
/// Pairing-level JSONL metadata for sampled testcase structures that were
/// rejected before provider execution.  It is intentionally a file rather
/// than a case directory so rejected seeds cannot consume the requested case
/// cardinality or confuse the strict artifact collector.
const GENERATION_REJECTIONS_FILE: &str = "generation_rejections.jsonl";
/// A bounded profile-level budget prevents a pathological generator/config
/// combination from retrying forever.  The runner's own per-seed validator is
/// already bounded; this second bound covers repeated rejected seeds while
/// still allowing ordinary broad multi-hart workloads to find five cases.
const GENERATION_REJECTION_BUDGET_PER_CASE: u64 = 64;
// A single case may consume several seeds while the bounded generation
// validator resamples a rejected random structure.  Reserve a disjoint seed
// window for every case so retries from case N can never reuse the initial or
// retry seed of case N+1.  The runner currently uses at most 16 attempts (and
// may restart that bounded window once for the optional generic-layout
// fallback), so this stride leaves ample room while retaining wrapping,
// reproducible u64 arithmetic.
const CASE_SEED_STRIDE: u64 = 1 << 20;

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum DiffSpikeSummaryStatus {
    Complete,
    Partial,
    Failed,
    Blocked,
}

impl DiffSpikeSummaryStatus {
    fn for_counts(requested: usize, completed: usize, blocked: usize, failed: usize) -> Self {
        if completed == requested {
            Self::Complete
        } else if completed > 0 {
            Self::Partial
        } else if failed > 0 {
            Self::Failed
        } else if blocked > 0 {
            Self::Blocked
        } else {
            Self::Failed
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Complete => "COMPLETE",
            Self::Partial => "PARTIAL",
            Self::Failed => "FAILED",
            Self::Blocked => "BLOCKED",
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum DiffSpikePairStatus {
    Completed,
    CapabilityGap,
    ExecutionFailed,
}

#[derive(Serialize)]
struct DiffSpikePairSummary {
    target: String,
    status: DiffSpikePairStatus,
    run_dir: String,
    detail: Option<String>,
}

#[derive(Serialize)]
struct DiffSpikeRunSummary {
    schema_version: u32,
    isa: String,
    status: DiffSpikeSummaryStatus,
    requested_pairs: usize,
    completed_pairs: usize,
    blocked_pairs: usize,
    failed_pairs: usize,
    pairs: Vec<DiffSpikePairSummary>,
}

fn persist_diff_spike_summary_and_check(
    run_dir: &Path,
    summary: &DiffSpikeRunSummary,
    first_failure: Option<&str>,
) -> Result<()> {
    let summary_path = run_dir.join("diff_spike_summary.json");
    let summary_json = serde_json::to_string_pretty(summary)
        .context("failed to serialize diff_spike pair summary")?;
    write_string_file(&summary_path, &summary_json).with_context(|| {
        format!(
            "failed to write diff_spike pair summary {}",
            summary_path.display()
        )
    })?;

    if summary.completed_pairs == 0 {
        if summary.failed_pairs > 0 {
            bail!(
                "all {} diff_spike pairings failed for ISA {} (status={}): first failure: {}; summary: {}",
                summary.failed_pairs,
                summary.isa,
                summary.status.as_str(),
                first_failure.unwrap_or("none"),
                summary_path.display()
            );
        }
        bail!(
            "no diff_spike pairings ran for ISA {} (status={}); check core compatibility; summary: {}",
            summary.isa,
            summary.status.as_str(),
            summary_path.display()
        );
    }
    if summary.status != DiffSpikeSummaryStatus::Complete {
        bail!(
            "partial diff_spike completion for ISA {} (status={}): {} completed, {} blocked, {} failed; summary: {}; first failure: {}",
            summary.isa,
            summary.status.as_str(),
            summary.completed_pairs,
            summary.blocked_pairs,
            summary.failed_pairs,
            summary_path.display(),
            first_failure.unwrap_or("none")
        );
    }
    Ok(())
}

/// Continue the exact-shared coverage sequence across the repeated sweep
/// layout used by the repository launchers.  A fresh `diff` invocation still
/// starts at slot zero, but `repeat_2/...`, `repeat_3/...`, ... consume the
/// next terminal-case window instead of silently regenerating the first five
/// families forever.  The offset is derived from the path rather than exposed
/// as a user-facing generation switch, and ordinary ad-hoc run directories
/// retain the historical zero offset.
fn initial_exact_shared_coverage_slot(run_dir: &Path, max_cases: Option<usize>) -> u64 {
    let Some(case_count) = max_cases else {
        return 0;
    };
    let repeat = run_dir.components().find_map(|component| {
        let name = component.as_os_str().to_str()?;
        let suffix = name.strip_prefix("repeat_")?;
        let value = suffix.parse::<u64>().ok()?;
        (value > 0).then_some(value)
    });
    repeat
        .unwrap_or(1)
        .saturating_sub(1)
        .saturating_mul(case_count as u64)
}

fn validate_replay_testcase(testcase_path: &Path, testcase: &GeneratedTestCase) -> Result<()> {
    if testcase.config.unaligned_access_required.is_none() {
        bail!(
            "testcase {} must include testcase_config.unaligned_access_required",
            testcase_path.display()
        );
    }
    testcase.validate_hart_layout().map_err(|error| {
        CliError::with_source(
            format!(
                "testcase {} has an invalid hart layout",
                testcase_path.display()
            ),
            error,
        )
    })
}

/// Resolve a replay route to direct provider-output comparison.
///
/// Replays use the testcase exactly as serialized. Legacy policy and oracle
/// settings do not filter its inputs or authorize provider-specific outcomes.
fn replay_analysis_contract(
    testcase: &GeneratedTestCase,
    _requested_mode: riscv_fuzz_testcase_engine::DifferentialRunMode,
) -> (
    riscv_fuzz_testcase_engine::DifferentialGenerationPolicy,
    riscv_fuzz_testcase_engine::DifferentialRunMode,
    Option<riscv_fuzz_testcase_engine::DifferentialComparisonOracle>,
    riscv_fuzz_testcase_engine::testcase::TestCaseConfig,
) {
    (
        riscv_fuzz_testcase_engine::DifferentialGenerationPolicy::General,
        riscv_fuzz_testcase_engine::DifferentialRunMode::Strict,
        None,
        testcase.config.clone(),
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StaleCoreArtifactWarning {
    env_var: String,
    configured_path: PathBuf,
    local_path: PathBuf,
}

fn workspace_local_core_artifact_dir() -> Option<PathBuf> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent()?.parent()?;
    let local_artifact_dir = workspace_root
        .parent()?
        .join("cx-riscv-cores")
        .join("artifacts");
    local_artifact_dir.is_dir().then_some(local_artifact_dir)
}

fn stale_core_artifact_warnings_for_bindings<I>(
    local_artifact_dir: &Path,
    bindings: I,
) -> io::Result<Vec<StaleCoreArtifactWarning>>
where
    I: IntoIterator<Item = (String, PathBuf)>,
{
    let mut warnings = Vec::new();
    for (env_var, configured_path) in bindings {
        let Some(file_name) = configured_path.file_name() else {
            continue;
        };
        let local_path = local_artifact_dir.join(file_name);
        if !configured_path.is_file() || !local_path.is_file() {
            continue;
        }

        let same_path = match (
            fs::canonicalize(&configured_path),
            fs::canonicalize(&local_path),
        ) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        };
        if same_path {
            continue;
        }

        let configured_modified = fs::metadata(&configured_path)?.modified()?;
        let local_modified = fs::metadata(&local_path)?.modified()?;
        if local_modified > configured_modified {
            warnings.push(StaleCoreArtifactWarning {
                env_var,
                configured_path,
                local_path,
            });
        }
    }

    warnings.sort_by(|lhs, rhs| lhs.env_var.cmp(&rhs.env_var));
    Ok(warnings)
}

fn warn_if_stale_core_artifacts_configured() {
    let Some(local_artifact_dir) = workspace_local_core_artifact_dir() else {
        return;
    };

    let bindings = env::vars_os().filter_map(|(key, value)| {
        let key = key.into_string().ok()?;
        if !key.starts_with(CORE_ENV_PREFIX) {
            return None;
        }
        if matches!(
            key.as_str(),
            "CX_RISCV_CORES_ROOT" | "CX_RISCV_CORES_ARTIFACT_DIR"
        ) {
            return None;
        }
        Some((key, PathBuf::from(value)))
    });

    let warnings = match stale_core_artifact_warnings_for_bindings(&local_artifact_dir, bindings) {
        Ok(warnings) => warnings,
        Err(err) => {
            warn!(
                "Failed to compare configured core artifacts with local wrappers under {}: {}",
                local_artifact_dir.display(),
                err
            );
            return;
        }
    };

    if warnings.is_empty() {
        return;
    }

    warn!(
        "Detected {} configured core wrapper binaries older than same-name files under {}. Stale wrappers can cause diff false positives.",
        warnings.len(),
        local_artifact_dir.display()
    );
    for warning in warnings.iter().take(8) {
        warn!(
            "{} -> {} | newer local wrapper: {}",
            warning.env_var,
            warning.configured_path.display(),
            warning.local_path.display()
        );
    }
    if warnings.len() > 8 {
        warn!(
            "... and {} more stale wrapper bindings. Refresh the core env vars before trusting diff results.",
            warnings.len() - 8
        );
    } else {
        warn!("Refresh the core env vars before trusting diff results.");
    }
}

/// Random-diff runner (validator R9 ensures `[runner.diff]` exists).
pub(super) async fn run_diff_unified(cfg: &ExperimentConfig, run_dir: PathBuf) -> Result<()> {
    warn_if_stale_core_artifacts_configured();

    let plugin_manager = PluginManager::global();
    let explicit_selection = !cfg.cores.selected.is_empty();
    let base_cores = if explicit_selection {
        PluginManager::normalize_impls(cfg.cores.selected.clone())
    } else {
        plugin_manager.supported_impls_for_isa(cfg.testcase_config.isa_base)
    };

    let settings = diff_settings_from_experiment_for(cfg, RunKind::Diff);
    let selected = select_compatible_cores(
        plugin_manager,
        &base_cores,
        &settings.testcase_config,
        settings.coverage_mode,
    );

    let max_cases = Some(cfg.diff_config().max_cases);
    let selection_blocked = (explicit_selection && !selected.rejected_cores.is_empty())
        || selected.compatible_cores.is_empty();
    let coverage = CoverageLedger::start(
        &run_dir,
        &settings,
        &base_cores,
        if selection_blocked {
            &[]
        } else {
            selected.compatible_cores.as_slice()
        },
        &selected.rejected_cores,
        max_cases,
    )?;
    if selection_blocked && let Some(coverage) = &coverage {
        coverage.blocked(
            "CAPABILITY_GAP",
            format_rejected_cores(&selected.rejected_cores),
        )?;
    }

    if explicit_selection && !selected.rejected_cores.is_empty() {
        bail!(
            "selected cores are incompatible with workload: {}",
            format_rejected_cores(&selected.rejected_cores)
        );
    }
    for (core_ref, reason) in &selected.rejected_cores {
        warn!("Skipping {core_ref}: {reason}");
    }
    if selected.compatible_cores.is_empty() {
        bail!(
            "no cores satisfy workload (hart_count={}, unaligned_access_required={:?}, coverage={:?})",
            settings.testcase_config.hart_count(),
            settings.testcase_config.unaligned_access_required,
            settings.coverage_mode
        );
    }
    run_diff_with_cores(
        selected.compatible_cores,
        settings,
        cfg.cores.concurrency,
        run_dir,
        max_cases,
        "diff",
        coverage,
    )
    .await
}

/// Diff-against-Spike runner (R9 ensures the subtable exists).
pub(super) async fn run_diff_spike_unified(cfg: &ExperimentConfig, run_dir: PathBuf) -> Result<()> {
    warn_if_stale_core_artifacts_configured();
    fs::create_dir_all(&run_dir)
        .with_context(|| format!("failed to create base run directory {}", run_dir.display()))?;

    let plugin_manager = PluginManager::global();
    let configured_isa = cfg.testcase_config.isa_base;

    let candidates: Vec<String> = if cfg.cores.selected.is_empty() {
        plugin_manager.registered_impls()
    } else {
        PluginManager::normalize_impls(cfg.cores.selected.clone())
    };
    let targets: Vec<String> = candidates
        .into_iter()
        .filter(|c| c != SPIKE_CORE_ID)
        .collect();
    if targets.is_empty() {
        bail!("diff_spike requires at least one non-Spike core in cores.selected");
    }

    let settings = diff_settings_from_experiment_for(cfg, RunKind::DiffSpike);
    let max_cases = Some(cfg.diff_spike_config().max_cases);

    let requested_pairs = targets.len();
    let mut executed_pairs = 0usize;
    let mut blocked_pairs = 0usize;
    let mut failed_pairs = Vec::new();
    let mut pair_summaries = Vec::with_capacity(requested_pairs);
    for target in targets {
        let pair_settings = DiffAnalysisSettings {
            testcase_config: settings.testcase_config.clone(),
            ..settings.clone()
        };
        let pair_run_dir = run_dir.join(format!(
            "spike_{}_{}",
            target.to_ascii_lowercase(),
            configured_isa.as_ref()
        ));
        let requested_pair =
            PluginManager::normalize_impls(vec![SPIKE_CORE_ID.to_string(), target.clone()]);
        let pair_selection = select_compatible_cores(
            plugin_manager,
            &requested_pair,
            &pair_settings.testcase_config,
            pair_settings.coverage_mode,
        );
        let selection_blocked = !pair_selection.rejected_cores.is_empty();
        let coverage = CoverageLedger::start(
            &pair_run_dir,
            &pair_settings,
            &requested_pair,
            if selection_blocked {
                &[]
            } else {
                pair_selection.compatible_cores.as_slice()
            },
            &pair_selection.rejected_cores,
            max_cases,
        )?;
        if !pair_selection.rejected_cores.is_empty() {
            let detail = format_rejected_cores(&pair_selection.rejected_cores);
            if let Some(coverage) = &coverage {
                coverage.blocked("CAPABILITY_GAP", detail.clone())?;
            }
            warn!("Skipping Spike vs {target}: {detail}");
            blocked_pairs += 1;
            pair_summaries.push(DiffSpikePairSummary {
                target,
                status: DiffSpikePairStatus::CapabilityGap,
                run_dir: pair_run_dir.display().to_string(),
                detail: Some(detail),
            });
            continue;
        }
        let label = format!("Spike vs {target} ({})", configured_isa);
        match run_diff_with_cores(
            pair_selection.compatible_cores,
            pair_settings,
            cfg.cores.concurrency,
            pair_run_dir.clone(),
            max_cases,
            &label,
            coverage,
        )
        .await
        {
            Ok(()) => {
                executed_pairs += 1;
                pair_summaries.push(DiffSpikePairSummary {
                    target,
                    status: DiffSpikePairStatus::Completed,
                    run_dir: pair_run_dir.display().to_string(),
                    detail: None,
                });
            }
            Err(err) => {
                let message = format!(
                    "diff analysis failed for Spike vs {target} ({}) in {}: {err}",
                    configured_isa,
                    pair_run_dir.display()
                );
                error!("{message}");
                failed_pairs.push(message.clone());
                pair_summaries.push(DiffSpikePairSummary {
                    target,
                    status: DiffSpikePairStatus::ExecutionFailed,
                    run_dir: pair_run_dir.display().to_string(),
                    detail: Some(message),
                });
            }
        }
    }

    let status = DiffSpikeSummaryStatus::for_counts(
        requested_pairs,
        executed_pairs,
        blocked_pairs,
        failed_pairs.len(),
    );
    let summary = DiffSpikeRunSummary {
        schema_version: 1,
        isa: configured_isa.to_string(),
        status,
        requested_pairs,
        completed_pairs: executed_pairs,
        blocked_pairs,
        failed_pairs: failed_pairs.len(),
        pairs: pair_summaries,
    };
    persist_diff_spike_summary_and_check(
        &run_dir,
        &summary,
        failed_pairs.first().map(String::as_str),
    )?;
    info!(
        "Completed {executed_pairs} Spike diff pairings; artifacts under {}",
        run_dir.display()
    );
    Ok(())
}

/// Replay runner. Loads the testcase JSON, then drives the diff pipeline
/// against whichever cores the testcase itself references.
pub(super) async fn run_replay_unified(cfg: &ExperimentConfig, run_dir: PathBuf) -> Result<()> {
    warn_if_stale_core_artifacts_configured();
    let replay = cfg
        .runner
        .replay
        .as_ref()
        .expect("validator R9 ensures replay subtable is present");

    let testcase_path = replay.testcase_path.clone();
    let testcase_bytes = match fs::read(&testcase_path) {
        Ok(bytes) => bytes,
        Err(error) => {
            let context = format!(
                "failed to open testcase definition {}: {error}",
                testcase_path.display()
            );
            record_replay_preflight_failure_best_effort(
                &run_dir,
                &testcase_path,
                "read_testcase_bytes",
                None,
                &context,
            );
            return Err(CliError::with_source(
                format!("failed to open testcase definition {}", testcase_path.display()),
                error,
            ));
        }
    };
    let testcase: GeneratedTestCase = match serde_json::from_slice(&testcase_bytes) {
        Ok(testcase) => testcase,
        Err(error) => {
            let context = format!(
                "failed to parse testcase {}: {error}",
                testcase_path.display()
            );
            record_replay_preflight_failure_best_effort(
                &run_dir,
                &testcase_path,
                "parse_testcase_json",
                Some(&testcase_bytes),
                &context,
            );
            return Err(CliError::with_source(
                format!("failed to parse testcase {}", testcase_path.display()),
                error,
            ));
        }
    };

    if let Err(error) = validate_replay_testcase(&testcase_path, &testcase) {
        let context = format!(
            "replay testcase validation failed for {}: {error}",
            testcase_path.display()
        );
        record_replay_preflight_failure_best_effort(
            &run_dir,
            &testcase_path,
            "validate_replay_testcase",
            Some(&testcase_bytes),
            &context,
        );
        return Err(error);
    }
    let replay_binding = match replay_provenance::persist(
        &run_dir,
        &testcase_path,
        &testcase_bytes,
        &testcase,
    ) {
        Ok(binding) => binding,
        Err(error) => {
            record_replay_preflight_failure_best_effort(
                &run_dir,
                &testcase_path,
                "bind_generation_identity",
                Some(&testcase_bytes),
                &error,
            );
            return Err(CliError::new(format!(
                "failed to persist exact replay input provenance for {}: {error}",
                testcase_path.display()
            )));
        }
    };

    let cores = replay_binding
        .as_ref()
        .map(|binding| binding.required_provider_ids.clone())
        .unwrap_or_else(|| testcase.impl_refs());
    if cores.is_empty() {
        let reason = format!(
            "testcase {} does not reference any cores",
            testcase_path.display()
        );
        record_replay_preflight_failure_best_effort(
            &run_dir,
            &testcase_path,
            "resolve_replay_provider_ids",
            Some(&testcase_bytes),
            &reason,
        );
        bail!(
            "testcase {} does not reference any cores",
            testcase_path.display()
        );
    }

    let plugin_manager = PluginManager::global();
    let core_ids = PluginManager::normalize_impls(cores);
    // Replay settings contribute runtime knobs; the workload comes entirely
    // from testcase JSON. Legacy route/oracle settings do not alter its
    // generation or comparison behavior.
    let (generation_policy, run_mode, comparison_oracle, replay_config) =
        replay_analysis_contract(&testcase, replay.run_mode);
    let replay_settings = DiffAnalysisSettings {
        testcase_config: replay_config,
        generation_policy,
        run_mode,
        comparison_oracle,
        coverage_mode: cfg.reporting.coverage_collection,
        execution_timeout_seconds: cfg.cores.execution_timeout_seconds,
        max_reduction_rounds: None,
        history_dependent_diff_test_threshold: None,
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
    };
    let diff_config = replay_settings.with_run_root(run_dir.clone());

    let selected = select_compatible_cores(
        plugin_manager,
        &core_ids,
        &diff_config.testcase_config,
        diff_config.coverage_mode,
    );
    if !selected.rejected_cores.is_empty() {
        let reason = format!(
            "testcase {} references incompatible cores: {}",
            testcase_path.display(),
            format_rejected_cores(&selected.rejected_cores)
        );
        record_replay_preflight_failure_best_effort(
            &run_dir,
            &testcase_path,
            "select_compatible_replay_cores",
            Some(&testcase_bytes),
            &reason,
        );
        bail!(
            "testcase {} references incompatible cores: {}",
            testcase_path.display(),
            format_rejected_cores(&selected.rejected_cores)
        );
    }
    if selected.compatible_cores.is_empty() {
        let reason = format!(
            "testcase {} has no compatible cores after applying experiment config",
            testcase_path.display()
        );
        record_replay_preflight_failure_best_effort(
            &run_dir,
            &testcase_path,
            "select_compatible_replay_cores",
            Some(&testcase_bytes),
            &reason,
        );
        bail!(
            "testcase {} has no compatible cores after applying experiment config",
            testcase_path.display()
        );
    }

    let replay_result = if let Some(binding) = replay_binding {
        run_diff_analysis_with_replay_binding(
            &selected.compatible_cores,
            diff_config,
            testcase,
            binding,
        )
        .await
    } else {
        run_diff_analysis_with_testcase(&selected.compatible_cores, diff_config, testcase).await
    };
    match replay_result {
        Ok(_) => persist_execution_trace_archive_root_index(&run_dir)?,
        Err(err) => {
            if let Err(artifact_error) = write_diff_analysis_failure_report(&run_dir, 0, &err) {
                warn!(
                    "failed to write replay failure artifacts in {}: {}",
                    run_dir.display(),
                    artifact_error
                );
            }
            return Err(CliError::new(format!(
                "diff analysis failed when replaying testcase {}: {err}",
                testcase_path.display()
            )));
        }
    }

    info!(
        "Replayed diff testcase {}; artifacts written to {}",
        testcase_path.display(),
        run_dir.display()
    );
    Ok(())
}

/// Persist a terminal context when replay is rejected before the diff runner
/// starts.  In particular, a stale or mismatched sibling generation bundle
/// must leave enough exact input identity evidence to explain why the saved
/// testcase was not executed.
fn record_replay_preflight_failure_best_effort(
    run_root: &Path,
    testcase_path: &Path,
    stage: &'static str,
    testcase_bytes: Option<&[u8]>,
    reason: &str,
) {
    if let Err(artifact_error) = write_replay_preflight_failure_report(
        run_root,
        testcase_path,
        stage,
        testcase_bytes,
        reason,
    ) {
        warn!(
            "failed to write replay preflight failure artifacts in {}: {}",
            run_root.display(),
            artifact_error
        );
    }
}

fn write_replay_preflight_failure_report(
    run_root: &Path,
    testcase_path: &Path,
    stage: &'static str,
    testcase_bytes: Option<&[u8]>,
    reason: &str,
) -> Result<()> {
    fs::create_dir_all(run_root).with_context(|| {
        format!("failed to create replay run directory {}", run_root.display())
    })?;
    let replay_input_dir = run_root.join("replay_input");
    let raw_testcase_archive = replay_input_dir.join("testcase.json");
    let (raw_identity, raw_archive_status, raw_archive_error) = match testcase_bytes {
        Some(bytes) => {
            let identity = serde_json::json!({
                "size_bytes": bytes.len(),
                "fingerprint_algorithm": "fnv1a64_over_exact_file_bytes",
                "fingerprint": stable_failure_artifact_fingerprint(bytes),
            });
            let archive_result = fs::create_dir_all(&replay_input_dir)
                .and_then(|()| fs::write(&raw_testcase_archive, bytes));
            match archive_result {
                Ok(()) => (Some(identity), "archived", None),
                Err(error) => (Some(identity), "archive_failed", Some(error.to_string())),
            }
        }
        None => (None, "source_unreadable", None),
    };
    let provenance_path = run_root
        .join("replay_input")
        .join("replay_input_provenance.json");
    let provenance = fs::read(&provenance_path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok());
    let record = serde_json::json!({
        "schema_version": 1,
        "report_type": "replay_preflight_failure",
        "stage": stage,
        "status": "rejected_before_provider_execution",
        "source_testcase_path": testcase_path,
        "raw_testcase_identity": raw_identity,
        "raw_testcase_archive_path": raw_testcase_archive,
        "raw_testcase_archive_status": raw_archive_status,
        "raw_testcase_archive_error": raw_archive_error,
        "provenance_path": provenance_path,
        "provenance": provenance,
        "reason": reason,
    });
    let record_path = run_root.join("replay_preflight_failure.json");
    write_string_file(
        &record_path,
        serde_json::to_string_pretty(&record).context("serialize replay preflight failure")?,
    )
    .with_context(|| format!("failed to write {}", record_path.display()))?;
    let markdown = format!(
        "# Replay Preflight Failed\n\n- Stage: `{}`\n- Status: rejected before provider execution\n- Source testcase: `{}`\n- Raw testcase archive: [testcase.json](<replay_input/testcase.json>) (`{}`)\n- Replay provenance: [replay_input_provenance.json](<replay_input/replay_input_provenance.json>)\n- Structured failure context: [replay_preflight_failure.json](<replay_preflight_failure.json>)\n\n```text\n{}\n```\n",
        stage,
        testcase_path.display(),
        raw_archive_status,
        reason,
    );
    write_string_file(&run_root.join("replay_preflight_failure.md"), markdown)
        .context("failed to write replay preflight failure summary")?;
    persist_execution_trace_archive_root_index(run_root)?;
    persist_diff_failure_artifact_index(run_root)?;
    Ok(())
}

async fn run_diff_with_cores(
    core_ids: Vec<String>,
    settings: DiffAnalysisSettings,
    concurrency: usize,
    run_dir: PathBuf,
    max_cases: Option<usize>,
    label: &str,
    coverage: Option<Arc<CoverageLedger>>,
) -> Result<()> {
    if concurrency == 0 {
        bail!("cores.concurrency must be greater than zero");
    }
    if matches!(max_cases, Some(0)) {
        info!("No diff-analysis cases requested for {label}; exiting.");
        return Ok(());
    }
    fs::create_dir_all(&run_dir)
        .with_context(|| format!("failed to create base run directory {}", run_dir.display()))?;
    if core_ids.is_empty() {
        bail!("diff-analysis requires at least one core to execute");
    }
    let case_worker_count =
        case_worker_count_for_core_budget(concurrency, core_ids.len(), max_cases)?;

    if let Err(err) = riscv_fuzz_testcase_engine::impls::extensions_for_config(
        &core_ids,
        &settings.testcase_config,
    ) {
        let msg = format!("workload configuration invalid for selected cores: {err}");
        if let Some(coverage) = &coverage {
            coverage.blocked("CONFIGURATION_REJECTED", msg.clone())?;
        }
        return Err(match err {
            GenerationError::RequestedFloatUnsupported { .. }
            | GenerationError::RequestedDoubleUnsupported { .. }
            | GenerationError::RequestedFloatToggleUnsupported { .. }
            | GenerationError::InvalidMemAccessOffset { .. }
            | GenerationError::InsufficientIntegerHelperRegisters { .. }
            | GenerationError::MemRangeNotFound { .. }
            | GenerationError::MemoryAddressOutOfRange { .. } => CliError::new(msg),
            other => CliError::with_source(msg, other),
        });
    }

    let initial_coverage_slot = initial_exact_shared_coverage_slot(&run_dir, max_cases);
    let shared_settings = Arc::new(settings);
    let shared_cores = Arc::new(core_ids);
    // `attempt_counter` names every generation attempt.  A rejected random
    // seed consumes an attempt index (so its retry seed window remains
    // disjoint), while its worker keeps the same terminal-case reservation.
    let attempt_counter = Arc::new(AtomicU64::new(0));
    // Coverage slots name terminal generated cases, rather than generation
    // attempts.  Keeping this counter separate from `attempt_counter` means
    // a rejected seed can be retried without creating a gap in the
    // deterministic exact-shared family rotation.  Repeated sweep roots
    // continue the sequence by terminal-case window; ordinary run roots use
    // zero so a standalone invocation remains reproducible.
    let coverage_slot_counter = Arc::new(AtomicU64::new(initial_coverage_slot));
    let case_slots = Arc::new(AtomicU64::new(0));
    let completed_cases = Arc::new(AtomicU64::new(0));
    let generation_rejections = Arc::new(AtomicU64::new(0));
    let generation_rejection_log = Arc::new(Mutex::new(()));
    let max_cases_limit = max_cases.map(|v| v as u64);

    info!(
        "Starting diff-analysis runner ({label}) with core concurrency budget {concurrency}, {} case worker(s), {} core(s) per case in {}",
        case_worker_count,
        shared_cores.len(),
        run_dir.display()
    );

    let running = Arc::new(AtomicBool::new(true));
    let mut handles = tokio::task::JoinSet::new();
    for worker_id in 0..case_worker_count {
        let worker_cores = Arc::clone(&shared_cores);
        let worker_settings = Arc::clone(&shared_settings);
        let worker_base_dir = run_dir.clone();
        let worker_attempt_counter = Arc::clone(&attempt_counter);
        let worker_coverage_slot_counter = Arc::clone(&coverage_slot_counter);
        let worker_case_slots = Arc::clone(&case_slots);
        let worker_completed_cases = Arc::clone(&completed_cases);
        let worker_generation_rejections = Arc::clone(&generation_rejections);
        let worker_generation_rejection_log = Arc::clone(&generation_rejection_log);
        let worker_coverage = coverage.clone();
        let worker_flag = Arc::clone(&running);

        handles.spawn(async move {
            diff_worker_loop(
                worker_id,
                worker_cores,
                worker_settings,
                worker_base_dir,
                worker_attempt_counter,
                worker_coverage_slot_counter,
                worker_case_slots,
                worker_completed_cases,
                worker_generation_rejections,
                worker_generation_rejection_log,
                worker_flag,
                max_cases_limit,
                worker_coverage,
            )
            .await
        });
    }

    let mut first_error: Option<CliError> = None;
    let mut total_successes = 0usize;
    let mut total_failures = 0usize;
    let mut total_evidence_reductions = 0usize;
    let mut first_case_failure: Option<String> = None;
    // Observe a failed worker immediately, even when an earlier worker is
    // waiting for the failed worker's terminal quota reservation.
    while let Some(result) = handles.join_next().await {
        match result {
            Ok(Ok(stats)) => {
                total_successes += stats.successes;
                total_failures += stats.failures;
                total_evidence_reductions += stats.evidence_reductions;
                if first_case_failure.is_none() {
                    first_case_failure = stats.first_failure;
                }
            }
            Ok(Err(err)) => {
                running.store(false, Ordering::SeqCst);
                if first_error.is_none() {
                    first_error = Some(err);
                }
            }
            Err(err) => {
                running.store(false, Ordering::SeqCst);
                if first_error.is_none() {
                    first_error = Some(CliError::new(format!(
                        "diff analysis worker task failed: {err}"
                    )));
                }
            }
        }
    }

    if let Some(err) = first_error {
        Err(err)
    } else {
        aggregate_profile_outcomes(
            label,
            total_successes,
            total_failures,
            total_evidence_reductions,
            first_case_failure,
        )
    }
}

/// Profile-level exit decision from per-case outcomes.
///
/// Exit 0 (Ok) iff every case reached a valid analysis outcome: either a PASS
/// (diff analysis completed, no divergences) or an evidence-producing REDUC
/// (a reduction-budget outcome that still left a divergence report behind).
/// Exit 1 (Err) iff any case is a genuine failure: EXECUTION_FAILURE,
/// INITIALIZATION_MISMATCH, TIMEOUT_FAILURE, TESTCASE_GENERATION_FAILURE, any
/// other non-REDUC failure category, or a REDUC that produced no evidence report.
fn aggregate_profile_outcomes(
    label: &str,
    total_successes: usize,
    total_failures: usize,
    total_evidence_reductions: usize,
    first_case_failure: Option<String>,
) -> Result<()> {
    let genuine_failures = total_failures.saturating_sub(total_evidence_reductions);
    if genuine_failures == 0 {
        if total_evidence_reductions > 0 {
            warn!(
                "{total_evidence_reductions} diff-analysis case(s) hit the reduction budget but produced evidence for {label}; profile treated as passed."
            );
        }
        info!("All diff-analysis workers ({label}) exited cleanly.");
        return Ok(());
    }
    let failure = first_case_failure
        .map(|message| format!(" First failure: {message}"))
        .unwrap_or_default();
    Err(CliError::new(format!(
        "{genuine_failures} of {} diff-analysis case(s) failed for {label} \
         ({} total failure(s), of which {total_evidence_reductions} hit the reduction budget but produced evidence).{failure}",
        total_successes + total_failures,
        total_failures,
    )))
}

/// Whether a reduction-budget failure counts as evidence-producing for profile
/// aggregation. A case that hit its reduction round/wall-clock budget is a valid
/// (non-failing) profile outcome only when it left behind a concrete divergence
/// report — report_01_write_diff.json or report_01_exception_removal.json under
/// pass_000 with a non-empty `differences` array. A silent reduction — budget hit
/// with no divergence report — is still a genuine failure.
fn reduction_evidence_present(run_root: &Path) -> bool {
    let pass_dir = run_root.join("pass_000");
    for filename in [
        "report_01_write_diff.json",
        "report_01_exception_removal.json",
    ] {
        let path = pass_dir.join(filename);
        let Ok(contents) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(report) = serde_json::from_str::<serde_json::Value>(&contents) else {
            continue;
        };
        let differences = report.get("differences").and_then(|value| value.as_array());
        if differences.map_or(false, |list| !list.is_empty()) {
            return true;
        }
    }
    false
}

/// A case is a benign reduction (profile still exits 0) only when its diff category
/// is a reduction-budget outcome AND an evidence report is present. All other
/// failure categories are genuine failures regardless of any reports present.
fn is_benign_reduction(diff_category: DiffCategory, evidence_present: bool) -> bool {
    matches!(
        diff_category,
        DiffCategory::ReductionLimitReached | DiffCategory::ReductionWallClockExceeded
    ) && evidence_present
}

fn case_worker_count_for_core_budget(
    core_concurrency: usize,
    cores_per_case: usize,
    max_cases: Option<usize>,
) -> Result<usize> {
    if core_concurrency == 0 {
        bail!("cores.concurrency must be greater than zero");
    }
    if cores_per_case == 0 {
        bail!("diff-analysis requires at least one core to execute");
    }
    if core_concurrency < cores_per_case {
        bail!(
            "cores.concurrency ({core_concurrency}) must be at least the number of cores needed by one diff case ({cores_per_case})"
        );
    }

    let by_core_budget = core_concurrency / cores_per_case;
    let by_case_limit = max_cases.unwrap_or(usize::MAX);
    Ok(by_core_budget.min(by_case_limit).max(1))
}

#[derive(Debug, Default)]
struct DiffWorkerStats {
    successes: usize,
    failures: usize,
    /// Failures whose diff category is a reduction-budget outcome AND which left an
    /// evidence report behind. They still count toward `failures` for bookkeeping
    /// but are not genuine failures for profile exit-code aggregation.
    evidence_reductions: usize,
    first_failure: Option<String>,
}

/// A generation rejection is kept as one compact JSONL record at the pairing
/// level.  It has no provider output and therefore must not look like a
/// testcase directory to the sweep auditors, but its seed and typed reason are
/// still needed to reproduce and explain the sampling decision.
#[derive(Debug, Serialize, Deserialize)]
struct GenerationRejectionRecord {
    schema_version: u32,
    worker_id: usize,
    attempt_index: u64,
    #[serde(default)]
    coverage_slot: Option<u64>,
    seed: Option<u64>,
    reason: String,
    error: String,
}

fn retryable_generation_rejection_reason_from_diff_error(
    error: &DiffAnalysisError,
) -> Option<&'static str> {
    match error {
        DiffAnalysisError::TestcaseGeneration(error) => {
            retryable_generation_rejection_reason(error)
        }
        _ => None,
    }
}

fn append_generation_rejection(
    base_run_dir: &Path,
    file_lock: &Mutex<()>,
    record: &GenerationRejectionRecord,
) -> Result<()> {
    let _guard = file_lock.lock().map_err(|error| {
        CliError::new(format!("generation rejection log lock poisoned: {error}"))
    })?;
    let line = serde_json::to_string(record).context("serialize generation rejection record")?;
    let path = base_run_dir.join(GENERATION_REJECTIONS_FILE);
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .with_context(|| format!("failed to open generation rejection log {}", path.display()))?;
    file.write_all(line.as_bytes())
        .and_then(|_| file.write_all(b"\n"))
        .with_context(|| {
            format!(
                "failed to append generation rejection log {}",
                path.display()
            )
        })?;
    Ok(())
}

/// Reserve one requested terminal-case slot.  Workers may briefly have all
/// slots in flight while another worker is still resolving a generation
/// attempt; yielding in that state avoids both oversubscription and a false
/// early shutdown. A retry keeps its reservation so another worker cannot
/// replace its pending coverage slot with a slot outside the planned window.
async fn reserve_case_slot(
    case_slots: &AtomicU64,
    completed_cases: &AtomicU64,
    max_cases: Option<u64>,
    retrying_pending_slot: bool,
    running: &AtomicBool,
) -> Option<()> {
    if !running.load(Ordering::SeqCst) {
        return None;
    }
    if retrying_pending_slot {
        return Some(());
    }
    let Some(limit) = max_cases else {
        case_slots.fetch_add(1, Ordering::SeqCst);
        return Some(());
    };
    loop {
        if !running.load(Ordering::SeqCst) || completed_cases.load(Ordering::SeqCst) >= limit {
            return None;
        }
        match case_slots.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |current| {
            (current < limit).then_some(current + 1)
        }) {
            Ok(_) => return Some(()),
            Err(_) => {
                // Every currently claimed slot is either executing a provider
                // or waiting for generation.  Let those workers finish and
                // reach a terminal outcome before trying again.
                tokio::task::yield_now().await;
            }
        }
    }
}

fn coverage_slot_for_attempt(
    coverage_slot_counter: &AtomicU64,
    pending_coverage_slot: &mut Option<u64>,
) -> u64 {
    if let Some(slot) = *pending_coverage_slot {
        return slot;
    }
    let slot = coverage_slot_counter.fetch_add(1, Ordering::SeqCst);
    *pending_coverage_slot = Some(slot);
    slot
}

async fn diff_worker_loop(
    worker_id: usize,
    core_ids: Arc<Vec<String>>,
    settings: Arc<DiffAnalysisSettings>,
    base_run_dir: PathBuf,
    attempt_counter: Arc<AtomicU64>,
    coverage_slot_counter: Arc<AtomicU64>,
    case_slots: Arc<AtomicU64>,
    completed_cases: Arc<AtomicU64>,
    generation_rejections: Arc<AtomicU64>,
    generation_rejection_log: Arc<Mutex<()>>,
    running: Arc<AtomicBool>,
    max_cases: Option<u64>,
    coverage: Option<Arc<CoverageLedger>>,
) -> Result<DiffWorkerStats> {
    let mut stats = DiffWorkerStats::default();
    // A retryable generation rejection retains both its reservation and the
    // coverage slot so the replacement seed exercises the same
    // scenario and parameter bucket.  The slot is cleared only after a
    // terminal outcome.
    let mut pending_coverage_slot = None;
    let mut pending_slot_retry_index = 0_u64;
    while running.load(Ordering::SeqCst) {
        // Reserve a terminal case slot before allocating an attempt.  A
        // retryable generation rejection retains this slot. This lets `max_cases` count
        // executable/analysable outcomes while preventing concurrent workers
        // from overshooting the quota.
        let Some(()) = reserve_case_slot(
            &case_slots,
            &completed_cases,
            max_cases,
            pending_coverage_slot.is_some(),
            &running,
        )
        .await
        else {
            running.store(false, Ordering::SeqCst);
            break;
        };
        let (run_root, case_index) = next_case_directory(
            &base_run_dir,
            settings.testcase_config.isa_base,
            &attempt_counter,
            worker_id,
        )?;
        let coverage_slot =
            coverage_slot_for_attempt(&coverage_slot_counter, &mut pending_coverage_slot);

        // A configured base seed is a reproducibility anchor, not a request to
        // repeat the identical testcase five times. Derive one deterministic
        // seed per coverage slot so concurrent worker scheduling cannot change
        // which input exercises a slot. Retryable rejections stay in that slot
        // and advance within its seed window. Configurations without a seed
        // retain the historical entropy-seeded behavior.
        let mut case_settings = (*settings).clone();
        // Keep scenario and parameter coverage tied to the reserved case
        // slot, independently of retry seeds.  This is runner bookkeeping;
        // it never enters testcase JSON or becomes a CLI switch.
        case_settings.generation_coverage_slot = Some(coverage_slot);
        if let Some(base_seed) = case_settings.testcase_config.seed {
            case_settings.testcase_config.seed = Some(coverage_case_seed(
                base_seed,
                coverage_slot,
                pending_slot_retry_index,
            ));
        }
        let diff_config = case_settings.with_run_root(run_root.clone());
        let record_coverage = |event,
                               result: Option<&riscv_fuzz_diff::DiffAnalysisResult>,
                               error: Option<&DiffAnalysisError>|
         -> Result<()> {
            if let Some(coverage) = &coverage {
                coverage.attempt(
                    event,
                    coverage_slot,
                    case_index,
                    worker_id,
                    case_settings.testcase_config.seed,
                    &run_root,
                    result,
                    error,
                )?;
            }
            Ok(())
        };
        record_coverage("attempt_started", None, None)?;

        info!(
            "[worker {:02}] starting diff analysis in {}",
            worker_id,
            run_root.display()
        );

        match run_diff_analysis(core_ids.as_ref(), diff_config).await {
            Ok(result) => {
                persist_execution_trace_archive_root_index(&run_root)?;
                record_coverage("terminal", Some(&result), None)?;
                pending_coverage_slot = None;
                pending_slot_retry_index = 0;
                stats.successes += 1;
                info!(
                    "[worker {:02}] completed diff analysis: {} exception rounds, {} write rounds; output at {}",
                    worker_id,
                    result.exception_removal_rounds,
                    result.write_removal_rounds,
                    result.output_root.display()
                );
                let completed = completed_cases.fetch_add(1, Ordering::SeqCst) + 1;
                if max_cases.is_some_and(|limit| completed >= limit) {
                    running.store(false, Ordering::SeqCst);
                }
            }
            Err(err) => {
                if let Some(reason) = retryable_generation_rejection_reason_from_diff_error(&err) {
                    let rejection_number = generation_rejections.fetch_add(1, Ordering::SeqCst) + 1;
                    let budget = max_cases
                        .map(|limit| limit.saturating_mul(GENERATION_REJECTION_BUDGET_PER_CASE));
                    let record = GenerationRejectionRecord {
                        schema_version: 1,
                        worker_id,
                        attempt_index: case_index,
                        coverage_slot: Some(coverage_slot),
                        seed: case_settings.testcase_config.seed,
                        reason: reason.to_string(),
                        error: err.to_string(),
                    };
                    append_generation_rejection(&base_run_dir, &generation_rejection_log, &record)?;
                    record_coverage("generation_rejected", None, Some(&err))?;

                    if budget.is_some_and(|limit| rejection_number > limit) {
                        record_coverage("terminal", None, Some(&err))?;
                        // A retryable class that remains impossible after a
                        // profile-level budget is a real generation failure.
                        // Keep the rejected input's metadata, retain this
                        // attempt directory as the terminal case, and let the
                        // normal failure report make the profile fail closed.
                        fs::create_dir_all(&run_root).with_context(|| {
                            format!(
                                "failed to create diff-analysis directory {}",
                                run_root.display()
                            )
                        })?;
                        stats.failures += 1;
                        pending_coverage_slot = None;
                        pending_slot_retry_index = 0;
                        completed_cases.fetch_add(1, Ordering::SeqCst);
                        if stats.first_failure.is_none() {
                            stats.first_failure = Some(format!("{err}"));
                        }
                        error!(
                            "[worker {:02}] generation rejection budget exhausted in {}: {err}",
                            worker_id,
                            run_root.display()
                        );
                        write_diff_analysis_failure_report(&run_root, worker_id, &err)?;
                        if max_cases
                            .is_some_and(|limit| completed_cases.load(Ordering::SeqCst) >= limit)
                        {
                            running.store(false, Ordering::SeqCst);
                        }
                        continue;
                    }

                    // The generation runner has already bounded the retries
                    // for this seed.  Remove the empty attempt directory and
                    // retain the reserved terminal slot so a fresh seed can
                    // fill the same requested case without quota theft.
                    if let Err(cleanup_error) = fs::remove_dir_all(&run_root) {
                        if cleanup_error.kind() != io::ErrorKind::NotFound {
                            return Err(CliError::with_source(
                                format!(
                                    "failed to remove rejected testcase directory {}",
                                    run_root.display()
                                ),
                                cleanup_error,
                            ));
                        }
                    }
                    info!(
                        "[worker {:02}] discarded rejected testcase seed {:?} ({reason}); retrying requested case",
                        worker_id, case_settings.testcase_config.seed,
                    );
                    pending_slot_retry_index = pending_slot_retry_index.saturating_add(1);
                    continue;
                }

                record_coverage("terminal", None, Some(&err))?;
                pending_coverage_slot = None;
                pending_slot_retry_index = 0;
                stats.failures += 1;
                let completed = completed_cases.fetch_add(1, Ordering::SeqCst) + 1;
                if max_cases.is_some_and(|limit| completed >= limit) {
                    running.store(false, Ordering::SeqCst);
                }
                // Generation failures are returned before the diff runner
                // creates its run root.  Materialize it here so a genuine
                // non-retryable generation/configuration error receives the
                // same terminal failure artifact as provider failures.
                fs::create_dir_all(&run_root).with_context(|| {
                    format!(
                        "failed to create diff-analysis directory {}",
                        run_root.display()
                    )
                })?;
                if is_benign_reduction(err.diff_category(), reduction_evidence_present(&run_root)) {
                    stats.evidence_reductions += 1;
                    info!(
                        "[worker {:02}] diff analysis hit the reduction budget in {} but produced evidence; treated as passed for the profile",
                        worker_id,
                        run_root.display()
                    );
                } else if stats.first_failure.is_none() {
                    stats.first_failure = Some(format!("{err}"));
                }
                error!(
                    "[worker {:02}] diff analysis failed in {}: {err}",
                    worker_id,
                    run_root.display()
                );
                if let Err(report_err) =
                    write_diff_analysis_failure_report(&run_root, worker_id, &err)
                {
                    error!(
                        "[worker {:02}] failed to write diff-analysis failure report in {}: {}",
                        worker_id,
                        run_root.display(),
                        report_err
                    );
                }
                continue;
            }
        }

        if !running.load(Ordering::SeqCst) {
            break;
        }
    }

    info!("[worker {:02}] shutting down", worker_id);
    Ok(stats)
}

fn write_diff_analysis_failure_report(
    run_root: &Path,
    worker_id: usize,
    error: &DiffAnalysisError,
) -> Result<()> {
    persist_execution_trace_archive_root_index(run_root)?;
    let report_path = run_root.join("diff_analysis_failure.md");
    let record_path = run_root.join("diff_analysis_failure.json");
    let diff_category = error.diff_category().to_string();
    let timeout_kind = error.timeout_kind().map(|kind| kind.to_string());
    let artifact_links = diff_failure_artifact_links(run_root)?;

    let mut content = String::new();
    writeln!(
        &mut content,
        "# Diff Analysis Run Failed\n\n- Worker ID: {:02}\n- Diff Category: {}\n- Error: {}\n",
        worker_id, diff_category, error
    )
    .unwrap();
    if let Some(timeout_kind) = &timeout_kind {
        writeln!(&mut content, "- Timeout Kind: {}\n", timeout_kind).unwrap();
    }
    writeln!(&mut content, "## Replay artifacts\n").unwrap();
    write_failure_artifact_group_markdown(
        &mut content,
        "Archived replay inputs and identity evidence",
        &artifact_links.replay_inputs,
    );
    write_failure_artifact_group_markdown(
        &mut content,
        "Generation bundle",
        &artifact_links.generation_bundle,
    );
    write_failure_artifact_group_markdown(
        &mut content,
        "Final manifests and ELF verification",
        &artifact_links.manifests,
    );
    write_failure_artifact_group_markdown(
        &mut content,
        "Hart source manifests",
        &artifact_links.hart_sources,
    );
    write_failure_artifact_group_markdown(
        &mut content,
        "Trace artifacts",
        &artifact_links.traces,
    );
    write_failure_artifact_group_markdown(
        &mut content,
        "Summary artifacts",
        &artifact_links.summaries,
    );
    write_failure_artifact_group_markdown(
        &mut content,
        "Per-pass failure contexts",
        &artifact_links.failure_contexts,
    );
    write_failure_artifact_group_markdown(
        &mut content,
        "Per-pass artifact indexes",
        &artifact_links.pass_artifact_indexes,
    );
    write_failure_artifact_group_markdown(
        &mut content,
        "Per-pass execution trace archive indexes",
        &artifact_links.execution_trace_archive_indexes,
    );
    writeln!(
        &mut content,
        "- Root execution trace archive index: [execution_trace_archive_index.json](execution_trace_archive_index.json)\n- Root artifact index: [artifact_index.json](artifact_index.json)\n"
    )
    .unwrap();
    writeln!(&mut content, "```text\n{:#?}\n```", error).unwrap();

    write_string_file(&report_path, content).with_context(|| {
        format!(
            "failed to write diff-analysis failure report {}",
            report_path.display()
        )
    })?;
    let record = DiffAnalysisFailureRecord {
        schema_version: 3,
        report_type: "diff_analysis_failure",
        worker_id,
        diff_category,
        timeout_kind,
        error: error.to_string(),
        debug: format!("{:#?}", error),
        artifact_index: "artifact_index.json",
        artifacts: artifact_links,
    };
    let json = serde_json::to_string_pretty(&record).context("serialize failure report record")?;
    write_string_file(&record_path, json).with_context(|| {
        format!(
            "failed to write diff-analysis failure record {}",
            record_path.display()
        )
    })?;
    persist_diff_failure_artifact_index(run_root)?;
    Ok(())
}

#[derive(Debug, Serialize)]
struct DiffAnalysisFailureRecord {
    schema_version: u32,
    report_type: &'static str,
    worker_id: usize,
    diff_category: String,
    timeout_kind: Option<String>,
    error: String,
    debug: String,
    artifact_index: &'static str,
    artifacts: DiffFailureArtifactLinks,
}

#[derive(Debug, Clone, Serialize)]
struct DiffFailureArtifactReference {
    path: String,
    size_bytes: usize,
    fingerprint_algorithm: &'static str,
    fingerprint: String,
}

#[derive(Debug, Serialize)]
struct DiffFailureArtifactGroup {
    status: &'static str,
    artifacts: Vec<DiffFailureArtifactReference>,
    unavailable_reason: Option<&'static str>,
}

impl DiffFailureArtifactGroup {
    fn from_artifacts(artifacts: Vec<DiffFailureArtifactReference>) -> Self {
        if artifacts.is_empty() {
            Self {
                status: "unavailable",
                artifacts,
                unavailable_reason: Some(
                    "no matching persisted artifact was found under this case run directory",
                ),
            }
        } else {
            Self {
                status: "available",
                artifacts,
                unavailable_reason: None,
            }
        }
    }
}

#[derive(Debug, Serialize)]
struct DiffFailureArtifactLinks {
    generation_bundle: DiffFailureArtifactGroup,
    replay_inputs: DiffFailureArtifactGroup,
    manifests: DiffFailureArtifactGroup,
    hart_sources: DiffFailureArtifactGroup,
    traces: DiffFailureArtifactGroup,
    summaries: DiffFailureArtifactGroup,
    failure_contexts: DiffFailureArtifactGroup,
    pass_artifact_indexes: DiffFailureArtifactGroup,
    execution_trace_archive_indexes: DiffFailureArtifactGroup,
    /// Inline each pass's structured provider/hart trace provenance. This
    /// keeps the root index useful when it is copied without the pass index.
    execution_trace_archives: Vec<serde_json::Value>,
    indexed_artifacts: Vec<DiffFailureArtifactReference>,
}

#[derive(Debug, Serialize)]
struct DiffFailureArtifactIndex {
    schema_version: u32,
    report_type: &'static str,
    fingerprint_algorithm: &'static str,
    fingerprint_note: &'static str,
    files: Vec<DiffFailureArtifactReference>,
    execution_trace_archives: Vec<serde_json::Value>,
}

#[derive(Debug, Serialize)]
struct DiffExecutionTraceArchiveRootIndex {
    schema_version: u32,
    report_type: &'static str,
    run_id: String,
    status: &'static str,
    unavailable_reason: Option<&'static str>,
    pass_trace_archives: Vec<serde_json::Value>,
}

fn stable_failure_artifact_fingerprint(bytes: &[u8]) -> String {
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    format!("fnv1a64:{hash:016x}")
}

fn collect_failure_artifact_references(
    run_root: &Path,
) -> Result<Vec<DiffFailureArtifactReference>> {
    let mut files = Vec::new();
    let mut directories = Vec::new();
    for entry in fs::read_dir(run_root)
        .with_context(|| format!("failed to enumerate failure artifacts in {}", run_root.display()))?
    {
        let entry = entry.map_err(|error| {
            CliError::with_source(
                format!(
                    "failed to read an entry in failure artifact directory {}",
                    run_root.display()
                ),
                error,
            )
        })?;
        let path = entry.path();
        let file_type = entry.file_type().map_err(|error| {
            CliError::with_source(
                format!("failed to inspect failure artifact entry {}", path.display()),
                error,
            )
        })?;
        if file_type.is_file() {
            append_failure_artifact_reference(run_root, &path, &mut files)?;
        } else if file_type.is_dir()
            && (entry.file_name().to_string_lossy().starts_with("pass_")
                || entry.file_name().to_string_lossy() == "replay_input")
        {
            directories.push(path);
        }
    }
    directories.sort();
    for pass_dir in directories {
        collect_failure_artifact_directory(run_root, &pass_dir, &mut files)?;
    }
    files.sort_by(|left, right| left.path.cmp(&right.path));
    files.dedup_by(|left, right| left.path == right.path);
    Ok(files)
}

fn collect_failure_artifact_directory(
    run_root: &Path,
    directory: &Path,
    files: &mut Vec<DiffFailureArtifactReference>,
) -> Result<()> {
    let entries = fs::read_dir(directory).map_err(|error| {
        CliError::with_source(
            format!(
                "failed to enumerate failure artifacts in {}",
                directory.display()
            ),
            error,
        )
    })?;
    for entry in entries {
        let entry = entry.map_err(|error| {
            CliError::with_source(
                format!(
                    "failed to read an entry in failure artifact directory {}",
                    directory.display()
                ),
                error,
            )
        })?;
        let path = entry.path();
        let file_type = entry.file_type().map_err(|error| {
            CliError::with_source(
                format!("failed to inspect failure artifact entry {}", path.display()),
                error,
            )
        })?;
        if file_type.is_file() {
            append_failure_artifact_reference(run_root, &path, files)?;
        } else if file_type.is_dir() {
            collect_failure_artifact_directory(run_root, &path, files)?;
        }
    }
    Ok(())
}

fn append_failure_artifact_reference(
    run_root: &Path,
    path: &Path,
    files: &mut Vec<DiffFailureArtifactReference>,
) -> Result<()> {
    let relative = path.strip_prefix(run_root).with_context(|| {
        format!("failure artifact {} is outside {}", path.display(), run_root.display())
    })?;
    let relative = relative.to_string_lossy().replace('\\', "/");
    if relative == "artifact_index.json" {
        return Ok(());
    }
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read failure artifact {}", path.display()))?;
    files.push(DiffFailureArtifactReference {
        path: relative,
        size_bytes: bytes.len(),
        fingerprint_algorithm: "fnv1a64_over_exact_file_bytes",
        fingerprint: stable_failure_artifact_fingerprint(&bytes),
    });
    Ok(())
}

fn failure_artifact_group(
    files: &[DiffFailureArtifactReference],
    matches: impl Fn(&str) -> bool,
) -> DiffFailureArtifactGroup {
    DiffFailureArtifactGroup::from_artifacts(
        files
            .iter()
            .filter(|artifact| matches(&artifact.path))
            .cloned()
            .collect(),
    )
}

fn collect_execution_trace_archive_indexes(
    run_root: &Path,
    files: &[DiffFailureArtifactReference],
) -> Vec<serde_json::Value> {
    files
        .iter()
        .filter(|artifact| {
            artifact.path.rsplit('/').next() == Some("execution_trace_archive.json")
        })
        .map(|artifact| {
            let path = run_root.join(&artifact.path);
            match fs::read(&path)
                .map_err(|error| error.to_string())
                .and_then(|bytes| {
                    serde_json::from_slice::<serde_json::Value>(&bytes)
                        .map_err(|error| error.to_string())
                }) {
                Ok(index) => serde_json::json!({
                    "path": artifact.path,
                    "index": index,
                }),
                Err(error) => serde_json::json!({
                    "path": artifact.path,
                    "unavailable_reason": format!("trace archive index could not be read: {error}"),
                }),
            }
        })
        .collect()
}

fn persist_execution_trace_archive_root_index(run_root: &Path) -> Result<()> {
    // Explicit successful-run cleanup removes the complete case directory in
    // the runner. Do not recreate it after that user-selected cleanup.
    if !run_root.is_dir() {
        return Ok(());
    }
    let files = collect_failure_artifact_references(run_root)?;
    let pass_trace_archives = collect_execution_trace_archive_indexes(run_root, &files);
    let available = !pass_trace_archives.is_empty();
    let index = DiffExecutionTraceArchiveRootIndex {
        schema_version: 1,
        report_type: "diff_run_execution_trace_archive_index",
        run_id: run_root
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| run_root.display().to_string()),
        status: if available { "available" } else { "unavailable" },
        unavailable_reason: (!available).then_some(
            "no per-pass execution trace archive manifest was produced for this run",
        ),
        pass_trace_archives,
    };
    write_string_file(
        &run_root.join("execution_trace_archive_index.json"),
        serde_json::to_string_pretty(&index).context("serialize root execution trace archive index")?,
    )
    .with_context(|| {
        format!(
            "failed to write {}",
            run_root.join("execution_trace_archive_index.json").display()
        )
    })?;
    Ok(())
}

fn diff_failure_artifact_links(run_root: &Path) -> Result<DiffFailureArtifactLinks> {
    let files = collect_failure_artifact_references(run_root)?;
    let generation_bundle =
        failure_artifact_group(&files, |path| artifact_basename(path) == "generation_bundle.json");
    let replay_inputs = failure_artifact_group(&files, |path| path.starts_with("replay_input/"));
    let manifests = failure_artifact_group(&files, |path| {
        matches!(
            artifact_basename(path),
            "final_manifest.json"
                | "fragment_elf_verification.json"
                | "fragment_physical_manifest.json"
        )
    });
    let hart_sources =
        failure_artifact_group(&files, |path| artifact_basename(path) == "hart_sources.json");
    let traces = failure_artifact_group(&files, |path| {
        matches!(
            artifact_basename(path),
            "execution_output.json"
                | "adapted_trace.json"
                | "execution_report.json"
                | "execution_report.md"
                | "raw_trace.json"
        )
    });
    let summaries = failure_artifact_group(&files, |path| {
        let name = artifact_basename(path);
        name == "generation_summary.json"
            || name == "report_00_summary.md"
            || name == "final_report.md"
            || name == "comparison_outcome.json"
    });
    let failure_contexts = failure_artifact_group(&files, |path| {
        matches!(
            artifact_basename(path),
            "failure_context.json" | "replay_preflight_failure.json"
        )
    });
    let pass_artifact_indexes = failure_artifact_group(&files, |path| {
        artifact_basename(path) == "artifact_index.json" && path != "artifact_index.json"
    });
    let execution_trace_archive_indexes =
        failure_artifact_group(&files, |path| {
            artifact_basename(path) == "execution_trace_archive.json"
        });
    let execution_trace_archives = collect_execution_trace_archive_indexes(run_root, &files);
    Ok(DiffFailureArtifactLinks {
        generation_bundle,
        replay_inputs,
        manifests,
        hart_sources,
        traces,
        summaries,
        failure_contexts,
        pass_artifact_indexes,
        execution_trace_archive_indexes,
        execution_trace_archives,
        indexed_artifacts: files,
    })
}

fn artifact_basename(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

fn write_failure_artifact_group_markdown(
    content: &mut String,
    label: &str,
    group: &DiffFailureArtifactGroup,
) {
    if group.artifacts.is_empty() {
        writeln!(
            content,
            "- {label}: unavailable ({})",
            group.unavailable_reason.unwrap_or("not recorded")
        )
        .unwrap();
        return;
    }
    for artifact in &group.artifacts {
        writeln!(content, "- {label}: [{}](<{}>)", artifact.path, artifact.path).unwrap();
    }
}

fn persist_diff_failure_artifact_index(run_root: &Path) -> Result<()> {
    let files = collect_failure_artifact_references(run_root)?;
    let index = DiffFailureArtifactIndex {
        schema_version: 1,
        report_type: "diff_analysis_failure_artifact_index",
        fingerprint_algorithm: "fnv1a64_over_exact_file_bytes",
        fingerprint_note: "FNV-1a-64 is an identity checksum, not a cryptographic hash or authenticity proof",
        files: files.clone(),
        execution_trace_archives: collect_execution_trace_archive_indexes(run_root, &files),
    };
    let json = serde_json::to_string_pretty(&index).context("serialize failure artifact index")?;
    write_string_file(&run_root.join("artifact_index.json"), json).with_context(|| {
        format!("failed to write {}", run_root.join("artifact_index.json").display())
    })?;
    Ok(())
}

fn next_case_directory(
    base_run_dir: &Path,
    isa_base: ISABase,
    counter: &AtomicU64,
    worker_id: usize,
) -> Result<(PathBuf, u64)> {
    let seq = counter.fetch_add(1, Ordering::Relaxed);

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock is before UNIX_EPOCH")?;
    let dir_name = format!(
        "{}_case_{:03}_w{:02}_{}_{:09}",
        isa_base.as_ref(),
        seq,
        worker_id,
        now.as_secs(),
        now.subsec_nanos()
    );
    Ok((base_run_dir.join(dir_name), seq))
}

/// Derive the reproducible seed window for a coverage slot.
///
/// A slot, unlike an attempt index, identifies the requested scenario and
/// parameter bucket. Keying the seed to it keeps the generated input stable
/// when workers happen to reserve or start cases in a different order. Each
/// retry increments within the slot's window, while the stride keeps the
/// normal retry budget disjoint from neighboring slots. Wrapping arithmetic
/// gives the seed stream a stable definition near `u64::MAX`.
fn case_seed(base_seed: u64, coverage_slot: u64) -> u64 {
    base_seed.wrapping_add(coverage_slot.wrapping_mul(CASE_SEED_STRIDE))
}

fn coverage_case_seed(base_seed: u64, coverage_slot: u64, retry_index: u64) -> u64 {
    case_seed(base_seed, coverage_slot).wrapping_add(retry_index)
}

