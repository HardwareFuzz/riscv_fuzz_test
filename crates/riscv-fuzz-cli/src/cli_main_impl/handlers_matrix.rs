//! Batch diff-spike matrix runner.
//!
//! `matrix run --matrix <matrix.toml>` executes one Spike-vs-target
//! diff-spike pairing per (profile, case) cell as an isolated CLI subprocess,
//! with a deterministic per-cell testcase seed injected into the rendered
//! config, a per-cell wall-clock timeout, resume markers, and an auto-generated
//! exception/write difference table in matrix.md.
//!
//! Execution model (mirrors `plugin multihart-run`): the parent resolves the
//! full `DiffSpikeRunConfig` per profile, renders a per-cell `experiment.toml`
//! (with the injected seed and keep-artifacts settings baked in), and spawns
//! `std::env::current_exe()` `diff-spike` with **no child overlays** — the
//! merged config is already final, so an overlay can never wipe the injected
//! seed.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::io::BufRead;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use log::{error, info};
use riscv_fuzz_config::{
    CliOverrides, DiffSpikeRunConfig, MatrixConfig, effective_differential_contract,
    load_diff_spike_run_config, load_matrix_config,
};
use riscv_fuzz_plugin_api::INHERIT_PROCESS_GROUP_ENV;
use riscv_fuzz_plugin_manager::PluginManager;
use riscv_fuzz_toolchain::{write_json_pretty, write_string_file};
use serde::{Deserialize, Serialize};

use crate::cli_main_impl::batch::{
    ChildCommandOutcome, collect_named_files, run_command_with_wall_timeout,
};
use crate::cli_main_impl::paths::absolutize_path;
use crate::cli_main_impl::{CliError, MatrixRunArgs, Result, ResultExt};

const DONE_MARKER: &str = ".done.json";
const DEDUP_STORE_FILE: &str = ".riscv_fuzz_diff_dedup.jsonl";
const FINAL_REPORT_FILE: &str = "final_report.json";
const DEFAULT_MATRIX_RUN_DIR: &str = "artifacts/matrix_out";

// ---------------------------------------------------------------------------
// Cell planning
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum MatrixCellStatus {
    /// Exit 0 and a final report explicitly reports no difference.
    Clean,
    /// Exit 0 and a final report explicitly reports a difference, even if no
    /// reduction round removed an instruction.
    DiffsFound,
    /// Wall-clock timeout killed the cell subprocess.
    Timeout,
    /// Non-zero exit with no more specific classification.
    ExecutionFailed,
    /// Testcase generation failed for the profile's workload.
    GenerationFailed,
    /// Plugin/provider environment or diff-spike pairing unavailable.
    ProviderUnavailable,
    /// The target core cannot satisfy the profile's workload.
    IncompatibleWorkload,
    /// Beyond `--max-cells`; planned but not executed.
    NotRun,
}

impl MatrixCellStatus {
    fn as_str(self) -> &'static str {
        match self {
            MatrixCellStatus::Clean => "CLEAN",
            MatrixCellStatus::DiffsFound => "DIFFS_FOUND",
            MatrixCellStatus::Timeout => "TIMEOUT",
            MatrixCellStatus::ExecutionFailed => "EXECUTION_FAILED",
            MatrixCellStatus::GenerationFailed => "GENERATION_FAILED",
            MatrixCellStatus::ProviderUnavailable => "PROVIDER_UNAVAILABLE",
            MatrixCellStatus::IncompatibleWorkload => "INCOMPATIBLE_WORKLOAD",
            MatrixCellStatus::NotRun => "NOT_RUN",
        }
    }

    fn from_str(value: &str) -> Option<Self> {
        Some(match value {
            "CLEAN" => MatrixCellStatus::Clean,
            "DIFFS_FOUND" => MatrixCellStatus::DiffsFound,
            _ => return None,
        })
    }
}

struct PlannedCell {
    profile_index: usize,
    label: String,
    case_index: usize,
    dir: PathBuf,
    seed: u64,
    target: String,
    not_run: bool,
}

fn cell_seed(seed_base: u64, seed_stride: u64, profile_index: usize, case_index: usize) -> u64 {
    // case_index is 1-based; matches the shell convention
    // `823000000 + pidx*10000 + i`.
    seed_base + (profile_index as u64) * seed_stride + (case_index as u64)
}

#[derive(Clone, Copy)]
struct StableFingerprint {
    first: u64,
    second: u64,
}

impl StableFingerprint {
    fn new() -> Self {
        Self {
            first: 0xcbf29ce484222325,
            second: 0x84222325cbf29ce4,
        }
    }

    fn field(&mut self, name: &str, value: &[u8]) {
        self.update(name.as_bytes());
        self.update(&[0]);
        self.update(value);
        self.update(&[0xff]);
    }

    fn update(&mut self, bytes: &[u8]) {
        for (index, byte) in bytes.iter().copied().enumerate() {
            self.first = (self.first ^ u64::from(byte)).wrapping_mul(0x100000001b3);
            self.second = (self.second ^ u64::from(byte).wrapping_add(index as u64))
                .rotate_left(7)
                .wrapping_mul(0x9e3779b185ebca87);
        }
    }

    fn finish(self) -> String {
        format!("{:016x}{:016x}", self.first, self.second)
    }
}

fn add_path_identity(fingerprint: &mut StableFingerprint, label: &str, path: &Path) {
    fingerprint.field(label, path.to_string_lossy().as_bytes());
    let Ok(metadata) = fs::metadata(path) else {
        fingerprint.field("path_state", b"missing");
        return;
    };
    fingerprint.field("path_state", b"present");
    fingerprint.field("path_is_dir", &[u8::from(metadata.is_dir())]);
    fingerprint.field("path_len", &metadata.len().to_le_bytes());
    let modified_ns = metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_nanos())
        .unwrap_or_default();
    fingerprint.field("path_mtime_ns", &modified_ns.to_le_bytes());

    if metadata.is_dir() {
        let mut entries = fs::read_dir(path)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(std::result::Result::ok)
            .collect::<Vec<_>>();
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            let entry_path = entry.path();
            let Ok(entry_metadata) = fs::metadata(&entry_path) else {
                continue;
            };
            fingerprint.field("path_entry", entry.file_name().to_string_lossy().as_bytes());
            fingerprint.field("path_entry_len", &entry_metadata.len().to_le_bytes());
            let entry_mtime_ns = entry_metadata
                .modified()
                .ok()
                .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
                .map(|duration| duration.as_nanos())
                .unwrap_or_default();
            fingerprint.field("path_entry_mtime_ns", &entry_mtime_ns.to_le_bytes());
        }
    }
}

fn cell_execution_fingerprint(
    rendered_config: &str,
    cell: &PlannedCell,
    matrix: &MatrixConfig,
    parallel: usize,
    core_overlay: &BTreeMap<String, BTreeMap<String, String>>,
) -> String {
    let mut fingerprint = StableFingerprint::new();
    fingerprint.field("schema", b"matrix-cell-execution-v1");
    fingerprint.field("rendered_config", rendered_config.as_bytes());
    fingerprint.field("profile", cell.label.as_bytes());
    fingerprint.field("case_index", &cell.case_index.to_le_bytes());
    fingerprint.field("seed", &cell.seed.to_le_bytes());
    fingerprint.field("target", cell.target.as_bytes());
    fingerprint.field("max_cases", &matrix.max_cases.to_le_bytes());
    fingerprint.field(
        "max_reduction_rounds",
        format!("{:?}", matrix.max_reduction_rounds).as_bytes(),
    );
    fingerprint.field(
        "execution_timeout_seconds",
        &matrix.execution_timeout_seconds.to_le_bytes(),
    );
    fingerprint.field("parallel", &parallel.to_le_bytes());
    if let Some(overlay) = core_overlay.get(&cell.target.to_ascii_lowercase()) {
        for (key, value) in overlay {
            fingerprint.field("core_overlay_key", key.as_bytes());
            fingerprint.field("core_overlay_value", value.as_bytes());
        }
    }

    let mut environment = std::env::vars_os().collect::<Vec<_>>();
    environment.sort_by(|left, right| left.0.cmp(&right.0));
    for (key, value) in environment {
        let key_text = key.to_string_lossy();
        let relevant = key_text.starts_with("CX_RISCV_CORES_")
            || key_text.starts_with("RISCV_FUZZ_")
            || matches!(key_text.as_ref(), "PATH" | "HOME" | "LD_LIBRARY_PATH");
        if !relevant {
            continue;
        }
        let value_text = value.to_string_lossy();
        fingerprint.field("environment_key", key_text.as_bytes());
        fingerprint.field("environment_value", value_text.as_bytes());
        if key_text.starts_with("CX_RISCV_CORES_") {
            add_path_identity(
                &mut fingerprint,
                "provider_path",
                Path::new(value_text.as_ref()),
            );
        } else if matches!(
            key_text.as_ref(),
            "RISCV_FUZZ_PLUGIN_DIRS" | "PATH" | "LD_LIBRARY_PATH"
        ) {
            for path in std::env::split_paths(&value) {
                add_path_identity(&mut fingerprint, "search_path", &path);
            }
        }
    }
    if let Ok(executable) = std::env::current_exe() {
        add_path_identity(&mut fingerprint, "cli_executable", &executable);
    }
    fingerprint.finish()
}

// ---------------------------------------------------------------------------
// Cell execution
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct CellOutcome {
    status: MatrixCellStatus,
    exit_code: Option<i32>,
    wall_seconds: f64,
    exception_removal_rounds: usize,
    write_removal_rounds: usize,
    difference_detected: Option<bool>,
    report_path: Option<String>,
    run_dir: Option<String>,
    resumed: bool,
}

#[derive(Serialize, Deserialize)]
struct DoneMarker {
    status: String,
    execution_fingerprint: String,
    attempt_dir: String,
    exit_code: Option<i32>,
    wall_seconds: f64,
    exception_removal_rounds: usize,
    write_removal_rounds: usize,
    difference_detected: Option<bool>,
    report_path: Option<String>,
}

/// Resolve and render the per-cell diff-spike config in the parent.
///
/// The base profile config plus the matrix's shared overlays are merged here
/// (`load_diff_spike_run_config`), then the per-cell seed, keep-artifacts
/// settings, target selection, and the matrix execution knobs are baked in.
/// The child receives this final config with **no overlays** — guaranteed by
/// the loader ordering (base -> overlays -> CLI overrides) that nothing
/// downstream can wipe the injected seed.
fn render_cell_config(
    base: &DiffSpikeRunConfig,
    cell: &PlannedCell,
    matrix: &MatrixConfig,
    dedup_db: Option<&Path>,
) -> Result<String> {
    let mut cfg = base.clone();
    cfg.testcase_config.seed = Some(cell.seed);
    cfg.reporting.delete_successful_pass_artifacts = false;
    cfg.reporting.delete_successful_run_artifacts = false;
    cfg.targets.selected = vec![cell.target.clone()];
    // One diff-spike case runs Spike + the target = 2 cores per case, so a
    // per-cell concurrency of 2 yields exactly one case worker
    // (case_worker_count_for_core_budget: 2/2 = 1). Cross-cell parallelism is
    // controlled by the matrix's own `parallel` worker pool.
    cfg.targets.concurrency = 2;
    cfg.targets.execution_timeout_seconds = matrix.execution_timeout_seconds;
    cfg.runner.diff_spike.max_cases = matrix.max_cases;
    if let Some(rounds) = matrix.max_reduction_rounds {
        cfg.runner.diff_spike.max_reduction_rounds = rounds;
    }
    if let Some(db) = dedup_db {
        cfg.reporting.dedup.database_path = Some(db.to_path_buf());
    }
    toml::to_string_pretty(&cfg)
        .map_err(|err| CliError::new(format!("failed to render cell config: {err}")))
}

/// Classify a non-zero-exit cell from its captured output, mirroring the
/// diff-spike bail strings in `handlers_diff.rs`.
fn classify_failure(output: &str) -> MatrixCellStatus {
    let lowercase = output.to_ascii_lowercase();
    if lowercase.contains("does not support")
        || lowercase.contains("incompatible with workload")
        || lowercase.contains("no cores satisfy workload")
        || lowercase.contains("requires `")
    {
        MatrixCellStatus::IncompatibleWorkload
    } else if lowercase.contains("environment variable")
        || lowercase.contains("provider binary")
        || lowercase.contains("no diff_spike pairings ran")
        || lowercase.contains("core compatibility")
    {
        MatrixCellStatus::ProviderUnavailable
    } else if lowercase.contains("failed to generate")
        || lowercase.contains("testcase generation failed")
        || lowercase.contains("cannot realize")
    {
        MatrixCellStatus::GenerationFailed
    } else {
        MatrixCellStatus::ExecutionFailed
    }
}

fn read_done_marker(dir: &Path) -> Option<DoneMarker> {
    let path = dir.join(DONE_MARKER);
    let content = fs::read_to_string(&path).ok()?;
    serde_json::from_str(&content).ok()
}

fn write_done_marker(
    dir: &Path,
    outcome: &CellOutcome,
    execution_fingerprint: &str,
    attempt_dir: &str,
) -> Result<()> {
    let marker = DoneMarker {
        status: outcome.status.as_str().to_string(),
        execution_fingerprint: execution_fingerprint.to_string(),
        attempt_dir: attempt_dir.to_string(),
        exit_code: outcome.exit_code,
        wall_seconds: outcome.wall_seconds,
        exception_removal_rounds: outcome.exception_removal_rounds,
        write_removal_rounds: outcome.write_removal_rounds,
        difference_detected: outcome.difference_detected,
        report_path: outcome.report_path.clone(),
    };
    write_json_pretty(dir.join(DONE_MARKER), &marker)
        .map_err(|err| CliError::new(format!("failed to write resume marker: {err}")))
}

/// Locate the child's `final_report.json` (under the timestamped case dir
/// inside the per-pair run dir) and read its explicit difference outcome.
fn find_final_report(cell_dir: &Path) -> Option<(PathBuf, usize, usize, Option<bool>)> {
    let mut finals = Vec::new();
    collect_named_files(cell_dir, FINAL_REPORT_FILE, &mut finals).ok()?;
    let path = finals.into_iter().max_by_key(|p| {
        fs::metadata(p)
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH)
    })?;
    let content = fs::read_to_string(&path).ok()?;
    let parsed: FinalDiffSummaryJson = serde_json::from_str(&content).ok()?;
    let removal_detected = parsed.exception_removal_rounds > 0 || parsed.write_removal_rounds > 0;
    let difference_detected = parsed
        .difference_detected
        .map(|reported| reported || removal_detected)
        .or_else(|| removal_detected.then_some(true));
    Some((
        path,
        parsed.exception_removal_rounds,
        parsed.write_removal_rounds,
        difference_detected,
    ))
}

fn execute_cell(
    cell: &PlannedCell,
    base: &DiffSpikeRunConfig,
    matrix: &MatrixConfig,
    dedup_db: Option<&Path>,
    core_overlay: &BTreeMap<String, BTreeMap<String, String>>,
    executable: &Path,
    parallel: usize,
    force: bool,
) -> Result<CellOutcome> {
    execute_cell_with_cleanup(
        cell,
        base,
        matrix,
        dedup_db,
        core_overlay,
        executable,
        parallel,
        force,
        |path| fs::remove_dir_all(path),
    )
}

fn execute_cell_with_cleanup(
    cell: &PlannedCell,
    base: &DiffSpikeRunConfig,
    matrix: &MatrixConfig,
    dedup_db: Option<&Path>,
    core_overlay: &BTreeMap<String, BTreeMap<String, String>>,
    executable: &Path,
    parallel: usize,
    force: bool,
    remove_execution_dir: impl FnOnce(&Path) -> std::io::Result<()>,
) -> Result<CellOutcome> {
    let started = Instant::now();
    let rendered = render_cell_config(base, cell, matrix, dedup_db)?;
    let execution_fingerprint =
        cell_execution_fingerprint(&rendered, cell, matrix, parallel, core_overlay);
    let execution_dir = cell.dir.join("runs").join(&execution_fingerprint);

    // Resume only a successful run with the exact same resolved configuration,
    // provider environment, and executable metadata. Legacy markers have no
    // fingerprint and therefore cannot be mistaken for this execution.
    if !force && let Some(marker) = read_done_marker(&execution_dir) {
        let attempt_name = Path::new(&marker.attempt_dir);
        let valid_attempt_name =
            marker.attempt_dir.starts_with("attempt_") && attempt_name.components().count() == 1;
        let attempt_dir = execution_dir.join(&marker.attempt_dir);
        if marker.execution_fingerprint == execution_fingerprint
            && valid_attempt_name
            && attempt_dir.is_dir()
        {
            let status = MatrixCellStatus::from_str(&marker.status).ok_or_else(|| {
                CliError::new(format!(
                    "unrecognized status {:?} in {}",
                    marker.status,
                    execution_dir.display()
                ))
            })?;
            return Ok(CellOutcome {
                status,
                exit_code: marker.exit_code,
                wall_seconds: marker.wall_seconds,
                exception_removal_rounds: marker.exception_removal_rounds,
                write_removal_rounds: marker.write_removal_rounds,
                difference_detected: marker.difference_detected,
                report_path: marker.report_path,
                run_dir: Some(attempt_dir.display().to_string()),
                resumed: true,
            });
        }
    }
    if force {
        // `--force` reruns this exact execution identity from scratch. Other
        // configurations remain isolated in their own fingerprint directory.
        match remove_execution_dir(&execution_dir) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(error).with_context(|| {
                    format!(
                        "failed to remove execution directory {} for forced rerun",
                        execution_dir.display()
                    )
                });
            }
        }
    }
    fs::create_dir_all(&execution_dir).with_context(|| {
        format!(
            "failed to create execution directory {}",
            execution_dir.display()
        )
    })?;
    let attempt_name = format!(
        "attempt_{}_{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    );
    let attempt_dir = execution_dir.join(&attempt_name);
    fs::create_dir_all(&attempt_dir).with_context(|| {
        format!(
            "failed to create attempt directory {}",
            attempt_dir.display()
        )
    })?;

    let config_path = attempt_dir.join("experiment.toml");
    write_string_file(&config_path, &rendered)
        .with_context(|| format!("failed to write cell config {}", config_path.display()))?;

    let stdout_path = attempt_dir.join("runner.stdout.log");
    let stderr_path = attempt_dir.join("runner.stderr.log");
    let run_dir = attempt_dir.join("run");
    let stdout_file = fs::File::create(&stdout_path)
        .with_context(|| format!("failed to create {}", stdout_path.display()))?;
    let stderr_file = fs::File::create(&stderr_path)
        .with_context(|| format!("failed to create {}", stderr_path.display()))?;

    let mut command = Command::new(executable);
    command
        .arg("diff-spike")
        .arg("--config")
        .arg(&config_path)
        .arg("--run-dir")
        .arg(&run_dir)
        .arg("--core")
        .arg(&cell.target)
        .arg("--max-cases")
        .arg(matrix.max_cases.to_string());
    if let Some(rounds) = matrix.max_reduction_rounds {
        command
            .arg("--max-reduction-rounds")
            .arg(rounds.to_string());
    }
    command
        .env(INHERIT_PROCESS_GROUP_ENV, "1")
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file));
    // Matrix-level core env overlays (e.g. per-core wrapper paths). The rest
    // of the parent env (CX_RISCV_CORES_*, RISCV_FUZZ_PLUGIN_DIRS) inherits.
    if let Some(overlay) = core_overlay.get(&cell.target.to_ascii_lowercase()) {
        for (key, value) in overlay {
            command.env(key, value);
        }
    }

    let child_outcome: ChildCommandOutcome = run_command_with_wall_timeout(
        &mut command,
        Duration::from_secs(matrix.execution_timeout_seconds),
    )
    .with_context(|| format!("failed to launch cell {}", cell.label))?;
    let wall_seconds = started.elapsed().as_secs_f64();
    let stderr = fs::read_to_string(&stderr_path).unwrap_or_default();

    let final_report = find_final_report(&attempt_dir);
    let status = if child_outcome.timed_out {
        MatrixCellStatus::Timeout
    } else if child_outcome.success {
        match final_report.as_ref().map(|report| report.3) {
            Some(Some(true)) => MatrixCellStatus::DiffsFound,
            Some(Some(false)) => MatrixCellStatus::Clean,
            // A legacy report with no explicit difference outcome is not
            // sufficient evidence to call a zero-round cell clean.
            _ => MatrixCellStatus::ExecutionFailed,
        }
    } else {
        classify_failure(&stderr)
    };

    let (exception_removal_rounds, write_removal_rounds, difference_detected, report_path) =
        final_report.map_or((0, 0, None, None), |(path, exception, write, detected)| {
            (exception, write, detected, Some(path.display().to_string()))
        });
    let result = CellOutcome {
        status,
        exit_code: child_outcome.exit_code,
        wall_seconds,
        exception_removal_rounds,
        write_removal_rounds,
        difference_detected,
        report_path,
        run_dir: Some(attempt_dir.display().to_string()),
        resumed: false,
    };

    if status == MatrixCellStatus::Clean || status == MatrixCellStatus::DiffsFound {
        write_done_marker(
            &execution_dir,
            &result,
            &execution_fingerprint,
            &attempt_name,
        )?;
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// Report: matrix.json + matrix.md + auto diff table
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct MatrixReport {
    schema_version: u32,
    name: String,
    matrix_path: String,
    run_dir: String,
    started_unix_seconds: u64,
    duration_seconds: f64,
    summary: MatrixSummary,
    cells: Vec<MatrixCellReport>,
    diff_table: Vec<DiffTableRow>,
}

#[derive(Serialize)]
struct MatrixSummary {
    planned: usize,
    clean: usize,
    diffs: usize,
    failed: usize,
    timed_out: usize,
    not_run: usize,
    resumed: usize,
}

#[derive(Serialize, Clone)]
struct MatrixCellReport {
    label: String,
    case: usize,
    seed: u64,
    generation_policy: String,
    run_mode: String,
    comparison_oracle: Option<String>,
    status: MatrixCellStatus,
    exit_code: Option<i32>,
    wall_seconds: f64,
    exception_removal_rounds: usize,
    write_removal_rounds: usize,
    difference_detected: Option<bool>,
    report_path: Option<String>,
    resumed: bool,
    run_dir: String,
}

#[derive(Serialize, Clone)]
struct DiffTableRow {
    key: String,
    event_kind: String,
    scope: String,
    mnemonic: String,
    partition: String,
    family_fingerprint: String,
    strict_fingerprint: String,
    summary: String,
    occurrences: usize,
    cells: Vec<String>,
    register_values: Option<String>,
}

/// Local `Deserialize` mirrors for the private report/dedup structs in
/// `riscv-fuzz-diff`. Serde ignores unknown fields, so these stay in lock-step
/// without exporting internals.
#[derive(Deserialize)]
struct FinalDiffSummaryJson {
    exception_removal_rounds: usize,
    write_removal_rounds: usize,
    #[serde(default)]
    difference_detected: Option<bool>,
}

#[derive(Deserialize)]
struct StoredDedupRecordJson {
    event_kind: String,
    auto_tag: String,
    family_fingerprint: String,
    strict_fingerprint: String,
    #[serde(default)]
    scope: Option<String>,
    summary: String,
    run_root: String,
}

#[derive(Deserialize)]
struct WriteDiffJsonReport {
    differences: Vec<WriteDiffJson>,
}

#[derive(Deserialize)]
struct WriteDiffJson {
    dedup: Option<WriteDiffDedupJson>,
    rows: Vec<WriteDiffRowJson>,
}

#[derive(Deserialize)]
struct WriteDiffDedupJson {
    strict_fingerprint: String,
}

#[derive(Deserialize)]
struct WriteDiffRowJson {
    core_id: String,
    register_writes: Vec<RegisterWriteJson>,
}

#[derive(Deserialize)]
struct RegisterWriteJson {
    name: String,
    value: u128,
}

/// One raw dedup event, tagged with the cell it belongs to.
struct RawDedupRecord {
    cell_label: String,
    event_kind: String,
    scope: String,
    auto_tag: String,
    family_fingerprint: String,
    strict_fingerprint: String,
    summary: String,
}

fn cell_index_for_run_root(
    run_root: &str,
    cells: &[PlannedCell],
    outcomes: &[CellOutcome],
) -> Option<usize> {
    let run_root_path = Path::new(run_root);
    cells.iter().zip(outcomes).position(|(_, outcome)| {
        outcome
            .run_dir
            .as_deref()
            .is_some_and(|dir| run_root_path.starts_with(Path::new(dir)))
    })
}

/// Collect every dedup event attributed to a matrix cell.
///
/// With a shared `dedup_db` all events land in one store and are attributed by
/// their `run_root` prefix; otherwise each cell carries its own store(s)
/// (`.riscv_fuzz_diff_dedup.jsonl` next to the per-pair run dir), which are
/// scanned per cell.
fn collect_dedup_records(
    cells: &[PlannedCell],
    outcomes: &[CellOutcome],
    shared_db: Option<&Path>,
) -> Vec<RawDedupRecord> {
    let mut records = Vec::new();
    let ingest = |path: &Path, records: &mut Vec<RawDedupRecord>| {
        let file = match fs::File::open(path) {
            Ok(file) => file,
            Err(_) => return,
        };
        for line in BufReader::new(file).lines() {
            let line = match line {
                Ok(line) => line,
                Err(_) => continue,
            };
            if line.trim().is_empty() {
                continue;
            }
            let record: StoredDedupRecordJson = match serde_json::from_str(&line) {
                Ok(record) => record,
                Err(_) => continue,
            };
            let cell_index = match cell_index_for_run_root(&record.run_root, cells, outcomes) {
                Some(index) => index,
                None => continue,
            };
            let cell = &cells[cell_index];
            let event_kind = record.event_kind.clone();
            let scope = record
                .scope
                .unwrap_or_else(|| format!("{}|{}", event_kind, record.strict_fingerprint));
            records.push(RawDedupRecord {
                cell_label: format!("{}/case_{:02}", cell.label, cell.case_index),
                event_kind,
                scope,
                auto_tag: record.auto_tag,
                family_fingerprint: record.family_fingerprint,
                strict_fingerprint: record.strict_fingerprint,
                summary: record.summary,
            });
        }
    };

    if let Some(shared) = shared_db {
        ingest(shared, &mut records);
        return records;
    }
    for outcome in outcomes {
        let Some(run_dir) = outcome.run_dir.as_deref() else {
            continue;
        };
        let mut stores = Vec::new();
        if collect_named_files(Path::new(run_dir), DEDUP_STORE_FILE, &mut stores).is_ok() {
            for store in stores {
                ingest(&store, &mut records);
            }
        }
    }
    records
}

/// Parse the human-facing auto_tag (`WRITE/<scope>/<mnemonic>/<mode>/<part>` or
/// `EXCEPTION/<scope>/<kind>/<mnemonic>/<part>`) into display columns.
fn split_auto_tag(tag: &str, event_kind: &str) -> (String, String) {
    let parts: Vec<&str> = tag.split('/').collect();
    let mnemonic = if event_kind == "write" {
        parts.get(3).copied()
    } else {
        parts.get(4).copied()
    }
    .unwrap_or("<unknown>");
    let partition = parts.last().copied().unwrap_or("<unknown>");
    (mnemonic.to_string(), partition.to_string())
}

/// Recursively collect write-difference reports from one matrix attempt.
fn collect_write_diff_reports(root: &Path, output: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for entry in fs::read_dir(root)? {
        let path = entry?.path();
        if path.is_dir() {
            collect_write_diff_reports(&path, output)?;
        } else if path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with("_write_diff.json"))
        {
            output.push(path);
        }
    }
    Ok(())
}

/// Best-effort register values for write diffs, keyed by strict fingerprint,
/// from the newest per-pass report in each cell's current attempt directory.
/// Successful-pass artifacts are retained by the matrix for this purpose.
fn collect_write_register_values(outcomes: &[CellOutcome]) -> BTreeMap<String, String> {
    let mut newest_by_fingerprint: BTreeMap<String, (SystemTime, String)> = BTreeMap::new();
    for outcome in outcomes {
        let Some(run_dir) = outcome.run_dir.as_deref() else {
            continue;
        };
        let mut reports = Vec::new();
        if collect_write_diff_reports(Path::new(run_dir), &mut reports).is_err() {
            continue;
        }
        reports.sort();
        for path in reports {
            let modified = fs::metadata(&path)
                .and_then(|metadata| metadata.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            let Ok(content) = fs::read_to_string(&path) else {
                continue;
            };
            let Ok(report) = serde_json::from_str::<WriteDiffJsonReport>(&content) else {
                continue;
            };
            for diff in report.differences {
                let Some(dedup) = diff.dedup else { continue };
                // Prefer the target core's register writes; fall back to the first row.
                let row = diff
                    .rows
                    .iter()
                    .find(|row| !row.core_id.eq_ignore_ascii_case("spike"))
                    .or_else(|| diff.rows.first());
                let Some(row) = row else { continue };
                let values = row
                    .register_writes
                    .iter()
                    .map(|write| format!("{}={:#x}", write.name, write.value))
                    .collect::<Vec<_>>()
                    .join(", ");
                if values.is_empty() {
                    continue;
                }
                let value = format!("{}: {}", row.core_id, values);
                let should_replace = newest_by_fingerprint
                    .get(&dedup.strict_fingerprint)
                    .is_none_or(|(existing_modified, _)| modified >= *existing_modified);
                if should_replace {
                    newest_by_fingerprint.insert(dedup.strict_fingerprint, (modified, value));
                }
            }
        }
    }
    newest_by_fingerprint
        .into_iter()
        .map(|(fingerprint, (_, value))| (fingerprint, value))
        .collect()
}

/// Build the cross-cell diff table. The dedup key is exactly the store's own
/// match key: `(event_kind, scope, strict_fingerprint)`.
fn build_diff_table(
    records: Vec<RawDedupRecord>,
    register_values: &BTreeMap<String, String>,
) -> Vec<DiffTableRow> {
    struct Accumulator {
        event_kind: String,
        scope: String,
        auto_tag: String,
        family_fingerprint: String,
        strict_fingerprint: String,
        summary: String,
        occurrences: usize,
        cells: BTreeSet<String>,
    }
    let mut by_key: BTreeMap<String, Accumulator> = BTreeMap::new();
    for record in records {
        let key = format!(
            "{}|{}|{}",
            record.event_kind, record.scope, record.strict_fingerprint
        );
        let entry = by_key.entry(key.clone()).or_insert_with(|| Accumulator {
            event_kind: record.event_kind.clone(),
            scope: record.scope.clone(),
            auto_tag: record.auto_tag.clone(),
            family_fingerprint: record.family_fingerprint.clone(),
            strict_fingerprint: record.strict_fingerprint.clone(),
            summary: record.summary.clone(),
            occurrences: 0,
            cells: BTreeSet::new(),
        });
        entry.occurrences += 1;
        entry.cells.insert(record.cell_label);
    }
    let mut rows = Vec::with_capacity(by_key.len());
    for (key, acc) in by_key {
        let (mnemonic, partition) = split_auto_tag(&acc.auto_tag, &acc.event_kind);
        let register_values = register_values.get(&acc.strict_fingerprint).cloned();
        rows.push(DiffTableRow {
            key,
            event_kind: acc.event_kind,
            scope: acc.scope,
            mnemonic,
            partition,
            family_fingerprint: acc.family_fingerprint,
            strict_fingerprint: acc.strict_fingerprint,
            summary: acc.summary,
            occurrences: acc.occurrences,
            cells: acc.cells.into_iter().collect(),
            register_values,
        });
    }
    rows
}

fn write_matrix_report(
    run_dir: &Path,
    matrix_name: &str,
    matrix_path: &str,
    started_unix_seconds: u64,
    duration_seconds: f64,
    cells: &[MatrixCellReport],
    diff_table: &[DiffTableRow],
) -> Result<()> {
    let mut clean = 0usize;
    let mut diffs = 0usize;
    let mut failed = 0usize;
    let mut timed_out = 0usize;
    let mut not_run = 0usize;
    let mut resumed = 0usize;
    for cell in cells {
        match cell.status {
            MatrixCellStatus::Clean => clean += 1,
            MatrixCellStatus::DiffsFound => diffs += 1,
            MatrixCellStatus::Timeout => timed_out += 1,
            MatrixCellStatus::NotRun => not_run += 1,
            _ => failed += 1,
        }
        if cell.resumed {
            resumed += 1;
        }
    }
    let summary = MatrixSummary {
        planned: cells.len(),
        clean,
        diffs,
        failed,
        timed_out,
        not_run,
        resumed,
    };
    // Keep the counts for the markdown table; the report consumes `summary`.
    let (planned, clean, diffs, failed, timed_out, not_run, resumed) = (
        summary.planned,
        summary.clean,
        summary.diffs,
        summary.failed,
        summary.timed_out,
        summary.not_run,
        summary.resumed,
    );

    let report = MatrixReport {
        schema_version: 2,
        name: matrix_name.to_string(),
        matrix_path: matrix_path.to_string(),
        run_dir: run_dir.display().to_string(),
        started_unix_seconds,
        duration_seconds,
        summary,
        cells: cells.to_vec(),
        diff_table: diff_table.to_vec(),
    };
    write_json_pretty(run_dir.join("matrix.json"), &report)
        .map_err(|err| CliError::new(format!("failed to write matrix.json: {err}")))?;

    let mut md = String::new();
    writeln!(md, "# Matrix run: {matrix_name}").unwrap();
    writeln!(md).unwrap();
    writeln!(md, "- matrix config: `{matrix_path}`").unwrap();
    writeln!(md, "- run dir: `{}`", run_dir.display()).unwrap();
    writeln!(
        md,
        "- started: {started_unix_seconds} (unix), duration: {duration_seconds:.1}s"
    )
    .unwrap();
    writeln!(md).unwrap();
    writeln!(md, "> Paths in the matrix TOML are relative to the invocation working directory (the `diff-spike` convention). Matrix overlays may only declare `[testcase_config]`, `[runner]`, `[reporting]`, or `[targets]` sections — the diff-spike loader rejects `[cores]` overlays. Each cell records its generation policy, run mode, and comparison oracle; strict and litmus-audit cells are separate denominators.").unwrap();
    writeln!(md).unwrap();

    writeln!(md, "## Summary").unwrap();
    writeln!(
        md,
        "| planned | clean | diffs | failed | timed out | not run | resumed |"
    )
    .unwrap();
    writeln!(md, "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |").unwrap();
    writeln!(
        md,
        "| {} | {} | {} | {} | {} | {} | {} |",
        planned, clean, diffs, failed, timed_out, not_run, resumed
    )
    .unwrap();
    writeln!(md).unwrap();

    writeln!(md, "## Cells").unwrap();
    writeln!(
        md,
        "| status | profile | case | seed | generation policy | run mode | oracle | exc rounds | wr rounds | exit | wall s | resumed |"
    )
    .unwrap();
    writeln!(
        md,
        "| --- | --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- |"
    )
    .unwrap();
    for cell in cells {
        writeln!(
            md,
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {:.1} | {} |",
            cell.status.as_str(),
            cell.label,
            cell.case,
            cell.seed,
            cell.generation_policy,
            cell.run_mode,
            cell.comparison_oracle.as_deref().unwrap_or("-"),
            cell.exception_removal_rounds,
            cell.write_removal_rounds,
            cell.exit_code
                .map(|code| code.to_string())
                .unwrap_or_else(|| "-".to_string()),
            cell.wall_seconds,
            if cell.resumed { "resumed" } else { "" },
        )
        .unwrap();
    }
    writeln!(md).unwrap();

    writeln!(md, "## Difference table (auto-generated)").unwrap();
    writeln!(
        md,
        "Rows are de-duplicated across cells by `(event_kind, scope, strict_fingerprint)` — the store's own match key."
    )
    .unwrap();
    writeln!(md).unwrap();
    if diff_table.is_empty() {
        writeln!(md, "_No exception or write differences recorded._").unwrap();
    } else {
        writeln!(
            md,
            "| kind | mnemonic | partition | occurrences | cells | summary | register values |"
        )
        .unwrap();
        writeln!(md, "| --- | --- | --- | ---: | --- | --- | --- |").unwrap();
        for row in diff_table {
            writeln!(
                md,
                "| {} | {} | {} | {} | {} | {} | {} |",
                row.event_kind,
                row.mnemonic,
                row.partition,
                row.occurrences,
                row.cells.join(", "),
                row.summary,
                row.register_values.as_deref().unwrap_or(""),
            )
            .unwrap();
        }
    }

    write_string_file(run_dir.join("matrix.md"), &md)
        .with_context(|| format!("failed to write {}", run_dir.join("matrix.md").display()))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// `matrix run --matrix <matrix.toml>`.
pub(super) fn run_matrix_command(args: MatrixRunArgs) -> Result<()> {
    // Preflight plugin discovery + load (replaces the shells' `plugin doctor`).
    PluginManager::load().map_err(CliError::new)?;

    let matrix_path = absolutize_path(args.matrix.clone())?;
    let matrix = load_matrix_config(&matrix_path)
        .map_err(|err| CliError::new(format!("matrix config error: {err}")))?;
    let matrix_name = matrix.name.clone().unwrap_or_else(|| "unnamed".to_string());

    let run_dir = match args.run_dir {
        Some(dir) => absolutize_path(dir)?,
        None => absolutize_path(
            matrix
                .run_dir
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_MATRIX_RUN_DIR)),
        )?,
    };
    let parallel = args.parallel.unwrap_or(matrix.parallel).max(1);
    let force = args.force;
    let max_cells = args.max_cells;
    let run_mode_override = args.run_mode.map(Into::into);

    let dedup_db = match &matrix.dedup_db {
        Some(db) => Some(absolutize_path(db.clone())?),
        None => None,
    };

    // Resolve each profile's full diff-spike config in the parent: base +
    // matrix overlays, no CLI overrides. The child gets the rendered per-cell
    // config only.
    let mut profile_cfgs: Vec<Arc<DiffSpikeRunConfig>> = Vec::new();
    for profile in &matrix.profiles {
        let config_path = absolutize_path(profile.config.clone())?;
        // Preserve the profile's route by default.  A matrix is an
        // orchestration layer, not an implicit legal-variation waiver: a
        // profile that wants shared-state variation must declare
        // `litmus_audit` in its config or the operator must pass the explicit
        // `--run-mode litmus-audit` override.  In particular, do not force
        // every profile through the audit route here; doing so used to turn a
        // strict deterministic profile into an invalid/misclassified run.
        let cfg = load_diff_spike_run_config(
            &config_path,
            &matrix.overlays,
            &CliOverrides {
                run_mode: run_mode_override,
                ..CliOverrides::default()
            },
        )
        .map_err(|err| CliError::new(format!("profile {}: {}", profile.label, err)))?;
        profile_cfgs.push(Arc::new(cfg));
    }

    // Plan one cell per (profile, case); `--max-cells` marks the tail NotRun.
    let mut cells = Vec::new();
    let mut planned = 0usize;
    for (profile_index, profile) in matrix.profiles.iter().enumerate() {
        for case_index in 1..=matrix.cases {
            let not_run = max_cells > 0 && planned >= max_cells;
            cells.push(PlannedCell {
                profile_index,
                label: profile.label.clone(),
                case_index,
                dir: run_dir
                    .join(&profile.label)
                    .join(format!("case_{case_index:02}")),
                seed: cell_seed(
                    matrix.seed_base,
                    matrix.seed_stride,
                    profile_index,
                    case_index,
                ),
                target: profile.core.to_ascii_lowercase(),
                not_run,
            });
            planned += 1;
        }
    }

    let started_unix_seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let started = Instant::now();

    let executable = std::env::current_exe()
        .with_context(|| "cannot resolve current riscv_fuzz_test executable".to_string())?;
    let core_overlay = &matrix.core_overlay;

    // Execute cells with a worker pool; each worker claims the next cell and
    // renders/spawns it as an isolated subprocess.
    let next_index = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<CellOutcome>>> =
        Mutex::new((0..cells.len()).map(|_| None).collect());
    std::thread::scope(|scope| {
        for _ in 0..parallel {
            scope.spawn(|| {
                loop {
                    let index = next_index.fetch_add(1, Ordering::SeqCst);
                    if index >= cells.len() {
                        break;
                    }
                    let cell = &cells[index];
                    let outcome = if cell.not_run {
                        Ok(CellOutcome {
                            status: MatrixCellStatus::NotRun,
                            exit_code: None,
                            wall_seconds: 0.0,
                            exception_removal_rounds: 0,
                            write_removal_rounds: 0,
                            difference_detected: None,
                            report_path: None,
                            run_dir: None,
                            resumed: false,
                        })
                    } else {
                        execute_cell(
                            cell,
                            &profile_cfgs[cell.profile_index],
                            &matrix,
                            dedup_db.as_deref(),
                            core_overlay,
                            &executable,
                            parallel,
                            force,
                        )
                    };
                    let mut guard = results.lock().unwrap();
                    guard[index] = Some(outcome.unwrap_or_else(|err| {
                        error!("[matrix] cell {} failed: {err}", cell.label);
                        CellOutcome {
                            status: MatrixCellStatus::ExecutionFailed,
                            exit_code: None,
                            wall_seconds: 0.0,
                            exception_removal_rounds: 0,
                            write_removal_rounds: 0,
                            difference_detected: None,
                            report_path: None,
                            run_dir: None,
                            resumed: false,
                        }
                    }));
                }
            });
        }
    });

    // Build the per-cell report rows.
    let mut cell_reports = Vec::with_capacity(cells.len());
    let mut cell_outcomes = Vec::with_capacity(cells.len());
    {
        let guard = results.lock().unwrap();
        for (index, cell) in cells.iter().enumerate() {
            let outcome = guard[index]
                .as_ref()
                .expect("every planned cell has an outcome slot");
            cell_outcomes.push(outcome.clone());
            let profile_cfg = &profile_cfgs[cell.profile_index];
            // Report the realized route, not legacy policy/oracle fields from
            // the profile TOML. An explicit portable policy selects the
            // deterministic input domain; outputs are still compared directly.
            let (generation_policy, run_mode, comparison_oracle) = effective_differential_contract(
                &profile_cfg.testcase_config,
                profile_cfg.runner.diff_spike.generation_policy,
                profile_cfg.runner.diff_spike.run_mode,
                profile_cfg.runner.diff_spike.comparison_oracle,
            );
            cell_reports.push(MatrixCellReport {
                label: cell.label.clone(),
                case: cell.case_index,
                seed: cell.seed,
                generation_policy: generation_policy.as_str().to_string(),
                run_mode: run_mode.as_str().to_string(),
                comparison_oracle: comparison_oracle.map(|oracle| oracle.as_str().to_string()),
                status: outcome.status,
                exit_code: outcome.exit_code,
                wall_seconds: outcome.wall_seconds,
                exception_removal_rounds: outcome.exception_removal_rounds,
                write_removal_rounds: outcome.write_removal_rounds,
                difference_detected: outcome.difference_detected,
                report_path: outcome.report_path.clone(),
                resumed: outcome.resumed,
                run_dir: outcome
                    .run_dir
                    .clone()
                    .unwrap_or_else(|| cell.dir.display().to_string()),
            });
        }
    }

    // Auto diff table from each cell's dedup store.
    let records = collect_dedup_records(&cells, &cell_outcomes, dedup_db.as_deref());
    let register_values = collect_write_register_values(&cell_outcomes);
    let diff_table = build_diff_table(records, &register_values);

    let duration_seconds = started.elapsed().as_secs_f64();
    write_matrix_report(
        &run_dir,
        &matrix_name,
        &matrix_path.display().to_string(),
        started_unix_seconds,
        duration_seconds,
        &cell_reports,
        &diff_table,
    )?;

    info!(
        "matrix '{}' complete: {} cells in {duration_seconds:.1}s; report at {}",
        matrix_name,
        cell_reports.len(),
        run_dir.join("matrix.md").display()
    );
    Ok(())
}

