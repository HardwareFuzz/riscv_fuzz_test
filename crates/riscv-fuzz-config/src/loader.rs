//! File parsing, overlay merging, and CLI scalar overrides.
//!
//! # Precedence
//!
//! Lowest → highest:
//!
//! 1. Compile-time defaults from [`crate::defaults`]
//! 2. The base file passed to [`load_experiment_config`] as `base`
//! 3. Each overlay in `overlays` (later overlays win section-by-section)
//! 4. CLI scalar overrides in `overrides`
//!
//! Overlays are merged at the *section* level: if an overlay contains
//! `[testcase_config]`, the base's `[testcase_config]` is replaced wholesale.
//! There is no deep merging within a section. Anything an overlay does not
//! mention is taken from the previous layer. This rule is intentionally simple
//! — when an operator wants to tweak two unrelated knobs they should put them in the
//! same overlay file rather than relying on field-level merging that is hard to
//! reason about.
//!
//! # Validation
//!
//! After all layers are applied, [`crate::validate_structural`] runs the
//! I/O-free structural rules. Runtime workload ↔ core compatibility requires
//! plugin discovery and is not run here; callers should invoke
//! [`crate::validate::validate_against_runtime_metadata`] once cores have been
//! loaded.

use std::fs;
use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;
use thiserror::Error;
use toml::Value;

use crate::schema::{
    DiffRunConfig, DiffSpikeRunConfig, ExperimentConfig, MatrixConfig, ReplayConfig,
    ReplayRunConfig,
};
use crate::validate::{
    ValidationError, validate_diff_run_config, validate_diff_spike_run_config,
    validate_matrix_config, validate_replay_run_config, validate_structural,
};
use riscv_fuzz_testcase_engine::DifferentialRunMode;

/// Whitelist of top-level sections an overlay may declare. Any other key in
/// an overlay file is rejected so a typo doesn't silently get ignored.
const EXPERIMENT_TOP_LEVEL_SECTIONS: &[&str] = &["testcase_config", "runner", "reporting", "cores"];
const DIFF_TOP_LEVEL_SECTIONS: &[&str] = &["testcase_config", "runner", "reporting", "cores"];
const DIFF_SPIKE_TOP_LEVEL_SECTIONS: &[&str] =
    &["testcase_config", "runner", "reporting", "targets"];
const REPLAY_TOP_LEVEL_SECTIONS: &[&str] = &["replay", "reporting", "runtime"];

/// CLI scalar overrides applied last, on top of base + overlays.
///
/// Only high-frequency knobs that are awkward to keep in a file (typically
/// changed per-invocation) are exposed here. Everything else must live in a
/// TOML file so configurations are reproducible and reviewable.
#[derive(Debug, Default, Clone)]
pub struct CliOverrides {
    /// Override `cores.selected`. When `Some(..)`, replaces the file value.
    pub cores: Option<Vec<String>>,
    /// Override `cores.concurrency`.
    pub concurrency: Option<usize>,
    /// Override the active runner mode's `max_cases`. Only meaningful
    /// for `diff` and `diff_spike` modes.
    /// For other modes this override is silently ignored.
    pub max_cases: Option<usize>,
    /// Override the active runner mode's `max_reduction_rounds`. Only meaningful
    /// for `diff` and `diff_spike` modes.
    /// For other modes this override is silently ignored.
    pub max_reduction_rounds: Option<usize>,
    /// Override the differential/replay entry route. The CLI and matrix
    /// runner use this to make a legal-variation audit opt-in explicit before
    /// config validation runs.
    pub run_mode: Option<DifferentialRunMode>,
    /// Override `runner.seed`.
    pub seed: Option<u64>,
    /// Override `reporting.dedup.database_path`.
    pub dedup_database_path: Option<PathBuf>,
    /// Override `[replay].testcase_path`.
    pub replay_testcase_path: Option<PathBuf>,
    /// Working directory for run artifacts. Not part of the schema (it would
    /// not be meaningful to commit to a file); kept here so callers can
    /// thread it through with the rest of the override surface.
    pub run_dir: Option<PathBuf>,
}

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse TOML {path}: {source}")]
    ParseToml {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },
    #[error(
        "config {path}: top-level section `{section}` is not recognized; expected one of {expected:?}"
    )]
    UnknownTopLevelSection {
        path: PathBuf,
        section: String,
        expected: &'static [&'static str],
    },
    #[error("config {path}: top-level value `{key}` is not a TOML table")]
    NonTableTopLevel { path: PathBuf, key: String },
    #[error("failed to materialize config from merged TOML: {source}")]
    Materialize {
        #[source]
        source: toml::de::Error,
    },
    #[error(transparent)]
    Validation(#[from] ValidationError),
}

/// Load and validate an experiment configuration.
pub fn load_experiment_config(
    base: &Path,
    overlays: &[PathBuf],
    overrides: &CliOverrides,
) -> Result<ExperimentConfig, ConfigError> {
    load_config_with(
        base,
        overlays,
        EXPERIMENT_TOP_LEVEL_SECTIONS,
        overrides,
        apply_overrides,
        validate_structural,
    )
}

pub fn load_diff_run_config(
    base: &Path,
    overlays: &[PathBuf],
    overrides: &CliOverrides,
) -> Result<DiffRunConfig, ConfigError> {
    load_config_with(
        base,
        overlays,
        DIFF_TOP_LEVEL_SECTIONS,
        overrides,
        apply_overrides_diff,
        validate_diff_run_config,
    )
}

pub fn load_diff_spike_run_config(
    base: &Path,
    overlays: &[PathBuf],
    overrides: &CliOverrides,
) -> Result<DiffSpikeRunConfig, ConfigError> {
    load_config_with(
        base,
        overlays,
        DIFF_SPIKE_TOP_LEVEL_SECTIONS,
        overrides,
        apply_overrides_diff_spike,
        validate_diff_spike_run_config,
    )
}

pub fn load_replay_run_config(
    base: &Path,
    overlays: &[PathBuf],
    overrides: &CliOverrides,
) -> Result<ReplayRunConfig, ConfigError> {
    load_config_with(
        base,
        overlays,
        REPLAY_TOP_LEVEL_SECTIONS,
        overrides,
        apply_overrides_replay,
        validate_replay_run_config,
    )
}

/// Matrix configs use a flat top-level table (`[matrix]` at the root), not the
/// layered-section shape of the run configs, so they are parsed directly.
const MATRIX_TOP_LEVEL_SECTIONS: &[&str] = &["matrix"];

/// Load and validate a declarative matrix config.
pub fn load_matrix_config(path: &Path) -> Result<MatrixConfig, ConfigError> {
    let table = read_toml_table(path)?;
    enforce_top_level_keys(&table, path, MATRIX_TOP_LEVEL_SECTIONS)?;
    let cfg: MatrixConfig = table
        .get("matrix")
        .cloned()
        .ok_or_else(|| ConfigError::UnknownTopLevelSection {
            path: path.to_path_buf(),
            section: "<root>".to_string(),
            expected: MATRIX_TOP_LEVEL_SECTIONS,
        })?
        .try_into()
        .map_err(|source| ConfigError::Materialize { source })?;
    validate_matrix_config(&cfg)?;
    Ok(cfg)
}

/// Parse a matrix config from an inline string (tests, snapshots).
pub fn parse_matrix_config(content: &str) -> Result<MatrixConfig, ConfigError> {
    let value: Value = toml::from_str(content).map_err(|source| ConfigError::ParseToml {
        path: PathBuf::from("<inline>"),
        source,
    })?;
    let table = match value {
        Value::Table(t) => t,
        _ => {
            return Err(ConfigError::NonTableTopLevel {
                path: PathBuf::from("<inline>"),
                key: "<root>".to_string(),
            });
        }
    };
    enforce_top_level_keys(&table, Path::new("<inline>"), MATRIX_TOP_LEVEL_SECTIONS)?;
    let cfg: MatrixConfig = table
        .get("matrix")
        .cloned()
        .ok_or_else(|| ConfigError::UnknownTopLevelSection {
            path: PathBuf::from("<inline>"),
            section: "<root>".to_string(),
            expected: MATRIX_TOP_LEVEL_SECTIONS,
        })?
        .try_into()
        .map_err(|source| ConfigError::Materialize { source })?;
    validate_matrix_config(&cfg)?;
    Ok(cfg)
}

fn load_config_with<T>(
    base: &Path,
    overlays: &[PathBuf],
    allowed_sections: &'static [&'static str],
    overrides: &CliOverrides,
    apply_fn: fn(&mut T, &CliOverrides),
    validate_fn: fn(&T) -> Result<(), ValidationError>,
) -> Result<T, ConfigError>
where
    T: DeserializeOwned,
{
    let mut merged = read_toml_table(base)?;
    enforce_top_level_keys(&merged, base, allowed_sections)?;

    for overlay in overlays {
        let layer = read_toml_table(overlay)?;
        enforce_top_level_keys(&layer, overlay, allowed_sections)?;
        for (key, value) in layer {
            merged.insert(key, value);
        }
    }

    let mut cfg: T = Value::Table(merged)
        .try_into()
        .map_err(|source| ConfigError::Materialize { source })?;

    apply_fn(&mut cfg, overrides);
    validate_fn(&cfg)?;
    Ok(cfg)
}

/// Parse a stand-alone configuration string (no overlays, no overrides). Useful
/// in tests and for snapshot fixtures.
pub fn parse_experiment_config(content: &str) -> Result<ExperimentConfig, ConfigError> {
    parse_config_with(content, EXPERIMENT_TOP_LEVEL_SECTIONS, validate_structural)
}

pub fn parse_diff_run_config(content: &str) -> Result<DiffRunConfig, ConfigError> {
    parse_config_with(content, DIFF_TOP_LEVEL_SECTIONS, validate_diff_run_config)
}

pub fn parse_diff_spike_run_config(content: &str) -> Result<DiffSpikeRunConfig, ConfigError> {
    parse_config_with(
        content,
        DIFF_SPIKE_TOP_LEVEL_SECTIONS,
        validate_diff_spike_run_config,
    )
}

pub fn parse_replay_run_config(content: &str) -> Result<ReplayRunConfig, ConfigError> {
    parse_config_with(
        content,
        REPLAY_TOP_LEVEL_SECTIONS,
        validate_replay_run_config,
    )
}

fn parse_config_with<T>(
    content: &str,
    allowed_sections: &'static [&'static str],
    validate_fn: fn(&T) -> Result<(), ValidationError>,
) -> Result<T, ConfigError>
where
    T: DeserializeOwned,
{
    let value: Value = toml::from_str(content).map_err(|source| ConfigError::ParseToml {
        path: PathBuf::from("<inline>"),
        source,
    })?;
    let table = match value {
        Value::Table(t) => t,
        _ => {
            return Err(ConfigError::NonTableTopLevel {
                path: PathBuf::from("<inline>"),
                key: "<root>".to_string(),
            });
        }
    };
    enforce_top_level_keys(&table, Path::new("<inline>"), allowed_sections)?;
    let cfg: T = Value::Table(table)
        .try_into()
        .map_err(|source| ConfigError::Materialize { source })?;
    validate_fn(&cfg)?;
    Ok(cfg)
}

fn read_toml_table(path: &Path) -> Result<toml::Table, ConfigError> {
    let raw = fs::read_to_string(path).map_err(|source| ConfigError::Read {
        path: path.to_path_buf(),
        source,
    })?;
    let value: Value = toml::from_str(&raw).map_err(|source| ConfigError::ParseToml {
        path: path.to_path_buf(),
        source,
    })?;
    match value {
        Value::Table(t) => Ok(t),
        _ => Err(ConfigError::NonTableTopLevel {
            path: path.to_path_buf(),
            key: "<root>".to_string(),
        }),
    }
}

fn enforce_top_level_keys(
    table: &toml::Table,
    path: &Path,
    allowed_sections: &'static [&'static str],
) -> Result<(), ConfigError> {
    for (key, value) in table {
        if !allowed_sections.contains(&key.as_str()) {
            return Err(ConfigError::UnknownTopLevelSection {
                path: path.to_path_buf(),
                section: key.clone(),
                expected: allowed_sections,
            });
        }
        if !matches!(value, Value::Table(_)) {
            return Err(ConfigError::NonTableTopLevel {
                path: path.to_path_buf(),
                key: key.clone(),
            });
        }
    }
    Ok(())
}

fn apply_overrides(cfg: &mut ExperimentConfig, overrides: &CliOverrides) {
    if let Some(selected) = &overrides.cores {
        cfg.cores.selected = selected.clone();
    }
    if let Some(concurrency) = overrides.concurrency {
        cfg.cores.concurrency = concurrency;
    }
    if let Some(seed) = overrides.seed {
        cfg.runner.seed = Some(seed);
    }
    if let Some(path) = &overrides.dedup_database_path {
        cfg.reporting.dedup.database_path = Some(path.clone());
    }
    if let Some(path) = &overrides.replay_testcase_path {
        let replay = cfg.runner.replay.get_or_insert_with(ReplayConfig::default);
        replay.testcase_path = path.clone();
    }
    if let Some(run_mode) = overrides.run_mode {
        if let Some(replay) = cfg.runner.replay.as_mut() {
            replay.run_mode = run_mode;
        }
        if let Some(diff) = cfg.runner.diff.as_mut() {
            diff.run_mode = run_mode;
        }
        if let Some(diff_spike) = cfg.runner.diff_spike.as_mut() {
            diff_spike.run_mode = run_mode;
        }
    }
    if let Some(max_cases) = overrides.max_cases {
        if let Some(rd) = cfg.runner.diff.as_mut() {
            rd.max_cases = max_cases;
        }
        if let Some(ds) = cfg.runner.diff_spike.as_mut() {
            ds.max_cases = max_cases;
        }
    }
    if let Some(max_reduction_rounds) = overrides.max_reduction_rounds {
        if let Some(rd) = cfg.runner.diff.as_mut() {
            rd.max_reduction_rounds = max_reduction_rounds;
        }
        if let Some(ds) = cfg.runner.diff_spike.as_mut() {
            ds.max_reduction_rounds = max_reduction_rounds;
        }
    }
    // `run_dir` is consumed by callers directly; we keep it on `CliOverrides`
    // as a carrier and do not write it into the config struct.
    let _ = &overrides.run_dir;
}

fn apply_overrides_diff(cfg: &mut DiffRunConfig, overrides: &CliOverrides) {
    if let Some(selected) = &overrides.cores {
        cfg.cores.selected = selected.clone();
    }
    if let Some(concurrency) = overrides.concurrency {
        cfg.cores.concurrency = concurrency;
    }
    if let Some(seed) = overrides.seed {
        cfg.runner.seed = Some(seed);
    }
    if let Some(path) = &overrides.dedup_database_path {
        cfg.reporting.dedup.database_path = Some(path.clone());
    }
    if let Some(max_cases) = overrides.max_cases {
        cfg.runner.diff.max_cases = max_cases;
    }
    if let Some(max_reduction_rounds) = overrides.max_reduction_rounds {
        cfg.runner.diff.max_reduction_rounds = max_reduction_rounds;
    }
    if let Some(run_mode) = overrides.run_mode {
        cfg.runner.diff.run_mode = run_mode;
    }
    let _ = &overrides.run_dir;
}

fn apply_overrides_diff_spike(cfg: &mut DiffSpikeRunConfig, overrides: &CliOverrides) {
    if let Some(selected) = &overrides.cores {
        cfg.targets.selected = selected.clone();
    }
    if let Some(concurrency) = overrides.concurrency {
        cfg.targets.concurrency = concurrency;
    }
    if let Some(seed) = overrides.seed {
        cfg.runner.seed = Some(seed);
    }
    if let Some(path) = &overrides.dedup_database_path {
        cfg.reporting.dedup.database_path = Some(path.clone());
    }
    if let Some(max_cases) = overrides.max_cases {
        cfg.runner.diff_spike.max_cases = max_cases;
    }
    if let Some(max_reduction_rounds) = overrides.max_reduction_rounds {
        cfg.runner.diff_spike.max_reduction_rounds = max_reduction_rounds;
    }
    if let Some(run_mode) = overrides.run_mode {
        cfg.runner.diff_spike.run_mode = run_mode;
    }
    let _ = &overrides.run_dir;
}

fn apply_overrides_replay(cfg: &mut ReplayRunConfig, overrides: &CliOverrides) {
    if let Some(path) = &overrides.replay_testcase_path {
        cfg.replay.testcase_path = path.clone();
    }
    if let Some(run_mode) = overrides.run_mode {
        cfg.replay.run_mode = run_mode;
    }
    if let Some(path) = &overrides.dedup_database_path {
        cfg.reporting.dedup.database_path = Some(path.clone());
    }
    let _ = &overrides.run_dir;
}
