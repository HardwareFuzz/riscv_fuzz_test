use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use clap::{Args, ValueEnum};
use riscv_fuzz_diff::{
    FinalizedRvwmoWindow, RvwmoCandidateDisposition, RvwmoExactSourceManifest,
    RvwmoFeature, RvwmoQueryStatus, RvwmoSingleExecutionModel, RvwmoSmtSolver,
    persist_rvwmo_query_artifacts, query_finalized_rvwmo_window,
    query_finalized_rvwmo_window_builtin_exact,
};
use serde::de::DeserializeOwned;

use crate::cli_main_impl::{CliError, Result, ResultExt};

#[derive(Debug, Args)]
pub(super) struct RvwmoQueryArgs {
    /// JSON identity and PC ranges for the exact finalized paired window.
    #[arg(long = "window-json")]
    window_json: PathBuf,

    /// Caller-supplied one-execution SMT model JSON. Its UNSAT result remains model-scoped.
    #[arg(long = "model-json")]
    model_json: Option<PathBuf>,

    /// Use the in-tree exact RVWMO subset (RV32/64I, forward acyclic flow,
    /// private/frozen scalar memory only).
    #[arg(long = "builtin-exact")]
    builtin_exact: bool,

    /// Exact source/initial-state manifest whose raw JSON SHA-256 is bound by window-json.
    #[arg(long = "exact-manifest-json")]
    exact_manifest_json: Option<PathBuf>,

    /// Final linked ELF whose SHA-256 is bound by window-json and whose instruction bytes are checked.
    #[arg(long = "final-elf")]
    final_elf: Option<PathBuf>,

    /// Complete feature set used by the finalized window; repeat or pass a comma-separated list.
    #[arg(long = "required-feature", value_enum, value_delimiter = ',')]
    required_features: Vec<RvwmoFeatureArg>,

    /// Solver executable, for example `z3` or `cvc5`.
    #[arg(long = "solver-program")]
    solver_program: PathBuf,

    /// One argument passed to the solver; repeat for each argument (including options such as `-in`).
    #[arg(long = "solver-arg", action = clap::ArgAction::Append, allow_hyphen_values = true)]
    solver_args: Vec<String>,

    /// Hard wall-clock timeout for the solver process, in milliseconds.
    #[arg(long = "timeout-ms")]
    timeout_ms: u64,

    /// Root directory for durable report, generated query, solver output, and SAT witness artifacts.
    #[arg(long = "artifact-root")]
    artifact_root: PathBuf,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum RvwmoFeatureArg {
    #[value(name = "integer_base")]
    IntegerBase,
    #[value(name = "scalar_memory")]
    ScalarMemory,
    #[value(name = "atomics")]
    Atomics,
    #[value(name = "branches")]
    Branches,
    #[value(name = "traps_and_skip")]
    TrapsAndSkip,
    #[value(name = "floating_point")]
    FloatingPoint,
    #[value(name = "vector")]
    Vector,
    #[value(name = "csr")]
    Csr,
    #[value(name = "privileged_state")]
    PrivilegedState,
    #[value(name = "virtual_memory")]
    VirtualMemory,
    #[value(name = "code_publication")]
    CodePublication,
    #[value(name = "cache_management")]
    CacheManagement,
    #[value(name = "external_nondeterminism")]
    ExternalNondeterminism,
}

impl From<RvwmoFeatureArg> for RvwmoFeature {
    fn from(value: RvwmoFeatureArg) -> Self {
        match value {
            RvwmoFeatureArg::IntegerBase => Self::IntegerBase,
            RvwmoFeatureArg::ScalarMemory => Self::ScalarMemory,
            RvwmoFeatureArg::Atomics => Self::Atomics,
            RvwmoFeatureArg::Branches => Self::Branches,
            RvwmoFeatureArg::TrapsAndSkip => Self::TrapsAndSkip,
            RvwmoFeatureArg::FloatingPoint => Self::FloatingPoint,
            RvwmoFeatureArg::Vector => Self::Vector,
            RvwmoFeatureArg::Csr => Self::Csr,
            RvwmoFeatureArg::PrivilegedState => Self::PrivilegedState,
            RvwmoFeatureArg::VirtualMemory => Self::VirtualMemory,
            RvwmoFeatureArg::CodePublication => Self::CodePublication,
            RvwmoFeatureArg::CacheManagement => Self::CacheManagement,
            RvwmoFeatureArg::ExternalNondeterminism => Self::ExternalNondeterminism,
        }
    }
}

pub(super) fn run_rvwmo_query(args: RvwmoQueryArgs) -> Result<()> {
    let window_path = crate::cli_main_impl::absolutize_path(args.window_json)?;
    let artifact_root = crate::cli_main_impl::absolutize_path(args.artifact_root)?;

    let (window, window_json_bytes): (FinalizedRvwmoWindow, Vec<u8>) =
        read_json(&window_path, "finalized RVWMO window")?;
    let solver = RvwmoSmtSolver {
        program: args.solver_program,
        args: args.solver_args,
        timeout_ms: args.timeout_ms,
    };

    let mut source_snapshot = None;
    let mut elf_snapshot = None;
    let mut model_snapshot = None;
    let report = if args.builtin_exact {
        if args.model_json.is_some() {
            return Err(CliError::new("--builtin-exact cannot be combined with --model-json"));
        }
        if !args.required_features.is_empty() {
            return Err(CliError::new("--builtin-exact derives its required features from final ELF instructions; omit --required-feature"));
        }
        let manifest_path = args.exact_manifest_json
            .ok_or_else(|| CliError::new("--builtin-exact requires --exact-manifest-json"))?;
        let elf_path = args.final_elf
            .ok_or_else(|| CliError::new("--builtin-exact requires --final-elf"))?;
        let manifest_path = crate::cli_main_impl::absolutize_path(manifest_path)?;
        let elf_path = crate::cli_main_impl::absolutize_path(elf_path)?;
        let (manifest, manifest_bytes): (RvwmoExactSourceManifest, Vec<u8>) =
            read_json(&manifest_path, "built-in exact RVWMO source manifest")?;
        let elf_bytes = fs::read(&elf_path)
            .with_context(|| format!("failed to read final ELF at {}", elf_path.display()))?;
        let report = query_finalized_rvwmo_window_builtin_exact(
            window,
            &manifest,
            &manifest_bytes,
            &elf_bytes,
            Some(&solver),
        );
        source_snapshot = Some(manifest_bytes);
        elf_snapshot = Some(elf_bytes);
        report
    } else {
        if args.exact_manifest_json.is_some() || args.final_elf.is_some() {
            return Err(CliError::new("--exact-manifest-json and --final-elf require --builtin-exact"));
        }
        let model_path = args.model_json
            .ok_or_else(|| CliError::new("caller-supplied model mode requires --model-json"))?;
        if args.required_features.is_empty() {
            return Err(CliError::new("caller-supplied model mode requires at least one --required-feature"));
        }
        let model_path = crate::cli_main_impl::absolutize_path(model_path)?;
        let (model, model_json_bytes): (RvwmoSingleExecutionModel, Vec<u8>) =
            read_json(&model_path, "one-execution RVWMO model")?;
        let required_features = args.required_features.into_iter().map(RvwmoFeature::from).collect::<BTreeSet<_>>();
        model_snapshot = Some(model_json_bytes);
        query_finalized_rvwmo_window(window, required_features, Some(&model), Some(&solver))
    };
    let artifact_dir = persist_rvwmo_query_artifacts(&report, &artifact_root)
        .map_err(|error| CliError::new(format!("failed to persist RVWMO query artifacts: {error}")))?;
    persist_input_snapshot(
        &artifact_dir.join("finalized-window.json"),
        &window_json_bytes,
    )?;
    if let Some(bytes) = source_snapshot {
        persist_input_snapshot(&artifact_dir.join("exact-source-manifest.json"), &bytes)?;
    }
    if let Some(bytes) = elf_snapshot {
        persist_input_snapshot(&artifact_dir.join("final-elf.elf"), &bytes)?;
    }
    if let Some(bytes) = model_snapshot {
        persist_input_snapshot(&artifact_dir.join("one-execution-model.json"), &bytes)?;
    }

    // Preserve a directly addressable SAT witness in addition to the complete
    // solver transcript stored by the diff API. The API only reports SAT after
    // confirming the solver returned a model following the `sat` result.
    if report.solver_result == Some(riscv_fuzz_diff::RvwmoSolverResult::Sat) {
        if let Some(witness) = report.solver_output.as_deref() {
            let witness_path = artifact_dir.join("witness.txt");
            fs::write(&witness_path, witness).with_context(|| {
                format!("failed to persist RVWMO SAT witness to {}", witness_path.display())
            })?;
        }
    }

    let report_path = artifact_dir.join("report.json");
    println!(
        "RVWMO query status: {:?}; disposition: {:?}; report: {}",
        report.status,
        report.disposition,
        report_path.display()
    );

    match (&report.status, &report.disposition) {
        (RvwmoQueryStatus::UniquenessProven, RvwmoCandidateDisposition::Admit) => Ok(()),
        (RvwmoQueryStatus::UniquenessProven, RvwmoCandidateDisposition::FailClosed) => Err(
            CliError::new(format!(
                "RVWMO query returned an inconsistent proof disposition; candidate remains fail-closed (report: {})",
                report_path.display()
            )),
        ),
        (RvwmoQueryStatus::UniquenessProven, RvwmoCandidateDisposition::Reject) => Err(
            CliError::new(format!(
                "RVWMO query returned an inconsistent proof disposition; candidate was rejected (report: {})",
                report_path.display()
            )),
        ),
        (_, RvwmoCandidateDisposition::Admit) => Err(CliError::new(format!(
            "RVWMO query returned an inconsistent admission disposition without a uniqueness proof (report: {})",
            report_path.display()
        ))),
        (_, RvwmoCandidateDisposition::Reject) => Err(CliError::new(format!(
            "RVWMO two-execution query rejected the candidate: {}; artifacts: {}",
            report.reason,
            artifact_dir.display()
        ))),
        (_, RvwmoCandidateDisposition::FailClosed) => Err(CliError::new(format!(
            "RVWMO query did not admit the candidate ({}): {}; artifacts: {}",
            status_label(&report.status),
            report.reason,
            artifact_dir.display()
        ))),
    }
}

fn read_json<T: DeserializeOwned>(path: &PathBuf, description: &str) -> Result<(T, Vec<u8>)> {
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read {description} JSON at {}", path.display()))?;
    let parsed = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse {description} JSON at {}", path.display()))?;
    Ok((parsed, bytes))
}

fn persist_input_snapshot(path: &PathBuf, bytes: &[u8]) -> Result<()> {
    fs::write(path, bytes)
        .with_context(|| format!("failed to persist RVWMO query input snapshot at {}", path.display()))
}

fn status_label(status: &RvwmoQueryStatus) -> &'static str {
    match status {
        RvwmoQueryStatus::SatDifferentObservations => "SAT_DIFFERENT_OBSERVATIONS",
        RvwmoQueryStatus::ModelScopedUnsat => "MODEL_SCOPED_UNSAT",
        RvwmoQueryStatus::UniquenessProven => "UNIQUENESS_PROVEN",
        RvwmoQueryStatus::Unknown => "UNKNOWN",
    }
}
