//! Bounded two-execution uniqueness queries for finalized fragment windows.
//!
//! Caller-authored formulas remain model-scoped. A separate in-tree exact
//! subset decodes final ELF bytes and a sealed initial-state manifest, then
//! admits only straight-line/forward-acyclic RV32/64I programs whose mutable
//! memory is hart-private and whose shared accessed memory is frozen. Its
//! exactness argument is independence plus RVWMO same-address ordering; it
//! does not enumerate SC schedules or model arbitrary shared-memory RVWMO.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

pub const RVWMO_SPEC_REVISION: &str = "20260120";
const QUERY_SCHEMA_VERSION: u32 = 2;

/// ISA/platform capabilities whose semantics a bounded execution encoding
/// may need to model. The window builder must report every capability used by
/// the final linked stream; a missing capability makes the result UNKNOWN.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RvwmoFeature {
    IntegerBase,
    ScalarMemory,
    Atomics,
    Branches,
    TrapsAndSkip,
    FloatingPoint,
    Vector,
    Csr,
    PrivilegedState,
    VirtualMemory,
    CodePublication,
    CacheManagement,
    ExternalNondeterminism,
}

/// Required projection of each bounded execution into ordinary architectural
/// observations. A `MemoryWriteTrace` term must include every logical store's
/// presence, per-hart logical-site order, physical byte addresses, masks and
/// values; global cross-hart commit interleaving is intentionally not compared.
/// `GprWriteTrace` must include every ordinary write, including overwritten
/// values and write presence.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RvwmoObservationKind {
    GprWriteTrace,
    MemoryWriteTrace,
    ExceptionOutcome,
    NormalTermination,
}

/// Relationship between the executions represented by the provided model
/// and all legal executions of the declared profile. This is a caller/model
/// producer declaration; the wrapper checks that it is present and applies
/// the right tri-state interpretation, but it cannot prove the declaration.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RvwmoModelRelation {
    /// Exactly all legal executions of the declared bounded profile.
    Exact,
    /// Includes every legal execution, possibly with additional executions.
    /// UNSAT remains useful; SAT is only a potential counterexample.
    SoundOverApproximation,
    /// Every represented execution is legal, but some legal executions may be
    /// omitted. SAT is a counterexample; UNSAT cannot establish uniqueness.
    SoundUnderApproximation,
    /// No sound inclusion/completeness relation has been established.
    Unspecified,
}

/// Exact identity of a paired fragment window after final ELF linking.
/// Digests are supplied by the caller and must bind the source manifest, both
/// hart seals and the linked instruction bytes/ranges. The query API requires
/// all these identities before it will invoke a solver.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FinalizedRvwmoWindow {
    pub fragment_instance_id: String,
    pub source_manifest_digest: String,
    pub linked_elf_digest: String,
    pub sealed_window_digest: String,
    pub xlen: u16,
    pub harts: Vec<FinalizedHartWindow>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FinalizedHartWindow {
    pub hart_id: u32,
    pub start_pc: u64,
    pub end_pc: u64,
    pub instruction_stream_digest: String,
}

/// Reviewed source-to-final-image input for the built-in exact subset.
/// `source_manifest_digest` on [`FinalizedRvwmoWindow`] is SHA-256 of the
/// exact JSON bytes supplied to the query. Those bytes include the initial
/// architectural state, all linked instruction words, and the byte-object
/// permissions/initial contents used below.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RvwmoExactSourceManifest {
    pub schema_version: u32,
    pub fragment_instance_id: String,
    pub sealed_window_digest: String,
    pub spec_revision: String,
    pub xlen: u16,
    /// The supported built-in profile requires bare identity mapping. A
    /// different value is rejected instead of being interpreted as a hint.
    pub address_space: RvwmoExactAddressSpace,
    pub environment: RvwmoExactEnvironment,
    pub harts: Vec<RvwmoExactHartProgram>,
    pub memory_objects: Vec<RvwmoExactMemoryObject>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RvwmoExactAddressSpace {
    BareIdentityPhysical,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RvwmoExactEnvironment {
    pub machine_mode: bool,
    pub satp_zero: bool,
    pub mprv_disabled: bool,
    pub interrupts_and_async_traps_disabled: bool,
    pub all_memory_is_accessible_normal_idempotent_ram: bool,
    pub no_external_memory_agents: bool,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RvwmoExactHartProgram {
    pub hart_id: u32,
    /// Complete x0..x31 entry state. x0 must be zero.
    pub initial_gprs: Vec<u64>,
    /// One direct, uncompressed 32-bit final-ELF instruction per aligned PC
    /// in the sealed half-open range.
    pub instructions: Vec<RvwmoExactInstruction>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RvwmoExactInstruction {
    pub pc: u64,
    pub encoding: u32,
    pub byte_len: u8,
    pub logical_site_id: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RvwmoExactMemoryObject {
    pub object_id: String,
    pub base: u64,
    /// Initial bytes are explicit and complete; sparse or uninitialized
    /// objects are outside the built-in proof domain.
    pub initial_bytes: Vec<u8>,
    pub role: RvwmoExactMemoryRole,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "hart_id", rename_all = "snake_case", deny_unknown_fields)]
pub enum RvwmoExactMemoryRole {
    Private(u32),
    FrozenReadOnly,
}

/// Why an in-tree model is allowed to claim exactness. The emitted report
/// records this evidence and the two digests it was checked against.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BuiltInRvwmoExactEvidence {
    pub encoder_id: String,
    pub encoder_version: String,
    pub spec_revision: String,
    pub source_manifest_sha256: String,
    pub linked_elf_sha256: String,
    pub exactness_basis: String,
    /// The accepted environment flags are checked for their required values
    /// but are not independently sourced from a runner/profile artifact.
    /// This field prevents the query report from implying that ELF identity
    /// also authenticates the execution environment.
    #[serde(default)]
    pub environment_provenance_status: String,
    /// True only when the required environment facts have been matched to a
    /// trusted generation/provider/runner artifact. Current exact-manifest
    /// queries set this false and cannot admit a candidate.
    #[serde(default)]
    pub environment_provenance_verified: bool,
    /// Field-by-field source audit for the environment and concrete entry
    /// state required by this bounded model. Missing or unbound entries keep
    /// `environment_provenance_verified` false.
    #[serde(default)]
    pub environment_field_provenance: Vec<RvwmoEnvironmentFieldProvenance>,
    pub admitted_instruction_count: usize,
    pub executed_instruction_count_by_hart: BTreeMap<u32, usize>,
    pub memory_object_count: usize,
    pub normal_termination_preflight: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RvwmoEnvironmentFieldProvenance {
    pub field: String,
    /// One of `manifest_bound_caller_assertion`, `provider_fact_unbound`,
    /// `partial_provider_fact_unbound`, or `source_missing`.
    pub status: String,
    pub source_identity: Option<String>,
    pub source_fingerprint_algorithm: Option<String>,
    pub source_fingerprint: Option<String>,
    pub details: String,
}

/// A zero-arity SMT constant in the one-execution model. Sorts are restricted
/// to Boolean, bit-vector and array sorts so the generated query uses
/// `QF_AUFBV` and does not silently rely on unsupported quantified theories.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RvwmoSmtConstant {
    pub name: String,
    pub sort: String,
    pub scope: RvwmoSmtConstantScope,
}

/// Initial-state constants are shared between both copies. Execution choices
/// represent legal nondeterministic choices of one run and are copied apart.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RvwmoSmtConstantScope {
    SharedInitialState,
    PerExecutionChoice,
}

/// One observation term from a single legal execution. Its stable key is
/// compared across both copies; multiple terms of one kind may describe
/// independent architectural fields.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RvwmoSmtObservation {
    pub key: String,
    pub kind: RvwmoObservationKind,
    pub sort: String,
    pub term: String,
}

/// The one-execution RVWMO model supplied by a reviewed model producer.
/// `constraints` and observation terms are SMT-LIB expressions over `constants`.
/// The wrapper creates two disjoint copies and compares the complete required
/// architectural projection. This is intentionally not derived from source
/// strings or a single reference-CPU execution.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RvwmoSingleExecutionModel {
    pub model_id: String,
    pub model_version: String,
    pub spec_revision: String,
    pub xlen: u16,
    pub hart_count: u8,
    pub sealed_window_digest: String,
    pub supported_features: BTreeSet<RvwmoFeature>,
    pub relation: RvwmoModelRelation,
    /// Must be true only when the observations include every compared
    /// ordinary register/memory write and the ordinary exception/path result.
    pub complete_architectural_projection: bool,
    /// Must be true only when every fixed initial-state/profile input is
    /// represented by shared constants or identical literals in both copies.
    pub complete_shared_initial_state: bool,
    pub constants: Vec<RvwmoSmtConstant>,
    pub constraints: Vec<String>,
    pub observations: Vec<RvwmoSmtObservation>,
}

/// External solver command. Typical values are `z3 -in -smt2` or
/// `cvc5 --lang smt2`; the process is killed after `timeout_ms`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RvwmoSmtSolver {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub timeout_ms: u64,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RvwmoQueryStatus {
    /// A satisfying pair of modeled executions differs in a required
    /// observation. The candidate is rejected conservatively. Whether this is
    /// a concrete RVWMO counterexample depends on the declared model relation.
    SatDifferentObservations,
    /// The external formula was UNSAT under its caller-supplied declarations.
    /// This is explicitly not a uniqueness proof and never admits a candidate.
    ModelScopedUnsat,
    /// Reserved for the in-tree exact subset after identity binding,
    /// normal-completion preflight, an UNSAT two-copy disagreement query, and
    /// trusted environment provenance. The current query path does not yet
    /// provide that provenance and therefore fails closed.
    UniquenessProven,
    /// Missing/unsupported model, malformed input, solver failure/timeout, or
    /// an inconclusive model relation. This status never admits a candidate.
    Unknown,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RvwmoCandidateDisposition {
    Reject,
    FailClosed,
    /// The built-in exact model proved uniqueness for the admitted bounded
    /// profile and this exact final image.
    Admit,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RvwmoSolverResult {
    Sat,
    Unsat,
    Unknown,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RvwmoSatWitnessStrength {
    ConcreteUnderDeclaredModel,
    PotentialOnlyBecauseModelMayOverApproximate,
    NotEstablished,
}

/// Serializable evidence for a single finalized-window query. `smt2_query`
/// and `solver_output` preserve the exact external query and SAT witness for
/// replay; they are also written by [`persist_rvwmo_query_artifacts`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RvwmoUniquenessReport {
    pub schema_version: u32,
    pub window: FinalizedRvwmoWindow,
    pub status: RvwmoQueryStatus,
    /// Raw formula result, kept separate from the semantic uniqueness claim.
    pub solver_result: Option<RvwmoSolverResult>,
    pub disposition: RvwmoCandidateDisposition,
    pub sat_witness_strength: Option<RvwmoSatWitnessStrength>,
    /// Result of a separate satisfiability query requiring normal completion.
    /// The pairwise query does not run unless this precondition is SAT.
    #[serde(default)]
    pub completion_preflight_result: Option<RvwmoSolverResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_preflight_smt2: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_preflight_output: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_preflight_exit_code: Option<i32>,
    pub model_id: Option<String>,
    pub model_version: Option<String>,
    pub model_relation: Option<RvwmoModelRelation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub built_in_exact_evidence: Option<BuiltInRvwmoExactEvidence>,
    pub reason: String,
    pub required_features: BTreeSet<RvwmoFeature>,
    pub missing_features: BTreeSet<RvwmoFeature>,
    pub smt2_query: Option<String>,
    pub solver_program: Option<String>,
    pub solver_output: Option<String>,
    pub solver_exit_code: Option<i32>,
}

/// Require a normally-completing execution, then build a two-copy SMT-LIB query
/// and run the external solver. Caller-supplied UNSAT remains model-scoped;
/// this function never admits a fragment. The separate
/// [`query_finalized_rvwmo_window_builtin_exact`] entry point owns exact-model
/// construction and is the only path that can return `UniquenessProven`.
pub fn query_finalized_rvwmo_window(
    window: FinalizedRvwmoWindow,
    required_features: BTreeSet<RvwmoFeature>,
    model: Option<&RvwmoSingleExecutionModel>,
    solver: Option<&RvwmoSmtSolver>,
) -> RvwmoUniquenessReport {
    let mut report = unknown_report(
        window,
        required_features,
        "no two-execution model has been supplied",
    );
    if let Err(reason) = validate_finalized_window(&report.window) {
        report.reason = reason;
        return report;
    }
    let Some(model) = model else {
        return report;
    };
    report.model_id = Some(model.model_id.clone());
    report.model_version = Some(model.model_version.clone());
    report.model_relation = Some(model.relation);

    if model.spec_revision != RVWMO_SPEC_REVISION {
        report.reason = format!(
            "model RVWMO revision {} is unsupported; this boundary is pinned to {}",
            model.spec_revision, RVWMO_SPEC_REVISION
        );
        return report;
    }
    if model.xlen != report.window.xlen || model.hart_count != 2 {
        report.reason = format!(
            "model profile XLEN/hart count ({}/{}) does not match the finalized dual-hart window ({}/2)",
            model.xlen, model.hart_count, report.window.xlen
        );
        return report;
    }
    if model.sealed_window_digest != report.window.sealed_window_digest {
        report.reason = "model digest does not bind this exact finalized sealed window".into();
        return report;
    }
    report.missing_features = report
        .required_features
        .difference(&model.supported_features)
        .copied()
        .collect();
    if !report.missing_features.is_empty() {
        report.reason = format!(
            "model does not declare support for every required finalized-window feature: {:?}",
            report.missing_features
        );
        return report;
    }
    if !model.complete_architectural_projection {
        report.reason = "model does not declare a complete ordinary-write/exception/path projection".into();
        return report;
    }
    if !model.complete_shared_initial_state {
        report.reason = "model does not declare that both copies use the same complete initial state/profile".into();
        return report;
    }
    if model.model_id.trim().is_empty() || model.model_version.trim().is_empty() {
        report.reason = "model identity/version is empty".into();
        return report;
    }
    if let Err(reason) = validate_single_execution_model(model) {
        report.reason = reason;
        return report;
    }
    let Some(solver) = solver else {
        report.reason = "no external SMT-LIB solver command is configured".into();
        return report;
    };
    if solver.timeout_ms == 0 {
        report.reason = "solver timeout must be positive".into();
        return report;
    }
    report.solver_program = Some(solver.program.display().to_string());

    let completion_query = match build_single_execution_completion_query(model) {
        Ok(query) => query,
        Err(reason) => {
            report.reason = reason;
            return report;
        }
    };
    report.completion_preflight_smt2 = Some(completion_query.clone());
    match run_smt_solver(solver, &completion_query) {
        Ok(output) => {
            report.completion_preflight_exit_code = output.exit_code;
            report.completion_preflight_output = Some(output.stdout.clone());
            match output.status {
                SmtResult::Sat => {
                    report.completion_preflight_result = Some(RvwmoSolverResult::Sat);
                }
                SmtResult::Unsat => {
                    report.completion_preflight_result = Some(RvwmoSolverResult::Unsat);
                    report.reason = "the declared single-execution model has no normally-completing execution; pairwise comparison was not run".into();
                    return report;
                }
                SmtResult::Unknown(reason) => {
                    report.completion_preflight_result = Some(RvwmoSolverResult::Unknown);
                    report.reason = format!("normal-completion preflight returned unknown: {reason}");
                    return report;
                }
            }
        }
        Err(reason) => {
            report.reason = format!("normal-completion preflight failed: {reason}");
            return report;
        }
    }

    let query = match build_two_execution_query(model) {
        Ok(query) => query,
        Err(reason) => {
            report.reason = reason;
            return report;
        }
    };
    report.smt2_query = Some(query.clone());

    match run_smt_solver(solver, &query) {
        Ok(output) => {
            report.solver_exit_code = output.exit_code;
            report.solver_output = Some(output.stdout.clone());
            match output.status {
                SmtResult::Sat => {
                    let strength = match model.relation {
                        RvwmoModelRelation::Exact | RvwmoModelRelation::SoundUnderApproximation => {
                            RvwmoSatWitnessStrength::ConcreteUnderDeclaredModel
                        }
                        RvwmoModelRelation::SoundOverApproximation => {
                            RvwmoSatWitnessStrength::PotentialOnlyBecauseModelMayOverApproximate
                        }
                        RvwmoModelRelation::Unspecified => {
                            RvwmoSatWitnessStrength::NotEstablished
                        }
                    };
                    report.status = RvwmoQueryStatus::SatDifferentObservations;
                    report.solver_result = Some(RvwmoSolverResult::Sat);
                    report.disposition = RvwmoCandidateDisposition::Reject;
                    report.sat_witness_strength = Some(strength);
                    report.reason = "the two-copy query is SAT; candidate rejected conservatively, with witness scope stated by the model relation".into();
                }
                SmtResult::Unsat => {
                    if matches!(
                        model.relation,
                        RvwmoModelRelation::Exact | RvwmoModelRelation::SoundOverApproximation
                    ) {
                        report.status = RvwmoQueryStatus::ModelScopedUnsat;
                        report.solver_result = Some(RvwmoSolverResult::Unsat);
                        report.disposition = RvwmoCandidateDisposition::FailClosed;
                        report.reason = "the caller-supplied formula is UNSAT under its declared model; no allowlisted semantic encoder exists, so this is not a uniqueness proof and does not admit the fragment".into();
                    } else {
                        report.status = RvwmoQueryStatus::Unknown;
                        report.solver_result = Some(RvwmoSolverResult::Unsat);
                        report.disposition = RvwmoCandidateDisposition::FailClosed;
                        report.reason = "the caller-supplied formula is UNSAT, but its under-approximate or unspecified relation cannot establish uniqueness".into();
                    }
                }
                SmtResult::Unknown(reason) => {
                    report.status = RvwmoQueryStatus::Unknown;
                    report.solver_result = Some(RvwmoSolverResult::Unknown);
                    report.disposition = RvwmoCandidateDisposition::FailClosed;
                    report.reason = format!("solver returned unknown: {reason}");
                }
            }
        }
        Err(reason) => {
            report.status = RvwmoQueryStatus::Unknown;
            report.solver_result = None;
            report.disposition = RvwmoCandidateDisposition::FailClosed;
            report.reason = reason;
        }
    }
    report
}

/// Build and query the in-tree exact subset directly from final ELF bytes and
/// their source manifest. This entry point never accepts a caller-provided
/// `Exact` relation: exactness is assigned only after the manifest hash,
/// linked ELF hash, instruction bytes, static execution, and memory-isolation
/// conditions have all been independently checked here. Environment facts
/// remain caller declarations until trusted runner provenance is connected,
/// so the current entry point retains conditional query evidence but fails
/// closed for candidate admission.
pub fn query_finalized_rvwmo_window_builtin_exact(
    window: FinalizedRvwmoWindow,
    source_manifest: &RvwmoExactSourceManifest,
    source_manifest_bytes: &[u8],
    final_elf_bytes: &[u8],
    solver: Option<&RvwmoSmtSolver>,
) -> RvwmoUniquenessReport {
    let parsed_manifest = match serde_json::from_slice::<RvwmoExactSourceManifest>(source_manifest_bytes) {
        Ok(parsed) => parsed,
        Err(error) => return unknown_report(window, BTreeSet::new(), &format!("source manifest bytes do not parse as the supplied exact manifest: {error}")),
    };
    if &parsed_manifest != source_manifest {
        return unknown_report(window, BTreeSet::new(), "typed source manifest differs from the exact manifest bytes whose digest is being checked");
    }
    let build = match build_builtin_exact_model(
        &window,
        source_manifest,
        source_manifest_bytes,
        final_elf_bytes,
    ) {
        Ok(build) => build,
        Err(reason) => return unknown_report(window, BTreeSet::new(), &reason),
    };
    let mut report = query_finalized_rvwmo_window(
        window,
        build.required_features,
        Some(&build.model),
        solver,
    );
    report.built_in_exact_evidence = Some(build.evidence);
    if report.status == RvwmoQueryStatus::ModelScopedUnsat
        && report.solver_result == Some(RvwmoSolverResult::Unsat)
        && report.completion_preflight_result == Some(RvwmoSolverResult::Sat)
        && report.built_in_exact_evidence.is_some()
    {
        if report
            .built_in_exact_evidence
            .as_ref()
            .is_some_and(|evidence| evidence.environment_provenance_verified)
        {
            report.status = RvwmoQueryStatus::UniquenessProven;
            report.disposition = RvwmoCandidateDisposition::Admit;
            report.reason = "the built-in exact RVWMO subset found no pair of normally completing executions with different ordinary architectural observations; this claim is limited to the hashed final image and provenance-bound admitted profile".into();
        } else {
            report.status = RvwmoQueryStatus::Unknown;
            report.disposition = RvwmoCandidateDisposition::FailClosed;
            report.reason = "the conditional built-in exact query found no differing normally completing pair under the caller-declared environment, but those environment facts are not bound to trusted generation/provider/runner provenance; candidate admission is fail-closed".into();
        }
    }
    report
}

struct BuiltInExactBuild {
    model: RvwmoSingleExecutionModel,
    required_features: BTreeSet<RvwmoFeature>,
    evidence: BuiltInRvwmoExactEvidence,
}

fn build_builtin_exact_model(
    window: &FinalizedRvwmoWindow,
    manifest: &RvwmoExactSourceManifest,
    manifest_bytes: &[u8],
    elf_bytes: &[u8],
) -> Result<BuiltInExactBuild, String> {
    validate_finalized_window(window)?;
    if manifest.schema_version != 1 {
        return Err(format!(
            "built-in exact manifest schema {} is unsupported (expected 1)",
            manifest.schema_version
        ));
    }
    if manifest.spec_revision != RVWMO_SPEC_REVISION {
        return Err(format!(
            "built-in exact encoder is pinned to RVWMO {}, manifest declares {}",
            RVWMO_SPEC_REVISION, manifest.spec_revision
        ));
    }
    if manifest.address_space != RvwmoExactAddressSpace::BareIdentityPhysical {
        return Err("built-in exact subset requires bare identity physical addressing".into());
    }
    if !manifest.environment.machine_mode
        || !manifest.environment.satp_zero
        || !manifest.environment.mprv_disabled
        || !manifest.environment.interrupts_and_async_traps_disabled
        || !manifest.environment.all_memory_is_accessible_normal_idempotent_ram
        || !manifest.environment.no_external_memory_agents
    {
        return Err("built-in exact subset requires M-mode, satp=0, MPRV=0, masked asynchronous traps, accessible normal idempotent RAM, and no external memory agents".into());
    }
    if manifest.fragment_instance_id != window.fragment_instance_id
        || manifest.sealed_window_digest != window.sealed_window_digest
        || manifest.xlen != window.xlen
    {
        return Err("built-in exact source manifest identity/XLEN differs from the sealed window".into());
    }
    let source_digest = sha256_hex(manifest_bytes);
    if source_digest != window.source_manifest_digest.to_ascii_lowercase() {
        return Err("source-manifest SHA-256 does not match the finalized window identity".into());
    }
    let elf_digest = sha256_hex(elf_bytes);
    if elf_digest != window.linked_elf_digest.to_ascii_lowercase() {
        return Err("final ELF SHA-256 does not match the finalized window identity".into());
    }
    let elf = ElfImage::parse(elf_bytes)?;
    let expected_elf_class = if manifest.xlen == 32 { 1 } else { 2 };
    if elf.class != expected_elf_class {
        return Err(format!("ELF class {} does not match RV{} profile", elf.class, manifest.xlen));
    }
    let hart_windows = window
        .harts
        .iter()
        .map(|hart| (hart.hart_id, hart))
        .collect::<BTreeMap<_, _>>();
    let manifest_harts = manifest
        .harts
        .iter()
        .map(|hart| (hart.hart_id, hart))
        .collect::<BTreeMap<_, _>>();
    if hart_windows.len() != 2
        || manifest_harts.len() != 2
        || hart_windows.keys().copied().collect::<BTreeSet<_>>() != BTreeSet::from([0, 1])
        || manifest_harts.keys().copied().collect::<BTreeSet<_>>() != BTreeSet::from([0, 1])
    {
        return Err("built-in exact subset requires exactly manifest programs for harts 0 and 1".into());
    }
    for object in &manifest.memory_objects {
        let object_end = object.base.checked_add(object.initial_bytes.len() as u64)
            .ok_or_else(|| format!("memory object {} address range overflows", object.object_id))?;
        if let RvwmoExactMemoryRole::Private(owner) = object.role {
            if owner > 1 {
                return Err(format!("private object {} names unsupported owner hart {owner}", object.object_id));
            }
        }
        for hart in window.harts.iter() {
            if object.base < hart.end_pc && object_end > hart.start_pc {
                return Err(format!("memory object {} aliases hart {} sealed executable bytes", object.object_id, hart.hart_id));
            }
        }
    }
    let memory = ExactMemory::new(&manifest.memory_objects, manifest.xlen)?;
    let mut features = BTreeSet::from([RvwmoFeature::IntegerBase]);
    let mut observations = Vec::new();
    let mut admitted_instructions = 0usize;
    let mut executed_by_hart = BTreeMap::new();
    for hart_id in [0u32, 1u32] {
        let window_hart = hart_windows[&hart_id];
        let program = manifest_harts[&hart_id];
        validate_hart_program(window_hart, program, manifest.xlen, &elf)?;
        if program.instructions.iter().any(|instruction| matches!(instruction.encoding & 0x7f, 0x03 | 0x23)) {
            features.insert(RvwmoFeature::ScalarMemory);
        }
        if program.instructions.iter().any(|instruction| matches!(instruction.encoding & 0x7f, 0x63 | 0x6f)) {
            features.insert(RvwmoFeature::Branches);
        }
        let execution = execute_exact_hart(
            hart_id,
            window_hart,
            program,
            &memory,
            manifest.xlen,
        )?;
        admitted_instructions = admitted_instructions
            .checked_add(program.instructions.len())
            .ok_or_else(|| "instruction count overflow".to_string())?;
        executed_by_hart.insert(hart_id, execution.executed_instruction_count);
        observations.extend(execution.observations);
    }
    observations.push(RvwmoSmtObservation {
        key: "normal_termination".into(),
        kind: RvwmoObservationKind::NormalTermination,
        sort: "Bool".into(),
        term: "true".into(),
    });
    observations.push(RvwmoSmtObservation {
        key: "exception_outcome".into(),
        kind: RvwmoObservationKind::ExceptionOutcome,
        sort: "Bool".into(),
        term: "false".into(),
    });
    let model = RvwmoSingleExecutionModel {
        model_id: "builtin-rvwmo-exact-private-frozen".into(),
        model_version: "1".into(),
        spec_revision: RVWMO_SPEC_REVISION.into(),
        xlen: manifest.xlen,
        hart_count: 2,
        sealed_window_digest: window.sealed_window_digest.clone(),
        supported_features: features.clone(),
        relation: RvwmoModelRelation::Exact,
        complete_architectural_projection: true,
        complete_shared_initial_state: true,
        // All initial state and object bytes are fixed concrete literals in
        // the checked source manifest. There are no per-execution choices.
        constants: Vec::new(),
        constraints: vec!["true".into()],
        observations,
    };
    let evidence = BuiltInRvwmoExactEvidence {
        encoder_id: "builtin-rvwmo-exact-private-frozen".into(),
        encoder_version: "1".into(),
        spec_revision: RVWMO_SPEC_REVISION.into(),
        source_manifest_sha256: source_digest.clone(),
        linked_elf_sha256: elf_digest,
        exactness_basis: "acyclic deterministic per-hart control/data flow; complete concrete initial state; all mutable bytes belong to exactly one hart; all other accessed bytes are frozen; RVWMO may reorder independent accesses, while same-hart overlapping store/load ordering fixes every conflict-bearing value, so every legal completed execution has the same per-logical-instruction ordinary-write projection".into(),
        environment_provenance_status: "caller_declared_unverified: the exact manifest's environment flags are input assumptions; they are not bound to a generation bundle, provider configuration, runner profile, or execution trace".into(),
        environment_provenance_verified: false,
        environment_field_provenance: current_environment_field_provenance(&source_digest),
        admitted_instruction_count: admitted_instructions,
        executed_instruction_count_by_hart: executed_by_hart,
        memory_object_count: manifest.memory_objects.len(),
        normal_termination_preflight: "structural: only recognized non-trapping integer operations, forward acyclic branches, aligned mapped accesses, and an in-window/end-PC exit are admitted; SMT satisfiability preflight is still run before the pairwise query".into(),
    };
    Ok(BuiltInExactBuild {
        model,
        required_features: features,
        evidence,
    })
}

fn current_environment_field_provenance(
    source_manifest_sha256: &str,
) -> Vec<RvwmoEnvironmentFieldProvenance> {
    let manifest_assertion = |field: &str, details: &str| RvwmoEnvironmentFieldProvenance {
        field: field.to_owned(),
        status: "manifest_bound_caller_assertion".into(),
        source_identity: Some("RvwmoExactSourceManifest JSON bytes".into()),
        source_fingerprint_algorithm: Some("sha256".into()),
        source_fingerprint: Some(source_manifest_sha256.to_owned()),
        details: details.to_owned(),
    };
    let provider_fact = |field: &str,
                         status: &str,
                         source_identity: Option<&str>,
                         details: &str| RvwmoEnvironmentFieldProvenance {
        field: field.to_owned(),
        status: status.to_owned(),
        source_identity: source_identity.map(str::to_owned),
        source_fingerprint_algorithm: None,
        source_fingerprint: None,
        details: details.to_owned(),
    };

    vec![
        manifest_assertion(
            "initial_gprs",
            "all 32 values and x0 are structurally checked and bound to the manifest hash, but no provider entry-state snapshot or trace-to-window reconstruction is supplied",
        ),
        manifest_assertion(
            "initial_memory_objects",
            "complete bytes and roles are checked and bound to the manifest hash, but they are not cross-checked against generation-bundle resource artifacts or a runner memory image",
        ),
        manifest_assertion(
            "bare_identity_address_space",
            "the manifest enum and ELF ranges are checked, but the actual runner translation state is not bound to this query",
        ),
        provider_fact(
            "machine_mode",
            "provider_fact_unbound",
            Some("CorePluginMetadata.strict_multihart_facts.machine_mode_at_target_entry"),
            "the provider API exposes this optional fact and Spike currently reports true; the generation bundle does not snapshot its provider metadata identity/fingerprint and this query does not load that provider record",
        ),
        provider_fact(
            "satp_zero",
            "partial_provider_fact_unbound",
            Some("FragmentSystemEnvironmentFacts.fixed_satp_at_target_entry"),
            "the system-profile API can carry an optional fixed SATP value, but the generic exact query does not consume it or bind it to the actual generation/provider; no generic satp_zero fact is present",
        ),
        provider_fact(
            "mprv_disabled",
            "source_missing",
            None,
            "the provider metadata and execution-trace schemas inspected do not expose an entry MPRV fact or checkpoint",
        ),
        provider_fact(
            "interrupts_and_async_traps_disabled",
            "partial_provider_fact_unbound",
            Some("CorePluginMetadata.strict_multihart_facts.machine_interrupts_disabled_at_target_entry"),
            "the optional provider fact covers MIE and machine interrupt sources only; it does not attest every asynchronous trap source, and the generation bundle/query do not bind the fact",
        ),
        provider_fact(
            "all_memory_is_accessible_normal_idempotent_ram",
            "partial_provider_fact_unbound",
            Some("CorePluginMetadata.strict_multihart_facts.ordinary_ram_ranges"),
            "providers can publish ordinary RAM ranges, but these ranges are not in the generation bundle/query input, do not alone attest normal-idempotent attributes for every access, and are not checked against the manifest objects here",
        ),
        provider_fact(
            "no_external_memory_agents",
            "source_missing",
            None,
            "no inspected provider metadata or trace field excludes external agents; shared-main-memory coherence is a different property and is insufficient",
        ),
    ]
}

fn validate_hart_program(
    window: &FinalizedHartWindow,
    program: &RvwmoExactHartProgram,
    xlen: u16,
    elf: &ElfImage<'_>,
) -> Result<(), String> {
    if window.hart_id != program.hart_id {
        return Err(format!("manifest hart {} does not match finalized hart", program.hart_id));
    }
    if program.initial_gprs.len() != 32 || program.initial_gprs[0] != 0 {
        return Err(format!("hart {} must provide all 32 GPRs with x0=0", program.hart_id));
    }
    if xlen == 32 && window.end_pc > u32::MAX as u64 {
        return Err(format!("hart {} final PC range exceeds RV32", program.hart_id));
    }
    if xlen == 32 && program.initial_gprs.iter().any(|value| *value > u32::MAX as u64) {
        return Err(format!("hart {} initial GPR state contains a value wider than RV32", program.hart_id));
    }
    let span = window.end_pc - window.start_pc;
    if span % 4 != 0 || window.start_pc % 4 != 0 {
        return Err(format!("hart {} final range is not a contiguous 32-bit instruction window", program.hart_id));
    }
    let expected_count = usize::try_from(span / 4)
        .map_err(|_| "final instruction count does not fit host usize".to_string())?;
    let encoded_size = expected_count
        .checked_mul(4)
        .filter(|size| *size <= elf.bytes.len() && *size <= isize::MAX as usize)
        .ok_or_else(|| "sealed instruction range exceeds the final ELF or host allocation bounds".to_string())?;
    if program.instructions.len() != expected_count {
        return Err(format!(
            "hart {} source manifest has {} instruction words for {} bytes of sealed range",
            program.hart_id, program.instructions.len(), span
        ));
    }
    let mut encoded = Vec::with_capacity(encoded_size);
    let mut logical_ids = BTreeSet::new();
    for (index, instruction) in program.instructions.iter().enumerate() {
        let expected_pc = window.start_pc + (index as u64) * 4;
        if instruction.pc != expected_pc || instruction.byte_len != 4 {
            return Err(format!("hart {} instruction {} is not a direct aligned 32-bit site at the sealed PC", program.hart_id, index));
        }
        if instruction.logical_site_id.trim().is_empty()
            || !logical_ids.insert(instruction.logical_site_id.as_str())
        {
            return Err(format!("hart {} has an empty or duplicate logical instruction identity", program.hart_id));
        }
        if instruction.encoding & 3 != 3 || (instruction.encoding >> 2) & 7 == 7 {
            return Err(format!("hart {} instruction at 0x{:x} is compressed or uses an unsupported long encoding", program.hart_id, instruction.pc));
        }
        let raw = elf.executable_bytes_at(instruction.pc, 4)?;
        let elf_word = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        if elf_word != instruction.encoding {
            return Err(format!("hart {} manifest encoding 0x{:08x} differs from final ELF word 0x{elf_word:08x} at 0x{:x}", program.hart_id, instruction.encoding, instruction.pc));
        }
        validate_supported_word(window, instruction, xlen)?;
        encoded.extend_from_slice(&instruction.encoding.to_le_bytes());
    }
    let stream_digest = sha256_hex(&encoded);
    if stream_digest != window.instruction_stream_digest.to_ascii_lowercase() {
        return Err(format!("hart {} instruction-stream SHA-256 does not match the finalized window", program.hart_id));
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct ExactMemory {
    objects: Vec<ExactMemoryObject>,
}

#[derive(Clone, Debug)]
struct ExactMemoryObject {
    object_id: String,
    base: u64,
    bytes: Vec<u8>,
    role: RvwmoExactMemoryRole,
}

impl ExactMemory {
    fn new(objects: &[RvwmoExactMemoryObject], xlen: u16) -> Result<Self, String> {
        let address_limit = if xlen == 32 { u32::MAX as u64 + 1 } else { u64::MAX };
        let mut result = Vec::with_capacity(objects.len());
        let mut ids = BTreeSet::new();
        for object in objects {
            if object.object_id.trim().is_empty()
                || !ids.insert(object.object_id.as_str())
                || object.initial_bytes.is_empty()
            {
                return Err("memory objects need unique nonempty IDs and initialized nonempty bytes".into());
            }
            let end = object.base.checked_add(object.initial_bytes.len() as u64)
                .ok_or_else(|| format!("memory object {} address range overflows", object.object_id))?;
            if end > address_limit {
                return Err(format!("memory object {} exceeds the RV{xlen} address space", object.object_id));
            }
            result.push(ExactMemoryObject {
                object_id: object.object_id.clone(),
                base: object.base,
                bytes: object.initial_bytes.clone(),
                role: object.role,
            });
        }
        result.sort_by_key(|object| object.base);
        for pair in result.windows(2) {
            let end = pair[0].base + pair[0].bytes.len() as u64;
            if end > pair[1].base {
                return Err(format!("memory objects {} and {} overlap", pair[0].object_id, pair[1].object_id));
            }
        }
        Ok(Self { objects: result })
    }

    fn access(&self, hart_id: u32, address: u64, width: usize, write: bool) -> Result<(usize, usize), String> {
        let end = address.checked_add(width as u64)
            .ok_or_else(|| "scalar access address range overflows".to_string())?;
        let index = self.objects.iter().position(|object| {
            address >= object.base && end <= object.base + object.bytes.len() as u64
        }).ok_or_else(|| format!("hart {hart_id} scalar access [{address:#x}, {end:#x}) is not wholly inside one initialized object"))?;
        match self.objects[index].role {
            RvwmoExactMemoryRole::Private(owner) if owner != hart_id => {
                return Err(format!("hart {hart_id} accesses private object {} owned by hart {owner}", self.objects[index].object_id));
            }
            RvwmoExactMemoryRole::FrozenReadOnly if write => {
                return Err(format!("hart {hart_id} writes frozen read-only object {}", self.objects[index].object_id));
            }
            _ => {}
        }
        let offset = usize::try_from(address - self.objects[index].base)
            .map_err(|_| "memory offset does not fit host usize".to_string())?;
        Ok((index, offset))
    }
}

#[derive(Clone, Debug)]
struct ExactExecution {
    observations: Vec<RvwmoSmtObservation>,
    executed_instruction_count: usize,
}

#[derive(Clone, Debug)]
struct ExactGprWrite {
    pc: u64,
    logical_site_id: String,
    rd: u8,
    value: u64,
}

#[derive(Clone, Debug)]
struct ExactMemoryWrite {
    pc: u64,
    logical_site_id: String,
    address: u64,
    width: usize,
    value: u64,
}

fn execute_exact_hart(
    hart_id: u32,
    window: &FinalizedHartWindow,
    program: &RvwmoExactHartProgram,
    initial_memory: &ExactMemory,
    xlen: u16,
) -> Result<ExactExecution, String> {
    let mask = if xlen == 32 { u32::MAX as u64 } else { u64::MAX };
    let mut gprs = program.initial_gprs.iter().map(|value| value & mask).collect::<Vec<_>>();
    let mut memory = initial_memory.objects.iter().map(|object| object.bytes.clone()).collect::<Vec<_>>();
    let mut writes = Vec::<ExactGprWrite>::new();
    let mut memory_writes = Vec::<ExactMemoryWrite>::new();
    let pc_to_index = program.instructions.iter().enumerate().map(|(index, instruction)| (instruction.pc, index)).collect::<BTreeMap<_, _>>();
    let mut pc = window.start_pc;
    let mut executed = 0usize;
    while pc != window.end_pc {
        let index = *pc_to_index.get(&pc).ok_or_else(|| format!("hart {hart_id} deterministic control flow reaches unmapped PC 0x{pc:x}"))?;
        let instruction = &program.instructions[index];
        let site_pc = pc;
        executed = executed.checked_add(1).ok_or_else(|| "executed instruction count overflow".to_string())?;
        if executed > program.instructions.len() {
            return Err(format!("hart {hart_id} control-flow path contains a cycle; bounded exact subset requires forward acyclic flow"));
        }
        let word = instruction.encoding;
        let opcode = word & 0x7f;
        let rd = ((word >> 7) & 0x1f) as u8;
        let funct3 = ((word >> 12) & 7) as u8;
        let rs1 = ((word >> 15) & 0x1f) as usize;
        let rs2 = ((word >> 20) & 0x1f) as usize;
        let funct7 = (word >> 25) & 0x7f;
        let lhs = gprs[rs1];
        let rhs = gprs[rs2];
        let next_pc = pc.checked_add(4).ok_or_else(|| "PC overflow in exact subset".to_string())?;
        let mut result: Option<u64> = None;
        match opcode {
            0x37 => { // LUI
                let value = sign_extend((word & 0xfffff000) as u64, 32, xlen);
                result = Some(value & mask);
            }
            0x17 => { // AUIPC
                let immediate = sign_extend((word & 0xfffff000) as u64, 32, xlen);
                result = Some(pc.wrapping_add(immediate) & mask);
            }
            0x13 => { // OP-IMM (RV32/64I, no word operations)
                let immediate = sign_extend((word >> 20) as u64, 12, xlen);
                result = Some(match funct3 {
                    0 => lhs.wrapping_add(immediate) & mask,
                    2 => u64::from(signed(lhs, xlen) < signed(immediate, xlen)),
                    3 => u64::from(lhs < immediate),
                    4 => lhs ^ immediate,
                    6 => lhs | immediate,
                    7 => lhs & immediate,
                    1 => {
                        let shamt_bits = if xlen == 32 { 5 } else { 6 };
                        let shamt_mask = (1u32 << shamt_bits) - 1;
                        let shamt = (word >> 20) & shamt_mask;
                        let upper = word >> (20 + shamt_bits);
                        if upper != 0 { return Err(format!("hart {hart_id} has unsupported SLLI encoding 0x{word:08x}")); }
                        lhs.wrapping_shl(shamt) & mask
                    }
                    5 => {
                        let shamt_bits = if xlen == 32 { 5 } else { 6 };
                        let shamt_mask = (1u32 << shamt_bits) - 1;
                        let shamt = (word >> 20) & shamt_mask;
                        let upper = word >> (20 + shamt_bits);
                        if upper == 0 { lhs >> shamt }
                        else if (xlen == 32 && upper == 0x20) || (xlen == 64 && upper == 0x10) {
                            (signed(lhs, xlen) >> shamt) as u64 & mask
                        } else { return Err(format!("hart {hart_id} has unsupported shift-immediate encoding 0x{word:08x}")); }
                    }
                    _ => return Err(format!("hart {hart_id} has unsupported OP-IMM encoding 0x{word:08x}")),
                } & mask);
            }
            0x33 => { // OP (RV32/64I base integer; M and Z* excluded)
                let value = match (funct3, funct7) {
                    (0, 0x00) => lhs.wrapping_add(rhs),
                    (0, 0x20) => lhs.wrapping_sub(rhs),
                    (1, 0x00) => lhs.wrapping_shl((rhs & (xlen as u64 - 1)) as u32),
                    (2, 0x00) => u64::from(signed(lhs, xlen) < signed(rhs, xlen)),
                    (3, 0x00) => u64::from(lhs < rhs),
                    (4, 0x00) => lhs ^ rhs,
                    (5, 0x00) => lhs >> (rhs & (xlen as u64 - 1)),
                    (5, 0x20) => (signed(lhs, xlen) >> (rhs & (xlen as u64 - 1))) as u64,
                    (6, 0x00) => lhs | rhs,
                    (7, 0x00) => lhs & rhs,
                    _ => return Err(format!("hart {hart_id} has unsupported OP encoding 0x{word:08x}")),
                };
                result = Some(value & mask);
            }
            0x03 => { // scalar integer loads
                let address = lhs.wrapping_add(sign_extend((word >> 20) as u64, 12, xlen)) & mask;
                let (width, signed_load) = match funct3 {
                    0 => (1usize, true), 1 => (2, true), 2 => (4, true),
                    3 if xlen == 64 => (8, true),
                    4 => (1, false), 5 => (2, false),
                    6 if xlen == 64 => (4, false),
                    _ => return Err(format!("hart {hart_id} has unsupported scalar load encoding 0x{word:08x}")),
                };
                if address % width as u64 != 0 {
                    return Err(format!("hart {hart_id} load at 0x{:x} is not naturally aligned", instruction.pc));
                }
                let (object_index, offset) = initial_memory.access(hart_id, address, width, false)?;
                let mut value = 0u64;
                for byte in 0..width { value |= (memory[object_index][offset + byte] as u64) << (byte * 8); }
                if signed_load { value = sign_extend(value, (width * 8) as u16, xlen); }
                result = Some(value & mask);
            }
            0x23 => { // scalar integer stores
                let immediate = (((word >> 25) << 5) | ((word >> 7) & 0x1f)) as u64;
                let address = lhs.wrapping_add(sign_extend(immediate, 12, xlen)) & mask;
                let width = match funct3 { 0 => 1usize, 1 => 2, 2 => 4, 3 if xlen == 64 => 8, _ => return Err(format!("hart {hart_id} has unsupported scalar store encoding 0x{word:08x}")) };
                if address % width as u64 != 0 { return Err(format!("hart {hart_id} store at 0x{:x} is not naturally aligned", instruction.pc)); }
                let (object_index, offset) = initial_memory.access(hart_id, address, width, true)?;
                let value = gprs[rs2] & low_mask((width * 8) as u16);
                for byte in 0..width { memory[object_index][offset + byte] = (value >> (byte * 8)) as u8; }
                memory_writes.push(ExactMemoryWrite { pc: site_pc, logical_site_id: instruction.logical_site_id.clone(), address, width, value });
            }
            0x63 => { // forward conditional branches only
                let immediate = (((word >> 31) & 1) << 12)
                    | (((word >> 7) & 1) << 11)
                    | (((word >> 25) & 0x3f) << 5)
                    | (((word >> 8) & 0xf) << 1);
                let offset = sign_extend(immediate as u64, 13, xlen);
                let target = pc.wrapping_add(offset) & mask;
                let take = match funct3 {
                    0 => lhs == rhs, 1 => lhs != rhs,
                    4 => signed(lhs, xlen) < signed(rhs, xlen),
                    5 => signed(lhs, xlen) >= signed(rhs, xlen),
                    6 => lhs < rhs, 7 => lhs >= rhs,
                    _ => return Err(format!("hart {hart_id} has unsupported branch encoding 0x{word:08x}")),
                };
                if take { validate_forward_target(hart_id, pc, target, window, &pc_to_index)?; pc = target; }
                else { pc = next_pc; }
                gprs[0] = 0;
                continue;
            }
            0x6f => { // direct forward JAL only
                let immediate = (((word >> 31) & 1) << 20)
                    | (((word >> 12) & 0xff) << 12)
                    | (((word >> 20) & 1) << 11)
                    | (((word >> 21) & 0x3ff) << 1);
                let target = pc.wrapping_add(sign_extend(immediate as u64, 21, xlen)) & mask;
                validate_forward_target(hart_id, pc, target, window, &pc_to_index)?;
                result = Some(next_pc & mask);
                pc = target;
            }
            _ => return Err(format!("hart {hart_id} instruction at 0x{:x} is outside the built-in RVWMO exact subset (opcode 0x{opcode:02x})", instruction.pc)),
        }
        if let Some(value) = result {
            if rd != 0 {
                gprs[rd as usize] = value & mask;
                writes.push(ExactGprWrite { pc: site_pc, logical_site_id: instruction.logical_site_id.clone(), rd, value: value & mask });
            }
        }
        gprs[0] = 0;
        if pc == instruction.pc { pc = next_pc; }
        if pc != window.end_pc && !pc_to_index.contains_key(&pc) {
            return Err(format!("hart {hart_id} control flow exits the sealed range to 0x{pc:x}"));
        }
    }
    if executed == 0 {
        return Err(format!("hart {hart_id} sealed program has no normal instruction path"));
    }
    let mut observations = Vec::new();
    for (index, write) in writes.iter().enumerate() {
        let key = format!("h{hart_id}_gpr_write_{index}");
        observations.push(RvwmoSmtObservation {
            key,
            kind: RvwmoObservationKind::GprWriteTrace,
            sort: format!("(_ BitVec {})", 64 + 5 + xlen),
            term: smt_concat(&[
                (write.pc, 64),
                (write.rd as u64, 5),
                (write.value, xlen),
            ]),
        });
        let _ = &write.logical_site_id; // retained in manifest identity and execution evidence
    }
    for (index, write) in memory_writes.iter().enumerate() {
        let mask_width = xlen / 8;
        let width_bits = 4u16;
        let bits = 64 + xlen + width_bits + mask_width + xlen;
        let byte_mask = (1u64 << write.width) - 1;
        observations.push(RvwmoSmtObservation {
            key: format!("h{hart_id}_memory_write_{index}"),
            kind: RvwmoObservationKind::MemoryWriteTrace,
            sort: format!("(_ BitVec {bits})"),
            term: smt_concat(&[
                (write.pc, 64),
                (write.address, xlen),
                (write.width as u64, width_bits),
                (byte_mask, mask_width),
                (write.value, xlen),
            ]),
        });
        let _ = &write.logical_site_id;
    }
    if writes.is_empty() {
        observations.push(RvwmoSmtObservation {
            key: format!("h{hart_id}_gpr_write_trace_empty"),
            kind: RvwmoObservationKind::GprWriteTrace,
            sort: "Bool".into(),
            term: "true".into(),
        });
    }
    if memory_writes.is_empty() {
        observations.push(RvwmoSmtObservation {
            key: format!("h{hart_id}_memory_write_trace_empty"),
            kind: RvwmoObservationKind::MemoryWriteTrace,
            sort: "Bool".into(),
            term: "true".into(),
        });
    }
    Ok(ExactExecution {
        observations,
        executed_instruction_count: executed,
    })
}

fn validate_supported_word(
    window: &FinalizedHartWindow,
    instruction: &RvwmoExactInstruction,
    xlen: u16,
) -> Result<(), String> {
    let word = instruction.encoding;
    let opcode = word & 0x7f;
    let funct3 = ((word >> 12) & 7) as u8;
    let funct7 = word >> 25;
    let supported = match opcode {
        0x37 | 0x17 => true,
        0x13 => match funct3 {
            0 | 2 | 3 | 4 | 6 | 7 => true,
            1 => {
                let shift_bits = if xlen == 32 { 5 } else { 6 };
                word >> (20 + shift_bits) == 0
            }
            5 => {
                let shift_bits = if xlen == 32 { 5 } else { 6 };
                let upper = word >> (20 + shift_bits);
                upper == 0 || (xlen == 32 && upper == 0x20) || (xlen == 64 && upper == 0x10)
            }
            _ => false,
        },
        0x33 => match funct3 {
            0 => funct7 == 0 || funct7 == 0x20,
            1 | 2 | 3 | 4 | 6 | 7 => funct7 == 0,
            5 => funct7 == 0 || funct7 == 0x20,
            _ => false,
        },
        0x03 => matches!(funct3, 0 | 1 | 2 | 4 | 5) || (xlen == 64 && matches!(funct3, 3 | 6)),
        0x23 => matches!(funct3, 0 | 1 | 2) || (xlen == 64 && funct3 == 3),
        0x63 => matches!(funct3, 0 | 1 | 4 | 5 | 6 | 7),
        0x6f => true,
        _ => false,
    };
    if !supported {
        return Err(format!("hart {} instruction at 0x{:x} uses an encoding outside the built-in RV32/64I subset: 0x{word:08x}", window.hart_id, instruction.pc));
    }
    if matches!(opcode, 0x63 | 0x6f) {
        let offset = if opcode == 0x63 {
            let immediate = (((word >> 31) & 1) << 12)
                | (((word >> 7) & 1) << 11)
                | (((word >> 25) & 0x3f) << 5)
                | (((word >> 8) & 0xf) << 1);
            sign_extend(immediate as u64, 13, xlen)
        } else {
            let immediate = (((word >> 31) & 1) << 20)
                | (((word >> 12) & 0xff) << 12)
                | (((word >> 20) & 1) << 11)
                | (((word >> 21) & 0x3ff) << 1);
            sign_extend(immediate as u64, 21, xlen)
        };
        let mask = if xlen == 32 { u32::MAX as u64 } else { u64::MAX };
        let target = instruction.pc.wrapping_add(offset) & mask;
        if target <= instruction.pc || target > window.end_pc || target % 4 != 0 {
            return Err(format!("hart {} instruction at 0x{:x} has a backward, unaligned, or out-of-window branch target 0x{target:x}", window.hart_id, instruction.pc));
        }
    }
    Ok(())
}

fn validate_forward_target(
    hart_id: u32,
    pc: u64,
    target: u64,
    window: &FinalizedHartWindow,
    pc_to_index: &BTreeMap<u64, usize>,
) -> Result<(), String> {
    if target <= pc || target > window.end_pc || target % 4 != 0
        || (target != window.end_pc && !pc_to_index.contains_key(&target))
    {
        return Err(format!("hart {hart_id} branch/jump at 0x{pc:x} has a backward, unaligned, or out-of-window target 0x{target:x}"));
    }
    Ok(())
}

fn sign_extend(value: u64, bits: u16, xlen: u16) -> u64 {
    let mask = low_mask(bits);
    let value = value & mask;
    let sign = 1u64 << (bits - 1);
    let extended = if value & sign != 0 { value | !mask } else { value };
    if xlen == 32 { extended as u32 as u64 } else { extended }
}

fn low_mask(bits: u16) -> u64 {
    if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 }
}

fn signed(value: u64, xlen: u16) -> i128 {
    if xlen == 32 { (value as u32 as i32) as i128 } else { (value as i64) as i128 }
}

fn smt_concat(fields: &[(u64, u16)]) -> String {
    let mut fields = fields.iter();
    let Some((first_value, first_width)) = fields.next() else { return "#b0".into(); };
    let mut expression = format!("(_ bv{} {})", first_value & low_mask(*first_width), first_width);
    for (value, width) in fields {
        expression = format!("(concat {expression} (_ bv{} {}))", value & low_mask(*width), width);
    }
    expression
}

#[derive(Clone, Copy, Debug)]
struct ElfLoadSegment {
    offset: usize,
    vaddr: u64,
    filesz: usize,
    executable: bool,
}

struct ElfImage<'a> {
    bytes: &'a [u8],
    segments: Vec<ElfLoadSegment>,
    class: u8,
}

impl<'a> ElfImage<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.len() < 16 || &bytes[0..4] != b"\x7fELF" || bytes[5] != 1 || bytes[6] != 1 {
            return Err("built-in exact decoder requires a little-endian ELF32/ELF64 image".into());
        }
        let class = bytes[4];
        if !matches!(class, 1 | 2) { return Err("unsupported ELF class".into()); }
        let header_size = if class == 1 { 52 } else { 64 };
        if bytes.len() < header_size { return Err("truncated ELF header".into()); }
        if read_u16(bytes, 16)? != 2 { return Err("built-in exact subset requires a fixed-address ET_EXEC ELF; ET_DYN relocation is outside the model".into()); }
        if read_u16(bytes, 18)? != 243 { return Err("final ELF machine is not EM_RISCV".into()); }
        let elf_flags = if class == 1 { read_u32(bytes, 36)? } else { read_u32(bytes, 48)? };
        if elf_flags & 0x8 != 0 { return Err("RISC-V ELF flags declare the reduced-register RVE profile, outside the RV32/64I model".into()); }
        let (phoff, phentsize, phnum) = if class == 1 {
            (read_u32(bytes, 28)? as u64, read_u16(bytes, 42)? as usize, read_u16(bytes, 44)? as usize)
        } else {
            (read_u64(bytes, 32)?, read_u16(bytes, 54)? as usize, read_u16(bytes, 56)? as usize)
        };
        let minimum = if class == 1 { 32 } else { 56 };
        if phentsize < minimum { return Err("ELF program-header entry is shorter than its class requires".into()); }
        let phoff = usize::try_from(phoff).map_err(|_| "ELF program-header offset is too large".to_string())?;
        let table_end = phoff.checked_add(phentsize.checked_mul(phnum).ok_or_else(|| "ELF program-header table size overflow".to_string())?).ok_or_else(|| "ELF program-header table overflow".to_string())?;
        if table_end > bytes.len() { return Err("ELF program-header table is truncated".into()); }
        let mut segments = Vec::new();
        for index in 0..phnum {
            let at = phoff + index * phentsize;
            if read_u32(bytes, at)? != 1 { continue; } // PT_LOAD
            let (flags, offset, vaddr, filesz) = if class == 1 {
                (read_u32(bytes, at + 24)?, read_u32(bytes, at + 4)? as u64, read_u32(bytes, at + 8)? as u64, read_u32(bytes, at + 16)? as u64)
            } else {
                (read_u32(bytes, at + 4)?, read_u64(bytes, at + 8)?, read_u64(bytes, at + 16)?, read_u64(bytes, at + 32)?)
            };
            let offset = usize::try_from(offset).map_err(|_| "ELF segment offset is too large".to_string())?;
            let filesz = usize::try_from(filesz).map_err(|_| "ELF segment size is too large".to_string())?;
            if offset.checked_add(filesz).filter(|end| *end <= bytes.len()).is_none() { return Err("ELF load segment file range is truncated".into()); }
            if vaddr.checked_add(filesz as u64).is_none() { return Err("ELF load segment virtual range overflows".into()); }
            segments.push(ElfLoadSegment { offset, vaddr, filesz, executable: flags & 1 != 0 });
        }
        if segments.is_empty() { return Err("ELF contains no PT_LOAD segments".into()); }
        Ok(Self { bytes, segments, class })
    }

    fn executable_bytes_at(&self, address: u64, length: usize) -> Result<&'a [u8], String> {
        let mut matches = self.segments.iter().filter(|segment| {
            segment.executable
                && address >= segment.vaddr
                && address.checked_add(length as u64).is_some_and(|end| end <= segment.vaddr + segment.filesz as u64)
        });
        let segment = matches.next().ok_or_else(|| format!("final ELF has no executable file-backed bytes at 0x{address:x}"))?;
        if matches.next().is_some() { return Err(format!("final ELF maps PC 0x{address:x} through multiple executable load segments")); }
        let offset = segment.offset + usize::try_from(address - segment.vaddr).map_err(|_| "ELF virtual offset is too large".to_string())?;
        Ok(&self.bytes[offset..offset + length])
    }
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, String> {
    let data: [u8; 2] = bytes.get(offset..offset + 2).ok_or_else(|| "truncated ELF integer field".to_string())?.try_into().unwrap();
    Ok(u16::from_le_bytes(data))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let data: [u8; 4] = bytes.get(offset..offset + 4).ok_or_else(|| "truncated ELF integer field".to_string())?.try_into().unwrap();
    Ok(u32::from_le_bytes(data))
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, String> {
    let data: [u8; 8] = bytes.get(offset..offset + 8).ok_or_else(|| "truncated ELF integer field".to_string())?.try_into().unwrap();
    Ok(u64::from_le_bytes(data))
}

/// Small dependency-free SHA-256 used to bind query inputs to finalized
/// identities. This is identity checking only; no signature/authenticity is
/// inferred from an unsigned artifact bundle.
fn sha256_hex(input: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
    ];
    let mut h = [0x6a09e667u32,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19];
    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut padded = input.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 { padded.push(0); }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (index, word) in chunk.chunks_exact(4).take(16).enumerate() { w[index] = u32::from_be_bytes(word.try_into().unwrap()); }
        for index in 16..64 {
            let s0 = w[index-15].rotate_right(7) ^ w[index-15].rotate_right(18) ^ (w[index-15] >> 3);
            let s1 = w[index-2].rotate_right(17) ^ w[index-2].rotate_right(19) ^ (w[index-2] >> 10);
            w[index] = w[index-16].wrapping_add(s0).wrapping_add(w[index-7]).wrapping_add(s1);
        }
        let [mut a,mut b,mut c,mut d,mut e,mut f,mut g,mut hh] = h;
        for index in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[index]).wrapping_add(w[index]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh=g; g=f; f=e; e=d.wrapping_add(t1); d=c; c=b; b=a; a=t1.wrapping_add(t2);
        }
        for (slot, value) in h.iter_mut().zip([a,b,c,d,e,f,g,hh]) { *slot = slot.wrapping_add(value); }
    }
    h.iter().map(|value| format!("{value:08x}")).collect::<Vec<_>>().join("")
}

/// Persist the completion-preflight and pairwise queries, solver output and
/// tri-state decision in an instance-specific directory. A SAT result
/// therefore retains the model witness needed for replay and review.
pub fn persist_rvwmo_query_artifacts(
    report: &RvwmoUniquenessReport,
    artifact_root: impl AsRef<Path>,
) -> Result<PathBuf, String> {
    let root = artifact_root.as_ref();
    fs::create_dir_all(root).map_err(|error| format!("create RVWMO artifact root: {error}"))?;
    let safe_id = report
        .window
        .fragment_instance_id
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' { ch } else { '_' })
        .collect::<String>();
    let digest_suffix = report
        .window
        .sealed_window_digest
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .take(16)
        .collect::<String>();
    let directory_name = format!("rvwmo-{safe_id}-{digest_suffix}");
    let directory = create_unique_query_directory(root, &directory_name)?;

    let json = serde_json::to_vec_pretty(report)
        .map_err(|error| format!("serialize RVWMO report: {error}"))?;
    atomic_write(&directory.join("report.json"), &json)?;
    if let Some(query) = &report.smt2_query {
        atomic_write(&directory.join("query.smt2"), query.as_bytes())?;
    }
    if let Some(query) = &report.completion_preflight_smt2 {
        atomic_write(&directory.join("completion-preflight.smt2"), query.as_bytes())?;
    }
    if let Some(output) = &report.completion_preflight_output {
        atomic_write(
            &directory.join("completion-preflight-output.txt"),
            output.as_bytes(),
        )?;
    }
    if let Some(output) = &report.solver_output {
        atomic_write(&directory.join("solver-output.txt"), output.as_bytes())?;
    }
    Ok(directory)
}

/// Allocate a fresh artifact directory atomically. A query can be rerun for
/// the same window with a different model or solver, so the window-derived
/// stem is only a grouping hint and must never authorize overwriting the
/// previous report or witness.
fn create_unique_query_directory(root: &Path, stem: &str) -> Result<PathBuf, String> {
    for suffix in 0u64..=u64::MAX {
        let name = if suffix == 0 {
            stem.to_owned()
        } else {
            format!("{stem}-run-{suffix}")
        };
        let directory = root.join(name);
        match fs::create_dir(&directory) {
            Ok(()) => return Ok(directory),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(format!(
                    "create RVWMO query directory {}: {error}",
                    directory.display()
                ));
            }
        }
    }
    Err("RVWMO query artifact directory suffix space is exhausted".into())
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut temporary = path.as_os_str().to_os_string();
    temporary.push(format!(".{}.tmp", std::process::id()));
    let temporary = PathBuf::from(temporary);
    fs::write(&temporary, bytes).map_err(|error| format!("write {}: {error}", temporary.display()))?;
    fs::rename(&temporary, path).map_err(|error| {
        let _ = fs::remove_file(&temporary);
        format!("commit {}: {error}", path.display())
    })
}

fn unknown_report(
    window: FinalizedRvwmoWindow,
    required_features: BTreeSet<RvwmoFeature>,
    reason: &str,
) -> RvwmoUniquenessReport {
    RvwmoUniquenessReport {
        schema_version: QUERY_SCHEMA_VERSION,
        window,
        status: RvwmoQueryStatus::Unknown,
        solver_result: None,
        disposition: RvwmoCandidateDisposition::FailClosed,
        sat_witness_strength: None,
        completion_preflight_result: None,
        completion_preflight_smt2: None,
        completion_preflight_output: None,
        completion_preflight_exit_code: None,
        model_id: None,
        model_version: None,
        model_relation: None,
        built_in_exact_evidence: None,
        reason: reason.into(),
        required_features,
        missing_features: BTreeSet::new(),
        smt2_query: None,
        solver_program: None,
        solver_output: None,
        solver_exit_code: None,
    }
}

fn validate_finalized_window(window: &FinalizedRvwmoWindow) -> Result<(), String> {
    if window.fragment_instance_id.trim().is_empty()
        || window.source_manifest_digest.trim().is_empty()
        || window.linked_elf_digest.trim().is_empty()
        || window.sealed_window_digest.trim().is_empty()
    {
        return Err("finalized query boundary requires instance, source-manifest, linked-ELF and sealed-window identities".into());
    }
    if !matches!(window.xlen, 32 | 64) {
        return Err(format!("unsupported finalized XLEN {}", window.xlen));
    }
    if window.harts.len() != 2 {
        return Err("RVWMO query boundary currently requires exactly two sealed harts".into());
    }
    let mut harts = window.harts.iter().map(|hart| hart.hart_id).collect::<Vec<_>>();
    harts.sort_unstable();
    if harts != [0, 1] {
        return Err("RVWMO query boundary requires hart ids 0 and 1".into());
    }
    if window.harts.iter().any(|hart| {
        hart.start_pc >= hart.end_pc || hart.instruction_stream_digest.trim().is_empty()
    }) {
        return Err("each finalized hart seal needs a nonempty PC range and instruction-stream digest".into());
    }
    Ok(())
}

fn validate_single_execution_model(model: &RvwmoSingleExecutionModel) -> Result<(), String> {
    let mut names = BTreeSet::new();
    for constant in &model.constants {
        if !is_simple_symbol(&constant.name) || !names.insert(constant.name.as_str()) {
            return Err(format!("invalid or duplicate SMT constant `{}`", constant.name));
        }
        validate_smt_sort(&constant.sort).map_err(|reason| {
            format!("invalid sort for SMT constant `{}`: {reason}", constant.name)
        })?;
    }
    for constraint in &model.constraints {
        validate_smt_expression(constraint)
            .map_err(|reason| format!("invalid single-execution constraint: {reason}"))?;
    }
    if model.observations.is_empty() {
        return Err("single-execution model has no architectural observations".into());
    }
    let mut keys = BTreeMap::<&str, &str>::new();
    let mut kinds = BTreeSet::new();
    for observation in &model.observations {
        if !is_simple_symbol(&observation.key) {
            return Err(format!("invalid observation key `{}`", observation.key));
        }
        if let Some(previous_sort) = keys.insert(&observation.key, &observation.sort) {
            return Err(format!(
                "duplicate observation key `{}` (sorts `{previous_sort}` and `{}`)",
                observation.key, observation.sort
            ));
        }
        validate_smt_sort(&observation.sort)
            .map_err(|reason| format!("invalid observation sort `{}`: {reason}", observation.sort))?;
        validate_smt_expression(&observation.term)
            .map_err(|reason| format!("invalid observation `{}`: {reason}", observation.key))?;
        kinds.insert(observation.kind);
    }
    let required = BTreeSet::from([
        RvwmoObservationKind::GprWriteTrace,
        RvwmoObservationKind::MemoryWriteTrace,
        RvwmoObservationKind::ExceptionOutcome,
        RvwmoObservationKind::NormalTermination,
    ]);
    if !required.is_subset(&kinds) {
        return Err(format!(
            "architectural observation projection omits required kinds: {:?}",
            required.difference(&kinds).collect::<Vec<_>>()
        ));
    }
    let normal_termination_observations = model
        .observations
        .iter()
        .filter(|observation| observation.kind == RvwmoObservationKind::NormalTermination)
        .collect::<Vec<_>>();
    if normal_termination_observations.len() != 1
        || normal_termination_observations[0].sort != "Bool"
    {
        return Err(
            "single-execution model must provide exactly one Boolean normal-termination observation"
                .into(),
        );
    }
    Ok(())
}

fn build_single_execution_completion_query(
    model: &RvwmoSingleExecutionModel,
) -> Result<String, String> {
    let mut script = String::from(
        "(set-logic QF_AUFBV)\n(set-option :produce-models true)\n",
    );
    for constant in &model.constants {
        script.push_str(&format!(
            "(declare-fun {} () {})\n",
            renamed_constant(constant, 0),
            constant.sort
        ));
    }
    for constraint in &model.constraints {
        let renamed = rename_symbols(constraint, &model.constants, 0)?;
        script.push_str(&format!("(assert {renamed})\n"));
    }
    let normal_termination = model
        .observations
        .iter()
        .find(|observation| observation.kind == RvwmoObservationKind::NormalTermination)
        .ok_or_else(|| "single-execution model omits normal termination".to_string())?;
    let completed = rename_symbols(&normal_termination.term, &model.constants, 0)?;
    script.push_str(&format!(
        "(assert {completed})\n(check-sat)\n(get-model)\n(exit)\n"
    ));
    Ok(script)
}

fn build_two_execution_query(model: &RvwmoSingleExecutionModel) -> Result<String, String> {
    let mut script = String::from(
        "(set-logic QF_AUFBV)\n(set-option :produce-models true)\n",
    );
    for copy in 0..2 {
        for constant in &model.constants {
            if constant.scope == RvwmoSmtConstantScope::SharedInitialState && copy == 1 {
                continue;
            }
            script.push_str(&format!(
                "(declare-fun {} () {})\n",
                renamed_constant(constant, copy), constant.sort
            ));
        }
        for constraint in &model.constraints {
            let renamed = rename_symbols(constraint, &model.constants, copy)?;
            script.push_str(&format!("(assert {renamed})\n"));
        }
        let normal_termination = model
            .observations
            .iter()
            .find(|observation| observation.kind == RvwmoObservationKind::NormalTermination)
            .ok_or_else(|| "single-execution model omits normal termination".to_string())?;
        let completed = rename_symbols(&normal_termination.term, &model.constants, copy)?;
        script.push_str(&format!("(assert {completed})\n"));
    }
    let mut disagreements = Vec::with_capacity(model.observations.len());
    for observation in &model.observations {
        let left = rename_symbols(&observation.term, &model.constants, 0)?;
        let right = rename_symbols(&observation.term, &model.constants, 1)?;
        disagreements.push(format!("(not (= {left} {right}))"));
    }
    script.push_str("(assert (or ");
    script.push_str(&disagreements.join(" "));
    script.push_str("))\n(check-sat)\n(get-model)\n(exit)\n");
    Ok(script)
}

fn rename_symbols(
    expression: &str,
    constants: &[RvwmoSmtConstant],
    copy: usize,
) -> Result<String, String> {
    let names = constants
        .iter()
        .map(|constant| (constant.name.as_str(), renamed_constant(constant, copy)))
        .collect::<BTreeMap<_, _>>();
    let mut result = String::with_capacity(expression.len() + 16);
    let mut atom = String::new();
    let flush_atom = |atom: &mut String, result: &mut String| {
        if atom.is_empty() {
            return;
        }
        if let Some(renamed) = names.get(atom.as_str()) {
            result.push_str(renamed);
        } else {
            result.push_str(atom);
        }
        atom.clear();
    };
    for ch in expression.chars() {
        if ch.is_whitespace() || ch == '(' || ch == ')' {
            flush_atom(&mut atom, &mut result);
            result.push(ch);
        } else {
            atom.push(ch);
        }
    }
    flush_atom(&mut atom, &mut result);
    Ok(result)
}

fn renamed_constant(constant: &RvwmoSmtConstant, copy: usize) -> String {
    match constant.scope {
        RvwmoSmtConstantScope::SharedInitialState => format!("|{}!shared|", constant.name),
        RvwmoSmtConstantScope::PerExecutionChoice => {
            format!("|{}!exec{copy}|", constant.name)
        }
    }
}

fn validate_smt_expression(expression: &str) -> Result<(), String> {
    validate_one_s_expression(expression, true)
}

fn validate_smt_sort(sort: &str) -> Result<(), String> {
    let trimmed = sort.trim();
    if trimmed == "Bool" {
        return Ok(());
    }
    validate_one_s_expression(trimmed, false)?;
    let atoms = smt_atoms(sort);
    if atoms.iter().any(|atom| {
        matches!(
            atom.as_str(),
            "Int" | "Real" | "String" | "forall" | "exists" | "let" | "define-fun"
        )
    }) {
        return Err("only quantifier-free Boolean/bit-vector/array sorts are supported".into());
    }
    Ok(())
}

fn validate_one_s_expression(input: &str, reject_commands: bool) -> Result<(), String> {
    let value = input.trim();
    if value.is_empty() || !value.starts_with('(') {
        return Err("expected one parenthesized SMT-LIB expression".into());
    }
    if value.chars().any(|ch| matches!(ch, ';' | '"' | '|' | '\\')) {
        return Err("comments, strings, quoted symbols and escapes are outside this bounded SMT input grammar".into());
    }
    let mut depth = 0i64;
    for (index, ch) in value.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth < 0 {
                    return Err("unbalanced closing parenthesis".into());
                }
                if depth == 0 && index + ch.len_utf8() != value.len() {
                    return Err("trailing material after the SMT-LIB expression".into());
                }
            }
            c if c.is_ascii() && (c.is_ascii_whitespace() || is_smt_atom_char(c)) => {}
            _ => return Err("expression contains a character outside the bounded SMT input grammar".into()),
        }
    }
    if depth != 0 {
        return Err("unbalanced parenthesis in SMT-LIB expression".into());
    }
    let atoms = smt_atoms(value);
    if atoms.iter().any(|atom| {
        matches!(
            atom.as_str(),
            "check-sat"
                | "check-sat-assuming"
                | "get-model"
                | "get-value"
                | "assert"
                | "declare-fun"
                | "declare-const"
                | "set-logic"
                | "set-option"
                | "exit"
        )
    }) {
        return Err("SMT command forms are not accepted inside a model term".into());
    }
    if reject_commands && atoms.iter().any(|atom| matches!(atom.as_str(), "forall" | "exists" | "let")) {
        return Err("quantifiers and let-bound symbols are outside the bounded QF_AUFBV model grammar".into());
    }
    Ok(())
}

fn smt_atoms(expression: &str) -> Vec<String> {
    expression
        .split(|ch: char| ch.is_ascii_whitespace() || matches!(ch, '(' | ')'))
        .filter(|atom| !atom.is_empty())
        .map(str::to_owned)
        .collect()
}

fn is_smt_atom_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric()
        || matches!(
            ch,
            '_' | '.' | '$' | '!' | '?' | '+' | '-' | '*' | '/' | '<' | '>' | '=' | ':' | '#' | '@'
                | '%' | '&' | '~' | '^'
        )
}

fn is_simple_symbol(symbol: &str) -> bool {
    let mut chars = symbol.chars();
    matches!(chars.next(), Some(ch) if ch.is_ascii_alphabetic() || ch == '_')
        && chars.all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | '$' | '-'))
}

#[derive(Debug)]
struct SolverOutput {
    status: SmtResult,
    stdout: String,
    exit_code: Option<i32>,
}

#[derive(Debug)]
enum SmtResult {
    Sat,
    Unsat,
    Unknown(String),
}

fn run_smt_solver(solver: &RvwmoSmtSolver, script: &str) -> Result<SolverOutput, String> {
    let timeout = Duration::from_millis(solver.timeout_ms);
    let _ = Instant::now()
        .checked_add(timeout)
        .ok_or_else(|| "SMT solver timeout is too large".to_string())?;
    let mut child = Command::new(&solver.program)
        .args(&solver.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| format!("launch SMT solver {}: {error}", solver.program.display()))?;
    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| "SMT solver stdin pipe was unavailable".to_string())?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| "SMT solver stdout pipe was unavailable".to_string())?;
    let input = script.to_owned();
    let writer = thread::spawn(move || {
        let mut stdin = stdin;
        stdin.write_all(input.as_bytes())
    });
    let reader = thread::spawn(move || {
        let mut output = String::new();
        stdout.read_to_string(&mut output).map(|_| output)
    });

    let deadline = Instant::now() + timeout;
    let mut timed_out = false;
    let exit = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(10)),
            Ok(None) => {
                timed_out = true;
                let _ = child.kill();
                break child.wait().ok();
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = writer.join();
                let _ = reader.join();
                return Err(format!("poll SMT solver process: {error}"));
            }
        }
    };
    let write_result = writer
        .join()
        .map_err(|_| "SMT solver input writer thread panicked".to_string())?;
    if let Err(error) = write_result {
        if !timed_out {
            return Err(format!("write SMT query to solver: {error}"));
        }
    }
    let stdout = reader
        .join()
        .map_err(|_| "SMT solver output reader thread panicked".to_string())?
        .map_err(|error| format!("read SMT solver output: {error}"))?;
    if timed_out {
        return Err(format!(
            "SMT solver timed out after {} ms; partial output: {}",
            solver.timeout_ms,
            stdout.trim()
        ));
    }
    let Some(status) = parse_smt_status(&stdout) else {
        return Err(format!(
            "SMT solver did not return sat/unsat/unknown (exit {:?}): {}",
            exit.as_ref().and_then(|status| status.code()),
            stdout.trim()
        ));
    };
    if matches!(&status, SmtResult::Sat) && !contains_model_witness(&stdout) {
        return Err(format!(
            "SMT solver returned sat without a retrievable model witness: {}",
            stdout.trim()
        ));
    }
    Ok(SolverOutput {
        status,
        stdout,
        exit_code: exit.and_then(|status| status.code()),
    })
}

fn parse_smt_status(output: &str) -> Option<SmtResult> {
    for line in output.lines().map(str::trim) {
        match line {
            "sat" => return Some(SmtResult::Sat),
            "unsat" => return Some(SmtResult::Unsat),
            "unknown" => return Some(SmtResult::Unknown("reason not provided by solver".into())),
            _ => {}
        }
    }
    None
}

fn contains_model_witness(output: &str) -> bool {
    let Some(status_line) = output.lines().position(|line| line.trim() == "sat") else {
        return false;
    };
    let tail = output.lines().skip(status_line + 1).collect::<Vec<_>>().join("\n");
    let tail = tail.trim_start();
    !tail.is_empty()
        && (tail.starts_with("(model")
            || tail.starts_with("(")
            || tail.contains("define-fun"))
        && !tail.starts_with("(error")
}
