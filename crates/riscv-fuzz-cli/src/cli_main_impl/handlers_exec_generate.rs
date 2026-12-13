use std::{collections::BTreeMap, fs, path::Path, path::PathBuf};

use log::info;
use riscv_fuzz_config::ExperimentConfig;
use riscv_fuzz_plugin_api::ISABase;
use riscv_fuzz_plugin_manager::PluginManager;
use riscv_fuzz_toolchain::build_elf::build_elf_with_extensions;
use riscv_fuzz_toolchain::{write_json_pretty, write_string_file};
use serde::Serialize;

use super::{CliError, Result, ResultExt, select_compatible_cores};

macro_rules! bail {
    ($($arg:tt)*) => {
        return Err(CliError::new(format!($($arg)*)));
    };
}

#[derive(Debug, Serialize)]
struct GenerationSummaryReport {
    schema_version: u32,
    report_type: &'static str,
    core_id: String,
    isa_base: ISABase,
    run_dir: PathBuf,
    minimal_artifacts: bool,
    seed: Option<u64>,
    hart_count: usize,
    /// These two legacy totals aggregate instructions across all harts. The
    /// per-hart table below is the authoritative source for the size of one
    /// hart's ASM stream.
    init_instruction_count: usize,
    test_instruction_count: usize,
    per_hart_instruction_counts: Vec<PerHartInstructionCounts>,
    /// Maximum final linked testcase machine-instruction count in any hart.
    assembled_testcase_machine_instruction_count: Option<usize>,
    /// Final linked testcase machine-instruction count for each hart. This is
    /// the count enforced against the 400-instruction per-hart limit.
    assembled_testcase_machine_instruction_counts_per_hart:
        Option<Vec<HartMachineInstructionCount>>,
    fragment_elf_verification: Option<riscv_fuzz_toolchain::FragmentElfVerificationReport>,
    fragment_coverage: Option<FragmentCoverageReport>,
    generation_bundle_json: Option<PathBuf>,
    zero_randomization_baseline_json: Option<PathBuf>,
    paths: GenerationArtifactPaths,
}

#[derive(Debug, Serialize)]
struct PerHartInstructionCounts {
    hart_id: u32,
    init_source_instruction_count: usize,
    test_source_instruction_count: usize,
}

#[derive(Debug, Serialize)]
struct HartMachineInstructionCount {
    hart_id: usize,
    instruction_count: usize,
}

#[derive(Debug, Serialize)]
struct FragmentCoverageReport {
    /// Exact architecture, extension, execution-profile, resource and sampling
    /// request persisted by the fragment generator. Keeping this in the
    /// summary makes minimal-artifact outputs auditable and replayable too.
    generator_request: riscv_instruction::fragments::FragmentProgramRequest,
    focused_variant: Option<String>,
    supported_variant_count: usize,
    supported_scenarios: Vec<String>,
    /// Supported variants with positive sampling weight in this exact request.
    /// These are eligible for ordinary random selection, not necessarily
    /// selected in the emitted program.
    enabled_variant_count: usize,
    enabled_scenarios: Vec<String>,
    generated_instance_count: usize,
    generated_variants: Vec<GeneratedVariantCount>,
    supported_but_not_in_this_program: Vec<String>,
    enabled_but_not_in_this_program: Vec<String>,
    supported_catalog_mnemonic_count: usize,
    eligible_random_alu_slot_mnemonic_count: usize,
    eligible_random_amo_slot_mnemonic_count: usize,
    eligible_random_memory_slot_mnemonic_count: usize,
    eligible_random_fp_slot_mnemonic_count: usize,
    eligible_random_vector_slot_mnemonic_count: usize,
    instruction_catalog_repository: String,
    instruction_catalog_branch: String,
    instruction_catalog_commit: String,
    /// Full request-scoped directory, including supported and unsupported
    /// Unified DB records and their exact form/effect metadata. This keeps
    /// `summary.json` self-contained for offline coverage review.
    instruction_policy_inventory:
        Option<riscv_instruction::instruction_policy::InstructionPolicyInventory>,
    emitted_supported_mnemonic_count: usize,
    emitted_unsupported_mnemonic_count: usize,
    supported_not_emitted_mnemonic_count: usize,
    emitted_uncatalogued_mnemonic_count: usize,
    supported_policy_status_counts:
        Vec<riscv_instruction::instruction_policy::InstructionPolicyStatusCount>,
    emitted_mnemonics: Vec<riscv_instruction::fragments::FragmentInstructionCoverage>,
    target_slot_coverage: riscv_instruction::fragments::FragmentTargetSlotCoverage,
    dataflow_role_coverage: riscv_instruction::fragments::FragmentDataflowRoleCoverage,
    dataflow_relation_coverage: riscv_instruction::fragments::FragmentDataflowRelationCoverage,
    instruction_costs: FragmentInstructionCostReport,
    coverage_lifecycle: FragmentCoverageLifecycleReport,
    /// Planning-time interaction facts are kept separate from runtime
    /// evidence. This report is emitted before execution, so retirement,
    /// dynamic value flow, and read-from are deliberately unknown here.
    interaction_coverage_evidence: InteractionCoverageEvidenceReport,
}

#[derive(Debug, Serialize)]
struct InteractionCoverageEvidenceReport {
    relation_edges_planned: usize,
    relation_edges_normally_retired: Option<usize>,
    relation_edges_exercised: Option<usize>,
    relation_fully_exercised: Option<bool>,
    dynamic_value_flow_observed: Option<bool>,
    memory_read_from_observed: Option<bool>,
    evidence_stage: &'static str,
    limitation: &'static str,
}

#[derive(Debug, Serialize)]
struct FragmentInstructionCostReport {
    instruction_unit: &'static str,
    per_hart: Vec<PerHartFragmentInstructionCost>,
    dataflow_role_sites: Vec<DataflowRoleInstructionCost>,
    scene_dataflow_role_metadata_complete: bool,
    control_words_allocated: usize,
    poll_pairs: usize,
    lrsc_retry_templates: usize,
    /// Number of zero-based scheduler candidate attempts before the selected
    /// candidate succeeded. This is a per-scheduled-target count, not a count
    /// of every composer call made while constructing the whole program.
    candidate_rejection_count: Option<usize>,
    /// Summary is intentionally qualified: successful schedule records keep
    /// the candidate index but discard per-attempt rejection details.
    candidate_rejection_reason_summary: Option<String>,
    candidate_rejection_evidence: String,
    /// Bounded exact diagnostics persisted by the fragment composer for
    /// optional descriptors rejected during preflight. This is distinct from
    /// the scheduled-target retry count above; `None` means the source
    /// manifest did not retain a composer rejection record.
    composition_candidate_rejections:
        Option<riscv_instruction_types::FragmentCandidateRejectionSummary>,
}

#[derive(Debug, Serialize)]
struct PerHartFragmentInstructionCost {
    hart_id: u32,
    testcase_init_source_instructions: usize,
    testcase_test_source_instructions: usize,
    sealed_fragment_source_instructions: usize,
    fragment_init_source_instructions: usize,
    ready_source_instructions: usize,
    body_source_instructions: usize,
    fixed_body_source_instructions: usize,
    random_body_source_instructions: usize,
    restore_done_source_instructions: usize,
    poll_retry_source_instructions: usize,
    expected_trap_sites_planned: usize,
}

#[derive(Debug, Serialize)]
struct DataflowRoleInstructionCost {
    hart_id: u32,
    role: String,
    source_sites: usize,
}

#[derive(Debug, Serialize)]
struct FragmentCoverageLifecycleReport {
    /// Exact architecture/provider-eligible candidate count captured before
    /// scheduler selection. `None` means an older/non-scheduled record did
    /// not preserve the inventory; it is never inferred from selected rows.
    eligible_target_count: Option<usize>,
    /// Stable IDs from that pre-selection inventory, independent of the
    /// selected target and its later construction/observation outcomes.
    eligible_target_ids: Vec<String>,
    eligibility_inventory_source: Option<String>,
    eligible_sampling_variants: usize,
    selected: bool,
    /// Target construction is unknown when no coverage-scheduled target was
    /// selected for this testcase. Do not treat an ordinary unscheduled
    /// testcase as successful construction of a target.
    constructed: Option<bool>,
    /// Final-ELF emission evidence for the selected target only. `None` means
    /// this testcase did not carry a scheduler target or did not classify its
    /// target emission stage.
    emitted_and_linked: Option<bool>,
    executed: Option<bool>,
    normal_completed: Option<bool>,
    expected_trap_observed_sites: Option<usize>,
    unexpected_trap_sites: Option<usize>,
    fully_observed: Option<bool>,
    compared: Option<bool>,
    comparison_match: Option<bool>,
    evidence_stage: &'static str,
}

#[derive(Debug, Serialize)]
struct GeneratedVariantCount {
    variant: String,
    scenario: Option<String>,
    instances: usize,
}

#[derive(Debug, Serialize)]
struct GenerationArtifactPaths {
    testcase_json: Option<PathBuf>,
    /// Direct, self-contained fragment plan artifact. This is emitted even
    /// when `--minimal-artifacts` omits the larger testcase JSON, so seeds,
    /// scene annotations, resource bindings, and the exact composed plan stay
    /// available for offline replay tooling.
    fragment_plan_json: Option<PathBuf>,
    fragment_schedule_json: Option<PathBuf>,
    final_manifest_json: Option<PathBuf>,
    input_instructions_asm: Option<PathBuf>,
    asm: PathBuf,
    preprocessed_asm: PathBuf,
    object_file: PathBuf,
    executable_file: PathBuf,
    disassembly_file: PathBuf,
    hart_sources_json: Option<PathBuf>,
    generation_bundle_json: Option<PathBuf>,
    zero_randomization_baseline_json: Option<PathBuf>,
}

#[derive(Debug, Serialize)]
struct HartSourcesReport {
    schema_version: u32,
    report_type: &'static str,
    core_id: String,
    isa_base: ISABase,
    harts: Vec<HartSourceRecord>,
}

#[derive(Debug, Serialize)]
struct HartSourceRecord {
    hart_id: u32,
    init_source_instruction_count: usize,
    test_source_instruction_count: usize,
    instructions: Vec<HartSourceInstruction>,
}

#[derive(Debug, Serialize)]
struct HartSourceInstruction {
    source_ordinal: usize,
    phase: &'static str,
    sequence_index: usize,
    sequence_part: &'static str,
    instruction: String,
}

#[derive(Debug, Clone, Serialize)]
struct GenerationEvidence<T> {
    status: &'static str,
    value: Option<T>,
    unavailable_reason: Option<String>,
}

impl<T> GenerationEvidence<T> {
    fn available(value: T) -> Self {
        Self {
            status: "available",
            value: Some(value),
            unavailable_reason: None,
        }
    }

    fn unavailable(reason: impl Into<String>) -> Self {
        Self {
            status: "unavailable",
            value: None,
            unavailable_reason: Some(reason.into()),
        }
    }
}

fn fingerprint_json<T: Serialize>(value: &T, label: &'static str) -> GenerationEvidence<GenerationInputFingerprint> {
    match serde_json::to_vec(value) {
        Ok(bytes) => GenerationEvidence::available(GenerationInputFingerprint {
            serialization: label,
            size_bytes: bytes.len(),
            fingerprint_algorithm: "fnv1a64_over_exact_serialized_bytes",
            fingerprint: format!("fnv1a64:{:016x}", stable_fnv1a64(&bytes)),
        }),
        Err(error) => GenerationEvidence::unavailable(format!(
            "could not serialize this effective input to fingerprint it: {error}"
        )),
    }
}

fn source_component_identity(
    package: &str,
    revision: &str,
    dirty: &str,
    fingerprint_algorithm: &str,
    fingerprint: &str,
    file_count: &str,
) -> GenerationSourceIdentity {
    let repository_revision = if revision == "unavailable" {
        GenerationEvidence::unavailable("the source repository revision was unavailable at build time")
    } else {
        GenerationEvidence::available(revision.to_owned())
    };
    let worktree_dirty = match dirty {
        "true" => GenerationEvidence::available(true),
        "false" => GenerationEvidence::available(false),
        _ => GenerationEvidence::unavailable("the source repository worktree state was unavailable at build time"),
    };
    let source_fingerprint_algorithm = if fingerprint_algorithm == "unavailable" {
        GenerationEvidence::unavailable("the build did not fingerprint source files")
    } else {
        GenerationEvidence::available(fingerprint_algorithm.to_owned())
    };
    let source_fingerprint = if fingerprint == "unavailable" {
        GenerationEvidence::unavailable("the source files were unavailable at build time")
    } else {
        GenerationEvidence::available(fingerprint.to_owned())
    };
    let source_file_count = file_count
        .parse::<usize>()
        .map(GenerationEvidence::available)
        .unwrap_or_else(|_| GenerationEvidence::unavailable("source file count was unavailable at build time"));
    let implementation_identity = source_fingerprint
        .value
        .as_deref()
        .map(|fingerprint| {
            GenerationEvidence::available(format!(
                "source:{fingerprint};git:{};worktree_dirty:{}",
                repository_revision
                    .value
                    .as_deref()
                    .unwrap_or("unavailable"),
                worktree_dirty
                    .value
                    .map(|dirty| dirty.to_string())
                    .unwrap_or_else(|| "unavailable".to_owned()),
            ))
        })
        .unwrap_or_else(|| {
            GenerationEvidence::unavailable(
                "source content fingerprint was unavailable at build time",
            )
        });
    GenerationSourceIdentity {
        package: package.to_owned(),
        repository_revision,
        worktree_dirty,
        source_fingerprint_algorithm,
        source_fingerprint,
        source_file_count,
        implementation_identity,
    }
}

fn generation_build_provenance() -> GenerationBuildProvenance {
    GenerationBuildProvenance {
        schema_version: 1,
        fragment_adapter_contract_version: env!("RISCV_FUZZ_FRAGMENT_ADAPTER_CONTRACT_VERSION").to_owned(),
        fragment_rng_algorithm: env!("RISCV_FUZZ_FRAGMENT_RNG_VERSION").to_owned(),
        slot_subseed_derivation: "derive_subseed(root_seed, fragment_id, hart_id, slot_id, attempt); fixed domain tags, no process-randomized Hash",
        legacy_stream_derivation: "descriptor_seed XOR legacy_salt",
        dependency_lock_fingerprint: if env!("RISCV_FUZZ_CARGO_LOCK_FINGERPRINT") == "unavailable" {
            GenerationEvidence::unavailable("workspace Cargo.lock was unavailable at build time")
        } else {
            GenerationEvidence::available(env!("RISCV_FUZZ_CARGO_LOCK_FINGERPRINT").to_owned())
        },
        cli_adapter_source: source_component_identity(
            env!("RISCV_FUZZ_SOURCE_CLI_ADAPTER_PACKAGE"),
            env!("RISCV_FUZZ_SOURCE_CLI_ADAPTER_REVISION"),
            env!("RISCV_FUZZ_SOURCE_CLI_ADAPTER_WORKTREE_DIRTY"),
            env!("RISCV_FUZZ_SOURCE_CLI_ADAPTER_FINGERPRINT_ALGORITHM"),
            env!("RISCV_FUZZ_SOURCE_CLI_ADAPTER_SOURCE_FINGERPRINT"),
            env!("RISCV_FUZZ_SOURCE_CLI_ADAPTER_SOURCE_FILE_COUNT"),
        ),
        testcase_engine_source: source_component_identity(
            env!("RISCV_FUZZ_SOURCE_TESTCASE_ENGINE_PACKAGE"),
            env!("RISCV_FUZZ_SOURCE_TESTCASE_ENGINE_REVISION"),
            env!("RISCV_FUZZ_SOURCE_TESTCASE_ENGINE_WORKTREE_DIRTY"),
            env!("RISCV_FUZZ_SOURCE_TESTCASE_ENGINE_FINGERPRINT_ALGORITHM"),
            env!("RISCV_FUZZ_SOURCE_TESTCASE_ENGINE_SOURCE_FINGERPRINT"),
            env!("RISCV_FUZZ_SOURCE_TESTCASE_ENGINE_SOURCE_FILE_COUNT"),
        ),
        instruction_generator_source: source_component_identity(
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_GENERATOR_PACKAGE"),
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_GENERATOR_REVISION"),
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_GENERATOR_WORKTREE_DIRTY"),
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_GENERATOR_FINGERPRINT_ALGORITHM"),
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_GENERATOR_SOURCE_FINGERPRINT"),
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_GENERATOR_SOURCE_FILE_COUNT"),
        ),
        instruction_types_source: source_component_identity(
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_TYPES_PACKAGE"),
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_TYPES_REVISION"),
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_TYPES_WORKTREE_DIRTY"),
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_TYPES_FINGERPRINT_ALGORITHM"),
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_TYPES_SOURCE_FINGERPRINT"),
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_TYPES_SOURCE_FILE_COUNT"),
        ),
        instruction_schema_source: source_component_identity(
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_SCHEMA_PACKAGE"),
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_SCHEMA_REVISION"),
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_SCHEMA_WORKTREE_DIRTY"),
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_SCHEMA_FINGERPRINT_ALGORITHM"),
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_SCHEMA_SOURCE_FINGERPRINT"),
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_SCHEMA_SOURCE_FILE_COUNT"),
        ),
        instruction_macros_source: source_component_identity(
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_MACROS_PACKAGE"),
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_MACROS_REVISION"),
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_MACROS_WORKTREE_DIRTY"),
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_MACROS_FINGERPRINT_ALGORITHM"),
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_MACROS_SOURCE_FINGERPRINT"),
            env!("RISCV_FUZZ_SOURCE_INSTRUCTION_MACROS_SOURCE_FILE_COUNT"),
        ),
        config_source: source_component_identity(
            env!("RISCV_FUZZ_SOURCE_CONFIG_PACKAGE"),
            env!("RISCV_FUZZ_SOURCE_CONFIG_REVISION"),
            env!("RISCV_FUZZ_SOURCE_CONFIG_WORKTREE_DIRTY"),
            env!("RISCV_FUZZ_SOURCE_CONFIG_FINGERPRINT_ALGORITHM"),
            env!("RISCV_FUZZ_SOURCE_CONFIG_SOURCE_FINGERPRINT"),
            env!("RISCV_FUZZ_SOURCE_CONFIG_SOURCE_FILE_COUNT"),
        ),
        toolchain_source: source_component_identity(
            env!("RISCV_FUZZ_SOURCE_TOOLCHAIN_PACKAGE"),
            env!("RISCV_FUZZ_SOURCE_TOOLCHAIN_REVISION"),
            env!("RISCV_FUZZ_SOURCE_TOOLCHAIN_WORKTREE_DIRTY"),
            env!("RISCV_FUZZ_SOURCE_TOOLCHAIN_FINGERPRINT_ALGORITHM"),
            env!("RISCV_FUZZ_SOURCE_TOOLCHAIN_SOURCE_FINGERPRINT"),
            env!("RISCV_FUZZ_SOURCE_TOOLCHAIN_SOURCE_FILE_COUNT"),
        ),
    }
}

fn generation_input_provenance(
    cfg: &ExperimentConfig,
    testcase_config: &riscv_fuzz_testcase_engine::testcase::TestCaseConfig,
    generator_request: Option<&serde_json::Value>,
    config_sources: &[GenerationInputSource],
) -> GenerationInputProvenance {
    GenerationInputProvenance {
        config_sources: config_sources.to_vec(),
        effective_experiment_config: fingerprint_json(
            cfg,
            "serde_json_struct_serialization_v1",
        ),
        effective_testcase_config: fingerprint_json(
            testcase_config,
            "serde_json_struct_serialization_v1",
        ),
        fragment_generator_request: generator_request
            .map(|request| fingerprint_json(request, "serde_json_value_serialization_v1"))
            .unwrap_or_else(|| {
                GenerationEvidence::unavailable(
                    "this generated testcase did not carry a fragment generator request",
                )
            }),
    }
}

#[derive(Debug, Clone, Serialize)]
struct GenerationArtifactReference {
    status: &'static str,
    path: Option<PathBuf>,
    /// New generation bundles use canonical absolute paths, avoiding the
    /// ambiguity of resolving a relative output path from whichever cwd a
    /// later replay happens to use. `unavailable` is deliberately not
    /// guessed from the replay process.
    path_base: &'static str,
    json_pointer: Option<String>,
    /// Exact bytes currently present at this artifact path. This makes the
    /// generated ELF/object/source bundle independently identifiable even
    /// when it is copied away from the pass-level artifact index.
    file_identity: GenerationEvidence<GenerationArtifactFileIdentity>,
    unavailable_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct GenerationArtifactFileIdentity {
    size_bytes: u64,
    fingerprint_algorithm: &'static str,
    fingerprint: String,
}

impl GenerationArtifactReference {
    fn available(path: impl Into<PathBuf>, json_pointer: Option<String>) -> Self {
        let supplied_path = path.into();
        let canonical_path = std::fs::canonicalize(&supplied_path).ok();
        let (path, path_base) = match canonical_path {
            Some(path) => (path, "absolute"),
            None => (supplied_path, "unavailable"),
        };
        let file_identity = match std::fs::read(&path) {
            Ok(bytes) => GenerationEvidence::available(GenerationArtifactFileIdentity {
                size_bytes: bytes.len() as u64,
                fingerprint_algorithm: "fnv1a64_over_exact_file_bytes",
                fingerprint: format!("fnv1a64:{:016x}", stable_fnv1a64(&bytes)),
            }),
            Err(error) => GenerationEvidence::unavailable(format!(
                "artifact bytes could not be read while the bundle was written: {error}"
            )),
        };
        Self {
            status: "available",
            path: Some(path),
            path_base,
            json_pointer,
            file_identity,
            unavailable_reason: None,
        }
    }

    fn rebase_to_bundle_directory(&mut self, bundle_directory: &Path) {
        if self.path_base != "absolute" {
            return;
        }
        let Some(path) = self.path.as_deref() else {
            self.path_base = "unavailable";
            return;
        };
        let Ok(bundle_directory) = std::fs::canonicalize(bundle_directory) else {
            self.path_base = "unavailable";
            return;
        };
        let Ok(path) = std::fs::canonicalize(path) else {
            self.path_base = "unavailable";
            return;
        };
        if let Ok(relative_path) = path.strip_prefix(&bundle_directory) {
            self.path = Some(relative_path.to_path_buf());
            self.path_base = "bundle_directory";
        } else {
            self.path = Some(path);
            self.path_base = "absolute";
        }
    }

    fn unavailable(reason: impl Into<String>) -> Self {
        Self {
            status: "unavailable",
            path: None,
            path_base: "unavailable",
            json_pointer: None,
            file_identity: GenerationEvidence::unavailable(
                "no concrete artifact file path was emitted",
            ),
            unavailable_reason: Some(reason.into()),
        }
    }

    fn unavailable_at(path: impl Into<PathBuf>, reason: impl Into<String>) -> Self {
        Self {
            status: "unavailable",
            path: Some(path.into()),
            path_base: "unavailable",
            json_pointer: None,
            file_identity: GenerationEvidence::unavailable(
                "artifact was not emitted by the current generation attempt",
            ),
            unavailable_reason: Some(reason.into()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct GenerationFileStamp {
    size_bytes: u64,
    modified_since_epoch_nanos: Option<u128>,
    fingerprint: Option<u64>,
}

#[derive(Debug, Default)]
struct GenerationAttemptSnapshot {
    files: BTreeMap<PathBuf, Option<GenerationFileStamp>>,
}

#[derive(Debug, Serialize)]
struct GenerationFailureContext {
    schema_version: u32,
    report_type: &'static str,
    artifact_index: &'static str,
    failure_stage: &'static str,
    failure_summary: String,
    run_dir: PathBuf,
    core_id: String,
    isa_base: ISABase,
    minimal_artifacts: bool,
    request: GenerationEvidence<serde_json::Value>,
    input_provenance: GenerationEvidence<GenerationInputProvenance>,
    profile: GenerationEvidence<serde_json::Value>,
    /// Pin the actual request-scoped instruction catalog in the failure
    /// context itself when coverage materialization reached that point. The
    /// referenced coverage sidecar remains the full source of truth; this
    /// compact copy makes catalog/version provenance directly available to
    /// failure triage without guessing it from the generator request.
    policy_version: GenerationEvidence<serde_json::Value>,
    build_provenance: GenerationEvidence<GenerationBuildProvenance>,
    seed_summary: GenerationEvidence<serde_json::Value>,
    source_artifacts: Vec<GenerationArtifactReference>,
    manifest_artifacts: Vec<GenerationArtifactReference>,
    coverage_artifacts: Vec<GenerationArtifactReference>,
    build_artifacts: Vec<GenerationArtifactReference>,
    rejection_summary: GenerationEvidence<serde_json::Value>,
    evidence_limitations: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
struct GenerationInputProvenance {
    /// Original config/overlay bytes are copied below the generation run
    /// directory so an archived replay bundle can retain the actual inputs.
    config_sources: Vec<GenerationInputSource>,
    effective_experiment_config: GenerationEvidence<GenerationInputFingerprint>,
    effective_testcase_config: GenerationEvidence<GenerationInputFingerprint>,
    fragment_generator_request: GenerationEvidence<GenerationInputFingerprint>,
}

#[derive(Debug, Clone, Serialize)]
struct GenerationInputSource {
    role: String,
    original_path: PathBuf,
    archived_file: GenerationArtifactReference,
}

#[derive(Debug, Clone, Serialize)]
struct GenerationInputFingerprint {
    serialization: &'static str,
    size_bytes: usize,
    fingerprint_algorithm: &'static str,
    fingerprint: String,
}

#[derive(Debug, Clone, Serialize)]
struct GenerationSourceIdentity {
    package: String,
    repository_revision: GenerationEvidence<String>,
    worktree_dirty: GenerationEvidence<bool>,
    source_fingerprint_algorithm: GenerationEvidence<String>,
    source_fingerprint: GenerationEvidence<String>,
    source_file_count: GenerationEvidence<usize>,
    /// `git:<revision>+<fingerprint>` identifies both the committed source
    /// base and local source edits when the working tree is dirty.
    implementation_identity: GenerationEvidence<String>,
}

#[derive(Debug, Clone, Serialize)]
struct GenerationBuildProvenance {
    schema_version: u32,
    fragment_adapter_contract_version: String,
    fragment_rng_algorithm: String,
    slot_subseed_derivation: &'static str,
    legacy_stream_derivation: &'static str,
    dependency_lock_fingerprint: GenerationEvidence<String>,
    cli_adapter_source: GenerationSourceIdentity,
    testcase_engine_source: GenerationSourceIdentity,
    instruction_generator_source: GenerationSourceIdentity,
    instruction_types_source: GenerationSourceIdentity,
    instruction_schema_source: GenerationSourceIdentity,
    instruction_macros_source: GenerationSourceIdentity,
    config_source: GenerationSourceIdentity,
    toolchain_source: GenerationSourceIdentity,
}

fn generation_evidence_paths(run_dir: &Path) -> Vec<PathBuf> {
    [
        "testcase.json",
        "input_sources/base.toml",
        "input_sources/overlay_000.toml",
        "input_sources/overlay_001.toml",
        "input_sources/overlay_002.toml",
        "input_sources/overlay_003.toml",
        "input_sources/overlay_004.toml",
        "input_sources/overlay_005.toml",
        "input_sources/overlay_006.toml",
        "input_sources/overlay_007.toml",
        "input_sources/overlay_008.toml",
        "input_sources/overlay_009.toml",
        "input_instructions.asm",
        "hart_sources.json",
        "program.S",
        "program.s",
        "fragment_plan.json",
        "fragment_schedule.json",
        "fragment_schedule_failure.json",
        "final_manifest.json",
        "fragment_coverage.json",
        "generation_summary.json",
        "generation_bundle.json",
        "program.o",
        "program.elf",
        "program.dump",
    ]
    .into_iter()
    .map(|name| run_dir.join(name))
    .collect()
}

fn archive_generation_input_sources(
    run_dir: &Path,
    config_paths: &[PathBuf],
) -> Vec<GenerationInputSource> {
    let archive_dir = run_dir.join("input_sources");
    let directory_result = fs::create_dir_all(&archive_dir);
    config_paths
        .iter()
        .enumerate()
        .map(|(index, original_path)| {
            let role = if index == 0 {
                "base_config".to_owned()
            } else {
                format!("overlay_{:03}", index - 1)
            };
            let file_name = if index == 0 {
                "base.toml".to_owned()
            } else {
                format!("overlay_{:03}.toml", index - 1)
            };
            let archived_path = archive_dir.join(file_name);
            let archived_file = match directory_result.as_ref() {
                Err(error) => GenerationArtifactReference::unavailable_at(
                    archived_path,
                    format!("could not create the config input archive directory: {error}"),
                ),
                Ok(()) => match fs::read(original_path) {
                    Err(error) => GenerationArtifactReference::unavailable_at(
                        archived_path,
                        format!("could not read original config input {}: {error}", original_path.display()),
                    ),
                    Ok(bytes) => match fs::write(&archived_path, bytes) {
                        Err(error) => GenerationArtifactReference::unavailable_at(
                            archived_path,
                            format!("could not archive original config input: {error}"),
                        ),
                        Ok(()) => GenerationArtifactReference::available(archived_path, None),
                    },
                },
            };
            GenerationInputSource {
                role,
                original_path: original_path.clone(),
                archived_file,
            }
        })
        .collect()
}

fn generation_file_stamp(path: &Path) -> Option<GenerationFileStamp> {
    let metadata = std::fs::metadata(path).ok()?;
    let bytes = std::fs::read(path).ok()?;
    let modified_since_epoch_nanos = metadata
        .modified()
        .ok()
        .and_then(|modified| modified.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|duration| duration.as_nanos());
    Some(GenerationFileStamp {
        size_bytes: metadata.len(),
        modified_since_epoch_nanos,
        fingerprint: Some(stable_fnv1a64(&bytes)),
    })
}

fn snapshot_generation_attempt(run_dir: &Path) -> GenerationAttemptSnapshot {
    GenerationAttemptSnapshot {
        files: generation_evidence_paths(run_dir)
            .into_iter()
            .map(|path| {
                let stamp = generation_file_stamp(&path);
                (path, stamp)
            })
            .collect(),
    }
}

fn generation_attempt_artifact_reference(
    path: &Path,
    snapshot: &GenerationAttemptSnapshot,
    json_pointer: Option<String>,
    unavailable_reason: &str,
) -> GenerationArtifactReference {
    let current = generation_file_stamp(path);
    let previous = snapshot.files.get(path).cloned().flatten();
    match current {
        Some(stamp) if previous.as_ref() != Some(&stamp) => {
            GenerationArtifactReference::available(path.to_path_buf(), json_pointer)
        }
        Some(_) => GenerationArtifactReference::unavailable_at(
            path.to_path_buf(),
            "a file exists at this path, but its contents/identity were already present before this attempt; it is not attributed as current-attempt evidence",
        ),
        None => GenerationArtifactReference::unavailable_at(
            path.to_path_buf(),
            unavailable_reason.to_string(),
        ),
    }
}

fn read_generation_artifact_json(
    reference: &GenerationArtifactReference,
) -> Option<serde_json::Value> {
    if reference.status != "available" {
        return None;
    }
    let path = reference.path.as_ref()?;
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

fn persist_generation_failure_context(
    cfg: &ExperimentConfig,
    run_dir: &Path,
    core_id: &str,
    isa_override: Option<ISABase>,
    minimal_artifacts: bool,
    fragment_coverage_slot: Option<u64>,
    config_sources: &[GenerationInputSource],
    failure_summary: String,
    snapshot: &GenerationAttemptSnapshot,
) -> Result<()> {
    let mut testcase_config = cfg.testcase_config.clone();
    if let Some(isa) = isa_override {
        testcase_config.isa_base = isa;
    }
    let isa_base = testcase_config.isa_base;
    let generation_policy = effective_generation_contract(cfg).0;
    let request = serde_json::to_value(&testcase_config)
        .map(GenerationEvidence::available)
        .unwrap_or_else(|error| {
            GenerationEvidence::unavailable(format!(
                "effective testcase request could not be serialized: {error}"
            ))
        });
    let build_provenance = GenerationEvidence::available(generation_build_provenance());
    let reference = |name: &str, pointer: Option<&str>, reason: &str| {
        generation_attempt_artifact_reference(
            &run_dir.join(name),
            snapshot,
            pointer.map(str::to_owned),
            reason,
        )
    };
    let fragment_plan = reference(
        "fragment_plan.json",
        Some("/plan"),
        "fragment generation did not produce a persisted plan before failing",
    );
    let plan_json = read_generation_artifact_json(&fragment_plan);
    let plan_body = plan_json.as_ref().and_then(|json| json.get("plan"));
    let preliminary_coverage = reference(
        "fragment_coverage.json",
        Some("/generator_request"),
        "coverage request was not materialized before failure",
    );
    let coverage_json = read_generation_artifact_json(&preliminary_coverage);
    let mut effective_config = cfg.clone();
    effective_config.testcase_config = testcase_config.clone();
    let input_provenance = GenerationEvidence::available(generation_input_provenance(
        &effective_config,
        &testcase_config,
        coverage_json
            .as_ref()
            .and_then(|coverage| coverage.get("generator_request")),
        config_sources,
    ));
    let policy_version = coverage_json
        .as_ref()
        .and_then(|coverage| coverage.get("instruction_policy_inventory"))
        .filter(|inventory| !inventory.is_null())
        .map(|inventory| {
            GenerationEvidence::available(serde_json::json!({
                "inventory_schema_version": inventory.get("schema_version"),
                "catalog_repository": inventory.get("catalog_repository"),
                "catalog_branch": inventory.get("catalog_branch"),
                "catalog_commit": inventory.get("catalog_commit"),
                "encoding_metadata_scope": inventory.get("encoding_metadata_scope"),
                "execution_profile": inventory.get("execution_profile"),
                "generator_rule_implementation_revision": build_provenance
                    .value
                    .as_ref()
                    .map(|provenance| provenance.instruction_generator_source.implementation_identity.clone())
                    .unwrap_or_else(|| GenerationEvidence::unavailable(
                        "instruction generator source identity was unavailable in build provenance",
                    )),
            }))
        })
        .unwrap_or_else(|| {
            GenerationEvidence::unavailable(
                "the current-attempt coverage report did not contain a request-scoped instruction policy inventory",
            )
        });
    let resolved_extensions = coverage_json
        .as_ref()
        .and_then(|json| json.get("generator_request"))
        .and_then(|request| request.get("enabled_extensions"))
        .and_then(serde_json::Value::as_array)
        .map(|extensions| {
            extensions
                .iter()
                .filter_map(serde_json::Value::as_str)
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .map(GenerationEvidence::available)
        .unwrap_or_else(|| {
            GenerationEvidence::unavailable(
                "provider extension intersection was not captured in the current-attempt coverage report",
            )
        });
    let coverage_profile_id = plan_body
        .and_then(|plan| plan.get("coverage_schedule"))
        .and_then(|schedule| schedule.get("coverage_profile_id"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
        .map(GenerationEvidence::available)
        .unwrap_or_else(|| {
            GenerationEvidence::unavailable(
                "no current-attempt coverage schedule recorded a provider profile ID",
            )
        });
    let profile = GenerationEvidence::available(serde_json::json!({
        "core_id": core_id,
        "isa_base": isa_base,
        "generation_policy": generation_policy,
        "minimal_artifacts": minimal_artifacts,
        "fragment_coverage_slot": fragment_coverage_slot,
        "coverage_profile_id": coverage_profile_id,
        "resolved_provider_extensions": resolved_extensions,
    }));
    let fragment_seeds = plan_body
        .map(|plan| {
            serde_json::json!({
                "shuffle_seed": plan.get("shuffle_seed"),
                "descriptor_seed": plan.get("descriptor_seed"),
                "coverage_schedule": plan.get("coverage_schedule"),
                "rng_algorithm": env!("RISCV_FUZZ_FRAGMENT_RNG_VERSION"),
                "fragments": plan.get("fragments").and_then(serde_json::Value::as_array).map(|fragments| {
                    fragments.iter().map(|fragment| serde_json::json!({
                        "instance_id": fragment.get("instance_id"),
                        "seed": fragment.get("seed"),
                        "random_streams": fragment.get("random_streams"),
                    })).collect::<Vec<_>>()
                }),
            })
        })
        .map(GenerationEvidence::available)
        .unwrap_or_else(|| {
            GenerationEvidence::unavailable(
                "no current-attempt fragment plan was available to recover derived seeds",
            )
        });
    let seed_summary = GenerationEvidence::available(serde_json::json!({
        "testcase_root_seed": GenerationEvidence::available(testcase_config.seed),
        "fragment_plan_seeds": fragment_seeds,
    }));

    let composition_rejections = plan_body
        .and_then(|plan| plan.get("candidate_rejections"))
        .filter(|value| !value.is_null());
    let schedule_rejection_evidence = plan_body
        .and_then(|plan| plan.get("coverage_schedule"))
        .filter(|value| !value.is_null());
    let scheduler_generation_failure = reference(
        "fragment_schedule_failure.json",
        None,
        "no current-attempt scheduled-target construction failure was persisted",
    );
    let scheduler_generation_failure_json =
        read_generation_artifact_json(&scheduler_generation_failure);
    let exact_scheduler_rejection_reasons = scheduler_generation_failure_json
        .as_ref()
        .and_then(|report| report.get("failures"))
        .and_then(serde_json::Value::as_array)
        .map(|failures| {
            failures
                .iter()
                .filter_map(|failure| failure.get("attempts").and_then(serde_json::Value::as_array))
                .flat_map(|attempts| attempts.iter())
                .filter_map(serde_json::Value::as_str)
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .filter(|reasons| !reasons.is_empty())
        .map(GenerationEvidence::available)
        .unwrap_or_else(|| {
            GenerationEvidence::unavailable(
                "no current-attempt scheduled-target construction attempt reasons were persisted",
            )
        });
    let rejection_summary = if composition_rejections.is_some()
        || schedule_rejection_evidence.is_some()
        || scheduler_generation_failure_json.is_some()
    {
        GenerationEvidence::available(serde_json::json!({
            "composition_rejections": composition_rejections,
            "scheduler_attempt": schedule_rejection_evidence.map(|schedule| serde_json::json!({
                "target_id": schedule.get("target_id"),
                "candidate_attempt": schedule.get("candidate_attempt"),
                "reason": schedule.get("reason"),
            })),
            "scheduled_target_construction_failure": scheduler_generation_failure_json,
            "exact_scheduler_rejection_reasons": exact_scheduler_rejection_reasons,
        }))
    } else {
        GenerationEvidence::unavailable(
            "no current-attempt persisted fragment/scheduler rejection summary is available; any diagnostic text returned by the generator is retained in failure_summary",
        )
    };

    let source_artifacts = vec![
        reference(
            "testcase.json",
            None,
            "full-artifact generated testcase JSON was not emitted (minimal mode may omit it)",
        ),
        reference(
            "hart_sources.json",
            None,
            "typed source materialization did not complete before failure",
        ),
        reference(
            "program.S",
            None,
            "assembly source was not emitted before failure",
        ),
        reference(
            "input_instructions.asm",
            None,
            "full-artifact input instruction snapshot was not emitted (minimal mode may omit it)",
        ),
    ];
    let manifest_artifacts = vec![
        fragment_plan,
        reference(
            "fragment_schedule.json",
            None,
            "scheduler did not emit a schedule sidecar before failure",
        ),
        scheduler_generation_failure,
        reference(
            "final_manifest.json",
            None,
            "final ELF mapping/verification did not emit a linked manifest before failure",
        ),
    ];
    let coverage_artifacts = vec![
        preliminary_coverage,
        reference(
            "generation_summary.json",
            Some("/fragment_coverage"),
            "generation summary is only written after linking and final manifest processing",
        ),
        reference(
            "generation_bundle.json",
            None,
            "generation bundle index is only written after successful artifact assembly",
        ),
    ];
    let build_artifacts = vec![
        reference(
            "program.s",
            None,
            "assembler preprocessed source was not emitted before failure",
        ),
        reference(
            "program.o",
            None,
            "object file was not emitted before failure",
        ),
        reference(
            "program.elf",
            None,
            "linked executable was not emitted before failure",
        ),
        reference(
            "program.dump",
            None,
            "final disassembly was not emitted before failure",
        ),
    ];
    let mut evidence_limitations = vec![
        "generation failure context records only artifacts proven to have changed during this attempt; pre-existing files at reused paths are explicitly unavailable".to_string(),
        "this CLI generate path stops before CPU execution, so runtime trace, retirement, and comparison evidence are unavailable".to_string(),
    ];
    if plan_body.is_none() {
        evidence_limitations.push(
            "generation failed before a current-attempt paired-fragment plan could be persisted".to_string(),
        );
    }

    let context = GenerationFailureContext {
        schema_version: 3,
        report_type: "generation_failure_context_artifact_index",
        artifact_index: "failure_context.json",
        failure_stage: "generation_link_or_preexecution_validation",
        failure_summary,
        run_dir: run_dir.to_path_buf(),
        core_id: core_id.to_owned(),
        isa_base,
        minimal_artifacts,
        request,
        input_provenance,
        profile,
        policy_version,
        build_provenance,
        seed_summary,
        source_artifacts,
        manifest_artifacts,
        coverage_artifacts,
        build_artifacts,
        rejection_summary,
        evidence_limitations,
    };
    write_json_pretty(&run_dir.join("failure_context.json"), &context)
        .with_context(|| format!("failed to write {}/failure_context.json", run_dir.display()))
}

#[derive(Debug, Serialize)]
struct GenerationInstructionPolicyVersion {
    inventory_schema_version: u32,
    catalog_repository: String,
    catalog_branch: String,
    catalog_commit: String,
    encoding_metadata_scope: String,
    version_scope: &'static str,
    generator_rule_implementation_revision: GenerationEvidence<String>,
}

#[derive(Debug, Serialize)]
struct GenerationProfileRecord {
    generation_policy: riscv_fuzz_testcase_engine::DifferentialGenerationPolicy,
    testcase_config: serde_json::Value,
    scheduler_coverage_profile_id: GenerationEvidence<String>,
    enabled_instruction_extensions: GenerationEvidence<Vec<String>>,
}

#[derive(Debug, Serialize)]
struct GenerationSeedRecord {
    rng_algorithm: String,
    testcase_root_seed: GenerationEvidence<Option<u64>>,
    fragment_shuffle_seed: GenerationEvidence<u64>,
    fragment_descriptor_seed: GenerationEvidence<u64>,
    scheduler_selection_seed: GenerationEvidence<u64>,
    scheduler_request_seed: GenerationEvidence<u64>,
    per_fragment_seeds: Vec<FragmentSeedRecord>,
}

#[derive(Debug, Serialize)]
struct FragmentSeedRecord {
    fragment_instance_id: u64,
    seed: u64,
}

#[derive(Debug, Serialize)]
struct GenerationBundleFragment {
    fragment_instance_id: u64,
    fragment_order_index: usize,
    fragment_kind: riscv_instruction_types::FragmentKind,
    variant: String,
    seed: u64,
    body_length: usize,
    rounds: u32,
    /// Exact builder substreams (derivation tuple and resulting seed) captured
    /// by the fragment generator. This is copied from the persisted plan,
    /// never regenerated from source order during replay.
    random_streams: GenerationEvidence<Vec<riscv_instruction_types::FragmentRandomStreamRecord>>,
    scene_ir: GenerationArtifactReference,
    slot_contracts: GenerationArtifactReference,
    descriptor: GenerationArtifactReference,
    private_resources: GenerationArtifactReference,
}

#[derive(Debug, Serialize)]
struct GenerationRejectionSummary {
    composition_rejections: GenerationEvidence<
        riscv_instruction_types::FragmentCandidateRejectionSummary,
    >,
    scheduler_candidate_attempt_index: GenerationEvidence<u32>,
    exact_scheduler_rejection_reasons: GenerationEvidence<Vec<String>>,
}

#[derive(Debug, Serialize)]
struct GenerationBundleArtifacts {
    /// The complete serialized testcase is the primary input consumed by
    /// `exec diff --replay`. Minimal-artifact mode intentionally omits it, so
    /// the bundle records that absence explicitly rather than forcing replay
    /// tooling to infer it from `generation_summary.json`.
    testcase_json: GenerationArtifactReference,
    fragment_plan: GenerationArtifactReference,
    fragment_schedule: GenerationArtifactReference,
    scene_index: GenerationArtifactReference,
    resource_index: Vec<GenerationArtifactReference>,
    hart_sources: Vec<GenerationArtifactReference>,
    generated_assembly: GenerationArtifactReference,
    preprocessed_assembly: GenerationArtifactReference,
    object_file: GenerationArtifactReference,
    executable_elf: GenerationArtifactReference,
    disassembly: GenerationArtifactReference,
    final_manifest: GenerationArtifactReference,
    coverage: GenerationArtifactReference,
    generation_summary: GenerationArtifactReference,
    zero_randomization_baseline: GenerationArtifactReference,
}

#[derive(Debug, Serialize)]
struct ZeroRandomizationBaselineReport {
    schema_version: u32,
    report_type: &'static str,
    artifact_path_base_version: &'static str,
    /// `confirmed_zero_randomization_baseline` is used only when the paired
    /// generator request is Off, the sealed source roles contain no random
    /// BODY instructions, and source/ELF identities are available.
    status: &'static str,
    baseline_id: GenerationEvidence<String>,
    core_id: String,
    isa_base: ISABase,
    generation_policy: GenerationEvidence<riscv_fuzz_testcase_engine::DifferentialGenerationPolicy>,
    testcase_profile: GenerationEvidence<serde_json::Value>,
    fragment_generator_request: GenerationEvidence<serde_json::Value>,
    randomization_mode: GenerationEvidence<String>,
    requested_body_length_range: GenerationEvidence<serde_json::Value>,
    effective_randomized_slot_operation_budget: GenerationEvidence<u64>,
    emitted_random_body_source_instruction_count: GenerationEvidence<usize>,
    testcase_root_seed: GenerationEvidence<Option<u64>>,
    derived_fragment_seeds: GenerationEvidence<serde_json::Value>,
    required_provider_ids: Vec<String>,
    artifacts: ZeroRandomizationBaselineArtifacts,
    /// `exec generate` does not execute the testcase. A runtime trace may be
    /// attached by a later diff run, but its absence here is explicit and no
    /// trace identity is fabricated.
    runtime_trace: GenerationArtifactReference,
    evidence_limitations: Vec<String>,
}

#[derive(Debug, Serialize)]
struct ZeroRandomizationBaselineArtifacts {
    testcase_json: GenerationArtifactReference,
    typed_hart_sources: GenerationArtifactReference,
    generated_assembly: GenerationArtifactReference,
    preprocessed_assembly: GenerationArtifactReference,
    object_file: GenerationArtifactReference,
    executable_elf: GenerationArtifactReference,
    final_manifest: GenerationArtifactReference,
}

#[derive(Serialize)]
struct ZeroRandomizationBaselineIdentity<'a> {
    core_id: &'a str,
    isa_base: ISABase,
    generation_policy: riscv_fuzz_testcase_engine::DifferentialGenerationPolicy,
    testcase_profile: &'a serde_json::Value,
    fragment_generator_request: &'a serde_json::Value,
    testcase_root_seed: Option<u64>,
    derived_fragment_seeds: &'a serde_json::Value,
    required_provider_ids: &'a [String],
    artifacts: &'a ZeroRandomizationBaselineArtifacts,
}

#[derive(Debug, Serialize)]
struct GenerationBundleReport {
    schema_version: u32,
    report_type: &'static str,
    artifact_path_base_version: &'static str,
    core_id: String,
    /// Exact provider set required to execute this serialized testcase. This
    /// remains separate from the command's primary `core_id`, which may name
    /// only the provider used to assemble the shared source artifact.
    required_provider_ids: Vec<String>,
    isa_base: ISABase,
    hart_count: usize,
    profile: GenerationEvidence<GenerationProfileRecord>,
    input_provenance: GenerationEvidence<GenerationInputProvenance>,
    build_provenance: GenerationEvidence<GenerationBuildProvenance>,
    policy_version: GenerationEvidence<GenerationInstructionPolicyVersion>,
    generator_request: GenerationEvidence<serde_json::Value>,
    seeds: GenerationSeedRecord,
    fragments: Vec<GenerationBundleFragment>,
    resources: Vec<GenerationArtifactReference>,
    comparison_contracts: GenerationArtifactReference,
    rejection_summary: GenerationRejectionSummary,
    artifacts: GenerationBundleArtifacts,
}

fn generation_bundle_report(
    core_id: &str,
    isa_base: ISABase,
    effective_experiment_config: &ExperimentConfig,
    generation_policy: riscv_fuzz_testcase_engine::DifferentialGenerationPolicy,
    testcase: &riscv_fuzz_testcase_engine::testcase::GeneratedTestCase,
    artifact_base_dir: &Path,
    testcase_path: Option<&Path>,
    coverage: Option<&FragmentCoverageReport>,
    fragment_plan_path: Option<&Path>,
    fragment_schedule_path: Option<&Path>,
    final_manifest_path: Option<&Path>,
    hart_sources_path: &Path,
    asm_path: &Path,
    preprocessed_asm_path: &Path,
    object_file_path: &Path,
    executable_file_path: &Path,
    disassembly_path: &Path,
    summary_path: &Path,
    zero_randomization_baseline_path: &Path,
    config_sources: &[GenerationInputSource],
) -> Result<GenerationBundleReport> {
    let plan = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|sequence_plan| sequence_plan.fragment_contract());
    let testcase_config = serde_json::to_value(&testcase.config).map_err(|error| {
        CliError::new(format!("failed to serialize effective testcase profile: {error}"))
    })?;
    let inventory = coverage.and_then(|coverage| coverage.instruction_policy_inventory.as_ref());
    let profile = GenerationProfileRecord {
        generation_policy,
        testcase_config,
        scheduler_coverage_profile_id: plan
            .and_then(|record| record.coverage_schedule.as_ref())
            .and_then(|schedule| schedule.coverage_profile_id.clone())
            .map(GenerationEvidence::available)
            .unwrap_or_else(|| {
                GenerationEvidence::unavailable(
                    "this generated fragment plan has no persisted scheduler profile ID",
                )
            }),
        enabled_instruction_extensions: inventory
            .map(|inventory| GenerationEvidence::available(inventory.enabled_extensions.clone()))
            .unwrap_or_else(|| {
                GenerationEvidence::unavailable(
                    "no request-scoped instruction policy inventory was emitted",
                )
            }),
    };
    let build_provenance = GenerationEvidence::available(generation_build_provenance());
    let policy_version = inventory
        .map(|inventory| {
            GenerationEvidence::available(GenerationInstructionPolicyVersion {
                inventory_schema_version: inventory.schema_version,
                catalog_repository: inventory.catalog_repository.clone(),
                catalog_branch: inventory.catalog_branch.clone(),
                catalog_commit: inventory.catalog_commit.clone(),
                encoding_metadata_scope: inventory.encoding_metadata_scope.clone(),
                version_scope: "request-scoped inventory, catalog identity, and build-recorded generator source identity",
                generator_rule_implementation_revision: build_provenance
                    .value
                    .as_ref()
                    .map(|provenance| provenance.instruction_generator_source.implementation_identity.clone())
                    .unwrap_or_else(|| GenerationEvidence::unavailable(
                        "instruction generator source identity was unavailable in build provenance",
                    )),
            })
        })
        .unwrap_or_else(|| {
            GenerationEvidence::unavailable(
                "instruction policy inventory is unavailable for this generated testcase",
            )
        });
    let generator_request = coverage
        .map(|coverage| {
            serde_json::to_value(&coverage.generator_request)
                .map(GenerationEvidence::available)
                .map_err(|error| {
                    CliError::new(format!("failed to serialize fragment generator request: {error}"))
                })
        })
        .transpose()?
        .unwrap_or_else(|| {
            GenerationEvidence::unavailable(
                "this testcase has no paired-fragment generator request",
            )
        });
    let mut effective_config = effective_experiment_config.clone();
    effective_config.testcase_config = testcase.config.clone();
    let input_provenance = GenerationEvidence::available(generation_input_provenance(
        &effective_config,
        &testcase.config,
        generator_request.value.as_ref(),
        config_sources,
    ));

    let fragments = plan
        .map(|record| {
            record
                .fragments
                .iter()
                .enumerate()
                .map(|(index, fragment)| {
                    let scene_pointer = format!("/plan/fragments/{index}/scene_ir_json");
                    let descriptor_pointer = format!("/plan/fragments/{index}/descriptor_json");
                    let private_resources_pointer =
                        format!("/plan/fragments/{index}/private_bases");
                    GenerationBundleFragment {
                        fragment_instance_id: fragment.instance_id,
                        fragment_order_index: fragment.order_index,
                        fragment_kind: fragment.kind,
                        variant: fragment.variant.clone(),
                        seed: fragment.seed,
                        body_length: fragment.body_length,
                        rounds: fragment.rounds,
                        random_streams: fragment
                            .random_streams
                            .clone()
                            .map(GenerationEvidence::available)
                            .unwrap_or_else(|| GenerationEvidence::unavailable(
                                "fragment plan predates the persisted random-stream ledger",
                            )),
                        scene_ir: match (&fragment_plan_path, &fragment.scene_ir_json) {
                            (Some(path), Some(_)) => GenerationArtifactReference::available(
                                path.to_path_buf(),
                                Some(scene_pointer.clone()),
                            ),
                            (_, None) => GenerationArtifactReference::unavailable(
                                "the persisted fragment record has no Scene IR annotation",
                            ),
                            (None, Some(_)) => GenerationArtifactReference::unavailable(
                                "the fragment plan artifact path is unavailable",
                            ),
                        },
                        slot_contracts: match (&fragment_plan_path, &fragment.scene_ir_json) {
                            (Some(path), Some(_)) => GenerationArtifactReference::available(
                                path.to_path_buf(),
                                Some(scene_pointer),
                            ),
                            (_, None) => GenerationArtifactReference::unavailable(
                                "the persisted fragment record has no Scene IR slot/contract annotation",
                            ),
                            (None, Some(_)) => GenerationArtifactReference::unavailable(
                                "the fragment plan artifact path is unavailable",
                            ),
                        },
                        descriptor: artifact_reference(
                            fragment_plan_path,
                            Some(descriptor_pointer),
                            "the fragment plan artifact path is unavailable",
                        ),
                        private_resources: artifact_reference(
                            fragment_plan_path,
                            Some(private_resources_pointer),
                            "the fragment plan artifact path is unavailable",
                        ),
                    }
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let seed_record = GenerationSeedRecord {
        rng_algorithm: env!("RISCV_FUZZ_FRAGMENT_RNG_VERSION").to_owned(),
        testcase_root_seed: GenerationEvidence::available(testcase.config.seed),
        fragment_shuffle_seed: plan
            .map(|record| GenerationEvidence::available(record.shuffle_seed))
            .unwrap_or_else(|| GenerationEvidence::unavailable("no fragment plan was emitted")),
        fragment_descriptor_seed: plan
            .map(|record| GenerationEvidence::available(record.descriptor_seed))
            .unwrap_or_else(|| GenerationEvidence::unavailable("no fragment plan was emitted")),
        scheduler_selection_seed: plan
            .and_then(|record| record.coverage_schedule.as_ref())
            .map(|schedule| GenerationEvidence::available(schedule.selection_seed))
            .unwrap_or_else(|| {
                GenerationEvidence::unavailable("no coverage scheduler selection was recorded")
            }),
        scheduler_request_seed: plan
            .and_then(|record| record.coverage_schedule.as_ref())
            .map(|schedule| GenerationEvidence::available(schedule.request_seed))
            .unwrap_or_else(|| {
                GenerationEvidence::unavailable("no coverage scheduler request seed was recorded")
            }),
        per_fragment_seeds: plan
            .map(|record| {
                record
                    .fragments
                    .iter()
                    .map(|fragment| FragmentSeedRecord {
                        fragment_instance_id: fragment.instance_id,
                        seed: fragment.seed,
                    })
                    .collect()
            })
            .unwrap_or_default(),
    };
    let rejection_summary = GenerationRejectionSummary {
        composition_rejections: plan
            .and_then(|record| record.candidate_rejections.clone())
            .map(GenerationEvidence::available)
            .unwrap_or_else(|| {
                GenerationEvidence::unavailable(
                    "the fragment manifest contains no composition rejection summary",
                )
            }),
        scheduler_candidate_attempt_index: plan
            .and_then(|record| record.coverage_schedule.as_ref())
            .and_then(|schedule| schedule.candidate_attempt)
            .map(GenerationEvidence::available)
            .unwrap_or_else(|| {
                GenerationEvidence::unavailable(
                    "no zero-based successful scheduler candidate attempt was persisted",
                )
            }),
        exact_scheduler_rejection_reasons: GenerationEvidence::unavailable(
            "successful scheduler records retain the candidate index but not per-attempt rejection reasons",
        ),
    };

    let fragment_plan_reference = artifact_reference(
        fragment_plan_path,
        Some("/plan".to_string()),
        "no paired-fragment plan artifact was emitted",
    );
    let scene_index = artifact_reference(
        fragment_plan_path,
        Some("/plan/fragments".to_string()),
        "no paired-fragment plan artifact was emitted",
    );
    let resource_index = if fragment_plan_path.is_some() && plan.is_some() {
        vec![
            GenerationArtifactReference::available(
                fragment_plan_path.expect("checked above").to_path_buf(),
                Some("/plan/objects".to_string()),
            ),
            GenerationArtifactReference::available(
                fragment_plan_path.expect("checked above").to_path_buf(),
                Some("/plan/initial_data".to_string()),
            ),
            GenerationArtifactReference::available(
                fragment_plan_path.expect("checked above").to_path_buf(),
                Some("/plan/control_base".to_string()),
            ),
        ]
    } else {
        vec![GenerationArtifactReference::unavailable(
            "this testcase has no emitted paired-fragment resource plan",
        )]
    };
    let comparison_contracts = artifact_reference(
        fragment_plan_path,
        Some("/plan/comparison_effects".to_string()),
        "no paired-fragment comparison contract was emitted",
    );
    let hart_sources = testcase
        .harts
        .iter()
        .enumerate()
        .map(|(index, _hart)| {
            GenerationArtifactReference::available(
                hart_sources_path.to_path_buf(),
                Some(format!("/harts/{index}")),
            )
        })
        .collect();

    let mut report = GenerationBundleReport {
        // Version 7 pins the generator/adapter build source identities, raw
        // config inputs, effective input fingerprints and random substreams.
        schema_version: 7,
        report_type: "generation_bundle_index",
        artifact_path_base_version: "per_reference_v1",
        core_id: core_id.to_owned(),
        required_provider_ids: testcase.impl_refs(),
        isa_base,
        hart_count: testcase.harts.len(),
        profile: GenerationEvidence::available(profile),
        input_provenance,
        build_provenance,
        policy_version,
        generator_request,
        seeds: seed_record,
        fragments,
        comparison_contracts,
        rejection_summary,
        artifacts: GenerationBundleArtifacts {
            testcase_json: artifact_reference(
                testcase_path,
                None,
                "minimal-artifact mode omits the serialized testcase replay input",
            ),
            fragment_plan: fragment_plan_reference,
            fragment_schedule: artifact_reference(
                fragment_schedule_path,
                None,
                "no coverage scheduler schedule artifact was emitted",
            ),
            scene_index,
            resource_index: resource_index.clone(),
            hart_sources,
            generated_assembly: GenerationArtifactReference::available(
                asm_path.to_path_buf(),
                None,
            ),
            preprocessed_assembly: GenerationArtifactReference::available(
                preprocessed_asm_path.to_path_buf(),
                None,
            ),
            object_file: GenerationArtifactReference::available(object_file_path.to_path_buf(), None),
            executable_elf: GenerationArtifactReference::available(
                executable_file_path.to_path_buf(),
                None,
            ),
            disassembly: GenerationArtifactReference::available(disassembly_path.to_path_buf(), None),
            final_manifest: artifact_reference(
                final_manifest_path,
                None,
                "no final linked fragment manifest was emitted for this testcase",
            ),
            coverage: if coverage.is_some() {
                GenerationArtifactReference::available(
                    summary_path.to_path_buf(),
                    Some("/fragment_coverage".to_string()),
                )
            } else {
                GenerationArtifactReference::unavailable(
                    "this testcase has no paired-fragment coverage report",
                )
            },
            generation_summary: GenerationArtifactReference::available(
                summary_path.to_path_buf(),
                None,
            ),
            zero_randomization_baseline: GenerationArtifactReference::available(
                zero_randomization_baseline_path.to_path_buf(),
                None,
            ),
        },
        resources: resource_index,
    };
    for artifact in [
        &mut report.artifacts.testcase_json,
        &mut report.artifacts.fragment_plan,
        &mut report.artifacts.fragment_schedule,
        &mut report.artifacts.scene_index,
        &mut report.artifacts.generated_assembly,
        &mut report.artifacts.preprocessed_assembly,
        &mut report.artifacts.object_file,
        &mut report.artifacts.executable_elf,
        &mut report.artifacts.disassembly,
        &mut report.artifacts.final_manifest,
        &mut report.artifacts.coverage,
        &mut report.artifacts.generation_summary,
        &mut report.artifacts.zero_randomization_baseline,
        &mut report.comparison_contracts,
    ] {
        artifact.rebase_to_bundle_directory(artifact_base_dir);
    }
    for artifact in &mut report.artifacts.resource_index {
        artifact.rebase_to_bundle_directory(artifact_base_dir);
    }
    for artifact in &mut report.artifacts.hart_sources {
        artifact.rebase_to_bundle_directory(artifact_base_dir);
    }
    for artifact in &mut report.resources {
        artifact.rebase_to_bundle_directory(artifact_base_dir);
    }
    for fragment in &mut report.fragments {
        fragment
            .scene_ir
            .rebase_to_bundle_directory(artifact_base_dir);
        fragment
            .slot_contracts
            .rebase_to_bundle_directory(artifact_base_dir);
        fragment
            .descriptor
            .rebase_to_bundle_directory(artifact_base_dir);
        fragment
            .private_resources
            .rebase_to_bundle_directory(artifact_base_dir);
    }
    if let Some(input_provenance) = report.input_provenance.value.as_mut() {
        for source in &mut input_provenance.config_sources {
            source
                .archived_file
                .rebase_to_bundle_directory(artifact_base_dir);
        }
    }
    Ok(report)
}

fn zero_randomization_baseline_report(
    core_id: &str,
    isa_base: ISABase,
    generation_policy: riscv_fuzz_testcase_engine::DifferentialGenerationPolicy,
    testcase: &riscv_fuzz_testcase_engine::testcase::GeneratedTestCase,
    artifact_base_dir: &Path,
    coverage: Option<&FragmentCoverageReport>,
    testcase_path: Option<&Path>,
    hart_sources_path: &Path,
    asm_path: &Path,
    preprocessed_asm_path: &Path,
    object_file_path: &Path,
    executable_file_path: &Path,
    final_manifest_path: Option<&Path>,
) -> Result<ZeroRandomizationBaselineReport> {
    let testcase_profile = serde_json::to_value(&testcase.config)
        .map(GenerationEvidence::available)
        .unwrap_or_else(|error| {
            GenerationEvidence::unavailable(format!(
                "effective testcase profile could not be serialized: {error}"
            ))
        });
    let fragment_generator_request = coverage
        .map(|coverage| serde_json::to_value(&coverage.generator_request))
        .transpose()
        .map_err(|error| {
            CliError::new(format!(
                "failed to serialize zero-randomization baseline generator request: {error}"
            ))
        })?
        .map(GenerationEvidence::available)
        .unwrap_or_else(|| {
            GenerationEvidence::unavailable(
                "this testcase has no paired-fragment generator request",
            )
        });
    let request = coverage.map(|coverage| &coverage.generator_request);
    let randomization_mode = request
        .map(|request| {
            serde_json::to_value(request.randomization)
                .map(|value| value.as_str().map(str::to_owned))
                .map_err(|error| {
                    CliError::new(format!(
                        "failed to serialize fragment randomization mode: {error}"
                    ))
                })
        })
        .transpose()?
        .flatten()
        .map(GenerationEvidence::available)
        .unwrap_or_else(|| {
            GenerationEvidence::unavailable(
                "paired-fragment randomization mode was not present in the generator request",
            )
        });
    let requested_body_length_range = request
        .map(|request| serde_json::to_value(request.body_length_range))
        .transpose()
        .map_err(|error| {
            CliError::new(format!(
                "failed to serialize requested randomized BODY range: {error}"
            ))
        })?
        .map(GenerationEvidence::available)
        .unwrap_or_else(|| {
            GenerationEvidence::unavailable(
                "paired-fragment BODY range was not present in the generator request",
            )
        });
    let effective_randomized_slot_operation_budget = request
        .filter(|request| {
            request.randomization == riscv_instruction::fragments::FragmentRandomization::Off
        })
        .map(|_| GenerationEvidence::available(0))
        .unwrap_or_else(|| {
            GenerationEvidence::unavailable(
                "the generator request does not prove that randomized slots were disabled",
            )
        });
    let emitted_random_body_source_instruction_count = coverage
        .map(|coverage| {
            coverage
                .instruction_costs
                .per_hart
                .iter()
                .map(|hart| hart.random_body_source_instructions)
                .sum::<usize>()
        })
        .map(GenerationEvidence::available)
        .unwrap_or_else(|| {
            GenerationEvidence::unavailable(
                "no sealed per-hart instruction-role cost report is available",
            )
        });
    let plan = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_contract());
    let derived_fragment_seeds = plan
        .map(|plan| {
            serde_json::json!({
                "fragment_shuffle_seed": plan.shuffle_seed,
                "fragment_descriptor_seed": plan.descriptor_seed,
                "scheduler_selection_seed": plan.coverage_schedule.as_ref().map(|schedule| schedule.selection_seed),
                "scheduler_request_seed": plan.coverage_schedule.as_ref().map(|schedule| schedule.request_seed),
                "fragments": plan.fragments.iter().map(|fragment| serde_json::json!({
                    "fragment_instance_id": fragment.instance_id,
                    "seed": fragment.seed,
                })).collect::<Vec<_>>(),
            })
        })
        .map(GenerationEvidence::available)
        .unwrap_or_else(|| {
            GenerationEvidence::unavailable(
                "no paired-fragment plan was emitted to record derived seeds",
            )
        });

    let mut artifacts = ZeroRandomizationBaselineArtifacts {
        testcase_json: artifact_reference(
            testcase_path,
            None,
            "minimal-artifact mode omits the serialized testcase replay input",
        ),
        typed_hart_sources: GenerationArtifactReference::available(
            hart_sources_path.to_path_buf(),
            None,
        ),
        generated_assembly: GenerationArtifactReference::available(asm_path.to_path_buf(), None),
        preprocessed_assembly: GenerationArtifactReference::available(
            preprocessed_asm_path.to_path_buf(),
            None,
        ),
        object_file: GenerationArtifactReference::available(object_file_path.to_path_buf(), None),
        executable_elf: GenerationArtifactReference::available(
            executable_file_path.to_path_buf(),
            None,
        ),
        final_manifest: artifact_reference(
            final_manifest_path,
            None,
            "final linked fragment verification did not emit a manifest",
        ),
    };
    for artifact in [
        &mut artifacts.testcase_json,
        &mut artifacts.typed_hart_sources,
        &mut artifacts.generated_assembly,
        &mut artifacts.preprocessed_assembly,
        &mut artifacts.object_file,
        &mut artifacts.executable_elf,
        &mut artifacts.final_manifest,
    ] {
        artifact.rebase_to_bundle_directory(artifact_base_dir);
    }
    let required_provider_ids = testcase.impl_refs();
    let request_is_off = request.is_some_and(|request| {
        request.randomization == riscv_instruction::fragments::FragmentRandomization::Off
    });
    let profile_is_off = testcase.config.fragment_randomization
        == riscv_instruction::fragments::FragmentRandomization::Off;
    let emitted_random_body_is_zero = matches!(
        &emitted_random_body_source_instruction_count,
        GenerationEvidence {
            status: "available",
            value: Some(0),
            ..
        }
    );
    let source_and_elf_have_identity = [
        &artifacts.generated_assembly,
        &artifacts.typed_hart_sources,
        &artifacts.executable_elf,
    ]
    .into_iter()
    .all(|artifact| {
        artifact.status == "available"
            && matches!(artifact.path_base, "absolute" | "bundle_directory")
            && artifact.file_identity.status == "available"
    });
    let is_candidate = testcase.config.is_multihart() && profile_is_off;
    let status = if !is_candidate {
        "not_applicable"
    } else if request_is_off && emitted_random_body_is_zero && source_and_elf_have_identity {
        "confirmed_zero_randomization_baseline"
    } else {
        "incomplete_or_inconsistent_evidence"
    };
    let seed_value = testcase.config.seed;
    let request_value = match &fragment_generator_request {
        GenerationEvidence {
            status: "available",
            value: Some(value),
            ..
        } => Some(value),
        _ => None,
    };
    let profile_value = match &testcase_profile {
        GenerationEvidence {
            status: "available",
            value: Some(value),
            ..
        } => Some(value),
        _ => None,
    };
    let seeds_value = match &derived_fragment_seeds {
        GenerationEvidence {
            status: "available",
            value: Some(value),
            ..
        } => Some(value),
        _ => None,
    };
    let baseline_id = if status == "confirmed_zero_randomization_baseline" {
        match (profile_value, request_value, seeds_value) {
            (Some(profile), Some(request), Some(seeds)) => {
                let identity = ZeroRandomizationBaselineIdentity {
                    core_id,
                    isa_base,
                    generation_policy,
                    testcase_profile: profile,
                    fragment_generator_request: request,
                    testcase_root_seed: seed_value,
                    derived_fragment_seeds: seeds,
                    required_provider_ids: &required_provider_ids,
                    artifacts: &artifacts,
                };
                let identity_bytes = serde_json::to_vec(&identity).map_err(|error| {
                    CliError::new(format!(
                        "failed to serialize zero-randomization baseline identity: {error}"
                    ))
                })?;
                GenerationEvidence::available(format!(
                    "fnv1a64:{:016x}",
                    stable_fnv1a64(&identity_bytes)
                ))
            }
            _ => GenerationEvidence::unavailable(
                "one or more testcase/profile/seed inputs required for the baseline identity are unavailable",
            ),
        }
    } else {
        GenerationEvidence::unavailable(format!(
            "baseline identity is emitted only for a confirmed zero-randomization artifact set (status: {status})"
        ))
    };

    let mut evidence_limitations = vec![
        "artifact file identities use size plus FNV-1a-64 fingerprints over exact bytes; the fingerprint is for reproducible identity, not cryptographic authentication".to_string(),
        "the generated baseline binds source and ELF artifacts before execution; later execution or comparison does not mutate this manifest".to_string(),
    ];
    if status == "incomplete_or_inconsistent_evidence" {
        evidence_limitations.push(
            "the profile requests a zero-randomization multi-hart baseline but the emitted generator request, sealed RandomBody role count, or source/ELF identity does not fully confirm it".to_string(),
        );
    }

    Ok(ZeroRandomizationBaselineReport {
        schema_version: 2,
        report_type: "zero_randomization_baseline_artifact_manifest",
        artifact_path_base_version: "per_reference_v1",
        status,
        baseline_id,
        core_id: core_id.to_owned(),
        isa_base,
        generation_policy: GenerationEvidence::available(generation_policy),
        testcase_profile,
        fragment_generator_request,
        randomization_mode,
        requested_body_length_range,
        effective_randomized_slot_operation_budget,
        emitted_random_body_source_instruction_count,
        testcase_root_seed: GenerationEvidence::available(seed_value),
        derived_fragment_seeds,
        required_provider_ids,
        artifacts,
        runtime_trace: GenerationArtifactReference::unavailable(
            "exec generate does not execute the testcase; a later exec diff may produce a runtime trace, whose path and identity are not asserted here",
        ),
        evidence_limitations,
    })
}

#[derive(Debug, Serialize)]
struct FinalLinkedManifestReport {
    schema_version: u32,
    report_type: &'static str,
    core_id: String,
    isa_base: ISABase,
    seed: Option<u64>,
    executable_file: PathBuf,
    fragment_plan_file: Option<PathBuf>,
    verification: riscv_fuzz_toolchain::FragmentElfVerificationReport,
    csr_encoding_verification: riscv_fuzz_toolchain::FinalElfCsrEncodingReport,
    /// Full S17 code-version records copied from every emitted fragment.
    /// One row is retained per fragment instance and version; rows are not
    /// keyed only by version because independent instances may reuse version
    /// numbers and artifact symbols.
    fragment_code_versions: Vec<FinalFragmentCodeVersionReport>,
}

#[derive(Debug, Serialize)]
struct FragmentPlanArtifactReport<'a> {
    schema_version: u32,
    report_type: &'static str,
    core_id: String,
    isa_base: ISABase,
    /// The effective testcase profile as retained by the generated testcase.
    /// This supplies the root seed and provider/platform configuration that
    /// contextualize the request and derived fragment seeds in `plan`.
    testcase_config: &'a riscv_fuzz_testcase_engine::testcase::TestCaseConfig,
    /// Copy of the generator-owned record; no verifier result is inferred
    /// from its presence. Final ELF evidence remains in final_manifest.json.
    plan: &'a riscv_instruction_types::FragmentPlanRecord,
}

#[derive(Debug, Serialize)]
struct FinalFragmentCodeVersionReport {
    fragment_instance_id: u64,
    fragment_order_index: usize,
    fragment_kind: riscv_instruction_types::FragmentKind,
    fragment_variant: String,
    /// Stable, explicitly named non-cryptographic fingerprints allow offline
    /// tooling to detect accidental changes without adding a hashing crate to
    /// the CLI dependency surface.
    bytes_hash_algorithm: &'static str,
    bytes_hash: String,
    record_hash_algorithm: &'static str,
    record_hash: String,
    /// Includes instruction source, exact bytes, slot bounds, assembler
    /// identity, artifact symbol, installing hart/ordinals, execution hart,
    /// local fence.i, calls and baseline restoration identity.
    record: riscv_instruction_types::FragmentCodeVersionRecord,
}

#[derive(Debug, Serialize)]
struct FragmentScheduleReport {
    schema_version: u32,
    report_type: &'static str,
    core_id: String,
    isa_base: ISABase,
    schedule: riscv_instruction_types::MultihartCoverageScheduleRecord,
}

#[derive(Debug, Serialize)]
struct FragmentScheduleGenerationFailureReport {
    schema_version: u32,
    report_type: &'static str,
    core_id: String,
    isa_base: ISABase,
    coverage_profile_id: String,
    failures: Vec<FragmentScheduleGenerationFailureRecord>,
}

#[derive(Debug, Serialize)]
struct FragmentScheduleGenerationFailureRecord {
    target_id: String,
    eligible: bool,
    /// Full pre-selection target set, including candidates not chosen for
    /// this failed construction attempt.
    eligible_target_ids: Vec<String>,
    selection_seed: u64,
    previous_count: u64,
    previous_failure_count: u64,
    failure_penalty: u64,
    scheduling_score: u64,
    candidate_attempt_count: usize,
    selected: bool,
    constructed: bool,
    terminal_state: &'static str,
    emitted: Option<bool>,
    executed: Option<bool>,
    retired: Option<bool>,
    normal_completed: Option<bool>,
    fully_observed: Option<bool>,
    compared: Option<bool>,
    comparison_match: Option<bool>,
    reason: String,
    attempts: Vec<String>,
}

fn scheduled_generation_failure_report(
    core_id: &str,
    isa_base: ISABase,
    coverage_profile_id: &str,
    failures: &[riscv_instruction::fragments::ScheduledFragmentGenerationFailure],
) -> FragmentScheduleGenerationFailureReport {
    FragmentScheduleGenerationFailureReport {
        schema_version: 2,
        report_type: "fragment_schedule_generation_failure",
        core_id: core_id.to_owned(),
        isa_base,
        coverage_profile_id: coverage_profile_id.to_owned(),
        failures: failures
            .iter()
            .map(|failure| FragmentScheduleGenerationFailureRecord {
                target_id: failure.target.stable_id(),
                eligible: true,
                eligible_target_ids: failure
                    .eligible_target_inventory
                    .target_ids
                    .clone(),
                selection_seed: failure.selection_seed,
                previous_count: failure.previous_count,
                previous_failure_count: failure.previous_failure_count,
                failure_penalty: failure.failure_penalty,
                scheduling_score: failure.scheduling_score,
                candidate_attempt_count: failure.attempts.len(),
                selected: true,
                constructed: false,
                terminal_state: "generation_failure",
                emitted: None,
                executed: None,
                retired: None,
                normal_completed: None,
                fully_observed: None,
                compared: None,
                comparison_match: None,
                reason: format!(
                    "selected target could not be constructed after {} deterministic candidate attempts",
                    failure.attempts.len()
                ),
                attempts: failure.attempts.clone(),
            })
            .collect(),
    }
}

fn final_fragment_code_version_reports(
    plan: Option<&riscv_instruction_types::FragmentPlanRecord>,
) -> Result<Vec<FinalFragmentCodeVersionReport>> {
    let Some(plan) = plan else {
        return Ok(Vec::new());
    };
    let mut reports = Vec::new();
    for fragment in &plan.fragments {
        let Some(system) = &fragment.system else {
            continue;
        };
        for code_version in &system.code_versions {
            let record_bytes = serde_json::to_vec(code_version).map_err(|error| {
                CliError::new(format!(
                    "failed to serialize S17 code-version record for fragment {} version {}: {error}",
                    fragment.instance_id, code_version.version
                ))
            })?;
            reports.push(FinalFragmentCodeVersionReport {
                fragment_instance_id: fragment.instance_id,
                fragment_order_index: fragment.order_index,
                fragment_kind: fragment.kind,
                fragment_variant: fragment.variant.clone(),
                bytes_hash_algorithm: "FNV-1a-64",
                bytes_hash: format!("fnv1a64:{:016x}", stable_fnv1a64(&code_version.bytes)),
                record_hash_algorithm: "FNV-1a-64 over serde_json record bytes",
                record_hash: format!("fnv1a64:{:016x}", stable_fnv1a64(&record_bytes)),
                record: code_version.clone(),
            });
        }
    }
    Ok(reports)
}

fn stable_fnv1a64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x100000001b3;
    bytes.iter().fold(OFFSET_BASIS, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(PRIME)
    })
}

fn hart_sources_report(
    core_id: &str,
    isa_base: ISABase,
    testcase: &riscv_fuzz_testcase_engine::testcase::GeneratedTestCase,
    typed_inputs: &riscv_fuzz_testcase_engine::testcase::TypedSequencesPerHart,
) -> Result<HartSourcesReport> {
    let mut harts = Vec::with_capacity(testcase.harts.len());
    for hart in &testcase.harts {
        let hart_id = hart.hart_id;
        let sequences = typed_inputs
            .iter()
            .find(|(typed_hart_id, _)| *typed_hart_id == hart_id)
            .map(|(_, sequences)| sequences)
            .ok_or_else(|| {
                CliError::new(format!(
                    "testcase hart {hart_id} has no materialized typed source stream"
                ))
            })?;
        if sequences.len() < hart.init.len() {
            bail!(
                "typed source stream for hart {hart_id} has {} sequences, fewer than its {} INIT sequences",
                sequences.len(),
                hart.init.len()
            );
        }

        let mut instructions = Vec::new();
        let mut init_source_instruction_count = 0;
        let mut test_source_instruction_count = 0;
        for (sequence_index, sequence) in sequences.iter().enumerate() {
            let phase = if sequence_index < hart.init.len() {
                "init"
            } else {
                "test"
            };
            for (sequence_part, instruction) in sequence
                .pre_instructions
                .iter()
                .map(|instruction| ("pre", instruction))
                .chain(std::iter::once(("instruction", &sequence.instruction)))
                .chain(
                    sequence
                        .post_instructions
                        .iter()
                        .map(|instruction| ("post", instruction)),
                )
            {
                let source_ordinal = instructions.len();
                instructions.push(HartSourceInstruction {
                    source_ordinal,
                    phase,
                    sequence_index,
                    sequence_part,
                    instruction: instruction.to_string(),
                });
                match phase {
                    "init" => init_source_instruction_count += 1,
                    _ => test_source_instruction_count += 1,
                }
            }
        }
        harts.push(HartSourceRecord {
            hart_id,
            init_source_instruction_count,
            test_source_instruction_count,
            instructions,
        });
    }
    Ok(HartSourcesReport {
        schema_version: 1,
        report_type: "generated_hart_sources",
        core_id: core_id.to_owned(),
        isa_base,
        harts,
    })
}

fn artifact_reference(
    path: Option<&Path>,
    json_pointer: Option<String>,
    unavailable_reason: &'static str,
) -> GenerationArtifactReference {
    match path {
        Some(path) => GenerationArtifactReference::available(path.to_path_buf(), json_pointer),
        None => GenerationArtifactReference::unavailable(unavailable_reason),
    }
}

/// Resolve the input-generation policy carried by the generic experiment config.
///
/// `generate` accepts the unified [`ExperimentConfig`] shape rather than a
/// runner-specific config.  Keep the precedence identical to the diff
/// settings helper: an explicitly configured `runner.diff` wins, otherwise
/// `runner.diff_spike` supplies the contract, and an otherwise minimal
/// experiment uses general generation.
pub(super) fn effective_generation_contract(
    cfg: &ExperimentConfig,
) -> (
    riscv_fuzz_testcase_engine::DifferentialGenerationPolicy,
    riscv_fuzz_testcase_engine::DifferentialRunMode,
    Option<riscv_fuzz_testcase_engine::DifferentialComparisonOracle>,
) {
    if let Some(config) = cfg.runner.diff.as_ref() {
        return riscv_fuzz_config::effective_differential_contract(
            &cfg.testcase_config,
            config.generation_policy,
            config.run_mode,
            config.comparison_oracle,
        );
    }
    if let Some(config) = cfg.runner.diff_spike.as_ref() {
        return riscv_fuzz_config::effective_differential_contract(
            &cfg.testcase_config,
            config.generation_policy,
            config.run_mode,
            config.comparison_oracle,
        );
    }
    riscv_fuzz_config::effective_differential_contract(
        &cfg.testcase_config,
        riscv_fuzz_testcase_engine::DifferentialGenerationPolicy::General,
        riscv_fuzz_testcase_engine::DifferentialRunMode::Strict,
        None,
    )
}

/// Generate the ordinary multi-hart path with provider-profile rotation
/// state. The durable store is shared across output directories and with diff
/// generation; provider/config profiles are isolated by the common profile ID.
/// The generation request uses that same provider set and capability
/// intersection, so its scheduled target domain matches the persisted feedback
/// profile instead of silently widening to the single `--core` capability.
fn generate_multihart_with_scheduler_state(
    run_dir: &Path,
    core_id: &str,
    isa_base: ISABase,
    profile_core_ids: &[String],
    profile_config: &riscv_fuzz_testcase_engine::testcase::TestCaseConfig,
    fragment_config: riscv_fuzz_testcase_engine::testcase::TestCaseConfig,
) -> Result<riscv_fuzz_testcase_engine::testcase::GeneratedTestCase> {
    let state_root = riscv_fuzz_diff::fragment_coverage_state_root().map_err(|error| {
        CliError::new(format!(
            "failed to resolve stable paired-fragment state root: {error}"
        ))
    })?;
    let plugin_manager = PluginManager::global();
    let profile_extensions =
        plugin_manager.extensions_for_impls(profile_core_ids, profile_config.isa_base);
    let profile_extensions = riscv_fuzz_testcase_engine::extensions_for_generation_policy(
        riscv_fuzz_testcase_engine::DifferentialGenerationPolicy::PortableDeterministic,
        profile_config,
        profile_extensions,
    );
    let profile_atomic_pma_eligibility = riscv_fuzz_diff::provider_pair_atomic_pma_eligibility(
        plugin_manager,
        profile_core_ids,
        profile_config.isa_base,
    );
    let provider_contract =
        riscv_fuzz_testcase_engine::fragment_provider::provider_contract_for_impls(
            profile_core_ids,
            &profile_extensions,
        )
        .map_err(|error| {
            CliError::new(format!(
                "failed to derive paired-fragment provider profile: {error}"
            ))
        })?;
    let profile_id = riscv_fuzz_diff::fragment_coverage_profile_id(
        profile_core_ids,
        profile_config,
        &profile_extensions,
        &profile_atomic_pma_eligibility,
        &provider_contract,
    )
    .map_err(|error| {
        CliError::new(format!(
            "failed to serialize paired-fragment provider profile: {error}"
        ))
    })?;
    let scheduler_state_lock =
        riscv_fuzz_diff::lock_fragment_coverage_scheduler_state(&state_root, &profile_id).map_err(
            |error| {
                CliError::new(format!(
                    "failed to lock paired-fragment scheduler state: {error}"
                ))
            },
        )?;
    let mut scheduler_state =
        riscv_fuzz_diff::load_fragment_coverage_scheduler_state(
            &state_root,
            &profile_id,
            &scheduler_state_lock,
        )
        .map_err(|error| {
            CliError::new(format!(
                "failed to load paired-fragment scheduler state: {error}"
            ))
        })?;
    let coverage_snapshot =
        riscv_fuzz_diff::load_fragment_coverage_scheduler_snapshot(
            &state_root,
            &profile_id,
            &scheduler_state_lock,
        )
        .map_err(|error| {
            CliError::new(format!(
                "failed to load paired-fragment coverage feedback for provider profile: {error}"
            ))
        })?;
    let generated = riscv_fuzz_testcase_engine::impls::generate_protocol_multihart_testcase_with_extensions_and_coverage_snapshot_and_scheduler_state(
        profile_core_ids,
        fragment_config,
        profile_extensions,
        None,
        profile_atomic_pma_eligibility,
        &coverage_snapshot,
        Some(&mut scheduler_state),
    );
    let schedule_failure_persisted = match &generated {
        Err(
            riscv_fuzz_testcase_engine::GenerationError::FragmentTargetConstructionFailures {
                failures,
            },
        ) => {
            let report = scheduled_generation_failure_report(
                core_id,
                isa_base,
                &profile_id,
                failures,
            );
            let mut errors = Vec::new();
            if let Err(error) =
                write_json_pretty(&run_dir.join("fragment_schedule_failure.json"), &report)
            {
                errors.push(format!("run-local failure report: {error}"));
            }
            if let Err(error) = riscv_fuzz_diff::persist_fragment_coverage_generation_failures(
                &state_root,
                &profile_id,
                run_dir,
                &format!("exec-generate-{core_id}"),
                failures,
                &scheduler_state_lock,
            ) {
                errors.push(format!("provider-profile failure feedback: {error}"));
            }
            if errors.is_empty() {
                Ok(())
            } else {
                Err(errors.join("; "))
            }
        }
        _ => Ok(()),
    };
    let persisted = riscv_fuzz_diff::persist_fragment_coverage_scheduler_state(
        &state_root,
        &profile_id,
        &scheduler_state,
        &scheduler_state_lock,
    );
    let mut persistence_errors = Vec::new();
    if let Err(error) = schedule_failure_persisted {
        persistence_errors.push(format!(
            "failed to persist selected-target failure details: {error}"
        ));
    }
    if let Err(error) = persisted {
        persistence_errors.push(format!("failed to persist scheduler rotation state: {error}"));
    }
    match generated {
        Ok(testcase) if persistence_errors.is_empty() => Ok(testcase),
        Ok(_) => Err(CliError::new(format!(
            "generated paired-fragment testcase, but {}",
            persistence_errors.join("; ")
        ))),
        Err(generation_error) if persistence_errors.is_empty() => Err(CliError::new(format!(
            "failed to generate strict protocol multi-hart testcase: {generation_error}"
        ))),
        Err(generation_error) => Err(CliError::new(format!(
            "paired-fragment generation failed ({generation_error}); {}",
            persistence_errors.join("; ")
        ))),
    }
}

/// Reconstruct the provider set used by the diff runner so an `exec generate`
/// request can consume the matching feedback sidecar even though assembly is
/// requested for one `--core`. If the configured diff selection could not
/// have produced feedback (for example, an explicit incompatible selection),
/// keep the single requested provider as the isolated profile.
fn scheduler_feedback_profile_core_ids(
    cfg: &ExperimentConfig,
    plugin_manager: &PluginManager,
    testcase_config: &riscv_fuzz_testcase_engine::testcase::TestCaseConfig,
    generation_core_ids: &[String],
) -> Vec<String> {
    let explicit_selection = !cfg.cores.selected.is_empty();
    let profile_candidates = if explicit_selection {
        PluginManager::normalize_impls(cfg.cores.selected.clone())
    } else {
        plugin_manager.supported_impls_for_isa(testcase_config.isa_base)
    };
    let selection = select_compatible_cores(
        plugin_manager,
        &profile_candidates,
        testcase_config,
        cfg.reporting.coverage_collection,
    );
    if (explicit_selection && !selection.rejected_cores.is_empty())
        || selection.compatible_cores.is_empty()
        || !generation_core_ids
            .iter()
            .any(|core_id| selection.compatible_cores.contains(core_id))
    {
        generation_core_ids.to_vec()
    } else {
        selection.compatible_cores
    }
}

/// `generate` subcommand: produce program.S/.elf for a single core without
/// executing. The caller names the target core via `--core` because the
/// experiment config doesn't fix one for generation.
pub(super) async fn run_generate_unified(
    cfg: &ExperimentConfig,
    run_dir: PathBuf,
    core_id: String,
    isa_override: Option<ISABase>,
    minimal_artifacts: bool,
    fragment_coverage_slot: Option<u64>,
    config_paths: Vec<PathBuf>,
) -> Result<()> {
    let cfg = cfg.clone();
    tokio::task::spawn_blocking(move || {
        run_generate_unified_blocking(
            &cfg,
            run_dir,
            core_id,
            isa_override,
            minimal_artifacts,
            fragment_coverage_slot,
            config_paths,
        )
    })
    .await
    .map_err(|err| CliError::new(format!("generate task failed: {err}")))?
}

fn run_generate_unified_blocking(
    cfg: &ExperimentConfig,
    run_dir: PathBuf,
    core_id: String,
    isa_override: Option<ISABase>,
    minimal_artifacts: bool,
    fragment_coverage_slot: Option<u64>,
    config_paths: Vec<PathBuf>,
) -> Result<()> {
    if let Err(error) = fs::create_dir_all(&run_dir) {
        let failure = CliError::new(format!(
            "failed to create run directory {}: {error}",
            run_dir.display()
        ));
        if run_dir.is_dir() {
            let config_sources = archive_generation_input_sources(&run_dir, &config_paths);
            let snapshot = snapshot_generation_attempt(&run_dir);
            if let Err(context_error) = persist_generation_failure_context(
                cfg,
                &run_dir,
                &core_id,
                isa_override,
                minimal_artifacts,
                fragment_coverage_slot,
                &config_sources,
                failure.to_string(),
                &snapshot,
            ) {
                log::warn!(
                    "could not persist generation failure context for {}: {context_error}",
                    run_dir.display()
                );
            }
        }
        return Err(failure);
    }

    let snapshot = snapshot_generation_attempt(&run_dir);
    let config_sources = archive_generation_input_sources(&run_dir, &config_paths);
    let result = run_generate_unified_blocking_inner(
        cfg,
        run_dir.clone(),
        core_id.clone(),
        isa_override,
        minimal_artifacts,
        fragment_coverage_slot,
        &config_sources,
    );
    if let Err(error) = &result {
        if let Err(context_error) = persist_generation_failure_context(
            cfg,
            &run_dir,
            &core_id,
            isa_override,
            minimal_artifacts,
            fragment_coverage_slot,
            &config_sources,
            error.to_string(),
            &snapshot,
        ) {
            log::warn!(
                "could not persist generation failure context for {}: {context_error}",
                run_dir.display()
            );
        } else {
            log::info!(
                "Generation failure evidence index written to {}",
                run_dir.join("failure_context.json").display()
            );
        }
    }
    result
}

fn run_generate_unified_blocking_inner(
    cfg: &ExperimentConfig,
    run_dir: PathBuf,
    core_id: String,
    isa_override: Option<ISABase>,
    minimal_artifacts: bool,
    fragment_coverage_slot: Option<u64>,
    config_sources: &[GenerationInputSource],
) -> Result<()> {
    let mut testcase_config = cfg.testcase_config.clone();
    if let Some(isa) = isa_override {
        testcase_config.isa_base = isa;
    }
    let isa_base = testcase_config.isa_base;
    let (generation_policy, _run_mode, _comparison_oracle) = effective_generation_contract(cfg);
    let generation_config = riscv_fuzz_testcase_engine::config_for_generation_policy(
        generation_policy,
        &testcase_config,
    );
    let plugin_manager = PluginManager::global();
    if !plugin_manager.supports_isa_base(&core_id, isa_base) {
        bail!("core {core_id} does not support ISA base {isa_base}");
    }
    let plugin = plugin_manager
        .plugin(&core_id)
        .map_err(|error| CliError::new(error.to_string()))?;

    fs::create_dir_all(&run_dir)
        .with_context(|| format!("failed to create run directory {}", run_dir.display()))?;

    let core_ids = PluginManager::normalize_impls(vec![core_id.clone()]);
    let mut testcase = if testcase_config.is_multihart() {
        let atomic_pma_eligibility = riscv_fuzz_diff::provider_pair_atomic_pma_eligibility(
            plugin_manager,
            &core_ids,
            isa_base,
        );
        let fragment_config = riscv_fuzz_testcase_engine::config_for_generation_policy(
            riscv_fuzz_testcase_engine::DifferentialGenerationPolicy::PortableDeterministic,
            &testcase_config,
        );
        // Validate the configured float request against this provider, then
        // keep the provider's full executable intersection for fragment
        // admission.  A zero ordinary FP instruction count must not hide an
        // FP family that has a fully observed multi-hart fragment.
        let _validated_extensions =
            riscv_fuzz_testcase_engine::impls::extensions_for_config(&core_ids, &testcase_config)
                .with_context(|| "failed to resolve multi-hart provider extension intersection")?;
        let extensions = plugin_manager.extensions_for_impls(&core_ids, isa_base);
        let extensions = riscv_fuzz_testcase_engine::extensions_for_generation_policy(
            riscv_fuzz_testcase_engine::DifferentialGenerationPolicy::PortableDeterministic,
            &fragment_config,
            extensions,
        );
        let generated = if fragment_coverage_slot.is_some() {
            // An explicit slot remains an exact request and bypasses ordinary
            // target rotation, preserving the existing CLI contract.
            riscv_fuzz_testcase_engine::impls::generate_protocol_multihart_testcase_with_extensions(
                &core_ids,
                fragment_config,
                extensions,
                fragment_coverage_slot,
                atomic_pma_eligibility,
            )
            .with_context(|| "failed to generate strict protocol multi-hart testcase")?
        } else if testcase_config.fragment_randomization
            == riscv_instruction::fragments::FragmentRandomization::On
            && testcase_config.required_instruction_targets.is_empty()
            && testcase_config.required_multihart_family_targets.is_empty()
        {
            // Persist rotation only for ordinary randomized fragment selection.
            // Fixed-mode requests and exact required-target paths retain the
            // pre-existing stateless generator behavior and do not depend on
            // a scheduler sidecar being present or valid.
            let profile_core_ids = scheduler_feedback_profile_core_ids(
                cfg,
                plugin_manager,
                &testcase_config,
                &core_ids,
            );
            generate_multihart_with_scheduler_state(
                &run_dir,
                &core_id,
                isa_base,
                &profile_core_ids,
                &testcase_config,
                fragment_config,
            )?
        } else {
            riscv_fuzz_testcase_engine::impls::generate_protocol_multihart_testcase_with_extensions(
                &core_ids,
                fragment_config,
                extensions,
                None,
                atomic_pma_eligibility,
            )
            .with_context(|| "failed to generate strict protocol multi-hart testcase")?
        };
        Ok(generated)
    } else if matches!(
        generation_policy,
        riscv_fuzz_testcase_engine::DifferentialGenerationPolicy::PortableDeterministic
    ) {
        if fragment_coverage_slot.is_some() {
            bail!("--fragment-coverage-slot requires a multi-hart testcase");
        }
        // Resolve once for capability/float validation, then retain the
        // unfiltered intersection so the policy helper can keep provider
        // family extensions needed by the execution template.
        riscv_fuzz_testcase_engine::impls::extensions_for_config(&core_ids, &generation_config)
            .with_context(|| "failed to resolve core extension intersection")?;
        let extensions = plugin_manager.extensions_for_impls(&core_ids, isa_base);
        let extensions = riscv_fuzz_testcase_engine::extensions_for_generation_policy(
            generation_policy,
            &testcase_config,
            extensions,
        );
        riscv_fuzz_testcase_engine::impls::generate_random_testcase_with_extensions_for_policy(
            &core_ids,
            generation_config.clone(),
            extensions,
            Some(generation_policy),
        )
    } else {
        if fragment_coverage_slot.is_some() {
            bail!("--fragment-coverage-slot requires a multi-hart testcase");
        }
        let extensions =
            riscv_fuzz_testcase_engine::impls::extensions_for_config(&core_ids, &generation_config)
                .with_context(|| "failed to resolve core extension intersection")?;
        let extensions = riscv_fuzz_testcase_engine::extensions_for_generation_policy(
            generation_policy,
            &testcase_config,
            extensions,
        );
        riscv_fuzz_testcase_engine::impls::generate_random_testcase_with_extensions_for_policy(
            &core_ids,
            generation_config,
            extensions,
            Some(generation_policy),
        )
    }
    .with_context(|| "failed to generate random testcase from workload config")?;

    // Persist the generator-owned plan and its static coverage before any
    // assembly, linker, or strict provider-input validation can fail. These
    // are the best available source/seed/rejection artifacts for early
    // failure contexts; the linked manifest is added only after ELF checks.
    let fragment_plan_path = if let Some(plan) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_contract())
    {
        let path = run_dir.join("fragment_plan.json");
        write_json_pretty(
            &path,
            &FragmentPlanArtifactReport {
                schema_version: 1,
                report_type: "fragment_plan",
                core_id: core_id.clone(),
                isa_base,
                testcase_config: &testcase.config,
                plan,
            },
        )
        .with_context(|| format!("failed to write {}", path.display()))?;
        Some(path)
    } else {
        None
    };
    // The full request-scoped policy inventory is useful for saved coverage
    // artifacts, but it can dominate a one-off execution-liveness run. Keep
    // the default evidence unchanged and allow focused runs to skip only this
    // derived report; the sealed plan, generated program, ELF checks, and
    // runtime execution remain enabled.
    let skip_fragment_coverage_report = std::env::var_os(
        "RISCV_FUZZ_SKIP_GENERATION_COVERAGE_REPORT",
    )
    .is_some();
    let preliminary_fragment_coverage = if skip_fragment_coverage_report {
        None
    } else {
        fragment_coverage_report(&testcase)?
    };
    if let Some(coverage) = preliminary_fragment_coverage.as_ref() {
        write_json_pretty(&run_dir.join("fragment_coverage.json"), coverage).with_context(|| {
            format!(
                "failed to write {}",
                run_dir.join("fragment_coverage.json").display()
            )
        })?;
    }
    if testcase_config.is_multihart() {
        riscv_fuzz_testcase_engine::impls::validate_multihart_provider_input(&testcase, &core_ids)
            .with_context(|| "generated multi-hart testcase failed strict provider validation")?;
    }

    let instructions = testcase
        .combined_rendered_lines_of(&core_id)
        .ok_or_else(|| CliError::new(format!("missing instructions for {core_id}")))?;
    let typed_inputs = testcase
        .combined_typed_sequences_per_hart_of(&core_id)
        .ok_or_else(|| {
            CliError::new(format!("missing typed instruction sequences for {core_id}"))
        })?;
    let typed_input_refs = typed_inputs
        .iter()
        .map(|(hart_id, seqs)| (*hart_id, seqs.as_slice()))
        .collect::<Vec<_>>();

    let testcase_path = (!minimal_artifacts).then(|| run_dir.join("testcase.json"));
    let snapshot_path = (!minimal_artifacts).then(|| run_dir.join("input_instructions.asm"));
    let hart_sources_path = run_dir.join("hart_sources.json");

    let hart_sources = hart_sources_report(&core_id, isa_base, &testcase, &typed_inputs)?;
    write_json_pretty(&hart_sources_path, &hart_sources)
        .with_context(|| format!("failed to write {}", hart_sources_path.display()))?;

    if !minimal_artifacts {
        let testcase_path = testcase_path
            .as_ref()
            .expect("full artifact mode has testcase path");
        write_json_pretty(&testcase_path, &testcase)
            .with_context(|| format!("failed to write {}", testcase_path.display()))?;

        let mut snapshot_content = instructions.join("\n");
        snapshot_content.push('\n');
        let snapshot_path = snapshot_path
            .as_ref()
            .expect("full artifact mode has instruction snapshot path");
        write_string_file(&snapshot_path, snapshot_content)
            .with_context(|| format!("failed to write {}", snapshot_path.display()))?;
    }

    let asm_program = plugin
        .build_asm(typed_input_refs.as_slice(), isa_base)
        .with_context(|| format!("failed to build assembly for {core_id} ({isa_base})"))?;
    let asm_path = run_dir.join("program.S");
    write_string_file(&asm_path, asm_program)
        .with_context(|| format!("failed to write {}", asm_path.display()))?;

    let build_result =
        build_elf_with_extensions(&asm_path, &testcase.extensions, plugin.linker_script())
            .with_context(|| format!("failed to build ELF artifacts for {core_id} ({isa_base})"))?;

    let init_source_per_hart = testcase
        .harts
        .iter()
        .map(|hart| {
            let sequences = typed_inputs
                .iter()
                .find(|(hart_id, _)| *hart_id == hart.hart_id)
                .map(|(_, sequences)| sequences)
                .ok_or_else(|| {
                    CliError::new(format!(
                        "missing materialized {core_id} instruction sequences for hart {}",
                        hart.hart_id
                    ))
                })?;
            if sequences.len() < hart.init.len() {
                return Err(CliError::new(format!(
                    "materialized {core_id} stream for hart {} has {} sequences, fewer than its {} INIT sequences",
                    hart.hart_id,
                    sequences.len(),
                    hart.init.len()
                )));
            }
            Ok(sequences
                .iter()
                .take(hart.init.len())
                .flat_map(|sequence| {
                    sequence
                        .pre_instructions
                        .iter()
                        .chain(std::iter::once(&sequence.instruction))
                        .chain(sequence.post_instructions.iter())
                })
                .map(ToString::to_string)
                .collect::<Vec<_>>())
        })
        .collect::<Result<Vec<_>>>()?;
    let mut fragment_elf_verification = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_contract())
        .map(|record| {
            riscv_fuzz_toolchain::verify_fragment_manifest_against_elf_with_prefix(
                record,
                &init_source_per_hart,
                &build_result.disassembly_file,
                isa_base,
            )
            .map_err(CliError::new)
        })
        .transpose()?;
    let csr_encoding_verification = fragment_elf_verification
        .as_mut()
        .map(riscv_fuzz_toolchain::verify_final_elf_csr_catalog_fields)
        .transpose()
        .map_err(CliError::new)?;
    if let Some(report) = &fragment_elf_verification
        && !report.all_fragment_memory_effects_reconstructed
    {
        bail!(
            "final ELF verifier could not independently reconstruct all declared fragment byte effects ({} unsupported access row(s)); refusing to accept this generated testcase",
            report.unsupported_fragment_memory_effect_row_count,
        );
    }
    if let Some(report) = &fragment_elf_verification {
        info!(
            "Checked linked fragment ELF mapping: {} hart(s), {} source sites, {} machine instructions, {} source/disassembly typed or normalized FP-memory matches, {} catalog-verified raw CSR sites, {} raw integer-memory sites, {} raw FP scalar-memory sites ({} unsupported manifest access rows), typed-match-complete={}, {} pseudo sites (partial raw decode; not full semantic validation)",
            report.hart_count,
            report.source_instruction_count,
            report.machine_instruction_count,
            report.decoded_instruction_count,
            report.raw_csr_decoded_instruction_count,
            report.raw_integer_memory_effect_site_count,
            report.raw_fp_memory_effect_site_count,
            report.unsupported_fragment_memory_effect_row_count,
            report.all_sites_have_typed_source_match,
            report.pseudo_or_opaque_instruction_count
        );
    }

    let (
        assembled_testcase_machine_instruction_count,
        assembled_testcase_machine_instruction_counts_per_hart,
    ) = if testcase.config.is_multihart() {
        let limit = riscv_fuzz_toolchain::testcase_size::MULTIHART_TESTCASE_INSTRUCTION_LIMIT;
        let per_hart =
            riscv_fuzz_toolchain::testcase_size::linked_testcase_instruction_counts_per_hart(
                &build_result.disassembly_file,
                testcase.harts.len(),
            )
            .map_err(CliError::new)?;
        let (largest_hart, machine_instruction_count) = per_hart
            .iter()
            .copied()
            .enumerate()
            .max_by_key(|(_, count)| *count)
            .unwrap_or((0, 0));
        if machine_instruction_count > limit {
            bail!(
                "linked testcase hart {largest_hart} contains {machine_instruction_count} machine instructions; the per-hart ASM limit is {limit}"
            );
        }
        info!(
            "Generated multi-hart ASM size: maximum {machine_instruction_count}/{limit} machine instructions in one hart INIT+TEST stream"
        );
        (
            Some(machine_instruction_count),
            Some(
                per_hart
                    .into_iter()
                    .enumerate()
                    .map(|(hart_id, instruction_count)| HartMachineInstructionCount {
                        hart_id,
                        instruction_count,
                    })
                    .collect(),
            ),
        )
    } else {
        (None, None)
    };

    let fragment_schedule_path = testcase
        .multihart_sequence_plan
        .as_mut()
        .and_then(|plan| plan.fragment_plan.as_mut())
        .and_then(|record| record.coverage_schedule.as_mut())
        .map(|schedule| {
            if fragment_elf_verification.is_some() {
                schedule.emitted = Some(true);
                schedule.reason = Some(
                    "final linked ELF sites were checked against the persisted fragment manifest and fit the per-hart ASM limit"
                        .to_string(),
                );
            } else {
                schedule.reason = Some(
                    "scheduler constructed the fragment, but no final ELF mapping report was available"
                        .to_string(),
                );
            }
            run_dir.join("fragment_schedule.json")
        });
    if let Some(path) = &fragment_schedule_path {
        let schedule = testcase
            .multihart_sequence_plan
            .as_ref()
            .and_then(|plan| plan.fragment_contract())
            .and_then(|record| record.coverage_schedule.clone())
            .expect("schedule path only exists when the manifest carries schedule evidence");
        write_json_pretty(
            path,
            &FragmentScheduleReport {
                schema_version: 1,
                report_type: "fragment_schedule",
                core_id: core_id.clone(),
                isa_base,
                schedule,
            },
        )
        .with_context(|| format!("failed to write {}", path.display()))?;
    }
    if !minimal_artifacts {
        let testcase_path = testcase_path
            .as_ref()
            .expect("full artifact mode has testcase path");
        write_json_pretty(testcase_path, &testcase)
            .with_context(|| format!("failed to update {}", testcase_path.display()))?;
    }

    // Persist the concrete fragment plan as its own artifact in both full and
    // minimal modes. The plan record is the authority for per-fragment seeds,
    // slot/scene annotations, allocated objects and candidate-rejection
    // diagnostics; the effective testcase config carries the corresponding
    // root seed and provider/profile inputs. This sidecar records generator
    // output only and does not claim successful runtime or verifier evidence.
    if let (Some(path), Some(plan)) = (
        fragment_plan_path.as_ref(),
        testcase
            .multihart_sequence_plan
            .as_ref()
            .and_then(|plan| plan.fragment_contract()),
    ) {
        write_json_pretty(
            path,
            &FragmentPlanArtifactReport {
                schema_version: 1,
                report_type: "fragment_plan",
                core_id: core_id.clone(),
                isa_base,
                testcase_config: &testcase.config,
                plan,
            },
        )
        .with_context(|| format!("failed to write {}", path.display()))?;
    }

    let final_manifest_path = fragment_elf_verification
        .as_ref()
        .map(|report| {
            let path = run_dir.join("final_manifest.json");
            let fragment_code_versions = final_fragment_code_version_reports(
                testcase
                    .multihart_sequence_plan
                    .as_ref()
                    .and_then(|plan| plan.fragment_contract()),
            )?;
            write_json_pretty(
                &path,
                &FinalLinkedManifestReport {
                    // Version 2 added exact dynamic S17 code versions and
                    // installation identities. Version 3 also includes the
                    // final ELF's independently checked reference-code PCs
                    // and encodings in `verification.linked_code_artifacts`.
                    // Version 4 links the standalone source fragment plan so
                    // this final-layout report is navigable on its own.
                    // Version 5 adds independent final-ELF CSR catalog
                    // verification.
                    // Version 6 adds direct base integer scalar-memory raw
                    // field/catalog evidence to the embedded verification.
                    schema_version: 6,
                    report_type: "final_linked_manifest",
                    core_id: core_id.clone(),
                    isa_base,
                    seed: testcase_config.seed,
                    executable_file: build_result.executable_file.clone(),
                    fragment_plan_file: fragment_plan_path.clone(),
                    verification: report.clone(),
                    csr_encoding_verification: csr_encoding_verification
                        .clone()
                        .expect("a final ELF manifest requires CSR catalog field verification"),
                    fragment_code_versions,
                },
            )
            .with_context(|| format!("failed to write {}", path.display()))?;
            Ok::<_, CliError>(path)
        })
        .transpose()?;

    let test_len = testcase.test_traceable_len();
    if test_len == 0 {
        return Err(CliError::new(format!(
            "generated testcase is missing test instructions for core {core_id}"
        )));
    }
    let summary_path = run_dir.join("generation_summary.json");
    let fragment_coverage = if skip_fragment_coverage_report {
        None
    } else {
        fragment_coverage_report(&testcase)?
    };
    if let Some(coverage) = fragment_coverage.as_ref() {
        write_json_pretty(&run_dir.join("fragment_coverage.json"), coverage).with_context(|| {
            format!(
                "failed to update {}",
                run_dir.join("fragment_coverage.json").display()
            )
        })?;
    }
    let emitted_generation_policy = if testcase.config.is_multihart() {
        riscv_fuzz_testcase_engine::DifferentialGenerationPolicy::PortableDeterministic
    } else {
        generation_policy
    };
    let zero_randomization_baseline_path = run_dir.join("zero_randomization_baseline.json");
    let zero_randomization_baseline = zero_randomization_baseline_report(
        &core_id,
        isa_base,
        emitted_generation_policy,
        &testcase,
        &run_dir,
        fragment_coverage.as_ref(),
        testcase_path.as_deref(),
        &hart_sources_path,
        &asm_path,
        &build_result.assembly_file,
        &build_result.object_file,
        &build_result.executable_file,
        final_manifest_path.as_deref(),
    )?;
    write_json_pretty(&zero_randomization_baseline_path, &zero_randomization_baseline)
        .with_context(|| {
            format!(
                "failed to write {}",
                zero_randomization_baseline_path.display()
            )
        })?;
    let generation_bundle_path = run_dir.join("generation_bundle.json");
    let summary = GenerationSummaryReport {
        schema_version: 8,
        report_type: "generation_summary",
        core_id: core_id.clone(),
        isa_base,
        run_dir: run_dir.clone(),
        minimal_artifacts,
        seed: testcase_config.seed,
        hart_count: testcase.harts.len(),
        init_instruction_count: testcase.init_traceable_len(),
        test_instruction_count: test_len,
        per_hart_instruction_counts: per_hart_source_instruction_counts(&testcase),
        assembled_testcase_machine_instruction_count,
        assembled_testcase_machine_instruction_counts_per_hart,
        fragment_elf_verification,
        fragment_coverage,
        generation_bundle_json: Some(generation_bundle_path.clone()),
        zero_randomization_baseline_json: Some(zero_randomization_baseline_path.clone()),
        paths: GenerationArtifactPaths {
            testcase_json: testcase_path,
            fragment_plan_json: fragment_plan_path,
            fragment_schedule_json: fragment_schedule_path,
            final_manifest_json: final_manifest_path,
            input_instructions_asm: snapshot_path,
            asm: asm_path.clone(),
            preprocessed_asm: build_result.assembly_file.clone(),
            object_file: build_result.object_file.clone(),
            executable_file: build_result.executable_file.clone(),
            disassembly_file: build_result.disassembly_file.clone(),
            hart_sources_json: Some(hart_sources_path),
            generation_bundle_json: Some(generation_bundle_path.clone()),
            zero_randomization_baseline_json: Some(zero_randomization_baseline_path),
        },
    };
    write_json_pretty(&summary_path, &summary)
        .with_context(|| format!("failed to write {}", summary_path.display()))?;
    // The bundle pins the summary's exact bytes, so write the summary before
    // constructing the bundle. The summary contains only the bundle path (not
    // its identity), avoiding a cyclic hash dependency while keeping both
    // artifacts identity-bound.
    let generation_bundle = generation_bundle_report(
        &core_id,
        isa_base,
        cfg,
        emitted_generation_policy,
        &testcase,
        &run_dir,
        summary.paths.testcase_json.as_deref(),
        summary.fragment_coverage.as_ref(),
        summary.paths.fragment_plan_json.as_deref(),
        summary.paths.fragment_schedule_json.as_deref(),
        summary.paths.final_manifest_json.as_deref(),
        summary
            .paths
            .hart_sources_json
            .as_deref()
            .expect("generation summary always records hart_sources.json"),
        &summary.paths.asm,
        &summary.paths.preprocessed_asm,
        &summary.paths.object_file,
        &summary.paths.executable_file,
        &summary.paths.disassembly_file,
        &summary_path,
        summary
            .paths
            .zero_randomization_baseline_json
            .as_deref()
            .expect("generation summary always records zero_randomization_baseline.json"),
        config_sources,
    )?;
    write_json_pretty(&generation_bundle_path, &generation_bundle)
        .with_context(|| format!("failed to write {}", generation_bundle_path.display()))?;

    let artifact_note = if minimal_artifacts {
        "minimal artifact mode (assembly/ELF plus mandatory generation evidence sidecars)"
    } else {
        "full artifact set emitted"
    };
    info!(
        "Generated {test_len} test instructions for {core_id} ({isa_base}); ELF at {}; {artifact_note}",
        build_result.executable_file.display(),
    );

    Ok(())
}

fn per_hart_source_instruction_counts(
    testcase: &riscv_fuzz_testcase_engine::testcase::GeneratedTestCase,
) -> Vec<PerHartInstructionCounts> {
    use riscv_fuzz_testcase_engine::testcase::HartPhase;

    let count_phase = |hart: &riscv_fuzz_testcase_engine::testcase::HartProgram,
                       phase: HartPhase| {
        hart.sequences(phase)
            .iter()
            .flat_map(|sequence| {
                sequence
                    .pre_instructions
                    .iter()
                    .chain(std::iter::once(&sequence.instruction))
                    .chain(sequence.post_instructions.iter())
            })
            .filter(|instruction| {
                riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(
                    &instruction.to_string(),
                )
            })
            .count()
    };

    testcase
        .harts
        .iter()
        .map(|hart| PerHartInstructionCounts {
            hart_id: hart.hart_id,
            init_source_instruction_count: count_phase(hart, HartPhase::Init),
            test_source_instruction_count: count_phase(hart, HartPhase::Test),
        })
        .collect()
}

/// Keep scenario accounting available in minimal-artifact mode too. The
/// persisted fragment plan names the concrete variants that were emitted;
/// the replayable request supplies the XLEN/extension/provider-derived domain
/// that was eligible for this ASM.
fn fragment_coverage_report(
    testcase: &riscv_fuzz_testcase_engine::testcase::GeneratedTestCase,
) -> Result<Option<FragmentCoverageReport>> {
    let Some(record) = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_contract())
    else {
        return Ok(None);
    };
    let opcode_coverage = riscv_instruction::fragments::FragmentCoverageReport::for_record(record)
        .map_err(|error| {
            CliError::new(format!(
                "failed to derive fragment coverage from the persisted manifest: {error}"
            ))
        })?;
    let request: riscv_instruction::fragments::FragmentProgramRequest =
        serde_json::from_str(&record.generator_request).map_err(|error| {
            CliError::new(format!(
                "failed to decode fragment generator request from the persisted manifest: {error}"
            ))
        })?;
    let supported = opcode_coverage
        .shapes
        .iter()
        .filter(|shape| shape.supported)
        .map(|shape| format!("{}::{}", shape.kind.as_str(), shape.variant))
        .collect::<std::collections::BTreeSet<_>>();
    let supported_scenarios = opcode_coverage
        .shapes
        .iter()
        .filter(|shape| shape.supported)
        .filter_map(|shape| shape.scenario)
        .map(|scenario| scenario.as_str().to_string())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let enabled = opcode_coverage
        .shapes
        .iter()
        .filter(|shape| shape.enabled_for_sampling)
        .map(|shape| format!("{}::{}", shape.kind.as_str(), shape.variant))
        .collect::<std::collections::BTreeSet<_>>();
    let enabled_scenarios = opcode_coverage
        .shapes
        .iter()
        .filter(|shape| shape.enabled_for_sampling)
        .filter_map(|shape| shape.scenario)
        .map(|scenario| scenario.as_str().to_string())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut generated = BTreeMap::<String, usize>::new();
    for fragment in &record.fragments {
        *generated
            .entry(format!("{}::{}", fragment.kind.as_str(), fragment.variant))
            .or_default() += 1;
    }
    let generated_variants = generated
        .keys()
        .cloned()
        .collect::<std::collections::BTreeSet<_>>();
    let planned_relation_edge_count = opcode_coverage
        .dataflow_relation_coverage
        .materialized_relation_sites
        .len();
    let scheduled = record.coverage_schedule.as_ref();
    Ok(Some(FragmentCoverageReport {
        generator_request: request.clone(),
        focused_variant: request.focus_variant.clone(),
        supported_variant_count: supported.len(),
        supported_scenarios,
        enabled_variant_count: enabled.len(),
        enabled_scenarios,
        generated_instance_count: record.fragments.len(),
        generated_variants: generated
            .iter()
            .map(|(variant, instances)| GeneratedVariantCount {
                variant: variant.clone(),
                scenario: riscv_instruction::fragments::FragmentScenario::ALL
                    .into_iter()
                    .find(|scenario| {
                        let (kind, shape) = scenario.shape();
                        format!("{}::{shape}", kind.as_str()) == variant.as_str()
                    })
                    .map(|scenario| scenario.as_str().to_string()),
                instances: *instances,
            })
            .collect(),
        supported_but_not_in_this_program: supported
            .difference(&generated_variants)
            .cloned()
            .collect(),
        enabled_but_not_in_this_program: enabled.difference(&generated_variants).cloned().collect(),
        supported_catalog_mnemonic_count: opcode_coverage.supported_catalog_mnemonic_count,
        eligible_random_alu_slot_mnemonic_count: opcode_coverage
            .eligible_random_alu_slot_mnemonic_count,
        eligible_random_amo_slot_mnemonic_count: opcode_coverage
            .eligible_random_amo_slot_mnemonic_count,
        eligible_random_memory_slot_mnemonic_count: opcode_coverage
            .eligible_random_memory_slot_mnemonic_count,
        eligible_random_fp_slot_mnemonic_count: opcode_coverage
            .eligible_random_fp_slot_mnemonic_count,
        eligible_random_vector_slot_mnemonic_count: opcode_coverage
            .eligible_random_vector_slot_mnemonic_count,
        instruction_catalog_repository: opcode_coverage.catalog_repository,
        instruction_catalog_branch: opcode_coverage.catalog_branch,
        instruction_catalog_commit: opcode_coverage.catalog_commit,
        instruction_policy_inventory: opcode_coverage.instruction_policy_inventory,
        emitted_supported_mnemonic_count: opcode_coverage.emitted_supported_mnemonic_count,
        emitted_unsupported_mnemonic_count: opcode_coverage.emitted_unsupported_mnemonic_count,
        supported_not_emitted_mnemonic_count: opcode_coverage.supported_not_emitted_mnemonic_count,
        emitted_uncatalogued_mnemonic_count: opcode_coverage.emitted_uncatalogued_mnemonic_count,
        supported_policy_status_counts: opcode_coverage.supported_policy_status_counts,
        emitted_mnemonics: opcode_coverage.instructions,
        target_slot_coverage: opcode_coverage.target_slot_coverage,
        dataflow_role_coverage: opcode_coverage.dataflow_role_coverage,
        dataflow_relation_coverage: opcode_coverage.dataflow_relation_coverage,
        instruction_costs: fragment_instruction_cost_report(testcase, record)?,
        coverage_lifecycle: FragmentCoverageLifecycleReport {
            eligible_target_count: scheduled
                .and_then(|schedule| schedule.eligible_target_inventory.as_ref())
                .map(riscv_instruction_types::MultihartCoverageEligibleTargetInventory::target_count),
            eligible_target_ids: scheduled
                .and_then(|schedule| schedule.eligible_target_inventory.as_ref())
                .map(|inventory| inventory.target_ids.clone())
                .unwrap_or_default(),
            eligibility_inventory_source: scheduled
                .and_then(|schedule| schedule.eligible_target_inventory.as_ref())
                .map(|inventory| inventory.source.clone()),
            eligible_sampling_variants: enabled.len(),
            selected: scheduled.is_some_and(|schedule| schedule.selected),
            constructed: scheduled.map(|schedule| schedule.constructed),
            emitted_and_linked: scheduled.and_then(|schedule| schedule.emitted),
            executed: None,
            normal_completed: None,
            expected_trap_observed_sites: None,
            unexpected_trap_sites: None,
            fully_observed: None,
            compared: None,
            comparison_match: None,
            evidence_stage: "generation_and_link_only_runtime_pending",
        },
        interaction_coverage_evidence: InteractionCoverageEvidenceReport {
            relation_edges_planned: planned_relation_edge_count,
            relation_edges_normally_retired: None,
            relation_edges_exercised: None,
            relation_fully_exercised: None,
            dynamic_value_flow_observed: None,
            memory_read_from_observed: None,
            evidence_stage: "planned_before_execution",
            limitation: "generation manifests establish planned static edges only; endpoint retirement is reported separately at runtime, while dynamic value flow and peer read-from require trace fields not present in the current execution ABI",
        },
    }))
}

/// Derive source-instruction cost directly from the sealed per-hart role and
/// boundary manifest. These are source ordinals, not assembled machine
/// instructions; the latter are reported independently by the ELF verifier.
fn fragment_instruction_cost_report(
    testcase: &riscv_fuzz_testcase_engine::testcase::GeneratedTestCase,
    record: &riscv_instruction_types::FragmentPlanRecord,
) -> Result<FragmentInstructionCostReport> {
    use riscv_instruction_types::FragmentInstructionRole as Role;

    let testcase_counts = per_hart_source_instruction_counts(testcase);
    let mut per_hart = Vec::with_capacity(record.hart_count as usize);
    for hart_id in 0..record.hart_count {
        let mut cost = PerHartFragmentInstructionCost {
            hart_id,
            testcase_init_source_instructions: testcase_counts
                .iter()
                .find(|count| count.hart_id == hart_id)
                .map_or(0, |count| count.init_source_instruction_count),
            testcase_test_source_instructions: testcase_counts
                .iter()
                .find(|count| count.hart_id == hart_id)
                .map_or(0, |count| count.test_source_instruction_count),
            sealed_fragment_source_instructions: 0,
            fragment_init_source_instructions: 0,
            ready_source_instructions: 0,
            body_source_instructions: 0,
            fixed_body_source_instructions: 0,
            random_body_source_instructions: 0,
            restore_done_source_instructions: 0,
            poll_retry_source_instructions: 0,
            expected_trap_sites_planned: 0,
        };
        for fragment in &record.fragments {
            let hart_index = hart_id as usize;
            let Some(roles) = fragment.instruction_roles.get(hart_index) else {
                bail!(
                    "fragment {} has no instruction-role manifest for hart {hart_id}",
                    fragment.instance_id
                );
            };
            let Some(seal) = fragment.seals.get(hart_index) else {
                bail!(
                    "fragment {} has no seal boundary for hart {hart_id}",
                    fragment.instance_id
                );
            };
            if seal.init_end > seal.body_start
                || seal.body_start > seal.body_end
                || seal.body_end > seal.end
                || seal.end > roles.len()
            {
                bail!(
                    "fragment {} has invalid cost-report seal boundaries for hart {hart_id}",
                    fragment.instance_id
                );
            }
            cost.sealed_fragment_source_instructions += roles.len();
            cost.fragment_init_source_instructions += seal.init_end;
            cost.ready_source_instructions += seal.body_start - seal.init_end;
            let body_roles = &roles[seal.body_start..seal.body_end];
            cost.body_source_instructions += body_roles.len();
            let random_body = body_roles
                .iter()
                .filter(|role| **role == Role::RandomBody)
                .count();
            cost.random_body_source_instructions += random_body;
            cost.fixed_body_source_instructions += body_roles.len() - random_body;
            cost.restore_done_source_instructions += seal.end - seal.body_end;
            cost.poll_retry_source_instructions += roles
                .iter()
                .filter(|role| matches!(**role, Role::Poll | Role::Retry))
                .count();
            cost.expected_trap_sites_planned += roles
                .iter()
                .filter(|role| **role == Role::ExpectedTrap)
                .count();
        }
        per_hart.push(cost);
    }

    let mut role_counts = BTreeMap::<(u32, String), usize>::new();
    let mut scene_dataflow_role_metadata_complete = true;
    for fragment in &record.fragments {
        let Some(scene_json) = fragment.scene_ir_json.as_deref() else {
            scene_dataflow_role_metadata_complete = false;
            continue;
        };
        let Ok(scene) = serde_json::from_str::<serde_json::Value>(scene_json) else {
            scene_dataflow_role_metadata_complete = false;
            continue;
        };
        let Some(sites) = scene
            .get("dataflow_sites")
            .and_then(serde_json::Value::as_array)
        else {
            scene_dataflow_role_metadata_complete = false;
            continue;
        };
        for site in sites {
            let Some(hart_id) = site
                .get("hart_id")
                .and_then(serde_json::Value::as_u64)
                .and_then(|hart| u32::try_from(hart).ok())
            else {
                scene_dataflow_role_metadata_complete = false;
                continue;
            };
            let Some(roles) = site.get("roles").and_then(serde_json::Value::as_array) else {
                scene_dataflow_role_metadata_complete = false;
                continue;
            };
            for role in roles {
                let Some(role) = role.as_str() else {
                    scene_dataflow_role_metadata_complete = false;
                    continue;
                };
                *role_counts.entry((hart_id, role.to_owned())).or_default() += 1;
            }
        }
    }

    let schedule = record.coverage_schedule.as_ref();
    let candidate_rejection_count = schedule
        .and_then(|schedule| schedule.candidate_attempt)
        .map(|attempt| attempt as usize);
    let candidate_rejection_reason_summary = candidate_rejection_count.map(|count| {
        if count == 0 {
            "no rejected candidate attempts before the selected candidate".to_string()
        } else {
            format!(
                "{count} candidate attempt(s) were rejected before success; exact rejection reasons are not retained in successful schedule records"
            )
        }
    });
    let candidate_rejection_evidence = match (schedule, candidate_rejection_count) {
        (Some(schedule), Some(count)) => format!(
            "derived from persisted zero-based candidate_attempt={} for scheduled target {}; this is the exact number of earlier attempts in that target's deterministic candidate loop, not an all-target program total",
            count, schedule.target_id
        ),
        (Some(schedule), None) => format!(
            "schedule target {} is persisted but has no candidate_attempt, so the rejection count is unknown",
            schedule.target_id
        ),
        (None, _) => {
            "no coverage-scheduler attempt metadata is persisted for this fragment program"
                .to_string()
        }
    };

    Ok(FragmentInstructionCostReport {
        instruction_unit: "traceable_source_instruction_ordinals; linked machine instruction counts are reported separately",
        per_hart,
        dataflow_role_sites: role_counts
            .into_iter()
            .map(
                |((hart_id, role), source_sites)| DataflowRoleInstructionCost {
                    hart_id,
                    role,
                    source_sites,
                },
            )
            .collect(),
        scene_dataflow_role_metadata_complete,
        control_words_allocated: record
            .fragments
            .iter()
            .map(|fragment| fragment.control_words.len())
            .sum(),
        poll_pairs: record
            .fragments
            .iter()
            .map(|fragment| fragment.polls.len())
            .sum(),
        lrsc_retry_templates: record
            .fragments
            .iter()
            .map(|fragment| fragment.retries.len())
            .sum(),
        candidate_rejection_count,
        candidate_rejection_reason_summary,
        candidate_rejection_evidence,
        composition_candidate_rejections: record.candidate_rejections.clone(),
    })
}

