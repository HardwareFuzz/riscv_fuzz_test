//! Paired fixed/off versus randomized sealed-fragment generation.
//!
//! This command generates artifacts only; it never invokes a core provider or
//! executes a testcase. The shared value is the requested BODY operation
//! budget. The report always keeps actual source and linked-machine counts
//! separate because required protocol steps and assembler expansion make
//! those counts differ from the requested random-operation budget.

use std::fs;
use std::path::{Path, PathBuf};

use clap::Args;
use riscv_fuzz_config::ExperimentConfig;
use riscv_fuzz_plugin_api::ISABase;
use serde::Serialize;
use serde_json::Value;

use super::handlers_exec_generate::run_generate_unified;
use super::{CliError, Result};

#[derive(Debug, Args)]
pub(super) struct BudgetComparisonArgs {
    /// Base experiment TOML; only generation settings are consumed.
    #[arg(long)]
    pub(super) config: PathBuf,
    /// Optional experiment overlays, applied before the shared profile is frozen.
    #[arg(long = "overlay", num_args = 0.., value_delimiter = ',')]
    pub(super) overlays: Vec<PathBuf>,
    /// Target provider/core used only to resolve the common generation profile.
    #[arg(long)]
    pub(super) core: String,
    /// Optional ISA override applied to both sides.
    #[arg(long, value_enum)]
    pub(super) isa: Option<ISABase>,
    /// Root seed shared by both generated testcases.
    #[arg(long)]
    pub(super) root_seed: u64,
    /// Exact requested randomized BODY operation budget per fragment (1..=256).
    #[arg(long)]
    pub(super) body_budget: u64,
    /// Stable coverage slot that pins the same request-derived scene/variant on both sides.
    #[arg(long = "fragment-coverage-slot")]
    pub(super) fragment_coverage_slot: u64,
    /// Root directory containing randomized/ and fixed_off/ outputs plus the comparison report.
    #[arg(long = "run-dir")]
    pub(super) run_dir: PathBuf,
    /// Keep the same minimum artifacts as `generate --minimal-artifacts`.
    #[arg(long = "minimal-artifacts")]
    pub(super) minimal_artifacts: bool,
}

#[derive(Debug, Clone, Serialize)]
struct ArtifactFingerprint {
    path: PathBuf,
    size_bytes: u64,
    fingerprint_algorithm: &'static str,
    fingerprint: String,
}

#[derive(Debug, Clone, Serialize)]
struct PerHartRoleCounts {
    hart_id: usize,
    source_instructions: usize,
    linked_machine_instructions: usize,
    /// Source instructions with one final-manifest source-site row and at
    /// least one linked machine instruction.
    linked_source_sites: usize,
    /// Source instructions whose final ELF mapping is missing or empty.
    unlinked_source_sites: usize,
    /// Extra final-manifest rows claiming an already-mapped source ordinal.
    duplicate_linked_source_sites: usize,
    /// Linked-manifest rows without a corresponding planned source site.
    unexpected_linked_source_sites: usize,
    /// Linked-manifest rows with missing or malformed source identity fields.
    malformed_linked_source_sites: usize,
    /// Machine-code spans with missing or malformed PC/encoding/width fields.
    malformed_machine_sites: usize,
    /// The same (hart, PC) is claimed by more than one source-site span.
    duplicate_machine_pcs: usize,
    random_body_source_instructions: usize,
    random_body_machine_instructions: usize,
    required_step_source_instructions: usize,
    required_step_machine_instructions: usize,
    other_role_source_instructions: usize,
    other_role_machine_instructions: usize,
    exact_memory_access_count: usize,
    exact_memory_read_count: usize,
    exact_memory_write_count: usize,
    exact_memory_bytes: u64,
    /// Planned exact-address accesses attributed to randomized BODY sites.
    random_body_memory_access_count: usize,
    random_body_exact_memory_bytes: u64,
    required_step_memory_access_count: usize,
    required_step_exact_memory_bytes: u64,
    dynamic_memory_access_count: usize,
    random_body_dynamic_memory_access_count: usize,
    required_step_dynamic_memory_access_count: usize,
    other_role_dynamic_memory_access_count: usize,
    dynamic_memory_access_width_sum_bytes: u64,
    random_body_dynamic_memory_access_width_sum_bytes: u64,
    required_step_dynamic_memory_access_width_sum_bytes: u64,
    random_body_memory_access_total: usize,
    random_body_memory_accesses_per_source_instruction: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
struct SideEvidence {
    mode: &'static str,
    status: &'static str,
    run_dir: PathBuf,
    error: Option<String>,
    request: Option<Value>,
    /// Exact request-derived focus identity for the selected coverage slot.
    /// This is generation evidence and does not claim that the target retired.
    coverage_target_identity: Option<Value>,
    /// Static generation-time coverage projection; it is not dynamic
    /// retirement or DUT coverage because this command only generates artifacts.
    fragment_coverage: Option<Value>,
    testcase_root_seed: Option<u64>,
    variants: Vec<String>,
    per_hart: Vec<PerHartRoleCounts>,
    artifacts: Vec<ArtifactFingerprint>,
}

#[derive(Debug, Serialize)]
struct PairedBudgetComparisonReport {
    schema_version: u32,
    report_type: &'static str,
    status: &'static str,
    provider_core: String,
    isa_override: Option<ISABase>,
    root_seed: u64,
    fragment_coverage_slot: u64,
    requested_body_operation_budget_per_fragment: u64,
    common_profile_fingerprint: String,
    budget_semantics: &'static str,
    comparison: serde_json::Value,
    /// Static generation evidence for both sides, explicitly separate from
    /// runtime coverage (no DUT is executed by this command).
    static_coverage_comparison: serde_json::Value,
    per_hart_comparison: Vec<PerHartBudgetComparison>,
    randomized: SideEvidence,
    fixed_off: SideEvidence,
}

/// Direct randomized-minus-fixed deltas for the same hart and requested BODY
/// operation budget. Keep this separate from both side inventories so a
/// missing hart or artifact cannot be mistaken for a zero-cost baseline.
#[derive(Debug, Clone, Serialize)]
struct PerHartBudgetComparison {
    hart_id: usize,
    randomized_source_instructions: usize,
    fixed_off_source_instructions: usize,
    source_instruction_delta: i64,
    randomized_linked_machine_instructions: usize,
    fixed_off_linked_machine_instructions: usize,
    linked_machine_instruction_delta: i64,
    randomized_exact_memory_accesses: usize,
    fixed_off_exact_memory_accesses: usize,
    exact_memory_access_delta: i64,
    randomized_exact_memory_bytes: u64,
    fixed_off_exact_memory_bytes: u64,
    exact_memory_byte_delta: i64,
    randomized_dynamic_memory_accesses: usize,
    fixed_off_dynamic_memory_accesses: usize,
    dynamic_memory_access_delta: i64,
    randomized_dynamic_memory_width_sum_bytes: u64,
    fixed_off_dynamic_memory_width_sum_bytes: u64,
    dynamic_memory_width_sum_delta_bytes: i64,
    randomized_random_body_source_instructions: usize,
    fixed_off_random_body_source_instructions: usize,
    random_body_source_instruction_delta: i64,
    randomized_random_body_memory_accesses: usize,
    fixed_off_random_body_memory_accesses: usize,
    random_body_memory_access_delta: i64,
}

pub(super) async fn run_budget_comparison(
    mut cfg: ExperimentConfig,
    args: BudgetComparisonArgs,
) -> Result<()> {
    if !cfg.testcase_config.is_multihart() {
        return Err(CliError::new(
            "paired fixed/random BODY comparison requires testcase_config.hart_count >= 2",
        ));
    }
    if args.body_budget == 0 || args.body_budget > 256 {
        return Err(CliError::new(
            "--body-budget must be in the supported positive range 1..=256",
        ));
    }

    let run_dir = super::absolutize_path(args.run_dir.clone())?;
    let config_paths = std::iter::once(args.config.clone())
        .chain(args.overlays.iter().cloned())
        .map(super::absolutize_path)
        .collect::<Result<Vec<_>>>()?;
    fs::create_dir_all(&run_dir).map_err(|error| {
        CliError::new(format!("cannot create comparison directory {}: {error}", run_dir.display()))
    })?;
    let comparison_path = run_dir.join("paired_budget_comparison.json");
    let range = riscv_instruction::fragments::InclusiveRange::new(
        args.body_budget,
        args.body_budget,
    );

    cfg.testcase_config.seed = Some(args.root_seed);
    if let Some(isa) = args.isa {
        cfg.testcase_config.isa_base = isa;
    }
    cfg.testcase_config.fragment_body_budget_range = Some(range);
    // Hash the exact shared testcase profile after normalizing the one field
    // that intentionally differs between the paired requests.
    cfg.testcase_config.fragment_randomization =
        riscv_instruction::fragments::FragmentRandomization::On;
    let common_profile_bytes = serde_json::to_vec(&cfg.testcase_config).map_err(|error| {
        CliError::new(format!("cannot serialize shared comparison profile: {error}"))
    })?;
    let common_profile_fingerprint = format!(
        "fnv1a64:{:016x}",
        stable_fnv1a64(&common_profile_bytes)
    );

    let randomized_dir = run_dir.join("randomized");
    let fixed_dir = run_dir.join("fixed_off");
    let mut randomized_cfg = cfg.clone();
    randomized_cfg.testcase_config.fragment_randomization =
        riscv_instruction::fragments::FragmentRandomization::On;
    let mut fixed_cfg = cfg;
    fixed_cfg.testcase_config.fragment_randomization =
        riscv_instruction::fragments::FragmentRandomization::Off;

    // Persist an in-progress report before attempting either side so an
    // interruption is distinguishable from a completed pair.
    let mut randomized = SideEvidence::pending("randomized", randomized_dir.clone());
    let mut fixed_off = SideEvidence::pending("fixed_off", fixed_dir.clone());
    let mut report = PairedBudgetComparisonReport {
        schema_version: 1,
        report_type: "paired_fragment_budget_comparison",
        status: "incomplete",
        provider_core: args.core.clone(),
        isa_override: args.isa,
        root_seed: args.root_seed,
        fragment_coverage_slot: args.fragment_coverage_slot,
        requested_body_operation_budget_per_fragment: args.body_budget,
        common_profile_fingerprint,
        budget_semantics: "equal requested random BODY operation budget only; not equal total source or linked instruction count",
        comparison: serde_json::json!({
            "same_root_seed": null,
            "same_profile_before_randomization_mode": null,
            "same_requested_body_budget": null,
            "same_fragment_coverage_slot": true,
            "same_coverage_target_identity": null,
            "same_emitted_scene_variant": null,
            "same_normalized_generator_request": null,
            "budget_is_total_instruction_count": false,
            "same_hart_inventory": null,
            "duts_executed": false,
            "coverage_stage": "static_generation_only",
            "dynamic_coverage_collected": false,
        }),
        static_coverage_comparison: serde_json::json!({
            "status": "pending",
            "evidence_stage": "static_generation_only",
            "dynamic_execution_performed": false,
        }),
        per_hart_comparison: Vec::new(),
        randomized: randomized.clone(),
        fixed_off: fixed_off.clone(),
    };
    persist_report(&comparison_path, &report)?;

    let randomized_result = run_generate_unified(
        &randomized_cfg,
        randomized_dir.clone(),
        args.core.clone(),
        args.isa,
        args.minimal_artifacts,
        Some(args.fragment_coverage_slot),
        config_paths.clone(),
    )
    .await;
    randomized = collect_side("randomized", &randomized_dir, randomized_result.err().map(|e| e.to_string()));
    report.randomized = randomized.clone();
    persist_report(&comparison_path, &report)?;

    let fixed_result = run_generate_unified(
        &fixed_cfg,
        fixed_dir.clone(),
        args.core.clone(),
        args.isa,
        args.minimal_artifacts,
        Some(args.fragment_coverage_slot),
        config_paths,
    )
    .await;
    fixed_off = collect_side("fixed_off", &fixed_dir, fixed_result.err().map(|e| e.to_string()));
    report.fixed_off = fixed_off.clone();
    report.per_hart_comparison = compare_per_hart(&randomized.per_hart, &fixed_off.per_hart);
    report.static_coverage_comparison = compare_static_coverage(
        (randomized.status == "complete")
            .then_some(randomized.fragment_coverage.as_ref())
            .flatten(),
        (fixed_off.status == "complete")
            .then_some(fixed_off.fragment_coverage.as_ref())
            .flatten(),
    );

    let both_generated = randomized.status == "complete" && fixed_off.status == "complete";
    let same_variants = both_generated && randomized.variants == fixed_off.variants;
    let same_hart_inventory = both_generated
        && randomized
            .per_hart
            .iter()
            .map(|counts| counts.hart_id)
            .eq(fixed_off.per_hart.iter().map(|counts| counts.hart_id));
    let requests_match = both_generated
        && normalized_requests_match(
            randomized.request.as_ref(),
            fixed_off.request.as_ref(),
            args.body_budget,
        );
    let same_requested_body_budget = both_generated
        && requested_body_budget_matches(randomized.request.as_ref(), args.body_budget)
        && requested_body_budget_matches(fixed_off.request.as_ref(), args.body_budget);
    let roots_match = both_generated
        && randomized.testcase_root_seed == Some(args.root_seed)
        && fixed_off.testcase_root_seed == Some(args.root_seed);
    let coverage_target_identities_match =
        coverage_target_identity(randomized.request.as_ref())
            .zip(coverage_target_identity(fixed_off.request.as_ref()))
    .is_some_and(|(randomized, fixed)| randomized == fixed);
    let source_mappings_complete = randomized
        .per_hart
        .iter()
        .chain(fixed_off.per_hart.iter())
        .all(|counts| {
            counts.unlinked_source_sites == 0
                && counts.duplicate_linked_source_sites == 0
                && counts.unexpected_linked_source_sites == 0
                && counts.malformed_linked_source_sites == 0
                && counts.malformed_machine_sites == 0
                && counts.duplicate_machine_pcs == 0
                && counts.linked_source_sites == counts.source_instructions
        });
    report.status = if same_variants
        && requests_match
        && roots_match
        && same_hart_inventory
        && source_mappings_complete
        && coverage_target_identities_match
    {
        "complete"
    } else {
        "incomplete"
    };
    report.comparison["same_emitted_scene_variant"] = serde_json::json!(
        if both_generated { Some(same_variants) } else { None }
    );
    report.comparison["same_normalized_generator_request"] = serde_json::json!(
        if both_generated { Some(requests_match) } else { None }
    );
    report.comparison["same_root_seed_in_generated_profiles"] = serde_json::json!(
        if both_generated { Some(roots_match) } else { None }
    );
    report.comparison["same_root_seed"] = serde_json::json!(
        if both_generated { Some(roots_match) } else { None }
    );
    report.comparison["same_profile_before_randomization_mode"] = serde_json::json!(
        if both_generated { Some(requests_match) } else { None }
    );
    report.comparison["same_requested_body_budget"] = serde_json::json!(
        if both_generated { Some(same_requested_body_budget) } else { None }
    );
    report.comparison["same_coverage_target_identity"] = serde_json::json!(
        if both_generated { Some(coverage_target_identities_match) } else { None }
    );
    report.comparison["same_hart_inventory"] = serde_json::json!(
        if both_generated { Some(same_hart_inventory) } else { None }
    );
    report.comparison["complete_final_elf_source_mapping"] = serde_json::json!(
        if both_generated { Some(source_mappings_complete) } else { None }
    );
    if !same_variants
        || !requests_match
        || !roots_match
        || !same_hart_inventory
        || !source_mappings_complete
        || !coverage_target_identities_match
    {
        report.comparison["incomplete_reason"] = serde_json::json!(
            if !both_generated {
                "one or both sealed generation sides failed; inspect per-side status/error and failure_context.json"
            } else if !roots_match {
                "generated testcase profiles do not both retain the requested root seed"
            } else if !requests_match {
                "generator requests differ beyond the requested randomization mode or exact BODY budget"
            } else if !same_hart_inventory {
                "the two generated artifacts do not expose the same per-hart comparison inventory"
            } else if !source_mappings_complete {
                "one or both final linked manifests omit, duplicate, or add source-site mappings, or contain malformed/aliased machine spans"
            } else if !coverage_target_identities_match {
                "the same coverage slot did not resolve to an identical persisted request focus identity"
            } else {
                "the two successfully generated plans emitted different scene/variant sequences"
            }
        );
    }
    persist_report(&comparison_path, &report)?;

    if report.status == "complete" {
        log::info!("paired fragment budget artifacts written to {}", comparison_path.display());
        Ok(())
    } else {
        Err(CliError::new(format!(
            "paired fragment generation is incomplete; evidence report: {}",
            comparison_path.display()
        )))
    }
}

fn compare_per_hart(
    randomized: &[PerHartRoleCounts],
    fixed_off: &[PerHartRoleCounts],
) -> Vec<PerHartBudgetComparison> {
    randomized
        .into_iter()
        .filter_map(|random| {
            let fixed = fixed_off.iter().find(|counts| counts.hart_id == random.hart_id)?;
            Some(PerHartBudgetComparison {
                hart_id: random.hart_id,
                randomized_source_instructions: random.source_instructions,
                fixed_off_source_instructions: fixed.source_instructions,
                source_instruction_delta: signed_delta(
                    random.source_instructions,
                    fixed.source_instructions,
                ),
                randomized_linked_machine_instructions: random.linked_machine_instructions,
                fixed_off_linked_machine_instructions: fixed.linked_machine_instructions,
                linked_machine_instruction_delta: signed_delta(
                    random.linked_machine_instructions,
                    fixed.linked_machine_instructions,
                ),
                randomized_exact_memory_accesses: random.exact_memory_access_count,
                fixed_off_exact_memory_accesses: fixed.exact_memory_access_count,
                exact_memory_access_delta: signed_delta(
                    random.exact_memory_access_count,
                    fixed.exact_memory_access_count,
                ),
                randomized_exact_memory_bytes: random.exact_memory_bytes,
                fixed_off_exact_memory_bytes: fixed.exact_memory_bytes,
                exact_memory_byte_delta: signed_u64_delta(
                    random.exact_memory_bytes,
                    fixed.exact_memory_bytes,
                ),
                randomized_dynamic_memory_accesses: random.dynamic_memory_access_count,
                fixed_off_dynamic_memory_accesses: fixed.dynamic_memory_access_count,
                dynamic_memory_access_delta: signed_delta(
                    random.dynamic_memory_access_count,
                    fixed.dynamic_memory_access_count,
                ),
                randomized_dynamic_memory_width_sum_bytes:
                    random.dynamic_memory_access_width_sum_bytes,
                fixed_off_dynamic_memory_width_sum_bytes:
                    fixed.dynamic_memory_access_width_sum_bytes,
                dynamic_memory_width_sum_delta_bytes: signed_u64_delta(
                    random.dynamic_memory_access_width_sum_bytes,
                    fixed.dynamic_memory_access_width_sum_bytes,
                ),
                randomized_random_body_source_instructions:
                    random.random_body_source_instructions,
                fixed_off_random_body_source_instructions: fixed.random_body_source_instructions,
                random_body_source_instruction_delta: signed_delta(
                    random.random_body_source_instructions,
                    fixed.random_body_source_instructions,
                ),
                randomized_random_body_memory_accesses: random.random_body_memory_access_total,
                fixed_off_random_body_memory_accesses: fixed.random_body_memory_access_total,
                random_body_memory_access_delta: signed_delta(
                    random.random_body_memory_access_total,
                    fixed.random_body_memory_access_total,
                ),
            })
        })
        .collect()
}

fn signed_delta(randomized: usize, fixed_off: usize) -> i64 {
    match (i64::try_from(randomized), i64::try_from(fixed_off)) {
        (Ok(randomized), Ok(fixed_off)) => randomized.saturating_sub(fixed_off),
        _ if randomized >= fixed_off => i64::MAX,
        _ => i64::MIN,
    }
}

fn signed_u64_delta(randomized: u64, fixed_off: u64) -> i64 {
    match (i64::try_from(randomized), i64::try_from(fixed_off)) {
        (Ok(randomized), Ok(fixed_off)) => randomized.saturating_sub(fixed_off),
        _ if randomized >= fixed_off => i64::MAX,
        _ => i64::MIN,
    }
}

impl SideEvidence {
    fn pending(mode: &'static str, run_dir: PathBuf) -> Self {
        Self {
            mode,
            status: "pending",
            run_dir,
            error: None,
            request: None,
            coverage_target_identity: None,
            fragment_coverage: None,
            testcase_root_seed: None,
            variants: Vec::new(),
            per_hart: Vec::new(),
            artifacts: Vec::new(),
        }
    }
}

fn collect_side(mode: &'static str, run_dir: &Path, error: Option<String>) -> SideEvidence {
    let mut evidence = SideEvidence::pending(mode, run_dir.to_path_buf());
    evidence.error = error;
    let summary_path = run_dir.join("generation_summary.json");
    let summary: Value = match fs::read(&summary_path)
        .map_err(|error| error.to_string())
        .and_then(|bytes| serde_json::from_slice(&bytes).map_err(|error| error.to_string()))
    {
        Ok(summary) => summary,
        Err(read_error) => {
            if evidence.error.is_none() {
                evidence.error = Some(format!("generation summary unavailable: {read_error}"));
            }
            evidence.status = "failed";
            evidence.artifacts = fingerprint_known_artifacts(run_dir, None);
            return evidence;
        }
    };
    evidence.request = summary.pointer("/fragment_coverage/generator_request").cloned();
    evidence.fragment_coverage = summary
        .get("fragment_coverage")
        .filter(|coverage| !coverage.is_null())
        .map(static_coverage_snapshot)
        .filter(Value::is_object);
    evidence.coverage_target_identity = coverage_target_identity(evidence.request.as_ref());
    evidence.testcase_root_seed = summary.pointer("/seed").and_then(Value::as_u64);
    let plan_path = path_from_summary(&summary, "/paths/fragment_plan_json", run_dir);
    let manifest_path = path_from_summary(&summary, "/paths/final_manifest_json", run_dir);
    let plan = plan_path
        .as_deref()
        .and_then(read_json_value);
    let manifest = manifest_path
        .as_deref()
        .and_then(read_json_value);
    let Some(plan) = plan else {
        evidence.error.get_or_insert_with(|| "fragment plan artifact is unavailable".into());
        evidence.status = "failed";
        evidence.artifacts = fingerprint_known_artifacts(run_dir, Some(&summary));
        return evidence;
    };
    let Some(manifest) = manifest else {
        evidence.error.get_or_insert_with(|| "final linked manifest artifact is unavailable".into());
        evidence.status = "failed";
        evidence.artifacts = fingerprint_known_artifacts(run_dir, Some(&summary));
        return evidence;
    };
    evidence.variants = plan
        .pointer("/plan/fragments")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|fragment| {
            format!(
                "{}::{}",
                fragment.get("kind").and_then(Value::as_str).unwrap_or("UNKNOWN"),
                fragment.get("variant").and_then(Value::as_str).unwrap_or("UNKNOWN")
            )
        })
        .collect();
    evidence.per_hart = per_hart_role_counts(&plan, &manifest);
    evidence.artifacts = fingerprint_known_artifacts(run_dir, Some(&summary));
    if evidence.per_hart.is_empty() {
        evidence
            .error
            .get_or_insert_with(|| "per-hart source/linked-site inventory is unavailable".into());
    }
    if evidence.fragment_coverage.is_none() {
        evidence.error.get_or_insert_with(|| {
            "static fragment-coverage report is unavailable in generation summary".into()
        });
    }
    evidence.status = if evidence.error.is_none() && !evidence.variants.is_empty() {
        "complete"
    } else {
        "failed"
    };
    evidence
}

fn per_hart_role_counts(plan: &Value, manifest: &Value) -> Vec<PerHartRoleCounts> {
    let fragments = plan.pointer("/plan/fragments").and_then(Value::as_array);
    let linked_sites = manifest
        .pointer("/verification/linked_sites")
        .and_then(Value::as_array);
    let Some(fragments) = fragments else { return Vec::new() };
    let Some(linked_sites) = linked_sites else { return Vec::new() };
    let hart_count = plan
        .pointer("/plan/hart_count")
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok());
    let Some(hart_count) = hart_count.filter(|count| (2..=64).contains(count)) else {
        return Vec::new();
    };
    // Do not let absent role/start arrays default to source ordinal zero: that
    // can accidentally make an incomplete manifest look like a valid mapping.
    for fragment in fragments {
        let Some(role_harts) = fragment
            .get("instruction_roles")
            .and_then(Value::as_array)
            .filter(|harts| harts.len() == hart_count)
        else {
            return Vec::new();
        };
        let Some(start_harts) = fragment
            .get("start_ordinals")
            .and_then(Value::as_array)
            .filter(|harts| harts.len() == hart_count)
        else {
            return Vec::new();
        };
        for hart_id in 0..hart_count {
            let Some(roles) = role_harts.get(hart_id).and_then(Value::as_array) else {
                return Vec::new();
            };
            if roles.iter().any(|role| role.as_str().is_none())
                || start_harts
                    .get(hart_id)
                    .and_then(Value::as_u64)
                    .and_then(|value| usize::try_from(value).ok())
                    .is_none()
            {
                return Vec::new();
            }
        }
    }
    let mut linked_by_site = std::collections::BTreeMap::<(usize, usize), (usize, usize)>::new();
    let mut malformed_linked_rows = 0usize;
    let mut malformed_machine_sites_by_hart = std::collections::BTreeMap::<usize, usize>::new();
    let mut machine_pcs_by_hart = std::collections::BTreeMap::<(usize, u64), usize>::new();
    for site in linked_sites {
        let (Some(hart_id), Some(source_ordinal)) = (
            site.get("hart_id")
                .and_then(Value::as_u64)
                .and_then(|value| usize::try_from(value).ok()),
            site.get("source_ordinal")
                .and_then(Value::as_u64)
                .and_then(|value| usize::try_from(value).ok()),
        ) else {
            malformed_linked_rows = malformed_linked_rows.saturating_add(1);
            continue;
        };
        let entry = linked_by_site.entry((hart_id, source_ordinal)).or_default();
        entry.0 = entry.0.saturating_add(1);
        let expected_id = format!("h{hart_id}:source:{source_ordinal}");
        if site.get("logical_site_id").and_then(Value::as_str) != Some(expected_id.as_str()) {
            malformed_linked_rows = malformed_linked_rows.saturating_add(1);
        }
        if let Some(machine_sites) = site.get("machine_sites").and_then(Value::as_array) {
            entry.1 = entry.1.saturating_add(machine_sites.len());
            for machine in machine_sites {
                let pc = machine.get("pc").and_then(Value::as_u64);
                let encoding = machine
                    .get("encoding")
                    .and_then(Value::as_u64)
                    .filter(|value| *value <= u64::from(u32::MAX));
                let byte_len = machine.get("byte_len").and_then(Value::as_u64);
                let encoded_span_well_formed = match (pc, encoding, byte_len) {
                    (Some(pc), Some(encoding), Some(2)) => {
                        pc % 2 == 0 && encoding <= u64::from(u16::MAX)
                    }
                    (Some(pc), Some(_), Some(4)) => pc % 2 == 0,
                    _ => false,
                };
                let well_formed = encoded_span_well_formed
                    && machine
                        .get("disassembly")
                        .and_then(Value::as_str)
                        .is_some_and(|text| !text.trim().is_empty());
                if !well_formed {
                    let count = malformed_machine_sites_by_hart.entry(hart_id).or_default();
                    *count = count.saturating_add(1);
                    continue;
                }
                if let Some(pc) = pc {
                    let count = machine_pcs_by_hart.entry((hart_id, pc)).or_default();
                    *count = count.saturating_add(1);
                }
            }
        } else {
            let count = malformed_machine_sites_by_hart.entry(hart_id).or_default();
            *count = count.saturating_add(1);
        }
    }
    let mut duplicate_machine_pcs_by_hart = std::collections::BTreeMap::<usize, usize>::new();
    for ((hart_id, _), count) in &machine_pcs_by_hart {
        let duplicates = count.saturating_sub(1);
        if duplicates != 0 {
            let total = duplicate_machine_pcs_by_hart.entry(*hart_id).or_default();
            *total = total.saturating_add(duplicates);
        }
    }
    let mut expected_sites = std::collections::BTreeSet::new();
    let mut result = (0..hart_count)
        .map(|hart_id| {
            let mut counts = PerHartRoleCounts {
                hart_id,
                source_instructions: 0,
                linked_machine_instructions: 0,
                linked_source_sites: 0,
                unlinked_source_sites: 0,
                duplicate_linked_source_sites: 0,
                unexpected_linked_source_sites: 0,
                malformed_linked_source_sites: 0,
                malformed_machine_sites: 0,
                duplicate_machine_pcs: 0,
                random_body_source_instructions: 0,
                random_body_machine_instructions: 0,
                required_step_source_instructions: 0,
                required_step_machine_instructions: 0,
                other_role_source_instructions: 0,
                other_role_machine_instructions: 0,
                exact_memory_access_count: 0,
                exact_memory_read_count: 0,
                exact_memory_write_count: 0,
                exact_memory_bytes: 0,
                random_body_memory_access_count: 0,
                random_body_exact_memory_bytes: 0,
                required_step_memory_access_count: 0,
                required_step_exact_memory_bytes: 0,
                dynamic_memory_access_count: 0,
                random_body_dynamic_memory_access_count: 0,
                required_step_dynamic_memory_access_count: 0,
                other_role_dynamic_memory_access_count: 0,
                dynamic_memory_access_width_sum_bytes: 0,
                random_body_dynamic_memory_access_width_sum_bytes: 0,
                required_step_dynamic_memory_access_width_sum_bytes: 0,
                random_body_memory_access_total: 0,
                random_body_memory_accesses_per_source_instruction: None,
            };
            for fragment in fragments {
                let roles = fragment
                    .get("instruction_roles")
                    .and_then(Value::as_array)
                    .and_then(|harts| harts.get(hart_id))
                    .and_then(Value::as_array);
                let Some(roles) = roles else { continue };
                let start = fragment
                    .get("start_ordinals")
                    .and_then(Value::as_array)
                    .and_then(|harts| harts.get(hart_id))
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize;
                for (local, role) in roles.iter().enumerate() {
                    let role = role.as_str().unwrap_or("UNKNOWN");
                    let global = start.saturating_add(local);
                    expected_sites.insert((hart_id, global));
                    let (row_count, machine_count) = linked_by_site
                        .get(&(hart_id, global))
                        .copied()
                        .unwrap_or_default();
                    if row_count == 1 && machine_count != 0 {
                        counts.linked_source_sites += 1;
                    } else {
                        counts.unlinked_source_sites += 1;
                    }
                    if row_count > 1 {
                        counts.duplicate_linked_source_sites += row_count - 1;
                    }
                    counts.source_instructions += 1;
                    counts.linked_machine_instructions += machine_count;
                    match role {
                        "RANDOM_BODY" => {
                            counts.random_body_source_instructions += 1;
                            counts.random_body_machine_instructions += machine_count;
                        }
                        "REQUIRED_STEP" => {
                            counts.required_step_source_instructions += 1;
                            counts.required_step_machine_instructions += machine_count;
                        }
                        _ => {
                            counts.other_role_source_instructions += 1;
                            counts.other_role_machine_instructions += machine_count;
                        }
                    }
                }
                for access in fragment
                    .get("accesses")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter(|access| access.get("hart_id").and_then(Value::as_u64) == Some(hart_id as u64))
                {
                    let width = access.get("width_bytes").and_then(Value::as_u64).unwrap_or(0);
                    counts.exact_memory_access_count += 1;
                    counts.exact_memory_bytes = counts.exact_memory_bytes.saturating_add(width);
                    let local = access
                        .get("traceable_ordinal")
                        .and_then(Value::as_u64)
                        .and_then(|ordinal| usize::try_from(ordinal).ok());
                    let role = local
                        .and_then(|ordinal| roles.get(ordinal))
                        .and_then(Value::as_str)
                        .unwrap_or("UNKNOWN");
                    match role {
                        "RANDOM_BODY" => {
                            counts.random_body_memory_access_count += 1;
                            counts.random_body_exact_memory_bytes = counts
                                .random_body_exact_memory_bytes
                                .saturating_add(width);
                        }
                        "REQUIRED_STEP" => {
                            counts.required_step_memory_access_count += 1;
                            counts.required_step_exact_memory_bytes = counts
                                .required_step_exact_memory_bytes
                                .saturating_add(width);
                        }
                        _ => {}
                    }
                    if access.get("write").and_then(Value::as_bool) == Some(true) {
                        counts.exact_memory_write_count += 1;
                    } else {
                        counts.exact_memory_read_count += 1;
                    }
                }
                for access in fragment
                    .get("dynamic_accesses")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter(|access| access.get("hart_id").and_then(Value::as_u64) == Some(hart_id as u64))
                {
                    counts.dynamic_memory_access_count += 1;
                    let width = access.get("width_bytes").and_then(Value::as_u64).unwrap_or(0);
                    counts.dynamic_memory_access_width_sum_bytes = counts
                        .dynamic_memory_access_width_sum_bytes
                        .saturating_add(width);
                    let local = access
                        .get("traceable_ordinal")
                        .and_then(Value::as_u64)
                        .and_then(|ordinal| usize::try_from(ordinal).ok());
                    let role = local
                        .and_then(|ordinal| roles.get(ordinal))
                        .and_then(Value::as_str)
                        .unwrap_or("UNKNOWN");
                    match role {
                        "RANDOM_BODY" => {
                            counts.random_body_dynamic_memory_access_count += 1;
                            counts.random_body_dynamic_memory_access_width_sum_bytes = counts
                                .random_body_dynamic_memory_access_width_sum_bytes
                                .saturating_add(width);
                        }
                        "REQUIRED_STEP" => {
                            counts.required_step_dynamic_memory_access_count += 1;
                            counts.required_step_dynamic_memory_access_width_sum_bytes = counts
                                .required_step_dynamic_memory_access_width_sum_bytes
                                .saturating_add(width);
                        }
                        _ => counts.other_role_dynamic_memory_access_count += 1,
                    }
                }
            }
            counts.random_body_memory_access_total = counts
                .random_body_memory_access_count
                .saturating_add(counts.random_body_dynamic_memory_access_count);
            if counts.random_body_source_instructions != 0 {
                counts.random_body_memory_accesses_per_source_instruction = Some(
                    counts.random_body_memory_access_total as f64
                        / counts.random_body_source_instructions as f64,
                );
            }
            counts
        })
        .collect::<Vec<_>>();
    for ((hart_id, source_ordinal), (row_count, machine_count)) in linked_by_site {
        if hart_id >= hart_count || !expected_sites.contains(&(hart_id, source_ordinal)) {
            let unexpected = row_count.max(usize::from(machine_count != 0));
            if let Some(counts) = result.get_mut(hart_id) {
                counts.unexpected_linked_source_sites = counts
                    .unexpected_linked_source_sites
                    .saturating_add(unexpected);
            } else if let Some(counts) = result.first_mut() {
                counts.unexpected_linked_source_sites = counts
                    .unexpected_linked_source_sites
                    .saturating_add(unexpected);
            }
        }
    }
    if let Some(counts) = result.first_mut() {
        counts.malformed_linked_source_sites = counts
            .malformed_linked_source_sites
            .saturating_add(malformed_linked_rows);
    }
    for counts in &mut result {
        counts.malformed_machine_sites = malformed_machine_sites_by_hart
            .get(&counts.hart_id)
            .copied()
            .unwrap_or(0);
        counts.duplicate_machine_pcs = duplicate_machine_pcs_by_hart
            .get(&counts.hart_id)
            .copied()
            .unwrap_or(0);
    }
    result
}

fn static_coverage_snapshot(coverage: &Value) -> Value {
    let Some(object) = coverage.as_object() else {
        return Value::Null;
    };
    let keys = [
        "focused_variant",
        "supported_variant_count",
        "supported_scenarios",
        "enabled_variant_count",
        "enabled_scenarios",
        "generated_instance_count",
        "generated_variants",
        "supported_but_not_in_this_program",
        "enabled_but_not_in_this_program",
        "supported_catalog_mnemonic_count",
        "eligible_random_alu_slot_mnemonic_count",
        "eligible_random_amo_slot_mnemonic_count",
        "eligible_random_memory_slot_mnemonic_count",
        "eligible_random_fp_slot_mnemonic_count",
        "eligible_random_vector_slot_mnemonic_count",
        "instruction_catalog_repository",
        "instruction_catalog_branch",
        "instruction_catalog_commit",
        "emitted_supported_mnemonic_count",
        "emitted_unsupported_mnemonic_count",
        "supported_not_emitted_mnemonic_count",
        "emitted_uncatalogued_mnemonic_count",
        "supported_policy_status_counts",
        "emitted_mnemonics",
        "target_slot_coverage",
        "dataflow_role_coverage",
        "dataflow_relation_coverage",
        "instruction_costs",
        "coverage_lifecycle",
        "interaction_coverage_evidence",
    ];
    let mut snapshot = serde_json::Map::new();
    for key in keys {
        if let Some(value) = object.get(key) {
            snapshot.insert(key.to_string(), value.clone());
        }
    }
    if let Some(instance_count) = object.get("generated_instance_count").and_then(Value::as_u64) {
        snapshot.insert(
            "emitted_instance_count".into(),
            Value::Number(serde_json::Number::from(instance_count)),
        );
    }
    if let Some(instructions) = object.get("emitted_mnemonics").and_then(Value::as_array) {
        let randomized = instructions
            .iter()
            .filter(|instruction| {
                instruction
                    .get("randomized_body_source_count")
                    .and_then(Value::as_u64)
                    .is_some_and(|count| count != 0)
            })
            .collect::<Vec<_>>();
        snapshot.insert(
            "randomized_body_mnemonic_count".into(),
            Value::Number(serde_json::Number::from(randomized.len() as u64)),
        );
        if let Some(occurrences) = randomized.iter().try_fold(0u64, |sum, instruction| {
            sum.checked_add(
                instruction
                    .get("randomized_body_source_count")
                    .and_then(Value::as_u64)?,
            )
        }) {
            snapshot.insert(
                "randomized_body_source_occurrences".into(),
                Value::Number(serde_json::Number::from(occurrences)),
            );
        }
    }
    Value::Object(snapshot)
}

fn coverage_target_identity(request: Option<&Value>) -> Option<Value> {
    // `--fragment-coverage-slot` is an exact request focus, not a call to the
    // rotating coverage scheduler. Persist that focus tuple instead of
    // expecting scheduler-only fields that this generation path never emits.
    let request = request?.as_object()?;
    let selectors = [
        "focus_variant",
        "focus_alu_opcode",
        "focus_amo_opcode",
        "focus_memory_opcode",
        "focus_fp_opcode",
        "focus_vector_opcode",
        "focus_branch_opcode",
        "focus_dataflow_relation",
    ];
    let mut identity = serde_json::Map::new();
    for key in selectors {
        if let Some(value) = request.get(key).filter(|value| !value.is_null()) {
            identity.insert(key.to_string(), value.clone());
        }
    }
    if identity.is_empty() {
        return None;
    }
    identity.insert(
        "fragment_request_seed".into(),
        Value::Number(serde_json::Number::from(request.get("seed")?.as_u64()?)),
    );
    Some(Value::Object(identity))
}

fn compare_static_coverage(randomized: Option<&Value>, fixed_off: Option<&Value>) -> Value {
    let numeric_delta = |key: &str| {
        randomized
            .and_then(|value| value.get(key))
            .and_then(Value::as_u64)
            .zip(
                fixed_off
                    .and_then(|value| value.get(key))
                    .and_then(Value::as_u64),
            )
            .map(|(randomized, fixed)| signed_u64_delta(randomized, fixed))
    };
    serde_json::json!({
        "status": if randomized.is_some() && fixed_off.is_some() { "available" } else { "incomplete" },
        "evidence_stage": "static_generation_only",
        "dynamic_execution_performed": false,
        "randomized_minus_fixed_off": {
            "randomized_body_mnemonic_count": numeric_delta("randomized_body_mnemonic_count"),
            "randomized_body_source_occurrences": numeric_delta("randomized_body_source_occurrences"),
            "emitted_supported_mnemonic_count": numeric_delta("emitted_supported_mnemonic_count"),
            "emitted_instance_count": numeric_delta("emitted_instance_count"),
        },
        "randomized": randomized.cloned(),
        "fixed_off": fixed_off.cloned(),
    })
}

fn normalized_requests_match(
    randomized: Option<&Value>,
    fixed_off: Option<&Value>,
    body_budget: u64,
) -> bool {
    let (Some(randomized), Some(fixed_off)) = (randomized, fixed_off) else {
        return false;
    };
    let mut randomized = randomized.clone();
    let mut fixed_off = fixed_off.clone();
    let exact_budget = |request: &Value| {
        request.pointer("/body_length_range/min").and_then(Value::as_u64)
            == Some(body_budget)
            && request.pointer("/body_length_range/max").and_then(Value::as_u64)
                == Some(body_budget)
    };
    if !exact_budget(&randomized) || !exact_budget(&fixed_off) {
        return false;
    }
    let (Some(randomized_fields), Some(fixed_fields)) =
        (randomized.as_object_mut(), fixed_off.as_object_mut())
    else {
        return false;
    };
    if randomized_fields.get("randomization").and_then(Value::as_str) != Some("on")
        || fixed_fields.get("randomization").and_then(Value::as_str) != Some("off")
    {
        return false;
    }
    randomized_fields.insert("randomization".into(), Value::String("normalized".into()));
    fixed_fields.insert("randomization".into(), Value::String("normalized".into()));
    randomized == fixed_off
}

fn requested_body_budget_matches(request: Option<&Value>, body_budget: u64) -> bool {
    let Some(request) = request else { return false };
    request.pointer("/body_length_range/min").and_then(Value::as_u64) == Some(body_budget)
        && request.pointer("/body_length_range/max").and_then(Value::as_u64)
            == Some(body_budget)
}

fn path_from_summary(summary: &Value, pointer: &str, run_dir: &Path) -> Option<PathBuf> {
    let value = summary.pointer(pointer)?.as_str()?;
    let path = PathBuf::from(value);
    Some(if path.is_absolute() { path } else { run_dir.join(path) })
}

fn read_json_value(path: &Path) -> Option<Value> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

fn fingerprint_known_artifacts(run_dir: &Path, summary: Option<&Value>) -> Vec<ArtifactFingerprint> {
    let mut paths = [
        "generation_summary.json",
        "fragment_coverage.json",
        "failure_context.json",
        "fragment_plan.json",
        "final_manifest.json",
        "generation_bundle.json",
        "program.S",
        "program.elf",
    ]
    .into_iter()
    .map(|name| run_dir.join(name))
    .collect::<Vec<_>>();
    if let Some(summary) = summary {
        for key in [
            "testcase_json",
            "fragment_plan_json",
            "fragment_schedule_json",
            "final_manifest_json",
            "input_instructions_asm",
            "asm",
            "preprocessed_asm",
            "object_file",
            "executable_file",
            "disassembly_file",
            "hart_sources_json",
            "generation_bundle_json",
        ] {
            if let Some(path) = path_from_summary(summary, &format!("/paths/{key}"), run_dir) {
                paths.push(path);
            }
        }
    }
    paths.sort();
    paths.dedup();
    paths.into_iter().filter_map(|path| fingerprint_file(&path)).collect()
}

fn fingerprint_file(path: &Path) -> Option<ArtifactFingerprint> {
    let bytes = fs::read(path).ok()?;
    Some(ArtifactFingerprint {
        path: path.to_path_buf(),
        size_bytes: bytes.len() as u64,
        fingerprint_algorithm: "fnv1a64",
        fingerprint: format!("fnv1a64:{:016x}", stable_fnv1a64(&bytes)),
    })
}

fn stable_fnv1a64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x100000001b3;
    bytes.iter().fold(OFFSET_BASIS, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(PRIME)
    })
}

fn persist_report(path: &Path, report: &PairedBudgetComparisonReport) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(report)
        .map_err(|error| CliError::new(format!("serialize paired comparison report: {error}")))?;
    let mut temporary_path = path.as_os_str().to_os_string();
    temporary_path.push(format!(".tmp-{}", std::process::id()));
    let temporary_path = PathBuf::from(temporary_path);
    fs::write(&temporary_path, bytes).map_err(|error| {
        CliError::new(format!(
            "write paired comparison report {}: {error}",
            temporary_path.display()
        ))
    })?;
    if let Err(error) = fs::rename(&temporary_path, path) {
        let _ = fs::remove_file(&temporary_path);
        return Err(CliError::new(format!(
            "atomically publish paired comparison report {}: {error}",
            path.display()
        )));
    }
    Ok(())
}
