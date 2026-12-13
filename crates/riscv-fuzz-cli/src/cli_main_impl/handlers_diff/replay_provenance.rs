use std::{fs, path::{Path, PathBuf}};

use riscv_fuzz_diff::{ReplayArtifactIdentity, ReplayExecutionBinding};
use riscv_fuzz_testcase_engine::testcase::GeneratedTestCase;
use serde::Serialize;
use serde_json::Value;

#[derive(Debug, Serialize)]
struct ReplayInputProvenance {
    schema_version: u32,
    report_type: &'static str,
    identity_scope: &'static str,
    source_testcase: ReplaySourceFile,
    archived_testcase: ReplaySourceFile,
    semantic_testcase_fingerprint: FileIdentity,
    testcase: ReplayTestcaseShape,
    source_generation_bundle: Option<ReplaySourceBundle>,
    /// Directly compares the bytes supplied to replay with the testcase
    /// artifact identity declared by the sibling generation bundle.
    generation_bundle_testcase_link: ReplayBundleTestcaseLink,
    /// Rechecks the zero-randomization baseline written at generation time.
    /// Missing manifests are retained as legacy-unknown provenance and never
    /// interpreted as a confirmed baseline.
    zero_randomization_baseline: ReplayZeroRandomizationBaseline,
}

#[derive(Debug, Serialize)]
struct ReplaySourceFile {
    supplied_path: PathBuf,
    canonical_path: Option<PathBuf>,
    identity: FileIdentity,
}

#[derive(Debug, Serialize)]
struct ReplaySourceBundle {
    path: PathBuf,
    canonical_path: Option<PathBuf>,
    identity: FileIdentity,
    archived_path: PathBuf,
    archived_identity: FileIdentity,
    archive_identity_status: &'static str,
    parse_status: &'static str,
    parse_error: Option<String>,
    artifact_path_base_status: &'static str,
    artifact_claims: Vec<BundleArtifactClaim>,
    mismatched_claim_count: usize,
    unavailable_claim_count: usize,
    archived_artifact_count: usize,
    archive_failure_count: usize,
}

#[derive(Debug, Serialize)]
struct BundleArtifactClaim {
    json_pointer: String,
    declared_path: Option<String>,
    declared_path_base: Option<String>,
    resolved_path: Option<PathBuf>,
    status: &'static str,
    declared_size_bytes: Option<u64>,
    observed_size_bytes: Option<u64>,
    declared_fingerprint_algorithm: Option<String>,
    declared_fingerprint: Option<String>,
    observed_fingerprint: Option<String>,
    archive_status: &'static str,
    archived_path: Option<PathBuf>,
    archived_identity: Option<FileIdentity>,
    archive_error: Option<String>,
}

#[derive(Debug, Serialize)]
struct ReplayBundleTestcaseLink {
    status: &'static str,
    bundle_artifact_pointer: &'static str,
    source_testcase_size_bytes: u64,
    source_testcase_fingerprint_algorithm: &'static str,
    source_testcase_fingerprint: String,
    bundle_declared_size_bytes: Option<u64>,
    bundle_declared_fingerprint_algorithm: Option<String>,
    bundle_declared_fingerprint: Option<String>,
    referenced_artifact_status: Option<String>,
    unavailable_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct FileIdentity {
    size_bytes: u64,
    fingerprint_algorithm: &'static str,
    fingerprint: String,
}

#[derive(Debug, Serialize)]
struct ReplayTestcaseShape {
    seed: Option<u64>,
    hart_ids: Vec<u32>,
    has_multihart_sequence_plan: bool,
    has_fragment_contract: bool,
}

#[derive(Debug, Serialize)]
struct ReplayZeroRandomizationBaseline {
    status: &'static str,
    manifest: Option<ReplaySourceFile>,
    manifest_error: Option<String>,
    declared_status: Option<String>,
    baseline_id: Option<Value>,
    generation_bundle_link: ReplayBaselineBundleLink,
    profile_status: &'static str,
    randomization_off_status: &'static str,
    random_body_zero_status: &'static str,
    artifact_checks: Vec<ReplayBaselineArtifactCheck>,
}

#[derive(Debug, Clone, Copy)]
enum BundleArtifactPathMode {
    /// Schema <= 5 wrote process-relative PathBufs. Keep its historical
    /// current-directory-first lookup for replay compatibility.
    LegacyWorkingDirectory,
    /// Schema 6 pins a base independently for every artifact reference.
    PerReferenceV1,
    /// A newer/unknown path-base contract is not guessed.
    Unsupported,
}

#[derive(Debug, Serialize)]
struct ReplayBaselineBundleLink {
    status: &'static str,
    bundle_artifact_pointer: &'static str,
    declared_size_bytes: Option<u64>,
    declared_fingerprint_algorithm: Option<String>,
    declared_fingerprint: Option<String>,
    baseline_size_bytes: Option<u64>,
    baseline_fingerprint: Option<String>,
    unavailable_reason: Option<String>,
}

#[derive(Debug, Serialize)]
struct ReplayBaselineArtifactCheck {
    artifact: &'static str,
    status: &'static str,
    declared_path: Option<String>,
    resolved_path: Option<PathBuf>,
    declared_identity: Option<FileIdentity>,
    observed_identity: Option<FileIdentity>,
    generation_bundle_status: &'static str,
    generation_bundle_pointers: Vec<String>,
    unavailable_reason: Option<String>,
}

/// Persist the exact replay input before the runner can create pass artifacts.
/// The archived bytes and their identity make a replay run independent of the
/// caller retaining the original testcase path. If a sibling generation
/// bundle exists, its exact bytes are archived too, and its declared file
/// identities are compared with the files currently reachable from that
/// bundle. Multi-hart replay fails closed unless its provider, profile,
/// fragment-plan and final-manifest identities match the archived testcase.
pub(super) fn persist(
    run_dir: &Path,
    testcase_path: &Path,
    testcase_bytes: &[u8],
    testcase: &GeneratedTestCase,
) -> Result<Option<ReplayExecutionBinding>, String> {
    let archive_dir = run_dir.join("replay_input");
    fs::create_dir_all(&archive_dir)
        .map_err(|error| format!("create {}: {error}", archive_dir.display()))?;
    let archive_path = archive_dir.join("testcase.json");
    fs::write(&archive_path, testcase_bytes)
        .map_err(|error| format!("write {}: {error}", archive_path.display()))?;

    let semantic_bytes = serde_json::to_vec(testcase)
        .map_err(|error| format!("serialize replay testcase identity: {error}"))?;
    let source_generation_bundle = testcase_path
        .parent()
        .map(|parent| parent.join("generation_bundle.json"))
        .filter(|path| path.is_file())
        .map(|path| read_generation_bundle(&path, &archive_dir.join("generation_bundle.json")))
        .transpose()?;
    let generation_bundle_testcase_link =
        testcase_bundle_link(source_generation_bundle.as_ref(), testcase_bytes);
    let zero_randomization_baseline = verify_zero_randomization_baseline(
        testcase_path,
        testcase,
        source_generation_bundle.as_ref(),
    );

    let report = ReplayInputProvenance {
        schema_version: 6,
        report_type: "replay_input_provenance",
        identity_scope: "FNV-1a-64 identifies exact bytes for accidental-change detection; it is not a cryptographic integrity guarantee",
        source_testcase: ReplaySourceFile {
            supplied_path: testcase_path.to_path_buf(),
            canonical_path: fs::canonicalize(testcase_path).ok(),
            identity: file_identity(testcase_bytes),
        },
        archived_testcase: ReplaySourceFile {
            supplied_path: archive_path.clone(),
            canonical_path: fs::canonicalize(&archive_path).ok(),
            identity: file_identity(testcase_bytes),
        },
        semantic_testcase_fingerprint: file_identity(&semantic_bytes),
        testcase: ReplayTestcaseShape {
            seed: testcase.config.seed,
            hart_ids: testcase.harts.iter().map(|hart| hart.hart_id).collect(),
            has_multihart_sequence_plan: testcase.multihart_sequence_plan.is_some(),
            has_fragment_contract: testcase
                .multihart_sequence_plan
                .as_ref()
                .and_then(|plan| plan.fragment_contract())
                .is_some(),
        },
        source_generation_bundle,
        generation_bundle_testcase_link,
        zero_randomization_baseline,
    };
    let report_path = archive_dir.join("replay_input_provenance.json");
    let report_bytes = serde_json::to_vec_pretty(&report)
        .map_err(|error| format!("serialize {}: {error}", report_path.display()))?;
    fs::write(&report_path, report_bytes)
        .map_err(|error| format!("write {}: {error}", report_path.display()))?;

    if !testcase.config.is_multihart() {
        return Ok(None);
    }
    let bundle = report.source_generation_bundle.as_ref().ok_or_else(|| {
        "multi-hart replay requires the sibling generation_bundle.json; the archived testcase alone does not pin its profile/provider identity".to_owned()
    })?;
    build_execution_binding(bundle, testcase_path, testcase_bytes, testcase).map(Some)
}

fn build_execution_binding(
    source_bundle: &ReplaySourceBundle,
    testcase_path: &Path,
    testcase_bytes: &[u8],
    testcase: &GeneratedTestCase,
) -> Result<ReplayExecutionBinding, String> {
    if source_bundle.parse_status != "parsed" {
        return Err(format!(
            "multi-hart replay generation bundle {} is not valid JSON: {}",
            source_bundle.path.display(),
            source_bundle.parse_error.as_deref().unwrap_or("unknown parse error")
        ));
    }
    let bundle_bytes = fs::read(&source_bundle.archived_path).map_err(|error| {
        format!(
            "read archived generation bundle {}: {error}",
            source_bundle.archived_path.display()
        )
    })?;
    let bundle: Value = serde_json::from_slice(&bundle_bytes).map_err(|error| {
        format!(
            "parse archived generation bundle {}: {error}",
            source_bundle.archived_path.display()
        )
    })?;
    let schema_version = bundle
        .get("schema_version")
        .and_then(Value::as_u64)
        .unwrap_or_default();
    // Schemas 4/5 use legacy path resolution; schemas 6/7 use explicit
    // per-reference path bases. Schema 7 adds source/input/RNG provenance
    // while retaining the schema-6 replay identity requirements.
    if bundle.get("report_type").and_then(Value::as_str) != Some("generation_bundle_index")
        || !(4..=7).contains(&schema_version)
    {
        return Err(format!(
            "multi-hart replay requires a supported generation_bundle_index schema 4 through 7 with required provider identities (found schema {schema_version})"
        ));
    }

    let provider_ids = bundle
        .get("required_provider_ids")
        .and_then(Value::as_array)
        .ok_or_else(|| "generation bundle omits required_provider_ids".to_owned())?
        .iter()
        .map(|value| {
            value
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| "generation bundle has a non-string required provider ID".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    if provider_ids.is_empty()
        || provider_ids.iter().any(String::is_empty)
        || provider_ids.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(
            "generation bundle required_provider_ids must be nonempty, sorted, and unique"
                .to_owned(),
        );
    }
    let testcase_provider_ids = testcase.impl_refs();
    if provider_ids != testcase_provider_ids {
        return Err(format!(
            "generation bundle provider identity {:?} does not match testcase provider identity {:?}",
            provider_ids, testcase_provider_ids
        ));
    }
    let testcase_claim = source_bundle
        .artifact_claims
        .iter()
        .find(|claim| claim.json_pointer == "/artifacts/testcase_json")
        .ok_or_else(|| "generation bundle omits its testcase_json artifact identity".to_owned())?;
    if testcase_claim.status != "MATCH" || testcase_claim.archive_status != "MATCH" {
        return Err(format!(
            "generation bundle testcase_json does not match the replay input (source={}, archive={})",
            testcase_claim.status, testcase_claim.archive_status
        ));
    }
    let expected_harts = u64::try_from(testcase.harts.len())
        .map_err(|_| "testcase hart count does not fit the bundle schema".to_owned())?;
    let expected_isa = serde_json::to_value(testcase.config.isa_base)
        .map_err(|error| format!("serialize replay ISA identity: {error}"))?;
    if bundle.get("hart_count").and_then(Value::as_u64) != Some(expected_harts)
        || bundle.get("isa_base") != Some(&expected_isa)
    {
        return Err("generation bundle hart/ISA profile does not match the replay testcase".to_owned());
    }
    let profile = bundle
        .get("profile")
        .filter(|profile| profile.get("status").and_then(Value::as_str) == Some("available"))
        .ok_or_else(|| "generation bundle has no available effective profile".to_owned())?;
    let profile_value = profile
        .get("value")
        .filter(|value| value.is_object())
        .ok_or_else(|| "generation bundle effective profile has no value".to_owned())?;
    let expected_config = serde_json::to_value(&testcase.config)
        .map_err(|error| format!("serialize replay testcase profile: {error}"))?;
    if profile_value.get("testcase_config") != Some(&expected_config) {
        return Err(
            "archived generation profile testcase_config does not exactly match replay testcase.config"
                .to_owned(),
        );
    }

    let testcase_archive_path = source_bundle
        .archived_path
        .parent()
        .unwrap_or(Path::new("."))
        .join("testcase.json");
    let archived_testcase_bytes = fs::read(&testcase_archive_path).map_err(|error| {
        format!(
            "read archived replay testcase {}: {error}",
            testcase_archive_path.display()
        )
    })?;
    let testcase_identity = archived_file_identity(&testcase_archive_path, &archived_testcase_bytes);
    if testcase_identity.size_bytes != testcase_bytes.len() as u64
        || testcase_identity.fingerprint != file_identity(testcase_bytes).fingerprint
    {
        return Err(format!(
            "archived replay testcase identity does not match source {}",
            testcase_path.display()
        ));
    }
    let bundle_identity = archived_file_identity(&source_bundle.archived_path, &bundle_bytes);
    let (fragment_plan_identity, fragment_plan) =
        required_archived_json_artifact(source_bundle, "/artifacts/fragment_plan")?;
    let (final_manifest_identity, final_manifest) =
        required_archived_json_artifact(source_bundle, "/artifacts/final_manifest")?;
    let bundle_core_id = bundle
        .get("core_id")
        .and_then(Value::as_str)
        .ok_or_else(|| "generation bundle omits its required core_id".to_owned())?;
    let fragment_plan_schema = fragment_plan
        .get("schema_version")
        .and_then(Value::as_u64)
        .unwrap_or_default();
    let final_manifest_schema = final_manifest
        .get("schema_version")
        .and_then(Value::as_u64)
        .unwrap_or_default();
    if fragment_plan.get("report_type").and_then(Value::as_str) != Some("fragment_plan")
        || fragment_plan_schema != 1
        || fragment_plan.get("core_id").and_then(Value::as_str) != Some(bundle_core_id)
        || fragment_plan.get("isa_base") != bundle.get("isa_base")
        || fragment_plan.get("testcase_config") != Some(&expected_config)
        || final_manifest.get("report_type").and_then(Value::as_str)
            != Some("final_linked_manifest")
        || !(1..=6).contains(&final_manifest_schema)
        || final_manifest.get("core_id").and_then(Value::as_str) != Some(bundle_core_id)
        || final_manifest.get("isa_base") != bundle.get("isa_base")
        || final_manifest.get("seed")
            != Some(
                &serde_json::to_value(testcase.config.seed)
                    .map_err(|error| format!("serialize replay seed identity: {error}"))?,
            )
    {
        return Err(
            "archived fragment plan or final ELF manifest has an unsupported schema or does not match the bundle/testcase identity"
                .to_owned(),
        );
    }
    let embedded_plan = testcase
        .multihart_sequence_plan
        .as_ref()
        .and_then(|plan| plan.fragment_contract())
        .ok_or_else(|| "multi-hart replay testcase has no sealed fragment plan".to_owned())?;
    let embedded_plan_value = serde_json::to_value(embedded_plan)
        .map_err(|error| format!("serialize replay fragment plan: {error}"))?;
    if fragment_plan.get("plan") != Some(&embedded_plan_value) {
        return Err(
            "archived fragment_plan.json does not exactly match the plan embedded in the replay testcase"
                .to_owned(),
        );
    }

    Ok(ReplayExecutionBinding {
        required_provider_ids: provider_ids,
        generation_profile: profile.clone(),
        generation_bundle: bundle,
        fragment_plan,
        final_manifest,
        testcase_identity,
        generation_bundle_identity: bundle_identity,
        fragment_plan_identity,
        final_manifest_identity,
    })
}

fn required_archived_json_artifact(
    source_bundle: &ReplaySourceBundle,
    json_pointer: &str,
) -> Result<(ReplayArtifactIdentity, Value), String> {
    let claim = source_bundle
        .artifact_claims
        .iter()
        .find(|claim| claim.json_pointer == json_pointer)
        .ok_or_else(|| format!("generation bundle omits required artifact {json_pointer}"))?;
    if claim.status != "MATCH" || claim.archive_status != "MATCH" {
        return Err(format!(
            "required generation artifact {json_pointer} is missing or mismatched (source={}, archive={})",
            claim.status, claim.archive_status
        ));
    }
    let path = claim
        .archived_path
        .clone()
        .ok_or_else(|| format!("required generation artifact {json_pointer} has no archived path"))?;
    let bytes = fs::read(&path)
        .map_err(|error| format!("read archived generation artifact {}: {error}", path.display()))?;
    let observed = file_identity(&bytes);
    let expected = claim
        .archived_identity
        .as_ref()
        .ok_or_else(|| format!("required generation artifact {json_pointer} has no archived identity"))?;
    if observed.size_bytes != expected.size_bytes
        || observed.fingerprint_algorithm != expected.fingerprint_algorithm
        || observed.fingerprint != expected.fingerprint
    {
        return Err(format!(
            "archived generation artifact {json_pointer} changed after copy: {}",
            path.display()
        ));
    }
    let value = serde_json::from_slice(&bytes).map_err(|error| {
        format!("required generation artifact {json_pointer} is not valid JSON: {error}")
    })?;
    Ok((replay_artifact_identity(path, &observed), value))
}

fn archived_file_identity(path: &Path, bytes: &[u8]) -> ReplayArtifactIdentity {
    replay_artifact_identity(path.to_path_buf(), &file_identity(bytes))
}

fn replay_artifact_identity(path: PathBuf, identity: &FileIdentity) -> ReplayArtifactIdentity {
    ReplayArtifactIdentity {
        archived_path: path,
        size_bytes: identity.size_bytes,
        fingerprint_algorithm: identity.fingerprint_algorithm.to_owned(),
        fingerprint: identity.fingerprint.clone(),
    }
}

fn testcase_bundle_link(
    bundle: Option<&ReplaySourceBundle>,
    testcase_bytes: &[u8],
) -> ReplayBundleTestcaseLink {
    const POINTER: &str = "/artifacts/testcase_json";
    let source_identity = file_identity(testcase_bytes);
    let unavailable = |reason: String| ReplayBundleTestcaseLink {
        status: "UNAVAILABLE",
        bundle_artifact_pointer: POINTER,
        source_testcase_size_bytes: source_identity.size_bytes,
        source_testcase_fingerprint_algorithm: source_identity.fingerprint_algorithm,
        source_testcase_fingerprint: source_identity.fingerprint.clone(),
        bundle_declared_size_bytes: None,
        bundle_declared_fingerprint_algorithm: None,
        bundle_declared_fingerprint: None,
        referenced_artifact_status: None,
        unavailable_reason: Some(reason),
    };
    let Some(bundle) = bundle else {
        return unavailable("no sibling generation bundle was archived".to_owned());
    };
    let Some(claim) = bundle
        .artifact_claims
        .iter()
        .find(|claim| claim.json_pointer == POINTER)
    else {
        return unavailable(
            "the generation bundle does not declare an artifacts.testcase_json identity".to_owned(),
        );
    };
    let (Some(bundle_size), Some(bundle_algorithm), Some(bundle_fingerprint)) = (
        claim.declared_size_bytes,
        claim.declared_fingerprint_algorithm.clone(),
        claim.declared_fingerprint.clone(),
    ) else {
        return unavailable(
            "the testcase artifact reference has no complete supported file identity".to_owned(),
        );
    };
    if bundle_algorithm != source_identity.fingerprint_algorithm {
        return ReplayBundleTestcaseLink {
            status: "UNAVAILABLE",
            bundle_artifact_pointer: POINTER,
            source_testcase_size_bytes: source_identity.size_bytes,
            source_testcase_fingerprint_algorithm: source_identity.fingerprint_algorithm,
            source_testcase_fingerprint: source_identity.fingerprint.clone(),
            bundle_declared_size_bytes: Some(bundle_size),
            bundle_declared_fingerprint_algorithm: Some(bundle_algorithm),
            bundle_declared_fingerprint: Some(bundle_fingerprint),
            referenced_artifact_status: Some(claim.status.to_owned()),
            unavailable_reason: Some("the bundle testcase identity uses an unsupported fingerprint algorithm".to_owned()),
        };
    }
    let matches = bundle_size == source_identity.size_bytes
        && bundle_fingerprint == source_identity.fingerprint;
    ReplayBundleTestcaseLink {
        status: if matches {
            "DECLARED_MATCH"
        } else {
            "DECLARED_MISMATCH"
        },
        bundle_artifact_pointer: POINTER,
        source_testcase_size_bytes: source_identity.size_bytes,
        source_testcase_fingerprint_algorithm: source_identity.fingerprint_algorithm,
        source_testcase_fingerprint: source_identity.fingerprint.clone(),
        bundle_declared_size_bytes: Some(bundle_size),
        bundle_declared_fingerprint_algorithm: Some(bundle_algorithm),
        bundle_declared_fingerprint: Some(bundle_fingerprint),
        referenced_artifact_status: Some(claim.status.to_owned()),
        unavailable_reason: None,
    }
}

fn verify_zero_randomization_baseline(
    testcase_path: &Path,
    testcase: &GeneratedTestCase,
    source_bundle: Option<&ReplaySourceBundle>,
) -> ReplayZeroRandomizationBaseline {
    let path = testcase_path
        .parent()
        .unwrap_or(Path::new("."))
        .join("zero_randomization_baseline.json");
    if !path.is_file() {
        return ReplayZeroRandomizationBaseline {
            status: "LEGACY_UNKNOWN",
            manifest: None,
            manifest_error: Some("no sibling zero_randomization_baseline.json exists; legacy provenance is unknown, not a confirmed baseline".to_owned()),
            declared_status: None,
            baseline_id: None,
            generation_bundle_link: unavailable_baseline_bundle_link(
                "zero-randomization baseline manifest is absent",
                None,
            ),
            profile_status: "UNKNOWN",
            randomization_off_status: "UNKNOWN",
            random_body_zero_status: "UNKNOWN",
            artifact_checks: Vec::new(),
        };
    }

    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) => {
            return ReplayZeroRandomizationBaseline {
                status: "UNAVAILABLE",
                manifest: None,
                manifest_error: Some(format!("read {}: {error}", path.display())),
                declared_status: None,
                baseline_id: None,
                generation_bundle_link: unavailable_baseline_bundle_link(
                    "baseline manifest bytes could not be read",
                    None,
                ),
                profile_status: "UNKNOWN",
                randomization_off_status: "UNKNOWN",
                random_body_zero_status: "UNKNOWN",
                artifact_checks: Vec::new(),
            };
        }
    };
    let manifest_identity = file_identity(&bytes);
    let manifest_file = ReplaySourceFile {
        supplied_path: path.clone(),
        canonical_path: fs::canonicalize(&path).ok(),
        identity: manifest_identity.clone(),
    };
    let baseline: Value = match serde_json::from_slice(&bytes) {
        Ok(value) => value,
        Err(error) => {
            return ReplayZeroRandomizationBaseline {
                status: "INVALID",
                manifest: Some(manifest_file),
                manifest_error: Some(format!("parse {}: {error}", path.display())),
                declared_status: None,
                baseline_id: None,
                generation_bundle_link: unavailable_baseline_bundle_link(
                    "baseline manifest is not valid JSON",
                    Some(&manifest_identity),
                ),
                profile_status: "UNAVAILABLE",
                randomization_off_status: "UNAVAILABLE",
                random_body_zero_status: "UNAVAILABLE",
                artifact_checks: Vec::new(),
            };
        }
    };

    let declared_status = baseline
        .get("status")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let baseline_id = baseline.get("baseline_id").cloned();
    let baseline_schema_version = baseline
        .get("schema_version")
        .and_then(Value::as_u64)
        .unwrap_or_default();
    let path_base_v1 = baseline
        .get("artifact_path_base_version")
        .and_then(Value::as_str)
        == Some("per_reference_v1");
    let schema_valid = baseline.get("report_type").and_then(Value::as_str)
        == Some("zero_randomization_baseline_artifact_manifest")
        && (baseline_schema_version == 1
            || (baseline_schema_version == 2 && path_base_v1));

    let expected_profile = serde_json::to_value(&testcase.config).ok();
    let testcase_profile = available_evidence_value(&baseline, "testcase_profile");
    let profile_matches = schema_valid
        && expected_profile.as_ref().is_some_and(|expected| {
            testcase_profile == Some(expected)
                && baseline.get("isa_base")
                    == serde_json::to_value(testcase.config.isa_base).ok().as_ref()
                && baseline
                    .get("required_provider_ids")
                    .and_then(Value::as_array)
                    .is_some_and(|ids| {
                        ids.iter().map(Value::as_str).collect::<Option<Vec<_>>>()
                            == Some(
                                testcase
                                    .impl_refs()
                                    .iter()
                                    .map(String::as_str)
                                    .collect::<Vec<_>>(),
                            )
                    })
        });
    let profile_status = if profile_matches {
        "MATCH"
    } else if !schema_valid || testcase_profile.is_none() {
        "UNAVAILABLE"
    } else {
        "MISMATCH"
    };

    let profile_randomization_off = testcase_profile
        .and_then(|profile| profile.get("fragment_randomization"))
        .and_then(Value::as_str)
        == Some("off");
    let mode_off = available_evidence_value(&baseline, "randomization_mode")
        .and_then(Value::as_str)
        == Some("off");
    let request_off = available_evidence_value(&baseline, "fragment_generator_request")
        .and_then(|request| request.get("randomization"))
        .and_then(Value::as_str)
        == Some("off");
    let operation_budget_zero = available_evidence_value(
        &baseline,
        "effective_randomized_slot_operation_budget",
    )
    .and_then(Value::as_u64)
        == Some(0);
    let randomization_evidence_present = available_evidence_value(&baseline, "randomization_mode")
        .is_some()
        && available_evidence_value(&baseline, "fragment_generator_request").is_some()
        && available_evidence_value(
            &baseline,
            "effective_randomized_slot_operation_budget",
        )
        .is_some()
        && testcase_profile.is_some();
    let randomization_off_status = if profile_randomization_off
        && mode_off
        && request_off
        && operation_budget_zero
    {
        "MATCH"
    } else if !randomization_evidence_present {
        "UNAVAILABLE"
    } else {
        "MISMATCH"
    };

    let random_body_count = available_evidence_value(
        &baseline,
        "emitted_random_body_source_instruction_count",
    )
    .and_then(Value::as_u64);
    let random_body_zero_status = match random_body_count {
        Some(0) => "MATCH",
        Some(_) => "MISMATCH",
        None => "UNAVAILABLE",
    };

    let generation_bundle_link = baseline_bundle_link(
        source_bundle,
        &manifest_identity,
    );
    let artifact_checks = [
        (
            "typed_hart_sources",
            "/artifacts/hart_sources/",
            true,
            baseline_schema_version,
            path_base_v1,
        ),
        (
            "generated_assembly",
            "/artifacts/generated_assembly",
            false,
            baseline_schema_version,
            path_base_v1,
        ),
        (
            "preprocessed_assembly",
            "/artifacts/preprocessed_assembly",
            false,
            baseline_schema_version,
            path_base_v1,
        ),
        (
            "executable_elf",
            "/artifacts/executable_elf",
            false,
            baseline_schema_version,
            path_base_v1,
        ),
        (
            "final_manifest",
            "/artifacts/final_manifest",
            false,
            baseline_schema_version,
            path_base_v1,
        ),
    ]
    .into_iter()
    .map(|(name, bundle_pointer, is_prefix, schema_version, path_base_v1)| {
        verify_baseline_artifact(
            &baseline,
            name,
            bundle_pointer,
            is_prefix,
            path.parent().unwrap_or(Path::new(".")),
            source_bundle,
            schema_version,
            path_base_v1,
        )
    })
    .collect::<Vec<_>>();

    let has_mismatch = declared_status.as_deref().is_some_and(|status| {
        status != "confirmed_zero_randomization_baseline"
            && status != "incomplete_or_inconsistent_evidence"
            && status != "not_applicable"
    })
        || profile_status == "MISMATCH"
        || randomization_off_status == "MISMATCH"
        || random_body_zero_status == "MISMATCH"
        || generation_bundle_link.status == "MISMATCH"
        || artifact_checks.iter().any(|check| check.status == "MISMATCH");
    let complete = schema_valid
        && declared_status.as_deref() == Some("confirmed_zero_randomization_baseline")
        && baseline_id
            .as_ref()
            .filter(|evidence| evidence.get("status").and_then(Value::as_str) == Some("available"))
            .and_then(|evidence| evidence.get("value"))
            .and_then(Value::as_str)
            .is_some()
        && profile_status == "MATCH"
        && randomization_off_status == "MATCH"
        && random_body_zero_status == "MATCH"
        && generation_bundle_link.status == "MATCH"
        && artifact_checks.iter().all(|check| check.status == "MATCH");
    let status = if declared_status.as_deref() == Some("not_applicable") {
        "NOT_APPLICABLE"
    } else if complete {
        "VERIFIED_ZERO_RANDOMIZATION"
    } else if has_mismatch {
        "MISMATCH"
    } else {
        "INCOMPLETE"
    };

    ReplayZeroRandomizationBaseline {
        status,
        manifest: Some(manifest_file),
        manifest_error: None,
        declared_status,
        baseline_id,
        generation_bundle_link,
        profile_status,
        randomization_off_status,
        random_body_zero_status,
        artifact_checks,
    }
}

fn available_evidence_value<'a>(manifest: &'a Value, name: &str) -> Option<&'a Value> {
    let evidence = manifest.get(name)?;
    if evidence.get("status").and_then(Value::as_str) != Some("available") {
        return None;
    }
    evidence.get("value")
}

fn unavailable_baseline_bundle_link(
    reason: &str,
    baseline_identity: Option<&FileIdentity>,
) -> ReplayBaselineBundleLink {
    ReplayBaselineBundleLink {
        status: "UNAVAILABLE",
        bundle_artifact_pointer: "/artifacts/zero_randomization_baseline",
        declared_size_bytes: None,
        declared_fingerprint_algorithm: None,
        declared_fingerprint: None,
        baseline_size_bytes: baseline_identity.map(|identity| identity.size_bytes),
        baseline_fingerprint: baseline_identity.map(|identity| identity.fingerprint.clone()),
        unavailable_reason: Some(reason.to_owned()),
    }
}

fn baseline_bundle_link(
    source_bundle: Option<&ReplaySourceBundle>,
    baseline_identity: &FileIdentity,
) -> ReplayBaselineBundleLink {
    const POINTER: &str = "/artifacts/zero_randomization_baseline";
    let Some(source_bundle) = source_bundle else {
        return unavailable_baseline_bundle_link(
            "no sibling generation bundle was archived",
            Some(baseline_identity),
        );
    };
    let Some(claim) = source_bundle
        .artifact_claims
        .iter()
        .find(|claim| claim.json_pointer == POINTER)
    else {
        return unavailable_baseline_bundle_link(
            "generation bundle does not declare the zero-randomization baseline artifact",
            Some(baseline_identity),
        );
    };
    let declared_matches = claim.declared_size_bytes == Some(baseline_identity.size_bytes)
        && claim.declared_fingerprint_algorithm.as_deref()
            == Some(baseline_identity.fingerprint_algorithm)
        && claim.declared_fingerprint.as_deref() == Some(baseline_identity.fingerprint.as_str());
    let status = if claim.status == "MATCH"
        && claim.archive_status == "MATCH"
        && declared_matches
    {
        "MATCH"
    } else if claim.status == "MISMATCH"
        || claim.archive_status == "SOURCE_IDENTITY_MISMATCH"
        || (claim.declared_fingerprint.is_some() && !declared_matches)
    {
        "MISMATCH"
    } else {
        "UNAVAILABLE"
    };
    ReplayBaselineBundleLink {
        status,
        bundle_artifact_pointer: POINTER,
        declared_size_bytes: claim.declared_size_bytes,
        declared_fingerprint_algorithm: claim.declared_fingerprint_algorithm.clone(),
        declared_fingerprint: claim.declared_fingerprint.clone(),
        baseline_size_bytes: Some(baseline_identity.size_bytes),
        baseline_fingerprint: Some(baseline_identity.fingerprint.clone()),
        unavailable_reason: (status != "MATCH").then(|| {
            format!(
                "generation bundle baseline reference has source status {} and archive status {}",
                claim.status, claim.archive_status
            )
        }),
    }
}

fn verify_baseline_artifact(
    baseline: &Value,
    artifact_name: &'static str,
    bundle_pointer: &str,
    bundle_pointer_is_prefix: bool,
    manifest_dir: &Path,
    source_bundle: Option<&ReplaySourceBundle>,
    schema_version: u64,
    path_base_v1: bool,
) -> ReplayBaselineArtifactCheck {
    let artifact = baseline.get("artifacts").and_then(|artifacts| artifacts.get(artifact_name));
    let declared_path = artifact
        .and_then(|artifact| artifact.get("path"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    let declared_path_base = artifact
        .and_then(|artifact| artifact.get("path_base"))
        .and_then(Value::as_str);
    let identity_value = artifact
        .filter(|artifact| artifact.get("status").and_then(Value::as_str) == Some("available"))
        .and_then(|artifact| artifact.get("file_identity"))
        .filter(|identity| identity.get("status").and_then(Value::as_str) == Some("available"))
        .and_then(|identity| identity.get("value"));
    let declared_identity = identity_value.and_then(parse_generation_file_identity);
    let resolved_path = declared_path
        .as_deref()
        .and_then(|path| {
            resolve_baseline_artifact_path(
                manifest_dir,
                path,
                declared_path_base,
                schema_version,
                path_base_v1,
            )
        });
    let observed_identity = resolved_path
        .as_deref()
        .and_then(|path| fs::read(path).ok())
        .map(|bytes| file_identity(&bytes));
    let file_status = match (&declared_identity, &observed_identity) {
        (Some(declared), Some(observed))
            if declared.size_bytes == observed.size_bytes
                && declared.fingerprint_algorithm == observed.fingerprint_algorithm
                && declared.fingerprint == observed.fingerprint =>
        {
            "MATCH"
        }
        (Some(_), Some(_)) => "MISMATCH",
        _ => "UNAVAILABLE",
    };

    let (generation_bundle_status, generation_bundle_pointers) =
        compare_baseline_artifact_with_bundle(
            source_bundle,
            bundle_pointer,
            bundle_pointer_is_prefix,
            declared_identity.as_ref(),
        );
    let status = if file_status == "MISMATCH" || generation_bundle_status == "MISMATCH" {
        "MISMATCH"
    } else if file_status == "MATCH" && generation_bundle_status == "MATCH" {
        "MATCH"
    } else {
        "UNAVAILABLE"
    };
    let unavailable_reason = (status != "MATCH").then(|| {
        format!(
            "baseline artifact file status is {file_status}; generation-bundle status is {generation_bundle_status}"
        )
    });
    ReplayBaselineArtifactCheck {
        artifact: artifact_name,
        status,
        declared_path,
        resolved_path,
        declared_identity,
        observed_identity,
        generation_bundle_status,
        generation_bundle_pointers,
        unavailable_reason,
    }
}

fn parse_generation_file_identity(value: &Value) -> Option<FileIdentity> {
    Some(FileIdentity {
        size_bytes: value.get("size_bytes")?.as_u64()?,
        fingerprint_algorithm: "fnv1a64_over_exact_file_bytes",
        fingerprint: value.get("fingerprint")?.as_str()?.to_owned(),
    })
    .filter(|identity| {
        value
            .get("fingerprint_algorithm")
            .and_then(Value::as_str)
            == Some(identity.fingerprint_algorithm)
    })
}

fn resolve_baseline_artifact_path(
    manifest_dir: &Path,
    declared_path: &str,
    declared_path_base: Option<&str>,
    schema_version: u64,
    path_base_v1: bool,
) -> Option<PathBuf> {
    let path = PathBuf::from(declared_path);
    if schema_version == 1 {
        if path.is_absolute() {
            return Some(path);
        }
        let beside_manifest = manifest_dir.join(&path);
        if beside_manifest.is_file() {
            return Some(beside_manifest);
        }
        let from_cwd = std::env::current_dir().ok().map(|cwd| cwd.join(path));
        return from_cwd.filter(|path| path.is_file());
    }
    if schema_version != 2 || !path_base_v1 {
        return None;
    }
    match declared_path_base {
        Some("absolute") if path.is_absolute() => Some(path),
        Some("bundle_directory") if !path.is_absolute() => Some(manifest_dir.join(path)),
        _ => None,
    }
}

fn compare_baseline_artifact_with_bundle(
    source_bundle: Option<&ReplaySourceBundle>,
    pointer: &str,
    pointer_is_prefix: bool,
    baseline_identity: Option<&FileIdentity>,
) -> (&'static str, Vec<String>) {
    let Some(source_bundle) = source_bundle else {
        return ("UNAVAILABLE", Vec::new());
    };
    let claims = source_bundle
        .artifact_claims
        .iter()
        .filter(|claim| {
            if pointer_is_prefix {
                claim.json_pointer.starts_with(pointer)
            } else {
                claim.json_pointer == pointer
            }
        })
        .collect::<Vec<_>>();
    if claims.is_empty() {
        return ("UNAVAILABLE", Vec::new());
    }
    let pointers = claims
        .iter()
        .map(|claim| claim.json_pointer.clone())
        .collect::<Vec<_>>();
    let matches = claims.iter().all(|claim| {
        claim.status == "MATCH"
            && claim.archive_status == "MATCH"
            && baseline_identity.is_some_and(|identity| {
                claim.declared_size_bytes == Some(identity.size_bytes)
                    && claim.declared_fingerprint_algorithm.as_deref()
                        == Some(identity.fingerprint_algorithm)
                    && claim.declared_fingerprint.as_deref()
                        == Some(identity.fingerprint.as_str())
            })
    });
    if matches {
        return ("MATCH", pointers);
    }
    let definite_mismatch = claims.iter().any(|claim| {
        claim.status == "MISMATCH"
            || claim.archive_status == "SOURCE_IDENTITY_MISMATCH"
            || baseline_identity.is_some_and(|identity| {
                claim.declared_fingerprint.is_some()
                    && (claim.declared_size_bytes != Some(identity.size_bytes)
                        || claim.declared_fingerprint_algorithm.as_deref()
                            != Some(identity.fingerprint_algorithm)
                        || claim.declared_fingerprint.as_deref()
                            != Some(identity.fingerprint.as_str()))
            })
    });
    (
        if definite_mismatch { "MISMATCH" } else { "UNAVAILABLE" },
        pointers,
    )
}

fn read_generation_bundle(path: &Path, archive_path: &Path) -> Result<ReplaySourceBundle, String> {
    let bytes = fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    let identity = file_identity(&bytes);
    fs::write(archive_path, &bytes)
        .map_err(|error| format!("write {}: {error}", archive_path.display()))?;
    let archived_bytes = fs::read(archive_path)
        .map_err(|error| format!("read back {}: {error}", archive_path.display()))?;
    let archived_identity = file_identity(&archived_bytes);
    let archive_identity_matches = identity.size_bytes == archived_identity.size_bytes
        && identity.fingerprint_algorithm == archived_identity.fingerprint_algorithm
        && identity.fingerprint == archived_identity.fingerprint;
    if !archive_identity_matches {
        return Err(format!(
            "archived generation bundle identity does not match source {}",
            path.display()
        ));
    }
    let parsed = serde_json::from_slice::<Value>(&bytes);
    let (parse_status, parse_error, artifact_path_base_status, artifact_claims) = match parsed {
        Ok(value) => {
            let schema_version = value
                .get("schema_version")
                .and_then(Value::as_u64)
                .unwrap_or_default();
            let (artifact_path_mode, artifact_path_base_status) = if schema_version <= 5 {
                (BundleArtifactPathMode::LegacyWorkingDirectory, "LEGACY_CWD_THEN_BUNDLE_DIRECTORY")
            } else if value
                .get("artifact_path_base_version")
                .and_then(Value::as_str)
                == Some("per_reference_v1")
            {
                (BundleArtifactPathMode::PerReferenceV1, "PER_REFERENCE_V1")
            } else {
                (BundleArtifactPathMode::Unsupported, "UNSUPPORTED")
            };
            let mut claims = Vec::new();
            let mut artifact_index = 0usize;
            collect_artifact_claims(
                &value,
                "".to_string(),
                path.parent().unwrap_or(Path::new(".")),
                &archive_path.parent().unwrap_or(Path::new("." )).join("artifacts"),
                artifact_path_mode,
                &mut artifact_index,
                &mut claims,
            );
            ("parsed", None, artifact_path_base_status, claims)
        }
        Err(error) => (
            "invalid_json",
            Some(error.to_string()),
            "UNAVAILABLE",
            Vec::new(),
        ),
    };
    let mismatched_claim_count = artifact_claims
        .iter()
        .filter(|claim| claim.status == "MISMATCH")
        .count();
    let unavailable_claim_count = artifact_claims
        .iter()
        .filter(|claim| claim.status == "MISSING" || claim.status == "UNAVAILABLE")
        .count();
    let archived_artifact_count = artifact_claims
        .iter()
        .filter(|claim| claim.archive_status == "MATCH")
        .count();
    let archive_failure_count = artifact_claims
        .iter()
        .filter(|claim| claim.status == "MATCH" && claim.archive_status != "MATCH")
        .count();
    Ok(ReplaySourceBundle {
        path: path.to_path_buf(),
        canonical_path: fs::canonicalize(path).ok(),
        identity,
        archived_path: archive_path.to_path_buf(),
        archived_identity,
        archive_identity_status: "MATCH",
        parse_status,
        parse_error,
        artifact_path_base_status,
        artifact_claims,
        mismatched_claim_count,
        unavailable_claim_count,
        archived_artifact_count,
        archive_failure_count,
    })
}

fn collect_artifact_claims(
    value: &Value,
    pointer: String,
    bundle_dir: &Path,
    archive_dir: &Path,
    artifact_path_mode: BundleArtifactPathMode,
    artifact_index: &mut usize,
    claims: &mut Vec<BundleArtifactClaim>,
) {
    match value {
        Value::Object(object) => {
            if let Some(file_identity) = object.get("file_identity") {
                let mut claim = check_artifact_claim(
                    object,
                    file_identity,
                    &pointer,
                    bundle_dir,
                    artifact_path_mode,
                );
                archive_artifact_claim(&mut claim, archive_dir, artifact_index);
                claims.push(claim);
            }
            for (key, child) in object {
                let child_pointer = format!("{pointer}/{}", escape_json_pointer_token(key));
                collect_artifact_claims(
                    child,
                    child_pointer,
                    bundle_dir,
                    archive_dir,
                    artifact_path_mode,
                    artifact_index,
                    claims,
                );
            }
        }
        Value::Array(items) => {
            for (index, child) in items.iter().enumerate() {
                collect_artifact_claims(
                    child,
                    format!("{pointer}/{index}"),
                    bundle_dir,
                    archive_dir,
                    artifact_path_mode,
                    artifact_index,
                    claims,
                );
            }
        }
        _ => {}
    }
}

fn check_artifact_claim(
    reference: &serde_json::Map<String, Value>,
    evidence: &Value,
    pointer: &str,
    bundle_dir: &Path,
    artifact_path_mode: BundleArtifactPathMode,
) -> BundleArtifactClaim {
    let declared_path = reference
        .get("path")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let declared_path_base = reference
        .get("path_base")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let evidence_value = evidence.get("value").filter(|_| {
        evidence
            .get("status")
            .and_then(Value::as_str)
            == Some("available")
    });
    let declared_size_bytes = evidence_value
        .and_then(|value| value.get("size_bytes"))
        .and_then(Value::as_u64);
    let declared_fingerprint_algorithm = evidence_value
        .and_then(|value| value.get("fingerprint_algorithm"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    let declared_fingerprint = evidence_value
        .and_then(|value| value.get("fingerprint"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    let supported_algorithm = evidence_value
        .and_then(|value| value.get("fingerprint_algorithm"))
        .and_then(Value::as_str)
        == Some("fnv1a64_over_exact_file_bytes");

    let (resolved_path, path_resolution_supported) = declared_path.as_deref().map_or(
        (None, false),
        |declared| {
        let candidate = PathBuf::from(declared);
        match artifact_path_mode {
            BundleArtifactPathMode::LegacyWorkingDirectory => {
                let resolved = if candidate.is_absolute() {
                    Some(candidate)
                } else {
                    let cwd_candidate =
                        std::env::current_dir().ok().map(|cwd| cwd.join(&candidate));
                    cwd_candidate
                        .filter(|path| path.is_file())
                        .or_else(|| Some(bundle_dir.join(candidate)))
                };
                (resolved, true)
            }
            BundleArtifactPathMode::PerReferenceV1 => match declared_path_base.as_deref() {
                Some("absolute") if candidate.is_absolute() => (Some(candidate), true),
                Some("bundle_directory") if !candidate.is_absolute() => {
                    (Some(bundle_dir.join(candidate)), true)
                }
                _ => (None, false),
            },
            BundleArtifactPathMode::Unsupported => (None, false),
        }
    });
    let observed = resolved_path
        .as_deref()
        .and_then(|path| fs::read(path).ok())
        .map(|bytes| (bytes.len() as u64, file_identity(&bytes)));
    let status = if evidence_value.is_none() || !supported_algorithm || !path_resolution_supported {
        "UNAVAILABLE"
    } else if let (Some((observed_size, observed_identity)), Some(declared_fingerprint)) =
        (observed.as_ref(), declared_fingerprint.as_ref())
    {
        if Some(*observed_size) == declared_size_bytes
            && observed_identity.fingerprint.as_str() == declared_fingerprint.as_str()
        {
            "MATCH"
        } else {
            "MISMATCH"
        }
    } else {
        "MISSING"
    };
    BundleArtifactClaim {
        json_pointer: pointer.to_owned(),
        declared_path,
        declared_path_base,
        resolved_path,
        status,
        declared_size_bytes,
        observed_size_bytes: observed.as_ref().map(|(size, _)| *size),
        declared_fingerprint_algorithm,
        declared_fingerprint,
        observed_fingerprint: observed.map(|(_, identity)| identity.fingerprint),
        archive_status: "NOT_ATTEMPTED",
        archived_path: None,
        archived_identity: None,
        archive_error: None,
    }
}

/// Keep every artifact whose bundle identity matched the currently reachable
/// source alongside the archived replay input. The destination name is based
/// only on a monotonically assigned index, so absolute source paths and path
/// components from a bundle can never escape the replay archive directory.
/// A copied artifact is accepted only after its bytes are read back and match
/// the same declared identity that was checked at the source.
fn archive_artifact_claim(
    claim: &mut BundleArtifactClaim,
    archive_dir: &Path,
    artifact_index: &mut usize,
) {
    if claim.status != "MATCH" {
        claim.archive_status = match claim.status {
            "MISMATCH" => "SOURCE_IDENTITY_MISMATCH",
            "MISSING" => "SOURCE_MISSING",
            _ => "SOURCE_IDENTITY_UNAVAILABLE",
        };
        return;
    }
    let Some(source) = claim.resolved_path.as_deref() else {
        claim.archive_status = "SOURCE_PATH_UNAVAILABLE";
        return;
    };
    *artifact_index = artifact_index.saturating_add(1);
    let destination = archive_dir.join(format!("artifact-{:04}.bin", *artifact_index));
    claim.archived_path = Some(destination.clone());
    let result = (|| -> Result<FileIdentity, String> {
        fs::create_dir_all(archive_dir)
            .map_err(|error| format!("create {}: {error}", archive_dir.display()))?;
        fs::copy(source, &destination)
            .map_err(|error| format!("copy {}: {error}", source.display()))?;
        let archived_bytes = fs::read(&destination)
            .map_err(|error| format!("read back {}: {error}", destination.display()))?;
        let identity = file_identity(&archived_bytes);
        if Some(identity.size_bytes) != claim.declared_size_bytes
            || Some(identity.fingerprint_algorithm.to_owned())
                != claim.declared_fingerprint_algorithm
            || Some(identity.fingerprint.clone()) != claim.declared_fingerprint
        {
            let _ = fs::remove_file(&destination);
            return Err("archived bytes do not match the bundle-declared artifact identity".to_owned());
        }
        Ok(identity)
    })();
    match result {
        Ok(identity) => {
            claim.archive_status = "MATCH";
            claim.archived_identity = Some(identity);
        }
        Err(error) => {
            claim.archive_status = "COPY_OR_IDENTITY_ERROR";
            claim.archive_error = Some(error);
        }
    }
}

fn escape_json_pointer_token(token: &str) -> String {
    token.replace('~', "~0").replace('/', "~1")
}

fn file_identity(bytes: &[u8]) -> FileIdentity {
    FileIdentity {
        size_bytes: bytes.len() as u64,
        fingerprint_algorithm: "fnv1a64_over_exact_file_bytes",
        fingerprint: format!("fnv1a64:{:016x}", stable_fnv1a64(bytes)),
    }
}

fn stable_fnv1a64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x100000001b3;
    bytes.iter().fold(OFFSET_BASIS, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(PRIME)
    })
}
