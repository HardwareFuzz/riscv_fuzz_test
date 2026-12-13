//! 单个 pass 执行辅助逻辑。
//! Single-pass execution helpers.
//!
//! runner 负责收敛和 testcase 裁剪；
//! The runner owns convergence and testcase trimming;
//! 这个模块只负责持久化单个 testcase、跨实现执行它，并产出该 pass 的工件。
//! this module only knows how to persist one testcase, execute it across implementations, and
//! emit the per-pass artifacts.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

use riscv_fuzz_plugin_api::{
    CoverageMode, ExecutionOutput, HartExecutionOutput,
    context::{HartExecutionContextOutput, LogicalInstructionContextOutput},
};
use riscv_fuzz_testcase_engine::testcase::GeneratedTestCase;
use riscv_fuzz_toolchain::{ArtifactIoError, emit_raw_execution_artifacts, write_json_pretty};
use serde::Serialize;

use super::{
    streaming_execution::{
        StreamDivergencePoint, execute_per_impl_testcases_streaming_diff,
        execute_per_impl_testcases_streaming_full, execute_testcase_streaming_diff_detailed,
    },
    types::DiffAnalysisError,
    view::DiffExecutionView,
};

pub(super) struct PassExecutionResult {
    pub(super) outputs: HashMap<String, DiffExecutionView>,
    pub(super) raw_outputs: HashMap<String, ExecutionOutput>,
    pub(super) first_divergence: Option<StreamDivergencePoint>,
    pub(super) timings: HashMap<String, Duration>,
    pub(super) physical_manifests:
        Option<BTreeMap<String, super::fragment_physical::ProviderPhysicalManifest>>,
}

#[derive(Serialize)]
struct ExecutionTraceArchiveIndex {
    schema_version: u32,
    report_type: &'static str,
    pass_id: String,
    testcase_artifact: &'static str,
    testcase_fingerprint_algorithm: &'static str,
    testcase_fingerprint: String,
    execution_status: &'static str,
    completion_basis: &'static str,
    streaming_divergence_observed: bool,
    unavailable_reason: Option<String>,
    traces: Vec<ExecutionTraceArchiveBinding>,
}

#[derive(Serialize)]
struct ExecutionTraceArchiveBinding {
    identity: ExecutionTraceIdentity,
    trace_kind: &'static str,
    completeness: &'static str,
    source_locator: String,
    source_artifact_path: Option<String>,
    source_path_unavailable_reason: Option<&'static str>,
    archived_path: Option<String>,
    size_bytes: Option<usize>,
    fingerprint_algorithm: Option<&'static str>,
    fingerprint: Option<String>,
    unavailable_reason: Option<String>,
    instruction_count: Option<usize>,
}

#[derive(Serialize)]
struct ExecutionTraceIdentity {
    testcase_fingerprint: String,
    pass_id: String,
    provider: String,
    hart_id: u32,
}

#[derive(Serialize)]
struct RawHartTraceArchive<'a> {
    schema_version: u32,
    trace_type: &'static str,
    provider: &'a str,
    hart_id: u32,
    completeness: &'static str,
    source: &'static str,
    raw_hart_output: &'a HartExecutionOutput,
}

#[derive(Serialize)]
struct AdaptedHartTraceArchive<'a> {
    schema_version: u32,
    trace_type: &'static str,
    provider: &'a str,
    hart_id: u32,
    completeness: &'static str,
    comparison_projection: &'static str,
    per_hart_rows: Option<&'a HartExecutionContextOutput>,
    framework_rows: Option<&'a HartExecutionContextOutput>,
    logical_instructions: Vec<&'a LogicalInstructionContextOutput>,
}

fn stable_trace_fingerprint(bytes: &[u8]) -> String {
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    format!("fnv1a64:{hash:016x}")
}

fn pass_id(pass_dir: &Path) -> String {
    pass_dir
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "unknown_pass".to_string())
}

fn write_trace_archive<T: Serialize>(
    pass_dir: &Path,
    relative_path: &str,
    value: &T,
) -> Result<(usize, String), DiffAnalysisError> {
    let path = pass_dir.join(relative_path);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let bytes = serde_json::to_vec_pretty(value)?;
    fs::write(path, &bytes)?;
    Ok((bytes.len(), stable_trace_fingerprint(&bytes)))
}

/// Persist an explicit unavailable manifest before execution starts. If the
/// streaming executor saved its accepted event prefixes before returning an
/// error, convert those exact rows into normal raw-output archives and mark
/// them partial in the trace index.
pub(super) fn persist_unavailable_execution_trace_archive(
    pass_dir: &Path,
    testcase: &GeneratedTestCase,
    impl_order: &[String],
    reason: impl Into<String>,
) -> Result<(), DiffAnalysisError> {
    let reason = reason.into();
    let partial_outputs = load_partial_streaming_outputs(pass_dir, impl_order)?;
    if !partial_outputs.is_empty() {
        // Keep the normal raw-output artifact path available to existing
        // report/replay tooling, while the trace index below explicitly marks
        // these files as prefixes from a failed execution.
        for (provider, output) in &partial_outputs {
            let provider_dir = pass_dir.join(provider);
            riscv_fuzz_toolchain::write_raw_execution_output_json(
                output,
                provider_dir.join("execution_output.json"),
            )
            .map_err(|error| DiffAnalysisError::Report(Box::new(error)))?;
            riscv_fuzz_toolchain::generate_execution_report_json(
                output,
                provider_dir.join("execution_report.json"),
            )
            .map_err(|error| DiffAnalysisError::Report(Box::new(error)))?;
        }
        return persist_execution_trace_archive(
            pass_dir,
            testcase,
            impl_order,
            &partial_outputs,
            &HashMap::new(),
            true,
            None,
            Some(reason),
        );
    }

    persist_execution_trace_archive(
        pass_dir,
        testcase,
        impl_order,
        &HashMap::new(),
        &HashMap::new(),
        false,
        None,
        Some(reason),
    )
}

/// Remove only streaming-failure snapshots from a prior use of this pass
/// directory. A stale prefix must never be mistaken for rows from the current
/// execution when a run root is reused.
pub(super) fn clear_partial_streaming_trace_artifacts(
    pass_dir: &Path,
    impl_order: &[String],
) -> Result<(), DiffAnalysisError> {
    for provider in impl_order {
        let provider_dir = pass_dir.join(provider);
        for name in [
            "streaming_partial_execution_output.json",
            "streaming_partial_trace_status.json",
            "execution_output.json",
            "execution_report.json",
            "execution_report.md",
            "adapted_trace.json",
        ] {
            let path = provider_dir.join(name);
            match fs::remove_file(path) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
    }
    Ok(())
}

fn load_partial_streaming_outputs(
    pass_dir: &Path,
    impl_order: &[String],
) -> Result<HashMap<String, ExecutionOutput>, DiffAnalysisError> {
    let mut outputs = HashMap::new();
    for provider in impl_order {
        let path = pass_dir
            .join(provider)
            .join("streaming_partial_execution_output.json");
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        let output: ExecutionOutput = serde_json::from_slice(&bytes)?;
        if output.core_id != *provider {
            return Err(DiffAnalysisError::Report(Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "partial streaming trace for {provider} declares provider {}",
                    output.core_id
                ),
            ))));
        }
        outputs.insert(provider.clone(), output);
    }
    Ok(outputs)
}

fn persist_execution_trace_archive(
    pass_dir: &Path,
    testcase: &GeneratedTestCase,
    impl_order: &[String],
    raw_outputs: &HashMap<String, ExecutionOutput>,
    outputs: &HashMap<String, DiffExecutionView>,
    raw_provider_artifacts_emitted: bool,
    streaming_divergence: Option<&StreamDivergencePoint>,
    unavailable_reason: Option<String>,
) -> Result<(), DiffAnalysisError> {
    let testcase_bytes = serde_json::to_vec(testcase)?;
    let testcase_fingerprint = stable_trace_fingerprint(&testcase_bytes);
    let pass_id = pass_id(pass_dir);
    let streaming_divergence_observed = streaming_divergence.is_some();
    let partial_streaming_error = unavailable_reason.is_some() && !raw_outputs.is_empty();
    let completeness = if streaming_divergence_observed {
        "partial_or_unknown_after_streaming_divergence"
    } else if partial_streaming_error {
        "partial_at_provider_execution_error"
    } else if unavailable_reason.is_some() {
        "unavailable"
    } else {
        "provider_successful_output_return_contract"
    };
    let completion_basis = if streaming_divergence_observed {
        "streaming comparison stopped at its first divergence; returned rows are archived but no provider/hart completeness claim is made"
    } else if partial_streaming_error {
        "provider or runner failed after these event rows reached the runner collector; this archived prefix is explicitly incomplete"
    } else if unavailable_reason.is_some() {
        "the current execution API did not return a completed provider output to the caller"
    } else {
        "the provider API requires a successful ExecutionOutput to contain an exhaustive trace; this archive does not independently revalidate provider completeness"
    };
    let execution_status = if partial_streaming_error {
        "partial_provider_event_prefixes_archived_after_execution_error"
    } else if unavailable_reason.is_some() && raw_outputs.is_empty() {
        "execution_or_trace_collection_unavailable"
    } else {
        "provider_outputs_returned"
    };
    let mut trace_records = Vec::new();

    for (provider_index, provider) in impl_order.iter().enumerate() {
        let raw_output = raw_outputs.get(provider);
        let view = outputs.get(provider);
        let mut hart_ids = testcase
            .harts
            .iter()
            .map(|hart| hart.hart_id)
            .collect::<BTreeSet<_>>();
        if let Some(raw) = raw_output {
            hart_ids.extend(raw.per_hart.keys().copied());
        }
        if let Some(view) = view {
            hart_ids.extend(view.per_hart.keys().copied());
            hart_ids.extend(view.framework_per_hart.keys().copied());
            hart_ids.extend(view.logical_view.iter().map(|row| row.hart_id));
        }

        for hart_id in hart_ids {
            let identity = |provider: &str, hart_id| ExecutionTraceIdentity {
                testcase_fingerprint: testcase_fingerprint.clone(),
                pass_id: pass_id.clone(),
                provider: provider.to_string(),
                hart_id,
            };
            let provider_file_component = format!("provider_{provider_index:03}");
            let hart_dir = format!("trace_archive/{provider_file_component}/hart_{hart_id:03}");
            let raw_source_path = raw_provider_artifacts_emitted
                .then(|| format!("{provider}/execution_output.json#/per_hart/{hart_id}"));
            let raw_record = if let Some(raw_hart) =
                raw_output.and_then(|output| output.per_hart.get(&hart_id))
            {
                let archive_path = format!("{hart_dir}/raw_trace.json");
                let archived = RawHartTraceArchive {
                    schema_version: 1,
                    trace_type: "raw_provider_hart_execution_output",
                    provider,
                    hart_id,
                    completeness,
                    source: if partial_streaming_error {
                        "runner StreamingCollector prefix materialized as ExecutionOutput.per_hart"
                    } else {
                        "ExecutionOutput.per_hart"
                    },
                    raw_hart_output: raw_hart,
                };
                let (size_bytes, fingerprint) =
                    write_trace_archive(pass_dir, &archive_path, &archived)?;
                ExecutionTraceArchiveBinding {
                    identity: identity(provider, hart_id),
                    trace_kind: "raw_provider_hart_trace",
                    completeness,
                    source_locator: if partial_streaming_error {
                        format!("runner StreamingCollector prefix[{hart_id}]")
                    } else {
                        format!("ExecutionOutput.per_hart[{hart_id}]")
                    },
                    source_artifact_path: raw_source_path,
                    source_path_unavailable_reason: if raw_provider_artifacts_emitted {
                        None
                    } else {
                        Some("the provider result was returned in memory; routine execution_output.json was not emitted")
                    },
                    archived_path: Some(archive_path),
                    size_bytes: Some(size_bytes),
                    fingerprint_algorithm: Some("fnv1a64_over_exact_archived_file_bytes"),
                    fingerprint: Some(fingerprint),
                    unavailable_reason: if streaming_divergence_observed {
                        Some("streaming diff stopped at the first divergence; this retained prefix is not a complete trace".to_string())
                    } else if partial_streaming_error {
                        unavailable_reason.clone()
                    } else {
                        None
                    },
                    instruction_count: Some(raw_hart.instructions.len()),
                }
            } else {
                ExecutionTraceArchiveBinding {
                    identity: identity(provider, hart_id),
                    trace_kind: "raw_provider_hart_trace",
                    completeness: "unavailable",
                    source_locator: format!("ExecutionOutput.per_hart[{hart_id}]"),
                    source_artifact_path: None,
                    source_path_unavailable_reason: Some(
                        "the current execution API returned no raw hart output artifact to archive",
                    ),
                    archived_path: None,
                    size_bytes: None,
                    fingerprint_algorithm: None,
                    fingerprint: None,
                    unavailable_reason: Some(unavailable_reason.clone().unwrap_or_else(|| {
                        "provider output omitted this hart; the API exposes no retained partial rows for it".to_string()
                    })),
                    instruction_count: None,
                }
            };
            trace_records.push(raw_record);

            let adapted_record = if let (Some(raw_hart), Some(view)) = (
                raw_output.and_then(|output| output.per_hart.get(&hart_id)),
                view,
            ) {
                let archive_path = format!("{hart_dir}/adapted_trace.json");
                let logical_instructions = view
                    .logical_view
                    .iter()
                    .filter(|row| row.hart_id == hart_id)
                    .collect::<Vec<_>>();
                let adapted = AdaptedHartTraceArchive {
                    schema_version: 1,
                    trace_type: "adapted_diff_comparison_projection_per_hart",
                    provider,
                    hart_id,
                    completeness,
                    comparison_projection: "DiffExecutionView.per_hart + framework_per_hart + logical_view",
                    per_hart_rows: view.per_hart.get(&hart_id),
                    framework_rows: view.framework_per_hart.get(&hart_id),
                    logical_instructions,
                };
                let (size_bytes, fingerprint) =
                    write_trace_archive(pass_dir, &archive_path, &adapted)?;
                ExecutionTraceArchiveBinding {
                    identity: identity(provider, hart_id),
                    trace_kind: "adapted_diff_comparison_projection",
                    completeness,
                    source_locator: format!("DiffExecutionView[provider={provider},hart={hart_id}]"),
                    source_artifact_path: None,
                    source_path_unavailable_reason: Some(
                        "the adapted view is produced in memory by this pass; no earlier file is its source",
                    ),
                    archived_path: Some(archive_path),
                    size_bytes: Some(size_bytes),
                    fingerprint_algorithm: Some("fnv1a64_over_exact_archived_file_bytes"),
                    fingerprint: Some(fingerprint),
                    unavailable_reason: streaming_divergence_observed.then(|| {
                        "the compare projection is limited to rows returned before the first streaming divergence".to_string()
                    }),
                    instruction_count: Some(raw_hart.instructions.len()),
                }
            } else {
                ExecutionTraceArchiveBinding {
                    identity: identity(provider, hart_id),
                    trace_kind: "adapted_diff_comparison_projection",
                    completeness: "unavailable",
                    source_locator: format!("DiffExecutionView[provider={provider},hart={hart_id}]"),
                    source_artifact_path: None,
                    source_path_unavailable_reason: Some(
                        "the current execution API returned no raw hart/view pair for this hart",
                    ),
                    archived_path: None,
                    size_bytes: None,
                    fingerprint_algorithm: None,
                    fingerprint: None,
                    unavailable_reason: Some(unavailable_reason.clone().unwrap_or_else(|| {
                        "provider/hart comparison projection was not returned by the current API".to_string()
                    })),
                    instruction_count: None,
                }
            };
            trace_records.push(adapted_record);
        }
    }

    let index = ExecutionTraceArchiveIndex {
        schema_version: 1,
        report_type: "diff_execution_trace_archive_index",
        pass_id,
        testcase_artifact: "testcase.json",
        testcase_fingerprint_algorithm: "fnv1a64_over_exact_serde_json_testcase_bytes",
        testcase_fingerprint,
        execution_status,
        completion_basis,
        streaming_divergence_observed,
        unavailable_reason,
        traces: trace_records,
    };
    let index_bytes = serde_json::to_vec_pretty(&index)?;
    fs::write(pass_dir.join("execution_trace_archive.json"), index_bytes)?;
    Ok(())
}

pub(super) fn persist_pass_testcase_at(
    testcase: &GeneratedTestCase,
    testcase_path: &Path,
) -> Result<(), DiffAnalysisError> {
    write_json_pretty(testcase_path, testcase).map_err(|err| match err {
        ArtifactIoError::Io(source) => DiffAnalysisError::Io(source),
        ArtifactIoError::Serialization(source) => DiffAnalysisError::Serialization(source),
    })?;
    Ok(())
}

pub(super) fn persist_pass_testcase(
    testcase: &GeneratedTestCase,
    pass_dir: &Path,
) -> Result<(), DiffAnalysisError> {
    persist_pass_testcase_at(testcase, &pass_dir.join("testcase.json"))
}

pub(super) fn persist_pass_impl_artifacts(
    impl_order: &[String],
    pass_dir: &Path,
    outputs: &HashMap<String, ExecutionOutput>,
    emit_execution_output_json: bool,
    _emit_execution_report_md: bool,
) -> Result<(), DiffAnalysisError> {
    for impl_ref in impl_order {
        let output =
            outputs
                .get(impl_ref)
                .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                    core_id: impl_ref.to_string(),
                })?;
        let impl_dir = pass_dir.join(impl_ref);

        emit_raw_execution_artifacts(output, &impl_dir, emit_execution_output_json, true, false)
            .map_err(|err| DiffAnalysisError::Report(Box::new(err)))?;
    }

    Ok(())
}

pub(super) async fn run_pass(
    testcase: &GeneratedTestCase,
    impl_order: &[String],
    pass_dir: &Path,
    coverage_mode: CoverageMode,
    emit_execution_output_json: bool,
    emit_execution_report_md: bool,
    strict_multihart_input: bool,
) -> Result<PassExecutionResult, DiffAnalysisError> {
    run_pass_detailed(
        testcase,
        impl_order,
        pass_dir,
        coverage_mode,
        emit_execution_output_json,
        emit_execution_report_md,
        strict_multihart_input,
    )
    .await
}

pub(super) async fn run_pass_detailed(
    testcase: &GeneratedTestCase,
    impl_order: &[String],
    pass_dir: &Path,
    coverage_mode: CoverageMode,
    emit_execution_output_json: bool,
    emit_execution_report_md: bool,
    strict_multihart_input: bool,
) -> Result<PassExecutionResult, DiffAnalysisError> {
    fs::create_dir_all(pass_dir)?;
    persist_unavailable_execution_trace_archive(
        pass_dir,
        testcase,
        impl_order,
        "execution has not started",
    )?;
    if strict_multihart_input {
        riscv_fuzz_testcase_engine::impls::validate_multihart_provider_input(testcase, impl_order)?;
    }
    persist_pass_testcase(testcase, pass_dir)?;
    let defer_comparison_until_completion = strict_multihart_input
        && testcase
            .multihart_sequence_plan
            .as_ref()
            .and_then(|plan| plan.fragment_plan.as_ref())
            .is_some();
    let execution = match execute_testcase_streaming_diff_detailed(
        testcase,
        impl_order,
        pass_dir,
        coverage_mode,
        defer_comparison_until_completion,
    )
    .await
    {
        Ok(execution) => execution,
        Err(error) => {
            persist_unavailable_execution_trace_archive(
                pass_dir,
                testcase,
                impl_order,
                format!(
                    "streaming execution returned an error before exposing completed provider outputs: {error}"
                ),
            )?;
            return Err(error);
        }
    };
    let artifact_result = persist_pass_impl_artifacts(
        impl_order,
        pass_dir,
        &execution.raw_outputs,
        emit_execution_output_json,
        emit_execution_report_md,
    );
    persist_execution_trace_archive(
        pass_dir,
        testcase,
        impl_order,
        &execution.raw_outputs,
        &execution.outputs,
        emit_execution_output_json && artifact_result.is_ok(),
        execution.first_divergence.as_ref(),
        None,
    )?;
    artifact_result?;
    Ok(PassExecutionResult {
        outputs: execution.outputs,
        raw_outputs: execution.raw_outputs,
        first_divergence: execution.first_divergence,
        timings: execution.timings,
        physical_manifests: execution.physical_manifests,
    })
}

pub(super) async fn run_pass_with_per_impl_testcases(
    canonical_testcase: &GeneratedTestCase,
    per_impl_testcases: &HashMap<String, GeneratedTestCase>,
    impl_order: &[String],
    pass_dir: &Path,
    coverage_mode: CoverageMode,
    emit_execution_output_json: bool,
    _emit_execution_report_md: bool,
    strict_multihart_input: bool,
) -> Result<PassExecutionResult, DiffAnalysisError> {
    fs::create_dir_all(pass_dir)?;
    persist_unavailable_execution_trace_archive(
        pass_dir,
        canonical_testcase,
        impl_order,
        "per-provider execution has not started",
    )?;
    if strict_multihart_input {
        validate_per_impl_testcases_for_strict_route(
            canonical_testcase,
            per_impl_testcases,
            impl_order,
        )?;
    }
    persist_pass_testcase(canonical_testcase, pass_dir)?;

    let execution = match execute_per_impl_testcases_streaming_diff(
        canonical_testcase,
        per_impl_testcases,
        impl_order,
        pass_dir,
        coverage_mode,
    )
    .await
    {
        Ok(execution) => execution,
        Err(error) => {
            persist_unavailable_execution_trace_archive(
                pass_dir,
                canonical_testcase,
                impl_order,
                format!(
                    "per-provider streaming execution returned an error before exposing completed outputs: {error}"
                ),
            )?;
            return Err(error);
        }
    };

    let mut artifact_error = None;
    for impl_ref in impl_order {
        let result = execution.raw_outputs.get(impl_ref).ok_or_else(|| {
            DiffAnalysisError::MissingInstructions {
                core_id: impl_ref.clone(),
            }
        }).and_then(|output| {
            emit_raw_execution_artifacts(
                output,
                pass_dir.join(impl_ref),
                emit_execution_output_json,
                true,
                false,
            )
            .map_err(|err| DiffAnalysisError::Report(Box::new(err)))
        });
        if let Err(error) = result {
            artifact_error = Some(error);
            break;
        }
    }

    persist_execution_trace_archive(
        pass_dir,
        canonical_testcase,
        impl_order,
        &execution.raw_outputs,
        &execution.outputs,
        emit_execution_output_json && artifact_error.is_none(),
        execution.first_divergence.as_ref(),
        None,
    )?;
    if let Some(error) = artifact_error {
        return Err(error);
    }

    Ok(PassExecutionResult {
        outputs: execution.outputs,
        raw_outputs: execution.raw_outputs,
        first_divergence: execution.first_divergence,
        timings: execution.timings,
        physical_manifests: None,
    })
}

pub(super) async fn run_full_pass_with_per_impl_testcases(
    canonical_testcase: &GeneratedTestCase,
    per_impl_testcases: &HashMap<String, GeneratedTestCase>,
    impl_order: &[String],
    pass_dir: &Path,
    coverage_mode: CoverageMode,
    emit_execution_output_json: bool,
    _emit_execution_report_md: bool,
    strict_multihart_input: bool,
) -> Result<PassExecutionResult, DiffAnalysisError> {
    fs::create_dir_all(pass_dir)?;
    persist_unavailable_execution_trace_archive(
        pass_dir,
        canonical_testcase,
        impl_order,
        "full per-provider execution has not started",
    )?;
    if strict_multihart_input {
        validate_per_impl_testcases_for_strict_route(
            canonical_testcase,
            per_impl_testcases,
            impl_order,
        )?;
    }
    persist_pass_testcase(canonical_testcase, pass_dir)?;

    let execution = match execute_per_impl_testcases_streaming_full(
        canonical_testcase,
        per_impl_testcases,
        impl_order,
        pass_dir,
        coverage_mode,
    )
    .await
    {
        Ok(execution) => execution,
        Err(error) => {
            persist_unavailable_execution_trace_archive(
                pass_dir,
                canonical_testcase,
                impl_order,
                format!(
                    "full per-provider streaming execution returned an error before exposing completed outputs: {error}"
                ),
            )?;
            return Err(error);
        }
    };

    let mut artifact_error = None;
    for impl_ref in impl_order {
        let result = execution.raw_outputs.get(impl_ref).ok_or_else(|| {
            DiffAnalysisError::MissingInstructions {
                core_id: impl_ref.clone(),
            }
        }).and_then(|output| {
            emit_raw_execution_artifacts(
                output,
                pass_dir.join(impl_ref),
                emit_execution_output_json,
                true,
                false,
            )
            .map_err(|err| DiffAnalysisError::Report(Box::new(err)))
        });
        if let Err(error) = result {
            artifact_error = Some(error);
            break;
        }
    }

    persist_execution_trace_archive(
        pass_dir,
        canonical_testcase,
        impl_order,
        &execution.raw_outputs,
        &execution.outputs,
        emit_execution_output_json && artifact_error.is_none(),
        execution.first_divergence.as_ref(),
        None,
    )?;
    if let Some(error) = artifact_error {
        return Err(error);
    }

    Ok(PassExecutionResult {
        outputs: execution.outputs,
        raw_outputs: execution.raw_outputs,
        first_divergence: execution.first_divergence,
        timings: execution.timings,
        physical_manifests: None,
    })
}

/// Validate every exact input snapshot immediately before a provider execution.
/// A strict replay may contain distinct per-provider testcase objects, so
/// validating only its canonical/reporting testcase would leave the executed
/// inputs outside the strict contract.
fn validate_per_impl_testcases_for_strict_route(
    canonical_testcase: &GeneratedTestCase,
    per_impl_testcases: &HashMap<String, GeneratedTestCase>,
    impl_order: &[String],
) -> Result<(), DiffAnalysisError> {
    riscv_fuzz_testcase_engine::impls::validate_multihart_provider_input(
        canonical_testcase,
        impl_order,
    )?;
    let canonical_config = serde_json::to_value(&canonical_testcase.config)?;
    for impl_ref in impl_order {
        let testcase = per_impl_testcases.get(impl_ref).ok_or_else(|| {
            DiffAnalysisError::MissingInstructions {
                core_id: impl_ref.clone(),
            }
        })?;
        riscv_fuzz_testcase_engine::impls::validate_multihart_provider_input(testcase, impl_order)?;

        // Strict differential execution must run one shared testcase image
        // for every provider. Validating each per-provider snapshot in
        // isolation is insufficient: the old path could accept a different
        // hart program, initial state, ISA profile, or comparison plan for
        // each CPU and then compare their outputs by matching local indices.
        // Provider-specific execution mappings are already represented by
        // the shared `mem_range` map; they do not justify changing the input
        // testcase between providers.
        if testcase.harts != canonical_testcase.harts
            || testcase.mem_range != canonical_testcase.mem_range
            || testcase.extensions != canonical_testcase.extensions
            || testcase.multihart_sequence_plan != canonical_testcase.multihart_sequence_plan
            || serde_json::to_value(&testcase.config)? != canonical_config
        {
            return Err(DiffAnalysisError::ComparisonEvidence {
                details: format!(
                    "strict multi-hart provider `{impl_ref}` input does not have the canonical per-hart program, initial state, ISA/platform configuration, memory map, and comparison plan"
                ),
            });
        }
    }
    Ok(())
}

pub(super) fn pass_directory(run_root: &Path, pass_index: usize) -> PathBuf {
    run_root.join(format!("pass_{:03}", pass_index))
}

pub(super) fn pass_summary_path(pass_dir: &Path) -> PathBuf {
    pass_dir.join("report_00_summary.md")
}

pub(super) fn next_report_path(
    report_counters: &mut HashMap<usize, usize>,
    pass_index: usize,
    pass_dir: &Path,
    label: &str,
) -> PathBuf {
    let counter = report_counters.entry(pass_index).or_insert(1);
    let filename = format!("report_{:02}_{}.md", counter, label);
    *counter += 1;
    pass_dir.join(filename)
}

pub(super) fn cleanup_successful_pass_outputs(
    pass_dir: &Path,
    impl_order: &[String],
) -> std::io::Result<()> {
    for impl_ref in impl_order {
        let impl_dir = pass_dir.join(impl_ref);
        match fs::remove_dir_all(&impl_dir) {
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
    }

    // The per-hart archive is retained, but the optional aggregate source
    // file under each provider directory was removed above. Keep that lifecycle
    // fact explicit in the provenance sidecar instead of leaving dangling
    // source paths that look available after cleanup.
    let archive_path = pass_dir.join("execution_trace_archive.json");
    if archive_path.is_file() {
        let bytes = fs::read(&archive_path)?;
        let mut archive: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(std::io::Error::other)?;
        if let Some(traces) = archive.get_mut("traces").and_then(serde_json::Value::as_array_mut)
        {
            for trace in traces {
                let is_raw = trace.get("trace_kind").and_then(serde_json::Value::as_str)
                    == Some("raw_provider_hart_trace");
                let had_source_path = trace
                    .get("source_artifact_path")
                    .is_some_and(|path| !path.is_null());
                if is_raw && had_source_path {
                    trace["source_artifact_path"] = serde_json::Value::Null;
                    trace["source_path_unavailable_reason"] = serde_json::Value::String(
                        "the optional aggregate provider output was removed by successful-pass cleanup; the per-hart archived copy remains available".to_string(),
                    );
                }
            }
        }
        let bytes = serde_json::to_vec_pretty(&archive).map_err(std::io::Error::other)?;
        fs::write(archive_path, bytes)?;
    }

    Ok(())
}
