//! diff-analysis 流水线的 Markdown 报告生成器。
//! Markdown report builders for the diff-analysis pipeline.
//!
//! 报告生成与归约逻辑分离，
//! Report generation is kept separate from reduction logic,
//! 这样 runner 可以专注控制流，而这个模块专注把中间状态转成便于人工排查的工件。
//! so the runner can stay focused on control flow while this module concentrates on turning
//! intermediate state into artifacts that are readable during manual diff triage.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt::Write as _,
    path::Path,
    time::Duration,
};

use riscv_fuzz_plugin_api::{
    ExecutionOutput,
    context::{MemoryContext, RegisterContext, format_memory_context, format_register_context},
};
use riscv_fuzz_testcase_engine::testcase::GeneratedTestCase;
use serde::Serialize;

use super::view::DiffExecutionView;

fn required_output<'a>(
    outputs: &'a HashMap<String, DiffExecutionView>,
    impl_ref: &str,
) -> Result<&'a DiffExecutionView, DiffAnalysisError> {
    outputs
        .get(impl_ref)
        .ok_or_else(|| DiffAnalysisError::MissingInstructions {
            core_id: impl_ref.to_string(),
        })
}

fn required_raw_output<'a>(
    outputs: &'a HashMap<String, ExecutionOutput>,
    impl_ref: &str,
) -> Result<&'a ExecutionOutput, DiffAnalysisError> {
    outputs
        .get(impl_ref)
        .ok_or_else(|| DiffAnalysisError::MissingInstructions {
            core_id: impl_ref.to_string(),
        })
}

fn required_test_instruction(
    testcase: &GeneratedTestCase,
    impl_ref: &str,
    test_index: usize,
) -> Result<String, DiffAnalysisError> {
    testcase
        .traceable_test_instruction_at(test_index)
        .ok_or_else(|| DiffAnalysisError::TestInstructionCountMismatch {
            details: format!(
                "missing traceable test instruction {} in {}",
                test_index, impl_ref
            ),
        })
}

fn required_register_context_display(
    contexts: &BTreeMap<String, RegisterContext>,
    impl_ref: &str,
    global_index: usize,
) -> Result<String, DiffAnalysisError> {
    let context =
        contexts
            .get(impl_ref)
            .ok_or_else(|| DiffAnalysisError::TestInstructionCountMismatch {
                details: format!(
                    "missing register context for instruction {} in {}",
                    global_index, impl_ref
                ),
            })?;
    Ok(format_register_context(context))
}

fn required_memory_context_display(
    contexts: &BTreeMap<String, MemoryContext>,
    impl_ref: &str,
    global_index: usize,
) -> Result<String, DiffAnalysisError> {
    let context =
        contexts
            .get(impl_ref)
            .ok_or_else(|| DiffAnalysisError::TestInstructionCountMismatch {
                details: format!(
                    "missing memory context for instruction {} in {}",
                    global_index, impl_ref
                ),
            })?;
    Ok(format_memory_context(context))
}

fn required_exception_cause_display(
    diff: &ExceptionDifference,
    impl_ref: &str,
) -> Result<String, DiffAnalysisError> {
    let causes = diff.per_impl.get(impl_ref).ok_or_else(|| {
        DiffAnalysisError::TestInstructionCountMismatch {
            details: format!(
                "missing exception cause entry for instruction {} in {}",
                diff.global_index, impl_ref
            ),
        }
    })?;
    Ok(if causes.is_empty() {
        "-".to_string()
    } else {
        causes
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("; ")
    })
}

fn required_write_register_list(
    diff: &WriteDifference,
    impl_ref: &str,
) -> Result<String, DiffAnalysisError> {
    let entries = diff.register_changes.get(impl_ref).ok_or_else(|| {
        DiffAnalysisError::TestInstructionCountMismatch {
            details: format!(
                "missing register write entry for instruction {} in {}",
                diff.global_index, impl_ref
            ),
        }
    })?;
    Ok(format_register_list(entries))
}

fn required_write_memory_list(
    diff: &WriteDifference,
    impl_ref: &str,
) -> Result<String, DiffAnalysisError> {
    let entries = diff.memory_changes.get(impl_ref).ok_or_else(|| {
        DiffAnalysisError::TestInstructionCountMismatch {
            details: format!(
                "missing memory write entry for instruction {} in {}",
                diff.global_index, impl_ref
            ),
        }
    })?;
    Ok(format_memory_list(entries))
}

fn write_exception_table_header(out: &mut String) {
    writeln!(
        out,
        "| 核心 | 指令 | 寄存器上文 | 内存上文 | 异常 |\n|------|------|------------|------------|------|"
    )
    .unwrap();
}

fn write_write_table_header(out: &mut String) {
    writeln!(
        out,
        "| 核心 | 指令 | 寄存器上文 | 内存上文 | 寄存器写入 | 内存写入 |\n|------|------|------------|------------|------------|----------|"
    )
    .unwrap();
}

fn write_exception_rows(
    out: &mut String,
    testcase: &GeneratedTestCase,
    diff: &ExceptionDifference,
    impl_order: &[String],
) -> Result<(), DiffAnalysisError> {
    for impl_ref in impl_order {
        let inst = required_test_instruction(testcase, impl_ref, diff.test_index)?;
        let register_context = required_register_context_display(
            &diff.register_contexts,
            impl_ref,
            diff.global_index,
        )?;
        let memory_context =
            required_memory_context_display(&diff.memory_contexts, impl_ref, diff.global_index)?;
        let causes = required_exception_cause_display(diff, impl_ref)?;
        writeln!(
            out,
            "| {} | `{}` | {} | {} | {} |",
            impl_ref, inst, register_context, memory_context, causes
        )
        .unwrap();
    }
    writeln!(out).unwrap();
    Ok(())
}

fn write_write_rows(
    out: &mut String,
    testcase: &GeneratedTestCase,
    diff: &WriteDifference,
    impl_order: &[String],
) -> Result<(), DiffAnalysisError> {
    for impl_ref in impl_order {
        let inst = required_test_instruction(testcase, impl_ref, diff.test_index)?;
        let register_context = required_register_context_display(
            &diff.register_contexts,
            impl_ref,
            diff.global_index,
        )?;
        let memory_context =
            required_memory_context_display(&diff.memory_contexts, impl_ref, diff.global_index)?;
        let regs = required_write_register_list(diff, impl_ref)?;
        let mems = required_write_memory_list(diff, impl_ref)?;
        writeln!(
            out,
            "| {} | `{}` | {} | {} | {} | {} |",
            impl_ref, inst, register_context, memory_context, regs, mems
        )
        .unwrap();
    }
    writeln!(out).unwrap();
    Ok(())
}

use super::{
    dedup::{DiffDedupOutcome, DiffDedupStatus},
    detection::{ExceptionDifference, WriteDifference},
    normalize::{WriteEffect, determine_test_length, test_instruction_location},
    report_io::{json_sidecar_path, write_json_report, write_string_report},
    types::DiffAnalysisError,
    verification::{
        InitializationMismatchData, InitializationSummary, classify_initialization_mismatch,
    },
};

const DIFF_REPORT_SCHEMA_VERSION: u32 = 2;

#[derive(Debug, Serialize)]
struct DedupOutcomeReport {
    auto_tag: String,
    scope: String,
    family_fingerprint: String,
    strict_fingerprint: String,
    status: String,
    previous_count: Option<usize>,
    first_seen_run_root: Option<String>,
    first_seen_report_path: Option<String>,
    database_path: String,
    collision_guard: String,
    malformed_records_ignored: usize,
}

#[derive(Debug, Serialize)]
struct ExceptionDiffReport {
    test_index: usize,
    global_index: usize,
    instruction: String,
    dedup: Option<DedupOutcomeReport>,
    rows: Vec<ExceptionDiffRowReport>,
}

#[derive(Debug, Serialize)]
struct ExceptionDiffRowReport {
    core_id: String,
    instruction: String,
    register_context: String,
    memory_context: String,
    exceptions: Vec<String>,
}

#[derive(Debug, Serialize)]
struct ExceptionReport {
    schema_version: u32,
    report_type: &'static str,
    markdown_path: String,
    original_test_instruction_count: Option<usize>,
    final_test_instruction_count: Option<usize>,
    removed_count: Option<usize>,
    differences: Vec<ExceptionDiffReport>,
}

#[derive(Debug, Serialize)]
struct WriteDiffReport {
    test_index: usize,
    global_index: usize,
    instruction: String,
    classification: String,
    cause_detail: Option<String>,
    dedup: Option<DedupOutcomeReport>,
    rows: Vec<WriteDiffRowReport>,
}

#[derive(Debug, Serialize)]
struct WriteDiffRowReport {
    core_id: String,
    instruction: String,
    register_context: String,
    memory_context: String,
    register_writes: Vec<RegisterWriteReport>,
    memory_writes: Vec<MemoryWriteReport>,
}

#[derive(Debug, Serialize)]
struct RegisterWriteReport {
    name: String,
    value: u128,
}

#[derive(Debug, Serialize)]
struct MemoryWriteReport {
    address: u64,
    value: u8,
}

#[derive(Debug, Serialize)]
struct WriteReport {
    schema_version: u32,
    report_type: &'static str,
    markdown_path: String,
    original_test_instruction_count: Option<usize>,
    final_test_instruction_count: Option<usize>,
    removed_count: Option<usize>,
    extra_history_removed_count: Option<usize>,
    differences: Vec<WriteDiffReport>,
}

#[derive(Debug, Serialize)]
struct SimpleReport {
    schema_version: u32,
    report_type: &'static str,
    markdown_path: String,
    fields: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Serialize)]
struct ExecutionStateReport {
    schema_version: u32,
    report_type: &'static str,
    markdown_path: String,
    test_instruction_count: usize,
    core_ids: Vec<String>,
    initialization: InitializationStateReport,
    core_summaries: Vec<CoreExecutionSummaryReport>,
    initialization_failure: Option<InitializationFailureReport>,
}

#[derive(Debug, Serialize)]
struct InitializationStateReport {
    status: String,
    detail: String,
}

#[derive(Debug, Serialize)]
struct InitializationFailureReport {
    instruction_index: usize,
    category: String,
    fingerprint: String,
    reason: String,
    dedup: Option<DedupOutcomeReport>,
    rows: Vec<InitializationFailureRowReport>,
}

#[derive(Debug, Serialize)]
struct InitializationFailureRowReport {
    core_id: String,
    instruction: String,
    register_writes: Vec<RegisterWriteReport>,
    memory_writes: Vec<MemoryWriteReport>,
}

#[derive(Debug, Serialize)]
struct CoreExecutionSummaryReport {
    core_id: String,
    duration_seconds: Option<f64>,
    exception_count: usize,
    instructions_with_writes: usize,
}

#[derive(Debug, Serialize)]
struct FinalDiffSummaryReport {
    schema_version: u32,
    report_type: &'static str,
    markdown_path: String,
    initial_test_instruction_count: usize,
    final_test_instruction_count: usize,
    exception_removal_rounds: usize,
    write_removal_rounds: usize,
    difference_detected: bool,
    performance_rows: Vec<FinalPerfRowReport>,
}

#[derive(Debug, Serialize)]
struct FinalPerfRowReport {
    core_id: String,
    global_cycles: Option<u64>,
    global_cycles_delta_from_min: Option<u64>,
    aggregate_roi_cycles: Option<u64>,
    aggregate_roi_ipc: Option<f64>,
    hart: Option<u32>,
    roi_start_cycle: Option<u64>,
    roi_end_cycle: Option<u64>,
    roi_cycles: Option<u64>,
    roi_cycles_delta_from_min: Option<u64>,
    retired_in_roi: Option<u64>,
    payload_terminal_count: Option<u64>,
    trap_count: Option<u64>,
    roi_ipc: Option<f64>,
    roi_cpi: Option<f64>,
    mcycle: Option<u64>,
    mcycle_delta_from_min: Option<u64>,
    minstret: Option<u64>,
    minstret_delta_from_min: Option<u64>,
    cpi: Option<f64>,
}

fn report_path_string(path: &Path) -> String {
    path.display().to_string()
}

fn write_json_sidecar<T: Serialize + ?Sized>(
    markdown_path: &Path,
    value: &T,
) -> Result<(), DiffAnalysisError> {
    write_json_report(&json_sidecar_path(markdown_path), value)
}

fn dedup_outcome_report(outcome: &DiffDedupOutcome) -> DedupOutcomeReport {
    let (status, previous_count, first_seen_run_root, first_seen_report_path) =
        match &outcome.status {
            DiffDedupStatus::FirstSeen => ("first_seen".to_string(), None, None, None),
            DiffDedupStatus::Duplicate {
                previous_count,
                first_seen_run_root,
                first_seen_report_path,
            } => (
                "duplicate".to_string(),
                Some(*previous_count),
                first_seen_run_root.clone(),
                first_seen_report_path.clone(),
            ),
        };

    DedupOutcomeReport {
        auto_tag: outcome.event.auto_tag.clone(),
        scope: outcome.event.scope.clone(),
        family_fingerprint: outcome.event.family_fingerprint.clone(),
        strict_fingerprint: outcome.event.strict_fingerprint.clone(),
        status,
        previous_count,
        first_seen_run_root,
        first_seen_report_path,
        database_path: outcome.database_path.display().to_string(),
        collision_guard: outcome.event.collision_guard.to_string(),
        malformed_records_ignored: outcome.malformed_records_ignored,
    }
}

fn register_writes_report(entries: &[(String, u128)]) -> Vec<RegisterWriteReport> {
    entries
        .iter()
        .map(|(name, value)| RegisterWriteReport {
            name: name.clone(),
            value: *value,
        })
        .collect()
}

fn memory_writes_report(entries: &[(u64, u8)]) -> Vec<MemoryWriteReport> {
    entries
        .iter()
        .map(|(address, value)| MemoryWriteReport {
            address: *address,
            value: *value,
        })
        .collect()
}

fn representative_test_instruction(
    testcase: &GeneratedTestCase,
    impl_order: &[String],
    test_index: usize,
) -> Result<String, DiffAnalysisError> {
    let impl_ref =
        impl_order
            .first()
            .ok_or_else(|| DiffAnalysisError::TestInstructionCountMismatch {
                details: "no RISC-V cores available".to_string(),
            })?;
    required_test_instruction(testcase, impl_ref, test_index)
}

fn exception_diff_report(
    testcase: &GeneratedTestCase,
    diff: &ExceptionDifference,
    dedup_outcome: Option<&DiffDedupOutcome>,
    impl_order: &[String],
) -> Result<ExceptionDiffReport, DiffAnalysisError> {
    let instruction = representative_test_instruction(testcase, impl_order, diff.test_index)?;
    let mut rows = Vec::with_capacity(impl_order.len());
    for impl_ref in impl_order {
        rows.push(ExceptionDiffRowReport {
            core_id: impl_ref.clone(),
            instruction: required_test_instruction(testcase, impl_ref, diff.test_index)?,
            register_context: required_register_context_display(
                &diff.register_contexts,
                impl_ref,
                diff.global_index,
            )?,
            memory_context: required_memory_context_display(
                &diff.memory_contexts,
                impl_ref,
                diff.global_index,
            )?,
            exceptions: diff
                .per_impl
                .get(impl_ref)
                .ok_or_else(|| DiffAnalysisError::TestInstructionCountMismatch {
                    details: format!(
                        "missing exception cause entry for instruction {} in {}",
                        diff.global_index, impl_ref
                    ),
                })?
                .iter()
                .map(ToString::to_string)
                .collect(),
        });
    }

    Ok(ExceptionDiffReport {
        test_index: diff.test_index,
        global_index: diff.global_index,
        instruction,
        dedup: dedup_outcome.map(dedup_outcome_report),
        rows,
    })
}

fn write_diff_report(
    testcase: &GeneratedTestCase,
    diff: &WriteDifference,
    classification: impl Into<String>,
    cause_detail: Option<String>,
    dedup_outcome: Option<&DiffDedupOutcome>,
    impl_order: &[String],
) -> Result<WriteDiffReport, DiffAnalysisError> {
    let instruction = representative_test_instruction(testcase, impl_order, diff.test_index)?;
    let mut rows = Vec::with_capacity(impl_order.len());
    for impl_ref in impl_order {
        let register_changes = diff.register_changes.get(impl_ref).ok_or_else(|| {
            DiffAnalysisError::TestInstructionCountMismatch {
                details: format!(
                    "missing register write entry for instruction {} in {}",
                    diff.global_index, impl_ref
                ),
            }
        })?;
        let memory_changes = diff.memory_changes.get(impl_ref).ok_or_else(|| {
            DiffAnalysisError::TestInstructionCountMismatch {
                details: format!(
                    "missing memory write entry for instruction {} in {}",
                    diff.global_index, impl_ref
                ),
            }
        })?;

        rows.push(WriteDiffRowReport {
            core_id: impl_ref.clone(),
            instruction: required_test_instruction(testcase, impl_ref, diff.test_index)?,
            register_context: required_register_context_display(
                &diff.register_contexts,
                impl_ref,
                diff.global_index,
            )?,
            memory_context: required_memory_context_display(
                &diff.memory_contexts,
                impl_ref,
                diff.global_index,
            )?,
            register_writes: register_writes_report(register_changes),
            memory_writes: memory_writes_report(memory_changes),
        });
    }

    Ok(WriteDiffReport {
        test_index: diff.test_index,
        global_index: diff.global_index,
        instruction,
        classification: classification.into(),
        cause_detail,
        dedup: dedup_outcome.map(dedup_outcome_report),
        rows,
    })
}

fn simple_report(
    path: &Path,
    report_type: &'static str,
    fields: BTreeMap<String, serde_json::Value>,
) -> SimpleReport {
    SimpleReport {
        schema_version: DIFF_REPORT_SCHEMA_VERSION,
        report_type,
        markdown_path: report_path_string(path),
        fields,
    }
}

pub(crate) enum ExecutionSummaryInitialization<'a> {
    Verified(&'a InitializationSummary),
    Failed {
        mismatch: &'a InitializationMismatchData,
        dedup_outcome: Option<&'a DiffDedupOutcome>,
    },
}

fn write_initialization_failure_details(
    out: &mut String,
    testcase: &GeneratedTestCase,
    impl_order: &[String],
    mismatch: &InitializationMismatchData,
    dedup_outcome: Option<&DiffDedupOutcome>,
) {
    let marker = classify_initialization_mismatch(mismatch);
    writeln!(
        out,
        "## Initialization Failure\n\n- Failing init instruction index: {}\n- BUG category: `{}`\n- BUG fingerprint: `{}`\n- Reason: {}\n",
        mismatch.instruction_index, marker.tag, marker.fingerprint, mismatch.reason
    )
    .unwrap();
    if let Some(outcome) = dedup_outcome {
        write_dedup_outcome(out, outcome);
    } else {
        writeln!(out, "- 自动去重：未启用\n").unwrap();
    }
    writeln!(
        out,
        "| Implementation | Init Instruction | Register Writes | Memory Writes |"
    )
    .unwrap();
    writeln!(
        out,
        "|------|------------------|-----------------|---------------|"
    )
    .unwrap();

    for impl_ref in impl_order {
        let instruction = testcase
            .init_rendered_line_at_of(impl_ref, mismatch.instruction_index)
            .unwrap_or_else(|| "-".to_string());
        let regs = mismatch
            .per_impl_registers
            .get(impl_ref)
            .map(|entries| format_register_list(entries))
            .unwrap_or_else(|| "-".to_string());
        let mems = mismatch
            .per_impl_memory
            .get(impl_ref)
            .map(|entries| format_memory_list(entries))
            .unwrap_or_else(|| "-".to_string());
        writeln!(
            out,
            "| {} | `{}` | {} | {} |",
            impl_ref, instruction, regs, mems
        )
        .unwrap();
    }
}

pub(crate) fn write_exception_report(
    path: &Path,
    previous_testcase: &GeneratedTestCase,
    current_testcase: &GeneratedTestCase,
    differences: &[(ExceptionDifference, Option<DiffDedupOutcome>)],
    removed_count: usize,
    impl_order: &[String],
) -> Result<(), DiffAnalysisError> {
    let mut content = String::new();
    let old_len = determine_test_length(impl_order, previous_testcase)?;
    let new_len = determine_test_length(impl_order, current_testcase)?;

    writeln!(
        &mut content,
        "# 首个异常触发差异报告\n\n- 策略：在第一个异常触发分歧处停止本次执行；若启用归约，只删除该目标的结构胶囊并重新执行新的 testcase\n- 原测试指令数量：{}\n- 记录分歧数量：{}\n- 实际删除原测试指令数量：{}\n- 归约后测试指令数量：{}\n",
        old_len,
        differences.len(),
        removed_count,
        new_len
    )
    .unwrap();

    for (diff, dedup_outcome) in differences {
        writeln!(
            &mut content,
            "## 测试指令 #{} （全局索引 {}）\n",
            diff.test_index, diff.global_index
        )
        .unwrap();
        if let Some(outcome) = dedup_outcome {
            write_dedup_outcome(&mut content, outcome);
        } else {
            writeln!(&mut content, "- 自动去重：未启用\n").unwrap();
        }
        write_exception_table_header(&mut content);
        write_exception_rows(&mut content, previous_testcase, diff, impl_order)?;
    }

    let json_report = ExceptionReport {
        schema_version: DIFF_REPORT_SCHEMA_VERSION,
        report_type: "exception_removal",
        markdown_path: report_path_string(path),
        original_test_instruction_count: Some(old_len),
        final_test_instruction_count: Some(new_len),
        removed_count: Some(removed_count),
        differences: differences
            .iter()
            .map(|(diff, dedup)| {
                exception_diff_report(previous_testcase, diff, dedup.as_ref(), impl_order)
            })
            .collect::<Result<Vec<_>, _>>()?,
    };

    write_string_report(path, content)?;
    write_json_sidecar(path, &json_report)
}

pub(crate) fn write_exception_cause_report(
    path: &Path,
    testcase: &GeneratedTestCase,
    differences: &[(ExceptionDifference, Option<DiffDedupOutcome>)],
    impl_order: &[String],
) -> Result<(), DiffAnalysisError> {
    let test_len = determine_test_length(impl_order, testcase)?;
    let mut content = String::new();
    writeln!(
        &mut content,
        "# 异常原因差异报告\n\n- 测试指令数量：{}\n- 异常原因差异数量：{}\n",
        test_len,
        differences.len()
    )
    .unwrap();

    for (diff, dedup_outcome) in differences {
        writeln!(
            &mut content,
            "## 测试指令 #{} （全局索引 {}）\n",
            diff.test_index, diff.global_index
        )
        .unwrap();
        if let Some(outcome) = dedup_outcome {
            write_dedup_outcome(&mut content, outcome);
        } else {
            writeln!(&mut content, "- 自动去重：未启用\n").unwrap();
        }
        write_exception_table_header(&mut content);
        write_exception_rows(&mut content, testcase, diff, impl_order)?;
    }

    let json_report = ExceptionReport {
        schema_version: DIFF_REPORT_SCHEMA_VERSION,
        report_type: "exception_cause",
        markdown_path: report_path_string(path),
        original_test_instruction_count: Some(test_len),
        final_test_instruction_count: None,
        removed_count: None,
        differences: differences
            .iter()
            .map(|(diff, dedup)| exception_diff_report(testcase, diff, dedup.as_ref(), impl_order))
            .collect::<Result<Vec<_>, _>>()?,
    };

    write_string_report(path, content)?;
    write_json_sidecar(path, &json_report)
}

pub(crate) fn write_exception_trigger_report(
    path: &Path,
    testcase: &GeneratedTestCase,
    differences: &[(ExceptionDifference, Option<DiffDedupOutcome>)],
    impl_order: &[String],
) -> Result<(), DiffAnalysisError> {
    let test_len = determine_test_length(impl_order, testcase)?;
    let mut content = String::new();
    writeln!(
        &mut content,
        "# 异常触发差异报告\n\n- 测试指令数量：{}\n- 未剔除异常触发差异数量：{}\n- 策略：当前自动筛选只剔除 `0x2` illegal instruction 触发差异；其他异常触发差异保留为报告。\n",
        test_len,
        differences.len()
    )
    .unwrap();

    for (diff, dedup_outcome) in differences {
        writeln!(
            &mut content,
            "## 测试指令 #{} （全局索引 {}）\n",
            diff.test_index, diff.global_index
        )
        .unwrap();
        if let Some(outcome) = dedup_outcome {
            write_dedup_outcome(&mut content, outcome);
        } else {
            writeln!(&mut content, "- 自动去重：未启用\n").unwrap();
        }
        write_exception_table_header(&mut content);
        write_exception_rows(&mut content, testcase, diff, impl_order)?;
    }

    let json_report = ExceptionReport {
        schema_version: DIFF_REPORT_SCHEMA_VERSION,
        report_type: "exception_trigger",
        markdown_path: report_path_string(path),
        original_test_instruction_count: Some(test_len),
        final_test_instruction_count: None,
        removed_count: None,
        differences: differences
            .iter()
            .map(|(diff, dedup)| exception_diff_report(testcase, diff, dedup.as_ref(), impl_order))
            .collect::<Result<Vec<_>, _>>()?,
    };

    write_string_report(path, content)?;
    write_json_sidecar(path, &json_report)
}

pub(crate) fn write_write_report(
    path: &Path,
    previous_testcase: &GeneratedTestCase,
    current_testcase: &GeneratedTestCase,
    differences: &[(WriteDifference, Option<DiffDedupOutcome>)],
    removed_count: usize,
    impl_order: &[String],
) -> Result<(), DiffAnalysisError> {
    let mut content = String::new();
    let old_len = determine_test_length(impl_order, previous_testcase)?;
    let new_len = determine_test_length(impl_order, current_testcase)?;
    let extra_removed = removed_count.saturating_sub(differences.len());

    writeln!(
        &mut content,
        "# 首个写差异移除报告\n\n- 策略：只定位当前完整执行发现的第一个可报告写差异；后续写入可能是该根因造成的级联，不作为独立目标\n- 原测试指令数量：{}\n- 移除数量：{}\n- 移除后测试指令数量：{}\n",
        old_len, removed_count, new_len
    )
    .unwrap();
    if extra_removed > 0 {
        writeln!(&mut content, "- 其中历史指令额外移除：{}\n", extra_removed).unwrap();
    }

    for (diff, dedup_outcome) in differences.iter() {
        writeln!(
            &mut content,
            "## 测试指令 #{}, 全局索引 {}\n",
            diff.test_index, diff.global_index
        )
        .unwrap();
        let classification = describe_write_difference_pattern(diff, impl_order)?;
        writeln!(&mut content, "- 分类：{}\n", classification).unwrap();
        if let Some(outcome) = dedup_outcome {
            write_dedup_outcome(&mut content, outcome);
        } else {
            writeln!(&mut content, "- 自动去重：未启用\n").unwrap();
        }
        write_write_table_header(&mut content);
        write_write_rows(&mut content, previous_testcase, diff, impl_order)?;
    }

    let json_report = WriteReport {
        schema_version: DIFF_REPORT_SCHEMA_VERSION,
        report_type: "write_removal",
        markdown_path: report_path_string(path),
        original_test_instruction_count: Some(old_len),
        final_test_instruction_count: Some(new_len),
        removed_count: Some(removed_count),
        extra_history_removed_count: Some(extra_removed),
        differences: differences
            .iter()
            .map(|(diff, dedup)| {
                Ok(write_diff_report(
                    previous_testcase,
                    diff,
                    describe_write_difference_pattern(diff, impl_order)?,
                    None,
                    dedup.as_ref(),
                    impl_order,
                )?)
            })
            .collect::<Result<Vec<_>, DiffAnalysisError>>()?,
    };

    write_string_report(path, content)?;
    write_json_sidecar(path, &json_report)
}

fn write_dedup_outcome(out: &mut String, outcome: &DiffDedupOutcome) {
    let status = match &outcome.status {
        DiffDedupStatus::FirstSeen => "首次出现".to_string(),
        DiffDedupStatus::Duplicate {
            previous_count,
            first_seen_run_root,
            first_seen_report_path,
        } => {
            let mut text = format!("重复；此前已出现 {} 次", previous_count);
            if let Some(path) = first_seen_run_root {
                text.push_str(&format!("；首次 run `{}`", path));
            }
            if let Some(path) = first_seen_report_path {
                text.push_str(&format!("；首次报告 `{}`", path));
            }
            text
        }
    };

    writeln!(out, "- 自动标签：`{}`", outcome.event.auto_tag).unwrap();
    writeln!(out, "- 去重作用域：`{}`", outcome.event.scope).unwrap();
    writeln!(out, "- 去重 family：`{}`", outcome.event.family_fingerprint).unwrap();
    writeln!(out, "- 去重 strict：`{}`", outcome.event.strict_fingerprint).unwrap();
    writeln!(out, "- 去重状态：{}", status).unwrap();
    writeln!(out, "- 去重库：`{}`", outcome.database_path.display()).unwrap();
    writeln!(out, "- 碰撞保护：{}", outcome.event.collision_guard).unwrap();
    if outcome.malformed_records_ignored > 0 {
        writeln!(
            out,
            "- 去重库警告：忽略了 {} 条无法解析的历史记录",
            outcome.malformed_records_ignored
        )
        .unwrap();
    }
    writeln!(out).unwrap();
}

pub(crate) fn write_single_instruction_diff_report(
    path: &Path,
    testcase: &GeneratedTestCase,
    difference: &WriteDifference,
    impl_order: &[String],
    cause_detail: &str,
) -> Result<(), DiffAnalysisError> {
    let mut content = String::new();
    writeln!(
        &mut content,
        "# 单指令差异报告\n\n- 定位结论：{}\n- 测试指令索引：{}\n- 全局索引：{}\n",
        cause_detail, difference.test_index, difference.global_index
    )
    .unwrap();

    write_write_table_header(&mut content);
    write_write_rows(&mut content, testcase, difference, impl_order)?;

    let json_report = WriteReport {
        schema_version: DIFF_REPORT_SCHEMA_VERSION,
        report_type: "single_instruction_diff",
        markdown_path: report_path_string(path),
        original_test_instruction_count: Some(determine_test_length(impl_order, testcase)?),
        final_test_instruction_count: None,
        removed_count: None,
        extra_history_removed_count: None,
        differences: vec![write_diff_report(
            testcase,
            difference,
            describe_write_difference_pattern(difference, impl_order)?,
            Some(cause_detail.to_string()),
            None,
            impl_order,
        )?],
    };

    write_string_report(path, content)?;
    write_json_sidecar(path, &json_report)
}

pub(crate) fn write_single_instruction_diff_failure_report(
    path: &Path,
    testcase: &GeneratedTestCase,
    difference: &WriteDifference,
    impl_order: &[String],
    expected_index: usize,
    failure_reason: &str,
) -> Result<(), DiffAnalysisError> {
    let actual_global = difference.global_index;
    let actual_index = difference.test_index;
    let expected_global =
        test_instruction_location(impl_order, testcase, expected_index)?.global_index;

    let mut content = String::new();
    writeln!(
        &mut content,
        "# 单指令差异报告（失败）\n\n- 目标测试指令索引：{}\n- 实际首个差异索引：{}\n- 目标全局索引：{}\n- 实际全局索引：{}\n- 失败原因：{}\n",
        expected_index,
        actual_index,
        expected_global,
        actual_global,
        failure_reason
    )
    .unwrap();

    writeln!(
        &mut content,
        "- 后续动作：由于单指令差异复现未建立有效证据，分析流程会保守地只移除目标指令；该报告不把这次失败等同于“已证明是单指令问题”。\n"
    )
    .unwrap();

    // 保留证据：各核心在目标指令上观察到的寄存器/内存上下文与写入差异。
    // Evidence: per-core register/memory context and observed write differences on the target.
    let has_write_rows = impl_order.iter().all(|impl_ref| {
        difference.register_changes.contains_key(impl_ref)
            && difference.memory_changes.contains_key(impl_ref)
    });
    if has_write_rows {
        write_write_table_header(&mut content);
        write_write_rows(&mut content, testcase, difference, impl_order)?;
    } else {
        writeln!(
            &mut content,
            "| 核心 | 寄存器上文 | 内存上文 |\n|------|------------|------------|"
        )
        .unwrap();
        for impl_ref in impl_order {
            let register_context = required_register_context_display(
                &difference.register_contexts,
                impl_ref,
                difference.global_index,
            )?;
            let memory_context = required_memory_context_display(
                &difference.memory_contexts,
                impl_ref,
                difference.global_index,
            )?;
            writeln!(
                &mut content,
                "| {} | {} | {} |",
                impl_ref, register_context, memory_context
            )
            .unwrap();
        }
        writeln!(&mut content).unwrap();
    }

    // 保留证据：目标指令所在的结构胶囊（pre/main/post）展开，说明复现失败的上下文。
    // Evidence: the structural capsule containing the target, so the failure is anchored to the
    // instruction capsule it belonged to (e.g. the LR/SC reservation pair).
    let capsule_lines: Vec<String> = testcase
        .test_capsule_at(expected_index)
        .map(|(capsule, _)| {
            capsule
                .pre_instructions
                .iter()
                .chain(std::iter::once(&capsule.instruction))
                .chain(capsule.post_instructions.iter())
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default();
    if !capsule_lines.is_empty() {
        writeln!(&mut content, "- 目标所在结构胶囊：").unwrap();
        for line in &capsule_lines {
            writeln!(&mut content, "  - `{}`", line).unwrap();
        }
        writeln!(&mut content).unwrap();
    }

    let mut fields = BTreeMap::from([
        (
            "target_test_instruction_index".to_string(),
            serde_json::json!(expected_index),
        ),
        (
            "actual_first_difference_test_index".to_string(),
            serde_json::json!(actual_index),
        ),
        (
            "target_global_index".to_string(),
            serde_json::json!(expected_global),
        ),
        (
            "actual_global_index".to_string(),
            serde_json::json!(actual_global),
        ),
        (
            "failure_reason".to_string(),
            serde_json::json!(failure_reason),
        ),
    ]);
    let mut rows = Vec::new();
    for impl_ref in impl_order {
        let register_changes = difference.register_changes.get(impl_ref);
        let memory_changes = difference.memory_changes.get(impl_ref);
        rows.push(serde_json::json!({
            "core_id": impl_ref,
            "instruction": required_test_instruction(testcase, impl_ref, expected_index)
                .unwrap_or_default(),
            "register_context": difference
                .register_contexts
                .get(impl_ref)
                .map(format_register_context)
                .unwrap_or_default(),
            "memory_context": difference
                .memory_contexts
                .get(impl_ref)
                .map(format_memory_context)
                .unwrap_or_default(),
            "register_writes": register_changes
                .map(|entries| register_writes_report(entries))
                .unwrap_or_default(),
            "memory_writes": memory_changes
                .map(|entries| memory_writes_report(entries))
                .unwrap_or_default(),
        }));
    }
    fields.insert("rows".to_string(), serde_json::json!(rows));
    fields.insert("capsule".to_string(), serde_json::json!(capsule_lines));
    let json_report = simple_report(path, "single_instruction_diff_failure", fields);

    write_string_report(path, content)?;
    write_json_sidecar(path, &json_report)
}

pub(crate) fn write_history_dependent_diff_failure_report(
    path: &Path,
    difference: &WriteDifference,
    reason: &str,
) -> Result<(), DiffAnalysisError> {
    let mut content = String::new();
    writeln!(
        &mut content,
        "# 历史依赖差异报告（失败）\n\n- 测试指令索引：{}\n- 全局索引：{}\n- 失败原因：{}\n",
        difference.test_index, difference.global_index, reason
    )
    .unwrap();

    writeln!(
        &mut content,
        "| 核心 | 寄存器写入 | 内存写入 |\n|------|------------|----------|"
    )
    .unwrap();

    for (impl_ref, regs) in &difference.register_changes {
        let mems = required_write_memory_list(difference, impl_ref)?;
        let regs_fmt = format_register_list(regs);
        writeln!(
            &mut content,
            "| {} | {} | {} |",
            impl_ref,
            if regs_fmt.is_empty() {
                "-".to_string()
            } else {
                regs_fmt
            },
            if mems.is_empty() {
                "-".to_string()
            } else {
                mems
            }
        )
        .unwrap();
    }
    writeln!(&mut content).unwrap();

    let mut rows = Vec::new();
    for impl_ref in difference.register_changes.keys() {
        let regs = difference
            .register_changes
            .get(impl_ref)
            .map(|entries| register_writes_report(entries))
            .unwrap_or_default();
        let mems = difference
            .memory_changes
            .get(impl_ref)
            .map(|entries| memory_writes_report(entries))
            .unwrap_or_default();
        rows.push(serde_json::json!({
            "core_id": impl_ref,
            "register_writes": regs,
            "memory_writes": mems,
        }));
    }
    let fields = BTreeMap::from([
        (
            "test_index".to_string(),
            serde_json::json!(difference.test_index),
        ),
        (
            "global_index".to_string(),
            serde_json::json!(difference.global_index),
        ),
        ("failure_reason".to_string(), serde_json::json!(reason)),
        ("rows".to_string(), serde_json::Value::Array(rows)),
    ]);
    let json_report = simple_report(path, "history_dependent_diff_failure", fields);

    write_string_report(path, content)?;
    write_json_sidecar(path, &json_report)
}

pub(crate) fn write_history_dependent_diff_report(
    path: &Path,
    original_difference: &WriteDifference,
    minimized_start: usize,
    original_target_index: usize,
    minimized_testcase: &GeneratedTestCase,
    minimized_difference: Option<&WriteDifference>,
    impl_order: &[String],
) -> Result<(), DiffAnalysisError> {
    let mut content = String::new();
    writeln!(
        &mut content,
        "# 历史依赖差异报告\n\n- 原始全局索引：{}\n- 原始测试指令索引：{}\n- 定位后保留的历史起点：{}\n- 依赖历史指令数量：{}\n- 状态补偿：已合并被移除指令的最终寄存器/内存效果\n",
        original_difference.global_index,
        original_target_index,
        minimized_start,
        original_target_index.saturating_sub(minimized_start)
    )
    .unwrap();

    if let Some(diff) = minimized_difference {
        let classification = describe_write_difference_pattern(diff, impl_order);
        writeln!(&mut content, "- 分类：{}\n", classification?).unwrap();
        write_write_table_header(&mut content);
        write_write_rows(&mut content, minimized_testcase, diff, impl_order)?;
    } else {
        writeln!(
            &mut content,
            "> 警告：历史依赖差异定位后的用例未检测到目标写入差异，可能需要手动检查。"
        )
        .unwrap();
    }

    let mut fields = BTreeMap::from([
        (
            "original_global_index".to_string(),
            serde_json::json!(original_difference.global_index),
        ),
        (
            "original_target_index".to_string(),
            serde_json::json!(original_target_index),
        ),
        (
            "minimized_start".to_string(),
            serde_json::json!(minimized_start),
        ),
        (
            "history_instruction_count".to_string(),
            serde_json::json!(original_target_index.saturating_sub(minimized_start)),
        ),
    ]);
    if let Some(diff) = minimized_difference {
        fields.insert(
            "difference".to_string(),
            serde_json::to_value(write_diff_report(
                minimized_testcase,
                diff,
                describe_write_difference_pattern(diff, impl_order)?,
                None,
                None,
                impl_order,
            )?)?,
        );
    }
    let json_report = simple_report(path, "history_dependent_diff", fields);

    write_string_report(path, content)?;
    write_json_sidecar(path, &json_report)
}

pub(crate) fn write_history_candidate_report(
    path: &Path,
    original_start: usize,
    original_target_index: usize,
    candidate_target_index: usize,
    difference: Option<&WriteDifference>,
    testcase: &GeneratedTestCase,
    impl_order: &[String],
    cause_detail: &str,
) -> Result<(), DiffAnalysisError> {
    let mut content = String::new();
    let display_global =
        test_instruction_location(impl_order, testcase, candidate_target_index)?.global_index;

    match difference {
        Some(diff) => {
            let display_index = original_start + diff.test_index;
            writeln!(
                &mut content,
                "## 测试指令 #{}, 全局索引 {}\n",
                display_index, display_global
            )
            .unwrap();
            let classification = describe_write_difference_pattern(diff, impl_order)?;
            writeln!(&mut content, "- 分类：{}\n", classification).unwrap();
            writeln!(&mut content, "- {}\n", cause_detail).unwrap();
            write_write_table_header(&mut content);
            write_write_rows(&mut content, testcase, diff, impl_order)?;
        }
        None => {
            writeln!(
                &mut content,
                "## 测试指令 #{}, 全局索引 {}\n",
                original_target_index, display_global
            )
            .unwrap();
            if !cause_detail.is_empty() {
                writeln!(&mut content, "- {}\n", cause_detail).unwrap();
            }
            writeln!(&mut content, "> 在该候选用例中未检测到历史差异复现。").unwrap();
        }
    }

    let mut fields = BTreeMap::from([
        (
            "original_start".to_string(),
            serde_json::json!(original_start),
        ),
        (
            "original_target_index".to_string(),
            serde_json::json!(original_target_index),
        ),
        (
            "candidate_target_index".to_string(),
            serde_json::json!(candidate_target_index),
        ),
        (
            "display_global_index".to_string(),
            serde_json::json!(display_global),
        ),
        ("cause_detail".to_string(), serde_json::json!(cause_detail)),
    ]);
    if let Some(diff) = difference {
        fields.insert(
            "difference".to_string(),
            serde_json::to_value(write_diff_report(
                testcase,
                diff,
                describe_write_difference_pattern(diff, impl_order)?,
                Some(cause_detail.to_string()),
                None,
                impl_order,
            )?)?,
        );
    }
    let json_report = simple_report(path, "history_candidate", fields);

    write_string_report(path, content)?;
    write_json_sidecar(path, &json_report)
}

pub(crate) fn write_execution_state_report(
    path: &Path,
    testcase: &GeneratedTestCase,
    outputs: &HashMap<String, DiffExecutionView>,
    impl_order: &[String],
    timings: Option<&HashMap<String, Duration>>,
    initialization: Option<ExecutionSummaryInitialization<'_>>,
) -> Result<(), DiffAnalysisError> {
    let test_len = determine_test_length(impl_order, testcase)?;

    let mut content = String::new();
    let impl_list = if impl_order.is_empty() {
        "-".to_string()
    } else {
        impl_order.join(", ")
    };
    let (init_status, init_detail) = match &initialization {
        Some(ExecutionSummaryInitialization::Verified(summary)) => (
            "PASS",
            format!(
                "verified {} initialization instructions",
                summary.init_instruction_count
            ),
        ),
        Some(ExecutionSummaryInitialization::Failed { mismatch, .. }) => {
            ("FAIL", mismatch.reason.clone())
        }
        None => (
            "not rechecked",
            "this phase reuses the shared summary format".to_string(),
        ),
    };

    writeln!(
        &mut content,
        "# Execution Summary\n\n| Field | Value |\n|------|-------|\n| Test instructions | {} |\n| Cores | {} |\n| Initialization | {} |\n| Initialization detail | {} |\n",
        test_len, impl_list, init_status, init_detail
    )
    .unwrap();

    writeln!(&mut content, "## Core Overview\n").unwrap();
    writeln!(
        &mut content,
        "| Core | Duration (s) | Exception Count | Instructions With Writes |\n|------|--------------:|----------------:|-------------------------:|"
    )
    .unwrap();
    for impl_ref in impl_order {
        let ctx = required_output(outputs, impl_ref)?;
        let exception_count = ctx
            .logical_view
            .iter()
            .filter(|instruction| !instruction.exceptions.is_empty())
            .count();
        let write_count = ctx
            .logical_view
            .iter()
            .filter(|instruction| {
                !instruction.register_writes.is_empty() || !instruction.memory_writes.is_empty()
            })
            .count();
        let duration = timings
            .and_then(|per_impl| per_impl.get(impl_ref))
            .map(|elapsed| format!("{:.3}", elapsed.as_secs_f64()))
            .unwrap_or_else(|| "-".to_string());
        writeln!(
            &mut content,
            "| {} | {} | {} | {} |",
            impl_ref, duration, exception_count, write_count
        )
        .unwrap();
    }

    let initialization_failure = match &initialization {
        Some(ExecutionSummaryInitialization::Failed {
            mismatch,
            dedup_outcome,
        }) => {
            writeln!(&mut content).unwrap();
            write_initialization_failure_details(
                &mut content,
                testcase,
                impl_order,
                mismatch,
                *dedup_outcome,
            );
            let marker = classify_initialization_mismatch(mismatch);
            let rows = impl_order
                .iter()
                .map(|impl_ref| InitializationFailureRowReport {
                    core_id: impl_ref.clone(),
                    instruction: testcase
                        .init_rendered_line_at_of(impl_ref, mismatch.instruction_index)
                        .unwrap_or_else(|| "-".to_string()),
                    register_writes: mismatch
                        .per_impl_registers
                        .get(impl_ref)
                        .map(|entries| register_writes_report(entries))
                        .unwrap_or_default(),
                    memory_writes: mismatch
                        .per_impl_memory
                        .get(impl_ref)
                        .map(|entries| memory_writes_report(entries))
                        .unwrap_or_default(),
                })
                .collect();
            Some(InitializationFailureReport {
                instruction_index: mismatch.instruction_index,
                category: marker.tag.to_string(),
                fingerprint: marker.fingerprint,
                reason: mismatch.reason.clone(),
                dedup: dedup_outcome.map(dedup_outcome_report),
                rows,
            })
        }
        _ => None,
    };

    let core_summaries = impl_order
        .iter()
        .map(|impl_ref| {
            let ctx = required_output(outputs, impl_ref)?;
            let exception_count = ctx
                .logical_view
                .iter()
                .filter(|instruction| !instruction.exceptions.is_empty())
                .count();
            let write_count = ctx
                .logical_view
                .iter()
                .filter(|instruction| {
                    !instruction.register_writes.is_empty() || !instruction.memory_writes.is_empty()
                })
                .count();
            Ok(CoreExecutionSummaryReport {
                core_id: impl_ref.clone(),
                duration_seconds: timings
                    .and_then(|per_impl| per_impl.get(impl_ref))
                    .map(Duration::as_secs_f64),
                exception_count,
                instructions_with_writes: write_count,
            })
        })
        .collect::<Result<Vec<_>, DiffAnalysisError>>()?;

    let json_report = ExecutionStateReport {
        schema_version: DIFF_REPORT_SCHEMA_VERSION,
        report_type: "execution_state",
        markdown_path: report_path_string(path),
        test_instruction_count: test_len,
        core_ids: impl_order.to_vec(),
        initialization: InitializationStateReport {
            status: init_status.to_string(),
            detail: init_detail,
        },
        core_summaries,
        initialization_failure,
    };

    write_string_report(path, content)?;
    write_json_sidecar(path, &json_report)
}

pub(crate) fn write_final_summary(
    path: &Path,
    initial_testcase: &GeneratedTestCase,
    final_testcase: &GeneratedTestCase,
    final_outputs: &HashMap<String, ExecutionOutput>,
    impl_order: &[String],
    exception_rounds: usize,
    write_rounds: usize,
    difference_detected: bool,
) -> Result<(), DiffAnalysisError> {
    let initial_len = determine_test_length(impl_order, initial_testcase)?;
    let final_len = determine_test_length(impl_order, final_testcase)?;

    let mut content = String::new();
    writeln!(
        &mut content,
        "# Diff Analysis 最终报告\n\n- 初始测试指令数量：{}\n- 最终测试指令数量：{}\n- 是否发现差异：{}\n- 异常触发筛选移除轮次：{}\n- 写入差异移除轮次：{}\n",
        initial_len,
        final_len,
        if difference_detected { "是" } else { "否" },
        exception_rounds,
        write_rounds
    )
    .unwrap();

    // 这里是 best-effort 统计：某些核心可能完全没有 perf 指标。
    // This section is best-effort: metrics may be missing for some cores.
    writeln!(&mut content, "## 性能指标（best-effort）\n").unwrap();

    // 这些 baseline 用于可选的减法列，取所有核心中的最小值。
    // These baselines are used for optional subtraction columns and take the minimum across
    // cores.
    let mut global_cycle_baseline: Option<u64> = None;
    for impl_ref in impl_order {
        let output = required_raw_output(final_outputs, impl_ref)?;
        if let Some(value) = output.perf.global_cycles {
            global_cycle_baseline = Some(
                global_cycle_baseline
                    .map(|baseline| baseline.min(value))
                    .unwrap_or(value),
            );
        }
    }

    // Collect an independent mcycle/minstret baseline for every reported hart.
    let mut perf_harts = BTreeSet::new();
    let mut per_hart_baselines = BTreeMap::<u32, (Option<u64>, Option<u64>, Option<u64>)>::new();
    for impl_ref in impl_order {
        let output = required_raw_output(final_outputs, impl_ref)?;
        for (&hart_id, hart) in &output.perf.per_hart {
            perf_harts.insert(hart_id);
            let baseline = per_hart_baselines.entry(hart_id).or_default();
            if let Some(value) = hart.mcycle_delta() {
                baseline.0 = Some(
                    baseline
                        .0
                        .map(|current| current.min(value))
                        .unwrap_or(value),
                );
            }
            if let Some(value) = hart.minstret_delta() {
                baseline.1 = Some(
                    baseline
                        .1
                        .map(|current| current.min(value))
                        .unwrap_or(value),
                );
            }
            if let Some(value) = hart.normalized_roi_cycles() {
                baseline.2 = Some(
                    baseline
                        .2
                        .map(|current| current.min(value))
                        .unwrap_or(value),
                );
            }
        }
    }

    fn fmt_opt_u64(v: Option<u64>) -> String {
        v.map(|x| x.to_string()).unwrap_or_else(|| "-".to_string())
    }

    fn fmt_delta(v: Option<u64>, baseline: Option<u64>) -> String {
        match (v, baseline) {
            (Some(value), Some(base)) => value.saturating_sub(base).to_string(),
            _ => "-".to_string(),
        }
    }

    fn fmt_opt_f64(v: Option<f64>) -> String {
        v.map(|x| format!("{:.4}", x))
            .unwrap_or_else(|| "-".to_string())
    }

    writeln!(
        &mut content,
        "| 核心 | global_cycles | global_cycles - min | aggregate ROI cycles | aggregate IPC | hart | ROI start | ROI end | ROI cycles | ROI cycles - min | retired in ROI | payload terminals | traps | ROI IPC | ROI CPI | mcycle | mcycle - min | minstret | minstret - min | CSR CPI |\n|------|-------------:|-------------------:|---------------------:|--------------:|-----:|----------:|--------:|-----------:|-----------------:|---------------:|------------------:|------:|--------:|--------:|-------:|-------------:|---------:|---------------:|--------:|"
    )
    .unwrap();

    let mut performance_rows = Vec::new();
    for impl_ref in impl_order {
        let output = required_raw_output(final_outputs, impl_ref)?;
        let global_cycles = output.perf.global_cycles;
        let global_cycles_delta = fmt_delta(global_cycles, global_cycle_baseline);
        let global_cycles_delta_value = global_cycles
            .zip(global_cycle_baseline)
            .map(|(value, base)| value.saturating_sub(base));
        let aggregate_roi_cycles = output
            .perf
            .aggregate_roi_window()
            .map(|(_, _, cycles)| cycles);
        let aggregate_roi_ipc = output.perf.aggregate_roi_ipc();

        // 即使某个核心完全没有 perf 数据，也仍然输出一行，避免整张表缺项。
        // If perf is missing entirely, still emit a single row.
        let mut emitted_any = false;
        for &hart in &perf_harts {
            let hart_metrics = output.perf.per_hart.get(&hart);
            let mcycle = hart_metrics.and_then(|h| h.mcycle_delta());
            let minstret = hart_metrics.and_then(|h| h.minstret_delta());
            let cpi = hart_metrics.and_then(|h| h.cpi());
            let roi_start_cycle = hart_metrics.and_then(|h| h.roi_start_cycle);
            let roi_end_cycle = hart_metrics.and_then(|h| h.roi_end_cycle);
            let roi_cycles = hart_metrics.and_then(|h| h.normalized_roi_cycles());
            let retired_in_roi = hart_metrics.and_then(|h| h.retired_in_roi);
            let payload_terminal_count = hart_metrics.and_then(|h| h.payload_terminal_count);
            let trap_count = hart_metrics.and_then(|h| h.trap_count);
            let roi_ipc = hart_metrics.and_then(|h| h.roi_ipc());
            let roi_cpi = hart_metrics.and_then(|h| h.roi_cpi());

            let (mcycle_baseline, minstret_baseline, roi_cycles_baseline) = per_hart_baselines
                .get(&hart)
                .copied()
                .unwrap_or((None, None, None));

            if global_cycles.is_none()
                && aggregate_roi_cycles.is_none()
                && mcycle.is_none()
                && minstret.is_none()
                && cpi.is_none()
                && roi_cycles.is_none()
            {
                continue;
            }
            emitted_any = true;
            performance_rows.push(FinalPerfRowReport {
                core_id: impl_ref.clone(),
                global_cycles,
                global_cycles_delta_from_min: global_cycles_delta_value,
                aggregate_roi_cycles,
                aggregate_roi_ipc,
                hart: Some(hart),
                roi_start_cycle,
                roi_end_cycle,
                roi_cycles,
                roi_cycles_delta_from_min: roi_cycles
                    .zip(roi_cycles_baseline)
                    .map(|(value, base)| value.saturating_sub(base)),
                retired_in_roi,
                payload_terminal_count,
                trap_count,
                roi_ipc,
                roi_cpi,
                mcycle,
                mcycle_delta_from_min: mcycle
                    .zip(mcycle_baseline)
                    .map(|(value, base)| value.saturating_sub(base)),
                minstret,
                minstret_delta_from_min: minstret
                    .zip(minstret_baseline)
                    .map(|(value, base)| value.saturating_sub(base)),
                cpi,
            });
            writeln!(
                &mut content,
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                impl_ref,
                fmt_opt_u64(global_cycles),
                global_cycles_delta,
                fmt_opt_u64(aggregate_roi_cycles),
                fmt_opt_f64(aggregate_roi_ipc),
                hart,
                fmt_opt_u64(roi_start_cycle),
                fmt_opt_u64(roi_end_cycle),
                fmt_opt_u64(roi_cycles),
                fmt_delta(roi_cycles, roi_cycles_baseline),
                fmt_opt_u64(retired_in_roi),
                fmt_opt_u64(payload_terminal_count),
                fmt_opt_u64(trap_count),
                fmt_opt_f64(roi_ipc),
                fmt_opt_f64(roi_cpi),
                fmt_opt_u64(mcycle),
                fmt_delta(mcycle, mcycle_baseline),
                fmt_opt_u64(minstret),
                fmt_delta(minstret, minstret_baseline),
                fmt_opt_f64(cpi),
            )
            .unwrap();
        }

        if !emitted_any {
            performance_rows.push(FinalPerfRowReport {
                core_id: impl_ref.clone(),
                global_cycles,
                global_cycles_delta_from_min: global_cycles_delta_value,
                aggregate_roi_cycles,
                aggregate_roi_ipc,
                hart: None,
                roi_start_cycle: None,
                roi_end_cycle: None,
                roi_cycles: None,
                roi_cycles_delta_from_min: None,
                retired_in_roi: None,
                payload_terminal_count: None,
                trap_count: None,
                roi_ipc: None,
                roi_cpi: None,
                mcycle: None,
                mcycle_delta_from_min: None,
                minstret: None,
                minstret_delta_from_min: None,
                cpi: None,
            });
            writeln!(
                &mut content,
                "| {} | {} | {} | {} | {} | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |",
                impl_ref,
                fmt_opt_u64(global_cycles),
                global_cycles_delta,
                fmt_opt_u64(aggregate_roi_cycles),
                fmt_opt_f64(aggregate_roi_ipc),
            )
            .unwrap();
        }
    }

    let json_report = FinalDiffSummaryReport {
        schema_version: DIFF_REPORT_SCHEMA_VERSION,
        report_type: "final_diff_summary",
        markdown_path: report_path_string(path),
        initial_test_instruction_count: initial_len,
        final_test_instruction_count: final_len,
        exception_removal_rounds: exception_rounds,
        write_removal_rounds: write_rounds,
        difference_detected,
        performance_rows,
    };

    write_string_report(path, content)?;
    write_json_sidecar(path, &json_report)
}

fn describe_write_difference_pattern(
    diff: &WriteDifference,
    impl_order: &[String],
) -> Result<&'static str, DiffAnalysisError> {
    let mut signature_counts: HashMap<WriteEffect, usize> = HashMap::new();

    for impl_ref in impl_order {
        let register_changes = diff
            .register_changes
            .get(impl_ref)
            .cloned()
            .ok_or_else(|| DiffAnalysisError::TestInstructionCountMismatch {
                details: format!(
                    "missing register write entry for instruction {} in {}",
                    diff.global_index, impl_ref
                ),
            })?;
        let memory_changes = diff.memory_changes.get(impl_ref).cloned().ok_or_else(|| {
            DiffAnalysisError::TestInstructionCountMismatch {
                details: format!(
                    "missing memory write entry for instruction {} in {}",
                    diff.global_index, impl_ref
                ),
            }
        })?;
        *signature_counts
            .entry((register_changes, memory_changes))
            .or_insert(0) += 1;
    }

    if signature_counts.values().all(|count| *count == 1) {
        Ok("每个impl的write都不相同")
    } else {
        Ok("多数派对少数派")
    }
}

pub(crate) fn format_register_list(entries: &[(String, u128)]) -> String {
    if entries.is_empty() {
        "-".to_string()
    } else {
        entries
            .iter()
            .map(|(name, value)| format!("{}=0x{:x}", name, value))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

pub(crate) fn format_memory_list(entries: &[(u64, u8)]) -> String {
    if entries.is_empty() {
        "-".to_string()
    } else {
        entries
            .iter()
            .map(|(addr, value)| format!("0x{:x}=0x{:02x}", addr, value))
            .collect::<Vec<_>>()
            .join(", ")
    }
}
