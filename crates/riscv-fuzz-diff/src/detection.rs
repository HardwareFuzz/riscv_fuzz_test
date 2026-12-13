//! 从单次执行快照中检测逐指令的异常差异和写差异。
//! Detect per-instruction exception and write differences from one execution snapshot.
//!
//! 检测阶段以逻辑测试指令为粒度工作，
//! Detection works at logical test-instruction granularity,
//! 并保留每个实现对应指令执行前的寄存器/内存上下文，
//! and it also preserves the pre-instruction register/memory context for each implementation,
//! 这样后续报告和定位链路就能解释差异而不必重新运行 testcase。
//! so later reporting and localization can explain the mismatch without rerunning the testcase.

use std::collections::{BTreeMap, HashMap};

use riscv_fuzz_plugin_api::{
    ExceptionCause,
    context::{MemoryContext, RegisterContext},
};
use riscv_fuzz_testcase_engine::testcase::GeneratedTestCase;

use super::{
    normalize::{
        ExceptionMismatchKind, PhaseInstructionLocation, WriteEffect, determine_test_length,
        exception_outcome_mismatch, logical_instruction_at_location,
        logical_instruction_effects_for_diff_with_view, test_instruction_locations,
    },
    types::DiffAnalysisError,
    view::DiffExecutionView,
};

#[derive(Clone)]
pub(crate) struct ExceptionDifference {
    pub(crate) test_index: usize,
    pub(crate) global_index: usize,
    pub(crate) per_impl: BTreeMap<String, Vec<ExceptionCause>>,
    pub(crate) register_contexts: BTreeMap<String, RegisterContext>,
    pub(crate) memory_contexts: BTreeMap<String, MemoryContext>,
}

#[derive(Clone, Default)]
pub(crate) struct ExceptionDetectionResult {
    pub(crate) trigger_mismatches: Vec<ExceptionDifference>,
    pub(crate) cause_mismatches: Vec<ExceptionDifference>,
}

#[derive(Clone, Debug)]
pub(crate) struct WriteDifference {
    pub(crate) test_index: usize,
    pub(crate) global_index: usize,
    pub(crate) register_changes: BTreeMap<String, Vec<(String, u128)>>,
    pub(crate) memory_changes: BTreeMap<String, Vec<(u64, u8)>>,
    pub(crate) register_contexts: BTreeMap<String, RegisterContext>,
    pub(crate) memory_contexts: BTreeMap<String, MemoryContext>,
}

pub(crate) fn detect_unique_exceptions_at_location(
    impl_order: &[String],
    _testcase: &GeneratedTestCase,
    outputs: &HashMap<String, DiffExecutionView>,
    location: PhaseInstructionLocation,
) -> Result<ExceptionDetectionResult, DiffAnalysisError> {
    let mut result = ExceptionDetectionResult::default();
    let test_idx = location.phase_index;
    let mut rows = Vec::with_capacity(impl_order.len());
    let mut instruction_refs = Vec::with_capacity(impl_order.len());

    for impl_ref in impl_order {
        let output =
            outputs
                .get(impl_ref)
                .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                    core_id: impl_ref.to_string(),
                })?;
        let instruction_ctx = logical_instruction_at_location(output, location).ok_or_else(
            || DiffAnalysisError::TestInstructionCountMismatch {
                details: format!(
                    "missing execution context for test instruction {} (hart {} local {}) in {}",
                    test_idx, location.hart_id, location.hart_local_instruction_index, impl_ref
                ),
            },
        )?;
        let mut causes = instruction_ctx.exceptions.clone();
        causes.sort();
        instruction_refs.push(instruction_ctx);
        rows.push((
            impl_ref.clone(),
            causes,
            &instruction_ctx.context.register_context,
            &instruction_ctx.context.memory_context,
        ));
    }

    if let Some(mismatch_kind) = exception_outcome_mismatch(&instruction_refs) {
        let mut per_impl = BTreeMap::new();
        let mut register_contexts = BTreeMap::new();
        let mut memory_contexts = BTreeMap::new();
        for (impl_ref, causes, register_context, memory_context) in rows {
            per_impl.insert(impl_ref.clone(), causes);
            register_contexts.insert(impl_ref.clone(), register_context.clone());
            memory_contexts.insert(impl_ref, memory_context.clone());
        }
        let diff = ExceptionDifference {
            test_index: test_idx,
            global_index: location.global_index,
            per_impl,
            register_contexts,
            memory_contexts,
        };
        if mismatch_kind == ExceptionMismatchKind::Trigger {
            result.trigger_mismatches.push(diff);
        } else {
            result.cause_mismatches.push(diff);
        }
    }
    Ok(result)
}

/// Detect a single logical location for the strict first-divergence runner.
///
/// This deliberately keeps an input mismatch visible.  If the inputs already
/// differ at this location, that is the earliest evidence available to the
/// comparator; treating it as a downstream cascade would allow the runner to
/// continue past the root and report a later state-dependent write instead.
pub(crate) fn detect_first_unique_writes_at_location(
    impl_order: &[String],
    testcase: &GeneratedTestCase,
    outputs: &HashMap<String, DiffExecutionView>,
    location: PhaseInstructionLocation,
) -> Result<Vec<WriteDifference>, DiffAnalysisError> {
    detect_unique_writes_at_location_with_policy(impl_order, testcase, outputs, location)
}

/// Compare one logical instruction's normalized outputs across providers.
fn detect_unique_writes_at_location_with_policy(
    impl_order: &[String],
    testcase: &GeneratedTestCase,
    outputs: &HashMap<String, DiffExecutionView>,
    location: PhaseInstructionLocation,
) -> Result<Vec<WriteDifference>, DiffAnalysisError> {
    let test_idx = location.phase_index;
    let mut rows = Vec::with_capacity(impl_order.len());
    let mut mismatch_seen = false;
    let mut baseline: Option<WriteEffect> = None;

    for impl_ref in impl_order {
        let ctx = outputs
            .get(impl_ref)
            .ok_or_else(|| DiffAnalysisError::MissingInstructions {
                core_id: impl_ref.to_string(),
            })?;
        let instruction = logical_instruction_at_location(ctx, location).ok_or_else(|| {
            DiffAnalysisError::TestInstructionCountMismatch {
                details: format!(
                    "missing execution context for test instruction {} (hart {} local {}) in {}",
                    test_idx, location.hart_id, location.hart_local_instruction_index, impl_ref
                ),
            }
        })?;
        let (regs, mems) =
            logical_instruction_effects_for_diff_with_view(testcase, ctx, instruction)?;
        match &baseline {
            Some((baseline_regs, baseline_mems))
                if baseline_regs != &regs || baseline_mems != &mems =>
            {
                mismatch_seen = true;
            }
            None => baseline = Some((regs.clone(), mems.clone())),
            _ => {}
        }
        rows.push((
            impl_ref.clone(),
            regs,
            mems,
            &instruction.context.register_context,
            &instruction.context.memory_context,
        ));
    }

    if !mismatch_seen {
        return Ok(Vec::new());
    }

    let mut register_map = BTreeMap::new();
    let mut memory_map = BTreeMap::new();
    let mut register_contexts = BTreeMap::new();
    let mut memory_contexts = BTreeMap::new();
    for (impl_ref, regs, mems, register_context, memory_context) in rows {
        register_map.insert(impl_ref.clone(), regs);
        memory_map.insert(impl_ref.clone(), mems);
        register_contexts.insert(impl_ref.clone(), register_context.clone());
        memory_contexts.insert(impl_ref, memory_context.clone());
    }

    Ok(vec![WriteDifference {
        test_index: test_idx,
        global_index: location.global_index,
        register_changes: register_map,
        memory_changes: memory_map,
        register_contexts,
        memory_contexts,
    }])
}

/// Return only the first reportable exception mismatch in logical testcase order.
///
/// A later trap/cause difference may be a consequence of an earlier divergent
/// register or memory state. The reducer therefore must not collect all later
/// exception differences from the same execution as independent targets.
pub(crate) fn detect_first_unique_exception(
    impl_order: &[String],
    testcase: &GeneratedTestCase,
    outputs: &HashMap<String, DiffExecutionView>,
) -> Result<ExceptionDetectionResult, DiffAnalysisError> {
    let test_len = determine_test_length(impl_order, testcase)?;
    if test_len == 0 {
        return Ok(ExceptionDetectionResult::default());
    }
    for location in test_instruction_locations(impl_order, testcase)? {
        let detection =
            detect_unique_exceptions_at_location(impl_order, testcase, outputs, location)?;
        if !detection.trigger_mismatches.is_empty() {
            return Ok(ExceptionDetectionResult {
                trigger_mismatches: vec![detection.trigger_mismatches[0].clone()],
                cause_mismatches: Vec::new(),
            });
        }
        if !detection.cause_mismatches.is_empty() {
            return Ok(ExceptionDetectionResult {
                trigger_mismatches: Vec::new(),
                cause_mismatches: vec![detection.cause_mismatches[0].clone()],
            });
        }
    }
    Ok(ExceptionDetectionResult::default())
}

/// Return only the first reportable write mismatch in logical testcase order.
///
/// `detect_unique_writes` remains available for diagnostics/tests that need a
/// full snapshot. Normal reduction must use this first-only helper: once the
/// first instruction diverges, later writes can simply consume the divergent
/// register/memory state and are not independent evidence.
pub(crate) fn detect_first_unique_write(
    impl_order: &[String],
    testcase: &GeneratedTestCase,
    outputs: &HashMap<String, DiffExecutionView>,
) -> Result<Option<WriteDifference>, DiffAnalysisError> {
    for location in test_instruction_locations(impl_order, testcase)? {
        if let Some(difference) =
            detect_unique_writes_at_location_with_policy(impl_order, testcase, outputs, location)?
                .into_iter()
                .next()
        {
            return Ok(Some(difference));
        }
    }
    // No protocol oracle runs after this walk. If every configured ordinary
    // output agrees, the execution is equal under the generated comparison
    // projection.
    Ok(None)
}

