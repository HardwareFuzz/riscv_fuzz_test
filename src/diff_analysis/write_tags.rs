use std::collections::HashSet;

use crate::{riscv_impls::RiscVImpl, riscv_impls_vec::GeneratedTestCase};

use super::detection::WriteDifference;

#[derive(Debug, Clone, Copy)]
pub(crate) struct WriteRemovalTag {
    pub(crate) name: &'static str,
    pub(crate) is_known: bool,
}

impl WriteRemovalTag {
    pub(crate) fn unknown() -> Self {
        WriteRemovalTag {
            name: "Unknown",
            is_known: false,
        }
    }
}

pub(crate) fn classify_write_removal(
    diff: &WriteDifference,
    impl_order: &[RiscVImpl],
    testcase: &GeneratedTestCase,
) -> WriteRemovalTag {
    if is_amo_difference(diff, impl_order, testcase) {
        return WriteRemovalTag {
            name: "AMO DIFFERENCE",
            is_known: true,
        };
    }

    if is_cva6_fdiv_s_bug(diff, impl_order, testcase) {
        return WriteRemovalTag {
            name: "CVA6 FDIV_S BUG",
            is_known: true,
        };
    }

    if is_cva6_fpu_to_integer_trace_mislogging(diff, impl_order) {
        return WriteRemovalTag {
            name: "CVA6 FPU-to-Integer Trace Mislogging",
            is_known: true,
        };
    }

    WriteRemovalTag::unknown()
}

fn is_cva6_fpu_to_integer_trace_mislogging(
    diff: &WriteDifference,
    impl_order: &[RiscVImpl],
) -> bool {
    if !impl_order.contains(&RiscVImpl::CVA6) {
        return false;
    }

    // Ensure all memory writes are identical across implementations.
    let mut baseline_mem = None;
    for impl_ref in impl_order {
        let mem_writes = diff
            .memory_changes
            .get(impl_ref)
            .cloned()
            .unwrap_or_default();
        match &mut baseline_mem {
            Some(existing) => {
                if *existing != mem_writes {
                    return false;
                }
            }
            None => {
                baseline_mem = Some(mem_writes);
            }
        }
    }

    // Collect register write sets for non-CVA6 implementations.
    let mut baseline_regs = None;
    let mut seen_non_cva6 = false;
    for impl_ref in impl_order {
        if *impl_ref == RiscVImpl::CVA6 {
            continue;
        }
        let regs = diff
            .register_changes
            .get(impl_ref)
            .cloned()
            .unwrap_or_default();
        match &mut baseline_regs {
            Some(existing) => {
                if *existing != regs {
                    return false;
                }
            }
            None => {
                baseline_regs = Some(regs);
            }
        }
        seen_non_cva6 = true;
    }

    if !seen_non_cva6 {
        return false;
    }

    let baseline_regs = match baseline_regs {
        Some(value) => value,
        None => return false,
    };

    let cva6_regs = diff
        .register_changes
        .get(&RiscVImpl::CVA6)
        .cloned()
        .unwrap_or_default();

    if baseline_regs.len() != cva6_regs.len() {
        return false;
    }

    // The CVA6 mislogging case expects identical register indices and values,
    // but register classes differ (xN vs fN). Order should match; if not, fall back to Unknown.
    for (baseline, cva6) in baseline_regs.iter().zip(cva6_regs.iter()) {
        let (baseline_reg, baseline_value) = baseline;
        let (cva6_reg, cva6_value) = cva6;
        if baseline_value != cva6_value {
            return false;
        }
        // Register names must share the same numeric suffix.
        let baseline_suffix = extract_reg_suffix(baseline_reg);
        let cva6_suffix = extract_reg_suffix(cva6_reg);
        if baseline_suffix.is_none() || cva6_suffix.is_none() {
            return false;
        }
        if baseline_suffix != cva6_suffix {
            return false;
        }
        // Baseline should be an integer register and CVA6 should be an FPU register.
        if !baseline_reg.starts_with('x') || !cva6_reg.starts_with('f') {
            return false;
        }
    }

    // Ensure only CVA6 deviates from the majority register naming.
    let mut differing_impls = HashSet::new();
    for impl_ref in impl_order {
        let regs = diff
            .register_changes
            .get(impl_ref)
            .cloned()
            .unwrap_or_default();
        if regs != baseline_regs {
            differing_impls.insert(*impl_ref);
        }
    }

    differing_impls.len() == 1 && differing_impls.contains(&RiscVImpl::CVA6)
}

fn extract_reg_suffix(reg_name: &str) -> Option<&str> {
    let digits_pos = reg_name.find(|c: char| c.is_ascii_digit())?;
    let suffix = &reg_name[digits_pos..];
    if suffix.chars().all(|c| c.is_ascii_digit()) {
        Some(suffix)
    } else {
        None
    }
}

fn is_cva6_fdiv_s_bug(
    diff: &WriteDifference,
    impl_order: &[RiscVImpl],
    testcase: &GeneratedTestCase,
) -> bool {
    if !impl_order.contains(&RiscVImpl::CVA6) {
        return false;
    }

    let instruction = match instruction_for_diff(testcase, impl_order, diff.test_index) {
        Some(inst) => inst,
        None => return false,
    };
    let inst_lower = instruction.trim_start().to_ascii_lowercase();
    if !inst_lower.starts_with("fdiv.s") {
        return false;
    }

    // Ensure all memory writes are identical.
    let mut baseline_mem = None;
    for impl_ref in impl_order {
        let mem_writes = diff
            .memory_changes
            .get(impl_ref)
            .cloned()
            .unwrap_or_default();
        match &mut baseline_mem {
            Some(existing) => {
                if *existing != mem_writes {
                    return false;
                }
            }
            None => baseline_mem = Some(mem_writes),
        }
    }

    // Gather baseline register writes from non-CVA6 implementations.
    let mut baseline_regs = None;
    let mut found_non_cva6 = false;
    for impl_ref in impl_order {
        if *impl_ref == RiscVImpl::CVA6 {
            continue;
        }
        let regs = diff
            .register_changes
            .get(impl_ref)
            .cloned()
            .unwrap_or_default();
        if regs.is_empty() {
            return false;
        }
        if regs
            .iter()
            .any(|(name, _)| !name.to_ascii_lowercase().starts_with('f'))
        {
            return false;
        }
        match &mut baseline_regs {
            Some(existing) => {
                if *existing != regs {
                    return false;
                }
            }
            None => {
                baseline_regs = Some(regs);
            }
        }
        found_non_cva6 = true;
    }

    if !found_non_cva6 {
        return false;
    }

    let baseline_regs = match baseline_regs {
        Some(regs) => regs,
        None => return false,
    };

    let cva6_regs = diff
        .register_changes
        .get(&RiscVImpl::CVA6)
        .cloned()
        .unwrap_or_default();
    if cva6_regs.is_empty() {
        return false;
    }
    if cva6_regs
        .iter()
        .any(|(name, _)| !name.to_ascii_lowercase().starts_with('f'))
    {
        return false;
    }
    if cva6_regs.len() != baseline_regs.len() {
        return false;
    }

    let mut has_value_difference = false;
    for ((base_name, base_value), (cva6_name, cva6_value)) in
        baseline_regs.iter().zip(cva6_regs.iter())
    {
        if !base_name.eq_ignore_ascii_case(cva6_name) {
            return false;
        }
        if base_value != cva6_value {
            has_value_difference = true;
        }
    }

    if !has_value_difference {
        return false;
    }

    // Confirm every other implementation shares the baseline register writes.
    for impl_ref in impl_order {
        if *impl_ref == RiscVImpl::CVA6 {
            continue;
        }
        let regs = diff
            .register_changes
            .get(impl_ref)
            .cloned()
            .unwrap_or_default();
        if regs != baseline_regs {
            return false;
        }
    }

    true
}

fn is_amo_difference(
    diff: &WriteDifference,
    impl_order: &[RiscVImpl],
    testcase: &GeneratedTestCase,
) -> bool {
    let instruction = match instruction_for_diff(testcase, impl_order, diff.test_index) {
        Some(inst) => inst,
        None => return false,
    };
    let inst_lower = instruction.trim_start().to_ascii_lowercase();
    if !inst_lower.starts_with("amo") {
        return false;
    }

    let mut baseline_regs = None;
    for impl_ref in impl_order {
        let regs = diff
            .register_changes
            .get(impl_ref)
            .cloned()
            .unwrap_or_default();
        if regs.is_empty() {
            return false;
        }
        match &mut baseline_regs {
            Some(existing) => {
                if *existing != regs {
                    return false;
                }
            }
            None => baseline_regs = Some(regs),
        }
    }

    match baseline_regs {
        Some(regs) if !regs.is_empty() => {}
        _ => return false,
    }

    let mut baseline_mem = None;
    let mut has_mem_difference = false;
    for impl_ref in impl_order {
        let mem = diff
            .memory_changes
            .get(impl_ref)
            .cloned()
            .unwrap_or_default();
        match &mut baseline_mem {
            Some(existing) => {
                if *existing != mem {
                    has_mem_difference = true;
                }
            }
            None => baseline_mem = Some(mem),
        }
    }

    has_mem_difference
}

fn instruction_for_diff<'a>(
    testcase: &'a GeneratedTestCase,
    impl_order: &[RiscVImpl],
    test_index: usize,
) -> Option<&'a str> {
    impl_order
        .iter()
        .filter_map(|impl_ref| {
            testcase
                .test_insts
                .get(impl_ref)
                .and_then(|insts| insts.get(test_index))
                .map(|s| s.as_str())
        })
        .next()
}
