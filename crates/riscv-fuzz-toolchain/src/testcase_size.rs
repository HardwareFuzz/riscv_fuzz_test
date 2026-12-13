use std::path::Path;

/// Maximum linked machine-instruction count permitted in any single hart's
/// testcase ASM region.
pub const MULTIHART_TESTCASE_INSTRUCTION_LIMIT: usize =
    riscv_instruction::fragments::MAX_ASM_INSTRUCTIONS_PER_PROGRAM;

/// Count linked machine instructions emitted for all hart testcase streams.
///
/// Prefer the stable CX ROI markers because their range excludes provider
/// startup, synchronization, and completion code. The fixed-width begin marker
/// itself is instrumentation and is skipped. For older artifacts without ROI
/// markers, fall back to the original `hartN_testcase_code` ranges used by the
/// `exec-generate` post-link check.
pub fn linked_testcase_instruction_count(
    disassembly_path: &Path,
    hart_count: usize,
) -> Result<usize, String> {
    let disassembly = std::fs::read_to_string(disassembly_path).map_err(|error| {
        format!(
            "failed to read linked disassembly {}: {error}",
            disassembly_path.display()
        )
    })?;
    linked_testcase_instruction_count_from_disassembly(&disassembly, hart_count)
}

/// Count linked machine instructions in each hart's testcase region.
///
/// The vector index is the hart ID; every hart has its own ASM input and must
/// fit under the individual instruction limit.
pub fn linked_testcase_instruction_counts_per_hart(
    disassembly_path: &Path,
    hart_count: usize,
) -> Result<Vec<usize>, String> {
    let disassembly = std::fs::read_to_string(disassembly_path).map_err(|error| {
        format!(
            "failed to read linked disassembly {}: {error}",
            disassembly_path.display()
        )
    })?;
    linked_testcase_instruction_counts_from_disassembly(&disassembly, hart_count)
}

/// Enforce the per-hart testcase-size budget on every linked testcase region.
pub fn check_linked_testcase_instruction_limit(
    disassembly_path: &Path,
    hart_count: usize,
    limit: usize,
) -> Result<usize, String> {
    let counts = linked_testcase_instruction_counts_per_hart(disassembly_path, hart_count)?;
    let (hart, count) = counts
        .iter()
        .copied()
        .enumerate()
        .max_by_key(|(_, count)| *count)
        .unwrap_or((0, 0));
    if count > limit {
        return Err(format!(
            "linked testcase hart {hart} contains {count} machine instructions; the per-hart ASM limit is {limit}"
        ));
    }
    Ok(count)
}

/// Detect a linked multi-hart testcase from its emitted testcase markers and
/// enforce the common budget when present. Ordinary single-hart artifacts do
/// not need multi-hart markers and are left alone.
pub fn check_detected_linked_multihart_instruction_limit(
    disassembly_path: &Path,
    limit: usize,
) -> Result<Option<(usize, usize)>, String> {
    let disassembly = std::fs::read_to_string(disassembly_path).map_err(|error| {
        format!(
            "failed to read linked disassembly {}: {error}",
            disassembly_path.display()
        )
    })?;
    let Some(hart_count) = detected_multihart_count(&disassembly)? else {
        return Ok(None);
    };
    if hart_count < 2 {
        return Ok(None);
    }
    let counts = linked_testcase_instruction_counts_from_disassembly(&disassembly, hart_count)?;
    let (hart, count) = counts
        .iter()
        .copied()
        .enumerate()
        .max_by_key(|(_, count)| *count)
        .unwrap_or((0, 0));
    if count > limit {
        return Err(format!(
            "linked testcase hart {hart} contains {count} machine instructions; the per-hart ASM limit is {limit}"
        ));
    }
    Ok(Some((hart_count, count)))
}

fn linked_testcase_instruction_count_from_disassembly(
    disassembly: &str,
    hart_count: usize,
) -> Result<usize, String> {
    Ok(
        linked_testcase_instruction_counts_from_disassembly(disassembly, hart_count)?
            .into_iter()
            .sum(),
    )
}

fn linked_testcase_instruction_counts_from_disassembly(
    disassembly: &str,
    hart_count: usize,
) -> Result<Vec<usize>, String> {
    if hart_count == 0 {
        return Err("linked testcase hart count must be nonzero".to_string());
    }

    let has_any_roi_markers = (0..hart_count).any(|hart| {
        has_symbol(disassembly, &format!("cx_roi_begin_h{hart}"))
            || has_symbol(disassembly, &format!("cx_roi_end_h{hart}"))
    });
    let has_all_roi_markers = (0..hart_count).all(|hart| {
        has_symbol(disassembly, &format!("cx_roi_begin_h{hart}"))
            && has_symbol(disassembly, &format!("cx_roi_end_h{hart}"))
    });
    if has_any_roi_markers && !has_all_roi_markers {
        return Err(format!(
            "linked disassembly has incomplete CX ROI markers for the requested {hart_count}-hart testcase"
        ));
    }
    let mut counts = Vec::with_capacity(hart_count);
    for hart in 0..hart_count {
        let count = if has_all_roi_markers {
            count_roi_region(disassembly, hart)?
        } else {
            count_testcase_code_region(disassembly, hart)?
        };
        counts.push(count);
    }
    Ok(counts)
}

fn detected_multihart_count(disassembly: &str) -> Result<Option<usize>, String> {
    let mut roi_harts = Vec::new();
    let mut testcase_harts = Vec::new();
    for line in disassembly.lines() {
        let Some(symbol) = symbol_name(line) else {
            continue;
        };
        if let Some(hart) = indexed_symbol(symbol, "cx_roi_begin_h") {
            roi_harts.push(hart);
        } else if let Some(hart) = indexed_symbol(symbol, "hart")
            && symbol.ends_with("_testcase_code")
        {
            testcase_harts.push(hart);
        }
    }
    let mut harts = roi_harts;
    harts.extend(testcase_harts);
    if harts.is_empty() {
        return Ok(None);
    }
    let max_hart = *harts.iter().max().expect("nonempty hart marker list");
    let hart_count = max_hart.saturating_add(1);
    for hart in 0..hart_count {
        if !harts.contains(&hart) {
            return Err(format!(
                "linked disassembly has a testcase marker for hart {max_hart} but is missing hart {hart}"
            ));
        }
    }
    Ok(Some(hart_count))
}

fn count_roi_region(disassembly: &str, hart: usize) -> Result<usize, String> {
    let start_symbol = format!("cx_roi_begin_h{hart}");
    let end_symbol = format!("cx_roi_end_h{hart}");
    let mut in_region = false;
    let mut found_start = false;
    let mut found_end = false;
    let mut skipped_begin_marker = false;
    let mut count = 0usize;

    for line in disassembly.lines() {
        if line_has_symbol(line, &start_symbol) {
            if found_start {
                return Err(format!(
                    "linked disassembly contains duplicate testcase start marker {start_symbol}"
                ));
            }
            found_start = true;
            in_region = true;
            continue;
        }
        if line_has_symbol(line, &end_symbol) {
            if !found_start {
                return Err(format!(
                    "linked disassembly contains testcase end marker {end_symbol} before its start"
                ));
            }
            found_end = true;
            break;
        }
        if in_region && is_objdump_instruction_line(line) {
            if !skipped_begin_marker {
                let encoding = instruction_encoding(line).unwrap_or_default();
                if encoding != "00000013" {
                    return Err(format!(
                        "linked testcase start marker {start_symbol} is not the expected fixed-width NOP (found encoding `{encoding}`)"
                    ));
                }
                skipped_begin_marker = true;
                continue;
            }
            count = count.saturating_add(1);
        }
    }

    if !found_start || !found_end || !skipped_begin_marker {
        return Err(format!(
            "linked disassembly is missing the complete testcase ROI range for hart {hart}"
        ));
    }
    Ok(count)
}

fn count_testcase_code_region(disassembly: &str, hart: usize) -> Result<usize, String> {
    let start_symbol = format!("hart{hart}_testcase_code");
    let end_symbol = format!("hart{hart}_testcase_code_end");
    let mut in_region = false;
    let mut found_start = false;
    let mut found_end = false;
    let mut count = 0usize;
    for line in disassembly.lines() {
        if line_has_symbol(line, &start_symbol) {
            found_start = true;
            in_region = true;
            continue;
        }
        if line_has_symbol(line, &end_symbol) {
            found_end = true;
            break;
        }
        if in_region && is_objdump_instruction_line(line) {
            count = count.saturating_add(1);
        }
    }
    if !found_start || !found_end {
        return Err(format!(
            "linked disassembly is missing the complete hart{hart} testcase range"
        ));
    }
    Ok(count)
}

fn has_symbol(disassembly: &str, name: &str) -> bool {
    disassembly.lines().any(|line| line_has_symbol(line, name))
}

fn line_has_symbol(line: &str, name: &str) -> bool {
    symbol_name(line).is_some_and(|symbol| symbol == name)
}

fn symbol_name(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    let (_, label) = trimmed.split_once('<')?;
    let (symbol, suffix) = label.split_once('>')?;
    suffix.starts_with(':').then_some(symbol)
}

fn indexed_symbol<'a>(symbol: &'a str, prefix: &str) -> Option<usize> {
    let suffix = symbol.strip_prefix(prefix)?;
    let digits = suffix.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 {
        return None;
    }
    suffix[..digits].parse().ok()
}

fn instruction_encoding(line: &str) -> Option<&str> {
    let (_, remainder) = line.trim_start().split_once(':')?;
    let encoding = remainder.split_whitespace().next()?;
    (matches!(encoding.len(), 4 | 8) && encoding.bytes().all(|byte| byte.is_ascii_hexdigit()))
        .then_some(encoding)
}

fn is_objdump_instruction_line(line: &str) -> bool {
    let Some((address, _)) = line.trim_start().split_once(':') else {
        return false;
    };
    !address.is_empty()
        && address.bytes().all(|byte| byte.is_ascii_hexdigit())
        && instruction_encoding(line).is_some()
}
