//! Provider-specific normal-exit evidence shared by CLI audits and tests.
//!
//! Some RTL providers complete the architectural program successfully and
//! only fail later while parsing optional trace/ROI data.  Termination-only
//! audits must recognize the provider's own success cookie without treating a
//! post-exit trace-processing error as a target hang.

use std::fs;
use std::path::Path;

fn completion_patterns() -> &'static [&'static str] {
    &[
        "*** PASSED ***",
        "*** SUCCESS ***",
        "TEST PASS",
        "ALL TESTS PASSED",
    ]
}

/// Return whether one provider log line proves a successful architectural exit.
pub fn provider_completion_line_is_success(core_id: &str, line: &str) -> bool {
    // XiangShan needs whole-log, per-hart evidence and therefore cannot be
    // proven complete by any one process-level line.
    if core_id.eq_ignore_ascii_case("xiangshan") {
        return false;
    }
    if completion_patterns()
        .iter()
        .any(|pattern| line.contains(pattern))
    {
        return true;
    }

    let ibex_success = core_id.eq_ignore_ascii_case("ibex")
        && line.contains("PA:0x00020008")
        && line.contains("store:0x00000001");
    let kronos_success = core_id.eq_ignore_ascii_case("kronos")
        && line.contains("TOHOST write detected")
        && line.contains("value=0x1");
    let vex_success = core_id.eq_ignore_ascii_case("vex")
        && line.contains("done=1")
        && line.contains("exit_code=0");
    ibex_success || kronos_success || vex_success
}

/// Return whether a complete provider log proves that every requested hart exited.
pub fn provider_completion_text_is_success(
    core_id: &str,
    expected_hart_count: u32,
    text: &str,
) -> bool {
    if !core_id.eq_ignore_ascii_case("xiangshan") || expected_hart_count == 0 {
        return false;
    }
    if expected_hart_count == 1 {
        return text.contains("HIT GOOD TRAP");
    }
    (0..expected_hart_count).all(|hart_id| {
        let prefix = format!("Core {hart_id}:");
        text.lines()
            .any(|line| line.contains(&prefix) && line.contains("HIT GOOD TRAP"))
    })
}

fn path_has_provider_component(path: &Path, core_id: &str) -> bool {
    let core_id = core_id.to_ascii_lowercase();
    path.components().any(|component| {
        let component = component.as_os_str().to_string_lossy().to_ascii_lowercase();
        component == core_id
            || component
                .strip_prefix(&core_id)
                .is_some_and(|suffix| suffix.starts_with('-') || suffix.starts_with('_'))
    })
}

/// Recursively locate target-owned normal-exit evidence below an artifact root.
pub fn find_provider_completion_evidence(
    root: &Path,
    core_id: &str,
    expected_hart_count: u32,
) -> Option<String> {
    fn visit(path: &Path, core_id: &str, expected_hart_count: u32) -> Option<String> {
        let entries = fs::read_dir(path).ok()?;
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if let Some(found) = visit(&path, core_id, expected_hart_count) {
                    return Some(found);
                }
                continue;
            }
            let file_name = path
                .file_name()
                .map(|name| name.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            let belongs_to_target = path.components().any(|component| {
                component
                    .as_os_str()
                    .to_string_lossy()
                    .eq_ignore_ascii_case(core_id)
            });
            if !belongs_to_target {
                continue;
            }
            if !["log", "trace", "report", "stdout", "stderr"]
                .iter()
                .any(|kind| file_name.contains(kind))
            {
                continue;
            }
            let Ok(text) = fs::read_to_string(&path) else {
                continue;
            };
            if provider_completion_text_is_success(core_id, expected_hart_count, &text) {
                return Some(format!(
                    "{}: all {} XiangShan hart(s) reached HIT GOOD TRAP",
                    path.display(),
                    expected_hart_count,
                ));
            }
            // XiangShan emits one GOOD TRAP record per hart.  A generic
            // process-level PASS banner cannot prove that every requested
            // hart reached the architectural exit, so never use the generic
            // single-line fallback for this provider.
            if core_id.eq_ignore_ascii_case("xiangshan") {
                continue;
            }
            for line in text.lines() {
                if provider_completion_line_is_success(core_id, line) {
                    return Some(format!("{}: {}", path.display(), line.trim()));
                }
            }
        }
        None
    }

    visit(root, core_id, expected_hart_count)
}

