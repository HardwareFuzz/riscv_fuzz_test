//! Cell-agnostic subprocess batch machinery shared by the batch-orchestration
//! handlers (`handlers_matrix` and the diff handlers).
//!
//! Both matrix modes run one CLI subprocess per cell with a per-cell
//! wall-clock timeout and a killable process group, then scan the cell's
//! artifact tree for named files. Keeping these three pieces here avoids
//! copying the same ~40 lines into each handler.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};

use riscv_fuzz_plugin_api::{configure_command_process_group, kill_child_process_group};

/// Outcome of running a child command to completion (or wall-clock timeout).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ChildCommandOutcome {
    pub exit_code: Option<i32>,
    pub success: bool,
    pub timed_out: bool,
}

/// Spawn `command`, wait for it, and kill its whole process group if it
/// exceeds `timeout`. The child is detached into its own process group so the
/// kill reaches every descendant (simulator subprocesses included), not just
/// the immediate CLI process.
pub(crate) fn run_command_with_wall_timeout(
    command: &mut Command,
    timeout: Duration,
) -> std::io::Result<ChildCommandOutcome> {
    configure_command_process_group(command);
    let mut child = command.spawn()?;
    let started_at = Instant::now();
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(ChildCommandOutcome {
                exit_code: status.code(),
                success: status.success(),
                timed_out: false,
            });
        }
        if started_at.elapsed() >= timeout {
            kill_child_process_group(&mut child)?;
            let status = child.wait()?;
            return Ok(ChildCommandOutcome {
                exit_code: status.code(),
                success: false,
                timed_out: true,
            });
        }
        thread::sleep(Duration::from_millis(25));
    }
}

/// Recursively collect every file named `name` under `root` into `output`.
/// Used to locate artifacts whose enclosing case directories embed wall-clock
/// timestamps (never assume the directory name — search by filename).
pub(crate) fn collect_named_files(
    root: &Path,
    name: &str,
    output: &mut Vec<PathBuf>,
) -> std::io::Result<()> {
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_named_files(&path, name, output)?;
        } else if path.file_name().is_some_and(|file_name| file_name == name) {
            output.push(path);
        }
    }
    Ok(())
}
