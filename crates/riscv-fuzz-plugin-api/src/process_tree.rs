use std::io;
use std::process::{Child, Command};

/// Keep provider subprocesses in an already isolated caller process group.
/// The multi-hart audit uses this so its hard wall-clock deadline can reap the
/// nested CLI and simulator as one process tree.
pub const INHERIT_PROCESS_GROUP_ENV: &str = "RISCV_FUZZ_INHERIT_PROCESS_GROUP";

#[cfg(unix)]
pub fn configure_command_process_group(command: &mut Command) {
    use std::os::unix::process::CommandExt;

    if std::env::var_os(INHERIT_PROCESS_GROUP_ENV).is_some() {
        return;
    }

    unsafe {
        command.pre_exec(|| {
            if libc::setpgid(0, 0) != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

#[cfg(not(unix))]
pub fn configure_command_process_group(_command: &mut Command) {}

#[cfg(unix)]
pub fn kill_child_process_group(child: &mut Child) -> io::Result<()> {
    let pid = child.id() as i32;
    if pid <= 0 {
        return Ok(());
    }

    let result = unsafe { libc::kill(-pid, libc::SIGKILL) };
    if result == 0 {
        Ok(())
    } else {
        let error = io::Error::last_os_error();
        if matches!(error.raw_os_error(), Some(libc::ESRCH)) {
            // `configure_command_process_group` deliberately leaves children
            // in the caller's group when the audit runner requests inherited
            // process ownership.  In that mode `-pid` is not a valid group
            // id, so still kill the provider itself instead of silently
            // returning and letting it run past the first diff.
            match child.kill() {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
                Err(error) => Err(error),
            }
        } else {
            Err(error)
        }
    }
}

/// Kill a provider process group when the caller is busy parsing its output.
///
/// `kill_child_process_group` intentionally takes `&mut Child`, which is the
/// right shape for the normal polling loop.  Streaming parsers may spend a
/// long time decoding a large trace between polls, though, so a watchdog
/// thread cannot borrow the `Child`.  This PID-only variant lets that watchdog
/// terminate the already-isolated process group without waiting for parsing
/// to return to the polling loop.
#[cfg(unix)]
pub fn kill_process_group_id(pid: u32) -> io::Result<()> {
    let pid = pid as libc::pid_t;
    if pid <= 0 {
        return Ok(());
    }

    let result = unsafe { libc::kill(-pid, libc::SIGKILL) };
    if result == 0 {
        Ok(())
    } else {
        let error = io::Error::last_os_error();
        if matches!(error.raw_os_error(), Some(libc::ESRCH)) {
            // In inherited-group mode the provider does not own a private
            // process group, so fall back to killing the provider PID itself.
            // Treat an already-exited provider as success.
            let result = unsafe { libc::kill(pid, libc::SIGKILL) };
            if result == 0 {
                Ok(())
            } else {
                let error = io::Error::last_os_error();
                if matches!(error.raw_os_error(), Some(libc::ESRCH)) {
                    Ok(())
                } else {
                    Err(error)
                }
            }
        } else {
            Err(error)
        }
    }
}

#[cfg(not(unix))]
pub fn kill_process_group_id(_pid: u32) -> io::Result<()> {
    // The PID-only watchdog is only needed for the Unix process-group path.
    // Non-Unix callers retain the regular mutable-child timeout handling.
    Ok(())
}

#[cfg(not(unix))]
pub fn kill_child_process_group(child: &mut Child) -> io::Result<()> {
    child.kill()
}

