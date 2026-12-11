//! Bounded hard-exit helpers after fatal shard faults.

/// Ends this process at once with `code`, after flushing stdout and stderr:
/// no destructors, no runtime shutdown, and on Windows no DLL detach (a
/// driver's detach could wait on a lock a wedged thread holds), as `_exit`.
pub fn exit_now(code: i32) -> ! {
    use std::io::Write as _;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    #[cfg(unix)]
    {
        #[allow(unsafe_code)]
        // SAFETY: `_exit` ends the process; nothing after it runs.
        unsafe {
            libc::_exit(code)
        }
    }
    #[cfg(windows)]
    {
        #[allow(unsafe_code)]
        // SAFETY: terminating the current process ends it here; the pseudo
        // handle needs no closing.
        unsafe {
            windows_sys::Win32::System::Threading::TerminateProcess(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                code as u32,
            )
        };
    }
    #[allow(unreachable_code)]
    std::process::exit(code)
}

/// After a fatal shard fault: runs `flush` (drain the client error frames,
/// shut down) for at most `grace`, then ends the process non-zero at once:
/// 1 when the flush finished, 2 when the grace ran out. It never returns,
/// because what would run after it cannot be trusted to finish: a lane wedged
/// in a driver call (a CUDA graph launch parked on a dead peer's flag) makes
/// the scheduler's drop join that lane forever, so neither the destructors
/// nor the runtime's shutdown may stand between the fault and the exit. The
/// grace is kept by an OS thread, not an async timer: the teardown can block
/// its thread inside a poll (that same drop), and no timer fires past that.
pub async fn exit_after_fatal_fault(
    name: &str,
    reason: &str,
    grace: std::time::Duration,
    flush: impl std::future::Future<Output = ()>,
) -> ! {
    tracing::error!(
        reason = %reason,
        grace_ms = grace.as_millis() as u64,
        "{name}: fatal shard fault; flushing client error frames and exiting non-zero for supervisor warm restart"
    );
    let owner = name.to_string();
    let watchdog = std::thread::Builder::new()
        .name("pie-fault-exit".to_string())
        .spawn(move || {
            std::thread::sleep(grace);
            tracing::error!("{owner}: fatal-fault teardown exceeded its grace; exiting 2");
            exit_now(2)
        });
    if watchdog.is_err() {
        // No thread to keep the grace: do not risk a teardown that may wedge.
        tracing::error!("{name}: no grace watchdog; exiting 2 without a flush");
        exit_now(2);
    }
    flush.await;
    tracing::error!("{name}: fatal shard fault: error frames flushed; exiting 1");
    exit_now(1)
}
