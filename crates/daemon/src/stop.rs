//! Graceful stop requests between pie processes.
//!
//! On Unix a stop request is `SIGTERM`, which the daemon's signal wait drains
//! on. Windows has no signal another process can send to a console-less child,
//! so each daemon owns a named event, `Local\pie-stop-<pid>`, and a stop
//! request sets it: the target drains exactly as it would on `SIGTERM`
//! (`ShardGroup` drops, tallies log) instead of being terminated outright.

/// Asks process `pid` to stop gracefully. False when it cannot be asked (gone,
/// or on Windows not yet waiting for a stop), so the caller falls back to a
/// hard kill after its grace period either way.
pub fn request_stop(pid: u32) -> bool {
    #[cfg(unix)]
    {
        #[allow(unsafe_code)]
        // SAFETY: `kill(pid, SIGTERM)` only sends a signal; a stale pid fails.
        let rc = unsafe { libc::kill(pid as libc::pid_t, libc::SIGTERM) };
        rc == 0
    }
    #[cfg(windows)]
    {
        windows::request(pid)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
        false
    }
}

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

/// Resolves when another process asks this one to stop ([`request_stop`]).
/// Windows only; on Unix the request arrives as `SIGTERM`, so this never
/// resolves there.
pub async fn stop_requested() {
    #[cfg(windows)]
    windows::wait().await;
    #[cfg(not(windows))]
    std::future::pending::<()>().await;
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

#[cfg(windows)]
#[allow(unsafe_code)]
mod windows {
    use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    use windows_sys::Win32::System::Threading::{
        CreateEventW, EVENT_MODIFY_STATE, INFINITE, OpenEventW, SetEvent, WaitForSingleObject,
    };

    fn name(pid: u32) -> Vec<u16> {
        format!("Local\\pie-stop-{pid}\0").encode_utf16().collect()
    }

    pub(super) fn request(pid: u32) -> bool {
        let name = name(pid);
        // SAFETY: `name` is NUL-terminated UTF-16; null means no such event.
        let event = unsafe { OpenEventW(EVENT_MODIFY_STATE, 0, name.as_ptr()) };
        if event.is_null() {
            return false;
        }
        // SAFETY: `event` is live with EVENT_MODIFY_STATE rights.
        let set = unsafe { SetEvent(event) } != 0;
        // SAFETY: opened above, closed once.
        unsafe { CloseHandle(event) };
        set
    }

    pub(super) async fn wait() {
        let name = name(std::process::id());
        // SAFETY: a manual-reset, initially clear event under a NUL-terminated
        // name; null is a failure (then no stop can be requested this way).
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, name.as_ptr()) };
        if event.is_null() {
            tracing::warn!(
                "no stop event: this process stops only on Ctrl-C or a hard kill \
                 ({})",
                std::io::Error::last_os_error()
            );
            return std::future::pending().await;
        }
        let raw = event as usize; // a kernel handle, valid on any thread
        // A detached thread, not `spawn_blocking`: the runtime's shutdown
        // waits for its blocking tasks, so a wait there that no stop request
        // ever ends would hang every other way out (a fatal fault, Ctrl-C).
        let (tx, rx) = tokio::sync::oneshot::channel();
        let spawned = std::thread::Builder::new()
            .name("pie-stop-wait".to_string())
            .spawn(move || {
                // SAFETY: `raw` is the live event created above; it stays open
                // for the process's life (a stop ends the process).
                let waited = unsafe { WaitForSingleObject(raw as _, INFINITE) };
                let _ = tx.send(waited);
            });
        if spawned.is_err() || !matches!(rx.await, Ok(WAIT_OBJECT_0)) {
            std::future::pending::<()>().await;
        }
    }
}

#[cfg(all(test, windows))]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    /// A runtime with a stop wait still pending shuts down: the wait must not
    /// hold the runtime open (a fatal-fault exit hung there forever).
    #[test]
    fn a_pending_stop_wait_does_not_hold_the_runtime_open() {
        let (done_tx, done_rx) = mpsc::channel();
        std::thread::spawn(move || {
            let rt = tokio::runtime::Runtime::new().expect("a runtime");
            rt.spawn(super::stop_requested());
            rt.block_on(async { tokio::time::sleep(Duration::from_millis(100)).await });
            drop(rt);
            let _ = done_tx.send(());
        });
        done_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("the runtime shut down with a stop wait pending");
    }
}
