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

/// Runs `serve` on `rt`, answering as it ended. Where a device of the
/// process is beyond help by then (`device_ended`), the process leaves here
/// by [`exit_now`], with `status` of its error (0 for none) and the error
/// its last line: past the runtime's drop and the driver's clean-up at an
/// ordinary exit, either of which may wait for that device for good.
pub fn run<T>(
    rt: &tokio::runtime::Runtime,
    serve: impl std::future::Future<Output = anyhow::Result<T>>,
    device_ended: fn() -> bool,
    status: fn(&anyhow::Error) -> u8,
) -> anyhow::Result<T> {
    let served = rt.block_on(serve);
    if device_ended() {
        let code = match &served {
            Ok(_) => 0,
            Err(error) => {
                crate::ui::report_error(error);
                crate::watch::told();
                i32::from(status(error))
            }
        };
        exit_now(code);
    }
    served
}

/// How long an orderly stop's teardown may take: past it the process leaves
/// without it.
pub const TEARDOWN: std::time::Duration = std::time::Duration::from_secs(3);

/// What an orderly stop is tearing down now, for the line that says what it
/// was left at.
#[derive(Clone)]
pub struct Stage(std::sync::Arc<std::sync::Mutex<&'static str>>);

impl Stage {
    /// The teardown is at `what`.
    pub fn at(&self, what: &'static str) {
        *self.0.lock().expect("stage poisoned") = what;
    }
}

/// Runs an orderly stop's `teardown` for at most `within`: past it the
/// process leaves by [`exit_now`], its last line what the teardown was at,
/// with the status `leaving` answers, asked then. By here the requests are
/// drained and what is written is written, so a teardown left is no failure
/// by itself: the system takes back what it held. The bound is kept by an
/// OS thread, as [`exit_after_fatal_fault`]'s: a teardown may block its
/// thread in a driver's call.
pub async fn tear_down<F: std::future::Future<Output = ()>>(
    name: &str,
    within: std::time::Duration,
    leaving: impl FnOnce() -> u8 + Send + 'static,
    teardown: impl FnOnce(Stage) -> F,
) {
    let stage = Stage(std::sync::Arc::new(std::sync::Mutex::new("its start")));
    let (done, over) = std::sync::mpsc::channel::<()>();
    let (at, owner) = (stage.clone(), name.to_string());
    let bound = std::thread::Builder::new()
        .name("pie-stop-bound".to_string())
        .spawn(move || {
            if over.recv_timeout(within) == Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
                let at = *at.0.lock().expect("stage poisoned");
                let code = i32::from(leaving());
                let said = format!(
                    "{owner}: the teardown was not through in {within:?} (at {at}); the process \
                     ends without waiting for it"
                );
                match code {
                    0 => tracing::warn!("{said}, all it had to write written before"),
                    _ => tracing::error!("{said}, exiting {code}"),
                }
                crate::watch::told();
                exit_now(code);
            }
        });
    if let Err(error) = bound {
        tracing::warn!(%error, "{name}: no thread to bound the teardown");
    }
    teardown(stage).await;
    drop(done);
}

/// After a fatal shard fault: runs `flush` (drain the client error frames,
/// shut down) for at most `grace`, then ends the process non-zero at once:
/// 1 when the flush finished, 2 when the grace ran out. The last line it
/// logs is why, and its watch adds none ([`crate::watch::told`]). It never returns,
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
        grace_ms = grace.as_millis() as u64,
        "{name}: fatal shard fault: {reason}; flushing client error frames and exiting non-zero for supervisor warm restart"
    );
    let last = |code: i32, how: &str, reason: &str| -> ! {
        tracing::error!("{how}, exiting {code}: {reason}");
        crate::watch::told();
        exit_now(code)
    };
    let (owner, why) = (name.to_string(), reason.to_string());
    let watchdog = std::thread::Builder::new()
        .name("pie-fault-exit".to_string())
        .spawn(move || {
            std::thread::sleep(grace);
            last(2, &format!("{owner}: teardown exceeded its grace"), &why)
        });
    if watchdog.is_err() {
        // No thread to keep the grace: do not risk a teardown that may wedge.
        last(
            2,
            &format!("{name}: no grace watchdog, nothing flushed"),
            reason,
        );
    }
    flush.await;
    last(1, &format!("{name}: error frames flushed"), reason)
}
