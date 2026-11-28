//! Bounded `_exit` abort watchdog for headless peer shards and Eta-owner drain
//! deadlines (Rev 7 §3.4).
//!
//! When a peer process crashes or a GPU collective deadlocks during teardown,
//! [`AbortWatchdog`] guarantees bounded process termination via POSIX `_exit(2)`
//! (bypassing poisoned destructors/atexit handlers) unless disarmed in time.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Immediately terminates the current process without running destructors or
/// `atexit` handlers (POSIX `_exit(2)` on Unix).
pub fn hard_exit(code: i32) -> ! {
    #[cfg(unix)]
    {
        #[allow(
            unsafe_code,
            reason = "AbortWatchdog must invoke POSIX _exit(2) to terminate even if destructors or CUDA contexts are deadlocked"
        )]
        // SAFETY: `_exit` is async-signal-safe and immediately terminates the process.
        unsafe {
            libc::_exit(code);
        }
    }
    #[cfg(not(unix))]
    {
        std::process::exit(code);
    }
}

/// Armed teardown watchdog that invokes [`hard_exit`] if not disarmed before `grace`.
#[derive(Debug)]
pub struct AbortWatchdog {
    disarmed: Arc<AtomicBool>,
}

impl AbortWatchdog {
    /// Arms a detached watchdog thread that calls `hard_exit(exit_code)` after `grace`
    /// unless [`Self::disarm`] (or dropping the handle) runs first.
    #[must_use]
    pub fn arm(grace: Duration, exit_code: i32) -> Self {
        let disarmed = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&disarmed);
        let _ = std::thread::Builder::new()
            .name("pie-comm-abort-watchdog".into())
            .spawn(move || {
                let step = Duration::from_millis(5);
                let mut elapsed = Duration::ZERO;
                while elapsed < grace {
                    if flag.load(Ordering::Acquire) {
                        return;
                    }
                    let nap = (grace - elapsed).min(step);
                    std::thread::sleep(nap);
                    elapsed += nap;
                }
                if !flag.load(Ordering::Acquire) {
                    hard_exit(exit_code);
                }
            });
        Self { disarmed }
    }

    /// Disarms the watchdog after clean teardown completes.
    pub fn disarm(&self) {
        self.disarmed.store(true, Ordering::Release);
    }
}

impl Drop for AbortWatchdog {
    fn drop(&mut self) {
        self.disarm();
    }
}
