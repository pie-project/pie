//! Bounded `_exit` abort watchdog for headless peer shards and Eta-owner drain
//! deadlines (Rev 7 §3.4).

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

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
    state: Arc<(Mutex<bool>, Condvar)>,
}

impl AbortWatchdog {
    /// Arms a background watchdog thread that calls `hard_exit(exit_code)` after `grace`
    /// unless [`Self::disarm`] (or dropping the handle) runs first.
    #[must_use]
    pub fn arm(grace: Duration, exit_code: i32) -> Self {
        let state = Arc::new((Mutex::new(false), Condvar::new()));
        let bg = Arc::clone(&state);
        let _ = std::thread::Builder::new()
            .name("pie-comm-abort-watchdog".into())
            .spawn(move || {
                let (lock, cv) = &*bg;
                let deadline = Instant::now() + grace;
                let mut disarmed = lock.lock().expect("comm lock poisoned");
                while !*disarmed {
                    let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                        break;
                    };
                    if rem.is_zero() {
                        break;
                    }
                    let (guard, _) = cv
                        .wait_timeout(disarmed, rem)
                        .expect("comm lock poisoned");
                    disarmed = guard;
                }
                if !*disarmed {
                    hard_exit(exit_code);
                }
            });
        Self { state }
    }

    /// Disarms the watchdog immediately after clean teardown completes.
    pub fn disarm(&self) {
        let (lock, cv) = &*self.state;
        let mut disarmed = lock.lock().expect("comm lock poisoned");
        *disarmed = true;
        cv.notify_all();
    }
}

impl Drop for AbortWatchdog {
    fn drop(&mut self) {
        self.disarm();
    }
}
