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

/// Resolves when another process asks this one to stop ([`request_stop`]).
/// Windows only; on Unix the request arrives as `SIGTERM`, so this never
/// resolves there.
pub async fn stop_requested() {
    #[cfg(windows)]
    windows::wait().await;
    #[cfg(not(windows))]
    std::future::pending::<()>().await;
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
        let waited = tokio::task::spawn_blocking(move || {
            // SAFETY: `raw` is the live event created above; it stays open for
            // the process's life (a stop ends the process).
            unsafe { WaitForSingleObject(raw as _, INFINITE) }
        })
        .await;
        if !matches!(waited, Ok(WAIT_OBJECT_0)) {
            std::future::pending::<()>().await;
        }
    }
}
