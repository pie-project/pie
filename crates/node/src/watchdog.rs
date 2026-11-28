//! Cross-platform parent-death watchdog preventing orphan model/shard workers.
//!
//! - On macOS: spawns a dedicated OS thread blocked in `kqueue` with
//!   `EVFILT_PROC` + `NOTE_EXIT` watching `parent_pid` (zero CPU polling). When
//!   the parent exits (even via `SIGKILL`), the watchdog sends `SIGTERM` to this
//!   process group and escalates to `_exit(1)` after a brief grace window.
//! - On Linux: installs `PR_SET_PDEATHSIG(SIGTERM)` and re-checks `getppid()` to
//!   close the fork/exec race window.

/// Environment variable set by `NodeSupervisor` and multi-process `pie serve`
/// launchers so spawned child processes watch their parent PID automatically.
pub const WATCH_PARENT_PID_ENV: &str = "PIE_WATCH_PARENT_PID";

/// Checks [`WATCH_PARENT_PID_ENV`] and installs the parent-death watchdog if a
/// valid parent PID is present.
pub fn install_parent_death_watchdog_from_env() {
    if let Ok(raw) = std::env::var(WATCH_PARENT_PID_ENV)
        && let Ok(ppid) = raw.trim().parse::<u32>()
        && ppid > 1
    {
        install_parent_death_watchdog(ppid);
    }
}

/// Installs the OS-native parent-death watchdog for `parent_pid`.
///
/// Safe to call on all platforms; no-op if `parent_pid <= 1` or unsupported OS.
pub fn install_parent_death_watchdog(parent_pid: u32) {
    if parent_pid <= 1 {
        return;
    }

    #[cfg(target_os = "macos")]
    install_macos_kqueue_watchdog(parent_pid);

    #[cfg(target_os = "linux")]
    install_linux_pdeathsig(parent_pid);

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = parent_pid;
    }
}

#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
fn install_linux_pdeathsig(parent_pid: u32) {
    // SAFETY: `prctl(PR_SET_PDEATHSIG, SIGTERM)` and `getppid()` are standard
    // Linux syscalls with no pointer aliasing or lifetime hazards.
    unsafe {
        libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
        if libc::getppid() as u32 != parent_pid {
            let pid = libc::getpid();
            let target = if libc::getpgrp() == pid { 0 } else { pid };
            libc::kill(target, libc::SIGTERM);
            std::thread::sleep(std::time::Duration::from_millis(250));
            libc::_exit(1);
        }
    }
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
fn install_macos_kqueue_watchdog(parent_pid: u32) {
    let _ = std::thread::Builder::new()
        .name("pie-pdeath-kqueue".to_string())
        .spawn(move || {
            let terminate_self = || {
                // SAFETY: if we lead our own process group (e.g. `NodeSupervisor` child),
                // signal the group so grandchildren die too; otherwise signal only self so
                // we never hit an enclosing launcher/test runner sharing our pgrp.
                unsafe {
                    let pid = libc::getpid();
                    let target = if libc::getpgrp() == pid { 0 } else { pid };
                    libc::kill(target, libc::SIGTERM);
                }
                std::thread::sleep(std::time::Duration::from_millis(250));
                unsafe {
                    libc::_exit(1);
                }
            };

            // SAFETY: `kqueue()` allocates a fresh kernel event queue fd owned here.
            let kq = unsafe { libc::kqueue() };
            if kq < 0 {
                // Fallback if kqueue fd creation failed: check `getppid()` / `kill(ppid, 0)`.
                loop {
                    // SAFETY: `getppid()` and `kill(pid, 0)` probe parent liveness only.
                    let alive = unsafe {
                        libc::getppid() as u32 == parent_pid
                            && libc::kill(parent_pid as libc::pid_t, 0) == 0
                    };
                    if !alive {
                        terminate_self();
                    }
                    std::thread::sleep(std::time::Duration::from_millis(200));
                }
            }

            let change = libc::kevent {
                ident: parent_pid as libc::uintptr_t,
                filter: libc::EVFILT_PROC,
                flags: libc::EV_ADD | libc::EV_ENABLE | libc::EV_ONESHOT,
                fflags: libc::NOTE_EXIT,
                data: 0,
                udata: std::ptr::null_mut(),
            };
            let mut event: libc::kevent = unsafe { std::mem::zeroed() };

            // Register `EVFILT_PROC` / `NOTE_EXIT` first, then immediately check
            // `getppid()` / `kill(parent_pid, 0)` so a parent exit before `kevent`
            // registration cannot race past us.
            let zero_ts = libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            // SAFETY: `change` and `event` are valid stack `kevent` structs.
            let reg = unsafe {
                libc::kevent(
                    kq,
                    &raw const change,
                    1,
                    &raw mut event,
                    1,
                    &raw const zero_ts,
                )
            };
            if reg < 0 {
                let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                // SAFETY: closing our owned kqueue fd.
                unsafe {
                    libc::close(kq);
                }
                if err == libc::ESRCH {
                    terminate_self();
                }
                return;
            }
            if reg > 0 && (event.filter == libc::EVFILT_PROC || (event.flags & libc::EV_ERROR) != 0)
            {
                // SAFETY: closing our owned kqueue fd.
                unsafe {
                    libc::close(kq);
                }
                terminate_self();
            }

            // Re-check liveness after registration to close the pre-registration window.
            // SAFETY: `kill(parent_pid, 0)` only checks process existence.
            let parent_gone = unsafe {
                libc::getppid() as u32 != parent_pid
                    || (libc::kill(parent_pid as libc::pid_t, 0) != 0
                        && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH))
            };
            if parent_gone {
                // SAFETY: closing our owned kqueue fd.
                unsafe {
                    libc::close(kq);
                }
                terminate_self();
            }

            // Block indefinitely (zero CPU polling) until `NOTE_EXIT` delivers.
            loop {
                // SAFETY: `event` is a valid stack `kevent`; null timeout waits until event.
                let n = unsafe {
                    libc::kevent(
                        kq,
                        std::ptr::null(),
                        0,
                        &raw mut event,
                        1,
                        std::ptr::null(),
                    )
                };
                if n < 0 {
                    let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                    if err == libc::EINTR {
                        continue;
                    }
                    break;
                }
                if n > 0 {
                    break;
                }
            }
            // SAFETY: closing our owned kqueue fd.
            unsafe {
                libc::close(kq);
            }
            terminate_self();
        });
}
