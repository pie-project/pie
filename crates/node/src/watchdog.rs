//! Cross-platform parent-death watchdog preventing orphan model/shard workers.
//!
//! - On Linux: spawns a dedicated OS thread blocked in `poll()` on a process fd
//!   opened via `pidfd_open(parent_pid, 0)` (zero CPU polling). Unlike
//!   `PR_SET_PDEATHSIG`—which binds to the spawning parent *thread* and misfires
//!   when Tokio worker threads exit—`pidfd_open` tracks the parent *process*
//!   (TGID) reliably across multi-threaded async launchers.
//! - On macOS: spawns a dedicated OS thread blocked in `kqueue` with
//!   `EVFILT_PROC` + `NOTE_EXIT` watching `parent_pid` (zero CPU polling).
//! - On both platforms, kernel fds are owned via [`std::os::fd::OwnedFd`] so
//!   they never leak on any return path, and when the parent exits (even via
//!   `SIGKILL`), the watchdog sends `SIGTERM` to this process (or its process
//!   group when it is group leader) and escalates to `_exit(1)` after 250 ms.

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
    install_linux_pidfd_watchdog(parent_pid);

    #[cfg(windows)]
    install_windows_wait_watchdog(parent_pid);

    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    {
        let _ = parent_pid;
    }
}

/// Puts a spawned child (and every process it spawns after) in this
/// process's kill-on-close job, so the child tree dies with this process
/// however it ends, including a hard kill no watchdog of its own observes:
/// the Windows stand-in for a Unix process group signalled on teardown.
/// A no-op elsewhere and when the job cannot be made or joined.
pub fn adopt_child(pid: u32) {
    #[cfg(windows)]
    windows_job::adopt(pid);
    #[cfg(not(windows))]
    {
        let _ = pid;
    }
}

#[cfg(windows)]
#[allow(unsafe_code)]
mod windows_job {
    use std::sync::OnceLock;

    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject,
    };
    use windows_sys::Win32::System::Threading::{
        OpenProcess, PROCESS_SET_QUOTA, PROCESS_TERMINATE,
    };

    /// The job's handle, held (never closed) for the process's life: the
    /// kernel closes it as the process ends, which kills the job.
    struct Job(HANDLE);
    // SAFETY: a job handle is a kernel object reference usable from any thread.
    unsafe impl Send for Job {}
    // SAFETY: as above; the handle is only read after creation.
    unsafe impl Sync for Job {}

    fn job() -> Option<&'static Job> {
        static JOB: OnceLock<Option<Job>> = OnceLock::new();
        JOB.get_or_init(|| {
            // SAFETY: an anonymous job with default security has no preconditions.
            let job = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            if job.is_null() {
                return None;
            }
            // SAFETY: a plain C struct; all-zero is valid.
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            // SAFETY: `job` is live and `info` is the class's struct, sized as passed.
            let ok = unsafe {
                SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    (&raw const info).cast(),
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                )
            };
            if ok == 0 {
                // SAFETY: created above, closed once.
                unsafe { CloseHandle(job) };
                return None;
            }
            Some(Job(job))
        })
        .as_ref()
    }

    pub(super) fn adopt(pid: u32) {
        let Some(job) = job() else {
            return;
        };
        // SAFETY: opening by PID has no preconditions; null is a refusal.
        let process = unsafe { OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, 0, pid) };
        if process.is_null() {
            return;
        }
        // SAFETY: both handles are live; nested jobs are allowed (Windows 8+).
        unsafe { AssignProcessToJobObject(job.0, process) };
        // SAFETY: opened above, closed once.
        unsafe { CloseHandle(process) };
    }
}

/// Waits on the parent's process handle (zero CPU) and ends this process
/// when it signals. A parent that already exited, or whose PID now names a
/// process younger than this one (reused), ends it at once.
#[cfg(windows)]
#[allow(unsafe_code)]
fn install_windows_wait_watchdog(parent_pid: u32) {
    use windows_sys::Win32::Foundation::{
        CloseHandle, ERROR_INVALID_PARAMETER, FILETIME, GetLastError, HANDLE,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetProcessTimes, INFINITE, OpenProcess,
        PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE, TerminateProcess,
        WaitForSingleObject,
    };

    fn created(process: HANDLE) -> Option<u64> {
        let zero = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let (mut c, mut e, mut k, mut u) = (zero, zero, zero, zero);
        // SAFETY: `process` is live with query rights; all four are writable.
        let ok = unsafe { GetProcessTimes(process, &mut c, &mut e, &mut k, &mut u) };
        (ok != 0).then(|| (u64::from(c.dwHighDateTime) << 32) | u64::from(c.dwLowDateTime))
    }

    fn end_self() -> ! {
        // SAFETY: ends this process at once, as `_exit` does on Unix; the
        // job this process leads (if any) takes its children with it.
        unsafe { TerminateProcess(GetCurrentProcess(), 1) };
        std::process::exit(1);
    }

    let _ = std::thread::Builder::new()
        .name("pie-pdeath-wait".to_string())
        .spawn(move || {
            // SAFETY: opening by PID has no preconditions; null is a refusal.
            let parent = unsafe {
                OpenProcess(
                    PROCESS_SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION,
                    0,
                    parent_pid,
                )
            };
            if parent.is_null() {
                // SAFETY: reads this thread's last error, set by `OpenProcess`.
                if unsafe { GetLastError() } == ERROR_INVALID_PARAMETER {
                    end_self(); // no such process: the parent is gone
                }
                return; // not ours to watch (access refused)
            }
            // SAFETY: the pseudo-handle for this process needs no closing.
            let own = created(unsafe { GetCurrentProcess() });
            if let (Some(own), Some(theirs)) = (own, created(parent))
                && theirs > own
            {
                // SAFETY: opened above, closed once.
                unsafe { CloseHandle(parent) };
                end_self(); // the PID was reused: the real parent is gone
            }
            // SAFETY: `parent` is live with SYNCHRONIZE rights.
            unsafe { WaitForSingleObject(parent, INFINITE) };
            // SAFETY: opened above, closed once.
            unsafe { CloseHandle(parent) };
            end_self();
        });
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[allow(unsafe_code)]
fn terminate_self() -> ! {
    // SAFETY: if we lead our own process group (e.g. `NodeSupervisor` child),
    // signal the group so grandchildren die too; otherwise signal only self so
    // we never hit an enclosing launcher/test runner sharing our pgrp.
    unsafe {
        let pid = libc::getpid();
        let target = if libc::getpgrp() == pid { 0 } else { pid };
        libc::kill(target, libc::SIGTERM);
    }
    std::thread::sleep(std::time::Duration::from_millis(250));
    // SAFETY: final escalation after grace window.
    unsafe {
        libc::_exit(1);
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[allow(unsafe_code)]
fn parent_is_gone(parent_pid: u32) -> bool {
    // SAFETY: `getppid()` and `kill(pid, 0)` probe parent liveness only.
    unsafe {
        libc::getppid() as u32 != parent_pid
            || (libc::kill(parent_pid as libc::pid_t, 0) != 0
                && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH))
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn fallback_poll_parent(parent_pid: u32) -> ! {
    loop {
        if parent_is_gone(parent_pid) {
            terminate_self();
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
}

#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
fn install_linux_pidfd_watchdog(parent_pid: u32) {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

    let _ = std::thread::Builder::new()
        .name("pie-pdeath-pidfd".to_string())
        .spawn(move || {
            // SAFETY: `SYS_pidfd_open(pid, 0)` allocates a process fd tracking
            // the parent TGID (whole process, independent of spawning thread).
            let raw_fd = unsafe {
                libc::syscall(
                    libc::SYS_pidfd_open,
                    parent_pid as libc::pid_t,
                    0 as libc::c_uint,
                )
            };
            if raw_fd < 0 {
                let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                if err == libc::ESRCH {
                    terminate_self();
                }
                fallback_poll_parent(parent_pid);
            }

            // SAFETY: `raw_fd >= 0` is a freshly opened pidfd owned exclusively here.
            let pidfd = unsafe { OwnedFd::from_raw_fd(raw_fd as libc::c_int) };

            // Close the fork/exec race window: if the parent died and its PID was
            // already reparented before `pidfd_open`, terminate immediately.
            if parent_is_gone(parent_pid) {
                drop(pidfd);
                terminate_self();
            }

            let mut pfd = libc::pollfd {
                fd: pidfd.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            loop {
                // SAFETY: `pfd` is a valid stack `pollfd`; timeout `-1` blocks
                // with zero CPU polling until the parent process exits.
                let rc = unsafe { libc::poll(&raw mut pfd, 1, -1) };
                if rc < 0 {
                    let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                    if err == libc::EINTR {
                        continue;
                    }
                    break;
                }
                if rc > 0 {
                    break;
                }
            }
            drop(pidfd);
            terminate_self();
        });
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
fn install_macos_kqueue_watchdog(parent_pid: u32) {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

    let _ = std::thread::Builder::new()
        .name("pie-pdeath-kqueue".to_string())
        .spawn(move || {
            // SAFETY: `kqueue()` allocates a fresh kernel event queue fd owned here.
            let raw_kq = unsafe { libc::kqueue() };
            if raw_kq < 0 {
                fallback_poll_parent(parent_pid);
            }
            // SAFETY: `raw_kq >= 0` is a freshly opened kqueue fd owned exclusively here.
            let kq = unsafe { OwnedFd::from_raw_fd(raw_kq) };

            let change = libc::kevent {
                ident: parent_pid as libc::uintptr_t,
                filter: libc::EVFILT_PROC,
                flags: libc::EV_ADD | libc::EV_ENABLE | libc::EV_ONESHOT,
                fflags: libc::NOTE_EXIT,
                data: 0,
                udata: std::ptr::null_mut(),
            };
            // SAFETY: `libc::kevent` is a plain C struct; zero-init is valid before `kevent()` fills it.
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
                    kq.as_raw_fd(),
                    &raw const change,
                    1,
                    &raw mut event,
                    1,
                    &raw const zero_ts,
                )
            };
            if reg < 0 {
                let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                drop(kq);
                if err == libc::ESRCH {
                    terminate_self();
                }
                return;
            }
            if reg > 0 && (event.filter == libc::EVFILT_PROC || (event.flags & libc::EV_ERROR) != 0)
            {
                drop(kq);
                terminate_self();
            }

            // Re-check liveness after registration to close the pre-registration window.
            if parent_is_gone(parent_pid) {
                drop(kq);
                terminate_self();
            }

            // Block indefinitely (zero CPU polling) until `NOTE_EXIT` delivers.
            loop {
                // SAFETY: `event` is a valid stack `kevent`; null timeout waits until event.
                let n = unsafe {
                    libc::kevent(
                        kq.as_raw_fd(),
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
            drop(kq);
            terminate_self();
        });
}
