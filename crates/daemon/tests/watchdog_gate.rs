//! OS-native parent-death watchdog (`EVFILT_PROC` on macOS, `pidfd_open`+`poll`
//! on Linux): verifies a watched child terminates automatically with zero
//! orphans when its parent exits abruptly via `SIGKILL`.

#![cfg(unix)]

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[allow(unsafe_code)]
fn pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    // SAFETY: `kill(pid, 0)` only checks process existence without sending a signal.
    let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
    if rc == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
}

#[allow(unsafe_code)]
fn sigkill_pid(pid: u32) {
    // SAFETY: sending SIGKILL to a test helper subprocess owned by this test.
    unsafe {
        libc::kill(pid as libc::pid_t, libc::SIGKILL);
    }
}

/// Helper test invoked as a subprocess by `parent_death_watchdog_kills_child_on_parent_sigkill`
/// (acts as either the intermediate parent or the watched grandchild).
#[test]
fn pdeath_helper_entry() {
    let Ok(role) = std::env::var("PIE_TEST_PDEATH_ROLE") else {
        return;
    };
    let pid_file =
        PathBuf::from(std::env::var("PIE_TEST_PDEATH_PID_FILE").expect("PIE_TEST_PDEATH_PID_FILE"));
    match role.as_str() {
        "parent" => {
            let exe = std::env::current_exe().expect("current_exe");
            let mut child = Command::new(exe)
                .args(["pdeath_helper_entry", "--exact", "--nocapture"])
                .env("PIE_TEST_PDEATH_ROLE", "grandchild")
                .env("PIE_TEST_PDEATH_PPID", std::process::id().to_string())
                .env("PIE_TEST_PDEATH_PID_FILE", &pid_file)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn grandchild");
            // Sleep until killed with SIGKILL by the test harness.
            std::thread::sleep(Duration::from_secs(30));
            let _ = child.kill();
            let _ = child.wait();
        }
        "grandchild" => {
            let ppid: u32 = std::env::var("PIE_TEST_PDEATH_PPID")
                .expect("PIE_TEST_PDEATH_PPID")
                .parse()
                .expect("parse ppid");
            daemon::watchdog::install_parent_death_watchdog(ppid);
            std::fs::write(&pid_file, format!("{}\n", std::process::id()))
                .expect("write grandchild pid");
            // Wait up to 30s; the parent-death watchdog must terminate us well before this.
            std::thread::sleep(Duration::from_secs(30));
        }
        other => panic!("unknown PIE_TEST_PDEATH_ROLE={other}"),
    }
}

#[test]
fn parent_death_watchdog_kills_child_on_parent_sigkill() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let pid_file = tmp.path().join("grandchild.pid");
    let exe = std::env::current_exe().expect("current_exe");

    let mut parent = Command::new(&exe)
        .args(["pdeath_helper_entry", "--exact", "--nocapture"])
        .env("PIE_TEST_PDEATH_ROLE", "parent")
        .env("PIE_TEST_PDEATH_PID_FILE", &pid_file)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn parent helper");
    let parent_pid = parent.id();

    let wait_deadline = Instant::now() + Duration::from_secs(5);
    let grandchild_pid: u32 = loop {
        if let Ok(raw) = std::fs::read_to_string(&pid_file)
            && let Ok(pid) = raw.trim().parse::<u32>()
            && pid > 1
        {
            break pid;
        }
        assert!(
            Instant::now() < wait_deadline,
            "grandchild never wrote pid file"
        );
        std::thread::sleep(Duration::from_millis(25));
    };
    assert!(
        pid_alive(grandchild_pid),
        "grandchild {grandchild_pid} should be alive before parent SIGKILL"
    );

    sigkill_pid(parent_pid);
    let _ = parent.wait();

    let kill_deadline = Instant::now() + Duration::from_secs(4);
    while pid_alive(grandchild_pid) && Instant::now() < kill_deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    let survived = pid_alive(grandchild_pid);
    if survived {
        sigkill_pid(grandchild_pid);
    }
    assert!(
        !survived,
        "watched grandchild {grandchild_pid} survived parent SIGKILL (orphan leak)"
    );
}
