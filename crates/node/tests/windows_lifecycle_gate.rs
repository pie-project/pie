//! Windows process lifecycle: a child dies with its parent however the parent
//! ends. Two mechanisms, each checked alone by hard-killing a middle process:
//! the child's parent-death watchdog (`PIE_WATCH_PARENT_PID`), and the
//! parent's kill-on-close job (`adopt_child`).
#![cfg(windows)]
#![allow(unsafe_code)]

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows_sys::Win32::System::Threading::{
    OpenProcess, PROCESS_SYNCHRONIZE, WaitForSingleObject,
};

const ROLE: &str = "PIE_WIN_LIFECYCLE_ROLE";
const PID_FILE: &str = "PIE_WIN_LIFECYCLE_PID_FILE";

/// Whether `pid` exits within `within` (true also when it is already gone).
fn exits_within(pid: u32, within: Duration) -> bool {
    // SAFETY: opening by PID has no preconditions; null means no such process.
    let process = unsafe { OpenProcess(PROCESS_SYNCHRONIZE, 0, pid) };
    if process.is_null() {
        return true;
    }
    // SAFETY: `process` is live with SYNCHRONIZE rights.
    let waited = unsafe { WaitForSingleObject(process, within.as_millis() as u32) };
    // SAFETY: opened above, closed once.
    unsafe { CloseHandle(process) };
    waited == WAIT_OBJECT_0
}

/// The helper roles this test binary plays when re-run with [`ROLE`] set.
#[test]
fn lifecycle_helper_entry() {
    let Ok(role) = std::env::var(ROLE) else {
        return;
    };
    let exe = std::env::current_exe().unwrap();
    match role.as_str() {
        // The middle process: spawn a grandchild guarded one way, report its
        // PID, then wait to be killed.
        "middle-watchdog" | "middle-job" => {
            let mut cmd = Command::new(&exe);
            cmd.args(["lifecycle_helper_entry", "--exact", "--nocapture"])
                .env(ROLE, "leaf")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            if role == "middle-watchdog" {
                cmd.env(node::WATCH_PARENT_PID_ENV, std::process::id().to_string());
            }
            #[allow(
                clippy::zombie_processes,
                reason = "the leaf outlives this process by design"
            )]
            let leaf = cmd.spawn().unwrap();
            if role == "middle-job" {
                node::watchdog::adopt_child(leaf.id());
            }
            std::fs::write(std::env::var(PID_FILE).unwrap(), leaf.id().to_string()).unwrap();
            std::thread::sleep(Duration::from_secs(120));
        }
        // A daemon's signal wait: exits 7 when asked to stop.
        "stoppable" => {
            let rt = tokio::runtime::Runtime::new().unwrap();
            rt.block_on(node::stop::stop_requested());
            std::process::exit(7);
        }
        // The leaf: install the watchdog if asked, then outlive the test.
        "leaf" => {
            node::install_parent_death_watchdog_from_env();
            std::thread::sleep(Duration::from_secs(120));
        }
        other => panic!("unknown role {other}"),
    }
}

fn leaf_dies_with_killed_middle(role: &str) {
    let exe = std::env::current_exe().unwrap();
    let pid_file = std::env::temp_dir().join(format!("pie-win-lc-{role}-{}", std::process::id()));
    let _ = std::fs::remove_file(&pid_file);
    let mut middle = Command::new(&exe)
        .args(["lifecycle_helper_entry", "--exact", "--nocapture"])
        .env(ROLE, role)
        .env(PID_FILE, &pid_file)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let t0 = Instant::now();
    let leaf: u32 = loop {
        if let Some(pid) = std::fs::read_to_string(&pid_file)
            .ok()
            .and_then(|s| s.trim().parse().ok())
        {
            break pid;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(30),
            "middle never reported its leaf"
        );
        std::thread::sleep(Duration::from_millis(20));
    };
    assert!(
        !exits_within(leaf, Duration::from_millis(300)),
        "leaf exited on its own"
    );

    middle.kill().unwrap(); // TerminateProcess: no cleanup runs in the middle
    middle.wait().unwrap();
    let _ = std::fs::remove_file(&pid_file);
    assert!(
        exits_within(leaf, Duration::from_secs(5)),
        "{role}: leaf {leaf} outlived its hard-killed parent"
    );
}

#[test]
fn a_watchdog_child_dies_with_its_hard_killed_parent() {
    leaf_dies_with_killed_middle("middle-watchdog");
}

#[test]
fn an_adopted_child_dies_with_its_hard_killed_parent() {
    leaf_dies_with_killed_middle("middle-job");
}

/// A stop request reaches a console-less process and it exits on its own
/// (the drain path), not by termination.
#[test]
fn a_stop_request_ends_a_waiting_process_gracefully() {
    let exe = std::env::current_exe().unwrap();
    let mut child = Command::new(&exe)
        .args(["lifecycle_helper_entry", "--exact", "--nocapture"])
        .env(ROLE, "stoppable")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let t0 = Instant::now();
    while !node::stop::request_stop(child.id()) {
        assert!(
            t0.elapsed() < Duration::from_secs(30),
            "the stop event never appeared"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    let t1 = Instant::now();
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            assert_eq!(
                status.code(),
                Some(7),
                "stopped by something other than the request"
            );
            break;
        }
        assert!(
            t1.elapsed() < Duration::from_secs(5),
            "a requested stop did not end the process"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}
