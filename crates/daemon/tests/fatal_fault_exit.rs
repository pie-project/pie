//! A fatal shard fault ends the process within its grace, even when a lane is
//! wedged: the error frames are flushed first, and neither a teardown that
//! never finishes nor a destructor that never returns holds the exit.
//!
//! The test binary runs itself as the faulting process (`PIE_FAULT_EXIT_ROLE`).

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const GRACE: Duration = Duration::from_millis(1500);
const FRAME: &str = "event: error lane faulted";

/// Holds a drop that never returns, as a scheduler joining a lane wedged in
/// a driver call does.
struct WedgedLane;

impl Drop for WedgedLane {
    fn drop(&mut self) {
        loop {
            std::thread::park();
        }
    }
}

fn child(role: &str) {
    let rt = tokio::runtime::Runtime::new().expect("a runtime");
    let _wedged = WedgedLane;
    // A blocking task that never ends holds a runtime's shutdown too.
    rt.spawn_blocking(|| {
        loop {
            std::thread::park();
        }
    });
    let wedged_flush = role == "wedged-flush";
    let blocking_flush = role == "blocking-flush";
    rt.block_on(daemon::stop::exit_after_fatal_fault(
        "test",
        "shard 1 faulted",
        GRACE,
        async move {
            println!("{FRAME}");
            if wedged_flush {
                std::future::pending::<()>().await;
            }
            if blocking_flush {
                // A teardown that blocks its thread (a drop joining a wedged
                // lane) inside a poll: no async timer can fire past it.
                drop(WedgedLane);
            }
        },
    ));
}

fn run(role: &str) -> (Option<i32>, Duration, String) {
    let t0 = Instant::now();
    let out = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "fault_exit_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("PIE_FAULT_EXIT_ROLE", role)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .expect("the child runs");
    (
        out.status.code(),
        t0.elapsed(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
    )
}

#[test]
fn fault_exit_child() {
    if let Ok(role) = std::env::var("PIE_FAULT_EXIT_ROLE") {
        child(&role);
        unreachable!("exit_after_fatal_fault returned");
    }
}

#[test]
fn a_fatal_fault_exits_past_a_wedged_lane_with_its_error_frame_flushed() {
    let (code, took, stdout) = run("wedged-drop");
    assert_eq!(code, Some(1), "a flushed fault exits 1 (stdout: {stdout})");
    assert!(
        stdout.contains(FRAME),
        "the error frame reached the client: {stdout}"
    );
    assert!(
        took < Duration::from_secs(10),
        "exited past the wedged lane, took {took:?}"
    );
}

#[test]
fn a_fatal_fault_whose_teardown_wedges_exits_after_its_grace() {
    let (code, took, stdout) = run("wedged-flush");
    assert_eq!(
        code,
        Some(2),
        "a teardown past its grace exits 2 (stdout: {stdout})"
    );
    assert!(
        stdout.contains(FRAME),
        "the frame sent before the wedge arrived: {stdout}"
    );
    assert!(took >= GRACE, "waited out the grace, took {took:?}");
    assert!(
        took < GRACE + Duration::from_secs(8),
        "exited within the grace and ε, took {took:?}"
    );
}

#[test]
fn a_fatal_fault_whose_teardown_blocks_its_thread_exits_after_its_grace() {
    let (code, took, stdout) = run("blocking-flush");
    assert_eq!(
        code,
        Some(2),
        "a blocked teardown exits 2 (stdout: {stdout})"
    );
    assert!(
        stdout.contains(FRAME),
        "the frame sent before the wedge arrived: {stdout}"
    );
    assert!(took >= GRACE, "waited out the grace, took {took:?}");
    assert!(
        took < GRACE + Duration::from_secs(8),
        "exited within the grace and ε, took {took:?}"
    );
}
