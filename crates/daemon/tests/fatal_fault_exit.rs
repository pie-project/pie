//! A fatal shard fault ends the process within its grace, even when a lane is
//! wedged: the error frames are flushed first, and neither a teardown that
//! never finishes nor a destructor that never returns holds the exit.
//!
//! The test binary runs itself as the faulting process (`PIE_FAULT_EXIT_ROLE`).

use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const GRACE: Duration = Duration::from_millis(1500);
const FRAME: &str = "event: error lane faulted";
const CAUSE: &str = "shard 1 faulted";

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

/// As a driver's clean-up at an ordinary exit that waits for a hung device.
extern "C" fn never_done() {
    forever();
}

fn forever() {
    loop {
        std::thread::park();
    }
}

/// An orderly stop, asked for by a signal: its teardown ends, or never does,
/// its device ended or not, or a write of it fails, or a second signal comes
/// while it drains.
#[cfg(unix)]
async fn stopped(how: &str) -> std::process::ExitCode {
    let global = daemon::GlobalArgs {
        config: None,
        log_level: "info".into(),
        metrics_listen: None,
    };
    let ctx = daemon::init(daemon::BootSpec::new("test"), global).expect("it boots");
    let term = || {
        let me = std::process::id().to_string();
        let sent = Command::new("kill").args(["-TERM", &me]).status();
        assert!(sent.expect("a signal").success());
    };
    let twice = how == "signaled twice";
    let hangs = how.starts_with("hung");
    let leaving = u8::from(how == "hung on a device that ended");
    let written = how != "unwritten";
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(200));
        term();
        if twice {
            std::thread::sleep(Duration::from_millis(200));
            term();
        }
    });
    let (_fault, no_fault) = tokio::sync::oneshot::channel::<String>();
    let on_signal = async move {
        if twice {
            std::future::pending::<()>().await;
        }
        daemon::stop::tear_down(
            "test",
            GRACE,
            move || leaving,
            |stage| async move {
                stage.at("the engine and its device");
                if hangs {
                    // A teardown that blocks its thread in a driver's call.
                    forever();
                }
            },
        )
        .await;
        written
    };
    let never = std::future::pending();
    (ctx.run_until_signal_or_fault(no_fault, GRACE, on_signal, never)).await
}

static LOST: AtomicBool = AtomicBool::new(false);

struct LostAsItGoes;

impl Drop for LostAsItGoes {
    fn drop(&mut self) {
        LOST.store(true, Ordering::Release);
        eprintln!("the device was lost");
    }
}

#[allow(unsafe_code)]
fn child(role: &str) {
    #[cfg(unix)]
    // SAFETY: a handler that touches nothing.
    unsafe {
        libc::atexit(never_done);
    }
    let rt = tokio::runtime::Runtime::new().expect("a runtime");
    if let Some(ended) = role.strip_prefix("load ") {
        // A blocking task the runtime's own drop would wait for.
        rt.spawn_blocking(forever);
        // The device reports its loss as what the load held is let go.
        let serve = async move {
            let _held = LostAsItGoes;
            match ended {
                "refused" => anyhow::bail!("the load is refused: {CAUSE}"),
                _ => anyhow::Ok(()),
            }
        };
        let _ = daemon::stop::run(&rt, serve, || LOST.load(Ordering::Acquire), |_| 3);
        unreachable!("the process leaves in `run`");
    }
    let _wedged = WedgedLane;
    // A blocking task that never ends holds a runtime's shutdown too.
    rt.spawn_blocking(|| {
        loop {
            std::thread::park();
        }
    });
    #[cfg(unix)]
    if let Some(stop) = role.strip_prefix("stop ") {
        let code = rt.block_on(stopped(stop));
        // As `main` answers it.
        let whole = code == std::process::ExitCode::SUCCESS;
        daemon::stop::exit_now(i32::from(!whole));
    }
    let wedged_flush = role == "wedged-flush";
    let blocking_flush = role == "blocking-flush";
    rt.block_on(daemon::stop::exit_after_fatal_fault(
        "test",
        CAUSE,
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

/// [`run`]'s last line on stderr.
fn last_line(role: &str) -> (Option<i32>, Duration, String) {
    let t0 = Instant::now();
    let out = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "fault_exit_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("PIE_FAULT_EXIT_ROLE", role)
        .output()
        .expect("the child runs");
    let log = String::from_utf8_lossy(&out.stderr).into_owned();
    let last = log.lines().rfind(|line| !line.trim().is_empty());
    (
        out.status.code(),
        t0.elapsed(),
        last.unwrap_or_default().to_string(),
    )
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

/// Where a device is beyond help the process leaves past the runtime's drop
/// and past a clean-up at exit that never returns: with a refused load's own
/// status and its refusal the last line, though the device was lost since,
/// and with 0 where it had stopped in order.
#[test]
fn a_process_whose_device_ended_leaves_past_a_cleanup_that_never_returns() {
    let (code, took, last) = last_line("load refused");
    assert_eq!(code, Some(3), "the load's status: {last}");
    assert!(last.contains(CAUSE), "the cause is last: {last}");
    assert!(took < Duration::from_secs(10), "took {took:?}");
    let (code, took, last) = last_line("load stopped");
    assert_eq!(code, Some(0), "an orderly stop stays one: {last}");
    assert!(took < Duration::from_secs(10), "took {took:?}");
}

/// An orderly stop leaves with 0 where its teardown ends, 1 where a write it
/// had to finish was not made, and at its bound where the teardown never
/// ends, with the status asked for then, saying last what it waited for. A
/// second signal leaves at once, with 128 and its number.
#[test]
#[cfg(unix)]
fn an_orderly_stop_is_bounded_and_a_second_signal_ends_it() {
    let (code, took, last) = last_line("stop in order");
    assert_eq!(code, Some(0), "{last}");
    assert!(took < GRACE, "it waits for nothing, took {took:?}");
    let (code, _, last) = last_line("stop unwritten");
    assert_eq!(code, Some(1), "{last}");
    for (how, status, level) in [
        ("stop hung", 0, "WARN"),
        ("stop hung on a device that ended", 1, "ERROR"),
    ] {
        let (code, took, last) = last_line(how);
        assert_eq!(code, Some(status), "{last}");
        assert!(
            last.contains(level)
                && last.contains("not through in 1.5s (at the engine and its device)"),
            "{last}"
        );
        assert!(
            took >= GRACE && took < GRACE + Duration::from_secs(8),
            "took {took:?}"
        );
    }
    let (code, took, last) = last_line("stop signaled twice");
    assert_eq!(code, Some(128 + 15), "{last}");
    assert!(last.contains("a second signal"), "{last}");
    assert!(took < Duration::from_secs(5), "took {took:?}");
}
