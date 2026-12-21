//! A watched process that dies of a signal says why: its watch logs the
//! signal and the last fire the process noted, though a SIGKILL left it no
//! word of its own, and then ends by that signal itself, so whatever
//! supervises the watch sees the signal, not an exit code.

#![cfg(all(target_os = "linux", feature = "process"))]
// the test process kills itself: libc's `kill`
#![allow(unsafe_code)]

use std::os::unix::process::ExitStatusExt;
use std::process::Command;

const CHILD: &str = "PIE_WATCH_TEST_CHILD";

#[test]
fn a_watched_process_killed_by_a_signal_says_why() {
    if std::env::var_os(CHILD).is_some() {
        // the watched process: its watch ends as its child did, it runs on
        if let Some(end) = daemon::watch::watch("worker", daemon::watch::Memory::default) {
            std::process::exit(i32::from(end.code()));
        }
        assert!(daemon::watch::watched());
        daemon::watch::note_fire(&daemon::watch::Fire {
            engine: 0,
            fire: 7,
            steps: 1,
            rows: 4,
            lanes: 1,
            instances: &[3],
        });
        // SAFETY: the process kills itself, as the OOM killer would.
        unsafe {
            libc::kill(libc::getpid(), libc::SIGKILL);
        }
        unreachable!("a SIGKILL ends the process");
    }
    let out = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "a_watched_process_killed_by_a_signal_says_why",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .expect("the test runs itself watched");
    let log = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.signal(),
        Some(9),
        "the watch ends by its child's signal: {log}"
    );
    assert!(
        log.contains("was killed by signal 9 (SIGKILL)"),
        "the watch logs the signal: {log}"
    );
    assert!(
        log.contains("its last state")
            && log.contains("engine 0 was handed fire 7: 1 step(s), 4 rows over 1 lanes")
            && log.contains("[3]"),
        "and the fire the process last noted: {log}"
    );
}
