//! A process that ends for a fault it can name logs that name as its last
//! line, and its watch adds none below it.

#![cfg(all(target_os = "linux", feature = "process"))]

use std::process::Command;
use std::time::Duration;

const CHILD: &str = "PIE_LAST_LINE_TEST_CHILD";
const WHY: &str = "the device's memory ran out while serving";

#[test]
fn a_process_that_says_why_it_ends_says_it_last() {
    if std::env::var_os(CHILD).is_some() {
        if let Some(end) = daemon::watch::watch("server", daemon::watch::Memory::default) {
            std::process::exit(i32::from(end.code()));
        }
        tracing_subscriber::fmt()
            .with_writer(std::io::stderr)
            .with_ansi(false)
            .init();
        tokio::runtime::Runtime::new().expect("a runtime").block_on(
            daemon::stop::exit_after_fatal_fault("server", WHY, Duration::from_secs(5), async {
                tracing::info!("the teardown says this")
            }),
        );
    }
    let out = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "a_process_that_says_why_it_ends_says_it_last",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .expect("the test runs itself watched");
    let log = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{log}");
    let last = log.lines().rfind(|line| !line.trim().is_empty());
    assert!(last.is_some_and(|line| line.contains(WHY)), "{log}");
}
