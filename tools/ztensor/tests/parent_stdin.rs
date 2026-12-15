#![cfg(unix)]

use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

#[test]
fn closing_parent_stdin_stops_an_import() {
    let source = tempfile::tempdir().unwrap();
    let weights = source.path().join("weights.gguf");
    let status = Command::new("mkfifo").arg(&weights).status().unwrap();
    assert!(status.success(), "mkfifo failed: {status}");
    let mut child = Command::new(env!("CARGO_BIN_EXE_ztensor"))
        .args(["import", "--parent-stdin"])
        .arg(source.path())
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    // The shell closes the importer's stdin only after the weights pipe opens,
    // then holds the pipe open without sending weights until the test ends.
    let mut writer = Command::new("sh")
        .args(["-ec", r#"exec 3>"$1"; exec >&-; read -r hold"#, "sh"])
        .arg(weights)
        .stdin(Stdio::piped())
        .stdout(child.stdin.take().unwrap())
        .spawn()
        .unwrap();

    let deadline = Instant::now() + Duration::from_secs(10);
    while child.try_wait().unwrap().is_none() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(10));
    }
    let timed_out = child.try_wait().unwrap().is_none();
    if timed_out {
        let _ = child.kill();
    }
    let _ = writer.kill();
    writer.wait().unwrap();
    let output = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !timed_out,
        "import did not exit after stdin closed: {stderr}"
    );
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("standard input closed"), "{stderr}");
}
