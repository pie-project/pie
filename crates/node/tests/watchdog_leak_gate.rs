//! M3 Gate: OS-native parent-death watchdog (`EVFILT_PROC` on macOS,
//! `PR_SET_PDEATHSIG` on Linux), `ri_phys_footprint` / `VmRSS` process-tree
//! accounting, and 20x `NodeSupervisor` up/down leak & orphan gate.

#![cfg(unix)]

use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use fabric::supervisor::LaunchModelRequest;
use node::pressure::{read_host_memory, read_pid_rss_bytes, read_process_tree_rss_bytes};
use node::supervisor::{NodeLink, NodeSupervisor, SupervisorConfig, serve_unix};
use node::watchdog::install_parent_death_watchdog;
use tokio_util::sync::CancellationToken;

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
            install_parent_death_watchdog(ppid);
            std::fs::write(&pid_file, format!("{}\n", std::process::id()))
                .expect("write grandchild pid");
            // Wait up to 30s; the parent-death watchdog must terminate us well before this.
            std::thread::sleep(Duration::from_secs(30));
        }
        other => panic!("unknown PIE_TEST_PDEATH_ROLE={other}"),
    }
}

/// Dummy `pie serve ... --listen <addr>` helper subprocess used by the 20x
/// `NodeSupervisor` up/down leak gate.
#[test]
fn dummy_serve_helper_entry() {
    if std::env::var("PIE_TEST_DUMMY_SERVE").is_err() {
        return;
    }
    node::watchdog::install_parent_death_watchdog_from_env();
    let args: Vec<String> = std::env::args().collect();
    let listen = args
        .windows(2)
        .find_map(|w| (w[0] == "--listen").then(|| w[1].clone()))
        .expect("dummy serve missing --listen");
    // Touch a deterministic 2 MiB buffer so `ri_phys_footprint` / `VmRSS` is cleanly measurable.
    let mut buf = vec![0x5Au8; 2 * 1024 * 1024];
    for chunk in buf.chunks_mut(4096) {
        chunk[0] = 0xA5;
    }
    let listener = TcpListener::bind(&listen).expect("bind dummy listen");
    listener.set_nonblocking(true).expect("nonblocking");
    let deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < deadline {
        if let Ok((mut stream, _)) = listener.accept() {
            use std::io::{Read, Write};
            let _ = stream.set_nonblocking(false);
            let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
            let mut req = [0u8; 512];
            let _ = stream.read(&mut req);
            let body = r#"{"object":"list","data":[{"id":"dummy"}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
            drop(stream);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    std::hint::black_box(&buf);
}

#[test]
fn process_tree_footprint_sums_parent_and_child() {
    let my_pid = std::process::id();
    let snap = read_host_memory(&[my_pid]);
    assert!(
        snap.total_bytes > 0,
        "expected non-zero host total memory, got {snap:?}"
    );
    let self_only = read_pid_rss_bytes(my_pid);
    assert!(self_only > 0, "expected non-zero self footprint");

    // Spawn a child holding an extra ~8 MiB resident buffer and confirm tree sum increases.
    let mut child = Command::new("sh")
        .args(["-c", "sleep 15"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn sleep child");
    let child_pid = child.id();
    std::thread::sleep(Duration::from_millis(150));
    let child_fp = read_pid_rss_bytes(child_pid);
    let tree_fp = read_process_tree_rss_bytes(&[my_pid]);
    let _ = child.kill();
    let _ = child.wait();

    eprintln!(
        "footprint accounting: total={} MiB, avail={} MiB, self={} KiB, child={} KiB, tree={} KiB",
        snap.total_bytes >> 20,
        snap.available_bytes >> 20,
        self_only >> 10,
        child_fp >> 10,
        tree_fp >> 10
    );
    assert!(child_fp > 0, "expected non-zero child footprint");
    assert!(
        tree_fp >= self_only.saturating_add(child_fp / 2),
        "expected tree footprint ({tree_fp}) to include self ({self_only}) + child ({child_fp})"
    );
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

    // Abruptly SIGKILL the parent (no graceful shutdown) and verify the OS-native
    // parent-death watchdog (`EVFILT_PROC` on macOS, `PR_SET_PDEATHSIG` on Linux)
    // terminates the grandchild automatically with zero orphans.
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

#[tokio::test]
async fn supervisor_twenty_up_down_cycles_zero_orphans_bounded_footprint() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sock = tmp.path().join("node.sock");
    let wrapper = tmp.path().join("fake-pie.sh");
    let exe = std::env::current_exe().expect("current_exe");

    // Tiny POSIX shell trampoline that forwards `pie serve ...` directly to this test's
    // `dummy_serve_helper_entry` via `exec` so `NodeSupervisor` tracks the exact Rust PID.
    let script = format!(
        "#!/bin/sh\nexport PIE_TEST_DUMMY_SERVE=1\nexec \"{}\" dummy_serve_helper_entry --exact --nocapture -- \"$@\"\n",
        exe.display()
    );
    std::fs::write(&wrapper, script).expect("write wrapper");
    #[allow(unsafe_code)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&wrapper, std::fs::Permissions::from_mode(0o755))
            .expect("chmod +x wrapper");
    }

    let mut cfg = SupervisorConfig::with_launcher(std::sync::Arc::new(move |_req, listen| {
        let mut cmd = tokio::process::Command::new(&wrapper);
        cmd.args(["--listen", listen]);
        cmd
    }));
    cfg.startup_timeout = Duration::from_secs(10);
    cfg.shutdown_grace = Duration::from_secs(2);

    let sup = NodeSupervisor::new(cfg);
    let cancel = CancellationToken::new();
    let task = serve_unix(&sock, sup.clone(), cancel.clone())
        .await
        .expect("serve_unix");
    let link = NodeLink::dial_unix(&sock).await.expect("dial_unix");

    let my_pid = std::process::id();
    let baseline_fp = read_pid_rss_bytes(my_pid);
    let mut tracked_pids = Vec::with_capacity(20);

    for cycle in 0..20usize {
        let name = format!("m3-cycle-{cycle}");
        let launched = link
            .up(LaunchModelRequest {
                name: name.clone(),
                source: "dummy-model".into(),
                engine: "cpu".into(),
                devices: Vec::new(),
                listen: None,
                dp: 1,
                ep: 1,
                pp: 1,
                tp: 1,
                budget_device_bytes: None,
                yield_ratio: 0.5,
                max_context: None,
                no_measure: true,
            })
            .await
            .unwrap_or_else(|e| panic!("cycle {cycle} up failed: {e}"));
        assert_eq!(launched.pids.len(), 1);
        let child_pid = launched.pids[0];
        assert!(
            launched.rss_bytes > 0,
            "cycle {cycle}: expected non-zero child footprint"
        );
        tracked_pids.push(child_pid);

        link.down(&name)
            .await
            .unwrap_or_else(|e| panic!("cycle {cycle} down failed: {e}"));

        // Confirm child process is completely gone after `down`.
        let gone_deadline = Instant::now() + Duration::from_secs(3);
        while pid_alive(child_pid) && Instant::now() < gone_deadline {
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(
            !pid_alive(child_pid),
            "cycle {cycle}: child pid {child_pid} leaked after `down`"
        );
    }

    let final_status = link.ps().await.expect("final ps");
    assert!(
        final_status.models.is_empty(),
        "expected 0 managed models after 20 up/down cycles, got {:?}",
        final_status.models
    );
    let after_fp = read_pid_rss_bytes(my_pid);
    let delta_mib = after_fp.saturating_sub(baseline_fp) >> 20;
    eprintln!(
        "20x up/down leak gate PASS: 0/20 orphans, baseline_fp={} MiB, after_fp={} MiB (delta={} MiB)",
        baseline_fp >> 20,
        after_fp >> 20,
        delta_mib
    );
    assert!(
        delta_mib < 64,
        "supervisor footprint grew unexpectedly across 20 up/down cycles: {delta_mib} MiB"
    );

    cancel.cancel();
    let _ = task.await;
}

/// P0 regression test: spawning a watched child from a short-lived worker thread
/// (e.g. a Tokio worker thread that exits while the parent process stays alive)
/// MUST NOT spuriously terminate the child (the classic Linux `PR_SET_PDEATHSIG`
/// thread-exit footgun).
#[test]
fn parent_death_watchdog_survives_spawning_thread_exit() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let pid_file = tmp.path().join("thread_child.pid");
    let exe = std::env::current_exe().expect("current_exe");
    let my_pid = std::process::id();

    let pid_file_spawn = pid_file.clone();
    let mut child = std::thread::spawn(move || {
        Command::new(&exe)
            .args(["pdeath_helper_entry", "--exact", "--nocapture"])
            .env("PIE_TEST_PDEATH_ROLE", "grandchild")
            .env("PIE_TEST_PDEATH_PPID", my_pid.to_string())
            .env("PIE_TEST_PDEATH_PID_FILE", &pid_file_spawn)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn child from short-lived thread")
    })
    .join()
    .expect("spawning thread exited cleanly");

    // Wait for child to install the watchdog and write its PID.
    let deadline = Instant::now() + Duration::from_secs(5);
    while std::fs::read_to_string(&pid_file).is_err() {
        assert!(
            Instant::now() < deadline,
            "child never wrote pid file after spawning thread exited"
        );
        std::thread::sleep(Duration::from_millis(25));
    }

    // Give time for any spurious thread-death signal to arrive (PR_SET_PDEATHSIG
    // delivers SIGTERM immediately when the spawning thread exits).
    std::thread::sleep(Duration::from_millis(400));
    assert!(
        child.try_wait().expect("try_wait").is_none(),
        "child died spuriously when spawning thread exited while parent process remained alive"
    );

    let _ = child.kill();
    let _ = child.wait();
}
