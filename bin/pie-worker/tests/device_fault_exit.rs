//! A device fault mid-serve ends `pie serve` in the structured fatal exit,
//! never a silent wedge.
//!
//! The `fault-injection` seam (`PIE_TEST_DEVICE_FAULT_AT`) follows a frame in
//! flight with a kernel that writes through an unmapped address. The CUDA
//! context then answers 700 to every call, and the frame never settles. The
//! device-health watch must notice, the shard must fail what is in flight,
//! and the process must exit non-zero within its drain grace. The client's
//! request must end too, with an error, instead of hanging.
//!
//! Run with `--features cuda,fault-injection` and `PIE_TEST_CUDA_ZT` pointing
//! at a CUDA artifact (Qwen3-0.6B is enough).
#![cfg(all(any(feature = "cuda", feature = "rocm"), feature = "fault-injection"))]

mod common;

use std::process::Command;
use std::time::{Duration, Instant};

use common::{ProcessGuard, TestCluster, pie_bin, post_chat_raw, resolve_cuda_zt};

#[test]
fn a_device_fault_mid_serve_ends_in_the_fatal_exit() {
    let Some(zt) = resolve_cuda_zt() else {
        eprintln!("skipping: PIE_TEST_CUDA_ZT names no CUDA artifact");
        return;
    };
    let home = tempfile::tempdir().expect("a home");
    let cluster = TestCluster::start();
    // `measure = false`: boot runs no warm frame of its own, so the first
    // frame the engine enqueues is the request's.
    let config = home.path().join("serve.toml");
    std::fs::write(
        &config,
        format!(
            r#"[cluster]
controller = "{ctrl}"
role = "decode"
[model]
name = "default"
weights = '{zt}'
arch = '{arch}'
args = {{ {args} }}
[runtime]
cache_dir = '{cache}'
[engine]
type = "cuda"
device = ["cuda:0"]
max_context = 2048
measure = false
"#,
            ctrl = cluster.controller_addr,
            zt = zt.display(),
            arch = common::arch_of(&zt).file,
            args = common::arch_of(&zt)
                .args
                .iter()
                .map(|(key, value)| match value {
                    poem::Arg::Str(text) => format!("{key} = {text:?}"),
                    other => format!("{key} = {other}"),
                })
                .collect::<Vec<_>>()
                .join(", "),
            cache = home.path().display(),
        ),
    )
    .expect("the config writes");
    let mut cmd = Command::new(pie_bin());
    cmd.arg("-c")
        .arg(&config)
        .env("PIE_TEST_DEVICE_FAULT_AT", "1");
    let mut serve = ProcessGuard::spawn_and_wait(
        &mut cmd,
        "Cluster runtime ready",
        "pie serve (fault injected)",
        Duration::from_secs(600),
    );

    cluster
        .wait_routable(Duration::from_secs(60))
        .unwrap_or_else(|e| panic!("{e}\n{}", serve.logs_raw()));
    let t0 = Instant::now();
    let answer = post_chat_raw(
        cluster.gateway_http_addr,
        "Count to twenty.",
        64,
        Duration::from_secs(60),
    );
    let answered = t0.elapsed();
    let status = serve.wait_exit(Duration::from_secs(30));
    let exited = t0.elapsed();
    let logs = serve.logs_stripped();

    let status = status.unwrap_or_else(|| {
        serve.kill_now();
        panic!("pie serve wedged: no exit {exited:?} after the fault\n{logs}")
    });
    eprintln!(
        "device fault: request ended after {answered:?} ({}), process exited after {exited:?} with {status:?}",
        match &answer {
            Ok((code, _)) => format!("HTTP {code}"),
            Err(e) => e.clone(),
        }
    );
    assert!(
        !status.success(),
        "a device fault exits non-zero for a warm restart, not {status:?}\n{logs}"
    );
    assert!(
        logs.contains("device 0 faulted"),
        "the health watch named the fault\n{logs}"
    );
    assert!(
        logs.contains("fatal shard fault"),
        "the fault took the structured fatal exit\n{logs}"
    );
    if let Ok((200, body)) = &answer {
        panic!("the faulted request reported success: {body}");
    }
    assert!(
        answered < Duration::from_secs(30),
        "the client's request ended ({answered:?}), not hung: {answer:?}"
    );
}
