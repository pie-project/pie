//! A device fault mid-serve ends `pie-server` in the structured fatal exit,
//! never a silent wedge.
//!
//! The `fault-injection` seam (`PIE_TEST_DEVICE_FAULT_AT`) follows a frame in
//! flight with a kernel that writes through an unmapped address. The CUDA
//! context then answers 700 to every call, and the frame never settles. The
//! device-health watch must notice, the shard must fail what is in flight,
//! and the process must exit non-zero within its drain grace. The client's
//! request must end too, with an error, instead of hanging.
//!
//! On Vulkan and WebGPU the seam has the frame's submission find the device
//! lost, and the engine itself says so.
//!
//! Run with `--features cuda,fault-injection` (or `vulkan`, or `wgpu`) and
//! `PIE_TEST_CUDA_ZT` (`PIE_TEST_VULKAN_ZT`, `PIE_TEST_WGPU_ZT`) pointing at
//! an artifact of that platform (Qwen3-0.6B is enough).
#![cfg(all(
    any(
        feature = "cuda",
        feature = "rocm",
        feature = "vulkan",
        feature = "wgpu"
    ),
    feature = "fault-injection"
))]

mod common;

use std::process::Command;
use std::time::{Duration, Instant};

use common::{ProcessGuard, TestCluster, gate_zt, pie_bin, post_chat_raw, resolve_cuda_zt};

/// The engine faulted, its artifact, and how its fault is named: of the
/// engines built in, the first whose artifact is stated.
fn faulted() -> Option<(&'static str, std::path::PathBuf, &'static str)> {
    if cfg!(any(feature = "cuda", feature = "rocm")) {
        return Some(("cuda", resolve_cuda_zt()?, "device 0 faulted"));
    }
    let wgpu = cfg!(feature = "wgpu") && std::env::var_os("PIE_TEST_WGPU_ZT").is_some();
    let (engine, var) = if wgpu {
        ("wgpu", "PIE_TEST_WGPU_ZT")
    } else {
        ("vulkan", "PIE_TEST_VULKAN_ZT")
    };
    Some((engine, gate_zt(var, None)?, "DeviceLost: "))
}

#[test]
fn a_device_fault_mid_serve_ends_in_the_fatal_exit() {
    ends(&[]);
}

/// The teardown of a device beyond help may never return: the process ends
/// all the same, within its grace, its last line the cause.
#[test]
#[cfg(not(any(feature = "cuda", feature = "rocm")))]
fn a_device_whose_teardown_never_returns_does_not_hold_the_exit() {
    ends(&[("PIE_TEST_TEARDOWN_HANGS", "1")]);
}

/// Many chats under way as the device goes: each hears why from its driver.
/// The exit cuts none of them off, as it does where it does not wait for
/// their last words.
#[test]
fn every_chat_under_way_hears_why_before_the_exit() {
    let Some((engine, zt, _)) = faulted() else {
        return;
    };
    // (late enough that all of them are under way, and none is through)
    let fault = [("PIE_TEST_DEVICE_FAULT_AT", "60")];
    let (cluster, mut serve, _home) = served(engine, &zt, &fault);
    let addr = cluster.gateway_http_addr;
    let chats: Vec<_> = (0..40)
        .map(|at| {
            let prompt = format!("Tell a long story of {at} sailors.");
            let within = Duration::from_secs(300);
            std::thread::spawn(move || post_chat_raw(addr, &prompt, 1500, within))
        })
        .collect();
    let mut answers: Vec<_> = chats.into_iter().map(|chat| chat.join().unwrap()).collect();
    let status = serve.wait_exit(Duration::from_secs(30));
    let logs = serve.logs_stripped();
    answers.retain(
        |answer| !matches!(answer, Ok((503, body)) if body.contains("it may be sent again")),
    );
    assert!(
        answers.is_empty(),
        "{} of 40 cut off: {answers:?}\n{logs}",
        answers.len()
    );
    assert!(
        status.is_some_and(|status| !status.success()),
        "{status:?}\n{logs}"
    );
}

/// A step lost on a device that stands ends its own request, which may be
/// sent again, and the server serves on.
#[test]
#[cfg(not(any(feature = "cuda", feature = "rocm")))]
fn a_step_lost_on_a_device_that_stands_ends_its_request_alone() {
    let Some((engine, zt, _)) = faulted() else {
        return;
    };
    let (cluster, mut serve, _home) = served(engine, &zt, &[("PIE_TEST_STEP_LOST_AT", "3")]);
    let ask = || {
        let within = Duration::from_secs(60);
        post_chat_raw(cluster.gateway_http_addr, "Count to twenty.", 16, within).expect("answered")
    };
    let (status, body) = ask();
    assert_eq!(status, 503, "{body}\n{}", serve.logs_stripped());
    assert!(body.contains("may be sent again"), "{body}");
    for _ in 0..2 {
        let (status, body) = ask();
        assert_eq!(status, 200, "{body}\n{}", serve.logs_stripped());
    }
    serve.kill_now();
}

/// A server of `zt` on `engine`, `env` set for it, routable.
fn served(
    engine: &str,
    zt: &std::path::Path,
    env: &[(&str, &str)],
) -> (TestCluster, ProcessGuard, tempfile::TempDir) {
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
type = "{engine}"
device = ["{engine}:0"]
max_context = 2048
measure = false
"#,
            ctrl = cluster.controller_addr,
            zt = zt.display(),
            arch = common::arch_of(zt).file,
            args = common::arch_of(zt)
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
    cmd.arg("-c").arg(&config).envs(env.iter().copied());
    let serve = ProcessGuard::spawn_and_wait(
        &mut cmd,
        "Cluster runtime ready",
        "pie-server (fault injected)",
        Duration::from_secs(600),
    );

    cluster
        .wait_routable(Duration::from_secs(60))
        .unwrap_or_else(|e| panic!("{e}\n{}", serve.logs_raw()));
    (cluster, serve, home)
}

/// Serves, loses the device at the first frame, and holds the end to the
/// contract, `env` set for the server.
fn ends(env: &[(&str, &str)]) {
    let Some((engine, zt, named)) = faulted() else {
        return;
    };
    let mut faulty = vec![("PIE_TEST_DEVICE_FAULT_AT", "1")];
    faulty.extend(env);
    let (cluster, mut serve, _home) = served(engine, &zt, &faulty);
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
        panic!("pie-server wedged: no exit {exited:?} after the fault\n{logs}")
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
    assert!(logs.contains(named), "the fault is named\n{logs}");
    assert!(
        logs.contains("fatal shard fault"),
        "the fault took the structured fatal exit\n{logs}"
    );
    assert!(
        matches!(&answer, Ok((503, body)) if body.contains("it may be sent again")),
        "the request is told so by its driver, its links not cut before: {answer:?}\n{logs}"
    );
    assert!(
        answered < Duration::from_secs(30),
        "the client's request ended ({answered:?}), not hung: {answer:?}"
    );
    let last = logs.lines().rfind(|line| !line.trim().is_empty());
    assert!(
        last.is_some_and(|line| line.contains(named)),
        "the last line says why\n{logs}"
    );
}
