//! A server asked to stop under a running request, by the whole process: the
//! request is cut off once the drain is over, which is still an orderly
//! stop; a teardown that never returns is left at its bound.
//!
//! Run with `--features vulkan,fault-injection` (or `wgpu`) and
//! `PIE_TEST_VULKAN_ZT` (`PIE_TEST_WGPU_ZT`) pointing at an artifact of that
//! platform (Qwen3-0.6B is enough).
#![cfg(all(
    any(feature = "vulkan", feature = "wgpu"),
    feature = "fault-injection",
    unix
))]

mod common;

use std::process::Command;
use std::time::{Duration, Instant};

use common::{ProcessGuard, TestCluster, gate_zt, pie_bin, post_chat_raw};

/// The most a stop may take here: its drain (1 s), its teardown (3 s), and
/// what the system takes past the last line to have the device's memory back
/// (seconds on a busy machine).
const MOST: Duration = Duration::from_secs(1 + 3 + 8);

/// The status a server ends with, how long it took and its log: asked to
/// stop half a second into a long request, its drain a second long, `env`
/// set for it.
fn stopped(env: &[(&str, &str)]) -> Option<(Option<i32>, Duration, String)> {
    let wgpu = cfg!(feature = "wgpu") && std::env::var_os("PIE_TEST_WGPU_ZT").is_some();
    let (engine, var) = if wgpu {
        ("wgpu", "PIE_TEST_WGPU_ZT")
    } else {
        ("vulkan", "PIE_TEST_VULKAN_ZT")
    };
    let zt = gate_zt(var, None)?;
    let home = tempfile::tempdir().expect("a home");
    let cluster = TestCluster::start();
    let config = home.path().join("serve.toml");
    std::fs::write(
        &config,
        format!(
            r#"[server]
drain = "1s"
[cluster]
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
max_context = 8192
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
    cmd.arg("-c").arg(&config).envs(env.iter().copied());
    let mut serve = ProcessGuard::spawn_and_wait(
        &mut cmd,
        "Cluster runtime ready",
        "pie-worker (asked to stop)",
        Duration::from_secs(600),
    );
    cluster
        .wait_routable(Duration::from_secs(60))
        .unwrap_or_else(|e| panic!("{e}\n{}", serve.logs_raw()));
    let gateway = cluster.gateway_http_addr;
    let asked = std::thread::spawn(move || {
        let prompt = "Write a very long story about a river.";
        post_chat_raw(gateway, prompt, 6000, Duration::from_secs(60))
    });
    std::thread::sleep(Duration::from_millis(500));
    assert!(!asked.is_finished(), "it still runs");
    let began = Instant::now();
    serve.terminate();
    let status = serve.wait_exit(Duration::from_secs(30));
    let took = began.elapsed();
    let answer = asked.join().expect("the client");
    assert!(
        !matches!(&answer, Ok((200, _))),
        "a request cut off is told so: {answer:?}"
    );
    let logs = serve.logs_stripped();
    let status = status.unwrap_or_else(|| panic!("no exit after {took:?}\n{logs}"));
    eprintln!("asked to stop: {status:?} after {took:?}");
    Some((status.code(), took, logs))
}

#[test]
fn a_request_cut_off_at_the_drain_s_end_leaves_an_orderly_stop() {
    let Some((code, took, logs)) = stopped(&[]) else {
        return;
    };
    assert_eq!(code, Some(0), "{logs}");
    assert!(logs.contains("running=1"), "how many it waits for\n{logs}");
    assert!(logs.contains("cut=1"), "and how many it cut\n{logs}");
    assert!(took < MOST, "took {took:?}\n{logs}");
}

#[test]
fn a_teardown_that_never_returns_is_left_at_its_bound() {
    let Some((code, took, logs)) = stopped(&[("PIE_TEST_TEARDOWN_HANGS", "1")]) else {
        return;
    };
    assert_eq!(code, Some(0), "no device is lost\n{logs}");
    let last = logs.lines().rfind(|line| !line.trim().is_empty());
    assert!(
        last.is_some_and(|line| line.contains("WARN")
            && line.contains("not through in 3s (at the engine and its device)")),
        "the last line says at what\n{logs}"
    );
    assert!(took < MOST, "took {took:?}");
}
