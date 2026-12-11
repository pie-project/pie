//! Hardware gate: uneven pipeline parallelism (auto-weighted from per-device
//! VRAM budgets), `TP x PP`, and pull-rendezvous shard fault recovery on one GPU:
//! `pie serve --join` processes for every rank except the leader, and
//! `pie serve --pp P [--tp T] --rendezvous` as stage 0's rank 0, connected to
//! an external `pie-controller` and `pie-gateway`.
//!
//! Run: `cargo test --release --features metal --test pp_topology_serve_gate -- --nocapture --test-threads=1`

#![cfg(all(any(feature = "cuda", feature = "rocm", feature = "metal"), unix))]

mod common;

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use common::{
    ProcessGuard, TestCluster, free_loopback_addr, pie_bin, post_chat_completion, post_chat_raw,
    probe_profile_dump, spawn_join_follower, write_user_profile_override,
};
use server::tp_gate::{RelRmseStats, assert_tp_metrics_within_bounds};

const PROMPTS: [&str; 3] = [
    "In a distributed inference engine, tensor parallelism splits each linear layer",
    "Every rank exchanges partial sums through an all-reduce before the next layer runs",
    "Pipeline stages hand activations forward while the coordinator schedules the next batch",
];
const POSITIONS: usize = 33;
const MIN_ARGMAX_AGREE: usize = 30;
const TOKEN: &str = "pp-topology-serve-gate-secret";

struct Backend {
    label: &'static str,
    engine: &'static str,
    device: Option<&'static str>,
    dev_gib: u64,
    nudge: Option<fn(&str) -> String>,
    device_ipc_zero_host_sync: bool,
}

#[cfg(feature = "cuda")]
fn cuda_benign_nudge(dumped: &str) -> String {
    let flipped_rows_vec = if dumped.contains("elemwise.rows_vec = false") {
        "true"
    } else {
        "false"
    };
    let split_from = if dumped.contains("gemm.bf16_split_from = 0") {
        1
    } else {
        0
    };
    format!(
        "[kernel]\nelemwise.rows_vec = {flipped_rows_vec}\ngemm.bf16_split_from = {split_from}\n"
    )
}

#[cfg(feature = "cuda")]
const BACKEND: Backend = Backend {
    label: "CUDA",
    engine: "cuda",
    device: Some("cuda:0"),
    dev_gib: 6,
    nudge: Some(cuda_benign_nudge),
    device_ipc_zero_host_sync: true,
};

#[cfg(all(feature = "rocm", not(feature = "cuda")))]
const BACKEND: Backend = Backend {
    label: "ROCm",
    engine: "cuda",
    device: Some("cuda:0"),
    dev_gib: 24,
    nudge: Some(|_| {
        "[kernel]\ndense.batch_until = 64\ndense.batch_weight_mi = 0\ndense.batch_weight_max_mi = 65536\n"
            .to_string()
    }),
    device_ipc_zero_host_sync: true,
};

#[cfg(all(feature = "metal", not(any(feature = "cuda", feature = "rocm"))))]
const BACKEND: Backend = Backend {
    label: "Metal",
    engine: "metal",
    device: None,
    dev_gib: 6,
    nudge: Some(|_| {
        "[kernel]\ndense = [{ use = \"tile\" }]\nsdpa.split_bf16 = false\n".to_string()
    }),
    device_ipc_zero_host_sync: false,
};

fn resolve_zt() -> Option<PathBuf> {
    if BACKEND.engine == "metal" {
        if let Ok(p) = std::env::var("PIE_METAL_TP_ZT_0_6B") {
            return Some(PathBuf::from(p)).filter(|p| p.exists());
        }
        let dir =
            PathBuf::from(std::env::var("HOME").ok()?).join(".pie/artifacts/Qwen--Qwen3-0.6B");
        return std::fs::read_dir(dir)
            .ok()?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .find(|p| p.to_string_lossy().ends_with(".metal.zt"));
    }
    common::resolve_cuda_zt()
}

#[allow(
    clippy::disallowed_methods,
    reason = "the lock guards no state, so a case that panicked holding it left none half-written"
)]
fn alone() -> std::sync::MutexGuard<'static, ()> {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ONE.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn http() -> &'static tokio::runtime::Runtime {
    static RT: std::sync::OnceLock<tokio::runtime::Runtime> = std::sync::OnceLock::new();
    RT.get_or_init(|| {
        let _ = rustls::crypto::ring::default_provider().install_default();
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("tokio runtime")
    })
}

#[derive(Debug, Clone, PartialEq)]
struct Position {
    logprobs: BTreeMap<u64, f64>,
    top1: u64,
}

fn prompt_logprobs(addr: SocketAddr) -> Vec<Position> {
    PROMPTS
        .iter()
        .flat_map(|prompt| prompt_logprobs_of(addr, prompt))
        .collect()
}

fn prompt_logprobs_of(addr: SocketAddr, prompt: &str) -> Vec<Position> {
    let body = serde_json::json!({
        "model": "default",
        "prompt": prompt,
        "max_tokens": 1,
        "temperature": 0.0,
        "prompt_logprobs": 20,
    });
    let url = format!("http://{addr}/v1/completions");
    let text = http().block_on(async {
        reqwest::Client::builder()
            .timeout(Duration::from_secs(300))
            .build()
            .unwrap()
            .post(&url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body.to_string())
            .send()
            .await
            .unwrap_or_else(|e| panic!("POST {url}: {e}"))
            .text()
            .await
            .unwrap()
    });
    let val: serde_json::Value =
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {e}: {text}"));
    let positions = val["choices"][0]["prompt_logprobs"]
        .as_array()
        .unwrap_or_else(|| panic!("no prompt_logprobs: {text}"));
    positions
        .iter()
        .skip(1)
        .map(|pos| {
            let entries = pos.as_object().expect("position entries");
            let logprobs = entries
                .iter()
                .map(|(id, e)| {
                    (
                        id.parse().expect("token id"),
                        e["logprob"].as_f64().expect("logprob"),
                    )
                })
                .collect();
            let top1 = entries
                .iter()
                .find(|(_, e)| e["rank"].as_u64() == Some(1))
                .map(|(id, _)| id.parse().expect("token id"))
                .expect("a rank-1 entry");
            Position { logprobs, top1 }
        })
        .collect()
}

fn compare(
    label: &str,
    reference: &[Position],
    candidate: &[Position],
) -> (RelRmseStats, usize, f64) {
    assert!(
        reference.len() >= POSITIONS && candidate.len() >= POSITIONS,
        "{label}: {} / {} positions",
        reference.len(),
        candidate.len()
    );
    let (mut max_rel, mut sum_rel, mut max_d, mut agree) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for (r, t) in reference.iter().zip(candidate).take(POSITIONS) {
        let (mut se, mut sq, mut n) = (0.0f64, 0.0f64, 0usize);
        for (id, lr) in &r.logprobs {
            if let Some(lt) = t.logprobs.get(id) {
                let d = lr - lt;
                se += d * d;
                sq += lr * lr;
                n += 1;
                max_d = max_d.max(d.abs());
            }
        }
        assert!(n > 0, "{label}: a position with no shared token");
        let rel = (se / n as f64).sqrt() / (sq / n as f64).sqrt().max(f64::MIN_POSITIVE);
        max_rel = max_rel.max(rel);
        sum_rel += rel;
        agree += usize::from(r.top1 == t.top1);
    }
    let stats = RelRmseStats {
        mean: sum_rel / POSITIONS as f64,
        max: max_rel,
    };
    (stats, agree, max_d)
}

fn assert_exact(label: &str, reference: &[Position], candidate: &[Position]) {
    let (stats, agree, max_d) = compare(label, reference, candidate);
    eprintln!(
        "{} {label}: max |dlogprob|={max_d:.3e}, rel=(mean={:.3e}, max={:.3e}), argmax={agree}/{POSITIONS}",
        BACKEND.label, stats.mean, stats.max
    );
    let first = reference
        .iter()
        .zip(candidate)
        .take(POSITIONS)
        .position(|(r, c)| r != c);
    assert!(
        first.is_none(),
        "{} {label} is not bit-exact: position {} differs:\n  want {:?}\n  got  {:?}",
        BACKEND.label,
        first.unwrap_or(0),
        reference[first.unwrap_or(0)],
        candidate[first.unwrap_or(0)]
    );
}

fn serve_cmd(zt: &Path, home: &Path, controller: SocketAddr, budget_bytes: u64) -> Command {
    let budget = budget_bytes.to_string();
    let mut cmd = Command::new(pie_bin());
    cmd.args([
        "serve",
        &zt.display().to_string(),
        "--engine",
        BACKEND.engine,
        "--no-measure",
        "--controller",
        &controller.to_string(),
        "--budget-device",
        &budget,
        "--max-context",
        "2048",
    ])
    .env("PIE_HOME", home);
    if BACKEND.engine != "metal" {
        cmd.args(["--budget-host", "268435456"]);
    }
    if let Some(dev) = BACKEND.device {
        cmd.args(["--device", dev]);
    }
    cmd
}

fn one_rank(zt: &Path, home: &Path, what: &str) -> Vec<Position> {
    let cluster = TestCluster::start();
    let mut serve = ProcessGuard::spawn_and_wait(
        &mut serve_cmd(zt, home, cluster.controller_addr, BACKEND.dev_gib << 30),
        "Cluster runtime ready",
        format!("{} {what}", BACKEND.label),
        Duration::from_secs(600),
    );
    let lp = prompt_logprobs(cluster.gateway_http_addr);
    serve.stop_graceful(Duration::from_secs(15));
    lp
}

fn reference(zt: &Path, tmp: &Path) -> (Vec<Position>, Option<RelRmseStats>) {
    let reference = one_rank(zt, &tmp.join("one-home"), "1-rank pie serve");
    let baseline = BACKEND.nudge.and_then(|make_nudge| {
        let (device, dumped) = probe_profile_dump(&tmp.join("probe-home"), BACKEND.engine)?;
        let nudge = make_nudge(&dumped);
        let home = tmp.join("one-nudged-home");
        write_user_profile_override(&home, BACKEND.engine, &device, &nudge);
        let nudged = one_rank(zt, &home, "1-rank nudged pie serve");
        Some(compare("1-rank nudged", &reference, &nudged).0)
    });
    (reference, baseline)
}

struct Mesh {
    _cluster: TestCluster,
    serve: ProcessGuard,
    shards: Vec<ProcessGuard>,
    addr: SocketAddr,
}

impl Mesh {
    fn stop(self) {
        let _ = self.stop_and_logs();
    }

    fn stop_and_logs(mut self) -> String {
        self.serve.stop_graceful(Duration::from_secs(15));
        let logs = self.serve.logs_raw();
        for s in &mut self.shards {
            s.stop_graceful(Duration::from_secs(5));
        }
        logs
    }
}

fn assert_zero_host_syncs(label: &str, logs: &str, expected_shards: usize) {
    if !BACKEND.device_ipc_zero_host_sync {
        return;
    }
    let clean = common::strip_ansi(logs);
    let mut seen: BTreeMap<u32, (u64, u64, u64)> = BTreeMap::new();
    for line in clean.lines() {
        if !line.contains("shard serving live tallies") {
            continue;
        }
        let field = |name: &str| -> Option<u64> {
            let pat = format!("{name}=");
            let after = line.split(&pat).nth(1)?;
            let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
            digits.parse().ok()
        };
        if let (Some(sid), Some(hs)) = (field("shard_id"), field("host_syncs")) {
            let unrec = field("unrecorded").unwrap_or(0);
            let eager = field("eager").unwrap_or(0);
            seen.insert(sid as u32, (hs, unrec, eager));
        }
    }
    assert_eq!(
        seen.len(),
        expected_shards,
        "{} {label}: expected live tallies for {expected_shards} shards, found {seen:?}\n{clean}",
        BACKEND.label
    );
    for (sid, (host_syncs, unrecorded, eager)) in &seen {
        eprintln!(
            "{} {label} shard={sid}: host_syncs={host_syncs} unrecorded={unrecorded} eager={eager}",
            BACKEND.label
        );
        assert_eq!(
            *host_syncs, 0,
            "{} {label} shard={sid}: expected host_syncs=0 on device GPU IPC transport, got {host_syncs}\n{clean}",
            BACKEND.label
        );
    }
}

fn token_file(tmp: &Path) -> PathBuf {
    let path = tmp.join("mesh.token");
    std::fs::write(&path, TOKEN).expect("write token");
    path
}

fn spawn_mesh(zt: &Path, tmp: &Path, tag: &str, pp: u32, tp: u32, member_budgets: &[u64]) -> Mesh {
    let cluster = TestCluster::start();
    let rdv_addr = free_loopback_addr();
    let token = token_file(tmp);
    let total = (pp * tp) as usize;
    let default_budget = BACKEND.dev_gib << 30;
    let leader_budget = member_budgets.first().copied().unwrap_or(default_budget);

    let mut shards = Vec::with_capacity(total.saturating_sub(1));
    for idx in 1..total {
        let fb = member_budgets.get(idx).copied().unwrap_or(default_budget);
        shards.push(spawn_join_follower(
            &tmp.join(format!("{tag}-shard-{idx}")),
            &rdv_addr.to_string(),
            Some(&token),
            BACKEND.engine,
            BACKEND.device,
            Some(zt),
            Some(fb),
            &format!("{} {tag} follower {idx} pie serve --join", BACKEND.label),
        ));
    }

    let mut cmd = serve_cmd(
        zt,
        &tmp.join(format!("{tag}-serve-home")),
        cluster.controller_addr,
        leader_budget,
    );
    cmd.args([
        "--pp",
        &pp.to_string(),
        "--tp",
        &tp.to_string(),
        "--rendezvous",
        &rdv_addr.to_string(),
        "--auth-token-file",
        &token.display().to_string(),
    ]);
    let serve = ProcessGuard::spawn_and_wait(
        &mut cmd,
        "Cluster runtime ready",
        format!("{} {tag} pie serve --rendezvous", BACKEND.label),
        Duration::from_secs(600),
    );
    let addr = cluster.gateway_http_addr;
    Mesh {
        _cluster: cluster,
        serve,
        shards,
        addr,
    }
}

fn serve_and_score_with_logs(mesh: Mesh, tag: &str) -> (Vec<Position>, String) {
    let lp = prompt_logprobs(mesh.addr);
    let (toks, text) = post_chat_completion(
        mesh.addr,
        "Explain pipeline parallelism in two sentences.",
        48,
    )
    .unwrap_or_else(|e| {
        panic!(
            "{} {tag} chat e2e: {e}\n{}",
            BACKEND.label,
            mesh.serve.logs_raw()
        )
    });
    assert!(
        toks >= 8 && !text.trim().is_empty(),
        "{} {tag} chat produced empty output",
        BACKEND.label
    );
    let logs = mesh.stop_and_logs();
    (lp, logs)
}

fn skip(case: &str) -> Option<PathBuf> {
    let zt = resolve_zt();
    if zt.is_none() {
        eprintln!("skipping {case}: no Qwen3-0.6B {} .zt", BACKEND.label);
    }
    zt
}

/// Uneven PP=3 via auto-probed VRAM weights (`NodeFacts.usable_device_bytes` 1:2:1): bit-exact.
#[test]
fn uneven_pp3_by_auto_vram_weights_answers_one_rank_bit_for_bit() {
    let _alone = alone();
    let Some(zt) = skip("uneven PP=3") else {
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let reference = one_rank(&zt, &tmp.path().join("one-home"), "1-rank pie serve");

    let b = BACKEND.dev_gib << 30;
    let weights = spawn_mesh(&zt, tmp.path(), "pp3-auto-weights", 3, 1, &[b, 2 * b, b]);
    let (got, logs) = serve_and_score_with_logs(weights, "pp3-auto-weights");
    assert_zero_host_syncs("PP=3 auto-VRAM weights", &logs, 3);
    assert_exact("PP=3 auto-VRAM weights (1:2:1)", &reference, &got);
}

/// PP=2 over pull-rendezvous: bit-exact vs 1-rank and zero host syncs on GPU IPC.
#[test]
fn pp2_pull_rendezvous_answers_one_rank_bit_for_bit() {
    let _alone = alone();
    let Some(zt) = skip("PP=2 pull-rendezvous") else {
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let reference = one_rank(&zt, &tmp.path().join("one-home"), "1-rank pie serve");
    let mesh = spawn_mesh(&zt, tmp.path(), "pp2-rdv", 2, 1, &[]);
    let (got, logs) = serve_and_score_with_logs(mesh, "pp2-rdv");
    assert_zero_host_syncs("PP=2 pull-rendezvous", &logs, 2);
    assert_exact("PP=2 pull-rendezvous", &reference, &got);
}

/// `PP=2 x TP=2` over pull-rendezvous holds calibrated TP bounds with `host_syncs = 0`.
#[test]
fn tp2_x_pp2_holds_the_tp_bound_with_zero_host_syncs() {
    let _alone = alone();
    let Some(zt) = skip("TP=2 x PP=2") else {
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let (reference, baseline) = reference(&zt, tmp.path());

    let (got, logs) =
        serve_and_score_with_logs(spawn_mesh(&zt, tmp.path(), "tp2xpp2", 2, 2, &[]), "tp2xpp2");
    assert_zero_host_syncs("TP=2 x PP=2", &logs, 4);
    let (stats, agree, max_d) = compare("TP=2 x PP=2", &reference, &got);
    eprintln!(
        "{} TP=2 x PP=2 vs 1 rank: max |dlogprob|={max_d:.3e}",
        BACKEND.label
    );
    assert_tp_metrics_within_bounds(
        &format!("{} TP=2 x PP=2", BACKEND.label),
        stats,
        agree,
        POSITIONS,
        MIN_ARGMAX_AGREE,
        baseline,
    );
}

/// SIGKILL of a follower shard in a `TP x PP` mesh mid-decode answers the
/// in-flight request with a structured error well inside the client's bound,
/// and the leader exits non-zero within `DRAIN_GRACE`.
#[test]
fn tp_x_pp_shard_sigkill_mid_decode_answers_with_an_error() {
    let _alone = alone();
    let Some(zt) = skip("TP x PP kill") else {
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut mesh = spawn_mesh(&zt, tmp.path(), "kill", 2, 2, &[]);
    let addr = mesh.addr;
    let bound = Duration::from_secs(120);
    let started = Instant::now();
    let request = std::thread::spawn(move || {
        post_chat_raw(
            addr,
            "Write a very long essay about the ocean.",
            2048,
            bound,
        )
    });
    std::thread::sleep(Duration::from_secs(3));
    mesh.shards[1].kill_now();
    let killed_at = started.elapsed();
    let result = request.join().expect("client thread");
    let answered_in = started.elapsed().saturating_sub(killed_at);
    eprintln!(
        "{} TP=2 x PP=2 follower killed at {killed_at:?}; request answered {answered_in:?} later: {result:?}",
        BACKEND.label
    );
    match result {
        Ok((status, body)) => assert!(
            status >= 400 || body.contains("error"),
            "a dead shard answered as success ({status}): {body}\n{}",
            mesh.serve.logs_raw()
        ),
        Err(e) => assert!(
            !e.contains("timed out"),
            "the request hung past {bound:?} after a shard died: {e}\n{}",
            mesh.serve.logs_raw()
        ),
    }
    let within = server::DRAIN_GRACE + Duration::from_secs(10);
    let status = mesh.serve.wait_exit(within);
    eprintln!(
        "{} pie serve after the shard's death: {status:?} (within {within:?})",
        BACKEND.label
    );
    match status {
        Some(status) => assert!(
            status.code().is_some_and(|code| code != 0),
            "pie serve did not exit non-zero by itself after a fatal shard fault \
             ({status:?})\n{}",
            mesh.serve.logs_raw()
        ),
        None => panic!(
            "pie serve still ran {within:?} after a fatal shard fault\n{}",
            mesh.serve.logs_raw()
        ),
    }
    mesh.stop();
}
