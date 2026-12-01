//! Hardware gate: uneven pipeline parallelism, non-uniform `TP x PP`, and the
//! flexible PP / TP fabrics, through the real server wiring on one GPU:
//! `pie shard` processes for every rank but the first, and `pie serve
//! --pp-shards ...` (or `--topology cluster.toml`) as stage 0's rank 0.
//!
//! Every case is checked against a 1-rank `pie serve` of the same checkpoint
//! by teacher-forced prompt logprobs over HTTP (`/v1/completions`,
//! `prompt_logprobs = 20`, 33 positions over three short prompts):
//! - PP alone (uneven `--pp-cuts`, `--pp-weights`, PP=2 under `--pp-topology
//!   full-mesh` and `ring`) moves activations, not arithmetic: every listed
//!   logprob equals the 1-rank one bit for bit.
//! - A mesh with a TP stage (`--pp-tp 1,2`) splits the stage's sums: its
//!   relative RMS error per position is held to the calibrated TP bound,
//!   `max(1.5 x the 1-rank benign baseline, 0.020 mean / 0.035 max)`, with the
//!   top-1 token agreeing at `>= 30 of 33` positions. The baseline is a 1-rank
//!   serve under a benign kernel-profile nudge, measured in the same test where
//!   the backend has one (CUDA flips `elemwise.rows_vec`, ROCm nudges dense
//!   batch thresholds, Metal nudges tile/sdpa).
//! - Same-node CUDA/ROCm `star` meshes run both `PpEdge` and `OverlayFeedback`
//!   on device GPU IPC and must report `host_syncs = 0` on every shard.
//! - The same TP x PP mesh under `full-mesh`, `ring` and a multi-trunk
//!   `cluster.toml` answers exactly what it answers under `star`: a fabric
//!   carries bytes, it does not round them.
//!
//! And SIGKILL of one shard of a `TP x PP` mesh mid-decode answers the
//! in-flight request with a structured error, never a hang.
//!
//! Backends: CUDA and ROCm (`--engine cuda` on `cuda:0`, the Qwen3-0.6B
//! `.cuda.zt`), Metal (`--engine metal`, the `.metal.zt`). Each process is
//! budgeted `dev_gib` of the one device.
//!
//! Run: `cargo test --release --features rocm --test pp_topology_serve_gate -- --nocapture --test-threads=1`

#![cfg(all(any(feature = "cuda", feature = "rocm", feature = "metal"), unix))]

mod common;

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use common::{
    ProcessGuard, free_loopback_addr, pie_bin, post_chat_completion, post_chat_raw,
    probe_profile_dump, spawn_shard, write_user_profile_override,
};
use server::tp_gate::{RelRmseStats, assert_tp_metrics_within_bounds};

/// Short prompts whose positions together give the 33 teacher-forced ones.
const PROMPTS: [&str; 3] = [
    "In a distributed inference engine, tensor parallelism splits each linear layer",
    "Every rank exchanges partial sums through an all-reduce before the next layer runs",
    "Pipeline stages hand activations forward while the coordinator schedules the next batch",
];
const POSITIONS: usize = 33;
const MIN_ARGMAX_AGREE: usize = 30;
const TOKEN: &str = "pp-topology-serve-gate-secret";

/// One backend's way of serving the gate.
struct Backend {
    label: &'static str,
    engine: &'static str,
    device: Option<&'static str>,
    /// Each process's share of the one device.
    dev_gib: u64,
    /// Builds a kernel-profile override that rounds differently without being
    /// wrong (given the dumped default profile) for the 1-rank baseline the TP
    /// bound scales; `None` takes the floors.
    nudge: Option<fn(&str) -> String>,
    /// True when same-node star meshes run over device-resident GPU IPC
    /// (`CudaIpc` / `HipIpc`) with GPU-resident `OverlayFeedback` and must
    /// report `host_syncs = 0` on every shard.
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

/// ROCm serves as `cuda` over HIP, on `cuda:0`. Every process on the one
/// card charges its context, hipBLASLt workspace and graph bodies against
/// what is left of it, so each is budgeted 24 GiB of the MI300X's 192.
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

/// The gate's cases share the one device: one at a time, whatever the
/// harness's thread count.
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

/// One position of `prompt_logprobs`: every listed token's logprob (the
/// prompt token and the top-k) and the top-1 token.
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

/// Per position, every token both runs list: the relative RMS error of
/// their logprobs, the positions whose top-1 agrees, and the largest
/// `|dlogprob|`.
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

/// Bit for bit: the same tokens listed at every position, the same logprobs.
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

fn serve_cmd(zt: &Path, home: &Path, listen: SocketAddr) -> Command {
    let budget = (BACKEND.dev_gib << 30).to_string();
    let mut cmd = Command::new(pie_bin());
    cmd.args([
        "serve",
        &zt.display().to_string(),
        "--engine",
        BACKEND.engine,
        "--no-measure",
        "--listen",
        &listen.to_string(),
        "--budget-device",
        &budget,
        // The gate's prompts are short: a declared context of Qwen3's 40960
        // would leave a shard of the shared device no room for its working set.
        "--max-context",
        "2048",
    ])
    .env("PIE_HOME", home);
    // Metal's device memory is the host's: it has no host kv tier and refuses
    // a `budget_host`; the discrete-GPU backends take a small one.
    if BACKEND.engine != "metal" {
        cmd.args(["--budget-host", "268435456"]);
    }
    if let Some(dev) = BACKEND.device {
        cmd.args(["--device", dev]);
    }
    cmd
}

fn one_rank(zt: &Path, home: &Path, what: &str) -> Vec<Position> {
    let addr = free_loopback_addr();
    let mut serve = ProcessGuard::spawn_and_wait(
        &mut serve_cmd(zt, home, addr),
        "Server ready",
        format!("{} {what}", BACKEND.label),
        Duration::from_secs(600),
    );
    let lp = prompt_logprobs(addr);
    serve.stop_graceful(Duration::from_secs(15));
    lp
}

/// The 1-rank reference, and the benign baseline where the backend has one.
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

/// A mesh being served: `pie serve` and every `pie shard` it drives.
struct Mesh {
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

/// Strips ANSI SGR escape sequences (`\x1b[...m`) emitted by `tracing`.
fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.as_str().starts_with('[') {
            let _ = chars.next();
            for ch in chars.by_ref() {
                if ch.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Parses `"shard serving live tallies"` lines emitted at graceful shutdown and
/// verifies every shard (`0..expected_shards`) reported `host_syncs=0`.
fn assert_zero_host_syncs(label: &str, logs: &str, expected_shards: usize) {
    if !BACKEND.device_ipc_zero_host_sync {
        return;
    }
    let clean = strip_ansi(logs);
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

/// `tp[s]` ranks a stage: stage 0's rank 0 is `pie serve` itself (`local`),
/// every other rank a `pie shard` on the same device. `extra` are the flags
/// the case states (`--pp-cuts`, `--pp-weights`, `--pp-tp`, `--pp-topology`).
fn spawn_mesh(zt: &Path, tmp: &Path, tag: &str, tp: &[usize], extra: &[&str]) -> Mesh {
    let token = token_file(tmp);
    let mut shards = Vec::new();
    let mut stages = Vec::new();
    for (s, &width) in tp.iter().enumerate() {
        let mut ranks = Vec::new();
        for r in 0..width {
            if s == 0 && r == 0 {
                ranks.push("local".to_string());
                continue;
            }
            let (guard, addr) = spawn_shard(
                &tmp.join(format!("{tag}-shard-{s}-{r}")),
                &token,
                BACKEND.engine,
                BACKEND.device,
                Some(zt),
                &format!("{} {tag} stage {s} rank {r} pie shard", BACKEND.label),
            );
            shards.push(guard);
            ranks.push(addr.to_string());
        }
        stages.push(ranks.join("+"));
    }
    let addr = free_loopback_addr();
    let mut cmd = serve_cmd(zt, &tmp.join(format!("{tag}-serve-home")), addr);
    cmd.args([
        "--pp-shards",
        &stages.join(","),
        "--auth-token-file",
        &token.display().to_string(),
    ])
    .args(extra);
    let serve = ProcessGuard::spawn_and_wait(
        &mut cmd,
        "Server ready",
        format!("{} {tag} pie serve", BACKEND.label),
        Duration::from_secs(600),
    );
    Mesh {
        serve,
        shards,
        addr,
    }
}

/// The mesh's prompt logprobs and one greedy chat through it, then down.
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

fn serve_and_score(mesh: Mesh, tag: &str) -> Vec<Position> {
    serve_and_score_with_logs(mesh, tag).0
}

fn skip(case: &str) -> Option<PathBuf> {
    let zt = resolve_zt();
    if zt.is_none() {
        eprintln!("skipping {case}: no Qwen3-0.6B {} .zt", BACKEND.label);
    }
    zt
}

/// Uneven PP=3 by explicit cuts and by capacity weights: bit-exact.
#[test]
fn uneven_pp3_by_cuts_and_by_weights_answers_one_rank_bit_for_bit() {
    let _alone = alone();
    let Some(zt) = skip("uneven PP=3") else {
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let reference = one_rank(&zt, &tmp.path().join("one-home"), "1-rank pie serve");

    let cuts = spawn_mesh(
        &zt,
        tmp.path(),
        "pp3-cuts",
        &[1, 1, 1],
        &["--pp-cuts", "0:6,6:20,20:28"],
    );
    assert_exact(
        "PP=3 --pp-cuts 0:6,6:20,20:28",
        &reference,
        &serve_and_score(cuts, "pp3-cuts"),
    );

    let weights = spawn_mesh(
        &zt,
        tmp.path(),
        "pp3-weights",
        &[1, 1, 1],
        &["--pp-weights", "1,2,1"],
    );
    assert_exact(
        "PP=3 --pp-weights 1,2,1",
        &reference,
        &serve_and_score(weights, "pp3-weights"),
    );
}

/// PP=2 under the direct fabrics: bit-exact, as under the star.
#[test]
fn pp2_under_full_mesh_and_ring_answers_one_rank_bit_for_bit() {
    let _alone = alone();
    let Some(zt) = skip("PP=2 fabrics") else {
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let reference = one_rank(&zt, &tmp.path().join("one-home"), "1-rank pie serve");
    for fabric in ["star", "full-mesh", "ring"] {
        let tag = format!("pp2-{fabric}");
        let mesh = spawn_mesh(&zt, tmp.path(), &tag, &[1, 1], &["--pp-topology", fabric]);
        assert_exact(
            &format!("PP=2 --pp-topology {fabric}"),
            &reference,
            &serve_and_score(mesh, &tag),
        );
    }
}

/// `--pp-tp 1,2` under the star within the calibrated TP bound; under
/// `full-mesh`, `ring` and a multi-trunk `cluster.toml`, exactly the star's.
#[test]
fn tp_x_pp_1_2_holds_the_tp_bound_and_every_fabric_answers_the_star() {
    let _alone = alone();
    let Some(zt) = skip("TP x PP 1,2") else {
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let (reference, baseline) = reference(&zt, tmp.path());

    let (star, star_logs) = serve_and_score_with_logs(
        spawn_mesh(
            &zt,
            tmp.path(),
            "tpxpp-star",
            &[1, 2],
            &["--pp-tp", "1,2", "--pp-topology", "star"],
        ),
        "tpxpp-star",
    );
    assert_zero_host_syncs("TP x PP 1,2 (star)", &star_logs, 3);
    let (stats, agree, max_d) = compare("TP x PP 1,2", &reference, &star);
    eprintln!(
        "{} TP x PP 1,2 (star) vs 1 rank: max |dlogprob|={max_d:.3e}",
        BACKEND.label
    );
    assert_tp_metrics_within_bounds(
        &format!("{} TP x PP --pp-tp 1,2", BACKEND.label),
        stats,
        agree,
        POSITIONS,
        MIN_ARGMAX_AGREE,
        baseline,
    );

    for fabric in ["full-mesh", "ring"] {
        let tag = format!("tpxpp-{fabric}");
        let mesh = spawn_mesh(
            &zt,
            tmp.path(),
            &tag,
            &[1, 2],
            &["--pp-tp", "1,2", "--pp-topology", fabric],
        );
        assert_exact(
            &format!("TP x PP 1,2 --pp-topology {fabric} vs star"),
            &star,
            &serve_and_score(mesh, &tag),
        );
    }

    let topo = spawn_cluster_toml(&zt, tmp.path());
    assert_exact(
        "TP x PP 1,2 --topology cluster.toml (2-trunk bridge) vs star",
        &star,
        &serve_and_score(topo, "tpxpp-toml"),
    );
}

/// A node's data-port base: the topology opens P2P listeners at `base + 0..16`,
/// so the whole block must be free and clear of the ephemeral range that
/// `free_loopback_addr` (shard control ports) draws from, or a P2P dial can
/// land on another shard's TLS listener.
fn free_port_block() -> u16 {
    use std::sync::atomic::{AtomicU16, Ordering};
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let seed = (std::process::id() % 512) as u16;
    loop {
        let k = NEXT.fetch_add(1, Ordering::Relaxed);
        let base = 20_000 + ((seed + k * 7) % 1_200) * 16;
        let free = (base..base + 16).all(|p| std::net::TcpListener::bind(("127.0.0.1", p)).is_ok());
        if free {
            return base;
        }
    }
}

/// The `TP x PP 1,2` mesh of `--topology cluster.toml`: stage 0 is `pie
/// serve` (`m1`), stage 1 two shards (`m2`, `m3`) on a full mesh, and the
/// PP bridge `m1`-`m2` a two-trunk bundle over loopback.
fn spawn_cluster_toml(zt: &Path, tmp: &Path) -> Mesh {
    let token = token_file(tmp);
    let mut shards = Vec::new();
    let mut nodes = String::new();
    for name in ["m2", "m3"] {
        let comm_port = free_port_block();
        let home = tmp.join(format!("toml-shard-{name}"));
        std::fs::create_dir_all(&home).expect("mkdir shard home");
        let addr = free_loopback_addr();
        let mut cmd = Command::new(pie_bin());
        cmd.args([
            "shard",
            "--listen",
            &addr.to_string(),
            "--auth-token-file",
            &token.display().to_string(),
            "--engine",
            BACKEND.engine,
            "--checkpoint",
            &zt.display().to_string(),
            "--comm-port",
            &comm_port.to_string(),
        ])
        .env("PIE_HOME", &home);
        if let Some(dev) = BACKEND.device {
            cmd.args(["--device", dev]);
        }
        shards.push(ProcessGuard::spawn_and_wait(
            &mut cmd,
            "Shard ready at tls://",
            format!("{} cluster.toml {name} pie shard", BACKEND.label),
            Duration::from_secs(60),
        ));
        nodes.push_str(&format!(
            "[nodes.{name}]\nshard = \"{addr}\"\ndata_port = {comm_port}\nlisten_ip = \"127.0.0.1\"\n"
        ));
    }
    let m1_port = free_port_block();
    let toml = format!(
        "[nodes.m1]\nshard = \"local\"\ndata_port = {m1_port}\nlisten_ip = \"127.0.0.1\"\n{nodes}\n\
         [[links]]\na = \"m1\"\nb = \"m2\"\na_addr = \"127.0.0.1\"\nb_addr = \"127.0.0.1\"\nweight = 1\n\n\
         [[links]]\na = \"m1\"\nb = \"m2\"\na_addr = \"127.0.0.1\"\nb_addr = \"127.0.0.1\"\nweight = 2\n\n\
         [[links]]\na = \"m2\"\nb = \"m3\"\na_addr = \"127.0.0.1\"\nb_addr = \"127.0.0.1\"\n\n\
         [[links]]\na = \"m1\"\nb = \"m3\"\na_addr = \"127.0.0.1\"\nb_addr = \"127.0.0.1\"\n\n\
         [[stages]]\nmembers = [\"m1\"]\n\n\
         [[stages]]\nmembers = [\"m2\", \"m3\"]\ntp_topology = \"full_mesh\"\n"
    );
    let path = tmp.join("cluster.toml");
    std::fs::write(&path, &toml).expect("write cluster.toml");
    eprintln!("{} cluster.toml:\n{toml}", BACKEND.label);
    let addr = free_loopback_addr();
    let mut cmd = serve_cmd(zt, &tmp.join("toml-serve-home"), addr);
    cmd.args([
        "--topology",
        &path.display().to_string(),
        "--auth-token-file",
        &token.display().to_string(),
    ]);
    let serve = ProcessGuard::spawn_and_wait(
        &mut cmd,
        "Server ready",
        format!("{} cluster.toml pie serve", BACKEND.label),
        Duration::from_secs(600),
    );
    Mesh {
        serve,
        shards,
        addr,
    }
}

/// SIGKILL of stage 1's rank 1 of a `TP x PP 1,2` mesh mid-decode: the
/// in-flight request is answered with a structured error well inside the
/// client's bound, never left hanging.
#[test]
fn tp_x_pp_shard_sigkill_mid_decode_answers_with_an_error() {
    let _alone = alone();
    let Some(zt) = skip("TP x PP kill") else {
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut mesh = spawn_mesh(&zt, tmp.path(), "kill", &[1, 2], &["--pp-tp", "1,2"]);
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
        "{} TP x PP stage 1 rank 1 killed at {killed_at:?}; request answered {answered_in:?} later: {result:?}",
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
    // A fatal shard fault ends the coordinator non-zero once its error frames
    // are flushed, within the drain grace, for a supervisor to warm-restart it.
    let within = server::DRAIN_GRACE + Duration::from_secs(10);
    let status = mesh.serve.wait_exit(within);
    eprintln!(
        "{} pie serve after the shard's death: {status:?} (within {within:?})",
        BACKEND.label
    );
    match status {
        // Exited, not killed: a signal (a write to the dead rank's socket
        // under SIGPIPE's default) skips the error frames' flush.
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
