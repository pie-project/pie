//! Hardware gate: Metal `TP=2` on one Mac, two OS processes (`pie shard
//! --engine metal` as rank 1, `pie serve --tp-shards local,<addr>` as rank 0)
//! sharing the GPU over the same-node Metal collective.
//!
//! For each model whose Metal `.zt` is present (`PIE_METAL_TP_ZT_0_6B`,
//! `PIE_METAL_TP_ZT_8B`, else `~/.pie/artifacts/<repo>/*.metal.zt`):
//! 1. Teacher-forced prompt logprobs at `TP=2` against a 1-rank serve of the
//!    same checkpoint: per position, the relative RMS error over every token
//!    both list (prompt token, shared top-20), `sqrt(mean((a-b)^2)) /
//!    sqrt(mean(a^2))`, within `max < 3.5e-2` and `mean < 2e-2` (CUDA's TP
//!    gate), and the top-1 token agreeing at `>= 30 of 33` positions.
//!    `|dlogprob|` is printed, not gated: bf16 partial sums round it past
//!    those bounds while the logits stay within them.
//! 2. Both ranks serve wholly recorded (`unrecorded`, `eager`, `compiled`,
//!    `built_in_fire` and `host_syncs` all 0).
//! 3. HTTP chat e2e through `pie serve --tp-shards`.
//! 4. Decode tok/s at `TP=2` against 1 rank (reported, not gated).
//!
//! And: SIGKILL of rank 1 mid-decode answers the in-flight request with a
//! structured error, not a hang.
//!
//! Run: `cargo test --release --features metal --test single_mac_metal_tp2_gate -- --nocapture`

#![cfg(all(feature = "metal", target_vendor = "apple"))]

mod common;

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use common::{
    ProcessGuard, TestCluster, assert_live_tallies, free_loopback_addr, pie_bin,
    post_chat_completion, post_chat_raw, probe_profile_dump, spawn_join_follower,
    write_user_profile_override,
};
use server::tp_gate::{RelRmseStats, assert_tp_metrics_within_bounds};

/// Short prompts whose positions together give the 33 teacher-forced ones: a
/// metal prompt scoring's guest scratch is one contiguous run, which a long
/// prompt at `prompt_logprobs=20` outgrows (past a segment).
const PROMPTS: [&str; 3] = [
    "In a distributed inference engine, tensor parallelism splits each linear layer",
    "Every rank exchanges partial sums through an all-reduce before the next layer runs",
    "Pipeline stages hand activations forward while the coordinator schedules the next batch",
];
const POSITIONS: usize = 33;
const MIN_ARGMAX_AGREE: usize = 30;
const DECODE_TOKENS: u32 = 128;
const METAL_BENIGN_NUDGE: &str =
    "[kernel]\ndense = [{ use = \"tile\" }]\nsdpa.split_bf16 = false\n";

fn resolve_metal_zt(env: &str, repo_dir: &str) -> Option<PathBuf> {
    if let Ok(p) = std::env::var(env) {
        return Some(PathBuf::from(p)).filter(|p| p.exists());
    }
    let dir = PathBuf::from(std::env::var("HOME").ok()?)
        .join(".pie/artifacts")
        .join(repo_dir);
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| p.to_string_lossy().ends_with(".metal.zt"))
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
#[derive(Debug, Clone)]
struct Position {
    logprobs: std::collections::BTreeMap<u64, f64>,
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

/// Wall time of one greedy `DECODE_TOKENS` chat completion, as decode tok/s.
fn decode_tok_s(addr: SocketAddr) -> f64 {
    let t = Instant::now();
    let (toks, _) = post_chat_completion(
        addr,
        "Write a long story about a lighthouse keeper.",
        DECODE_TOKENS,
    )
    .unwrap_or_else(|e| panic!("decode timing request: {e}"));
    toks as f64 / t.elapsed().as_secs_f64()
}

fn serve_cmd(zt: &Path, home: &Path, controller: SocketAddr) -> Command {
    let mut cmd = Command::new(pie_bin());
    cmd.args([
        "serve",
        &zt.display().to_string(),
        "--engine",
        "metal",
        "--no-measure",
        "--controller",
        &controller.to_string(),
    ])
    .env("PIE_HOME", home);
    cmd
}

fn spawn_tp2(zt: &Path, tmp: &Path) -> (TestCluster, ProcessGuard, ProcessGuard, SocketAddr) {
    let cluster = TestCluster::start();
    let rdv_addr = free_loopback_addr();
    let token_file = tmp.join("tp2.token");
    std::fs::write(&token_file, "single-mac-metal-tp2-secret").expect("write token");
    let shard = spawn_join_follower(
        &tmp.join("shard-home"),
        &rdv_addr.to_string(),
        Some(&token_file),
        "metal",
        None,
        Some(zt),
        None,
        "Metal TP rank 1 pie serve --join",
    );
    let mut cmd = serve_cmd(zt, &tmp.join("tp-home"), cluster.controller_addr);
    cmd.args([
        "--tp",
        "2",
        "--rendezvous",
        &rdv_addr.to_string(),
        "--auth-token-file",
        &token_file.display().to_string(),
    ]);
    let serve = ProcessGuard::spawn_and_wait(
        &mut cmd,
        "Cluster runtime ready",
        "Metal TP=2 pie serve",
        Duration::from_secs(600),
    );
    let addr = cluster.gateway_http_addr;
    (cluster, serve, shard, addr)
}

fn compare_prompt_logprobs(
    label: &str,
    reference: &[Position],
    candidate: &[Position],
) -> (RelRmseStats, usize, f64, f64, usize) {
    assert!(
        reference.len() >= POSITIONS && candidate.len() >= POSITIONS,
        "{label}: {} / {} positions",
        reference.len(),
        candidate.len()
    );
    let (mut max_rel, mut sum_rel, mut max_d, mut sum_d, mut compared, mut agree) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize, 0usize);
    for (r, t) in reference.iter().zip(candidate).take(POSITIONS) {
        let (mut se, mut sq, mut n) = (0.0f64, 0.0f64, 0usize);
        for (id, lr) in &r.logprobs {
            if let Some(lt) = t.logprobs.get(id) {
                let d = lr - lt;
                se += d * d;
                sq += lr * lr;
                n += 1;
                max_d = max_d.max(d.abs());
                sum_d += d.abs();
            }
        }
        assert!(n > 0, "{label}: a position with no shared token");
        let rel = (se / n as f64).sqrt() / (sq / n as f64).sqrt().max(f64::MIN_POSITIVE);
        max_rel = max_rel.max(rel);
        sum_rel += rel;
        compared += n;
        agree += usize::from(r.top1 == t.top1);
    }
    let stats = RelRmseStats {
        mean: sum_rel / POSITIONS as f64,
        max: max_rel,
    };
    (stats, agree, max_d, sum_d / compared as f64, compared)
}

fn gate_model(label: &str, zt: &Path) {
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1-rank reference.
    let one_cluster = TestCluster::start();
    let mut one = ProcessGuard::spawn_and_wait(
        &mut serve_cmd(
            zt,
            &tmp.path().join("one-home"),
            one_cluster.controller_addr,
        ),
        "Cluster runtime ready",
        format!("{label} 1-rank pie serve"),
        Duration::from_secs(600),
    );
    let reference = prompt_logprobs(one_cluster.gateway_http_addr);
    let one_tok_s = decode_tok_s(one_cluster.gateway_http_addr);
    one.stop_graceful(Duration::from_secs(10));
    drop(one_cluster);

    // 1-rank benign perturbation baseline on the same Apple GPU.
    let baseline =
        probe_profile_dump(&tmp.path().join("probe-home"), "metal").map(|(device, _)| {
            let nudged_home = tmp.path().join("one-nudged-home");
            write_user_profile_override(&nudged_home, "metal", &device, METAL_BENIGN_NUDGE);
            let nudged_cluster = TestCluster::start();
            let mut nudged = ProcessGuard::spawn_and_wait(
                &mut serve_cmd(zt, &nudged_home, nudged_cluster.controller_addr),
                "Cluster runtime ready",
                format!("{label} 1-rank nudged pie serve"),
                Duration::from_secs(600),
            );
            let nudged_lp = prompt_logprobs(nudged_cluster.gateway_http_addr);
            nudged.stop_graceful(Duration::from_secs(10));
            drop(nudged_cluster);
            let (stats, _, _, _, _) = compare_prompt_logprobs(label, &reference, &nudged_lp);
            stats
        });

    // TP=2.
    let (_tp_cluster, mut serve, mut shard, addr) = spawn_tp2(zt, tmp.path());
    let tp = prompt_logprobs(addr);
    let (toks, text) =
        post_chat_completion(addr, "Explain tensor parallelism in two sentences.", 64)
            .unwrap_or_else(|e| panic!("{label} TP=2 chat e2e: {e}\n{}", serve.logs_raw()));
    let tp_tok_s = decode_tok_s(addr);
    serve.stop_graceful(Duration::from_secs(15));
    shard.stop_graceful(Duration::from_secs(5));

    assert!(
        toks >= 8 && !text.trim().is_empty(),
        "{label} TP=2 chat produced empty output"
    );
    // Per position, every token both runs list (the prompt token and the
    // shared top-20): relative RMS error gated via shared calibrated TP bounds,
    // |dlogprob| reported.
    let (tp_stats, agree, max_d, mean_d, compared) =
        compare_prompt_logprobs(label, &reference, &tp);
    eprintln!(
        "{label} metal TP=2 vs 1 rank: |dlogprob| max={max_d:.4e} mean={mean_d:.4e} ({compared} shared); \
         decode {tp_tok_s:.1} tok/s vs {one_tok_s:.1} tok/s ({:.2}x)",
        tp_tok_s / one_tok_s
    );
    let lines = assert_live_tallies(
        &serve.logs_stripped(),
        &[("shard_id=0", "metal"), ("shard_id=1", "metal")],
        true,
    );
    eprintln!("{label} per-rank live tallies:\n{}", lines.join("\n"));
    assert_tp_metrics_within_bounds(
        &format!("{label} metal TP=2"),
        tp_stats,
        agree,
        POSITIONS,
        MIN_ARGMAX_AGREE,
        baseline,
    );
}

#[test]
fn metal_tp2_qwen3_0_6b_matches_one_rank_and_serves_recorded() {
    let Some(zt) = resolve_metal_zt("PIE_METAL_TP_ZT_0_6B", "Qwen--Qwen3-0.6B") else {
        eprintln!("skipping: no Qwen3-0.6B metal .zt");
        return;
    };
    gate_model("Qwen3-0.6B", &zt);
}

#[test]
fn metal_tp2_qwen3_8b_matches_one_rank_and_serves_recorded() {
    let Some(zt) = resolve_metal_zt("PIE_METAL_TP_ZT_8B", "Qwen--Qwen3-8B") else {
        eprintln!("skipping: no Qwen3-8B metal .zt");
        return;
    };
    gate_model("Qwen3-8B", &zt);
}

/// SIGKILL of rank 1 mid-decode: the in-flight request is answered with a
/// structured error well inside the client's bound, never left hanging.
#[test]
fn metal_tp2_rank1_sigkill_mid_decode_answers_with_an_error() {
    let Some(zt) = resolve_metal_zt("PIE_METAL_TP_ZT_0_6B", "Qwen--Qwen3-0.6B") else {
        eprintln!("skipping: no Qwen3-0.6B metal .zt");
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let (_cluster, serve, mut shard, addr) = spawn_tp2(&zt, tmp.path());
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
    shard.kill_now();
    let killed_at = started.elapsed();
    let result = request.join().expect("client thread");
    let answered_in = started.elapsed() - killed_at;
    eprintln!("rank 1 killed at {killed_at:?}; request answered {answered_in:?} later: {result:?}");
    match result {
        Ok((status, body)) => assert!(
            status >= 400 || body.contains("error"),
            "rank-1 death answered as success ({status}): {body}\n{}",
            serve.logs_raw()
        ),
        Err(e) => assert!(
            !e.contains("timed out"),
            "request hung past {bound:?} after rank 1 died: {e}\n{}",
            serve.logs_raw()
        ),
    }
}
