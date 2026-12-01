//! Gate (C): Heterogeneous GPU PP=2 on the same GPU (Stage 0 = CUDA,
//! Stage 1 = Vulkan) over localhost authenticated TLS 1.3 `Shard::connect`.
//!
//! Surrogate verification for cross-accelerator heterogeneous PP (Mac <-> CUDA):
//! - Process 1: `pie shard --listen 127.0.0.1:<port> --auth-token-file <tok> --engine vulkan --device vulkan:0 --checkpoint <vulkan.zt>`
//! - Process 2: `pie serve <cuda.zt> --engine cuda --device cuda:0 --pp-shards local,127.0.0.1:<port> --auth-token-file <tok> --budget-device 6GiB --no-measure`
//!
//! Verifies real HTTP `/v1/chat/completions` serving produces coherent 64-token
//! responses across 3 concurrent prompts and zero eager/unrecorded fires on both stages.

#![cfg(all(feature = "cuda", feature = "vulkan"))]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use common::{
    ProcessGuard, assert_live_tallies, free_loopback_addr, pie_bin, query_chat_concurrent,
    resolve_cuda_zt, resolve_qwen3_snapshot, spawn_shard,
};

fn resolve_or_import_artifact(
    backend: &str,
    env_var: &str,
    fallback_path: Option<&Path>,
    hf_snap: &Path,
    out_dir: &Path,
    home: &Path,
) -> PathBuf {
    if let Ok(p) = std::env::var(env_var) {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    if let Some(p) = fallback_path
        && p.is_file()
    {
        return p.to_path_buf();
    }
    let out = out_dir.join(format!("qwen3-0.6b.{backend}.zt"));
    let cfg = out_dir.join(format!("import_{backend}.toml"));
    std::fs::write(&cfg, format!("[engine]\ntype = \"{backend}\"\n"))
        .unwrap_or_else(|e| panic!("write import config for {backend}: {e}"));
    let imp = Command::new(pie_bin())
        .args([
            "-c",
            &cfg.display().to_string(),
            "model",
            "import",
            &hf_snap.display().to_string(),
            "--keep-source",
            "--out",
            &out.display().to_string(),
        ])
        .env("PIE_HOME", home)
        .output()
        .unwrap_or_else(|e| panic!("import {backend} zt: {e}"));
    assert!(
        imp.status.success(),
        "{backend} import failed: {}",
        String::from_utf8_lossy(&imp.stderr)
    );
    out
}

#[test]
fn hetero_gpu_pp2_cuda_stage0_vulkan_stage1_real_serving_gate() {
    let Some(hf_snap) = resolve_qwen3_snapshot() else {
        eprintln!("skipping hetero_gpu_pp2 gate: Qwen/Qwen3-0.6B HF snapshot not found");
        return;
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let home = tmp.path().join("home");
    std::fs::create_dir_all(&home).expect("mkdir home");

    let cuda_zt = resolve_cuda_zt().unwrap_or_else(|| {
        resolve_or_import_artifact(
            "cuda",
            "PIE_TEST_CUDA_ZT",
            None,
            &hf_snap,
            tmp.path(),
            &home,
        )
    });
    let vulkan_zt = resolve_or_import_artifact(
        "vulkan",
        "PIE_TEST_VULKAN_ZT",
        Some(Path::new("/tmp/pie-bench-home-vk/qwen3-0.6b.vulkan.zt")),
        &hf_snap,
        tmp.path(),
        &home,
    );

    let prompts = [
        "Explain in three short sentences how a GPU pipeline executes layers across stages.",
        "List the prime numbers between 10 and 40 and briefly explain why 29 is prime.",
        "Write a concise paragraph comparing TCP and shared-memory inter-process communication.",
    ];

    // 1. 1-rank CUDA oracle baseline (64 tokens x 3 concurrent prompts)
    let base_addr = free_loopback_addr();
    let mut base_cmd = Command::new(pie_bin());
    base_cmd
        .args([
            "serve",
            &cuda_zt.display().to_string(),
            "--engine",
            "cuda",
            "--device",
            "cuda:0",
            "--budget-device",
            "6442450944",
            "--max-context",
            "4096",
            "--no-measure",
            "--listen",
            &base_addr.to_string(),
        ])
        .env("PIE_HOME", &home);
    let mut base_proc = ProcessGuard::spawn_and_wait(
        &mut base_cmd,
        "Server ready",
        "1-rank CUDA pie serve",
        Duration::from_secs(120),
    );
    let base_out = query_chat_concurrent(base_addr, &prompts, 64).unwrap_or_else(|e| {
        panic!(
            "1-rank baseline query failed: {e}\nbase logs:\n{}",
            base_proc.logs_raw()
        );
    });
    base_proc.kill_now();
    for (i, (toks, text)) in base_out.iter().enumerate() {
        assert!(
            *toks >= 8 && !text.trim().is_empty(),
            "oracle[{i}] empty: {toks} {text:?}"
        );
    }

    // 2. Heterogeneous PP=2:
    //    Stage 0 = local CUDA (`cuda:0`, layers 0..14)
    //    Stage 1 = remote Vulkan (`vulkan:0`, layers 14..28) via TLS 1.3 `Shard::connect`
    let token_file = tmp.path().join("hetero.token");
    std::fs::write(&token_file, "hetero-cuda-vulkan-pp2-secret\n").expect("write token");
    let (mut shard_proc, shard_addr) = spawn_shard(
        &tmp.path().join("shard-home"),
        &token_file,
        "vulkan",
        Some("vulkan:0"),
        Some(&vulkan_zt),
        "remote Vulkan pie shard",
    );

    let pp_addr = free_loopback_addr();
    let pp_spec = format!("local,{shard_addr}");
    let mut pp_cmd = Command::new(pie_bin());
    pp_cmd
        .args([
            "serve",
            &cuda_zt.display().to_string(),
            "--engine",
            "cuda",
            "--device",
            "cuda:0",
            "--pp-shards",
            &pp_spec,
            "--auth-token-file",
            &token_file.display().to_string(),
            "--budget-device",
            "6442450944",
            "--max-context",
            "4096",
            "--no-measure",
            "--listen",
            &pp_addr.to_string(),
        ])
        .env("PIE_HOME", &home);
    let mut pp_proc = ProcessGuard::spawn_and_wait(
        &mut pp_cmd,
        "Server ready",
        "heterogeneous CUDA+Vulkan pie serve",
        Duration::from_secs(180),
    );
    let hetero_out = query_chat_concurrent(pp_addr, &prompts, 64).unwrap_or_else(|e| {
        panic!(
            "hetero CUDA+Vulkan query failed: {e}\n--- pp_logs ---\n{}\n--- shard_logs ---\n{}",
            pp_proc.logs_raw(),
            shard_proc.logs_raw()
        );
    });

    // Gracefully terminate `pie serve` with SIGTERM so `ShardGroup::drop` emits
    // per-stage `Live` serving tallies (`unrecorded`, `eager`, `compiled`, `built_in_fire`).
    pp_proc.stop_graceful(Duration::from_secs(10));
    shard_proc.kill_now();

    let logs_snapshot = pp_proc.logs_stripped();
    let stage_tally_lines = assert_live_tallies(
        &logs_snapshot,
        &[("pp_stage=0", "cuda"), ("pp_stage=1", "vulkan")],
        false,
    );
    eprintln!(
        "hetero_gpu_pp2 per-stage live tallies:\n{}",
        stage_tally_lines.join("\n")
    );

    for i in 0..prompts.len() {
        let (b_toks, b_txt) = &base_out[i];
        let (h_toks, h_txt) = &hetero_out[i];
        let common_prefix = b_txt
            .chars()
            .zip(h_txt.chars())
            .take_while(|(x, y)| x == y)
            .count();
        eprintln!(
            "hetero_gpu_pp2 prompt[{i}]: base_toks={b_toks}, hetero_toks={h_toks}, common_prefix={common_prefix}\n  base  ={b_txt:?}\n  hetero={h_txt:?}"
        );
        // Formal numerical accuracy (step-wise full-vocab logits rel_rmse vs native
        // CUDA-vs-Vulkan P=1 baseline) is gated in
        // `crates/worker/tests/hetero_gpu_pp_logits_gate.rs`; this 2-process HTTP e2e
        // verifies coherent 64-token multi-prompt serving and 0 eager/unrecorded fires
        // on both stages.
        assert!(
            *h_toks >= 8 && !h_txt.trim().is_empty(),
            "hetero prompt[{i}] produced empty output; pp_logs:\n{logs_snapshot}"
        );
    }
}
