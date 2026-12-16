//! Hardware Gate (D): 1-GPU multi-process CUDA `TP=2` functional serving over
//! `comm` (`CudaIpc` / UDS+SHM) + TLS 1.3 `Shard::connect`.
//!
//! Because NCCL forbids duplicate GPU ordinals across processes, this gate runs
//! two separate OS processes sharing `cuda:0` (`pie serve --join` follower and
//! `pie serve --tp 2 --rendezvous` leader).
//!
//! Verifies:
//! 1. 2-process 1-GPU CUDA `TP=2` serves 64 tokens × 3 concurrent HTTP
//!    `/v1/chat/completions` requests on `Qwen3-0.6B` coherently.
//! 2. Both TP ranks execute 100% via recorded CUDA graph bodies (`unrecorded=0`,
//!    `eager=0`, `compiled=0`, `built_in_fire=0`, `host_syncs=0`, `fires_folds > 0`).

#![cfg(feature = "cuda")]

mod common;

use std::process::Command;
use std::time::Duration;

use common::{
    ProcessGuard, TestCluster, assert_live_tallies, free_loopback_addr, pie_bin,
    query_chat_concurrent, resolve_cuda_zt, spawn_join_follower, write_cache_config,
};

#[test]
fn single_gpu_multiprocess_cuda_tp2_uds_shm_serving_gate() {
    let Some(cuda_zt) = resolve_cuda_zt() else {
        eprintln!(
            "skipping single_gpu_multiprocess_cuda_tp2_uds_shm_serving_gate: missing CUDA .zt"
        );
        return;
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let home = tmp.path().join("pie-home");
    std::fs::create_dir_all(&home).unwrap();

    let prompts = [
        "Explain in three short sentences how tensor parallelism splits a linear layer.",
        "List the prime numbers between 10 and 40 and briefly explain why 29 is prime.",
        "Write a concise paragraph comparing TCP and shared-memory inter-process communication.",
    ];

    let cluster = TestCluster::start();
    let rdv_addr = free_loopback_addr();
    let token_file = tmp.path().join("tp2.token");
    std::fs::write(&token_file, "single-gpu-cuda-tp2-uds-shm-secret\n").expect("write token");

    // 1. Spawn CUDA TP follower (`pie serve --join`) BEFORE leader binds `--rendezvous`.
    let mut shard_proc = spawn_join_follower(
        &tmp.path().join("shard-home"),
        &rdv_addr.to_string(),
        Some(&token_file),
        "cuda",
        Some("cuda:0"),
        Some(&cuda_zt),
        Some(10_737_418_240),
        "CUDA TP rank 1 pie serve --join",
    );

    // 2. Spawn `pie-worker --tp 2 --rendezvous` leader sharing `cuda:0`.
    let cfg_path = write_cache_config(&home, "");
    let mut tp_cmd = Command::new(pie_bin());
    tp_cmd.args([
        "-c",
        &cfg_path.display().to_string(),
        &common::entry_of(&cuda_zt),
        &cuda_zt.display().to_string(),
        "--engine",
        "cuda",
        "--device",
        "cuda:0",
        "--tp",
        "2",
        "--rendezvous",
        &rdv_addr.to_string(),
        "--auth-token-file",
        &token_file.display().to_string(),
        "--budget-device",
        "10737418240",
        "--max-context",
        "4096",
        "--no-measure",
        "--controller",
        &cluster.controller_addr.to_string(),
    ]);
    let mut tp_proc = ProcessGuard::spawn_and_wait(
        &mut tp_cmd,
        "Cluster runtime ready",
        "1-GPU multi-process CUDA TP=2 pie serve",
        Duration::from_secs(180),
    );

    let tp_out =
        query_chat_concurrent(cluster.gateway_http_addr, &prompts, 64).unwrap_or_else(|e| {
            panic!(
                "1-GPU CUDA TP=2 query failed: {e}\n--- tp_logs ---\n{}\n--- shard_logs ---\n{}",
                tp_proc.logs_raw(),
                shard_proc.logs_raw()
            );
        });

    // Graceful SIGTERM so `ShardGroup::drop` emits per-rank `Live` serving tallies.
    tp_proc.stop_graceful(Duration::from_secs(10));
    shard_proc.kill_now();

    for (i, (toks, txt)) in tp_out.iter().enumerate() {
        eprintln!("single_gpu_tp2 prompt[{i}]: toks={toks} text={txt:?}");
        assert!(
            *toks >= 8 && !txt.trim().is_empty(),
            "TP=2 prompt[{i}] produced empty output"
        );
    }

    let logs_snapshot = tp_proc.logs_stripped();
    let rank_lines = assert_live_tallies(
        &logs_snapshot,
        &[("shard_id=0", "cuda"), ("shard_id=1", "cuda")],
        true,
    );
    eprintln!(
        "single_gpu_tp2 per-rank live tallies:\n{}",
        rank_lines.join("\n")
    );
}
