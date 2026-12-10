//! Hardware Gate (Item 2): 1-GPU 2-process `ControlPlan::Overlay` (`CommId(200)`)
//! captured inside CUDA Graphs for BOTH `TP=2` and `PP=2` over `CommTransportKind::CudaIpc`.

#![cfg(feature = "cuda")]

mod common;

use std::collections::BTreeMap;
use std::net::{Ipv4Addr, SocketAddr};
use std::path::Path;
use std::time::Duration;

use comm::{CommConfig, CommGroupKind, CommTransportKind};
use common::{
    ProcessGuard, argmax, assert_live_tallies, assert_per_shard_live, bind_tcp_coord,
    build_load_req, comm_channel, free_loopback_addr, probe_profile_dump, query_chat_concurrent,
    rel_rmse, resolve_cuda_zt, run_teacher_forced, spawn_serve, spawn_shard, test_budgets,
    test_residency, write_user_profile_override,
};
use engine::wire::{
    CommId, MeshDims, ShardCoord, ShardGroupPlan, ShardHandshake, ShardLoadPlan, StageAssignment,
};
use poem_compiler::project::{MeshPlan, project_all_stages};
use server::tp_gate::{assert_tp_logits_within_bounds, rel_rmse_stats};
use shard::Shard;
use shard::group::ShardGroup;
use shard::remote::RemoteConnectConfig;

const PAGE_SIZE: u32 = 16;
const DECODE_STEPS: usize = 16;
const PROMPT_TOKENS: [u32; 24] = [
    151644, 872, 198, 840, 20772, 1246, 264, 15971, 15897, 36000, 12951, 3941, 14635, 304, 2326,
    2805, 22994, 13, 151645, 198, 151644, 77091, 198, 32313,
];

fn spawn_cuda_shard(
    home: &Path,
    token_file: &Path,
    ckpt: &Path,
    label: &str,
) -> (ProcessGuard, SocketAddr) {
    spawn_shard(home, token_file, "cuda", Some("cuda:0"), Some(ckpt), label)
}

fn load_req(ckpt: &Path, tp: Option<u32>) -> engine::load::LoadRequest {
    build_load_req(
        ckpt,
        poem::Platform::Cuda,
        test_budgets(64, 512, 1024, PAGE_SIZE),
        test_residency(10, 512, false),
        tp,
        1,
    )
}

fn check_logits(
    label: &str,
    ref_logits: &[Vec<f32>],
    got: &[Vec<f32>],
    max_lim: f64,
    mean_lim: f64,
    min_argmax: usize,
) {
    let rmses: Vec<f64> = (0..=DECODE_STEPS)
        .map(|s| rel_rmse(&ref_logits[s], &got[s]))
        .collect();
    let max_rmse = rmses.iter().copied().fold(0.0f64, f64::max);
    let mean_rmse = rmses.iter().sum::<f64>() / rmses.len() as f64;
    let matches = (0..=DECODE_STEPS)
        .filter(|&s| argmax(&ref_logits[s]) == argmax(&got[s]))
        .count();
    eprintln!(
        "{label} vs T=1 over {} steps: mean_rel_rmse={mean_rmse:.6}, max_rel_rmse={max_rmse:.6}, argmax_match={matches}/{}",
        DECODE_STEPS + 1,
        DECODE_STEPS + 1
    );
    assert!(
        max_rmse < max_lim && mean_rmse < mean_lim && matches >= min_argmax,
        "{label} logits exceeded tolerance: mean={mean_rmse:.6}, max={max_rmse:.6}, argmax={matches}/{}",
        DECODE_STEPS + 1
    );
}

#[test]
fn single_gpu_pp2_cuda_ipc_overlay_serving_gate() {
    let Some(cuda_zt) = resolve_cuda_zt() else {
        eprintln!("skipping single_gpu_pp2_cuda_ipc_overlay_serving_gate: missing CUDA .zt");
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let token_file = tmp.path().join("pp2.token");
    std::fs::write(&token_file, "single-gpu-pp2-overlay-secret\n").expect("write token");
    let (shard_guard, shard_addr) = spawn_cuda_shard(
        &tmp.path().join("shard-home"),
        &token_file,
        &cuda_zt,
        "PP2 Stage 1 CUDA shard",
    );

    let pp_addr = free_loopback_addr();
    let zt_str = cuda_zt.display().to_string();
    let pp_spec = format!("local,{shard_addr}");
    let tok_str = token_file.display().to_string();
    let listen_str = pp_addr.to_string();
    let mut pp_proc = spawn_serve(
        &tmp.path().join("pie-home"),
        &[
            &zt_str,
            "--engine",
            "cuda",
            "--device",
            "cuda:0",
            "--pp-shards",
            &pp_spec,
            "--auth-token-file",
            &tok_str,
            "--budget-device",
            "8589934592",
            "--max-context",
            "4096",
            "--no-measure",
            "--listen",
            &listen_str,
        ],
        "Server ready",
        "1-GPU multi-process CUDA PP=2 pie serve",
        Duration::from_secs(180),
    );
    let prompts = [
        "Explain pipeline parallelism in three concise sentences.",
        "What is the sum of the first five prime numbers? Show the steps.",
        "Describe why CUDA Graphs reduce CPU launch overhead.",
    ];
    let out = query_chat_concurrent(pp_addr, &prompts, 48).unwrap_or_else(|e| {
        panic!(
            "1-GPU CUDA PP=2 query failed: {e}\n--- pp_logs ---\n{}\n--- shard_logs ---\n{}",
            pp_proc.logs_raw(),
            shard_guard.logs_raw()
        );
    });
    pp_proc.stop_graceful(Duration::from_secs(10));
    drop(shard_guard);

    for (i, (toks, txt)) in out.iter().enumerate() {
        eprintln!("single_gpu_pp2 prompt[{i}]: toks={toks} text={txt:?}");
        assert!(
            *toks >= 8 && !txt.trim().is_empty(),
            "PP=2 prompt[{i}] empty"
        );
    }
    let stage_lines = assert_live_tallies(
        &pp_proc.logs_stripped(),
        &[("shard_id=0", "cuda"), ("shard_id=1", "cuda")],
        true,
    );
    eprintln!(
        "single_gpu_pp2 per-stage live tallies:\n{}",
        stage_lines.join("\n")
    );
}

#[test]
fn single_gpu_tp2_and_pp2_cuda_ipc_overlay_teacher_forced_logits_gate() {
    let Some(cuda_zt) = resolve_cuda_zt() else {
        eprintln!(
            "skipping single_gpu_tp2_and_pp2_cuda_ipc_overlay_teacher_forced_logits_gate: missing CUDA .zt"
        );
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let token = "cuda-ipc-overlay-logits-secret".to_string();
    let token_file = tmp.path().join("logits.token");
    std::fs::write(&token_file, format!("{token}\n")).unwrap();
    let loop0 = SocketAddr::from((Ipv4Addr::LOCALHOST, 0));

    // 1. 1-rank CUDA oracle on `cuda:0`.
    let (ref_tokens, ref_logits) = {
        let (_p0, addr) = spawn_cuda_shard(
            &tmp.path().join("oracle-home"),
            &token_file,
            &cuda_zt,
            "oracle CUDA shard",
        );
        let mut shard = Shard::connect(&addr.to_string(), RemoteConnectConfig::new(token.clone()))
            .expect("connect oracle");
        let loaded = shard.load(load_req(&cuda_zt, None)).expect("load oracle");
        run_teacher_forced(
            &mut shard,
            &loaded,
            &PROMPT_TOKENS,
            DECODE_STEPS,
            PAGE_SIZE,
            None,
        )
    };

    // 1b. Benign same-device `T=1` baseline (flipping `kernel.elemwise.rows_vec`).
    let tp_baseline =
        probe_profile_dump(&tmp.path().join("probe-home"), "cuda").map(|(device, dumped)| {
            let flipped = if dumped.contains("rows_vec = false") {
                "true"
            } else {
                "false"
            };
            let nudged_home = tmp.path().join("oracle-nudged-home");
            write_user_profile_override(
                &nudged_home,
                "cuda",
                &device,
                &format!("[kernel]\nelemwise.rows_vec = {flipped}\n"),
            );
            let (_p0, addr) = spawn_cuda_shard(
                &nudged_home,
                &token_file,
                &cuda_zt,
                "oracle nudged CUDA shard",
            );
            let mut shard =
                Shard::connect(&addr.to_string(), RemoteConnectConfig::new(token.clone()))
                    .expect("connect nudged oracle");
            let loaded = shard
                .load(load_req(&cuda_zt, None))
                .expect("load nudged oracle");
            let (_, nudged_logits) = run_teacher_forced(
                &mut shard,
                &loaded,
                &PROMPT_TOKENS,
                DECODE_STEPS,
                PAGE_SIZE,
                Some(&ref_tokens),
            );
            rel_rmse_stats(&ref_logits, &nudged_logits)
        });

    // 2. 2-process CUDA `TP=2` over `CudaIpc` + `OverlayFeedback` (`CommId(200)`).
    {
        let (_p0, a0) =
            spawn_cuda_shard(&tmp.path().join("tp0"), &token_file, &cuda_zt, "TP2 rank0");
        let (_p1, a1) =
            spawn_cuda_shard(&tmp.path().join("tp1"), &token_file, &cuda_zt, "TP2 rank1");
        let shards = BTreeMap::from([
            (
                0,
                Shard::connect(&a0.to_string(), RemoteConnectConfig::new(token.clone()))
                    .expect("tp0"),
            ),
            (
                1,
                Shard::connect(&a1.to_string(), RemoteConnectConfig::new(token.clone()))
                    .expect("tp1"),
            ),
        ]);
        let (tp_coord, tp_addr) = bind_tcp_coord(loop0, CommId::DEFAULT_TP, 2, Some(&token));
        let (ov_coord, ov_addr) = bind_tcp_coord(loop0, CommId(200), 2, Some(&token));
        let base_req = load_req(&cuda_zt, Some(2));
        let shard_plans = (0u32..2)
            .map(|r| {
                let comm = CommConfig {
                    channels: vec![
                        comm_channel(
                            CommId::DEFAULT_TP,
                            CommGroupKind::Tp,
                            CommTransportKind::CudaIpc,
                            2,
                            r,
                            1 - r,
                            &tp_addr,
                            true,
                        ),
                        comm_channel(
                            CommId(200),
                            CommGroupKind::OverlayFeedback,
                            CommTransportKind::CudaIpc,
                            2,
                            r,
                            1 - r,
                            &ov_addr,
                            true,
                        ),
                    ],
                    overlay_root: None,
                };
                (
                    r,
                    ShardLoadPlan {
                        handshake: ShardHandshake::default(),
                        coord: ShardCoord {
                            dp_rank: 0,
                            ep_rank: 0,
                            ep_size: 1,
                            pp_stage: 0,
                            pp_size: 1,
                            tp_rank: r,
                            tp_size: 2,
                        },
                        request: base_req.clone(),
                        comm,
                        global_analysis: None,
                    },
                )
            })
            .collect();
        let plan = ShardGroupPlan {
            replica_id: 0,
            mesh: MeshDims {
                dp: 1,
                ep: 1,
                pp: 1,
                tp: 2,
            },
            stages: vec![StageAssignment {
                pp_stage: 0,
                tp_size: 2,
                layer_start: 0,
                layer_end: 28,
                shard_ids: vec![0, 1],
                backend_kind: "cuda".into(),
            }],
            wave_depth: 1,
            comm: CommConfig::default(),
        };
        let mut group = ShardGroup::open(&plan, shard_plans, shards).expect("open TP2 CudaIpc");
        group.attach_comm_coordinators(vec![tp_coord, ov_coord]);
        let loaded = group.loaded().expect("TP2 loaded");
        let (_, tp_logits) = run_teacher_forced(
            &mut group,
            &loaded,
            &PROMPT_TOKENS,
            DECODE_STEPS,
            PAGE_SIZE,
            Some(&ref_tokens),
        );
        assert_per_shard_live(
            &group.per_shard_live().expect("per_shard_live"),
            "tp2_cuda_ipc_overlay",
            (DECODE_STEPS + 1) as u64,
            true,
        );
        assert_tp_logits_within_bounds(
            "2-proc 1-GPU CUDA TP=2 (CudaIpc+Overlay)",
            &ref_logits,
            &tp_logits,
            15,
            tp_baseline,
        );
    }

    // 3. 2-process CUDA `PP=2` over `CudaIpc` + `OverlayFeedback` (`CommId(200)`).
    {
        let (_p0, a0) =
            spawn_cuda_shard(&tmp.path().join("pp0"), &token_file, &cuda_zt, "PP2 stage0");
        let (_p1, a1) =
            spawn_cuda_shard(&tmp.path().join("pp1"), &token_file, &cuda_zt, "PP2 stage1");
        let shards = BTreeMap::from([
            (
                0,
                Shard::connect(&a0.to_string(), RemoteConnectConfig::new(token.clone()))
                    .expect("pp0"),
            ),
            (
                1,
                Shard::connect(&a1.to_string(), RemoteConnectConfig::new(token.clone()))
                    .expect("pp1"),
            ),
        ]);
        let (edge_coord, edge_addr) = bind_tcp_coord(loop0, CommId(100), 2, Some(&token));
        let (ov_coord, ov_addr) = bind_tcp_coord(loop0, CommId(200), 2, Some(&token));
        let base_req = load_req(&cuda_zt, None);
        let projected =
            project_all_stages(&base_req.trace, &MeshPlan::new(2, 1, 1)).expect("project PP=2");
        let mut stages_plan = Vec::new();
        let mut shard_plans = BTreeMap::new();
        for s in 0u32..2 {
            let ps = projected
                .iter()
                .find(|p| p.stage.pp_stage == s)
                .expect("projected stage");
            stages_plan.push(StageAssignment {
                pp_stage: s,
                tp_size: 1,
                layer_start: ps.stage.layer_start,
                layer_end: ps.stage.layer_end,
                shard_ids: vec![s],
                backend_kind: "cuda".into(),
            });
            let mut req = base_req.clone();
            req.trace = ps.trace.clone();
            let comm = CommConfig {
                channels: vec![
                    comm_channel(
                        CommId(100),
                        CommGroupKind::PpEdge {
                            src_stage: 0,
                            dst_stage: 1,
                        },
                        CommTransportKind::CudaIpc,
                        2,
                        s,
                        1 - s,
                        &edge_addr,
                        true,
                    ),
                    comm_channel(
                        CommId(200),
                        CommGroupKind::OverlayFeedback,
                        CommTransportKind::CudaIpc,
                        2,
                        s,
                        1 - s,
                        &ov_addr,
                        true,
                    ),
                ],
                overlay_root: None,
            };
            shard_plans.insert(
                s,
                ShardLoadPlan {
                    handshake: ShardHandshake::default(),
                    coord: ShardCoord {
                        dp_rank: 0,
                        ep_rank: 0,
                        ep_size: 1,
                        pp_stage: s,
                        pp_size: 2,
                        tp_rank: 0,
                        tp_size: 1,
                    },
                    request: req,
                    comm,
                    global_analysis: None,
                },
            );
        }
        let plan = ShardGroupPlan {
            replica_id: 0,
            mesh: MeshDims {
                dp: 1,
                ep: 1,
                pp: 2,
                tp: 1,
            },
            stages: stages_plan,
            wave_depth: 2,
            comm: CommConfig::default(),
        };
        let mut group = ShardGroup::open(&plan, shard_plans, shards).expect("open PP2 CudaIpc");
        group.attach_comm_coordinators(vec![edge_coord, ov_coord]);
        let loaded = group.loaded().expect("PP2 loaded");
        let (_, pp_logits) = run_teacher_forced(
            &mut group,
            &loaded,
            &PROMPT_TOKENS,
            DECODE_STEPS,
            PAGE_SIZE,
            Some(&ref_tokens),
        );
        assert_per_shard_live(
            &group.per_shard_live().expect("per_shard_live"),
            "pp2_cuda_ipc_overlay",
            (DECODE_STEPS + 1) as u64,
            true,
        );
        check_logits(
            "2-proc 1-GPU CUDA PP=2 (CudaIpc+Overlay)",
            &ref_logits,
            &pp_logits,
            5.0e-3,
            1.0e-3,
            DECODE_STEPS + 1,
        );
    }
}
