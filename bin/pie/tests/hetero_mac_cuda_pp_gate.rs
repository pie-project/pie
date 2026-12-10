//! Gate (M4): Mac (Metal) <-> Linux (CUDA) Cross-Host Heterogeneous PP=2 Gate.
//!
//! Skips cleanly unless `PIE_MAC_SHARD_ADDR` and `PIE_MAC_AUTH_TOKEN_FILE` are set.

#![cfg(feature = "cuda")]

mod common;

use std::collections::BTreeMap;
use std::net::{Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::time::Duration;

use comm::{CommConfig, CommGroupKind, CommTransportKind};
use common::{
    argmax, assert_live_tallies, assert_per_shard_live, bind_tcp_coord, build_load_req,
    comm_channel, free_loopback_addr, post_chat_completion, rel_rmse, resolve_cuda_zt,
    run_teacher_forced, spawn_serve, spawn_shard, test_budgets, test_residency,
};
use engine::wire::{
    CommId, MeshDims, ShardCoord, ShardGroupPlan, ShardHandshake, ShardLoadPlan, StageAssignment,
};
use poem_compiler::project::{MeshPlan, project_all_stages};
use shard::Shard;
use shard::group::ShardGroup;
use shard::remote::RemoteConnectConfig;

const PAGE_SIZE: u32 = 16;
const DECODE_STEPS: usize = 8;
const PROMPT_TOKENS: [u32; 16] = [
    151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 151645, 198, 151644, 77091, 198, 785,
];

#[test]
fn hetero_mac_metal_cuda_pp2_logits_and_serve_gate() {
    let Ok(mac_addr) = std::env::var("PIE_MAC_SHARD_ADDR") else {
        eprintln!(
            "skipping hetero_mac_metal_cuda_pp2_logits_and_serve_gate: PIE_MAC_SHARD_ADDR unset"
        );
        return;
    };
    let Ok(token_file_str) = std::env::var("PIE_MAC_AUTH_TOKEN_FILE") else {
        eprintln!(
            "skipping hetero_mac_metal_cuda_pp2_logits_and_serve_gate: PIE_MAC_AUTH_TOKEN_FILE unset"
        );
        return;
    };
    let token_path = PathBuf::from(&token_file_str);
    let cuda_zt = resolve_cuda_zt().expect("missing Qwen3-0.6B CUDA .zt artifact");
    let token = std::fs::read_to_string(&token_path)
        .expect("read auth token")
        .trim()
        .to_string();
    let tmp = tempfile::tempdir().expect("tempdir");

    let req_for = |platform: poem::Platform, is_metal: bool| {
        build_load_req(
            &cuda_zt,
            platform,
            test_budgets(16, 256, 512, PAGE_SIZE),
            test_residency(8, 256, is_metal),
            None,
            1,
        )
    };

    // 1. Solo CUDA baseline (P=1) -> teacher tokens + full-vocab logits.
    let (teacher_tokens, cuda_logits) = {
        let (_p0, p0_addr) = spawn_shard(
            &tmp.path().join("solo-cuda"),
            &token_path,
            "cuda",
            Some("cuda:0"),
            None,
            "solo CUDA",
        );
        let mut s = Shard::connect(
            &p0_addr.to_string(),
            RemoteConnectConfig::new(token.clone()),
        )
        .expect("connect solo CUDA");
        let loaded = s
            .load(req_for(poem::Platform::Cuda, false))
            .expect("load solo CUDA");
        run_teacher_forced(
            &mut s,
            &loaded,
            &PROMPT_TOKENS,
            DECODE_STEPS,
            PAGE_SIZE,
            None,
        )
    };

    // 2. Solo remote Metal baseline (P=1 on Mac) -> cross-backend reference logits.
    let (_metal_gen, metal_logits) = {
        let mut s = Shard::connect(&mac_addr, RemoteConnectConfig::new(token.clone()))
            .expect("connect remote Metal");
        assert_eq!(s.kind(), "metal", "remote shard must be metal");
        let loaded = s
            .load(req_for(poem::Platform::Metal, true))
            .expect("load solo Metal");
        run_teacher_forced(
            &mut s,
            &loaded,
            &PROMPT_TOKENS,
            DECODE_STEPS,
            PAGE_SIZE,
            Some(&teacher_tokens),
        )
    };
    std::thread::sleep(Duration::from_millis(800));

    // 3. Cross-host Heterogeneous PP=2: Stage 0 = Linux CUDA, Stage 1 = Mac Metal.
    let (hetero_logits, per_stage_live) = {
        let bind_addr: SocketAddr = std::env::var("PIE_PP_COMM_BIND")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| SocketAddr::from((Ipv4Addr::LOCALHOST, 19200)));
        let adv_addr =
            std::env::var("PIE_PP_COMM_ADVERTISE").unwrap_or_else(|_| bind_addr.to_string());
        let (coord, _) = bind_tcp_coord(bind_addr, CommId(100), 2, Some(&token));

        let (_p0, p0_addr) = spawn_shard(
            &tmp.path().join("pp-cuda"),
            &token_path,
            "cuda",
            Some("cuda:0"),
            None,
            "PP CUDA s0",
        );
        let s0 = Shard::connect(
            &p0_addr.to_string(),
            RemoteConnectConfig::new(token.clone()),
        )
        .expect("connect PP CUDA s0");
        let s1 = Shard::connect(&mac_addr, RemoteConnectConfig::new(token.clone()))
            .expect("connect remote Metal s1");
        assert_eq!(s1.kind(), "metal");

        let mesh = MeshPlan::new(2, 1, 1);
        let mut req0 = req_for(poem::Platform::Cuda, false);
        let mut req1 = req_for(poem::Platform::Metal, true);
        let proj_cuda = project_all_stages(&req0.trace, &mesh).expect("project cuda");
        let proj_metal = project_all_stages(&req1.trace, &mesh).expect("project metal");
        let ps0 = proj_cuda.iter().find(|p| p.stage.pp_stage == 0).unwrap();
        let ps1 = proj_metal.iter().find(|p| p.stage.pp_stage == 1).unwrap();
        req0.trace = ps0.trace.clone();
        req1.trace = ps1.trace.clone();

        let make_plan = |s: u32, req| ShardLoadPlan {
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
            comm: CommConfig {
                channels: vec![comm_channel(
                    CommId(100),
                    CommGroupKind::PpEdge {
                        src_stage: 0,
                        dst_stage: 1,
                    },
                    CommTransportKind::Tcp,
                    2,
                    s,
                    1 - s,
                    &adv_addr,
                    true,
                )],
                overlay_root: None,
            },
            global_analysis: None,
        };
        let group_plan = ShardGroupPlan {
            replica_id: 0,
            mesh: MeshDims {
                dp: 1,
                ep: 1,
                pp: 2,
                tp: 1,
            },
            stages: vec![
                StageAssignment {
                    pp_stage: 0,
                    tp_size: 1,
                    layer_start: ps0.stage.layer_start,
                    layer_end: ps0.stage.layer_end,
                    shard_ids: vec![0],
                    backend_kind: "cuda".into(),
                },
                StageAssignment {
                    pp_stage: 1,
                    tp_size: 1,
                    layer_start: ps1.stage.layer_start,
                    layer_end: ps1.stage.layer_end,
                    shard_ids: vec![1],
                    backend_kind: "metal".into(),
                },
            ],
            wave_depth: 2,
            comm: CommConfig::default(),
        };
        let mut group = ShardGroup::open(
            &group_plan,
            BTreeMap::from([(0, make_plan(0, req0)), (1, make_plan(1, req1))]),
            BTreeMap::from([(0, s0), (1, s1)]),
        )
        .expect("open CUDA+Metal PP=2");
        group.attach_comm_coordinators(vec![coord]);
        let loaded = group.loaded().expect("group loaded");
        let (_, logits) = run_teacher_forced(
            &mut group,
            &loaded,
            &PROMPT_TOKENS,
            DECODE_STEPS,
            PAGE_SIZE,
            Some(&teacher_tokens),
        );
        (logits, group.per_shard_live().expect("per_shard_live"))
    };

    let steps = cuda_logits.len();
    let max_base = (0..steps)
        .map(|i| rel_rmse(&cuda_logits[i], &metal_logits[i]))
        .fold(0.0f64, f64::max);
    let hetero_vs_cuda: Vec<f64> = (0..steps)
        .map(|i| rel_rmse(&cuda_logits[i], &hetero_logits[i]))
        .collect();
    let max_hc = hetero_vs_cuda.iter().copied().fold(0.0f64, f64::max);
    let mean_hc = hetero_vs_cuda.iter().sum::<f64>() / steps as f64;
    let max_hm = (0..steps)
        .map(|i| rel_rmse(&metal_logits[i], &hetero_logits[i]))
        .fold(0.0f64, f64::max);
    let argmax_hc = (0..steps)
        .filter(|&i| argmax(&cuda_logits[i]) == argmax(&hetero_logits[i]))
        .count();
    eprintln!(
        "M4 Mac(Metal)<->Linux(CUDA) PP=2 (16p+{DECODE_STEPS}d): base={max_base:.6} mean_hc={mean_hc:.6} max_hc={max_hc:.6} max_hm={max_hm:.6} argmax={argmax_hc}/{steps}"
    );

    assert_per_shard_live(&per_stage_live, "m4_hetero_pp2", 0, false);
    let bound = (max_base * 1.5).max(2e-2);
    assert!(
        max_hc <= bound,
        "CUDA+Metal hetero PP=2 vs CUDA exceeded tolerance: {max_hc:.6} > {bound:.6}"
    );
    assert!(
        max_hm <= bound,
        "CUDA+Metal hetero PP=2 vs Metal exceeded tolerance: {max_hm:.6} > {bound:.6}"
    );
    assert!(
        argmax_hc >= steps.saturating_sub(1),
        "CUDA+Metal argmax too low: {argmax_hc}/{steps}"
    );

    // 4. End-to-end `pie serve --engine cuda --pp-shards local,<mac>` HTTP gate.
    std::thread::sleep(Duration::from_millis(800));
    let serve_addr = free_loopback_addr();
    let zt_str = cuda_zt.display().to_string();
    let pp_spec = format!("local,{mac_addr}");
    let listen_str = serve_addr.to_string();
    let mut serve_proc = spawn_serve(
        &tmp.path().join("serve-home"),
        &[
            &zt_str,
            "--engine",
            "cuda",
            "--device",
            "cuda:0",
            "--pp-shards",
            &pp_spec,
            "--auth-token-file",
            &token_file_str,
            "--budget-device",
            "8589934592",
            "--no-measure",
            "--listen",
            &listen_str,
        ],
        "Server ready",
        "hetero CUDA+Metal pie serve",
        Duration::from_secs(120),
    );
    let (toks, txt) = post_chat_completion(
        serve_addr,
        "What is the capital of France? Answer in one short sentence.",
        32,
    )
    .unwrap_or_else(|err| {
        serve_proc.stop_graceful(Duration::from_secs(10));
        panic!(
            "M4 pie serve HTTP failed: {err}\n--- logs ---\n{}",
            serve_proc.logs_stripped()
        );
    });
    eprintln!("M4 pie serve CUDA+Metal HTTP response: toks={toks} text={txt:?}");
    assert!(toks >= 8 && !txt.trim().is_empty(), "empty HTTP response");
    serve_proc.stop_graceful(Duration::from_secs(10));
    let tally_lines = assert_live_tallies(
        &serve_proc.logs_stripped(),
        &[("shard_id=0", "cuda"), ("shard_id=1", "metal")],
        false,
    );
    eprintln!("M4 pie serve live tallies:\n{}", tally_lines.join("\n"));
}
