//! Teacher-forced logits `rel_rmse` accuracy gate for heterogeneous GPU PP=2
//! (Stage 0 = CUDA, Stage 1 = Vulkan over live TCP `HostCoordinator`).

#![cfg(all(feature = "cuda", feature = "vulkan", feature = "net"))]

mod common;

use std::collections::BTreeMap;
use std::net::{Ipv4Addr, SocketAddr};
use std::path::PathBuf;

use comm::{
    CommAuth, CommChannelConfig, CommConfig, CommGroupKind, CommTransportKind, HandshakePolicy,
    HostCoordinator, PeerEndpoint, TransportAddr,
};
use common::{
    CUDA_ZT, DECODE_STEPS, assert_recorded_tallies, gpu_load_req, open_cuda, open_vulkan, rel_rmse,
    run_teacher_forced,
};
use engine::DeviceDriver;
use engine::wire::{
    CommId, MeshDims, ShardCoord, ShardGroupPlan, ShardHandshake, ShardLoadPlan, StageAssignment,
};
use poem_compiler::project::{MeshPlan, project_all_stages};
use poem_ir::Platform;
use shard::group::ShardGroup;
use shard::{Shard, ShardCore};

const VULKAN_ZT: &str = "/tmp/pie-bench-home-vk/qwen3-0.6b.vulkan.zt";
const DEPLOYMENT: &str = "qwen3(size=0p6b)-bf16-kv-bf16";

fn run_solo(
    backend: Box<dyn DeviceDriver>,
    req: engine::load::LoadRequest,
    teacher: Option<&[u32]>,
) -> (Vec<u32>, Vec<Vec<f32>>) {
    let mut shard = Shard::local(Box::new(ShardCore::new(backend)));
    let loaded = shard.load(req).expect("load solo shard");
    run_teacher_forced(&mut shard, &loaded, teacher)
}

#[test]
fn hetero_gpu_pp2_teacher_forced_logits_rel_rmse_gate() {
    let (cuda_zt, vulkan_zt) = (PathBuf::from(CUDA_ZT), PathBuf::from(VULKAN_ZT));
    if !cuda_zt.exists() || !vulkan_zt.exists() {
        eprintln!(
            "skipping hetero_gpu_pp2_teacher_forced_logits_rel_rmse_gate: missing cached .zt artifacts"
        );
        return;
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    let dirs = ["cuda-solo", "vk-solo", "pp-cuda", "pp-vk"].map(|d| {
        let p = tmp.path().join(d);
        std::fs::create_dir_all(&p).unwrap();
        p
    });

    let (ref_tokens, cuda_logits) = run_solo(
        open_cuda(&dirs[0]),
        gpu_load_req(DEPLOYMENT, Platform::Cuda, &cuda_zt, 2),
        None,
    );
    let (_, vk_logits) = run_solo(
        open_vulkan(&dirs[1]),
        gpu_load_req(DEPLOYMENT, Platform::Vulkan, &vulkan_zt, 2),
        Some(&ref_tokens),
    );

    let token = "hetero-logits-gate-secret".to_string();
    let edge_coord = HostCoordinator::bind_tcp(
        SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        HandshakePolicy::open_loopback(CommId(100), 2)
            .with_shared_secret("shard-auth", token.clone()),
        None,
    )
    .expect("bind TCP edge coordinator");
    let TransportAddr::Tcp(edge_addr) = edge_coord.addr() else {
        unreachable!()
    };

    let mesh = MeshPlan::new(2, 1, 1);
    let mut req0 = gpu_load_req(DEPLOYMENT, Platform::Cuda, &cuda_zt, 2);
    let mut req1 = gpu_load_req(DEPLOYMENT, Platform::Vulkan, &vulkan_zt, 2);
    let cuda_proj = project_all_stages(&req0.trace, &mesh).expect("project cuda");
    let vk_proj = project_all_stages(&req1.trace, &mesh).expect("project vulkan");
    let s0 = cuda_proj.iter().find(|p| p.stage.pp_stage == 0).unwrap();
    let s1 = vk_proj.iter().find(|p| p.stage.pp_stage == 1).unwrap();
    req0.trace = s0.trace.clone();
    req1.trace = s1.trace.clone();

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
            channels: vec![CommChannelConfig {
                id: CommId(100),
                kind: CommGroupKind::PpEdge {
                    src_stage: 0,
                    dst_stage: 1,
                },
                transport: CommTransportKind::Tcp,
                world_size: 2,
                local_rank: s,
                peers: vec![PeerEndpoint {
                    rank: 1 - s,
                    node_id: "coord".into(),
                    address: edge_addr.to_string(),
                    device_ordinal: None,
                    trunks: Vec::new(),
                }],
                auth: CommAuth::SharedSecret {
                    token_id: "shard-auth".into(),
                },
                topology: comm::CommTopology::Star,
                listen_addr: None,
            }],
            overlay_root: None,
        },
        global_analysis: None,
    };
    let plan = ShardGroupPlan {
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
                layer_start: s0.stage.layer_start,
                layer_end: s0.stage.layer_end,
                shard_ids: vec![0],
                backend_kind: "cuda".into(),
            },
            StageAssignment {
                pp_stage: 1,
                tp_size: 1,
                layer_start: s1.stage.layer_start,
                layer_end: s1.stage.layer_end,
                shard_ids: vec![1],
                backend_kind: "vulkan".into(),
            },
        ],
        wave_depth: 2,
        comm: CommConfig::default(),
    };
    let shards = BTreeMap::from([
        (
            0,
            Shard::local(Box::new(
                ShardCore::new(open_cuda(&dirs[2])).with_auth_token(token.clone()),
            )),
        ),
        (
            1,
            Shard::local(Box::new(
                ShardCore::new(open_vulkan(&dirs[3])).with_auth_token(token),
            )),
        ),
    ]);
    let mut group = ShardGroup::open(
        &plan,
        BTreeMap::from([(0, make_plan(0, req0)), (1, make_plan(1, req1))]),
        shards,
    )
    .expect("open hetero ShardGroup");
    group.attach_comm_coordinators(vec![edge_coord]);
    let loaded = group.loaded().expect("group loaded");
    let (_, pp_logits) = run_teacher_forced(&mut group, &loaded, Some(&ref_tokens));
    assert_recorded_tallies(&group, "hetero_logits", (DECODE_STEPS + 1) as u64);

    let stats = |a: &[Vec<f32>], b: &[Vec<f32>]| {
        let xs: Vec<f64> = (0..=DECODE_STEPS).map(|s| rel_rmse(&a[s], &b[s])).collect();
        (
            xs.iter().sum::<f64>() / xs.len() as f64,
            xs.iter().copied().fold(0.0f64, f64::max),
        )
    };
    let (base_mean, base_max) = stats(&cuda_logits, &vk_logits);
    let (pp_mean, pp_max) = stats(&cuda_logits, &pp_logits);
    let (vk_pp_mean, vk_pp_max) = stats(&vk_logits, &pp_logits);
    eprintln!(
        "teacher-forced logits rel_rmse ({} steps): base=({base_mean:.6},{base_max:.6}) hetero=({pp_mean:.6},{pp_max:.6}) cross=({vk_pp_mean:.6},{vk_pp_max:.6})",
        DECODE_STEPS + 1
    );
    let (max_bound, mean_bound) = ((base_max * 1.5).max(1.5e-2), (base_mean * 1.5).max(1.0e-2));
    assert!(
        pp_max <= max_bound && pp_mean <= mean_bound,
        "hetero PP2 rel_rmse exceeded baseline: ({pp_mean:.6},{pp_max:.6}) > ({mean_bound:.6},{max_bound:.6})"
    );
}
