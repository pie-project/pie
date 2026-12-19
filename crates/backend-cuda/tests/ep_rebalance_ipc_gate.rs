//! Hardware Gate (Item 3): 1-GPU 2-process `EP=2` MoE live GPU expert slot
//! rebalance via `comm::GpuExpertExchanger` (`CudaIpc` P2P send/recv; on
//! ROCm `HipIpc`, the wire's mapping through `hipIpcOpenMemHandle`).
//!
//! Spawns a second OS process sharing `cuda:0` so `cudaIpcOpenMemHandle` runs
//! across two genuine OS processes. On `qwen35(experts=32,layers=4,size=a3b)` (2-rank MoE):
//! 1. Computes 1-rank MoE oracle logits (`want_logits`).
//! 2. Runs 2-process `EP=2` forward BEFORE rebalance (`logits_before`) and
//!    asserts agreement with 1-rank oracle.
//! 3. Executes a real cross-process GPU expert slot swap across every MoE layer
//!    via `comm::GpuExpertExchanger` (`GpuComm::exchange_expert_slots` over
//!    `CudaIpc` send/recv, zero host weight copies, zero host syncs inside
//!    `GpuComm`) and rewrites each rank's GPU placement table in place.
//! 4. Runs 2-process `EP=2` forward AFTER rebalance (`logits_after`) and
//!    asserts `rel_rmse(logits_before, logits_after) < 1e-4` and oracle match.

#![cfg(all(any(feature = "cuda", feature = "rocm"), unix))]

#[path = "backend_cuda/common/require_device.rs"]
mod common;
#[path = "../../backend-gpu/suite/norm_plane.rs"]
mod norm_plane;

use std::collections::BTreeMap;
use std::net::{Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use backend_cuda::device::Buffer;
use backend_cuda::ep::{EpRank, wire_ipc_bootstrap};
use backend_cuda::{Lane, Shell};
use checkpoint::contract::ModelContract;
use comm::{
    CommAuth, CommChannelConfig, CommConfig, CommGroupKind, CommTransportKind, ExpertMove, GpuComm,
    GpuExpertExchanger, HandshakePolicy, HostCoordinator, PeerEndpoint, RebalancePlan, SPARE_SLOT,
};
use engine::placement::{Placement, SPARE};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_ir::{CommId, Trace};

const MICRO: &str = "qwen35(experts=32,layers=4,size=a3b)";
const CEILING: u32 = 256;
const PAGE: u32 = 16;
const KV_BYTES: u64 = 256 << 20;
const REBAL_COMM: CommId = CommId(300);
const WIRE_COMM: CommId = CommId(301);

/// The same-node IPC transport of this build's backend.
#[cfg(feature = "rocm")]
const IPC: CommTransportKind = CommTransportKind::HipIpc;
#[cfg(not(feature = "rocm"))]
const IPC: CommTransportKind = CommTransportKind::CudaIpc;

fn rel_rmse(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = f64::from(x) - f64::from(y);
        diff_sq += d * d;
        ref_sq += f64::from(x) * f64::from(x);
    }
    if ref_sq == 0.0 {
        return diff_sq.sqrt();
    }
    (diff_sq / ref_sq).sqrt()
}

fn fnv(name: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in name.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn synth_values(name: &str, count: usize) -> Vec<u16> {
    let norm = norm_plane::is_norm_plane(name);
    let mut seed = fnv(name);
    (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            let value = if norm { 1.0 + 0.05 * unit } else { 0.08 * unit };
            (value.to_bits() >> 16) as u16
        })
        .collect()
}

fn write_micro_checkpoint(path: &Path, whole: &Trace) {
    let mut writer = ztensor::Writer::create(path).expect("create micro .zt");
    let mut planes: Vec<_> = whole.params.iter().collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    for param in planes {
        let count: usize = param.shape.iter().product::<u64>() as usize;
        let bytes: Vec<u8> = synth_values(&param.name, count)
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        writer
            .add(
                param.name.as_str(),
                param.shape.clone(),
                ztensor::Leaf::BF16,
                &bytes,
            )
            .expect("write plane");
    }
    writer.finish().expect("finish micro .zt");
}

fn prompt_tokens(len: usize, seed: u32) -> Vec<u32> {
    (0..len)
        .map(|i| 17u32.wrapping_add((i as u32).wrapping_mul(31) ^ (seed.wrapping_mul(131))) % 1024)
        .collect()
}

fn stage_micro(
    trace: &Trace,
    ckpt: &Path,
    expert: backend_cuda::World,
) -> backend_cuda::serve::Staged {
    let source = ztensor::Source::open(ckpt).expect("open micro ckpt");
    let contract: ModelContract =
        poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
            .expect("own_contract");
    drop(source);

    backend_cuda::device::ctx::bind_thread(0).expect("bind cuda:0");
    let mut budget = Budget::new(1, CEILING);
    budget.buckets = vec![64, 128, 256];
    Shell::stage(backend_cuda::Boot {
        trace: trace.clone(),
        contract: &contract,
        checkpoint: ckpt,
        budget,
        patches: None,
        voxels: None,
        page_size: PAGE,
        context: CEILING,
        slots: 2,
        kv_budget: Some(backend_cuda::store::KvSize::Bytes(KV_BYTES)),
        // Each process's share of the one device: the a3b's untied embedding
        // and head (248320 rows of 2048) are 1.9 GiB of it before a layer.
        // ROCm's context, modules and hipBLASLt workspace charge more of a
        // budget than CUDA's.
        allowance: engine::Allowance {
            budget: Some(if cfg!(feature = "rocm") {
                8u64 << 30
            } else {
                4u64 << 30
            }),
        },
        context_declared: false,
        ordinal: 0,
        knobs: backend_cuda::Knobs {
            measuring: engine::rates::Measuring::Skip,
            pin: Some((backend_cuda::Graphs::Off, None)),
            ..backend_cuda::Knobs::default()
        },
        cache_dir: None,
        runahead: engine::runahead::Runahead::F1,
        residency: backend_cuda::experts::Plan::default(),
        world: backend_cuda::World::default(),
        expert,
        comm: core::ptr::null_mut(),
        steps: engine::StepRules::runtime(),
    })
    .expect("stage qwen35(experts=32,layers=4,size=a3b)")
}

/// Builds a deterministic non-trivial cross-rank rebalance plan swapping half of
/// rank 0's expert slots with rank 1's expert slots across every MoE layer.
///
/// Exercises both:
/// - direct simultaneous swap moves (layer 0, auto-staged by `GpuExpertExchanger`), and
/// - `Placement::moves()` cycle-broken `SPARE_SLOT` sequences (layers > 0).
fn build_swap_plan(layers: &[(u32, u32, u32, u32)]) -> (RebalancePlan, BTreeMap<u32, Vec<i32>>) {
    let mut moves = Vec::new();
    let mut new_tables = BTreeMap::new();
    for (idx, &(layer, experts, slots, stride)) in layers.iter().enumerate() {
        let cur = Placement::uniform(experts, 2, slots).expect("uniform placement");
        let mut next = cur.clone();
        let swap_count = (slots as usize / 2).max(1);
        for s in 0..swap_count {
            let r0 = s;
            let r1 = slots as usize + s;
            next.held.swap(r0, r1);
        }
        assert_ne!(cur, next, "rebalance must actually move experts");
        if idx == 0 {
            // Direct simultaneous swap (no SPARE_SLOT) -> tests auto-staging in GpuExpertExchanger.
            for s in 0..swap_count as u32 {
                let e0 = cur.held[s as usize];
                let e1 = cur.held[(slots + s) as usize];
                moves.push(ExpertMove {
                    layer,
                    expert: e0,
                    src_rank: 0,
                    src_slot: s,
                    dst_rank: 1,
                    dst_slot: s,
                });
                moves.push(ExpertMove {
                    layer,
                    expert: e1,
                    src_rank: 1,
                    src_slot: s,
                    dst_rank: 0,
                    dst_slot: s,
                });
            }
        } else {
            // Cycle-broken sequence with SPARE_SLOT hosted on rank 0 from `Placement::moves`.
            for m in cur.moves(&next) {
                let decode = |slot: u32| -> (u32, u32) {
                    if slot == SPARE {
                        (0, SPARE_SLOT)
                    } else {
                        (slot / slots, slot % slots)
                    }
                };
                let (src_rank, src_slot) = decode(m.from);
                let (dst_rank, dst_slot) = decode(m.to);
                moves.push(ExpertMove {
                    layer,
                    expert: 0,
                    src_rank,
                    src_slot,
                    dst_rank,
                    dst_slot,
                });
            }
        }
        new_tables.insert(layer, next.table(stride));
    }
    let plan = RebalancePlan {
        comm: REBAL_COMM,
        stage: 0,
        epoch: 1,
        moves,
    };
    (plan, new_tables)
}

fn run_rank(
    rank: u32,
    ckpt: &Path,
    wire_addr: &str,
    rebal_addr: &str,
) -> (Vec<f32>, Vec<f32>, u64) {
    let whole = poem_compiler::catalog::trace_of(MICRO, Dtype::Bf16, Dtype::Bf16, Platform::Cuda);
    let lowered = poem_compiler::expert::lower(whole.clone(), 2, 0).expect("lower EP=2");
    let mut staged = stage_micro(&lowered, ckpt, backend_cuda::World { rank, size: 2 });
    let shape = staged.shell.ep_shape().expect("EP shape");

    let wire_cfg = CommChannelConfig {
        id: WIRE_COMM,
        kind: CommGroupKind::Ep { stage: 0 },
        transport: CommTransportKind::Tcp,
        world_size: 2,
        local_rank: rank,
        peers: vec![PeerEndpoint {
            rank: 1 - rank,
            node_id: "coord".into(),
            address: wire_addr.to_string(),
            device_ordinal: None,
            trunks: Vec::new(),
        }],
        auth: CommAuth::None,
        topology: comm::CommTopology::Star,
        listen_addr: None,
    };
    let (wires, _wire_guard) =
        wire_ipc_bootstrap(&wire_cfg, None, 0, shape.widest).expect("wire_ipc_bootstrap");

    let mut rebal_comm_cfg = CommConfig::default();
    rebal_comm_cfg.channels.push(CommChannelConfig {
        id: REBAL_COMM,
        kind: CommGroupKind::Ep { stage: 0 },
        transport: IPC,
        world_size: 2,
        local_rank: rank,
        peers: vec![PeerEndpoint {
            rank: 1 - rank,
            node_id: "coord".into(),
            address: rebal_addr.to_string(),
            device_ordinal: None,
            trunks: Vec::new(),
        }],
        auth: CommAuth::None,
        topology: comm::CommTopology::Star,
        listen_addr: None,
    });
    let gpu_comm =
        Arc::new(GpuComm::open(&rebal_comm_cfg, None, 0).expect("open the IPC rebalance comm"));

    let ep = EpRank::new(wires, rank, &shape.layers).expect("EpRank::new");
    staged.shell.join_ep(ep).expect("join_ep");
    let mut shell = staged.finish().expect("finish staged EP rank");
    shell.open(0).expect("open lane 0");
    shell.open(1).expect("open lane 1");

    let p = prompt_tokens(37 + 15 * rank as usize, rank + 1);
    let widest = 37 + 15;
    let bucket = shell.bucket_for(widest).expect("bucket");
    let word = whole.facts.word(&Request::new(p.len() as u32, false));

    // 1. Forward BEFORE rebalance.
    shell.at_bucket(bucket);
    let before = shell
        .fire(&[Lane {
            slot: 0,
            word,
            tokens: &p,
        }])
        .expect("EP forward before rebalance")
        .remove(0);

    // 2. Live cross-process GPU expert slot rebalance over CudaIpc send/recv.
    let stream = shell.stream();
    let (layer_specs, planes) = {
        let ep_mut = shell.ep_mut().expect("shell holds EpRank");
        (
            ep_mut.layers().collect::<Vec<_>>(),
            ep_mut.expert_planes_for_comm(),
        )
    };
    assert!(
        !planes.is_empty(),
        "micro MoE must have movable expert planes"
    );
    let max_expert_bytes: usize = planes
        .values()
        .map(|ps| ps.iter().map(|p| p.slot_bytes as usize).sum::<usize>())
        .max()
        .unwrap_or(0);
    let max_slots_per_layer = layer_specs
        .iter()
        .map(|&(_, _, slots, _)| slots as usize)
        .max()
        .unwrap_or(1);
    let spare = Buffer::zeroed(max_expert_bytes * max_slots_per_layer).expect("spare device buf");

    let (plan, new_tables) = build_swap_plan(&layer_specs);
    let exchanger = GpuExpertExchanger::new(
        Arc::clone(&gpu_comm),
        rank,
        stream as usize as u64,
        planes,
        spare.ptr(),
        spare.bytes(),
    );
    let host_syncs_before = shell.live().tallied(engine::live::Tally::HostSync);
    shell
        .ep_mut()
        .expect("shell holds EpRank")
        .apply_rebalance_over_comm(&exchanger, &plan, &new_tables, stream)
        .expect("apply_rebalance_over_comm");
    let rebal_host_syncs = shell
        .live()
        .tallied(engine::live::Tally::HostSync)
        .saturating_sub(host_syncs_before);

    // 3. Forward AFTER rebalance on a fresh KV slot with the exact same prompt.
    shell.at_bucket(bucket);
    let after = shell
        .fire(&[Lane {
            slot: 1,
            word,
            tokens: &p,
        }])
        .expect("EP forward after rebalance")
        .remove(0);

    (before, after, rebal_host_syncs)
}

#[test]
fn ep_rebalance_child_helper() {
    if std::env::var_os("PIE_EP_CHILD").is_none() {
        return;
    }
    let ckpt = PathBuf::from(std::env::var("PIE_EP_CKPT").expect("PIE_EP_CKPT"));
    let wire_addr = std::env::var("PIE_EP_WIRE_ADDR").expect("PIE_EP_WIRE_ADDR");
    let rebal_addr = std::env::var("PIE_EP_REBAL_ADDR").expect("PIE_EP_REBAL_ADDR");

    let (before, after, host_syncs) = run_rank(1, &ckpt, &wire_addr, &rebal_addr);
    let diff = rel_rmse(&before, &after);
    eprintln!(
        "ep_rebalance_ipc_gate rank=1: before_vs_after rel_rmse={diff:.6}, rebal_host_syncs={host_syncs}"
    );
    assert_eq!(
        host_syncs, 0,
        "rank 1 GpuComm rebalance incurred host syncs"
    );
    assert!(
        diff < 1e-4,
        "rank 1 logits changed across live GPU expert slot rebalance: rel_rmse={diff:.6}"
    );
}

#[test]
fn single_gpu_two_process_ep2_moe_cuda_ipc_rebalance_logits_gate() {
    if !crate::common::require_device() {
        return;
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let ckpt = tmp.path().join("qwen3-a3b-micro.zt");
    let whole = poem_compiler::catalog::trace_of(MICRO, Dtype::Bf16, Dtype::Bf16, Platform::Cuda);
    write_micro_checkpoint(&ckpt, &whole);

    // 1. 1-rank MoE oracle for rank 0's prompt at the group's widest bucket.
    let p0 = prompt_tokens(37, 1);
    let widest = 37 + 15;
    let word0 = whole.facts.word(&Request::new(p0.len() as u32, false));
    let want_logits = {
        let staged = stage_micro(&whole, &ckpt, backend_cuda::World::default());
        let mut one = staged.finish().expect("finish 1-rank oracle");
        one.open(0).expect("open oracle lane");
        let bucket = one.bucket_for(widest).expect("oracle bucket");
        one.at_bucket(bucket);
        one.fire(&[Lane {
            slot: 0,
            word: word0,
            tokens: &p0,
        }])
        .expect("oracle forward")
        .remove(0)
    };

    // 2. Bind bootstrap coordinators for cross-process EP IPC wire + CudaIpc rebalance.
    let wire_coord = HostCoordinator::bind_tcp(
        SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        HandshakePolicy::open_loopback(WIRE_COMM, 2),
        None,
    )
    .expect("bind wire bootstrap");
    let wire_addr = comm::format_transport_addr(wire_coord.addr());

    let rebal_coord = HostCoordinator::bind_tcp(
        SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        HandshakePolicy::open_loopback(REBAL_COMM, 2),
        None,
    )
    .expect("bind rebalance bootstrap");
    let rebal_addr = comm::format_transport_addr(rebal_coord.addr());

    // 3. Spawn OS Process B (EP Rank 1) sharing `cuda:0`.
    let exe = std::env::current_exe().expect("current_exe");
    let mut child = Command::new(exe)
        .args(["--exact", "ep_rebalance_child_helper", "--nocapture"])
        .env("PIE_EP_CHILD", "1")
        .env("PIE_EP_CKPT", &ckpt)
        .env("PIE_EP_WIRE_ADDR", &wire_addr)
        .env("PIE_EP_REBAL_ADDR", &rebal_addr)
        .spawn()
        .expect("spawn EP rank 1 OS child");

    // 4. Run OS Process A (EP Rank 0) concurrently with Rank 1.
    let (before, after, host_syncs) = run_rank(0, &ckpt, &wire_addr, &rebal_addr);

    let rmse_before_oracle = rel_rmse(&want_logits, &before);
    let rmse_after_oracle = rel_rmse(&want_logits, &after);
    let rmse_before_after = rel_rmse(&before, &after);
    eprintln!(
        "2-proc 1-GPU EP=2 MoE (qwen35(experts=32,layers=4,size=a3b)) {IPC:?} rebalance: \
         before_vs_oracle={rmse_before_oracle:.6}, after_vs_oracle={rmse_after_oracle:.6}, \
         before_vs_after={rmse_before_after:.6}, rebal_host_syncs={host_syncs}"
    );

    let status = child.wait().expect("wait EP rank 1 child");
    assert!(status.success(), "EP rank 1 child failed: {status}");
    assert_eq!(
        host_syncs, 0,
        "rank 0 GpuComm rebalance incurred host syncs"
    );
    assert!(
        rmse_before_oracle < 2.0e-2,
        "EP=2 before rebalance diverged from 1-rank oracle: {rmse_before_oracle:.6}"
    );
    assert!(
        rmse_after_oracle < 2.0e-2,
        "EP=2 after rebalance diverged from 1-rank oracle: {rmse_after_oracle:.6}"
    );
    assert!(
        rmse_before_after < 1.0e-4,
        "EP=2 logits changed across live GPU expert slot rebalance: {rmse_before_after:.6}"
    );
}
