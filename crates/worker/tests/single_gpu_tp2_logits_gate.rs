//! Teacher-forced logits `rel_rmse` gate for 1-GPU multi-rank CUDA `TP=2`
//! over `comm` UDS+SHM (`CommTransportKind::Shm`).
//!
//! Compares full-vocab `[151936]` `f32` logits step-by-step over 33 steps on
//! `Qwen3-0.6B` between 1-rank CUDA (`T=1`) and 2-rank CUDA (`TP=2`) sharing
//! `cuda:0` via `comm::HostCoordinator::bind_uds` (`CommId::DEFAULT_TP`),
//! asserting tolerance (`rel_rmse`) and 100% recorded CUDA graph execution
//! (`unrecorded=0, eager=0, compiled=0, built_in_fire=0, fires_folds=33`) on
//! both TP ranks.

#![cfg(all(feature = "cuda", feature = "net", unix))]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use comm::{
    CommAuth, CommChannelConfig, CommConfig, CommGroupKind, CommTransportKind, HandshakePolicy,
    HostCoordinator, PeerEndpoint,
};
use engine::Engine;
use engine::chunk::{ShapeId, SlotRole};
use engine::fire::{FrameSubmission, KvDelta, Lane, Readout, Step};
use engine::load::{Allowance, Budgets, Checkpoint, LoadRequest, Residency};
use engine::wire::{
    CommId, MeshDims, PageKind, ShardCoord, ShardGroupPlan, ShardHandshake, ShardLoadPlan,
    StageAssignment,
};
use poem_ir::{Builtin, Platform};
use shard::group::ShardGroup;
use shard::{EngineBackendAdapter, Shard};

const CUDA_ZT: &str =
    "/tmp/pie-bench-home/artifacts/Qwen--Qwen3-0.6B/qwen--qwen3-0-6b.qwen3-0-6b-bf16-kv-bf16.cuda.zt";
const DEPLOYMENT_T1: &str = "qwen3-0.6b-bf16-kv-bf16";
const DEPLOYMENT_TP2: &str = "qwen3-0.6b-bf16-kv-bf16-tp2";
const PAGE_SIZE: u32 = 16;
const DECODE_STEPS: usize = 32;

const PROMPT_TOKENS: [u32; 24] = [
    151644, 872, 198, 840, 20772, 1246, 264, 15971, 15897, 36000, 12951, 3941, 14635, 304, 2326,
    2805, 22994, 13, 151645, 198, 151644, 77091, 198, 32313,
];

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

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx as u32)
}

fn budgets() -> Budgets {
    Budgets {
        max_lanes: 64,
        max_tokens: 512,
        buckets: Vec::new(),
        max_adapters: 0,
        page_size: PAGE_SIZE,
        max_context: 1024,
        context_declared: false,
        slots: 0,
        max_patches: None,
        max_images: None,
        max_voxels: None,
        max_clips: None,
    }
}

fn residency() -> Residency {
    Residency {
        device: Allowance {
            budget: Some(6u64 << 30),
        },
        disk_kv_budget: Some(0),
        ..Default::default()
    }
}

fn load_req(ckpt: &Path, deployment: &str) -> LoadRequest {
    let trace = poem_compiler::catalog::deployment(deployment)
        .unwrap_or_else(|| panic!("{deployment} deployment in catalog"))
        .trace(Platform::Cuda);
    LoadRequest {
        trace,
        checkpoint: Checkpoint::Path(ckpt.to_path_buf()),
        budgets: budgets(),
        residency: residency(),
        ordinal: 0,
        frames_in_flight: 1,
        steps: engine::StepRules::default(),
    }
}

fn open_cuda(cache_dir: &Path) -> Box<dyn Engine> {
    let knobs = engine_cuda::Knobs {
        measuring: engine::rates::Measuring::Skip,
        ..Default::default()
    };
    let boot = engine_cuda::DeviceBoot {
        ordinal: 0,
        world: engine_cuda::World::default(),
        comm: None,
        knobs,
        cache_dir: Some(cache_dir.to_path_buf()),
    };
    Box::new(engine_cuda::open(boot, runtime::engine::load::contract_for).expect("open engine_cuda"))
}

fn single_token_word(facts: &poem_ir::Facts) -> u64 {
    facts
        .table
        .iter()
        .position(|f| *f == poem_ir::Fact::Builtin(Builtin::SingleToken))
        .map_or(0, |bit| 1u64 << bit)
}

fn kv_shape_id(loaded: &engine::load::Loaded) -> ShapeId {
    loaded
        .caps
        .chunks
        .shapes
        .iter()
        .find(|s| s.role == SlotRole::State)
        .expect("state shape in loaded caps")
        .id
}

fn make_step(
    kv_shape: ShapeId,
    tokens: &[u32],
    pos_start: u32,
    pages: &[u32],
    word: u64,
    stated: &engine::StatedSteps,
) -> Step {
    let n = tokens.len() as u32;
    let positions: Vec<u32> = (pos_start..pos_start + n).collect();
    let lane = Lane {
        slot: 0,
        tokens: tokens.to_vec(),
        positions,
        kv: KvDelta {
            held: pos_start,
            folded: pos_start,
            write_end: pos_start + n,
            readable: pos_start,
            set: 0,
        },
        readout: Readout::Last,
        tables: vec![(kv_shape, pages.to_vec())],
        word,
        ..Lane::default()
    };
    let mut step = Step {
        lanes: vec![lane],
        ..Step::default()
    };
    let comp = engine::StepComposition::of(&step.lanes);
    let shape = stated
        .shapes
        .fire_shape(&comp)
        .unwrap_or_else(|e| panic!("no recorded rung for step {comp}: {e}"));
    assert!(!stated.eager.contains(&shape.id));
    step.shape = Some(shape);
    step
}

#[test]
fn single_gpu_cuda_tp2_uds_shm_teacher_forced_logits_gate() {
    let cuda_zt = PathBuf::from(CUDA_ZT);
    if !cuda_zt.exists() {
        eprintln!("skipping single_gpu_cuda_tp2_uds_shm_teacher_forced_logits_gate: missing {CUDA_ZT}");
        return;
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let shared_cache = tmp.path().join("cuda-cache");
    std::fs::create_dir_all(&shared_cache).unwrap();

    // 1. 1-rank CUDA oracle on `cuda:0`.
    let (ref_tokens, ref_logits) = {
        let mut shard = Shard::local(Box::new(EngineBackendAdapter::from_box(open_cuda(&shared_cache))));
        let loaded = shard
            .load(load_req(&cuda_zt, DEPLOYMENT_T1))
            .expect("load 1-rank cuda");
        let stated = loaded.caps.steps.clone();
        let decode_word = single_token_word(&loaded.caps.facts);
        let kv_shape = kv_shape_id(&loaded);
        let total_tokens = PROMPT_TOKENS.len() + DECODE_STEPS;
        let num_pages = (total_tokens as u32).div_ceil(PAGE_SIZE);
        let pages: Vec<u32> = (0..num_pages).collect();
        shard
            .vm_memory()
            .unwrap()
            .alloc_pages(PageKind::Kv, &pages)
            .unwrap();

        let mut generated = Vec::with_capacity(DECODE_STEPS);
        let mut out = Vec::with_capacity(DECODE_STEPS + 1);
        let prefill_pages = (PROMPT_TOKENS.len() as u32).div_ceil(PAGE_SIZE) as usize;
        let mut ticket = shard
            .submit(&FrameSubmission {
                steps: vec![make_step(
                    kv_shape,
                    &PROMPT_TOKENS,
                    0,
                    &pages[..prefill_pages],
                    0,
                    &stated,
                )],
            })
            .unwrap();
        shard.settle_frame(&mut ticket).unwrap();
        let l = ticket.steps[0].readouts[0].values.clone();
        let mut next = argmax(&l);
        generated.push(next);
        out.push(l);

        for step_idx in 0..DECODE_STEPS {
            let pos = (PROMPT_TOKENS.len() + step_idx) as u32;
            let used = (pos + 1).div_ceil(PAGE_SIZE) as usize;
            let mut ticket = shard
                .submit(&FrameSubmission {
                    steps: vec![make_step(
                        kv_shape,
                        &[next],
                        pos,
                        &pages[..used],
                        decode_word,
                        &stated,
                    )],
                })
                .unwrap();
            shard.settle_frame(&mut ticket).unwrap();
            let l = ticket.steps[0].readouts[0].values.clone();
            if step_idx + 1 < DECODE_STEPS {
                next = argmax(&l);
                generated.push(next);
            }
            out.push(l);
        }
        (generated, out)
    };

    // 2. 2-rank CUDA `TP=2` sharing `cuda:0` via UDS+SHM `HostCoordinator` (`CommId::DEFAULT_TP`).
    let token = "single-gpu-tp2-uds-shm-logits-secret".to_string();
    let sock_path = tmp.path().join("tp.sock");
    let shm_dir = tmp.path().join("shm");
    let policy = HandshakePolicy::open_loopback(CommId::DEFAULT_TP, 2)
        .with_shared_secret("shard-auth", token.clone());
    let tp_coord =
        HostCoordinator::bind_uds(&sock_path, Some(shm_dir), policy, None).expect("bind UDS+SHM");
    let tp_addr = comm::format_transport_addr(tp_coord.addr());

    let base_req = load_req(&cuda_zt, DEPLOYMENT_TP2);
    let layer_count = poem_ir::GlobalAnalysis::from_trace(&base_req.trace)
        .map_or(0, |ga| ga.decoder_layers);

    let mut shard_plans = BTreeMap::new();
    let mut shards = BTreeMap::new();
    for rank in 0u32..2 {
        let rdir = tmp.path().join(format!("tp-r{rank}"));
        std::fs::create_dir_all(&rdir).unwrap();
        let mut comm_cfg = CommConfig::default();
        comm_cfg.channels.push(CommChannelConfig {
            id: CommId::DEFAULT_TP,
            kind: CommGroupKind::Tp,
            transport: CommTransportKind::Shm,
            world_size: 2,
            local_rank: rank,
            peers: vec![PeerEndpoint {
                rank: 1 - rank,
                node_id: "coord".into(),
                address: tp_addr.clone(),
                device_ordinal: None,
            }],
            auth: CommAuth::SharedSecret {
                token_id: "shard-auth".into(),
            },
        });
        shard_plans.insert(
            rank,
            ShardLoadPlan {
                handshake: ShardHandshake::default(),
                coord: ShardCoord {
                    dp_rank: 0,
                    ep_rank: 0,
                    ep_size: 1,
                    pp_stage: 0,
                    pp_size: 1,
                    tp_rank: rank,
                    tp_size: 2,
                },
                request: base_req.clone(),
                comm: comm_cfg,
                global_analysis: None,
            },
        );
        shards.insert(
            rank,
            Shard::local(Box::new(
                EngineBackendAdapter::from_box(open_cuda(&shared_cache))
                    .with_auth_token(token.clone()),
            )),
        );
    }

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
            layer_end: layer_count,
            shard_ids: vec![0, 1],
            backend_kind: "cuda".into(),
        }],
        wave_depth: 1,
        comm: CommConfig::default(),
    };

    let mut group = ShardGroup::open(&plan, shard_plans, shards).expect("open TP=2 ShardGroup");
    group.attach_comm_coordinators(vec![tp_coord]);
    let loaded = group.loaded().expect("TP=2 loaded");
    let stated = loaded.caps.steps.clone();
    let decode_word = single_token_word(&loaded.caps.facts);
    let kv_shape = kv_shape_id(&loaded);

    let total_tokens = PROMPT_TOKENS.len() + DECODE_STEPS;
    let num_pages = (total_tokens as u32).div_ceil(PAGE_SIZE);
    let pages: Vec<u32> = (0..num_pages).collect();
    group.alloc_pages(PageKind::Kv, &pages).unwrap();

    let mut tp_logits = Vec::with_capacity(DECODE_STEPS + 1);
    let prefill_pages = (PROMPT_TOKENS.len() as u32).div_ceil(PAGE_SIZE) as usize;
    let mut ticket = group
        .submit(&FrameSubmission {
            steps: vec![make_step(
                kv_shape,
                &PROMPT_TOKENS,
                0,
                &pages[..prefill_pages],
                0,
                &stated,
            )],
        })
        .unwrap();
    <_ as Engine>::settle_frame(&mut group, &mut ticket).unwrap();
    tp_logits.push(ticket.steps[0].readouts[0].values.clone());

    for (step_idx, &tok) in ref_tokens.iter().enumerate() {
        let pos = (PROMPT_TOKENS.len() + step_idx) as u32;
        let used = (pos + 1).div_ceil(PAGE_SIZE) as usize;
        let mut ticket = group
            .submit(&FrameSubmission {
                steps: vec![make_step(
                    kv_shape,
                    &[tok],
                    pos,
                    &pages[..used],
                    decode_word,
                    &stated,
                )],
            })
            .unwrap();
        <_ as Engine>::settle_frame(&mut group, &mut ticket).unwrap();
        tp_logits.push(ticket.steps[0].readouts[0].values.clone());
    }

    let per_rank = group.per_shard_live().expect("per_shard_live");
    for (rank, (kind, tallies)) in &per_rank {
        let get = |name: &str| {
            tallies
                .iter()
                .find(|(k, _)| k == name)
                .map_or(0, |(_, v)| *v)
        };
        eprintln!(
            "single_gpu_tp2_logits rank={rank} ({kind}): unrecorded={} eager={} compiled={} built_in_fire={} fires_folds={}",
            get("unrecorded"),
            get("eager"),
            get("compiled"),
            get("built_in_fire"),
            get("fires_folds"),
        );
        assert_eq!(get("unrecorded"), 0);
        assert_eq!(get("eager"), 0);
        assert_eq!(get("compiled"), 0);
        assert_eq!(get("built_in_fire"), 0);
        assert_eq!(get("fires_folds"), (DECODE_STEPS + 1) as u64);
    }

    let rmses: Vec<f64> = (0..=DECODE_STEPS)
        .map(|s| rel_rmse(&ref_logits[s], &tp_logits[s]))
        .collect();
    let max_rmse = rmses.iter().copied().fold(0.0f64, f64::max);
    let mean_rmse = rmses.iter().sum::<f64>() / rmses.len() as f64;
    let argmax_matches = (0..=DECODE_STEPS)
        .filter(|&s| argmax(&ref_logits[s]) == argmax(&tp_logits[s]))
        .count();
    eprintln!(
        "1-GPU CUDA TP=2 (UDS+SHM) vs T=1 over {} steps: mean_rel_rmse={mean_rmse:.6}, max_rel_rmse={max_rmse:.6}, argmax_match={argmax_matches}/{}",
        DECODE_STEPS + 1,
        DECODE_STEPS + 1
    );
    // 28-layer BF16 split-K AllReduce precision bound (aligned with cross-backend BF16 baseline).
    assert!(
        max_rmse < 3.5e-2 && mean_rmse < 2.0e-2 && argmax_matches >= 30,
        "1-GPU CUDA TP=2 logits rel_rmse exceeded tolerance: mean={mean_rmse:.6}, max={max_rmse:.6}, argmax={argmax_matches}/{}",
        DECODE_STEPS + 1
    );
}
