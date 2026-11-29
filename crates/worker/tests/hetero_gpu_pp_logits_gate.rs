//! Teacher-forced logits `rel_rmse` accuracy gate for heterogeneous GPU PP=2
//! (Stage 0 = CUDA, Stage 1 = Vulkan over live TCP `HostCoordinator`).
//!
//! Why teacher-forced rather than greedy text prefix comparison:
//! CUDA and Vulkan BF16 GEMM/attention rounding differs slightly across layers,
//! so greedy argmax trajectories naturally diverge on near-tie logits. Instead:
//! 1. Run 1-rank CUDA (`P=1`) to generate a fixed reference token trajectory
//!    (prompt + 32 greedy tokens) and record full-vocab `[151936]` `f32` logits
//!    at every step.
//! 2. Teacher-force 1-rank Vulkan (`P=1`) on the exact same token sequence to
//!    measure the native CUDA-vs-Vulkan backend precision baseline (`rel_rmse`).
//! 3. Teacher-force heterogeneous PP=2 (`ShardGroup`: Stage 0 CUDA + Stage 1
//!    Vulkan) on the exact same token sequence, asserting:
//!    - step-wise logits `rel_rmse(cuda_p1, hetero_pp2)` stays within the
//!      native `rel_rmse(cuda_p1, vulkan_p1)` backend precision baseline, and
//!    - BOTH stages execute every serving fire via recorded graphs/bodies
//!      (`unrecorded == 0`, `eager == 0`, `compiled == 0`, `built_in_fire == 0`,
//!      `fires_folds == steps`).

#![cfg(all(feature = "cuda", feature = "vulkan", feature = "net"))]

use std::collections::BTreeMap;
use std::net::{Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};

use comm::{
    CommAuth, CommChannelConfig, CommConfig, CommGroupKind, CommTransportKind, HandshakePolicy,
    HostCoordinator, PeerEndpoint, TransportAddr,
};
use engine::Engine;
use engine::chunk::{ShapeId, SlotRole};
use engine::fire::{FrameSubmission, KvDelta, Lane, Readout, Step};
use engine::load::{Allowance, Budgets, Checkpoint, LoadRequest, Residency};
use engine::wire::{
    CommId, MeshDims, PageKind, ShardCoord, ShardGroupPlan, ShardHandshake, ShardLoadPlan,
    StageAssignment,
};
use poem_compiler::project::{MeshPlan, project_all_stages};
use poem_ir::{Builtin, Platform};
use shard::group::ShardGroup;
use shard::{EngineBackendAdapter, Shard};

const CUDA_ZT: &str =
    "/tmp/pie-bench-home/artifacts/Qwen--Qwen3-0.6B/qwen--qwen3-0-6b.qwen3-0-6b-bf16-kv-bf16.cuda.zt";
const VULKAN_ZT: &str = "/tmp/pie-bench-home-vk/qwen3-0.6b.vulkan.zt";
const DEPLOYMENT: &str = "qwen3-0.6b-bf16-kv-bf16";
const PAGE_SIZE: u32 = 16;
const DECODE_STEPS: usize = 32;

// 24 deterministic Qwen3 prompt tokens ("Explain how a GPU pipeline executes layers...").
const PROMPT_TOKENS: [u32; 24] = [
    151644, 872, 198, 840, 20772, 1246, 264, 15971, 15897, 36000, 12951, 3941, 14635, 304, 2326,
    2805, 22994, 13, 151645, 198, 151644, 77091, 198, 32313,
];

fn rel_rmse(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "logits vocab length mismatch");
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

fn load_req(platform: Platform, ckpt: &Path) -> LoadRequest {
    let trace = poem_compiler::catalog::deployment(DEPLOYMENT)
        .expect("qwen3-0.6b deployment in catalog")
        .trace(platform);
    LoadRequest {
        trace,
        checkpoint: Checkpoint::Path(ckpt.to_path_buf()),
        budgets: budgets(),
        residency: residency(),
        ordinal: 0,
        frames_in_flight: 2,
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

fn open_vulkan(cache_dir: &Path) -> Box<dyn Engine> {
    let pipe_cache = cache_dir.join("vk-pipelines.bin");
    let profiles = cache_dir.join("profiles");
    let boot = format!(
        "[vulkan]\ndevice_index = 0\nvalidation = false\npipeline_cache = {}\nprofiles = {}\nmeasure = false\n",
        toml::Value::String(pipe_cache.display().to_string()),
        toml::Value::String(profiles.display().to_string()),
    );
    Box::new(
        engine_vulkan::open(boot.as_bytes(), runtime::engine::load::contract_for)
            .expect("open engine_vulkan"),
    )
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
    assert!(
        !stated.eager.contains(&shape.id),
        "step {comp} matched eager rung {}",
        shape.id
    );
    step.shape = Some(shape);
    step
}

type SequenceOutput = (Vec<u32>, Vec<Vec<f32>>, Vec<(String, u64)>);

fn run_solo_sequence(
    backend: Box<dyn Engine>,
    req: LoadRequest,
    teacher_tokens: Option<&[u32]>,
) -> SequenceOutput {
    let mut shard = Shard::local(Box::new(EngineBackendAdapter::from_box(backend)));
    let loaded = shard.load(req).expect("load solo shard");
    let stated = loaded.caps.steps.clone();
    let decode_word = single_token_word(&loaded.caps.facts);
    let kv_shape = kv_shape_id(&loaded);

    let total_tokens = PROMPT_TOKENS.len() + DECODE_STEPS;
    let num_pages = (total_tokens as u32).div_ceil(PAGE_SIZE);
    let pages: Vec<u32> = (0..num_pages).collect();
    shard
        .vm_memory()
        .expect("solo GPU shard exposes VmMemory")
        .alloc_pages(PageKind::Kv, &pages)
        .expect("alloc logical kv pages");

    let mut generated = Vec::with_capacity(DECODE_STEPS);
    let mut all_logits = Vec::with_capacity(DECODE_STEPS + 1);

    // Prefill step
    let prefill_pages_len = (PROMPT_TOKENS.len() as u32).div_ceil(PAGE_SIZE) as usize;
    let prefill_step = make_step(
        kv_shape,
        &PROMPT_TOKENS,
        0,
        &pages[..prefill_pages_len],
        0,
        &stated,
    );
    let mut ticket = shard
        .submit(&FrameSubmission {
            steps: vec![prefill_step],
        })
        .expect("submit prefill");
    shard.settle_frame(&mut ticket).expect("settle prefill");
    let logits = ticket.steps[0].readouts[0].values.clone();
    let mut next_tok = teacher_tokens.map_or_else(|| argmax(&logits), |t| t[0]);
    generated.push(next_tok);
    all_logits.push(logits);

    // Decode steps
    for step_idx in 0..DECODE_STEPS {
        let pos = (PROMPT_TOKENS.len() + step_idx) as u32;
        let used_pages = (pos + 1).div_ceil(PAGE_SIZE) as usize;
        let decode_step = make_step(
            kv_shape,
            &[next_tok],
            pos,
            &pages[..used_pages],
            decode_word,
            &stated,
        );
        let mut ticket = shard
            .submit(&FrameSubmission {
                steps: vec![decode_step],
            })
            .expect("submit decode");
        shard.settle_frame(&mut ticket).expect("settle decode");
        let logits = ticket.steps[0].readouts[0].values.clone();
        if step_idx + 1 < DECODE_STEPS {
            next_tok = teacher_tokens.map_or_else(|| argmax(&logits), |t| t[step_idx + 1]);
            generated.push(next_tok);
        }
        all_logits.push(logits);
    }

    let tallies = shard.live().snapshot();
    (generated, all_logits, tallies)
}

#[test]
fn hetero_gpu_pp2_teacher_forced_logits_rel_rmse_gate() {
    let cuda_zt = PathBuf::from(CUDA_ZT);
    let vulkan_zt = PathBuf::from(VULKAN_ZT);
    if !cuda_zt.exists() || !vulkan_zt.exists() {
        eprintln!(
            "skipping hetero_gpu_pp2_teacher_forced_logits_rel_rmse_gate: missing cached .zt artifacts"
        );
        return;
    }

    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. 1-rank CUDA oracle: generate fixed reference trajectory + full-vocab logits.
    let cuda_dir = tmp.path().join("cuda-solo");
    std::fs::create_dir_all(&cuda_dir).unwrap();
    let (ref_tokens, cuda_logits, cuda_tallies) = run_solo_sequence(
        open_cuda(&cuda_dir),
        load_req(Platform::Cuda, &cuda_zt),
        None,
    );
    assert_eq!(ref_tokens.len(), DECODE_STEPS);
    assert_eq!(cuda_logits.len(), DECODE_STEPS + 1);
    eprintln!("cuda_p1 tallies: {cuda_tallies:?}");

    // 2. 1-rank Vulkan baseline: teacher-forced on CUDA's exact reference token sequence.
    let vk_dir = tmp.path().join("vk-solo");
    std::fs::create_dir_all(&vk_dir).unwrap();
    let (_, vk_logits, vk_tallies) = run_solo_sequence(
        open_vulkan(&vk_dir),
        load_req(Platform::Vulkan, &vulkan_zt),
        Some(&ref_tokens),
    );
    eprintln!("vulkan_p1 tallies: {vk_tallies:?}");

    // 3. Heterogeneous PP=2 (`ShardGroup`: Stage 0 CUDA + Stage 1 Vulkan over TCP HostCoordinator).
    let pp_cuda_dir = tmp.path().join("pp-cuda");
    let pp_vk_dir = tmp.path().join("pp-vk");
    std::fs::create_dir_all(&pp_cuda_dir).unwrap();
    std::fs::create_dir_all(&pp_vk_dir).unwrap();

    let token = "hetero-logits-gate-secret".to_string();
    let edge_policy =
        HandshakePolicy::open_loopback(CommId(100), 2).with_shared_secret("shard-auth", token.clone());
    let edge_coord =
        HostCoordinator::bind_tcp(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)), edge_policy, None)
            .expect("bind TCP edge coordinator");
    let TransportAddr::Tcp(edge_addr) = edge_coord.addr() else {
        unreachable!();
    };

    let mesh_plan = MeshPlan::new(2, 1, 1);
    let cuda_base = load_req(Platform::Cuda, &cuda_zt);
    let vk_base = load_req(Platform::Vulkan, &vulkan_zt);
    let cuda_proj = project_all_stages(&cuda_base.trace, &mesh_plan).expect("project cuda pp=2");
    let vk_proj = project_all_stages(&vk_base.trace, &mesh_plan).expect("project vulkan pp=2");
    let s0 = cuda_proj
        .iter()
        .find(|p| p.stage.pp_stage == 0)
        .expect("cuda stage 0");
    let s1 = vk_proj
        .iter()
        .find(|p| p.stage.pp_stage == 1)
        .expect("vulkan stage 1");

    let mut req0 = cuda_base;
    req0.trace = s0.trace.clone();
    let mut req1 = vk_base;
    req1.trace = s1.trace.clone();

    let mut comm0 = CommConfig::default();
    comm0.channels.push(CommChannelConfig {
        id: CommId(100),
        kind: CommGroupKind::PpEdge {
            src_stage: 0,
            dst_stage: 1,
        },
        transport: CommTransportKind::Tcp,
        world_size: 2,
        local_rank: 0,
        peers: vec![PeerEndpoint {
            rank: 1,
            node_id: "coord".into(),
            address: edge_addr.to_string(),
            device_ordinal: None,
        }],
        auth: CommAuth::SharedSecret {
            token_id: "shard-auth".into(),
        },
    });
    let mut comm1 = CommConfig::default();
    comm1.channels.push(CommChannelConfig {
        id: CommId(100),
        kind: CommGroupKind::PpEdge {
            src_stage: 0,
            dst_stage: 1,
        },
        transport: CommTransportKind::Tcp,
        world_size: 2,
        local_rank: 1,
        peers: vec![PeerEndpoint {
            rank: 0,
            node_id: "coord".into(),
            address: edge_addr.to_string(),
            device_ordinal: None,
        }],
        auth: CommAuth::SharedSecret {
            token_id: "shard-auth".into(),
        },
    });

    let mut shard_plans = BTreeMap::new();
    shard_plans.insert(
        0,
        ShardLoadPlan {
            handshake: ShardHandshake::default(),
            coord: ShardCoord {
                dp_rank: 0,
                ep_rank: 0,
                ep_size: 1,
                pp_stage: 0,
                pp_size: 2,
                tp_rank: 0,
                tp_size: 1,
            },
            request: req0,
            comm: comm0,
            global_analysis: None,
        },
    );
    shard_plans.insert(
        1,
        ShardLoadPlan {
            handshake: ShardHandshake::default(),
            coord: ShardCoord {
                dp_rank: 0,
                ep_rank: 0,
                ep_size: 1,
                pp_stage: 1,
                pp_size: 2,
                tp_rank: 0,
                tp_size: 1,
            },
            request: req1,
            comm: comm1,
            global_analysis: None,
        },
    );

    let mut shards = BTreeMap::new();
    shards.insert(
        0,
        Shard::local(Box::new(
            EngineBackendAdapter::from_box(open_cuda(&pp_cuda_dir))
                .with_auth_token(token.clone()),
        )),
    );
    shards.insert(
        1,
        Shard::local(Box::new(
            EngineBackendAdapter::from_box(open_vulkan(&pp_vk_dir))
                .with_auth_token(token),
        )),
    );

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

    let mut group = ShardGroup::open(&plan, shard_plans, shards).expect("open hetero ShardGroup");
    group.attach_comm_coordinators(vec![edge_coord]);
    let loaded = group.loaded().expect("group loaded");
    let stated = loaded.caps.steps.clone();
    let decode_word = single_token_word(&loaded.caps.facts);
    let kv_shape = kv_shape_id(&loaded);

    let total_tokens = PROMPT_TOKENS.len() + DECODE_STEPS;
    let num_pages = (total_tokens as u32).div_ceil(PAGE_SIZE);
    let pages: Vec<u32> = (0..num_pages).collect();
    group
        .alloc_pages(PageKind::Kv, &pages)
        .expect("alloc pages across hetero PP=2");

    let mut pp_logits = Vec::with_capacity(DECODE_STEPS + 1);
    let prefill_pages_len = (PROMPT_TOKENS.len() as u32).div_ceil(PAGE_SIZE) as usize;
    let prefill_step = make_step(
        kv_shape,
        &PROMPT_TOKENS,
        0,
        &pages[..prefill_pages_len],
        0,
        &stated,
    );
    let mut ticket = group
        .submit(&FrameSubmission {
            steps: vec![prefill_step],
        })
        .expect("hetero submit prefill");
    <_ as Engine>::settle_frame(&mut group, &mut ticket).expect("hetero settle prefill");
    pp_logits.push(ticket.steps[0].readouts[0].values.clone());

    for (step_idx, &tok) in ref_tokens.iter().enumerate() {
        let pos = (PROMPT_TOKENS.len() + step_idx) as u32;
        let used_pages = (pos + 1).div_ceil(PAGE_SIZE) as usize;
        let decode_step = make_step(
            kv_shape,
            &[tok],
            pos,
            &pages[..used_pages],
            decode_word,
            &stated,
        );
        let mut ticket = group
            .submit(&FrameSubmission {
                steps: vec![decode_step],
            })
            .expect("hetero submit decode");
        <_ as Engine>::settle_frame(&mut group, &mut ticket).expect("hetero settle decode");
        pp_logits.push(ticket.steps[0].readouts[0].values.clone());
    }

    // Verify per-stage live serving tallies: 100% recorded (0 eager, 0 unrecorded, 0 compiled).
    let per_stage = group.per_shard_live().expect("query per_shard_live");
    assert_eq!(per_stage.len(), 2);
    for (shard_id, (kind, tallies)) in &per_stage {
        let get = |name: &str| {
            tallies
                .iter()
                .find(|(k, _)| k == name)
                .map_or(0, |(_, v)| *v)
        };
        eprintln!(
            "hetero_logits shard={shard_id} ({kind}): unrecorded={} eager={} compiled={} built_in_fire={} fires_folds={}",
            get("unrecorded"),
            get("eager"),
            get("compiled"),
            get("built_in_fire"),
            get("fires_folds"),
        );
        assert_eq!(get("unrecorded"), 0, "shard {shard_id} ({kind}) had unrecorded fires");
        assert_eq!(get("eager"), 0, "shard {shard_id} ({kind}) had eager fires");
        assert_eq!(get("compiled"), 0, "shard {shard_id} ({kind}) compiled during serving");
        assert_eq!(get("built_in_fire"), 0, "shard {shard_id} ({kind}) built kernels during serving");
        assert_eq!(
            get("fires_folds"),
            (DECODE_STEPS + 1) as u64,
            "shard {shard_id} ({kind}) expected {} recorded fires",
            DECODE_STEPS + 1
        );
    }

    // Step-by-step teacher-forced logits `rel_rmse` comparison.
    let mut base_rmses = Vec::with_capacity(DECODE_STEPS + 1);
    let mut pp_rmses = Vec::with_capacity(DECODE_STEPS + 1);
    let mut vk_pp_rmses = Vec::with_capacity(DECODE_STEPS + 1);
    for step in 0..=DECODE_STEPS {
        base_rmses.push(rel_rmse(&cuda_logits[step], &vk_logits[step]));
        pp_rmses.push(rel_rmse(&cuda_logits[step], &pp_logits[step]));
        vk_pp_rmses.push(rel_rmse(&vk_logits[step], &pp_logits[step]));
    }
    let stats = |xs: &[f64]| -> (f64, f64) {
        let max = xs.iter().copied().fold(0.0f64, f64::max);
        let mean = xs.iter().sum::<f64>() / xs.len() as f64;
        (mean, max)
    };
    let (base_mean, base_max) = stats(&base_rmses);
    let (pp_mean, pp_max) = stats(&pp_rmses);
    let (vk_pp_mean, vk_pp_max) = stats(&vk_pp_rmses);
    eprintln!(
        "teacher-forced logits rel_rmse over {} steps:\n  \
         baseline (CUDA P=1 vs Vulkan P=1):       mean={base_mean:.6}, max={base_max:.6}\n  \
         hetero   (CUDA P=1 vs CUDA0+Vulkan1 PP2): mean={pp_mean:.6}, max={pp_max:.6}\n  \
         cross    (Vulkan P=1 vs CUDA0+Vulkan1):   mean={vk_pp_mean:.6}, max={vk_pp_max:.6}",
        DECODE_STEPS + 1
    );

    let max_bound = (base_max * 1.5).max(1.5e-2);
    let mean_bound = (base_mean * 1.5).max(1.0e-2);
    assert!(
        pp_max <= max_bound && pp_mean <= mean_bound,
        "hetero CUDA0+Vulkan1 PP2 teacher-forced logits rel_rmse exceeded CUDA-vs-Vulkan baseline: \
         hetero=(mean={pp_mean:.6}, max={pp_max:.6}) vs baseline=(mean={base_mean:.6}, max={base_max:.6}), \
         bounds=(mean<={mean_bound:.6}, max<={max_bound:.6})"
    );
}
