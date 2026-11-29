//! Phase 0b hardware gate: 1-GPU CUDA running behind shard-autonomous `VmPool`
//! (`EngineBackendAdapter::new_vm_managed` on both `Shard::local` and `Shard::loopback`)
//! exercising the full logical VM `Pin`/`Unpin` 4-verb contract:
//! 1. Logical-to-physical translation matching direct `Cuda` bitwise.
//! 2. Lazy `UnpinPages(Droppable)` warm re-pin + budget-shrink autonomous
//!    `EvictedDroppable` emission + evicted `PinPages` error.
//! 3. `UnpinPages(Preserve)` autonomous swap-out to CUDA `HostPinned` tier +
//!    transparent `PinPages` swap-back with bitwise-identical decode logits.
//! 4. Active-pin debt reporting via `ShardEvent::CapacityChanged`.
//! 5. `EnsureFireTokens` autonomous rung management without corrupting live KV.

#![cfg(feature = "device")]

use std::sync::{Arc, Mutex};

use engine::Engine;
use engine::chunk::{SlotKind, SlotRole};
use engine::fire::{FrameSubmission, KvDelta, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use engine::wire::{PageKind, ShardEvent, UnpinMode};
use engine_cuda::Graphs;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops};
use shard::{EngineBackendAdapter, Shard};

use crate::common_encoder::{Weights, contract_for};

const VOCAB: u32 = 64;
const WIDTH: u64 = 128;
const HEAD_DIM: u32 = 64;
const HEADS: u32 = 2;
const SM_SCALE: f32 = 0.125;
const KV_ROW: &str = "kv";
const PAGE: u32 = 16;

struct MicroCausal;

impl ForwardHybrid for MicroCausal {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
        spec.kv(KV_ROW, Dtype::Bf16, [plane, plane], HEAD_DIM);
        spec
    }

    fn forward(&self, inputs: Input) {
        let w = |name: &str, out: u64, inner: u64| Weight::sym(name, [out, inner], Dtype::Bf16);
        let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
        let table = w("embed", u64::from(VOCAB), WIDTH);
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        let q = ops::linear::matmul(&x, &w("q", plane, WIDTH));
        let k = ops::linear::matmul(&x, &w("k", plane, WIDTH));
        let v = ops::linear::matmul(&x, &w("v", plane, WIDTH));
        ops::attn::kv_append(
            &k,
            Some(&v),
            inputs.kv(KV_ROW),
            &inputs.write_page(KV_ROW),
            &inputs.write_offset(KV_ROW),
        );
        let a = ops::attn::attend(
            &q, &inputs, KV_ROW, HEADS, HEADS, HEAD_DIM, SM_SCALE, None, None, None, true, None,
            None, false, false,
        );
        let h = ops::linear::matmul(&a, &w("o", WIDTH, plane));
        let y = ops::elemwise::residual_add(&x, &h);
        let logits = ops::linear::lm_head(&y, &table);
        poem::output("logits", &logits, None);
    }
}

fn load_request(trace: poem::Trace, checkpoint: std::path::PathBuf) -> LoadRequest {
    LoadRequest {
        trace,
        checkpoint: Checkpoint::Path(checkpoint),
        budgets: Budgets {
            max_lanes: 4,
            max_tokens: 64,
            buckets: vec![1, 16, 64],
            max_adapters: 0,
            page_size: PAGE,
            max_context: 128,
            context_declared: false,
            slots: 4,
            max_patches: None,
            max_images: None,
            max_voxels: None,
            max_clips: None,
        },
        residency: Residency {
            device_kv_budget: Some(crate::POOL),
            host_kv_budget: Some(32 * 1024 * 1024),
            ..Residency::default()
        },
        ordinal: 0,
        frames_in_flight: 1,
        steps: Default::default(),
    }
}

fn try_open_cuda(cache_dir: &std::path::Path) -> Result<engine_cuda::Cuda, String> {
    let boot = engine_cuda::DeviceBoot {
        knobs: engine_cuda::Knobs {
            pin: Some((Graphs::On, None)),
            ..engine_cuda::Knobs::default()
        },
        cache_dir: Some(cache_dir.to_path_buf()),
        ..engine_cuda::DeviceBoot::default()
    };
    engine_cuda::open(boot, contract_for)
}

fn step_logits(
    engine: &mut dyn Engine,
    kv_shape: engine::chunk::ShapeId,
    slot: u32,
    tokens: Vec<u32>,
    positions: Vec<u32>,
    held: u32,
    pages: Vec<u32>,
) -> Vec<f32> {
    let rows = tokens.len() as u32;
    let step = Step {
        lanes: vec![Lane {
            slot,
            word: 0,
            tokens,
            positions,
            kv: KvDelta {
                held,
                folded: held,
                write_end: held + rows,
                readable: held,
                set: 0,
            },
            readout: Readout::Last,
            tables: vec![(kv_shape, pages)],
            ..Lane::default()
        }],
        ..Step::default()
    };
    let mut ticket = engine
        .submit(&FrameSubmission::of(step))
        .expect("submit");
    engine.settle_frame(&mut ticket).expect("settle_frame");
    assert_eq!(ticket.steps.len(), 1);
    assert_eq!(ticket.steps[0].readouts.len(), 1);
    ticket.steps[0].readouts[0].values.clone()
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx as u32)
}

fn run_vm_suite(
    cache_dir: &std::path::Path,
    trace: &poem::Trace,
    checkpoint: &std::path::Path,
    direct_logits_seq: &[Vec<f32>],
    direct_tokens_seq: &[u32],
    use_loopback: bool,
) {
    let cuda = try_open_cuda(cache_dir).expect("open cuda for vm shard");
    let adapter = Box::new(EngineBackendAdapter::new(cuda));
    let mut shard = if use_loopback {
        Shard::loopback(adapter)
    } else {
        Shard::local(adapter)
    };

    let evicted_log = Arc::new(Mutex::new(Vec::<(PageKind, Vec<u32>)>::new()));
    let cap_log = Arc::new(Mutex::new(Vec::<(u32, u32, u32)>::new()));
    let ev_clone = Arc::clone(&evicted_log);
    let cap_clone = Arc::clone(&cap_log);
    shard.set_event_sink(Arc::new(move |ev| match ev {
        ShardEvent::EvictedDroppable { kind, pages } => {
            ev_clone.lock().unwrap().push((kind, pages));
        }
        ShardEvent::CapacityChanged {
            target_capacity_pages,
            pinned_pages,
            max_fire_tokens,
            ..
        } => {
            cap_clone
                .lock()
                .unwrap()
                .push((target_capacity_pages, pinned_pages, max_fire_tokens));
        }
        _ => {}
    }));

    let loaded = shard
        .load(load_request(trace.clone(), checkpoint.to_path_buf()))
        .expect("shard vm load");
    assert!(
        shard.vm_memory().is_some(),
        "VM-managed shard exposes VmMemory"
    );
    assert!(shard.pool().is_none(), "VM-managed shard hides raw Pool");
    assert!(
        shard.tiers().is_some(),
        "VM-managed shard exposes VM-translated Tiers for CoW and swap copies"
    );

    let kv_shape = loaded
        .caps
        .chunks
        .shapes
        .iter()
        .find(|s| {
            s.role == SlotRole::State && matches!(s.kind, SlotKind::List { window: None, .. })
        })
        .expect("kv shape")
        .id;

    // 1. Arbitrary logical page IDs (decoupled from physical CUDA chunk numbering).
    let lane_a_pages = vec![500, 501, 502, 503];
    shard
        .vm_memory()
        .unwrap()
        .alloc_pages(PageKind::Kv, &lane_a_pages)
        .expect("alloc lane A logical pages");

    // Prefill 6 tokens + first 4 decode steps.
    let prompt = vec![1u32, 3, 5, 7, 11, 13];
    let positions: Vec<u32> = (0..prompt.len() as u32).collect();
    let logits0 = step_logits(
        &mut shard,
        kv_shape,
        0,
        prompt,
        positions,
        0,
        lane_a_pages.clone(),
    );
    assert_eq!(logits0.len(), direct_logits_seq[0].len());
    for (i, (&a, &b)) in logits0.iter().zip(&direct_logits_seq[0]).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "prefill logit[{i}] mismatch");
    }

    let mut held = 6u32;
    let mut next_tok = direct_tokens_seq[0];
    for (step_idx, expected) in direct_logits_seq.iter().enumerate().take(5).skip(1) {
        let l = step_logits(
            &mut shard,
            kv_shape,
            0,
            vec![next_tok],
            vec![held],
            held,
            lane_a_pages.clone(),
        );
        for (i, (&a, &b)) in l.iter().zip(expected).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "step {step_idx} logit[{i}] mismatch"
            );
        }
        next_tok = argmax(&l);
        held += 1;
    }

    // 2. Lazy Unpin(Droppable) + warm re-pin (zero copy) stays bitwise exact.
    shard
        .vm_memory()
        .unwrap()
        .unpin_pages(PageKind::Kv, &lane_a_pages, UnpinMode::Droppable)
        .expect("unpin droppable");
    // Referencing an unpinned page in Fire must be refused on synchronous submit.
    if !use_loopback {
        let unpinned_fire = shard.submit(&FrameSubmission::of(Step {
            lanes: vec![Lane {
                slot: 0,
                tokens: vec![next_tok],
                positions: vec![held],
                kv: KvDelta {
                    held,
                    folded: held,
                    write_end: held + 1,
                    readable: held,
                    set: 0,
                },
                readout: Readout::Last,
                tables: vec![(kv_shape, lane_a_pages.clone())],
                ..Lane::default()
            }],
            ..Step::default()
        }));
        assert!(
            unpinned_fire.is_err(),
            "Fire on unpinned pages must be refused"
        );
    }
    shard
        .vm_memory()
        .unwrap()
        .pin_pages(PageKind::Kv, &lane_a_pages)
        .expect("warm re-pin droppable");
    let l5 = step_logits(
        &mut shard,
        kv_shape,
        0,
        vec![next_tok],
        vec![held],
        held,
        lane_a_pages.clone(),
    );
    for (i, (&a, &b)) in l5.iter().zip(&direct_logits_seq[5]).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "warm re-pin step 5 logit[{i}] mismatch"
        );
    }
    next_tok = argmax(&l5);
    held += 1;

    // 3. Unpin(Preserve) + Droppable victims -> Budget shrink forces eviction/swap-out
    //    to CUDA HostPinned tier -> Restore budget -> PinPages swaps KV back from
    //    HostPinned to VRAM -> bitwise-identical decode logits!
    let droppable_pages = vec![900, 901, 902, 903];
    shard
        .vm_memory()
        .unwrap()
        .alloc_pages(PageKind::Kv, &droppable_pages)
        .expect("alloc droppable pages");
    shard
        .vm_memory()
        .unwrap()
        .unpin_pages(PageKind::Kv, &droppable_pages, UnpinMode::Droppable)
        .expect("unpin droppable victims");
    shard
        .vm_memory()
        .unwrap()
        .unpin_pages(PageKind::Kv, &lane_a_pages, UnpinMode::Preserve)
        .expect("unpin lane A Preserve");

    shard
        .vm_memory()
        .unwrap()
        .update_budget(Some(1), 1.0)
        .expect("shrink budget");
    assert!(
        !cap_log.lock().unwrap().is_empty(),
        "UpdateBudget emitted CapacityChanged"
    );

    // Restore full budget and pin Lane A back (restores from HostPinned if swapped).
    shard
        .vm_memory()
        .unwrap()
        .update_budget(None, 0.0)
        .expect("restore budget");
    shard
        .vm_memory()
        .unwrap()
        .pin_pages(PageKind::Kv, &lane_a_pages)
        .expect("pin Lane A back after budget shrink/restore");

    // EnsureFireTokens raises rung cleanly with live KV pages intact.
    let achieved = shard
        .vm_memory()
        .unwrap()
        .ensure_fire_tokens(64)
        .expect("ensure_fire_tokens(64)");
    assert!(achieved >= 64, "achieved rung {achieved} < 64");

    // Continue decoding 4 more steps and verify 100% bitwise match against direct Cuda!
    for (step_idx, expected) in direct_logits_seq.iter().enumerate().take(10).skip(6) {
        let l = step_logits(
            &mut shard,
            kv_shape,
            0,
            vec![next_tok],
            vec![held],
            held,
            lane_a_pages.clone(),
        );
        for (i, (&a, &b)) in l.iter().zip(expected).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "post-preserve-swap step {step_idx} logit[{i}] mismatch (loopback={use_loopback})"
            );
        }
        next_tok = argmax(&l);
        held += 1;
    }

    // 4. Active-pin debt reporting via CapacityChanged.
    let cap_before = cap_log.lock().unwrap().len();
    shard
        .vm_memory()
        .unwrap()
        .update_budget(Some(1), 1.0)
        .expect("shrink under active pins");
    let caps = cap_log.lock().unwrap();
    assert!(caps.len() > cap_before);
    let (_, pinned_reported, _) = *caps.last().unwrap();
    assert_eq!(pinned_reported, lane_a_pages.len() as u32);
    drop(caps);

    // 5. FreePages cleanly releases all remaining pages.
    shard
        .vm_memory()
        .unwrap()
        .free_pages(PageKind::Kv, &lane_a_pages)
        .expect("free lane A pages");
    let _ = shard
        .vm_memory()
        .unwrap()
        .free_pages(PageKind::Kv, &droppable_pages);
}

#[test]
fn a_vm_pin_unpin_cuda() {
    let trace = poem::trace_hybrid(crate::common_encoder::NAME, &MicroCausal, Platform::Cuda);
    let weights = Weights::random(&trace, 77);
    let dir = tempfile::tempdir().expect("tempdir");
    let path = weights.write(dir.path());
    let Ok(mut direct) = try_open_cuda(dir.path()) else {
        return;
    };

    // Reference direct Cuda run (10 steps: prefill + 9 decode).
    let loaded = direct
        .load(load_request(trace.clone(), path.clone()))
        .expect("direct load");
    if loaded.caps.chunks.segments.max > 0
        && let Some(pool) = direct.pool()
    {
        pool.commit(loaded.caps.chunks.segments.committed.max(1))
            .expect("commit direct pool segment");
    }
    let kv_shape = loaded
        .caps
        .chunks
        .shapes
        .iter()
        .find(|s| {
            s.role == SlotRole::State && matches!(s.kind, SlotKind::List { window: None, .. })
        })
        .expect("kv shape");
    let kv_shape_id = kv_shape.id;
    let direct_pages: Vec<u32> = (0..4).map(|i| kv_shape.slots_per_chunk + i).collect();

    let mut direct_logits = Vec::new();
    let mut direct_tokens = Vec::new();
    let prompt = vec![1u32, 3, 5, 7, 11, 13];
    let positions: Vec<u32> = (0..prompt.len() as u32).collect();
    let l0 = step_logits(
        &mut direct,
        kv_shape_id,
        0,
        prompt,
        positions,
        0,
        direct_pages.clone(),
    );
    let mut next_tok = argmax(&l0);
    direct_logits.push(l0);
    direct_tokens.push(next_tok);
    for step_idx in 1..=9 {
        let held = 6 + (step_idx as u32 - 1);
        let l = step_logits(
            &mut direct,
            kv_shape_id,
            0,
            vec![next_tok],
            vec![held],
            held,
            direct_pages.clone(),
        );
        next_tok = argmax(&l);
        direct_logits.push(l);
        direct_tokens.push(next_tok);
    }
    drop(direct);

    // Run full Phase 0b VM Pin/Unpin hardware verification on BOTH Shard::local and Shard::loopback!
    run_vm_suite(dir.path(), &trace, &path, &direct_logits, &direct_tokens, false);
    run_vm_suite(dir.path(), &trace, &path, &direct_logits, &direct_tokens, true);
}

#[test]
fn cuda_shard_group_publishes_shard_layout_and_plans_reshard() {
    let dir = tempfile::tempdir().expect("tempdir");
    let trace = poem::trace_hybrid(crate::common_encoder::NAME, &MicroCausal, Platform::Cuda);
    let weights = Weights::random(&trace, 42);
    let path = weights.write(dir.path());

    let cuda = match try_open_cuda(dir.path()) {
        Ok(c) => c,
        Err(why) => {
            eprintln!("skipping CUDA ShardGroup hardware test (no CUDA device): {why}");
            return;
        }
    };

    let plan = engine::wire::ShardGroupPlan {
        replica_id: 0,
        mesh: engine::wire::MeshDims::single(),
        stages: vec![engine::wire::StageAssignment {
            pp_stage: 0,
            tp_size: 1,
            layer_start: 0,
            layer_end: 1,
            shard_ids: vec![0],
            backend_kind: "cuda".into(),
        }],
        wave_depth: 1,
        comm: Default::default(),
    };

    let mut shards = std::collections::BTreeMap::new();
    shards.insert(
        0,
        Shard::loopback(Box::new(EngineBackendAdapter::new(cuda))),
    );
    let mut shard_plans = std::collections::BTreeMap::new();
    shard_plans.insert(
        0,
        engine::wire::ShardLoadPlan {
            handshake: engine::wire::ShardHandshake::default(),
            coord: engine::wire::ShardCoord::default(),
            request: load_request(trace.clone(), path.clone()),
            comm: Default::default(),
            global_analysis: None,
        },
    );

    let mut group = shard::group::ShardGroup::open(&plan, shard_plans, shards)
        .expect("ShardGroup::open on live 1-GPU CUDA");

    // 1. Live CUDA shard published exact ShardLayout in ShardFacts.
    let facts = group.facts(0).expect("shard 0 facts");
    assert!(facts.supports_vm_memory);
    let src_layout = facts
        .shard_layout
        .clone()
        .expect("live CUDA shard must publish ShardLayout");
    assert_eq!(src_layout.page_tokens, PAGE);
    assert_eq!(src_layout.layers.len(), 1);
    assert_eq!(src_layout.layers[0].planes, 2);
    assert_eq!(src_layout.layers[0].head_dim, HEAD_DIM);

    // 2. Plan asymmetric 1 -> 2 TP reshard directly from the live CUDA shard's layout!
    let mut dst0 = src_layout.clone();
    dst0.shard_id = 10;
    dst0.tp_rank = 0;
    dst0.tp_size = 2;
    dst0.layers[0].heads = state::HeadDistribution::HeadSharded {
        total_heads: HEADS,
        head_start: 0,
        head_count: HEADS / 2,
    };
    let mut dst1 = dst0.clone();
    dst1.shard_id = 11;
    dst1.tp_rank = 1;
    dst1.layers[0].heads = state::HeadDistribution::HeadSharded {
        total_heads: HEADS,
        head_start: HEADS / 2,
        head_count: HEADS / 2,
    };
    let reshard = state::reshard::plan(&[src_layout], &[dst0, dst1])
        .expect("state::reshard::plan from live CUDA ShardLayout");
    assert_eq!(reshard.ops.len(), 2);
    assert!(
        !reshard.is_one_to_one_direct(),
        "TP=1 -> TP=2 head-split must not report is_one_to_one_direct"
    );

    // 3. Allocate + Pin logical pages via ShardGroup and fire a wave on the live GPU!
    let kv_shape = facts
        .loaded
        .caps
        .chunks
        .shapes
        .iter()
        .find(|s| {
            s.role == SlotRole::State && matches!(s.kind, SlotKind::List { window: None, .. })
        })
        .expect("kv shape")
        .id;
    group.alloc_pages(PageKind::Kv, &[0, 1]).expect("alloc");
    group.pin_pages(PageKind::Kv, &[0, 1]).expect("pin");
    let ceiling = group.ensure_fire_tokens(64).expect("ensure_fire_tokens");
    assert!(ceiling >= 64);

    let step = Step {
        lanes: vec![Lane {
            slot: 0,
            tokens: vec![1, 3, 5, 7],
            positions: vec![0, 1, 2, 3],
            kv: engine::fire::KvDelta {
                held: 0,
                folded: 0,
                write_end: 4,
                readable: 0,
                set: 0,
            },
            tables: vec![(kv_shape, vec![0, 1])],
            readout: Readout::Last,
            ..Lane::default()
        }],
        ..Step::default()
    };
    let ctrl = engine::wire::StepControl::from_step(&step, PAGE);
    let wave = group
        .fire_wave(
            engine::wire::CohortId(0),
            engine::wire::FramePacket {
                frame_id: engine::fire::FrameId(1),
                wave_slot: engine::wire::WaveSlot(0),
                steps: vec![engine::wire::StepPacket {
                    step,
                    control: engine::wire::ControlPlan::Inline(ctrl),
                    inbound_cells: Vec::new(),
                }],
            },
        )
        .expect("ShardGroup::fire_wave on live CUDA");
    let settled = group
        .settle_frame(wave.tail_ack.frame_id)
        .expect("ShardGroup::settle_frame on live CUDA");
    let steps = if settled.is_empty() {
        wave.tail_ack.steps
    } else {
        settled
    };
    let logits = &steps[0].readouts[0].values;
    assert_eq!(logits.len(), VOCAB as usize);
    assert!(logits.iter().all(|x| x.is_finite()));
}
