//! Phase 0a hardware gate: 1-GPU CUDA running behind `Shard::local` and
//! serialized `Shard::loopback` (`EngineBackendAdapter` + `StepControl`)
//! matches direct `engine_cuda::Cuda` bitwise across prefill + multi-step
//! decode with CUDA Graphs enabled.

#![cfg(feature = "device")]

use std::sync::{Arc, Mutex};
use std::time::Instant;

use engine::Engine;
use engine::chunk::{SlotKind, SlotRole};
use engine::fire::{FrameSubmission, KvDelta, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use engine::wire::ShardEvent;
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
const DECODE_STEPS: u32 = 48;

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
            ..Residency::default()
        },
        ordinal: 0,
        frames_in_flight: 1,
        steps: Default::default(),
    }
}

fn run_engine(
    engine: &mut dyn Engine,
    trace: poem::Trace,
    checkpoint: std::path::PathBuf,
) -> (Vec<f32>, Vec<f32>, std::time::Duration) {
    let loaded = engine
        .load(load_request(trace, checkpoint))
        .expect("cuda model loads");

    let chunks = &loaded.caps.chunks;
    let kv_shape = chunks
        .shapes
        .iter()
        .find(|s| s.role == SlotRole::State && matches!(s.kind, SlotKind::List { .. }))
        .expect("kv shape");
    // Chunk 0 is the null chunk; state slots start at chunk 1.
    let first_slot = kv_shape.slots_per_chunk;
    let pages: Vec<u32> = (first_slot..first_slot + 8).collect();
    let kv_shape = kv_shape.id;
    if let Some(vm) = engine.vm_memory() {
        vm.alloc_pages(engine::wire::PageKind::Kv, &pages)
            .expect("alloc logical kv pages");
    } else if chunks.segments.max > 0
        && let Some(pool) = engine.pool()
    {
        pool.commit(chunks.segments.committed.max(1))
            .expect("commit initial pool segment");
    }

    // Prefill 16 tokens
    let prompt_tokens: Vec<u32> = (0..16).map(|i| (i * 3 + 1) % VOCAB).collect();
    let prompt_positions: Vec<u32> = (0..16).collect();
    let prefill = Step {
        lanes: vec![Lane {
            slot: 0,
            tokens: prompt_tokens,
            positions: prompt_positions,
            kv: KvDelta {
                held: 0,
                folded: 0,
                write_end: 16,
                readable: 0,
                set: 0,
            },
            tables: vec![(kv_shape, pages.clone())],
            readout: Readout::Last,
            ..Lane::default()
        }],
        ..Step::default()
    };
    let mut prefill_ticket = engine
        .submit(&FrameSubmission::of(prefill))
        .expect("prefill submit");
    engine
        .settle_frame(&mut prefill_ticket)
        .expect("prefill settle");
    let prefill_logits = prefill_ticket.steps[0].readouts[0].values.clone();

    // Decode DECODE_STEPS tokens (with CUDA Graphs captured)
    let mut last_logits = Vec::new();
    let decode_start = Instant::now();
    for step_idx in 0..DECODE_STEPS {
        let pos = 16 + step_idx;
        let tok = (pos * 5 + 7) % VOCAB;
        let decode = Step {
            lanes: vec![Lane {
                slot: 0,
                tokens: vec![tok],
                positions: vec![pos],
                kv: KvDelta {
                    held: pos,
                    folded: pos,
                    write_end: pos + 1,
                    readable: pos,
                    set: 0,
                },
                tables: vec![(kv_shape, pages.clone())],
                readout: Readout::Last,
                ..Lane::default()
            }],
            ..Step::default()
        };
        let mut ticket = engine
            .submit(&FrameSubmission::of(decode))
            .expect("decode submit");
        engine.settle_frame(&mut ticket).expect("decode settle");
        last_logits = ticket.steps[0].readouts[0].values.clone();
    }
    let decode_elapsed = decode_start.elapsed();
    (prefill_logits, last_logits, decode_elapsed)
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

#[test]
fn a_shard_local_and_loopback_match_cuda() {
    let trace = poem::trace_hybrid(crate::common_encoder::NAME, &MicroCausal, Platform::Cuda);
    let weights = Weights::random(&trace, 17);
    let dir = tempfile::tempdir().expect("tempdir");
    let path = weights.write(dir.path());
    let Ok(mut direct) = try_open_cuda(dir.path()) else {
        return;
    };

    // 1. Direct CUDA baseline
    let (direct_prefill, direct_decode, direct_dt) =
        run_engine(&mut direct, trace.clone(), path.clone());
    drop(direct);

    // 2. Shard::local(EngineBackendAdapter(Cuda))
    let local_events = Arc::new(Mutex::new(0usize));
    let local_events_cb = Arc::clone(&local_events);
    let mut local = Shard::local(Box::new(EngineBackendAdapter::new(
        try_open_cuda(dir.path()).expect("open cuda for local shard"),
    )));
    local.set_event_sink(Arc::new(move |ev| {
        if matches!(ev, ShardEvent::StepSettled { .. }) {
            *local_events_cb.lock().unwrap() += 1;
        }
    }));
    let (local_prefill, local_decode, local_dt) =
        run_engine(&mut local, trace.clone(), path.clone());
    drop(local);

    // 3. Shard::loopback(EngineBackendAdapter(Cuda)) — full binary rmp-serde round-trip
    let loop_events = Arc::new(Mutex::new(0usize));
    let loop_events_cb = Arc::clone(&loop_events);
    let mut loopback = Shard::loopback(Box::new(EngineBackendAdapter::new(
        try_open_cuda(dir.path()).expect("open cuda for loopback shard"),
    )));
    loopback.set_event_sink(Arc::new(move |ev| {
        if matches!(ev, ShardEvent::StepSettled { .. }) {
            *loop_events_cb.lock().unwrap() += 1;
        }
    }));
    let (loop_prefill, loop_decode, loop_dt) = run_engine(&mut loopback, trace, path);
    drop(loopback);

    let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
    assert_eq!(
        bits(&local_prefill),
        bits(&direct_prefill),
        "Shard::local prefill logits match direct CUDA bitwise"
    );
    assert_eq!(
        bits(&local_decode),
        bits(&direct_decode),
        "Shard::local decode logits match direct CUDA bitwise"
    );
    assert_eq!(
        bits(&loop_prefill),
        bits(&direct_prefill),
        "Shard::loopback prefill logits match direct CUDA bitwise"
    );
    assert_eq!(
        bits(&loop_decode),
        bits(&direct_decode),
        "Shard::loopback decode logits match direct CUDA bitwise"
    );

    let expected_steps = 1 + DECODE_STEPS as usize;
    assert!(
        *local_events.lock().unwrap() >= expected_steps,
        "Shard::local delivered StepSettled events"
    );
    assert!(
        *loop_events.lock().unwrap() >= expected_steps,
        "Shard::loopback delivered StepSettled events"
    );

    eprintln!(
        "[phase0a-cuda-gate] {DECODE_STEPS} decode steps: direct={direct_dt:?}, local={local_dt:?}, loopback={loop_dt:?}"
    );
}
