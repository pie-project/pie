//! Phase 0a hardware gate: 1-GPU CUDA running behind `Shard::local` and
//! serialized `Shard::loopback` (`ShardCore` + `StepControl`)
//! matches direct `backend_cuda::Cuda` bitwise across prefill + multi-step
//! decode with CUDA Graphs enabled.

#![cfg(feature = "device")]

use std::sync::{Arc, Mutex};
use std::time::Instant;

use backend_cuda::Graphs;
use engine::Engine;
use engine::chunk::{SlotKind, SlotRole};
use engine::fire::{FrameSubmission, KvDelta, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use engine::wire::ShardEvent;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops};
use shard::{Shard, ShardCore};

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
            context_from: Default::default(),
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

trait TestRunner {
    fn load_model(&mut self, req: LoadRequest) -> engine::load::Loaded;
    fn prep_pages(&mut self, loaded: &engine::load::Loaded, pages: &[u32]);
    fn register_lora(&mut self, reg: &engine::adapter::AdapterRegistration);
    fn fire_step(&mut self, step: Step) -> engine::fire::FrameTicket;
}

impl TestRunner for backend_cuda::Cuda {
    fn load_model(&mut self, req: LoadRequest) -> engine::load::Loaded {
        self.load(req).expect("cuda model loads")
    }
    fn prep_pages(&mut self, loaded: &engine::load::Loaded, _pages: &[u32]) {
        let chunks = &loaded.caps.chunks;
        if chunks.segments.max > 0
            && let Some(pool) = self.pool()
        {
            pool.commit(chunks.segments.committed.max(1))
                .expect("commit initial pool segment");
        }
    }
    fn register_lora(&mut self, reg: &engine::adapter::AdapterRegistration) {
        self.programs()
            .expect("programs")
            .adapter(reg)
            .expect("register LoRA adapter");
    }
    fn fire_step(&mut self, step: Step) -> engine::fire::FrameTicket {
        let mut ticket = self.submit(&FrameSubmission::of(step)).expect("submit");
        self.settle_frame(&mut ticket).expect("settle");
        ticket
    }
}

impl TestRunner for Shard {
    fn load_model(&mut self, req: LoadRequest) -> engine::load::Loaded {
        self.load(req).expect("shard model loads")
    }
    fn prep_pages(&mut self, _loaded: &engine::load::Loaded, pages: &[u32]) {
        self.alloc_pages(engine::wire::PageKind::Kv, pages)
            .expect("alloc logical kv pages");
    }
    fn register_lora(&mut self, reg: &engine::adapter::AdapterRegistration) {
        self.register_adapter(reg).expect("register LoRA adapter");
    }
    fn fire_step(&mut self, step: Step) -> engine::fire::FrameTicket {
        let mut ticket = self.submit(&FrameSubmission::of(step)).expect("submit");
        self.settle_frame(&mut ticket).expect("settle");
        ticket
    }
}

fn run_engine(
    engine: &mut dyn TestRunner,
    trace: poem::Trace,
    checkpoint: std::path::PathBuf,
) -> (Vec<f32>, Vec<f32>, std::time::Duration) {
    let loaded = engine.load_model(load_request(trace, checkpoint));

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
    engine.prep_pages(&loaded, &pages);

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
    let prefill_ticket = engine.fire_step(prefill);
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
        let ticket = engine.fire_step(decode);
        last_logits = ticket.steps[0].readouts[0].values.clone();
    }
    let decode_elapsed = decode_start.elapsed();
    (prefill_logits, last_logits, decode_elapsed)
}

fn try_open_cuda(cache_dir: &std::path::Path) -> Result<backend_cuda::Cuda, String> {
    // `open` defers the driver to the first fire, so a machine without a
    // card would get a backend and fail later, on a worker thread.
    if !backend_cuda::device::present() {
        return Err("no CUDA device on this machine".to_owned());
    }
    let boot = backend_cuda::DeviceBoot {
        knobs: backend_cuda::Knobs {
            pin: Some((Graphs::On, None)),
            ..backend_cuda::Knobs::default()
        },
        cache_dir: Some(cache_dir.to_path_buf()),
        ..backend_cuda::DeviceBoot::default()
    };
    backend_cuda::open(boot, contract_for)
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

    // 2. Shard::local(ShardCore(Cuda))
    let local_events = Arc::new(Mutex::new(0usize));
    let local_events_cb = Arc::clone(&local_events);
    let mut local = Shard::local(Box::new(ShardCore::new(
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

    // 3. Shard::loopback(ShardCore(Cuda)) — full binary rmp-serde round-trip
    let loop_events = Arc::new(Mutex::new(0usize));
    let loop_events_cb = Arc::clone(&loop_events);
    let mut loopback = Shard::loopback(Box::new(ShardCore::new(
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

struct MicroLora;

impl ForwardHybrid for MicroLora {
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
            &q, &inputs, KV_ROW, HEADS, HEADS, HEAD_DIM, SM_SCALE, None, None, None, false, None,
            None, false, false,
        );
        let o = ops::linear::matmul(&a, &w("o", WIDTH, plane));
        let bank_a = poem::AdapterWeight::sym("layer.0.lora_a", [16, WIDTH], Dtype::Bf16);
        let bank_b = poem::AdapterWeight::sym("layer.0.lora_b", [WIDTH, 16], Dtype::Bf16);
        let adapted = poem::fact::has(poem_ir::Builtin::Adapted);
        let h_adp = ops::linear::adapter_matmul(&x.on(adapted.clone()), &bank_a);
        let delta = ops::linear::adapter_matmul(&h_adp, &bank_b);
        let o_adp = ops::elemwise::residual_add(&delta, &o.on(adapted.clone()));
        let o = poem::Value::merge(vec![o_adp, o.on(!adapted)]);
        let y = ops::elemwise::residual_add(&o, &x);
        let logits = ops::linear::lm_head(&y, &table);
        poem::output("logits", &logits, None);
    }
}

fn bf16_ramp(count: usize, seed: u32) -> Vec<u8> {
    (0..count)
        .flat_map(|i| {
            let v = (((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed)) >> 8) as f32
                / (1u32 << 24) as f32;
            let f = (v * 2.0 - 1.0) * 0.5;
            ((f.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect()
}

fn run_lora_engine(
    engine: &mut dyn TestRunner,
    trace: poem::Trace,
    checkpoint: std::path::PathBuf,
) -> (Vec<f32>, Vec<f32>) {
    let mut req = load_request(trace.clone(), checkpoint);
    req.budgets.max_adapters = 4;
    let loaded = engine.load_model(req);
    assert!(loaded.caps.has_lora, "trace must expose LoRA banks");
    let kv_shape = loaded
        .caps
        .chunks
        .shapes
        .iter()
        .find(|s| s.role == SlotRole::State && matches!(s.kind, SlotKind::List { .. }))
        .expect("kv shape");
    let first_slot = kv_shape.slots_per_chunk;
    let pages: Vec<u32> = (first_slot..first_slot + 4).collect();
    let kv_id = kv_shape.id;
    engine.prep_pages(&loaded, &pages);
    let reg = engine::adapter::AdapterRegistration {
        id: 0,
        planes: vec![
            engine::adapter::AdapterPlane {
                bank: "layer.0.lora_a".into(),
                bytes: bf16_ramp((16 * WIDTH) as usize, 7),
            },
            engine::adapter::AdapterPlane {
                bank: "layer.0.lora_b".into(),
                bytes: bf16_ramp((WIDTH * 16) as usize, 13),
            },
        ],
    };
    engine.register_lora(&reg);

    let tokens: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % VOCAB).collect();
    let positions: Vec<u32> = (0..tokens.len() as u32).collect();
    let plain_word = trace
        .facts
        .word(&poem::Request::new(tokens.len() as u32, false).adapted(false));
    let adapted_word = trace
        .facts
        .word(&poem::Request::new(tokens.len() as u32, false).adapted(true));
    let mk_lane = |slot: u32, p: &[u32], adapter: Option<u32>, word: u64| Lane {
        slot,
        word,
        tokens: tokens.clone(),
        positions: positions.clone(),
        tables: vec![(kv_id, p.to_vec())],
        kv: KvDelta {
            held: 0,
            folded: 0,
            write_end: tokens.len() as u32,
            readable: 0,
            set: u64::from(slot),
        },
        readout: Readout::Last,
        adapter,
        ..Lane::default()
    };
    let step = Step {
        lanes: vec![
            mk_lane(0, &pages[0..2], None, plain_word),
            mk_lane(1, &pages[2..4], Some(0), adapted_word),
        ],
        ..Step::default()
    };
    let ticket = engine.fire_step(step);
    let plain = ticket.steps[0].readouts[0].values.clone();
    let adapted = ticket.steps[0].readouts[1].values.clone();
    (plain, adapted)
}

#[test]
fn a_lora_adapter_matches_direct_cuda_through_shard_local() {
    let trace = poem::trace_hybrid(crate::common_encoder::NAME, &MicroLora, Platform::Cuda);
    let weights = Weights::random(&trace, 4111);
    let dir = tempfile::tempdir().expect("tempdir");
    let path = weights.write(dir.path());
    let Ok(mut direct) = try_open_cuda(dir.path()) else {
        return;
    };

    let (direct_plain, direct_adapted) = run_lora_engine(&mut direct, trace.clone(), path.clone());
    drop(direct);

    let max_diff = direct_plain
        .iter()
        .zip(&direct_adapted)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff > 1e-3,
        "LoRA adapter must actually alter logits (max_diff={max_diff})"
    );

    let mut local = Shard::local(Box::new(ShardCore::new(
        try_open_cuda(dir.path()).expect("open cuda for local shard"),
    )));
    let (local_plain, local_adapted) = run_lora_engine(&mut local, trace.clone(), path.clone());
    drop(local);

    let mut loopback = Shard::loopback(Box::new(ShardCore::new(
        try_open_cuda(dir.path()).expect("open cuda for loopback shard"),
    )));
    let (loop_plain, loop_adapted) = run_lora_engine(&mut loopback, trace, path);
    drop(loopback);

    let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
    assert_eq!(
        bits(&local_plain),
        bits(&direct_plain),
        "Shard::local plain logits match direct CUDA"
    );
    assert_eq!(
        bits(&local_adapted),
        bits(&direct_adapted),
        "Shard::local LoRA-adapted logits match direct CUDA bitwise"
    );
    assert_eq!(
        bits(&loop_plain),
        bits(&direct_plain),
        "Shard::loopback plain logits match direct CUDA"
    );
    assert_eq!(
        bits(&loop_adapted),
        bits(&direct_adapted),
        "Shard::loopback LoRA-adapted logits match direct CUDA bitwise"
    );
}
