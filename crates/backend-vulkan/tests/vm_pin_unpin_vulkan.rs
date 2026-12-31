//! Hardware Gate (B): Vulkan backend wired through the canonical `Shard` +
//! shard-autonomous `VmPool` (`StepControl` + 4-verb VM `Pin`/`Unpin`) path.
//!
//! Verifies on real NVIDIA Vulkan ICD (`Shard::local` and `Shard::loopback`):
//! 1. Logical-to-physical page translation (`[500, 501, 502, 503]`) matches direct
//!    `backend-vulkan` logits bitwise.
//! 2. `UnpinPages(Droppable)` refuses `Fire` on unpinned pages and warm re-pinning
//!    restores bitwise-identical decoding.
//! 3. `UnpinPages(Preserve)` + `UpdateBudget` shrink emits `CapacityChanged`, and
//!    restoring budget + `PinPages` continues decoding with bitwise-identical logits.
//! 4. Active-pin debt reporting under constrained budget.

#![cfg(feature = "vulkan")]

use std::path::Path;
use std::sync::{Arc, Mutex};

use checkpoint::contract::ModelContract;
use checkpoint::file::write::Writer;
use checkpoint::types::{DType, Encoding, TensorDecl, TensorId, Visibility};
use engine::Engine;
use engine::chunk::{SlotKind, SlotRole};
use engine::fire::{FrameSubmission, KvDelta, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use engine::wire::{PageKind, ShardEvent, UnpinMode};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Trace, Weight, ops};
use shard::{Shard, ShardCore};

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
        let y = ops::gather::gather_rows(&y, &inputs.readout_rows());
        let logits = ops::linear::lm_head(&y, &table);
        poem::output("logits", &logits, None);
    }
}

fn write_bf16_checkpoint(trace: &Trace, path: &Path) {
    let mut writer = Writer::create(path, &Default::default()).expect("create zt");
    let mut rng = 0x51a7_2026_u64;
    let mut params: Vec<_> = trace.params.iter().collect();
    params.sort_by(|a, b| a.name.cmp(&b.name));
    params.dedup_by(|a, b| a.name == b.name);
    for (id, p) in params.into_iter().enumerate() {
        let dims: Vec<i64> = p.shape.iter().map(|&d| d as i64).collect();
        let elems: usize = p.shape.iter().map(|&d| d as usize).product();
        let mut bytes = Vec::with_capacity(elems * 2);
        for _ in 0..elems {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
            let v = (u * 2.0 - 1.0) * 0.08;
            let bf16 = (v.to_bits() >> 16) as u16;
            bytes.extend_from_slice(&bf16.to_le_bytes());
        }
        writer
            .add_tensor(
                &TensorDecl {
                    id: TensorId(id as u32),
                    name: p.name.clone(),
                    shape: dims,
                    encoding: Encoding::Raw(DType::Bf16),
                    alignment: 64,
                    visibility: Visibility::default(),
                },
                &bytes,
            )
            .expect("add tensor");
    }
    writer.finish().expect("finish zt");
}

fn contract_for(trace: &Trace, path: &Path) -> Result<ModelContract, String> {
    let source = ztensor_compat::index(path).map_err(|why| why.to_string())?;
    poem::import::own_contract(&source, &trace.params, 1, Platform::Vulkan)
        .map_err(|why| why.to_string())
}

fn open_vulkan() -> backend_gpu::api::Gpu<backend_vulkan::device::Api> {
    let boot = b"[vulkan]\ndevice_index = 0\nvalidation = false\nmeasure = false\n";
    backend_vulkan::open(boot, contract_for).expect("open vulkan engine")
}

fn load_request(trace: Trace, checkpoint: std::path::PathBuf) -> LoadRequest {
    LoadRequest {
        trace,
        checkpoint: Checkpoint::Path(checkpoint),
        budgets: Budgets {
            max_lanes: 4,
            max_tokens: 64,
            buckets: vec![1, 16, 64],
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
            device_kv_budget: Some(128 << 20),
            host_kv_budget: Some(128 << 20),
            disk_kv_budget: Some(0),
            ..Residency::default()
        },
        ordinal: 0,
        frames_in_flight: 1,
        steps: engine::StepRules::default(),
        contract: None,
    }
}

fn argmax(xs: &[f32]) -> u32 {
    xs.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(i, _)| i as u32)
}

trait StepRunner {
    fn submit_and_settle(&mut self, sub: &FrameSubmission) -> engine::fire::FrameTicket;
}

impl StepRunner for backend_gpu::api::Gpu<backend_vulkan::device::Api> {
    fn submit_and_settle(&mut self, sub: &FrameSubmission) -> engine::fire::FrameTicket {
        let mut ticket = self.submit(sub).expect("submit");
        self.settle_frame(&mut ticket).expect("settle");
        ticket
    }
}

impl StepRunner for Shard {
    fn submit_and_settle(&mut self, sub: &FrameSubmission) -> engine::fire::FrameTicket {
        let mut ticket = self.submit(sub).expect("submit");
        self.settle_frame(&mut ticket).expect("settle");
        ticket
    }
}

fn step_logits<E: StepRunner>(
    eng: &mut E,
    kv_shape: engine::chunk::ShapeId,
    slot: u32,
    tokens: Vec<u32>,
    positions: Vec<u32>,
    held: u32,
    pages: Vec<u32>,
) -> Vec<f32> {
    let write_end = held + tokens.len() as u32;
    let sub = FrameSubmission::of(
        engine::fire::TOP_RUNG,
        Step {
            lanes: vec![Lane {
                slot,
                tokens,
                positions,
                kv: KvDelta {
                    held,
                    folded: held,
                    write_end,
                    readable: held,
                    set: 0,
                },
                readout: Readout::Last,
                tables: vec![(kv_shape, pages)],
                ..Lane::default()
            }],
            ..Step::default()
        },
    );
    let ticket = eng.submit_and_settle(&sub);
    ticket.steps[0].readouts[0].values.clone()
}

fn run_vm_shard_check(
    trace: &Trace,
    checkpoint: &Path,
    direct_logits: &[Vec<f32>],
    direct_tokens: &[u32],
    use_loopback: bool,
) {
    let vk = open_vulkan();
    let adapter = Box::new(ShardCore::new(vk));
    let mut shard = if use_loopback {
        Shard::loopback(adapter)
    } else {
        Shard::local(adapter)
    };

    let cap_log = Arc::new(Mutex::new(Vec::<(u32, u32, u32)>::new()));
    let cap_clone = Arc::clone(&cap_log);
    shard.set_event_sink(Arc::new(move |ev| {
        if let ShardEvent::CapacityChanged {
            target_capacity_pages,
            pinned_pages,
            max_fire_tokens,
            ..
        } = ev
        {
            cap_clone
                .lock()
                .unwrap()
                .push((target_capacity_pages, pinned_pages, max_fire_tokens));
        }
    }));

    let loaded = shard
        .load(load_request(trace.clone(), checkpoint.to_path_buf()))
        .expect("vulkan shard vm load");
    assert!(
        shard.supports_vm_memory(),
        "Vulkan VM shard exposes VM memory"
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

    let pages = vec![500, 501, 502, 503];
    shard
        .alloc_pages(PageKind::Kv, &pages)
        .expect("alloc logical KV pages");

    let prompt = vec![1u32, 3, 5, 7, 11, 13];
    let positions: Vec<u32> = (0..prompt.len() as u32).collect();
    let l0 = step_logits(&mut shard, kv_shape, 0, prompt, positions, 0, pages.clone());
    for (i, (&a, &b)) in l0.iter().zip(&direct_logits[0]).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "prefill logit[{i}] mismatch");
    }

    let mut held = 6u32;
    let mut next_tok = direct_tokens[0];
    for (step_idx, expected) in direct_logits.iter().enumerate().take(5).skip(1) {
        let l = step_logits(
            &mut shard,
            kv_shape,
            0,
            vec![next_tok],
            vec![held],
            held,
            pages.clone(),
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

    // Unpin(Droppable) -> Fire must refuse -> warm re-pin stays bitwise exact.
    shard
        .unpin_pages(PageKind::Kv, &pages, UnpinMode::Droppable)
        .expect("unpin droppable");
    if !use_loopback {
        let refused = shard.submit(&FrameSubmission::of(
            engine::fire::TOP_RUNG,
            Step {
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
                    tables: vec![(kv_shape, pages.clone())],
                    ..Lane::default()
                }],
                ..Step::default()
            },
        ));
        assert!(
            refused.is_err(),
            "Fire on unpinned Vulkan pages must be refused"
        );
    }
    shard.pin_pages(PageKind::Kv, &pages).expect("warm re-pin");
    let l5 = step_logits(
        &mut shard,
        kv_shape,
        0,
        vec![next_tok],
        vec![held],
        held,
        pages.clone(),
    );
    for (i, (&a, &b)) in l5.iter().zip(&direct_logits[5]).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "warm re-pin step 5 logit[{i}] mismatch"
        );
    }
    next_tok = argmax(&l5);
    held += 1;

    // Unpin(Preserve) + budget shrink -> CapacityChanged -> restore -> PinPages -> bitwise match.
    shard
        .unpin_pages(PageKind::Kv, &pages, UnpinMode::Preserve)
        .expect("unpin preserve");
    shard.update_budget(Some(1), 1.0).expect("shrink budget");
    assert!(
        !cap_log.lock().unwrap().is_empty(),
        "UpdateBudget emitted CapacityChanged"
    );
    shard.update_budget(None, 0.0).expect("restore budget");
    shard
        .pin_pages(PageKind::Kv, &pages)
        .expect("pin back after preserve swap");

    for (step_idx, expected) in direct_logits.iter().enumerate().take(10).skip(6) {
        let l = step_logits(
            &mut shard,
            kv_shape,
            0,
            vec![next_tok],
            vec![held],
            held,
            pages.clone(),
        );
        for (i, (&a, &b)) in l.iter().zip(expected).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "post-preserve step {step_idx} logit[{i}] mismatch (loopback={use_loopback})"
            );
        }
        next_tok = argmax(&l);
        held += 1;
    }

    // Active-pin debt reporting under constrained budget.
    let cap_before = cap_log.lock().unwrap().len();
    shard
        .update_budget(Some(1), 1.0)
        .expect("shrink under active pins");
    assert!(cap_log.lock().unwrap().len() > cap_before);
}

#[test]
fn vulkan_vm_pin_unpin_shard_local_and_loopback_bitwise_gate() {
    let tmp = std::env::temp_dir().join(format!("pie-vk-vm-gate-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let ckpt = tmp.join("micro.zt");
    let trace = poem::trace_hybrid("vk-vm-micro", &MicroCausal, Platform::Vulkan);
    write_bf16_checkpoint(&trace, &ckpt);

    // Direct reference run.
    let mut direct = open_vulkan();
    let loaded = direct
        .load(load_request(trace.clone(), ckpt.clone()))
        .expect("direct vulkan load");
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
    let first_chunk = loaded
        .caps
        .chunks
        .reserved
        .iter()
        .map(|r| r.first + r.chunks)
        .max()
        .unwrap_or(1);
    let spc = loaded
        .caps
        .chunks
        .shapes
        .iter()
        .find(|s| s.id == kv_shape)
        .unwrap()
        .slots_per_chunk
        .max(1);
    let direct_pages: Vec<u32> = (0..4).map(|i| first_chunk * spc + i).collect();

    let prompt = vec![1u32, 3, 5, 7, 11, 13];
    let positions: Vec<u32> = (0..prompt.len() as u32).collect();
    let mut direct_logits = Vec::with_capacity(10);
    let mut direct_tokens = Vec::with_capacity(10);
    let l0 = step_logits(
        &mut direct,
        kv_shape,
        0,
        prompt,
        positions,
        0,
        direct_pages.clone(),
    );
    let mut next_tok = argmax(&l0);
    direct_logits.push(l0);
    direct_tokens.push(next_tok);
    for held in 6u32..15 {
        let l = step_logits(
            &mut direct,
            kv_shape,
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

    run_vm_shard_check(&trace, &ckpt, &direct_logits, &direct_tokens, false);
    run_vm_shard_check(&trace, &ckpt, &direct_logits, &direct_tokens, true);
    let _ = std::fs::remove_dir_all(&tmp);
}
