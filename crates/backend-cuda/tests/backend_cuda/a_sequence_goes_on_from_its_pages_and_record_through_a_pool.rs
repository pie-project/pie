#![cfg(feature = "device")]
//! A sequence moved through a pool goes on where it stood: its pages, and
//! beside them its record, the state no page holds, read off one load's slots
//! (`read_slots`) and written into another's (`write_slots`). Its pages alone
//! are refused.

use std::sync::{Arc, mpsc};

use crate::common_encoder::{Weights, contract_for};
use backend_cuda::Graphs;
use engine::chunk::{ShapeId, SlotKind, SlotRole};
use engine::fire::{FrameSubmission, KvDelta, Lane, LaneRecord, Readout, Step, TOP_RUNG};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use engine::wire::PageKind;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops};
use shard::{Shard, ShardCore};

const VOCAB: u32 = 64;
const WIDTH: u64 = 128;
const HEAD_DIM: u32 = 64;
const HEADS: u32 = 2;
const KV_ROW: &str = "kv";
const STATE_ROW: &str = "state";
const TAPS: u32 = 4;
const PAGE: u32 = 16;

/// One attention layer, and a convolution over the rows a lane's state holds.
struct Micro;

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
        spec.kv(KV_ROW, Dtype::Bf16, [plane, plane], HEAD_DIM);
        spec.state(STATE_ROW, [u64::from(TAPS), WIDTH], Dtype::Bf16);
        spec
    }

    fn forward(&self, inputs: Input) {
        let w = |name: &str, out: u64, inner: u64| Weight::sym(name, [out, inner], Dtype::Bf16);
        let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
        let table = w("embed", u64::from(VOCAB), WIDTH);
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        let mixed = ops::ssm::causal_conv1d(
            &x,
            &w("conv", WIDTH, u64::from(TAPS)),
            None,
            inputs.state(STATE_ROW),
            TAPS,
        );
        let x = ops::elemwise::add(&x, &mixed);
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
            &q, &inputs, KV_ROW, HEADS, HEADS, HEAD_DIM, 0.125, None, None, None, true, None, None,
            false, false,
        );
        let h = ops::elemwise::add(&x, &ops::linear::matmul(&a, &w("o", WIDTH, plane)));
        let h = ops::gather::gather_rows(&h, &inputs.readout_rows());
        poem::output("logits", &ops::linear::lm_head(&h, &table), None);
    }
}

/// A pool on a port of its own, until what is answered beside it is dropped.
fn pool() -> (String, mpsc::Sender<()>) {
    let (ready, address) = mpsc::channel();
    let (stop, stopped) = mpsc::channel::<()>();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("the pool's runtime");
        let listener = rt
            .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
            .expect("a port");
        ready
            .send(listener.local_addr().expect("its address").to_string())
            .expect("the test waits");
        rt.spawn(transport::tcp::serve(
            listener,
            Arc::new(pool::Pool::new(64 << 20)),
        ));
        let _ = stopped.recv();
    });
    (address.recv().expect("the pool answers"), stop)
}

struct Load {
    shard: Shard,
    kv: ShapeId,
}

impl Load {
    fn of(path: &std::path::Path, pages: &[u32], record: u32) -> Load {
        let boot = backend_cuda::DeviceBoot {
            knobs: backend_cuda::Knobs {
                pin: Some((Graphs::Off, None)),
                ..backend_cuda::Knobs::default()
            },
            ..backend_cuda::DeviceBoot::default()
        };
        let engine = backend_cuda::open(boot, contract_for).expect("the engine opens");
        let mut shard = Shard::local(Box::new(ShardCore::new(engine)));
        let loaded = shard
            .load(LoadRequest {
                trace: poem::trace_hybrid("record-through-a-pool", &Micro, Platform::Cuda),
                checkpoint: Checkpoint::Path(path.to_path_buf()),
                budgets: Budgets {
                    max_lanes: 4,
                    max_tokens: 64,
                    buckets: vec![1, 16, 64],
                    page_size: PAGE,
                    max_context: 128,
                    slots: 4,
                    ..Budgets::default()
                },
                residency: Residency {
                    device_kv_budget: Some(crate::POOL),
                    ..Residency::default()
                },
                ordinal: 0,
                frames_in_flight: 1,
                steps: Default::default(),
                contract: None,
            })
            .expect("the shard loads");
        let kv = (loaded.caps.chunks.shapes.iter())
            .find(|s| s.role == SlotRole::State && matches!(s.kind, SlotKind::List { .. }))
            .expect("the load pages its kv")
            .id;
        shard.alloc_pages(PageKind::Kv, pages).expect("its pages");
        shard
            .alloc_pages(PageKind::Record, &[record])
            .expect("its record");
        Load { shard, kv }
    }

    fn fire(&mut self, tokens: &[u32], held: u32, pages: &[u32], record: u32) -> Vec<u32> {
        let end = held + tokens.len() as u32;
        let lane = Lane {
            slot: 0,
            tokens: tokens.to_vec(),
            positions: (held..end).collect(),
            kv: KvDelta {
                held,
                folded: held,
                write_end: end,
                readable: held,
                set: 0,
            },
            readout: Readout::Last,
            tables: vec![(self.kv, pages.to_vec())],
            // (its id: the shard's pool names its pieces)
            record: LaneRecord::Pieces(vec![(ShapeId(u32::MAX), vec![[record, record]])]),
            ..Lane::default()
        };
        let step = Step {
            lanes: vec![lane],
            ..Step::default()
        };
        let mut ticket =
            (self.shard.submit(&FrameSubmission::of(TOP_RUNG, step))).expect("the sequence fires");
        self.shard.settle_frame(&mut ticket).expect("it settles");
        let logits = &ticket.steps[0].readouts[0].values;
        assert_eq!(logits.len(), VOCAB as usize);
        logits.iter().map(|v| v.to_bits()).collect()
    }
}

#[test]
fn a_sequence_goes_on_from_its_pages_and_record_through_a_pool() {
    if !crate::common::require_device() {
        return;
    }
    let trace = poem::trace_hybrid("record-through-a-pool", &Micro, Platform::Cuda);
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 7301).write(dir.path());
    let (pool, _stop) = pool();
    let prompt: Vec<u32> = (0..2 * PAGE).map(|t| (t * 7 + 3) % VOCAB).collect();
    let keys = [[0xA1u8; 32], [0xB2u8; 32]];

    let mut home = Load::of(&path, &[500, 501, 502], 7);
    home.fire(&prompt, 0, &[500, 501, 502], 7);
    let alone = (home.shard).export_kv_to_pool(&pool, &keys, &[500, 501], None);
    let alone = alone.expect_err("its pages alone are not the sequence");
    assert!(alone.to_string().contains("record"), "{alone}");
    let (sent, layouts) = (home.shard)
        .export_kv_to_pool(&pool, &keys, &[500, 501], Some(7))
        .expect("the sequence is sent");
    assert!(sent > 0);

    // Another load, its pages and record under ids of their own.
    let mut away = Load::of(&path, &[600, 601, 602], 9);
    let came = (away.shard)
        .import_kv_from_pool(&pool, &layouts, &keys, &[600, 601], Some(9))
        .expect("the sequence lands");
    assert_eq!(came, sent);
    for (at, token) in [11u32, 4, 29].into_iter().enumerate() {
        let held = 2 * PAGE + at as u32;
        assert_eq!(
            away.fire(&[token], held, &[600, 601, 602], 9),
            home.fire(&[token], held, &[500, 501, 502], 7),
            "step {at} answers as where it came from"
        );
    }
}
