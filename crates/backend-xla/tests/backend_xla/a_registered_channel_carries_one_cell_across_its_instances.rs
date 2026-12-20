//! A registered channel that instances of two programs carry on the device
//! (as an inferlet's sampler state between its prefill and decode programs)
//! keeps one cell in the pool's `Channel` slots: a pass of one instance sees
//! what the last pass of any other left, after the one that last held the
//! cell closed too. Each pass adds one to the cell's second word and puts it
//! on a reader ring. Skipped without a PJRT plugin.

use backend_xla::store::layout::CHANNEL;
use engine::channel::{ChannelId, ChannelRegistration, ChannelSeed};
use engine::fire::{Lane, Readout};
use engine::program::{BindExtents, InstanceBinding, InstanceId, ProgramId};
use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::{GeometryClass, Stage};
use eta_ir::types::{Dtype, Shape};
use poem::{ForwardHybrid, Input, Platform, StateRows, Trace, Value, Weight, ops, trace_hybrid};
use poem_ir::Turn;

use crate::common_dit::{self, Rig, Weights, attach};

// The tiny paged model the passes fire.
const VOCAB: u32 = 64;
const WIDTH: u32 = 32;
const HEAD_DIM: u32 = 64;
const HEADS: u32 = 1;
const SM_SCALE: f32 = 0.125;
const KV_ROW: &str = "trunk.kv";

struct Tiny;

impl ForwardHybrid for Tiny {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
        spec.kv(KV_ROW, poem::Dtype::Bf16, [plane, plane], HEAD_DIM);
        spec
    }

    fn forward(&self, inputs: Input) {
        let w = |name: &str, out: u32, inner: u32| {
            Weight::sym(name, [u64::from(out), u64::from(inner)], poem::Dtype::Bf16)
        };
        let table = Weight::sym(
            "embed",
            [u64::from(VOCAB), u64::from(WIDTH)],
            poem::Dtype::Bf16,
        );
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        let q = ops::linear::matmul(&x, &w("q", HEAD_DIM, WIDTH));
        let k = ops::linear::matmul(&x, &w("k", HEAD_DIM, WIDTH));
        let v = ops::linear::matmul(&x, &w("v", HEAD_DIM, WIDTH));
        let (q, k) = both(ops::elemwise::rope(
            &q,
            &inputs.positions(),
            HEAD_DIM,
            10_000.0,
            Turn::Full { interleaved: false },
            Some(&k),
            None,
        ));
        let pages = inputs.kv(KV_ROW);
        ops::attn::kv_append(
            &k,
            Some(&v),
            pages,
            &inputs.write_page(KV_ROW),
            &inputs.write_offset(KV_ROW),
        );
        let plan = ops::attn::plan(&inputs, HEADS, HEADS, HEAD_DIM, None);
        let o = ops::attn::paged(
            &q,
            &plan,
            pages,
            HEAD_DIM,
            HEADS,
            SM_SCALE,
            ops::attn::PagedOpts::default(),
        )
        .unwrap()
        .0;
        let h = ops::linear::matmul(&o, &w("o", WIDTH, HEAD_DIM));
        let logits = ops::linear::matmul(&h, &w("head", VOCAB, WIDTH));
        poem::output("logits", &logits, None);
    }
}

fn plan() -> Trace {
    trace_hybrid("tiny-paged", &Tiny, Platform::Xla)
}

/// A rope's queries and the keys it was given.
fn both((q, k): (Value, Option<Value>)) -> (Value, Value) {
    (q, k.expect("a rope given keys turns them"))
}

/// A lane of `tokens` on `pages` of the kv list `kv` past `held` keys.
fn host_lane(
    kv: engine::chunk::ShapeId,
    slot: u32,
    tokens: Vec<u32>,
    pages: Vec<u32>,
    held: u32,
) -> Lane {
    let mut lane = Lane {
        slot,
        word: 0,
        tokens,
        readout: Readout::Last,
        ..Lane::default()
    };
    lane.tables.push((kv, pages));
    lane.kv.held = held;
    lane
}

const COUNTER: ChannelId = ChannelId(900);
const SEED: [u32; 2] = [7, 100];

/// Takes the counter, adds `[0, 1]`, and puts the sum back and on the
/// reader ring.
fn counter() -> TraceContainer {
    TraceContainer {
        names: vec!["logits".to_string()],
        channels: vec![
            ChannelDecl {
                shape: Shape::vector(2),
                dtype: ChanDType::Concrete(Dtype::U32),
                capacity: 1,
                host_role: HostRole::None,
                seeded: true,
            },
            ChannelDecl {
                shape: Shape::vector(2),
                dtype: ChanDType::Concrete(Dtype::U32),
                capacity: 2,
                host_role: HostRole::Reader,
                seeded: false,
            },
        ],
        ports: Vec::new(),
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops: vec![
                Op::ChanTake(0),
                Op::Iota { len: 2 },
                Op::Add(0, 1),
                Op::ChanPut { chan: 0, value: 2 },
                Op::ChanPut { chan: 1, value: 2 },
            ],
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bind(rig: &mut Rig, program: ProgramId, seeded: bool) -> InstanceId {
    let out = rig.channel_of(vec![2], Dtype::U32, HostRole::Reader);
    engine::Programs::bind(
        &mut rig.engine,
        &InstanceBinding {
            instance_chunks: None,
            program,
            channels: vec![COUNTER, out],
            seeds: if seeded {
                vec![ChannelSeed {
                    channel: 0,
                    bytes: words(&SEED),
                }]
            } else {
                Vec::new()
            },
            geometry: GeometryClass::Host,
            device_resolved: Default::default(),
            instance_slots: Vec::new(),
            // The counter's ring is the registered channel's: the runtime
            // takes none for it here.
            ring_slots: Vec::new(),
            adapter_slots: Vec::new(),
            extents: BindExtents::default(),
            scratch: engine::ScratchPlace::None,
            pair: engine::ScratchPlace::None,
            pair_generation: 0,
        },
    )
    .expect("an instance bound to the registered counter binds")
    .id
}

/// One pass of `instance` on a lane of one token: the count it put.
fn pass(rig: &mut Rig, instance: InstanceId, page: u32) -> u32 {
    let kv = crate::common_llm::Refs::of_facts(rig.loaded.caps.chunks.clone())
        .shapes(|s| s.role == engine::chunk::SlotRole::State)[0]
        .id;
    rig.fire(
        vec![host_lane(kv, 1, vec![3], vec![page], 0)],
        vec![attach(0, instance)],
        Vec::new(),
    );
    let bytes = engine::Channels::take(&mut rig.engine, instance, 1)
        .expect("the reader ring reads")
        .expect("the pass put a cell");
    let cell: Vec<u32> = (bytes.as_chunks::<4>().0.iter())
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    assert_eq!(cell[0], SEED[0], "the first word rides unchanged");
    cell[1]
}

fn contiguous(refs: &mut crate::common_llm::Refs, n: u32) -> Vec<u32> {
    let mut got: Vec<u32> = (0..n).map(|_| refs.take(CHANNEL)).collect();
    got.sort_unstable();
    assert!(
        got.windows(2).all(|w| w[1] == w[0] + 1),
        "one contiguous run: {got:?}"
    );
    got
}

#[test]
fn a_registered_channel_carries_one_cell_across_its_instances() {
    let Some(_device) = common_dit::device() else {
        return;
    };
    let plan = plan();
    let weights = Weights::random(&plan, 17);
    let mut rig = Rig::load(plan, &weights, 64, vec![1, 2, 16, 32, 64], None);
    let mut refs = crate::common_llm::Refs::of_facts(rig.loaded.caps.chunks.clone());
    let kv = refs.shapes(|s| s.role == engine::chunk::SlotRole::State)[0].id;
    let page = refs.take(kv);

    let mut registration = ChannelRegistration {
        id: COUNTER,
        shape: vec![2],
        dtype: ChanDType::Concrete(Dtype::U32),
        host_role: HostRole::None,
        seeded: true,
        capacity: 1,
        ..ChannelRegistration::default()
    };
    let ring = engine::Channels::ring_facts(&rig.engine, &registration)
        .expect("the engine answers")
        .expect("a channel an instance may carry keeps its ring in Channel slots");
    assert_eq!(ring.footprint.slots, 1, "one 1 KiB slot holds the cell");
    registration.slots = contiguous(&mut refs, ring.footprint.slots);
    engine::Channels::open(&mut rig.engine, &registration)
        .expect("the counter registers over its slots");

    // Two programs of one content, as an inferlet's prefill and decode
    // programs share their sampler's channel.
    let first = rig.register(counter());
    let second = rig.register(counter());
    let facts = engine::Programs::facts(&rig.engine, first).expect("the program's facts");
    assert!(
        facts.rings.iter().any(|r| r.channel == 0),
        "the counter is carried on the device: {facts:?}"
    );

    let x = bind(&mut rig, first, true);
    let y = bind(&mut rig, second, false);
    let device0 = rig.engine.guest_passes();
    let mut counts = vec![pass(&mut rig, x, page), pass(&mut rig, x, page)];
    counts.push(pass(&mut rig, y, page));

    // `y` closes holding the cell; a fresh instance carries on from it.
    engine::Programs::close(&mut rig.engine, y).expect("y closes");
    let z = bind(&mut rig, first, true);
    counts.push(pass(&mut rig, z, page));
    counts.push(pass(&mut rig, x, page));
    let device1 = rig.engine.guest_passes();
    let want: Vec<u32> = (1..=counts.len() as u32).map(|k| SEED[1] + k).collect();
    assert_eq!(
        counts, want,
        "every pass sees the last pass of any instance bound to the counter"
    );
    assert_eq!(
        device1 - device0,
        counts.len() as u64,
        "every pass ran on the device"
    );
}
