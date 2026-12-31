//! A context the model declares is served as far as half of the state seats
//! it, and costs a load nothing it has without one. No device is opened: the
//! loads are fitted to stated ones.

use std::sync::atomic::{AtomicU32, Ordering};

use backend_gpu::named::{Facts, Named};
use backend_gpu::serve::{Boot, Seats, Shell};
use poem::ops::{attn, elemwise, gather, linear};
use poem::{Dtype, ForwardHybrid, Input, StateRows, Weight, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::Trace;

use crate::backend;

const WIDTH: u32 = 256;
const HEADS: u32 = 4;
const HEAD_DIM: u32 = 64;
const PLANES: [&str; 5] = ["embed", "k", "o", "q", "v"];
/// The context served where nothing declares or states one.
const DEFAULT: u32 = 4096;
/// The bytes a page of 16 tokens' keys and values takes in the pool: 16 KiB,
/// at the odd number of KiB its stride is stepped to.
const PAGE: u64 = 17 << 10;
const MIB: u64 = 1 << 20;

/// One attention layer: a kilobyte of kv a token.
pub(super) struct Layer;

pub(super) fn plane(name: &str) -> Weight {
    Weight::sym(name, [u64::from(WIDTH); 2], Dtype::Bf16)
}

impl ForwardHybrid for Layer {
    fn states(&self) -> StateRows {
        let mut rows = StateRows::new();
        rows.kv("kv", Dtype::Bf16, [u64::from(WIDTH); 2], HEAD_DIM);
        rows
    }

    fn forward(&self, inputs: Input) {
        layer(&inputs, None, false);
    }
}

/// [`Layer`], its rows read through a window of so many tokens.
struct Sliding(u32);

impl ForwardHybrid for Sliding {
    fn states(&self) -> StateRows {
        let mut rows = StateRows::new();
        rows.kv("kv", Dtype::Bf16, [u64::from(WIDTH); 2], HEAD_DIM)
            .window(self.0);
        rows
    }

    fn forward(&self, inputs: Input) {
        layer(&inputs, Some(self.0), false);
    }
}

/// The layer's forward, its rows read through `window` and, where `masks`,
/// as their lane's mask admits.
pub(super) fn layer(inputs: &Input, window: Option<u32>, masks: bool) {
    let table = plane("embed");
    let x = gather::embed(&inputs.tokens(), &table, WIDTH);
    let [k, q, v] = ["k", "q", "v"].map(|name| linear::matmul(&x, &plane(name)));
    attn::kv_append(
        &k,
        Some(&v),
        inputs.kv("kv"),
        &inputs.write_page("kv"),
        &inputs.write_offset("kv"),
    );
    let read = attn::attend(
        &q, inputs, "kv", HEADS, HEADS, HEAD_DIM, 0.125, window, None, None, masks, None, None,
        false, false,
    );
    let x = elemwise::add(&x, &linear::matmul(&read, &plane("o")));
    let x = gather::gather_rows(&x, &inputs.readout_rows());
    poem::output("logits", &linear::lm_head(&x, &table), None);
}

/// The weights a program of these reads, written down once, all of them zero.
pub(crate) struct Stored {
    dir: std::path::PathBuf,
    contract: checkpoint::contract::ModelContract,
    /// Whether a load of them holds what it streams for its life.
    held: bool,
    /// The adapters a load of them seats.
    adapters: engine::Adapters,
}

impl Stored {
    pub(crate) fn new(weights: &[Weight]) -> Stored {
        static WRITTEN: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "pie-{}-stored-{}-{}",
            backend::NAME,
            std::process::id(),
            WRITTEN.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("a scratch directory");
        let container = dir.join("weights.zt");
        let mut writer = ztensor::Writer::create(&container).expect("the container opens");
        // (a container lists its objects by name)
        let mut named: Vec<&Weight> = weights.iter().collect();
        named.sort_by(|a, b| a.name.cmp(&b.name));
        for weight in named {
            let zeros = vec![0; 2 * weight.shape.iter().product::<u64>() as usize];
            (writer.add(
                &*weight.name,
                weight.shape.clone(),
                ztensor::Leaf::BF16,
                &zeros,
            ))
            .expect("a plane lands");
        }
        writer.finish().expect("the container closes");
        let source = ztensor::Source::open(&container).expect("the container opens");
        let mut builder = poem::import::Builder::new(&source, 1, backend::PLATFORM);
        for weight in weights {
            builder.read_own(weight).expect("a plane is read");
        }
        let contract = builder.build().expect("the contract builds");
        Stored {
            dir,
            contract,
            held: false,
            adapters: engine::Adapters::default(),
        }
    }

    /// These, their loads seating `adapters`.
    pub(super) fn adapting(mut self, adapters: engine::Adapters) -> Stored {
        self.adapters = adapters;
        self
    }

    /// Their contract, and where they lie.
    pub(super) fn parts(&self) -> (&checkpoint::contract::ModelContract, std::path::PathBuf) {
        (&self.contract, self.dir.join("weights.zt"))
    }

    /// These, held by their loads.
    pub(crate) fn held(mut self) -> Stored {
        self.held = true;
        self
    }

    /// What a load of `trace` serves, its voxel ceiling `voxels`, on a device
    /// that holds `taken` bytes more once the load is named.
    pub(super) fn seats(
        &self,
        trace: Trace,
        voxels: Option<VoxelLadder>,
        device: (Facts, u64),
        context: u32,
        declared: Option<u32>,
    ) -> Result<Seats, String> {
        self.seats_of(
            trace,
            Budget::new(64, 1024),
            voxels,
            device,
            context,
            declared,
        )
    }

    /// [`Stored::seats`] of a load asked for `budget`.
    pub(crate) fn seats_of(
        &self,
        trace: Trace,
        budget: Budget,
        voxels: Option<VoxelLadder>,
        device: (Facts, u64),
        context: u32,
        declared: Option<u32>,
    ) -> Result<Seats, String> {
        self.seats_in(1, trace, budget, voxels, device, context, declared)
    }

    /// [`Stored::seats_of`] of a load of `slots` slots.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn seats_in(
        &self,
        slots: u32,
        trace: Trace,
        budget: Budget,
        voxels: Option<VoxelLadder>,
        (facts, taken): (Facts, u64),
        context: u32,
        declared: Option<u32>,
    ) -> Result<Seats, String> {
        let device = backend::DeviceBoot::default();
        Shell::<Named<backend::Api>>::seats_beside(
            Boot {
                trace,
                contract: &self.contract,
                checkpoint: &self.dir.join("weights.zt"),
                budget,
                patches: None,
                voxels,
                profile: None,
                page_size: 16,
                context,
                declared,
                slots,
                runahead: engine::runahead::Runahead::F1,
                device: &device,
                residency: engine::load::Residency {
                    weights_held: self.held,
                    adapters: self.adapters.clone(),
                    ..Default::default()
                },
                handed: None,
                check: None,
                places_programs: true,
            },
            facts,
            backend::tuning(),
            taken,
        )
        .map_err(|why| why.to_string())
    }
}

impl Drop for Stored {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// The layer's weights.
pub(super) fn layer_weights() -> Vec<Weight> {
    PLANES.map(plane).to_vec()
}

/// [`layer_weights`], written down.
pub(super) fn layer_stored() -> Stored {
    Stored::new(&layer_weights())
}

/// What a load serves on a device of `capacity` bytes at `context`, of a
/// model that declares `declared`.
fn seats(capacity: u64, context: u32, declared: Option<u32>) -> Result<Seats, String> {
    let trace = trace_hybrid("declared", &Layer, backend::PLATFORM);
    let device = Facts::roomy().of_capacity(capacity);
    layer_stored().seats(trace, None, (device, 0), context, declared)
}

#[test]
fn a_declared_context_takes_half_of_the_state_and_nothing_else() {
    let capacity = 512 * MIB;
    let today = seats(capacity, DEFAULT, None).expect("the default is served");
    let state = |seats: &Seats| {
        let pool = &seats.pool;
        let act = pool.act_chunks.last().map_or(0, |&(_, chunks)| chunks);
        u64::from(pool.total_chunks - act) * pool.chunk_bytes
    };
    let half = state(&today) / 2;
    // one that half of the state seats is served whole
    let whole = seats(capacity, DEFAULT, Some(32_768)).expect("served whole");
    assert_eq!(whole.context, 32_768);
    // a longer one is what half of it seats, in whole pages
    let cut = seats(capacity, DEFAULT, Some(1 << 20)).expect("served in part");
    // the top, the lanes and the pool short lanes are seated in stay
    for longer in [&whole, &cut] {
        assert_eq!((longer.top, longer.lanes), (today.top, today.lanes));
        assert_eq!(longer.pool, today.pool, "{} tokens", longer.context);
    }
    let bytes = u64::from(cut.context / 16) * PAGE;
    // (the null chunk, and the last one's rest)
    let slack = 2 * cut.pool.chunk_bytes;
    assert!(
        bytes <= half && bytes + slack >= half,
        "{} tokens of {bytes} bytes, half of the state {half}, in {:?}",
        cut.context,
        cut.pool
    );
    // a stated one is served or refused, never cut
    let stated = seats(capacity, 1 << 20, None).expect_err("past the device");
    assert!(stated.contains("max_context"), "{stated}");
}

/// Of a model read through a window: one shorter than the default leaves the
/// pool as it is too; one the default keeps whole is laid as rings under a
/// longer context, another pool, with no lane and no row of its top lost.
#[test]
fn a_declared_context_past_a_window_costs_no_lane() {
    let seats = |window: u32, declared: Option<u32>| {
        let trace = trace_hybrid("declared", &Sliding(window), backend::PLATFORM);
        let device = Facts::roomy().of_capacity(512 * MIB);
        (layer_stored().seats(trace, None, (device, 0), DEFAULT, declared))
            .unwrap_or_else(|why| panic!("a window of {window}, {declared:?}: {why}"))
    };
    for window in [1024, 2 * DEFAULT] {
        let (today, longer) = (seats(window, None), seats(window, Some(32_768)));
        assert_eq!(longer.context, 32_768, "a window of {window}");
        assert_eq!(
            (longer.top, longer.lanes),
            (today.top, today.lanes),
            "{window}"
        );
        if window < DEFAULT {
            // (a list of no bytes holds every page of a sequence in one chunk,
            // so what it holds follows the context, and takes nothing)
            let mut paged = (longer.pool.shapes.iter()).filter(|shape| shape.slot_bytes == 0);
            assert!(
                paged.all(|shape| shape.slots_per_chunk >= longer.context.div_ceil(16)),
                "{:?}",
                longer.pool
            );
            let laid = |mut pool: engine::chunk::ChunkFacts| {
                pool.shapes.retain(|shape| shape.slot_bytes > 0);
                pool
            };
            assert_eq!(laid(longer.pool), laid(today.pool), "a window of {window}");
        }
    }
}

/// The layer beside a reading of a token table as large as the rest, which a
/// load holds in its pool.
struct Tabled;

const ROWS: u64 = 1024;
const WIDE: u64 = 8192;

fn table() -> Weight {
    Weight::sym("table", [ROWS, WIDE], Dtype::Bf16)
}

impl ForwardHybrid for Tabled {
    fn states(&self) -> StateRows {
        Layer.states()
    }

    fn forward(&self, inputs: Input) {
        let x = gather::embed(&inputs.tokens(), &table(), ROWS as u32);
        let x = gather::slice(&x, 0, 8);
        poem::output("read", &elemwise::add(&x, &x), None);
        layer(&inputs, None, false);
    }
}

/// Whatever a model declares, its load's top, lanes, ceiling, stage and the
/// weights its pool holds are those it has at the default context, on a
/// device of any size; a longer context is served of what they leave. Of a
/// window as wide as the default's, which a longer one lays as rings, their
/// fires' own rows in a wider span and their sets in larger chunks; and of a
/// table beside the state in one pool.
#[test]
fn a_declared_context_moves_nothing_a_load_has_at_the_default() {
    let tables = Stored::new(&[&PLANES.map(plane)[..], &[table()]].concat()).held();
    let planes = layer_stored().held();
    let sliding = || trace_hybrid("declared", &Sliding(DEFAULT), backend::PLATFORM);
    let tabled = || trace_hybrid("declared", &Tabled, backend::PLATFORM);
    let sizes = || (24..128).step_by(2).chain((128..=512).step_by(32));
    for (what, stored, trace) in [
        ("window", &planes, &sliding as &dyn Fn() -> Trace),
        ("table", &tables, &tabled),
    ] {
        let (mut longer, mut held, mut streamed) = (0, 0, 0);
        // (each size, what it serves of the context or why it serves none)
        let mut seen = Vec::new();
        for mib in sizes() {
            let seats = |declared| {
                let device = Facts::roomy().of_capacity(mib * MIB);
                stored.seats(trace(), None, (device, 0), DEFAULT, declared)
            };
            let today = match seats(None) {
                Ok(today) => today,
                Err(why) => {
                    seen.push((mib, Err(why)));
                    continue;
                }
            };
            let served = seats(Some(32_768))
                .unwrap_or_else(|why| panic!("{what}, {mib} MiB serve the default: {why}"));
            let whole = |seats: &Seats| seats.pool.weights.iter().all(|w| w.seated.is_some());
            let of = |seats: &Seats| {
                let chosen = (seats.top, seats.lanes, seats.voxels, seats.staged);
                (chosen, whole(seats))
            };
            assert_eq!(
                of(&served),
                of(&today),
                "{what}, {mib} MiB, {}",
                served.context
            );
            assert!(served.context >= today.context, "{what}, {mib} MiB");
            // one too long to cost nothing gives way to one close below it:
            // no shorter one declared is served longer (at every eighth size,
            // each of them one load more)
            let shorter: &[u32] = match mib % 16 {
                0 => &[8192, 16_384, 24_576],
                _ => &[],
            };
            for &less in shorter {
                let shorter = seats(Some(less)).expect("the default is served");
                assert!(
                    served.context + 32_768 / 16 >= shorter.context,
                    "{what}, {mib} MiB: {} of 32768, {} of {less}",
                    served.context,
                    shorter.context
                );
            }
            seen.push((mib, Ok((served.context, served.top, served.lanes))));
            longer += u32::from(served.context > today.context);
            held += u32::from(whole(&today));
            streamed += u32::from(!whole(&today));
        }
        assert!(
            longer > 0,
            "{what}: some device serves a longer context: {seen:?}"
        );
        assert!(
            held > 0,
            "{what}: some device holds what there is: {seen:?}"
        );
        assert!(
            what == "window" || streamed > 0,
            "some device is short of the table: {seen:?}"
        );
    }
}

#[test]
fn a_device_short_of_a_longer_context_serves_the_default() {
    // (the least device the default is laid on whole)
    let laid = |mib: u64| seats(mib * MIB, DEFAULT, None);
    let least = (8..256)
        .find(|&mib| laid(mib).is_ok())
        .expect("one is laid");
    for mib in [least, least + 1, least + 4] {
        let today = laid(mib).expect("laid");
        let longer = seats(mib * MIB, DEFAULT, Some(1 << 18)).expect("no load is lost to it");
        assert!(longer.context >= DEFAULT);
        assert_eq!(
            (longer.top, longer.lanes, longer.pool),
            (today.top, today.lanes, today.pool),
            "{mib} MiB"
        );
    }
}
