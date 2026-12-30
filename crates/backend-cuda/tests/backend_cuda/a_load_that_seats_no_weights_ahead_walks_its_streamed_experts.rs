//! A load whose pool holds its routed experts whole, but that seats none of
//! them before it arms (not told its weights are held, its experts on a
//! pinned host copy), fires them streamed until a runtime holds them. Its
//! size-only walk sizes those fires as well as the held ones: every prompt
//! width fires, where a walk of the held tables alone laid no slab for the
//! streamed select's route order. Told its weights are held, the same load
//! fires every width as before; and so does one told held whose budget
//! leaves its pool short of the experts whole, which fires them streamed
//! though its walk, run before the pool is fitted, found the pool whole;
//! and one whose room would hold the experts beside the fires only by
//! leaving no rung room for one sequence, which streams them.

use std::path::{Path, PathBuf};

use crate::common::contract_of;
use backend_cuda::Lane;
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_ir::Trace;

/// gpt-oss's miniature: MXFP4 routed banks, each with its expert bias,
/// the rest bf16.
const ROW: &str = "gpt_oss(experts=16,layers=5,size=20b)-bf16-mxfp4-kv-bf16";
const CEILING: u32 = 256;
const CONTEXT: u32 = 1024;
/// The widest prompt fired.
const WIDEST: u32 = 160;
/// What the load may take past what its process holds as it begins: it seats
/// the miniature's resident weight tier (2.4 GiB), a working set and what the
/// driver takes for the load's kernels (0.7 GB on an A6000), and leaves its
/// pool short of the routed experts whole (they take 1 GiB): gpt-oss-20b's
/// server boot on a 16 GB budget, scaled down. Before its walk sized the
/// streamed fires, this load refused every prompt past four rows.
const SHORT_ROOM: u64 = 4_000_000_000;
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The trace's planes seeded by name, as floats: a packed plane as the bf16
/// it is encoded from (its scales made with it), for the import to encode.
fn write_floats(path: &Path, trace: &Trace) {
    let made: std::collections::BTreeSet<String> = trace
        .params
        .iter()
        .filter(|param| !matches!(param.dtype, Dtype::Bf16 | Dtype::F32))
        .flat_map(|param| {
            [
                poem::scales_name(&param.name),
                poem::biases_name(&param.name),
                poem::global_scales_name(&param.name),
            ]
        })
        .collect();
    let mut planes: Vec<_> = trace
        .params
        .iter()
        .filter(|param| !made.contains(&param.name))
        .collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    let mut writer = ztensor::Writer::create(path).expect("the checkpoint opens");
    for param in planes {
        let shape = poem::Weight::of_plane(param).shape;
        let count = shape.iter().product::<u64>() as usize;
        let norm = crate::common::is_norm_plane(&param.name);
        let wide = param.dtype == Dtype::F32;
        let leaf = if wide {
            ztensor::Leaf::F32
        } else {
            ztensor::Leaf::BF16
        };
        let bytes = crate::common::seeded_plane(&param.name, count, norm, wide);
        writer
            .add(param.name.as_str(), shape, leaf, &bytes)
            .unwrap_or_else(|why| panic!("`{}`: {why}", param.name));
    }
    writer.finish().expect("the checkpoint closes");
}

/// [`ROW`]'s trace: the miniature's program, its experts MXFP4.
fn traced() -> Trace {
    let program = poem_compiler::catalog::open_spelled(
        &poem::star::Source::dir(poem_compiler::catalog::models_dir()),
        "gpt_oss(experts=16,layers=5,size=20b)",
    )
    .unwrap_or_else(|why| panic!("the miniature's program opens: {}", why.0));
    let mut knobs = poem::star::Knobs {
        kv: Some(Dtype::Bf16),
        compute: Some(Dtype::Bf16),
        ..poem::star::Knobs::default()
    };
    for weight in program.named("experts") {
        let stored = poem::Precision::of(Dtype::Mxfp4);
        knobs.precisions.insert(weight, stored);
    }
    let trace = program
        .trace(ROW, Platform::Cuda, &knobs)
        .unwrap_or_else(|why| panic!("{ROW} traces: {why:#}"));
    let deploy = poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16);
    poem_compiler::catalog::lowered(trace, &deploy).unwrap_or_else(|why| panic!("{ROW}: {why}"))
}

fn load(trace: &Trace, artifact: &Path, held: bool, budget: Option<u64>) -> backend_cuda::Shell {
    let knobs = backend_cuda::Knobs {
        weights_held: held,
        ..backend_cuda::Knobs::default()
    };
    let contract = {
        let source = ztensor::Source::open(artifact).expect("the artifact opens");
        poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
            .expect("the artifact holds the trace's planes")
    };
    let target =
        checkpoint::plan::StorageTarget::for_backend(checkpoint::types::BackendKind::Cuda, 0, 1);
    let prospect = backend_cuda::weights::prospect(trace, &contract, artifact, target)
        .unwrap_or_else(|why| panic!("{ROW}: {why}"));
    backend_cuda::Shell::load(backend_cuda::Boot {
        voxels: None,
        trace: trace.clone(),
        contract: &contract,
        checkpoint: artifact,
        budget: Budget::new(4, CEILING),
        patches: backend_cuda::tune::patches(trace, 4),
        page_size: 16,
        context: CONTEXT,
        slots: 4,
        kv_budget: None,
        allowance: engine::Allowance { budget },
        context_declared: false,
        ordinal: 0,
        knobs,
        cache_dir: None,
        runahead: engine::runahead::Runahead::F1,
        residency: backend_cuda::experts::Plan::cut(&prospect.ranking),
        world: backend_cuda::World::default(),
        expert: backend_cuda::World::default(),
        comm: core::ptr::null_mut(),
        steps: engine::StepRules::runtime(),
    })
    .unwrap_or_else(|why| panic!("{ROW} loads: {why}"))
}

/// A one-lane prompt of `width` tokens.
fn prompt(
    trace: &Trace,
    shell: &mut backend_cuda::Shell,
    width: u32,
) -> backend_cuda::Result<Vec<Vec<f32>>> {
    shell.open(0).expect("the slot opens");
    let tokens: Vec<u32> = (0..width).map(|at| (at * 7 + 3) % 1000).collect();
    let lane = Lane {
        slot: 0,
        word: trace.facts.word(&Request::new(width, false)),
        tokens: &tokens,
    };
    shell.fire(&[lane])
}

/// The prompt widths, 1 to [`WIDEST`], whose one-lane fire is refused
/// under a load `held` or not, laid as a tuning load lays it
/// (`backend_cuda::tune::load_traced`: the device's whole room its own).
fn refused(trace: &Trace, artifact: &Path, held: bool, budget: Option<u64>) -> Vec<(u32, String)> {
    let mut shell = load(trace, artifact, held, budget);
    (1..=WIDEST)
        .filter_map(|width| {
            let why = prompt(trace, &mut shell, width).err()?;
            Some((width, why.to_string()))
        })
        .collect()
}

#[test]
fn a_load_that_seats_no_weights_ahead_walks_its_streamed_experts() {
    if !crate::common::require_device() {
        return;
    }
    let trace = traced();
    assert!(
        trace.params.iter().any(|param| param.dtype == Dtype::Mxfp4),
        "{ROW} holds MXFP4 banks"
    );
    let dir = std::env::temp_dir().join(format!("pie-walked-streamed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the scratch directory is made");
    let scratch = Scratch(dir);
    let floats = scratch.0.join("floats.zt");
    write_floats(&floats, &trace);
    let artifact = scratch.0.join("serving.zt");
    checkpoint::testkit::artifact::import(
        &floats,
        &contract_of(&floats, &trace),
        &checkpoint::layout::Records::canonical(),
        &artifact,
    )
    .unwrap_or_else(|why| panic!("{ROW} imports: {why}"));
    a_prompt_s_misses_are_staged_with_its_bits_unmoved(&trace, &artifact);
    for held in [false, true] {
        let refused = refused(&trace, &artifact, held, None);
        assert!(
            refused.is_empty(),
            "told its weights are held: {held}; refused prompt widths: {refused:?}"
        );
    }
}

/// A prompt whose every expert is missed answers the same bits read over the
/// bus, with a few of a layer's experts copied into the pool first, and with
/// all of them. (The most slots first: the prompt's pages stay clear of them.)
fn a_prompt_s_misses_are_staged_with_its_bits_unmoved(trace: &Trace, artifact: &Path) {
    let mut shell = load(trace, artifact, false, None);
    let pool = shell.chunk_facts().expect("the pool is stated");
    let shape = &pool.weights[0];
    // The slots named lie from the second chunk on, backed as a runtime
    // backs what it names.
    let first = shape.slots_per_chunk;
    let chunks = (first + shape.staged).div_ceil(first);
    (shell.commit_segments(chunks.div_ceil(pool.segment_chunks))).expect("the slots are backed");
    let mut answers = Vec::new();
    for slots in [shape.staged, 3, 0] {
        let residency = engine::chunk::WeightResidency {
            staging: vec![(shape.id, (first..first + slots).collect())],
            ..Default::default()
        };
        shell
            .weight_residency(&residency)
            .expect("the slots are named");
        answers.push(prompt(trace, &mut shell, WIDEST).expect("the prompt fires"));
    }
    assert!(answers[0][0].iter().any(|logit| *logit != 0.0));
    assert!(answers[1] == answers[0] && answers[2] == answers[0]);
}

/// Told its weights are held, a load whose budget seats them in the pool
/// but not its routed experts whole fires them streamed from the start; its
/// walk, run before the pool is fitted, sizes those fires as well.
#[test]
fn a_load_whose_pool_cannot_hold_its_experts_walks_them_streamed() {
    if !crate::common::require_device() {
        return;
    }
    let trace = traced();
    let dir = std::env::temp_dir().join(format!("pie-walked-short-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the scratch directory is made");
    let scratch = Scratch(dir);
    let floats = scratch.0.join("floats.zt");
    write_floats(&floats, &trace);
    let artifact = scratch.0.join("serving.zt");
    checkpoint::testkit::artifact::import(
        &floats,
        &contract_of(&floats, &trace),
        &checkpoint::layout::Records::canonical(),
        &artifact,
    )
    .unwrap_or_else(|why| panic!("{ROW} imports: {why}"));
    // Its budget counts all the process holds on the card, which is the
    // card's and the driver's to say, not this test's.
    let _alone = crate::common::card_alone();
    let budget = crate::common::past_held(0, SHORT_ROOM).budget;
    let refused = refused(&trace, &artifact, true, budget);
    assert!(refused.is_empty(), "refused prompt widths: {refused:?}");
}
