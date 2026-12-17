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

use crate::common::fnv;
use backend_cuda::Lane;
use checkpoint::contract::ModelContract;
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
/// A device budget that seats the miniature's resident weight tier (2.4
/// GiB) and a working set, and leaves its pool short of the routed experts
/// whole (they take 1 GiB): gpt-oss-20b's server boot on a 16 GB budget,
/// scaled down. Before its walk sized the streamed fires, this load refused
/// every prompt past four rows.
const SHORT_BUDGET: u64 = 3_800_000_000;
/// A budget whose room past the resident tier (1 GiB) holds the routed
/// experts whole (1009 MiB) beside the fires, which then leaves no rung room
/// for one sequence: the load streams them instead. Before it did, the load
/// was refused, at a budget past the 3.8 GB one it serves.
const BESIDE_BUDGET: u64 = 4_200_000_000;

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
        let mut seed = fnv(&param.name);
        let values: Vec<f32> = (0..count)
            .map(|_| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
                if norm { 1.0 + 0.05 * unit } else { 0.08 * unit }
            })
            .collect();
        let (leaf, bytes): (ztensor::Leaf, Vec<u8>) = if param.dtype == Dtype::F32 {
            (
                ztensor::Leaf::F32,
                values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            )
        } else {
            (
                ztensor::Leaf::BF16,
                values
                    .iter()
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect(),
            )
        };
        writer
            .add(param.name.as_str(), shape, leaf, &bytes)
            .unwrap_or_else(|why| panic!("`{}`: {why}", param.name));
    }
    writer.finish().expect("the checkpoint closes");
}

/// The contract a container of the trace's own planes is read by.
fn contract_of(container: &Path, trace: &Trace) -> ModelContract {
    let source = ztensor::Source::open(container).expect("the container opens");
    poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
        .expect("a container of the plan's own planes is read by its own names")
}

/// The prompt widths, 1 to [`WIDEST`], whose one-lane fire is refused
/// under a load `held` or not, laid as a tuning load lays it
/// (`backend_cuda::tune::load_traced`: the device's whole room its own).
/// [`ROW`]'s trace: the miniature's program, its experts MXFP4.
fn traced() -> Trace {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(poem_compiler::catalog::models_dir()),
        "gpt_oss(experts=16,layers=5,size=20b).poem",
    )
    .expect("the miniature's program opens");
    let mut knobs = poem::star::Knobs {
        kv: Some(Dtype::Bf16),
        compute: Some(Dtype::Bf16),
        act: Some(Default::default()),
        ..poem::star::Knobs::default()
    };
    for (weight, group) in program.groups() {
        if group == "experts" {
            knobs
                .precisions
                .insert(weight.clone(), poem::Precision::of(Dtype::Mxfp4));
        }
    }
    let trace = program
        .trace(ROW, Platform::Cuda, &knobs)
        .unwrap_or_else(|why| panic!("{ROW} traces: {why:#}"));
    let deploy = poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16);
    poem_compiler::catalog::lowered(trace, &deploy).unwrap_or_else(|why| panic!("{ROW}: {why}"))
}

fn refused(trace: &Trace, artifact: &Path, held: bool, budget: Option<u64>) -> Vec<(u32, String)> {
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
    let mut shell = backend_cuda::Shell::load(backend_cuda::Boot {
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
    .unwrap_or_else(|why| panic!("{ROW} loads: {why}"));
    let mut refused = Vec::new();
    for width in 1..=WIDEST {
        shell.open(0).expect("the slot opens");
        let tokens: Vec<u32> = (0..width).map(|at| (at * 7 + 3) % 1000).collect();
        let lane = Lane {
            slot: 0,
            word: trace.facts.word(&Request::new(width, false)),
            tokens: &tokens,
        };
        if let Err(why) = shell.fire(&[lane]) {
            refused.push((width, why.to_string()));
        }
    }
    refused
}

#[test]
fn a_load_that_seats_no_weights_ahead_walks_its_streamed_experts() {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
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
        &checkpoint::layout::Records::of("cuda"),
        &[],
        &artifact,
    )
    .unwrap_or_else(|why| panic!("{ROW} imports: {why}"));
    for held in [false, true] {
        let refused = refused(&trace, &artifact, held, None);
        assert!(
            refused.is_empty(),
            "told its weights are held: {held}; refused prompt widths: {refused:?}"
        );
    }
}

/// Told its weights are held, a load whose budget seats them in the pool
/// but not its routed experts whole fires them streamed from the start; its
/// walk, run before the pool is fitted, sizes those fires as well.
#[test]
fn a_load_whose_pool_cannot_hold_its_experts_walks_them_streamed() {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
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
        &checkpoint::layout::Records::of("cuda"),
        &[],
        &artifact,
    )
    .unwrap_or_else(|why| panic!("{ROW} imports: {why}"));
    let refused = refused(&trace, &artifact, true, Some(SHORT_BUDGET));
    assert!(refused.is_empty(), "refused prompt widths: {refused:?}");
}

/// Told its weights are held, a load whose room holds the routed experts
/// beside the fires, but with no rung left room for one sequence then,
/// streams them and fires every width.
#[test]
fn a_load_whose_banks_leave_no_rung_room_streams_them() {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }
    let trace = traced();
    let dir = std::env::temp_dir().join(format!("pie-walked-beside-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the scratch directory is made");
    let scratch = Scratch(dir);
    let floats = scratch.0.join("floats.zt");
    write_floats(&floats, &trace);
    let artifact = scratch.0.join("serving.zt");
    checkpoint::testkit::artifact::import(
        &floats,
        &contract_of(&floats, &trace),
        &checkpoint::layout::Records::of("cuda"),
        &[],
        &artifact,
    )
    .unwrap_or_else(|why| panic!("{ROW} imports: {why}"));
    let refused = refused(&trace, &artifact, true, Some(BESIDE_BUDGET));
    assert!(refused.is_empty(), "refused prompt widths: {refused:?}");
}
