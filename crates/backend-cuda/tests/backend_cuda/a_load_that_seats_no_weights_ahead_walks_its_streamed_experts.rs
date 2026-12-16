//! A load whose pool holds its routed experts whole, but that seats none of
//! them before it arms (not told its weights are held, its experts on a
//! pinned host copy), fires them streamed until a runtime holds them. Its
//! size-only walk sizes those fires as well as the held ones: every prompt
//! width fires, where a walk of the held tables alone laid no slab for the
//! streamed select's route order. Told its weights are held, the same load
//! fires every width as before.

use std::path::{Path, PathBuf};

use crate::common::fnv;
use backend_cuda::Lane;
use checkpoint::contract::ModelContract;
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_ir::Trace;

/// gpt-oss's miniature: MXFP4 routed banks, each with its expert bias,
/// the rest bf16.
const ROW: &str = "gpt_oss_20b_mini-bf16-mxfp4-kv-bf16";
const CEILING: u32 = 256;
const CONTEXT: u32 = 1024;
/// The widest prompt fired.
const WIDEST: u32 = 160;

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
        "gpt_oss_20b_mini.poem",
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

fn refused(trace: &Trace, artifact: &Path, held: bool) -> Vec<(u32, String)> {
    let knobs = backend_cuda::Knobs {
        weights_held: held,
        ..backend_cuda::Knobs::default()
    };
    let (mut shell, _) =
        backend_cuda::tune::load_traced(artifact, trace.clone(), 1, knobs, |trace| {
            backend_cuda::tune::Shape {
                slots: 4,
                budget: Budget::new(4, CEILING),
                patches: backend_cuda::tune::patches(trace, 4),
                page_size: 16,
                context: CONTEXT,
            }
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
        &checkpoint::serving::Stamp::of("cuda", ROW),
        &[],
        &artifact,
    )
    .unwrap_or_else(|why| panic!("{ROW} imports: {why}"));
    for held in [false, true] {
        let refused = refused(&trace, &artifact, held);
        assert!(
            refused.is_empty(),
            "told its weights are held: {held}; refused prompt widths: {refused:?}"
        );
    }
}
