//! A test's own program: a forward of no states, one written in a `.poem`,
//! and what its planes are written and read by.

use std::path::Path;

use checkpoint::contract::ModelContract;
use poem::star::{Program, Source};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows};
use poem_ir::{Param, Trace};

/// A model of no states: its forward alone.
pub struct Stateless<F>(pub F);

impl<F: Fn(Input)> ForwardHybrid for Stateless<F> {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        (self.0)(inputs);
    }
}

/// `forward`, of no states, recorded.
pub fn recorded(name: &str, forward: impl Fn(Input)) -> Trace {
    poem::trace_hybrid(name, &Stateless(forward), Platform::Cuda)
}

/// The program `entry` states, recorded.
pub fn written(name: &str, entry: &str) -> Trace {
    let source = Source::files([("test.poem", entry)]).expect("one file");
    Program::open(&source, "test.poem")
        .and_then(|program| program.trace(name, Platform::Cuda, &poem::star::Knobs::default()))
        .unwrap_or_else(|why| panic!("{name}: {why:#}"))
}

/// `trace`'s planes at `path`, each what `values` draws of it, at the element
/// the trace states.
pub fn write_values(path: &Path, trace: &Trace, values: &dyn Fn(&Param) -> Vec<f32>) {
    let mut planes: Vec<_> = trace.params.iter().collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    let mut writer = ztensor::Writer::create(path).expect("the checkpoint opens");
    for param in planes {
        let values = values(param).into_iter();
        let (leaf, bytes): (_, Vec<u8>) = match param.dtype {
            Dtype::Bf16 => (
                ztensor::Leaf::BF16,
                values
                    .flat_map(|v| super::bf16_bits(v).to_le_bytes())
                    .collect(),
            ),
            Dtype::F16 => (
                ztensor::Leaf::F16,
                values
                    .flat_map(|v| half::f16::from_f32(v).to_bits().to_le_bytes())
                    .collect(),
            ),
            Dtype::F32 => (
                ztensor::Leaf::F32,
                values.flat_map(f32::to_le_bytes).collect(),
            ),
            other => panic!("`{}` is {other:?}, no float", param.name),
        };
        writer
            .add(param.name.as_str(), param.shape.clone(), leaf, &bytes)
            .unwrap_or_else(|why| panic!("`{}`: {why}", param.name));
    }
    writer.finish().expect("the checkpoint closes");
}

/// [`write_values`] in a directory of their own, and their contract.
pub fn stored(
    trace: &Trace,
    values: &dyn Fn(&Param) -> Vec<f32>,
) -> (tempfile::TempDir, std::path::PathBuf, ModelContract) {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = dir.path().join("model.zt");
    write_values(&path, trace, values);
    let contract = super::contract_of(&path, trace);
    (dir, path, contract)
}
