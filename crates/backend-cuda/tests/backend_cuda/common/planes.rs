//! A miniature's checkpoint: its planes seeded by name, and the contract
//! a container of them is read by.

use std::path::Path;

use checkpoint::contract::ModelContract;
use poem::{Dtype, Platform};
use poem_ir::{Linear, Operation, Trace};

use super::fnv;

/// The routed expert counts `trace` selects over, each once.
pub fn counts(trace: &Trace) -> std::collections::BTreeSet<u32> {
    trace
        .nodes
        .iter()
        .filter_map(|node| match &node.op {
            Operation::Linear(Linear::MoeRoute { experts, .. }) => Some(*experts),
            _ => None,
        })
        .collect()
}

/// The trace's planes seeded by name: bf16 and f32 values, and a hashed
/// route's table naming experts each of the fewest any route picks over.
pub fn write_planes(path: &Path, trace: &Trace) {
    let fewest = u64::from(counts(trace).first().copied().unwrap_or(1));
    let mut planes: Vec<_> = trace.params.iter().collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    let mut writer = ztensor::Writer::create(path).expect("the checkpoint opens");
    for param in planes {
        let shape = param.shape.clone();
        let count = shape.iter().product::<u64>();
        let norm = crate::common::is_norm_plane(&param.name);
        let mut seed = fnv(&param.name);
        let mut unit = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        let (leaf, bytes): (ztensor::Leaf, Vec<u8>) = match param.dtype {
            Dtype::I64 => {
                let picks = shape.last().copied().unwrap_or(1);
                (
                    ztensor::Leaf::I64,
                    (0..count)
                        .flat_map(|at| (((at / picks) * 3 + at % picks) % fewest).to_le_bytes())
                        .collect(),
                )
            }
            Dtype::F32 => (
                ztensor::Leaf::F32,
                (0..count)
                    .map(|_| {
                        if norm {
                            1.0 + 0.05 * unit()
                        } else {
                            0.08 * unit()
                        }
                    })
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            ),
            Dtype::Bf16 => (
                ztensor::Leaf::BF16,
                (0..count)
                    .map(|_| {
                        if norm {
                            1.0 + 0.05 * unit()
                        } else {
                            0.08 * unit()
                        }
                    })
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect(),
            ),
            other => panic!(
                "`{}` is stored {other:?}, which this miniature does not seed",
                param.name
            ),
        };
        writer
            .add(param.name.as_str(), shape, leaf, &bytes)
            .unwrap_or_else(|why| panic!("`{}`: {why}", param.name));
    }
    writer.finish().expect("the checkpoint closes");
}

/// The contract a container of the trace's own planes is read by.
pub fn contract_of(container: &Path, trace: &Trace) -> ModelContract {
    let source = ztensor::Source::open(container).expect("the container opens");
    poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
        .expect("a container of the plan's own planes is read by its own names")
}

/// `trace`'s floats, as `write` writes them, imported to the artifact a serve
/// reads, and its contract.
pub fn imported(
    trace: &Trace,
    write: impl FnOnce(&Path, &Trace),
) -> (tempfile::TempDir, std::path::PathBuf, ModelContract) {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let floats = dir.path().join("floats.zt");
    write(&floats, trace);
    let artifact = dir.path().join("serving.zt");
    checkpoint::testkit::artifact::import(
        &floats,
        &contract_of(&floats, trace),
        &checkpoint::layout::Records::canonical(),
        &artifact,
    )
    .unwrap_or_else(|why| panic!("{} imports: {why}", trace.name));
    std::fs::remove_file(&floats).expect("the floats go");
    let contract = contract_of(&artifact, trace);
    (dir, artifact, contract)
}
