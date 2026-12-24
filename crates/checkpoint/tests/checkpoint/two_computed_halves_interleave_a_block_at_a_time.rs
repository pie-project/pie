//! Two computed buffers interleaved a block at a time (a routed bank's gate
//! and up halves, each expert's side by side, as a widened release joins
//! them) land each block where the plane holds it.

use checkpoint::contract::{Expr, ModelContract, TensorContract};
use checkpoint::file::read::parse_metadata;
use checkpoint::plan::{StorageTarget, compile};
use checkpoint::types::{DType, Encoding};

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn two_computed_halves_interleave_a_block_at_a_time() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let w: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let mut writer =
        ztensor::Writer::create(dir.path().join("model.zt")).expect("the container opens");
    writer
        .add("w", vec![2, 4], ztensor::Leaf::F32, &bytes(&w))
        .expect("the plane lands");
    writer.finish().expect("the container closes");

    let f32_raw = || Encoding::Raw(DType::F32);
    let half = |by: f32| Expr::src("w").scale(by);
    let joined = Expr::concat(1, vec![Expr::out("gate"), Expr::out("up")]);
    let contract = ModelContract {
        alignment: 256,
        tensors: vec![
            TensorContract::new("gate", half(2.0), vec![2, 4], f32_raw()).internal(),
            TensorContract::new("up", half(3.0), vec![2, 4], f32_raw()).internal(),
            TensorContract::new("joined", joined, vec![2, 8], f32_raw()),
        ],
        groups: Vec::new(),
        factors: Default::default(),
    };
    let metadata = parse_metadata(dir.path()).expect("the checkpoint reads");
    let plan =
        compile(&metadata, &contract, StorageTarget::default()).expect("the contract compiles");
    let storage = checkpoint::executor::Execution::new(&plan, dir.path())
        .run()
        .expect("the plan executes");
    let want: Vec<f32> = (w.chunks(4))
        .flat_map(|row| [2.0, 3.0].map(|by| row.iter().map(move |v| v * by)))
        .flatten()
        .collect();
    assert_eq!(storage.tensors["joined"], bytes(&want));
}
