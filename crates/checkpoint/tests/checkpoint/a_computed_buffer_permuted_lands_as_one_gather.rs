//! A computed buffer laid out anew (a permute: the buffer flattened,
//! gathered, read back at its shape) lands as one gather, however few
//! stretches the permutation makes: a copy list moves a computed buffer
//! only whole.

use checkpoint::contract::{Expr, ModelContract, TensorContract, TensorType};
use checkpoint::file::read::parse_metadata;
use checkpoint::plan::{StorageInstr, StorageTarget, compile};
use checkpoint::types::{DType, Encoding};

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn a_computed_buffer_permuted_lands_as_one_gather() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    // `w`, [2, 4] row-major: 0..8.
    let w: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let mut writer =
        ztensor::Writer::create(dir.path().join("model.zt")).expect("the container opens");
    writer
        .add("w", vec![2, 4], ztensor::Leaf::F32, &bytes(&w))
        .expect("the plane lands");
    writer.finish().expect("the container closes");

    let f32_raw = || Encoding::Raw(DType::F32);
    // Computed: `w` and a zero row beneath it, [3, 4].
    let padded = Expr::concat(
        0,
        vec![
            Expr::src("w"),
            Expr::fill(0.0, TensorType::new(vec![1, 4], f32_raw())),
        ],
    );
    // Its two column halves swapped, each half's rows reversed: rows of two
    // contiguous elements, a handful of stretches a copy list could take.
    let indices: Vec<i64> = [1i64, 0]
        .iter()
        .flat_map(|&half| {
            (0..3)
                .rev()
                .flat_map(move |r| [r * 4 + half * 2, r * 4 + half * 2 + 1])
        })
        .collect();
    let laid = Expr::out("padded")
        .transmute(TensorType::new(vec![12], f32_raw()))
        .gather(0, indices.clone())
        .transmute(TensorType::new(vec![2, 3, 2], f32_raw()));
    let contract = ModelContract {
        alignment: 256,
        tensors: vec![
            TensorContract::new("padded", padded, vec![3, 4], f32_raw()).internal(),
            TensorContract::new("laid", laid, vec![2, 3, 2], f32_raw()),
        ],
        groups: Vec::new(),
        factors: Default::default(),
    };
    let metadata = parse_metadata(dir.path()).expect("the checkpoint reads");
    let plan =
        compile(&metadata, &contract, StorageTarget::default()).expect("the contract compiles");
    assert!(
        plan.instrs.iter().any(|instr| matches!(
            instr,
            StorageInstr::TileMap { .. } | StorageInstr::GatherWrite { .. }
        )),
        "the permute is a gather"
    );
    let storage = checkpoint::executor::Execution::new(&plan, dir.path())
        .run()
        .expect("the plan executes");
    let mut padded = w.clone();
    padded.extend([0.0; 4]);
    let want: Vec<f32> = indices.iter().map(|&i| padded[i as usize]).collect();
    assert_eq!(storage.tensors["laid"], bytes(&want));
}
