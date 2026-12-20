//! A tensor read whole from one that is itself a window on a computed
//! buffer (a permutation held as an internal tensor, read whole, then
//! scaled) is a window on that buffer, which holds its bytes: a view of a
//! view is planned over the buffer beneath it.

use checkpoint::contract::{Expr, ModelContract, TensorContract, TensorType};
use checkpoint::file::read::parse_metadata;
use checkpoint::plan::{StorageTarget, compile};
use checkpoint::types::{DType, Encoding};

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn a_view_of_a_view_windows_the_buffer_beneath() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let w: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let mut writer =
        ztensor::Writer::create(dir.path().join("model.zt")).expect("the container opens");
    writer
        .add("w", vec![2, 4], ztensor::Leaf::F32, &bytes(&w))
        .expect("the plane lands");
    writer.finish().expect("the container closes");

    let f32_raw = || Encoding::Raw(DType::F32);
    let padded = Expr::concat(
        0,
        vec![
            Expr::src("w"),
            Expr::fill(0.0, TensorType::new(vec![1, 4], f32_raw())),
        ],
    );
    // Transposed: [3, 4] to [4, 3].
    let indices: Vec<i64> = (0..4)
        .flat_map(|c| (0..3).map(move |r| r * 4 + c))
        .collect();
    let laid = Expr::out("padded")
        .transmute(TensorType::new(vec![12], f32_raw()))
        .gather(0, indices.clone())
        .transmute(TensorType::new(vec![4, 3], f32_raw()));
    let contract = ModelContract {
        alignment: 256,
        tensors: vec![
            TensorContract::new("padded", padded, vec![3, 4], f32_raw()).internal(),
            TensorContract::new("laid", laid, vec![4, 3], f32_raw()).internal(),
            TensorContract::new("read", Expr::out("laid"), vec![4, 3], f32_raw()).internal(),
            TensorContract::new(
                "scaled",
                Expr::out("read").scale(2.0),
                vec![4, 3],
                f32_raw(),
            ),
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
    let mut padded = w.clone();
    padded.extend([0.0; 4]);
    let want: Vec<f32> = indices.iter().map(|&i| 2.0 * padded[i as usize]).collect();
    assert_eq!(storage.tensors["scaled"], bytes(&want));
}
