//! An encode reads, codes and writes a range of rows at a time where its
//! target bounds a read: the codes and the scales it lands are those of a
//! weight read whole, a short last range included. A weight joined from parts
//! is encoded a part at a time, and lands the same.

use std::collections::BTreeMap;

use checkpoint::contract::{Expr, ModelContract, TensorContract};
use checkpoint::executor::Execution;
use checkpoint::executor::sink::MemorySink;
use checkpoint::file::read::parse_metadata;
use checkpoint::plan::{CONVERT_TILE_MAP_MASK, StorageTarget, compile_streaming};
use checkpoint::types::{Axis, DType, Encoding, QuantScheme, QuantSpec};

const ROWS: usize = 11;
const COLS: usize = 64;
/// Rows a factor of the FP8 weight covers, so a range starts inside a block.
const GROUP: usize = 32;

fn quantized(scheme: QuantScheme, bits_per_element: u8) -> Encoding {
    Encoding::Quant(QuantSpec {
        scheme,
        logical_dtype: DType::Bf16,
        bits_per_element,
        group_size: scheme.default_group_size(),
        channel_axis: Some(Axis(1)),
    })
}

fn landed(dir: &std::path::Path, max_tile_bytes: u64) -> BTreeMap<String, Vec<u8>> {
    let u4 = quantized(QuantScheme::MlxAffineU4, 4);
    let tensor = |name: &str, read: Expr, rows: usize, to: &Encoding| {
        TensorContract::new(
            name,
            read.cast(to.clone()),
            vec![rows as i64, COLS as i64],
            to.clone(),
        )
    };
    let rows = |from: usize, count: usize| Expr::src("w").slice(0, from as i64, count as i64);
    let joined = Expr::concat(0, vec![rows(0, 6), rows(6, ROWS - 6)]);
    let contract = ModelContract {
        alignment: 256,
        tensors: vec![
            tensor("u4", Expr::src("w"), ROWS, &u4),
            tensor("u4_joined", joined, ROWS, &u4),
            tensor(
                "mxfp4",
                Expr::src("w"),
                ROWS,
                &quantized(QuantScheme::Mxfp4E2M1E8M0, 4),
            ),
            tensor("u4_of_fp8", Expr::src("fp8"), 3 * ROWS, &u4),
        ],
        groups: Vec::new(),
        factors: [("fp8".to_string(), "fp8.scale".to_string())].into(),
    };
    let metadata = parse_metadata(dir).expect("the checkpoint reads");
    let target = StorageTarget {
        tile_map_mask: CONVERT_TILE_MAP_MASK,
        max_tile_bytes,
        ..StorageTarget::default()
    };
    let plan = compile_streaming(&metadata, &contract, target).expect("the contract compiles");
    checkpoint::verify::verify_plan(&plan, None).unwrap_or_else(|_| panic!("the plan verifies"));
    let joined = (ROWS * COLS * size_of::<f32>()) as u64;
    assert!(
        plan.buffers.iter().all(|buffer| buffer.bytes < joined),
        "a weight is held as its release stores it"
    );
    let mut sink = MemorySink::default();
    Execution::new(&plan, dir)
        .streaming()
        .sink(&mut sink)
        .run()
        .expect("the plan executes");
    sink.tensors.into_iter().collect()
}

#[test]
fn an_encode_by_ranges_lands_what_a_whole_one_lands() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let mut writer = crate::release::Release::create(dir.path().join("model.safetensors"))
        .expect("the release opens");
    let floats: Vec<u8> = (0..ROWS * COLS)
        .flat_map(|at| (((at * 37 % 101) as f32 - 47.3) * (1.0 + at as f32)).to_le_bytes())
        .collect();
    let codes: Vec<u8> = (0..3 * ROWS * COLS)
        .map(|at| (at * 31 % 120) as u8)
        .collect();
    let factors = [120u8, 127, 131, 124];
    let shape = |rows: usize, cols: usize| vec![rows as u64, cols as u64];
    writer
        .add("w", shape(ROWS, COLS), ztensor::Leaf::F32, &floats)
        .and_then(|()| writer.add("fp8", shape(3 * ROWS, COLS), ztensor::Leaf::E4M3, &codes))
        .and_then(|()| {
            let blocks = shape((3 * ROWS).div_ceil(GROUP), COLS / GROUP);
            writer.add("fp8.scale", blocks, ztensor::Leaf::E8M0, &factors)
        })
        .expect("the tensors land");
    writer.finish().expect("the release is written");

    let whole = landed(dir.path(), 0);
    // Four of the float weight's rows and then three; sixteen of the FP8's,
    // twice, and then one.
    let ranges = landed(dir.path(), 4 * COLS as u64 * 4 + 1);
    assert!(whole["u4"].iter().any(|&code| code != 0));
    assert!(whole["u4_of_fp8"].iter().any(|&code| code != 0));
    assert_eq!(whole.keys().len(), 11, "{:?}", whole.keys());
    for plane in ["", ".scales", ".biases"] {
        let of = |weight: &str| &whole[&format!("{weight}{plane}")];
        assert!(of("u4_joined") == of("u4"), "the joined weight's {plane}");
    }
    for (name, bytes) in &whole {
        assert!(ranges[name] == *bytes, "{name} differs");
    }
}
