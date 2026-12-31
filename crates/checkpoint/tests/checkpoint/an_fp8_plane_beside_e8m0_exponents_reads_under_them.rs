//! DeepSeek's release layout stores an FP8 plane beside `<stem>.scale`, one
//! e8m0 exponent a block (128 wide in V4, 32 in V4.1): the plane reads out to
//! bf16 as each code times two to its block's exponent.

use checkpoint::codec::fp8::fp8_e4m3_to_f32;
use checkpoint::contract::{Expr, ModelContract, TensorContract};
use checkpoint::executor::Execution;
use checkpoint::executor::sink::MemorySink;
use checkpoint::file::read::parse_metadata;
use checkpoint::plan::{CONVERT_TILE_MAP_MASK, StorageTarget, compile, compile_streaming};
use checkpoint::types::{Axis, DType, Encoding, QuantScheme, QuantSpec};

fn code(row: usize, col: usize) -> u8 {
    // every e4m3 code but the two NaNs, spread over the plane
    let code = ((row * 31 + col * 7) % 254) as u8;
    if code >= 0x7f { code + 1 } else { code }
}

// exponents around 127 (a factor of one), a short last block row included
fn exponent(block_row: usize, block_col: usize) -> u8 {
    (120 + (block_row * 5 + block_col * 3) % 13) as u8
}

struct Plane {
    rows: usize,
    cols: usize,
    group: usize,
}

impl Plane {
    fn scale_shape(&self) -> [usize; 2] {
        [
            self.rows.div_ceil(self.group),
            self.cols.div_ceil(self.group),
        ]
    }

    fn value(&self, row: usize, col: usize) -> f32 {
        let e = exponent(row / self.group, col / self.group);
        fp8_e4m3_to_f32(code(row, col)) * 2f32.powi(i32::from(e) - 127)
    }
}

fn write(dir: &std::path::Path, plane: &Plane) {
    let mut writer =
        crate::release::Release::create(dir.join("model.safetensors")).expect("the release opens");
    let [scale_rows, scale_cols] = plane.scale_shape();
    let codes: Vec<u8> = (0..plane.rows)
        .flat_map(|row| (0..plane.cols).map(move |col| code(row, col)))
        .collect();
    let exponents: Vec<u8> = (0..scale_rows)
        .flat_map(|r| (0..scale_cols).map(move |c| exponent(r, c)))
        .collect();
    writer
        .add(
            "w.scale",
            vec![scale_rows as u64, scale_cols as u64],
            ztensor::Leaf::E8M0,
            &exponents,
        )
        .expect("the exponents land");
    writer
        .add(
            "w.weight",
            vec![plane.rows as u64, plane.cols as u64],
            ztensor::Leaf::E4M3,
            &codes,
        )
        .expect("the codes land");
    writer.finish().expect("the release is written");
}

fn contract(plane: &Plane, encoding: Encoding) -> ModelContract {
    ModelContract {
        alignment: 256,
        tensors: vec![TensorContract::new(
            "w",
            Expr::src("w.weight").cast(encoding.clone()),
            vec![plane.rows as i64, plane.cols as i64],
            encoding,
        )],
        groups: Vec::new(),
        // Its codes are scaled by the exponents beside them, as stated.
        factors: [("w.weight", "w.scale")]
            .map(|(codes, factors)| (codes.to_string(), factors.to_string()))
            .into(),
    }
}

/// A streamed read, as a load reads a bf16 plane.
fn read(dir: &std::path::Path, plane: &Plane) -> Vec<u8> {
    let metadata = parse_metadata(dir).expect("the checkpoint reads");
    let contract = contract(plane, Encoding::Raw(DType::Bf16));
    let plan = compile_streaming(&metadata, &contract, StorageTarget::default())
        .expect("the read compiles");
    let mut sink = MemorySink::default();
    Execution::new(&plan, dir)
        .streaming()
        .sink(&mut sink)
        .run()
        .expect("the read runs on the host");
    sink.tensors.remove("w").expect("the plane lands")
}

const PLANES: [Plane; 2] = [
    // V4: 128-wide blocks, the last block row short
    Plane {
        rows: 320,
        cols: 256,
        group: 128,
    },
    // V4.1: 32-wide blocks
    Plane {
        rows: 96,
        cols: 128,
        group: 32,
    },
];

#[test]
fn an_fp8_plane_beside_e8m0_exponents_reads_out_to_bf16() {
    for plane in &PLANES {
        let dir = tempfile::tempdir().expect("a scratch directory");
        write(dir.path(), plane);
        let landed = read(dir.path(), plane);
        assert_eq!(landed.len(), plane.rows * plane.cols * 2);
        for row in 0..plane.rows {
            for col in 0..plane.cols {
                let at = (row * plane.cols + col) * 2;
                let got = u16::from_le_bytes([landed[at], landed[at + 1]]);
                let want = half::bf16::from_f32(plane.value(row, col)).to_bits();
                assert_eq!(got, want, "group {}: w[{row}, {col}]", plane.group);
            }
        }
    }
}

// Two planes fused along their rows, as a gate and an up leg are read into
// one; leg `b` raises every exponent by one, so a leg read under the other's
// exponents (or none) reads off by a factor.
const LEGS: [(&str, u8); 2] = [("a", 0), ("b", 1)];

fn fused_value(plane: &Plane, leg: usize, row: usize, col: usize) -> f32 {
    plane.value(row, col) * if leg == 1 { 2.0 } else { 1.0 }
}

fn write_fused(dir: &std::path::Path, plane: &Plane) {
    let [scale_rows, scale_cols] = plane.scale_shape();
    let mut writer =
        crate::release::Release::create(dir.join("model.safetensors")).expect("the release opens");
    for (leg, raise) in LEGS {
        let shape = vec![plane.rows as u64, plane.cols as u64];
        let exponents: Vec<u8> = (0..scale_rows)
            .flat_map(|r| (0..scale_cols).map(move |c| exponent(r, c) + raise))
            .collect();
        let codes: Vec<u8> = (0..plane.rows)
            .flat_map(|row| (0..plane.cols).map(move |col| code(row, col)))
            .collect();
        writer
            .add(
                format!("{leg}.scale"),
                vec![scale_rows as u64, scale_cols as u64],
                ztensor::Leaf::E8M0,
                &exponents,
            )
            .expect("the exponents land");
        writer
            .add(format!("{leg}.weight"), shape, ztensor::Leaf::E4M3, &codes)
            .expect("the codes land");
    }
    writer.finish().expect("the release is written");
}

fn fused_contract(plane: &Plane, encoding: Encoding) -> ModelContract {
    ModelContract {
        alignment: 256,
        tensors: vec![TensorContract::new(
            "w",
            Expr::concat(0, vec![Expr::src("a.weight"), Expr::src("b.weight")])
                .cast(encoding.clone()),
            vec![2 * plane.rows as i64, plane.cols as i64],
            encoding,
        )],
        groups: Vec::new(),
        // Each leg is scaled by its own exponents, as stated.
        factors: [("a.weight", "a.scale"), ("b.weight", "b.scale")]
            .map(|(codes, factors)| (codes.to_string(), factors.to_string()))
            .into(),
    }
}

#[test]
fn fused_fp8_planes_each_read_under_their_own_exponents() {
    let plane = &PLANES[0];
    let dir = tempfile::tempdir().expect("a scratch directory");
    write_fused(dir.path(), plane);
    let contract = fused_contract(plane, Encoding::Raw(DType::Bf16));
    let metadata = parse_metadata(dir.path()).expect("the checkpoint reads");
    for streamed in [false, true] {
        let plan = if streamed {
            compile_streaming(&metadata, &contract, StorageTarget::default())
        } else {
            let target = StorageTarget {
                tile_map_mask: CONVERT_TILE_MAP_MASK,
                ..StorageTarget::default()
            };
            compile(&metadata, &contract, target)
        }
        .expect("the fused read compiles");
        let mut sink = MemorySink::default();
        let run = Execution::new(&plan, dir.path()).sink(&mut sink);
        let run = if streamed { run.streaming() } else { run };
        run.run().expect("the fused read runs on the host");
        let landed = &sink.tensors["w"];
        for leg in 0..LEGS.len() {
            for row in 0..plane.rows {
                for col in 0..plane.cols {
                    let at = ((leg * plane.rows + row) * plane.cols + col) * 2;
                    let got = u16::from_le_bytes([landed[at], landed[at + 1]]);
                    assert_eq!(
                        got,
                        half::bf16::from_f32(fused_value(plane, leg, row, col)).to_bits(),
                        "streamed {streamed}: leg {leg} [{row}, {col}]"
                    );
                }
            }
        }
    }
}

/// A bank of two planes, each its own factors' rows (the last block row
/// short), reads out plane by plane.
#[test]
fn an_fp8_bank_reads_each_plane_under_its_own_factors() {
    let (rows, cols, group) = (160usize, 256usize, 128usize);
    let factor = |at: usize| 0.5 + at as f32 * 0.25;
    let dir = tempfile::tempdir().expect("a scratch directory");
    let mut writer = crate::release::Release::create(dir.path().join("model.safetensors"))
        .expect("the release opens");
    let factors: Vec<u8> = (0..8).flat_map(|at| factor(at).to_le_bytes()).collect();
    let codes: Vec<u8> = (0..2 * rows)
        .flat_map(|row| (0..cols).map(move |col| code(row, col)))
        .collect();
    writer
        .add("w.scale", vec![2, 2, 2], ztensor::Leaf::F32, &factors)
        .expect("the factors land");
    writer
        .add(
            "w.weight",
            vec![2, rows as u64, cols as u64],
            ztensor::Leaf::E4M3,
            &codes,
        )
        .expect("the codes land");
    writer.finish().expect("the release is written");
    let plane = Plane { rows, cols, group };
    let mut contract = contract(&plane, Encoding::Raw(DType::Bf16));
    contract.tensors[0].shape = Some(vec![2, rows as i64, cols as i64]);
    let metadata = parse_metadata(dir.path()).expect("the checkpoint reads");
    let plan = compile_streaming(&metadata, &contract, StorageTarget::default())
        .expect("the read compiles");
    let mut sink = MemorySink::default();
    Execution::new(&plan, dir.path())
        .streaming()
        .sink(&mut sink)
        .run()
        .expect("the read runs on the host");
    let want: Vec<u8> = (0..2 * rows * cols)
        .flat_map(|at| {
            let (row, col) = (at / cols, at % cols);
            let block = row / rows * 4 + row % rows / group * 2 + col / group;
            half::bf16::from_f32(fp8_e4m3_to_f32(code(row, col)) * factor(block)).to_le_bytes()
        })
        .collect();
    assert_eq!(sink.tensors["w"], want);
}

/// An MXFP8 bank of two planes, one exponent a row over 32 columns, lands as
/// the values it holds do, read out to bf16 or quantized again.
#[test]
fn an_mxfp8_bank_reads_each_row_under_its_own_exponents() {
    let (rows, cols) = (64usize, 256usize);
    let dir = tempfile::tempdir().expect("a scratch directory");
    let mut writer = crate::release::Release::create(dir.path().join("model.safetensors"))
        .expect("the release opens");
    let exponents: Vec<u8> = (0..2 * rows)
        .flat_map(|row| (0..cols / 32).map(move |block| exponent(row, block)))
        .collect();
    let cells = || (0..2 * rows).flat_map(|row| (0..cols).map(move |col| (row, col)));
    let codes: Vec<u8> = cells().map(|(row, col)| code(row, col)).collect();
    let values: Vec<u8> = cells()
        .flat_map(|(row, col)| {
            let raise = 2f32.powi(i32::from(exponent(row, col / 32)) - 127);
            half::bf16::from_f32(fp8_e4m3_to_f32(code(row, col)) * raise).to_le_bytes()
        })
        .collect();
    let bank = |last: usize| vec![2, rows as u64, last as u64];
    for (name, last, leaf, bytes) in [
        ("w.scale", cols / 32, ztensor::Leaf::E8M0, &exponents),
        ("w.values", cols, ztensor::Leaf::BF16, &values),
        ("w.weight", cols, ztensor::Leaf::E4M3, &codes),
    ] {
        writer.add(name, bank(last), leaf, bytes).expect("it lands");
    }
    writer.finish().expect("the release is written");
    let metadata = parse_metadata(dir.path()).expect("the checkpoint reads");
    let u4g64 = Encoding::Quant(QuantSpec {
        scheme: QuantScheme::MlxAffineU4,
        logical_dtype: DType::Bf16,
        bits_per_element: 4,
        group_size: 64,
        channel_axis: Some(Axis(2)),
    });
    let landed = |name: &str, encoding: &Encoding| {
        let mut contract = contract(&PLANES[0], encoding.clone());
        contract.tensors[0].expr = Expr::src(name).cast(encoding.clone());
        contract.tensors[0].shape = Some(vec![2, rows as i64, cols as i64]);
        let target = StorageTarget {
            tile_map_mask: CONVERT_TILE_MAP_MASK,
            ..StorageTarget::default()
        };
        let plan = compile_streaming(&metadata, &contract, target).expect("the read compiles");
        let mut sink = MemorySink::default();
        Execution::new(&plan, dir.path())
            .streaming()
            .sink(&mut sink)
            .run()
            .expect("the read runs on the host");
        sink.tensors.remove("w").expect("the bank lands")
    };
    let bf16 = Encoding::Raw(DType::Bf16);
    assert_eq!(landed("w.weight", &bf16), values);
    assert_eq!(landed("w.weight", &u4g64), landed("w.values", &u4g64));
}
