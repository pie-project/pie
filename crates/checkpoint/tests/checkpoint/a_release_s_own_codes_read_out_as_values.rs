//! `codec::coded`: a small stream of each kind of code, made by hand, read
//! as an independent decoder reads it.

use checkpoint::codec::coded::{Code, Levels, Operand};
use checkpoint::codec::trellis::{Rates, Tiles, Trellis};
use checkpoint::contract::TensorType;
use checkpoint::types::{DType, Encoding};

struct Plane(TensorType, Vec<u8>);

fn f32s(shape: &[i64], values: impl IntoIterator<Item = f32>) -> Plane {
    let bytes = values.into_iter().flat_map(f32::to_le_bytes).collect();
    Plane(TensorType::raw(shape.to_vec(), DType::F32), bytes)
}

fn u32s(shape: &[i64], values: &[u32]) -> Plane {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    Plane(TensorType::raw(shape.to_vec(), DType::U32), bytes)
}

fn bytes(n: u64, a: u64, b: u64) -> Vec<u8> {
    (0..n)
        .map(|i| (i * a + (i >> 8) * b + (i * i >> 3)) as u8)
        .collect()
}

fn codes(n: u64, a: u64, b: u64) -> Plane {
    Plane(TensorType::raw(vec![n as i64], DType::U8), bytes(n, a, b))
}

fn gains(shape: &[i64]) -> Plane {
    let n: i64 = shape.iter().product();
    f32s(shape, (0..n).map(|i| (1 + i % 7) as f32 / 4.0))
}

fn read(code: &Code, planes: &[&Plane]) -> Result<Vec<f32>, checkpoint::error::Error> {
    let planes: Vec<_> = (planes.iter())
        .map(|p| Operand {
            ty: &p.0,
            bytes: &p.1,
        })
        .collect();
    let read = code.read(&planes, &Encoding::Raw(DType::F32))?;
    let values = read.as_chunks().0;
    Ok(values.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// `got` at a few places, and all of it weighed by place.
fn holds(got: &[f32], len: usize, at: &[(usize, f32)], weighed: f64) {
    assert_eq!(got.len(), len);
    for &(i, want) in at {
        assert!((got[i] - want).abs() < 1e-4, "{i}: {} not {want}", got[i]);
    }
    let sum: f64 = (got.iter().enumerate())
        .map(|(i, &v)| f64::from(v) * (1 + i % 5) as f64)
        .sum();
    assert!((sum - weighed).abs() < 1e-2, "{sum} not {weighed}");
}

fn levels(half: &[f32], cols: u32, block: u32, group: u32, planes: &[(u32, u32)]) -> Code {
    let below = half.iter().rev().map(|v| -v);
    Code::Levels(Levels {
        levels: below
            .chain(half.iter().copied())
            .map(f32::to_bits)
            .collect(),
        cols,
        band: 32,
        block,
        planes: planes.to_vec(),
        group,
    })
}

#[test]
fn codes_on_a_table_of_levels() {
    let four = [
        0.12839501,
        0.388_048_3,
        0.656_759_1,
        0.942_340_5,
        1.256_231_2,
        1.6180464,
        2.069_017_2,
        2.732_589_5,
    ];
    holds(
        &read(
            &levels(&four, 128, 32, 128, &[(4, 32)]),
            &[&codes(2048, 37, 11), &gains(&[32])],
        )
        .unwrap(),
        4096,
        &[
            (0, -0.683_147_4),
            (63, 0.404_511_6),
            (1365, 1.6180464),
            (4095, -1.6180464),
        ],
        -491.830_994,
    );
    let five = [
        0.065889664,
        0.198051855,
        0.331378341,
        0.46669957,
        0.604933679,
        0.747135758,
        0.894565225,
        1.04878342,
        1.21180451,
        1.3863405,
        1.57622814,
        1.78723335,
        2.02872849,
        2.31773949,
        2.69111967,
        3.26073265,
    ];
    holds(
        &read(
            &levels(&five, 64, 64, 64, &[(4, 32), (1, 64)]),
            &[&codes(1280, 37, 11), &gains(&[32])],
        )
        .unwrap(),
        2048,
        &[
            (0, -0.815_183_2),
            (63, -0.082_844_585),
            (1029, 1.738_304_6),
            (2047, 3.260_732_7),
        ],
        -41.975_299,
    );
    let three = [0.24509418, 0.756_005_3, 1.343_909_3, 2.151_945_8];
    holds(
        &read(
            &levels(&three, 128, 128, 128, &[(2, 64), (1, 128)]),
            &[&codes(1536, 37, 11), &gains(&[32])],
        )
        .unwrap(),
        4096,
        &[
            (0, -0.537_986_46),
            (63, -0.335_977_3),
            (1365, -0.756_005_3),
            (4095, 2.151_945_8),
        ],
        163.459_881,
    );
}

fn trellis(rates: Rates, tiles: Option<Tiles>) -> Code {
    Code::Trellis(Trellis {
        steps: 16,
        mix: vec![(8, 34997), (7, 56109), (9, 1)],
        unit: (1.0f32 / 32.0).to_bits(),
        cols: 64,
        rates,
        tiles,
    })
}

#[test]
fn trellis_streams_at_each_expert_s_rate() {
    let table = Plane(
        TensorType::raw(vec![1024, 4], DType::I8),
        bytes(4096, 73, 5),
    );
    let (mut rates, mut at) = (Vec::new(), 0);
    for rate in 4..=8 {
        rates.extend([rate, at]);
        at += 64 * rate;
    }
    let bank = trellis(
        Rates::PerExpert { rate: 0, at: 1 },
        Some(Tiles {
            rows: 32,
            steps: 16,
        }),
    );
    let (streams, gained) = (codes(1920, 29, 3), gains(&[5, 32]));
    holds(
        &read(&bank, &[&streams, &gained, &table, &u32s(&[5, 2], &rates)]).unwrap(),
        10240,
        &[
            (0, 0.7265625),
            (63, -0.0859375),
            (3413, 4.4921875),
            (10239, -3.75),
        ],
        -1037.484375,
    );
    holds(
        &read(
            &trellis(Rates::Uniform(7), None),
            &[&codes(42, 29, 3), &gains(&[3]), &table],
        )
        .unwrap(),
        192,
        &[
            (0, -0.671875),
            (63, 0.640625),
            (101, 1.796875),
            (191, 2.6953125),
        ],
        16.3046875,
    );
    // A rate or a first byte its file does not hold is refused.
    for hostile in [[0, 0], [9, 0], [8, 1920 - 511], [4, u32::MAX]] {
        rates[8..].copy_from_slice(&hostile);
        assert!(read(&bank, &[&streams, &gained, &table, &u32s(&[5, 2], &rates)]).is_err());
    }
}

#[test]
fn a_turned_side_a_low_rank_part_and_stored_places() {
    let values = f32s(
        &[2, 12],
        bytes(24, 37, 11).into_iter().map(|b| f32::from(b) - 128.0),
    );
    let signs = [1., -1., 1., 1., -1., -1., 1., -1., 1., 1., -1., 1.];
    let mix = [2., 2., 1., -2., 1., 2., 1., -2., 2.].map(|v| v / 3.0);
    let turned = read(
        &Code::Turned,
        &[&values, &f32s(&[12], signs), &f32s(&[3, 3], mix)],
    )
    .unwrap();
    holds(
        &turned,
        24,
        &[
            (0, -130.833_34),
            (11, -84.5),
            (12, -75.833_336),
            (23, 0.833_333_36),
        ],
        1252.000_075,
    );

    let held = f32s(&[3, 2], [1., 2., 3., 4., 5., 6.]);
    let (a, b) = (f32s(&[3, 1], [1., 0., -1.]), f32s(&[1, 2], [10., 20.]));
    assert_eq!(
        read(&Code::LowRank, &[&held, &a, &b]).unwrap(),
        [11., 22., 3., 4., -5., -14.]
    );

    let tables = Plane(TensorType::raw(vec![3], DType::U8), vec![1, 0, 1]);
    let places = Code::Rows { starts: vec![0, 1] };
    assert_eq!(
        read(&places, &[&held, &u32s(&[3], &[1, 0, 0]), &tables]).unwrap(),
        [5., 6., 1., 2., 3., 4.]
    );
    for past in [2, u32::MAX] {
        assert!(read(&places, &[&held, &u32s(&[3], &[past, 0, 0]), &tables]).is_err());
    }
}
