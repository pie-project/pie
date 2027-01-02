//! Regression vectors for Pie afa2f16. Expected values come from Dtype::ALL,
//! spelling(), quantum() and row_bytes(4096). No dependency on the old crate.
use dtype::{
    DType,
    Group::{self, Consecutive as N, Row, Tensor as Global, Tile},
    Offset,
    RowUnit::{self, Elements as E, WholeRow},
    Scalar::{self, BF16, Bool, E2M1, E4M3, E5M2, E8M0, F16, F32, Signed as I, Unsigned as U},
};
use tensor::{Slice, TensorType};

fn plain(code: Scalar) -> DType {
    DType::Scalar(code)
}

fn group(codes: Scalar, group: Group, gain: DType, bias: bool) -> DType {
    let offset = if bias {
        Offset::Bias(Box::new(gain.clone()))
    } else {
        Offset::None
    };
    DType::Grouped {
        codes,
        group,
        gain: Box::new(gain),
        offset,
    }
}

fn scaled(code: Scalar, group_by: Group, gain: Scalar) -> DType {
    group(code, group_by, plain(gain), false)
}

fn affine(bits: u8, width: u64) -> DType {
    group(U(bits), N(width), plain(BF16), true)
}

fn row(text: &str, dtype: DType, unit: RowUnit, expected: u64) {
    assert_eq!(canonical(text), dtype);
    assert_eq!(dtype.row_unit(), Ok(unit));
    let value = TensorType {
        element: dtype,
        shape: vec![1, 4096],
    };
    let planes = value
        .planes(&Slice {
            origin: vec![0, 0],
            extent: vec![1, 4096],
        })
        .unwrap();
    let bytes: u64 = planes.iter().map(|p| p.dense_bytes().unwrap()).sum();
    assert_eq!(bytes, expected, "{:?}", value.element);
}

fn canonical(text: &str) -> DType {
    let term = text.parse::<DType>().unwrap();
    assert_eq!(term.to_string(), text);
    term
}

fn records(text: &str, code: Scalar, elements: u64, bytes: u64, expected: u64) {
    let dtype = canonical(text);
    assert_eq!(dtype, scaled(code, N(elements), F16));
    assert_eq!(dtype.row_unit(), Ok(E(elements)));
    let layout = tensor::Records {
        packing: "fixture".into(),
        elements,
        bytes,
    };
    assert_eq!(layout.row_bytes(0, 4096), Ok(expected));
}

#[test]
fn legacy_row_geometry() {
    // A placed alias shares its canonical term. The two record cases use
    // external layout geometry instead of the default wire packing.
    row("f32", plain(F32), E(1), 16384); // F32
    row("f16", plain(F16), E(1), 8192); // F16
    row("bf16", plain(BF16), E(1), 8192); // Bf16
    row("e4m3", plain(E4M3), E(1), 4096); // E4m3
    row("e5m2", plain(E5M2), E(1), 4096); // E5m2
    row("e2m1", plain(E2M1), E(1), 2048); // E2m1
    row("e8m0", plain(E8M0), E(1), 4096); // E8m0
    row("i64", plain(I(64)), E(1), 32768); // I64
    row("i32", plain(I(32)), E(1), 16384); // I32
    row("i16", plain(I(16)), E(1), 8192); // I16
    row("i8", plain(I(8)), E(1), 4096); // I8
    row("u64", plain(U(64)), E(1), 32768); // U64
    row("u32", plain(U(32)), E(1), 16384); // U32
    row("u16", plain(U(16)), E(1), 8192); // U16
    row("u8", plain(U(8)), E(1), 4096); // U8
    row("bool", plain(Bool), E(1), 4096); // Bool
    row("g32_e2m1_e8m0_n", scaled(E2M1, N(32), E8M0), E(32), 2176); // Mxfp4
    row(
        "g16_e2m1_gr_e4m3_f32_n_n",
        group(E2M1, N(16), scaled(E4M3, Row, F32), false),
        WholeRow,
        2308,
    ); // Nvfp4
    row("g64_u4_bf16_b_bf16", affine(4, 64), E(64), 2304); // U4g64
    row("g64_u8_bf16_b_bf16", affine(8, 64), E(64), 4352); // U8g64
    row("g32_u8_bf16_b_bf16", affine(8, 32), E(32), 4608); // U8g32
    row("g32_u4_bf16_b_bf16", affine(4, 32), E(32), 2560); // U4g32
    row("g32_i4_f16_n", scaled(I(4), N(32), F16), E(32), 2304); // I4g32
    row("g32_i8_f16_n", scaled(I(8), N(32), F16), E(32), 4352); // I8g32
    row("g32_u2_bf16_b_bf16", affine(2, 32), E(32), 1536); // U2g32
    row("g64_u2_bf16_b_bf16", affine(2, 64), E(64), 1280); // U2g64
    row("g128_u2_bf16_b_bf16", affine(2, 128), E(128), 1152); // U2g128
    row("g64_u4_bf16_b_bf16", affine(4, 64), E(64), 2304); // U4g64tiled
    row(
        "g16_u2_g16_u4_f16_n_b_g16_u4_f16_n",
        group(U(2), N(16), scaled(U(4), N(16), F16), true),
        E(256),
        1344,
    ); // U2g16k
    row(
        "g16_i3_g16_i6_f16_n_n",
        group(I(3), N(16), scaled(I(6), N(16), F16), false),
        E(256),
        1760,
    ); // I3g16k
    row(
        "g32_u4_g8_u6_f16_n_b_g8_u6_f16_n",
        group(U(4), N(32), scaled(U(6), N(8), F16), true),
        E(256),
        2304,
    ); // U4g32k
    row(
        "g32_u5_g8_u6_f16_n_b_g8_u6_f16_n",
        group(U(5), N(32), scaled(U(6), N(8), F16), true),
        E(256),
        2816,
    ); // U5g32k
    row(
        "g16_i6_g16_i8_f16_n_n",
        group(I(6), N(16), scaled(I(8), N(16), F16), false),
        E(256),
        3360,
    ); // I6g16k
    row("gr_e4m3_f32_n", scaled(E4M3, Row, F32), WholeRow, 4100); // E4m3row
    row(
        "g128x128_e4m3_f32_n",
        scaled(E4M3, Tile(128, 128), F32),
        E(128),
        4224,
    ); // E4m3tile128
    row("gt_e4m3_f32_n", scaled(E4M3, Global, F32), WholeRow, 4100); // E4m3tensor
    row(
        "g128x128_e4m3_e8m0_n",
        scaled(E4M3, Tile(128, 128), E8M0),
        E(128),
        4128,
    ); // Fp8b128
    row(
        "g32x32_e4m3_e8m0_n",
        scaled(E4M3, Tile(32, 32), E8M0),
        E(32),
        4224,
    ); // Fp8b32
    row("g32_e4m3_e8m0_n", scaled(E4M3, N(32), E8M0), E(32), 4224); // Mxfp8
    records("g128_t3_f16_n", Scalar::T3, 128, 28, 896); // Ptq1_0
    records("g256_i4_f16_n", I(4), 256, 130, 2080); // KvU4 after removing the nibble bias
    row("g128_e4m3_f32_n", scaled(E4M3, N(128), F32), E(128), 4224); // E4m3g128
}

#[test]
fn ternary_source_records_keep_their_own_padding() {
    let records = tensor::Records {
        packing: "source fixture".into(),
        elements: 128,
        bytes: 28,
    };
    for (k, bytes) in [
        (128, 28),
        (256, 56),
        (5120, 1120),
        (17408, 3808),
        (12288, 2688),
    ] {
        assert_eq!(records.row_bytes(0, k), Ok(bytes));
    }
    for k in [0, 64, 129] {
        assert!(records.row_bytes(0, k).is_err());
    }

    assert_ne!(canonical("g128_t3_f16_n"), canonical("g128_u3_f16_n"));
    assert_ne!(canonical("g128_u4_f16_z_u4"), canonical("g128_u4_f16_b_u4"));
}

#[test]
fn state_records_follow_the_actual_head_width() {
    use tensor::{Invalid, Layout, Records, Storage};
    let narrow = Records {
        packing: "offset binary".into(),
        elements: 128,
        bytes: 66,
    };
    let wide = Records {
        elements: 256,
        bytes: 130,
        ..narrow.clone()
    };
    assert_eq!(narrow.row_bytes(0, 256), Ok(132));
    assert_eq!(wide.row_bytes(0, 256), Ok(130));
    let dst = Layout {
        alignment_bytes: 16,
        storage: Storage::Records(narrow),
    };
    let slice = Slice {
        origin: vec![0, 0],
        extent: vec![2, 256],
    };
    let mut value = TensorType {
        element: canonical("g128_i4_f16_n"),
        shape: vec![2, 256],
    };
    assert_eq!(dst.span(&value, &slice), Ok(264));
    let cut = Slice {
        origin: vec![0, 1],
        extent: vec![1, 128],
    };
    assert_eq!(dst.span(&value, &cut), Err(Invalid::Slice));
    value.element = canonical("g256_i4_f16_n");
    assert_eq!(dst.span(&value, &slice), Err(Invalid::Layout));
    assert_ne!(value.element, canonical("g256_u4_f16_n"));
}
