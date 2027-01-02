use dtype::{DType, Invalid, Scalar};
#[test]
fn widths_preserve_distinct_interpretations() {
    for width in 0..=u8::MAX {
        let valid = (1..=64).contains(&width);
        assert_eq!(Scalar::Unsigned(width).bits().is_ok(), valid);
        assert_eq!(Scalar::Signed(width).bits().is_ok(), valid);
    }
    assert_eq!(Scalar::Bool.bits(), Ok(8));
    assert_eq!(Scalar::E2M3.bits(), Ok(6));
    assert_ne!(Scalar::BF16, Scalar::F16);
    assert_ne!(Scalar::E2M1, Scalar::Unsigned(4));
}

#[test]
fn names_are_exact_and_round_trip() {
    for width in 1..=64 {
        for prefix in ['u', 'i'] {
            let text = format!("{prefix}{width}");
            assert_eq!(text.parse::<DType>().unwrap().to_string(), text);
        }
    }
    for text in [
        "bool",
        "t3",
        "bf16",
        "f16",
        "f32",
        "f64",
        "e2m1",
        "e2m3",
        "e3m2",
        "e4m3",
        "e5m2",
        "e8m0",
        "gt_u4_f16_z_u4",
        "g2x3_t3_gr_i8_f32_n_b_f32",
    ] {
        assert_eq!(text.parse::<DType>().unwrap().to_string(), text);
    }
    for text in [
        "BF16",
        "t03",
        " bf16",
        "u0",
        "i65",
        "bf16+tiled",
        "PTQ1_0",
        "g128_t3_f16_n (PTQ1_0)",
    ] {
        assert!(text.parse::<DType>().is_err());
    }
    assert_eq!(
        "g128_t3_f16_n".parse::<DType>().unwrap().code().bits(),
        Err(Invalid::NoFixedWidth)
    );
}
