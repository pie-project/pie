use dtype::{DType, Group, Scalar};
use ztensor::{
    Type,
    layout::{array_range, trits},
};

#[test]
fn ternary_is_a_standard_leaf_in_every_position() {
    for s in [
        "t3",
        "u3",
        "i3",
        "g128_t3_f16_n",
        "gt_t3_t3_z_t3",
        "gr_u3_t3_b_g2x4_t3_f32_n",
    ] {
        assert_eq!(Type::parse(s, None).unwrap().spelling(None).unwrap(), s);
    }
    for s in [
        "t",
        "t03",
        "T3",
        "t4",
        "u03",
        "u0",
        "i65",
        "t3_",
        "g1x2_t3_f16_n",
        "g0128_t3_f16_n",
        "g128_t3_f16",
        "g128_t3_f16_n+tiled",
        "g18446744073709551616_t3_f16_n",
    ] {
        assert!(Type::parse(s, None).is_err(), "{s}");
    }
    let mut term = Type::parse("g128_t3_f16_n", None).unwrap();
    if let Type::Standard(DType::Grouped { ref mut group, .. }) = term {
        *group = Group::Consecutive(0);
    }
    assert!(term.spelling(None).is_err());
}

#[test]
fn depth_bound_applies_to_both_branches() {
    let mut branch = "t3".to_owned();
    for _ in 0..7 {
        branch = format!("gt_t3_t3_b_{branch}");
    }
    let full = format!("gt_t3_{branch}_z_{branch}");
    assert_eq!(
        Type::parse(&full, None).unwrap().spelling(None).unwrap(),
        full
    );
    for deep in [format!("gt_t3_{full}_n"), format!("gt_t3_t3_b_{full}")] {
        let ty = deep.parse::<DType>().unwrap();
        assert!(Type::Standard(ty).spelling(None).is_err());
        assert!(Type::parse(&deep, None).is_err());
    }
}

#[test]
fn packing_restarts_only_at_array_boundaries() {
    let t = Scalar::T3;
    let u = Scalar::Unsigned(3);
    assert_eq!(t.bits(), Err(dtype::Invalid::NoFixedWidth));
    assert_eq!(u.bits(), Ok(3));
    assert_eq!(array_range(0, 128, &t), Ok(0..26));
    assert_eq!(array_range(0, 128, &u), Ok(0..48));
    assert_eq!(array_range(0, 256, &t), Ok(0..52));
    assert_eq!(array_range(52, 2, &Scalar::F16), Ok(256..260));
    // Three groups of 128 need 77 bytes, not three separate 26-byte arrays.
    assert_eq!(array_range(0, 384, &t), Ok(0..77));
    assert_eq!(array_range(1, 0, &t), Ok(256..256));
    assert_eq!(array_range(0, u64::MAX, &t), Ok(0..u64::MAX / 5));
    assert!(array_range(u64::MAX - 255, 1280, &t).is_err());
}

#[test]
fn all_ternary_bytes_and_tails() {
    let values = trits(6, &[0xb7, 0x01]).unwrap().collect::<Vec<_>>();
    assert_eq!(values, [-1, 0, 1, -1, 1, 0]);
    assert_eq!(trits(0, &[]).unwrap().count(), 0);
    assert!(trits(0, &[0]).is_err());
    assert!(trits(6, &[0]).is_err());
    assert!(trits(6, &[0, 3]).is_err());
    assert!(trits(6, &[243, 0]).is_err());
    for digits in 1..=5 {
        for b in 0..=255 {
            let mut rest = b;
            let expected: Vec<i8> = (0..digits)
                .map(|_| {
                    let digit = rest % 3;
                    rest /= 3;
                    digit as i8 - 1
                })
                .collect();
            let bytes = [b];
            let result = trits(digits, &bytes);
            if rest == 0 {
                assert_eq!(result.unwrap().collect::<Vec<_>>(), expected);
            } else {
                assert!(result.is_err());
            }
        }
    }
}

#[test]
fn programmatic_types_obey_the_wire_vocabulary() {
    for width in 1..=64 {
        for scalar in [Scalar::Signed(width), Scalar::Unsigned(width)] {
            let ty = Type::Standard(DType::Scalar(scalar));
            assert_eq!(Type::parse(&ty.spelling(None).unwrap(), None), Ok(ty));
        }
    }
    for scalar in [Scalar::Unsigned(0), Scalar::Signed(65)] {
        assert!(
            Type::Standard(DType::Scalar(scalar))
                .spelling(None)
                .is_err()
        );
        assert!(array_range(0, 1, &scalar).is_err());
    }
    assert!(
        Type::Extension("bf16".into())
            .validate(Some(&ztensor::Layout::Permuted(vec![0])))
            .is_err()
    );
}
