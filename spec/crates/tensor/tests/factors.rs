use dtype::{
    DType,
    Group::{self, Consecutive as N, Row, Tensor as Global, Tile},
    Offset,
    RowUnit::Elements as E,
    Scalar::{self, E2M1, E4M3, F16, F32, Unsigned as U},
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

fn tensor(element: DType, dims: &[u64]) -> TensorType {
    TensorType {
        element,
        shape: dims.to_vec(),
    }
}

fn full(dims: &[u64]) -> Slice {
    Slice {
        origin: vec![0; dims.len()],
        extent: dims.to_vec(),
    }
}

#[test]
fn nested_gain_keeps_the_original_row() {
    use dtype::Factor::Gain;
    let bank = tensor(
        group(E2M1, N(16), scaled(E4M3, Row, F32), false),
        &[2, 3, 32],
    );
    let cut = Slice {
        origin: vec![1, 2, 15],
        extent: vec![1, 1, 2],
    };
    let planes = bank.planes(&cut).unwrap();
    assert_eq!(planes.len(), 3);
    assert!(planes[0].path.is_empty());
    assert_eq!(planes[0].selected, cut);
    assert_eq!(planes[1].path, [Gain]);
    assert_eq!(planes[1].shape, [2, 3, 2]);
    assert_eq!(
        planes[1].selected,
        Slice {
            origin: vec![1, 2, 0],
            extent: vec![1, 1, 2]
        }
    );
    assert_eq!(planes[2].path, [Gain, Gain]);
    assert_eq!(planes[2].shape, [2, 3]);
    assert_eq!(
        planes[2].selected,
        Slice {
            origin: vec![1, 2],
            extent: vec![1, 1]
        }
    );
}

#[test]
fn sharing_and_rounding_are_per_plane() {
    use dtype::Factor::{Bias, Gain, ZeroPoint};
    let dims = [129, 256];
    for (groups, factors) in [(Row, 129), (Global, 1), (Tile(128, 128), 4), (N(128), 258)] {
        let value = tensor(scaled(E4M3, groups, F32), &dims);
        assert_eq!(
            value.planes(&full(&dims)).unwrap()[1].dense_bytes(),
            Ok(4 * factors)
        );
    }
    let k = group(U(4), N(32), scaled(U(6), N(8), F16), true);
    let planes = tensor(k, &[256]).planes(&full(&[256])).unwrap();
    assert_eq!(
        planes
            .iter()
            .map(|p| p.dense_bytes().unwrap())
            .collect::<Vec<_>>(),
        [128, 6, 2, 6, 2]
    );
    assert_eq!(planes[2].path, [Gain, Gain]);
    assert_eq!(planes[4].path, [Bias, Gain]);
    let zero = DType::Grouped {
        codes: U(4),
        group: N(128),
        gain: Box::new(plain(F16)),
        offset: Offset::ZeroPoint(Box::new(plain(U(4)))),
    };
    let planes = tensor(zero, &[128]).planes(&full(&[128])).unwrap();
    assert_eq!(planes[2].path, [ZeroPoint]);
    assert_eq!(planes[2].dense_bytes(), Ok(1));
}

#[test]
fn ternary_is_a_value_domain_and_has_no_fixed_width() {
    use dtype::Invalid;
    assert_eq!(Scalar::T3.bits(), Err(Invalid::NoFixedWidth));
    assert_eq!(U(3).bits(), Ok(3));
    let t = tensor(scaled(Scalar::T3, N(128), F16), &[256]);
    assert_eq!(t.element.row_unit(), Ok(E(128)));
    let cut = Slice {
        origin: vec![127],
        extent: vec![2],
    };
    let planes = t.planes(&cut).unwrap();
    assert_eq!(
        planes[0].dense_bytes(),
        Err(tensor::Invalid::Type(Invalid::NoFixedWidth))
    );
    assert_eq!(planes[1].selected.extent, [2]);
}

#[test]
fn geometry_checks_nested_groups_and_overflow() {
    use dtype::Invalid;
    let nested = group(U(4), N(32), scaled(U(6), N(8), F16), true);
    assert_eq!(
        tensor(nested, &[0, 32]).validate(),
        Err(tensor::Invalid::Type(Invalid::Group))
    );
    let mut split = group(U(4), N(2), scaled(U(6), N(6), F16), false);
    if let DType::Grouped { offset, .. } = &mut split {
        *offset = Offset::Bias(Box::new(scaled(U(4), N(4), F16)));
    }
    assert_eq!(split.row_unit(), Ok(E(24)));
    assert_eq!(
        group(U(4), N(u64::MAX), split, false).row_unit(),
        Err(Invalid::Overflow)
    );
    let planes = tensor(plain(F32), &[u64::MAX])
        .planes(&full(&[u64::MAX]))
        .unwrap();
    assert_eq!(planes[0].dense_bytes(), Err(tensor::Invalid::Overflow));
}
