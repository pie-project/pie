use dtype::Group;
use tensor::{Invalid, Slice, TensorType, elements};

#[test]
fn scalars_zero_axes_and_overflow() {
    assert_eq!(elements(&[]), Ok(1));
    assert_eq!(elements(&[u64::MAX, 2, 0]), Ok(0));
    assert_eq!(elements(&[u64::MAX, 2]), Err(Invalid::Overflow));
    let empty = Slice {
        origin: vec![0],
        extent: vec![0],
    };
    assert_eq!(
        empty.project(&[0], Group::Tensor).unwrap().unwrap().extent,
        Vec::<u64>::new()
    );
    assert_eq!(empty.project(&[1], Group::Tensor), Ok(None));
    let overrun = Slice {
        origin: vec![u64::MAX],
        extent: vec![1],
    };
    assert_eq!(overrun.check(&[u64::MAX]), Err(Invalid::Slice));
    assert_eq!(empty.check(&[]), Err(Invalid::Slice));
}

#[test]
fn cuts_keep_the_original_gain_and_its_nested_scale() {
    let group = Group::Consecutive(64);
    assert_eq!(group.factor_shape(&[2, 128]), Ok(vec![2, 2]));
    assert_eq!(group.factor_shape(&[2, 65]), Err(dtype::Invalid::Group));
    let cut = Slice {
        origin: vec![1, 63],
        extent: vec![1, 2],
    };
    let gains = cut.project(&[2, 128], group).unwrap().unwrap();
    assert_eq!(
        gains,
        Slice {
            origin: vec![1, 0],
            extent: vec![1, 2]
        }
    );
    let scales = gains.project(&[2, 2], Group::Row).unwrap().unwrap();
    assert_eq!(
        scales,
        Slice {
            origin: vec![1],
            extent: vec![1]
        }
    );
}

#[test]
fn tile_projection_matches_enumerating_individual_codes() {
    use std::collections::BTreeSet;
    let tile = Group::Tile(3, 2);
    assert_eq!(tile.factor_shape(&[5, 7]), Ok(vec![2, 4]));
    for a in 0..5 {
        for b in a + 1..=5 {
            for c in 0..7 {
                for d in c + 1..=7 {
                    let cut = Slice {
                        origin: vec![a, c],
                        extent: vec![b - a, d - c],
                    };
                    let s = cut.project(&[5, 7], tile).unwrap().unwrap();
                    let expected: BTreeSet<_> = (a..b)
                        .flat_map(|y| (c..d).map(move |x| (y / 3, x / 2)))
                        .collect();
                    let mut actual = BTreeSet::new();
                    for y in 0..s.extent[0] {
                        for x in 0..s.extent[1] {
                            actual.insert((s.origin[0] + y, s.origin[1] + x));
                        }
                    }
                    assert_eq!(actual, expected);
                }
            }
        }
    }
}

#[test]
fn malformed_groups_fail_before_projection() {
    for group in [Group::Consecutive(0), Group::Tile(1, 2), Group::Tile(2, 0)] {
        assert_eq!(group.factor_shape(&[2, 4]), Err(dtype::Invalid::Group));
    }
    assert_eq!(Group::Row.factor_shape(&[]), Err(dtype::Invalid::Group));
    assert_eq!(
        Group::Tile(3, 2).factor_shape(&[2]),
        Err(dtype::Invalid::Group)
    );
}

#[test]
fn empty_rows_do_not_hide_a_factor_overflow() {
    let shape = vec![u64::MAX, 2, 0];
    let all = Slice {
        origin: vec![0; 3],
        extent: shape.clone(),
    };
    let tensor = TensorType {
        shape,
        element: "gr_t3_f16_n".parse().unwrap(),
    };
    assert_eq!(tensor.validate(), Err(Invalid::Overflow));
    assert_eq!(
        all.project(&tensor.shape, Group::Row),
        Err(Invalid::Overflow)
    );
}
