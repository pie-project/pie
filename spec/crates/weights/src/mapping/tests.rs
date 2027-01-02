use super::*;
use tensor::{Layout, Slice, Storage};

fn request(ty: &str, shape: &[u64]) -> ParameterSlice {
    let ztensor::Type::Standard(element) = ztensor::Type::parse(ty, None).unwrap() else {
        unreachable!()
    };
    ParameterSlice {
        parameter: Parameter {
            name: "a".into(),
            version: 3,
            tensor: tensor::TensorType {
                element,
                shape: shape.to_vec(),
            },
        },
        slice: Slice {
            origin: vec![0; shape.len()],
            extent: shape.to_vec(),
        },
        layout: Layout {
            alignment_bytes: 16,
            storage: Storage::Planes(vec![]),
        },
    }
}

#[test]
fn equal_size_is_insufficient_for_reload() {
    let current = request("f16", &[2, 3]);
    let mut stale = current.clone();
    stale.parameter.version -= 1;
    for other in [
        stale,
        request("bf16", &[2, 3]),
        request("f16", &[6]),
        request("f16", &[3, 2]),
    ] {
        assert_eq!(
            project(&current.parameter, &other),
            Err(Error::Mismatch("a".into()))
        );
    }
    let bias = request("g128_u4_f16_b_u4", &[128]);
    let zero = request("g128_u4_f16_z_u4", &[128]);
    assert_eq!(
        project(&bias.parameter, &zero),
        Err(Error::Mismatch("a".into()))
    );
}

#[test]
fn a_cut_takes_both_groups_and_one_shared_row_gain() {
    let mut r = request("g16_e2m1_gr_e4m3_f32_n_n", &[4, 64]);
    r.slice = Slice {
        origin: vec![2, 31],
        extent: vec![1, 2],
    };
    let planes = project(&r.parameter, &r).unwrap();
    assert_eq!(planes.len(), 3);
    assert_eq!(
        planes[1].selected,
        Slice {
            origin: vec![2, 1],
            extent: vec![1, 2]
        }
    );
    assert_eq!(
        planes[2].selected,
        Slice {
            origin: vec![2],
            extent: vec![1]
        }
    );
    r.slice.origin[1] = u64::MAX;
    assert_eq!(project(&r.parameter, &r), Err(Error::InvalidSlice));
}

#[test]
fn a_full_empty_tensor_can_still_have_a_gain() {
    let full = request("gt_u4_f16_n", &[2, 0]);
    let planes = project(&full.parameter, &full).unwrap();
    assert_eq!(planes[0].dense_bytes(), Ok(0));
    assert_eq!(planes[1].dense_bytes(), Ok(2));
    let mut cut = full.clone();
    cut.slice.extent[0] = 1;
    assert!(project(&full.parameter, &cut).unwrap().is_empty());
}
