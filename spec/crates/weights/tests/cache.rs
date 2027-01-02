#![cfg(feature = "ztensor")]

use tensor::{Layout, Packing, PlaneLayout, Slice, Storage, parameter::ParameterSlice};
use weights::{CacheKey, parameter_from_header};
use ztensor::{Header, Type, wire::Manifest};

fn file(shape: &[u64]) -> Manifest {
    Manifest {
        tensors: vec![Header {
            name: "w".into(),
            shape: shape.to_vec(),
            ty: Type::parse("f32", None).unwrap(),
            layout: None,
            encoding: None,
            stored: 256..280,
            shard: None,
            xxh3: 42,
            blocks: None,
        }],
        metadata: None,
        shards: Default::default(),
    }
}

fn key<'a>(file: &'a Manifest, request: &'a ParameterSlice, revision: u64) -> CacheKey<'a> {
    CacheKey {
        content: file.content().unwrap().remove("w").unwrap(),
        request,
        revision,
    }
}

#[test]
fn neither_the_same_checksum_nor_the_same_name_establishes_a_hit() {
    let matrix = file(&[2, 3]);
    let flat = file(&[6]);
    let row = ParameterSlice {
        parameter: parameter_from_header(&matrix.tensors[0], 5).unwrap(),
        slice: Slice {
            origin: vec![0, 0],
            extent: vec![1, 3],
        },
        layout: Layout {
            alignment_bytes: 4,
            storage: Storage::Planes(vec![PlaneLayout {
                path: vec![],
                offset_bytes: 0,
                axis_order: vec![0, 1],
                packing: Packing::Dense,
            }]),
        },
    };
    let base = key(&matrix, &row, 1);
    assert_ne!(base, key(&flat, &row, 1));
    assert_ne!(base, key(&matrix, &row, 2));
    let mut changed = row.clone();
    changed.slice.origin[0] = 1;
    assert_ne!(base, key(&matrix, &changed, 1));
    changed = row.clone();
    changed.parameter.version += 1;
    assert_ne!(base, key(&matrix, &changed, 1));
    changed = row.clone();
    changed.layout.alignment_bytes = 8;
    assert_ne!(base, key(&matrix, &changed, 1));
}
