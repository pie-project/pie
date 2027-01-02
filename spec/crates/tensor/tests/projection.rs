use tensor::parameter::{Assembly, Parameter, ParameterSlice, Part, Piece, Projection};
use tensor::{Layout, Slice, Storage, TensorType};

#[test]
fn a_layout_cannot_change_a_projection() {
    let tensor = TensorType {
        element: "f32".parse().unwrap(),
        shape: vec![2],
    };
    let parameter = Parameter {
        name: "w".into(),
        version: 1,
        tensor: tensor.clone(),
    };
    let layout = Layout {
        alignment_bytes: 4,
        storage: Storage::Planes(vec![]),
    };
    let row = |i| Slice {
        origin: vec![i],
        extent: vec![1],
    };
    let source = ParameterSlice {
        parameter: parameter.clone(),
        slice: row(1),
        layout: layout.clone(),
    };
    let mut image = Assembly {
        tensor: tensor.clone(),
        layout,
        pieces: vec![
            Piece::Copy {
                source: Box::new(source),
                destination: row(0),
            },
            Piece::Zero {
                destination: row(1),
            },
        ],
    };
    let mut projection = Projection {
        tensor,
        pieces: vec![
            Part::Copy {
                parameter,
                slice: row(1),
                destination: row(0),
            },
            Part::Zero {
                destination: row(1),
            },
        ],
    };
    assert!(image.realizes(&projection));
    image.layout.alignment_bytes = 16;
    assert!(image.realizes(&projection));
    image.pieces.swap(0, 1);
    assert!(!image.realizes(&projection));
    image.pieces.swap(0, 1);
    if let Part::Copy { parameter, .. } = &mut projection.pieces[0] {
        parameter.version += 1;
    }
    assert!(!image.realizes(&projection));
    image.pieces.pop();
    assert!(!image.realizes(&projection));
}
