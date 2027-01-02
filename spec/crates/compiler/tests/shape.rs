use compiler::shape::{Bindings, Error, concrete};
use tensor_ir::{Axes, Axis, AxisId, Expr, Extent, SymbolId, TensorType, Value};

#[test]
fn binding_lengths_preserves_identity_and_canonical_groups() {
    let x = SymbolId("x".into());
    let symbolic = Extent::Symbol(x.clone());
    let mut axes = Axes {
        lengths: vec![symbolic.clone(), symbolic.clone()],
        expressions: vec![],
    };
    let mut ty = TensorType {
        dtype: "g64_u4_bf16_b_bf16".parse().unwrap(),
        axes: vec![
            Axis::Named(AxisId(0)),
            Axis::Dense(symbolic.clone()),
            Axis::Dense(Extent::Fixed(128)),
        ],
        index_of: None,
    };
    assert_eq!(concrete(&ty, &axes), Err(Error::Unbound(symbolic)));
    assert_eq!(
        Bindings::new(&[(x.clone(), 64), (x.clone(), 128)]).err(),
        Some(Error::ConflictingBinding(x.clone()))
    );
    Bindings::new(&[(x, 64)])
        .unwrap()
        .specialize(&mut axes, std::slice::from_mut(&mut ty));
    let tensor = concrete(&ty, &axes).unwrap();
    assert_eq!(tensor.shape, [64, 64, 128]);
    assert_eq!(tensor.element, ty.dtype);
    assert_eq!(ty.axes[0], Axis::Named(AxisId(0)));
    let mut other = ty.clone();
    other.axes[0] = Axis::Named(AxisId(1));
    assert_eq!(concrete(&other, &axes).unwrap(), tensor);
    assert!(!ty.aligned(&other));
    ty.axes = vec![
        Axis::Dense(Extent::Fixed(0)),
        Axis::Dense(Extent::Fixed(65)),
    ];
    assert!(matches!(concrete(&ty, &axes), Err(Error::Invalid(_))));
}

#[test]
fn a_runtime_count_is_still_an_operand() {
    let n = SymbolId("n".into());
    let count = Extent::Value(Value(2));
    let mut axes = Axes {
        lengths: vec![count.clone()],
        expressions: vec![Expr::Multiply(Extent::Symbol(n.clone()), count.clone())],
    };
    Bindings::new(&[(n, 8)])
        .unwrap()
        .specialize(&mut axes, &mut []);
    assert_eq!(
        axes.expressions[0],
        Expr::Multiply(Extent::Fixed(8), count.clone())
    );
    let ty = TensorType {
        dtype: "f32".parse().unwrap(),
        axes: vec![Axis::Named(AxisId(0))],
        index_of: None,
    };
    assert_eq!(concrete(&ty, &axes), Err(Error::Unbound(count)));
}

#[test]
fn a_first_frame_is_outside_the_repeated_tail() {
    let frames = SymbolId("frames".into());
    let mut axes = Axes {
        lengths: vec![],
        expressions: vec![Expr::CheckedSub(
            Extent::Symbol(frames.clone()),
            Extent::Fixed(1),
        )],
    };
    Bindings::new(&[(frames, 5)])
        .unwrap()
        .specialize(&mut axes, &mut []);
    assert_eq!(
        axes.expressions[0],
        Expr::CheckedSub(Extent::Fixed(5), Extent::Fixed(1))
    );
}
