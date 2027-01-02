use tensor_ir::*;

fn ty(dtype: &str, axes: Vec<Axis>, index_of: Option<AxisId>) -> TensorType {
    TensorType {
        dtype: dtype.parse().unwrap(),
        axes,
        index_of,
    }
}

#[test]
fn gather_changes_rows_and_checks_which_axis_an_index_addresses() {
    let (batch, tokens, results) = (AxisId(0), AxisId(1), AxisId(2));
    let b = Axis::Named(batch);
    let t = Axis::Named(tokens);
    let r = Axis::Named(results);
    let h = Axis::Dense(Extent::Fixed(16));
    let source = ty("f16", vec![b.clone(), t, h.clone()], None);
    let mut ids = ty("i32", vec![b.clone(), r.clone()], Some(tokens));
    assert_eq!(
        source.gather(1, &ids, 1),
        Ok(ty("f16", vec![b, r, h], None))
    );
    assert_eq!(source.gather(1, &ids, 2), Err(Invalid::Shape));
    ids.index_of = Some(results);
    assert_eq!(source.gather(1, &ids, 1), Err(Invalid::Index));
    ids.index_of = None;
    assert_eq!(source.gather(1, &ids, 1), Err(Invalid::Index));
    assert!(source.gather(2, &ids, 1).is_ok());
    ids.dtype = "f32".parse().unwrap();
    assert_eq!(source.gather(2, &ids, 1), Err(Invalid::Index));
}

#[test]
fn effects_survive_without_tensor_users() {
    for action in [Channel::Peek, Channel::Take, Channel::Put] {
        let op = Op::Channel {
            port: 7,
            action,
            message: (action == Channel::Put).then_some(Value(0)),
        };
        assert_eq!(op.effect(), Some(Effect::Channel { port: 7, action }));
    }
    let action = Communication::Send { peer: 2, tag: 8 };
    let send = Operation {
        op: Op::Communicate {
            group: 1,
            order: 3,
            action,
            inputs: vec![Value(0)],
        },
        active_rows: None,
        results: vec![],
        predecessors: vec![],
        numerics: None,
    };
    assert_eq!(
        send.op.effect(),
        Some(Effect::Communicate {
            group: 1,
            order: 3,
            action
        })
    );
    let draw = Op::Random {
        distribution: Distribution::Uniform,
        seed: Seed::Keyed {
            key: Value(1),
            counter: Value(2),
        },
        logical_index: Value(0),
    };
    assert_eq!(draw.effect(), None);
    let update = Op::State {
        port: 0,
        access: Access {
            axis: 0,
            selection: Selection::All,
            valid: None,
        },
        action: State::Update {
            prior: 2,
            next: 3,
            value: Value(3),
            collision: Collision::Reject,
        },
    };
    assert_eq!(
        update.effect(),
        Some(Effect::Update {
            port: 0,
            prior: 2,
            next: 3
        })
    );
}
