use state::{Content, Contribution, Inputs, Source};

fn input(port: u32, byte: u8, t: u64) -> Contribution {
    Contribution {
        source: Source::Input(port),
        tensor: tensor::TensorType {
            element: "u8".parse().unwrap(),
            shape: vec![1],
        },
        content: Content::Canonical(vec![byte].into()),
        coordinates: vec![t, 0, 0],
    }
}

#[test]
fn identical_prompt_and_shapes_do_not_identify_a_prefix() {
    let key = |port, pixel, t| Inputs::Known(vec![input(0, 0, 0), input(port, pixel, t)]);
    let saved = key(1, 10, 2);
    assert!(saved.matches(&key(1, 10, 2)));
    assert!(!saved.matches(&key(1, 11, 2)));
    assert!(!saved.matches(&key(1, 10, 3)));
    assert!(!saved.matches(&key(2, 10, 2)));
    assert!(!saved.matches(&Inputs::Known(vec![input(0, 0, 0)])));
}

#[test]
fn evidence_is_scoped_and_missing_is_not_empty() {
    let key = |scope, revision| {
        let mut history = input(0, 0, 0);
        history.source = Source::History {
            port: 3,
            ordinal: 1,
        };
        history.content = Content::Immutable {
            scope,
            object: 8,
            revision,
        };
        Inputs::Known(vec![history])
    };
    assert!(!key(1, 2).matches(&key(2, 2)));
    assert!(!key(1, 2).matches(&key(1, 3)));
    assert!(!Inputs::Unknown.matches(&Inputs::Unknown));
    assert!(!Inputs::Unknown.matches(&Inputs::Known(vec![])));
    assert!(Inputs::Known(vec![]).matches(&Inputs::Known(vec![])));
}
