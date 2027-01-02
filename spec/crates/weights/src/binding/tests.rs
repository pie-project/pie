use super::*;

fn header(name: &str, ty: &str) -> Header {
    Header {
        name: name.into(),
        shape: vec![2, 3],
        ty: ztensor::Type::parse(ty, None).unwrap(),
        layout: None,
        encoding: None,
        shard: Some("part".into()),
        stored: 0..12,
        xxh3: 17,
        blocks: None,
    }
}

fn select(root: usize, exposed: &str, supplemental: bool) -> Selection {
    Selection {
        root,
        original: "a".into(),
        exposed: exposed.into(),
        supplemental,
    }
}

#[test]
fn aliases_keep_their_original_root_even_at_identical_offsets() {
    let a = [header("unused", "bf16"), header("a", "f16")];
    let b = [header("a", "bf16")];
    let mut selections = [
        select(0, "z", false),
        select(0, "x", true),
        select(1, "x", false),
        select(0, "y", false),
    ];
    for _ in 0..2 {
        let bindings = Bindings::select(&[&a, &b], &selections, 7).unwrap();
        let names: Vec<_> = bindings
            .parameters
            .iter()
            .map(|p| p.name.as_str())
            .collect();
        assert_eq!(names, ["x", "y", "z"]);
        let (x, root, index) = bindings.resolve("x").unwrap();
        assert_eq!((root, index, x.version), (1, 0, 7));
        assert_eq!(x.tensor.element.to_string(), "bf16");
        let (z, root, index) = bindings.resolve("z").unwrap();
        assert_eq!((root, index), (0, 1));
        assert_eq!(z.tensor.element.to_string(), "f16");
        assert!(matches!(bindings.resolve("a"), Err(Error::Missing(_))));
        selections.reverse();
    }
}

#[test]
fn ambiguity_is_local_and_cannot_disappear_into_absence() {
    let a = [header("a", "f16")];
    let b = Bindings::select(
        &[&a, &a],
        &[
            select(1, "x", true),
            select(0, "x", true),
            select(1, "ok", true),
        ],
        4,
    )
    .unwrap();
    assert_eq!(b.parameters.len(), 1);
    assert_eq!(b.resolve("ok").unwrap().1, 1);
    assert_eq!(
        b.resolve("x"),
        Err(Error::Ambiguous {
            name: "x".into(),
            roots: vec![0, 1]
        })
    );
}

#[test]
fn invalid_selections_never_fall_back() {
    let a = [header("a", "bf16")];
    let roots: &[&[Header]] = &[&a, &[]];
    let error = |s: &[Selection]| Bindings::select(roots, s, 1).err().unwrap();
    assert_eq!(
        error(&[select(0, "w", false), select(0, "w", false)]),
        Error::Duplicate("w".into())
    );
    assert_eq!(error(&[select(2, "w", false)]), Error::InvalidRoot(2));
    assert_eq!(
        error(&[select(0, "", false)]),
        Error::InvalidName("".into())
    );
    assert_eq!(
        error(&[select(0, "w", true), select(1, "w", false)]),
        Error::Source(ztensor::Error::MissingTensor("a".into()))
    );
}
