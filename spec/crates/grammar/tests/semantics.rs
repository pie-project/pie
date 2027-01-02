use grammar::{Error, Mask};

#[test]
fn masks_are_bounded_and_an_empty_set_denies_every_id() {
    assert!(matches!(Mask::pack(33, [], 7), Err(Error::Limit)));
    assert!(Mask::pack(33, [33], 8).is_err());
    assert_eq!(Mask::pack(33, [], 8).unwrap().words(), [0, 0]);
    let mask = Mask::pack(33, [0, 31, 32], 8).unwrap();
    assert_eq!(mask.words(), [0x80000001, 1]);
    for id in 0..64 {
        assert_eq!(mask.allows(id), matches!(id, 0 | 31 | 32));
    }
}

// Independent finite oracle for literal languages. ID 9 is ▁re and ID 11 is ▁a.
// Whole decode replaces markers and removes exactly one initial space.
fn literal(ids: &[u32]) -> String {
    let pieces: String = ids
        .iter()
        .map(|id| match id {
            9 => "▁re",
            11 => "▁a",
            _ => panic!(),
        })
        .collect();
    let replaced = pieces.replace('▁', " ");
    replaced.strip_prefix(' ').unwrap_or(&replaced).into()
}

#[test]
fn first_piece_changes_grammar_and_streaming() {
    let ids = [9, 11];
    assert_eq!(literal(&ids), "re a");
    for split in 0..=ids.len() {
        let mut started = false;
        let mut stream = String::new();
        for chunk in [&ids[..split], &ids[split..]] {
            for &id in chunk {
                if started {
                    stream.push(' ');
                }
                stream.push_str(if id == 9 { "re" } else { "a" });
                started = true;
            }
        }
        assert_eq!(stream, literal(&ids));
    }
    for (pattern, expected) in [("re a", true), (" re a", false)] {
        let candidates = [9, 11]
            .into_iter()
            .filter(|id| pattern.starts_with(&literal(&[*id])));
        let mask = Mask::pack(12, candidates, 4).unwrap();
        assert_eq!(mask.allows(9), expected);
        assert_eq!(literal(&ids) == pattern, expected);
        assert_ne!(" re a" == pattern, expected);
    }
}
