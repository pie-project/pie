//! The parts llama.cpp splits a GGUF into (`name-00001-of-00003.gguf`, the
//! whole's metadata in the first and `split.*` in each) read as the whole,
//! whichever is named, or their folder; one missing or renamed is told.

use std::path::Path;

use checkpoint::file::snapshot::open;

/// A GGUF of the i32 `tensors`, one value each, stating the u32 `states`.
fn gguf(states: &[(&str, u32)], tensors: &[(&str, i32)]) -> Vec<u8> {
    let text = |out: &mut Vec<u8>, text: &str| {
        out.extend((text.len() as u64).to_le_bytes());
        out.extend(text.as_bytes());
    };
    let mut file = b"GGUF".to_vec();
    file.extend(3u32.to_le_bytes());
    file.extend((tensors.len() as u64).to_le_bytes());
    file.extend((states.len() as u64).to_le_bytes());
    for (key, value) in states {
        text(&mut file, key);
        file.extend(4u32.to_le_bytes());
        file.extend(value.to_le_bytes());
    }
    for (at, (name, _)) in tensors.iter().enumerate() {
        text(&mut file, name);
        file.extend(1u32.to_le_bytes());
        file.extend(1u64.to_le_bytes());
        file.extend(26u32.to_le_bytes());
        file.extend((32 * at as u64).to_le_bytes());
    }
    for (_, value) in tensors {
        file.resize(file.len().next_multiple_of(32), 0);
        file.extend(value.to_le_bytes());
    }
    file.resize(file.len().next_multiple_of(32), 0);
    file
}

fn held(path: &Path) -> Vec<(String, Vec<u8>)> {
    let source = open(path).unwrap_or_else(|why| panic!("{}: {why}", path.display()));
    assert!(source.attributes().unwrap().get("block_count").is_some());
    let mut held: Vec<_> = (source.tensors())
        .map(|tensor| (tensor.name().to_string(), tensor.bytes().unwrap().to_vec()))
        .collect();
    held.sort();
    held
}

#[test]
fn a_split_gguf_reads_as_the_whole_from_any_of_its_parts() {
    let dir = tempfile::tempdir().unwrap();
    let whole = dir.path().join("whole.gguf");
    let tensors = [("a", 1), ("b", 2), ("c", 3)];
    std::fs::write(&whole, gguf(&[("block_count", 1)], &tensors)).unwrap();
    let whole = held(&whole);

    let folder = dir.path().join("split");
    std::fs::create_dir(&folder).unwrap();
    let part = |no: usize| folder.join(format!("m-{no:05}-of-00003.gguf"));
    let of = |no: u32| {
        [
            ("split.no", no),
            ("split.count", 3),
            ("split.tensors.count", 3),
        ]
    };
    // (the first part may hold the metadata alone)
    let first = [&[("block_count", 1)][..], &of(0)].concat();
    std::fs::write(part(1), gguf(&first, &[])).unwrap();
    std::fs::write(part(2), gguf(&of(1), &tensors[..2])).unwrap();
    std::fs::write(part(3), gguf(&of(2), &tensors[2..])).unwrap();
    for at in [part(1), part(2), part(3), folder.clone()] {
        assert_eq!(held(&at), whole, "{}", at.display());
    }

    let refused = |at: &Path| open(at).expect_err("refused").to_string();
    std::fs::write(part(3), gguf(&of(2), &[])).unwrap();
    let why = refused(&part(1));
    assert!(why.contains("hold 2 tensors, and it states 3"), "{why}");
    std::fs::rename(part(3), dir.path().join("renamed.gguf")).unwrap();
    let why = refused(&part(1));
    assert!(why.contains("m-00003-of-00003.gguf"), "{why}");
    let why = refused(&dir.path().join("renamed.gguf"));
    assert!(why.contains("one of the 3 parts"), "{why}");
}
