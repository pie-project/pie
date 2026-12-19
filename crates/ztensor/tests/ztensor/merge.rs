use std::path::PathBuf;

use ztensor::{Leaf, Rule, Source, Writer};

fn tmp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

fn file(name: &str, tensor: &str, bytes: &[u8]) -> PathBuf {
    let path = tmp(name);
    let mut w = Writer::create(&path).unwrap();
    w.add(tensor, [bytes.len() as u64], Leaf::U8, bytes)
        .unwrap();
    w.finish().unwrap();
    path
}

#[test]
fn merge_every_case() {
    tensors_are_one_name_space_that_remembers_its_files();
    a_name_in_two_files_is_refused();
}

fn tensors_are_one_name_space_that_remembers_its_files() {
    let a = vec![1u8; 64];
    let b = vec![2u8; 32];
    let second = file("merge-second.zt", "layer.1.weight", &b);
    let first = file("merge-first.zt", "layer.0.weight", &a);
    let src = Source::open_all(&[second.clone(), first.clone()]).unwrap();

    let names: Vec<&str> = src.names().collect();
    assert_eq!(names, vec!["layer.0.weight", "layer.1.weight"]);

    let at0 = src.tensor("layer.0.weight").unwrap().locate().unwrap();
    let at1 = src.tensor("layer.1.weight").unwrap().locate().unwrap();
    assert_eq!(src.store(at0.store).path(), first);
    assert_eq!(src.store(at1.store).path(), second);

    assert_eq!(src.tensor("layer.0.weight").unwrap().map().unwrap(), &a[..]);
    assert_eq!(src.tensor("layer.1.weight").unwrap().map().unwrap(), &b[..]);
}

fn a_name_in_two_files_is_refused() {
    let a = file("merge-dup-a.zt", "shared", &[1u8; 8]);
    let b = file("merge-dup-b.zt", "shared", &[2u8; 8]);
    let err = Source::open_all(&[a, b]).unwrap_err();
    assert_eq!(err.rule(), Some(Rule::NameCollision));
    let message = format!("{err}");
    assert!(message.contains("shared"), "unhelpful message: {message}");
    assert!(
        message.contains("merge-dup-a") && message.contains("merge-dup-b"),
        "the message must name both files: {message}"
    );
}
