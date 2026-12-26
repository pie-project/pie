use std::fs;
use std::path::PathBuf;

use ztensor::{format::cbor::Value, Error, Leaf, Source, Writer};

fn tmp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

fn f32s(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn offset_of(src: &Source, name: &str) -> u64 {
    src.tensor(name).unwrap().locate().unwrap().offset
}

#[test]
fn append_every_case() {
    the_original_file_is_a_prefix_of_the_appended_one();
    a_half_finished_append_is_undone_by_truncating();
    a_name_already_in_the_file_is_refused();
    a_relabelled_object_keeps_its_data_where_it_lies();
}

fn the_original_file_is_a_prefix_of_the_appended_one() {
    let path = tmp("append-basic.zt");
    let a = f32s(&[1.0, 2.0, 3.0, 4.0]);
    let mut w = Writer::options().canonical(false).create(&path).unwrap();
    w.add("a", [4u64], Leaf::F32, &a).unwrap();
    w.finish().unwrap();

    let original = fs::read(&path).unwrap();
    let a_off = offset_of(&Source::open(&path).unwrap(), "a");

    let b = f32s(&[9.0; 8]);
    let mut w = Writer::append(&path).unwrap();
    w.add("b", [8u64], Leaf::F32, &b).unwrap();
    w.finish().unwrap();

    let after = fs::read(&path).unwrap();
    assert!(after.len() > original.len(), "an append only extends");
    assert_eq!(
        &after[..original.len()],
        &original[..],
        "every original byte, including the old manifest and footer, must survive"
    );

    let src = Source::open(&path).unwrap();
    assert_eq!(src.names().collect::<Vec<_>>(), vec!["a", "b"]);
    assert_eq!(src.tensor("a").unwrap().map().unwrap(), &a[..]);
    assert_eq!(src.tensor("b").unwrap().map().unwrap(), &b[..]);
    assert_eq!(offset_of(&src, "a"), a_off);
}

fn a_half_finished_append_is_undone_by_truncating() {
    let path = tmp("append-crash.zt");
    let mut w = Writer::options().canonical(false).create(&path).unwrap();
    w.add("a", [4u64], Leaf::F32, &f32s(&[1.0; 4])).unwrap();
    w.finish().unwrap();
    let original = fs::read(&path).unwrap();

    let mut w = Writer::append(&path).unwrap();
    w.add("b", [4096u64], Leaf::F32, &vec![9u8; 16384]).unwrap();
    drop(w);

    fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(original.len() as u64)
        .unwrap();

    assert_eq!(fs::read(&path).unwrap(), original);
    let src = Source::open(&path).unwrap();
    assert_eq!(src.names().collect::<Vec<_>>(), vec!["a"]);
}

fn a_name_already_in_the_file_is_refused() {
    let path = tmp("append-dup.zt");
    let mut w = Writer::options().canonical(false).create(&path).unwrap();
    w.add("t", [1u64], Leaf::F32, &f32s(&[1.0])).unwrap();
    w.finish().unwrap();

    let mut w = Writer::append(&path).unwrap();
    let err = w.add("t", [1u64], Leaf::F32, &f32s(&[2.0])).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "{err}");
    w.abandon();

    assert_eq!(Source::open(&path).unwrap().len(), 1);
}

fn a_relabelled_object_keeps_its_data_where_it_lies() {
    let (path, a) = (tmp("append-relabel.zt"), f32s(&[1.0, 2.0]));
    let mut w = Writer::options().canonical(false).create(&path).unwrap();
    w.add("old/a", [2u64], Leaf::F32, &a).unwrap();
    w.add("b", [1u64], Leaf::F32, &a[..4]).unwrap();
    let attrs = ztensor::format::cbor::map([("nnz", 2u64.into()), ("index", Value::from("u32"))]);
    #[rustfmt::skip]
    w.object("csr", |o| o.shape([2u64, 3]).term(Leaf::F32)
        .layout("zt.sparse_csr/2").attributes(attrs.clone()).bytes(&[0; 520])).unwrap();
    w.finish().unwrap();
    let original = fs::read(&path).unwrap();
    let at = offset_of(&Source::open(&path).unwrap(), "old/a");
    let mut w = Writer::append(&path).unwrap();
    let taken = matches!(w.relabel("old/a", "b", None), Err(Error::InvalidInput(_)));
    let missing = matches!(w.relabel("none", "c", None), Err(Error::NotFound(_)));
    assert!(taken && missing, "a taken or missing name is refused");
    assert!(w.relabel("csr", "lost", None).is_err());
    let kind = Value::Map(vec![(Value::from("kind"), Value::from("x"))]);
    w.relabel("old/a", "a", Some(kind.clone())).unwrap();
    w.finish().unwrap();
    let src = Source::open(&path).unwrap();
    assert_eq!(&fs::read(&path).unwrap()[..original.len()], &original[..]);
    assert_eq!(src.names().collect::<Vec<_>>(), vec!["a", "b", "csr"]);
    assert_eq!(src.tensor("a").unwrap().attributes(), Some(&kind));
    assert_eq!(src.tensor("csr").unwrap().attributes(), Some(&attrs));
    assert_eq!(offset_of(&src, "a"), at);
    assert_eq!(src.tensor("a").unwrap().map().unwrap(), &a[..]);
}
