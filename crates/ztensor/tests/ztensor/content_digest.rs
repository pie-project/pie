use std::path::PathBuf;

use ztensor::{Digest, DigestAlgorithm, Leaf, Writer};

fn tmp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

fn f32s(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn digest_of(path: &PathBuf) -> Digest {
    ztensor::read::manifest_of(path)
        .unwrap()
        .unwrap()
        .content_digest(DigestAlgorithm::Sha256)
        .unwrap()
}

#[test]
fn content_digest_every_case() {
    placement_does_not_change_the_content_digest();
    a_layout_changes_the_content_digest();
}

fn placement_does_not_change_the_content_digest() {
    let a = f32s(&[1.0, 2.0, 3.0, 4.0]);
    let b = vec![9u8; 300];

    let canonical = tmp("cd-canonical.zt");
    let mut w = Writer::create(&canonical).unwrap();
    w.add("a", [4u64], Leaf::F32, &a).unwrap();
    w.add("b", [300u64], Leaf::U8, &b).unwrap();
    w.finish().unwrap();

    let floor = tmp("cd-floor.zt");
    let mut w = Writer::options()
        .canonical(false)
        .align(4096)
        .create(&floor)
        .unwrap();
    w.add("b", [300u64], Leaf::U8, &b).unwrap();
    w.add("a", [4u64], Leaf::F32, &a).unwrap();
    w.finish().unwrap();

    assert_ne!(
        std::fs::read(&canonical).unwrap(),
        std::fs::read(&floor).unwrap()
    );
    assert_eq!(
        digest_of(&canonical),
        digest_of(&floor),
        "64 KiB and 4 KiB placement describe the same model"
    );
    assert_eq!(digest_of(&canonical).algorithm, "sha256");
}

fn a_layout_changes_the_content_digest() {
    let data = vec![1u8; 64];
    let canonical = tmp("cd-layout-canonical.zt");
    let mut w = Writer::create(&canonical).unwrap();
    w.add("t", [64u64], Leaf::U8, &data).unwrap();
    w.finish().unwrap();

    let named = tmp("cd-layout-named.zt");
    let mut w = Writer::create(&named).unwrap();
    w.object("t", |o| {
        o.shape([64u64])
            .term(Leaf::U8)
            .layout("x.custom/1")
            .bytes(&data)
    })
    .unwrap();
    w.finish().unwrap();

    assert_ne!(digest_of(&canonical), digest_of(&named));
}
