use std::fs;
use std::path::PathBuf;

use xxhash_rust::xxh3::xxh3_64;
use ztensor::format::cbor;
use ztensor::format::cbor::Value;
use ztensor::format::{ALIGN_CANONICAL, MAGIC, VERSION};
use ztensor::{Leaf, Rule, Source, Term, Verified, Writer};

fn tmp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn container_every_case() {
    roundtrip_dense();
    canonical_is_deterministic();
    tied_weights_share_one_blob();
    reject_corrupt_manifest();
    reject_truncated();
    reject_partial_overlap();
    identical_refs_are_legal();
    reject_size_mismatch();
}

fn roundtrip_dense() {
    let path = tmp("roundtrip.zt");
    let a = f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b: Vec<u8> = (0..10).collect();
    let c: Vec<u8> = vec![7; 7];

    let mut w = Writer::create(&path).unwrap();
    w.add("a.weight", [2u64, 3], Leaf::F32, &a).unwrap();
    w.add("b.bias", [5u64], Leaf::BF16, &b).unwrap();
    w.add("c.mask", [7u64], Leaf::U8, &c).unwrap();
    w.finish().unwrap();

    let src = Source::open(&path).unwrap();
    assert!(matches!(src.provenance(), ztensor::Provenance::Root(_)));
    assert_eq!(src.len(), 3);
    let aw = src.tensor("a.weight").unwrap();
    assert_eq!(aw.shape(), &[2, 3]);
    assert_eq!(aw.term(), Some(&Term::Leaf(Leaf::F32)));
    assert_eq!(aw.layout(), None);
    assert_eq!(aw.map().unwrap(), &a[..]);
    assert_eq!(src.tensor("b.bias").unwrap().map().unwrap(), &b[..]);
    assert_eq!(&*src.tensor("c.mask").unwrap().bytes().unwrap(), &c[..]);
    assert_eq!(aw.verify().unwrap(), Verified::Digest);

    for tensor in src.tensors() {
        assert_eq!(tensor.locate().unwrap().offset % ALIGN_CANONICAL, 0);
    }
}

fn canonical_is_deterministic() {
    let write = |path: &PathBuf| {
        let mut w = Writer::create(path).unwrap();
        w.add("x", [4u64], Leaf::F32, &f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
            .unwrap();
        w.add("y", [2u64], Leaf::U8, &[9, 9]).unwrap();
        w.finish().unwrap();
    };
    let p1 = tmp("det1.zt");
    let p2 = tmp("det2.zt");
    write(&p1);
    write(&p2);
    assert_eq!(fs::read(&p1).unwrap(), fs::read(&p2).unwrap());
}

fn tied_weights_share_one_blob() {
    let path = tmp("tied.zt");
    let data = f32_bytes(&[42.0; 256]);
    let mut w = Writer::create(&path).unwrap();
    w.add("embed", [16u64, 16], Leaf::F32, &data).unwrap();
    w.add("lm_head", [16u64, 16], Leaf::F32, &data).unwrap();
    w.finish().unwrap();

    let src = Source::open(&path).unwrap();
    let e = src.tensor("embed").unwrap().locate().unwrap();
    let l = src.tensor("lm_head").unwrap().locate().unwrap();
    assert_eq!(e.offset, l.offset, "identical blobs must be shared");
    assert_eq!(src.tensor("embed").unwrap().map().unwrap(), &data[..]);
}

fn write_small(path: &PathBuf) {
    let mut w = Writer::create(path).unwrap();
    w.add("t", [2u64], Leaf::U8, &[1, 2]).unwrap();
    w.finish().unwrap();
}

fn expect_reject(path: &PathBuf, rule: Rule) {
    match Source::open(path) {
        Err(e) => assert_eq!(e.rule(), Some(rule), "{e}"),
        Ok(_) => panic!("expected Reject({rule:?}), got a source"),
    }
}

fn reject_corrupt_manifest() {
    let path = tmp("badmanifest.zt");
    write_small(&path);
    let mut bytes = fs::read(&path).unwrap();
    let n = bytes.len();
    let m_off = u64::from_le_bytes(bytes[n - 40..n - 32].try_into().unwrap()) as usize;
    bytes[m_off] ^= 0xff;
    fs::write(&path, &bytes).unwrap();
    expect_reject(&path, Rule::ManifestHash);
}

fn reject_truncated() {
    let path = tmp("truncated.zt");
    write_small(&path);
    let bytes = fs::read(&path).unwrap();
    fs::write(&path, &bytes[..bytes.len() - 10]).unwrap();
    assert!(Source::open(&path).unwrap_err().rule().is_some());
}

fn assemble(path: &PathBuf, data_len: u64, manifest: &Value) {
    let manifest_bytes = cbor::encode(manifest).unwrap();
    let m_off = (8 + data_len).div_ceil(4096) * 4096;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&MAGIC);
    bytes.resize(m_off as usize, 0);
    for b in bytes.iter_mut().take(m_off as usize).skip(8) {
        *b = 0xab;
    }
    bytes.extend_from_slice(&manifest_bytes);
    let mut footer = [0u8; 40];
    footer[0..8].copy_from_slice(&m_off.to_le_bytes());
    footer[8..16].copy_from_slice(&(manifest_bytes.len() as u64).to_le_bytes());
    footer[16..24].copy_from_slice(&xxh3_64(&manifest_bytes).to_le_bytes());
    footer[24..28].copy_from_slice(&VERSION.to_le_bytes());
    footer[32..40].copy_from_slice(&MAGIC);
    bytes.extend_from_slice(&footer);
    fs::write(path, &bytes).unwrap();
}

fn text(s: &str) -> Value {
    Value::Text(s.to_string())
}

fn obj(ty: &str, shape: &[u64], offset: u64, length: u64) -> Value {
    Value::Map(vec![
        (
            text("shape"),
            Value::Array(shape.iter().map(|&d| Value::Uint(d)).collect()),
        ),
        (text("type"), text(ty)),
        (
            text("blob"),
            Value::Map(vec![
                (text("offset"), Value::Uint(offset)),
                (text("length"), Value::Uint(length)),
            ]),
        ),
    ])
}

fn manifest_of(objs: Vec<(&str, Value)>) -> Value {
    Value::Map(vec![(
        text("objects"),
        Value::Map(objs.into_iter().map(|(n, o)| (text(n), o)).collect()),
    )])
}

fn reject_partial_overlap() {
    let path = tmp("overlap.zt");
    let m = manifest_of(vec![
        ("a", obj("f32", &[2048], 4096, 8192)),
        ("b", obj("f32", &[2], 8192, 8)),
    ]);
    assemble(&path, 12288 - 8, &m);
    expect_reject(&path, Rule::BlobOverlap);
}

fn identical_refs_are_legal() {
    let path = tmp("aliased.zt");
    let m = manifest_of(vec![
        ("a", obj("f32", &[2], 4096, 8)),
        ("b", obj("f32", &[2], 4096, 8)),
    ]);
    assemble(&path, 4096 + 8 - 8, &m);
    let src = Source::open(&path).unwrap();
    assert_eq!(
        src.tensor("a").unwrap().map().unwrap(),
        src.tensor("b").unwrap().map().unwrap()
    );
}

fn reject_size_mismatch() {
    let path = tmp("badsize.zt");
    let m = manifest_of(vec![("a", obj("f32", &[3], 4096, 8))]);
    assemble(&path, 8192, &m);
    expect_reject(&path, Rule::Size);
}
