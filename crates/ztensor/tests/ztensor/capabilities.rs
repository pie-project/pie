use std::path::PathBuf;

use ztensor::{Leaf, Source, Term, Verified, Writer};

fn tmp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

fn canonical_file(name: &str) -> PathBuf {
    let path = tmp(name);
    let mut w = Writer::create(&path).unwrap();
    w.add("a.weight", [64u64, 64], Leaf::F32, &vec![3u8; 16384])
        .unwrap();
    w.add("b.weight", [128u64], Leaf::BF16, &vec![4u8; 256])
        .unwrap();
    w.finish().unwrap();
    path
}

#[test]
fn capabilities_every_case() {
    a_source_can_be_shared_between_threads();
    verifying_a_tensor_covers_every_plane();
}

fn a_source_can_be_shared_between_threads() {
    let path = canonical_file("threaded.zt");
    let src = std::sync::Arc::new(Source::open(&path).unwrap());
    let mut handles = Vec::new();
    for _ in 0..4 {
        let src = src.clone();
        handles.push(std::thread::spawn(move || {
            let tensor = src.tensor("a.weight").unwrap();
            assert_eq!(tensor.map().unwrap().len(), 16384);
            assert!(tensor.verify().unwrap().is_checked());
        }));
    }
    for handle in handles {
        handle.join().unwrap();
    }
}

fn verifying_a_tensor_covers_every_plane() {
    use ztensor::provide::{Catalog, Entry, Store};

    let path = tmp("verify-all-planes.zt");
    let mut w = Writer::options()
        .canonical(false)
        .align(4096)
        .create(&path)
        .unwrap();
    let (codes, scales) = ([0xabu8; 32], [7u8; 2]);
    w.object("q", |o| {
        o.shape([64u64])
            .term(Term::parse("g32_e2m1_e8m0_n").unwrap())
            .planes([&codes[..], &scales[..]])
    })
    .unwrap();
    w.finish().unwrap();

    let src = Source::open(&path).unwrap();
    let q = src.tensor("q").unwrap();
    assert_eq!(q.verify().unwrap(), Verified::Digest);
    let planes = q.planes().unwrap();
    assert_eq!(planes[1].path, "gain");
    let scales_at = q.locate().unwrap().offset + planes[1].offset;
    let shape = q.shape().to_vec();
    let term = q.term().unwrap().clone();
    let at = q.locate().unwrap();
    drop(src);

    let mut raw = std::fs::read(&path).unwrap();
    raw[scales_at as usize] ^= 0xff;
    std::fs::write(&path, &raw).unwrap();

    let src = Source::open(&path).unwrap();
    let err = src.tensor("q").unwrap().verify().unwrap_err();
    assert_eq!(err.rule(), Some(ztensor::Rule::Digest), "{err}");

    let mut catalog = Catalog::new();
    catalog.insert("bare", Entry::at(shape, term, at));
    let store = Store::index(&path, "zt").unwrap();
    let projected = Source::from_parts(vec![store], catalog).unwrap();
    assert_eq!(
        projected.tensor("bare").unwrap().verify().unwrap(),
        Verified::NoDigest,
        "a tensor with no digest must not report one was checked"
    );
}
