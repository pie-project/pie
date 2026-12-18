use std::path::PathBuf;

use ztensor::{Leaf, Source, Writer};

fn tmp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

fn payload(seed: u64, len: usize) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

#[test]
fn streaming_every_case() {
    a_streamed_object_matches_a_slice_written_one();
    closing_a_short_blob_is_an_error();
    identical_streamed_blobs_are_shared();
}

fn a_streamed_object_matches_a_slice_written_one() {
    let a = payload(1, 300_000);
    let b = payload(2, 64);

    let sliced = tmp("sliced.zt");
    {
        let mut w = Writer::create(&sliced).unwrap();
        w.add("t.a", [300_000u64], Leaf::U8, &a).unwrap();
        w.add("t.b", [64u64], Leaf::U8, &b).unwrap();
        w.finish().unwrap();
    }

    let streamed = tmp("streamed.zt");
    {
        let mut w = Writer::create(&streamed).unwrap();
        for (name, bytes) in [("t.a", &a), ("t.b", &b)] {
            let mut sink = w
                .stream(name, |o| {
                    o.shape([bytes.len() as u64])
                        .term(Leaf::U8)
                        .length(bytes.len() as u64)
                })
                .unwrap();
            assert_eq!(sink.remaining(), bytes.len() as u64);
            for chunk in bytes.chunks(7919) {
                sink.write(&mut w, chunk).unwrap();
            }
            assert_eq!(sink.written(), bytes.len() as u64);
            assert_eq!(sink.remaining(), 0);
            sink.close(&mut w).unwrap();
        }
        w.finish().unwrap();
    }

    assert_eq!(
        std::fs::read(&sliced).unwrap(),
        std::fs::read(&streamed).unwrap(),
        "a streamed write produced a different file"
    );

    let src = Source::open(&streamed).unwrap();
    assert!(src.tensor("t.a").unwrap().verify().unwrap().is_checked());
    assert!(src.tensor("t.b").unwrap().verify().unwrap().is_checked());
    assert_eq!(&*src.tensor("t.a").unwrap().bytes().unwrap(), &a[..]);
}

fn closing_a_short_blob_is_an_error() {
    let path = tmp("short.zt");
    let mut w = Writer::create(&path).unwrap();
    let mut sink = w
        .stream("t", |o| o.shape([16u64]).term(Leaf::U8).length(16))
        .unwrap();
    sink.write(&mut w, &[0u8; 8]).unwrap();
    let err = sink.close(&mut w).unwrap_err();
    assert!(
        format!("{err}").contains("8 of 16 bytes"),
        "expected a short-blob error, got {err}"
    );
}

fn identical_streamed_blobs_are_shared() {
    let path = tmp("stream-shared.zt");
    let mut w = Writer::create(&path).unwrap();
    for (name, fill) in [("a", 7u8), ("b", 7), ("c", 9)] {
        let mut sink = w
            .stream(name, |o| o.shape([16u64]).term(Leaf::U8).length(16))
            .unwrap();
        sink.write(&mut w, &[fill; 16]).unwrap();
        sink.close(&mut w).unwrap();
    }
    w.add("d", [16u64], Leaf::U8, &[7u8; 16]).unwrap();
    w.finish().unwrap();

    assert_eq!(
        ztensor::read::canonical_violations(&path).unwrap(),
        Vec::<String>::new()
    );
    let src = ztensor::Source::open(&path).unwrap();
    let at = |name: &str| src.tensor(name).unwrap().locate().unwrap().offset;
    assert_eq!(at("a"), at("b"));
    assert_eq!(at("a"), at("d"));
    assert_ne!(at("a"), at("c"));
    assert_eq!(src.tensor("c").unwrap().map().unwrap(), &[9u8; 16]);
    assert!(src.tensor("c").unwrap().verify().unwrap().is_checked());
}
