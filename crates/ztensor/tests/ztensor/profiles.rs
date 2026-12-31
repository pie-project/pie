use std::path::PathBuf;

use ztensor::format::cbor;
use ztensor::format::cbor::Value;
use ztensor::vocab::{gguf, CsrPlan};
use ztensor::{Error, Leaf, Object, Rule, Source, Term, Writer};

fn tmp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

fn le_u32s(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32s(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn profiles_every_case() {
    a_group_type_round_trips_plane_by_plane();
    the_writer_checks_planes_against_the_type();
    block_digests_verify_one_window_at_a_time();
    csr_round_trips_through_its_plan();
    a_gguf_block_type_is_kept_byte_for_byte();
}

fn a_group_type_round_trips_plane_by_plane() {
    let path = tmp("planes.zt");
    let term = Term::parse("g32_u4_bf16_b_bf16").unwrap();
    let codes: Vec<u8> = (0..64).collect();
    let scales = [0x3fu8; 8];
    let biases = [0x40u8; 8];

    let mut w = Writer::create(&path).unwrap();
    w.object("q", |o| {
        o.shape([2u64, 64])
            .term(term.clone())
            .planes([&codes[..], &scales[..], &biases[..]])
    })
    .unwrap();
    w.finish().unwrap();

    let src = Source::open(&path).unwrap();
    let q = src.tensor("q").unwrap();
    assert_eq!(q.term(), Some(&term));
    assert_eq!(q.term().unwrap().to_string(), "g32_u4_bf16_b_bf16");
    let bytes = q.map().unwrap();
    let planes = q.planes().unwrap();
    let paths: Vec<&str> = planes.iter().map(|p| p.path.as_str()).collect();
    assert_eq!(paths, ["code", "gain", "offset"]);
    assert_eq!(planes[1].shape, [2, 2]);
    assert_eq!(planes[1].leaf, Leaf::BF16);
    assert_eq!(&bytes[planes[0].range()], &codes[..]);
    assert_eq!(&bytes[planes[1].range()], &scales[..]);
    assert_eq!(&bytes[planes[2].range()], &biases[..]);
    assert_eq!(q.nbytes(), term.canonical_size(&[2, 64]).unwrap());
    assert!(q.verify().unwrap().is_checked());
}

fn the_writer_checks_planes_against_the_type() {
    let path = tmp("planes-bad.zt");
    let mut w = Writer::create(&path).unwrap();
    let term = Term::parse("g32_e2m1_e8m0_n").unwrap();
    let (codes, scales) = ([0u8; 32], [0u8; 2]);

    let err = w
        .object("q", |o| {
            o.shape([64u64]).term(term.clone()).planes([&codes[..]])
        })
        .unwrap_err();
    assert!(err.to_string().contains("2 planes"), "{err}");

    let err = w
        .object("q", |o| {
            o.shape([64u64])
                .term(term.clone())
                .planes([&codes[..], &scales[..1]])
        })
        .unwrap_err();
    assert!(err.to_string().contains("\"gain\""), "{err}");

    let err = w
        .object("q", |o| o.shape([64u64]).term(term.clone()).bytes(&codes))
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "{err}");

    let err = w
        .object("q", |o| {
            o.shape([100u64])
                .term(term.clone())
                .planes([&codes[..], &scales[..]])
        })
        .unwrap_err();
    assert!(err.to_string().contains("g32"), "{err}");
    w.abandon();
}

fn block_digests_verify_one_window_at_a_time() {
    let path = tmp("blocks.zt");
    let data: Vec<u8> = (0..2500u32).map(|i| (i * 7 % 251) as u8).collect();
    let mut w = Writer::options()
        .canonical(false)
        .blocks(1000)
        .create(&path)
        .unwrap();
    w.add("t", [2500u64], Leaf::U8, &data).unwrap();
    w.finish().unwrap();
    let mut w = Writer::options()
        .canonical(false)
        .create(tmp("blocks-none.zt"))
        .unwrap();
    w.add("plain", [4u64], Leaf::U8, &[1, 2, 3, 4]).unwrap();
    w.finish().unwrap();

    let src = Source::open(&path).unwrap();
    let t = src.tensor("t").unwrap();
    let blocks = t.blocks().unwrap();
    assert_eq!(blocks.size, 1000);
    assert_eq!(blocks.digests(t.nbytes()).end - blocks.at, 3 * 8);
    assert_eq!(ztensor::Blocks::count(1000, 2500), 3);
    let bytes = t.map().unwrap();
    for which in 0..3 {
        let span = blocks.span(which, t.nbytes()).unwrap();
        t.verify_block(which, &bytes[span.start as usize..span.end as usize])
            .unwrap();
    }
    assert!(t.verify_block(3, &[]).is_err(), "no fourth block");
    assert!(
        matches!(
            t.verify_block(0, &bytes[..999]),
            Err(Error::InvalidInput(_))
        ),
        "a window of the wrong length is a caller error"
    );
    let mut wrong = bytes[2000..].to_vec();
    wrong[3] ^= 1;
    assert_eq!(
        t.verify_block(2, &wrong).unwrap_err().rule(),
        Some(Rule::Digest)
    );
    // The same bytes in blocks of another size are another blob; of the same
    // size, the one written, whose digests they share.
    let path = tmp("blocks-shared.zt");
    let mut w = Writer::options()
        .canonical(false)
        .blocks(1000)
        .create(&path)
        .unwrap();
    for (name, size) in [("a", 1000), ("b", 1000), ("c", 100)] {
        w.object(name, |o| {
            o.shape([2500u64]).term(Leaf::U8).blocks(size).bytes(&data)
        })
        .unwrap();
    }
    w.finish().unwrap();
    let src = Source::open(&path).unwrap();
    let [a, b, c] = ["a", "b", "c"].map(|name| src.tensor(name).unwrap());
    assert_eq!(a.locate().unwrap().offset, b.locate().unwrap().offset);
    assert_eq!(a.blocks(), b.blocks());
    assert_ne!(a.locate().unwrap().offset, c.locate().unwrap().offset);
    c.verify_block(24, &data[2400..]).unwrap();

    let src = Source::open(tmp("blocks-none.zt")).unwrap();
    assert!(src.tensor("plain").unwrap().blocks().is_none());
    assert!(matches!(
        src.tensor("plain").unwrap().verify_block(0, &[1, 2, 3, 4]),
        Err(Error::Unsupported(_))
    ));

    let err = Writer::options()
        .blocks(1000)
        .create(tmp("blocks-canonical.zt"))
        .unwrap_err();
    assert!(err.to_string().contains("canonical(false)"), "{err}");
}

fn csr_bytes(plan: &CsrPlan, values: &[u8]) -> Vec<u8> {
    let mut buf = vec![0u8; plan.size as usize];
    let indptr = le_u32s(&[0, 1, 2]);
    let indices = le_u32s(&[2, 0]);
    buf[plan.indptr.range()].copy_from_slice(&indptr);
    buf[plan.indices.range()].copy_from_slice(&indices);
    buf[plan.values[0].range()].copy_from_slice(values);
    buf
}

fn csr_round_trips_through_its_plan() {
    let path = tmp("csr.zt");
    let object = Object {
        shape: vec![2, 3],
        term: Some(Term::Leaf(Leaf::F32)),
        layout: Some("zt.sparse_csr/2".into()),
        attributes: Some(cbor::map::<&str, Value>([
            ("index", "u32".into()),
            ("nnz", 2u64.into()),
        ])),
        blob: ztensor::Blob::local(0, 0),
    };
    let plan = CsrPlan::of(
        "m",
        &object.shape,
        object.term.as_ref(),
        object.attributes.as_ref(),
    )
    .unwrap();
    assert_eq!(
        (plan.rows, plan.cols, plan.nnz, plan.index),
        (2, 3, 2, Leaf::U32)
    );
    assert_eq!(plan.indptr.offset, 0);
    assert_eq!(plan.indices.offset, 256);
    assert_eq!(plan.values[0].offset, 512);
    assert_eq!(plan.size, 520);
    let values = f32s(&[1.5, -2.0]);
    let buf = csr_bytes(&plan, &values);

    let mut w = Writer::create(&path).unwrap();
    w.object("m", |o| {
        o.shape([2u64, 3])
            .term(Leaf::F32)
            .layout("zt.sparse_csr/2")
            .attr("index", "u32")
            .attr("nnz", 2u64)
            .bytes(&buf)
    })
    .unwrap();
    w.finish().unwrap();

    let src = Source::open(&path).unwrap();
    let m = src.tensor("m").unwrap();
    assert_eq!(m.layout(), Some("zt.sparse_csr/2"));
    assert!(
        matches!(m.planes(), Err(Error::Unsupported(_))),
        "a named layout places its own planes"
    );
    let stored = src.provenance().as_root().unwrap().object("m").unwrap();
    let plan = CsrPlan::of(
        "m",
        &stored.shape,
        stored.term.as_ref(),
        stored.attributes.as_ref(),
    )
    .unwrap();
    let bytes = m.map().unwrap();
    assert_eq!(&bytes[plan.indices.range()], &le_u32s(&[2, 0])[..]);
    assert_eq!(&bytes[plan.values[0].range()], &values[..]);
    assert!(m.verify().unwrap().is_checked());
}

fn a_gguf_block_type_is_kept_byte_for_byte() {
    let path = tmp("gguf.zt");
    let row = gguf::row_of("q4_0").unwrap();
    assert_eq!(row.layout_id(), "gguf.q4_0/2");
    let term = row.term().unwrap();
    assert_eq!(term.to_string(), "g32_i4_f16_n");
    let blocks: Vec<u8> = (0..72).collect();

    let mut w = Writer::create(&path).unwrap();
    w.object("w", |o| {
        o.shape([2u64, 64])
            .term(term.clone())
            .layout(row.layout_id())
            .attr("elems_per_block", row.elems_per_block)
            .attr("block_bytes", row.block_bytes)
            .bytes(&blocks)
    })
    .unwrap();
    w.finish().unwrap();

    let src = Source::open(&path).unwrap();
    let t = src.tensor("w").unwrap();
    assert_eq!(t.layout(), Some("gguf.q4_0/2"));
    assert_eq!(t.term(), Some(&term));
    assert_eq!(t.map().unwrap(), &blocks[..]);
    assert!(t.verify().unwrap().is_checked());
}

#[cfg(feature = "zstd")]
mod zstd_seekable {
    use super::*;
    use std::borrow::Cow;

    const ENC: &str = "zt.zstd-seekable/1";

    fn writer(path: &PathBuf) -> Writer {
        Writer::options()
            .canonical(false)
            .align(4096)
            .create(path)
            .unwrap()
    }

    #[test]
    fn profiles_1_every_case() {
        encoded_dense_roundtrip();
        corrupt_stream_rejected_not_zero_filled();
    }

    fn encoded_dense_roundtrip() {
        let path = tmp("zstd.zt");
        let data: Vec<u8> = (0..3_000_000u32).map(|i| (i % 251) as u8).collect();

        let mut w = writer(&path);
        w.object("t", |o| {
            o.shape([3_000_000u64])
                .term(Leaf::U8)
                .encoding(ENC)
                .bytes(&data)
        })
        .unwrap();
        w.finish().unwrap();

        let src = Source::open(&path).unwrap();
        let tensor = src.tensor("t").unwrap();
        let stored = src.provenance().as_root().unwrap().object("t").unwrap();
        assert_eq!(stored.blob.encoding.as_deref(), Some(ENC));
        assert_eq!(stored.blob.decoded_length, Some(data.len() as u64));
        assert!(stored.blob.length < data.len() as u64, "should compress");
        assert_eq!(tensor.nbytes(), data.len() as u64);

        assert_eq!(&*tensor.bytes().unwrap(), &data[..]);
        assert!(tensor.verify().unwrap().is_checked());

        let caps = tensor.caps();
        assert!(!caps.map && !caps.locate);
        assert!(matches!(tensor.map(), Err(Error::Unsupported(_))));
        assert!(matches!(tensor.locate(), Err(Error::Unsupported(_))));
        assert!(matches!(tensor.bytes().unwrap(), Cow::Owned(_)));
    }

    fn corrupt_stream_rejected_not_zero_filled() {
        let path = tmp("zstd-corrupt.zt");
        let data = vec![9u8; 100_000];
        let mut w = writer(&path);
        w.object("t", |o| {
            o.shape([100_000u64])
                .term(Leaf::U8)
                .encoding(ENC)
                .bytes(&data)
        })
        .unwrap();
        w.finish().unwrap();

        let mut bytes = std::fs::read(&path).unwrap();
        bytes[4096 + 10] ^= 0xff;
        std::fs::write(&path, &bytes).unwrap();

        let src = Source::open(&path).unwrap();
        let err = src.tensor("t").unwrap().bytes().unwrap_err();
        assert_eq!(err.rule(), Some(Rule::Encoding), "{err:?}");
    }
}
