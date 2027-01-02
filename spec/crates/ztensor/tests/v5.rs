use ztensor::{
    Blocks, Encoding, Error, Header,
    layout::array_range,
    wire::{Footer, MAGIC},
};

fn leaf(text: &str) -> dtype::Scalar {
    text.parse().unwrap()
}

// The 351-byte file and both plane examples come from design/ztensor/README.md.
const TAIL: [u8; 32] = [
    0x3d, 0, 0, 0, 0, 0, 0, 0, 0x3f, 0x9e, 0x5f, 0x18, 0x79, 0xa2, 0xa2, 0xce, 5, 0, 0, 0, 0, 0, 0,
    0, 0x89, 0x5a, 0x54, 0x32, 0x0d, 0x0a, 0x1a, 0x0a,
];

#[test]
fn locate_the_manifest_before_reading_it() {
    let footer = Footer::parse(351, MAGIC, TAIL).unwrap();
    assert_eq!(footer.manifest, 258..319);
    assert_eq!(footer.xxh3, 0xcea2a279185f9e3f);
    assert!(Footer::parse(100, MAGIC, TAIL).is_err());
    assert!(Footer::parse(351, [0; 8], TAIL).is_err());
    for offset in 16..32 {
        let mut modified = TAIL;
        modified[offset] ^= 1;
        assert!(Footer::parse(351, MAGIC, modified).is_err());
    }
    for size in [0_u64, (1 << 30) + 1, u64::MAX] {
        let mut modified = TAIL;
        modified[..8].copy_from_slice(&size.to_le_bytes());
        assert!(Footer::parse(u64::MAX, MAGIC, modified).is_err());
    }
}

#[test]
fn dense_and_sparse_ranges_match_published_examples() {
    assert_eq!(array_range(0, 3, &leaf("u4")), Ok(0..2));
    assert_eq!(array_range(0, 128, &leaf("u4")), Ok(0..64));
    assert_eq!(array_range(64, 2, &leaf("bf16")), Ok(256..260));
    assert_eq!(array_range(260, 2, &leaf("bf16")), Ok(512..516));
    assert_eq!(array_range(0, 4097, &leaf("u32")), Ok(0..16388));
    assert_eq!(array_range(16388, 1024, &leaf("u32")), Ok(16640..20736));
    assert_eq!(array_range(20736, 1024, &leaf("bf16")), Ok(20736..22784));
}

#[test]
fn count_bits_before_narrowing() {
    assert_eq!(array_range(1, 0, &leaf("u8")), Ok(256..256));
    assert_eq!(array_range(0, u64::MAX, &leaf("u8")), Ok(0..u64::MAX));
    assert_eq!(
        array_range(0, u64::MAX, &leaf("u9")),
        Err(Error::InvalidRange)
    );
    assert_eq!(
        array_range(u64::MAX, 0, &leaf("u1")),
        Err(Error::InvalidRange)
    );
}

fn header() -> Header {
    Header {
        name: "w".into(),
        shape: vec![22784],
        ty: ztensor::Type::parse("u8", None).unwrap(),
        layout: None,
        encoding: Some(Encoding {
            id: "zt.zstd-seekable/1".into(),
            decoded_bytes: 22784,
        }),
        stored: 4096..6995,
        shard: None,
        xxh3: 0,
        blocks: Some(Blocks {
            size: 4096,
            at: 7000,
            pages: vec![0; 8],
        }),
    }
}

#[test]
fn decoded_ranges_ignore_file_placement_and_compression() {
    let mut tensor = header();
    assert_eq!(tensor.blocks.as_ref().unwrap().table(22784), Ok(7000..7048));
    assert_eq!(tensor.verification_range(4090..4100), Ok(0..8192));
    assert_eq!(tensor.verification_range(4096..8192), Ok(4096..8192));
    assert_eq!(tensor.verification_range(22783..22784), Ok(20480..22784));
    assert_eq!(tensor.verification_range(22784..22784), Ok(22784..22784));
    assert_eq!(
        tensor.verification_range(22785..22785),
        Err(Error::InvalidRange)
    );
    tensor.encoding = None;
    tensor.stored = 8192..30976;
    tensor.blocks.as_mut().unwrap().at = 31000;
    assert_eq!(tensor.verification_range(4090..4100), Ok(0..8192));
    tensor.blocks = None;
    assert_eq!(tensor.verification_range(4090..4100), Ok(0..22784));
}

#[test]
fn page_boundary_and_corrupt_descriptors() {
    let mut blocks = Blocks {
        size: 4096,
        at: 0,
        pages: vec![0; 8],
    };
    let one_page = 2048 * 4096;
    assert_eq!(blocks.table(one_page), Ok(0..16384));
    assert_eq!(blocks.table(one_page + 1), Err(Error::InvalidIndex));
    blocks.pages.extend([0; 8]);
    assert_eq!(blocks.table(one_page + 1), Ok(0..16392));
    blocks.at = u64::MAX - 7;
    assert_eq!(blocks.table(one_page + 1), Err(Error::InvalidRange));
    for (size, at) in [(4096, 1), (0, 0), (2048, 0), (6144, 0)] {
        let bad = Blocks {
            size,
            at,
            pages: vec![0; 8],
        };
        assert_eq!(bad.table(1), Err(Error::InvalidIndex));
    }
}
