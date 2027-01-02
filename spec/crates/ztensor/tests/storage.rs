//! Isolation, aliasing and placement regressions adapted to the v5 wire rules.
use ztensor::{
    Blocks, Container, Encoding, Error, Header, Layout,
    wire::{Footer, MAGIC, Manifest, Shard, version},
};

fn raw(name: &str, start: u64, length: u64) -> Header {
    Header {
        name: name.into(),
        shape: vec![length],
        ty: ztensor::Type::parse("u8", None).unwrap(),
        layout: None,
        stored: start..start + length,
        encoding: None,
        shard: None,
        xxh3: 1,
        blocks: None,
    }
}

fn index(tensors: Vec<Header>) -> Manifest {
    Manifest {
        tensors,
        shards: Default::default(),
        metadata: None,
    }
}

#[test]
fn dispatch_uses_the_common_suffix_only() {
    let mut tail = [0; 32];
    tail[16..20].copy_from_slice(&4_u32.to_le_bytes());
    tail[24..].copy_from_slice(&MAGIC);
    assert_eq!(version(MAGIC, tail[16..].try_into().unwrap()), Ok(4));
    assert!(matches!(
        Footer::parse(512, MAGIC, tail),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn tied_storage_requires_the_entire_descriptor() {
    let mut view = raw("b", 256, 512);
    view.shape = vec![2, 256];
    let mut doc = index(vec![raw("a", 256, 512), view]);
    assert!(doc.check_ranges(768).is_ok());
    doc.tensors[1].xxh3 += 1;
    assert!(doc.check_ranges(768).is_err());
    doc.tensors[1].xxh3 -= 1;
    doc.tensors[1].encoding = Some(Encoding {
        id: "example.codec/1".into(),
        decoded_bytes: 512,
    });
    assert!(doc.check_ranges(768).is_err());
    doc.tensors[1].encoding = None;
    let table = Blocks {
        size: 4096,
        at: 768,
        pages: vec![0; 8],
    };
    doc.tensors[1].blocks = Some(table.clone());
    assert!(doc.check_ranges(776).is_err());
    doc.tensors[0].blocks = Some(table);
    assert!(doc.check_ranges(776).is_ok());
}

#[test]
fn table_and_payload_cannot_overlap_even_for_different_names() {
    let mut a = raw("a", 256, 256);
    a.blocks = Some(Blocks {
        size: 4096,
        at: 512,
        pages: vec![0; 8],
    });
    let mut doc = index(vec![a, raw("b", 512, 256)]);
    assert!(doc.check_ranges(768).is_err());
    doc.tensors[0].blocks.as_mut().unwrap().at = 768;
    assert!(doc.check_ranges(775).is_err());
    assert!(doc.check_ranges(776).is_ok());
    doc.tensors[1].blocks = doc.tensors[0].blocks.clone();
    assert!(doc.check_ranges(776).is_err());
}

#[test]
fn each_source_has_its_own_zero_and_end() {
    let mut doc = index(vec![raw("a", 0, 256), raw("b", 0, 256)]);
    for (i, id) in ["one", "two"].into_iter().enumerate() {
        doc.tensors[i].shard = Some(id.into());
        assert!(doc.check_ranges(8).is_err());
        doc.shards.insert(id.into(), Shard { size: 256, xxh3: 1 });
    }
    assert!(doc.check_ranges(8).is_ok());
    doc.shards.get_mut("two").unwrap().size -= 1;
    assert!(doc.check_ranges(8).is_err());
}

#[test]
fn empty_payload_is_local_and_has_the_empty_digest() {
    let mut doc = index(vec![raw("empty", 0, 0)]);
    assert!(doc.check_ranges(8).is_err());
    doc.tensors[0].xxh3 = 0x2d06_8005_38d3_94c2;
    assert!(doc.check_ranges(8).is_ok());
    doc.tensors[0].stored = 256..256;
    assert!(doc.check_ranges(512).is_err());
}

#[test]
fn bounded_interval_pairs_match_a_byte_oracle() {
    for a in [256, 512, 768] {
        for b in [256, 512, 768] {
            for n in [1, 255, 256, 257, 512] {
                for m in [1, 255, 256, 257, 512] {
                    let overlap = (a..a + n).any(|x| (b..b + m).contains(&x));
                    let allowed = !overlap || (a == b && n == m);
                    let doc = index(vec![raw("a", a, n), raw("b", b, m)]);
                    assert_eq!(doc.check_ranges(1280).is_ok(), allowed);
                }
            }
        }
    }
}

#[test]
fn identity_ignores_relocation_and_encoding_but_keeps_layout() {
    let a = index(vec![raw("w", 256, 16)]);
    let mut b = index(vec![raw("w", 4096, 9)]);
    b.tensors[0].shape = vec![16];
    b.tensors[0].encoding = Some(Encoding {
        id: "example.codec/1".into(),
        decoded_bytes: 16,
    });
    assert_eq!(a.content(), b.content());
    b.tensors[0].layout = Some(Layout::Permuted(vec![0]));
    assert_ne!(a.content(), b.content());
}

#[test]
fn names_are_exact_bytes() {
    let mut doc = index(vec![raw("é", 256, 1), raw("e\u{301}", 512, 1)]);
    assert_eq!(doc.content().unwrap().len(), 2);
    doc.tensors[0].name = "e\u{301}".into();
    assert!(matches!(doc.content(), Err(Error::DuplicateName(_))));
    doc.tensors[0].name = "a\0b".into();
    assert!(matches!(doc.content(), Err(Error::InvalidName(_))));
}

#[test]
fn verify_the_last_word_of_one_page_and_first_of_the_next() {
    let pages = (1_u64..=2).flat_map(u64::to_be_bytes).collect();
    let blocks = Blocks {
        size: 4096,
        at: 128,
        pages,
    };
    let boundary = 2048 * 4096;
    let a = blocks.block(boundary + 3, 2047).unwrap();
    assert_eq!(a.page, 128..16512);
    assert_eq!(a.entry, 16376..16384);
    assert_eq!(a.page_xxh3, 1);
    let b = blocks.block(boundary + 3, 2048).unwrap();
    assert_eq!(b.page, 16512..16520);
    assert_eq!(b.entry, 0..8);
    assert_eq!(b.page_xxh3, 2);
    assert_eq!(b.decoded, boundary..boundary + 3);
    assert!(blocks.block(boundary + 3, 2049).is_err());
}

#[test]
fn open_roots_can_be_shared_across_threads() {
    fn shareable<T: Send + Sync>() {}
    shareable::<Container>();
}

#[test]
fn reject_path_like_shard_ids_even_when_unused() {
    for id in [
        "",
        ".",
        "..",
        "../x",
        "a/b",
        "a\\b",
        "/root",
        "A:drive",
        "x\0y",
        &"a".repeat(65),
    ] {
        let mut doc = index(vec![]);
        doc.shards.insert(id.into(), Shard { size: 0, xxh3: 0 });
        assert!(
            matches!(doc.check_ranges(8), Err(Error::InvalidName(_))),
            "{id:?}"
        );
    }
}

#[test]
fn unknown_type_requires_both_a_version_and_an_explicit_layout() {
    use ztensor::term::versioned_id;
    for id in [
        "x/1", "a..b/1", "a.b/0", "A.b/1", "a.b/01", "a.b/1x", "a.b/1/2", "a.b/", "a.1/1",
    ] {
        assert!(!versioned_id(id), "{id}");
    }
    assert!(versioned_id("a.b_c-d/12"));
    assert!(!versioned_id(&format!("a.{}/1", "b".repeat(125))));
    let mut h = raw("q", 256, 1);
    h.ty = ztensor::Type::Extension("example.code/1".into());
    assert!(matches!(h.ty.validate(None), Err(Error::InvalidTerm(_))));
    h.layout = Some(Layout::Extension {
        id: "example.blocks/2".into(),
        fields: vec![],
    });
    assert_eq!(h.ty.spelling(h.layout.as_ref()).unwrap(), "example.code/1");
}

#[test]
fn type_names_are_exact_even_with_layout_context() {
    use ztensor::Type;
    let mut h = raw("Q4_K", 256, 1);
    h.layout = Some(Layout::Extension {
        id: "example.blocks/1".into(),
        fields: vec![],
    });
    // Tensor names are opaque. Only the type field obeys this grammar.
    for valid in ["bf16", "g128_t3_f16_n", "g32_u4_g8_u6_f16_n_b_g8_u6_f16_n"] {
        h.ty = Type::parse(valid, h.layout.as_ref()).unwrap();
        assert_eq!(h.ty.spelling(h.layout.as_ref()).unwrap(), valid);
    }
    for invalid in [
        "BF16",
        "BFloat16",
        " bf16",
        "bf16\n",
        "U4g64",
        "Q4_K",
        "q4_k",
        "NVFP4",
        "PTQ1_0",
        "g64_u4_bf16_b_bf16+tiled",
        "g128_t3_f16_n (PTQ1_0)",
        "PTQ1_0 (g128_t3_f16_n)",
    ] {
        assert_eq!(
            Type::parse(invalid, h.layout.as_ref()),
            Err(Error::InvalidTerm(invalid.into()))
        );
        assert!(invalid.parse::<dtype::DType>().is_err());
    }
}
