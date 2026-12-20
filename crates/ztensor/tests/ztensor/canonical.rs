use std::path::PathBuf;

use ztensor::read::canonical_violations;
use ztensor::{Leaf, Term, Writer};

fn tmp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

fn f32s(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn canonical_every_case() {
    what_the_writer_produces_is_canonical();
    garbage_between_planes_is_refused();
    an_appended_file_breaks_rule_1();
}

fn what_the_writer_produces_is_canonical() {
    let path = tmp("canon-yes.zt");
    let mut w = Writer::create(&path).unwrap();
    w.add("a.bias", [4u64], Leaf::F32, &f32s(&[1.0; 4]))
        .unwrap();
    w.add("a.weight", [2u64, 4], Leaf::BF16, &[2u8; 16])
        .unwrap();
    let (codes, scales) = ([0x11u8; 32], [0x7fu8; 2]);
    w.object("q", |o| {
        o.shape([64u64])
            .term(Term::parse("g32_e2m1_e8m0_n").unwrap())
            .planes([&codes[..], &scales[..]])
    })
    .unwrap();
    w.add("tied", [2u64, 4], Leaf::BF16, &[2u8; 16]).unwrap();
    w.add("z.last", [1u64], Leaf::U8, &[7]).unwrap();
    w.finish().unwrap();

    assert_eq!(
        canonical_violations(&path).unwrap(),
        Vec::<String>::new(),
        "the writer's own output must be canonical"
    );
}

fn garbage_between_planes_is_refused() {
    let path = tmp("canon-gap.zt");
    let term = Term::parse("g32_e2m1_e8m0_n").unwrap();
    let mut blob = vec![0u8; term.canonical_size(&[64]).unwrap() as usize];
    blob[40] = 0xff;
    let mut w = Writer::create(&path).unwrap();
    w.object("q", |o| o.shape([64u64]).term(term.clone()).bytes(&blob))
        .unwrap();
    w.finish().unwrap();

    let src = ztensor::Source::open(&path).unwrap();
    let err = src.tensor("q").unwrap().verify().unwrap_err();
    assert_eq!(err.rule(), Some(ztensor::Rule::LayoutData), "{err}");
}

fn violations_of(path: &PathBuf) -> String {
    canonical_violations(path).unwrap().join(" | ")
}

fn an_appended_file_breaks_rule_1() {
    let path = tmp("canon-appended.zt");
    let mut w = Writer::create(&path).unwrap();
    w.add("a", [4u64], Leaf::F32, &f32s(&[1.0; 4])).unwrap();
    w.finish().unwrap();
    assert_eq!(canonical_violations(&path).unwrap(), Vec::<String>::new());

    let mut w = Writer::append(&path).unwrap();
    w.add("b", [4u64], Leaf::F32, &f32s(&[2.0; 4])).unwrap();
    w.finish().unwrap();

    let found = violations_of(&path);
    assert!(found.contains("rule 1"), "{found}");
}
