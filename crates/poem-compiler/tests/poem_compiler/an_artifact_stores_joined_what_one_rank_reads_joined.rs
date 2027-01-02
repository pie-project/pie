//! An artifact stores as one the weights one rank reads joined. Every rank
//! lands of it the bytes it lands where each weight is stored under its own
//! name: q cut and two kv heads whole across four ranks, gpt-oss's routed
//! banks, and Falcon's qkv joined with its MLP's first product, which states
//! no heads, so that ranks read each out of the joined weight. The artifact
//! says which weights it joined, so one of mixed formats, whose joins no
//! uniform program makes, is read as it lies too.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use checkpoint::executor::Execution;
use checkpoint::executor::sink::MemorySink;
use checkpoint::file::read::parse_metadata;
use checkpoint::plan::{StorageTarget, compile_streaming};
use checkpoint::types::BackendKind;
use poem::{Join, Platform, Weight};
use poem_compiler::catalog::{Deployment, lowering_of};
use poem_compiler::testing::{deployment, with};

const LLAMA: &str = "llama(size=mistral_7b_v0p1,layers=1,hidden=128,q_heads=8,kv_heads=2,head_dim=16,inter=128,vocab=512)";
const FALCON: &str =
    "falcon(size=11b,layers=1,hidden=128,q_heads=8,kv_heads=2,head_dim=16,inter=512,vocab=512)";

const QWEN: &str =
    "qwen3(size=4b,layers=1,hidden=128,q_heads=8,kv_heads=2,head_dim=16,inter=128,vocab=512)";

/// `w`'s planes as its format stores them, each of bytes of its own.
fn planes(w: &Weight) -> Vec<Vec<u8>> {
    let term = ztensor::Term::parse(w.dtype.term()).expect("its format is a type");
    let mut seed = w
        .name
        .bytes()
        .fold(7u64, |h, b| h * 31 % 0xffff_fffb + u64::from(b));
    (term.planes(&w.shape).expect("its planes").iter())
        .map(|plane| {
            (0..plane.len)
                .map(|_| {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    (seed >> 40) as u8
                })
                .collect()
        })
        .collect()
}

/// `weights` in a file of `dir`, the legs of each of `joins` as one.
fn write(dir: &Path, weights: &[Weight], joins: &[Join]) {
    std::fs::create_dir_all(dir).expect("a directory");
    let mut held: BTreeMap<String, (Weight, Vec<Vec<u8>>)> = (weights.iter())
        .map(|w| (w.name.clone(), (w.clone(), planes(w))))
        .collect();
    for join in joins {
        let legs: Vec<_> = (join.legs.iter())
            .map(|leg| held.remove(leg).expect("a leg is a weight"))
            .collect();
        let (first, at) = (&legs[0].0, join.axis as usize);
        let lead: u64 = first.shape[..at].iter().product();
        let mut whole = first.clone();
        whole.shape[at] = legs.iter().map(|(w, _)| w.shape[at]).sum();
        let joined = (0..legs[0].1.len())
            .map(|plane| {
                (0..lead as usize)
                    .flat_map(|i| {
                        legs.iter().flat_map(move |(_, planes)| {
                            let run = planes[plane].len() / lead as usize;
                            planes[plane][i * run..(i + 1) * run].iter().copied()
                        })
                    })
                    .collect()
            })
            .collect();
        held.insert(join.name.clone(), (whole, joined));
    }
    let mut writer = ztensor::Writer::create(dir.join("model.zt")).expect("the file opens");
    for (name, (w, planes)) in &held {
        let term = ztensor::Term::parse(w.dtype.term()).expect("its format is a type");
        writer
            .object(name, |o| {
                o.shape(w.shape.clone())
                    .term(term)
                    .planes(planes.iter().map(Vec::as_slice))
            })
            .unwrap_or_else(|why| panic!("`{name}` lands: {why}"));
    }
    writer.finish().expect("the file closes");
}

/// What rank `rank` of `d`'s lands of the artifact in `dir`.
fn landed(d: &Deployment, dir: &Path, rank: u32) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let src = ztensor::Source::open(dir.join("model.zt")).expect("the artifact opens");
    let (s, tp) = (d.program(), d.deploy.tp);
    let lowering = d.lowering(Platform::Cuda);
    let stored = poem::import::joins_in(&d.stored_joins(), &src);
    let contract = (s.program)
        .import_own(&src, Platform::Cuda, &s.knobs, &lowering, &stored, tp)
        .map_err(|why| why.to_string())?;
    let metadata = parse_metadata(dir).expect("the artifact reads");
    let target = StorageTarget::for_backend(BackendKind::Cuda, rank, tp);
    let plan = compile_streaming(&metadata, &contract, target).map_err(|why| why.to_string())?;
    let mut sink = MemorySink::default();
    (Execution::new(&plan, dir).streaming().sink(&mut sink))
        .run()
        .map_err(|why| why.to_string())?;
    Ok(sink.tensors.into_iter().collect())
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("stored_joined_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// What a load with adapters stores is not what its program does without
/// them, whichever was lowered first: a correction stands between a gated
/// unit's halves and the unit, which then reads no rows of both interleaved.
#[test]
fn a_program_with_places_for_adapters_is_lowered_for_itself() {
    let plain = deployment(&format!("{LLAMA}-bf16-kv-bf16"));
    let s = plain.program();
    let linears = s
        .program
        .linears(Platform::Metal, &s.knobs)
        .expect("its linears");
    let adapted = plain.adapting(linears.into_iter().map(|path| (path, 4)).collect());
    let held = [&plain, &adapted].map(|d| d.lowering(Platform::Metal));
    assert_ne!(held[0].interleaved, held[1].interleaved);
    for (d, held) in [&plain, &adapted].into_iter().zip(held) {
        let trace = d.recorded(Platform::Metal).expect("it records");
        assert_eq!(held, lowering_of(&trace, d.deploy.tp));
    }
}

#[test]
fn every_rank_lands_of_a_joined_artifact_what_it_lands_of_the_legs() {
    let programs = [
        format!("{LLAMA}-bf16-kv-bf16"),
        format!("{LLAMA}-u4g64-kv-bf16"),
        format!("{FALCON}-bf16-kv-bf16"),
        format!("{FALCON}-u4g64-kv-bf16"),
        "gpt_oss(experts=2,layers=1,size=20b,vocab=512)-bf16-mxfp4-kv-bf16@experts=mxfp4".into(),
    ];
    for (at, name) in programs.iter().enumerate() {
        let one = deployment(name);
        let joins = one.stored_joins();
        assert!(!joins.is_empty(), "{name} joins weights on one rank");
        let s = one.program();
        let weights = s.program.declared_weights(&s.knobs, &[]).expect("declared");
        let [apart, joined] = ["apart", "joined"].map(|kind| scratch(&format!("{at}_{kind}")));
        write(&apart, &weights, &[]);
        write(&joined, &weights, &joins);

        for (tp, word) in [(1, ""), (2, "-tp2"), (4, "-tp4")] {
            let d = deployment(&with(name, word));
            for rank in 0..tp {
                let want = landed(&d, &apart, rank).expect("the legs land");
                let got = landed(&d, &joined, rank)
                    .unwrap_or_else(|why| panic!("{name}, rank {rank} of {tp}: {why}"));
                let other: Vec<_> = (want.iter())
                    .filter(|(name, bytes)| got.get(*name) != Some(*bytes))
                    .map(|(name, bytes)| (name, bytes.len(), got.get(name).map(Vec::len)))
                    .collect();
                assert!(
                    other.is_empty() && want.len() == got.len(),
                    "{name}, rank {rank} of {tp}: other bytes land: {other:?}"
                );
            }
        }
        for dir in [apart, joined] {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

/// `v` stored at another width than `q` and `k` leaves those two joined, as a
/// GGUF of mixed widths does, and a file of them is served reading each joined weight's codes and scales
/// where they lie.
#[test]
fn a_join_of_mixed_formats_is_read_as_it_lies() {
    let mix = format!("{QWEN}-bf16-u4g32-u8g64-kv-bf16@layers.**=u4g32,layers.*.attn.v=u8g64");
    let made = deployment(&mix);
    let s = made.program();
    let joins = made.stored_joins();
    let qk = joins.iter().find(|join| join.name.contains("attn.qk"));
    assert_eq!(qk.map(|join| join.legs.len()), Some(2), "{joins:?}");
    let dir = scratch("mixed");
    let weights = s.program.declared_weights(&s.knobs, &[]).expect("declared");
    write(&dir, &weights, &joins);
    let src = ztensor::Source::open(dir.join("model.zt")).expect("the artifact opens");
    let formats = checkpoint::file::formats::artifact_formats(&src).expect("its formats");
    let models = poem::star::Source::dir(crate::programs::models());
    for platform in [Platform::Cuda, Platform::Metal] {
        let program = poem_compiler::catalog::open_spelled(&models, &format!("{QWEN}.poem"))
            .unwrap_or_else(|why| panic!("{why:#}"));
        let served = Deployment::of_canonical(
            program,
            QWEN,
            &src,
            &formats,
            None,
            None,
            1,
            1,
            platform,
            &[],
        )
        .unwrap_or_else(|why| panic!("{platform:?}: {}", why.0));
        let contract = served.contract(&src, platform).expect("it reads");
        for join in joins.iter().filter(|join| !join.name.ends_with("bias")) {
            for plane in [join.name.clone(), poem::scales_name(&join.name)] {
                assert!(
                    contract.tensors.iter().any(|t| t.name == plane)
                        && contract.reads_as_stored(&plane),
                    "{platform:?} lands `{plane}` otherwise than it lies"
                );
            }
        }
    }
    let _ = std::fs::remove_dir_all(dir);
}
