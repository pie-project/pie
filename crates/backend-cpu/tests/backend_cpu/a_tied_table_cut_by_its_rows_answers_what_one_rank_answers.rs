//! Qwen3 0.6B shrunk to a micro, whose head reads its token embedding tied,
//! served by one rank and by `N` simulated tensor-parallel ranks: the
//! compiler cuts the tied table by its rows (the vocabulary), so each rank
//! looks up the tokens its band holds, zeros for the rest, the ranks' rows
//! summed, and reads out its band of the logits, gathered after. Every
//! rank's logits are the ones one rank answers, at 2, 4 and 8 ranks, through
//! a prefill and the decode after it.

use std::path::Path;

use poem::star::{Deploy, Knobs, Program, Source};
use poem_ir::{Dtype, Platform, Trace};

use crate::ranks::{answers, steps};

const MODEL: &str = "qwen3(size=0p6b)";
const ENTRY: &str = "qwen3.poem";

/// Qwen3's program at a micro's widths: the 0.6B's tied table and forward,
/// its layers, heads and vocabulary made small. Only the 0.6B's own size is
/// rewritten, so the family's other sizes keep their widths.
fn micro() -> Program {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let entry = std::fs::read_to_string(models.join(ENTRY)).expect("the family's file is read");
    let start = entry
        .find("\"0p6b\": struct(")
        .expect("the family states the 0.6B");
    let end = start
        + entry[start..]
            .find('\n')
            .expect("the 0.6B's size ends its line");
    let mut size = entry[start..end].to_string();
    assert!(
        size.contains("tied = True,"),
        "the 0.6B reads its head tied"
    );
    for (from, to) in [
        ("layers = 28,", "layers = 2,"),
        ("vocab = 151936,", "vocab = 512,"),
        ("hidden = 1024,", "hidden = 256,"),
        ("q_heads = 16,", "q_heads = 8,"),
        ("kv_heads = 8,", "kv_heads = 2,"),
        ("head_dim = 128,", "head_dim = 32,"),
        ("inter = 3072,", "inter = 64,"),
    ] {
        assert!(size.contains(from), "the 0.6B's size states `{from}`");
        size = size.replace(from, to);
    }
    let mut entry = entry;
    entry.replace_range(start..end, &size);
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    files.retain(|(name, _)| name != ENTRY);
    files.push((ENTRY.to_string(), entry));
    let source = Source::files(files).expect("the files are held");
    let args = poem::Args::parse(["size=0p6b"]).expect("the size parses");
    Program::open_with_args(&source, ENTRY, &args).unwrap_or_else(|why| panic!("{why:#}"))
}

fn deploy(tp: u32) -> Deploy {
    Deploy {
        tp,
        ..poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16)
    }
}

/// The trace each of `tp` ranks runs, every activation held f32.
fn lowered(program: &Program, tp: u32) -> Trace {
    let deploy = deploy(tp);
    let trace = program
        .trace(MODEL, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|why| panic!("the micro traces: {why:#}"));
    let trace = poem_compiler::catalog::lowered(trace, &deploy)
        .unwrap_or_else(|why| panic!("the micro splits {tp} ways: {why}"));
    crate::ranks::widened(trace)
}

#[test]
fn a_tied_table_cut_by_its_rows_answers_what_one_rank_answers() {
    let package = micro();
    let whole = lowered(&package, 1);
    let want = steps(&whole, None);
    for logits in &want {
        assert_eq!(logits.len(), 512, "a micro's vocabulary");
        assert!(logits.iter().all(|v| v.is_finite()), "one rank's logits");
    }
    for ranks in [2u32, 4, 8] {
        let split = lowered(&package, ranks);
        let embed = (split.params.iter())
            .find(|p| p.name == "embed")
            .expect("the tied table");
        assert!(
            matches!(embed.shard, poem_ir::Split::Cut { axis: 0, .. }),
            "{ranks} ranks: the tied table is cut by its rows, not {:?}",
            embed.shard
        );
        answers(&split, ranks as usize, &want);
    }
}
