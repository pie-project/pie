//! A program cannot see its ranks, so the compiler decides a quantized
//! weight's cut: it counts the weight's blocks (an MXFP4 32-code block, a
//! u4g64 64-code group), never elements. A width of whole blocks for each
//! rank is cut by them, its scales with it; one a rank would end inside a
//! block of is not cut at all.
//!
//! A routed bank so left whole is held by every rank, every expert of it,
//! where its experts split evenly: the experts cut it could fall back to is
//! not taken yet (see `a_routed_bank_of_too_few_blocks_is_whole`).
//!
//! TODO(programs at tp > 1): such a bank falls back to the experts cut
//! (`Experts::Cut`) where its experts split evenly across the ranks; else
//! it stays whole, and the boot logs why with both numbers (its blocks, the
//! ranks). Unreachable while a program serves one rank.

use poem::star::{Deploy, Knobs, Program, Source, precision_of};
use poem_compiler::catalog::{lowered, one_rank};
use poem_ir::Split;

/// The cut of each param of the program `entry` lowered across `tp` ranks,
/// `down` held at `precision`, by name.
fn cuts(entry: &str, precision: Option<&str>, tp: u32) -> Vec<(String, Vec<u64>, Split)> {
    static AT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let at = AT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = crate::equivalence::Scratch::new(&format!("quantized-cut-{at}"));
    let lib = dir.path().join("lib");
    std::fs::create_dir_all(&lib).unwrap();
    for file in std::fs::read_dir(crate::equivalence::models().join("lib")).unwrap() {
        let file = file.unwrap();
        std::fs::copy(file.path(), lib.join(file.file_name())).unwrap();
    }
    std::fs::write(dir.path().join("m.poem"), entry).unwrap();
    let program = Program::open(&Source::dir(dir.path()), "m.poem").unwrap();
    let mut knobs = Knobs::default();
    if let Some(p) = precision {
        knobs
            .precisions
            .insert("down".into(), precision_of(p).unwrap());
    }
    let trace = program.trace("m", poem::Platform::Cuda, &knobs).unwrap();
    let deploy = Deploy {
        tp,
        ..one_rank(poem::Dtype::Bf16, poem::Dtype::Bf16)
    };
    lowered(trace, &deploy)
        .unwrap()
        .params
        .into_iter()
        .map(|p| (p.name, p.shape, p.shard))
        .collect()
}

fn dense(inter: u64) -> String {
    format!(
        r#"
def forward(s, inputs):
    output("logits", s.head(s.down(s.up(s.embed(inputs.tokens())))))

MODEL = model(
    struct(embed = embed(64, 64), up = linear(64, {inter}), down = linear({inter}, 64), head = linear(64, 64)),
    forward,
)
"#
    )
}

fn routed(inter: u64) -> String {
    format!(
        r#"
load("./lib/nn.poem", "moe")

def forward(s, inputs):
    output("logits", s.head(s.mlp(s.embed(inputs.tokens()))))

MODEL = model(
    struct(embed = embed(64, 64), mlp = moe(64, {inter}, 8, 2, dtype.mxfp4, packed = True), head = linear(64, 64)),
    forward,
)
"#
    )
}

fn cut_of<'a>(cuts: &'a [(String, Vec<u64>, Split)], name: &str) -> &'a Split {
    &cuts
        .iter()
        .find(|(n, _, _)| n == name)
        .unwrap_or_else(|| panic!("no param `{name}`"))
        .2
}

fn segments(split: &Split) -> Option<(u32, Vec<u64>)> {
    match split {
        Split::Cut { axis, segments, .. } => Some((*axis, segments.clone())),
        _ => None,
    }
}

#[test]
fn a_width_of_whole_blocks_each_rank_is_cut_by_its_blocks() {
    // 128 MXFP4 codes: four 32-code blocks, two a rank.
    let mxfp4 = cuts(&dense(128), Some("mxfp4"), 2);
    assert_eq!(segments(cut_of(&mxfp4, "down")), Some((1, vec![2])));
    assert_eq!(segments(cut_of(&mxfp4, "down.scales")), Some((1, vec![2])));
    // 256 u4g64 codes: four 64-code groups, two a rank.
    let u4 = cuts(&dense(256), Some("u4g64"), 2);
    assert_eq!(segments(cut_of(&u4, "down")), Some((1, vec![128])));
    assert_eq!(segments(cut_of(&u4, "down.scales")), Some((1, vec![2])));
    assert_eq!(segments(cut_of(&u4, "down.biases")), Some((1, vec![2])));
}

#[test]
fn a_width_a_rank_would_end_inside_a_block_of_is_not_cut() {
    // bf16 at 96 splits, 48 a rank; MXFP4 at 96 is three blocks, u4g64 at
    // 192 three groups: no rank takes half a block.
    assert_eq!(
        segments(cut_of(&cuts(&dense(96), None, 2), "down")),
        Some((1, vec![48]))
    );
    for (precision, inter) in [("mxfp4", 96), ("u4g64", 192)] {
        let held = cuts(&dense(inter), Some(precision), 2);
        for name in ["up", "down", "down.scales"] {
            assert_eq!(
                cut_of(&held, name),
                &Split::Replicated,
                "{precision}/{inter}: {name}"
            );
        }
    }
}

#[test]
fn a_routed_bank_of_too_few_blocks_is_whole() {
    // Four blocks: each rank two of every expert's.
    let four = cuts(&routed(128), None, 2);
    assert_eq!(segments(cut_of(&four, "mlp.down")), Some((2, vec![2])));
    // Three: no rank takes half a block, so every rank holds the bank
    // whole, though its eight experts split evenly across the two.
    let three = cuts(&routed(96), None, 2);
    for name in ["mlp.gate_up", "mlp.down", "mlp.down.scales"] {
        assert_eq!(cut_of(&three, name), &Split::Replicated, "{name}");
    }
}
