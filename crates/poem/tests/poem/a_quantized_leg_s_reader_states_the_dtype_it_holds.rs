//! A release's quantized leg states no dtype of its own: its codes' type is
//! a plain element, and what they make is told by the scales the release
//! keeps beside them. The codec's reader names it (`told`) and states it
//! (`b.reads_leaf(w, names, yields = ...)`), and that is the dtype a weight
//! served as stored is held at; a leg whose scales are not found is refused
//! by name, and so is codes no reader states a dtype of.

use poem::Dtype;
use poem::star::{Program, Source};

// The safetensors dtypes a release stores its tensors at.
const BF16: &str = "BF16";
const F32: &str = "F32";
const E4M3: &str = "F8_E4M3";
const E8M0: &str = "F8_E8M0";
const I8: &str = "I8";
const U8: &str = "U8";
const U32: &str = "U32";

const CODEC: &str = include_str!("../../../../importers/lib/codec.poem");

/// The program whose weight `w`, `rows` by `cols`, reads the leg `name`,
/// stating what it holds where `state` (else noting it read plainly), its
/// format telling a quantized leg by `told`, where it states it.
fn program(name: &str, rows: u64, cols: u64, state: bool) -> Program {
    stated(name, rows, cols, state, "")
}

fn stated(name: &str, rows: u64, cols: u64, state: bool, told: &str) -> Program {
    let note = if state {
        format!(r#"notes_leaf(b, s.w, "{name}")"#)
    } else {
        format!(r#"b.reads_leaf(s.w, "{name}")"#)
    };
    let entry = format!(
        r#"
load("./lib/codec.poem", "notes_leaf", "told")

def forward(s, inputs):
    output("logits", s.w(s.embed(inputs.tokens())))

def read(b, s):
    b.reads_leaf(s.embed, "embed.weight")
    {note}

def checkpoints(b, s):
    return [checkpoint("hf"{told}, recognizes = lambda ckpt: has("{name}"), extra = read)]

def model():
    return program(
        struct(embed = embed(8, {cols}, dtype.bf16), w = linear({cols}, {rows})),
        forward,
        checkpoints = checkpoints,
    )
"#
    );
    Program::open(
        &Source::files([("m.poem", entry.as_str()), ("lib/codec.poem", CODEC)])
            .unwrap_or_else(|e| panic!("{e:#}")),
        "m.poem",
    )
    .unwrap_or_else(|e| panic!("{e:#}"))
}

/// A release's safetensors file of zeros, `planes` (name, shape, dtype)
/// beside a bf16 embedding `cols` wide.
fn release(dir: &std::path::Path, cols: u64, planes: &[(&str, &[u64], &str)]) -> ztensor::Source {
    let embed: &[u64] = &[8, cols];
    let mut at = 0;
    let mut entries = Vec::new();
    for (name, shape, dtype) in std::iter::once(&("embed.weight", embed, BF16)).chain(planes) {
        let width = match *dtype {
            "BF16" => 2,
            "F32" | "U32" => 4,
            _ => 1,
        };
        let end = at + shape.iter().product::<u64>() * width;
        entries.push(format!(
            r#""{name}":{{"dtype":"{dtype}","shape":{shape:?},"data_offsets":[{at},{end}]}}"#
        ));
        at = end;
    }
    let mut header = format!("{{{}}}", entries.join(",")).into_bytes();
    while header.len() % 8 != 0 {
        header.push(b' ');
    }
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&header);
    file.resize(file.len() + usize::try_from(at).unwrap(), 0);
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
    checkpoint::file::snapshot::open(dir).unwrap()
}

/// The dtype `w` is held at: what the precisions state, else bf16, the
/// compute dtype, which they leave out.
fn held(precisions: &std::collections::BTreeMap<String, poem::Precision>) -> Dtype {
    precisions.get("w").map_or(Dtype::Bf16, |p| p.dtype)
}

/// Each leg `told`: the dtype its reader states, or None where its
/// statement is refused, the refusal naming it.
fn told(src: &ztensor::Source, rows: u64, cols: u64, cases: &[(&str, Option<Dtype>)]) {
    for (name, want) in cases {
        let stated = program(name, rows, cols, true).stored_precisions(src);
        match (stated, want) {
            (Ok(precisions), Some(want)) => assert_eq!(held(&precisions), *want, "{name}"),
            (Err(why), None) => {
                let why = format!("{why:#}");
                assert!(why.contains(name), "{name}: {why}");
            }
            (precisions, want) => {
                panic!("{name}: {:?}, not {want:?}", precisions.map(|p| held(&p)))
            }
        }
    }
}

/// e4m3 codes beside `{stem}.weight_scale` are told by what it holds: one
/// plain factor a 128-square block is block FP8, one a projection too, one a
/// row per-channel FP8, bytes a 32 MXFP8; factors of no such block are
/// refused, under whatever name.
#[test]
fn block_factors_are_told_from_exponents_under_the_same_name() {
    let dir = tempfile::tempdir().unwrap();
    let src = release(
        dir.path(),
        512,
        &[
            ("block.weight", &[256, 512], E4M3),
            ("block.weight_scale", &[2, 4], BF16),
            ("inv.weight", &[256, 512], E4M3),
            ("inv.weight_scale_inv", &[2, 4], F32),
            ("row.weight", &[256, 512], E4M3),
            ("row.weight_scale", &[256, 1], BF16),
            ("one.weight", &[256, 512], E4M3),
            ("one.weight_scale", &[1], BF16),
            ("mx.weight", &[256, 512], E4M3),
            ("mx.weight_scale", &[256, 16], U8),
            ("bank", &[2, 256, 512], E4M3),
            ("bank_scale", &[2, 256, 16], U8),
            ("odd.weight", &[256, 512], E4M3),
            ("odd.weight_scale", &[4, 8], BF16),
        ],
    );
    told(
        &src,
        256,
        512,
        &[
            ("block.weight", Some(Dtype::E4m3tile128)),
            ("inv.weight", Some(Dtype::E4m3tile128)),
            ("row.weight", Some(Dtype::E4m3g128)),
            ("one.weight", Some(Dtype::E4m3tile128)),
            ("mx.weight", Some(Dtype::Mxfp8)),
            ("bank", Some(Dtype::Mxfp8)),
            ("odd.weight", None),
        ],
    );
}

/// Planes beside `{stem}.scale` e8m0 exponents: e4m3 codes are told by the
/// block one exponent scales (1x32, 32x32, 128x128), i8 pairs beside one a
/// 32 as MXFP4; codes beside exponents of no such block are refused.
#[test]
fn planes_beside_exponents_are_told_by_the_blocks_they_scale() {
    let dir = tempfile::tempdir().unwrap();
    let src = release(
        dir.path(),
        256,
        &[
            ("expert.scale", &[256, 8], E8M0),
            ("expert.weight", &[256, 128], I8),
            ("odd.scale", &[256, 1], E8M0),
            ("odd.weight", &[256, 256], E4M3),
            ("row.scale", &[256, 8], E8M0),
            ("row.weight", &[256, 256], E4M3),
            ("tile128.scale", &[2, 2], E8M0),
            ("tile128.weight", &[256, 256], E4M3),
            ("tile32.scale", &[8, 8], E8M0),
            ("tile32.weight", &[256, 256], E4M3),
        ],
    );
    told(
        &src,
        256,
        256,
        &[
            ("expert.weight", Some(Dtype::Mxfp4)),
            ("row.weight", Some(Dtype::Mxfp8)),
            ("tile32.weight", Some(Dtype::Fp8b32)),
            ("tile128.weight", Some(Dtype::Fp8b128)),
            ("odd.weight", None),
        ],
    );
}

/// MXFP4 codes beside u8 e8m0 exponents are told as MXFP4 in each spelling
/// a release stores them in, where affine words beside bf16 `.scales` and
/// `.biases` keep their width and grouping, and NVFP4 pairs beside e4m3
/// scales and a tensor scale stay NVFP4. Bytes beside scales of another
/// extent, and codes beside none, are refused.
#[test]
fn quantized_bytes_are_told_however_they_are_spelled() {
    const R: u64 = 8;
    const C: u64 = 64;
    let dir = tempfile::tempdir().unwrap();
    let src = release(
        dir.path(),
        C,
        &[
            ("mlx.weight", &[R, C / 8], U32),
            ("mlx.scales", &[R, C / 32], U8),
            ("affine.weight", &[R, C / 8], U32),
            ("affine.scales", &[R, C / 64], BF16),
            ("affine.biases", &[R, C / 64], BF16),
            ("six.weight", &[R, C * 6 / 32], U32),
            ("six.scales", &[R, C / 64], BF16),
            ("six.biases", &[R, C / 64], BF16),
            ("hf_blocks", &[R, C / 32, 16], U8),
            ("hf_scales", &[R, C / 32], U8),
            ("leg.weight", &[R, C / 2], U8),
            ("leg.weight_scale", &[R, C / 32], U8),
            ("packed.weight_packed", &[R, C / 2], U8),
            ("packed.weight_scale", &[R, C / 32], U8),
            ("ctnv.weight_packed", &[R, C / 2], U8),
            ("ctnv.weight_scale", &[R, C / 16], U8),
            ("ctnv.weight_global_scale", &[], F32),
            ("nv.weight", &[R, C / 2], U8),
            ("nv.weight_scale", &[R, C / 16], E4M3),
            ("nv.weight_scale_2", &[], F32),
            ("nvbank", &[2, R, C / 2], U8),
            ("nvbank_weight_scale", &[2, R, C / 16], E4M3),
            ("nvbank_weight_scale_2", &[2], F32),
            ("bank", &[2, R, C / 2], U8),
            ("bank_scale", &[2, R, C / 32], U8),
            ("dotted", &[R, C / 2], U8),
            ("dotted.scale", &[R, C / 32], U8),
            ("expert.weight", &[R, C / 2], I8),
            ("expert.weight_scale_inv", &[R, C / 32], E8M0),
            ("odd", &[R, C / 2], U8),
            ("odd_scale", &[R, C / 16], U8),
            ("bare.weight", &[R, C / 2], U8),
            ("words.weight", &[R, C / 8], U32),
            ("plain.weight", &[R, C], BF16),
        ],
    );
    told(
        &src,
        R,
        C,
        &[
            ("mlx.weight", Some(Dtype::Mxfp4)),
            ("affine.weight", Some(Dtype::U4g64)),
            ("six.weight", Some(Dtype::Bf16)),
            ("hf_blocks", Some(Dtype::Mxfp4)),
            ("leg.weight", Some(Dtype::Mxfp4)),
            ("packed.weight_packed", Some(Dtype::Mxfp4)),
            ("ctnv.weight_packed", Some(Dtype::Nvfp4)),
            ("nv.weight", Some(Dtype::Nvfp4)),
            ("nvbank", Some(Dtype::Nvfp4)),
            ("bank", Some(Dtype::Mxfp4)),
            ("dotted", Some(Dtype::Mxfp4)),
            ("expert.weight", Some(Dtype::Mxfp4)),
            ("plain.weight", Some(Dtype::Bf16)),
            ("odd", None),
            ("bare.weight", None),
            ("words.weight", None),
        ],
    );
}

/// Codes read plainly are held at what their format's `told` tells; in a
/// format that states none they are refused by name, never served as the
/// bytes they are stored in. A plain float is held at its own dtype.
#[test]
fn codes_no_reader_states_a_dtype_of_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let src = release(
        dir.path(),
        512,
        &[
            ("w.weight", &[256, 512], E4M3),
            ("w.weight_scale_inv", &[2, 4], F32),
            ("plain.weight", &[256, 512], BF16),
        ],
    );
    let why = format!(
        "{:#}",
        program("w.weight", 256, 512, false)
            .stored_precisions(&src)
            .unwrap_err()
    );
    assert!(why.contains("w.weight") && why.contains("told"), "{why}");
    let precisions = stated("w.weight", 256, 512, false, ", told = told")
        .stored_precisions(&src)
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(held(&precisions), Dtype::E4m3tile128);
    let precisions = program("plain.weight", 256, 512, false)
        .stored_precisions(&src)
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(held(&precisions), Dtype::Bf16);
}
