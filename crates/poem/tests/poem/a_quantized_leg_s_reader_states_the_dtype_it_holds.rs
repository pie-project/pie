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
const I32: &str = "I32";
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
            "F32" | "U32" | "I32" => 4,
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
    // Asked for a float, no weight is held as the release stores it.
    let asked = poem::Args::parse(["dtype=bf16"]).unwrap();
    let asked = program("block.weight", 256, 512, true)
        .with_args(&asked)
        .unwrap();
    assert!(asked.stored_precisions(&src).unwrap().is_empty());
}

/// Asked for a float, a weight its importer states in codes whatever the
/// target stays in the release's: gpt-oss's experts, which it reads no other way.
#[test]
fn what_an_importer_keeps_in_codes_stays_so_under_a_float() {
    let dir = tempfile::tempdir().unwrap();
    let experts = "model.layers.0.mlp.experts";
    let named = |leg: &str| format!("{experts}.{leg}");
    let [gate_up, gate_up_scales, down, down_scales] = [
        "gate_up_proj_blocks",
        "gate_up_proj_scales",
        "down_proj_blocks",
        "down_proj_scales",
    ]
    .map(named);
    let src = release(
        dir.path(),
        64,
        &[
            (&gate_up, &[2, 128, 2, 16], U8),
            (&gate_up_scales, &[2, 128, 2], U8),
            (&down, &[2, 64, 2, 16], U8),
            (&down_scales, &[2, 64, 2], U8),
            ("model.layers.0.mlp.router.weight", &[2, 64], BF16),
        ],
    );
    let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let program = Program::open(&Source::dir(models), "gpt_oss.poem").unwrap();
    for float in ["f32", "bf16"] {
        let asked = poem::Args::parse([
            "layers=1",
            "experts=2",
            "hidden=64",
            "inter=64",
            &format!("dtype={float}"),
        ])
        .unwrap();
        let held = program.with_args(&asked).unwrap();
        let held = held.stored_precisions(&src).unwrap();
        let held: Vec<_> = held.iter().map(|(name, at)| (&**name, at.dtype)).collect();
        let bank = |leg| (leg, Dtype::Mxfp4);
        let banks = ["layers.0.mlp.down", "layers.0.mlp.gate", "layers.0.mlp.up"];
        assert_eq!(held, banks.map(bank), "{float}");
    }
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
            ("narrow.weight", &[R, C * 6 / 32], U32),
            ("narrow.scales", &[R, C / 32], BF16),
            ("narrow.biases", &[R, C / 32], BF16),
            ("hf_blocks", &[R, C / 32, 16], U8),
            ("hf_scales", &[R, C / 32], U8),
            ("leg.weight", &[R, C / 2], U8),
            ("leg.weight_scale", &[R, C / 32], U8),
            ("ints.weight", &[R, C / 8], I32),
            ("ints.weight_scale", &[R, 1], BF16),
            ("rows.weight", &[R, C], I8),
            ("rows.weight_scale", &[R, 1], BF16),
            ("ctnv.weight", &[R, C / 2], U8),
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
            // (each code as it is in a byte, but in groups none holds)
            ("six.weight", Some(Dtype::U8g64)),
            ("narrow.weight", Some(Dtype::Bf16)),
            ("hf_blocks", Some(Dtype::Mxfp4)),
            ("leg.weight", Some(Dtype::Mxfp4)),
            ("ints.weight", Some(Dtype::U4g64)),
            ("rows.weight", Some(Dtype::U8g64)),
            ("ctnv.weight", Some(Dtype::Nvfp4)),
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

/// A layer's table read out of the one that holds every layer's is told as its
/// whole row is packed: no width is guessed of the scales a row has. Codes no
/// dtype names (eight bits, a scale to 32) are told decoded, and an importer
/// that decodes a leg itself refuses them.
#[test]
fn columns_of_packed_codes_are_told_by_the_width_of_their_row() {
    const ROW: u64 = 2048;
    let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let args = poem::Args::parse([
        "size=e2b",
        "layers=1",
        "vision=false",
        "audio=false",
        "vocab=128",
    ]);
    let program = Program::open_with_args(&Source::dir(models), "gemma4.poem", &args.unwrap());
    let program = program.unwrap_or_else(|e| panic!("{e:#}"));
    let trunk = |leaf: &str| format!("language_model.model.{leaf}");
    let table = |leaf: &str| trunk(&format!("embed_tokens_per_layer.{leaf}"));
    for (bits, group, want) in [
        (4, 32, Dtype::U4g32),
        (8, 32, Dtype::Bf16),
        (4, 64, Dtype::U4g64),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let src = release(
            dir.path(),
            1536,
            &[
                (&trunk("layers.0.layer_scalar"), &[1], BF16),
                (
                    &trunk("per_layer_model_projection.weight"),
                    &[ROW, 1536],
                    BF16,
                ),
                (&table("weight"), &[128, ROW * bits / 32], U32),
                (&table("scales"), &[128, ROW / group], BF16),
                (&table("biases"), &[128, ROW / group], BF16),
            ],
        );
        let stored = program.stored_precisions(&src);
        let stored = stored.unwrap_or_else(|e| panic!("{bits} bits by {group}: {e:#}"));
        let told = (stored.get("ple.per_layer.0.table")).map_or(Dtype::Bf16, |p| p.dtype);
        assert_eq!(told, want, "{bits} bits by {group}");
    }

    let entry = r#"
load("./lib/codec.poem", "affine_values", "land", "read_from")

def forward(s, inputs):
    output("logits", s.w(s.embed(inputs.tokens())))

def read(b, s):
    b.read(s.embed, "embed.weight")
    read_from(b, [(s.w, "w.weight")], lambda: land(b, s.w, affine_values(b, s.w, "w.weight")), held = dtype.bf16)

def checkpoints(b, s):
    return [checkpoint("mlx", recognizes = lambda ckpt: has("w.weight"), extra = read)]

def model():
    return program(struct(embed = embed(8, 512, dtype.bf16), w = linear(512, 8)), forward, checkpoints = checkpoints)
"#;
    let files = Source::files([("m.poem", entry), ("lib/codec.poem", CODEC)]).unwrap();
    let program = Program::open(&files, "m.poem").unwrap_or_else(|e| panic!("{e:#}"));
    for (bits, group, reads) in [
        (4, 64, true),
        (8, 64, true),
        (8, 32, false),
        (4, 128, false),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let codes = [
            ("w.weight", &[8, 512 * bits / 32][..], U32),
            ("w.scales", &[8, 512 / group], BF16),
            ("w.biases", &[8, 512 / group], BF16),
        ];
        let src = release(dir.path(), 512, &codes);
        let read = program.import(&src, poem::Platform::Metal, &poem::star::Knobs::default());
        assert_eq!(
            read.is_ok(),
            reads,
            "{bits} bits by {group}: {:?}",
            read.err()
        );
    }
}
