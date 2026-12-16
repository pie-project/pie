//! A MiMo release no deployment reads is refused naming the model. MiMo-V2-
//! Flash, the release before V2.6, stores its q, k and v apart and its
//! experts FP8 in 128-square blocks: no entry reads it, so identifying it
//! names it rather than another family's missing tensor (MiniCPM-5 stores
//! these names too). MiMo-V2.6 deployed at bf16 alone would read its MXFP4
//! experts as bf16: refused naming the release's experts.

use poem::star::Shelf;
use poem_compiler::catalog::{Deployment, entries};
use poem_compiler::identify::{Unidentified, identify_entry};
use poem_ir::Platform;

use crate::equivalence::mimo2::{Mimo2, mimo2_checkpoint, mimo2_checkpoint_with};
use crate::equivalence::{Held, Scratch, models};

/// MiMo-V2.6-Flash's miniature: six layers, eight experts.
fn mini() -> Mimo2 {
    Mimo2 {
        layers: 6,
        hidden: 4096,
        full: vec![0, 5],
        q_heads: 64,
        full_kv_heads: 4,
        window_kv_heads: 8,
        experts: 8,
        shards: 4,
    }
}

/// MiMo-V2-Flash's layout over the miniature's: the fused qkv stored as its
/// q, k and v, each FP8 beside its block factors; each expert's legs FP8
/// beside theirs, not MXFP4; the router f32.
fn v2_flash(tensors: &mut Vec<Held>) {
    let c = mini();
    let blocks = |n: u64| n.div_ceil(128);
    let mut out: Vec<Held> = Vec::new();
    for (name, shape, dtype) in tensors.drain(..) {
        if let Some(stem) = name.strip_suffix(".self_attn.qkv_proj.weight") {
            let l: u64 = stem.rsplit('.').next().unwrap().parse().unwrap();
            let kv = if c.full.contains(&l) {
                c.full_kv_heads
            } else {
                c.window_kv_heads
            };
            for (leg, rows) in [("q", c.q_heads * 192), ("k", kv * 192), ("v", kv * 128)] {
                out.push((
                    format!("{stem}.self_attn.{leg}_proj.weight"),
                    vec![rows, c.hidden],
                    "F8_E4M3",
                ));
                out.push((
                    format!("{stem}.self_attn.{leg}_proj.weight_scale_inv"),
                    vec![blocks(rows), blocks(c.hidden)],
                    "F32",
                ));
            }
        } else if name.ends_with(".self_attn.qkv_proj.weight_scale_inv") {
            // stated by each leg above
        } else if let Some(stem) = name.strip_suffix(".weight_scale")
            && stem.contains(".mlp.experts.")
        {
            let (rows, cols) = (shape[0], shape[1] * 32);
            out.push((
                format!("{stem}.weight_scale_inv"),
                vec![blocks(rows), blocks(cols)],
                "F32",
            ));
        } else if name.contains(".mlp.experts.") && name.ends_with(".weight") {
            out.push((name, vec![shape[0], shape[1] * 2], "F8_E4M3"));
        } else if name.ends_with(".mlp.gate.weight") {
            out.push((name, shape, "F32"));
        } else {
            out.push((name, shape, dtype));
        }
    }
    *tensors = out;
}

#[test]
fn a_mimo_v2_flash_release_is_refused_by_name() {
    let dir = Scratch::new("mimo-v2-flash");
    let src = mimo2_checkpoint_with(dir.path(), &mini(), v2_flash);
    let metadata = checkpoint::file::read::parse_metadata(dir.path()).unwrap();
    let mut shelf = Shelf::over(poem::star::Source::dir(models()));
    let programs = entries().iter().map(|stem| {
        let program = shelf
            .open(&format!("{stem}.poem"))
            .unwrap_or_else(|e| panic!("`{stem}`: {e:#}"));
        (stem.as_str(), program)
    });
    let why = identify_entry(programs, &src, &metadata, |_| false, Platform::Cuda)
        .map(|found| found.served.name)
        .unwrap_err();
    let Unidentified::None {
        closest: Some((entry, why)),
    } = why
    else {
        panic!("MiMo-V2-Flash is refused naming no entry: {why}");
    };
    assert!(
        entry.starts_with("mimo2_flash") && why.contains("MiMo-V2-Flash is not supported"),
        "MiMo-V2-Flash is refused by `{entry}`: {why}"
    );
}

#[test]
fn a_mimo_v2_6_release_deployed_at_bf16_alone_is_refused_naming_its_experts() {
    let dir = Scratch::new("mimo26-bf16");
    let src = mimo2_checkpoint(dir.path(), &mini());
    let program =
        poem::star::Program::open(&poem::star::Source::dir(models()), "mimo2_flash_mini.poem")
            .unwrap();
    let served = Deployment::of_target(
        program,
        poem::star::Deploy {
            weights: vec![poem::Precision::of(poem::Dtype::Bf16)],
            ..poem_compiler::catalog::one_rank(poem::Dtype::Bf16, poem::Dtype::Bf16)
        },
    )
    .unwrap_or_else(|why| panic!("{}", why.0));
    let why = served
        .contract(&src, Platform::Cuda)
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(
        why.contains("MiMo-V2.6's experts are released MXFP4"),
        "{why}"
    );
}
