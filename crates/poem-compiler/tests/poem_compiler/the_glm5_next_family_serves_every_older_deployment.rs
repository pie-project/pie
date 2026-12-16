//! The GLM-5.3-Flash family's closure: every older deployment of the
//! `glm5_next` package is served by the program of its size, gated weight
//! by weight (`gate`; none states one dtype, so none imports to a target);
//! the miniature reads the release's FP8 and mlx's codes, gated and served as
//! stored; GLM-5.3-Flash serves its tower and its draft head where its
//! checkpoint holds them.
//!
//! The older package frames a still by Qwen's resize, which stretches it;
//! the program pads it as the release's processor does. Deployments that see
//! are gated with that one divergence taken out ([`older_stills`]), and
//! [`a_still_is_read_as_the_release_reads_it`] holds it to the release.

use crate::equivalence::altered::altered_models;
use crate::equivalence::glm5_next::{
    FLASH_MINI, Glm5Next, Glm5NextLayout, glm5_next_checkpoint, glm5_next_checkpoint_with,
};
use crate::equivalence::{Scratch, added_tokens, gate, gate_as_stored, gate_with, within};

const FLASH: &str = "glm53_flash.poem";
const MINI: &str = "glm53_flash_mini.poem";

fn program(entry: &str) -> poem::star::Program {
    poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        entry,
    )
    .unwrap()
}

/// A models directory whose GLM-5.3-Flash frames a still as the older
/// package does.
fn older_stills() -> Scratch {
    const LIB: &str = "lib/glm5_next.poem";
    altered_models(
        &[FLASH, MINI, LIB],
        &[
            (
                LIB,
                "resize = resize.pad(\n            canvas = resize.ceil(",
                "resize = resize.smart(",
            ),
            (
                LIB,
                "max_pixels = 8000 * block * block),\n            enlarge_below = least,\n            \
                 place = \"start\",\n            fill = [0, 0, 0],\n            round = \"down\",\n            \
                 filter = \"bicubic\",\n        ),",
                "max_pixels = 8000 * block * block),",
            ),
        ],
    )
}

#[test]
fn a_still_is_read_as_the_release_reads_it() {
    use poem::star::{Filter, Media, Pad, Place, Resize, Round};
    let media = program(FLASH).media(&poem::star::Knobs::default());
    let Some(Media::Image(image)) = media.get("vision") else {
        panic!("GLM-5.3-Flash reads stills: {media:?}");
    };
    // `processor_config.json`: 14-pixel patches merged 2 x 2, 16 to 8000
    // tokens of them.
    assert_eq!((image.patch, image.block), (14, 2));
    let least = 16 * 28 * 28;
    let canvas = Resize::Ceil {
        factor: 28,
        min_pixels: least,
        max_pixels: 8000 * 28 * 28,
    };
    let pad = Pad {
        enlarge_below: Some(least),
        place: Place::Start,
        fill: [0; 3],
        round: Round::Down,
        filter: Filter::Bicubic,
    };
    assert_eq!(
        image.resize,
        Resize::Pad {
            canvas: Box::new(canvas),
            pad
        }
    );
    // The `<|image|>` tokens its processor writes, between
    // `<|begin_of_image|>` and `<|end_of_image|>`.
    for (h, w, tokens) in [
        (56, 56, 16),
        (112, 112, 16),
        (224, 224, 64),
        (336, 448, 192),
        (480, 640, 414),
        (512, 512, 361),
        (720, 1280, 1196),
        (1080, 1920, 2691),
        (3000, 4000, 7931),
    ] {
        assert_eq!(image.tokens(h, w).unwrap(), tokens, "{h} x {w}");
    }
    let markers = image.markers.as_ref().expect("its stills are marked");
    assert_eq!(
        [&markers.prefix, &markers.placeholder, &markers.suffix],
        ["<|begin_of_image|>", "<|image|>", "<|end_of_image|>"]
    );
    // The divergence is one: gated as committed, a deployment that sees is
    // set apart by its frame.
    let ids = added_tokens("glm5_added_tokens");
    let seeing = "glm53-flash-vision-u8g64-u2g64-kv-bf16";
    let why = gate(seeing, FLASH, None, Some(&ids)).unwrap_err();
    assert!(why.contains("frames"), "{why}");
}

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let older = older_stills();
    within(older.path(), every_older_deployment_gated);
}

fn every_older_deployment_gated() {
    // The tower's markers, as the release's tokenizer spells them.
    let ids = added_tokens("glm5_added_tokens");
    let mut weighed = 0;
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "glm5_next"))
    {
        let entry = match d.model.id.as_str() {
            "glm53-flash" => FLASH,
            "glm53-flash-mini" => MINI,
            other => panic!("`{}`: no program serves `{other}`", d.name),
        };
        assert!(
            d.deploy.weights.len() > 1,
            "{}: one dtype, to import as a target",
            d.name
        );
        gate(&d.name, entry, None, Some(&ids)).unwrap_or_else(|e| panic!("{e}"));
        weighed += 1;
    }
    // Seven of GLM-5.3-Flash (its tower and draft head served or not), five
    // of its miniature; each states its weights and experts apart.
    assert_eq!(weighed, 12);
}

#[test]
fn the_miniature_reads_its_releases_as_its_older_deployments_do() {
    // The older package reads a checkpoint holding no block factors as
    // mlx's: the release's FP8 it widens to whatever a row holds.
    for (layout, rows) in [
        (
            Glm5NextLayout::Fp8,
            &[
                ("bf16-bf16-kv-bf16", false),
                ("u4g64-u4g64-kv-bf16", false),
                ("bf16-mxfp4a8-kv-bf16", false),
                ("e4m3tile128a8-e4m3tile128a8-kv-bf16", true),
                ("e4m3tile128a8-e4m3tile128a8-kv-e4m3", true),
            ][..],
        ),
        (Glm5NextLayout::Mlx, &[("u4g64-u4g64-kv-bf16", true)][..]),
    ] {
        let dir = Scratch::new("glm5-next-mini");
        let src = glm5_next_checkpoint(dir.path(), &FLASH_MINI, layout);
        for (weights, stored) in rows {
            let deployment = format!("glm53-flash-mini-{weights}");
            let alike = gate(&deployment, MINI, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{deployment}: {alike:?}");
            if *stored {
                let alike =
                    gate_as_stored(&deployment, MINI, &src, None).unwrap_or_else(|e| panic!("{e}"));
                assert!(alike.contract, "{deployment}: {alike:?}");
            }
        }
    }
}

#[test]
fn glm53_flash_serves_its_tower_and_draft_head_where_its_checkpoint_holds_them() {
    let flash = program(FLASH);
    assert_eq!(flash.parts().collect::<Vec<_>>(), ["mtp", "vision"]);
    let whole = Glm5Next {
        layers: 45,
        experts: 288,
        vision: true,
        mtp: true,
    };
    let dir = Scratch::new("glm5-next-whole");
    let src = glm5_next_checkpoint(dir.path(), &whole, Glm5NextLayout::Bf16);
    let held: Vec<String> = flash.live_parts(&src).unwrap().into_iter().collect();
    assert_eq!(held, ["mtp", "vision"]);
    // Without its tower the part is cut; with half of it, refused.
    let dir = Scratch::new("glm5-next-no-tower");
    let bare = Glm5Next {
        vision: false,
        ..whole
    };
    let src = glm5_next_checkpoint(dir.path(), &bare, Glm5NextLayout::Bf16);
    let held: Vec<String> = flash.live_parts(&src).unwrap().into_iter().collect();
    assert_eq!(held, ["mtp"]);
    let dir = Scratch::new("glm5-next-half-tower");
    let src = glm5_next_checkpoint_with(dir.path(), &whole, Glm5NextLayout::Bf16, |t| {
        t.retain(|t| !t.0.starts_with("model.visual.blocks."));
    });
    let why = flash.live_parts(&src).unwrap_err();
    assert!(format!("{why:#}").contains("vision"), "{why:#}");
}

#[test]
fn glm53_flash_reads_its_fp8_release_its_tower_and_draft_head_too() {
    let whole = Glm5Next {
        layers: 45,
        experts: 288,
        vision: true,
        mtp: true,
    };
    let dir = Scratch::new("glm5-next-flash-fp8");
    let src = glm5_next_checkpoint(dir.path(), &whole, Glm5NextLayout::Fp8);
    let ids = added_tokens("glm5_added_tokens");
    for kv in ["bf16", "e4m3"] {
        let deployment = format!("glm53-flash-e4m3tile128a8-e4m3tile128a8-kv-{kv}");
        let older = older_stills();
        let alike = within(older.path(), || {
            gate(&deployment, FLASH, Some(&src), Some(&ids))
        })
        .unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{deployment}: {alike:?}");
    }
    // The older package reads the draft head as mlx's codes whatever its
    // checkpoint, so none of its drafting rows imports the release. The
    // program does, its load planned over the checkpoint.
    let flash = program(FLASH);
    let knobs = poem::star::Knobs {
        precisions: flash.stored_precisions(&src).unwrap(),
        ..poem::star::Knobs::default()
    };
    let is = flash.import(&src, poem::Platform::Cuda, &knobs).unwrap();
    let held = checkpoint::file::zt::describe(&src).unwrap();
    checkpoint::plan::build::build(&held, &is, checkpoint::plan::StorageTarget::default()).unwrap();
    let read = serde_json::to_value(&is).unwrap();
    let names: Vec<&str> = read["tensors"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    for part in ["mtp.mlp.gate", "tower.blocks."] {
        assert!(names.iter().any(|n| n.starts_with(part)), "{part}");
    }
}

#[test]
fn a_part_served_otherwise_than_the_deployment_is_caught() {
    let older = older_stills();
    within(older.path(), a_part_served_otherwise_is_caught);
}

fn a_part_served_otherwise_is_caught() {
    let ids = added_tokens("glm5_added_tokens");
    for (deployment, part) in [
        ("glm53-flash-u8g64-u2g64-kv-bf16", "vision"),
        ("glm53-flash-vision-u8g64-u2g64-kv-bf16", "mtp"),
    ] {
        let why = gate_with(deployment, FLASH, None, Some(&ids), |knobs| {
            knobs
                .parts
                .get_or_insert_with(Default::default)
                .insert(part.to_string());
        })
        .unwrap_err();
        assert!(why.contains(FLASH), "{deployment} + {part}: {why}");
    }
    let why = gate_with(
        "glm53-flash-vision-mtp-u8g64-u2g64-u4g64-kv-bf16",
        FLASH,
        None,
        Some(&ids),
        |knobs| {
            knobs
                .parts
                .get_or_insert_with(Default::default)
                .remove("vision");
        },
    )
    .unwrap_err();
    assert!(why.contains(FLASH), "{why}");
}

#[test]
fn a_program_lays_out_its_groups() {
    let flash = program(FLASH);
    let groups = flash.groups();
    assert_eq!(groups["layers.0.mixer.q"], "side");
    assert_eq!(groups["layers.3.mixer.kv_b_proj"], "side");
    assert_eq!(groups["layers.3.mixer.indexer.wk"], "side");
    assert_eq!(groups["layers.3.mixer.q_a_proj"], "proj");
    assert_eq!(groups["layers.0.mlp.gate"], "proj");
    assert_eq!(groups["layers.3.mlp.shared.down"], "proj");
    assert_eq!(groups["layers.3.mlp.up"], "experts");
    assert_eq!(groups["mtp.mlp.up"], "draft");
    assert_eq!(groups["embed"], "table");
    assert_eq!(groups["head"], "table");
    for ungrouped in [
        "layers.3.mlp.router",
        "layers.3.mixer.indexer.kpool_gate",
        "mtp.e_proj",
        "tower.merger.proj",
    ] {
        assert!(!groups.contains_key(ungrouped), "{ungrouped}: {groups:?}");
    }
}

#[test]
fn a_width_stated_otherwise_is_caught_naming_the_tensor() {
    let dir = Scratch::new("glm5-next-misshapen");
    let name = "model.language_model.layers.2.self_attn.f_b_proj.weight";
    let src = glm5_next_checkpoint_with(dir.path(), &FLASH_MINI, Glm5NextLayout::Fp8, |t| {
        t.iter_mut().find(|t| t.0 == name).unwrap().1 = vec![4096, 64];
    });
    let why = gate("glm53-flash-mini-bf16-bf16-kv-bf16", MINI, Some(&src), None).unwrap_err();
    assert!(why.contains(name), "{why}");
}

#[test]
fn activations_quantized_otherwise_than_the_deployment_are_caught() {
    for (deployment, group) in [
        ("glm53-flash-mini-bf16-mxfp4a8-kv-bf16", "experts"),
        (
            "glm53-flash-mini-e4m3tile128a8-e4m3tile128a8-kv-bf16",
            "proj",
        ),
    ] {
        let why = gate_with(deployment, MINI, None, None, |knobs| {
            knobs.act.get_or_insert_default().remove(group);
        })
        .unwrap_err();
        assert!(why.contains(MINI), "{deployment}: {why}");
    }
}

#[test]
fn a_quantized_plane_stored_at_other_extents_is_caught() {
    let n = "model.language_model.layers";
    for (name, shape) in [
        (
            format!("{n}.3.self_attn.q_b_proj.weight_scale_inv"),
            vec![64, 64],
        ),
        (
            format!("{n}.4.mlp.experts.7.down_proj.weight_scale_inv"),
            vec![16, 16],
        ),
        (format!("{n}.0.mlp.up_proj.weight"), vec![12288, 2048]),
    ] {
        let dir = Scratch::new("glm5-next-misshapen-q");
        let src = glm5_next_checkpoint_with(dir.path(), &FLASH_MINI, Glm5NextLayout::Fp8, |t| {
            t.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = gate(
            "glm53-flash-mini-e4m3tile128a8-e4m3tile128a8-kv-bf16",
            MINI,
            Some(&src),
            None,
        )
        .expect_err(&name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn the_release_s_fp8_served_as_stored_by_a_row_holding_codes_is_caught() {
    let dir = Scratch::new("glm5-next-stored-otherwise");
    let src = glm5_next_checkpoint(dir.path(), &FLASH_MINI, Glm5NextLayout::Fp8);
    let why = gate_as_stored("glm53-flash-mini-u4g64-u4g64-kv-bf16", MINI, &src, None).unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn an_expert_whose_legs_are_stored_at_two_dtypes_is_refused() {
    let dir = Scratch::new("glm5-next-stored-two");
    let leg = "model.language_model.layers.5.mlp.experts.4.gate_proj.weight";
    let src = glm5_next_checkpoint_with(dir.path(), &FLASH_MINI, Glm5NextLayout::Fp8, |t| {
        t.retain(|t| !t.0.starts_with(leg));
        t.push((leg.to_string(), vec![2048, 4096], "BF16"));
    });
    let why = program(MINI).stored_precisions(&src).unwrap_err();
    assert!(format!("{why:#}").contains("holds one dtype"), "{why:#}");
}
