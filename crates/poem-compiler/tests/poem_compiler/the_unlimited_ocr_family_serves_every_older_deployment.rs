//! The DeepEncoder family's closure (Unlimited-OCR and Unlimited-SVG): every
//! older deployment of the `unlimited_ocr` and `unlimited_svg` packages
//! served by the program of its size, as far as the program means to serve
//! it as the older one did.
//!
//! Two intended divergences, each gated as narrowly as it can be:
//!
//! - Unlimited-OCR's still: the older package lays it out as its 256
//!   blocks, the reference (and the program) as 16 × (16 + 1) + 1 = 273 rows,
//!   each row of blocks closed by `model.image_newline` and the still by
//!   `model.view_seperator`. Its text deployments are gated whole; its
//!   vision deployments are gated whole against the program with just that
//!   layout taken out (the rows, the two params, the marks that place them),
//!   so the only way the two differ is the layout.
//! - Unlimited-SVG's tower: the older package's (a CLIP-first tower reading
//!   `sam_proj`/`sam_out` tensors no release holds) cannot load its own
//!   release, whose tensors are Unlimited-OCR's, name for name. Its text
//!   deployments are gated whole; its program is Unlimited-OCR's, trace for
//!   trace, and reads the release's tensors.

use std::collections::{BTreeMap, BTreeSet};

use poem::Platform;
use poem::star::{Knobs, Media, Program, Source};

use crate::equivalence::family::{edited, edited_files, lanes_against};
use crate::equivalence::unlimited_ocr::{
    Encoder, UnlimitedOcr, unlimited_ocr_hf, unlimited_ocr_hf_with, unlimited_ocr_tensors,
};
use crate::equivalence::{
    Precisions, Scratch, added_tokens, gate, gate_as_stored, gate_by_target, gate_program,
    gate_with, models,
};

const ENCODER: Encoder = Encoder {
    sam_inter: 3072,
    sam_depth: 12,
    sam_global: &[2, 5, 8, 11],
    clip_inter: 4096,
    clip_depth: 24,
};

const FULL: UnlimitedOcr = UnlimitedOcr {
    vocab: 129_280,
    layers: 12,
    dense_inter: 6848,
    experts: 64,
    vision: Some(ENCODER),
};

const MINI: UnlimitedOcr = UnlimitedOcr {
    vocab: 32768,
    layers: 4,
    dense_inter: 2048,
    experts: 16,
    vision: Some(Encoder {
        sam_inter: 1536,
        sam_depth: 2,
        sam_global: &[1],
        clip_inter: 2048,
        clip_depth: 2,
    }),
};

fn ids() -> crate::equivalence::Ids {
    added_tokens("unlimited_ocr_added_tokens")
}

/// The family's file, its 273-row layout taken out: the tower's rows land
/// at the blocks alone, as the older package lays a still out.
const LIB: &str = "lib/unlimited_ocr.poem";
const UNLAID: [(&str, &str, &str); 5] = [
    (LIB, "        row_end = 1,\n        end = 1,\n", ""),
    (
        LIB,
        "        newline = weight([out_dim]),\n        separator = weight([out_dim]),\n",
        "",
    ),
    (
        LIB,
        "    tensor(pick(t, \"newline\"), \"model.image_newline\")\n    tensor(pick(t, \"separator\"), \"model.view_seperator\")\n",
        "",
    ),
    (
        LIB,
        "            marks = inputs.image_marks().cast(dtype.f32)\n",
        "",
    ),
    (
        LIB,
        "            y = marks.eq(1.0).select(s.tower.newline, y)\n            y = marks.eq(2.0).select(s.tower.separator, y)\n",
        "",
    ),
];

fn sizes(package: &str) -> BTreeMap<&'static str, (&'static str, UnlimitedOcr)> {
    match package {
        "unlimited_ocr" => BTreeMap::from([
            ("unlimited-ocr", ("unlimited_ocr_3b.poem", FULL)),
            ("unlimited-ocr-mini", ("unlimited_ocr_mini.poem", MINI)),
        ]),
        _ => BTreeMap::from([
            ("unlimited-svg", ("unlimited_svg_3b.poem", FULL)),
            ("unlimited-svg-mini", ("unlimited_svg_mini.poem", MINI)),
        ]),
    }
}

/// Every older deployment of `package`: (name, model id, serves vision,
/// states one dtype, stores bf16).
fn deployments(package: &str) -> Vec<(String, String, bool, bool, bool)> {
    poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == package))
        .map(|d| {
            (
                d.name.clone(),
                d.model.id.clone(),
                d.deploy.parts.iter().any(|p| p == "vision"),
                d.deploy.weights.len() == 1,
                d.name.contains("-bf16-kv-"),
            )
        })
        .collect()
}

#[test]
fn every_older_unlimited_ocr_deployment_is_served_by_its_size_s_program_but_for_its_layout() {
    let dir = Scratch::new("unlimited-ocr");
    let sizes = sizes("unlimited_ocr");
    let mut checkpoints = BTreeMap::new();
    let mut gated = [0usize; 3];
    let mut vision = 0;
    for (name, id, sees, one, bf16) in deployments("unlimited_ocr") {
        let (entry, dims) = sizes
            .get(id.as_str())
            .unwrap_or_else(|| panic!("`{name}`: no program serves `{id}`"));
        let src = checkpoints.entry(id.clone()).or_insert_with(|| {
            let at = dir.path().join(&id);
            std::fs::create_dir_all(&at).unwrap();
            unlimited_ocr_hf(&at, dims)
        });
        let unlaid = edited_files(entry, &UNLAID).unwrap();
        let program = if sees {
            vision += 1;
            unlaid
        } else {
            Program::open(&Source::dir(models()), entry).unwrap()
        };
        let mut by = vec![Precisions::Older];
        if one {
            by.push(Precisions::Target);
        }
        if bf16 {
            by.push(Precisions::Stored);
        }
        for (k, precisions) in by.into_iter().enumerate() {
            let k = match (k, precisions) {
                (0, _) => 0,
                (_, Precisions::Target) => 1,
                _ => 2,
            };
            let alike = gate_program(
                &name,
                entry,
                &program,
                Some(src),
                Some(&ids()),
                precisions,
                |_| {},
            )
            .unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{name}: {alike:?}");
            gated[k] += 1;
        }
    }
    // 7 deployments, 3 of them serving the tower; every one of one dtype;
    // the 4 at bf16 as the release stores them.
    assert_eq!((gated, vision), ([7, 7, 4], 3));
}

#[test]
fn an_unlimited_ocr_still_is_273_rows_its_blocks_and_their_ends() {
    let program = Program::open(&Source::dir(models()), "unlimited_ocr_3b.poem").unwrap();
    let media = program.media(&Knobs::default());
    let Media::Image(image) = &media["vision"];
    assert_eq!((image.row_end, image.end), (1, 1));
    for (h, w) in [(1024, 1024), (480, 640), (20000, 100), (1, 1)] {
        assert_eq!(image.resize.frame(h, w).unwrap(), (1024, 1024));
        assert_eq!(image.tokens(h, w).unwrap(), 16 * (16 + 1) + 1);
        assert_eq!(image.tokens(h, w).unwrap(), 273);
    }
    assert!(image.resize.frame(0, 10).is_err());
    // The older package's count, the gate's one refusal of the whole
    // program: the layout, and nothing before it.
    let why = gate(
        "unlimited-ocr-vision-bf16-kv-bf16",
        "unlimited_ocr_3b.poem",
        None,
        Some(&ids()),
    )
    .unwrap_err();
    assert!(why.contains("273") && why.contains("256"), "{why}");
}

#[test]
fn an_unlimited_ocr_still_s_rows_past_its_blocks_are_its_newline_and_separator() {
    let program = Program::open(&Source::dir(models()), "unlimited_ocr_mini.poem").unwrap();
    let d = poem_compiler::catalog::deployment("unlimited-ocr-mini-vision-bf16-kv-bf16").unwrap();
    let knobs = crate::equivalence::knobs(d).unwrap();
    let trace = program.trace(&d.name, Platform::Cuda, &knobs).unwrap();
    assert!(trace.values.iter().any(|v| matches!(
        v.def,
        poem_ir::Def::Input(poem_ir::RuntimeInput::ImageMarks)
    )));
    // The rows marked are filled with the tower's two params, read from the
    // release's `image_newline` and `view_seperator`.
    let dir = Scratch::new("unlimited-ocr-marks");
    let src = unlimited_ocr_hf(dir.path(), &MINI);
    let contract =
        serde_json::to_string(&program.import(&src, Platform::Cuda, &knobs).unwrap()).unwrap();
    for read in ["model.image_newline", "model.view_seperator"] {
        assert!(contract.contains(read), "{read}");
    }
    // Without them the vision trace is the older package's (the closure
    // gates it); with them it differs only by them.
    let unlaid = edited_files("unlimited_ocr_mini.poem", &UNLAID).unwrap();
    let old = unlaid.trace(&d.name, Platform::Cuda, &knobs).unwrap();
    let how = poem_ir::canon::difference(&old, &trace).expect("the layout differs");
    assert!(!how.is_empty());
    // A checkpoint without its separator holds only some of the tower's
    // weights: refused, not served with a zero row.
    let dir = Scratch::new("unlimited-ocr-half");
    let half = unlimited_ocr_hf_with(dir.path(), &MINI, |t| {
        t.retain(|(name, _, _)| name != "model.view_seperator");
    });
    let why = format!("{:#}", program.live_parts(&half).unwrap_err());
    assert!(why.contains("view_seperator"), "{why}");
}

#[test]
fn the_deep_encoder_program_reads_the_releases_tensors_by_name() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/unlimited_release_tensors.json");
    let index: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let release: BTreeSet<String> = index["tensors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_str().unwrap().to_string())
        .collect();
    // The fixture the gate reads is the release, name for name.
    let held: BTreeSet<String> = unlimited_ocr_tensors(&FULL)
        .into_iter()
        .map(|t| t.0)
        .collect();
    assert_eq!(held, release);
    // Each program reads every tensor of it but CLIP's patch embedding,
    // which the DeepEncoder never runs (its CLIP reads SAM's features).
    let dir = Scratch::new("unlimited-release");
    let src = unlimited_ocr_hf(dir.path(), &FULL);
    for (entry, deployment) in [
        ("unlimited_ocr_3b.poem", "unlimited-ocr-vision-bf16-kv-bf16"),
        ("unlimited_svg_3b.poem", "unlimited-svg-vision-bf16-kv-bf16"),
    ] {
        let program = Program::open(&Source::dir(models()), entry).unwrap();
        let d = poem_compiler::catalog::deployment(deployment).unwrap();
        let knobs = crate::equivalence::knobs(d).unwrap();
        let contract =
            serde_json::to_string(&program.import(&src, Platform::Cuda, &knobs).unwrap()).unwrap();
        let unread: Vec<&String> = release
            .iter()
            .filter(|n| !contract.contains(&format!("\"{n}\"")))
            .collect();
        assert_eq!(
            unread,
            ["model.vision_model.embeddings.patch_embedding.weight"],
            "{entry}"
        );
    }
}

#[test]
fn every_older_unlimited_svg_text_deployment_is_served_and_its_tower_is_unlimited_ocr_s() {
    let dir = Scratch::new("unlimited-svg");
    let sizes = sizes("unlimited_svg");
    let mut gated = [0usize; 3];
    let mut vision = Vec::new();
    for (name, id, sees, one, bf16) in deployments("unlimited_svg") {
        let (entry, dims) = sizes[id.as_str()];
        if sees {
            vision.push((name, entry));
            continue;
        }
        let at = dir.path().join(&name);
        std::fs::create_dir_all(&at).unwrap();
        let src = unlimited_ocr_hf(&at, &dims);
        gate(&name, entry, Some(&src), Some(&ids())).unwrap_or_else(|e| panic!("{e}"));
        gated[0] += 1;
        if one {
            gate_by_target(&name, entry, Some(&src), Some(&ids()))
                .unwrap_or_else(|e| panic!("{e}"));
            gated[1] += 1;
        }
        if bf16 {
            gate_as_stored(&name, entry, &src, Some(&ids())).unwrap_or_else(|e| panic!("{e}"));
            gated[2] += 1;
        }
    }
    assert_eq!(gated, [4, 4, 2]);
    // The vision deployments: the program is Unlimited-OCR's, trace for
    // trace, but for where its adapter sits; the older package's tower is
    // not the release's.
    assert_eq!(vision.len(), 2);
    for (name, entry) in vision {
        let d = poem_compiler::catalog::deployment(&name).unwrap();
        let knobs = crate::equivalence::knobs(d).unwrap();
        let ocr = Program::open(&Source::dir(models()), &entry.replace("svg", "ocr")).unwrap();
        let svg = edited(entry, "adapter = \"o_proj\"", "adapter = \"residual\"").unwrap();
        let (a, b) = (
            ocr.trace(&name, Platform::Cuda, &knobs).unwrap(),
            svg.trace(&name, Platform::Cuda, &knobs).unwrap(),
        );
        assert_eq!(poem_ir::canon::difference(&a, &b), None, "{name}");
        let why = lanes_against(
            &Program::open(&Source::dir(models()), entry).unwrap(),
            &name,
        )
        .unwrap_err();
        assert!(why.contains("differs"), "{why}");
    }
}

#[test]
fn an_unlimited_ocr_entry_a_width_off_is_caught() {
    let program = edited(
        "unlimited_ocr_3b.poem",
        "dense_inter = 6848",
        "dense_inter = 7104",
    )
    .unwrap();
    let why = lanes_against(&program, "unlimited-ocr-bf16-kv-bf16").unwrap_err();
    assert!(why.contains("differs") && why.contains("7104"), "{why}");
}

#[test]
fn an_unlimited_ocr_program_serving_its_tower_otherwise_than_its_deployment_is_caught() {
    let why = gate_with(
        "unlimited-ocr-mini-vision-bf16-kv-bf16",
        "unlimited_ocr_mini.poem",
        None,
        Some(&ids()),
        |knobs| knobs.parts = Some(Default::default()),
    )
    .unwrap_err();
    assert!(why.contains("reads stills and the program none"), "{why}");
}

#[test]
fn a_bf16_unlimited_ocr_release_served_as_a_quantized_deployment_is_caught() {
    let dir = Scratch::new("unlimited-ocr-stored");
    let src = unlimited_ocr_hf(dir.path(), &MINI);
    let why = gate_as_stored(
        "unlimited-ocr-mini-u4g64-kv-bf16",
        "unlimited_ocr_mini.poem",
        &src,
        Some(&ids()),
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
}
