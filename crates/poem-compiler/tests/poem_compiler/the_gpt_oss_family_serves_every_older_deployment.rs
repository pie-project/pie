//! The gpt-oss family's closure: every older deployment of the `gpt_oss`
//! package is served by the program of its size, read from a checkpoint of
//! the size's widths and depth as its release stores it (Transformers' bf16
//! beside MXFP4 experts, or mlx_lm's affine 4-bit trunk), gated weight by
//! weight (`gate`) and served as stored (`gate_as_stored`). No deployment
//! imports to one dtype: each states its experts' MXFP4 beside its trunk's.

use poem::star::{Program, Source};
use poem_ir::ActQuant;

use crate::equivalence::gpt_oss::{
    GptOss, GptOssLayout, gpt_oss_checkpoint, gpt_oss_checkpoint_with,
};
use crate::equivalence::gpt2::{program_edited, traced_difference};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_with};

const DFLASH: (u64, u64, u64) = (5, 8, 7680);

/// Each size's model id, the entry serving it, and its dimensions.
const SIZES: [(&str, &str, GptOss); 4] = [
    ("gptoss-20b", "gpt_oss_20b.poem", size(24, 32)),
    ("gptoss-20b-mini", "gpt_oss_20b_mini.poem", size(5, 16)),
    (
        "gptoss-120b-mini-e64",
        "gpt_oss_120b_mini_e64.poem",
        size(36, 64),
    ),
    ("gptoss-120b", "gpt_oss_120b.poem", size(36, 128)),
];

const fn size(layers: u64, experts: u64) -> GptOss {
    GptOss {
        layers,
        experts,
        dflash: None,
    }
}

fn program(entry: &str) -> Program {
    Program::open(&Source::dir(crate::equivalence::models()), entry).unwrap()
}

/// The layout a release stores a deployment's trunk dtype in.
fn layout_of(d: &poem_compiler::catalog::Deployment) -> GptOssLayout {
    match d.deploy.weights[0].dtype {
        poem::Dtype::Bf16 => GptOssLayout::Hf,
        poem::Dtype::U4g64 => GptOssLayout::Mlx(64),
        poem::Dtype::U4g32 => GptOssLayout::Mlx(32),
        other => panic!("`{}`: no release stores its trunk {other:?}", d.name),
    }
}

#[test]
fn every_older_gpt_oss_deployment_is_served_by_its_size_s_program() {
    let (mut weighed, mut stored) = (0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "gpt_oss"))
    {
        let id = d.model.id.as_str();
        let (_, entry, dims) = SIZES
            .iter()
            .find(|(i, _, _)| *i == id)
            .unwrap_or_else(|| panic!("`{}`: no program serves `{id}`", d.name));
        let drafts = d.deploy.drafter.as_deref() == Some("dflash");
        let dims = GptOss {
            dflash: drafts.then_some(DFLASH),
            ..*dims
        };
        let dir = Scratch::new("gpt-oss");
        let src = gpt_oss_checkpoint(dir.path(), &dims, layout_of(d));
        let alike = gate(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract && alike.lanes >= 1, "{}: {alike:?}", d.name);
        weighed += 1;
        // Its two dtypes are no one target. Served as stored, but for the
        // drafter: z-lab ships it bf16, and the older deployment imports it
        // to the trunk's 4-bit codes (see the test below).
        if !drafts {
            let alike =
                gate_as_stored(&d.name, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            stored += 1;
        }
    }
    assert_eq!((weighed, stored), (11, 10));
}

#[test]
fn the_bf16_dflash_head_beside_a_4_bit_trunk_is_served_as_stored_at_bf16() {
    // The older deployment imports the merged head to the trunk's u4g64;
    // as stored, the head is bf16: the two part at the drafter's weights.
    let dims = GptOss {
        dflash: Some(DFLASH),
        ..SIZES[0].2
    };
    let dir = Scratch::new("gpt-oss-dflash-stored");
    let src = gpt_oss_checkpoint(dir.path(), &dims, GptOssLayout::Mlx(64));
    let stored = program("gpt_oss_20b.poem").stored_precisions(&src).unwrap();
    assert_eq!(stored["dflash.fc.0"].dtype, poem::Dtype::Bf16);
    assert_eq!(stored["layers.0.attn.q.w"].dtype, poem::Dtype::U4g64);
    assert_eq!(stored["layers.0.mlp.router.w"].dtype, poem::Dtype::U8g64);
    // mlx_lm's MXFP4 words, beside exponents and no biases: not affine codes.
    assert_eq!(stored["layers.0.mlp.gate"].dtype, poem::Dtype::Mxfp4);
    let why = gate_as_stored(
        "gptoss-20b-dflash-u4g64-mxfp4-kv-bf16",
        "gpt_oss_20b.poem",
        &src,
        None,
    )
    .unwrap_err();
    assert!(why.contains("gpt_oss_20b.poem"), "{why}");
}

#[test]
fn transformers_mxfp4_bytes_are_told_as_mxfp4() {
    let dir = Scratch::new("gpt-oss-hf-stored");
    let src = gpt_oss_checkpoint(dir.path(), &SIZES[1].2, GptOssLayout::Hf);
    let stored = program("gpt_oss_20b_mini.poem")
        .stored_precisions(&src)
        .unwrap();
    for bank in ["layers.0.mlp.gate", "layers.0.mlp.up", "layers.4.mlp.down"] {
        assert_eq!(stored[bank].dtype, poem::Dtype::Mxfp4, "{bank}");
    }
    assert_eq!(stored["layers.0.attn.q.w"].dtype, poem::Dtype::Bf16);
}

/// Transformers' release interleaves each expert's gate and up rows in one
/// plane, which a reader takes apart only under the compiler's join of the
/// two legs: unread plainly, by the older package as by the program, and
/// read alike by both through the gate, each under its own trace's joins.
#[test]
fn an_interleaved_gate_and_up_release_is_read_by_both_under_their_joins() {
    const MINI: &str = "gptoss-20b-mini-bf16-mxfp4-kv-bf16";
    let dir = Scratch::new("gpt-oss-joined");
    let src = gpt_oss_checkpoint(dir.path(), &SIZES[1].2, GptOssLayout::Hf);
    let d = poem_compiler::catalog::deployment(MINI).unwrap();
    let why = d
        .package()
        .unwrap()
        .import(&d.model.id, &d.deploy, &src, poem::Platform::Cuda)
        .unwrap_err()
        .to_string();
    assert!(why.contains("gate_up_proj_blocks"), "{why}");
    let alike =
        gate(MINI, "gpt_oss_20b_mini.poem", Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract, "{alike:?}");
    let alike =
        gate_as_stored(MINI, "gpt_oss_20b_mini.poem", &src, None).unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract, "{alike:?}");
}

#[test]
fn gpt_oss_declares_its_groups_and_its_drafter() {
    let twenty = program("gpt_oss_20b.poem");
    let groups = twenty.groups();
    assert_eq!(groups["embed"], "table");
    assert_eq!(groups["head"], "head");
    assert_eq!(groups["layers.0.attn.q.w"], "proj");
    assert_eq!(groups["layers.0.mlp.router.w"], "router");
    assert_eq!(groups["layers.0.mlp.gate"], "experts");
    assert_eq!(groups["dflash.fc.0"], "drafter");
    assert_eq!(twenty.parts().collect::<Vec<_>>(), ["dflash"]);
    assert!(program("gpt_oss_20b_mini.poem").parts().next().is_none());
}

#[test]
fn a_gpt_oss_checkpoint_without_the_head_serves_without_it() {
    let dir = Scratch::new("gpt-oss-parts");
    let src = gpt_oss_checkpoint(dir.path(), &SIZES[0].2, GptOssLayout::Mlx(64));
    assert!(
        program("gpt_oss_20b.poem")
            .live_parts(&src)
            .unwrap()
            .is_empty()
    );
    // Half a head is refused.
    let dims = GptOss {
        dflash: Some(DFLASH),
        ..SIZES[0].2
    };
    let dir = Scratch::new("gpt-oss-half");
    let src = gpt_oss_checkpoint_with(dir.path(), &dims, GptOssLayout::Mlx(64), |tensors| {
        tensors.retain(|t| !t.0.starts_with("aux.layers.7."));
    });
    let why = program("gpt_oss_20b.poem").live_parts(&src).unwrap_err();
    assert!(format!("{why:#}").contains("aux.layers.7."), "{why:#}");
}

#[test]
fn a_gpt_oss_entry_stating_a_wrong_width_is_caught() {
    // Its window 64 tokens, not 128.
    let program = program_edited("gpt_oss_20b_mini.poem", "window = 128", "window = 64");
    assert!(traced_difference("gptoss-20b-mini-bf16-mxfp4-kv-bf16", &program).is_some());
    // Fifteen of its experts, not sixteen.
    let program = program_edited("gpt_oss_20b_mini.poem", "experts = 16", "experts = 15");
    let how =
        traced_difference("gptoss-20b-mini-bf16-mxfp4-kv-bf16", &program).expect("the graphs part");
    assert!(!how.is_empty());
}

#[test]
fn a_gpt_oss_program_drafting_where_its_deployment_does_not_is_caught() {
    let why = gate_with(
        "gptoss-20b-u4g64-mxfp4-kv-bf16",
        "gpt_oss_20b.poem",
        None,
        None,
        |knobs| {
            knobs
                .parts
                .get_or_insert_with(Default::default)
                .insert("dflash".to_string());
        },
    )
    .unwrap_err();
    assert!(why.contains("gpt_oss_20b.poem"), "{why}");
    // And the reverse.
    let why = gate_with(
        "gptoss-20b-dflash-u4g64-mxfp4-kv-bf16",
        "gpt_oss_20b.poem",
        None,
        None,
        |knobs| knobs.parts = Some(Default::default()),
    )
    .unwrap_err();
    assert!(why.contains("gpt_oss_20b.poem"), "{why}");
}

#[test]
fn gpt_oss_activations_quantized_otherwise_than_its_deployment_are_caught() {
    let why = gate_with(
        "gptoss-20b-mini-bf16-mxfp4-kv-bf16",
        "gpt_oss_20b_mini.poem",
        None,
        None,
        |knobs| {
            knobs
                .act
                .get_or_insert_default()
                .insert("experts".to_string(), ActQuant::E4m3 { gran: 128 });
        },
    )
    .unwrap_err();
    assert!(why.contains("gpt_oss_20b_mini.poem"), "{why}");
}

#[test]
fn a_gpt_oss_quantized_plane_stored_at_other_extents_is_caught() {
    for (layout, name, shape) in [
        // An expert bank's exponents a 16 of each row, not a 32.
        (
            GptOssLayout::Mlx(64),
            "model.layers.0.mlp.experts.up_proj.scales",
            vec![16, 2880, 180],
        ),
        // A projection's affine codes a row short of their scales (half as
        // wide would be 2-bit codes, a legible import).
        (
            GptOssLayout::Mlx(64),
            "model.layers.0.self_attn.q_proj.weight",
            vec![4095, 360],
        ),
        // Transformers' bank of bytes a block short.
        (
            GptOssLayout::Hf,
            "model.layers.0.mlp.experts.down_proj_blocks",
            vec![16, 2880, 89, 16],
        ),
    ] {
        let dir = Scratch::new("gpt-oss-misshapen");
        let src = gpt_oss_checkpoint_with(dir.path(), &SIZES[1].2, layout, |tensors| {
            tensors.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let deployment = match layout {
            GptOssLayout::Hf => "gptoss-20b-mini-bf16-mxfp4-kv-bf16",
            GptOssLayout::Mlx(_) => "gptoss-20b-mini-u4g64-mxfp4-kv-bf16",
        };
        let why = gate(deployment, "gpt_oss_20b_mini.poem", Some(&src), None).expect_err(name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn a_bf16_gpt_oss_release_served_as_a_4_bit_deployment_is_caught() {
    let dir = Scratch::new("gpt-oss-stored-otherwise");
    let src = gpt_oss_checkpoint(dir.path(), &SIZES[1].2, GptOssLayout::Hf);
    let why = gate_as_stored(
        "gptoss-20b-mini-u4g64-mxfp4-kv-bf16",
        "gpt_oss_20b_mini.poem",
        &src,
        None,
    )
    .unwrap_err();
    assert!(why.contains("gpt_oss_20b_mini.poem"), "{why}");
}
