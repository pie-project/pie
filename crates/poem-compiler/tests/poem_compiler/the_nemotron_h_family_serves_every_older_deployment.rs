//! The Nemotron-3 family's closure: every older deployment of the
//! `nemotron_h` package is served by the program of its size, read from a
//! checkpoint of the size's widths and depth as its release stores it (the
//! bf16 release, ModelOpt's Super and Nano exports, mlx_lm's 4-bit Ultra
//! and Nano), gated weight by weight (`gate`), imported to its one dtype as
//! its target (`gate_by_target`) and served as stored (`gate_as_stored`).
//!
//! One release is not served as stored as the older deployments serve it:
//! Super's ModelOpt export stores layer 1's shared expert's down projection
//! NVFP4, which the older package widens to bf16 and the program serves as
//! stored.

use poem::star::{Program, Source};
use poem_ir::ActQuant;

use crate::equivalence::altered::altered_gate;
use crate::equivalence::nemotron_h::{
    NemotronH, NemotronHLayout, nemotron_h_checkpoint, nemotron_h_checkpoint_with,
};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

const SUPER: &str =
    "MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEM*EMEMEMEME";
const ULTRA: &str = "MEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
const NANO: &str = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
const NANO_4B: &str = "M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-";

fn super_(layers: u64) -> NemotronH {
    NemotronH {
        layers,
        pattern: SUPER,
        hidden: 4096,
        heads: 32,
        kv_heads: 2,
        mamba_heads: 128,
        mamba_head_dim: 64,
        experts: 512,
        latent: Some(1024),
        moe_inter: 2688,
        shared_inter: 5376,
        inter: 0,
    }
}

fn ultra(layers: u64, experts: u64) -> NemotronH {
    NemotronH {
        layers,
        pattern: ULTRA,
        hidden: 8192,
        heads: 64,
        kv_heads: 2,
        mamba_heads: 256,
        mamba_head_dim: 64,
        experts,
        latent: Some(2048),
        moe_inter: 5120,
        shared_inter: 10240,
        inter: 0,
    }
}

fn nano(layers: u64, experts: u64) -> NemotronH {
    NemotronH {
        layers,
        pattern: NANO,
        hidden: 2688,
        heads: 32,
        kv_heads: 2,
        mamba_heads: 64,
        mamba_head_dim: 64,
        experts,
        latent: None,
        moe_inter: 1856,
        shared_inter: 3712,
        inter: 0,
    }
}

fn nano_4b(layers: u64) -> NemotronH {
    NemotronH {
        layers,
        pattern: NANO_4B,
        hidden: 3136,
        heads: 40,
        kv_heads: 8,
        mamba_heads: 96,
        mamba_head_dim: 80,
        experts: 0,
        latent: None,
        moe_inter: 0,
        shared_inter: 0,
        inter: 12544,
    }
}

/// The program serving a size, and the release's dimensions.
fn sizes(id: &str) -> Option<(&'static str, NemotronH)> {
    Some(match id {
        "nemotron3-super" => ("nemotron_h_super.poem", super_(88)),
        "nemotron3-super-mini" => ("nemotron_h_super_mini.poem", super_(9)),
        "nemotron3-ultra" => ("nemotron_h_ultra.poem", ultra(108, 512)),
        "nemotron3-ultra-mini" => ("nemotron_h_ultra_mini.poem", ultra(9, 64)),
        "nemotron3-nano" => ("nemotron_h_nano.poem", nano(52, 128)),
        "nemotron3-nano-mini" => (NANO_MINI, nano(6, 16)),
        "nemotron3-nano-4b" => ("nemotron_h_nano_4b.poem", nano_4b(42)),
        // Its own six layers, the attention last: not the release's first.
        "nemotron3-nano-4b-mini" => (
            "nemotron_h_nano_4b_mini.poem",
            NemotronH {
                pattern: "M-M-M*",
                ..nano_4b(6)
            },
        ),
        _ => return None,
    })
}

const NANO_MINI: &str = "nemotron_h_nano_mini.poem";
const NANO_MINI_NVFP4: &str = "nemotron3-nano-mini-nvfp4-nvfp4-kv-e4m3";

/// The release a deployment's weights are read from: ModelOpt's export for
/// Super and for NVFP4, mlx_lm's for Ultra and Nano at 4 bits, else the bf16
/// release (a 4-bit Nano 4B imported from it).
fn layout(id: &str, weights: poem::Dtype) -> NemotronHLayout {
    match weights {
        _ if id.starts_with("nemotron3-super") => NemotronHLayout::ModelOptSuper,
        poem::Dtype::Nvfp4 => NemotronHLayout::ModelOptNano,
        poem::Dtype::U4g64 if !id.starts_with("nemotron3-nano-4b") => NemotronHLayout::MlxU4,
        _ => NemotronHLayout::Hf,
    }
}

fn program(entry: &str) -> Program {
    Program::open(&Source::dir(crate::equivalence::models()), entry).unwrap()
}

#[test]
fn every_older_nemotron_h_deployment_is_served_by_its_size_s_program() {
    let (mut weighed, mut targeted, mut stored, mut otherwise) = (0, 0, 0, Vec::new());
    for d in crate::equivalence::retired::older_of("nemotron_h") {
        let (entry, dims) = sizes(&d.model.id)
            .unwrap_or_else(|| panic!("`{}`: no program serves `{}`", d.name, d.model.id));
        let weights = d.deploy.weights[0].dtype;
        let layout = layout(&d.model.id, weights);
        let dir = Scratch::new("nemotron-h");
        let src = nemotron_h_checkpoint(dir.path(), &dims, layout);
        let alike = gate(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract && alike.lanes >= 1, "{}: {alike:?}", d.name);
        weighed += 1;
        if let [_] = d.deploy.weights[..] {
            let alike =
                gate_by_target(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            targeted += 1;
        }
        match layout {
            // A 4-bit Nano 4B is an import's to make from the bf16 release.
            NemotronHLayout::Hf if weights != poem::Dtype::Bf16 => {}
            // Stored otherwise than the older deployment serves it: ModelOpt
            // left layer 1's shared down projection NVFP4, which the older
            // package widens to bf16.
            NemotronHLayout::ModelOptSuper => {
                let why = gate_as_stored(&d.name, entry, &src, None).unwrap_err();
                otherwise.push((d.name.clone(), why));
            }
            _ => {
                let alike =
                    gate_as_stored(&d.name, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
                assert!(alike.contract, "{}: {alike:?}", d.name);
                stored += 1;
            }
        }
    }
    assert_eq!((weighed, targeted, stored), (17, 12, 12));
    let mut names: Vec<&str> = otherwise.iter().map(|(n, _)| n.as_str()).collect();
    names.sort_unstable();
    assert_eq!(
        names,
        [
            "nemotron3-super-bf16-nvfp4a4-e4m3tile128a8-kv-e4m3",
            "nemotron3-super-mini-bf16-nvfp4a4-e4m3tile128a8-kv-bf16",
            "nemotron3-super-mini-bf16-nvfp4a4-e4m3tile128a8-kv-e4m3",
        ]
    );
    // Against the package the difference is said where; against its pins,
    // only that the graph read as stored is not the older one's.
    for (name, why) in &otherwise {
        assert!(
            why.contains("layers.1.moe.shared_down") || why.contains("the graph is"),
            "{name}: {why}"
        );
    }
}

#[test]
fn nemotron_h_declares_its_groups() {
    let groups = program("nemotron_h_ultra_mini.poem").groups().clone();
    assert_eq!(groups["embed"], "table");
    assert_eq!(groups["head"], "head");
    assert_eq!(groups["layers.0.mamba.in_proj"], "proj");
    assert_eq!(groups["layers.1.moe.down_latent"], "proj");
    assert_eq!(groups["layers.1.moe.up"], "experts");
    assert_eq!(groups["layers.1.moe.shared_up"], "shared");
    assert_eq!(groups["layers.7.attn.q"], "proj");
    // The router states its dtype.
    assert!(!groups.contains_key("layers.1.moe.router"));
    let nano = program(NANO_MINI);
    assert_eq!(nano.groups()["layers.5.attn.q"], "attn");
    assert_eq!(nano.groups()["layers.4.mamba.in_proj"], "attn");
    assert_eq!(nano.groups()["layers.2.mamba.in_proj"], "proj");
    assert_eq!(
        program("nemotron_h_nano_4b_mini.poem").groups()["layers.1.mlp.up"],
        "mlp"
    );
}

#[test]
fn a_nemotron_h_entry_stating_a_wrong_width_is_caught() {
    for (from, to) in [
        ("moe_inter = 1856", "moe_inter = 1792"),
        ("scaling = 2.5", "scaling = 5.0"),
    ] {
        let why = altered_gate("nemotron3-nano-mini-bf16-kv-bf16", NANO_MINI, |text| {
            assert_eq!(
                text.matches(from).count(),
                1,
                "the entry states `{from}` once"
            );
            text.replace(from, to)
        })
        .unwrap_err();
        assert!(why.contains(NANO_MINI), "{to}: {why}");
    }
}

#[test]
fn another_size_s_nemotron_h_program_is_caught() {
    let why = gate(
        "nemotron3-nano-mini-bf16-kv-bf16",
        "nemotron_h_nano.poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(why.contains("nemotron_h_nano.poem"), "{why}");
}

#[test]
fn nemotron_h_activations_quantized_otherwise_than_its_deployment_are_caught() {
    let why = gate_with(NANO_MINI_NVFP4, NANO_MINI, None, None, |knobs| {
        knobs
            .act
            .get_or_insert_default()
            .insert("experts".to_string(), ActQuant::Nvfp4);
    })
    .unwrap_err();
    assert!(why.contains(NANO_MINI), "{why}");
}

#[test]
fn a_nemotron_h_checkpoint_missing_an_expert_is_refused() {
    let (_, dims) = sizes("nemotron3-nano-mini").unwrap();
    let dir = Scratch::new("nemotron-h-missing");
    let src = nemotron_h_checkpoint_with(dir.path(), &dims, NemotronHLayout::Hf, |tensors| {
        tensors.retain(|t| t.0 != "backbone.layers.3.mixer.experts.5.up_proj.weight");
    });
    let why = gate(
        "nemotron3-nano-mini-bf16-kv-bf16",
        NANO_MINI,
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("experts.5.up_proj"), "{why}");
}

#[test]
fn a_nemotron_h_quantized_plane_stored_at_other_extents_is_caught() {
    let (_, dims) = sizes("nemotron3-nano-mini").unwrap();
    for (name, shape) in [
        // An expert's NVFP4 scales a 32, not a 16.
        (
            "backbone.layers.3.mixer.experts.2.up_proj.weight_scale",
            vec![1856, 84],
        ),
        // A Mamba-2 projection's codes a row short.
        ("backbone.layers.2.mixer.in_proj.weight", vec![10303, 1344]),
    ] {
        let dir = Scratch::new("nemotron-h-misshapen");
        let src = nemotron_h_checkpoint_with(
            dir.path(),
            &dims,
            NemotronHLayout::ModelOptNano,
            |tensors| tensors.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone(),
        );
        let why = gate(NANO_MINI_NVFP4, NANO_MINI, Some(&src), None).expect_err(name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn the_bf16_nemotron_h_release_served_as_nvfp4_is_caught() {
    let (_, dims) = sizes("nemotron3-nano-mini").unwrap();
    let dir = Scratch::new("nemotron-h-stored-otherwise");
    let src = nemotron_h_checkpoint(dir.path(), &dims, NemotronHLayout::Hf);
    let why = gate_as_stored(NANO_MINI_NVFP4, NANO_MINI, &src, None).unwrap_err();
    assert!(why.contains(NANO_MINI), "{why}");
}

#[test]
fn a_bank_s_experts_stored_at_two_dtypes_are_refused() {
    let (_, dims) = sizes("nemotron3-nano-mini").unwrap();
    let dir = Scratch::new("nemotron-h-two-dtypes");
    let stem = "backbone.layers.3.mixer.experts.4.down_proj";
    let src = nemotron_h_checkpoint_with(
        dir.path(),
        &dims,
        NemotronHLayout::ModelOptNano,
        |tensors| {
            tensors.retain(|t| !t.0.starts_with(&format!("{stem}.")));
            tensors.push((format!("{stem}.weight"), vec![2688, 1856], "BF16"));
        },
    );
    let why = program(NANO_MINI).stored_precisions(&src).unwrap_err();
    assert!(format!("{why:#}").contains("one dtype"), "{why:#}");
}
