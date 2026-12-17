use std::collections::BTreeSet;

use crate::flux_2_dims::{self as model, vae};
use poem::{Def, Dim, Dtype, Operation, Platform, Request, Trace, Ty};
use poem_ir::{Attn, Conv, GridRule, InputAxis, Output, ParamLayout};

const KLEIN: &str = "flux2_klein_4b-bf16-kv-bf16";
const MINI: &str = "flux2_mini-bf16-kv-bf16";

fn row(deployment: &str) -> &'static poem_compiler::catalog::Deployment {
    poem_compiler::catalog::deployment(deployment)
        .unwrap_or_else(|| panic!("this build ships no `{deployment}`"))
}

fn trace(deployment: &str) -> Trace {
    row(deployment).trace(Platform::Cuda)
}

fn readings(deployment: &str) -> Vec<String> {
    trace(deployment)
        .facts
        .declared("reading")
        .map(|s| s.values.clone())
        .unwrap_or_default()
}

#[test]
fn the_flux_2_vae_bakes_every_case() {
    the_flagship_and_the_miniature_declare_the_two_vae_readings();
    the_trace_reads_its_voxel_inputs_and_plants_pixels_twice();
    the_shapes_are_the_flux2_autoencoders();
    each_vae_lane_has_a_class_of_its_own();
}

/// The whole number `meta` (a model's meta) states at `name`, a dotted path.
fn fact(meta: &serde_json::Value, name: &str) -> u32 {
    let v = meta
        .pointer(&format!("/{}", name.replace('.', "/")))
        .and_then(serde_json::Value::as_i64)
        .unwrap_or_else(|| panic!("`{name}` is no stated whole number: {meta}"));
    u32::try_from(v).expect("a small number")
}

fn the_flagship_and_the_miniature_declare_the_two_vae_readings() {
    assert_eq!(
        readings(KLEIN),
        ["text", "denoise", "vae.decode", "vae.encode", "schedule"].map(String::from)
    );
    let facts: serde_json::Value = serde_json::from_str(&row(KLEIN).meta()).expect("meta is JSON");
    assert_eq!(
        (
            fact(&facts, "latent.channels"),
            fact(&facts, "latent.spatial_compression")
        ),
        (model::VAE_CHANNELS, model::VAE_COMPRESSION),
        "the public latent is the VAE's own 32 channels at /8"
    );
    assert_eq!(
        model::VAE_CHANNELS * model::PACK * model::PACK,
        model::IN_CHANNELS,
        "the denoiser's 128-wide rows are the VAE's 32 channels packed 2x2"
    );

    // the miniature is a whole pipeline too: its text encoder, its DiT and a VAE of its own
    assert_eq!(
        readings(MINI),
        ["text", "denoise", "vae.decode", "vae.encode", "schedule"],
        "the miniature runs the flagship's readings"
    );
    let mini = trace(MINI);
    let mut voxel_inputs: Vec<&str> = mini
        .values
        .iter()
        .filter_map(|v| match &v.def {
            Def::Input(poem::RuntimeInput::Guest {
                id,
                axis: InputAxis::Voxel,
                ..
            }) => Some(mini.inputs[*id as usize].name.as_str()),
            _ => None,
        })
        .collect();
    voxel_inputs.sort_unstable();
    voxel_inputs.dedup();
    assert_eq!(
        voxel_inputs,
        vec!["latents", "pixels"],
        "and reads the latent and the encoder's pixels on the voxel axis"
    );
}

fn the_trace_reads_its_voxel_inputs_and_plants_pixels_twice() {
    let plan = trace(KLEIN);
    let mut named: Vec<(&str, u32, Dtype)> = plan
        .values
        .iter()
        .filter_map(|v| match &v.def {
            Def::Input(poem::RuntimeInput::Guest {
                id,
                axis: InputAxis::Voxel,
                width,
                dtype,
            }) => Some((plan.inputs[*id as usize].name.as_str(), *width, *dtype)),
            _ => None,
        })
        .collect();
    named.sort_unstable_by_key(|(name, ..)| *name);
    assert_eq!(
        named,
        vec![
            ("latents", model::VAE_CHANNELS, Dtype::Bf16),
            ("pixels", vae::RGB, Dtype::Bf16)
        ]
    );
    let pixels: Vec<&Output> = plan.outputs.iter().filter(|s| s.name == "pixels").collect();
    assert_eq!(pixels.len(), 2, "one pixels seam per VAE reading");
    let mut planes: Vec<Ty> = pixels
        .iter()
        .map(|s| {
            assert_eq!(
                plan.values[s.grid.expect("the pixels name their grid").0 as usize].ty,
                Ty::Tensor {
                    shape: vec![Dim::Clips, Dim::Const(4)],
                    dtype: Dtype::I32
                }
            );
            plan.values[s.value.0 as usize].ty.clone()
        })
        .collect();
    planes.sort_by_key(|ty| format!("{ty:?}"));
    let plane = |rows: Dim, width: u64| Ty::Tensor {
        shape: vec![rows, Dim::Const(width)],
        dtype: Dtype::Bf16,
    };
    let mut want = vec![
        plane(Dim::VoxelsScaled(64, 1), u64::from(vae::RGB)),
        plane(Dim::VoxelsScaled(1, 64), u64::from(model::VAE_CHANNELS)),
    ];
    want.sort_by_key(|ty| format!("{ty:?}"));
    assert_eq!(planes, want);
    assert_eq!(
        plan.outputs.iter().filter(|s| s.name == "velocity").count(),
        1,
        "the denoise reading's seam is untouched"
    );
}

fn the_shapes_are_the_flux2_autoencoders() {
    let plan = trace(KLEIN);
    let (mut attentions, mut upsamples, mut copies, mut strided, mut convs, mut norms) =
        (0, 0, 0, 0, 0, 0);
    let (mut shuffles, mut unshuffles, mut silu_off) = (0, 0, 0);
    for node in &plan.nodes {
        match &node.op {
            Operation::Attn(Attn::Voxel { sm_scale, q, .. }) => {
                attentions += 1;
                let Ty::Tensor { shape, dtype } = &plan.values[q.0 as usize].ty else {
                    panic!("a query is a tensor")
                };
                assert_eq!(*dtype, Dtype::Bf16);
                assert_eq!(shape[1], Dim::Const(512));
                assert!(matches!(shape[0], Dim::Voxels | Dim::VoxelsScaled(1, 64)));
                assert!((sm_scale - 512f32.sqrt().recip()).abs() < 1e-9);
            }
            Operation::Conv(Conv::Upsample {
                factor,
                keep_first_frame,
                ..
            }) => {
                assert!(!keep_first_frame);
                match *factor {
                    [1, 1, 1] => copies += 1,
                    [1, 2, 2] => upsamples += 1,
                    other => panic!("no upsample of {other:?} belongs to this VAE"),
                }
            }
            Operation::Conv(Conv::PixelShuffle { r, .. }) => {
                shuffles += 1;
                assert_eq!(*r, [1, model::PACK, model::PACK]);
            }
            Operation::Conv(Conv::PixelUnshuffle { r, .. }) => {
                unshuffles += 1;
                assert_eq!(*r, [1, model::PACK, model::PACK]);
            }
            Operation::Conv(Conv::Conv3d {
                x,
                w,
                k,
                stride,
                pad,
                pad_back,
                causal_t,
                cache,
                ..
            }) => {
                convs += 1;
                assert!(!causal_t && cache.is_none() && k[0] == 1 && stride[0] == 1);
                let c_in = match &plan.values[x.0 as usize].ty {
                    Ty::Tensor { shape, .. } => match shape[1] {
                        Dim::Const(c) => c as u32,
                        other => panic!("{other:?}"),
                    },
                    other => panic!("{other:?}"),
                };
                let Def::Weight(at) = plan.values[w.0 as usize].def else {
                    panic!("a conv reads a weight")
                };
                let param = &plan.params[at as usize];
                assert_eq!(
                    param.layout,
                    ParamLayout::ConvTapsMajor {
                        c_in,
                        taps: k[1] * k[2]
                    },
                    "`{}`",
                    param.name
                );
                if stride[1] == 2 {
                    strided += 1;
                    assert_eq!((*k, *pad, *pad_back), ([1, 3, 3], [0; 3], [0, 1, 1]));
                } else {
                    assert_eq!(pad, pad_back);
                    assert!(matches!((k[1], pad[1]), (3, 1) | (1, 0)));
                }
            }
            Operation::Conv(Conv::GroupNorm {
                groups, eps, silu, ..
            }) => {
                norms += 1;
                assert_eq!((*groups, *eps), (vae::GN_GROUPS, vae::GN_EPS));
                if !silu {
                    silu_off += 1;
                }
            }
            Operation::Conv(Conv::Grid {
                rule: GridRule::Conv { pad, pad_back, .. },
                ..
            }) => {
                assert!(pad == pad_back || *pad_back == [0, 1, 1]);
            }
            _ => {}
        }
    }
    assert_eq!(attentions, 2, "one mid-block attention per reading");
    assert_eq!(upsamples, 3);
    assert_eq!(
        copies, 0,
        "the decode's pack is its fresh copy of the input"
    );
    assert_eq!(strided, 3);
    assert_eq!(
        (shuffles, unshuffles),
        (2, 2),
        "each reading packs 2x2 for the batch norm and unpacks after"
    );
    assert_eq!(convs, 64);
    assert_eq!(norms, 52);
    assert_eq!(silu_off, 2, "only the attention's norm has no SiLU");
}

fn each_vae_lane_has_a_class_of_its_own() {
    let plan = trace(KLEIN);
    let classes = poem::resolve_classes(&plan).expect("every merge resolves");
    let class_of = |name: &str, stream: &str| {
        let request = Request::new(4, false)
            .switched("stream", stream)
            .switched("reading", name);
        let word = plan.facts.word(&request);
        classes
            .class_of(word & classes.mask)
            .unwrap_or_else(|| panic!("a {name} lane has no class"))
    };
    let seen: BTreeSet<usize> = [
        class_of("text", "context"),
        class_of("denoise", "context"),
        class_of("denoise", "latents"),
        class_of("denoise", "reference"),
        class_of("vae.decode", "latents"),
        class_of("vae.encode", "latents"),
    ]
    .into_iter()
    .collect();
    assert_eq!(seen.len(), 6, "six lanes, six classes");
}
