use std::collections::{BTreeMap, BTreeSet};

use poem::{Attn, Elemwise, Linear, Operation, Platform, Request, RopeForm, Trace};

type RopeRow = ([u32; 4], [f32; 4], RopeForm, u32, u32);

use crate::hunyuan_image_3_dims::{self as model, Dims};
const TP1: &str = "hunyuanimage3_80b_a13b-u8g64-kv-bf16";
const TP4: &str = "hunyuanimage3_80b_a13b-u8g64-kv-bf16-tp4";
const TP4_U4: &str = "hunyuanimage3_80b_a13b-u4g64-kv-bf16-tp4";
const MINI: &str = "hunyuanimage3_mini-bf16-kv-bf16";
const ROWS: [&str; 4] = [TP1, TP4, TP4_U4, MINI];

const PLATFORMS: [Platform; 4] = [
    Platform::Cuda,
    Platform::Metal,
    Platform::Wgpu,
    Platform::Vulkan,
];

fn row(deployment: &str) -> poem_compiler::catalog::Deployment {
    poem_compiler::testing::deployment(deployment)
}

fn trace(deployment: &str, platform: Platform) -> Trace {
    row(deployment).trace(platform)
}

fn dims(deployment: &str) -> Dims {
    if deployment == MINI {
        Dims::mini()
    } else {
        Dims::flagship()
    }
}

fn ranks(deployment: &str) -> u32 {
    row(deployment).deploy.tp
}

#[test]
fn the_hunyuan_image_3_rows_bake_every_case() {
    every_row_traces_on_every_platform_with_the_caches_and_seams_it_states();
    each_lane_the_facts_list_classifies_into_its_own_class();
    every_rope_turns_the_whole_head_as_two_equal_blocks_in_the_split_form();
    the_canvas_reads_a_bidirectional_masked_attention_over_the_frozen_prefix();
    the_mixture_is_a_renormalised_top_k_over_the_whole_bank_beside_a_shared_expert();
    both_fact_columns_state_what_the_trace_does();
    a_sharded_row_reduces_once_per_cut_projection();
}

fn every_row_traces_on_every_platform_with_the_caches_and_seams_it_states() {
    for deployment in ROWS {
        for platform in PLATFORMS {
            let plan = trace(deployment, platform);
            assert!(
                !plan.nodes.is_empty(),
                "{deployment} {platform:?}: an empty plan"
            );
            let d = dims(deployment);
            assert_eq!(
                plan.caches.len(),
                d.layers as usize,
                "{deployment} {platform:?}: one kv row a layer and no state slab"
            );
            let seams: BTreeMap<&str, usize> =
                plan.outputs.iter().fold(BTreeMap::new(), |mut acc, s| {
                    *acc.entry(s.name.as_str()).or_default() += 1;
                    acc
                });
            assert_eq!(
                seams.get("logits"),
                Some(&1),
                "{deployment}: the AR phases read logits"
            );
            assert_eq!(
                seams.get("hidden"),
                Some(&1),
                "{deployment}: the canvas reads its trunk rows back"
            );
            assert_eq!(
                seams.get("pixels"),
                Some(&2),
                "{deployment}: one pixels seam per image-head arm"
            );
            assert!(
                !seams.contains_key("velocity"),
                "{deployment}: the velocity is the `image.out` arm's PIXELS plane on the voxel axis"
            );
        }
    }
}

fn each_lane_the_facts_list_classifies_into_its_own_class() {
    for deployment in ROWS {
        let plan = trace(deployment, Platform::Cuda);
        let classes = poem::resolve_classes(&plan)
            .unwrap_or_else(|why| panic!("{deployment}: a merge does not resolve: {why:?}"));
        let mut seen: Vec<(String, usize)> = Vec::new();
        let lanes = [
            ("text", "text", 8),
            ("denoise", "denoise", 8),
            ("image.in", "image.in", 8),
            ("image.out", "image.out", 8),
        ];
        for (name, reading, rows) in lanes {
            // A denoise lane attends its canvas through the mask its inferlet
            // sends with it.
            let request = Request::new(rows, reading == "denoise").switched("reading", reading);
            let w = plan.facts.word(&request);
            let class = classes
                .class_of(w & classes.mask)
                .unwrap_or_else(|| panic!("{deployment}: `{name}` has no class"));
            seen.push((name.to_string(), class));
        }
        let distinct: BTreeSet<usize> = seen.iter().map(|(_, class)| *class).collect();
        assert_eq!(
            distinct.len(),
            seen.len(),
            "{deployment}: two readings share a class: {seen:?}"
        );
        assert_eq!(seen.len(), 4, "{deployment}: four readings");
        // Unified `Attn::Paged` classifies single-token AR decode under the
        // same `text` reading class (runtime regime split handles decode vs prefill).
        let decode_req = Request::new(1, false).switched("reading", "text");
        let decode_class = classes
            .class_of(plan.facts.word(&decode_req) & classes.mask)
            .unwrap_or_else(|| panic!("{deployment}: `encode/decode` has no class"));
        assert_eq!(
            decode_class, seen[0].1,
            "{deployment}: single-token AR decode shares the `text` class"
        );
    }
}

fn every_rope_turns_the_whole_head_as_two_equal_blocks_in_the_split_form() {
    for deployment in ROWS {
        let plan = trace(deployment, Platform::Cuda);
        let d = dims(deployment);
        let ropes: Vec<RopeRow> = plan
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                Operation::Elemwise(Elemwise::RopeAxes {
                    dims,
                    thetas,
                    form,
                    rotary_dim,
                    head_dim,
                    ..
                }) => Some((*dims, *thetas, *form, *rotary_dim, *head_dim)),
                _ => continue_none(),
            })
            .collect();
        assert_eq!(
            ropes.len(),
            2 * d.layers as usize,
            "{deployment}: q and k a layer"
        );
        let half = d.head_dim / 2;
        for rope in &ropes {
            assert_eq!(
                *rope,
                (
                    [half, half, 0, 0],
                    [model::ROPE_THETA; 4],
                    RopeForm::Split,
                    d.head_dim,
                    d.head_dim
                ),
                "{deployment}"
            );
        }
        assert_eq!(d.rope_dims(), [half, half, 0, 0], "{deployment}");
        let scale = model::rope_x_scale(d.head_dim);
        assert!(
            scale < 1.0 && scale > 0.5,
            "{deployment}: the x scale is theta^(-2/d), got {scale}"
        );
        let neox = plan.nodes.iter().any(|node| {
            matches!(
                &node.op,
                Operation::Elemwise(Elemwise::Rope {
                    k: Some(_),
                    turn: poem_ir::Turn::Full { .. },
                    ..
                }) | Operation::Elemwise(Elemwise::Rope {
                    k: Some(_),
                    turn: poem_ir::Turn::Partial { .. },
                    ..
                })
            )
        });
        assert!(
            !neox,
            "{deployment}: this family turns through `rope_axes` alone"
        );
    }
}

fn continue_none<T>() -> Option<T> {
    None
}

fn the_canvas_reads_a_bidirectional_masked_attention_over_the_frozen_prefix() {
    for deployment in ROWS {
        let plan = trace(deployment, Platform::Cuda);
        let d = dims(deployment);
        let (mut masked, mut causal_ar, mut appends) = (0usize, 0usize, 0usize);
        for node in &plan.nodes {
            match &node.op {
                Operation::Attn(Attn::Paged {
                    causal,
                    head_dim,
                    sm_scale,
                    mask: Some(_),
                    selection: None,
                    bias: None,
                    lse: None,
                    ..
                }) => {
                    masked += 1;
                    assert!(
                        !causal,
                        "{deployment}: the canvas lifts the causal bound; its mask carries the shape"
                    );
                    assert_eq!(*head_dim, d.head_dim);
                    assert!((sm_scale - d.sm_scale()).abs() < 1e-7);
                }
                Operation::Attn(Attn::Paged {
                    mask: None,
                    selection: None,
                    bias: None,
                    lse: None,
                    ..
                }) => causal_ar += 1,
                Operation::Attn(Attn::KvAppend { .. }) => appends += 1,
                _ => {}
            }
        }
        let layers = d.layers as usize;
        assert_eq!(masked, layers, "{deployment}: one masked read a layer");
        assert_eq!(
            causal_ar, layers,
            "{deployment}: one causal AR paged arm a layer"
        );
        assert_eq!(
            appends, layers,
            "{deployment}: one kv append a layer, arm-blind"
        );
    }
}

fn the_mixture_is_a_renormalised_top_k_over_the_whole_bank_beside_a_shared_expert() {
    for deployment in ROWS {
        let plan = trace(deployment, Platform::Cuda);
        let d = dims(deployment);
        let mut routers = 0usize;
        let mut selects = 0usize;
        let mut quant = 0usize;
        for node in &plan.nodes {
            match &node.op {
                Operation::Linear(Linear::MoeRoute {
                    experts,
                    top_k,
                    scale: None,
                    score: poem_ir::RouteScore::Softmax,
                    ..
                }) => {
                    routers += 1;
                    assert_eq!((*experts, *top_k), (d.experts, d.top_k), "{deployment}");
                }
                Operation::Linear(Linear::IndexedMatmul {
                    bias: None,
                    quantized: false,
                    quant: None,
                    ..
                }) => selects += 1,
                Operation::Linear(Linear::IndexedMatmul {
                    bias: None,
                    quantized: true,
                    quant: None,
                    ..
                }) => {
                    selects += 1;
                    quant += 1;
                }
                _ => {}
            }
        }
        assert_eq!(
            routers, d.layers as usize,
            "{deployment}: one router a layer"
        );
        assert_eq!(
            selects,
            2 * d.layers as usize,
            "{deployment}: gate_up and down"
        );
        let quantized =
            (row(deployment).deploy.weights.iter()).any(|w| w.dtype != poem::Dtype::Bf16);
        assert_eq!(
            quant > 0,
            quantized,
            "{deployment}: the routed banks are quantized on the flagship rows alone"
        );
        let swiglus = (0..plan.nodes.len())
            .filter(|&i| {
                matches!(
                    poem_ir::decode_glu_prefix(&plan.nodes[i..], &plan.values),
                    Some((
                        _,
                        poem_ir::GluMatch {
                            packed: Some(_),
                            gate: None,
                            weights: None,
                            limit: None,
                            act: poem_ir::GluAct::Swiglu,
                            ..
                        }
                    ))
                )
            })
            .count();
        assert_eq!(
            swiglus,
            2 * d.layers as usize,
            "{deployment}: routed and shared"
        );
    }
}

fn both_fact_columns_state_what_the_trace_does() {
    for deployment in ROWS {
        let catalog = row(deployment);
        let facts: serde_json::Value = serde_json::from_str(&catalog.meta()).expect("meta is JSON");
        let names = catalog
            .trace(Platform::Cuda)
            .facts
            .declared("reading")
            .map(|s| s.values.clone());
        assert_eq!(
            names,
            Some(
                ["text", "denoise", "image.in", "image.out", "schedule"]
                    .map(String::from)
                    .to_vec()
            ),
            "{deployment}"
        );
        assert_eq!(
            (
                int(&facts, "latent.channels"),
                int(&facts, "latent.spatial_compression"),
                int(&facts, "latent.temporal_compression")
            ),
            (
                i64::from(model::LATENT_CHANNELS),
                i64::from(model::SPATIAL_COMPRESSION),
                1
            )
        );
        // The program runs its flow schedule as its `schedule` reading, its
        // sigmas shifted by the constants its entry binds, and states none
        // as a fact.
        assert!(facts.get("schedule").is_none(), "{deployment}");
        let entry = if deployment == MINI {
            "hunyuanimage3_mini.poem"
        } else {
            "hunyuanimage3_80b_a13b.poem"
        };
        assert_eq!(
            stated(entry, "flow_shift"),
            f64::from(model::FLOW_SHIFT),
            "{entry}"
        );
        assert_eq!(
            stated(entry, "train_steps"),
            f64::from(model::TRAIN_STEPS),
            "{entry}"
        );
    }
}

/// The number `entry` binds `key` to (`key = 3.0,`).
fn stated(entry: &str, key: &str) -> f64 {
    let path = poem_compiler::catalog::models_dir().join(entry);
    let text = std::fs::read_to_string(&path).expect("the entry reads");
    (text.lines())
        .find_map(|line| {
            let (k, v) = line.trim().split_once('=')?;
            (k.trim() == key)
                .then(|| v.trim().trim_end_matches(','))?
                .parse()
                .ok()
        })
        .unwrap_or_else(|| panic!("{entry} binds no `{key}`"))
}

/// The timestep embedders, each a two-layer mlp the ranks cut.
const TIMESTEP_EMBEDDERS: usize = 3;

fn a_sharded_row_reduces_once_per_cut_projection() {
    for deployment in [TP1, TP4] {
        let plan = trace(deployment, Platform::Cuda);
        let d = dims(deployment);
        let reduces = plan
            .nodes
            .iter()
            .filter(|node| matches!(&node.op, Operation::Collective(_)))
            .count();
        // A layer's attention and mlp, the three timestep embedders' mlps,
        // each reduced once, and the vocab-split head's logits gathered.
        let want = if ranks(deployment) > 1 {
            2 * d.layers as usize + TIMESTEP_EMBEDDERS + 1
        } else {
            0
        };
        assert_eq!(
            reduces, want,
            "{deployment}: one collective per cut projection, and the logits"
        );
    }
}

/// The whole number `meta` (a model's meta) states at `name`, a dotted path.
fn int(meta: &serde_json::Value, name: &str) -> i64 {
    let v = meta
        .pointer(&format!("/{}", name.replace('.', "/")))
        .and_then(serde_json::Value::as_i64)
        .unwrap_or_else(|| panic!("`{name}` is no stated whole number: {meta}"));
    v
}
