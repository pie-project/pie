use std::collections::{BTreeMap, BTreeSet};

use crate::wan_2_dims::{self as model, Dims};
use poem::{
    Attn, CacheRow, Def, Dim, Dtype, Elemwise, GeomKind, Operation, Platform, RaggedMask, Request,
    RopeForm, RuntimeInput, Selection, Trace, Ty, ValueId,
};
use poem_ir::{Conv, InputAxis};

type RopeRow = ([u32; 4], [f32; 4], RopeForm, u32, u32);

const TI2V: &str = "wan22_ti2v_5b-bf16-kv-bf16";
const D128: &str = "wan22_mini_d128-bf16-kv-bf16";
const NANO: &str = "wan22_mini_nano-bf16-kv-bf16";
const ROWS: [&str; 3] = [TI2V, D128, NANO];

const PLATFORMS: [Platform; 4] = [
    Platform::Cuda,
    Platform::Metal,
    Platform::Wgpu,
    Platform::Vulkan,
];

fn row(deployment: &str) -> &'static poem_compiler::catalog::Deployment {
    poem_compiler::catalog::deployment(deployment).unwrap_or_else(|| {
        let names: Vec<&str> = poem_compiler::catalog::deployments()
            .map(|row| row.name.as_str())
            .collect();
        panic!("this build ships no `{deployment}`; rows are {names:#?}")
    })
}

fn trace(deployment: &str, platform: Platform) -> Trace {
    row(deployment).trace(platform)
}

fn dims(deployment: &str) -> Dims {
    match deployment {
        TI2V => Dims::ti2v_5b(),
        D128 => Dims::mini_d128(),
        NANO => Dims::mini_nano(),
        other => panic!("no dims for `{other}`"),
    }
}

fn is_flagship(deployment: &str) -> bool {
    deployment == TI2V
}

fn word(plan: &Trace, reading: &str, stream: Option<&str>) -> u64 {
    fresh_word(plan, reading, stream, false)
}

fn fresh_word(plan: &Trace, reading: &str, stream: Option<&str>, fresh: bool) -> u64 {
    let mut request = Request::new(4, false)
        .starting(fresh)
        .switched("reading", reading);
    if let Some(stream) = stream {
        request = request.switched("stream", stream);
    }
    plan.facts.word(&request)
}

fn readings(plan: &Trace) -> Vec<String> {
    plan.facts
        .declared("reading")
        .map(|s| s.values.clone())
        .unwrap_or_default()
}

#[test]
fn the_wan_2_rows_bake_every_case() {
    every_row_traces_on_every_platform_with_the_caches_and_seams_it_states();
    each_reading_reads_out_what_its_facts_state();
    each_lane_the_facts_list_classifies_into_its_own_class();
    the_attentions_pair_as_the_architecture_says();
    every_rope_turns_the_rows_three_axis_split_of_the_whole_head_interleaved();
    the_generative_facts_state_the_readings_the_latent_and_the_schedule();
    the_modulation_is_a_per_lane_f32_pair_over_a_bf16_trunk();
    the_latent_is_patched_in_the_graph_and_the_positions_are_its_cells();
}

fn the_latent_is_patched_in_the_graph_and_the_positions_are_its_cells() {
    for deployment in ROWS {
        let plan = trace(deployment, Platform::Cuda);
        let d = dims(deployment);
        let patch = [1, 2, 2];
        let convs: Vec<&Conv> = plan
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                Operation::Conv(op) => Some(op),
                _ => None,
            })
            .collect();
        let count = |f: &dyn Fn(&Conv) -> bool| convs.iter().filter(|op| f(op)).count();
        assert_eq!(
            count(&|op| matches!(op, Conv::Patchify { p, .. } if *p == patch)),
            1,
            "{deployment}: the latent patched in"
        );
        assert_eq!(
            count(&|op| matches!(op, Conv::Unpatchify { p, .. } if *p == patch)),
            1,
            "{deployment}: the velocity unpatched out"
        );
        assert_eq!(
            count(&|op| matches!(op, Conv::Cells { axis: 0, .. })),
            1,
            "{deployment}: the video positions are the token grid's cells"
        );
        let velocity = plan
            .outputs
            .iter()
            .find(|s| s.name == "velocity")
            .expect("a velocity seam")
            .value;
        assert_eq!(
            plan.values[velocity.0 as usize].ty,
            Ty::Tensor {
                shape: vec![Dim::Voxels, Dim::Const(u64::from(d.in_channels))],
                dtype: Dtype::Bf16,
            },
            "{deployment}: the velocity reads out in the latent's own voxels"
        );
        assert_eq!(
            plan.facts.declared("positions").map(|s| s.values.clone()),
            Some(vec!["computed".to_string(), "given".to_string()])
        );
        if is_flagship(deployment) {
            continue;
        }
        let budgets = poem_compiler::Budgets::of(poem_compiler::Budget::new(4, 256)).with_voxels(
            poem_compiler::VoxelLadder {
                max_voxels: 1024,
                buckets: vec![256, 1024],
                max_clips: 4,
            },
        );
        let compiled =
            poem_compiler::compile_axes(&plan, &budgets, &poem_compiler::DeviceProfile::default())
                .unwrap_or_else(|why| {
                    panic!("{deployment}: the voxel-in, voxel-out denoiser bakes: {why:?}")
                });
        assert!(
            compiled.units.contains(&poem_compiler::RowAxis::Voxels)
                && compiled.units.contains(&poem_compiler::RowAxis::Tokens),
            "{deployment}: the latent's voxels and the tokens are two units: {:?}",
            compiled.units
        );
        assert!(compiled.arena.clashes(&compiled.concurrency).is_empty());
    }
}

fn every_row_traces_on_every_platform_with_the_caches_and_seams_it_states() {
    for deployment in ROWS {
        for platform in PLATFORMS {
            let plan = trace(deployment, platform);
            assert!(
                !plan.nodes.is_empty(),
                "{deployment} {platform:?}: an empty plan"
            );
            let states = plan
                .caches
                .iter()
                .filter(|row| matches!(row, CacheRow::State { .. }))
                .count();
            let kvs = plan.caches.len() - states;
            assert_eq!(kvs, 0, "{deployment} {platform:?}: no kv row anywhere");
            let want = if is_flagship(deployment) { 32 + 24 } else { 0 };
            assert_eq!(
                states, want,
                "{deployment} {platform:?}: one frame cache per causal conv of the VAE"
            );
            let seams: BTreeMap<&str, usize> =
                plan.outputs.iter().fold(BTreeMap::new(), |mut acc, s| {
                    *acc.entry(s.name.as_str()).or_default() += 1;
                    acc
                });
            assert_eq!(
                seams.get("velocity"),
                Some(&1),
                "{deployment}: one velocity"
            );
            assert!(
                !seams.contains_key("logits"),
                "{deployment}: a denoiser has no logits, and `out` was planted anyway"
            );
            if is_flagship(deployment) {
                assert_eq!(seams.get("hidden"), Some(&1), "{deployment}: one hidden");
                assert_eq!(
                    seams.get("pixels"),
                    Some(&4),
                    "{deployment}: the voxel-axis readout on all four VAE arms (decode and \
                     encode, each fresh and held)"
                );
            } else {
                for other in ["hidden", "pixels"] {
                    assert!(
                        !seams.contains_key(other),
                        "{deployment}: a miniature reads out its velocity alone, got {seams:?}"
                    );
                }
            }
        }
    }
}

fn each_reading_reads_out_what_its_facts_state() {
    for deployment in ROWS {
        let plan = trace(deployment, Platform::Cuda);
        let declared = readings(&plan);
        for name in ["vae.decode", "vae.encode"] {
            assert_eq!(
                declared.iter().any(|r| r == name),
                is_flagship(deployment),
                "{deployment}: a VAE row declares `{name}`"
            );
        }
        let voxels = plan
            .values
            .iter()
            .filter(|decl| {
                matches!(
                    decl.def,
                    Def::Input(RuntimeInput::Guest {
                        axis: InputAxis::Voxel,
                        ..
                    })
                )
            })
            .count();
        assert_eq!(
            voxels,
            if is_flagship(deployment) { 2 } else { 1 },
            "{deployment}: the latents the denoiser and the decoder read alike, and the pixels"
        );
    }
}

fn each_lane_the_facts_list_classifies_into_its_own_class() {
    for deployment in ROWS {
        let plan = trace(deployment, Platform::Cuda);
        let classes = poem::resolve_classes(&plan)
            .unwrap_or_else(|why| panic!("{deployment}: a merge does not resolve: {why:?}"));
        let mut lanes: Vec<(&str, Option<&str>, bool)> = vec![
            ("denoise", Some("latents"), false),
            ("denoise", Some("context"), false),
        ];
        if is_flagship(deployment) {
            lanes.push(("text", None, false));
            for vae in ["vae.decode", "vae.encode"] {
                lanes.push((vae, None, true));
                lanes.push((vae, None, false));
            }
        }
        type Lane<'a> = (&'a str, Option<&'a str>, bool);
        let mut seen: Vec<(Lane, usize)> = Vec::new();
        for (reading, stream, fresh) in lanes {
            let w = fresh_word(&plan, reading, stream, fresh);
            let class = classes.class_of(w & classes.mask).unwrap_or_else(|| {
                panic!("{deployment}: `{reading}`/{stream:?} (fresh {fresh}) has no class")
            });
            seen.push(((reading, stream, fresh), class));
        }
        let distinct: BTreeSet<usize> = seen.iter().map(|(_, class)| *class).collect();
        assert_eq!(
            distinct.len(),
            seen.len(),
            "{deployment}: two lanes share a class: {seen:?}"
        );
        let want = if is_flagship(deployment) { 7 } else { 2 };
        assert_eq!(seen.len(), want, "{deployment}: the lanes the facts list");
    }
}

fn the_attentions_pair_as_the_architecture_says() {
    for deployment in ROWS {
        let plan = trace(deployment, Platform::Cuda);
        let d = dims(deployment);
        let (text, denoise) = (is_flagship(deployment).then_some("text"), "denoise");
        let selection_of = |id: ValueId| -> (Selection, &'static str) {
            match &plan.values[id.0 as usize].def {
                Def::Input(RuntimeInput::Geometry {
                    kind: GeomKind::GroupIndptr { select },
                    ..
                }) => (*select, "group"),
                Def::Input(RuntimeInput::Geometry {
                    kind: GeomKind::LaneIndptr { select },
                    ..
                }) => (*select, "lane"),
                other => panic!("{deployment}: a ragged CSR that is not an indptr: {other:?}"),
            }
        };
        let video = word(&plan, denoise, Some("latents"));
        let context = word(&plan, denoise, Some("context"));
        let (mut self_paired, mut crossed, mut encoder) = (0usize, 0usize, 0usize);
        for node in &plan.nodes {
            let Operation::Attn(Attn::Ragged {
                q_indptr,
                kv_indptr,
                head_dim,
                sm_scale,
                mask,
                ..
            }) = &node.op
            else {
                continue;
            };
            match mask {
                RaggedMask::RelativeBias { max_len, .. } => {
                    encoder += 1;
                    assert_eq!(*head_dim, model::TE_HEAD_DIM);
                    assert_eq!(*sm_scale, 1.0, "T5 does not scale its logits");
                    assert_eq!(*max_len, model::TE_MAX_TOKENS);
                    let (select, kind) = selection_of(*q_indptr);
                    assert_eq!(kind, "lane", "the encoder attends its own lane");
                    assert_eq!(q_indptr, kv_indptr);
                    let text = text.expect("only the flagship has an encoder");
                    assert!(select.holds(word(&plan, text, None)));
                    assert!(!select.holds(video));
                }
                RaggedMask::GroupBlockDiagonal => {
                    assert_eq!(*head_dim, d.head_dim);
                    assert!((sm_scale - d.sm_scale()).abs() < 1e-7);
                    let (q_sel, q_kind) = selection_of(*q_indptr);
                    let (kv_sel, kv_kind) = selection_of(*kv_indptr);
                    assert_eq!((q_kind, kv_kind), ("group", "group"));
                    assert!(q_sel.holds(video) && !q_sel.holds(context));
                    if q_indptr == kv_indptr {
                        self_paired += 1;
                    } else {
                        crossed += 1;
                        assert!(kv_sel.holds(context) && !kv_sel.holds(video));
                        let spans = Selection::of(&node.guard).unwrap_or_else(|| {
                            panic!(
                                "{deployment}: a cross attention under a guard that is no selection: {:?}",
                                node.guard
                            )
                        });
                        assert!(spans.holds(video) && spans.holds(context));
                        if let Some(text) = text {
                            assert!(!spans.holds(word(&plan, text, None)));
                        }
                    }
                }
                other => panic!("{deployment}: an unexpected mask {other:?}"),
            }
        }
        assert_eq!(
            self_paired, d.layers as usize,
            "{deployment}: one self-attention per block"
        );
        assert_eq!(
            crossed, d.layers as usize,
            "{deployment}: one cross-attention per block"
        );
        assert_eq!(
            encoder,
            if is_flagship(deployment) {
                model::TE_LAYERS as usize
            } else {
                0
            },
            "{deployment}: one relative-bias attention per encoder layer"
        );
    }
}

fn every_rope_turns_the_rows_three_axis_split_of_the_whole_head_interleaved() {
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
                _ => None,
            })
            .collect();
        assert_eq!(ropes.len(), 2 * d.layers as usize, "{deployment}");
        let want_dims = match deployment {
            NANO => [8, 8, 8, 0],
            _ => [44, 42, 42, 0],
        };
        assert_eq!(d.rope_dims(), want_dims, "{deployment}");
        for rope in &ropes {
            assert_eq!(
                *rope,
                (
                    want_dims,
                    [model::ROPE_THETA; 4],
                    RopeForm::Interleaved,
                    d.head_dim,
                    d.head_dim
                ),
                "{deployment}"
            );
        }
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
        assert!(!neox, "{deployment}: umT5 has no rotary embedding");
    }
}

/// The whole number `meta` (a model's meta) states at `name`, a dotted path.
fn fact(meta: &serde_json::Value, name: &str) -> i64 {
    let v = meta
        .pointer(&format!("/{}", name.replace('.', "/")))
        .and_then(serde_json::Value::as_i64)
        .unwrap_or_else(|| panic!("`{name}` is no stated whole number: {meta}"));
    v
}

fn the_generative_facts_state_the_readings_the_latent_and_the_schedule() {
    for deployment in ROWS {
        let facts: serde_json::Value =
            serde_json::from_str(&row(deployment).meta()).expect("meta is JSON");
        let d = dims(deployment);
        let names = readings(&trace(deployment, Platform::Cuda));
        if is_flagship(deployment) {
            assert_eq!(
                names,
                vec!["text", "denoise", "vae.decode", "vae.encode", "schedule"]
            );
        } else {
            assert_eq!(names, vec!["denoise", "schedule"]);
        }
        assert_eq!(
            fact(&facts, "latent.channels"),
            i64::from(d.in_channels),
            "{deployment}"
        );
        assert_eq!(
            (
                fact(&facts, "latent.spatial_compression"),
                fact(&facts, "latent.temporal_compression")
            ),
            (16, 4)
        );
        // The program runs its flow schedule as its `schedule` reading,
        // shifted by the constant its entry binds, and states none as a fact.
        assert!(facts.get("schedule").is_none(), "{deployment}");
        let (stem, _) = deployment.split_once('-').expect("an entry's target");
        assert_eq!(
            stated(&format!("{stem}.poem"), "shift"),
            f64::from(model::SHIFT_TI2V),
            "{deployment}"
        );
    }
    let lib = std::fs::read_to_string(poem_compiler::catalog::models_dir().join("lib/wan2.poem"))
        .expect("the library reads");
    let schedule = format!("c.shift, {})", model::TRAIN_STEPS);
    assert!(
        lib.lines()
            .any(|line| line.contains("shifted_flow_sigmas(") && line.contains(&schedule)),
        "the schedule reading shifts the flow over {} steps",
        model::TRAIN_STEPS
    );
}

/// The number `entry` binds `key` to (`key = 5.0,`).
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

fn the_modulation_is_a_per_lane_f32_pair_over_a_bf16_trunk() {
    for deployment in ROWS {
        let plan = trace(deployment, Platform::Cuda);
        let d = dims(deployment);
        let ty = |id: ValueId| plan.values[id.0 as usize].ty.clone();
        let mut seen = 0usize;
        for w in plan.nodes.windows(10) {
            let [
                poem_ir::Node {
                    op:
                        Operation::Gather(poem_ir::Gather::Rows {
                            x: m,
                            rows: lanes,
                            y: mr,
                        }),
                    ..
                },
                poem_ir::Node {
                    op: Operation::Elemwise(Elemwise::Cast { x, y: xf }),
                    ..
                },
                poem_ir::Node {
                    op: Operation::Gather(poem_ir::Gather::SplitCols { x: sp, .. }),
                    ..
                },
                _,
                _,
                poem_ir::Node {
                    op:
                        Operation::Elemwise(Elemwise::Fill {
                            like,
                            value,
                            width: 1,
                            ..
                        }),
                    ..
                },
                _,
                _,
                _,
                poem_ir::Node {
                    op: Operation::Elemwise(Elemwise::Cast { .. }),
                    ..
                },
            ] = w
            else {
                continue;
            };
            if sp != mr || like != xf || *value != 1.0 {
                continue;
            }
            let lanes = *lanes;
            seen += 1;
            assert_eq!(
                ty(*x),
                Ty::Tensor {
                    shape: vec![Dim::Tokens, Dim::Const(u64::from(d.dim))],
                    dtype: Dtype::Bf16,
                },
                "{deployment}"
            );
            assert_eq!(
                ty(*m),
                Ty::Tensor {
                    shape: vec![Dim::Lanes, Dim::Const(u64::from(2 * d.dim))],
                    dtype: Dtype::F32,
                },
                "{deployment}"
            );
            assert_eq!(
                plan.values[lanes.0 as usize].def,
                Def::Input(RuntimeInput::Geometry {
                    kind: GeomKind::RequestOfToken
                }),
                "{deployment}: the broadcast is the fire's token→lane table"
            );
        }
        assert_eq!(seen, 2 * d.layers as usize + 1, "{deployment}");

        for w in plan.nodes.windows(7) {
            if let Some(m) = poem_ir::decode_gated_residual_add(w) {
                assert_eq!(
                    plan.values[m.y.0 as usize].ty, plan.values[m.y_out.0 as usize].ty,
                    "{deployment}: a gated fold preserves its residual's type"
                );
            }
        }
        let f32_tables = plan
            .values
            .iter()
            .filter(|decl| {
                matches!(decl.def, Def::Weight(_))
                    && matches!(&decl.ty, Ty::Tensor { dtype: Dtype::F32, shape } if shape.len() == 1)
            })
            .count();
        const VAE_CONV_BIASES: usize = 38 + 30;
        assert_eq!(
            f32_tables,
            d.layers as usize
                + 1
                + if is_flagship(deployment) {
                    VAE_CONV_BIASES
                } else {
                    0
                },
            "{deployment}: one f32 table per block, the head's, and the decoder's f32 conv biases"
        );
    }
}
