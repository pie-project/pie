use std::collections::{BTreeMap, BTreeSet};

use crate::z_image_dims::{self as model, Dims};
use poem::{
    Attn, Def, Dim, Dtype, Elemwise, Gather, GeomKind, InputAxis, Operation, Platform, Request,
    RopeForm, RuntimeInput, Selection, Trace, Ty, ValueId,
};
use poem_ir::Conv;

type RopeRow = ([u32; 4], [f32; 4], RopeForm, u32, u32);

const TURBO: &str = "z_image_turbo-bf16-kv-bf16";
const MINI: &str = "z_image_mini-bf16-kv-bf16";
const ROWS: [&str; 2] = [TURBO, MINI];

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
    if deployment == TURBO {
        Dims::turbo()
    } else {
        Dims::mini()
    }
}

/// Every (reading, stream) a lane of `deployment` may take; `None` is the default stream.
fn lanes(deployment: &str) -> Vec<(&'static str, Option<&'static str>)> {
    let mut lanes = vec![("denoise", Some("latents")), ("denoise", Some("context"))];
    if deployment == TURBO {
        lanes.extend([("text", None), ("vae.decode", None), ("vae.encode", None)]);
    }
    lanes
}

fn word(plan: &Trace, reading: &str, stream: Option<&str>) -> u64 {
    let mut request = Request::new(4, false).switched("reading", reading);
    if let Some(stream) = stream {
        request = request.switched("stream", stream);
    }
    plan.facts.word(&request)
}

#[test]
fn the_z_image_rows_bake_every_case() {
    every_row_traces_on_every_platform_with_the_caches_and_readouts_it_states();
    the_readings_state_their_readouts_and_the_sinusoid();
    every_declared_lane_classifies_into_its_own_class_where_every_merge_resolves();
    the_refiners_attend_within_a_lane_and_the_trunk_within_the_group();
    the_dit_turns_three_interleaved_axes_and_the_encoder_the_whole_neox_head();
    the_modulation_is_a_per_lane_f32_scale_over_a_bf16_trunk();
    the_generative_facts_state_the_readings_the_schedule_and_the_latent_space();
    the_latent_is_patched_in_the_graph_and_the_positions_follow_the_caption();
}

fn the_latent_is_patched_in_the_graph_and_the_positions_follow_the_caption() {
    let patch = [1, model::PATCH, model::PATCH];
    for deployment in ROWS {
        let plan = trace(deployment, Platform::Cuda);
        let count = |f: &dyn Fn(&Operation) -> bool| plan.nodes.iter().filter(|n| f(&n.op)).count();
        assert_eq!(
            count(&|op| matches!(op, Operation::Conv(Conv::Patchify { p, .. }) if *p == patch)),
            1,
            "{deployment}: the voxel latent patches in the graph"
        );
        assert_eq!(
            count(&|op| matches!(op, Operation::Conv(Conv::Unpatchify { p, .. }) if *p == patch)),
            1,
            "{deployment}: the velocity reads out in the latent's voxels"
        );
        let cells: Vec<u32> = plan
            .nodes
            .iter()
            .filter_map(|n| match &n.op {
                Operation::Conv(Conv::Cells { axis, .. }) => Some(*axis),
                _ => None,
            })
            .collect();
        assert_eq!(
            cells,
            vec![0, 0],
            "{deployment}: a caption row runs down time: the context's and the image's"
        );
        assert_eq!(
            count(&|op| matches!(op, Operation::Gather(Gather::GroupRows { .. }))),
            1,
            "{deployment}: the image follows its group's caption rows"
        );
        for name in ["context", "latents"] {
            let input = plan
                .inputs
                .iter()
                .find(|i| i.name == name)
                .unwrap_or_else(|| panic!("{deployment}: no `{name}` input"));
            assert_eq!(
                input.rows,
                Some(poem_ir::RowCount::Multiple(32)),
                "{deployment}: `{name}`'s lane is padded to a multiple of 32 rows, as the reference pads"
            );
        }
        let length = plan
            .inputs
            .iter()
            .position(|i| i.name == "length")
            .expect("a length input");
        assert!(
            plan.values.iter().any(|v| matches!(v.def,
                Def::Input(RuntimeInput::Guest { id, axis: InputAxis::Lane, width: 1, .. })
                    if id as usize == length)),
            "{deployment}: a padded lane states its own rows, one value a lane"
        );
        let latents = plan
            .inputs
            .iter()
            .position(|i| i.name == "latents")
            .expect("a latents input");
        assert!(
            plan.values.iter().any(|v| matches!(v.def,
                Def::Input(RuntimeInput::Guest { id, axis: InputAxis::Voxel, width, .. })
                    if id as usize == latents && width == model::CHANNELS)),
            "{deployment}: the latent is VAE-native, one voxel of {} channels",
            model::CHANNELS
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
                shape: vec![Dim::Voxels, Dim::Const(u64::from(model::CHANNELS))],
                dtype: Dtype::Bf16,
            },
            "{deployment}"
        );
        assert_eq!(
            plan.facts.declared("positions").map(|s| s.values.clone()),
            Some(vec!["computed".to_string(), "given".to_string()])
        );

        let budgets = poem_compiler::Budgets::of(poem_compiler::Budget::new(4, 256)).with_voxels(
            poem_compiler::VoxelLadder {
                max_voxels: 1024,
                buckets: vec![256, 1024],
                max_clips: 4,
            },
        );
        let compiled =
            poem_compiler::compile_axes(&plan, &budgets, &poem_compiler::DeviceProfile::default())
                .unwrap_or_else(|why| panic!("{deployment} bakes: {why}"));
        assert!(
            compiled.units.contains(&poem_compiler::RowAxis::Voxels)
                && compiled.units.contains(&poem_compiler::RowAxis::Tokens),
            "{deployment}: {:?}",
            compiled.units
        );
        assert!(compiled.arena.clashes(&compiled.concurrency).is_empty());
    }
}

fn every_row_traces_on_every_platform_with_the_caches_and_readouts_it_states() {
    for deployment in ROWS {
        for platform in PLATFORMS {
            let plan = trace(deployment, platform);
            assert!(
                !plan.nodes.is_empty(),
                "{deployment} {platform:?}: an empty plan"
            );
            let want = if deployment == TURBO {
                model::TE_LAYERS as usize
            } else {
                0
            };
            assert_eq!(
                plan.caches.len(),
                want,
                "{deployment} {platform:?}: the encoder's kv rows, and nothing else, are held"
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
            assert_eq!(
                seams.get("hidden"),
                (deployment == TURBO).then_some(&1),
                "{deployment}: the encoder's `hidden` alone"
            );
            if deployment == TURBO {
                let hidden_outs: Vec<_> =
                    plan.outputs.iter().filter(|s| s.name == "hidden").collect();
                assert_eq!(
                    hidden_outs.len(),
                    1,
                    "the encoder emits one `hidden` tap output"
                );
            }
        }
    }
}

fn the_readings_state_their_readouts_and_the_sinusoid() {
    for deployment in ROWS {
        let plan = trace(deployment, Platform::Cuda);
        let sinusoids: Vec<(u32, f32, bool, f32)> = (0..plan.nodes.len())
            .filter_map(|i| {
                poem_ir::decode_sinusoid_prefix(&plan.nodes[i..])
                    .map(|(_, m)| (m.dim, m.max_period, m.flip_sin_cos, m.scale))
            })
            .collect();
        assert_eq!(
            sinusoids,
            vec![(
                model::T_FREQ_DIM,
                model::T_MAX_PERIOD,
                model::T_FLIP_SIN_COS,
                1.0
            )]
        );
    }
}

fn every_declared_lane_classifies_into_its_own_class_where_every_merge_resolves() {
    for deployment in ROWS {
        let plan = trace(deployment, Platform::Cuda);
        let classes = poem::resolve_classes(&plan).expect("every merge resolves");
        let _catalog = row(deployment);
        let mut seen: Vec<((&str, Option<&str>), usize)> = Vec::new();
        for (name, stream) in lanes(deployment) {
            let word = word(&plan, name, stream);
            let class = classes
                .class_of(word & classes.mask)
                .unwrap_or_else(|| panic!("{deployment}: a {name}/{stream:?} lane has no class"));
            seen.push(((name, stream), class));
        }
        let distinct: BTreeSet<usize> = seen.iter().map(|(_, class)| *class).collect();
        assert_eq!(
            distinct.len(),
            seen.len(),
            "{deployment}: two lanes share a class: {seen:?}"
        );
    }
}

fn the_refiners_attend_within_a_lane_and_the_trunk_within_the_group() {
    for deployment in ROWS {
        let plan = trace(deployment, Platform::Cuda);
        let d = dims(deployment);
        let selection_of = |id: ValueId| match &plan.values[id.0 as usize].def {
            Def::Input(RuntimeInput::Geometry { kind }) => match kind {
                GeomKind::GroupIndptr { select } => ("group", *select),
                GeomKind::LaneIndptr { select } => ("lane", *select),
                other => panic!("{deployment}: a ragged CSR that is no indptr: {other:?}"),
            },
            other => panic!("{deployment}: a ragged CSR that is not a geometry input: {other:?}"),
        };
        let ragged: Vec<(&str, Selection, u32)> = plan
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                Operation::Attn(Attn::Ragged {
                    q_indptr,
                    kv_indptr,
                    head_dim,
                    ..
                }) => {
                    assert_eq!(
                        q_indptr, kv_indptr,
                        "{deployment}: self-attention pairs one CSR"
                    );
                    let (kind, select) = selection_of(*q_indptr);
                    Some((kind, select, *head_dim))
                }
                _ => None,
            })
            .collect();
        let refiners = 2 * d.refiner_layers as usize;
        assert_eq!(
            ragged.len(),
            refiners + d.joint_layers as usize,
            "{deployment}"
        );
        assert!(ragged.iter().all(|(_, _, hd)| *hd == d.head_dim));
        let lane_reads = ragged.iter().filter(|(kind, _, _)| *kind == "lane").count();
        let group_reads = ragged
            .iter()
            .filter(|(kind, _, _)| *kind == "group")
            .count();
        assert_eq!(
            (lane_reads, group_reads),
            (refiners, d.joint_layers as usize),
            "{deployment}"
        );

        let (text, denoise) = ("text", "denoise");
        let (_, joint, _) = ragged.iter().find(|(kind, _, _)| *kind == "group").unwrap();
        assert!(joint.holds(word(&plan, denoise, Some("latents"))));
        assert!(joint.holds(word(&plan, denoise, Some("context"))));
        if deployment == TURBO {
            assert!(!joint.holds(word(&plan, text, None)));
        }
        let mut lane_selects: Vec<Selection> = Vec::new();
        for (_, select, _) in ragged.iter().filter(|(kind, _, _)| *kind == "lane") {
            if !lane_selects.contains(select) {
                lane_selects.push(*select);
            }
        }
        assert_eq!(
            lane_selects.len(),
            2,
            "{deployment}: two refiner selections"
        );
        assert!(lane_selects.iter().any(|s| {
            s.holds(word(&plan, denoise, Some("context")))
                && !s.holds(word(&plan, denoise, Some("latents")))
        }));
        assert!(lane_selects.iter().any(|s| {
            s.holds(word(&plan, denoise, Some("latents")))
                && !s.holds(word(&plan, denoise, Some("context")))
        }));

        let prefills = plan
            .nodes
            .iter()
            .filter(|node| {
                matches!(
                    &node.op,
                    Operation::Attn(Attn::Paged {
                        mask: None,
                        selection: None,
                        bias: None,
                        lse: None,
                        ..
                    })
                )
            })
            .count();
        let want = if deployment == TURBO {
            model::TE_LAYERS as usize
        } else {
            0
        };
        assert_eq!(prefills, want);
    }
}

fn the_dit_turns_three_interleaved_axes_and_the_encoder_the_whole_neox_head() {
    for deployment in ROWS {
        let plan = trace(deployment, Platform::Cuda);
        let d = dims(deployment);
        let axis_ropes: Vec<RopeRow> = plan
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
        assert_eq!(
            axis_ropes.len(),
            2 * (2 * d.refiner_layers + d.joint_layers) as usize
        );
        for rope in &axis_ropes {
            assert_eq!(
                *rope,
                (
                    d.rope_dims,
                    [model::ROPE_THETA; 4],
                    RopeForm::Interleaved,
                    d.head_dim,
                    d.head_dim
                )
            );
        }
        let full: Vec<(u32, f32, bool)> = plan
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                Operation::Elemwise(Elemwise::Rope {
                    head_dim,
                    theta,
                    k: Some(_),
                    turn: poem_ir::Turn::Full { interleaved, .. },
                    ..
                }) => Some((*head_dim, *theta, *interleaved)),
                _ => None,
            })
            .collect();
        let want = if deployment == TURBO {
            vec![(model::TE_HEAD_DIM, model::TE_THETA, false); model::TE_LAYERS as usize]
        } else {
            vec![]
        };
        assert_eq!(full, want, "{deployment}");
    }
}

fn the_modulation_is_a_per_lane_f32_scale_over_a_bf16_trunk() {
    for deployment in ROWS {
        let plan = trace(deployment, Platform::Cuda);
        let d = dims(deployment);
        let ty = |id: ValueId| plan.values[id.0 as usize].ty.clone();
        let (mut lane_scales, mut row_pads) = (0usize, 0usize);
        let mut i = 0;
        while i < plan.nodes.len() {
            let matched = if let Some(
                [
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
                        op: Operation::Elemwise(Elemwise::Cast { x: mc, .. }),
                        ..
                    },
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
                    poem_ir::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                op: poem_ir::BinaryOp::Add,
                                ..
                            }),
                        ..
                    },
                    poem_ir::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                op: poem_ir::BinaryOp::Mul,
                                ..
                            }),
                        ..
                    },
                    poem_ir::Node {
                        op: Operation::Elemwise(Elemwise::Cast { .. }),
                        ..
                    },
                ],
            ) = plan.nodes.get(i..i + 7)
                && mc == mr
                && like == xf
                && *value == 1.0
            {
                Some((*x, *m, Some(*lanes), poem::ModulateForm::Scale, 7usize))
            } else if let Some(
                [
                    poem_ir::Node {
                        op: Operation::Elemwise(Elemwise::Cast { x, y: xf }),
                        ..
                    },
                    poem_ir::Node {
                        op: Operation::Gather(poem_ir::Gather::SplitCols { x: m, .. }),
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
                ],
            ) = plan.nodes.get(i..i + 9)
                && like == xf
                && *value == 1.0
            {
                Some((*x, *m, None, poem::ModulateForm::ScaleShift, 9usize))
            } else {
                None
            };
            let Some((x, m, lane_of_row, form, step)) = matched else {
                i += 1;
                continue;
            };
            i += step;
            assert_eq!(
                ty(x),
                Ty::Tensor {
                    shape: vec![Dim::Tokens, Dim::Const(u64::from(d.dim))],
                    dtype: Dtype::Bf16,
                }
            );
            match lane_of_row {
                Some(lanes) => {
                    lane_scales += 1;
                    assert_eq!(form, poem::ModulateForm::Scale);
                    assert_eq!(
                        ty(m),
                        Ty::Tensor {
                            shape: vec![Dim::Lanes, Dim::Const(u64::from(d.dim))],
                            dtype: Dtype::F32,
                        }
                    );
                    assert_eq!(
                        plan.values[lanes.0 as usize].def,
                        Def::Input(RuntimeInput::Geometry {
                            kind: GeomKind::RequestOfToken
                        })
                    );
                }
                None => {
                    row_pads += 1;
                    assert_eq!(form, poem::ModulateForm::ScaleShift);
                    assert_eq!(
                        ty(m),
                        Ty::Tensor {
                            shape: vec![Dim::Tokens, Dim::Const(u64::from(2 * d.dim))],
                            dtype: Dtype::F32,
                        },
                        "{deployment}: the pad flag projects per row, in f32"
                    );
                }
            }
        }
        let modulated = (d.refiner_layers + d.joint_layers) as usize;
        assert_eq!(
            (lane_scales, row_pads),
            (2 * modulated + 1, 2),
            "{deployment}: the caption and the image each turn their pad rows into their pad token"
        );

        let mut folds = 0usize;
        for w in plan.nodes.windows(7) {
            if let Some(m) = poem_ir::decode_gated_residual_add(w) {
                assert_eq!(
                    plan.values[m.y.0 as usize].ty, plan.values[m.y_out.0 as usize].ty,
                    "a gated fold preserves its residual's type"
                );
                folds += 1;
            }
        }
        assert_eq!(folds, 2 * modulated, "{deployment}");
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

fn the_generative_facts_state_the_readings_the_schedule_and_the_latent_space() {
    for deployment in ROWS {
        let facts: serde_json::Value =
            serde_json::from_str(&row(deployment).meta()).expect("meta is JSON");
        let names = trace(deployment, Platform::Cuda)
            .facts
            .declared("reading")
            .map(|s| s.values.clone())
            .unwrap_or_default();
        let want: Vec<&str> = if deployment == TURBO {
            vec!["text", "denoise", "vae.decode", "vae.encode", "schedule"]
        } else {
            vec!["denoise", "schedule"]
        };
        assert_eq!(names, want, "{deployment}");
        assert_eq!(int(&facts, "latent.channels"), i64::from(model::CHANNELS));
        assert_eq!(
            int(&facts, "latent.spatial_compression"),
            i64::from(model::SPATIAL_COMPRESSION)
        );
        // The program runs its flow schedule as its `schedule` reading, the
        // release's eight sigmas taken at the shift its entry binds, and
        // states none as a fact.
        assert!(facts.get("schedule").is_none(), "{deployment}");
        let entry = if deployment == TURBO {
            "z_image_turbo.poem"
        } else {
            "z_image_mini.poem"
        };
        let shift = stated(entry, "shift");
        assert_eq!(
            (shift, stated(entry, "train_steps")),
            (3.0, 1000.0),
            "{entry}"
        );
        let want = [
            1.0,
            0.954_545_4,
            0.9,
            0.833_333_3,
            0.75,
            0.642_857_1,
            0.5,
            0.3,
        ];
        let pinned = (0..8).map(|i| {
            let sigma = 1.0 - f64::from(i) / 8.0;
            shift * sigma / (1.0 + (shift - 1.0) * sigma)
        });
        for (got, want) in pinned.zip(want) {
            assert!(
                (got - want).abs() < 1e-6,
                "{deployment}: sigma {got} is not {want}"
            );
        }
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
