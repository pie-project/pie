use std::collections::{BTreeMap, BTreeSet};

use poem::{
    Attn, Def, Dim, Dtype, Elemwise, Operation, Platform, RaggedMask, Request, RopeForm,
    RuntimeInput, Trace, Ty,
};
use poem_ir::InputAxis;

use crate::minimax_h3_dims::{self as model, Dims};

const FLAGSHIP: &str = "minimax_h3_fl2va-bf16-kv-bf16";
const MINI: &str = "minimax_h3_mini-bf16-kv-bf16";
const ROWS: [&str; 2] = [FLAGSHIP, MINI];
const IMAGE: &str = "minimax_h3_image-bf16-kv-bf16";
const IMAGE_MINI: &str = "minimax_h3_image_mini-bf16-kv-bf16";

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
    match deployment {
        FLAGSHIP => Dims::h3(),
        MINI => Dims::mini(),
        other => panic!("no dims for `{other}`"),
    }
}

fn is_flagship(deployment: &str) -> bool {
    deployment == FLAGSHIP
}

fn seams(plan: &Trace) -> BTreeMap<&str, usize> {
    plan.outputs.iter().fold(BTreeMap::new(), |mut acc, s| {
        *acc.entry(s.name.as_str()).or_default() += 1;
        acc
    })
}

#[test]
fn the_minimax_h3_rows_bake_every_case() {
    the_video_and_reference_latents_are_patched_in_the_graph();
    every_row_traces_on_every_platform_with_the_encoder_it_declares();
    the_outputs_are_float_readouts_and_never_logits();
    every_lane_the_facts_list_lands_in_a_class_where_the_merges_resolve();
    one_joint_read_per_block_and_one_lane_read_per_refiner();
    the_trunk_turns_three_neox_axes_and_the_refiner_turns_nothing();
    the_modality_gather_is_three_weight_blocks_and_one_column_slice();
    the_sharded_worlds_trace_and_bake();
    the_generative_facts_state_the_readings_the_latent_and_two_shifts();
    the_modulation_is_a_lane_vector_and_every_gated_fold_folds_its_residual();
    the_gather_merges_four_lane_shaped_arms_back_onto_the_reading();
    the_positions_are_computed_in_the_graph_unless_given();
    the_schedule_reading_reads_out_each_stream_s_grid();
}

fn the_positions_are_computed_in_the_graph_unless_given() {
    for deployment in ROWS {
        let plan = trace(deployment, Platform::Cuda);
        let count = |f: &dyn Fn(&Operation) -> bool| plan.nodes.iter().filter(|n| f(&n.op)).count();
        assert_eq!(
            count(&|op| matches!(op, Operation::Conv(poem_ir::Conv::Cells { axis: 0, .. }))),
            2,
            "`{deployment}`: every row's cell, and the video lane's own for its peers"
        );
        assert_eq!(
            count(&|op| matches!(op, Operation::Gather(poem_ir::Gather::GroupFirst { .. }))),
            1,
            "`{deployment}`: the audio pins to its group's video grid"
        );
        assert_eq!(
            count(&|op| matches!(op, Operation::Gather(poem_ir::Gather::GroupRows { .. }))),
            2,
            "`{deployment}`: the text prefix and the audio ticks, read off the group"
        );
        assert_eq!(
            plan.facts
                .declared("positions")
                .map(|s| s.values.clone())
                .unwrap_or_default(),
            vec!["computed", "given"],
            "`{deployment}`: positions are computed unless a lane gives them"
        );
        let positions = plan
            .inputs
            .iter()
            .position(|i| i.name == "positions")
            .expect("a positions input");
        assert!(
            plan.values.iter().any(|v| matches!(v.def,
                Def::Input(RuntimeInput::Guest { id, axis: InputAxis::Row, width, .. })
                    if id as usize == positions && width == 3)),
            "`{deployment}`: a `given` lane reads (t, h, w) a row"
        );
    }
}

fn every_row_traces_on_every_platform_with_the_encoder_it_declares() {
    for platform in PLATFORMS {
        for deployment in ROWS {
            let plan = trace(deployment, platform);
            assert!(
                !plan.nodes.is_empty(),
                "{platform:?}: `{deployment}` traced no node"
            );
            let kv_rows = plan.caches.len();
            let wanted = if is_flagship(deployment) {
                model::TE_LAYERS as usize
            } else {
                0
            };
            assert_eq!(
                kv_rows, wanted,
                "{platform:?} `{deployment}`: one kv row per encoder layer the plan runs"
            );
        }
    }
}

fn the_outputs_are_float_readouts_and_never_logits() {
    for deployment in ROWS {
        let plan = trace(deployment, Platform::Cuda);
        let found = seams(&plan);
        assert!(
            !found.contains_key("logits"),
            "`{deployment}`: no reading of this family has logits, and it planted `{}`",
            "logits"
        );
        assert_eq!(
            found.get("velocity"),
            Some(&1),
            "`{deployment}`: one velocity planting (the video head); found {found:?}"
        );
        assert_eq!(
            found.get("hidden"),
            is_flagship(deployment).then_some(&1),
            "`{deployment}`: hidden plantings; found {found:?}"
        );
        assert_eq!(
            found.get("audio.velocity"),
            Some(&1),
            "`{deployment}`: the audio head's velocity; found {found:?}"
        );
    }
}

fn lanes(deployment: &str) -> Vec<(&'static str, &'static str)> {
    let mut lanes = Vec::new();
    if is_flagship(deployment) {
        lanes.push(("text", "context"));
    }
    for stream in ["context", "latents", "audio", "reference"] {
        lanes.push(("denoise", stream));
    }
    lanes
}

fn every_lane_the_facts_list_lands_in_a_class_where_the_merges_resolve() {
    for deployment in ROWS {
        let plan = trace(deployment, Platform::Cuda);
        let classes = poem::resolve_classes(&plan).expect("every merge resolves");
        let _catalog = row(deployment);
        let mut seen: Vec<((&str, &str), usize)> = Vec::new();
        for (name, stream) in lanes(deployment) {
            let request = Request::new(4, false)
                .switched("stream", stream)
                .switched("reading", name);
            let word = plan.facts.word(&request);
            let class = classes
                .class_of(word & classes.mask)
                .unwrap_or_else(|| panic!("`{deployment}`: a {name}/{stream:?} lane has no class"));
            seen.push(((name, stream), class));
        }
        let distinct: BTreeSet<usize> = seen.iter().map(|(_, class)| *class).collect();
        assert_eq!(
            distinct.len(),
            seen.len(),
            "`{deployment}`: two lanes share a class: {seen:?}"
        );
    }
}

fn ragged(plan: &Trace) -> Vec<RaggedMask> {
    plan.nodes
        .iter()
        .filter_map(|node| match &node.op {
            Operation::Attn(Attn::Ragged { mask, .. }) => Some(*mask),
            _ => None,
        })
        .collect()
}

fn one_joint_read_per_block_and_one_lane_read_per_refiner() {
    for deployment in ROWS {
        let d = dims(deployment);
        let plan = trace(deployment, Platform::Cuda);
        let reads = ragged(&plan);
        let joint = reads
            .iter()
            .filter(|mask| matches!(mask, RaggedMask::GroupBlockDiagonal))
            .count();
        let lane = reads
            .iter()
            .filter(|mask| matches!(mask, RaggedMask::None))
            .count();
        assert_eq!(
            joint, d.blocks as usize,
            "`{deployment}`: one joint attention per trunk block"
        );
        assert_eq!(
            lane, d.refiners as usize,
            "`{deployment}`: one lane-local attention per refiner block"
        );
        let prefill = plan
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
        assert_eq!(
            prefill,
            if is_flagship(deployment) {
                model::TE_LAYERS as usize
            } else {
                0
            },
            "`{deployment}`: the encoder's paged prefill, one per layer it runs"
        );
    }
}

fn the_trunk_turns_three_neox_axes_and_the_refiner_turns_nothing() {
    for deployment in ROWS {
        let d = dims(deployment);
        let plan = trace(deployment, Platform::Cuda);
        let mut turns = 0usize;
        for node in &plan.nodes {
            let Operation::Elemwise(Elemwise::RopeAxes {
                dims,
                thetas,
                form,
                rotary_dim,
                head_dim,
                ..
            }) = &node.op
            else {
                continue;
            };
            turns += 1;
            assert_eq!(
                *dims,
                d.rope_dims(),
                "`{deployment}`: the three axes' channels"
            );
            assert_eq!(
                thetas[..3],
                [model::ROPE_THETA; 3],
                "`{deployment}`: one base for every axis"
            );
            assert_eq!(*form, RopeForm::Neox, "`{deployment}`: rotate-half pairing");
            assert_eq!(
                *rotary_dim,
                d.rotary_dim(),
                "`{deployment}`: the rotated span"
            );
            assert_eq!(*head_dim, d.head_dim, "`{deployment}`: the head width");
        }
        assert_eq!(
            turns,
            2 * d.blocks as usize,
            "`{deployment}`: only the trunk's blocks turn"
        );
    }
}

fn the_modality_gather_is_three_weight_blocks_and_one_column_slice() {
    for deployment in ROWS {
        let d = dims(deployment);
        let plan = trace(deployment, Platform::Cuda);
        for i in 0..d.blocks {
            for which in 0..model::MODALITIES {
                let name = format!("dit.blocks.{i}.adaln.{which}.w");
                let bank = plan
                    .params
                    .iter()
                    .find(|p| p.name == name)
                    .unwrap_or_else(|| panic!("`{deployment}` block {i}: no `{name}`"));
                assert_eq!(
                    bank.shape,
                    vec![u64::from(d.adaln_width()), u64::from(d.t_dim)],
                    "`{deployment}` block {i} modality {which}: `[6·dim, t_dim]`"
                );
            }
        }
        let pairs: BTreeSet<(u32, usize)> = ["context", "latents", "audio", "reference"]
            .into_iter()
            .map(|s| (model::timestep_slot(s), model::modality(s)))
            .collect();
        assert_eq!(
            pairs.len(),
            4,
            "`{deployment}`: the four lanes gather four different modulation vectors"
        );
        let timestep = plan
            .inputs
            .iter()
            .position(|input| input.name == "timestep")
            .expect("a timestep input") as u32;
        let widths: BTreeSet<u32> = plan
            .values
            .iter()
            .filter_map(|decl| match &decl.def {
                Def::Input(RuntimeInput::Guest {
                    id,
                    axis: InputAxis::Lane,
                    width,
                    ..
                }) if *id == timestep => Some(*width),
                _ => None,
            })
            .collect();
        assert_eq!(
            widths,
            BTreeSet::from([model::TIMESTEP_SLOTS]),
            "`{deployment}`: the timestep input carries every unique timestep of the step"
        );
    }
}

fn budget() -> poem_compiler::Budget {
    poem_compiler::Budget {
        max_lanes: 64,
        max_tokens: 4096,
        buckets: vec![64, 256, 1024, 4096],
        max_adapters: 0,
        readouts_per_lane: poem_compiler::arena::READOUTS_PER_LANE,
    }
}

fn the_sharded_worlds_trace_and_bake() {
    for tp in [2u32, 4] {
        let deployment = format!("minimax_h3_fl2va-bf16-kv-bf16-tp{tp}");
        let d = Dims::h3();
        let plan = trace(&deployment, Platform::Cuda);
        assert_eq!(
            plan.caches.len(),
            model::TE_LAYERS as usize,
            "tp {tp}: one kv row per encoder layer"
        );
        let budgets =
            poem_compiler::Budgets::of(budget()).with_voxels(poem_compiler::VoxelLadder {
                max_voxels: 16_384,
                buckets: vec![1024, 16_384],
                max_clips: 8,
            });
        poem_compiler::compile_axes(&plan, &budgets, &poem_compiler::DeviceProfile::default())
            .unwrap_or_else(|why| panic!("`{deployment}` does not bake: {why}"));
        for which in 0..model::MODALITIES {
            let name = format!("dit.blocks.0.adaln.{which}.w");
            let bank = plan
                .params
                .iter()
                .find(|p| p.name == name)
                .unwrap_or_else(|| panic!("tp {tp}: no `{name}`"));
            assert_eq!(
                bank.shape,
                vec![u64::from(Dims::h3().adaln_width()), u64::from(d.t_dim)],
                "tp {tp}: the modulation bank is replicated, not cut"
            );
        }
    }
}

fn the_generative_facts_state_the_readings_the_latent_and_two_shifts() {
    for deployment in ROWS {
        let facts: serde_json::Value =
            serde_json::from_str(&row(deployment).meta()).expect("meta is JSON");
        let names = trace(deployment, Platform::Cuda)
            .facts
            .declared("reading")
            .map(|s| s.values.clone())
            .unwrap_or_default();
        assert_eq!(
            names,
            if is_flagship(deployment) {
                vec!["text", "denoise", "schedule"]
            } else {
                vec!["denoise", "schedule"]
            },
            "`{deployment}`: the readings a guest may name"
        );
        assert_eq!(
            (
                int(&facts, "latent.channels"),
                int(&facts, "latent.spatial_compression"),
                int(&facts, "latent.temporal_compression")
            ),
            (24, 16, 4),
            "`{deployment}`: the f16 t4 c24 latent"
        );
        // The program runs its flow schedule as its `schedule` reading, at
        // the shifts its entry binds, and states none as a fact.
        assert!(facts.get("schedule").is_none(), "`{deployment}`");
        let entry = entry_of(deployment);
        assert_eq!(
            stated(entry, "video_shift"),
            f64::from(model::VIDEO_SHIFT),
            "`{entry}`: the video grid's shift"
        );
        assert_eq!(
            stated(entry, "audio_shift"),
            f64::from(model::AUDIO_SHIFT),
            "`{entry}`: the audio grid's shift, run in the same evaluation"
        );
        let sigmas = release_sigmas(deployment);
        assert_eq!(
            sigmas.len(),
            model::STEPS as usize - 1,
            "`{deployment}`: fifty grid points make forty-nine evaluations"
        );
        assert!(
            sigmas.windows(2).all(|w| w[0] > w[1]),
            "`{deployment}`: the sigma grid descends"
        );
    }
}

/// The entry serving `deployment`.
fn entry_of(deployment: &str) -> &'static str {
    match deployment {
        FLAGSHIP => "minimax_h3_fl2va.poem",
        MINI => "minimax_h3_mini.poem",
        IMAGE => "minimax_h3_image.poem",
        IMAGE_MINI => "minimax_h3_image_mini.poem",
        other => panic!("no entry for `{other}`"),
    }
}

/// The release's sigma grid for `deployment`: Image's, as its scheduler
/// pins it; otherwise the video shift over fifty grid points, of which the
/// last is not evaluated.
fn release_sigmas(deployment: &str) -> Vec<f32> {
    if matches!(deployment, IMAGE | IMAGE_MINI) {
        return vec![
            1.0,
            0.967_523_7,
            0.887_548_5,
            0.75,
            0.532_773_9,
            0.232_008_87,
        ];
    }
    let shift = f64::from(model::VIDEO_SHIFT);
    let n = model::STEPS;
    (0..n - 1)
        .map(|i| {
            let base = 1.0 - f64::from(i) / f64::from(n - 1);
            (shift * base / (1.0 + (shift - 1.0) * base)) as f32
        })
        .collect()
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

/// The whole number `meta` (a model's meta) states at `name`, a dotted path.
fn int(meta: &serde_json::Value, name: &str) -> i64 {
    let v = meta
        .pointer(&format!("/{}", name.replace('.', "/")))
        .and_then(serde_json::Value::as_i64)
        .unwrap_or_else(|| panic!("`{name}` is no stated whole number: {meta}"));
    v
}

fn the_modulation_is_a_lane_vector_and_every_gated_fold_folds_its_residual() {
    for deployment in ROWS {
        let d = dims(deployment);
        let plan = trace(deployment, Platform::Cuda);
        let mut modulates = 0usize;
        let mut folds = 0usize;
        for w in plan.nodes.windows(10) {
            if let [
                poem_ir::Node {
                    op:
                        Operation::Gather(poem_ir::Gather::Rows {
                            x: m,
                            rows: _,
                            y: mr,
                        }),
                    ..
                },
                poem_ir::Node {
                    op: Operation::Elemwise(Elemwise::Cast { y: xf, .. }),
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
                && sp == mr
                && like == xf
                && *value == 1.0
            {
                modulates += 1;
                let ty = &plan.values[m.0 as usize].ty;
                assert!(
                    matches!(ty, Ty::Tensor { shape, dtype: Dtype::F32 }
                        if matches!(shape.as_slice(), [Dim::Lanes, _])),
                    "`{deployment}`: a lane-vector chain lands `[Lanes, ·]` f32, not {ty:?}"
                );
            }
        }
        for w in plan.nodes.windows(7) {
            if let Some(m) = poem_ir::decode_gated_residual_add(w) {
                folds += 1;
                assert_eq!(
                    plan.values[m.y.0 as usize].ty, plan.values[m.y_out.0 as usize].ty,
                    "`{deployment}`: a gated fold answers its residual's own rectangle"
                );
            }
        }
        assert_eq!(
            modulates,
            2 * d.blocks as usize + 1,
            "`{deployment}`: two modulated sublayers a block and one at the head"
        );
        assert_eq!(
            folds,
            2 * d.blocks as usize,
            "`{deployment}`: two gated folds a block"
        );
    }
}

fn the_gather_merges_four_lane_shaped_arms_back_onto_the_reading() {
    for deployment in ROWS {
        let d = dims(deployment);
        let plan = trace(deployment, Platform::Cuda);
        let lane_merges = plan
            .values
            .iter()
            .filter(|value| match (&value.def, &value.ty) {
                (Def::Merge(arms), Ty::Tensor { shape, .. }) => {
                    arms.len() == 4 && matches!(shape.as_slice(), [Dim::Lanes, _])
                }
                _ => false,
            })
            .count();
        assert_eq!(
            lane_merges,
            d.blocks as usize + 1,
            "`{deployment}`: the four sides' modulation vectors come back as one rectangle"
        );
        let token_merges = plan
            .values
            .iter()
            .filter(|value| match (&value.def, &value.ty) {
                (Def::Merge(arms), Ty::Tensor { shape, .. }) => {
                    arms.len() == 4 && matches!(shape.as_slice(), [Dim::Tokens, _])
                }
                _ => false,
            })
            .count();
        assert_eq!(
            token_merges, 2,
            "`{deployment}`: the packed row sequence and its computed positions, each joined once"
        );
    }
}

fn the_video_and_reference_latents_are_patched_in_the_graph() {
    for deployment in ROWS {
        let plan = trace(deployment, Platform::Cuda);
        let voxel_inputs: BTreeSet<(String, u32)> = plan
            .values
            .iter()
            .filter_map(|decl| match &decl.def {
                Def::Input(RuntimeInput::Guest {
                    id,
                    axis: InputAxis::Voxel,
                    width,
                    ..
                }) => Some((plan.inputs[*id as usize].name.clone(), *width)),
                _ => None,
            })
            .collect();
        assert_eq!(
            voxel_inputs,
            BTreeSet::from([
                ("latents".to_string(), model::LATENT_CHANNELS),
                ("reference".to_string(), model::LATENT_CHANNELS),
            ]),
            "`{deployment}`: the video and reference clips share the voxel axis at one width"
        );
        let patch = [1, 2, 2];
        let count = |f: &dyn Fn(&poem_ir::Conv) -> bool| {
            plan.nodes
                .iter()
                .filter(|node| matches!(&node.op, Operation::Conv(op) if f(op)))
                .count()
        };
        assert_eq!(
            count(&|op| matches!(op, poem_ir::Conv::Patchify { p, .. } if *p == patch)),
            2,
            "`{deployment}`: the target and the reference patched in"
        );
        assert_eq!(
            count(&|op| matches!(op, poem_ir::Conv::Unpatchify { p, .. } if *p == patch)),
            1,
            "`{deployment}`: the video velocity patched back out"
        );
        let velocity = plan
            .outputs
            .iter()
            .find(|s| s.name == "velocity")
            .expect("a velocity seam")
            .value;
        assert!(
            matches!(&plan.values[velocity.0 as usize].ty,
                Ty::Tensor { shape, .. } if shape.as_slice()
                    == [Dim::Voxels, Dim::Const(u64::from(model::LATENT_CHANNELS))]),
            "`{deployment}`: the velocity reads out in the latent's own voxels"
        );
    }
}

/// The rows the `schedule` lane of `plan` reads out as `name`, its `steps`
/// input bound to `steps`: the traced nodes themselves, evaluated in f32.
fn scheduled(plan: &Trace, name: &str, steps: u32) -> Vec<f32> {
    fn at(plan: &Trace, id: poem_ir::ValueId, steps: u32, seen: &mut Seen) -> Vec<f32> {
        if let Some(row) = seen.get(&id.0) {
            return row.clone();
        }
        let row = match &plan.values[id.0 as usize].def {
            Def::Input(RuntimeInput::Guest { id, .. }) => {
                assert_eq!(plan.inputs[*id as usize].name, "steps");
                vec![steps as f32]
            }
            Def::Op(node) => {
                let Operation::Elemwise(op) = &plan.nodes[*node as usize].op else {
                    panic!(
                        "a schedule is elementwise: {:?}",
                        plan.nodes[*node as usize]
                    );
                };
                let mut of = |id| at(plan, id, steps, seen);
                let zip = |x: Vec<f32>, y: Vec<f32>, f: &dyn Fn(f32, f32) -> f32| {
                    (0..x.len().max(y.len()))
                        .map(|i| f(x[i % x.len()], y[i % y.len()]))
                        .collect::<Vec<f32>>()
                };
                match *op {
                    Elemwise::Iota { width, .. } => (0..width).map(|i| i as f32).collect(),
                    Elemwise::Fill { width, value, .. } => vec![value; width as usize],
                    Elemwise::Cast { x, .. } => of(x),
                    Elemwise::Unary { x, op, .. } => match op {
                        poem_ir::UnaryOp::Floor => of(x).into_iter().map(f32::floor).collect(),
                        poem_ir::UnaryOp::Neg => of(x).into_iter().map(|v| -v).collect(),
                        other => panic!("a schedule takes no {other:?}"),
                    },
                    Elemwise::Binary { x, y, op, .. } => {
                        use poem_ir::BinaryOp::{Add, Div, Eq, Lt, Max, Min, Mul, Sub};
                        let f: &dyn Fn(f32, f32) -> f32 = match op {
                            Add => &|a, b| a + b,
                            Sub => &|a, b| a - b,
                            Mul => &|a, b| a * b,
                            Div => &|a, b| a / b,
                            Max => &f32::max,
                            Min => &f32::min,
                            Lt => &|a, b| f32::from(u8::from(a < b)),
                            Eq => &|a, b| f32::from(u8::from(a == b)),
                            other => panic!("a schedule takes no {other:?}"),
                        };
                        zip(of(x), of(y), f)
                    }
                    Elemwise::Select { cond, a, b, .. } => {
                        let (cond, a, b) = (of(cond), of(a), of(b));
                        (0..cond.len().max(a.len()).max(b.len()))
                            .map(|i| {
                                let arm = if cond[i % cond.len()] != 0.0 { &a } else { &b };
                                arm[i % arm.len()]
                            })
                            .collect()
                    }
                    ref other => panic!("a schedule takes no {other:?}"),
                }
            }
            other => panic!("a schedule reads no {other:?}"),
        };
        seen.insert(id.0, row.clone());
        row
    }
    type Seen = BTreeMap<u32, Vec<f32>>;
    let out = plan
        .outputs
        .iter()
        .find(|o| o.name == name)
        .unwrap_or_else(|| panic!("the schedule reads out no `{name}`"));
    at(plan, out.value, steps, &mut Seen::new())
}

/// The `schedule` lane, evaluated: `sigmas` is the fact's pinned grid point
/// for point at the steps it pins, and 0 past them; each other stream's
/// rows are its own shift's grid; every timestep is its sigma
/// (`train_steps` is 1).
fn the_schedule_reading_reads_out_each_stream_s_grid() {
    for (deployment, steps, streams) in [
        (FLAGSHIP, 49, &[("audio", 3.0), ("reference", 1.0)][..]),
        (MINI, 49, &[("audio", 3.0), ("reference", 1.0)]),
        (IMAGE, 6, &[("reference", 1.0)]),
        (IMAGE_MINI, 6, &[("reference", 1.0)]),
    ] {
        let plan = trace(deployment, Platform::Cuda);
        let pinned = release_sigmas(deployment);
        assert_eq!(pinned.len(), steps);
        let alike = |name: &str, want: &[f32]| {
            let got = scheduled(&plan, name, steps as u32);
            assert_eq!(got.len(), 64, "`{deployment}`: `{name}`");
            for (i, got) in got.iter().enumerate() {
                let want = want.get(i).copied().unwrap_or(0.0);
                assert!(
                    (got - want).abs() <= 2.0 * f32::EPSILON,
                    "`{deployment}`: `{name}` {i} is {got}, not {want}"
                );
            }
        };
        alike("sigmas", &pinned);
        alike("timesteps", &pinned);
        for (stream, shift) in streams {
            let grid: Vec<f32> = (0..steps)
                .map(|i| {
                    let t = 1.0 - i as f64 / steps as f64;
                    (shift * t / (1.0 + (shift - 1.0) * t)) as f32
                })
                .collect();
            alike(&format!("{stream}.sigmas"), &grid);
            alike(&format!("{stream}.timesteps"), &grid);
        }
    }
}
