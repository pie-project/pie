use poem_ir::Platform;

/// The collectives on the score capture: none a layer, and one at the end.
/// Each rank adds its query heads' share of a key's mass into the row the
/// layers before it filled, so the row a rank holds is a partial sum all the
/// way down; the last layer's row is reduced once, under the scores fact as
/// the captures are (a fire of no lane whose program reads scores runs it
/// not: the walk skips a guarded collective where no row holds its guard),
/// and `attn.scores` and the page sums (`attn.scores.pages`) both read that
/// reduced row. Nothing on the row is gathered.
fn score_reductions(trace: &poem_ir::Trace) -> usize {
    use poem_ir::Operands;
    let made_by = |v: poem_ir::ValueId| match trace.values[v.0 as usize].def {
        poem_ir::Def::Op(at) => trace.nodes[at as usize].op.name(),
        _ => "",
    };
    let mut reductions = 0;
    for (at, node) in trace.nodes.iter().enumerate() {
        let name = node.op.name();
        if !name.starts_with("collective.") {
            continue;
        }
        let mut ins = Vec::new();
        node.op.inputs(&mut ins);
        if !ins
            .iter()
            .any(|v| matches!(made_by(*v), "attn.score_capture" | "attn.score_pages"))
        {
            continue;
        }
        assert_eq!(
            name, "collective.all_reduce",
            "node {at} meets the ranks' score row by {name}, not by a sum"
        );
        assert!(
            trace.facts.implies(&node.guard, poem_ir::Builtin::Scores),
            "the reduction at node {at} runs under {:?}, not the scores switch",
            node.guard
        );
        reductions += 1;
    }
    reductions
}

/// A row-parallel projection leaves each rank a partial sum, which is reduced
/// once, right after it; the tied table is cut by its rows, its lookup's rows
/// summed once and its head's logits gathered once; the score row is reduced
/// once, after the last full layer (`score_reductions`), and nothing else is
/// added.
#[test]
fn a_split_row_reduces_each_projection_once() {
    let deployment = crate::catalog::deployment("qwen35-d0.8b-bf16-kv-bf16-tp2")
        .expect("the catalog ships the row");
    let trace = deployment.trace(Platform::Cuda);
    let count = |op: &str| {
        trace
            .nodes
            .iter()
            .filter(|node| poem_ir::Operands::name(&node.op) == op)
            .count()
    };
    assert_eq!(score_reductions(&trace), 1, "the score row, once");
    assert_eq!(
        count("collective.all_reduce"),
        48 + 1 + 1,
        "one per mixer and one per mlp, the tied table's lookup and the score row"
    );
    assert_eq!(
        count("collective.all_gather"),
        1,
        "the tied head's logits, once"
    );
    let whole = crate::catalog::deployment("qwen35-d0.8b-bf16-kv-bf16")
        .expect("the one-rank row")
        .trace(Platform::Cuda);
    assert_eq!(trace.nodes.len(), whole.nodes.len() + 48 + 1 + 1 + 1);
}

/// A package's inferred cuts split as Megatron does:
/// each layer's attention and MLP reduced once, after their row-cut
/// projections, and the vocab-split head gathered once. The score row each
/// layer adds its heads' share into is reduced once, at the end
/// (`score_reductions`), never a layer.
#[test]
fn an_inferred_package_reduces_each_projection_once() {
    let deployment = crate::catalog::deployment("llama31-8b-bf16-kv-bf16-tp2")
        .expect("the catalog ships the row");
    let trace = deployment.trace(Platform::Cuda);
    let count = |op: &str| {
        trace
            .nodes
            .iter()
            .filter(|node| poem_ir::Operands::name(&node.op) == op)
            .count()
    };
    let whole = crate::catalog::deployment("llama31-8b-bf16-kv-bf16")
        .expect("the one-rank row")
        .trace(Platform::Cuda);
    assert_eq!(score_reductions(&trace), 1, "the score row, once");
    assert_eq!(
        count("collective.all_reduce"),
        2 * LLAMA_8B_LAYERS + 1,
        "one per attention and one per mlp, and the score row"
    );
    assert_eq!(count("collective.all_gather"), 1, "the logits, once");
    assert_eq!(
        trace.nodes.len(),
        whole.nodes.len() + 2 * LLAMA_8B_LAYERS + 1 + 1
    );
}

/// The layers of Llama 3.1 8B.
const LLAMA_8B_LAYERS: usize = 32;

/// A vision tower is cut as a trunk is, its model stating no cut: each block
/// of GLM-5.3-Flash's vision tower cuts its gate and up by their columns and
/// its down by its rows, reduced once, and its merger's two projections are
/// reduced so too; nothing is gathered but the vocab-split head's logits.
#[test]
fn a_vision_tower_cuts_as_a_trunk_does() {
    let deployment = crate::catalog::deployment("glm53-flash-vision-u8g64-u2g64-kv-bf16-tp2")
        .expect("the catalog ships the row");
    let trace = deployment.trace(Platform::Cuda);
    let shard = |name: &str| {
        &trace
            .params
            .iter()
            .find(|p| p.name == name)
            .expect("the tower states it")
            .shard
    };
    assert!(matches!(
        shard("tower.blocks.0.gate_up"),
        poem_ir::Split::Cut { axis: 0, .. }
    ));
    assert!(matches!(
        shard("tower.blocks.0.down"),
        poem_ir::Split::Cut { axis: 1, .. }
    ));
    let gathers = trace
        .nodes
        .iter()
        .filter(|node| poem_ir::Operands::name(&node.op) == "collective.all_gather")
        .count();
    assert_eq!(gathers, 1, "the logits, once");
    let reduces = |trace: &poem_ir::Trace| {
        (trace.nodes.iter())
            .filter(|node| poem_ir::Operands::name(&node.op) == "collective.all_reduce")
            .count()
    };
    let text = crate::catalog::deployment("glm53-flash-u8g64-u2g64-kv-bf16-tp2")
        .expect("the text row")
        .trace(Platform::Cuda);
    assert_eq!(
        reduces(&trace),
        reduces(&text) + GLM_TOWER_BLOCKS + 2,
        "a block's mlp each, and the merger's two projections"
    );
}

/// The blocks of GLM-5.3-Flash's vision tower.
const GLM_TOWER_BLOCKS: usize = 24;

/// A padded q, k and v split shards by its heads: MiMo's FP8 rows, whose qkv
/// is stored unpadded, split eight ways run every one-rank op, each padded
/// split taking apart its rank's share (a query head in eight, a kv head a
/// group of ranks shares), and add nothing but the collectives.
#[test]
fn a_padded_qkv_split_takes_apart_each_ranks_heads() {
    const WORLD: u64 = 8;
    let split = crate::catalog::deployment("mimo26-flash-mini-e4m3g128a8-mxfp4a8-kv-bf16-tp8")
        .expect("the catalog ships the row")
        .trace(Platform::Cuda);
    let whole = crate::catalog::deployment("mimo26-flash-mini-e4m3g128a8-mxfp4a8-kv-bf16")
        .expect("the one-rank row")
        .trace(Platform::Cuda);
    let ops = |trace: &poem_ir::Trace| {
        let mut names: Vec<&str> = trace
            .nodes
            .iter()
            .map(|node| poem_ir::Operands::name(&node.op))
            .filter(|name| !name.starts_with("collective."))
            .collect();
        names.sort_unstable();
        names
    };
    assert_eq!(ops(&split), ops(&whole), "every op but the collectives");
    let padded = |trace: &poem_ir::Trace| -> Vec<([u32; 2], [u32; 2], u32)> {
        trace
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                poem_ir::Operation::Gather(poem_ir::Gather::SplitQkvPadded {
                    heads,
                    widths,
                    head_dim,
                    ..
                }) => Some((*heads, *widths, *head_dim)),
                _ => None,
            })
            .collect()
    };
    let (split, whole) = (padded(&split), padded(&whole));
    assert!(!whole.is_empty(), "the FP8 rows split q, k and v padded");
    assert_eq!(split.len(), whole.len());
    for ((heads, widths, head_dim), (all, all_widths, all_dim)) in split.iter().zip(&whole) {
        let kv_parts =
            poem_ir::Split::parts(Some(u64::from(all[1])), WORLD).expect("kv heads split");
        assert_eq!(
            u64::from(heads[0]),
            u64::from(all[0]) / WORLD,
            "a rank's query heads"
        );
        assert_eq!(
            u64::from(heads[1]),
            u64::from(all[1]) / kv_parts,
            "a rank's kv heads"
        );
        assert_eq!((widths, head_dim), (all_widths, all_dim));
    }
}

/// A packed q, k and v whose kv heads a group of ranks holds alike takes
/// apart each rank's share: Qwen 3.5 0.8b's two kv heads split four ways
/// leave a rank two query heads and their gates, and one kv head, which its
/// split names.
#[test]
fn a_packed_split_names_the_kv_head_a_group_of_ranks_holds() {
    let trace = crate::catalog::deployment("qwen35-d0.8b-bf16-kv-bf16-tp4")
        .expect("the catalog ships the row")
        .trace(Platform::Cuda);
    let mut splits = 0;
    for node in &trace.nodes {
        if let poem_ir::Operation::Gather(poem_ir::Gather::SplitCols {
            x: packed,
            widths,
            outs,
        }) = &node.op
            && outs.len() == 3
            && widths.len() == 3
            && widths[1] == widths[2]
        {
            splits += 1;
            let (q_width, kv_width) = (widths[0], widths[1]);
            let width = match &trace.values[packed.0 as usize].ty {
                poem_ir::Ty::Tensor { shape, .. } => match shape.last() {
                    Some(poem_ir::Dim::Const(w)) => *w,
                    _ => 0,
                },
                poem_ir::Ty::Struct(_) => 0,
            };
            assert_eq!((q_width, kv_width), (2 * 2 * 256, 256), "a rank's widths");
            assert_eq!(
                u64::from(q_width + 2 * kv_width),
                width,
                "the share it takes apart"
            );
        }
    }
    assert!(splits > 0, "the row splits q, k and v");
}

/// Inkling splits by its heads through ops that had no rule: its k and v
/// convolved over time with their states, its relative bias projected a head
/// at a time and the attention it biases, then a projection's partial sums
/// summed before the convolution after it and the dense MLP's scale. Four
/// ranks run every op one rank does, each relative bias and attention a
/// quarter of the heads, and add one sum a sublayer and nothing else; its
/// head, 200058 rows, is cut two ways and held whole four.
#[test]
fn inkling_splits_through_its_convolutions_and_biased_attention() {
    const ROW: &str = "inkling-mini-l7-e8-bf16-kv-bf16";
    const LAYERS: usize = 7;
    let whole = crate::catalog::deployment(ROW)
        .expect("the one-rank row")
        .trace(Platform::Cuda);
    let split = crate::catalog::deployment(&format!("{ROW}-tp4"))
        .expect("the row splits four ways")
        .trace(Platform::Cuda);
    let ops = |trace: &poem_ir::Trace| {
        let mut names: Vec<&str> = trace
            .nodes
            .iter()
            .map(|node| poem_ir::Operands::name(&node.op))
            .filter(|name| !name.starts_with("collective."))
            .collect();
        names.sort_unstable();
        names
    };
    assert_eq!(ops(&split), ops(&whole), "every op but the collectives");
    let count = |trace: &poem_ir::Trace, op: &str| {
        (trace.nodes.iter())
            .filter(|node| poem_ir::Operands::name(&node.op) == op)
            .count()
    };
    assert_eq!(
        count(&split, "collective.all_reduce"),
        2 * LAYERS,
        "one sum an attention and one an mlp"
    );
    assert_eq!(
        count(&split, "collective.all_gather"),
        0,
        "the head is whole"
    );
    let heads = |trace: &poem_ir::Trace| -> Vec<u32> {
        (trace.nodes.iter())
            .filter_map(|node| match &node.op {
                poem_ir::Operation::Linear(poem_ir::Linear::RelBias { heads, .. }) => Some(*heads),
                _ => None,
            })
            .collect()
    };
    let (split_heads, whole_heads) = (heads(&split), heads(&whole));
    assert!(!whole_heads.is_empty(), "the row biases its attention");
    assert!(
        split_heads
            .iter()
            .zip(&whole_heads)
            .all(|(s, w)| s * 4 == *w),
        "a rank's quarter of the heads: {split_heads:?} of {whole_heads:?}"
    );
    let unembed = |trace: &poem_ir::Trace| {
        (trace.params.iter())
            .find(|p| p.name == "unembed")
            .expect("the head")
            .shard
            .clone()
    };
    assert_eq!(unembed(&split), poem_ir::Split::Replicated);
    let two = crate::catalog::deployment(&format!("{ROW}-tp2"))
        .expect("the row splits two ways")
        .trace(Platform::Cuda);
    assert!(matches!(unembed(&two), poem_ir::Split::Cut { .. }));
}

/// The diffusion transformers norm q and k across all their heads right
/// after their products: split two ways, each such norm sums its share's
/// squares, sums them across the ranks and norms its share by them, and
/// every other op is the one-rank trace's. Each attention's q and k norms
/// are cut with its heads.
#[test]
fn a_diffusion_transformers_q_and_k_norm_their_shares() {
    for row in ["wan22-mini-d128-bf16-kv-bf16", "ltx25-mini-bf16-kv-bf16"] {
        let whole = crate::catalog::deployment(row)
            .expect("the one-rank row")
            .trace(Platform::Cuda);
        let split = crate::catalog::deployment(&format!("{row}-tp2"))
            .expect("the row splits two ways")
            .trace(Platform::Cuda);
        let count = |trace: &poem_ir::Trace, op: &str| {
            (trace.nodes.iter())
                .filter(|node| poem_ir::Operands::name(&node.op) == op)
                .count()
        };
        let reduces = count(&split, "collective.all_reduce");
        assert!(reduces >= 4, "{row}: {reduces} all-reduces over split rows");
        let ops = |trace: &poem_ir::Trace| {
            let mut names: Vec<&str> = (trace.nodes.iter())
                .map(|node| poem_ir::Operands::name(&node.op))
                .filter(|n| !n.starts_with("collective."))
                .collect();
            names.sort_unstable();
            names
        };
        assert_eq!(
            ops(&split),
            ops(&whole),
            "{row}: every op but the collectives"
        );
        let norms: Vec<&poem_ir::Param> = (split.params.iter())
            .filter(|p| {
                p.name.ends_with("norm_q")
                    || p.name.ends_with("q_norm")
                    || p.name.ends_with("norm_q.w")
                    || p.name.ends_with("q_norm.w")
            })
            .collect();
        assert!(!norms.is_empty(), "{row} norms its q");
        for p in norms {
            assert!(
                matches!(p.shard, poem_ir::Split::Cut { axis: 0, .. }),
                "{row}: `{}` is cut with q's heads",
                p.name
            );
        }
    }
}

/// Qwen 3.8 Flash Next's n-gram table, which a host holds, is cut by its
/// rows (each rank looks up the rows it holds, the ranks' rows summed), and
/// its attention's indexer, four heads scored as one selection, runs whole
/// on every rank: split two ways it runs every op one rank does.
#[test]
fn a_host_table_is_cut_by_its_rows_and_the_indexer_runs_whole() {
    const ROW: &str = "qwen38-flash-next-mini-bf16-kv-bf16";
    let whole = crate::catalog::deployment(ROW)
        .expect("the one-rank row")
        .trace(Platform::Cuda);
    let split = crate::catalog::deployment(&format!("{ROW}-tp2"))
        .expect("the row splits two ways")
        .trace(Platform::Cuda);
    let ops = |trace: &poem_ir::Trace| {
        let mut names: Vec<&str> = (trace.nodes.iter())
            .map(|node| poem_ir::Operands::name(&node.op))
            .filter(|name| !name.starts_with("collective."))
            .collect();
        names.sort_unstable();
        names
    };
    assert_eq!(ops(&split), ops(&whole), "every op but the collectives");
    let shard = |name: &str| {
        &(split.params.iter())
            .find(|p| p.name == name)
            .unwrap_or_else(|| panic!("the row reads `{name}`"))
            .shard
    };
    assert!(
        matches!(shard("ple.table"), poem_ir::Split::Cut { axis: 0, .. }),
        "the host's table is cut by its rows"
    );
    for p in split.params.iter().filter(|p| p.name.contains(".indexer.")) {
        assert_eq!(p.shard, poem_ir::Split::Replicated, "`{}` is whole", p.name);
    }
}

/// DeepSeek-V4 splits through what held it back: V4.1's routed experts
/// weigh their rows inside the gated unit, its DSpark stages attend through
/// a window with sinks, and its grouped output projection follows the
/// heads; the small base's per-head kv is normed across all its heads. Two
/// ways, each runs every op one rank does (a norm over a split row read as
/// the norm it stands for).
#[test]
fn deepseek_v4_splits_its_weighted_experts_dspark_and_kv_norm() {
    for row in [
        "dsv41-flash-mini-dspark-fp8b32a8g32-mxfp4a8g32-kv-nvfp4",
        "dsv4-base-bf16-kv-bf16",
    ] {
        let whole = crate::catalog::deployment(row)
            .expect("the one-rank row")
            .trace(Platform::Cuda);
        let split = crate::catalog::deployment(&format!("{row}-tp2"))
            .expect("the row splits two ways")
            .trace(Platform::Cuda);
        let ops = |trace: &poem_ir::Trace| {
            let mut names: Vec<&str> = (trace.nodes.iter())
                .map(|node| poem_ir::Operands::name(&node.op))
                .filter(|n| !n.starts_with("collective."))
                .collect();
            names.sort_unstable();
            names
        };
        assert_eq!(
            ops(&split),
            ops(&whole),
            "{row}: every op but the collectives"
        );
        let cut = |name: &str| {
            (split.params.iter())
                .filter(|p| p.name == name)
                .all(|p| matches!(p.shard, poem_ir::Split::Cut { .. }))
        };
        assert!(
            cut("layers.1.attn.q_up"),
            "{row}: q's up projection by its heads"
        );
        if row.starts_with("dsv41") {
            assert!(cut("dspark.stages.0.attn.q_up"), "a DSpark stage's heads");
            assert!(
                cut("layers.1.attn.o_down"),
                "the grouped output by its heads"
            );
            assert!(
                cut("layers.1.mlp.gate_up.gate"),
                "the weighted experts' channels"
            );
        } else {
            assert!(
                cut("layers.3.attn.kv_norm"),
                "the base's kv norm with its heads"
            );
        }
    }
}

/// The distribution is the pass's inference without its rewrite: it lists
/// every collective the rewrite lands, after the node the rewrite lands it
/// after, and holds the reduced projections' outputs as partial sums.
#[test]
fn the_distribution_names_the_collectives_the_rewrite_lands() {
    let deployment = crate::catalog::deployment("qwen35-d0.8b-bf16-kv-bf16-tp2")
        .expect("the catalog ships the row");
    let mut trace = deployment
        .package()
        .unwrap()
        .trace(
            &deployment.model.id,
            &deployment.deploy,
            &deployment.name,
            Platform::Cuda,
        )
        .expect("traces");
    let shape = crate::pack::shape(&trace);
    super::infer::resolve(&mut trace, 2);
    let trace = crate::pack::pack_as(trace, &shape);

    let dist = super::distribution(trace.clone(), 2).expect("distributes");
    let sharded = super::shard(trace.clone(), 2).expect("shards");
    let _tiled = crate::tile::tile(sharded.clone());
    let landed = sharded
        .nodes
        .iter()
        .filter(|node| matches!(node.op, poem_ir::Operation::Collective(_)))
        .count();
    assert_eq!(dist.collectives.len(), landed);
    assert_eq!(dist.held.len(), trace.values.len());
    let partial = dist
        .held
        .iter()
        .filter(|h| **h == super::Held::Partial)
        .count();
    assert!(
        partial >= 48,
        "each mixer's and mlp's row-cut output is a partial sum"
    );
}

mod moe;

fn shard_of<'t>(trace: &'t poem_ir::Trace, name: &str) -> &'t poem_ir::Split {
    &(trace.params.iter())
        .find(|p| p.name == name)
        .unwrap_or_else(|| panic!("the trace reads `{name}`"))
        .shard
}

/// The op that makes each value a collective of `trace` reads, in order.
fn collected(trace: &poem_ir::Trace) -> Vec<&'static str> {
    use poem_ir::{Collective, Operation};
    let made_by = |v: poem_ir::ValueId| match trace.values[v.0 as usize].def {
        poem_ir::Def::Op(at) => poem_ir::Operands::name(&trace.nodes[at as usize].op),
        _ => "no op",
    };
    (trace.nodes.iter())
        .filter_map(|node| match &node.op {
            Operation::Collective(Collective::AllReduce { buf: v, .. })
            | Operation::Collective(Collective::AllGather { x: v, .. }) => Some(made_by(*v)),
            Operation::Collective(_) => Some("another collective"),
            _ => None,
        })
        .collect()
}

/// Cut by its experts, each rank holds whole experts of every routed bank
/// and the routed path runs on its own rows: the gated unit's casts, clamps
/// against filled bounds, silu and products, and the route weights, keep
/// each row on the rank holding its expert and zero on the others, so
/// nothing is reduced until the combine, reduced once with the shared
/// expert's partial sum. The shared expert is cut as a pair is.
#[test]
fn experts_cut_by_their_experts_reduce_once_after_the_combine() {
    let split = moe::split(
        moe::toy(moe::Between::Nothing, false),
        2,
        super::infer::Experts::Cut,
    );
    for bank in ["experts.gate", "experts.up", "experts.down"] {
        assert_eq!(
            *shard_of(&split, bank),
            poem_ir::Split::Cut {
                axis: 0,
                segments: vec![moe::EXPERTS / 2],
                heads: Vec::new(),
            },
            "`{bank}` is cut by its experts"
        );
    }
    assert!(matches!(
        shard_of(&split, "shared.gate"),
        poem_ir::Split::Cut { axis: 0, .. }
    ));
    assert!(matches!(
        shard_of(&split, "shared.down"),
        poem_ir::Split::Cut { axis: 1, .. }
    ));
    assert_eq!(collected(&split), ["linear.weighted_sum"]);
    assert!(super::infer::uncut_banks(&split).is_empty());
}

/// An op that moves zero (a sigmoid), or a sum with a value every rank
/// holds whole, between the unit and the down select reads the weighed
/// rows reduced; the down select reads them whole.
#[test]
fn an_op_that_moves_zero_reads_the_rows_reduced() {
    for between in [moe::Between::Sigmoid, moe::Between::AddWhole] {
        let split = moe::split(moe::toy(between, false), 2, super::infer::Experts::Cut);
        assert_eq!(
            collected(&split),
            ["elemwise.binary", "linear.weighted_sum"],
            "the weighed rows, then the combine"
        );
    }
}

/// Selects by two routes are no one disjoint sum: their product reads both
/// reduced, the up's whole rows and the gate's.
#[test]
fn a_product_of_two_routes_reads_them_reduced() {
    let split = moe::split(
        moe::toy(moe::Between::Nothing, true),
        2,
        super::infer::Experts::Cut,
    );
    let collected = collected(&split);
    assert_eq!(
        collected.last(),
        Some(&"linear.weighted_sum"),
        "{collected:?}"
    );
    assert_eq!(
        collected.len(),
        3,
        "the two routes' clamped rows, then the combine: {collected:?}"
    );
}

/// DeepSeek-V4.1's miniature, its routed experts cut by their experts: two
/// ways, each rank holds whole experts of every routed bank and its planes
/// (sixteen experts, eight a rank), runs every op one rank does, and its
/// routed path (the weighed, clamped SwiGLU between the selects) reduces
/// nothing, each MoE reduced once after its combine as when its banks are
/// cut as products. A pipeline of two stages cuts the first stage's experts
/// so and the second's as products.
#[test]
fn deepseek_v4_cut_by_its_experts_reduces_each_moe_once() {
    use super::infer::Experts;
    use crate::project::{MeshPlan, project_all_stages};
    const ROW: &str = "dsv41-flash-mini-fp8b32a8g32-mxfp4a8g32-kv-bf16";
    let dep = crate::catalog::deployment(ROW).expect("the catalog ships the row");
    for platform in [Platform::Metal, Platform::Cuda] {
        let whole = dep
            .package()
            .unwrap()
            .trace(&dep.model.id, &dep.deploy, &dep.name, platform)
            .expect("traces");
        let project = |mesh: MeshPlan| {
            project_all_stages(&whole, &mesh)
                .unwrap_or_else(|why| panic!("{ROW} on {platform:?} projects: {why}"))
        };
        let cut = project(MeshPlan::new(1, 2, 1).with_experts_per_stage(vec![Experts::Cut]))
            .remove(0)
            .trace;
        let contract = project(MeshPlan::new(1, 2, 1)).remove(0).trace;
        let banks: Vec<&poem_ir::Param> = (cut.params.iter())
            .filter(|p| p.name.contains(".mlp.gate_up") || p.name.contains(".mlp.down"))
            .collect();
        assert!(banks.len() > 8, "the routed banks and their planes");
        for p in banks {
            assert_eq!(
                p.shard,
                poem_ir::Split::Cut {
                    axis: 0,
                    segments: vec![8],
                    heads: Vec::new()
                },
                "`{}` is cut by its experts",
                p.name
            );
            assert_eq!(p.shape[0], 8, "`{}` holds eight experts", p.name);
        }
        assert!(
            super::infer::uncut_banks(&cut).is_empty(),
            "{:?}",
            super::infer::uncut_banks(&cut)
        );
        let ops = |trace: &poem_ir::Trace| {
            let mut names: Vec<&str> = (trace.nodes.iter())
                .map(|node| poem_ir::Operands::name(&node.op))
                .filter(|n| !n.starts_with("collective."))
                .collect();
            names.sort_unstable();
            names
        };
        assert_eq!(ops(&cut), ops(&contract), "every op but the collectives");
        let (cut_reduced, products) = (collected(&cut), collected(&contract));
        assert_eq!(
            cut_reduced, products,
            "{platform:?}: the collectives of banks cut as products, each reading what it did"
        );
        assert!(
            !cut_reduced
                .iter()
                .any(|by| matches!(*by, "linear.indexed_matmul" | "elemwise.unary")),
            "nothing on the routed path is reduced: {cut_reduced:?}"
        );

        let stages = project(
            MeshPlan::new(2, 2, 1).with_experts_per_stage(vec![Experts::Cut, Experts::Contract]),
        );
        let (first, last) = (&stages[0].trace, &stages[1].trace);
        assert!(
            first.params.iter().any(|p| p.name.contains(".mlp.gate_up")),
            "the first stage holds experts"
        );
        assert!(super::infer::uncut_banks(first).is_empty());
        assert!(
            !super::infer::uncut_banks(last).is_empty(),
            "the last stage cuts its banks as products"
        );
    }
}

/// Without the policy the banks are cut as products, as they always were:
/// the gate and up by their columns and the down by its rows, the trace
/// the default resolution's.
#[test]
fn without_the_policy_the_banks_are_cut_as_products() {
    let trace = moe::toy(moe::Between::Nothing, false);
    let mut default = trace.clone();
    super::infer::resolve(&mut default, 2);
    let default = super::shard(default, 2).expect("the toy shards");
    let split = moe::split(trace, 2, super::infer::Experts::Contract);
    assert_eq!(split, default);
    assert!(matches!(
        shard_of(&split, "experts.gate"),
        poem_ir::Split::Cut { axis: 1, .. }
    ));
    assert!(matches!(
        shard_of(&split, "experts.down"),
        poem_ir::Split::Cut { axis: 2, .. }
    ));
    assert_eq!(collected(&split), ["linear.weighted_sum"]);
}

/// A count of heads the ranks cannot split leaves its attention whole on
/// every rank, its plan the model's own, while the ranks split what they
/// can: DeepSeek V4.1's 64 heads over three ranks, each attention copied and
/// each rank a third of the routed experts.
#[test]
fn heads_the_ranks_cannot_split_leave_their_attention_whole() {
    use super::infer::Experts;
    use crate::project::{MeshPlan, project_all_stages};
    use poem_ir::{Split, Trace};
    let deployment = crate::catalog::deployments()
        .find(|d| d.name == "dsv41-flash-dspark-u4g64-mxfp4-kv-bf16")
        .expect("the dsv41 dspark deployment");
    let mut whole = deployment.trace(poem_ir::Platform::Metal);
    for param in &mut whole.params {
        param.shard = Split::Inferred;
    }
    let shape = |trace: &Trace, name: &str| {
        trace
            .params
            .iter()
            .find(|p| p.name == name)
            .unwrap_or_else(|| panic!("no param {name}"))
            .shape
            .clone()
    };
    for (world, heads_rows, experts) in [(2, 16384, 192), (3, 32768, 128)] {
        let plan = MeshPlan::new(1, world, 1).with_experts_per_stage(vec![Experts::Cut]);
        let ranks =
            project_all_stages(&whole, &plan).unwrap_or_else(|why| panic!("{world} ranks: {why}"));
        let rank = &ranks[0].trace;
        assert_eq!(
            shape(rank, "layers.10.attn.q_up")[0],
            heads_rows,
            "{world} ranks' q_up"
        );
        assert_eq!(
            shape(rank, "layers.10.mlp.down")[0],
            experts,
            "{world} ranks' experts"
        );
    }
}

/// DSpark merges its Markov-biased logits with the plain ones: the head
/// stays cut by its vocabulary, and the logits are gathered once, before
/// the merge and the bias read them whole.
#[test]
fn a_dspark_head_is_cut_by_its_vocabulary() {
    use super::infer::Experts;
    use crate::project::{MeshPlan, project_all_stages};
    const ROW: &str = "dsv41-flash-mini-dspark-fp8b32a8g32-mxfp4a8g32-kv-nvfp4";
    let dep = crate::catalog::deployment(ROW).expect("the catalog ships the row");
    let whole = dep
        .package()
        .unwrap()
        .trace(&dep.model.id, &dep.deploy, &dep.name, Platform::Metal)
        .expect("traces");
    let split = project_all_stages(
        &whole,
        &MeshPlan::new(1, 2, 1).with_experts_per_stage(vec![Experts::Cut]),
    )
    .expect("projects")
    .remove(0)
    .trace;
    let head = (split.params.iter())
        .find(|p| p.name == "head")
        .expect("the head");
    assert!(
        matches!(head.shard, poem_ir::Split::Cut { axis: 0, .. }),
        "the head is cut by its vocabulary: {:?}",
        head.shard
    );
    let gathers = (split.nodes.iter())
        .filter(|node| poem_ir::Operands::name(&node.op) == "collective.all_gather")
        .count();
    assert_eq!(gathers, 1, "the logits, once");
}
