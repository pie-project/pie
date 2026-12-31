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
    let deployment = crate::catalog::deployment("qwen35(size=d0p8b)-bf16-kv-bf16-tp2")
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
    let whole = crate::catalog::deployment("qwen35(size=d0p8b)-bf16-kv-bf16")
        .expect("the one-rank row")
        .trace(Platform::Cuda);
    assert_eq!(trace.nodes.len(), whole.nodes.len() + 48 + 1 + 1 + 1);
}

/// A padded q, k and v split shards by its heads: MiMo's FP8 rows, whose qkv
/// is stored unpadded, split eight ways run every one-rank op, each padded
/// split taking apart its rank's share (a query head in eight, a kv head a
/// group of ranks shares), and add nothing but the collectives.
#[test]
fn a_padded_qkv_split_takes_apart_each_ranks_heads() {
    const WORLD: u64 = 8;
    let split = crate::testing::deployment(
        "mimo2(experts=8,layers=6,size=flash,dtype=e4m3g128a8,experts_dtype=mxfp4a8)-bf16-mxfp4-kv-bf16-tp8@experts=mxfp4",
    )
    .trace(Platform::Cuda);
    let whole = crate::testing::deployment(
        "mimo2(experts=8,layers=6,size=flash,dtype=e4m3g128a8,experts_dtype=mxfp4a8)-bf16-mxfp4-kv-bf16@experts=mxfp4",
    )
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
    let trace = crate::catalog::deployment("qwen35(size=d0p8b)-bf16-kv-bf16-tp4")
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

/// The distribution is the pass's inference without its rewrite: it lists
/// every collective the rewrite lands, after the node the rewrite lands it
/// after, and holds the reduced projections' outputs as partial sums.
#[test]
fn the_distribution_names_the_collectives_the_rewrite_lands() {
    let deployment = crate::catalog::deployment("qwen35(size=d0p8b)-bf16-kv-bf16-tp2")
        .expect("the catalog ships the row");
    let mut trace = deployment.recorded(Platform::Cuda).expect("traces");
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

/// A count of heads the ranks cannot split leaves its attention whole on
/// every rank, its plan the model's own, while the ranks split what they
/// can: DeepSeek V4.1's 64 heads over three ranks, each attention copied and
/// each rank a third of the routed experts.
#[test]
fn heads_the_ranks_cannot_split_leave_their_attention_whole() {
    use super::infer::Experts;
    use crate::project::{MeshPlan, project_all_stages};
    use poem_ir::{Split, Trace};
    let deployment = crate::testing::deployment(
        "deepseek4(size=v4p1_flash)-dspark-u4g64-mxfp4-kv-bf16@experts=mxfp4,layers.*.engram.table=mxfp8",
    );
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
