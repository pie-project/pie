use poem_ir::Operation;

/// Every op the inference's tables name is an op: a row under a name no op
/// carries never applies.
#[test]
fn every_op_the_inference_names_is_an_op() {
    let named = super::UNPACKS
        .iter()
        .chain(super::AFFINE.iter())
        .chain(super::PER_HEAD.iter().map(|(op, _)| op));
    let stale: Vec<&&str> = named.filter(|name| !Operation::names_an_op(name)).collect();
    assert!(stale.is_empty(), "named by no op: {stale:?}");
}

/// A one-token MLP: `x` (`hidden` wide) through `up` (`inner` wide), an
/// activation and `down` (`out` wide), added to a residual every rank holds
/// whole; and the indices of `up` and `down`.
fn mlp(hidden: u64, inner: u64, out: u64) -> (poem_ir::Trace, usize, usize) {
    use crate::fixture::{Build, act};
    use poem_ir::{
        BinaryOp, Def, Dim, Dtype, Elemwise, Guard, Linear, Node, Param, Split, Ty, UnaryOp,
    };

    let weight = |b: &mut Build, name: &str, rows: u64, cols: u64| {
        let p = b.trace.params.len();
        b.trace.params.push(Param {
            name: name.to_string(),
            shape: vec![rows, cols],
            shard: Split::Inferred,
            dtype: Dtype::Bf16,
            layout: Default::default(),
            placement: Default::default(),
            experts: None,
            format: None,
        });
        let ty = Ty::Tensor {
            shape: vec![Dim::Const(rows), Dim::Const(cols)],
            dtype: Dtype::Bf16,
        };
        (p, b.value(Def::Weight(p as u32), ty))
    };
    let push = |b: &mut Build, width: u64, op: &dyn Fn(poem_ir::ValueId) -> poem_ir::Operation| {
        let y = b.value(Def::Op(b.trace.nodes.len() as u32), act(width));
        b.trace.nodes.push(Node {
            op: op(y),
            guard: Guard::Always,
        });
        y
    };
    let product = |b: &mut Build, act, w, width| {
        push(b, width, &|y| {
            Linear::Matmul {
                act,
                w,
                input_scales: None,
                scales: None,
                quant: None,
                logits: false,
                y,
            }
            .into()
        })
    };
    let silu = |b: &mut Build, x, width| {
        push(b, width, &|y| {
            Elemwise::Unary {
                x,
                op: UnaryOp::Silu,
                y,
            }
            .into()
        })
    };
    let mut b = Build::new();
    let x = b.input(hidden);
    let (up, up_w) = weight(&mut b, "up", inner, hidden);
    let (down, down_w) = weight(&mut b, "down", out, inner);
    let h = product(&mut b, x, up_w, inner);
    let a = silu(&mut b, h, inner);
    let y = product(&mut b, a, down_w, out);
    let residual = b.input(out);
    push(&mut b, out, &|sum| {
        Elemwise::Binary {
            op: BinaryOp::Add,
            x: y,
            y: residual,
            z: sum,
        }
        .into()
    });
    (b.trace, up, down)
}

/// A chain is cut where it saves what its collectives cost: a low-rank pair
/// on a wide row stays whole, its reduce not worth what it divides; a square
/// one is cut by its columns, then its rows; and a light product whose input
/// arrives cut follows the cut that made it, weighed with it.
#[test]
fn a_chain_is_cut_only_where_it_outweighs_its_collectives() {
    let cut = |shard: &poem_ir::Split, axis: u32| matches!(shard, poem_ir::Split::Cut { axis: a, .. } if *a == axis);
    let (light, up, down) = mlp(4096, 64, 4096);
    let shards = super::infer(&light);
    assert_eq!(
        shards[up],
        poem_ir::Split::Replicated,
        "a low-rank pair is whole"
    );
    assert_eq!(shards[down], poem_ir::Split::Replicated);

    let (heavy, up, down) = mlp(4096, 4096, 4096);
    let shards = super::infer(&heavy);
    assert!(cut(&shards[up], 0), "{:?}", shards[up]);
    assert!(cut(&shards[down], 1), "{:?}", shards[down]);

    let (follows, up, down) = mlp(4096, 4096, 8);
    let shards = super::infer(&follows);
    assert!(cut(&shards[up], 0), "{:?}", shards[up]);
    assert!(cut(&shards[down], 1), "a light product read cut follows");
}

/// [`super::inferred`] as it was before a walk resumed: each walk afresh
/// from the first node.
fn inferred_afresh(
    trace: &poem_ir::Trace,
    world: u32,
    policy: super::Policy,
) -> (Vec<poem_ir::Split>, Vec<poem_ir::Split>) {
    use std::collections::BTreeSet;
    let reading = super::Reading::of(trace, world, policy);
    let mut whole = BTreeSet::new();
    loop {
        let mut walk = super::Walk::new(&reading, whole.clone());
        walk.run(usize::MAX);
        let mut rejected = std::mem::take(&mut walk.rejected);
        if rejected.is_subset(&whole) {
            let (shards, lead) = walk.shards();
            rejected.extend(
                (0..shards.len())
                    .filter(|p| !super::splits(&shards[*p], world))
                    .map(|p| reading.owner[p].unwrap_or(p)),
            );
            rejected.extend(walk.cheap());
            if rejected.is_subset(&whole) {
                return (shards, lead);
            }
        }
        whole.extend(rejected);
    }
}

/// Each row's recorded trace, its cuts inferred by walks that resume and
/// by walks afresh, across the ranks it is split for and none.
fn resumed_walks_infer_as_fresh_ones(
    rows: impl Iterator<Item = &'static crate::catalog::Deployment>,
) {
    let mut wrong = Vec::new();
    for row in rows {
        let trace = row
            .package()
            .unwrap()
            .trace(
                &row.model.id,
                &row.deploy,
                &row.name,
                poem_ir::Platform::Cuda,
            )
            .unwrap_or_else(|why| panic!("{}: {why:#}", row.name));
        let mut worlds = vec![1, row.deploy.tp];
        worlds.dedup();
        for world in worlds {
            let policy = super::Policy::default();
            if super::inferred(&trace, world, policy) != inferred_afresh(&trace, world, policy) {
                wrong.push(format!("{} at {world} rank(s)", row.name));
            }
        }
    }
    assert!(wrong.is_empty(), "resumed walks infer otherwise: {wrong:?}");
}

/// A walk resumed where the cuts it puts back were first made infers what
/// a fresh walk does, on the catalog's deepest row (hundreds of walks) and
/// its widest split.
#[test]
fn a_resumed_walk_infers_as_a_fresh_one() {
    let rows = [
        "kimik31-pro-bf16-mxfp4-kv-bf16",
        "kimik31-pro-bf16-mxfp4-kv-bf16-tp8",
    ];
    // Each looked up by name: walking `splits()` to filter it builds all of them.
    resumed_walks_infer_as_fresh_ones(
        rows.iter()
            .map(|name| crate::catalog::deployment(name).expect("a listed row")),
    );
}

/// [`a_resumed_walk_infers_as_a_fresh_one`] over every row and split.
#[test]
#[ignore = "every row: the nightly sweep"]
fn a_resumed_walk_infers_as_a_fresh_one_every_row() {
    resumed_walks_infer_as_fresh_ones(crate::catalog::every());
}
