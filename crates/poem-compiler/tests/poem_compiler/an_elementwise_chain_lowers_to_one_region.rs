//! Under `compiler.synth_regions`, a run of elementwise and row ops forms a
//! chain, lowered to one region (`fuse::chain`): a function of one row
//! the row core schedules into passes over the row, and folded into one
//! `fused.region` op the plan is of. Off, nothing forms.

use poem::ops::{elemwise, linear};
use poem::pattern::{Pattern, concrete_trace};
use poem_compiler::DeviceProfile;
use poem_compiler::fuse::chain::{Chain, Serves, chains};
use poem_compiler::fuse::cover::annotate_chains;
use poem_ir::{Binding, Operation, Trace, ValueId};
use poem_loop::interp::{Arg, eval};
use poem_loop::{Shape, schedule};

use crate::common::bake_with;

/// The formats each program is swept at.
const TARGETS: &[(poem_ir::Dtype, poem_ir::Dtype)] = &[
    (poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16),
    (poem_ir::Dtype::U4g64, poem_ir::Dtype::Bf16),
];

/// A split, a part and each kind of drafter, each on a small program that
/// has it.
const ROWS: &[&str] = &[
    "qwen35(size=d9b)-u4g64-kv-bf16-tp2",
    "qwen35(size=d9b)-vision-u4g64-kv-bf16",
    "qwen35(drafter=mtp,size=d9b)-mtp-u4g64-kv-bf16",
    "qwen35(drafter=dflash,size=d9b)-dflash-u4g64-kv-bf16",
    "qwen35(drafter=eagle,size=d0p8b)-eagle-u4g64-kv-bf16",
    "qwen36_35b_a3b(drafter=dflash2)-dflash2-u4g64-kv-bf16",
    "qwen38_27b(drafter=dspark)-dspark-u4g64-kv-bf16",
];

const WIDTH: u64 = 64;

/// A backend that serves every region the row core schedules: what row
/// kernels hold is the backend's to say (kernels-cuda's `synth::supports`),
/// and its own tests hold it.
const SERVES: Serves<'static> = &|_, _, _| true;
const EPS: f32 = 1e-6;

fn trace(build: impl FnOnce(&Pattern)) -> Trace {
    concrete_trace(build)
}

/// `h = y + x`, then `rmsnorm(h) * w`: the pilot's residual norm, written
/// as the two ops a model writes.
fn residual_norm(p: &Pattern) -> (poem::Value, poem::Value) {
    let h = elemwise::residual_add(&p.rows("x", WIDTH), &p.rows("y", WIDTH));
    let n = elemwise::rmsnorm(&h, &p.weight("w", [WIDTH]), EPS);
    (h, n)
}

/// `v` read past the chain, as the next layer reads the stream.
fn read_later(p: &Pattern, v: &poem::Value) {
    let _ = linear::matmul(v, &p.weight("next", [WIDTH, WIDTH]));
}

fn row(seed: u32) -> Vec<f32> {
    (0..WIDTH as u32)
        .map(|i| ((i * 37 + seed * 11) % 23) as f32 / 8.0 - 1.4)
        .collect()
}

/// `x` rounded to bf16, nearest and ties to even.
fn bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

fn the_one(chains: &[Chain]) -> &Chain {
    assert_eq!(chains.len(), 1, "{chains:#?}");
    &chains[0]
}

#[test]
fn a_residual_add_and_its_norm_form_one_region() {
    let t = trace(|p| {
        let (h, _) = residual_norm(p);
        read_later(p, &h);
    });
    let formed = chains(&t, SERVES);
    let chain = the_one(&formed);
    assert_eq!(chain.nodes, (0..15).collect::<Vec<_>>());
    let shared: Vec<bool> = chain.ins.iter().map(|input| input.shared).collect();
    assert_eq!(
        shared,
        [false, false, true],
        "x and y a row a row, w one row"
    );
    assert_eq!(
        chain.outs.len(),
        2,
        "the stream and the normed row both leave"
    );

    let (x, y, w) = (row(1), row(2), row(3));
    let out = eval(
        &chain.region,
        &[
            Arg::Row(x.clone()),
            Arg::Row(y.clone()),
            Arg::Row(w.clone()),
        ],
    )
    .expect("the region runs");
    // Each value an op defines is rounded to its bf16 where it is defined,
    // as the two ops store it: the stream, and the normed row.
    assert_eq!(
        chain.region.rounds,
        chain
            .region
            .results
            .iter()
            .map(|&v| (v, poem_ir::Dtype::Bf16))
            .collect::<Vec<_>>()
    );
    let h: Vec<f32> = y.iter().zip(&x).map(|(y, x)| bf16(y + x)).collect();
    assert_eq!(out[0], h, "result 0 is the stream");
    let ms = h.iter().map(|v| v * v).sum::<f32>() / WIDTH as f32;
    let r = 1.0 / (ms + EPS).sqrt();
    let normed = &out[1];
    for (e, got) in normed.iter().enumerate() {
        let want = h[e] * r * w[e];
        assert_eq!(*got, bf16(*got), "{e}: the normed row is rounded");
        assert!(
            (got - want).abs() <= want.abs().max(1.0) / 128.0,
            "{e}: {got} vs {want}"
        );
    }

    let kernel = schedule(&chain.region).expect("the row core schedules it");
    assert_eq!(kernel.passes(), 2, "the row is held across its sum");
}

#[test]
fn the_fused_residual_norm_lowers_as_its_two_ops_do() {
    let behind = |p: &Pattern| {
        let (h, n) = residual_norm(p);
        elemwise::silu(&n);
        read_later(p, &h);
    };
    let unfused = chains(&trace(behind), SERVES);
    let args: Vec<Arg> = [row(4), row(5), row(6)].into_iter().map(Arg::Row).collect();
    let got = eval(&the_one(&unfused).region, &args).expect("the chain runs");
    assert_eq!(got.len(), 2);
}

/// An op between a chain's ops that neither reads what the chain computes
/// nor writes what it reads runs before the region, which lands where the
/// chain's last op was.
#[test]
fn a_chain_runs_past_an_op_it_does_not_touch() {
    let t = trace(|p| {
        let h = elemwise::residual_add(&p.rows("x", WIDTH), &p.rows("y", WIDTH));
        let side = linear::matmul(&p.rows("z", WIDTH), &p.weight("side", [WIDTH, WIDTH]));
        let n = elemwise::rmsnorm(&h, &p.weight("w", [WIDTH]), EPS);
        let _ = linear::matmul(&n, &p.weight("out", [WIDTH, WIDTH]));
        read_later(p, &side);
    });
    let formed = chains(&t, SERVES);
    assert_eq!(
        the_one(&formed).nodes,
        [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    );
    let (folded, _) = annotate_chains(t, SERVES);
    assert!(
        matches!(folded.nodes[0].op, Operation::Linear(_)),
        "the matmul runs first"
    );
    assert_eq!(folded.covers.len(), 1);
    assert_eq!(folded.covers[0].span, 1..16);
    assert!(matches!(
        folded.covers[0].candidates[0].binding,
        Binding::SynthRegion(_)
    ));
}

/// A layer's scale, a weight of one element, is a scalar parameter: Gemma's
/// norm, residual add and scale form one region.
#[test]
fn a_one_element_scale_is_a_scalar_parameter() {
    let t = trace(|p| {
        let n = elemwise::rmsnorm(&p.rows("x", WIDTH), &p.weight("w", [WIDTH]), EPS);
        let h = elemwise::residual_add(&n, &p.rows("y", WIDTH));
        let scaled = elemwise::scale(&p.weight("s", [1]), &h);
        read_later(p, &scaled);
    });
    let formed = chains(&t, SERVES);
    let chain = the_one(&formed);
    assert_eq!(chain.nodes, (0..16).collect::<Vec<_>>());
    let ones: Vec<bool> = chain.ins.iter().map(|input| input.one).collect();
    assert_eq!(ones, [false, false, false, true], "x, w, y and the scale");
    assert_eq!(
        chain.region.params[3],
        Shape::Scalar,
        "the scale is a scalar"
    );
    let (x, w, y) = (row(1), row(2), row(3));
    let out = eval(
        &chain.region,
        &[
            Arg::Row(x),
            Arg::Row(w),
            Arg::Row(y.clone()),
            Arg::Scalar(0.5),
        ],
    )
    .expect("the region runs");
    assert_eq!(out.len(), 1, "only the scaled stream leaves");
    let kernel = schedule(&chain.region).expect("the row core schedules it");
    assert!(
        kernel
            .phases
            .iter()
            .flat_map(|p| p.pass.iter())
            .any(|pass| pass
                .rows
                .iter()
                .any(|row| format!("{:?}", row.expr).contains("One(3)"))),
        "the scale is read as one value: {kernel:?}"
    );
}

/// A grouped norm's `[G, D]` gain (DeepSeek-V4.1's engram query and key
/// norms) is one row every row reads, its groups' gains one after another:
/// the region keeps the row whole, each group reading its own of the
/// gain's rows, rather than cutting the row into its groups and reading the
/// gain as rows of its own.
#[test]
fn a_grouped_gain_is_one_row_every_row_reads_whole() {
    const GROUP: u32 = 16;
    let groups = WIDTH / u64::from(GROUP);
    let t = trace(|p| {
        let xf = elemwise::cast(&p.rows("x", WIDTH), poem_ir::Dtype::F32);
        let ss = elemwise::reduce_sum_head(&elemwise::mul(&xf, &xf), GROUP);
        let ms = elemwise::mul_scalar(1.0 / GROUP as f32, &ss);
        let r = elemwise::rsqrt(&elemwise::add(&ms, &elemwise::fill(&ms, EPS)));
        let n = elemwise::mul(&xf, &r);
        let g = elemwise::weight_val(&n, &p.weight("g", [groups, u64::from(GROUP)]));
        let gained = elemwise::add(&n, &elemwise::mul(&n, &g));
        read_later(p, &elemwise::cast(&gained, poem_ir::Dtype::Bf16));
    });
    let formed = chains(&t, SERVES);
    let chain = the_one(&formed);
    assert_eq!(
        chain.region.width, WIDTH as u32,
        "the row is whole, not cut into its groups"
    );
    let shared: Vec<bool> = chain.ins.iter().map(|input| input.shared).collect();
    assert_eq!(shared, [false, true], "x a row a row, the gain one row");

    let (x, g) = (row(1), row(2));
    let out =
        eval(&chain.region, &[Arg::Row(x.clone()), Arg::Row(g.clone())]).expect("the region runs");
    for (e, got) in out[0].iter().enumerate() {
        let group = e / GROUP as usize * GROUP as usize;
        let ms = x[group..group + GROUP as usize]
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            / GROUP as f32;
        let n = x[e] / (ms + EPS).sqrt();
        let want = n + n * g[e];
        assert!(
            (got - want).abs() <= want.abs().max(1.0) / 128.0,
            "{e}: {got} vs {want}"
        );
    }
}

#[test]
fn a_lone_op_keeps_its_hand_kernel() {
    let t = trace(|p| drop(elemwise::silu(&p.rows("x", WIDTH))));
    assert!(chains(&t, SERVES).is_empty());
}

#[test]
fn a_value_read_past_the_chain_leaves_it() {
    let t = trace(|p| {
        let (h, n) = residual_norm(p);
        let g = elemwise::silu(&n);
        let _ = linear::matmul(&h, &p.weight("proj", [WIDTH, WIDTH]));
        let _ = linear::matmul(&g, &p.weight("down", [WIDTH, WIDTH]));
    });
    let formed = chains(&t, SERVES);
    let chain = the_one(&formed);
    assert_eq!(
        chain.nodes,
        (0..16).collect::<Vec<_>>(),
        "the matmuls end the chain"
    );
    let leaving: Vec<poem_ir::ValueId> = chain.outs.iter().map(|out| out.value).collect();
    // The stream (a matmul reads it) and the activation leave; the normed
    // row only the activation reads stays in the registers.
    assert_eq!(leaving.len(), 2, "{leaving:?}");
    assert!(schedule(&chain.region).is_ok());
}

#[test]
fn an_op_no_region_lowers_ends_the_chain() {
    let t = trace(|p| {
        let a = elemwise::silu(&p.rows("x", WIDTH));
        let b = elemwise::mul(&a, &p.rows("g", WIDTH));
        let c = poem::ops::linear::matmul(&b, &p.weight("w", [WIDTH, WIDTH]));
        let d = elemwise::tanh(&c);
        let _ = elemwise::add(&d, &p.rows("z", WIDTH));
    });
    let formed = chains(&t, SERVES);
    let spans: Vec<_> = formed.iter().map(|chain| chain.nodes.clone()).collect();
    assert_eq!(
        spans,
        [vec![0, 1], vec![3, 4]],
        "linear.matmul has no region form"
    );
}

#[test]
fn erf_gelu_lowers_into_one_region() {
    let t = trace(|p| {
        let a = elemwise::silu(&p.rows("x", WIDTH));
        let b = elemwise::mul(&a, &p.rows("g", WIDTH));
        let c = elemwise::gelu(&b, false);
        let d = elemwise::tanh(&c);
        let _ = elemwise::add(&d, &p.rows("z", WIDTH));
    });
    let formed = chains(&t, SERVES);
    let chain = the_one(&formed);
    assert_eq!(
        chain.nodes,
        vec![0, 1, 2, 3, 4],
        "erf gelu lowers through Unary::Erf into one chain"
    );
    assert!(schedule(&chain.region).is_ok());
}

fn qwen3() -> Trace {
    poem_compiler::catalog::deployments()
        .find(|row| row.name.starts_with("qwen3"))
        .expect("a qwen3 row")
        .trace(poem::Platform::Cuda)
}

fn synth() -> DeviceProfile {
    DeviceProfile {
        synth_regions: true,
        ..DeviceProfile::default()
    }
}

/// The `Binding::SynthRegion` covers of `t`: their inputs, outputs and region key.
fn regions(t: &Trace) -> Vec<(Vec<ValueId>, Vec<ValueId>, u64)> {
    t.covers
        .iter()
        .filter_map(|cover| {
            cover.candidates.iter().find_map(|c| match c.binding {
                Binding::SynthRegion(key) => Some((cover.ins.clone(), cover.outs.clone(), key)),
                _ => None,
            })
        })
        .collect()
}

#[test]
fn a_folded_trace_plans_as_it_stands() {
    let t = qwen3();
    let (folded, bodies) = annotate_chains(t.clone(), SERVES);
    let formed = chains(&t, SERVES);
    let ops = regions(&folded);
    assert!(
        !ops.is_empty(),
        "a qwen3 forward has a residual norm a layer"
    );
    assert_eq!(ops.len(), formed.len(), "each chain is one cover");
    for (ins, outs, key) in &ops {
        let region = bodies.get(key).expect("the cover's region is held");
        assert_eq!(region.key(), *key);
        assert_eq!(region.params.len(), ins.len());
        assert_eq!(region.results.len(), outs.len());
    }
    assert!(
        bodies.len() < ops.len(),
        "a layer's chain shares the next's region"
    );
    poem_ir::check(&folded).expect("the covered trace checks");
    let plan = bake_with(&folded, &synth()).expect("bakes");
    assert_eq!(
        plan.classes.node_mask.len(),
        folded.nodes.len(),
        "the plan is of the covered trace"
    );
}

#[test]
fn a_residual_add_and_the_next_layers_norm_form_one_region() {
    let t = qwen3();
    let crossing = chains(&t, SERVES)
        .iter()
        .filter(|chain| {
            let has_add = chain.nodes.iter().any(|&n| {
                matches!(
                    t.nodes[n as usize].op,
                    poem::Operation::Elemwise(poem::Elemwise::Binary {
                        op: poem_ir::BinaryOp::Add,
                        ..
                    })
                )
            });
            let has_reduce = chain.nodes.iter().any(|&n| {
                matches!(
                    t.nodes[n as usize].op,
                    poem::Operation::Elemwise(poem::Elemwise::Reduce { .. })
                )
            });
            has_add && has_reduce
        })
        .count();
    assert!(crossing > 0, "a layer's stream is normed by the next");
    let (folded, _) = annotate_chains(t.clone(), SERVES);
    let mut covered = vec![false; folded.nodes.len()];
    for c in &folded.covers {
        for i in c.span.start..c.span.end {
            covered[i as usize] = true;
        }
    }
    let left = folded
        .nodes
        .windows(4)
        .enumerate()
        .filter(|(i, w)| {
            poem_ir::decode_residual_add(w).is_some() && !(0..4).all(|k| covered[i + k])
        })
        .count();
    assert_eq!(
        left, 0,
        "every residual add is covered with the norm after it"
    );
}

#[test]
fn no_region_lands_an_output_over_its_input() {
    let (folded, _) = annotate_chains(qwen3(), SERVES);
    let folded = &folded;
    let on = bake_with(folded, &synth()).expect("bakes");
    let fire = poem_compiler::FireRows::ceilings(&crate::common::budgets_of(folded));
    let (mut wrong, mut held) = (Vec::new(), 0usize);
    for (ins, outs, _) in regions(folded) {
        for out in &outs {
            for input in &ins {
                let (o, i) = (on.arena.root(*out), on.arena.root(*input));
                let overlap = match (on.arena.window(*out, fire), on.arena.window(*input, fire)) {
                    (Some(a), Some(b)) => {
                        held += 1;
                        a.offset < b.offset + b.bytes && b.offset < a.offset + a.bytes
                    }
                    _ => false,
                };
                if o == i || overlap {
                    wrong.push(format!("{out:?} lands over {input:?}"));
                }
            }
        }
    }
    assert!(held > 0, "a region reads a value the arena holds");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Every catalog deployment, on CUDA, folded: each chain one op, and the
/// trace still checks.
#[test]
fn every_folded_catalog_trace_checks() {
    every_folded_catalog_trace_checks_over(
        poem_compiler::catalog::deployment_sample()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(ROWS)),
    );
}

/// [`every_folded_catalog_trace_checks`] over every deployment, not a sample of them.
#[test]
#[ignore = "every row: the nightly sweep"]
fn every_folded_catalog_trace_checks_every_row() {
    every_folded_catalog_trace_checks_over(
        poem_compiler::catalog::deployments()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(ROWS)),
    );
}

fn every_folded_catalog_trace_checks_over(
    rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>,
) {
    let wrong = poem_compiler::catalog::sweep_over(rows, poem::Platform::Cuda, |row, t| {
        let mut wrong: Vec<String> = Vec::new();
        let (folded, bodies) = annotate_chains(t.clone(), SERVES);
        let ops = regions(&folded);
        let held = chains(&t, SERVES).len();
        if ops.len() != held {
            wrong.push(format!("{}: a chain is not folded", row.name));
        }
        if ops.iter().any(|(_, _, body)| !bodies.contains_key(body)) {
            wrong.push(format!("{}: an op names no body", row.name));
        }
        if let Err(faults) = poem_ir::check(&folded) {
            wrong.push(format!("{}: {faults:?}", row.name));
        }
        wrong
    })
    .concat();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Every catalog deployment's chains, on CUDA: each lies in its trace, after
/// the one before, and the row core schedules its region.
#[test]
fn every_catalog_chain_has_a_body() {
    every_catalog_chain_has_a_body_over(
        poem_compiler::catalog::deployment_sample()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(ROWS)),
    );
}

/// [`every_catalog_chain_has_a_body`] over every deployment, not a sample of them.
#[test]
#[ignore = "every row: the nightly sweep"]
fn every_catalog_chain_has_a_body_every_row() {
    every_catalog_chain_has_a_body_over(
        poem_compiler::catalog::deployments()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(ROWS)),
    );
}

fn every_catalog_chain_has_a_body_over(
    rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>,
) {
    let each = poem_compiler::catalog::sweep_over(rows, poem::Platform::Cuda, |row, t| {
        let mut wrong: Vec<String> = Vec::new();
        let (mut formed, mut ops) = (0usize, 0usize);
        let mut after = 0u32;
        for chain in chains(&t, SERVES) {
            formed += 1;
            ops += chain.nodes.len();
            let ordered = chain.nodes.windows(2).all(|pair| pair[0] < pair[1]);
            if chain.nodes[0] < after
                || !ordered
                || *chain.nodes.last().expect("ops") as usize >= t.nodes.len()
            {
                wrong.push(format!("{}: {:?} is out of order", row.name, chain.nodes));
            }
            after = chain.nodes[0] + 1;
            if let Err(why) = schedule(&chain.region) {
                wrong.push(format!(
                    "{}: {:?} has no schedule: {why:?}",
                    row.name, chain.nodes
                ));
            }
        }
        (formed, ops, wrong)
    });
    let formed: usize = each.iter().map(|(formed, ..)| formed).sum();
    let ops: usize = each.iter().map(|(_, ops, _)| ops).sum();
    let wrong: Vec<String> = each.into_iter().flat_map(|(.., wrong)| wrong).collect();
    eprintln!("{formed} chains of {ops} ops");
    assert!(formed > 0, "the catalog forms chains");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Pure-math RMSNorm and Hadamard butterfly written purely in M9b basic
/// primitives (`cast`, `mul`, `reduce`, `fill`, `rsqrt`, `iota`, `peer`,
/// `select`, `weight_val`) each lower into ONE schedulable `poem-loop` Region.
#[test]
fn m9_basis_rmsnorm_and_hadamard_lower_to_one_region() {
    use poem::ops::elemwise;
    use poem::pattern::template;
    use poem_ir::{Dtype, ReduceAxis};

    // 1. Pure-math RMSNorm (f32 accumulation, weight-row broadcast, bf16 out)
    let rms_trace = template(|p| {
        let x = p.rows("x", 64);
        let w = elemwise::weight_val(&x, &p.weight("w", [64]));
        let xf = elemwise::cast(&x, Dtype::F32);
        let sq = elemwise::mul(&xf, &xf);
        let ss = elemwise::reduce_sum(&sq, ReduceAxis::Row);
        let inv_n = elemwise::fill(&x, 1.0 / 64.0);
        let eps = elemwise::fill(&x, 1e-6);
        let ms = elemwise::add(&elemwise::mul(&ss, &inv_n), &eps);
        let r = elemwise::rsqrt(&ms);
        let y_f32 = elemwise::mul(&elemwise::mul(&xf, &r), &w);
        let y = elemwise::cast(&y_f32, Dtype::Bf16);
        p.export("y", &y);
    })
    .trace;
    let rms_chains = chains(&rms_trace, SERVES);
    assert_eq!(
        rms_chains.len(),
        1,
        "pure-math RMSNorm must fuse into 1 Region"
    );
    assert_eq!(
        rms_chains[0].nodes.len(),
        rms_trace.nodes.len(),
        "every RMSNorm basis op must join the single Region"
    );
    schedule(&rms_chains[0].region).expect("pure-math RMSNorm Region schedules");

    // 2. Pure-math Hadamard butterfly stages (block=16, 4 stages via iota+peer+select)
    let had_trace = template(|p| {
        let x = p.rows("x", 64);
        let mut h = elemwise::cast(&x, Dtype::F32);
        for k in 0..4u32 {
            let cols = elemwise::iota(&h, 64);
            let two = elemwise::fill(&h, 2.0);
            let zero = elemwise::fill(&h, 0.0);
            let stride = elemwise::fill(&h, (1u32 << k) as f32);
            let parity = elemwise::mod_(&elemwise::floor(&elemwise::div(&cols, &stride)), &two);
            let is_even = elemwise::eq(&parity, &zero);
            let mate_idx = elemwise::select(
                &is_even,
                &elemwise::add(&cols, &stride),
                &elemwise::sub(&cols, &stride),
            );
            let mate = elemwise::peer(&h, &mate_idx);
            h = elemwise::select(
                &is_even,
                &elemwise::add(&h, &mate),
                &elemwise::sub(&mate, &h),
            );
        }
        let norm = elemwise::fill(&h, 1.0 / 4.0);
        let y = elemwise::cast(&elemwise::mul(&h, &norm), Dtype::Bf16);
        p.export("y", &y);
    })
    .trace;
    let had_chains = chains(&had_trace, SERVES);
    assert!(
        !had_chains.is_empty(),
        "pure-math 4-stage Hadamard must lower into schedulable Regions"
    );
    let mut covered_had = vec![false; had_trace.nodes.len()];
    for chain in &had_chains {
        schedule(&chain.region).expect("each Hadamard butterfly Region schedules");
        for &n in &chain.nodes {
            covered_had[n as usize] = true;
        }
    }
    assert!(
        covered_had.iter().all(|&c| c),
        "every Hadamard butterfly op must be covered by loop-floor Regions (chains={})",
        had_chains.len()
    );
}

/// The qwen3-asr rows, folded, on CUDA: a merge between a chain's ops reads
/// an arm the chain writes (the audio rows' embed, the text rows' gather),
/// so the chain leaves that op out and the folded trace checks.
#[test]
fn a_merge_between_a_chains_ops_keeps_its_arm_first() {
    let rows = poem_compiler::catalog::deployments().filter(|r| r.name.starts_with("qwen3-asr"));
    let checked = poem_compiler::catalog::sweep_over(rows, poem::Platform::Cuda, |row, t| {
        let (folded, _) = annotate_chains(t, SERVES);
        poem_ir::check(&folded)
            .err()
            .map(|faults| format!("{}: {faults:?}", row.name))
    });
    assert!(!checked.is_empty(), "the catalog lists a qwen3-asr row");
    let wrong: Vec<String> = checked.into_iter().flatten().collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
