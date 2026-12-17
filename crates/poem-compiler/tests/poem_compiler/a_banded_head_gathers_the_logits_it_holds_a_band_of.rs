use poem::{Collective, Def, Dim, Linear, Operation, Platform, Split, Trace, Ty, ValueId};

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

fn banded(trace: &Trace, w: ValueId) -> bool {
    match trace.values[w.0 as usize].def {
        Def::Weight(at) => matches!(trace.params[at as usize].shard, Split::Cut { axis: 0, .. }),
        _ => false,
    }
}

fn readouts(trace: &Trace, v: ValueId) -> bool {
    matches!(
        &trace.values[v.0 as usize].ty,
        Ty::Tensor { shape, .. } if shape.first() == Some(&Dim::Readouts)
    )
}

/// One sweep traces every listed deployment and a sample of the splits once,
/// on the catalog's threads: a split owes the gather its banded head implies,
/// a single rank owes none.
#[test]
fn a_banded_head_gathers_the_logits_it_holds_a_band_of_every_case() {
    gathers(
        poem_compiler::catalog::sample()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(ROWS)),
    );
}

/// [`a_banded_head_gathers_the_logits_it_holds_a_band_of_every_case`] over
/// every split the catalog builds, not a sample of them.
#[test]
#[ignore = "every row: the nightly sweep"]
fn a_banded_head_gathers_the_logits_it_holds_a_band_of_every_row() {
    gathers(
        poem_compiler::catalog::every()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(ROWS)),
    );
}

fn gathers(rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>) {
    let faults: Vec<String> =
        poem_compiler::catalog::sweep_over(rows, Platform::Cuda, |row, trace| {
            if row.deploy.tp > 1 {
                a_banded_head_gathers_the_logits_it_holds_a_band_of(row, &trace)
            } else {
                a_single_rank_gathers_nothing(row, &trace)
            }
        })
        .concat();
    assert!(faults.is_empty(), "\n{}\n", faults.join("\n"));
}

fn a_banded_head_gathers_the_logits_it_holds_a_band_of(
    row: &poem_compiler::catalog::Deployment,
    trace: &Trace,
) -> Vec<String> {
    let mut faults = Vec::new();

    let gathered: Vec<ValueId> = trace
        .nodes
        .iter()
        .filter_map(|node| match &node.op {
            Operation::Collective(Collective::AllGather { x, .. }) => Some(*x),
            _ => None,
        })
        .collect();

    // A vocab-banded head may apply elementwise logit post-ops (e.g.
    // pure-math softcap: Fill + Binary(Mul) + Cast + Unary(Tanh) + Fill + Binary(Mul) + Cast)
    // locally on each rank's vocab band before the AllGather.
    let reaches_gather = |start: ValueId| -> bool {
        let mut cur = start;
        for _ in 0..16 {
            if gathered.contains(&cur) {
                return true;
            }
            let next = trace.nodes.iter().find_map(|node| match &node.op {
                Operation::Elemwise(poem::Elemwise::Unary { x, y, .. }) if *x == cur => Some(*y),
                Operation::Elemwise(poem::Elemwise::Binary { x, y, z, .. })
                    if *x == cur || *y == cur =>
                {
                    Some(*z)
                }
                Operation::Elemwise(poem::Elemwise::Cast { x, y }) if *x == cur => Some(*y),
                _ => None,
            });
            let Some(n) = next else {
                break;
            };
            cur = n;
        }
        false
    };

    for node in &trace.nodes {
        let Operation::Linear(Linear::Matmul {
            act,
            w,
            y,
            quant: None,
            logits: true,
            ..
        }) = &node.op
        else {
            continue;
        };
        if !banded(trace, *w) {
            continue;
        }
        if !reaches_gather(*y) {
            faults.push(format!(
                "`{}` reads out through a vocab-banded head and nothing gathers \
                 the result: this rank lands only its columns of the logits, so \
                 the readout owes an `all_gather` before anything reads them",
                row.name,
            ));
        }
        if !readouts(trace, *act) {
            faults.push(format!(
                "`{}` feeds its vocab-banded head every row of the fire: the \
                 gather then carries rows x vocab across the world for a prefill \
                 whose rows nobody reads out, and the engine reads the `out` seam \
                 by readout index, so the head owes a `gather_rows` over \
                 `readout_rows` first",
                row.name,
            ));
        }
    }
    faults
}

fn a_single_rank_gathers_nothing(
    row: &poem_compiler::catalog::Deployment,
    trace: &Trace,
) -> Vec<String> {
    let gathers = trace
        .nodes
        .iter()
        .filter(|node| {
            matches!(
                &node.op,
                Operation::Collective(Collective::AllGather { .. })
            )
        })
        .count();
    if gathers == 0 {
        return Vec::new();
    }
    vec![format!(
        "`{}` ships one rank and gathers {gathers} time(s); a gather over a \
         world of one is a copy nobody asked for",
        row.name,
    )]
}
