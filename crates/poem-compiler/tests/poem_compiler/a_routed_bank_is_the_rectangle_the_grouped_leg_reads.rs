use poem::{Def, Dim, Linear, Operation, Platform, Trace, Ty, ValueId};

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

fn width(trace: &Trace, v: ValueId) -> Option<u64> {
    match &trace.values[v.0 as usize].ty {
        Ty::Tensor { shape, .. } => match shape.last() {
            Some(Dim::Const(w)) => Some(*w),
            _ => None,
        },
        _ => None,
    }
}

fn declared(trace: &Trace, v: ValueId) -> Option<Vec<u64>> {
    match trace.values[v.0 as usize].def {
        Def::Weight(at) => Some(trace.params[at as usize].shape.clone()),
        _ => None,
    }
}

#[test]
fn a_routed_bank_is_the_rectangle_the_grouped_leg_reads() {
    a_routed_bank_is_the_rectangle_the_grouped_leg_reads_over(
        poem_compiler::catalog::sample()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(ROWS)),
    );
}

/// [`a_routed_bank_is_the_rectangle_the_grouped_leg_reads`] over every row and split the catalog builds, not a sample of them.
#[test]
#[ignore = "every row: the nightly sweep"]
fn a_routed_bank_is_the_rectangle_the_grouped_leg_reads_every_row() {
    a_routed_bank_is_the_rectangle_the_grouped_leg_reads_over(
        poem_compiler::catalog::every()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(ROWS)),
    );
}

fn a_routed_bank_is_the_rectangle_the_grouped_leg_reads_over(
    rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>,
) {
    let rows: Vec<_> = rows.collect();
    let swept = crate::common::sweep_each(&rows, Platform::Cuda, |row, trace| {
        let mut faults = Vec::new();
        let mut checked = 0usize;
        for node in &trace.nodes {
            let Operation::Linear(Linear::IndexedMatmul {
                x,
                bank,
                y,
                bias: None,
                quantized: false,
                quant: None,
                ..
            }) = &node.op
            else {
                continue;
            };
            if matches!(trace.values[bank.0 as usize].def, Def::Bank(_)) {
                continue;
            }
            let (Some(bank_shape), Some(k), Some(n)) = (
                declared(&trace, *bank),
                width(&trace, *x),
                width(&trace, *y),
            ) else {
                faults.push(format!(
                    "`{}`: a routed select whose bank is not a declared weight, or whose \
                     activation and result are not constant-width rectangles — the grouped \
                     leg reads its expert count off exactly those three",
                    row.name,
                ));
                continue;
            };
            checked += 1;
            match bank_shape.as_slice() {
                [experts, bank_n, bank_k] => {
                    if *bank_n != n || *bank_k != k {
                        faults.push(format!(
                            "`{}`: a routed bank of {bank_shape:?} against a {k}-wide \
                             activation and a {n}-wide result. The grouped leg wants \
                             `[experts, {n}, {k}]`, which reaches it as rows of \
                             {}; this one falls back to the GEMV and the family \
                             keeps the per-route read",
                            row.name,
                            n * k,
                        ));
                    } else if *experts == 0 {
                        faults.push(format!("`{}`: a routed bank of no experts", row.name));
                    }
                }
                other => faults.push(format!(
                    "`{}`: a routed bank declared {other:?}, not the three-axis \
                     `[experts, N, K]` the grouped leg divides",
                    row.name,
                )),
            }
        }
        (faults, checked)
    });
    let checked: usize = swept.iter().map(|(_, checked)| checked).sum();
    let faults: Vec<String> = swept.into_iter().flat_map(|(faults, _)| faults).collect();

    assert!(
        checked > 0,
        "no catalog deployment traces a routed select, so this gate proved nothing — either the \
         MoE families left the catalog or the op was renamed"
    );
    assert!(faults.is_empty(), "\n{}\n", faults.join("\n"));
}
