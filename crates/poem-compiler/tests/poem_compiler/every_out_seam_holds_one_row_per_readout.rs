use poem::{Dim, Platform, Ty};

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

/// The engine reads the `out` seam by readout index: a lane's rows in the
/// readback are `readout_first..readout_first + readout_count`, counted over
/// the fire's readouts, not its tokens. A tokens-shaped `out` therefore hands
/// a prefill's `Readout::Last` row 0 of the plane, the prompt's first
/// position. Every head reads its `readout_rows` before the `lm_head`, so the
/// seam carries exactly one row per readout, or pools each lane to one row
/// first (a reranker's last token: `gather.segment_pool`), so it carries one
/// row a lane, which the engine binds at the lane's index.
#[test]
fn every_out_seam_holds_one_row_per_readout() {
    every_out_seam_holds_one_row_per_readout_over(
        poem_compiler::catalog::sample()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(ROWS)),
    );
}

/// [`every_out_seam_holds_one_row_per_readout`] over every row and split the catalog builds, not a sample of them.
#[test]
#[ignore = "every row: the nightly sweep"]
fn every_out_seam_holds_one_row_per_readout_every_row() {
    every_out_seam_holds_one_row_per_readout_over(
        poem_compiler::catalog::every()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(ROWS)),
    );
}

fn every_out_seam_holds_one_row_per_readout_over(
    rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>,
) {
    let mut faults = Vec::new();
    let mut seen = 0usize;

    for row in rows {
        let trace = row.trace(Platform::Cuda);
        for out in trace.outputs.iter().filter(|s| s.name == "logits") {
            for value in out.values() {
                seen += 1;
                let rows = match &trace.values[value.0 as usize].ty {
                    Ty::Tensor { shape, .. } => shape.first().copied(),
                    Ty::Struct(_) => None,
                };
                if !matches!(rows, Some(Dim::Readouts | Dim::Lanes)) {
                    faults.push(format!(
                        "`{}` lands its `out` seam over {rows:?} rows: the engine reads \
                         that plane by readout index, so a prefill's last-token logits \
                         come from row 0; the head owes a `gather_rows` over \
                         `readout_rows` (or a pool to one row a lane) first",
                        row.name,
                    ));
                }
            }
        }
    }

    assert!(seen > 0, "no catalog deployment lands an `out` seam");
    assert!(faults.is_empty(), "\n{}\n", faults.join("\n"));
}
