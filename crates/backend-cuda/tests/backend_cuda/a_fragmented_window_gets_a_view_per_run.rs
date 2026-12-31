use backend_cuda::window::Windows;
use poem::Platform;
use poem_compiler::{Budget, CompiledModel, DeviceProfile, compile};
use poem_exec::fire::{WindowTable, fallback};
use poem_ir::Trace;

fn test_slots() -> backend_cuda::window::Slots {
    backend_cuda::window::Slots::new(64, 512, 8, 1, 4096, 2, 512, false)
}

/// Served with its MTP head and a place for an adapter: drafted rows and
/// adapted ones are classes of their own, which together leave a window owing
/// fallback rows.
const DEPLOYMENT: &str = "qwen35(drafter=mtp,size=d0p8b)-mtp-bf16-kv-bf16";

fn budget() -> Budget {
    Budget {
        max_lanes: 256,
        max_tokens: 8192,
        buckets: vec![
            1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
        ],
        readouts_per_lane: poem_compiler::arena::READOUTS_PER_LANE,
        lane_readouts: 0,
    }
}

fn deployment() -> (Trace, CompiledModel) {
    let trace = poem_compiler::catalog::deployment(DEPLOYMENT)
        .unwrap_or_else(|| panic!("`{DEPLOYMENT}` is in the catalog"))
        .with_places([("attn.o_proj", 16)], Platform::Cuda)
        .and_then(|adapting| adapting.recorded(Platform::Cuda))
        .unwrap_or_else(|refused| panic!("`{DEPLOYMENT}` traces: {}", refused.0));
    let compiled = compile(&trace, &budget(), &DeviceProfile::default())
        .unwrap_or_else(|refusal| panic!("`{DEPLOYMENT}` bakes: {refusal:?}"));
    assert!(
        !compiled.fallback.rows.is_empty(),
        "`{DEPLOYMENT}` owes fallback rows — that is the premise of this file",
    );
    (trace, compiled)
}

fn indptr(rows: &[u32]) -> Vec<i32> {
    let mut out = vec![0i32];
    for &n in rows {
        out.push(out[out.len() - 1] + n as i32);
    }
    out
}

#[test]
fn a_window_p4_promised_whole_is_still_a_bake_integrity_refusal() {
    let (plan, compiled) = deployment();

    let count = compiled.classes.classes.len();
    let ascending = WindowTable::new(
        (0..count)
            .map(|at| poem_exec::fire::ClassWindow {
                row_offset: at as u32,
                rows: 1,
                lane_offset: at as u32,
                lanes: 1,
            })
            .collect(),
    );

    let seated = compiled
        .template()
        .iter()
        .find(|region| {
            fallback::promised(&compiled, poem_ir::RowAxis::Tokens, region)
                && ascending.span(&region.mask).is_err()
        })
        .expect("some seated window is not an interval of the ascending order");
    assert_eq!(
        fallback::bound(&compiled, poem_ir::RowAxis::Tokens, &seated.mask),
        1
    );

    let refusal = Windows::of(
        &plan,
        &compiled,
        poem_ir::PerAxis::new([&ascending, &WindowTable::default(), &WindowTable::default()]),
        &indptr(&vec![1; count]),
        backend_cuda::window::Copies::off(),
        test_slots(),
        None,
    )
    .expect_err("a promise P4 made and this table broke");
    // Refused as a broken promise, the bound P4 counted named: not as a
    // window it wrote no fallback row for.
    let said = refusal.to_string();
    assert!(
        said.contains("where P4 counted 1 on the order it shipped"),
        "{said}"
    );
}
