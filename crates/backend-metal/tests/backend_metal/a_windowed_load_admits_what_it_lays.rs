#![cfg(target_vendor = "apple")]

use backend_metal::{Boot, Fault, Shell, Top, store::accounting::Need, store::pool::mapped_bytes};
use engine::memory::Class;
use poem::{Dtype, Platform};
use poem_compiler::Budget;

use super::a_scattered_pool_serves_the_same_logits::{Fixture, fixture_from};

fn mixed_window() -> Fixture {
    let model = "qwen3-micro-text";
    let package = poem_compiler::catalog::package_of(model).unwrap();
    let (source, text) = package
        .files()
        .find(|(name, _)| name.ends_with("qwen3_micro.poem"))
        .unwrap();
    let mixed = text
        .replace("kv, scaling):", "kv, scaling, l):")
        .replace("kv_dt), scaling)", "kv_dt), scaling, l)")
        .replace("scores = True", "window = 128 if l == 0 else None");
    let files: Vec<_> = package
        .files()
        .map(|(name, text)| (name, if name == source { mixed.as_str() } else { text }))
        .collect();
    let package = poem::star::Package::new(package.name(), &files).unwrap();
    let deploy = poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16);
    let trace = package
        .trace(model, &deploy, model, Platform::Metal)
        .unwrap();
    fixture_from(trace, "qwen3-micro-mixed-window")
}

#[test]
fn a_windowed_load_admits_what_it_lays() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let fixture = mixed_window();
    let load = |context, allowance| {
        let allowance = engine::Allowance {
            budget: Some(allowance),
        };
        Shell::prepare(Boot {
            trace: fixture.trace.clone(),
            contract: &fixture.contract,
            checkpoint: &fixture.container,
            budget: Budget::new(4, 64),
            patches: None,
            voxels: None,
            profile: None,
            page_size: 32,
            context,
            context_fits: false,
            slots: 1,
            kv_budget: None,
            allowance,
            runahead: engine::runahead::Runahead::F1,
            residency: backend_metal::ResidencyPlan::default(),
            profiles: None,
            top: Top::EveryRung,
            measure: engine::rates::Measuring::Skip,
        })?
        .load_for_runtime()
    };

    let probe = load(256, 256 << 20).expect("the miniature lays a mixed pool");
    let layout = probe.pool_layout();
    let list = layout.list.expect("the global KV list");
    assert!(layout.ring_pieces > 0, "the windowed layer has a ring");
    assert!(layout.fixed.is_none() && layout.rs.is_none());
    drop(probe);

    // End the global KV list at the last slot of a chunk and the state at a
    // segment boundary, so one more page needs room below the activation.
    let fixed = 1 + layout.tables + 2 * layout.ring_pieces + 1;
    let bottom = (fixed + 2).next_multiple_of(layout.segment_chunks);
    let context = (bottom - fixed) * list.per_chunk * layout.page_size;
    let probe = load(context, 256 << 20).expect("the fire at the test context");
    let total = bottom + probe.pool_layout().act_span();
    let model = probe.ledger().bytes(Class::Model);
    drop(probe);
    let weights = model - u64::from(layout.tables) * layout.chunk_bytes;
    let mapped = mapped_bytes(layout.chunk_bytes, total, total);
    // The layout trims a whole chunk when the last chunk ends inside a tile.
    let tail = u64::from(mapped != u64::from(total) * layout.chunk_bytes);
    let allowance = weights + mapped + tail * layout.chunk_bytes;

    let shell = load(context, allowance).expect("one sequence and the fire fit exactly");
    let laid = shell.pool_layout();
    assert_eq!(laid.bottom_chunks(), bottom);
    assert_eq!(shell.paging().context(), context);
    let placed = weights + mapped_bytes(laid.chunk_bytes, laid.total_chunks, total);
    let ledger = shell.ledger();
    assert!(ledger.bytes(Class::Model) + ledger.bytes(Class::Fire) <= placed);
    assert!(placed <= allowance);

    drop(shell);

    assert!(
        matches!(
            load(context + layout.page_size, allowance),
            Err(Fault::DoesNotFit { .. } | Fault::FitShort(_))
        ),
        "one more global page does not fit"
    );
    let need = Need::of(&fixture.trace, context, u64::MAX, 0, false).unwrap();
    let state_bytes = u64::from(bottom - layout.tables) * laid.chunk_bytes;
    assert_eq!(need.pool, state_bytes);
}
