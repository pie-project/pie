//! A load's bind walk submits no feed: a lane's guest input cast into its
//! seat is bound by the walk and run by none of its fires, however many
//! shapes it walks, and fed from the pool: the walk takes no memory past the
//! load's.

use poem::ops::{elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, InputAxis, StateRows, trace_hybrid};
use poem_compiler::Budget;

use crate::backend::{self, Boot, Shell};

/// A program whose lanes read a bf16 row input: a cell a fire's feed casts
/// into its seat.
struct RowInput;

impl ForwardHybrid for RowInput {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = inputs.input("rows", Dtype::Bf16, InputAxis::Row, 8, None);
        let y = gather::gather_rows(&elemwise::add(&x, &x), &inputs.readout_rows());
        poem::output("logits", &y, None);
    }
}

#[test]
fn a_bind_walk_submits_no_feed_of_its_fires() {
    // (the load's rates left to their estimates: the walk is what it tests)
    let device = backend::DeviceBoot {
        measure: engine::rates::Measuring::Skip,
        ..crate::gpu::device_boot()
    };
    if crate::gpu::bound(&device).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let trace = trace_hybrid("row-input", &RowInput, backend::PLATFORM);
    let dir = std::env::temp_dir().join(format!(
        "pie-{}-walk-feeds-{}",
        backend::NAME,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("none.zt");
    ztensor::Writer::create(&container)
        .expect("the container opens")
        .finish()
        .expect("the container closes");
    let contract = {
        let source = ztensor::Source::open(&container).expect("the container opens");
        poem::import::Builder::new(&source, 1, backend::PLATFORM)
            .build()
            .expect("the contract builds")
    };
    let shell = Shell::load(Boot {
        trace,
        contract: &contract,
        checkpoint: &container,
        budget: Budget::new(4, 16),
        patches: None,
        voxels: None,
        profile: None,
        page_size: 16,
        context: 16,
        declared: None,
        slots: 2,
        runahead: engine::runahead::Runahead::F1,
        device: &device,
        residency: engine::load::Residency {
            device: crate::gpu::share(),
            ..engine::load::Residency::default()
        },
        handed: None,
        check: None,
        places_programs: false,
    });
    let _ = std::fs::remove_dir_all(&dir);
    let mut shell = shell.expect("the load");
    let fed = shell.feeds_submitted();
    let takes = |shell: &Shell| backend_gpu::backend::Context::books(shell.device()).takes();
    let taken = takes(&shell);
    let walked = shell.walk_binds().expect("the bind walk");
    assert_eq!(takes(&shell), taken, "the walk made reservations");
    // (a backend that keeps nothing per set of views walks no binds)
    if walked == 0 {
        return;
    }
    let submitted = shell.feeds_submitted() - fed;
    assert_eq!(
        submitted, 0,
        "a bind walk of {walked} fires submitted {submitted} feeds"
    );
}
