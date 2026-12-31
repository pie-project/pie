#![cfg(feature = "rocm")]
//! A shell dropped leaves the queues where its load found them: load after load in one
//! process leaves KFD's list of the process's queues where the first single
//! load's drop left it (at most one queue past the two-shell drop's: HIP
//! opens one lazily and pools it), HIP's rule (`kfd::save_areas`) flat and never under the
//! list, and the save areas the free figure holds back (`kfd::held`) flat
//! with them. A reloading server keeps the device memory its first load
//! found.

use crate::common::Weights;
use std::path::Path;

use crate::common::micro::{self, CONTEXT};
use backend_cuda::kernels_cuda::hip::kfd;
use backend_cuda::{Graphs, Shell};

const LANES: u32 = 4;
const CYCLES: usize = 4;

fn load(trace: &poem::Trace, path: &Path) -> Shell {
    let slots = 2 * LANES + 1;
    micro::load(
        trace,
        path,
        (LANES, 64),
        CONTEXT,
        slots,
        micro::pinned(Graphs::On),
    )
}

/// (KFD's listed queues, HIP's rule's queues, the bytes the free figure
/// holds back for them), now.
fn queues() -> (Option<u32>, u32, u64) {
    let ruled = kfd::save_areas(u32::MAX).expect("the rule's save areas read");
    let held = kfd::held().expect("the held save areas read");
    (kfd::listed_queues(), ruled.queues, held.bytes())
}

/// HIP's rule never counts fewer queues than KFD lists, where its list is
/// this process's: the free figure it sizes a flat range by is never more
/// than the card has.
fn at_least_listed(at: &str, (listed, ruled, _): (Option<u32>, u32, u64)) {
    if let Some(listed) = listed {
        assert!(
            ruled >= listed,
            "{at}: HIP's rule counts {ruled} queues and KFD lists {listed}"
        );
    }
}

#[test]
fn a_dropped_shell_takes_its_queues_with_it() {
    if !crate::common::require_device() {
        return;
    }
    let trace = micro::trace("queues-micro");
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 2207).write(dir.path());
    // Two shells at once: the most streams that copy at once.
    let (one, two) = (load(&trace, &path), load(&trace, &path));
    at_least_listed("two shells live", queues());
    drop((one, two));
    let first = queues();
    at_least_listed("both dropped", first);
    // One single-shell load first: HIP opens a hardware queue lazily, for a
    // stream the two shells' never took, and pools it once its stream is
    // destroyed, so the first single load may leave one queue (and its save
    // area) past the two-shell drop's. Bounded here, at one; every reload
    // after it must leave exactly what this one left.
    let warm = {
        drop(load(&trace, &path));
        queues()
    };
    eprintln!("after the two-shell drop {first:?}, after one warm reload {warm:?}");
    at_least_listed("warm reload dropped", warm);
    let area = kfd::save_areas(u32::MAX)
        .expect("the rule's save areas read")
        .area();
    if let (Some(warm_listed), Some(first_listed)) = (warm.0, first.0) {
        assert!(
            warm_listed <= first_listed + 1,
            "the warm reload's drop left {warm_listed} queues listed, past the two-shell drop's \
             {first_listed} by more than HIP's one lazily opened queue"
        );
    }
    assert!(
        warm.2 <= first.2 + area,
        "the warm reload's drop left {} save-area bytes held, past the two-shell drop's {} by more \
         than one queue's {area}",
        warm.2,
        first.2
    );
    for cycle in 0..CYCLES {
        let shell = load(&trace, &path);
        at_least_listed(&format!("reload {cycle} live"), queues());
        drop(shell);
        let now = queues();
        eprintln!("after reload {cycle}'s drop (listed, ruled, held bytes): {now:?}");
        at_least_listed(&format!("reload {cycle} dropped"), now);
        assert_eq!(
            now, warm,
            "reload {cycle}'s drop left the queues or their save areas grown past the warm reload's"
        );
    }
}
