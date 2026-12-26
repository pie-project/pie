//! Every op behind another class's rows ([`crate::paired`]): its fires walked
//! over cut pointers, walked as a recorded body is laid, and replayed.

use backend_cuda::{DeviceBoot, Graphs, Knobs};

use crate::paired::{Ran, Rig, fire_all};

struct Cuda;

const WAYS: [Graphs; 3] = [Graphs::Off, Graphs::Shaped, Graphs::On];

thread_local! {
    /// The bodies replayed up to the last fire asked after.
    static HITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

impl Rig for Cuda {
    type Engine = backend_cuda::Cuda;
    const PLATFORM: poem::Platform = poem::Platform::Cuda;
    const WAYS: usize = WAYS.len();
    const PATHS: &'static [Ran] = &[Ran::Plain, Ran::Bodied, Ran::Replayed];

    fn open(way: usize) -> Self::Engine {
        HITS.set(0);
        let boot = DeviceBoot {
            knobs: Knobs {
                pin: Some((WAYS[way], None)),
                ..Knobs::default()
            },
            ..DeviceBoot::default()
        };
        backend_cuda::open(boot, crate::common_encoder::contract_for).expect("the engine opens")
    }

    fn device() -> engine::Allowance {
        engine::Allowance::default()
    }

    fn ran(engine: &mut Self::Engine, way: usize) -> Ran {
        let hits = engine
            .shell()
            .expect("a loaded engine")
            .body_stats()
            .tally
            .hits;
        let replayed = hits > HITS.replace(hits);
        match WAYS[way] {
            Graphs::Off => Ran::Plain,
            _ if replayed => Ran::Replayed,
            _ => Ran::Bodied,
        }
    }
}

#[test]
fn every_op_behind_another_classs_rows_answers_as_alone() {
    if !crate::common::require_device() {
        return;
    }
    fire_all::<Cuda>();
}
