//! What a lane leaves unfolded, over the paired fires' programs
//! (`backend-gpu/suite/folds.rs`). Skipped without a PJRT plugin.

use backend_xla::{DeviceBoot, Xla};

use crate::paired::{Ran, Rig};

struct Plugin;

impl Rig for Plugin {
    type Engine = Xla;
    const PLATFORM: poem::Platform = poem::Platform::Xla;
    const WAYS: usize = 1;
    const PATHS: &'static [Ran] = &[Ran::Plain];

    fn open(_way: usize) -> Xla {
        Xla::new(DeviceBoot::default(), crate::common_dit::contract_for)
    }

    fn device() -> engine::Allowance {
        engine::Allowance::default()
    }

    fn ran(_engine: &mut Xla, _way: usize) -> Ran {
        Ran::Plain
    }
}

#[test]
fn a_lane_folding_behind_its_rows_answers_as_one_folding_them_all() {
    let Some(_device) = crate::common_dit::device() else {
        return;
    };
    crate::folds::fold_all::<Plugin>();
}
