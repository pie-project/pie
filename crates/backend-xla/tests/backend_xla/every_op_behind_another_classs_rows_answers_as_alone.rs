//! Every op behind another class's rows ([`crate::paired`]), each fire run
//! by the program its shape lowers to.

use backend_xla::{DeviceBoot, Xla};

use crate::paired::{Ran, Rig, fire_all};

struct Plugin;

impl Rig for Plugin {
    type Engine = Xla;
    const PLATFORM: poem::Platform = poem::Platform::Xla;
    const WAYS: usize = 1;
    const PATHS: &'static [Ran] = &[Ran::Plain];

    fn open(_way: usize) -> Self::Engine {
        Xla::new(DeviceBoot::default(), crate::common_dit::contract_for)
    }

    fn device() -> engine::Allowance {
        engine::Allowance::default()
    }

    fn ran(_engine: &mut Self::Engine, _way: usize) -> Ran {
        Ran::Plain
    }
}

#[test]
fn every_op_behind_another_classs_rows_answers_as_alone() {
    let Some(_device) = crate::common_dit::device() else {
        return;
    };
    fire_all::<Plugin>();
}
