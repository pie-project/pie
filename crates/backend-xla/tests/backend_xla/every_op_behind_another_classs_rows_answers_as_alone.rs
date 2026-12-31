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
    const LACKS: &'static [&'static str] = &["attn.voxel_window"];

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

#[test]
fn a_set_that_reads_no_page_answers_without_one() {
    let Some(_device) = crate::common_dit::device() else {
        return;
    };
    crate::pageless::fire_all::<Plugin>();
}

#[test]
fn a_set_that_names_no_record_answers_beside_one_that_does() {
    let Some(_device) = crate::common_dit::device() else {
        return;
    };
    crate::pageless::fire_recordless::<Plugin>();
}

#[test]
fn a_lane_folding_behind_its_rows_answers_as_one_folding_them_all() {
    let Some(_device) = crate::common_dit::device() else {
        return;
    };
    crate::folds::fold_all::<Plugin>();
}

#[test]
fn a_result_over_what_it_reads_answers_as_one_apart() {
    let Some(_device) = crate::common_dit::device() else {
        return;
    };
    crate::paired::over_all::<Plugin>();
}

#[test]
fn a_fork_inside_a_page_answers_as_one_that_shares_nothing() {
    let Some(_device) = crate::common_dit::device() else {
        return;
    };
    crate::forks::fork_all::<Plugin>();
}

#[test]
fn a_lane_answers_the_same_whatever_stands_beside_it() {
    let Some(_device) = crate::common_dit::device() else {
        return;
    };
    crate::paired::beside_all::<Plugin>();
}
