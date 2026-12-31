#![cfg(target_vendor = "apple")]
//! Every op behind another class's rows ([`crate::paired`]).

use backend_metal::{DeviceBoot, Metal, Top};

use crate::paired::{Ran, Rig, fire_all};

struct Suite;

impl Rig for Suite {
    type Engine = Metal;
    const PLATFORM: poem::Platform = poem::Platform::Metal;
    const WAYS: usize = 1;
    /// Metal encodes every fire.
    const PATHS: &'static [Ran] = &[Ran::Plain];

    fn open(_way: usize) -> Metal {
        let boot = DeviceBoot {
            top: Some(Top::EveryRung),
            ..DeviceBoot::default()
        };
        Metal::new(boot, |trace, path| {
            let source = ztensor::Source::open(path).map_err(|why| why.to_string())?;
            poem::import::own_contract(&source, &trace.params, 1, poem::Platform::Metal)
                .map_err(|why| why.to_string())
        })
    }

    fn device() -> engine::Allowance {
        engine::Allowance::WHOLE
    }

    fn ran(_engine: &mut Metal, _way: usize) -> Ran {
        Ran::Plain
    }
}

#[test]
fn every_op_behind_another_classs_rows_answers_as_alone() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    fire_all::<Suite>();
}

#[test]
fn a_set_that_reads_no_page_answers_without_one() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    crate::pageless::fire_all::<Suite>();
}

#[test]
fn a_set_that_names_no_record_answers_beside_one_that_does() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    crate::pageless::fire_recordless::<Suite>();
}

#[test]
fn a_lane_folding_behind_its_rows_answers_as_one_folding_them_all() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    crate::folds::fold_all::<Suite>();
}

#[test]
fn a_result_over_what_it_reads_answers_as_one_apart() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    crate::paired::over_all::<Suite>();
}

#[test]
fn a_fork_inside_a_page_answers_as_one_that_shares_nothing() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    crate::forks::fork_all::<Suite>();
}

#[test]
fn a_lane_answers_the_same_whatever_stands_beside_it() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    crate::paired::beside_all::<Suite>();
}
