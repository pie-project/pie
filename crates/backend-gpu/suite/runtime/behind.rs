//! Every op behind another class's rows ([`crate::paired`]), its fires
//! walked and replayed.

use crate::backend;
use crate::paired::{Ran, Rig, fire_all};

/// Whether the backend keeps a fire's commands to replay.
const RECORDS: bool = <backend::Api as backend_gpu::serve::Serve>::RECORDS;

pub struct Suite;

impl Rig for Suite {
    type Engine = backend::Engine;
    const PLATFORM: poem::Platform = backend::PLATFORM;
    /// Every fire walked, and where the backend records, its bodies replayed:
    /// the load alone records them, so no fire served is walked to be kept.
    const WAYS: usize = if RECORDS { 2 } else { 1 };
    const PATHS: &'static [Ran] = if RECORDS {
        &[Ran::Plain, Ran::Replayed]
    } else {
        &[Ran::Plain]
    };

    fn open(_way: usize) -> Self::Engine {
        backend::Engine::new(
            crate::gpu::fires_stated(crate::gpu::device_boot()),
            |trace, path| {
                let source = ztensor::Source::open(path).map_err(|why| why.to_string())?;
                poem::import::own_contract(&source, &trace.params, 1, backend::PLATFORM)
                    .map_err(|why| why.to_string())
            },
        )
    }

    fn device() -> engine::Allowance {
        crate::gpu::share()
    }

    fn loaded(engine: &mut Self::Engine, way: usize) {
        if way == 0 {
            shell(engine).walk_every_fire();
        }
    }

    fn ran(engine: &mut Self::Engine, _way: usize) -> Ran {
        // A replayed fire encodes no dispatch of its own.
        match shell(engine).walked_serving() {
            (0, _) => Ran::Replayed,
            _ => Ran::Plain,
        }
    }
}

fn shell(engine: &mut backend::Engine) -> &mut backend::Shell {
    engine.shell_mut().expect("a loaded engine")
}

#[test]
fn every_op_behind_another_classs_rows_answers_as_alone() {
    if crate::gpu::bound(&crate::gpu::device_boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    fire_all::<Suite>();
}

#[test]
fn a_set_that_reads_no_page_answers_without_one() {
    if crate::gpu::bound(&crate::gpu::device_boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    crate::pageless::fire_all::<Suite>();
}

#[test]
fn a_set_that_names_no_record_answers_beside_one_that_does() {
    if crate::gpu::bound(&crate::gpu::device_boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    crate::pageless::fire_recordless::<Suite>();
}

#[test]
fn a_lane_folding_behind_its_rows_answers_as_one_folding_them_all() {
    if crate::gpu::bound(&crate::gpu::device_boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    crate::folds::fold_all::<Suite>();
}

#[test]
fn a_served_adapter_answers_its_own_lanes() {
    if crate::gpu::bound(&crate::gpu::device_boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    crate::served::serve_all::<Suite>();
}

#[test]
fn a_result_over_what_it_reads_answers_as_one_apart() {
    if crate::gpu::bound(&crate::gpu::device_boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    crate::paired::over_all::<Suite>();
}

#[test]
fn a_fork_inside_a_page_answers_as_one_that_shares_nothing() {
    if crate::gpu::bound(&crate::gpu::device_boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    crate::forks::fork_all::<Suite>();
}

#[test]
fn a_lane_answers_the_same_whatever_stands_beside_it() {
    if crate::gpu::bound(&crate::gpu::device_boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    crate::paired::beside_all::<Suite>();
}
