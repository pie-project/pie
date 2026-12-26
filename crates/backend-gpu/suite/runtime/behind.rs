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
    const LACKS: &'static [&'static str] = &[
        "elemwise.bit_unpack",
        "attn.kv_ends",
        "attn.window_sink",
        "attn.replay_floor",
        "ssm.dyn_conv",
    ];
    /// Every fire walked, and where the backend records, its fires kept.
    const WAYS: usize = if RECORDS { 2 } else { 1 };
    const PATHS: &'static [Ran] = if RECORDS {
        &[Ran::Plain, Ran::Bodied, Ran::Replayed]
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
        let shell = shell(engine);
        let kept = shell.recorded_serving() > 0;
        // A replayed fire encodes no dispatch of its own.
        match shell.walked_serving() {
            (0, _) => Ran::Replayed,
            _ if kept => Ran::Bodied,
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
fn a_lane_folding_behind_its_rows_answers_as_one_folding_them_all() {
    if crate::gpu::bound(&crate::gpu::device_boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    crate::folds::fold_all::<Suite>();
}
