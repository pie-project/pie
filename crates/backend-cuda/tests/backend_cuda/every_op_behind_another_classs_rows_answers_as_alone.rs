//! Every op behind another class's rows ([`crate::paired`]): its fires walked
//! over cut pointers; or walked as a body is laid, recorded, and replayed when
//! its composition comes again.

use backend_cuda::{DeviceBoot, EveryRung, Graphs, Knobs};

use crate::paired::{Launched, LetOff, ROWS, Ran, Rig, fire_all};

struct Cuda;

/// What a case's engine may take of the card, in bytes: told nothing it takes
/// all that is free, and whatever else runs there is starved.
const BUDGET: u64 = 6 << 30;

const WAYS: [Graphs; 2] = [Graphs::Off, Graphs::On];

/// Laid over the card's own profile. An op a body could hold is walked where
/// it shares a region with one it could not, and chains on side streams share
/// none: what is walked is then the same on a card no profile is tuned for.
const APART: &str = "api = 1\n[compiler]\ndag_streams = true\nbranches = true\n";

/// [`APART`] in a file, one a process.
fn profile() -> std::path::PathBuf {
    static HELD: std::sync::OnceLock<tempfile::TempDir> = std::sync::OnceLock::new();
    let dir = HELD.get_or_init(|| {
        let dir = tempfile::tempdir().expect("a scratch directory");
        std::fs::write(dir.path().join("paired.toml"), APART).expect("the profile is written");
        dir
    });
    dir.path().join("paired.toml")
}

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
                every_rung: Some(EveryRung::To(ROWS)),
                records_served: true,
                profiles: Some(profile()),
                // Ops to see red, comma between, before their kernels are told.
                holds_late: (std::env::var("PIE_PAIRED_LATE").iter())
                    .flat_map(|ops| ops.split(',').map(str::to_owned))
                    .collect(),
                ..Knobs::default()
            },
            ..DeviceBoot::default()
        };
        backend_cuda::open(boot, crate::common_encoder::contract_for).expect("the engine opens")
    }

    fn device() -> engine::Allowance {
        engine::Allowance {
            budget: Some(BUDGET),
        }
    }

    fn ran(engine: &mut Self::Engine, _way: usize) -> Ran {
        let hits = engine
            .shell()
            .expect("a loaded engine")
            .body_stats()
            .tally
            .hits;
        let replayed = hits > HITS.replace(hits);
        match backend_cuda::record::laid::last() {
            Some(_) if replayed => Ran::Replayed,
            Some(_) => Ran::Bodied,
            None => Ran::Plain,
        }
    }

    const ALONE: &'static [usize] = &[0, 1];
    const PLAIN: LetOff = &[
        (
            "a picture",
            &[0, 1],
            "a fire of several lanes with pictures is stated walked",
        ),
        (
            "a strided conv3d",
            &[1],
            "every region of it reads a clip, which no graph holds",
        ),
        ("an attention over the rows read out", &[0, 1], HEAD),
        ("a latent attention over the rows read out", &[0], HEAD),
    ];
    const WALKED: LetOff = &[
        ("embed, matmul", &[1, 2], TOLD),
        ("a product and the op after it", &[0, 1], TOLD),
        ("heads multiplied and mixed", &[0, 1], TOLD),
        ("rows packed, pooled and unpacked", &[1], TOLD),
        ("dyn_conv", &[0, 1], TOLD),
        ("gated units, hyper-connections", &[4], TOLD),
        ("window_sink, kv_ends", &[0, 1], TOLD),
        ("a selected attention", &[1], LANE),
        ("pool_state_write", &[0, 1], LANE),
        ("conv3d, group_norm", &[0, 1], CLIP),
        ("a strided conv3d", &[0, 1], CLIP),
        ("a clip of no token rows", &[0], CLIP),
        ("experts over a clip's rows", &[0], CLIP),
        ("planes resampled", &[0, 1, 2, 3, 4, 5], CLIP),
        ("windows, unwindows", &[0, 1, 2], CLIP),
        ("attention within a clip", &[0, 1, 2], CLIP),
        ("a box around each voxel", &[0, 1], CLIP),
        (
            "modulated, gated and standardized",
            &[2, 4],
            "it pools a lane's rows and reads them back by lane, and its kernels are not told a class's first lane",
        ),
    ];

    fn launched(_engine: &mut Self::Engine) -> Vec<Launched> {
        (backend_cuda::record::laid::own().into_iter())
            .map(|at| Launched {
                op: at.op,
                late: at.late,
                kept: at.kept,
            })
            .collect()
    }
}

/// Why a region is an island wherever another class lies before it
/// (`Windows::admits_axes`).
const TOLD: &str = "its op alone is no kernel told its first row (`seat::ENTRIES`)";
const LANE: &str = "its op reads a cache, and no kernel of it is told its first lane";
const HEAD: &str = "a load of such a draft head walks every step";
const CLIP: &str = "a clip's rows lie by the clips before it, which no body is kept by";

#[test]
fn every_op_behind_another_classs_rows_answers_as_alone() {
    if !crate::common::require_device() {
        return;
    }
    fire_all::<Cuda>();
}

#[test]
fn a_set_that_reads_no_page_answers_without_one() {
    if !crate::common::require_device() {
        return;
    }
    crate::pageless::fire_all::<Cuda>();
}

#[test]
fn a_set_that_names_no_record_answers_beside_one_that_does() {
    if !crate::common::require_device() {
        return;
    }
    crate::pageless::fire_recordless::<Cuda>();
}

#[test]
fn a_lane_folding_behind_its_rows_answers_as_one_folding_them_all() {
    if !crate::common::require_device() {
        return;
    }
    crate::folds::fold_all::<Cuda>();
}

#[test]
fn a_served_adapter_answers_its_own_lanes() {
    if !crate::common::require_device() {
        return;
    }
    crate::served::serve_all::<Cuda>();
}

#[test]
fn a_result_over_what_it_reads_answers_as_one_apart() {
    if !crate::common::require_device() {
        return;
    }
    crate::paired::over_all::<Cuda>();
}

/// The ops of no f32 kernel yet.
const LATER: &[&str] = &[];

#[test]
fn a_program_held_in_f32_answers_as_held_in_bf16() {
    if !crate::common::require_device() {
        return;
    }
    crate::paired::wide_all::<Cuda>(LATER);
}

#[test]
fn a_fork_inside_a_page_answers_as_one_that_shares_nothing() {
    if !crate::common::require_device() {
        return;
    }
    crate::forks::fork_all::<Cuda>();
}

#[test]
fn a_lane_answers_the_same_whatever_stands_beside_it() {
    if !crate::common::require_device() {
        return;
    }
    crate::paired::beside_all::<Cuda>();
}
