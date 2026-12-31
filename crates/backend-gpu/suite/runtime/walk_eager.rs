//! The arm walk lays no fire a recording never holds: none of a class whose
//! lanes keep neither kv nor a state (an encoder's), and none at all where
//! every fire binds a clip's handles (token rows that read their cells off
//! the token grid). What it leaves is stated eager, and its fires answer as
//! before.

use crate::backend::{self, Boot, Lane, Seated, Shell};
use poem::ops::{conv, elemwise};
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows, fact, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};

const ROWS: u32 = 5;

/// Token rows read out as they are embedded by their cell: with `grid`, off
/// the token grid beside a clip's reading; without, the same rows doubled.
struct Encoder {
    grid: bool,
}

impl ForwardHybrid for Encoder {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        if !self.grid {
            let row = elemwise::cast(&inputs.positions(), Dtype::F32);
            poem::output("rows", &elemwise::add(&row, &row), None);
            return;
        }
        inputs
            .recorder()
            .declare_switch("reading", &["clip", "text"]);
        let clip = inputs.on(fact::switch_is("reading", "clip"));
        let g = clip.grid();
        let x = clip.input("x", Dtype::F32, poem_ir::InputAxis::Voxel, 1, None);
        poem::output("plane", &elemwise::add(&x, &x), Some(&g));
        let text = inputs.on(fact::switch_is("reading", "text"));
        let cells = conv::cells(&text.token_grid([1, 1, 1]), &text.positions(), 0);
        poem::output("rows", &elemwise::add(&cells, &cells), None);
    }
}

/// `model` loaded with its bodies armed, the bodies the walk laid, and one
/// text lane's rows served after.
fn armed(name: &str, grid: bool) -> Option<(u64, Vec<f32>, [u64; 2])> {
    let device = crate::gpu::device_boot();
    if crate::gpu::bound(&device).is_none() {
        eprintln!("not asked: no device");
        return None;
    }
    let dir = std::env::temp_dir().join(format!(
        "pie-{}-{name}-{}",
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
    let trace = trace_hybrid(name, &Encoder { grid }, backend::PLATFORM);
    let contract = {
        let source = ztensor::Source::open(&container).expect("the container opens");
        poem::import::Builder::new(&source, 1, backend::PLATFORM)
            .build()
            .expect("the contract builds")
    };
    let mut shell = Shell::load(Boot {
        trace: trace.clone(),
        contract: &contract,
        checkpoint: &container,
        budget: Budget::new(4, 16),
        patches: None,
        voxels: grid.then(|| VoxelLadder::new(64, 4)),
        profile: None,
        page_size: 16,
        context: 64,
        declared: None,
        slots: 4,
        runahead: engine::runahead::Runahead::F1,
        device: &device,
        residency: engine::load::Residency {
            device: crate::gpu::share(),
            ..engine::load::Residency::default()
        },
        handed: None,
        check: Some(backend_gpu::serve::CheckRungs::To(16)),
        places_programs: false,
    })
    .expect("the encoder loads");
    let bodies = shell.record_bodies(None).expect("the load arms its bodies");
    shell.recorded_serving();
    shell.unkept_serving();
    shell.eager_serving();
    shell.serving = true;

    let tokens: Vec<u32> = (0..ROWS).collect();
    let reads = ["rows".to_string()];
    let request = Request::new(ROWS, false);
    let request = if grid {
        request.switched("reading", "text")
    } else {
        request
    };
    let outs = shell
        .fire_outputs(&[Seated {
            kv_less: true,
            held: Some(0),
            reads: &reads,
            ..Seated::of(Lane {
                slot: 0,
                word: trace.facts.word(&request),
                tokens: &tokens,
            })
        }])
        .expect("the text lane fires");
    let rows = outs
        .into_iter()
        .find(|(lane, name, _)| *lane == 0 && name == "rows")
        .map(|(.., values)| values)
        .expect("the lane reads its rows");
    let counts = [shell.eager_serving(), shell.unkept_serving()];
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
    Some((bodies, rows, counts))
}

#[test]
fn the_arm_walk_lays_no_fire_that_no_recording_holds() {
    for grid in [false, true] {
        let Some((bodies, rows, [eager, unkept])) = armed("walk-eager", grid) else {
            return;
        };
        assert_eq!(
            bodies, 0,
            "grid {grid}: the walk laid fires it keeps none of"
        );
        let first: Vec<f32> = rows
            .chunks(rows.len() / ROWS as usize)
            .map(|row| row[0])
            .collect();
        let want: Vec<f32> = (0..ROWS).map(|row| 2.0 * row as f32).collect();
        assert_eq!(first, want, "grid {grid}: each row's own");
        if <backend::Api as backend_gpu::serve::Serve>::RECORDS {
            assert_eq!(
                (eager, unkept),
                (1, 0),
                "grid {grid}: the fire is one the load stated eager"
            );
        }
    }
}
