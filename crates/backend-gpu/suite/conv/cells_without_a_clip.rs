//! Token rows that read their cells off the token grid read them whether or
//! not a lane of the fire carries a clip: a load whose `clip` reading lays a
//! voxel plane and whose `text` reading turns its rows by `conv.cells` alone
//! (a text encoder beside a clip's denoiser) fires a text lane with no clip,
//! and each row's cell is its position, as CUDA's one clip of no rows gives.

use crate::backend::{self, Boot, Lane, Seated, Shell};
use poem::ops::{conv, elemwise};
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows, fact, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};

/// The rows of the text lane.
const ROWS: u32 = 5;

/// The cells' width: `max(3, axis + 1) + 3` columns at axis 0.
const WIDTH: usize = 6;

/// A voxel plane where it reads `clip`, each token row's cell where it
/// reads `text`.
struct CellsBesideAClip;

impl ForwardHybrid for CellsBesideAClip {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["clip", "text"]);
        let clip = inputs.on(fact::switch_is("reading", "clip"));
        let g = clip.grid();
        let x = clip.input("x", Dtype::F32, poem_ir::InputAxis::Voxel, 1, None);
        poem::output("plane", &elemwise::add(&x, &x), Some(&g));
        let text = inputs.on(fact::switch_is("reading", "text"));
        let cells = conv::cells(&text.token_grid([1, 1, 1]), &text.positions(), 0);
        poem::output("cells", &cells, None);
    }
}

#[test]
fn a_text_lane_reads_its_cells_with_no_clip_in_its_fire() {
    let device = crate::gpu::device_boot();
    if crate::gpu::bound(&device).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "pie-{}-cells-without-a-clip-{}",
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
    let trace = trace_hybrid("cells-beside-a-clip", &CellsBesideAClip, backend::PLATFORM);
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
        voxels: Some(VoxelLadder::new(64, 4)),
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
    .expect("a load with a clip reading and a text one");
    shell.open(0).expect("slot 0 opens");

    let tokens: Vec<u32> = (0..ROWS).collect();
    let reads = ["cells".to_string()];
    let lanes = [Seated {
        kv_less: true,
        held: Some(0),
        reads: &reads,
        ..Seated::of(Lane {
            slot: 0,
            word: trace
                .facts
                .word(&Request::new(ROWS, false).switched("reading", "text")),
            tokens: &tokens,
        })
    }];
    let outs = shell
        .fire_outputs(&lanes)
        .expect("a text lane fires with no clip in its fire");
    let got = outs
        .iter()
        .find(|(lane, name, _)| *lane == 0 && name == "cells")
        .map(|(.., values)| values.clone())
        .expect("the lane reads its cells");
    let want: Vec<f32> = (0..ROWS)
        .flat_map(|row| {
            let mut cell = [0.0f32; WIDTH];
            cell[0] = row as f32;
            cell
        })
        .collect();
    assert_eq!(got, want, "each row's cell is its position");
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
}
