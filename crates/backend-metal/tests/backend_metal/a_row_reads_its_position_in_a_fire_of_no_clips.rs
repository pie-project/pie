#![cfg(target_vendor = "apple")]
//! A class whose rows read their cells of the token grid (`conv.cells`)
//! answers each row's position in a fire that carries no clip: a text
//! connector's rows beside no picture.

use backend_metal::serve::Seated;
use engine::Engine;
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use poem::ops::{self, conv};
use poem::{ForwardHybrid, Input, Platform, Request, StateRows};

use crate::a_refused_lane_is_refused_alone::{contract_for, table, write};

struct Cells;

impl ForwardHybrid for Cells {
    fn states(&self) -> StateRows {
        StateRows::new()
    }
    fn forward(&self, inputs: Input) {
        let cells = conv::cells(&inputs.token_grid([1, 2, 2]), &inputs.positions(), 0);
        let rows = ops::gather::gather_rows(&cells, &inputs.readout_rows());
        poem::output("logits", &rows, None);
    }
}

#[test]
fn a_row_reads_its_position_in_a_fire_of_no_clips() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-metal-clipless-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let path = dir.join("clipless.zt");
    write(&path, &table());

    let trace = poem::trace_hybrid("clipless-mini", &Cells, Platform::Metal);
    let boot = backend_metal::DeviceBoot {
        top: Some(backend_metal::Top::EveryRung),
        ..backend_metal::DeviceBoot::default()
    };
    let mut engine = backend_metal::Metal::new(boot, contract_for);
    engine
        .load(LoadRequest {
            trace: trace.clone(),
            checkpoint: Checkpoint::Path(path),
            budgets: Budgets {
                max_lanes: 4,
                max_tokens: 16,
                buckets: vec![16],
                max_adapters: 0,
                page_size: 16,
                max_context: 64,
                context_from: Default::default(),
                slots: 4,
                max_patches: None,
                max_images: None,
                max_voxels: Some(64),
                max_clips: Some(1),
            },
            residency: Residency {
                device: engine::Allowance::WHOLE,
                ..Residency::default()
            },
            ordinal: 0,
            frames_in_flight: 1,
            steps: Default::default(),
            contract: None,
        })
        .expect("the miniature loads");
    let shell = engine.shell_mut().expect("loaded");
    shell.raise_whole().expect("the widest rung");

    // A lane's last row, its position the lane's own.
    let positions: [&[u32]; 3] = [&[0, 1, 2], &[7], &[3, 4, 5, 6, 40]];
    let lanes: Vec<Seated<'_>> = (positions.iter().enumerate())
        .map(|(slot, positions)| Seated {
            kv_less: true,
            refs: true,
            positions,
            ..Seated::of(backend_metal::Lane {
                slot: slot as u32,
                word: trace.facts.word(&Request::new(1, false)),
                tokens: &[1; 5][..positions.len()],
            })
        })
        .collect();
    let rows = shell
        .fire_seated(&lanes)
        .expect("a fire of no clips reads its positions");
    assert_eq!(rows.len(), positions.len());
    for (row, positions) in rows.iter().zip(positions) {
        let at = *positions.last().expect("a row") as f32;
        assert_eq!(row, &[at, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }

    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
