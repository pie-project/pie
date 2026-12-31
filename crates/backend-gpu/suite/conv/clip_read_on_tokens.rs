//! A class that reads a clip's own grid and rows on the token axis alone
//! (its clip patchified into token rows, no voxel region: a picture tower's)
//! loads, its lanes carrying a clip in the load's own fires: the load fits
//! its fires of more lanes than its seat has clips to the clips, a fire of
//! as many clips as the seat holds reads each lane's rows back, and one of
//! more is refused by name.

use crate::backend::{self, Boot, Clips, Lane, Seated, Shell};
use poem::ops::conv;
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};

/// Each lane's clip: an odd count of rows, the lanes' unalike.
const BOXES: [[u32; 3]; 3] = [[3, 1, 1], [5, 1, 1], [2, 1, 1]];

/// The clips the load seats: fewer than the lanes it fires.
const CLIPS: u32 = 2;

/// Each lane's clip patchified into its token rows, a voxel a row.
struct ClipOnTokens;

impl ForwardHybrid for ClipOnTokens {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let x = inputs.input("x", Dtype::F32, poem_ir::InputAxis::Voxel, 1, None);
        let tg = inputs.token_grid([1, 1, 1]);
        let rows = conv::patchify(&x, &g, [1, 1, 1], &tg);
        poem::output("rows", &rows, Some(&tg));
    }
}

fn fire(shell: &mut Shell, trace: &poem::Trace, values: &[Vec<f32>]) -> Result<Vec<f32>, String> {
    let tokens: Vec<Vec<u32>> = values
        .iter()
        .map(|lane| (0..lane.len() as u32).collect())
        .collect();
    let lanes: Vec<Seated<'_>> = (0..values.len())
        .map(|slot| Seated {
            kv_less: true,
            ..Seated::of(Lane {
                slot: slot as u32,
                word: trace
                    .facts
                    .word(&Request::new(tokens[slot].len() as u32, false)),
                tokens: &tokens[slot],
            })
        })
        .collect();
    let payloads: Vec<Vec<u8>> = values
        .iter()
        .map(|lane| lane.iter().flat_map(|v| v.to_le_bytes()).collect())
        .collect();
    let boxes: Vec<[[u32; 3]; 1]> = BOXES.iter().map(|b| [*b]).collect();
    let clips: Vec<Clips<'_>> = (0..values.len())
        .map(|lane| Clips {
            lane: lane as u32,
            boxes: &boxes[lane],
            payload: &payloads[lane],
            input: 0,
        })
        .collect();
    shell
        .fire_voxels(&lanes, &clips)
        .map_err(|why| why.to_string())
}

#[test]
fn a_class_reading_its_clip_on_the_token_axis_loads_and_reads_it() {
    let device = crate::gpu::device_boot();
    if crate::gpu::bound(&device).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "pie-{}-clip-read-on-tokens-{}",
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
    let trace = trace_hybrid("clip-on-tokens", &ClipOnTokens, backend::PLATFORM);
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
        voxels: Some(VoxelLadder::new(64, CLIPS)),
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
        // Fires of the budget's four lanes, past the seat's two clips.
        check: Some(backend_gpu::serve::CheckRungs::To(16)),
        places_programs: false,
    })
    .expect("a class reading its clip on the token axis loads");
    for slot in 0..3 {
        shell.open(slot).expect("the slot opens");
    }

    let values: Vec<Vec<f32>> = BOXES
        .iter()
        .enumerate()
        .map(|(lane, b)| {
            (0..b[0])
                .map(|k| (lane as f32 + 1.0) * 1.5 + k as f32 / 1024.0)
                .collect()
        })
        .collect();
    let got = fire(&mut shell, &trace, &values[..2]).expect("a fire of the seat's two clips");
    let want: Vec<f32> = values[..2].iter().flatten().copied().collect();
    assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "each lane's rows are its clip's, bit for bit: {got:?} against {want:?}"
    );
    let refused = fire(&mut shell, &trace, &values).expect_err("three clips past a seat of two");
    assert!(
        refused.contains("clips"),
        "a fire of more clips than the seat holds is refused by name: {refused}"
    );
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
}
