//! A voxel output with a grid of its own lands at its own element: one load
//! whose `wave` reading writes an f32 plane and whose `pixels` reading a
//! bf16 one reads each back as it was written, two lanes of an odd count of
//! rows each, a row one value wide (an audio wave's), the f32 plane's values
//! ones a bf16 does not hold.

use crate::backend::{self, Boot, Clips, Lane, Seated, Shell};
use poem::ops::elemwise;
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows, fact, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};

/// Each lane's clip: an odd count of rows, the two lanes' unalike.
const BOXES: [[u32; 3]; 2] = [[3, 1, 1], [5, 1, 1]];

/// Each reading's plane twice its voxel input: f32 where it reads `wave`,
/// bf16 where it reads `pixels`.
struct TwoPlanes;

impl ForwardHybrid for TwoPlanes {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["wave", "pixels"]);
        let wave = inputs.on(fact::switch_is("reading", "wave"));
        let g = wave.grid();
        let x = wave.input("x", Dtype::F32, poem_ir::InputAxis::Voxel, 1, None);
        poem::output("wave", &elemwise::add(&x, &x), Some(&g));
        let pixels = inputs.on(fact::switch_is("reading", "pixels"));
        let g = pixels.grid();
        let x = pixels.input("x", Dtype::F32, poem_ir::InputAxis::Voxel, 1, None);
        poem::output(
            "pixels",
            &elemwise::cast(&elemwise::add(&x, &x), Dtype::Bf16),
            Some(&g),
        );
    }
}

/// `reading`'s plane over both lanes' clips, each lane's rows `values` of
/// its own.
fn fire(shell: &mut Shell, trace: &poem::Trace, reading: &str, values: [&[f32]; 2]) -> Vec<f32> {
    // The reading alone: a lane of one token row is no decode here, a voxel
    // fire's lanes each laying a clip.
    let word = trace
        .facts
        .word(&Request::new(2, false).switched("reading", reading));
    let tokens = [0u32];
    let lanes: Vec<Seated<'_>> = (0..2u32)
        .map(|slot| Seated {
            kv_less: true,
            ..Seated::of(Lane {
                slot,
                word,
                tokens: &tokens,
            })
        })
        .collect();
    let payloads: Vec<Vec<u8>> = values
        .iter()
        .map(|lane| lane.iter().flat_map(|v| v.to_le_bytes()).collect())
        .collect();
    // (no lane takes both readings: each reads a clip of its own)
    let input = u32::from(reading == "pixels");
    let boxes: Vec<[[u32; 3]; 1]> = BOXES.iter().map(|b| [*b]).collect();
    let clips: Vec<Clips<'_>> = (0..2)
        .map(|lane| Clips {
            lane: lane as u32,
            boxes: &boxes[lane],
            payload: &payloads[lane],
            input,
        })
        .collect();
    shell
        .fire_voxels(&lanes, &clips)
        .unwrap_or_else(|why| panic!("the `{reading}` fire lands: {why}"))
}

#[test]
fn an_f32_plane_and_a_bf16_one_read_back_as_written() {
    let device = crate::gpu::device_boot();
    if crate::gpu::bound(&device).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "pie-{}-planes-of-two-elements-{}",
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
    let trace = trace_hybrid("two-planes", &TwoPlanes, backend::PLATFORM);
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
        // Two lanes in one fire: a load of no weight lays its fires to the
        // rows its budget states, not the fire top's one row and one lane.
        check: Some(backend_gpu::serve::CheckRungs::To(16)),
        places_programs: false,
    })
    .expect("an f32 plane and a bf16 one bind in one load");
    shell.open(0).expect("slot 0 opens");
    shell.open(1).expect("slot 1 opens");

    // f32 values no bf16 holds: a plane landed in bf16 reads back otherwise.
    let wave: [Vec<f32>; 2] = [
        (0..3).map(|k| 1.0 + (k as f32 + 1.0) / 1024.0).collect(),
        (0..5).map(|k| -0.25 - (k as f32 + 1.0) / 4096.0).collect(),
    ];
    // Values a bf16 holds whole, twice of which it holds too.
    let pixels: [Vec<f32>; 2] = [
        (0..3).map(|k| 0.5 + k as f32 / 8.0).collect(),
        (0..5).map(|k| -1.0 - k as f32 / 4.0).collect(),
    ];
    for _ in 0..2 {
        let got = fire(&mut shell, &trace, "wave", [&wave[0], &wave[1]]);
        let want: Vec<f32> = wave.iter().flatten().map(|v| v + v).collect();
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "the f32 plane reads back bit for bit: {got:?} against {want:?}"
        );
        let got = fire(&mut shell, &trace, "pixels", [&pixels[0], &pixels[1]]);
        let want: Vec<f32> = pixels.iter().flatten().map(|v| v + v).collect();
        assert_eq!(got, want, "the bf16 plane reads back widened from bf16");
    }
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
}
