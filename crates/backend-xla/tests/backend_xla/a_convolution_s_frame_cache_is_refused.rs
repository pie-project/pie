//! A convolution that keeps a clip's frames from fire to fire, and one that
//! only stores them, are refused by name as the fire is traced, before it
//! reads or writes the pool; a program's other readings fire. Over a dry
//! device.

use std::path::Path;

use backend_xla::dit::Clips;
use backend_xla::serve::InputCell;
use backend_xla::{Boot, DeviceBoot, Lane, Seated, Shell};
use poem::ops::conv::{ConvShape, conv3d, store_frames};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight, trace_hybrid};
use poem_ir::{InputAxis, PadMode, Trace};

const REFUSED: &str = "a convolution's frame cache (a streamed decode): XLA does not seat a \
                       clip's own cache yet";

fn load(trace: Trace) -> Shell {
    let voxels = poem_compiler::VoxelLadder::of(&trace, None, None, 8);
    let contract = checkpoint::contract::ModelContract {
        alignment: 1,
        tensors: Vec::new(),
        groups: Vec::new(),
        factors: Default::default(),
    };
    Shell::load_dry(
        Boot {
            trace,
            contract: &contract,
            checkpoint: Path::new("/dev/null"),
            budget: poem_compiler::Budget::new(8, 2608),
            patches: None,
            page_size: 16,
            context: 2048,
            slots: 8,
            kv_budget: None,
            allowance: engine::Allowance::WHOLE,
            device: &DeviceBoot::default(),
            steps: Some(&engine::StepRules::runtime()),
        },
        voxels,
        false,
    )
    .unwrap_or_else(|why| panic!("the program loads: {why}"))
}

/// A lane's switches, rows and clip.
type Fired<'a> = (&'a [(&'a str, &'a str)], u32, Option<[u32; 3]>);

/// Fires `lanes` in one group, every input it reads
/// fed zeros.
fn fire(shell: &mut Shell, trace: &Trace, lanes: &[Fired<'_>]) -> Result<(), String> {
    let decls = shell.input_decls();
    assert_eq!(decls.len(), trace.inputs.len(), "every input is read");
    let mut held = Vec::new();
    for (at, (switches, rows, clip)) in lanes.iter().enumerate() {
        let request = (switches.iter()).fold(Request::new(*rows, false), |r, (name, value)| {
            r.switched(name, value)
        });
        let word = trace.facts.word(&request);
        let (mut cells, mut shots) = (Vec::new(), Vec::new());
        for (id, decl) in (0u32..).zip(&decls).filter(|(_, d)| d.read_by(word)) {
            let count = match decl.axis {
                InputAxis::Voxel => clip.map_or(0, |clip| clip.iter().product()),
                InputAxis::Row => *rows,
                _ => 1,
            };
            let element = if decl.dtype == Dtype::Bf16 { 2 } else { 4 };
            let bytes = vec![0u8; (count * decl.width * element) as usize];
            let to = if decl.axis == InputAxis::Voxel {
                &mut shots
            } else {
                &mut cells
            };
            to.push((id, bytes));
        }
        let record = shell.pools().scratch(at as u32, 1).fixed;
        held.push((word, vec![0u32; *rows as usize], cells, shots, record));
    }
    let cells: Vec<Vec<InputCell<'_>>> = (held.iter())
        .map(|(_, _, cells, ..)| {
            (cells.iter())
                .map(|(id, bytes)| InputCell { id: *id, bytes })
                .collect()
        })
        .collect();
    let seated: Vec<Seated<'_>> = (held.iter().zip(&cells).enumerate())
        .map(|(at, ((word, tokens, .., record), inputs))| Seated {
            kv_less: true,
            group: Some(0),
            inputs,
            fixed: record,
            ..Seated::of(Lane {
                slot: at as u32,
                word: *word,
                tokens,
            })
        })
        .collect();
    let mut clips = Vec::new();
    for (at, ((_, _, clip), (_, _, _, shots, _))) in lanes.iter().zip(&held).enumerate() {
        for (input, payload) in shots {
            clips.push(Clips {
                lane: at as u32,
                clips: clip.as_slice(),
                payload,
                input: *input,
            });
        }
    }
    shell
        .fire_full_with(&seated, &clips)
        .map(|_| ())
        .map_err(|why| why.to_string())
}

/// A convolution of three frames over four channels that reads the two before
/// a clip from its cache, or one that only stores them.
struct Streamed {
    stores: bool,
}

impl ForwardHybrid for Streamed {
    fn states(&self) -> StateRows {
        let mut states = StateRows::new();
        states.state("frames", [2, 4], Dtype::Bf16);
        states
    }

    fn forward(&self, inputs: Input) {
        let grid = inputs.grid();
        let x = inputs.input("x", Dtype::Bf16, InputAxis::Voxel, 4, None);
        let x = poem::ops::elemwise::silu(&x);
        let cache = inputs.state("frames");
        let (y, to) = if self.stores {
            (store_frames(&x, &grid, cache, 2), grid.clone())
        } else {
            let w = Weight::sym("w", [4, 12], Dtype::Bf16);
            let shape = ConvShape::conv3d([3, 1, 1], [1; 3], [0; 3]).causal(PadMode::Zero);
            conv3d(&x, &grid, &w, None, shape, Some(cache))
        };
        poem::output("y", &y, Some(&to));
    }
}

#[test]
fn a_convolution_s_frame_cache_is_refused_by_name() {
    for stores in [false, true] {
        let trace = trace_hybrid("a stream", &Streamed { stores }, Platform::Xla);
        let mut shell = load(trace.clone());
        let why = fire(&mut shell, &trace, &[(&[], 1, Some([4, 1, 1]))]).unwrap_err();
        assert!(why.contains(REFUSED), "{why}");
    }
}

#[test]
fn a_video_program_s_other_readings_fire() {
    let trace = poem_compiler::catalog::trace_of("wan2", Dtype::Bf16, Dtype::Bf16, Platform::Xla);
    let mut shell = load(trace.clone());
    fire(&mut shell, &trace, &[(&[("reading", "text")], 8, None)]).unwrap();
    let latents: &[_] = &[("reading", "denoise"), ("stream", "latents")];
    let context: &[_] = &[("reading", "denoise"), ("stream", "context")];
    let lanes = [(latents, 64, Some([1, 16, 16])), (context, 8, None)];
    fire(&mut shell, &trace, &lanes).unwrap();
    for reading in ["vae.decode", "vae.encode"] {
        let why = fire(
            &mut shell,
            &trace,
            &[(&[("reading", reading)], 1, Some([1, 16, 16]))],
        )
        .unwrap_err();
        assert!(why.contains(REFUSED), "{reading}: {why}");
    }
}
