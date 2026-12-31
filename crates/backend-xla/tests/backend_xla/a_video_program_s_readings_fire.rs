//! Every reading of a video program fires, its streamed autoencoder behind
//! the frame caches of its clip's record: they were refused by name. A lane
//! names a record only where its class keeps a state, as the runtime states
//! it. Over a dry device.

use std::path::Path;

use backend_xla::dit::Clips;
use backend_xla::serve::InputCell;
use backend_xla::{Boot, DeviceBoot, Lane, Seated, Shell};
use poem::{Dtype, Platform, Request};
use poem_ir::{InputAxis, Trace};

pub fn load(trace: Trace) -> Shell {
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

/// A lane's switches (`fresh`: its sequence starts here), rows and clip.
pub type Fired<'a> = (&'a [(&'a str, &'a str)], u32, Option<[u32; 3]>);

/// Fires `lanes` in one group, every input it reads
/// fed zeros.
pub fn fire(shell: &mut Shell, trace: &Trace, lanes: &[Fired<'_>]) -> Result<(), String> {
    let lanes: Vec<Laid<'_>> = (lanes.iter())
        .map(|(switches, rows, clip)| (*switches, *rows, clip.as_slice()))
        .collect();
    fire_clips(shell, trace, &lanes)
}

/// A lane's switches, rows and clips.
type Laid<'a> = (&'a [(&'a str, &'a str)], u32, &'a [[u32; 3]]);

/// [`fire`], of any count of clips a lane.
fn fire_clips(shell: &mut Shell, trace: &Trace, lanes: &[Laid<'_>]) -> Result<(), String> {
    let decls = shell.input_decls();
    assert_eq!(decls.len(), trace.inputs.len(), "every input is read");
    let classes = shell.classes();
    let mut held = Vec::new();
    for (at, (switches, rows, clips)) in lanes.iter().enumerate() {
        let request =
            (switches.iter()).fold(Request::new(*rows, false), |r, (name, value)| match *name {
                "fresh" => r.starting(true),
                name => r.switched(name, value),
            });
        let word = trace.facts.word(&request);
        let (mut cells, mut shots) = (Vec::new(), Vec::new());
        for (id, decl) in (0u32..).zip(&decls).filter(|(_, d)| d.read_by(word)) {
            let count = match decl.axis {
                InputAxis::Voxel => clips.iter().map(|clip| clip.iter().product::<u32>()).sum(),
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
        let class = classes.of(word).expect("a class runs the reading");
        let record = if class.reads_state {
            shell.pools().scratch(at as u32, 1).fixed
        } else {
            Vec::new()
        };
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
    for (at, ((_, _, held), (_, _, _, shots, _))) in lanes.iter().zip(&held).enumerate() {
        for (input, payload) in shots {
            clips.push(Clips {
                lane: at as u32,
                clips: held,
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

#[test]
fn a_video_program_s_readings_fire() {
    let trace = poem_compiler::catalog::trace_of("wan2", Dtype::Bf16, Dtype::Bf16, Platform::Xla);
    let mut shell = load(trace.clone());
    let latents: &[_] = &[("reading", "denoise"), ("stream", "latents")];
    let context: &[_] = &[("reading", "denoise"), ("stream", "context")];
    let [text, decode, first, encode]: [&[_]; 4] = [
        &[("reading", "text")],
        &[("reading", "vae.decode")],
        &[("reading", "vae.encode"), ("fresh", "")],
        &[("reading", "vae.encode")],
    ];
    // (the encoder takes a clip's first frame alone, then four at a time)
    let (picture, frames) = (Some([1, 16, 16]), Some([4, 16, 16]));
    let fires: [&[Fired<'_>]; 5] = [
        &[(text, 8, None)],
        &[(latents, 64, picture), (context, 8, None)],
        &[(decode, 1, picture); 2],
        &[(first, 1, picture); 2],
        &[(encode, 1, frames); 2],
    ];
    for lanes in fires {
        fire(&mut shell, &trace, lanes).unwrap_or_else(|why| panic!("{:?}: {why}", lanes[0].0));
    }
}

/// A lane's record keeps one clip's frames for its convolutions' next fire:
/// of two clips a lane, the second's frames would be read as the first's.
#[test]
fn a_streamed_clip_takes_a_lane_of_its_own() {
    let trace = poem_compiler::catalog::trace_of("wan2", Dtype::Bf16, Dtype::Bf16, Platform::Xla);
    let mut shell = load(trace.clone());
    let decode: &[_] = &[("reading", "vae.decode")];
    let clip = [1, 16, 16];
    let why = fire_clips(&mut shell, &trace, &[(decode, 2, &[clip, clip])]).unwrap_err();
    assert!(
        why.contains("lane 0 carries 2 clips") && why.contains("a lane of its own"),
        "{why}"
    );
    fire_clips(
        &mut shell,
        &trace,
        &[(decode, 1, &[clip]), (decode, 1, &[clip])],
    )
    .unwrap();
}

/// Two streams each cut and lay their own clips: the second's token rows
/// were cut where its voxels begin, past them all.
#[test]
fn a_second_stream_s_clips_are_laid_from_its_own_rows() {
    let deploy = poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16);
    let target = poem_compiler::catalog::target("minimax_h3(size=image)", deploy).unwrap();
    let trace = target.try_trace(Platform::Xla).unwrap();
    let mut shell = load(trace.clone());
    let [context, latents, reference]: [&[_]; 3] = ["context", "latents", "reference"]
        .map(|stream| [("reading", "denoise"), ("stream", stream)])
        .map(|switches| &*Vec::leak(switches.to_vec()));
    let picture = Some([1, 32, 32]);
    for (first, second) in [(latents, reference), (reference, latents)] {
        let lanes: &[Fired<'_>] = &[
            (context, 8, None),
            (first, 256, picture),
            (second, 256, picture),
        ];
        fire(&mut shell, &trace, lanes).unwrap();
    }
}

/// A sound's residual adds a value a stride halved, laid at the ceiling of
/// one it halves no more than the clip's frames, to the clip's own rows.
#[test]
fn a_sound_decoder_s_residuals_fire() {
    let trace = poem_compiler::catalog::trace_of("ltx2", Dtype::Bf16, Dtype::Bf16, Platform::Xla);
    let mut shell = load(trace.clone());
    let sound: &[_] = &[("reading", "sound.decode"), ("stream", "audio")];
    fire(&mut shell, &trace, &[(sound, 1, Some([16, 1, 1]))]).unwrap();
}

/// A velocity is a row a latent voxel, four a token: laid a ring of the token
/// rows a fire holds, FLUX.1 was refused a picture of 512 by 512.
#[test]
fn a_velocity_lands_a_row_a_voxel() {
    let trace = poem_compiler::catalog::trace_of("flux", Dtype::Bf16, Dtype::Bf16, Platform::Xla);
    let mut shell = load(trace.clone());
    let latents: &[_] = &[("reading", "denoise"), ("stream", "latents")];
    let context: &[_] = &[("reading", "denoise"), ("stream", "context")];
    let lanes: &[Fired<'_>] = &[(context, 256, None), (latents, 1024, Some([1, 64, 64]))];
    fire(&mut shell, &trace, lanes).unwrap();
}
