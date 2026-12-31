//! A program over clips, fired on the card and stepped on the host.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Recording, Shell};
use poem::Dtype;
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::{Def, Param, RuntimeInput, Trace};

use super::bf16_bits;

/// A lane: its class, its clip, its tokens (none: one no op reads), and its
/// input values, by the trace's inputs.
#[derive(Clone, Default)]
pub struct Clip {
    pub word: u64,
    pub clip: [u32; 3],
    pub tokens: Vec<u32>,
    pub inputs: Vec<(usize, Vec<f32>)>,
}

impl Clip {
    /// A lane of class 0 feeding `values` to the trace's first input.
    pub fn of(clip: [u32; 3], values: Vec<f32>) -> Clip {
        Clip {
            clip,
            inputs: vec![(0, values)],
            ..Clip::default()
        }
    }
}

/// Fires walked eagerly.
pub fn eager() -> Knobs {
    Knobs {
        pin: Some((Graphs::Off, Some(Recording::Off))),
        ..Knobs::default()
    }
}

/// A load of `trace` whose fires hold `voxels`, on `room` bytes of the card
/// where stated.
pub fn load(
    trace: &Trace,
    values: &dyn Fn(&Param) -> Vec<f32>,
    voxels: VoxelLadder,
    knobs: Knobs,
    room: Option<u64>,
) -> Shell {
    let (_dir, path, contract) = super::stored(trace, values);
    let mut shell = Shell::load(Boot {
        voxels: Some(voxels),
        knobs,
        allowance: engine::Allowance { budget: room },
        ..super::boot(trace.clone(), &contract, &path, Budget::new(4, 64), 64, 4)
    })
    .unwrap_or_else(|why| panic!("{} loads: {why}", trace.name));
    for slot in 0..4 {
        shell.open(slot).expect("a slot opens");
    }
    shell
}

/// The element `trace` reads its input `at`.
fn element(trace: &Trace, at: usize) -> Option<Dtype> {
    trace.values.iter().find_map(|value| match value.def {
        Def::Input(RuntimeInput::Guest { id, dtype, .. }) if id as usize == at => Some(dtype),
        _ => None,
    })
}

/// A lane's output rows and their boxes.
pub type Landed = (Vec<f32>, Vec<[u32; 3]>);

/// `lanes` in one fire: each lane's output rows and their boxes.
pub fn on_card(
    shell: &mut Shell,
    trace: &Trace,
    lanes: &[Clip],
) -> backend_cuda::Result<Vec<Landed>> {
    let seated: Vec<Seated<'_>> = (lanes.iter().enumerate())
        .map(|(slot, lane)| {
            Seated::of(Lane {
                slot: slot as u32,
                word: lane.word,
                tokens: if lane.tokens.is_empty() {
                    &[0]
                } else {
                    &lane.tokens
                },
            })
        })
        .collect();
    let payloads: Vec<(u32, u32, Vec<u8>)> = (lanes.iter().enumerate())
        .flat_map(|(at, lane)| {
            // (a clip no input is laid over is still stated)
            let inputs = match lane.inputs.is_empty() {
                true => vec![(0, Vec::new())],
                false => lane.inputs.clone(),
            };
            (inputs.into_iter()).map(move |(input, values)| {
                let bytes = match element(trace, input) {
                    Some(Dtype::F32) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    Some(Dtype::I32) => values
                        .iter()
                        .flat_map(|&v| (v as i32).to_le_bytes())
                        .collect(),
                    _ => (values.iter())
                        .flat_map(|&v| bf16_bits(v).to_le_bytes())
                        .collect(),
                };
                (at as u32, input as u32, bytes)
            })
        })
        .collect();
    let clips: Vec<Clips<'_>> = (payloads.iter())
        .map(|(lane, input, payload)| Clips {
            lane: *lane,
            clips: std::slice::from_ref(&lanes[*lane as usize].clip),
            payload,
            input: *input,
        })
        .collect();
    shell.fire_voxels(&seated, &clips)
}

/// What the host answers of `lanes`: `output`'s rows, lane after lane.
pub fn on_host(
    trace: &Trace,
    values: &dyn Fn(&Param) -> Vec<f32>,
    lanes: &[Clip],
    output: &str,
) -> Vec<f32> {
    let plane = |name: &str, _: usize| {
        let param = trace.params.iter().find(|param| param.name == name);
        values(param.unwrap_or_else(|| panic!("no plane `{name}`")))
    };
    let mut forward = Forward::new(trace.clone(), None, &plane).expect("the host loads");
    let inputs = (trace.inputs.iter().enumerate())
        .map(|(id, input)| {
            let fed = lanes.iter().flat_map(|lane| &lane.inputs);
            let values = fed.filter(|(at, _)| *at == id).flat_map(|(_, v)| v.clone());
            (input.name.as_str(), values.collect())
        })
        .collect();
    let step = StreamStep {
        lanes: (lanes.iter())
            .map(|lane| StreamLane {
                word: lane.word,
                rows: match lane.tokens.len() {
                    0 => lane.clip.iter().product::<u32>() as usize,
                    rows => rows,
                },
                clip: Some(lane.clip),
            })
            .collect(),
        inputs,
        tokens: lanes.iter().flat_map(|lane| lane.tokens.clone()).collect(),
    };
    let outs = forward
        .stream(&step)
        .unwrap_or_else(|why| panic!("{}: the host steps: {why}", trace.name));
    match outs.into_iter().find(|out| out.name == output) {
        Some(backend_cpu::forward::Output {
            values: Values::F32(values),
            ..
        }) => values,
        _ => panic!("{}: the host reads out no float `{output}`", trace.name),
    }
}
