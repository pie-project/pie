#![cfg(feature = "device")]
//! A lane embeds tokens and carries a clip in one fire, on the card as on
//! the host. Its reading may link the two: a token grid lays the embedded
//! rows over the clip, one a voxel (`conv.unpatchify`), and pools them over
//! the clip's blocks. Or it may link nothing: the tokens' embeddings beside
//! a pool of the clip's own voxel input, as a text sits beside a picture.
//! Every value is a small integer, exact in bf16, so the card answers
//! exactly what the host does.

use crate::common::bf16_bits;
use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Recording, Shell};
use poem::ops::{conv, gather};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::{InputAxis, Trace};

const VOCAB: u32 = 32;
const WIDTH: u32 = 4;

/// A token embedded onto each voxel of the lane's clip, pooled.
struct Linked(Weight);

impl ForwardHybrid for Linked {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let (grid, tgrid) = (inputs.grid(), inputs.token_grid([1, 1, 1]));
        let rows = gather::embed(&inputs.tokens(), &self.0, VOCAB);
        let x = conv::unpatchify(&rows, &tgrid, [1, 1, 1], &grid);
        let (y, yg) = conv::max_down(&x, &grid, [2, 2, 2]);
        poem::output("y", &y, Some(&yg));
    }
}

/// The tokens' embeddings, beside a pool of the clip's own voxels.
struct Unrelated(Weight);

impl ForwardHybrid for Unrelated {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let grid = inputs.grid();
        poem::output(
            "text",
            &gather::embed(&inputs.tokens(), &self.0, VOCAB),
            None,
        );
        let x = inputs.input("picture", Dtype::Bf16, InputAxis::Voxel, WIDTH, None);
        let (y, yg) = conv::max_down(&x, &grid, [2, 2, 2]);
        poem::output("y", &y, Some(&yg));
    }
}

fn table() -> Weight {
    Weight::sym("table", [u64::from(VOCAB), u64::from(WIDTH)], Dtype::Bf16)
}

fn table_values() -> Vec<f32> {
    (0..VOCAB * WIDTH)
        .map(|k| ((k * 29) % 61) as f32 - 30.0)
        .collect()
}

/// The card's pooled rows and the host's, for one lane of `tokens` and the
/// clip `clip` (its voxels `picture` where the reading reads them).
fn both(
    name: &str,
    trace: Trace,
    tokens: &[u32],
    clip: [u32; 3],
    picture: &[f32],
) -> [Vec<f32>; 2] {
    let dir = std::env::temp_dir().join(format!("pie-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("table.zt");
    let bytes: Vec<u8> = (table_values().iter())
        .flat_map(|&v| bf16_bits(v).to_le_bytes())
        .collect();
    let mut writer = ztensor::Writer::create(&container).expect("the container opens");
    writer
        .add(
            "table",
            vec![u64::from(VOCAB), u64::from(WIDTH)],
            ztensor::Leaf::BF16,
            &bytes,
        )
        .expect("the table");
    writer.finish().expect("the container closes");

    let host = {
        let mut forward = Forward::new(trace.clone(), None, &|_: &str, _: usize| table_values())
            .expect("the host forward builds");
        let step = StreamStep {
            lanes: vec![StreamLane {
                word: 0,
                rows: tokens.len(),
                clip: Some(clip),
            }],
            inputs: if picture.is_empty() {
                Vec::new()
            } else {
                vec![("picture", picture.to_vec())]
            },
            tokens: tokens.to_vec(),
        };
        let outs = forward
            .stream(&step)
            .unwrap_or_else(|why| panic!("{name}: the host runs: {why}"));
        match outs
            .into_iter()
            .find(|out| out.name == "y")
            .map(|out| out.values)
        {
            Some(Values::F32(v)) => v,
            other => panic!("{name}: the host reads out y: {other:?}"),
        }
    };

    let source = ztensor::Source::open(&container).expect("the container opens");
    let contract = {
        let mut b = poem::import::Builder::new(&source, 1, Platform::Cuda);
        b.read_own(&table()).expect("the table reads");
        b.build().expect("the contract builds")
    };
    drop(source);
    let mut shell = Shell::load(Boot {
        voxels: Some(VoxelLadder::new(256, 4)),
        knobs: Knobs {
            pin: Some((Graphs::Off, Some(Recording::Off))),
            ..Knobs::default()
        },
        ..crate::common::boot(trace, &contract, &container, Budget::new(4, 64), 64, 4)
    })
    .unwrap_or_else(|why| panic!("{name}: the card loads: {why}"));
    shell.open(0).expect("slot 0 opens");
    let payload: Vec<u8> = picture
        .iter()
        .flat_map(|&v| bf16_bits(v).to_le_bytes())
        .collect();
    let lanes = [Seated::of(Lane {
        slot: 0,
        word: 0,
        tokens,
    })];
    let clips = [clip];
    let fired = [Clips {
        lane: 0,
        clips: &clips,
        payload: &payload,
        input: 0,
    }];
    let mut answered = shell
        .fire_voxels(&lanes, &fired)
        .unwrap_or_else(|why| panic!("{name}: the card fires: {why}"));
    assert_eq!(answered.len(), 1, "{name}: one answer a lane");
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
    [answered.remove(0).0, host]
}

#[test]
fn a_lane_embeds_tokens_beside_its_clip() {
    if !crate::common::require_device() {
        return;
    }
    // a token a voxel of a [4, 2, 2] clip, pooled to [2, 1, 1]
    let tokens: Vec<u32> = (0..16).map(|k| (k * 7 + 3) % VOCAB).collect();
    let trace = trace_hybrid("embeds-onto-its-clip", &Linked(table()), Platform::Cuda);
    let [card, host] = both("linked", trace, &tokens, [4, 2, 2], &[]);
    assert_eq!(
        host.len(),
        2 * WIDTH as usize,
        "two blocks of the clip, pooled"
    );
    assert_eq!(
        card, host,
        "the linked lane: the card answers what the host does"
    );

    // three tokens beside a [2, 4, 6] picture its reading links them to by nothing
    let picture: Vec<f32> = (0..2 * 4 * 6 * WIDTH)
        .map(|k| ((k * 37) % 101) as f32 - 50.0)
        .collect();
    let trace = trace_hybrid(
        "embeds-beside-its-clip",
        &Unrelated(table()),
        Platform::Cuda,
    );
    let [card, host] = both("unrelated", trace, &[5, 9, 2], [2, 4, 6], &picture);
    assert_eq!(
        host.len(),
        3 * 2 * WIDTH as usize,
        "the picture's blocks, pooled"
    );
    assert_eq!(
        card, host,
        "the unrelated lane: the card answers what the host does"
    );
}
