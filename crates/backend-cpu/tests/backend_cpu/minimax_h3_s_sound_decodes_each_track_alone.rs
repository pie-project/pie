//! MiniMax H3's sound decoder decodes each stereo track alone, as its
//! release decodes the two as two batch items of its mono audio VAE: a
//! clip's latent of a frame a latent row and a row a track (`[L, 2, 1]`)
//! reads out a frame of its two tracks' samples a row, the left's then the
//! right's. Two different tracks decoded side by side each read out what
//! the track reads out beside itself: no sample of one reaches the other,
//! and neither lands in the other's column.
//!
//! The miniature (its sound decoder two upsamplings of two) runs its
//! `sound.decode` reading on the host at seeded weights.

use backend_cpu::Forward;
use backend_cpu::forward::{Output, StreamLane, StreamStep, Values};
use poem::star::Knobs;
use poem::{Dtype, Platform};
use poem_ir::{Request, Trace};

/// The miniature's audio latent's width, and its decoder's samples a
/// latent row (its upsamplings' product).
const CHANNELS: usize = 32;
const HOP: usize = 4;
/// The latent rows a track.
const FRAMES: usize = 6;

fn trace() -> Trace {
    let source = poem_compiler::testing::sized_source("minimax_h3.poem")
        .expect("the tests hold a MiniMax H3 miniature");
    let program = poem_compiler::catalog::open_spelled(&source, "minimax_h3(size=mini)")
        .expect("the miniature's entry opens");
    let knobs = Knobs {
        compute: Some(Dtype::Bf16),
        ..Default::default()
    };
    program
        .trace("minimax_h3_mini", Platform::Cuda, &knobs)
        .expect("the miniature traces")
}

/// A value of `seed`'s at `k`, in `[-1, 1)`.
fn noise(seed: u64, k: usize) -> f32 {
    let mut x = seed ^ (k as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 31;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 29;
    (x % 2001) as f32 / 1000.0 - 1.0
}

/// Weights seeded by their names, small enough that no sample clamps.
fn plane(name: &str, count: usize) -> Vec<f32> {
    let seed = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    (0..count).map(|k| 0.2 * noise(seed, k)).collect()
}

/// Track `seed`'s latent, `FRAMES` rows of `CHANNELS`.
fn track(seed: u64) -> Vec<f32> {
    (0..FRAMES * CHANNELS).map(|k| noise(seed, k)).collect()
}

/// The wave the `sound.decode` reading reads out of `left` beside `right`:
/// `HOP` frames a latent row, each the left's sample then the right's.
fn decoded(trace: &Trace, left: &[f32], right: &[f32]) -> Vec<f32> {
    let rows = 2 * FRAMES;
    let word = trace.facts.word(
        &Request::new(rows as u32, false)
            .switched("reading", "sound.decode")
            .switched("stream", "audio"),
    );
    // A frame's row of each track, the left's first.
    let latent: Vec<f32> = (0..FRAMES)
        .flat_map(|t| {
            [
                &left[t * CHANNELS..][..CHANNELS],
                &right[t * CHANNELS..][..CHANNELS],
            ]
        })
        .flatten()
        .copied()
        .collect();
    let step = StreamStep {
        lanes: vec![StreamLane {
            word,
            rows,
            clip: Some([FRAMES as u32, 2, 1]),
        }],
        inputs: vec![("audio", latent)],
        tokens: Vec::new(),
    };
    let mut forward = Forward::new(trace.clone(), None, &plane).expect("the miniature loads");
    let outs = forward.stream(&step).expect("the sound reading runs");
    match outs.iter().find(|o| o.name == "wave") {
        Some(Output {
            values: Values::F32(v),
            rows: got,
            width,
            ..
        }) => {
            assert_eq!((*got, *width), (FRAMES * HOP, 2));
            v.clone()
        }
        _ => panic!("the sound reading reads out no wave"),
    }
}

/// Column `k` of a wave of two.
fn column(wave: &[f32], k: usize) -> Vec<f32> {
    wave.iter().skip(k).step_by(2).copied().collect()
}

#[test]
fn minimax_h3_s_sound_decodes_each_track_alone() {
    let trace = trace();
    let (a, b) = (track(1), track(2));
    let both = decoded(&trace, &a, &b);
    let (a_alone, b_alone) = (
        column(&decoded(&trace, &a, &a), 0),
        column(&decoded(&trace, &b, &b), 1),
    );
    assert!(
        both.iter().all(|x| x.abs() < 1.0) && a_alone != b_alone,
        "the tracks decode apart, none clamped"
    );
    assert_eq!(
        column(&both, 0),
        a_alone,
        "the left reads out itself, in the left's column"
    );
    assert_eq!(
        column(&both, 1),
        b_alone,
        "the right reads out itself, in the right's column"
    );
    let swapped = decoded(&trace, &b, &a);
    assert_eq!(
        (column(&swapped, 0), column(&swapped, 1)),
        (column(&both, 1), column(&both, 0))
    );
}
