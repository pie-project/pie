//! Muse Glimmer 1.5's miniature served on the device: sliding-window and
//! unrotated full attention, gated, its logits softcapped. Two lanes
//! prefilled and decoded together answer each step as a fresh prefill of
//! its prefix does; and a still through its tower (its position table read
//! at patch centres) lands on its prompt's rows: a lane with an image
//! answers finite, apart from the same prompt over another image, and
//! decodes after it as a fresh prefill with the image does.

use backend_cuda::{Lane, Media, Seated, Shell};
use poem::star::Deploy;
use poem::{Dtype, Request};
use poem_ir::Trace;

use crate::common::miniature::{self, drift, finite};

const ENTRY: &str = "muse_glimmer(head_dim=128,hidden=256,inter=512,kv_heads=2,layers=4,\
                     q_heads=4,size=1p5_30b,window=8).poem";
/// The tower narrowed: two layers, one of them windowed.
const TOWER: [(&str, &str); 6] = [
    ("depth = 50,", "depth = 2,"),
    ("hidden = 1536,", "hidden = 128,"),
    ("heads = 16,", "heads = 2,"),
    ("inter = 8960,", "inter = 256,"),
    (
        "full = [i for i in range(50) if i % 4 == 3] + [49],",
        "full = [1],",
    ),
    ("adapter = 4096,", "adapter = 256,"),
];
const TOLERANCE: f32 = 0.05;
/// A still of 4 x 4 patches of 14 pixels: 2 x 2 merged blocks, a token
/// each, landing on the prompt's rows from [`AT`].
const SIDE: u32 = 4;
const PATCH: u32 = 14;
const AT: u32 = 3;

/// A still's patches in block order (each its pixels row-major, RGB, twice:
/// the tower's patches are two frames deep), its
/// patches' `(t, row, col)` and its blocks' routes onto `AT`.
struct Still {
    patches: Vec<u8>,
    positions: Vec<i32>,
    routes: Vec<i32>,
}

fn still(seed: u32) -> Still {
    let (p, side) = (PATCH as usize, SIDE as usize);
    let mut patches = Vec::new();
    let mut positions = Vec::new();
    for bi in 0..side / 2 {
        for bj in 0..side / 2 {
            for i in 0..2 {
                for j in 0..2 {
                    let (pr, pc) = (bi * 2 + i, bj * 2 + j);
                    let pixels = (0..p * p * 3).map(|at| {
                        let v =
                            (pr * 131 + pc * 71 + at * 7) as u32 ^ seed.wrapping_mul(2_654_435_761);
                        (v % 251) as u8
                    });
                    patches.extend(pixels.clone().chain(pixels));
                    positions.extend_from_slice(&[0, pr as i32, pc as i32]);
                }
            }
        }
    }
    let blocks = (SIDE * SIDE / 4) as i32;
    let routes = (0..(SIDE * SIDE) as i32)
        .map(|k| if k < blocks { AT as i32 + k } else { -1 })
        .collect();
    Still {
        patches,
        positions,
        routes,
    }
}

/// One fire of `tokens` on `slot` with `image` over its rows from [`AT`]:
/// its last row of logits.
fn fire_still(
    shell: &mut Shell,
    trace: &Trace,
    slot: u32,
    tokens: &[u32],
    image: &Still,
) -> Vec<f32> {
    let word = trace
        .facts
        .word(&Request::new(tokens.len() as u32, false).with_media(true));
    let rows = [SIDE * SIDE];
    let grids = [1, SIDE as i32, SIDE as i32];
    let run = AT as i32..(AT + SIDE * SIDE / 4) as i32;
    let ends: Vec<[i32; 2]> = run.clone().map(|row| [row, run.end - 1]).collect();
    let media = [Media {
        lane: 0,
        rows: &rows,
        patches: &image.patches,
        routes: &image.routes,
        positions: &image.positions,
        grids: &grids,
        token_positions: &[],
        marks: &[],
        ends: &ends,
        runs: &[],
        places: &[],
    }];
    shell.open(slot).expect("the slot opens");
    let out = shell
        .fire_media(&[Seated::of(Lane { slot, word, tokens })], &[], &media)
        .unwrap_or_else(|why| panic!("a prompt with a still: {why}"));
    finite(&out);
    out.into_iter().next().unwrap_or_default()
}

#[test]
fn a_muse_glimmer_miniature_decodes_as_it_prefills() {
    if !crate::common::require_device() {
        return;
    }
    let deploy = Deploy {
        parts: vec!["vision".to_string()],
        ..poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16)
    };
    let trace = miniature::traced("lib/muse_vision.poem", ENTRY, &TOWER, deploy);
    let (mut shell, _scratch) = miniature::load(&trace, "muse-glimmer", 4);

    let a: Vec<u32> = (0..23).map(|t| (t * 7 + 3) % 1000).collect();
    let b: Vec<u32> = (0..14).map(|t| (t * 11 + 5) % 1000).collect();
    let worst = miniature::decodes_as_it_prefills(&mut shell, &trace, [&a, &b], 4, 2, TOLERANCE);
    eprintln!("decode against prefill: worst drift {worst}");

    // A still over the prompt's rows, then a decode step after it.
    let image = still(1);
    let seen = fire_still(&mut shell, &trace, 0, &a, &image);
    let other = fire_still(&mut shell, &trace, 1, &a, &still(2));
    let apart = drift(&other, &seen);
    eprintln!("another still: drift {apart}");
    assert!(
        apart > 1e-3,
        "the prompt answers the same over another still"
    );
    let step = miniature::steps(0, 1);
    let decoded = miniature::fire(&mut shell, &trace, &[(0, &step)]);
    let mut prefix = a.clone();
    prefix.extend_from_slice(&step);
    let fresh = fire_still(&mut shell, &trace, 2, &prefix, &image);
    let d = drift(&decoded[0], &fresh);
    eprintln!("decode after a still: drift {d}");
    assert!(
        d <= TOLERANCE,
        "a decode step after a still answers {d} away from a fresh prefill with it"
    );
}
