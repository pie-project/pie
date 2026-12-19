//! FLUX.2's `schedule` reading, run on the host with no weights, is diffusers' Flux2Pipeline
//! schedule: `compute_empirical_mu(image_seq_len, num_steps)`, BFL's fit of the shift to the
//! image's tokens and the step count, then the flow-match scheduler's exponential `time_shift`
//! of `linspace(1, 1/n, n)`. The values below are that arithmetic, worked in f64 at the image
//! token counts given (a token a 2×2 patch of latent cells).

use crate::schedule::Schedule;

/// A case: latent cells, steps, and (index, diffusers' sigma) pairs.
type Case = (u32, u32, &'static [(usize, f64)]);

const CASES: &[Case] = &[
    // 256 tokens, 2 steps: mu 1.9805219 (the fit below 4300 tokens, between its 10- and
    // 200-step lines).
    (4 * 256, 2, &[(0, 1.0), (1, 0.878_736_8)]),
    // 4096 tokens, 4 steps: mu 2.2911799.
    (
        4 * 4096,
        4,
        &[
            (0, 1.0),
            (1, 0.967_384_0),
            (2, 0.908_143_9),
            (3, 0.767_200_0),
        ],
    ),
    // 1024 tokens, 28 steps: mu 1.8591766.
    (
        4 * 1024,
        28,
        &[
            (0, 1.0),
            (1, 0.994_262_7),
            (2, 0.988_157_2),
            (14, 0.865_200_9),
            (26, 0.330_533_6),
            (27, 0.192_063_1),
        ],
    ),
    // 8192 tokens, 28 steps: past 4300 tokens mu is the 200-step line alone, 1.8433265.
    (
        4 * 8192,
        28,
        &[
            (0, 1.0),
            (1, 0.994_171_6),
            (2, 0.987_970_3),
            (14, 0.863_341_7),
            (26, 0.327_035_7),
            (27, 0.189_615_5),
        ],
    ),
];

#[test]
fn flux_2_shifts_by_its_image_s_tokens_and_its_steps() {
    let mut lane = Schedule::of("flux2(size=klein_4b).poem");
    for &(cells, steps, want) in CASES {
        let got = lane.row("sigmas", steps, cells);
        for &(i, w) in want {
            assert!(
                (f64::from(got[i]) - w).abs() < 2e-6,
                "{cells} cells, {steps} steps: sigma {i} is {} for diffusers' {w}",
                got[i]
            );
        }
        assert!(
            got[steps as usize..].iter().all(|x| *x == 0.0),
            "0 past the steps"
        );
    }
}
