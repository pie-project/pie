//! Krea-2 Turbo's `schedule` reading, run on the host with no weights, is diffusers'
//! Krea2Pipeline schedule for the distilled checkpoint: the flow-match scheduler's exponential
//! `time_shift` at the fixed `mu = 1.15` of `linspace(1, 1/n, n)`, whatever the image's size.
//! The values below are that arithmetic, `e^mu / (e^mu + 1/t - 1)`, worked in f64.

use crate::schedule::Schedule;

/// A case: steps and diffusers' sigmas.
type Case = (u32, &'static [f64]);

const CASES: &[Case] = &[
    (
        8,
        &[
            1.0,
            0.956_723_727_1,
            0.904_530_766_7,
            0.840_348_802_1,
            0.759_510_916_9,
            0.654_566_803_4,
            0.512_844_101_5,
            0.310_901_056_7,
        ],
    ),
    (4, &[1.0, 0.904_530_766_7, 0.759_510_916_9, 0.512_844_101_5]),
];

#[test]
fn krea_2_shifts_exponentially_by_its_fixed_mu() {
    let mut lane = Schedule::of("krea2(size=12b).poem");
    for &(steps, want) in CASES {
        for cells in [4 * 256, 4 * 4096] {
            let got = lane.row("sigmas", steps, cells);
            for (i, &w) in want.iter().enumerate() {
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
}
