//! Each diffusion model's `schedule` reading, run on the host with no weights, is its release's
//! sigmas for the steps and the latent asked, 0 past the steps.

use crate::schedule::{Schedule, stated};

/// A model's program, the latent cells and steps asked, and (index, the release's sigma) pairs,
/// each its release's arithmetic worked in f64.
type Case = (&'static str, u32, u32, &'static [(usize, f64)]);

const CASES: &[Case] = &[
    // LTX-2.5's distilled DiT: at its own 8 steps the eight sigmas its release samples it on
    // (diffusers@64e6f041 pipelines/ltx2/utils.py:27, `DISTILLED_SIGMA_VALUES`), at another
    // count the pipeline's `np.linspace(1, 1/n, n)` (pipeline_ltx2.py:1354), unshifted.
    (
        "ltx2(size=2p5)",
        17 * 30,
        8,
        &[
            (0, 1.0),
            (1, 0.99375),
            (2, 0.9875),
            (3, 0.98125),
            (4, 0.975),
            (5, 0.909375),
            (6, 0.725),
            (7, 0.421875),
        ],
    ),
    (
        "ltx2(size=2p5)",
        17 * 30,
        30,
        &[(0, 1.0), (1, 0.966_666_666_7), (29, 0.033_333_333_3)],
    ),
    // Krea-2 Turbo: the flow-match scheduler's exponential `time_shift` of `linspace(1, 1/n, n)`
    // at the fixed `mu = 1.15`, whatever the image's size.
    (
        "krea2(size=12b)",
        4 * 256,
        4,
        &[
            (0, 1.0),
            (1, 0.904_530_766_7),
            (2, 0.759_510_916_9),
            (3, 0.512_844_101_5),
        ],
    ),
    (
        "krea2(size=12b)",
        4 * 4096,
        4,
        &[
            (0, 1.0),
            (1, 0.904_530_766_7),
            (2, 0.759_510_916_9),
            (3, 0.512_844_101_5),
        ],
    ),
    // HunyuanVideo: `linspace(1, 0, n + 1)` shifted by 7, `7t / (1 + 6t)`, its last 0 dropped;
    // not its 50 shifted sigmas resampled to the steps asked.
    (
        "hunyuan_video(size=13b)",
        4 * 256,
        20,
        &[
            (0, 1.0),
            (1, 0.992_537_313_4),
            (10, 0.875),
            (18, 0.4375),
            (19, 0.269_230_769_2),
        ],
    ),
    // Stable Diffusion 3.5: `linspace(1, s(1/1000), n)` under `s(t) = 3t / (1 + 2t)`, whose
    // least sigma the shift meets twice.
    (
        "sd35(size=medium)",
        128 * 128,
        28,
        &[
            (0, 1.0),
            (1, 0.987_380_627_6),
            (14, 0.737_055_837_6),
            (26, 0.110_905_730_1),
            (27, 0.008_928_571_4),
        ],
    ),
    ("sd35(size=medium)", 128 * 128, 1, &[(0, 1.0)]),
    (
        "sd35(size=large)",
        128 * 128,
        28,
        &[
            (0, 1.0),
            (1, 0.987_380_627_6),
            (14, 0.737_055_837_6),
            (26, 0.110_905_730_1),
            (27, 0.008_928_571_4),
        ],
    ),
    // FLUX.2: `compute_empirical_mu(image_seq_len, num_steps)`, BFL's fit of the shift to the
    // image's tokens (a 2x2 patch of latent cells) and the steps, then the exponential
    // `time_shift`. 4096 tokens, 4 steps: mu 2.2911799, between the fit's 10- and 200-step lines.
    (
        "flux2(size=klein_4b)",
        4 * 4096,
        4,
        &[
            (0, 1.0),
            (1, 0.967_384_0),
            (2, 0.908_143_9),
            (3, 0.767_200_0),
        ],
    ),
    // 8192 tokens: past 4300 mu is the 200-step line alone, 1.8433265.
    (
        "flux2(size=klein_4b)",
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

fn check(entry: &str, cells: u32, steps: u32, got: &[f32], want: &[(usize, f64)], tol: f64) {
    for &(i, w) in want {
        assert!(
            (f64::from(got[i]) - w).abs() < tol,
            "{entry}, {cells} cells, {steps} steps: sigma {i} is {} for the release's {w}",
            got[i]
        );
    }
    assert!(
        got[steps as usize..].iter().all(|x| *x == 0.0),
        "{entry}: 0 past the steps"
    );
}

#[test]
fn each_model_s_sigmas_are_its_release_s() {
    for &(entry, cells, steps, want) in CASES {
        let got = Schedule::of(entry).row("sigmas", steps, cells);
        check(entry, cells, steps, &got, want, 2e-6);
    }
    // (a timestep is its sigma in thousandths)
    for (entry, steps, at, want) in [
        ("ltx2(size=2p5)", 30, 15, 500.0),
        ("hunyuan_video(size=13b)", 20, 10, 875.0),
    ] {
        let got = Schedule::of(entry).row("timesteps", steps, 4 * 256)[at];
        assert!((f64::from(got) - want).abs() < 2e-3, "{entry}: {got}");
    }
}

/// diffusers' sigmas: `calculate_shift`, then `time_shift` on `linspace(1, 1/n, n)`, then
/// `stretch_shift_to_terminal` where a terminal is given.
fn diffusers(tokens: f64, n: u32, seq: &[f64], range: &[f64], terminal: Option<f64>) -> Vec<f64> {
    let m = (range[1] - range[0]) / (seq[1] - seq[0]);
    let mu = tokens * m + (range[0] - m * seq[0]);
    let shift = |t: f64| mu.exp() / (mu.exp() + (1.0 / t - 1.0));
    let mut s: Vec<f64> = (0..n)
        .map(|i| shift(1.0 - f64::from(i) / f64::from(n)))
        .collect();
    if let Some(end) = terminal {
        let last = *s.last().expect("a step");
        let scale = (1.0 - last) / (1.0 - end);
        s.iter_mut().for_each(|x| *x = 1.0 - (1.0 - *x) / scale);
    }
    s
}

/// FLUX.1 [dev]'s and Qwen-Image 2.1's: diffusers' resolution-dependent shift
/// (`use_dynamic_shifting`, exponential, Qwen-Image's stretched to its `shift_terminal`) over the
/// constants the entry states.
#[test]
fn a_resolution_shifted_schedule_is_diffusers() {
    for (entry, cells_per_token, sizes) in [
        ("flux(size=dev)", 4, [(64 * 64, 28), (256 * 256, 50)]),
        ("qwen_image(size=2p1)", 1, [(32 * 32, 20), (83 * 83, 50)]),
    ] {
        let given =
            |key: &str| stated(entry, key).unwrap_or_else(|| panic!("`{entry}` states {key}"));
        let (seq, range) = (given("shift_seq"), given("shift_range"));
        let terminal = stated(entry, "shift_terminal").map(|t| t[0]);
        let mut lane = Schedule::of(entry);
        for (cells, steps) in sizes {
            let tokens = f64::from(cells / cells_per_token);
            let want: Vec<(usize, f64)> = diffusers(tokens, steps, &seq, &range, terminal)
                .into_iter()
                .enumerate()
                .collect();
            let got = lane.row("sigmas", steps, cells);
            check(entry, cells, steps, &got, &want, 2e-5);
        }
    }
}
