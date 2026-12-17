//! FLUX.1 [dev]'s and Qwen-Image 2.1's `schedule` readings, run on the host with no weights,
//! are diffusers' resolution-dependent shift (`use_dynamic_shifting`, exponential, Qwen-Image's
//! stretched to its `shift_terminal`). Each is checked against diffusers' arithmetic in f64 over
//! the constants the entry states, read out of it, at several sizes and step counts.

use crate::schedule::{Schedule, stated};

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

fn check(entry: &str, cells_per_token: u32, sizes: &[(u32, u32)]) {
    let given = |key: &str| stated(entry, key).unwrap_or_else(|| panic!("`{entry}` states {key}"));
    let (seq, range) = (given("shift_seq"), given("shift_range"));
    let terminal = stated(entry, "shift_terminal").map(|t| t[0]);
    let mut lane = Schedule::of(entry);
    for &(cells, steps) in sizes {
        let got = lane.row("sigmas", steps, cells);
        let tokens = f64::from(cells / cells_per_token);
        let want = diffusers(tokens, steps, &seq, &range, terminal);
        for (i, w) in want.iter().enumerate() {
            assert!(
                (f64::from(got[i]) - w).abs() < 2e-5,
                "`{entry}`, {cells} cells, {steps} steps: sigma {i} is {} for diffusers' {w}",
                got[i]
            );
        }
        assert!(
            got[steps as usize..].iter().all(|x| *x == 0.0),
            "0 past the steps"
        );
    }
}

#[test]
fn flux_1_dev_shifts_by_its_latent_s_tokens() {
    // 512², 1024², 1024 × 1536 and 2048² latents (8× down, 2×2 patches), at 28 and 50 steps.
    let sizes = [
        (64 * 64, 28),
        (128 * 128, 28),
        (128 * 192, 50),
        (256 * 256, 50),
    ];
    check("flux(size=dev)", 4, &sizes);
}

#[test]
fn qwen_image_2_1_shifts_by_its_latent_s_tokens_to_its_terminal() {
    // 512², 1024², 1328² and 1664 × 928 latents (16× down, a token a cell), at 20 and 50 steps.
    let sizes = [(32 * 32, 20), (64 * 64, 50), (83 * 83, 50), (104 * 58, 20)];
    check("qwen_image(size=2p1)", 1, &sizes);
}
