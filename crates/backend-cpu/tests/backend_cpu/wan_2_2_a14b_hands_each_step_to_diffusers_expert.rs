//! Wan 2.2 T2V-A14B's two experts: its `schedule` reading, run on the host with no weights,
//! hands each step to the expert diffusers' `WanPipeline` fires there. The high-noise
//! `transformer` (`denoise`, expert 0) while the step's timestep is at or past
//! `boundary_ratio · 1000`, the low-noise `transformer_2` (`denoise_2`, expert 1) after.
//! The boundary and the shift are the ones the entry states, read out of it.

use crate::schedule::{Schedule, stated};

const ENTRY: &str = "wan22_t2v_a14b.poem";

#[test]
fn each_step_fires_the_expert_diffusers_fires() {
    let one = |key: &str| stated(ENTRY, key).unwrap_or_else(|| panic!("`{ENTRY}` states {key}"))[0];
    let (boundary, shift) = (one("boundary") * 1000.0, one("shift"));
    let expert_at = |t: f64| if t >= boundary { 0.0 } else { 1.0 };
    let mut lane = Schedule::of(ENTRY);
    for steps in [4u32, 8, 20, 27, 40, 50] {
        let timesteps = lane.row("timesteps", steps, 21 * 60 * 104);
        let expert = lane.row("expert", steps, 21 * 60 * 104);
        let mut flips = 0;
        for i in 0..steps as usize {
            // the step's own timestep, as the lane reads it out
            let (t, mine) = (f64::from(timesteps[i]), expert[i]);
            assert_eq!(mine, expert_at(t), "{steps} steps, step {i} at t = {t}");
            // and diffusers' (the shifted linspace, in f64), but where the two round to either
            // side of the boundary
            let s = 1.0 - i as f64 / f64::from(steps);
            let theirs = 1000.0 * shift * s / (1.0 + (shift - 1.0) * s);
            if (theirs - boundary).abs() > 1e-3 {
                assert_eq!(
                    mine,
                    expert_at(theirs),
                    "{steps} steps, step {i} at diffusers' t = {theirs}"
                );
            }
            if i > 0 && mine != expert[i - 1] {
                assert_eq!(mine, 1.0, "{steps} steps: the low-noise expert ends it");
                flips += 1;
            }
        }
        assert_eq!(flips, 1, "{steps} steps: the experts hand over once");
    }
}
