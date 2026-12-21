//! Wan 2.2 T2V-A14B's two experts: its `schedule` reading, run on the host with no weights,
//! hands each step to the expert diffusers' `WanPipeline` fires there. The high-noise
//! `transformer` (`denoise`, expert 0) while the step's timestep is at or past
//! `boundary_ratio · 1000`, the low-noise `transformer_2` (`denoise_2`, expert 1) after.
//! The boundary and the shift are the ones the entry states, read out of it.

use crate::schedule::{Schedule, stated};

const ENTRY: &str = "wan2(size=t2v_a14b)";

/// The steps the high-noise expert fires at a step count: counted from
/// `UniPCMultistepScheduler`, the scheduler the release names, on its own
/// config (diffusers 0.43.0, `timestep >= 875`). At 20, 40 and 50 steps one
/// timestep lands on the boundary itself.
const HIGH_NOISE: [(u32, usize); 6] = [(4, 2), (8, 3), (20, 7), (27, 9), (40, 13), (50, 16)];

#[test]
fn each_step_fires_the_expert_diffusers_fires() {
    let one = |key: &str| stated(ENTRY, key).unwrap_or_else(|| panic!("`{ENTRY}` states {key}"))[0];
    let (boundary, shift) = (one("boundary") * 1000.0, one("shift"));
    let mut lane = Schedule::of(ENTRY);
    for (steps, high) in HIGH_NOISE {
        let expert = lane.row("expert", steps, 21 * 60 * 104);
        let mut flips = 0;
        for i in 0..steps as usize {
            // diffusers' timestep, a whole number, off UniPC's shifted flow
            // linspace (`linspace(1, 1/1000, n + 1)`, the first held below 1)
            // in f64
            let s = 1.0 - i as f64 * (1.0 - 1e-3) / f64::from(steps);
            let sigma = (shift * s / (1.0 + (shift - 1.0) * s)).min(1.0 - 1e-6);
            let t = (1000.0 * sigma).floor();
            let (mine, theirs) = (expert[i], if t >= boundary { 0.0 } else { 1.0 });
            assert_eq!(mine, theirs, "{steps} steps, step {i} at t = {t}");
            if i > 0 && mine != expert[i - 1] {
                assert_eq!(mine, 1.0, "{steps} steps: the low-noise expert ends it");
                flips += 1;
            }
        }
        let fired = expert[..steps as usize]
            .iter()
            .filter(|e| **e == 0.0)
            .count();
        assert_eq!(fired, high, "{steps} steps: the high-noise expert's");
        assert_eq!(flips, 1, "{steps} steps: the experts hand over once");
    }
}
