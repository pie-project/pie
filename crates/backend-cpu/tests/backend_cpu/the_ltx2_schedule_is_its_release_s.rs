//! LTX-2.5's `schedule` reading, run on the host with no weights, is its release's for its
//! distilled DiT: at its own 8 steps the eight sigmas the release samples it on
//! (diffusers@64e6f041 pipelines/ltx2/utils.py:27, `DISTILLED_SIGMA_VALUES`; docs/source/en/
//! api/pipelines/ltx2.md:515), and at a step count asked of it the pipeline's generic line,
//! `np.linspace(1, 1/n, n)` then 0 (pipeline_ltx2.py:1354), unshifted (ltx2.md:513), whatever
//! the clip's size.

use crate::schedule::Schedule;

const DISTILLED: [f64; 8] = [
    1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875,
];

#[test]
fn ltx2_steps_its_own_eight_sigmas_and_a_line_at_any_other_count() {
    let mut lane = Schedule::of("ltx2(size=2p5).poem");
    for cells in [17 * 30, 33 * 900] {
        let got = lane.row("sigmas", 8, cells);
        for (i, w) in DISTILLED.iter().enumerate() {
            assert!(
                (f64::from(got[i]) - w).abs() < 2e-6,
                "{cells} cells, 8 steps: sigma {i} is {} for the release's {w}",
                got[i]
            );
        }
        assert!(got[8..].iter().all(|x| *x == 0.0), "0 past the steps");

        let got = lane.row("sigmas", 30, cells);
        for (i, w) in [(0, 1.0), (1, 0.966_666_666_7), (29, 0.033_333_333_3)] {
            assert!(
                (f64::from(got[i]) - w).abs() < 2e-6,
                "{cells} cells, 30 steps: sigma {i} is {} for the release's {w}",
                got[i]
            );
        }
        assert!(got[30..].iter().all(|x| *x == 0.0), "0 past the steps");
        let timesteps = lane.row("timesteps", 30, cells);
        assert!(
            (f64::from(timesteps[15]) - 500.0).abs() < 2e-3,
            "{}",
            timesteps[15]
        );
    }
}
