//! LTX-2.5's `schedule` reading, run on the host with no weights, is its release's at the
//! steps asked: `np.linspace(1, 1/n, n)` then 0, its FlowMatchEulerDiscreteScheduler unshifted
//! (Rin247/LTX-2.5-Diffusers scheduler/scheduler_config.json: `shift` 1.0,
//! `use_dynamic_shifting` false), whatever the clip's size. Not the distilled model's eight
//! sigmas resampled to the steps asked. At 30 steps that is `1 - i/30`.

use crate::schedule::Schedule;

#[test]
fn ltx2_steps_the_steps_asked_on_an_unshifted_line() {
    let mut lane = Schedule::of("ltx2(size=2p5).poem");
    for cells in [17 * 30, 33 * 900] {
        let got = lane.row("sigmas", 30, cells);
        for (i, w) in [(0, 1.0), (1, 0.966_666_666_7), (29, 0.033_333_333_3)] {
            assert!(
                (f64::from(got[i]) - w).abs() < 2e-6,
                "{cells} cells: sigma {i} is {} for the release's {w}",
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
