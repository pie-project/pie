//! HunyuanVideo's `schedule` reading, run on the host with no weights, is its release's
//! FlowMatchDiscreteScheduler at the steps asked: `linspace(1, 0, n + 1)` shifted by 7,
//! `7t / (1 + 6t)`, its last 0 dropped, whatever the clip's size. Not its 50 shifted sigmas
//! resampled to the steps asked. The values below are that arithmetic, worked in f64.

use crate::schedule::Schedule;

const TWENTY: [f64; 20] = [
    1.0,
    0.992_537_313_4,
    0.984_375,
    0.975_409_836_1,
    0.965_517_241_4,
    0.954_545_454_5,
    0.942_307_692_3,
    0.928_571_428_6,
    0.913_043_478_3,
    0.895_348_837_2,
    0.875,
    0.851_351_351_4,
    0.823_529_411_8,
    0.790_322_580_6,
    0.75,
    0.7,
    0.636_363_636_4,
    0.552_631_578_9,
    0.4375,
    0.269_230_769_2,
];

#[test]
fn hunyuan_video_shifts_the_steps_asked_by_seven() {
    let mut lane = Schedule::of("hunyuan_video(size=13b).poem");
    for cells in [4 * 256, 4 * 4096] {
        let got = lane.row("sigmas", 20, cells);
        for (i, &w) in TWENTY.iter().enumerate() {
            assert!(
                (f64::from(got[i]) - w).abs() < 2e-6,
                "{cells} cells: sigma {i} is {} for the release's {w}",
                got[i]
            );
        }
        assert!(got[20..].iter().all(|x| *x == 0.0), "0 past the steps");
        let timesteps = lane.row("timesteps", 20, cells);
        assert!(
            (f64::from(timesteps[10]) - 875.0).abs() < 2e-3,
            "{}",
            timesteps[10]
        );
    }
}
