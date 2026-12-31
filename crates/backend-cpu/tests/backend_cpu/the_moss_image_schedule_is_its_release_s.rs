//! MOSS-Image's `schedule` reading, run on the host with no weights, is its release's sigmas at
//! the steps asked: Stable Diffusion 3.5's trained range at a shift of 5, each then the nearest
//! of the thousandths trained at. The row below is what the release's `MOSSImageScheduler`
//! (pipeline_moss_image.py) makes of 50 steps, in thousandths.

use crate::schedule::Schedule;

const FIFTY: [f32; 50] = [
    1000., 996., 992., 987., 983., 978., 973., 968., 963., 957., 952., 946., 939., 933., 926.,
    919., 912., 905., 897., 888., 880., 871., 861., 851., 840., 829., 817., 805., 791., 777., 762.,
    746., 729., 711., 692., 671., 648., 623., 597., 568., 536., 501., 463., 421., 373., 321., 261.,
    193., 115., 24.,
];

#[test]
fn moss_image_samples_the_nearest_sigmas_it_trained_at() {
    let mut lane = Schedule::of("moss_image(size=5b).poem");
    let got = lane.row("timesteps", 50, 128 * 128);
    for (i, &w) in FIFTY.iter().enumerate() {
        assert!(
            (got[i] - w).abs() < 1e-3,
            "timestep {i} is {}, not {w}",
            got[i]
        );
    }
    assert!(got[50..].iter().all(|x| *x == 0.0), "0 past the steps");
}
