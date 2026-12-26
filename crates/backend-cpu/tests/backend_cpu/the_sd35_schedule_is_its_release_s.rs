//! Stable Diffusion 3.5's `schedule` reading, run on the host with no weights, is its release's
//! sigmas at the steps asked: `linspace(1, s(1/1000), n)` under `s(t) = 3t / (1 + 2t)`, whose
//! least sigma the shift meets twice. The values below are that arithmetic, worked in f64.

use crate::schedule::Schedule;

const TWENTY_EIGHT: [f64; 28] = [
    1.0,
    0.987_380_627_6,
    0.974_107_767_7,
    0.960_129_310_3,
    0.945_387_453_9,
    0.929_817_905_9,
    0.913_348_946_1,
    0.895_900_321_5,
    0.877_381_938_7,
    0.857_692_307_7,
    0.836_716_681_4,
    0.814_324_817_5,
    0.790_368_272_0,
    0.764_677_103_7,
    0.737_055_837_6,
    0.707_278_481_0,
    0.675_082_327_1,
    0.640_160_183_1,
    0.602_150_537_6,
    0.560_625_000_0,
    0.515_072_083_9,
    0.464_876_033_1,
    0.409_288_824_4,
    0.347_392_638_0,
    0.278_048_780_5,
    0.199_826_989_6,
    0.110_905_730_1,
    0.008_928_571_4,
];

#[test]
fn sd35_samples_its_trained_range_shifted_by_three() {
    for size in ["medium", "large"] {
        let mut lane = Schedule::of(&format!("sd35(size={size}).poem"));
        let got = lane.row("sigmas", 28, 128 * 128);
        for (i, &w) in TWENTY_EIGHT.iter().enumerate() {
            assert!(
                (f64::from(got[i]) - w).abs() < 2e-6,
                "{size}: sigma {i} is {} for the release's {w}",
                got[i]
            );
        }
        assert!(got[28..].iter().all(|x| *x == 0.0), "0 past the steps");
        assert_eq!(lane.row("sigmas", 1, 128 * 128)[..2], [1.0, 0.0]);
    }
}
