//! A point timed once (its spread zero) is no point of its kernel's curve:
//! one between others is passed over, and a curve that ends in them stopped
//! at the first, beaten.

use profile::curves::KernelCurve;
use profile::rates::MeasuredBy;

fn dropped(spreads: [f64; 4]) -> (Vec<u32>, Option<(u32, u32)>) {
    let at = [2, 4, 8, 16];
    let mut curve = KernelCurve {
        kind: KernelCurve::TILE,
        key: 32,
        n: 1024,
        k: 1024,
        curve: at.map(|rows| (rows, 1.0)).to_vec(),
        stop: None,
        spread: at.into_iter().zip(spreads).collect(),
        by: MeasuredBy::default(),
    };
    curve.drop_timed_once();
    assert_eq!(curve.curve.len(), curve.spread.len());
    (
        curve.curve.iter().map(|&(rows, _)| rows).collect(),
        curve.stop,
    )
}

#[test]
fn a_curve_drops_its_points_timed_once() {
    let beaten = |rows| Some((rows, KernelCurve::BEATEN));
    assert_eq!(dropped([0.0, 0.1, 0.0, 0.1]), (vec![4, 16], None));
    assert_eq!(dropped([0.1, 0.1, 0.0, 0.0]), (vec![2, 4], beaten(8)));
    assert_eq!(dropped([0.0; 4]), (vec![], beaten(2)));
}
