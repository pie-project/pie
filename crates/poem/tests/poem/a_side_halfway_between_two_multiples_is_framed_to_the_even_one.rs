//! `resize.smart` rounds as the processors that state it do: a side halfway
//! between two multiples of `factor` to the even one, and, with `min_side`, a
//! still with a side under it as one scaled up to that side.

use poem::star::Resize;

#[test]
fn a_side_halfway_between_two_multiples_is_framed_to_the_even_one() {
    let smart = Resize::Smart {
        factor: 32,
        min_pixels: 65536,
        max_pixels: 16_777_216,
        min_side: None,
    };
    // 22.5 multiples high, then 23.5.
    assert_eq!(smart.frame(720, 1280).unwrap(), (704, 1280));
    assert_eq!(smart.frame(752, 1280).unwrap(), (768, 1280));
}

#[test]
fn a_still_under_the_least_side_is_framed_as_one_scaled_up_to_it() {
    let smart = |min_side| Resize::Smart {
        factor: 28,
        min_pixels: 112_896,
        max_pixels: 1_003_520,
        min_side,
    };
    assert_eq!(smart(None).frame(1, 148).unwrap(), (28, 4088));
    assert_eq!(smart(Some(28)).frame(1, 148).unwrap(), (28, 4144));
    assert_eq!(smart(Some(28)).frame(148, 1).unwrap(), (4144, 28));
    assert_eq!(smart(Some(28)).frame(27, 27).unwrap(), (336, 336));
    assert_eq!(smart(Some(28)).frame(28, 28).unwrap(), (336, 336));
    assert!(smart(Some(28)).frame(0, 148).is_err());
}
