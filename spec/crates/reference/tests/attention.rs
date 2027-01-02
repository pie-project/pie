use reference::attention::{Entry, row};
fn entry(readable: bool, visible: bool, report: bool) -> Entry {
    Entry {
        readable,
        visible,
        report,
    }
}

#[test]
fn a_hole_is_neither_a_key_nor_the_end_of_the_list() {
    let ids = [1, -1, 2, 3];
    let rows = [
        entry(true, true, true),
        entry(false, false, false),
        entry(true, true, false),
        entry(true, false, false),
    ];
    let r = row(&rows, None, |i| match ids[i] {
        1 => (0., 2.),
        2 => (0., 6.),
        3 => (5., 9.),
        _ => panic!("invalid lookup"),
    });
    assert_eq!(r.reported, [(0, 0.5)]);
    assert_eq!(r.value, 4.);
    assert_eq!(r.log2_mass, 1.);
}

#[test]
fn empty_segments_and_score_only_sinks() {
    let e = row(&[], None, |_| unreachable!());
    assert_eq!((e.value, e.log2_mass), (0., f64::NEG_INFINITY));
    let one = [entry(true, true, true)];
    let zero = row(&one, None, |_| (f64::NEG_INFINITY, 10.));
    assert_eq!((zero.value, zero.log2_mass), (0., f64::NEG_INFINITY));
    let r = row(&one, Some(0.), |_| (0., 8.));
    assert_eq!((r.value, r.log2_mass), (4., 1.));
    assert_eq!(r.reported, [(0, 0.5)]);
}
