use batch::covers;

#[test]
fn crop_overlap_before_publishing_in_original_coordinates() {
    // Two reads 0..6 and 4..10, with a one-cell halo on each side.
    assert!(!covers(0..10, &mut [0..6, 4..10]));
    assert!(covers(0..10, &mut [5..10, 0..5]));
    assert!(!covers(0..10, &mut [0..4, 5..10]));
    assert!(!covers(0..10, &mut [0..5, 0..5]));
    assert!(covers(0..10, &mut [0..3, 3..5, 5..10]));
    assert!(covers(3..3, &mut []));
}

#[test]
fn compare_with_per_cell_write_counts() {
    for a in 0..=5 {
        for b in 0..=5 {
            for c in 0..=5 {
                for d in 0..=5 {
                    let once = a < b
                        && c < d
                        && (0..=5).all(|i| {
                            let count =
                                usize::from((a..b).contains(&i)) + usize::from((c..d).contains(&i));
                            count == usize::from((1..5).contains(&i))
                        });
                    assert_eq!(covers(1..5, &mut [a..b, c..d]), once);
                }
            }
        }
    }
}

#[test]
fn the_combined_read_must_fit() {
    use batch::{Constraint, Term};
    let limit = |ceiling| Constraint {
        terms: vec![Term {
            port: 1,
            axes: vec![0, 1],
            scale: 1,
        }],
        ceiling,
    };
    let tile: (u32, &[u64]) = (1, &[40, 40]);
    assert!(limit(4096).fits(&[tile, tile]).unwrap());
    assert!(!limit(4096).fits(&[tile, tile, tile]).unwrap());
    assert!(!limit(0).fits(&[tile]).unwrap());
    assert!(limit(0).fits(&[(1, &[0, 40])]).unwrap());
    assert!(limit(u64::MAX).fits(&[(1, &[u64::MAX, 2])]).is_err());
    assert!(limit(u64::MAX).fits(&[(1, &[u64::MAX, 1]), tile]).is_err());
    assert!(limit(10).fits(&[(1, &[2])]).is_err());
}

#[test]
fn two_pieces_must_agree_on_the_same_update_and_version() {
    use batch::{Fragment, Step, Update, complete_write};
    use state::Version;
    let update = Update {
        step: Step {
            request: 4,
            ordinal: 2,
        },
        effect: 0,
    };
    let next = Version {
        object: 8,
        revision: 3,
    };
    let part = |rows| (Fragment { update, rows }, next);
    let ready = |parts: &[_]| complete_write(update, next, 0..8, parts);
    assert!(ready(&[part(4..8), part(0..4)]));
    assert!(!ready(&[part(0..4)]));
    assert!(!ready(&[part(0..4), part(0..4), part(4..8)]));
    let mut stale = part(4..8);
    stale.1.revision -= 1;
    assert!(!ready(&[part(0..4), stale]));
    let mut other = part(4..8);
    other.0.update.effect = 1;
    assert!(!ready(&[part(0..4), other]));
    assert!(!complete_write(update, next, 0..0, &[]));
}
