#![cfg(target_vendor = "apple")]

//! A lane's pooled row is its own whatever order the fire's groups are
//! seated in: a packing lays its lanes group by group, so where two groups'
//! lanes are seated in turn a packed segment's place is another lane's seat.
//! ESM-2 scales a lane's rows by the share of them its masks leave, a pool:
//! each lane answers as it does ungrouped at the same seat, bit for bit.

use backend_metal::Lane;
use backend_metal::serve::Seated;
use poem::Request;

use super::a_scattered_pool_serves_the_same_logits::{fixture_of, load_with};

const MASK: u32 = 32;

#[test]
fn a_lane_s_pool_is_its_own_whatever_order_its_groups_are_seated_in() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("not asked: no Metal device");
        return;
    }
    let fixture = fixture_of("esm2(size=t12_35m)", Some(2));
    let mut shell = load_with(&fixture, 256);
    let texts: [&[u32]; 4] = [
        &[0, 5, MASK, MASK, 9, 2],
        &[0, 7, 8, 9, 10, 11, 12, 13, 2],
        &[0, MASK, 6, 2],
        &[0, 20, MASK, 19, 18, 17, MASK, 16, 15, 14, 2],
    ];
    let mut answers = |groups: [Option<u32>; 4]| -> Vec<Vec<u32>> {
        let lanes: Vec<Seated<'_>> = (0u32..)
            .zip(texts)
            .zip(groups)
            .map(|((slot, tokens), group)| Seated {
                group,
                kv_less: true,
                ..Seated::of(Lane {
                    slot,
                    word: fixture
                        .trace
                        .facts
                        .word(&Request::new(tokens.len() as u32, false)),
                    tokens,
                })
            })
            .collect();
        let rows = shell.fire_seated(&lanes).expect("the texts fire");
        assert!(rows.iter().flatten().all(|v| v.is_finite()));
        (rows.iter())
            .map(|row| row.iter().map(|v| v.to_bits()).collect())
            .collect()
    };
    let own = answers([None; 4]);
    for groups in [[0, 0, 1, 1], [0, 1, 0, 1], [1, 0, 0, 1]] {
        let got = answers(groups.map(Some));
        let moved: Vec<usize> = (0..4).filter(|&at| got[at] != own[at]).collect();
        assert!(moved.is_empty(), "groups {groups:?}: lanes {moved:?}");
    }
}
