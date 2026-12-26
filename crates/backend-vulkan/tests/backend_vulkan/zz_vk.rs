//! TEMP
use crate::model_logits::{dump, fixture_in, load, word};
use crate::backend::Lane;
#[path = "../../../backend-gpu/suite/zz_ringed.rs"]
mod ringed;

#[test]
fn zz_vk_values() {
    for (family, args) in ringed::RINGED {
        let tag = format!("{family}-ringed");
        let fixture = fixture_in(Some(&ringed::narrowed(family, args)), &tag, None, "");
        let mut shell = load(&fixture, 256).expect("a device");
        for slot in 0..4 {
            shell.open(slot).expect("the slot opens");
        }
        let (mut rows, mut fresh) = (Vec::new(), Vec::new());
        let mut held = [Vec::new(), Vec::new()];
        for fire in ringed::past_the_ring() {
            let lanes: Vec<Lane<'_>> = (fire.iter())
                .map(|(slot, tokens)| Lane {
                    slot: *slot,
                    word: word(&fixture.trace, tokens.len() as u32),
                    tokens,
                })
                .collect();
            rows.extend(shell.fire(&lanes).expect("the fire lands"));
            for (slot, tokens) in &fire {
                held[*slot as usize].extend_from_slice(tokens);
                shell.open(3).expect("the slot opens");
                let lane = Lane {
                    slot: 3,
                    word: word(&fixture.trace, held[*slot as usize].len() as u32),
                    tokens: &held[*slot as usize],
                };
                fresh.extend(shell.fire(&[lane]).expect("the whole lands"));
            }
        }
        dump(&tag, &rows);
        dump(&format!("{family}-fresh"), &fresh);
    }
}
