#![cfg(target_vendor = "apple")]

//! A copy of kv pages answers for itself: its caller or its sink is told how it
//! ended, whatever is copied after it, and a fire committed behind one that did
//! not land is lost with it. The fires after read the pages copied from, bit for
//! bit.

use std::sync::{Arc, Mutex};

use backend_metal::serve::Seated;
use backend_metal::store::layout::LIST;
use backend_metal::{Lane, Shell};
use engine::chunk::SlotCopy;
use engine::{DeviceReach, Landing, MemoryDomain};

use super::a_scattered_pool_serves_the_same_logits::{fixture_of, load_with, same, word};

const CONTEXT: u32 = 256;
const PROMPT: u32 = 40;

fn copy(slots: &[u32], to: &[u32]) -> SlotCopy {
    let device = MemoryDomain::Device {
        ordinal: 0,
        reach: DeviceReach::HostShared,
    };
    SlotCopy {
        shape: LIST,
        src: device,
        dst: device,
        slots: slots.iter().copied().zip(to.iter().copied()).collect(),
        runs: Vec::new(),
    }
}

#[test]
fn a_fire_behind_a_failed_copy_is_lost_with_it() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let fixture = fixture_of("qwen3(layers=2,size=0p6b)", None);
    let mut shell = load_with(&fixture, CONTEXT);
    let facts = shell.pool_chunk_facts();
    let per = facts.shape(LIST).expect("a kv list").slots_per_chunk;
    let pages = (PROMPT + 1).div_ceil(shell.paging().page_size);
    let first = shell.pool_layout().free_chunk() * per;
    let chunks = shell.pool_layout().free_chunk() + (3 * pages).div_ceil(per);
    shell
        .commit_segments(chunks.div_ceil(facts.segment_chunks))
        .expect("the segments commit");
    let run = |at: u32| -> Vec<u32> { (first + at * pages..first + (at + 1) * pages).collect() };
    let (from, to, other) = (run(0), run(1), run(2));

    let fire = |shell: &mut Shell, tokens: &[u32], held: u32, pages: &[u32]| {
        shell.fire_seated(&[Seated {
            replay_stated: None,
            pages,
            folded: held,
            held: Some(held),
            record: Some(&[]),
            refs: true,
            ..Seated::of(Lane {
                slot: 0,
                word: word(&fixture.trace, tokens.len() as u32),
                tokens,
            })
        }])
    };
    let prompt: Vec<u32> = (0..PROMPT).map(|at| (at * 37 + 11) % 256).collect();
    fire(&mut shell, &prompt, 0, &from).expect("the prompt lands");
    let want = fire(&mut shell, &[7], PROMPT, &from).expect("the step lands");

    // The fire behind it, then the one after, on the pages copied from.
    backend_metal::device::fail_next_frame();
    shell.copy_slots(&copy(&from, &to)).expect("committed");
    let lost = fire(&mut shell, &[7], PROMPT, &to).expect_err("lost with the copy");
    assert!(lost.to_string().contains("did not land"), "{lost}");
    shell.settle_copies().expect_err("its caller is told too");
    let got = fire(&mut shell, &[7], PROMPT, &from).expect("the step lands");
    same("the pages copied from", &got, &want);

    // A later copy does not hide it.
    let kv = |to: u32| engine::transfer::KvRun {
        src_page: from[0],
        src_token: 0,
        dst_page: to,
        dst_token: 0,
        tokens: 1,
    };
    backend_metal::device::fail_next_frame();
    shell.copy_kv(&[kv(to[0])]).expect("committed");
    shell.copy_kv(&[kv(other[0])]).expect("committed");
    shell.drain().expect("what waits takes no verdict");
    shell.settle_copies().expect_err("the first did not land");
    shell.settle_copies().expect("said once");

    // Its sink is told so too, and once settled it costs no fire.
    let said = Arc::new(Mutex::new(Vec::new()));
    let told = Arc::clone(&said);
    let sink: engine::LandingSink =
        Arc::new(move |token, landing| told.lock().unwrap().push((token, landing)));
    for fails in [true, false] {
        if fails {
            backend_metal::device::fail_next_frame();
        }
        let now = shell.copy_slots_landing(&copy(&from, &to), Some((Arc::clone(&sink), 9)));
        assert!(!now.expect("committed"), "a copy on the device");
        assert_eq!(shell.settle_copies().is_err(), fails);
        let landing = said.lock().unwrap().pop().expect("told once it ended");
        assert_eq!(matches!(landing, (9, Landing::Failed(_))), fails);
        let got = fire(&mut shell, &[7], PROMPT, if fails { &from } else { &to });
        same("after a copy told", &got.expect("the step lands"), &want);
    }
}
