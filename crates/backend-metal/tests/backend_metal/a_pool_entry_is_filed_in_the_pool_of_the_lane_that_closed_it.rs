#![cfg(target_vendor = "apple")]

//! A pool's entry is filed in the pool of the lane whose row closed it, and
//! in no other: `attn.pool_boundary` names each row's request by its lane in
//! the fire, wherever its arm's window starts, and every reader reads that
//! request against the whole fire's tables. Each lane's entries, read back
//! from its pages, are those of its twin that fired the same rows alone:
//! two decodes beside a prompt (the decodes' arm cut past the prompt's
//! lane, each decode closing an entry at a position the lane before it
//! holds), the same fire again on other lanes, and two decodes behind a
//! lane of another reading. The last has rows of one arm alone, every
//! reader's window past lane 0: it holds while the arm and its readers
//! count lanes alike, and guards the readers, which must read the whole
//! fire's tables.

use backend_metal::serve::Seated;
use backend_metal::store::layout::LIST;
use backend_metal::{Lane, Shell};
use poem::{
    Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight, fact, ops, trace_hybrid,
};
use poem_compiler::Budget;

use crate::a_scattered_pool_serves_the_same_logits::{Fixture, Load, fixture_from};

const VOCAB: u32 = 64;
const WIDTH: u64 = 128;
const HEAD_DIM: u32 = 64;
const HEADS: u32 = 1;
const POOL_ROW: &str = "pool";
const CONTEXT: u32 = 256;
/// Three lanes fired together, the same three again, their twins, two
/// decodes behind the other reading's lane, and that lane.
const SLOTS: u32 = 12;
const FRONT: u32 = 11;
/// The lanes' prompts: the prompt's lane holds every position the first
/// decode closes at, and the first decode's every position the second's.
const PROMPT: u32 = 100;
const CHUNK: u32 = 32;
const FIRST: u32 = 39;
const SECOND: u32 = 19;

/// A `float` reading of no kv, and a `text` reading whose rows file one
/// pool entry every `ratio` rows (the closing row's token's row of a table,
/// so an entry is the same bits in any fire) and read the pool back.
struct Micro(u32);

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        spec.kv(
            POOL_ROW,
            Dtype::Bf16,
            [u64::from(HEAD_DIM) / u64::from(self.0)],
            HEAD_DIM,
        );
        spec
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["text", "float"]);
        let ratio = self.0;
        let w = |name: &str, out: u64, inner: u64| Weight::sym(name, [out, inner], Dtype::Bf16);
        let table = w("embed", u64::from(VOCAB), WIDTH);
        let float = inputs.on(fact::switch_is("reading", "float"));
        let f = ops::gather::embed(&float.tokens(), &table, VOCAB);
        poem::output(
            "float",
            &ops::linear::matmul(&f, &w("f", WIDTH, WIDTH)),
            None,
        );
        let text = inputs.on(fact::switch_is("reading", "text"));
        let x = ops::gather::embed(&text.tokens(), &table, VOCAB);
        let positions = text.positions();
        let (bpos, breq, _) = ops::attn::pool_boundary(&positions, &text.row_valid(), ratio);
        let entries = ops::gather::embed(
            &text.tokens(),
            &w("entry", u64::from(VOCAB), u64::from(HEAD_DIM)),
            VOCAB,
        );
        ops::attn::pool_kv_append(
            &entries,
            &bpos,
            &breq,
            text.kv(POOL_ROW),
            &text.write_page(POOL_ROW),
            &text.write_offset(POOL_ROW),
            ratio,
        );
        let q = ops::linear::matmul(&x, &w("q", u64::from(HEAD_DIM), WIDTH));
        let (pooled, _) = ops::attn::pool_lse(
            &q,
            &positions,
            &text.request_of_token(),
            text.kv(POOL_ROW),
            ratio,
            HEADS,
            HEAD_DIM,
            0.125,
            None,
            None,
        )
        .expect("the pool is read");
        let x = ops::elemwise::add(
            &x,
            &ops::linear::matmul(&pooled, &w("p", WIDTH, u64::from(HEAD_DIM))),
        );
        let h = ops::gather::gather_rows(&x, &text.readout_rows());
        poem::output("logits", &ops::linear::lm_head(&h, &table), None);
    }
}

fn tokens(salt: u32, rows: u32) -> Vec<u32> {
    (0..rows).map(|t| (t * 7 + 3 + salt * 13) % VOCAB).collect()
}

fn serve(ratio: u32, fixture: &Fixture) {
    let mut shell = Load {
        budget: Budget::new(4, 64),
        slots: SLOTS,
        ..Load::default()
    }
    .boot(fixture)
    .and_then(|mut shell| shell.raise_whole().map(|()| shell))
    .expect("the shell loads");
    let page = shell.paging().page_size;
    let per = CONTEXT.div_ceil(page);
    let (facts, first) = (shell.pool_chunk_facts(), shell.pool_layout().free_chunk());
    let list = facts.shape(LIST).expect("a kv list").slots_per_chunk;
    let chunks = first + (SLOTS * per).div_ceil(list);
    shell
        .commit_segments(chunks.div_ceil(facts.segment_chunks))
        .expect("the segments commit");
    let pages: Vec<Vec<u32>> = (0..SLOTS)
        .map(|slot| (0..per).map(|at| first * list + slot * per + at).collect())
        .collect();
    let word = |reading: &str, rows: u32| {
        fixture
            .trace
            .facts
            .word(&Request::new(rows, false).switched("reading", reading))
    };
    let float = [11u32];
    // `(slot, tokens, held)` text lanes, behind a kv-less float lane where
    // `behind`.
    let fire = |shell: &mut Shell, lanes: &[(u32, &[u32], u32)], behind: bool| {
        let mut seated: Vec<Seated<'_>> = lanes
            .iter()
            .map(|&(slot, tokens, held)| Seated {
                pages: &pages[slot as usize],
                held: Some(held),
                refs: true,
                ..Seated::of(Lane {
                    slot,
                    word: word("text", tokens.len() as u32),
                    tokens,
                })
            })
            .collect();
        if behind {
            seated.insert(
                0,
                Seated {
                    kv_less: true,
                    ..Seated::of(Lane {
                        slot: FRONT,
                        word: word("float", 1),
                        tokens: &float,
                    })
                },
            );
        }
        shell.fire_seated(&seated).expect("the fire serves");
    };
    // A slot's closed entries, `rows` of its positions filed.
    let entries = |shell: &mut Shell, slot: u32, rows: u32| -> Vec<u8> {
        let mut bytes = Vec::new();
        for &at in &pages[slot as usize] {
            let read = shell
                .read_slot_bytes(LIST, at)
                .expect("the slot's pages read");
            bytes.extend_from_slice(&read[..(page / ratio * HEAD_DIM * 2) as usize]);
        }
        let entry = HEAD_DIM as usize * 2;
        bytes.truncate((rows / ratio) as usize * entry);
        bytes
    };
    for slot in 0..SLOTS {
        shell.open(slot).expect("a slot opens");
    }
    let (prompt, first, second) = (
        tokens(1, PROMPT + CHUNK),
        tokens(2, FIRST + 1),
        tokens(3, SECOND + 1),
    );
    let history = |shell: &mut Shell, slot: u32, all: &[u32], held: u32| {
        let mut at = 0u32;
        while at < held {
            let end = (at + 64).min(held);
            fire(shell, &[(slot, &all[at as usize..end as usize], at)], false);
            at = end;
        }
    };
    // `(prompt, first, second)` slots each.
    let sets: [[u32; 3]; 3] = [[0, 1, 2], [3, 4, 5], [6, 7, 8]];
    for set in &sets {
        history(&mut shell, set[0], &prompt, PROMPT);
        history(&mut shell, set[1], &first, FIRST);
        history(&mut shell, set[2], &second, SECOND);
    }
    let (behind_first, behind_second) = (9u32, 10u32);
    history(&mut shell, behind_first, &first, FIRST);
    history(&mut shell, behind_second, &second, SECOND);
    let chunk = &prompt[PROMPT as usize..];
    let closing = |all: &[u32], held: u32| all[held as usize..held as usize + 1].to_vec();
    let (first_row, second_row) = (closing(&first, FIRST), closing(&second, SECOND));
    // The twins, each alone.
    let twin = sets[2];
    fire(&mut shell, &[(twin[0], chunk, PROMPT)], false);
    fire(&mut shell, &[(twin[1], &first_row, FIRST)], false);
    fire(&mut shell, &[(twin[2], &second_row, SECOND)], false);
    // The three together, given in both orders: one body, other lanes.
    for (set, reversed) in [(sets[0], false), (sets[1], true)] {
        let mut lanes = vec![
            (set[0], chunk, PROMPT),
            (set[1], &first_row[..], FIRST),
            (set[2], &second_row[..], SECOND),
        ];
        if reversed {
            lanes.reverse();
        }
        fire(&mut shell, &lanes, false);
    }
    fire(
        &mut shell,
        &[
            (behind_first, &first_row, FIRST),
            (behind_second, &second_row, SECOND),
        ],
        true,
    );
    let lengths = [PROMPT + CHUNK, FIRST + 1, SECOND + 1];
    let names = ["the prompt", "the first decode", "the second decode"];
    let mut checked: Vec<(String, u32, u32, u32)> = Vec::new();
    for (which, set) in [
        ("beside a prompt", sets[0]),
        ("again on other lanes", sets[1]),
    ] {
        for lane in 0..3 {
            checked.push((
                format!("{} {which}", names[lane]),
                set[lane],
                twin[lane],
                lengths[lane],
            ));
        }
    }
    for (lane, slot) in [(1, behind_first), (2, behind_second)] {
        checked.push((
            format!("{} behind another reading", names[lane]),
            slot,
            twin[lane],
            lengths[lane],
        ));
    }
    let mut astray = Vec::new();
    for (name, slot, twin, rows) in checked {
        let (got, want) = (
            entries(&mut shell, slot, rows),
            entries(&mut shell, twin, rows),
        );
        let entry = HEAD_DIM as usize * 2;
        let wrong: Vec<usize> = (0..got.len() / entry)
            .filter(|e| got[e * entry..(e + 1) * entry] != want[e * entry..(e + 1) * entry])
            .collect();
        if !wrong.is_empty() {
            astray.push(format!("{name} holds entries {wrong:?}"));
        }
    }
    assert!(
        astray.is_empty(),
        "pool at {ratio}: lanes hold entries not their own (each twin alone holds its rows' \
         entries there): {}",
        astray.join("; ")
    );
}

#[test]
fn a_pool_entry_is_filed_in_the_pool_of_the_lane_that_closed_it() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    for ratio in [2, 1] {
        let name = format!("pool-entry-filed-{ratio}");
        let trace = trace_hybrid(&name, &Micro(ratio), Platform::Metal);
        serve(ratio, &fixture_from(trace, &name));
    }
}
