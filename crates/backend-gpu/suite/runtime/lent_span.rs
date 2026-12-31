//! A fire lays its values over no chunk the runtime holds state in. A rung
//! under the top lends the span below its carve to state; the runtime clears
//! the rung a step asks (`ChunkFacts::step_rows`), so a fire's carve is that
//! rung's whatever rows its lanes carry: those in their window buffers, or
//! those a recurrence replays ahead of a one-row lane's own.

use engine::chunk::Evacuation;
use engine::fire::{FoldLen, Lineage, RsVerb, WindowFold};
use engine::load::Residency;
use engine::runahead::Runahead;

use crate::backend::{Boot, Clips, DeviceBoot, Lane, Seated, Shell};
use crate::model_logits::{CONTEXT, Fixture, PAGE, SEATS, fixture_in, load_on, same, word};
use backend_gpu::serve::StepView;
use backend_gpu::store::layout::{FIXED, LIST, RS, WINDOW};

/// Gemma 3's family at a window under the suite's context, its keys in rings
/// and what is not yet folded of them in window buffers, a global layer
/// beside; rows wide enough that a wider rung takes more chunks.
const WINDOWED: &str = r#"
load("./gemma3.poem", "config", "gemma3")

def model():
    return gemma3(config(size = "1b", layers = 2, vision = False, vocab = 512, window = 16, full_every = 2))
"#;
/// Nemotron 3's: a recurrence that has no step for the rows a lane buffers,
/// so replays them ahead of its own, an attention and a wide MLP beside.
pub(super) const REPLAYED: &str = r#"
load("./nemotron_h.poem", "config", "nemotron_h")

def model():
    return nemotron_h(config(size = "nano_4b", layers = 3, pattern = "M*-", vocab = 512, hidden = 1024, heads = 4, kv_heads = 1, mamba_heads = 16, inter = 8192))
"#;
/// Tokens' values that take more chunks at a wider rung, and beside them a
/// picture's, a row for each of its pixels.
pub(super) const PICTURED: &str = r#"
def model():
    s = struct(embed = embed(512, 256), wide = linear(256, 8192), narrow = linear(8192, 512))

    def forward(s, inputs):
        switch("reading", ["picture"])
        picture = fact.switch("reading", "picture")
        y = s.embed(inputs.on(~picture).tokens())
        output("logits", ops.linear.lm_head(s.wide(y).read(), s.narrow))
        arm = inputs.on(picture)
        x = arm.input("picture", "voxel", 1, dtype.f32)
        output("pixels", ops.elemwise.add(x, x), grid = arm.grid())

    return program(s, forward)
"#;
/// A chunk size at which a wider rung takes more chunks, and one at which the
/// rungs up to one far past the crowd's rows take as many: a fire then lays
/// that one's carve (`arena::Span::widen`).
const CHUNKS: [u64; 2] = [64 << 10, 32 << 20];
/// The rows each lane of the crowd holds folded, and carries in its buffer.
const FOLDED: u32 = 16;
const CARRIED: u32 = 8;

/// The share a load takes: past 8 GiB of pool, all the kernels index, no
/// rung lends.
fn room() -> Residency {
    let share = crate::gpu::share().budget.unwrap_or(u64::MAX);
    Residency {
        device: engine::Allowance {
            budget: Some(share.min(4 << 30)),
        },
        ..Residency::default()
    }
}

pub(super) fn fixture(name: &str, entry: &str) -> Fixture {
    let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    let file = format!("{name}.poem");
    files.push((file.clone(), entry.to_string()));
    let source = poem::star::Source::files(files).expect("the files are held");
    let program = poem::star::Program::open(&source, &file).unwrap_or_else(|why| panic!("{why:#}"));
    fixture_in(Some(&program), name, None, "")
}

/// Where a lane's state lies.
struct Set {
    pages: Vec<u32>,
    buffer: Vec<u32>,
    record: Vec<u32>,
}

/// `rows` rows of each lane of `lanes` (a slot, its set, the rows it holds
/// and how many of those are folded), every row up to `fold` more folded:
/// each lane's logits.
fn fire(
    shell: &mut Shell,
    fixture: &Fixture,
    lanes: &[(u32, &Set, u32, u32)],
    rows: u32,
    fold: u32,
) -> Vec<Vec<f32>> {
    let windowed = shell.pools().rings().is_some();
    let replays = shell.pools().rs_rows().map(|rs| rs.tokens);
    let held: Vec<_> = (lanes.iter())
        .map(|&(slot, set, have, folded)| {
            let tokens: Vec<u32> = (have..have + rows)
                .map(|at| (at * 37 + slot * 101 + 11) % 512)
                .collect();
            let after = folded + fold;
            // (a buffer is stated where the lane carries rows or leaves some)
            let buffers = have > folded || have + rows > after;
            let first = if have > folded { folded } else { after };
            let page = replays.unwrap_or(PAGE);
            let base = first / page * page;
            let buffer = &set.buffer[(base / page) as usize..(have + rows).div_ceil(page) as usize];
            let windows = match windowed && buffers {
                true => vec![(WINDOW, buffer.to_vec())],
                false => Vec::new(),
            };
            let window = windowed.then_some(WindowFold {
                base,
                fold: FoldLen::Host(fold),
                lineage: Lineage::Set,
            });
            let rs = match replays.is_some() && buffers {
                true => RsVerb::Buffer {
                    pages: buffer.to_vec(),
                    base,
                    folded,
                    fold: FoldLen::Host(fold),
                    lineage: Lineage::Set,
                },
                false => RsVerb::Fold,
            };
            (slot, set, have, folded, tokens, windows, window, rs)
        })
        .collect();
    let seated: Vec<Seated<'_>> = (held.iter())
        .map(
            |(slot, set, have, folded, tokens, windows, window, rs)| Seated {
                pages: &set.pages[..(have + rows).div_ceil(PAGE) as usize],
                held: Some(*have),
                refs: true,
                record: Some(&set.record),
                folded: *folded,
                windows,
                window: *window,
                rs,
                ..Seated::of(Lane {
                    slot: *slot,
                    word: word(&fixture.trace, rows),
                    tokens,
                })
            },
        )
        .collect();
    shell.fire_seated(&seated).expect("the fire lands")
}

/// The logits of the crowd's decode, its lanes carrying their last rows in
/// their buffers or having folded them, then of lanes whose keys lie in the
/// chunks the crowd's rung lends (none where every rung takes the same).
fn answers(
    fixture: &Fixture,
    chunk: u64,
    carrying: bool,
    holds: fn(&Shell) -> bool,
) -> Option<[Vec<Vec<f32>>; 2]> {
    // (the load's rates left to their estimates: no kernel is chosen here)
    let device = DeviceBoot {
        chunk_bytes: Some(chunk),
        measure: engine::rates::Measuring::Skip,
        ..crate::gpu::device_boot()
    };
    let mut shell = load_on(fixture, PAGE, CONTEXT, &device, room(), Runahead::F1)?;
    assert!(holds(&shell), "its lanes may carry rows");
    let facts = shell.pool_chunk_facts();
    shell
        .commit_segments(facts.segments.max)
        .expect("the segments commit");

    // What the runtime clears for a decode of the crowd: the chunks of the
    // smallest rung holding the rows its step asks (`flush_before_fire`,
    // `SlotPool::act_chunks`), a decode lane counted at its own row alone.
    let lane = engine::Lane {
        tokens: vec![1],
        replay_stated: Some(engine::LaneReplay {
            replayed: CARRIED,
            one_run: true,
        }),
        ..engine::Lane::default()
    };
    let asked = facts.step_rows(&engine::Step {
        lanes: vec![lane; SEATS as usize],
        ..engine::Step::default()
    });
    assert_eq!(asked, SEATS, "the runtime counts no row its lanes carry");
    let chunks = |rows: u32| {
        let rung = facts.act_chunks.iter().find(|(tokens, _)| *tokens >= rows);
        rung.expect("a rung holds them").1
    };
    let lent = facts.total_chunks - chunks(SEATS * CARRIED)..facts.total_chunks - chunks(asked);
    assert_eq!(
        lent.is_empty(),
        chunk == CHUNKS[1],
        "{:?}",
        facts.act_chunks
    );

    // Whole chunks above the seats', a list's or a record's each.
    let per = |id| facts.shape(id).expect("the load states it").slots_per_chunk;
    let pieces = shell.pools().pieces();
    let mut next = 1 + shell.pool_layout().seat_chunks();
    let mut take = |id, slots: u32| -> Vec<u32> {
        let first = next * per(id);
        next += slots.div_ceil(per(id));
        (first..first + slots).collect()
    };
    let pages = CONTEXT / PAGE;
    let buffer = match shell.pools().rs_rows() {
        Some(rs) => (RS, CONTEXT.div_ceil(rs.tokens)),
        None => (WINDOW, pages),
    };
    let crowd: Vec<Set> = (0..SEATS)
        .map(|_| Set {
            pages: take(LIST, pages),
            buffer: take(buffer.0, buffer.1),
            record: take(FIXED, pieces),
        })
        .collect();
    let count = lent.len() as u32;
    let kept = take(LIST, count * per(LIST));
    let from = kept.first().map_or(0, |first| first / per(LIST));
    let readers: Vec<Set> = (kept.chunks_exact(pages as usize))
        .map(|kept| Set {
            pages: kept.to_vec(),
            buffer: vec![0; buffer.1 as usize],
            record: take(FIXED, pieces),
        })
        .collect();
    assert!(next <= lent.start, "room for each");

    let seat = |at: usize| u32::try_from(at).expect("a seat");
    for (at, set) in crowd.iter().enumerate() {
        fire(
            &mut shell,
            fixture,
            &[(seat(at), set, 0, 0)],
            FOLDED,
            FOLDED,
        );
        let fold = if carrying { 0 } else { CARRIED };
        fire(
            &mut shell,
            fixture,
            &[(seat(at), set, FOLDED, FOLDED)],
            CARRIED,
            fold,
        );
    }
    let held = CONTEXT - PAGE;
    for set in &readers {
        fire(&mut shell, fixture, &[(0, set, 0, 0)], held, held);
    }
    // The readers' keys, moved under the crowd's rung as the runtime moves
    // state into what a rung lends.
    let moves = (lent.clone().enumerate())
        .map(|(at, to)| (from + seat(at), to))
        .collect();
    if !lent.is_empty() {
        shell
            .evacuate(&Evacuation { moves })
            .expect("the keys move");
    }

    let folded = if carrying { FOLDED } else { FOLDED + CARRIED };
    let lanes: Vec<_> = (crowd.iter().enumerate())
        .map(|(at, set)| (seat(at), set, FOLDED + CARRIED, folded))
        .collect();
    let decoded = fire(
        &mut shell,
        fixture,
        &lanes,
        1,
        FOLDED + CARRIED + 1 - folded,
    );
    let mut kept = Vec::new();
    for set in &readers {
        kept.extend(fire(&mut shell, fixture, &[(0, set, held, held)], 1, 1));
    }
    Some([decoded, kept])
}

/// `entry`'s lanes carrying rows beside their own leave what lies in the
/// chunks a rung lends as it was, and answer under their own rows' rung as
/// they do under a far wider one.
fn carries(name: &str, entry: &str, holds: fn(&Shell) -> bool) {
    let fixture = fixture(name, entry);
    let [narrow, whole] = CHUNKS;
    let Some([_, apart]) = answers(&fixture, narrow, false, holds) else {
        eprintln!("not asked: no device");
        return;
    };
    let [decoded, kept] = answers(&fixture, narrow, true, holds).expect("loaded before");
    assert!(!kept.is_empty(), "{name}: lanes in the lent chunks");
    same(
        &format!("{name}: keys in the chunks a rung lends"),
        &kept,
        &apart,
    );
    let [wide, _] = answers(&fixture, whole, true, holds).expect("loaded before");
    same(
        &format!("{name}: a decode at its own rows' rung"),
        &decoded,
        &wide,
    );
}

#[test]
fn a_fire_of_buffered_rows_lays_nothing_over_lent_chunks() {
    carries("lent_windowed", WINDOWED, |shell| {
        shell.pools().rings().is_some()
    });
}

#[test]
fn a_fire_of_replayed_rows_lays_nothing_over_lent_chunks() {
    carries("lent_replayed", REPLAYED, |shell| {
        shell.pools().rs_rows().is_some()
    });
}

/// A fire is refused by name where its carve takes more chunks than its
/// frame's rows are cleared for, and none where it takes as many: a decode
/// padded to its rung brings more rows than were cleared, and no more chunks.
#[test]
fn a_fire_past_what_its_frame_is_cleared_for_is_refused() {
    let fixture = fixture("lent_windowed", WINDOWED);
    let device = DeviceBoot {
        chunk_bytes: Some(CHUNKS[0]),
        measure: engine::rates::Measuring::Skip,
        ..crate::gpu::device_boot()
    };
    let Some(mut shell) = load_on(&fixture, PAGE, CONTEXT, &device, room(), Runahead::F1) else {
        eprintln!("not asked: no device");
        return;
    };
    let seats = shell.pools().seat_segments();
    shell
        .commit_segments(seats)
        .expect("the seats' segments commit");
    let tokens: Vec<u32> = (0..8).collect();
    let lanes: Vec<Seated<'_>> = (0..SEATS)
        .map(|slot| Seated {
            held: Some(0),
            ..Seated::of(Lane {
                slot,
                word: word(&fixture.trace, 8),
                tokens: &tokens,
            })
        })
        .collect();
    // (a fire of 32 rows, its rung's)
    for (cleared, held) in [
        (engine::fire::TOP_RUNG, true),
        (32, true),
        (17, true),
        (16, false),
    ] {
        let prepared = engine::frame::Shell::prepare(
            &mut shell,
            StepView {
                lanes: &lanes,
                cleared,
                attachments: &[],
                media: &[],
                clips: &[],
                folds: &[],
                done: None,
                guests: None,
                beams: &[],
            },
            None,
        );
        let refused = prepared.err().map(|why| why.to_string());
        assert_eq!(refused.is_none(), held, "cleared {cleared}: {refused:?}");
        assert!(refused.is_none_or(|why| why.contains("cleared for")));
    }
}

/// A picture's rows are no rows of a rung: every rung's carve holds the most a
/// fire carries, so the widest picture on one token's lane fires in a frame
/// cleared for that token.
#[test]
fn the_widest_picture_beside_one_token_fires_as_its_token_is_cleared() {
    const SIDE: u32 = 256;
    let device = DeviceBoot {
        chunk_bytes: Some(CHUNKS[0]),
        measure: engine::rates::Measuring::Skip,
        ..crate::gpu::device_boot()
    };
    if crate::gpu::bound(&device).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let fixture = fixture("lent_pictured", PICTURED);
    let mut shell = Shell::load(Boot {
        trace: fixture.trace.clone(),
        contract: &fixture.contract,
        checkpoint: &fixture.container,
        budget: poem_compiler::Budget::new(SEATS, 256),
        patches: None,
        voxels: Some(poem_compiler::VoxelLadder::new(SIDE * SIDE, 1)),
        profile: None,
        page_size: PAGE,
        context: CONTEXT,
        declared: None,
        slots: SEATS,
        runahead: Runahead::F1,
        device: &device,
        residency: room(),
        handed: None,
        check: None,
        places_programs: false,
    })
    .expect("the shell loads");
    let rungs = shell.pool_chunk_facts().act_chunks;
    assert!(rungs.len() > 1, "a rung lends: {rungs:?}");
    let seats = shell.pools().seat_segments();
    shell
        .commit_segments(seats)
        .expect("the seats' segments commit");
    let request = poem::Request::new(1, false).switched("reading", "picture");
    let lanes = [Seated {
        kv_less: true,
        ..Seated::of(Lane {
            slot: 0,
            word: fixture.trace.facts.word(&request),
            tokens: &[0],
        })
    }];
    let payload = vec![0; (SIDE * SIDE * 4) as usize];
    let clips = [Clips {
        lane: 0,
        boxes: &[[1, SIDE, SIDE]],
        payload: &payload,
        input: 0,
    }];
    let prepared = engine::frame::Shell::prepare(
        &mut shell,
        StepView {
            lanes: &lanes,
            cleared: 1,
            attachments: &[],
            media: &[],
            clips: &clips,
            folds: &[],
            done: None,
            guests: None,
            beams: &[],
        },
        None,
    );
    let refused = prepared.err().map(|why| why.to_string());
    assert_eq!(refused, None, "{rungs:?}");
}
