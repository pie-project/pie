//! Prompts of nearby lengths run the programs the first one traced: a prefill
//! is padded to its row rung, and the runtime's cut at the last whole page
//! before the prompt's end (where a hybrid keeps its recurrent state) leaves
//! a tail whose length reaches no program text. Over a dry device: nothing
//! runs, every new program is counted.

use std::path::Path;

use crate::common_llm::{Refs, Seq};
use backend_xla::{Boot, DeviceBoot, Lane, Seated, Shell};
use poem::{Platform, Request};
use poem_compiler::Budget;

const PAGE: u32 = 16;
const CONTEXT: u32 = 2048;
const SLOTS: u32 = 8;

fn shell(name: &str) -> Shell {
    shell_of(name, None, (64, 2048))
}

/// `name` loaded for fires of so many lanes and tokens.
fn shell_of(name: &str, steps: Option<&engine::StepRules>, (lanes, tokens): (u32, u32)) -> Shell {
    let deployment = poem_compiler::catalog::deployment(name).expect("the deployment is listed");
    let trace = deployment.trace(Platform::Xla);
    let paging =
        backend_xla::store::kv::Paging::of(PAGE, CONTEXT, SLOTS, u64::from(SLOTS * CONTEXT / PAGE))
            .expect("the paging lays out");
    let kv_budget = backend_xla::store::pool_demand(&trace, paging).expect("the pools size");
    // A tower's patches at the ladder a load lays for them, as a load of
    // this budget does: the dry shell sizes every axis the trace declares.
    let patches = backend_xla::api::patch_ladder(
        &trace,
        &engine::load::Budgets {
            max_tokens: tokens,
            ..engine::load::Budgets::default()
        },
    );
    let contract = checkpoint::contract::ModelContract {
        alignment: 1,
        tensors: Vec::new(),
        groups: Vec::new(),
        factors: Default::default(),
    };
    Shell::load_dry(
        Boot {
            trace,
            contract: &contract,
            checkpoint: Path::new("/dev/null"),
            budget: Budget {
                max_lanes: lanes,
                max_tokens: tokens,
                buckets: Vec::new(),
                readouts_per_lane: poem_compiler::arena::READOUTS_PER_LANE,
                lane_readouts: 0,
            },
            patches,
            page_size: PAGE,
            context: CONTEXT,
            slots: SLOTS,
            kv_budget: Some(kv_budget),
            allowance: engine::Allowance::WHOLE,
            device: &DeviceBoot::default(),
            steps,
        },
        None,
        false,
    )
    .expect("the dry shell loads")
}

/// One prompt of `n` tokens as the runtime fires it for a hybrid: the rows
/// to the last whole page, then the tail behind them (one fire when the
/// prompt ends on a page).
fn prefill(shell: &mut Shell, n: u32) {
    let facts = shell.trace().facts.clone();
    let mut refs = Refs::of_facts(shell.chunk_facts());
    let mut seq = Seq::new(0);
    let cut = n / PAGE * PAGE;
    let tokens = vec![7u32; n as usize];
    let mut pieces = vec![(0, cut)];
    if cut < n {
        pieces.push((cut, n));
    }
    if cut == 0 {
        pieces = vec![(0, n)];
    }
    shell.open(0).expect("the slot opens");
    for (from, to) in pieces {
        let word = facts.word(&Request::new(to - from, false));
        let lane = seq.lane_of(CONTEXT, word, &mut refs, vec![0; (to - from) as usize]);
        let mut seated = seated(&lane, word, &tokens[from as usize..to as usize], to);
        seated.held = Some(from);
        shell.fire_full(&[seated]).expect("the piece fires");
        seq.held = to;
    }
}

/// `lane`'s slot refs as the shell seats them, reaching `after` rows.
fn seated<'a>(
    lane: &'a engine::fire::Lane,
    word: u64,
    tokens: &'a [u32],
    after: u32,
) -> Seated<'a> {
    let mut seated = Seated::of(Lane {
        slot: lane.slot,
        word,
        tokens,
    });
    let pages = after.div_ceil(PAGE) as usize;
    let table = lane
        .tables
        .first()
        .map_or(&[][..], |(_, table)| table.as_slice());
    seated.pages = &table[..pages.min(table.len())];
    seated.fixed = lane.record.pieces();
    seated
}

/// After the ladder, a prompt whose lanes state masks, folded or buffered,
/// alone or beside decodes, a plain one beside a decode, and a drafting
/// lane's masked window or fresh prompt, read whole, run programs it laid.
#[test]
fn a_masked_prompt_runs_the_ladders_programs() {
    use engine::fire::{FoldLen, Lineage, Mask, Masking, RsVerb};
    const HELD: u32 = 64;
    const ROWS: [u32; 17] = [
        2, 3, 5, 7, 8, 14, 15, 16, 17, 29, 30, 31, 32, 63, 64, 100, 127,
    ];
    // Without its vision tower: a load seating a tower's patches lays no
    // warm ladder (`Shell::ladder`), and this case is the ladder's.
    let name = "qwen35(drafter=mtp,size=d0p8b)-mtp-bf16-kv-bf16";
    // The drafts a drafting lane carries, as the program's meta states them.
    let meta: serde_json::Value = serde_json::from_str(
        &poem_compiler::catalog::deployment(name)
            .expect("the deployment is listed")
            .meta(),
    )
    .expect("the meta is JSON");
    let depth = meta
        .pointer("/draft/depth")
        .and_then(serde_json::Value::as_u64)
        .and_then(|depth| u32::try_from(depth).ok())
        .expect("the model drafts");
    let rules = engine::StepRules {
        draft_depth: depth,
        ..engine::StepRules::runtime()
    };
    let mut shell = shell_of(name, Some(&rules), (64, 2048));
    shell
        .warm_maintenance()
        .expect("the maintenance programs lay");
    let stated = shell.stated_steps(&rules);
    let steps = stated.shapes.clone();
    shell.set_steps(stated.shapes);
    shell.prewarm().expect("the ladder lays");
    let facts = shell.trace().facts.clone();
    let mut refs = Refs::of_facts(shell.chunk_facts());
    let tokens = vec![7u32; CONTEXT as usize];
    let tables: Vec<engine::fire::Lane> = (0..SLOTS)
        .map(|at| {
            let word = facts.word(&Request::new(ROWS[ROWS.len() - 1], false));
            let held = HELD + ROWS[ROWS.len() - 1];
            Seq::new(at).lane_of(CONTEXT, word, &mut refs, vec![0; held as usize])
        })
        .collect();
    let laid = shell.device().dry_texts().len();
    let mut missed = Vec::new();
    let (rs_shape, rs_tokens) = refs
        .shapes(|s| s.role == engine::SlotRole::RsBuffer)
        .into_iter()
        .find_map(|s| match s.kind {
            engine::SlotKind::List { tokens, .. } => Some((s.id, tokens)),
            _ => None,
        })
        .expect("a hybrid's rs list");
    // (nothing runs: every lane names the same slots)
    let rs: Vec<u32> = (0..ROWS[ROWS.len() - 1].div_ceil(rs_tokens) + 1)
        .map(|_| refs.take(rs_shape))
        .collect();
    let mut buffered_fires = 0;
    // (held, rows): a drafting window and fresh prompts, or a prompt's tail
    let drafting = [(HELD, 1 + depth), (0, 2), (0, 16), (0, 29), (0, 31)];
    let tails = ROWS.map(|rows| (HELD, rows));
    for (prompts, decodes, masked, buffers, drafts) in [
        (1u32, 0u32, false, false, false),
        (1, 0, true, false, false),
        (2, 0, true, false, false),
        (4, 0, true, false, false),
        (1, 1, false, false, false),
        (1, 1, true, false, false),
        (2, 6, true, false, false),
        (4, 4, true, false, false),
        (1, 0, true, true, false),
        (2, 0, true, true, false),
        (4, 0, true, true, false),
        (1, 1, true, true, false),
        (1, 0, false, false, true),
        (1, 0, true, false, true),
        (2, 0, true, false, true),
        (4, 0, true, false, true),
    ] {
        for &(held, rows) in if drafts { &drafting[..] } else { &tails[..] } {
            let lanes: Vec<_> = (0..prompts + decodes)
                .map(|at| {
                    let rows = if at < prompts { rows } else { 1 };
                    shell.open(at).expect("the slot opens");
                    let masked = masked && at < prompts;
                    let request = Request::new(rows, masked).drafting(drafts && at < prompts);
                    (&tables[at as usize], facts.word(&request), rows)
                })
                .collect();
            let every: Vec<u32> = (0..rows).collect();
            let mask = Masking::Extent(Mask::new(vec![0, held + rows], u64::from(held + rows)));
            let verbs: Vec<RsVerb> = (0..lanes.len())
                .map(|_| RsVerb::Buffer {
                    pages: rs.clone(),
                    base: HELD,
                    folded: HELD,
                    fold: FoldLen::Host(0),
                    lineage: Lineage::Set,
                })
                .collect();
            if buffers {
                let step = engine::StepComposition {
                    treatment: engine::Treatment::Buffers,
                    decode_lanes: decodes,
                    prompt_lanes: prompts,
                    prompt_rows: prompts * rows,
                    rows: prompts * rows + decodes,
                    lane_rows: engine::shapes::Span { lo: rows, hi: rows },
                    readout_rows: prompts + decodes,
                    attachments: engine::Attachments {
                        mask: true,
                        ..Default::default()
                    },
                    ..engine::StepComposition::default()
                };
                let Ok(shape) = steps.fire_shape(&step) else {
                    continue;
                };
                shell.shape_next(Some(shape));
                buffered_fires += 1;
            }
            let seated: Vec<Seated<'_>> = lanes
                .iter()
                .enumerate()
                .map(|(at, (lane, word, rows))| {
                    let mut lane = seated(lane, *word, &tokens[..*rows as usize], held + rows);
                    lane.held = Some(held);
                    if drafts && (at as u32) < prompts {
                        lane.readout = Some(&every);
                    }
                    lane.mask = (masked && (at as u32) < prompts).then_some(&mask);
                    if buffers {
                        lane.rs = &verbs[at];
                    }
                    lane
                })
                .collect();
            let before = shell.device().dry_texts().len();
            shell.fire_full(&seated).expect("the fire lays");
            if shell.device().dry_texts().len() > before {
                missed.push((prompts, decodes, masked, buffers, drafts, rows));
            }
        }
    }
    assert!(buffered_fires > 0, "the set states buffered prompts");
    assert!(
        missed.is_empty(),
        "fires (prompts, decodes, masked, buffered, drafting, rows) past the {laid} programs laid: {missed:?}"
    );
}

/// A program whose rows differ for a masked lane gives that lane a class of
/// its own: its steps after the ladder run programs the ladder laid, and one
/// beside plain steps, which no ladder lays, is built and not refused.
#[test]
fn a_masked_step_of_a_class_of_its_own_runs_the_ladders_programs() {
    use engine::chunk::{SlotKind, SlotRole};
    use engine::fire::{Mask, Masking};
    const HELD: u32 = 64;
    let name = "gemma4(audio=false,layers=17,size=e2b,vision=false)-bf16-kv-bf16";
    let mut shell = shell_of(name, None, (SLOTS, 64));
    shell.prewarm().expect("the ladder lays");
    shell.device().seal();
    let facts = shell.trace().facts.clone();
    let word = |masked| facts.word(&Request::new(1, masked));
    assert_ne!(word(true), word(false), "the program reads the mask fact");
    let mut refs = Refs::of_facts(shell.chunk_facts());
    let lanes: Vec<_> = (0..4)
        .map(|at| {
            let held = vec![0; HELD as usize + 1];
            let lane = Seq::new(at).lane_of(CONTEXT, word(false), &mut refs, held);
            let mut fixed = lane.record.pieces().to_vec();
            for ring in refs.shapes(|s| s.role == SlotRole::Ring) {
                let SlotKind::Fixed { pieces } = ring.kind else {
                    unreachable!("a ring is pieces")
                };
                let slots = (0..pieces).map(|_| refs.take(ring.id));
                fixed.push((ring.id, slots.map(|slot| [slot, slot]).collect()));
            }
            (lane, fixed)
        })
        .collect();
    let mask = Masking::Extent(Mask::new(vec![0, HELD + 1], u64::from(HELD + 1)));
    for (masked, plain) in [(1, 0), (3, 0), (4, 0), (0, 4), (1, 3)] {
        let steps: Vec<Seated<'_>> = (lanes.iter().take(masked + plain).enumerate())
            .map(|(at, (lane, fixed))| {
                let mut step = seated(lane, word(at < masked), &[7], HELD + 1);
                step.fixed = fixed;
                step.held = Some(HELD);
                step.mask = (at < masked).then_some(&mask);
                step
            })
            .collect();
        let before = shell.device().dry_texts().len();
        shell
            .fire_full(&steps)
            .unwrap_or_else(|why| panic!("{masked} masked beside {plain}: {why}"));
        let built = shell.device().dry_texts().len() - before;
        assert_eq!(
            built,
            usize::from(masked > 0 && plain > 0),
            "{masked} masked beside {plain}: programs built after the ladder"
        );
    }
}

#[test]
fn prompts_of_nearby_lengths_trace_no_new_program() {
    let mut shell = shell("qwen35(size=d0p8b)-bf16-kv-bf16");
    prefill(&mut shell, 551);
    let first = shell.device().dry_texts().len();
    // A tail of one row is a decode fire, which runs the decode programs.
    for n in (540..=572).filter(|n| n % PAGE != 1) {
        prefill(&mut shell, n);
    }
    let texts = shell.device().dry_texts();
    assert_eq!(
        texts.len(),
        first,
        "prompts of 540 to 572 tokens traced {} programs past the first prompt's {first}",
        texts.len() - first
    );
}
