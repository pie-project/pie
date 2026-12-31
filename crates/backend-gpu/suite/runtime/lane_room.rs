//! A lane that asks a fire for more room than the load keeps for one, on a
//! device that has none left, is refused alone and by name; the lanes beside
//! it fire. No device is opened: the loads are fitted to stated ones.

use backend_gpu::books::{Owner, owners};
use backend_gpu::named::{Facts, Named};
use backend_gpu::serve::{Boot, Lane, Seated, Shell, StepView};
use engine::fire::{Mask, Masking};
use engine::frame::Shell as _;
use poem::ops::{attn, elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows, Weight, trace_hybrid};
use poem_compiler::Budget;

use super::declared_context::Stored;
use crate::backend::{self, Api};

const ROWS: u32 = 4096;
const WIDE: u32 = 64;
const CONTEXT: u32 = 64;

/// Rows of a table that attend one another as their lane's mask lets them,
/// read out of two outputs.
struct Encoder;

fn table() -> Weight {
    Weight::sym("table", [16, u64::from(WIDE)], Dtype::Bf16)
}

impl ForwardHybrid for Encoder {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = gather::embed(&inputs.tokens(), &table(), 16);
        let (segments, perm) = (inputs.group_indptr(), inputs.row_permutation());
        let packed = gather::pack_rows(&x, &perm);
        let mask = poem_ir::RaggedMask::Stated;
        let y = attn::ragged(
            &packed, &packed, &packed, &segments, &segments, WIDE, 0.125, mask,
        )
        .expect("the heads group");
        let y = gather::unpack_rows(&y, &perm);
        poem::output("left", &elemwise::add(&x, &y), None);
        poem::output("right", &elemwise::mul(&x, &y), None);
    }
}

type Loaded = Shell<Named<Api>>;

/// A load of [`Encoder`] on a device that gives `withheld`'s owner no buffer
/// past its bytes.
fn load(stored: &Stored, withheld: Option<(Owner, u64)>) -> Loaded {
    let facts = Facts::roomy();
    let facts = match withheld {
        Some((owner, bytes)) => facts.withholding(owner, bytes),
        None => facts,
    };
    let (contract, checkpoint) = stored.parts();
    // (a pass no rate weighs is as wide as the program states it)
    let mut trace = trace_hybrid("encoder", &Encoder, backend::PLATFORM);
    (trace.facts.fire_rows, trace.facts.default_rows) = (Some(ROWS), Some(ROWS));
    let boot = Boot {
        trace,
        contract,
        checkpoint: &checkpoint,
        budget: Budget::new(4, ROWS),
        patches: None,
        voxels: None,
        profile: None,
        page_size: 16,
        context: CONTEXT,
        declared: None,
        slots: 4,
        runahead: engine::runahead::Runahead::F1,
        device: &backend::DeviceBoot::default(),
        residency: engine::load::Residency::default(),
        handed: None,
        check: None,
        places_programs: true,
    };
    let raised = Loaded::raised_beside(boot, facts, backend::tuning(), 0);
    let (seats, shell) = raised.expect("the load stands");
    assert_eq!((seats.top, seats.lanes), (ROWS, 4));
    shell
}

/// A lane of so many rows: the outputs its program reads, whether it states a
/// mask, and the group its rows attend in, a group of its own where none.
#[derive(Clone, Copy)]
struct Brought<'a> {
    rows: u32,
    reads: &'a [String],
    masked: bool,
    group: Option<u32>,
}

/// The lane a step of `lanes` is refused for, and whether for what it asks
/// alone.
fn refused(shell: &mut Loaded, lanes: &[Brought<'_>]) -> Option<(u32, bool)> {
    let tokens = vec![0; ROWS as usize];
    let word = shell.trace().facts.word(&Request::new(2, false));
    let masks: Vec<Masking> = (lanes.iter())
        .map(|&Brought { rows, .. }| {
            let row = |_| Mask::new(vec![0, rows], u64::from(rows));
            Masking::Rows((0..rows).map(row).collect())
        })
        .collect();
    let seated: Vec<Seated<'_, Named<Api>>> = (lanes.iter().zip(&masks).enumerate())
        .map(|(slot, (&lane, mask))| Seated {
            kv_less: true,
            reads: lane.reads,
            mask: lane.masked.then_some(mask),
            group: lane.group,
            ..Seated::of(Lane {
                slot: slot as u32,
                word,
                tokens: &tokens[..lane.rows as usize],
            })
        })
        .collect();
    let step = StepView {
        lanes: &seated,
        cleared: engine::fire::TOP_RUNG,
        attachments: &[],
        media: &[],
        clips: &[],
        folds: &[],
        done: None,
        guests: None,
        beams: &[],
    };
    let why = shell.prepare(step, None).err()?;
    let lane = why.lane();
    let lane = lane.unwrap_or_else(|| panic!("no lane of its own: {why}"));
    // (what may land when sent again reads as a pool short of room does)
    let own = why.requests_own();
    assert_eq!(why.to_string().contains(" exhausted: "), !own, "{why}");
    Some((lane, own))
}

#[test]
fn a_lane_that_reads_out_past_the_seat_is_refused_alone() {
    let stored = Stored::new(&[table()]);
    let seat = load(&stored, None).readout_bytes();
    let mut shell = load(&stored, Some((owners::READOUT, seat)));
    let both = ["left", "right"].map(str::to_string);
    let one = &both[..1];
    let reading = |rows, reads| Brought {
        rows,
        reads,
        masked: false,
        group: None,
    };
    let (long, short) = (reading(3000, &both[..]), reading(16, one));
    assert_eq!(refused(&mut shell, &[short, long]), Some((1, true)));
    assert_eq!(refused(&mut shell, &[long, short]), Some((0, true)));
    // (the seat is as it was: its neighbour fires, and so does a shorter one)
    assert_eq!(shell.readout_bytes(), seat);
    assert_eq!(refused(&mut shell, &[short, reading(16, &both)]), None);
    // (two that fit apart and not together: the load's fault, not theirs)
    let half = reading(1500, &both);
    let together = refused(&mut shell, &[half, half]);
    assert!(together.is_some_and(|(_, own)| !own), "{together:?}");
    // (a device with room for it grows the seat)
    assert_eq!(refused(&mut load(&stored, None), &[short, long]), None);
}

#[test]
fn a_lane_whose_mask_over_its_group_has_no_room_is_refused_alone() {
    let stored = Stored::new(&[table()]);
    let store = load(&stored, None).input_bytes();
    let mut shell = load(&stored, Some((owners::INPUTS, store)));
    let masked = |rows, group| Brought {
        rows,
        reads: &[],
        masked: true,
        group,
    };
    let (long, short) = (masked(4000, None), masked(16, None));
    assert_eq!(refused(&mut shell, &[short, long]), Some((1, true)));
    assert_eq!(refused(&mut shell, &[long, short]), Some((0, true)));
    assert_eq!(refused(&mut shell, &[short, short]), None);
    assert_eq!(refused(&mut load(&stored, None), &[short, long]), None);
    // (the bytes are a group's: fewer rows ask for more beside a neighbour's,
    // which states no mask)
    let (alone, joined) = (masked(1000, None), masked(600, Some(1)));
    let beside = Brought {
        masked: false,
        ..masked(2400, Some(1))
    };
    assert_eq!(
        refused(&mut shell, &[alone, joined, beside]),
        Some((1, true))
    );
}
