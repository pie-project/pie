//! A lane that leaves its last rows unfolded, against the same lane folding
//! every row as it is fired. Its windowed layers' rings and its recurrent
//! records take a row once and in order; a row fired and then dropped (a
//! draft no one accepted) takes no part. So each fire here brings rows that
//! are kept and rows that are not, and folds as far as is stated: behind
//! what it writes, up to it, or not at all.
//!
//! What a fire folds is told by numbers alone, so the test tells one wrong,
//! on purpose: a row counted as folded that never was (the ring's cell holds
//! an older row, the record lacks one), and one folded twice. A lane that
//! answers the same then has read neither.
//!
//! Every engine's suite holds this file beside `paired.rs`.

use engine::Engine;
use engine::chunk::SlotRole;
use engine::fire::{
    FoldLen, FrameSubmission, KvDelta, Lane, LaneRecord, Lineage, Readout, RsReset, RsVerb, Step,
    WindowFold,
};
use poem_compiler::testing::paired::{CASES, Case, Laid, VOCAB};

use crate::paired::{BAR, Opened, Rig, mixed, open};

/// The cases whose lanes fold, and whether a row folded twice is told: a
/// ring takes it to the cell it lies in.
const FOLDED: [(&str, bool); 4] = [
    ("a windowed attention over its rings", false),
    ("gated_delta", true),
    ("kda", true),
    ("mamba2", true),
];

/// `(rows kept, rows dropped, rows left unfolded)` a fire: of the rows kept
/// before it, or its own too where it drops none.
const FIRES: &[(u32, u32, u32)] = &[
    (7, 0, 3),
    (3, 2, 2),
    (1, 2, 4),
    (5, 1, 0),
    (2, 2, 3),
    (4, 0, 3),
    (6, 2, 5),
    (1, 1, 1),
    (3, 2, 2),
    (5, 0, 4),
    (4, 2, 1),
];
/// The fire that is told wrong, one with rows unfolded before it to fold.
const WRONG: usize = 4;

/// How far the fire at [`WRONG`] is told its lane is folded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Told {
    Right,
    /// A row further than it is.
    Further,
    /// A row short of it.
    Short,
}

/// Runs the lane over [`FIRES`] in slots `set`, folding every row as it is
/// fired (`whole`) or as they state: each kept row's readout.
fn answers<E: Engine>(
    case: &Case,
    opened: &mut Opened<E>,
    set: usize,
    whole: bool,
    told: Told,
) -> Result<Vec<Vec<f32>>, String> {
    let (mut held, mut folded) = (0u32, 0u32);
    let mut out = Vec::new();
    for (at, &(kept, dropped, left)) in FIRES.iter().enumerate() {
        let dropped = if whole { 0 } else { dropped };
        let rows = kept + dropped;
        let end = held + rows;
        let known = if dropped == 0 { held + kept } else { held };
        let after = if whole {
            end
        } else {
            folded.max(known.saturating_sub(left))
        };
        let stated = match told {
            Told::Further if at == WRONG => folded + 1,
            Told::Short if at == WRONG => folded - 1,
            _ => folded,
        };
        let fold = FoldLen::Host(after - stated);
        let lineage = Lineage::Set;
        let set = &opened.sets[set];
        // A buffer's table starts at the first row it still holds, or where
        // the fire folds to, on a slot's first row.
        let base = |tokens: u32| {
            let first = if held > stated { stated } else { after };
            first - first % tokens
        };
        let buffer = |role| set.buffers.iter().find(|(_, of, ..)| *of == role);
        let slots = |(_, _, tokens, slots): &(_, _, u32, Vec<u32>)| {
            slots[(base(*tokens) / tokens) as usize..end.div_ceil(*tokens) as usize].to_vec()
        };
        let mut tables: Vec<_> = (set.lists.iter())
            .map(|(id, tokens, slots)| (*id, slots[..end.div_ceil(*tokens) as usize].to_vec()))
            .collect();
        let window = buffer(SlotRole::WindowBuffer).filter(|_| !whole);
        tables.extend(window.map(|held| (held.0, slots(held))));
        let lane = Lane {
            slot: set.slot,
            word: case.word(&opened.trace, 0, rows, false),
            tokens: (held..end)
                .map(|row| mixed(row, if row < held + kept { 5 } else { 1000 + row }) % VOCAB)
                .collect(),
            kv: KvDelta {
                held,
                folded: stated,
                write_end: end,
                ..KvDelta::default()
            },
            readout: Readout::Rows((0..kept).collect()),
            rs_reset: if held == 0 {
                RsReset::Fresh
            } else {
                RsReset::Held
            },
            tables,
            record: if set.fixed.is_empty() {
                LaneRecord::Unstated
            } else {
                LaneRecord::Pieces(set.fixed.clone())
            },
            rs: match buffer(SlotRole::RsBuffer).filter(|_| !whole) {
                Some(held) => RsVerb::Buffer {
                    pages: slots(held),
                    base: base(held.2),
                    folded: stated,
                    fold,
                    lineage,
                },
                None => RsVerb::Fold,
            },
            window: opened.windowed.map(|page| WindowFold {
                base: base(window.map_or(page, |held| held.2)),
                fold,
                lineage,
            }),
            ..Lane::default()
        };
        let step = Step {
            lanes: vec![lane],
            ..Step::default()
        };
        let mut ticket = (opened.engine)
            .submit(&FrameSubmission::of(step))
            .map_err(|why| format!("fire {at} refused: {why}"))?;
        if !ticket.refused.is_empty() {
            return Err(format!("fire {at} refused: {:?}", ticket.refused));
        }
        (opened.engine)
            .settle_frame(&mut ticket)
            .map_err(|why| format!("fire {at} refused as it settles: {why}"))?;
        let values = &ticket.steps[0].readouts[0].values;
        out.extend(
            values
                .chunks(values.len() / kept as usize)
                .map(<[f32]>::to_vec),
        );
        (held, folded) = (held + kept, after);
    }
    Ok(out)
}

/// The first row of `got` that stands apart from `want`, by [`BAR`] of the
/// largest value of its part.
fn apart(widths: &[u32], got: &[Vec<f32>], want: &[Vec<f32>]) -> Option<String> {
    let mut first = 0;
    for (part, &width) in widths.iter().enumerate() {
        let of = first..first + width as usize;
        first = of.end;
        let most = (want.iter().flat_map(|row| &row[of.clone()])).fold(0f32, |m, v| m.max(v.abs()));
        for (row, (got, want)) in got.iter().zip(want).enumerate() {
            let off = (got[of.clone()].iter().zip(&want[of.clone()]))
                .map(|(a, b)| (a - b).abs())
                .fold(
                    0f32,
                    |m, v| if v.is_nan() { f32::INFINITY } else { m.max(v) },
                );
            if off > most * BAR {
                return Some(format!(
                    "part {part} row {row}: {off} off, the largest {most}"
                ));
            }
        }
    }
    None
}

/// Folds every case's lane both ways and both wrong ones.
pub fn fold_all<R: Rig>() {
    let mut wrong = Vec::new();
    for (name, twice) in FOLDED {
        let case = (CASES.iter())
            .find(|case| case.name == name)
            .expect("a case");
        for way in 0..R::WAYS {
            let mut opened = match open::<R>(case, Laid::Apart, way) {
                Ok(opened) => opened,
                Err(why) => {
                    wrong.push(format!("{name} (way {way}): {why}"));
                    continue;
                }
            };
            let want = match answers(case, &mut opened, 0, true, Told::Right) {
                Ok(want) => want,
                Err(why) => {
                    wrong.push(format!("{name} (way {way}), every row folded: {why}"));
                    continue;
                }
            };
            for (set, told) in [(1, Told::Right), (2, Told::Further), (3, Told::Short)] {
                let widths = opened.widths.clone();
                let off = answers(case, &mut opened, set, false, told)
                    .map_or_else(Some, |got| apart(&widths, &got, &want));
                eprintln!("{name} (way {way}), told {told:?}: {off:?}");
                match (told, off) {
                    (Told::Right, Some(off)) => {
                        wrong.push(format!("{name} (way {way}): {off}"));
                    }
                    (Told::Further, None) => wrong.push(format!(
                        "{name} (way {way}): a row counted as folded that never was goes unseen"
                    )),
                    (Told::Short, None) if twice => wrong.push(format!(
                        "{name} (way {way}): a row folded twice goes unseen"
                    )),
                    _ => {}
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
