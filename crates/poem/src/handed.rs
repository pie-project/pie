//! What a later reading reads of an earlier one: an input its author states
//! nothing of has the most rows the reading that makes them makes.
//!
//! An input is made by the output of its name and width in another reading,
//! laid by that output's own grid rules from the clip its reading's input
//! states (`most([frames, height, width])`, a `default` of the program's
//! `largest`, a `grid`); else it lies on the clip its lane's other input does,
//! or is the input of its name and width of another reading, read again. An
//! input neither tells stays
//! unstated, and a load seats it from what is left.

use std::collections::{BTreeMap, BTreeSet};

use poem_ir::{
    Conv, Def, GridRule, Guard, InputAxis, Operands, Operation, RowAxis, RowCount, RuntimeInput,
    Trace, Ty, ValueId,
};

/// What an input's author said of its rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Said {
    /// Nothing.
    Nothing,
    /// The clip a lane reads at most, or the one its most is a whole
    /// multiple of: a voxel input's `[frames, height, width]`, a row
    /// input's rows.
    Clip([u32; 3]),
}

/// That, and the arms the input is read on.
pub(crate) type Stated = (Said, Vec<Guard>);

/// The rows a lane holds of a value at most.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Laid {
    /// The clip they lie as.
    clip: [u32; 3],
    /// How many they are, of the clip's own.
    most: u64,
    /// Whether the release refuses more ([`RowCount::Most`]).
    refused: bool,
}

impl Laid {
    fn of(clip: [u32; 3], rows: RowCount) -> Option<Laid> {
        let refused = match rows {
            RowCount::Most(_) => true,
            RowCount::MultipleUpTo { sized, .. } => !sized,
            RowCount::Sized { of: None, .. } => false,
            _ => return None,
        };
        let most = u64::from(rows.most()?);
        Some(Laid {
            clip,
            most,
            refused,
        })
    }

    /// The rows `clip`, made of this one's, holds: as many as this one
    /// holds of its own.
    fn made(self, clip: [u32; 3]) -> Option<Laid> {
        let cells = |clip: [u32; 3]| clip.iter().map(|&n| u64::from(n)).product::<u64>();
        let whole = cells(clip).checked_mul(self.most)?;
        let own = cells(self.clip);
        (own > 0 && whole > 0 && whole.is_multiple_of(own)).then_some(Laid {
            clip,
            most: whole / own,
            ..self
        })
    }

    fn rows(self) -> Option<RowCount> {
        let most = u32::try_from(self.most).ok()?;
        Some(if self.refused {
            RowCount::Most(most)
        } else {
            RowCount::Sized { most, of: None }
        })
    }
}

/// Each guest input as it stands in the trace: its value, axis and width.
fn guests(trace: &Trace) -> Vec<Vec<(ValueId, InputAxis, u32)>> {
    let mut held = vec![Vec::new(); trace.inputs.len()];
    for (at, decl) in trace.values.iter().enumerate() {
        if let Def::Input(RuntimeInput::Guest {
            id, axis, width, ..
        }) = decl.def
        {
            held[id as usize].push((ValueId(at as u32), axis, width));
        }
    }
    held
}

/// The guest inputs `value` is made of, and the patches its rows were cut in
/// where a clip's became tokens; a cache read is another pass's.
fn made_of(trace: &Trace, value: ValueId) -> (BTreeSet<usize>, Vec<[u32; 3]>) {
    let (mut inputs, mut patches, mut seen) = (BTreeSet::new(), Vec::new(), BTreeSet::new());
    let (mut left, mut read) = (vec![value], Vec::new());
    while let Some(v) = left.pop() {
        if !seen.insert(v.0) {
            continue;
        }
        match &trace.values[v.0 as usize].def {
            Def::Op(node) => {
                let op = &trace.nodes[*node as usize].op;
                if let Operation::Conv(Conv::Patchify { p, .. }) = op
                    && !patches.contains(p)
                {
                    patches.push(*p);
                }
                read.clear();
                op.inputs(&mut read);
                left.extend(&read);
            }
            Def::Merge(arms) => left.extend(arms.iter().map(|(arm, _)| *arm)),
            Def::Input(RuntimeInput::Guest { id, .. }) => {
                inputs.insert(*id as usize);
            }
            _ => {}
        }
    }
    (inputs, patches)
}

/// The rules `grid` is made by of its lane's own, in turn.
fn rules(trace: &Trace, mut grid: ValueId) -> Option<Vec<GridRule>> {
    let mut rules = Vec::new();
    loop {
        match &trace.values[grid.0 as usize].def {
            Def::Input(RuntimeInput::Grid) => break,
            Def::Op(node) => match &trace.nodes[*node as usize].op {
                Operation::Conv(Conv::Grid { grid: of, rule, .. }) => {
                    rules.push(*rule);
                    grid = *of;
                }
                _ => return None,
            },
            Def::Merge(arms) if arms.len() == 1 => grid = arms[0].0,
            _ => return None,
        }
    }
    rules.reverse();
    Some(rules)
}

/// Gives each input of `trace` its author said nothing of (`said`, by its
/// id) the rows an earlier reading makes of it.
pub(crate) fn follow(
    trace: &mut Trace,
    said: &BTreeMap<usize, Stated>,
    apart: impl Fn(&poem_ir::Facts, &Guard, &Guard) -> bool,
) {
    let silent: BTreeSet<usize> = (said.iter())
        .filter(|(_, (said, _))| *said == Said::Nothing)
        .map(|(&id, _)| id)
        .collect();
    if silent.is_empty() {
        return;
    }
    let guests = guests(trace);
    let read: Vec<BTreeSet<usize>> = (trace.outputs.iter())
        .map(|output| made_of(trace, output.value).0)
        .collect();
    let mut laid: BTreeMap<usize, Laid> = (said.iter())
        .filter_map(|(&id, (said, _))| match said {
            Said::Clip(clip) => Some((id, Laid::of(*clip, trace.inputs[id].rows?)?)),
            Said::Nothing => None,
        })
        .collect();
    // Each output's rows by its reading's clip: its name, its width, and the
    // inputs it is made of.
    let outputs: Vec<_> = (trace.outputs.iter())
        .filter_map(|output| {
            let Ty::Tensor { shape, .. } = &trace.values[output.value.0 as usize].ty else {
                return None;
            };
            let axis = shape.first().and_then(|dim| dim.axis())?;
            let width = shape.get(1..)?.iter().try_fold(1u64, |n, dim| match dim {
                poem_ir::Dim::Const(m) => Some(n * m),
                _ => None,
            })?;
            let (of, patches) = made_of(trace, output.value);
            let rules = match output.grid {
                Some(grid) => Some(rules(trace, grid)?),
                None if axis == RowAxis::Tokens => None,
                None => return None,
            };
            Some((output.name.clone(), width, of, patches, rules))
        })
        .collect();
    // (an input of an input is told once the first is: at most one more a
    // turn)
    // (those told by the clip beside them: rows of that name elsewhere are
    // not their voxels)
    let mut shared = BTreeSet::new();
    for _ in 0..silent.len() {
        let (mut told, mut told_beside) = (Vec::new(), BTreeSet::new());
        for &id in silent.iter().filter(|id| !laid.contains_key(id)) {
            let name = &trace.inputs[id].name;
            let Some(&(_, _, width)) = guests[id].first() else {
                continue;
            };
            let made = (outputs.iter())
                .filter(|(out, wide, of, ..)| {
                    out == name && *wide == u64::from(width) && !of.contains(&id)
                })
                .filter_map(|(_, _, of, patches, rules)| {
                    let mut lanes = of.iter().filter_map(|of| laid.get(of).copied());
                    let first = lanes.next()?;
                    match rules {
                        Some(rules) => first.made(
                            (rules.iter())
                                .try_fold(first.clip, |clip, rule| rule.out_extent(clip))?,
                        ),
                        // (a row a token: a clip's in patches, a row input's
                        // its own)
                        None => match patches[..] {
                            [] => lanes.all(|other| other.most == first.most).then_some(first),
                            [p] => first.made(std::array::from_fn(|a| first.clip[a] / p[a].max(1))),
                            _ => None,
                        },
                    }
                })
                .max_by_key(|laid| laid.most);
            let voxel = |id: usize| {
                guests[id]
                    .iter()
                    .any(|&(_, axis, _)| axis == InputAxis::Voxel)
            };
            let together =
                |of: usize| (read.iter()).any(|read| read.contains(&of) && read.contains(&id));
            let parted = |of: usize| {
                (said[&of].1.iter())
                    .any(|of| (said[&id].1.iter()).all(|arm| apart(&trace.facts, of, arm)))
            };
            // Beside another clip of its own lane, whose voxels are its too.
            let beside = || {
                (laid.iter())
                    .find(|&(&of, _)| {
                        voxel(id)
                            && voxel(of)
                            && said[&of].1.iter().any(|arm| said[&id].1.contains(arm))
                            && together(of)
                    })
                    .map(|(_, laid)| *laid)
            };
            // An input of another reading, read again: not one of two its own
            // reads by that name (a reference beside the picture drawn).
            let same = |of: usize| {
                trace.inputs[of].name == *name
                    && guests[of].iter().any(|&(_, _, wide)| wide == width)
            };
            let paired = (0..trace.inputs.len()).any(|of| of != id && same(of) && together(of));
            let again = || {
                (laid.iter())
                    .filter(|&(&of, _)| {
                        !paired
                            && same(of)
                            && parted(of)
                            && (voxel(of) == voxel(id) || !shared.contains(&of))
                    })
                    .map(|(_, laid)| *laid)
                    .max_by_key(|laid| laid.most)
            };
            let found = made
                .map(|laid| (laid, false))
                .or_else(|| beside().map(|laid| (laid, true)))
                .or_else(|| again().map(|laid| (laid, false)));
            if let Some((found, by)) = found {
                told.push((id, found));
                if by {
                    told_beside.insert(id);
                }
            }
        }
        if told.is_empty() {
            break;
        }
        laid.extend(told);
        shared.extend(told_beside);
    }
    for id in silent {
        if let Some(rows) = laid.get(&id).and_then(|laid| laid.rows()) {
            trace.inputs[id].rows = Some(rows);
        }
    }
}
