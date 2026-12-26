use crate::error::{Error, Result};
use crate::fire::{FoldLen, Masking, RsVerb, buffered_reads};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Run {
    pub pages: Vec<u32>,
    pub from: u32,
    pub count: u32,
}

#[derive(Clone, Debug, Default)]
pub struct LanePlan {
    pub replay: u32,
    pub commit: u32,
    /// The slots a buffering lane's fold froze this fire, after the clamp
    /// to the fire's end: its state holds the slots below `folded + froze`.
    pub froze: u32,
    pub gather: Option<Run>,
    pub gathers: Vec<Run>,
    pub scatter: Option<Run>,
}

impl LanePlan {
    pub fn of(
        verb: &RsVerb,
        rows: u32,
        first: u32,
        mask: Option<&Masking>,
        device_fold: Option<u32>,
    ) -> Result<LanePlan> {
        let RsVerb::Buffer {
            pages,
            base,
            folded,
            fold,
            lineage,
        } = verb
        else {
            return Ok(LanePlan {
                commit: rows,
                ..LanePlan::default()
            });
        };
        if first < *folded || *folded < *base {
            return Err(Error::Invalid(format!(
                "its rows land at slot {first}, and its state holds slots below {folded} \
                 with its buffer from slot {base}; a lane writes past what its state holds, \
                 into its buffer"
            )));
        }
        let reads = buffered_reads(mask, *folded, first, *lineage)?;
        let replay: u32 = reads
            .iter()
            .map(|r| u32::try_from(r.len()).unwrap_or(0))
            .sum();
        let fold = counted(*fold, device_fold)?;
        let to = folded.saturating_add(fold).min(first + rows);
        let below: u32 = reads
            .iter()
            .map(|span| span.end.min(to).saturating_sub(span.start))
            .sum();
        let commit = below + to.saturating_sub(first).min(rows);
        let at = first - base;
        let gathers: Vec<Run> = reads
            .into_iter()
            .filter(|span| !span.is_empty())
            .map(|span| Run {
                pages: pages.clone(),
                from: span.start - base,
                count: span.end - span.start,
            })
            .collect();
        Ok(LanePlan {
            replay,
            commit,
            froze: to - folded,
            gather: gathers.first().cloned(),
            gathers,
            scatter: (rows > 0).then(|| Run {
                pages: pages.clone(),
                from: at,
                count: rows,
            }),
        })
    }
}

/// The slots a fold freezes, `device` the count its program's port holds.
fn counted(fold: FoldLen, device: Option<u32>) -> Result<u32> {
    match fold {
        FoldLen::Host(n) => Ok(n),
        FoldLen::Device => device.ok_or_else(|| {
            Error::Invalid(
                "it states a device-resident fold length, and the program attached to it \
                 resolved no `fold` port this fire"
                    .into(),
            )
        }),
    }
}

/// One lane's fold of one fire, on a record that may stand past what its
/// verb states: the fire that froze further may not have settled when the
/// next one is staged.
#[derive(Clone, Debug)]
pub struct LaneFold {
    pub plan: LanePlan,
    /// The slot the fold leaves the record at, where the record keeps its
    /// own position past this fire; `None` where the stated length is the
    /// record's.
    pub left: Option<u32>,
}

impl LaneFold {
    /// The lane's fold: it replays from the further of the frozen length
    /// its verb states and `held`, the slot the record's last fold left it
    /// at. The record keeps its own position while the device counts its
    /// fold, and for as long as it stands past what the verb states.
    pub fn of(
        verb: &RsVerb,
        rows: u32,
        first: u32,
        mask: Option<&Masking>,
        device: Option<u32>,
        held: Option<u32>,
    ) -> Result<LaneFold> {
        let RsVerb::Buffer {
            pages,
            base,
            folded,
            fold,
            lineage,
        } = verb
        else {
            return Ok(LaneFold {
                plan: LanePlan::of(verb, rows, first, mask, device)?,
                left: None,
            });
        };
        let from = held.map_or(*folded, |held| held.max(*folded));
        // The mask's columns start at the stated boundary (`KvDelta::folded`,
        // the verb's `folded`); replayed from `from`, the columns between are
        // committed slots now.
        let shifted = mask
            .filter(|_| from > *folded)
            .map(|mask| after(mask, u64::from(from - *folded)));
        let mask = shifted.as_ref().or(mask);
        let plan = LanePlan::of(
            &RsVerb::Buffer {
                pages: pages.clone(),
                base: *base,
                folded: from,
                fold: *fold,
                lineage: *lineage,
            },
            rows,
            first,
            mask,
            device,
        )?;
        let keeps = *fold == FoldLen::Device || from > *folded;
        let left = keeps.then_some(from + plan.froze);
        Ok(LaneFold { plan, left })
    }

    /// The fold of a lane of a beam group, whose lanes share their set's
    /// state: what its first lane states is folded once for them all, before
    /// any reads the state, up to the slot kept in `to`; each lane replays
    /// the rows past it and folds none itself. The slots that fold freezes
    /// are told with the lane that states them.
    pub fn grouped(
        verb: &RsVerb,
        rows: u32,
        first: u32,
        mask: Option<&Masking>,
        device: Option<u32>,
        held: Option<u32>,
        to: &mut Option<u32>,
    ) -> Result<(LaneFold, Option<std::ops::Range<u32>>)> {
        let RsVerb::Buffer {
            pages,
            base,
            folded,
            fold,
            lineage,
        } = verb
        else {
            return Ok((LaneFold::of(verb, rows, first, mask, device, held)?, None));
        };
        let from = held.map_or(*folded, |held| held.max(*folded));
        let (until, folds) = match *to {
            Some(until) => (until, None),
            None => {
                let count = counted(*fold, device)?;
                let until = folded.saturating_add(count).min(first).max(from);
                *to = Some(until);
                (until, (until > from).then_some(from..until))
            }
        };
        let past = RsVerb::Buffer {
            pages: pages.clone(),
            base: *base,
            folded: *folded,
            fold: FoldLen::Host(0),
            lineage: *lineage,
        };
        let mut lane = LaneFold::of(&past, rows, first, mask, None, Some(until))?;
        // The record holds the rows below the group's fold now.
        lane.left = (until > from || held.is_some()).then_some(until);
        Ok((lane, folds))
    }

    /// The lane's report on a fire whose fold length is the device's: the
    /// slots its fold froze, and no rows (an engine that places none).
    #[must_use]
    pub fn report(&self, reports: u64) -> Option<crate::KvWrites> {
        (reports != 0).then(|| crate::KvWrites {
            tag: reports,
            fold: Some(self.plan.froze),
            ..crate::KvWrites::default()
        })
    }
}

/// `masking` without its first `columns` columns.
fn after(masking: &Masking, columns: u64) -> Masking {
    match masking {
        Masking::Extent(mask) => Masking::Extent(mask.after(columns)),
        Masking::Rows(masks) => Masking::Rows(masks.iter().map(|m| m.after(columns)).collect()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fire::Lineage;

    /// Three beams over a set folded to 4 whose first states a fold of 5:
    /// slots 4..9 are folded once, and each lane replays those past them.
    #[test]
    fn a_group_folds_once_and_each_lane_replays_past_it() {
        let verb = RsVerb::Buffer {
            pages: vec![0, 1],
            base: 0,
            folded: 4,
            fold: FoldLen::Host(5),
            lineage: Lineage::Set,
        };
        let mut to = None;
        let folds: Vec<_> = (0..3)
            .map(|_| {
                let (lane, folds) =
                    LaneFold::grouped(&verb, 1, 12, None, None, None, &mut to).expect("a fold");
                assert_eq!((lane.plan.replay, lane.plan.commit), (3, 0));
                assert_eq!(lane.plan.gathers[0].from, 9);
                assert_eq!(lane.left, Some(9));
                folds
            })
            .collect();
        assert_eq!(folds, [Some(4..9), None, None]);
    }
}
