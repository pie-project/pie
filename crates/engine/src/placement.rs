//! Where a MoE layer's experts sit across an expert-parallel group: which
//! logical expert each physical slot holds, for a load's life.
//!
//! A group of `ranks` ranks has `slots` physical slots on each; slot `p` of
//! the group is rank `p / slots`'s local slot `p % slots`. Slots past the
//! logical experts hold replicas, so such an expert's tokens split across the
//! ranks that hold it.

use core::fmt;

/// One layer's placement: the logical expert in each physical slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placement {
    pub experts: u32,
    pub ranks: u32,
    pub slots: u32,
    /// `ranks * slots` entries, the logical expert of each physical slot.
    pub held: Vec<u32>,
}

/// Why a group cannot hold a layer's experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unplaceable {
    /// Fewer physical slots than logical experts: some expert would have no
    /// place.
    Short { experts: u32, places: u32 },
    /// A group of no ranks, or ranks of no slots.
    Empty,
}

impl fmt::Display for Unplaceable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Unplaceable::Short { experts, places } => write!(
                f,
                "{experts} experts do not fit {places} expert slots across the group; \
                 raise `expert_replicas` or the expert-parallel size"
            ),
            Unplaceable::Empty => write!(f, "an expert-parallel group holds no expert slots"),
        }
    }
}

impl Placement {
    /// The placement at load: expert `p % experts` in physical slot `p`, so
    /// with no extra slots each rank holds a contiguous run of experts, and
    /// the extra slots hold the first experts again.
    pub fn uniform(experts: u32, ranks: u32, slots: u32) -> Result<Placement, Unplaceable> {
        let places = check(experts, ranks, slots)?;
        Ok(Placement {
            experts,
            ranks,
            slots,
            held: (0..places).map(|p| p % experts).collect(),
        })
    }

    /// The table a dispatch reads: `experts` rows of `stride` i32s, row `e`
    /// its replica count then its physical slots ascending, the rest zero.
    /// `stride` is [`Placement::stride_for`]'s.
    #[must_use]
    pub fn table(&self, stride: u32) -> Vec<i32> {
        let stride = stride as usize;
        let mut out = vec![0i32; self.experts as usize * stride];
        for (p, &e) in self.held.iter().enumerate() {
            let row = &mut out[e as usize * stride..(e as usize + 1) * stride];
            let count = row[0] as usize;
            if 1 + count < stride {
                row[1 + count] = p as i32;
                row[0] += 1;
            }
        }
        out
    }

    /// A table row's width for a group where an expert holds at most
    /// `places` slots: the count and that many slots, at least two. The most
    /// any expert can hold is every slot past the other experts' one each,
    /// `ranks * slots - experts + 1`.
    #[must_use]
    pub const fn stride_for(places: u32) -> u32 {
        if places + 1 < 2 { 2 } else { places + 1 }
    }
}

fn check(experts: u32, ranks: u32, slots: u32) -> Result<u32, Unplaceable> {
    if ranks == 0 || slots == 0 || experts == 0 {
        return Err(Unplaceable::Empty);
    }
    let places = ranks * slots;
    if places < experts {
        return Err(Unplaceable::Short { experts, places });
    }
    Ok(places)
}

#[cfg(test)]
mod tests {
    use super::Placement;

    #[test]
    fn the_table_lists_each_experts_slots() {
        let p = Placement::uniform(3, 2, 2).unwrap();
        assert_eq!(p.held, [0, 1, 2, 0]);
        assert_eq!(
            p.table(Placement::stride_for(2)),
            [2, 0, 3, 1, 1, 0, 1, 2, 0]
        );
        let p = Placement::uniform(4, 2, 2).unwrap();
        assert_eq!(p.table(2), [1, 0, 1, 1, 1, 2, 1, 3]);
    }
}
