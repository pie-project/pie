//! The net, to be deleted in 5b: a voxel load's fit as main (e1618cae5)
//! makes it, beside the load's own. Main fits its fire top beside the
//! scratch its packs state ([`voxel_scratch`], its own), and seats every
//! voxel class at the one rung of rows `R` they all fit at beside it. A
//! load whose own fit serves less than that on anything a request can be
//! refused on ([`worse`]), or refuses, is served main's fit as it is.

use poem_compiler::{Budgets, CompiledModel};
use poem_exec::feeds::VoxelNeed;
use poem_ir::{GuestInput, RowCount};

/// The scratch a fire of `compiled` at `budgets`' ceilings asks of the
/// kernel packs over its voxel clips, as main counts it: each op's pack
/// call at the rows the arena carves its values, the most one launch asks.
/// 0 where `budgets` seat no voxel axis.
pub(super) fn voxel_scratch(
    trace: &poem_ir::Trace,
    compiled: &CompiledModel,
    budgets: &Budgets,
    packs: &crate::plugins::LoadedPacks,
) -> u64 {
    if budgets.voxels.is_none() {
        return 0;
    }
    #[cfg(feature = "device")]
    {
        let carved =
            poem_compiler::arena::value_rows(trace, &compiled.classes, &compiled.voxel_growth);
        let rows = |value: poem_ir::ValueId| {
            carved
                .get(value.0 as usize)
                .copied()
                .flatten()
                .map_or(0, |rows| {
                    u32::try_from(rows.max(budgets)).unwrap_or(u32::MAX)
                })
        };
        poem::star::pattern::configure_scope(|| {
            trace
                .nodes
                .iter()
                .filter_map(|node| crate::dispatch::pack_call::pack_call(&node.op, &rows))
                .map(|call| packs.stated_scratch(trace, &call, &rows).scratch)
                .max()
                .unwrap_or(0)
        })
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = (trace, compiled, packs);
        0
    }
}

/// What a load serves under one fit that a request can be refused on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Served {
    /// The largest lane each voxel class carries, in voxels of the input
    /// it reads: `(class, input, voxels)` ([`lane_carries`]).
    pub(super) lanes: Vec<(usize, String, u64)>,
    /// The sequences the load seats at once.
    pub(super) slots: u32,
    /// The clips one fire carries.
    pub(super) clips: u32,
    /// The longest sequence.
    pub(super) context: u32,
    /// The cache room the fit leaves, where the load fits its pages to it
    /// (its pages, in bytes): `None` where the profile states them.
    pub(super) room: Option<u64>,
}

/// The largest lane each voxel class carries under a fit seating it at
/// `rows` (by class) beside a fire top of `top` tokens, in voxels of the
/// input it reads: its rows over its growth, a class attending patches no
/// more than the top's tokens carry, and no input past the most its
/// deployment seats of it (`seated`, `(input, stated, seated)`) or else
/// states (a release reading no more loses nothing under either fit). A
/// class reading a tiled input carries what the lane's share seats of it,
/// whatever one fire's rows (a lane is read a tile a fire).
pub(super) fn lane_carries(
    classes: &[super::VoxelClass],
    rows: &[u32],
    top: u32,
    inputs: &[GuestInput],
    seated: &[(usize, RowCount, RowCount)],
) -> Vec<(usize, String, u64)> {
    classes
        .iter()
        .map(|class| {
            let (n, d) = class.growth;
            let mut carries = u64::MAX;
            let mut tiled = false;
            for &id in &class.read {
                let bound = (seated.iter())
                    .find(|(at, ..)| *at == id)
                    .map(|(_, _, seated)| *seated)
                    .or_else(|| inputs.get(id).and_then(|input| input.rows));
                tiled |= matches!(bound, Some(RowCount::Tiled { .. }));
                if let Some(most) = bound.and_then(RowCount::most) {
                    carries = carries.min(u64::from(most));
                }
            }
            if !tiled {
                let rows = u64::from(rows.get(class.class).copied().unwrap_or(0));
                carries = carries.min(rows * u64::from(d) / u64::from(n.max(1)));
            }
            if let Some(VoxelNeed::PerToken(n, d)) = class.need {
                carries = carries.min(u64::from(top) * u64::from(n) / u64::from(d.max(1)));
            }
            (class.class, class.input.clone(), carries)
        })
        .collect()
}

/// What `ours` serves below `main` that a request can be refused on, said
/// with both figures; `None` where it serves no less on any. A class's
/// largest lane, the sequences seated at once, the clips a fire carries and
/// the context each count below main's. The cache room counts only below
/// what a request could be refused for: main's, or `kv_bar`, its slots'
/// worth of the most kv a lane keeps, where that is less (a few pages
/// fewer on a load whose lanes keep little turn no request away).
pub(super) fn worse(ours: &Served, main: &Served, kv_bar: u64) -> Option<String> {
    let mut lower = Vec::new();
    for (class, input, carries) in &main.lanes {
        let own = (ours.lanes.iter())
            .find(|(at, ..)| at == class)
            .map_or(0, |(.., carries)| *carries);
        if own < *carries {
            lower.push(format!(
                "voxel class {class} (`{input}`)'s largest lane, {own} voxels against main's \
                 {carries}"
            ));
        }
    }
    for (what, own, main) in [
        ("sequences seated at once", ours.slots, main.slots),
        ("clips a fire carries", ours.clips, main.clips),
        ("context", ours.context, main.context),
    ] {
        if own < main {
            lower.push(format!("{what}, {own} against main's {main}"));
        }
    }
    if let (Some(own), Some(theirs)) = (ours.room, main.room)
        && own < theirs.min(kv_bar)
    {
        lower.push(format!(
            "cache room, {} MiB against main's {} MiB (its slots' kv, {} MiB)",
            own >> 20,
            theirs >> 20,
            kv_bar >> 20
        ));
    }
    (!lower.is_empty()).then(|| lower.join("; "))
}

#[cfg(test)]
mod tests {
    use super::{Served, lane_carries, worse};
    use crate::serve::load::VoxelClass;
    use poem_exec::feeds::VoxelNeed;
    use poem_ir::RowCount;

    fn served() -> Served {
        Served {
            lanes: vec![(0, "latents".into(), 4096), (1, "decoded".into(), 1 << 20)],
            slots: 8,
            clips: 4,
            context: 4096,
            room: Some(8 << 30),
        }
    }

    /// The net takes main's fit where the load's own serves less on any
    /// one thing a request can be refused on, naming it with both figures,
    /// and never where it serves as much or more.
    #[test]
    fn a_fit_serving_less_than_mains_on_any_one_thing_is_netted() {
        let main = served();
        assert_eq!(worse(&main, &main, u64::MAX), None);
        let mut more = served();
        more.lanes[0].2 *= 2;
        more.slots += 1;
        more.room = Some(16 << 30);
        assert_eq!(worse(&more, &main, u64::MAX), None);
        type Lower = fn(&mut Served);
        let lowered: [(&str, Lower); 5] = [
            ("latents", |s| s.lanes[0].2 -= 1),
            ("decoded", |s| s.lanes[1].2 = 0),
            ("sequences", |s| s.slots -= 1),
            ("clips", |s| s.clips -= 1),
            ("context", |s| s.context /= 2),
        ];
        for (what, lower) in lowered {
            let mut ours = served();
            lower(&mut ours);
            let said = worse(&ours, &main, u64::MAX).unwrap_or_default();
            assert!(said.contains(what), "{what}: {said}");
            assert!(!said.contains(';'), "only {what}: {said}");
        }
        // a class main seats that the load's own fit does not carry at all
        let mut ours = served();
        ours.lanes.pop();
        assert!(worse(&ours, &main, u64::MAX).is_some_and(|said| said.contains("decoded")));
    }

    /// Fewer pages count only below what a request could be refused for:
    /// main's slots' worth of the most kv a lane keeps (a picture model's
    /// text), or main's own room where that is less.
    #[test]
    fn fewer_pages_net_a_fit_only_below_its_slots_kv() {
        let main = served();
        let mut ours = served();
        ours.room = Some(7 << 30);
        assert_eq!(worse(&ours, &main, 1 << 30), None);
        let said = worse(&ours, &main, u64::MAX).unwrap_or_default();
        assert!(said.contains("cache room"), "{said}");
        ours.room = Some(512 << 20);
        assert!(worse(&ours, &main, 1 << 30).is_some());
        // a profile stating its pages fits none
        ours.room = None;
        assert_eq!(worse(&ours, &main, u64::MAX), None);
    }

    fn class(class: usize, need: Option<VoxelNeed>, read: Vec<usize>) -> VoxelClass {
        VoxelClass {
            class,
            growth: (2, 1),
            floor: 0,
            need,
            input: format!("in{class}"),
            read,
        }
    }

    /// A class carries its rows over its growth; one attending patches no
    /// more than the top's tokens; none past the most its input's bound
    /// states (seated, else stated); and one reading a tiled input what the
    /// lane's share seats of it, whatever one fire's rows.
    #[test]
    fn a_lane_carries_the_least_of_its_rows_its_tokens_and_its_bound() {
        let input = |rows| poem_ir::GuestInput {
            name: String::new(),
            rows,
            lanes: None,
        };
        let inputs = vec![
            input(None),
            input(Some(RowCount::Most(100))),
            input(Some(RowCount::Tiled {
                most: 1 << 20,
                tile: 4096,
            })),
        ];
        let classes = [
            class(0, Some(VoxelNeed::PerToken(4, 1)), vec![0]),
            class(1, Some(VoxelNeed::PerLane(100)), vec![1]),
            class(
                2,
                Some(VoxelNeed::Tiled {
                    most: 1 << 20,
                    tile: 4096,
                }),
                vec![2],
            ),
            class(3, None, vec![]),
        ];
        let rows = [4096, 4096, 8192, 1000];
        let carried = |seated: &[(usize, RowCount, RowCount)]| -> Vec<u64> {
            lane_carries(&classes, &rows, 512, &inputs, seated)
                .into_iter()
                .map(|(.., carries)| carries)
                .collect()
        };
        // rows 4096 at growth 2 carry 2048 voxels; 512 tokens of 4, 2048
        assert_eq!(carried(&[]), vec![2048, 100, 1 << 20, 500]);
        let seated = [
            (1, RowCount::Most(100), RowCount::Most(50)),
            (
                2,
                RowCount::Tiled {
                    most: 1 << 20,
                    tile: 4096,
                },
                RowCount::Tiled {
                    most: 1 << 16,
                    tile: 4096,
                },
            ),
        ];
        assert_eq!(carried(&seated), vec![2048, 50, 1 << 16, 500]);
    }
}
