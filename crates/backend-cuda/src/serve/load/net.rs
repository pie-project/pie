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
    /// it reads: `(class, input, voxels)` ([`lane_carries`]). An inner
    /// class's seat, said, not compared.
    pub(super) lanes: Vec<(usize, String, u64)>,
    /// The largest request each reading admits end to end, in voxels of
    /// the input read: its narrowest class's ([`readings`]).
    pub(super) readings: Vec<(String, u64)>,
    /// The sequences the load seats at once.
    pub(super) slots: u32,
    /// The clips one fire carries.
    pub(super) clips: u32,
    /// The longest sequence.
    pub(super) context: u32,
    /// The cache room the fit leaves beside its working set and seat (its
    /// pages, in bytes).
    pub(super) room: u64,
}

/// The largest request each reading admits end to end: each voxel input a
/// class reads is a reading (a root, a route of its own: the host learns
/// no routes), its request no larger than the narrowest class reading it
/// carries (`carries`, [`lane_carries`], all in voxels of that input). A
/// class reading no input states (one sized from what the others leave)
/// is a reading of its own. Where the program does not show that one
/// class takes what another makes, they are two readings.
pub(super) fn readings(
    classes: &[super::VoxelClass],
    carries: &[(usize, String, u64)],
    inputs: &[GuestInput],
) -> Vec<(String, u64)> {
    let carried = |class: usize| {
        (carries.iter())
            .find(|(at, ..)| *at == class)
            .map_or(0, |(.., carries)| *carries)
    };
    let mut ids: Vec<usize> = classes
        .iter()
        .flat_map(|c| c.read.iter().copied())
        .collect();
    ids.sort_unstable();
    ids.dedup();
    let read = ids.into_iter().map(|id| {
        let name = inputs.get(id).map_or_else(
            || format!("input {id}"),
            |input| format!("`{}`", input.name),
        );
        let most = (classes.iter())
            .filter(|c| c.read.contains(&id))
            .map(|c| carried(c.class))
            .min()
            .unwrap_or(0);
        (name, most)
    });
    let silent = (classes.iter()).filter(|c| c.read.is_empty()).map(|c| {
        (
            format!("class {} (`{}`)", c.class, c.input),
            carried(c.class),
        )
    });
    read.chain(silent).collect()
}

/// The cache room below which a load's own fit turns a request away: where
/// every pass its program reads whole states its length (a picture's
/// text), the prompts of every picture one fire carries (`clips`, each
/// lane of a guided pair among them, its passes' lengths summed,
/// `picture` bytes a clip); else main's sequences at the context
/// (`sequences` bytes: speech, listening, chat). One place for it: a
/// ruling that moves the bar moves it here.
pub(super) fn pages_bar(picture: Option<u64>, clips: u32, sequences: u64) -> u64 {
    picture.map_or(sequences, |picture| {
        picture.saturating_mul(u64::from(clips))
    })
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
/// with both figures; `None` where it serves no less on any. Each
/// reading's largest request (an inner class's seat lower is no loss where
/// the request it serves is not), the sequences seated at once, the clips
/// a fire carries and the context each count below main's. The cache room
/// counts only below what a request could be refused for: main's, or
/// `bar` ([`pages_bar`]) where that is less (a few pages fewer on a load
/// whose lanes keep little turn no request away).
pub(super) fn worse(ours: &Served, main: &Served, bar: u64) -> Option<String> {
    let mut lower = Vec::new();
    for (reading, admits) in &main.readings {
        let own = (ours.readings.iter())
            .find(|(at, _)| at == reading)
            .map_or(0, |(_, admits)| *admits);
        if own < *admits {
            lower.push(format!(
                "reading {reading}'s largest request, {own} voxels against main's {admits}"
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
    if ours.room < main.room.min(bar) {
        lower.push(format!(
            "cache room, {} MiB against main's {} MiB (the bar, {} MiB)",
            ours.room >> 20,
            main.room >> 20,
            bar >> 20
        ));
    }
    (!lower.is_empty()).then(|| lower.join("; "))
}

#[cfg(test)]
mod tests {
    use super::{Served, lane_carries, readings, worse};
    use crate::serve::load::VoxelClass;
    use poem_exec::feeds::VoxelNeed;
    use poem_ir::RowCount;

    fn served() -> Served {
        Served {
            lanes: vec![(0, "latents".into(), 4096), (1, "decoded".into(), 1 << 20)],
            readings: vec![
                ("`latents`".into(), 4096),
                ("class 1 (`decoded`)".into(), 1 << 20),
            ],
            slots: 8,
            clips: 4,
            context: 4096,
            room: 8 << 30,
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
        more.readings[0].1 *= 2;
        more.slots += 1;
        more.room = 16 << 30;
        assert_eq!(worse(&more, &main, u64::MAX), None);
        type Lower = fn(&mut Served);
        let lowered: [(&str, Lower); 5] = [
            ("latents", |s| s.readings[0].1 -= 1),
            ("decoded", |s| s.readings[1].1 = 0),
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
        // a reading main admits that the load's own fit does not at all
        let mut ours = served();
        ours.readings.pop();
        assert!(worse(&ours, &main, u64::MAX).is_some_and(|said| said.contains("decoded")));
    }

    /// A request is held by its narrowest class: an inner class seated
    /// below main's rows is no loss where the request it serves is larger
    /// (krea2 on an L40S: its latents' class at 14476 rows against main's
    /// 65536, its patches at 9742 tokens against main's 128). Its seat is
    /// said, not compared.
    #[test]
    fn an_inner_class_lower_under_a_larger_request_stays_on_ours() {
        let input = |name: &str| poem_ir::GuestInput {
            name: name.into(),
            rows: None,
            lanes: None,
        };
        let inputs = [input("latents")];
        let classes = [
            class(0, Some(VoxelNeed::PerToken(4, 1)), vec![0]),
            class(1, Some(VoxelNeed::PerLane(1 << 20)), vec![0]),
        ];
        // main: every class at R = 65536 rows beside a 128-token top
        let main_lanes = lane_carries(&classes, &[65536, 65536], 128, &inputs, &[]);
        // ours: the patch class wide, the inner class narrower than R
        let own_lanes = lane_carries(&classes, &[65536, 14476 * 2], 9742, &inputs, &[]);
        assert!(
            own_lanes[1].2 < main_lanes[1].2,
            "{own_lanes:?} {main_lanes:?}"
        );
        let main = Served {
            readings: readings(&classes, &main_lanes, &inputs),
            lanes: main_lanes,
            ..served()
        };
        let ours = Served {
            readings: readings(&classes, &own_lanes, &inputs),
            lanes: own_lanes,
            ..served()
        };
        assert_eq!(main.readings, vec![("`latents`".to_string(), 512)]);
        assert_eq!(ours.readings, vec![("`latents`".to_string(), 14476)]);
        assert_eq!(worse(&ours, &main, u64::MAX), None);
        // and the request narrower is netted
        assert!(worse(&main, &ours, u64::MAX).is_some());
    }

    /// Fewer pages count only below what a request could be refused for
    /// ([`super::pages_bar`]): the prompts of every picture one fire
    /// carries, where the text's length is stated, else main's sequences
    /// at the context; or main's own room where that is less.
    #[test]
    fn fewer_pages_net_a_fit_only_below_its_bar() {
        let main = served();
        let mut ours = served();
        ours.room = 7 << 30;
        // four pictures' prompts of 64 MiB each
        let bar = super::pages_bar(Some(64 << 20), ours.clips, u64::MAX);
        assert_eq!(bar, 256 << 20);
        assert_eq!(worse(&ours, &main, bar), None);
        // no stated length: main's sequences at the context
        let bar = super::pages_bar(None, ours.clips, 8 << 30);
        let said = worse(&ours, &main, bar).unwrap_or_default();
        assert!(said.contains("cache room"), "{said}");
        ours.room = 128 << 20;
        assert!(worse(&ours, &main, super::pages_bar(Some(64 << 20), 4, 0)).is_some());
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
