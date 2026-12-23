//! The net, to be deleted in 5b: a voxel load's fit as main (e1618cae5)
//! makes it, beside the load's own. Main fits its fire top beside the
//! scratch its packs state ([`voxel_scratch`], its own), and seats every
//! voxel class at the one rung of rows `R` they all fit at beside it. A
//! load whose own fit serves less than that on anything a request can be
//! refused on ([`worse`]), or refuses, is served main's fit as it is.

use poem_compiler::{Budgets, CompiledModel};
use poem_exec::feeds::VoxelNeed;
use poem_ir::{GuestInput, RowCount};

use crate::error::Result;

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
    /// the input read: its narrowest class's, and a lane's inputs' together
    /// in voxels of its first ([`readings`]).
    pub(super) readings: Vec<(String, u64)>,
    /// The sequences the load seats at once.
    pub(super) slots: u32,
    /// The clips one fire carries.
    pub(super) clips: u32,
    /// The longest sequence.
    pub(super) context: u32,
    /// The cache room the fit leaves beside its working set and seat (its
    /// pages, in bytes); main's, what its plan leaves once the scratch it
    /// lays uncounted is out ([`left_by_main`]).
    pub(super) room: u64,
}

/// The largest request each reading admits end to end: each voxel input a
/// class reads is a reading (a root, a route of its own: the host learns
/// no routes), its request no larger than the narrowest class reading it
/// carries (`carries`, [`lane_carries`], all in voxels of that input). A
/// class reading no input states (one sized from what the others leave)
/// is a reading of its own. Where the program does not show that one
/// class takes what another makes, they are two readings.
///
/// What one lane's request sends together is one reading: each input
/// stating its most whose every class states its need, and each class
/// reading none of them stating a need of its own. Each carries that share
/// of the lane its carry is of its most (no more than the whole; a tiled
/// input the whole once one tile fits, as it is then read a tile a fire),
/// and the lane no more than the share its fire `top` holds of the lane's
/// `lane` tokens (a guided pair's both: f5's frames beside a top of half
/// the pair's tokens are half its most however many rows its classes
/// hold; a class attending patches is held by nothing else). The lane's
/// request is no larger than its smallest share, said in voxels of its
/// first input (kokoro: a clip's frames' features beside its samples'
/// sines, one carrying more frames than the other admits gains nothing;
/// krea2 and qwen_image: a picture's latents beside the patches a top of
/// 128 tokens attends). An input any class stating no need reads, or
/// stating no most, stays apart, as does every reading where a class
/// attending patches reads an input stating no most (`lane` is then 0 and
/// the lane's tokens unbounded: wan2's latents). Where no class of the lane
/// attends patches (`lane` 0: kokoro's, every class a lane's), the lane
/// joins by its stated mosts alone, held by no top.
///
/// And each pass no fire cuts that a token input states (`arm.tokens(lanes
/// = k)`: a text an encoder reads whole) is a reading: the longest a fire
/// of `top` tokens holds, `top / k` tokens a lane, or its stated most
/// where that is less, or the rows a lane's seat holds (`seat`: main's
/// lanes hold no more than the context, kv or not) (omnivoice's text,
/// refused under a narrower top). A voxel input's lanes count in its
/// classes' tokens and a cut prefill states none.
pub(super) fn readings(
    classes: &[super::VoxelClass],
    carries: &[(usize, String, u64)],
    inputs: &[GuestInput],
    top: u32,
    lane: u64,
    seat: Option<u32>,
) -> Vec<(String, u64)> {
    // (the lane's tokens unbounded: a class attending patches reads an input
    // stating no most, as [`super::lane_tokens`] reads it)
    let unbounded = classes.iter().any(|c| {
        matches!(c.need, Some(VoxelNeed::PerToken(..)))
            && c.read.iter().any(|&id| {
                let rows = inputs.get(id).and_then(|input| input.rows);
                rows.and_then(RowCount::most).is_none()
            })
    });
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
    let name = |id: usize| {
        inputs.get(id).map_or_else(
            || format!("input {id}"),
            |input| format!("`{}`", input.name),
        )
    };
    let carries = |id: usize| {
        (classes.iter())
            .filter(|c| c.read.contains(&id))
            .map(|c| carried(c.class))
            .min()
            .unwrap_or(0)
    };
    let uncut: Vec<(String, u64)> = (inputs.iter().enumerate())
        .filter(|(id, _)| !ids.contains(id))
        .filter_map(|(id, input)| {
            let lanes = u64::from(input.lanes?.max(1));
            let held = u64::from(top) / lanes;
            let stated = match input.rows {
                Some(RowCount::Exact(n)) => Some(n),
                rows => rows.and_then(RowCount::most),
            };
            let held = stated.map_or(held, |most| held.min(u64::from(most)));
            let held = seat.map_or(held, |seat| held.min(u64::from(seat)));
            Some((format!("{}'s uncut pass", name(id)), held))
        })
        .collect();
    // what a lane's input or class of `most` carries of it: no more than
    // the whole, the whole once a tile fits a fire
    let whole = |carried: u64, most: u64, tile: Option<u64>| match tile {
        Some(tile) if carried >= tile => most,
        _ => carried.min(most),
    };
    let tile_of = |rows: Option<RowCount>| match rows {
        Some(RowCount::Tiled { tile, .. }) => Some(u64::from(tile)),
        _ => None,
    };
    // the lane's members: (name, most, carried), each input stating its
    // most whose every class states a need, then each class reading none
    let mut members: Vec<(String, u64, u64)> = Vec::new();
    let mut apart: Vec<(String, u64)> = Vec::new();
    for &id in &ids {
        let rows = inputs.get(id).and_then(|input| input.rows);
        let stated = (classes.iter())
            .filter(|c| c.read.contains(&id))
            .all(|c| c.need.is_some());
        match rows.and_then(RowCount::most).map(u64::from) {
            Some(most) if !unbounded && stated && most > 0 => {
                members.push((name(id), most, whole(carries(id), most, tile_of(rows))));
            }
            _ => apart.push((name(id), carries(id))),
        }
    }
    for c in classes.iter().filter(|c| c.read.is_empty()) {
        let said = format!("class {} (`{}`)", c.class, c.input);
        match c.need {
            _ if unbounded => apart.push((said, carried(c.class))),
            Some(VoxelNeed::PerLane(most)) if most > 0 => {
                members.push((said, most, carried(c.class).min(most)));
            }
            Some(VoxelNeed::Tiled { most, tile }) if most > 0 => {
                members.push((said, most, whole(carried(c.class), most, Some(tile))));
            }
            // (held by the top alone, which holds the lane below)
            Some(VoxelNeed::PerToken(..)) => {}
            _ => apart.push((said, carried(c.class))),
        }
    }
    let joined = members.first().map(|(_, unit, _)| {
        let unit = u128::from(*unit);
        let top = match lane {
            0 => u128::MAX,
            lane => unit * u128::from(top) / u128::from(lane),
        };
        let share = (members.iter())
            .map(|(_, most, carried)| u128::from(*carried) * unit / u128::from(*most))
            .fold(top, u128::min);
        let names: Vec<&str> = members.iter().map(|(name, ..)| name.as_str()).collect();
        let name = match names.as_slice() {
            [one] => (*one).to_string(),
            _ => format!("a lane of {}", names.join(", ")),
        };
        (name, u64::try_from(share).unwrap_or(u64::MAX))
    });
    apart.into_iter().chain(joined).chain(uncut).collect()
}

/// The pass each row input a class fires whole states its most of
/// (`stated`, by name: a picture's text riding in its denoiser's fire) as
/// a reading: the longest a fire of `top` tokens holds of it, its most or
/// the top where that is less (one lane: a guided pair the driver fires
/// apart where together they do not fit).
pub(super) fn whole_readings(stated: &[(String, u32)], top: u32) -> Vec<(String, u64)> {
    (stated.iter())
        .map(|(name, most)| (format!("{name}'s whole pass"), u64::from(top.min(*most))))
        .collect()
}

/// The cache room below which a load's own fit turns a request away: where
/// a lane counts patch tokens (`lane`, a picture's or a clip's) and its
/// program reads passes whole (a picture's texts), the prompts of every
/// picture one fire carries (`picture` bytes a picture, each lane of a
/// guided pair among them, its passes' lengths summed: each its stated
/// length, else the served context, past which no text encoder's sequence
/// runs); else main's sequences at the context (`sequences` bytes: speech,
/// listening, chat, no lane of patches). The pictures one fire carries are
/// what its `top` tokens hold of whole lanes (`lane` tokens each, a guided
/// pair's both), at least one, no more than the ladder's `clips`: smaller
/// requests share a fire, but each frees picture room and their prompts
/// wait rather than fail, so the whole lane is the measure. One place for
/// it: a ruling that moves the bar moves it here.
pub(super) fn pages_bar(
    picture: Option<u64>,
    clips: u32,
    top: u32,
    lane: u64,
    sequences: u64,
) -> u64 {
    match (picture, lane) {
        (Some(picture), 1..) => {
            let pictures = (u64::from(top) / lane).clamp(1, u64::from(clips.max(1)));
            picture.saturating_mul(pictures)
        }
        _ => sequences,
    }
}

/// The largest lane each voxel class carries under a fit seating it at
/// `rows` (by class) beside a fire top of `top` tokens, in voxels of the
/// input it reads: its rows over its growth, a class attending patches no
/// more than the top's tokens carry, and no input past the most its
/// deployment seats of it (`seated`, `(input, stated, seated)`) or else
/// states (a release reading no more loses nothing under either fit). A
/// class reading a tiled input carries what the lane's share seats of it,
/// whatever one fire's rows (a lane is read a tile a fire). A class
/// attending patches shares its fire with the `text` rows its lane's
/// prompt takes beside them ([`super::lane_text`]), so it carries what the
/// top leaves past those.
pub(super) fn lane_carries(
    classes: &[super::VoxelClass],
    rows: &[u32],
    top: u32,
    inputs: &[GuestInput],
    seated: &[(usize, RowCount, RowCount)],
    text: u64,
) -> Vec<(usize, String, u64)> {
    let patches = u64::from(top).saturating_sub(text);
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
                carries = carries.min(patches * u64::from(n) / u64::from(d.max(1)));
            }
            (class.class, class.input.clone(), carries)
        })
        .collect()
}

/// What main's plan seats a lane of each input stating its most, where
/// that is less (`(input, stated, seated)`, as the load's own plan states
/// its seats to its drivers, so they refuse a larger request by name with
/// the size that serves): the least any class reading it carries at
/// main's `rows` (by class) over its growth, a class attending patches no
/// more than the `top`'s tokens past its prompt's `text` rows. Main reads a
/// tiled input whole, so its own limit is what its rows hold, a tile no
/// wider. Only downwards: an input main carries whole, or stating an exact
/// count, is left as it states; but one stating its makers' largest
/// (`made_for(n)`), which refuses nothing, is stated what main's plan carries
/// of it either way, each lane of a pass that is never cut its share of
/// the top beside the pass's other inputs.
pub(super) fn main_seated(
    classes: &[super::VoxelClass],
    rows: &[u32],
    top: u32,
    inputs: &[GuestInput],
    text: u64,
) -> Vec<(usize, RowCount, RowCount)> {
    let patches = u64::from(top).saturating_sub(text);
    (inputs.iter().enumerate())
        .filter_map(|(id, input)| {
            let stated = input.rows?;
            let most = u64::from(stated.most()?);
            let carried = (classes.iter())
                .filter(|class| class.read.contains(&id))
                .map(|class| {
                    let (n, d) = class.growth;
                    let rows = u64::from(rows.get(class.class).copied().unwrap_or(0));
                    let carried = rows * u64::from(d) / u64::from(n.max(1));
                    match class.need {
                        Some(VoxelNeed::PerToken(n, d)) => {
                            carried.min(patches * u64::from(n) / u64::from(d.max(1)))
                        }
                        _ => carried,
                    }
                })
                .min()?;
            let sized = stated.refused_past().is_none();
            let carried = match input.lanes {
                Some(lanes) if sized => {
                    let beside = uncut_beside(inputs, id);
                    (carried / u64::from(lanes.max(1)))
                        .min(u64::from(top).saturating_sub(beside) / u64::from(lanes.max(1)))
                }
                _ => carried,
            };
            let carried = u32::try_from(carried.min(u64::from(u32::MAX)))
                .ok()
                .filter(|&carried| sized || u64::from(carried) < most)?;
            let seated = match stated {
                RowCount::Most(_) | RowCount::Sized(_) => RowCount::Most(carried),
                RowCount::MultipleUpTo { multiple, .. } => RowCount::MultipleUpTo {
                    multiple,
                    most: carried / multiple.max(1) * multiple,
                    sized: false,
                },
                RowCount::Tiled { tile, .. } => RowCount::Tiled {
                    most: carried,
                    tile: tile.min(carried),
                },
                _ => return None,
            };
            Some((id, stated, seated))
        })
        .collect()
}

/// The rows the pass that is never cut carries beside input `id`'s own: each
/// other input stating the lanes it carries, its rows a lane (`most`, an
/// exact count) that many times over.
fn uncut_beside(inputs: &[GuestInput], id: usize) -> u64 {
    (inputs.iter().enumerate())
        .filter(|&(at, _)| at != id)
        .filter_map(|(_, input)| {
            let lanes = u64::from(input.lanes?);
            let rows = match input.rows? {
                RowCount::Exact(n) => n,
                rows => rows.most()?,
            };
            Some(u64::from(rows).saturating_mul(lanes))
        })
        .fold(0, u64::saturating_add)
}

/// The voxel inputs `trace` reads that state no rows a lane, neither a
/// bound nor that its release states none (`rows = unbounded()`), by
/// name: what a request can be refused on there the net cannot compare,
/// so a load reading any is served main's fit (an oversight costs a gain,
/// never a request).
pub(super) fn silent(trace: &poem_ir::Trace) -> Vec<String> {
    let mut silent: Vec<String> = (trace.values.iter())
        .filter_map(|decl| match decl.def {
            poem_ir::Def::Input(poem_ir::RuntimeInput::Guest {
                id,
                axis: poem_ir::InputAxis::Voxel,
                ..
            }) => trace.inputs.get(id as usize),
            _ => None,
        })
        .filter(|input| input.rows.is_none())
        .map(|input| format!("`{}`", input.name))
        .collect();
    silent.sort();
    silent.dedup();
    silent
}

/// The cache room main's plan leaves (`claimed`: its fit's, beside the
/// scratch it counts, `counted`), once its fire lays its whole scratch: the
/// load's ledger at main's top and rows (`laid`, every slab its kernels
/// ask), so both sides' room is measured beside the same scratch.
pub(super) fn left_by_main(claimed: u64, laid: u64, counted: u64) -> u64 {
    claimed.saturating_sub(laid.saturating_sub(counted))
}

/// The context in tokens a plan leaving the pool `room` holds one
/// sequence at, as the pool seats it: the full `pages` where one working
/// set at them (`set_at`, in bytes, a working set at that many pages a
/// sequence) is within the room; else, where the pool may cut the context
/// (`shortest` under `pages`: a context the model declares), the longest
/// it cuts to from `shortest` up; 0 where not even that is within it, and
/// the server does not start on the plan.
pub(super) fn held_context(
    room: u64,
    pages: u64,
    shortest: u64,
    page_size: u32,
    mut set_at: impl FnMut(u64) -> Result<u64>,
) -> Result<u32> {
    let tokens = |pages: u64| u32::try_from(pages * u64::from(page_size)).unwrap_or(u32::MAX);
    if set_at(pages)? <= room {
        return Ok(tokens(pages));
    }
    let shortest = shortest.clamp(1, pages);
    if shortest == pages || set_at(shortest)? > room {
        return Ok(0);
    }
    let (mut held, mut past) = (shortest, pages);
    while past - held > 1 {
        let mid = held + (past - held) / 2;
        if set_at(mid)? <= room {
            held = mid;
        } else {
            past = mid;
        }
    }
    Ok(tokens(held))
}

/// Which fit may serve, by the context each holds one sequence at
/// ([`held_context`]: 0 where the server does not start on it): the load's
/// own, or `None` where its fit refuses the card, and main's (of its claim,
/// as its own pool step sees it, before the scratch [`left_by_main`] takes
/// out). A fit the server starts on is a candidate (a server that starts on
/// main starts here), and neither is refused only where neither starts. Of
/// two that start, one holding `prompt` (the longest text a lane of the
/// program reads, or the context where it states none) goes before one
/// that does not, and of two that hold it neither, the longer context; the
/// net compares two that hold it both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Seats {
    /// Both fits hold the prompt, or both the same context short of it:
    /// the net compares them.
    Both,
    /// The load's own fit, alone starting the server or holding more of
    /// the prompt.
    Ours,
    /// Main's, as [`Seats::Ours`].
    Main,
    /// Neither starts the server.
    Neither,
}

pub(super) fn seats(ours: Option<u32>, main: u32, prompt: u32) -> Seats {
    let ours = ours.unwrap_or(0);
    match (ours, main) {
        (0, 0) => Seats::Neither,
        (_, 0) => Seats::Ours,
        (0, _) => Seats::Main,
        _ => match (ours >= prompt, main >= prompt) {
            (true, true) => Seats::Both,
            (true, false) => Seats::Ours,
            (false, true) => Seats::Main,
            (false, false) if ours > main => Seats::Ours,
            (false, false) if main > ours => Seats::Main,
            (false, false) => Seats::Both,
        },
    }
}

/// What `ours` serves below `main` that a request can be refused on, said
/// with both figures; `None` where it serves no less on any. Each
/// reading's largest request (an inner class's seat lower is no loss where
/// the request it serves is not), the sequences seated at once, the clips
/// a fire carries and the context each count below main's. The cache room
/// counts only below what a request could be refused for: main's, or
/// `bar` ([`pages_bar`]) where that is less (a few pages fewer on a load
/// whose lanes keep little turn no request away).
/// The least of a cache room of `bytes` another counts as holding as much:
/// within 2% of it.
pub(super) fn within(bytes: u64) -> u64 {
    bytes - bytes / super::AS_MUCH
}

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
    if ours.room < within(main.room.min(bar)) {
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
    use super::{Served, lane_carries, readings, whole_readings, worse};
    use crate::serve::load::VoxelClass;
    use poem_exec::feeds::VoxelNeed;
    use poem_ir::GuestInput;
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

    /// Wan2 1.3B on an RTX 4090: main's plan leaves the pool 2920 MiB, one
    /// working set at its stated context takes 2952 MiB of it to start (its
    /// 2870 MiB of rows, in whole chunks backed in map units), so main's
    /// plan starts no server; the load's own fit leaves 21 chunks of 32 MiB
    /// past it and serves. A context the model declares is cut to what the
    /// room holds, down to `shortest`, and the plan starts there.
    #[test]
    fn a_fit_the_server_does_not_start_on_is_no_candidate() {
        use super::held_context;
        let mib = |n: u64| n << 20;
        // (one working set a page more per page: 2952 MiB at 256 pages)
        let set_at = |pages: u64| Ok(mib(2952) - mib(256 - pages));
        let held =
            |room: u64, shortest: u64| held_context(room, 256, shortest, 16, set_at).unwrap();
        assert_eq!(held(mib(2952 + 21 * 32), 256), 4096);
        // (stated: the byte sum, 2870 MiB, would have let main's plan pass)
        assert_eq!(held(mib(2920), 256), 0);
        // (declared: cut to the 224 pages 2920 MiB holds, or to the last)
        assert_eq!(held(mib(2920), 1), 224 * 16);
        assert_eq!(held(mib(2952 - 255), 1), 16);
        assert_eq!(held(mib(2952 - 256), 1), 0);
    }

    /// Of two fits that start, one holding the program's prompt goes before
    /// one cut short of it, and of two short of it the longer context: a
    /// fit cut to one page (16 tokens) loses to one holding a 512-token
    /// prompt, either way round. Main's plan is tested by what its pool
    /// step sees, its claim before the scratch it leaves uncounted: a load
    /// whose own fit refuses the card is served main's where that starts,
    /// as main serves it; one whose main's room past that scratch is 0 and
    /// its claim enough is compared as before.
    #[test]
    fn a_fit_cut_short_of_the_prompt_loses_to_one_holding_it() {
        use super::{Seats, left_by_main, seats};
        assert_eq!(seats(Some(16), 512, 512), Seats::Main);
        assert_eq!(seats(Some(512), 16, 512), Seats::Ours);
        assert_eq!(seats(Some(256), 128, 512), Seats::Ours);
        assert_eq!(seats(Some(128), 128, 512), Seats::Both);
        assert_eq!(seats(Some(4096), 4096, 512), Seats::Both);
        assert_eq!(seats(Some(0), 0, 512), Seats::Neither);
        assert_eq!(seats(None, 16, 512), Seats::Main);
        assert_eq!(seats(None, 0, 512), Seats::Neither);
        // (the scratch main leaves uncounted takes its whole room)
        assert_eq!(left_by_main(4096 << 20, 6000 << 20, 1000 << 20), 0);
    }

    /// A cache room within 2% of the uniform plan's holds as much: qwen3_asr
    /// on an L40S, the voxel fit's 21868 MiB against 21908, keeps its own
    /// plan (a 500 s clip, not the uniform plan's 47.5 s); csm's 20900
    /// against 22024 does not.
    #[test]
    fn a_cache_room_within_two_percent_holds_as_much() {
        let mib = |n: u64| n << 20;
        let at = |room: u64| Served { room, ..served() };
        assert_eq!(worse(&at(mib(21868)), &at(mib(21908)), u64::MAX), None);
        assert!(worse(&at(mib(20900)), &at(mib(22024)), u64::MAX).is_some());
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
            grid: None,
        };
        let inputs = [input("latents")];
        let classes = [
            class(0, Some(VoxelNeed::PerToken(4, 1)), vec![0]),
            class(1, Some(VoxelNeed::PerLane(1 << 20)), vec![0]),
        ];
        // main: every class at R = 65536 rows beside a 128-token top
        let main_lanes = lane_carries(&classes, &[65536, 65536], 128, &inputs, &[], 0);
        // ours: the patch class wide, the inner class narrower than R
        let own_lanes = lane_carries(&classes, &[65536, 14476 * 2], 9742, &inputs, &[], 0);
        assert!(
            own_lanes[1].2 < main_lanes[1].2,
            "{own_lanes:?} {main_lanes:?}"
        );
        let main = Served {
            readings: readings(&classes, &main_lanes, &inputs, 128, 0, None),
            lanes: main_lanes,
            ..served()
        };
        let ours = Served {
            readings: readings(&classes, &own_lanes, &inputs, 9742, 0, None),
            lanes: own_lanes,
            ..served()
        };
        assert_eq!(main.readings, vec![("`latents`".to_string(), 512)]);
        assert_eq!(ours.readings, vec![("`latents`".to_string(), 14476)]);
        assert_eq!(worse(&ours, &main, u64::MAX), None);
        // and the request narrower is netted
        assert!(worse(&main, &ours, u64::MAX).is_some());
    }

    /// A load served main's plan states what that plan seats a lane of
    /// each input, so its driver refuses a larger request by name: the
    /// A40's 2048² picture (16384 latents, `most(65536)`) past the 3656
    /// rows main's class holds failed in the engine. Each bound is the
    /// least its readers carry, a patch class's no more than the top's
    /// tokens; a tiled input main reads whole; an input main carries whole,
    /// or exact, keeps what it states.
    #[test]
    fn mains_plan_seats_each_stated_input_at_what_its_rows_carry() {
        let input = |rows| GuestInput {
            name: String::new(),
            rows: Some(rows),
            lanes: None,
            grid: None,
        };
        let inputs = [
            input(RowCount::Most(65536)),
            input(RowCount::Tiled {
                most: 65536,
                tile: 4096,
            }),
            input(RowCount::Most(512)),
            input(RowCount::Exact(77)),
            input(RowCount::MultipleUpTo {
                multiple: 32,
                most: 4096,
                sized: false,
            }),
        ];
        let grown = |at, growth, need, read| VoxelClass {
            growth,
            ..class(at, Some(need), read)
        };
        let classes = [
            grown(0, (1, 1), VoxelNeed::PerLane(65536), vec![0]),
            grown(1, (4, 1), VoxelNeed::PerToken(1, 1), vec![0]),
            grown(
                2,
                (8, 1),
                VoxelNeed::Tiled {
                    most: 65536,
                    tile: 4096,
                },
                vec![1],
            ),
            grown(3, (1, 1), VoxelNeed::PerLane(512), vec![2, 3]),
            grown(4, (1, 1), VoxelNeed::PerLane(4096), vec![4]),
        ];
        let seated = super::main_seated(
            &classes,
            &[3656, 65536, 16384, 1024, 1000],
            4096,
            &inputs,
            0,
        );
        assert_eq!(
            seated,
            vec![
                (0, inputs[0].rows.unwrap(), RowCount::Most(3656)),
                (
                    1,
                    inputs[1].rows.unwrap(),
                    RowCount::Tiled {
                        most: 2048,
                        tile: 2048
                    }
                ),
                (
                    4,
                    inputs[4].rows.unwrap(),
                    RowCount::MultipleUpTo {
                        multiple: 32,
                        most: 992,
                        sized: false,
                    }
                ),
            ]
        );
        // the top's tokens bound a patch class's input below its rows
        let seated = super::main_seated(
            &classes,
            &[65536, 65536, 16384, 1024, 4096],
            512,
            &inputs,
            0,
        );
        assert_eq!(seated[0], (0, inputs[0].rows.unwrap(), RowCount::Most(512)));
    }

    /// Main's cache room is what its plan leaves once the scratch it lays
    /// uncounted is out. qwen3_tts, measured (MiB: ours, main's claim, the
    /// configure scratch main lays uncounted, its net::voxel_scratch 0): on
    /// the L40S, L4 and B24G65 main still leaves more; on the B16G (7275
    /// against a claim of 7796, 7206 left) and the B12G (5227 against 5223,
    /// 4633 left) ours stays, the B16G netted on its claim before.
    #[test]
    fn mains_room_is_what_its_plan_leaves_of_its_whole_scratch() {
        let mib = 1u64 << 20;
        let netted = |ours: u64, claim: u64, uncounted: u64| {
            let main = Served {
                room: super::left_by_main(claim * mib, uncounted * mib, 0),
                ..served()
            };
            let ours = Served {
                room: ours * mib,
                ..served()
            };
            worse(&ours, &main, u64::MAX).is_some()
        };
        assert!(netted(21808, 24094, 590));
        assert!(netted(7221, 8248, 566));
        assert!(netted(7957, 9029, 590));
        assert!(!netted(7275, 7796, 590));
        assert!(netted(7275, 7796, 0));
        assert!(!netted(5227, 5223, 590));
        // counted scratch is no loss; what is laid past it is
        assert_eq!(super::left_by_main(5 * mib, 3 * mib, 3 * mib), 5 * mib);
        assert_eq!(super::left_by_main(mib, 9 * mib, mib), 0);
    }

    /// Fewer pages count only below what a request could be refused for
    /// ([`super::pages_bar`]): the prompts of every picture one fire
    /// carries, where a lane counts patches and the program reads a text
    /// whole, else main's sequences at the context; or main's own room
    /// where that is less.
    #[test]
    fn fewer_pages_net_a_fit_only_below_its_bar() {
        let main = served();
        let mut ours = served();
        ours.room = 7 << 30;
        // four pictures' prompts of 64 MiB each
        let bar = super::pages_bar(Some(64 << 20), ours.clips, 4, 1, u64::MAX);
        assert_eq!(bar, 256 << 20);
        assert_eq!(worse(&ours, &main, bar), None);
        // no stated length: main's sequences at the context
        let bar = super::pages_bar(None, ours.clips, 4, 1, 8 << 30);
        let said = worse(&ours, &main, bar).unwrap_or_default();
        assert!(said.contains("cache room"), "{said}");
        ours.room = 128 << 20;
        assert!(worse(&ours, &main, super::pages_bar(Some(64 << 20), 4, 4, 1, 0)).is_some());
    }

    /// The pictures one fire carries are what its top holds of whole
    /// lanes, not the ladder's clips: sdxl on a 4090, four 77-token texts'
    /// prompts (62720 KiB a picture), a 35734-token rung, 32922 tokens a
    /// lane (its guided pair), 512 clips: one picture's prompts.
    #[test]
    fn a_fires_pictures_are_the_whole_lanes_its_top_holds() {
        let picture = 62720 << 10;
        assert_eq!(
            super::pages_bar(Some(picture), 512, 35734, 32922, 0),
            picture
        );
        assert_eq!(
            super::pages_bar(Some(picture), 512, 65844, 32922, 0),
            2 * picture
        );
        assert_eq!(
            super::pages_bar(Some(picture), 2, 1 << 20, 32922, 0),
            2 * picture
        );
        assert_eq!(
            super::pages_bar(Some(picture), 512, 1024, 32922, 0),
            picture
        );
        // no lane of patches (speech, listening, chat): main's sequences
        assert_eq!(super::pages_bar(Some(picture), 512, 35734, 0, 7), 7);
        assert_eq!(super::pages_bar(None, 512, 35734, 32922, 7), 7);
    }

    /// One kokoro clip sends its frames' features and its samples' sines
    /// together (300 samples a frame): a lane's request is held by its
    /// smallest share, not each input's apart. Measured on ddec3e5fc: main
    /// carries features 25600 and 4564 but sines of 1826 frames, ours
    /// features 2387 and sines of 4774 frames; a 23.55 s clip (about 1884
    /// frames) main refuses and ours serves. Where an input another class
    /// reads too, or stating no most, the readings stay apart.
    #[test]
    fn a_lanes_inputs_sent_together_are_held_by_their_smallest_share() {
        let input = |name: &str, most: u32| GuestInput {
            name: name.into(),
            rows: Some(RowCount::Most(most)),
            lanes: None,
            grid: None,
        };
        let frames = 512 * 50;
        let inputs = [
            input("features", frames),
            input("sines", frames * 300),
            input("features", frames),
        ];
        let classes = [
            class(0, Some(VoxelNeed::PerLane(frames.into())), vec![0]),
            class(1, Some(VoxelNeed::PerLane((frames * 300).into())), vec![1]),
            class(2, Some(VoxelNeed::PerLane(frames.into())), vec![2]),
        ];
        let reading = |carries: [u64; 3]| {
            let carries: Vec<_> = (0..3).map(|c| (c, format!("in{c}"), carries[c])).collect();
            Served {
                readings: readings(&classes, &carries, &inputs, 1 << 20, 512, None),
                lanes: carries,
                ..served()
            }
        };
        let main = reading([25600, 547734, 4564]);
        let ours = reading([2387, 1432265, 2387]);
        let lane = "a lane of `features`, `sines`, `features`".to_string();
        assert_eq!(main.readings, vec![(lane.clone(), 1825)]);
        assert_eq!(ours.readings, vec![(lane, 2387)]);
        assert_eq!(worse(&ours, &main, u64::MAX), None);
        assert!(worse(&main, &ours, u64::MAX).is_some());
        // a loss on a lane's input main's other inputs do not hide
        let fewer = reading([1000, 1432265, 2387]);
        assert!(worse(&fewer, &main, u64::MAX).is_some());
        // an input a class stating no need reads stays apart: two readings
        let mut apart = classes.to_vec();
        apart.push(class(3, None, vec![1]));
        let carries =
            |c: [u64; 4]| -> Vec<_> { (0..4).map(|i| (i, format!("in{i}"), c[i])).collect() };
        let main = readings(
            &apart,
            &carries([25600, 547734, 4564, 1 << 30]),
            &inputs,
            1 << 20,
            512,
            None,
        );
        assert_eq!(
            main,
            vec![
                ("`sines`".to_string(), 547734),
                ("a lane of `features`, `features`".to_string(), 4564),
            ]
        );
    }

    /// Each lane read off the card's lines (b5as: d43da9c6c and the memo),
    /// its lane's tokens as the load computes them
    /// ([`super::super::lane_tokens`]). kokoro: every class a lane's, none
    /// attending patches (0 tokens a lane): its embedding, its frames'
    /// features, its samples' sines and its decode's features join by their
    /// stated mosts, held by no top; ours 2387 features (47 of 512 rows a
    /// lane's embedding) against main's sines of 547734 (18): ours stays.
    /// omnivoice: its latents alone (40960 stated), 6730 against 6573. f5:
    /// a guided pair's spans and features attend patches, its mel is a
    /// lane's: 131072 tokens a lane, 32768 frames beside a 65536 top for
    /// both. wan2 1.3B: its denoiser attends latents stating no most (the
    /// lane's tokens unbounded): every reading apart, ours 155872 latents
    /// and 1597440 pixels against main's 512 of each: ours stays.
    #[test]
    fn a_lane_joins_by_what_the_load_computes_of_its_tokens() {
        let lane_tokens = |classes: &[VoxelClass], inputs: &[GuestInput]| {
            super::super::lane_tokens(classes, inputs, super::super::LANE_SCALE)
        };
        let input = |name: &str, rows: Option<RowCount>| GuestInput {
            name: name.into(),
            rows,
            lanes: None,
            grid: None,
        };
        let most = |n: u32| Some(RowCount::Most(n));
        let lane =
            |classes: &[VoxelClass], inputs: &[GuestInput], top: u32, carries: &[(usize, u64)]| {
                let carries: Vec<_> = (carries.iter())
                    .map(|&(class, carried)| (class, String::new(), carried))
                    .collect();
                let lane = lane_tokens(classes, inputs);
                Served {
                    readings: readings(classes, &carries, inputs, top, lane, None),
                    lanes: carries,
                    ..served()
                }
            };
        let grown = |at: usize, growth, need, read| VoxelClass {
            growth,
            ..class(at, Some(need), read)
        };
        // kokoro, L40S
        let inputs = [
            input("embedded", most(512)),
            input("features", most(25600)),
            input("sines", most(15_360_000)),
            input("features", most(25600)),
        ];
        let classes = [
            grown(2, (1, 1), VoxelNeed::PerLane(512), vec![0]),
            grown(10, (2, 1), VoxelNeed::PerLane(25600), vec![1]),
            grown(11, (1, 1), VoxelNeed::PerLane(15_360_000), vec![2]),
            grown(12, (120, 1), VoxelNeed::PerLane(25600), vec![3]),
        ];
        assert_eq!(lane_tokens(&classes, &inputs), 0);
        let ours = lane(
            &classes,
            &inputs,
            512,
            &[(2, 512), (10, 2387), (11, 1_432_265), (12, 2387)],
        );
        let main = lane(
            &classes,
            &inputs,
            65536,
            &[(2, 512), (10, 25600), (11, 547_734), (12, 4564)],
        );
        let kokoro = "a lane of `embedded`, `features`, `sines`, `features`".to_string();
        assert_eq!(ours.readings, vec![(kokoro.clone(), 47)]);
        assert_eq!(main.readings, vec![(kokoro, 18)]);
        assert_eq!(worse(&ours, &main, u64::MAX), None);
        assert!(worse(&main, &ours, u64::MAX).is_some());
        // omnivoice, L40S
        let inputs = [input("latents", most(40960))];
        let classes = [grown(0, (960, 1), VoxelNeed::PerLane(40960), vec![0])];
        assert_eq!(lane_tokens(&classes, &inputs), 0);
        let ours = lane(&classes, &inputs, 512, &[(0, 6730)]);
        let main = lane(&classes, &inputs, 65536, &[(0, 6573)]);
        assert_eq!(ours.readings, vec![("`latents`".to_string(), 6730)]);
        assert_eq!(worse(&ours, &main, u64::MAX), None);
        // f5_tts, L40S
        let inputs = [
            input("spans", most(65536)),
            input("features", most(65536)),
            input("mel", most(65536)),
        ];
        let classes = [
            grown(1, (1, 1), VoxelNeed::PerToken(1, 1), vec![0]),
            grown(2, (1, 1), VoxelNeed::PerToken(1, 1), vec![1]),
            grown(3, (1, 1), VoxelNeed::PerLane(65536), vec![2]),
        ];
        assert_eq!(lane_tokens(&classes, &inputs), 131_072);
        let ours = lane(
            &classes,
            &inputs,
            65536,
            &[(1, 32768), (2, 32768), (3, 32768)],
        );
        let main = lane(
            &classes,
            &inputs,
            65536,
            &[(1, 65536), (2, 65536), (3, 65536)],
        );
        let f5 = "a lane of `spans`, `features`, `mel`".to_string();
        assert_eq!(ours.readings, vec![(f5.clone(), 32768)]);
        assert_eq!(main.readings, vec![(f5, 32768)]);
        assert_eq!(worse(&ours, &main, u64::MAX), None);
        // wan2 1.3B, L40S (b5aw): main's 512 rows a class, ours its
        // denoiser's latents 155872 beside a 38968-token top; its decode's
        // latents (`most(6240, tile = 1024)`) and its encode's pixels; its
        // text's two passes over `context` (512 rows) each a whole pass,
        // whole under either top
        let tiled = |most, tile| Some(RowCount::Tiled { most, tile });
        let context = input("context", Some(RowCount::Exact(512)));
        let inputs = [
            context.clone(),
            input("latents", None),
            context,
            input("latents", tiled(6240, 1024)),
            input("pixels", most(1_597_440)),
        ];
        let decode = VoxelNeed::Tiled {
            most: 6240,
            tile: 1024,
        };
        let classes = [
            grown(2, (1, 1), VoxelNeed::PerToken(4, 1), vec![1]),
            grown(4, (1, 1), VoxelNeed::PerToken(4, 1), vec![1]),
            grown(6, (1, 1), decode, vec![3]),
            grown(7, (1, 1), VoxelNeed::PerLane(1_597_440), vec![4]),
            grown(8, (1, 1), decode, vec![3]),
            grown(9, (1, 1), VoxelNeed::PerLane(1_597_440), vec![4]),
        ];
        assert_eq!(lane_tokens(&classes, &inputs), 0);
        let whole = |served: Served, top| {
            let stated = [
                ("`context`".to_string(), 512),
                ("`context`".to_string(), 512),
            ];
            let mut readings = served.readings;
            readings.extend(whole_readings(&stated, top));
            Served { readings, ..served }
        };
        let ours = Served {
            slots: 5,
            clips: 2,
            room: 16_335_405_888,
            ..lane(
                &classes,
                &inputs,
                38968,
                &[
                    (2, 155_872),
                    (4, 155_872),
                    (6, 6240),
                    (7, 1_597_440),
                    (8, 6240),
                    (9, 1_597_440),
                ],
            )
        };
        let main = Served {
            slots: 3,
            clips: 1,
            room: 7_952_355_264,
            ..lane(
                &classes,
                &inputs,
                38968,
                &[(2, 512), (4, 512), (6, 6240), (7, 512), (8, 6240), (9, 512)],
            )
        };
        let (ours, main) = (whole(ours, 38968), whole(main, 38968));
        let context = ("`context`'s whole pass".to_string(), 512);
        let at = |latents, pixels| {
            vec![
                ("`latents`".to_string(), latents),
                ("`latents`".to_string(), 6240),
                ("`pixels`".to_string(), pixels),
                context.clone(),
                context.clone(),
            ]
        };
        assert_eq!(ours.readings, at(155_872, 1_597_440));
        assert_eq!(main.readings, at(512, 512));
        let bar = 8611 << 20;
        assert_eq!(worse(&ours, &main, bar), None);
        assert!(worse(&main, &ours, bar).is_some_and(|said| said.contains("latents")));
    }

    /// f5's lane (its spans and its frames' features, a guided pair a
    /// fire): main seats 65536 frames in every class beside a 65536-token
    /// top, ours 32768 at half the share beside the same top; a whole lane
    /// fires 131072 tokens, so main's top holds no longer pair either and
    /// both serve 32768 frames: ours stays.
    #[test]
    fn a_lane_carries_no_more_than_its_top_holds_of_it() {
        let input = |name: &str| GuestInput {
            name: name.into(),
            rows: Some(RowCount::Most(65536)),
            lanes: None,
            grid: None,
        };
        let inputs = [input("spans"), input("features")];
        let classes = [
            class(0, Some(VoxelNeed::PerLane(65536)), vec![0]),
            class(1, Some(VoxelNeed::PerLane(65536)), vec![1]),
        ];
        let served = |carries: u64| {
            let carries: Vec<_> = (0..2).map(|c| (c, format!("in{c}"), carries)).collect();
            Served {
                readings: readings(&classes, &carries, &inputs, 65536, 131072, None),
                lanes: carries,
                ..served()
            }
        };
        let (main, ours) = (served(65536), served(32768));
        let lane = "a lane of `spans`, `features`".to_string();
        assert_eq!(main.readings, vec![(lane.clone(), 32768)]);
        assert_eq!(ours.readings, vec![(lane, 32768)]);
        assert_eq!(worse(&ours, &main, u64::MAX), None);
    }

    /// A picture is one lane: its latents beside the patches its top
    /// attends, its decode's latents and its encode's pixels, each tiled
    /// one whole once a tile fits. The sweep's L40S and PRO 4500 (main's
    /// tops 65536 and 512 tokens, every class at main's rows) against
    /// ours (krea2's 9742-token top, its latents 38968; qwen_image's top
    /// holding a whole guided pair, its pixels 874978 a fire of 4300800):
    /// ours stays on each.
    #[test]
    fn a_pictures_inputs_are_one_lane_held_by_its_top() {
        let tiled = |most, tile| Some(RowCount::Tiled { most, tile });
        let input = |name: &str, rows| GuestInput {
            name: name.into(),
            rows,
            lanes: None,
            grid: None,
        };
        let picture = |latents: u32, pixels: u32| {
            [
                input("latents", Some(RowCount::Most(latents))),
                input("latents", tiled(latents, 1024)),
                input("pixels", tiled(pixels, 65536)),
            ]
        };
        let classes = [
            class(0, Some(VoxelNeed::PerToken(4, 1)), vec![0]),
            class(1, Some(VoxelNeed::PerLane(65536)), vec![0]),
            class(
                2,
                Some(VoxelNeed::Tiled {
                    most: 65536,
                    tile: 1024,
                }),
                vec![1],
            ),
            class(
                3,
                Some(VoxelNeed::Tiled {
                    most: 1 << 22,
                    tile: 65536,
                }),
                vec![2],
            ),
            class(4, Some(VoxelNeed::PerToken(1, 1)), vec![]),
        ];
        let served = |inputs: &[GuestInput], top: u32, lane: u64, c: [u64; 5]| {
            let carries: Vec<_> = (0..5).map(|i| (i, format!("in{i}"), c[i])).collect();
            Served {
                readings: readings(&classes, &carries, inputs, top, lane, None),
                lanes: carries,
                ..served()
            }
        };
        // krea2, L40S: 2048² (65536 latents, 16384 patches and a text)
        let krea2 = picture(65536, 1 << 22);
        let lane = 16384 + 512;
        let main = served(&krea2, 128, lane, [512, 65536, 65536, 1 << 22, 128]);
        let ours = served(&krea2, 9742, lane, [38968, 38968, 38968, 874978, 9742]);
        assert_eq!(
            worse(&ours, &main, u64::MAX),
            None,
            "{:?} {:?}",
            ours.readings,
            main.readings
        );
        assert!(worse(&main, &ours, u64::MAX).is_some());
        // qwen_image, L40S: both whole, ours' decode a tile a fire
        let qwen = picture(16800, 4300800);
        let lane = 17867;
        let main = served(&qwen, 65536, lane, [65536, 65536, 65536, 4300800, 65536]);
        let ours = served(&qwen, 17867, lane, [16800, 16800, 16800, 874978, 17867]);
        assert_eq!(ours.readings, main.readings);
        assert_eq!(worse(&ours, &main, u64::MAX), None);
        // qwen_image, PRO 4500: ours' latents 13777, main's top 512
        let main = served(&qwen, 512, lane, [2048, 65536, 65536, 4300800, 512]);
        let ours = served(&qwen, 14000, lane, [13777, 13777, 13777, 874978, 14000]);
        assert_eq!(
            worse(&ours, &main, u64::MAX),
            None,
            "{:?} {:?}",
            ours.readings,
            main.readings
        );
        // and a tiled input no tile fits is short of the whole
        let none = served(&qwen, 17867, lane, [16800, 16800, 16800, 1000, 17867]);
        assert!(worse(&none, &main, u64::MAX).is_some());
    }

    /// A text riding whole in a denoiser's fire, stating its most, is held
    /// by the top: 512 rows under a top of 512 or more, fewer under a
    /// narrower one.
    #[test]
    fn a_stated_whole_pass_is_held_by_the_top() {
        let stated = [("`context`".to_string(), 512)];
        let said = |top| super::whole_readings(&stated, top);
        assert_eq!(
            said(65536),
            vec![("`context`'s whole pass".to_string(), 512)]
        );
        assert_eq!(said(512)[0].1, 512);
        assert_eq!(said(256)[0].1, 256);
        let main = Served {
            readings: said(65536),
            ..served()
        };
        let ours = Served {
            readings: said(256),
            ..served()
        };
        assert!(worse(&ours, &main, u64::MAX).is_some_and(|said| said.contains("whole pass")));
    }

    /// A pass no fire cuts is refused under a top narrower than it:
    /// omnivoice's text (`lanes = 3`, no most stated, 1278 rows a request)
    /// beside ours' 512-token top holds 170 tokens a lane, under main's
    /// 65536-token top 21845 (within its 40960 context); its latents (6730
    /// voxels against main's 6573) gain nothing that loss loses. A voxel
    /// input's lanes are its classes' tokens, no pass of their own.
    #[test]
    fn an_uncut_pass_a_narrower_top_refuses_is_netted() {
        let inputs = [
            GuestInput {
                name: "latents".into(),
                rows: Some(RowCount::Most(1 << 20)),
                lanes: Some(2),
                grid: None,
            },
            GuestInput {
                name: "tokens".into(),
                rows: None,
                lanes: Some(3),
                grid: None,
            },
        ];
        let classes = [class(0, Some(VoxelNeed::PerToken(1, 1)), vec![0])];
        let served = |top: u32, latents: u64, seat| {
            let carries = vec![(0, "latents".to_string(), latents)];
            Served {
                readings: readings(&classes, &carries, &inputs, top, 0, seat),
                lanes: carries,
                ..served()
            }
        };
        // (main's lanes hold no more than its 40960 context)
        let (main, ours) = (served(65536, 6573, Some(40960)), served(512, 6730, None));
        assert_eq!(main.readings[1].1, 65536 / 3);
        assert_eq!(
            ours.readings,
            vec![
                ("`latents`".to_string(), 6730),
                ("`tokens`'s uncut pass".to_string(), 170),
            ]
        );
        let said = worse(&ours, &main, u64::MAX).unwrap_or_default();
        assert!(said.contains("uncut pass") && !said.contains(';'), "{said}");
        // a stated most under the top's share is the pass's longest
        let mut stated = inputs.clone();
        stated[1].rows = Some(RowCount::Most(128));
        let readings = readings(&classes, &[(0, String::new(), 1)], &stated, 512, 0, None);
        assert_eq!(readings[1].1, 128);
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
            grid: None,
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
            lane_carries(&classes, &rows, 512, &inputs, seated, 0)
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
