//! The uniform fit of a voxel load, beside its stated fit: its fire top
//! beside the scratch its packs state ([`voxel_scratch`]), and every voxel
//! class at the one rung of rows `R` they all fit at beside it. A load
//! whose stated fit serves less than that on anything a request can be
//! refused on ([`worse`]), or refuses, is served the uniform fit as it is.
//! It stands while a stated fit can serve a load less than one rung for
//! every class does.

use poem_compiler::{Budgets, CompiledModel};
use poem_exec::feeds::VoxelNeed;
use poem_ir::{GuestInput, RowCount};

use crate::error::Result;

/// The scratch a fire of `compiled` at `budgets`' ceilings asks of the
/// kernel packs over its voxel clips, as the uniform fit counts it: each op's pack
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
    /// pages, in bytes); the uniform fit's, what its plan leaves once the scratch it
    /// lays uncounted is out ([`left_by_uniform`]).
    pub(super) room: u64,
    /// What it seats a lane of each input stating its default size's
    /// voxels ([`floors`]).
    pub(super) floors: Vec<Floor>,
}

/// What a fit seats a lane of an input stating the voxels a lane reads at
/// its program's default size (`GuestInput::default`): a request naming
/// no size is drawn there where the fit seats it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Floor {
    /// The input, by name.
    pub(super) input: String,
    /// Its voxels at the default size, no more than one tile of an input
    /// read a tile a fire.
    pub(super) default: u64,
    /// The least a lane of any class reading it carries ([`lane_carries`]).
    pub(super) seated: u64,
}

/// Each input stating its default ([`Floor`]), or, of a program that `draws`
/// nothing, the most of a clip it takes, at what a fit's classes
/// carry (`carries`, [`lane_carries`] of the same `classes`, in order). The
/// readings' floors are each their own: two readings' fires never run
/// together, so one input's floor is not added to another's.
pub(super) fn floors(
    classes: &[super::VoxelClass],
    carries: &[(usize, String, u64)],
    inputs: &[GuestInput],
    draws: bool,
) -> Vec<Floor> {
    (inputs.iter().enumerate())
        .filter_map(|(id, input)| {
            let heard = || poem_exec::feeds::clip_most(input).filter(|_| !draws);
            let default = u64::from(input.default.or_else(heard)?);
            let default = match input.rows {
                Some(RowCount::Tiled { tile, .. }) => default.min(u64::from(tile)),
                _ => default,
            };
            let seated = (classes.iter().zip(carries))
                .filter(|(class, _)| class.read.contains(&id))
                .map(|(_, &(.., carried))| carried)
                .min()?;
            Some(Floor {
                input: input.name.clone(),
                default,
                seated,
            })
        })
        .collect()
}

/// Which fit seats its program's default size ([`Floor`]), asked before
/// any other rule: a fit seating it goes before one that does not. Where
/// both seat it, or no input states a default, the rules after it
/// choose ([`ByFloor::Either`]); where neither does, the one seating the
/// larger share of it, at its least, with what each misses said.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ByFloor {
    /// Both seat it, or nothing states one.
    Either,
    /// The stated fit alone seats it, or seats more of it (`short`: neither
    /// seats it whole).
    Stated { short: bool },
    /// The uniform fit, as [`ByFloor::Stated`].
    Uniform { short: bool },
}

pub(super) fn by_floor(stated: &[Floor], uniform: &[Floor]) -> ByFloor {
    if stated.is_empty() && uniform.is_empty() {
        return ByFloor::Either;
    }
    let met = |floors: &[Floor]| floors.iter().all(|f| f.seated >= f.default);
    match (met(stated), met(uniform)) {
        (true, true) => ByFloor::Either,
        (true, false) => ByFloor::Stated { short: false },
        (false, true) => ByFloor::Uniform { short: false },
        (false, false) => {
            // (the least share each seats, compared as fractions)
            let least = |floors: &[Floor]| {
                (floors.iter())
                    .map(|f| {
                        (
                            u128::from(f.seated.min(f.default)),
                            u128::from(f.default.max(1)),
                        )
                    })
                    .min_by(|a, b| (a.0 * b.1).cmp(&(b.0 * a.1)))
                    .unwrap_or((1, 1))
            };
            let (s, u) = (least(stated), least(uniform));
            match (s.0 * u.1).cmp(&(u.0 * s.1)) {
                std::cmp::Ordering::Less => ByFloor::Uniform { short: true },
                std::cmp::Ordering::Greater => ByFloor::Stated { short: true },
                std::cmp::Ordering::Equal => ByFloor::Either,
            }
        }
    }
}

/// What a fit misses of its default size, said; `None` where it seats it.
pub(super) fn floor_short(floors: &[Floor]) -> Option<String> {
    let short: Vec<String> = (floors.iter())
        .filter(|f| f.seated < f.default)
        .map(|f| {
            format!(
                "`{}` seats {} voxels a lane, under the {} its program states ({} short)",
                f.input,
                f.seated,
                f.default,
                f.default - f.seated
            )
        })
        .collect();
    (!short.is_empty()).then(|| short.join("; "))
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
/// `lane` tokens (a guided pair's both: a pair's frames beside a top of
/// half the pair's tokens are half its most however many rows its classes
/// hold; a class attending patches is held by nothing else). The lane's
/// request is no larger than its smallest share, said in voxels of its
/// first input (a clip's frames' features beside its samples' sines, one
/// carrying more frames than the other admits gains nothing; a picture's
/// latents beside the patches a top of 128 tokens attends). An input any class stating no need reads, or
/// stating no most, stays apart, as does every reading where a class
/// attending patches reads an input stating no most (`lane` is then 0 and
/// the lane's tokens unbounded: a video's latents). Where no class of the
/// lane attends patches (`lane` 0: every class a lane's), the lane
/// joins by its stated mosts alone, held by no top.
pub(super) fn readings(
    classes: &[super::VoxelClass],
    carries: &[(usize, String, u64)],
    inputs: &[GuestInput],
    top: u32,
    lane: u64,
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
            Some(VoxelNeed::PerLane(most, _)) if most > 0 => {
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
    apart.into_iter().chain(joined).collect()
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

/// The cache room below which the stated fit turns a request away: where
/// a lane counts patch tokens (`lane`, a picture's or a clip's) and its
/// program reads passes whole (a picture's texts), the prompts of every
/// picture one fire carries (`picture` bytes a picture, each lane of a
/// guided pair among them, its passes' lengths summed: each its stated
/// length, else the served context, past which no text encoder's sequence
/// runs); else the uniform plan's sequences at the context (`sequences` bytes: speech,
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
            // (an exact count too bounds a lane: no request is past it)
            if let Some(VoxelNeed::PerLane(whole, _)) = class.need {
                carries = carries.min(whole);
            }
            if let Some(VoxelNeed::PerToken(n, d)) = class.need {
                carries = carries.min(patches * u64::from(n) / u64::from(d.max(1)));
            }
            (class.class, class.input.clone(), carries)
        })
        .collect()
}

/// What the uniform plan seats a lane of each input stating its most, where
/// that is less (`(input, stated, seated)`, as the stated plan states
/// its seats to its drivers, so they refuse a larger request by name with
/// the size that serves): the least any class reading it carries at
/// the uniform fit's `rows` (by class) over its growth, a class attending patches no
/// more than the `top`'s tokens past its prompt's `text` rows. The uniform fit reads a
/// tiled input whole, so its own limit is what its rows hold, a tile no
/// wider. Only downwards: an input the uniform plan carries whole, or stating an exact
/// count, is left as it states; but one stating its makers' largest
/// (`made_for(n)`), which refuses nothing, is stated what the uniform plan carries
/// of it either way, each lane of a pass that is never cut its share of
/// the top beside the pass's other inputs.
pub(super) fn uniform_seated(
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
            let carried = u32::try_from(carried.min(u64::from(u32::MAX)))
                .ok()
                .filter(|&carried| sized || u64::from(carried) < most)?;
            let seated = match stated {
                RowCount::Most(_) | RowCount::Sized { of: None, .. } => RowCount::Most(carried),
                // (a run of a clip read in runs, still a run a pass)
                RowCount::Sized { of: Some(of), .. } => RowCount::Sized {
                    most: carried,
                    of: Some(of),
                },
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

/// The cache room the uniform plan leaves (`claimed`: its fit's, beside the
/// scratch it counts, `counted`), once its fire lays its whole scratch: the
/// load's ledger at the uniform top and rows (`laid`, every slab its kernels
/// ask), so both sides' room is measured beside the same scratch.
pub(super) fn left_by_uniform(claimed: u64, laid: u64, counted: u64) -> u64 {
    claimed.saturating_sub(laid.saturating_sub(counted))
}

/// The room the uniform fit's sequence is seated in: what it leaves with its
/// whole scratch laid (`left`, [`left_by_uniform`]) where the stated fit
/// starts the server (`own_held`, the context it holds, past 0), so a load
/// that can start is not lost to one the pool may be short of; else its
/// claim, the load fitted again where the walk's scratch leaves it short.
pub(super) fn uniform_seated_in(own_held: u32, claimed: u64, left: u64) -> u64 {
    if own_held > 0 { left } else { claimed }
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
/// ([`held_context`]: 0 where the server does not start on it): the stated
/// fit's, or `None` where it refuses the card, and the uniform fit's (in
/// [`uniform_seated_in`]). A fit the server starts on is a
/// candidate, and neither is refused only where neither starts. Of two
/// that start, one holding `prompt` (the longest text a lane of the
/// program reads, or the context where it states none) goes before one
/// that does not, and of two that hold it neither, the longer context;
/// [`worse`] compares two that hold it both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Seats {
    /// Both fits hold the prompt, or both the same context short of it:
    /// [`worse`] compares them.
    Both,
    /// The stated fit, alone starting the server or holding more of the
    /// prompt.
    Stated,
    /// The uniform fit, as [`Seats::Stated`].
    Uniform,
    /// Neither starts the server.
    Neither,
}

pub(super) fn seats(stated: Option<u32>, uniform: u32, prompt: u32) -> Seats {
    let stated = stated.unwrap_or(0);
    match (stated, uniform) {
        (0, 0) => Seats::Neither,
        (_, 0) => Seats::Stated,
        (0, _) => Seats::Uniform,
        _ => match (stated >= prompt, uniform >= prompt) {
            (true, true) => Seats::Both,
            (true, false) => Seats::Stated,
            (false, true) => Seats::Uniform,
            (false, false) if stated > uniform => Seats::Stated,
            (false, false) if uniform > stated => Seats::Uniform,
            (false, false) => Seats::Both,
        },
    }
}

/// The least more of the card, in whole `unit`s and at most `most`, on which
/// a load `starts`: doubled from one unit until it does, then halved back to
/// the unit. `None` where it starts on none tried.
pub(super) fn least_more(
    unit: u64,
    most: u64,
    mut starts: impl FnMut(u64) -> Result<bool>,
) -> Result<Option<u64>> {
    let unit = unit.max(1);
    let most = most / unit;
    let (mut short, mut enough) = (0, 1);
    loop {
        if enough > most {
            return Ok(None);
        }
        if starts(enough * unit)? {
            break;
        }
        short = enough;
        enough = if enough == most {
            most + 1
        } else {
            (enough * 2).min(most)
        };
    }
    while enough - short > 1 {
        let mid = short + (enough - short) / 2;
        if starts(mid * unit)? {
            enough = mid;
        } else {
            short = mid;
        }
    }
    Ok(Some(enough * unit))
}

/// What holds a load refused under `budget`, `more` of the card past it: the
/// one figure its refusal ends on. A shorter context may hold it too, where
/// the operator stated the context (`declared`: the model did, and the fits
/// cut it already).
pub(super) fn holding(budget: Option<u64>, more: Option<u64>, declared: bool) -> String {
    let mib = |bytes: u64| bytes.div_ceil(1 << 20);
    let figure = match (budget, more) {
        (Some(budget), Some(more)) => format!(
            "A budget of {} MiB holds it (`[engine.memory] budget_device`)",
            mib(budget.saturating_add(more))
        ),
        (None, Some(more)) => format!("{} MiB more of the card holds it", mib(more)),
        (_, None) => "No budget on this card holds it".to_owned(),
    };
    if declared {
        figure
    } else {
        format!("{figure}; a shorter context may too")
    }
}

/// The least of a cache room of `bytes` another counts as holding as much:
/// within 2% of it.
pub(super) fn within(bytes: u64) -> u64 {
    bytes - bytes / super::AS_MUCH
}

/// What `stated` serves below `uniform` that a request can be refused on,
/// said with both figures; `None` where it serves no less on any. Each
/// reading's largest request (an inner class's seat lower is no loss where
/// the request it serves is not), the sequences seated at once, the clips
/// a fire carries and the context each count below the uniform fit's. The
/// cache room counts only below what a request could be refused for, and
/// only past the margin [`within`]: the uniform fit's, or `bar`
/// ([`pages_bar`]) where that is less (a few pages fewer on a load whose
/// lanes keep little turn no request away).
pub(super) fn worse(stated: &Served, uniform: &Served, bar: u64) -> Option<String> {
    let mut lower = Vec::new();
    for (reading, admits) in &uniform.readings {
        let own = (stated.readings.iter())
            .find(|(at, _)| at == reading)
            .map_or(0, |(_, admits)| *admits);
        if own < *admits {
            lower.push(format!(
                "reading {reading}'s largest request, {own} voxels against the uniform fit's \
                 {admits}"
            ));
        }
    }
    for (what, own, theirs) in [
        ("sequences seated at once", stated.slots, uniform.slots),
        ("clips a fire carries", stated.clips, uniform.clips),
        ("context", stated.context, uniform.context),
    ] {
        if own < theirs {
            lower.push(format!("{what}, {own} against the uniform fit's {theirs}"));
        }
    }
    if stated.room < within(uniform.room.min(bar)) {
        lower.push(format!(
            "cache room, {} MiB against the uniform fit's {} MiB (the bar, {} MiB)",
            stated.room >> 20,
            uniform.room >> 20,
            bar >> 20
        ));
    }
    (!lower.is_empty()).then(|| lower.join("; "))
}

#[cfg(test)]
mod tests {
    use super::{Served, worse};
    use crate::serve::load::VoxelClass;
    use poem_exec::feeds::VoxelNeed;
    use poem_ir::{GuestInput, RowCount};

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
            floors: Vec::new(),
        }
    }

    /// A video model on a 24 GB card: the uniform plan leaves the pool 2920
    /// MiB, one working set at its stated context takes 2952 MiB of it to
    /// start (its 2870 MiB of rows, in whole chunks backed in map units), so
    /// the uniform plan starts no server; the stated fit leaves 21 chunks of 32 MiB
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
        // (stated: the byte sum, 2870 MiB, would have let the uniform plan pass)
        assert_eq!(held(mib(2920), 256), 0);
        // (declared: cut to the 224 pages 2920 MiB holds, or to the last)
        assert_eq!(held(mib(2920), 1), 224 * 16);
        assert_eq!(held(mib(2952 - 255), 1), 16);
        assert_eq!(held(mib(2952 - 256), 1), 0);
    }

    /// Of two fits that start, one holding the program's prompt goes before
    /// one cut short of it, and of two short of it the longer context: a
    /// fit cut to one page (16 tokens) loses to one holding a 512-token
    /// prompt, either way round. The uniform plan is tested by what its pool
    /// step sees, its claim before the scratch it leaves uncounted: a load
    /// whose stated fit refuses the card is served the uniform plan where
    /// that starts; one whose uniform plan's room past that scratch is 0
    /// and its claim enough is compared as before.
    #[test]
    fn a_fit_cut_short_of_the_prompt_loses_to_one_holding_it() {
        use super::{Seats, left_by_uniform, seats};
        assert_eq!(seats(Some(16), 512, 512), Seats::Uniform);
        assert_eq!(seats(Some(512), 16, 512), Seats::Stated);
        assert_eq!(seats(Some(256), 128, 512), Seats::Stated);
        assert_eq!(seats(Some(128), 128, 512), Seats::Both);
        assert_eq!(seats(Some(4096), 4096, 512), Seats::Both);
        assert_eq!(seats(Some(0), 0, 512), Seats::Neither);
        assert_eq!(seats(None, 16, 512), Seats::Uniform);
        assert_eq!(seats(None, 0, 512), Seats::Neither);
        // (the scratch the uniform plan leaves uncounted takes its whole room)
        assert_eq!(left_by_uniform(4096 << 20, 6000 << 20, 1000 << 20), 0);
        // A picture's edit at u4g64 under 36 GiB took the uniform fit by its
        // claim over a stated fit that started, and its walk's 270 MiB of
        // scratch left the pool short: the claim stands only alone.
        assert_eq!(super::uniform_seated_in(12_800, 8303, 6906), 6906);
        assert_eq!(super::uniform_seated_in(0, 8303, 6906), 8303);
    }

    /// A cache room within 2% of the uniform plan's holds as much: a
    /// transcriber on a 48 GB card, the stated fit's 21868 MiB against
    /// 21908, keeps its plan (a 500 s clip, not the uniform plan's 47.5 s);
    /// a speech model's 20900 against 22024 does not.
    #[test]
    fn a_refused_load_is_told_a_budget_that_holds_it() {
        // VoxCPM2 at 5800 MiB: 886 past the weights, 364 of them one
        // sequence's; the stated fit's narrowest takes 690, and the uniform
        // fit's rows take the room whole, leaving its pool 46 of the 90 it
        // starts on, whatever the card.
        let mib = |n: u64| n << 20;
        let stated = |more: u64| mib(886) + more - mib(364) >= mib(690);
        let widening = |_: u64| mib(46) >= mib(90);
        let more = |starts: &dyn Fn(u64) -> bool| {
            super::least_more(mib(32), mib(40000), |more| Ok(starts(more))).expect("asked")
        };
        let least = more(&|more| stated(more) || widening(more));
        assert!(!stated(mib(44)), "44 MiB more is refused again");
        assert_eq!(least, Some(mib(192)));
        assert_eq!(
            super::holding(Some(mib(5800)), least, true),
            "A budget of 5992 MiB holds it (`[engine.memory] budget_device`)"
        );
        // where the uniform fit's rows are at their most, its pool takes the rest
        let bounded = |more: u64| mib(46) + more >= mib(90);
        assert_eq!(more(&|more| stated(more) || bounded(more)), Some(mib(64)));
        assert_eq!(more(&|_| false), None);
    }

    #[test]
    fn a_cache_room_within_two_percent_holds_as_much() {
        let mib = |n: u64| n << 20;
        let at = |room: u64| Served { room, ..served() };
        assert_eq!(worse(&at(mib(21868)), &at(mib(21908)), u64::MAX), None);
        assert!(worse(&at(mib(20900)), &at(mib(22024)), u64::MAX).is_some());
    }

    /// The uniform fit is taken where the stated fit serves less on any one
    /// thing a request can be refused on, naming it with both figures, and
    /// never where it serves as much or more.
    #[test]
    fn a_fit_serving_less_than_the_uniform_fit_on_any_one_thing_loses_to_it() {
        let uniform = served();
        assert_eq!(worse(&uniform, &uniform, u64::MAX), None);
        let mut more = served();
        more.readings[0].1 *= 2;
        more.slots += 1;
        more.room = 16 << 30;
        assert_eq!(worse(&more, &uniform, u64::MAX), None);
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
            let said = worse(&ours, &uniform, u64::MAX).unwrap_or_default();
            assert!(said.contains(what), "{what}: {said}");
            assert!(!said.contains(';'), "only {what}: {said}");
        }
        // a reading the uniform fit admits that the stated fit does not at all
        let mut ours = served();
        ours.readings.pop();
        assert!(worse(&ours, &uniform, u64::MAX).is_some_and(|said| said.contains("decoded")));
    }

    fn class(class: usize, need: Option<VoxelNeed>, read: Vec<usize>) -> VoxelClass {
        VoxelClass {
            class,
            growth: (2, 1),
            floor: 0,
            need,
            input: format!("in{class}"),
            read,
            readings: vec![0],
        }
    }

    /// A fit seating its program's default size goes before one that does
    /// not, whatever the rules after it say: flux3 on a 24 GB card, its
    /// uniform fit a 38968-token top beside 512 rows a class (its decoder 8
    /// latents a lane, under the 16384 of a 1024x1024 picture), lost to
    /// nothing; a stated fit seating it is taken, and the reverse. Where
    /// neither seats it, the larger least share; where both, or no input
    /// states one, the rules after it.
    #[test]
    fn a_fit_seating_the_default_size_goes_before_one_that_does_not() {
        use super::{ByFloor, Floor, by_floor, floor_short, floors};
        let input = |default, rows| GuestInput {
            name: "latents".into(),
            rows,
            default,
            grid: None,
            behind: false,
        };
        // denoise (classes 0, 1) and decode (class 2), and an edit's encode
        // stating no default
        let inputs = [
            input(Some(16384), None),
            input(Some(16384), Some(RowCount::Most(262144))),
            input(None, Some(RowCount::Most(16777216))),
        ];
        let classes = [
            class(0, Some(VoxelNeed::PerToken(4, 1)), vec![0]),
            class(1, Some(VoxelNeed::PerToken(4, 1)), vec![0]),
            class(2, Some(VoxelNeed::PerLane(262144, None)), vec![1]),
            class(3, Some(VoxelNeed::PerLane(16777216, None)), vec![2]),
        ];
        let at = |carries: [u64; 4]| {
            let lanes: Vec<(usize, String, u64)> =
                (0..4).map(|c| (c, format!("in{c}"), carries[c])).collect();
            floors(&classes, &lanes, &inputs, true)
        };
        let uniform = at([512, 512, 8, 512]);
        assert_eq!(
            uniform,
            vec![
                Floor {
                    input: "latents".into(),
                    default: 16384,
                    seated: 512
                },
                Floor {
                    input: "latents".into(),
                    default: 16384,
                    seated: 8
                },
            ]
        );
        let stated = at([245760, 65536, 23700, 1 << 20]);
        assert_eq!(
            by_floor(&stated, &uniform),
            ByFloor::Stated { short: false }
        );
        assert_eq!(
            by_floor(&uniform, &stated),
            ByFloor::Uniform { short: false }
        );
        assert!(floor_short(&uniform).is_some_and(|said| said.contains("16376 short")));
        assert_eq!(floor_short(&stated), None);
        // both seat it: the rules after it
        assert_eq!(by_floor(&stated, &stated), ByFloor::Either);
        // neither: the larger least share (8933 of 16384 over 8 of it)
        let more = at([245760, 245760, 8933, 1 << 20]);
        assert_eq!(by_floor(&more, &uniform), ByFloor::Stated { short: true });
        assert_eq!(by_floor(&uniform, &more), ByFloor::Uniform { short: true });
        // no input stating a default: the rules after it
        assert_eq!(by_floor(&[], &[]), ByFloor::Either);
        // a tiled input's floor is one tile
        let tiled = [input(
            Some(16384),
            Some(RowCount::Tiled {
                most: 262144,
                tile: 4096,
            }),
        )];
        let one = [class(0, Some(VoxelNeed::PerLane(4096, None)), vec![0])];
        let seated = floors(&one, &[(0, "in0".into(), 4096)], &tiled, true);
        assert_eq!(seated[0].default, 4096);
        assert_eq!(floor_short(&seated), None);
    }

    /// A load served the uniform plan states what that plan seats a lane
    /// of each input, so its driver refuses a larger request by name: a
    /// 2048² picture (16384 latents, `most(65536)`) past the 3656 rows the
    /// uniform plan's class holds failed in the engine. Each bound is the
    /// least its readers carry, a patch class's no more than the top's
    /// tokens; a tiled input the uniform fit reads whole; an input it
    /// carries whole, or exact, keeps what it states.
    #[test]
    fn the_uniform_plan_seats_each_stated_input_at_what_its_rows_carry() {
        let input = |rows| GuestInput {
            name: String::new(),
            rows: Some(rows),
            default: None,
            grid: None,
            behind: false,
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
            grown(0, (1, 1), VoxelNeed::PerLane(65536, None), vec![0]),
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
            grown(3, (1, 1), VoxelNeed::PerLane(512, None), vec![2, 3]),
            grown(4, (1, 1), VoxelNeed::PerLane(4096, None), vec![4]),
        ];
        let seated = super::uniform_seated(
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
        let seated = super::uniform_seated(
            &classes,
            &[65536, 65536, 16384, 1024, 4096],
            512,
            &inputs,
            0,
        );
        assert_eq!(seated[0], (0, inputs[0].rows.unwrap(), RowCount::Most(512)));
    }
}
