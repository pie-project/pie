//! The room a load has on the card: where its host copies lie, the line it
//! states, what the driver holds beside it, the refit of its rungs, and the
//! ledger and footprint of what it holds.

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::experts::HashedTable;

/// Where the weight cache's copy of a streamable weight lies off the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HostCopy {
    /// In the serving file's mapping, to be copied into pool slots before
    /// the first fire (where the pool holds them; `Shell::preseat_weights`).
    Filed,
    /// In the serving file's mapping, a miss read where it lies.
    Mapped,
    /// On the host tier: pinned, a miss read where it lies; or, for a load
    /// told its weights are held, pageable, seated in the pool before any
    /// fire and read by none (`Tier::open`).
    Pinned,
}

/// Where the weights `params` the weight cache takes are kept off the
/// device.
///
/// A load whose weights the runtime holds whole in the pool for its life
/// (`Knobs::weights_held`) leaves them in the model's serving file, where
/// the file holds each as the trace reads it; no fire reads a host copy.
/// A load that streams reads its misses from a copy: the file's mapping
/// where the device faults mapped pages in, else pinned host memory, which
/// is refused where the machine does not have it rather than left to the
/// kernel to kill.
pub(super) fn host_copy(boot: &Boot<'_>, params: &[usize]) -> Result<HostCopy> {
    if params.is_empty() {
        return Ok(HostCopy::Pinned);
    }
    let bytes = crate::weights::laid_bytes(&boot.trace)?;
    // A plane the load lays in another form (its codes requantized, its
    // scales laid in atoms) is not in the file as a slot holds it: where a
    // copy is read, that copy is laid in place at load; a load told its
    // weights are held reads the file as it lies, and lays its slots once
    // filled.
    let laid = match boot.knobs.weights_held {
        true => Vec::new(),
        false => crate::weights::laid_planes(&boot.trace),
    };
    // So is a bank ROCm lays in the matrix core's lane order, codes and
    // exponents (`store::layout::lane_ordered`), where a copy is read: a
    // load told its weights are held reads the file as it lies, and its
    // slots are laid in lane order on the device once filled.
    let lanes: Vec<usize> = params
        .iter()
        .filter(|_| !boot.knobs.weights_held)
        .filter(|&&codes| crate::store::layout::lane_ordered(&boot.trace, codes))
        .flat_map(|&codes| crate::store::layout::packed_planes(&boot.trace, codes))
        .flatten()
        .map(|plane| plane as usize)
        // And an fp8 bank's codes ROCm puts in the FP8 matrix core's order
        // (`store::layout::fp8_ordered`), laid alike: in a copy where one is
        // read, in its slots once filled under a load told its weights are
        // held. Its factors lie as the file holds them.
        .chain(
            params
                .iter()
                .filter(|_| !boot.knobs.weights_held)
                .filter(|&&codes| crate::store::layout::fp8_ordered(&boot.trace, codes))
                .copied(),
        )
        .collect();
    let relaid = |param: usize| {
        lanes.contains(&param)
            || laid
                .iter()
                .any(|laid| laid.codes == param || laid.scales == param)
    };
    let stored = crate::weights::plane_bytes(&boot.trace)?;
    let in_file = !params.iter().any(|&param| relaid(param))
        && crate::checkpoint_serving::Serving::open(boot.checkpoint, &boot.trace, boot.contract)
            .is_some_and(|serving| serving.holds(params, &stored));
    let pinned: u64 = params.iter().map(|&param| bytes[param]).sum();
    if boot.knobs.weights_held {
        if in_file {
            return Ok(HostCopy::Filed);
        }
        tracing::info!(
            "{} MiB of weights the pool will hold are copied to the host at \
             load (pageable, freed once seated): {} does not hold each plane this plan \
             reads, so their slots cannot be filled from the file",
            pinned >> 20,
            boot.checkpoint.display()
        );
    } else if in_file && crate::experts::pageable_access() {
        return Ok(HostCopy::Mapped);
    }
    let have = crate::weights::available_memory();
    if pinned > have {
        let hashed: Vec<&str> = (params.iter().map(|&param| &boot.trace.params[param]))
            .filter(|param| param.placement == poem_ir::ParamPlacement::Host)
            .map(|param| param.name.as_str())
            .collect();
        let tables = match hashed.is_empty() {
            true => String::new(),
            false => format!(" (its hashed tables among them: {})", hashed.join(", ")),
        };
        return Err(Fault::Residency(format!(
            "this load keeps a host copy of the weights its cache takes{tables}, {:.1} GiB, \
             and this machine has {:.1} GiB of memory left for it. {}",
            pinned as f64 / f64::from(1u32 << 30),
            have as f64 / f64::from(1u32 << 30),
            if boot.knobs.weights_held {
                "Its checkpoint does not hold each plane this load reads, so their slots \
                 cannot be filled from it; give the host more memory, or import it."
            } else {
                "Give the device room to hold them all (they are then held on the device \
                 and read from the file), or use a device with pageable memory access \
                 (HMM)."
            }
        )));
    }
    Ok(HostCopy::Pinned)
}

/// The hashed n-gram tables of a load the weight cache does not stream, the
/// widest first, and how many of them the card's room leaves no place for
/// beside the other weights on it.
pub(super) fn tables_off(boot: &Boot<'_>) -> Result<(Vec<HashedTable>, usize)> {
    let mut plan = boot.residency.clone();
    if !boot.knobs.dense_weights() {
        let streamed = crate::store::layout::streamed_rows(&boot.trace);
        plan.host_rows(&boot.trace, &streamed)?;
    }
    let tables = plan.hashed_tables(&boot.trace)?;
    if tables.is_empty() {
        return Ok((tables, 0));
    }
    let bytes: Vec<u64> = tables.iter().map(|table| table.bytes).collect();
    let weights = plan.resident_bytes(&boot.trace)?;
    let off = crate::experts::tables_past(&bytes, weights, device_room(boot)?);
    Ok((tables, off))
}

/// What the card has for this load, as it is now.
fn device_room(boot: &Boot<'_>) -> Result<u64> {
    let ceiling = crate::store::load_ceiling(boot.allowance, false)?;
    let (free, total) = crate::store::device_memory()?;
    Ok(crate::device::elastic::room_under(ceiling, free, total))
}

/// Refuses, before anything is timed or compiled for it, a load whose weights
/// alone pass the room the card has for it now: those that lie there whatever
/// the fit finds, and, of a load told to stream none, those its weight cache
/// would hold. A load refused by what a plan takes beside them is the fit's.
pub(super) fn admit_weights(boot: &Boot<'_>) -> Result<()> {
    crate::device::ctx::bind_thread(boot.ordinal)?;
    let (whole, cached) = weights_down(&boot.trace, &boot.residency, &boot.knobs)?;
    let (free, _) = crate::store::device_memory()?;
    let stays = if boot.knobs.weights_stay { cached } else { 0 };
    crate::store::weights_lie(
        whole + stays,
        device_room(boot)?,
        boot.allowance.budget,
        free,
    )
}

/// The bytes of `trace`'s weights that lie on the device for the load's life,
/// its hashed tables `residency` leaves off it aside, and of those the weight
/// cache holds or streams.
fn weights_down(
    trace: &poem_ir::Trace,
    residency: &crate::experts::Plan,
    knobs: &crate::Knobs,
) -> Result<(u64, u64)> {
    let mut plan = residency.clone();
    let mut cached = 0;
    if !knobs.dense_experts() {
        cached += plan.host_experts(trace, &crate::store::layout::streamed_experts(trace))?;
    }
    if !knobs.dense_weights() {
        cached += plan.host_rows(trace, &crate::store::layout::streamed_rows(trace))?;
    }
    plan.host_hashed(trace)?;
    Ok((plan.resident_bytes(trace)?, cached))
}

/// Refuses the hashed tables `off` that leave the device where main memory
/// has no room for them either.
pub(super) fn admit_tables(boot: &Boot<'_>, off: &[HashedTable]) -> Result<()> {
    if off.is_empty() {
        return Ok(());
    }
    let have = crate::weights::available_memory();
    tables_refusal(&boot.trace, off, device_room(boot)?, have)
        .map_or(Ok(()), |why| Err(Fault::Residency(why)))
}

/// Why main memory, `have` of it left, does not hold the hashed tables `off`
/// that a card with `room` for this load does not either: the widest, and the
/// import that lays it in fewer bytes; `None` where it holds them.
fn tables_refusal(
    trace: &poem_ir::Trace,
    off: &[HashedTable],
    room: u64,
    have: u64,
) -> Option<String> {
    let need: u64 = off.iter().map(|table| table.bytes).sum();
    let widest = off.first().filter(|_| need > have)?;
    let gib = |bytes: u64| bytes as f64 / f64::from(1u32 << 30);
    let param = &trace.params[widest.param];
    let (among, all) = match off.len() {
        1 => (String::new(), String::new()),
        n => (
            format!(
                ", the widest of {n} hashed tables of {:.1} GiB together",
                gib(need)
            ),
            format!(" ({:.1} GiB)", gib(need)),
        ),
    };
    // (every table goes the same way, so the widest stands for its share)
    let share = |of: u64, by: u64| (u128::from(need) * u128::from(of) / u128::from(by)) as u64;
    let most = (u128::from(have) * u128::from(widest.bytes) / u128::from(need)) as u64;
    let smaller = HashedTable::smaller(param, most)
        .map(|(target, bytes)| {
            let whole = share(bytes, widest.bytes);
            format!(
                ". Imported again at `--precision {target}`, {:.1} GiB in all, {}",
                gib(whole),
                match whole <= have {
                    true => "main memory holds",
                    false => "the least an import lays: main memory needs that much",
                }
            )
        })
        .unwrap_or_default();
    Some(format!(
        "the hashed table `{}` takes {:.1} GiB{among}: the card has {:.1} GiB for this load, too \
         little for them{all} beside its other weights, and main memory has {:.1} GiB \
         left{smaller}",
        param.name,
        gib(widest.bytes),
        gib(room),
        gib(have),
    ))
}

/// The load's room as the fit reads it, each byte once: the ceiling the
/// allowance sets, what the card holds now (this process's context and
/// kernel modules, and any other process's, before a weight lands), the
/// weight tier to come and the driver's floor, and what is left live.
pub(super) fn room_line(
    allowance: engine::Allowance,
    ceiling: u64,
    in_use: u64,
    weights: u64,
    live: u64,
) -> String {
    let mib = |bytes: u64| bytes >> 20;
    let held = match allowance.budget {
        // The ceiling is what other holders held at the load's start plus
        // the budget: past that, the card's bytes in use are this load's.
        // What the budget has against it: this process's bytes as the
        // driver attributes them (`device::own::charged`), else what the
        // card holds past the ceiling's others.
        Some(budget) => format!(
            "{} MiB of it this process's context and modules, charged to the {} MiB budget",
            mib(crate::device::own::charged()
                .unwrap_or_else(|| in_use.saturating_sub(ceiling.saturating_sub(budget)))),
            mib(budget)
        ),
        None => "no budget stated".to_owned(),
    };
    format!(
        "the load's room: ceiling {} MiB; the card holds {} MiB before the weights land ({held}); \
         weight tier {} MiB; driver floor {} MiB; {} MiB live past the weights",
        mib(ceiling),
        mib(in_use),
        mib(weights),
        mib(crate::device::elastic::safety_floor_bytes()),
        mib(live),
    )
}

/// `room` less the weights the weight cache takes (the routed banks, and the
/// tables it streams by their rows), where the card holds them beside it:
/// they are not on the device yet, and once seated they are the pool's for
/// the load's life, as a resident bank's bytes are, so no fire's working set
/// is sized into them, nor a sequence's rows. A deployment whose cached
/// weights exceed the room streams them, and its fires are sized in the room
/// as it is.
pub(super) fn held_beside(boot: &Boot<'_>, room: u64) -> Result<u64> {
    Ok(room - beside(boot, room)?.0)
}

/// Whether any weight is the weight cache's to hold or to stream.
pub(super) fn caches(boot: &Boot<'_>) -> bool {
    !boot.residency.cached_experts().is_empty()
        || !(boot.knobs.dense_weights()
            || crate::store::layout::streamed_rows(&boot.trace).is_empty())
}

/// What [`held_beside`] holds out of `room`, and the weights it names, as a
/// refusal of the room left says them: nothing where they exceed it, or where
/// the load is fitted with them streamed.
pub(super) fn beside(boot: &Boot<'_>, room: u64) -> Result<(u64, String)> {
    if boot.residency.streams_cached() {
        return Ok((0, String::new()));
    }
    let bytes = crate::weights::laid_bytes(&boot.trace)?;
    let mut taken = boot.residency.cached_experts().to_vec();
    if !boot.knobs.dense_weights() {
        taken.extend(crate::store::layout::streamed_rows(&boot.trace));
    }
    let cached: u64 = taken
        .iter()
        .map(|&param| bytes[param].next_multiple_of(crate::weights::ALIGN))
        .sum();
    if cached >= room || cached == 0 {
        crate::store::stays(boot.knobs.weights_stay, cached, room)?;
        return Ok((0, String::new()));
    }
    // (the pool seats them in chunks of their own, backed in whole map units:
    // their bytes alone would leave it chunks short of a sequence)
    let window = crate::store::window_of(&boot.trace)?;
    let paging = Paging::of(boot.page_size, boot.context, boot.slots, 1)?;
    let budgets = Budgets {
        tokens: boot.budget.clone(),
        patches: boot.patches.clone(),
        voxels: (boot.voxels.as_ref()).map(|ladder| match ladder.max_voxels {
            0 => ladder.clone().at(ladder.max_clips),
            _ => ladder.clone(),
        }),
    };
    let seated = crate::store::Shapes::of(
        &boot.trace,
        paging.windowed(window, boot.budget.max_tokens),
        &budgets,
        boot.knobs.diagnostics.chunk_bytes,
        boot.residency.cached_experts(),
        !boot.knobs.dense_weights(),
    )?;
    let (_, unit) = super::map_units(boot.ordinal, room)?;
    let cached = (seated.weight_bytes().max(cached)).next_multiple_of(unit.max(1));
    if cached >= room {
        crate::store::stays(boot.knobs.weights_stay, cached, room)?;
        return Ok((0, String::new()));
    }
    let names: Vec<String> = taken
        .iter()
        .filter_map(|&param| boot.trace.params.get(param))
        .map(|param| format!("`{}`", param.name))
        .collect();
    Ok((
        cached,
        format!(
            "; the weight cache seats {} ({} MiB) beside the fires, out of that room",
            names.join(", "),
            cached >> 20
        ),
    ))
}

/// The token and lane budgets fitted to what the card has with the weights
/// resident. What a fire's working set takes at those budgets (the
/// activation arena, the attention workspaces, its sparse indices' scores,
/// the decoded-weight tiles, the guests' programs and the readout indices) is held to half of the card
/// past the weights, the half `bake` sizes the token budget against before
/// the weights are down, and to what leaves one sequence beside it. The
/// tile yields first, held to the widest plane fired at token rows (a plane
/// past it is served by the fused-dequant arm), then the token budget
/// takes the widest rung that fits ([`widest_fitting`]), never under
/// `least` (the fit's floor: the rows the seated inputs' lane fires, a row
/// for each lane, the pass no fire cuts), where the voxel fit seated any;
/// else it halves toward its own floor as a token load's does ([`halved`]); then
/// the lanes halve toward one,
/// and what their cut frees grows the token budget back toward `asked`'s,
/// the budget before `bake` cut it at the asked lanes; `Pools::fit_the_card`
/// still refuses past that. `short`, what its pool lacked of the card at the
/// budgets of the load's last try ([`Shell::stage`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn refit(
    boot: &mut Boot<'_>,
    device: &Context,
    compiled: CompiledModel,
    budgets: Budgets,
    profile: &DeviceProfile,
    paging: Paging,
    table: &crate::run::WeightTable,
    engine: crate::chip::Engine,
    asked: &Budget,
    ceiling: u64,
    banks_beside: bool,
    least: u32,
    short: u64,
    laid: Option<&Laid>,
) -> Result<(CompiledModel, Budgets, Vec<u64>)> {
    let (free, total) = crate::store::device_memory()?;
    let live = crate::device::elastic::room_under(ceiling, free, total);
    let live = if banks_beside {
        held_beside(boot, live)?
    } else {
        live
    };
    let live = live.saturating_sub(short);
    let bodies = if boot.knobs.modes().1.bodies() {
        least_bodies(&compiled)
    } else {
        0
    };
    let facts = kv::probe(&boot.trace)?;
    let window = crate::store::window_of(&boot.trace)?;
    let (asked_lanes, asked_tokens) = (boot.budget.max_lanes, boot.budget.max_tokens);
    let base = boot.budget.clone();
    let budget_at = |lanes: u32, tokens: u32| refit_budget(&base, asked, &engine, (lanes, tokens));
    let budgets_at = |budget: &Budget, patches: &Option<_>| Budgets {
        tokens: budget.clone(),
        patches: patches.clone(),
        voxels: boot.voxels.clone(),
    };
    let tiles_of = |planes: &[DecodedPlanes], scoped: bool| -> Vec<u64> {
        planes
            .iter()
            .map(|plane| {
                if scoped {
                    plane.at_tokens
                } else {
                    plane.widest
                }
            })
            .collect()
    };
    // A windowed cache's fire lays its own rows at the arena's top, past what
    // its lanes' windows hold: the first choice of the top counts them, and
    // so does this.
    let shapes = (window.is_some())
        .then(|| {
            crate::store::Shapes::of(
                &boot.trace,
                paging.windowed(window, asked_tokens),
                &budgets,
                boot.knobs.diagnostics.chunk_bytes,
                if boot.knobs.weight_pin() == super::super::WeightPin::UntabledExperts {
                    &[]
                } else {
                    boot.residency.cached_experts()
                },
                !boot.knobs.dense_weights(),
            )
        })
        .transpose()?;
    let own_rows = |tokens: u32| -> Result<u64> {
        let Some(shapes) = shapes.as_ref() else {
            return Ok(0);
        };
        let paging = paging.windowed(window, tokens);
        Ok(crate::store::pool_tables(&boot.trace, shapes, paging, tokens, live)?.own_rows)
    };
    let working_of = |voxels: &Option<poem_compiler::VoxelLadder>,
                      patches: &Option<poem_compiler::PatchLadder>,
                      (lanes, tokens): (u32, u32),
                      scoped: bool|
     -> Result<u64> {
        let budget = budget_at(lanes, tokens);
        let budgets = Budgets {
            tokens: budget,
            patches: patches.clone(),
            voxels: voxels.clone(),
        };
        let fire = Fire {
            trace: &boot.trace,
            profile,
            facts: &facts,
            device: device.device(),
            toggles: device.toggles(),
            engine: &engine,
            page_size: boot.page_size,
            context: boot.context,
        };
        let takes = fire.takes(&budgets, table_elements(table), scoped)?;
        Ok(takes.saturating_add(own_rows(tokens)?))
    };
    let working_at = |lanes: u32, tokens: u32, scoped: bool| {
        working_of(&boot.voxels, &boot.patches, (lanes, tokens), scoped)
    };
    // A plan laid before this one came short of the card: this one takes less
    // than that one took, by what it lacked, whatever the room says of it.
    let planes = decoded_weight_planes(&boot.trace, &compiled, table_elements(table));
    if let Some(laid) = laid {
        let fire = (laid.lanes, laid.tokens);
        let took = working_of(&laid.voxels, &laid.patches, fire, false)?;
        let most = took.saturating_sub(laid.lacked);
        if working_at(asked_lanes, asked_tokens, false)? > most {
            let from = (asked_lanes.min(laid.lanes), asked_tokens.min(laid.tokens));
            let mut fits = |lanes, tokens| {
                let takes = working_at(lanes, tokens, false)?;
                tracing::info!(
                    "a fire of {tokens} rows and {lanes} lanes takes {}, of the {} MiB it may",
                    match takes {
                        u64::MAX => "no figure: its plan does not compile".to_owned(),
                        takes => format!("{} MiB", takes >> 20),
                    },
                    most >> 20,
                );
                Ok(takes <= most)
            };
            // Its lanes go before the rows of the model's largest still: under
            // them a picture is scaled to the fire, or refused where its model
            // reads one size.
            let still = (boot.trace.facts.picture_rows)
                .filter(|&rows| rows <= from.1)
                .unwrap_or(0);
            let mut under = |least| {
                next_laid(
                    from,
                    Fewest::of(laid.holding, least),
                    laid.halved,
                    &mut fits,
                )
            };
            let mut next = under(least.max(still))?;
            if next.is_none() && still > least {
                next = under(least)?;
            }
            // Neither its rows nor its lanes give it: its pictures' budget may,
            // where the load set it and it holds the weights.
            let given = if next.is_none() && laid.holding && boot.knobs.patches_derived {
                fewer_patches(boot.patches.as_ref(), |ladder| {
                    Ok(working_of(&boot.voxels, &Some(ladder.clone()), from, false)? <= most)
                })?
            } else {
                None
            };
            if let Some(ladder) = given {
                let was = boot.patches.as_ref().map_or(0, |was| was.max_patches);
                let side = f64::from(ladder.max_patches) / f64::from(was.max(1));
                tracing::warn!(
                    "the pictures' budget is {} patches a fire, not {was}, for the {} MiB the \
                     weights lack to be held: a picture of more is scaled to it, the largest to \
                     {:.1}% of its sides",
                    ladder.max_patches,
                    laid.lacked.div_ceil(1 << 20),
                    100.0 * side.sqrt(),
                );
                boot.patches = Some(ladder);
                next = Some(from);
            }
            let Some((lanes, tokens)) = next else {
                return Err(Fault::Card(format!(
                    "the card does not hold this deployment: a fire of {} rows and {} lanes came \
                     {} MiB short of it, and none narrower gives that back; raise \
                     `[engine.memory] budget_device`, or serve a smaller size of the model or a \
                     quantized one",
                    laid.tokens,
                    laid.lanes,
                    laid.lacked.div_ceil(1 << 20)
                )));
            };
            tracing::warn!(
                "fires of {tokens} rows and {lanes} lanes, not {} and {}: they give the pool the \
                 {} MiB it lacked",
                laid.tokens,
                laid.lanes,
                laid.lacked.div_ceil(1 << 20),
            );
            boot.budget = budget_at(lanes, tokens);
            let budgets = budgets_at(&boot.budget, &boot.patches);
            let compiled = poem_compiler::compile_axes(&boot.trace, &budgets, profile)?;
            let planes = decoded_weight_planes(&boot.trace, &compiled, table_elements(table));
            return Ok((compiled, budgets, tiles_of(&planes, false)));
        }
    }
    // What one sequence leaves a fire, and within it the
    // half the cache rows are owed when the floors can still reach it,
    // and what the smallest body of each class takes.
    let room_at = |tokens: u32, owed: bool| -> Result<u64> {
        let sequence =
            crate::store::least_sequence_bytes(&boot.trace, paging.windowed(window, tokens))?;
        let room = live.saturating_sub(sequence);
        Ok(if owed {
            (room.saturating_sub(bodies)).min(live / 100 * u64::from(engine.working_set_percent))
        } else {
            room
        })
    };
    // A load whose inputs the voxel fit seats (`least` past 0) keeps the
    // widest rung that fits, never under the rows a lane of its seats fires
    // ([`widest_fitting`]); any other (a token load, the uniform fit's)
    // halves its top toward the floor and grows it back only where its
    // lanes were cut ([`halved`]).
    let floor = TOKENS_FLOOR.min(asked_tokens);
    let seats_floor = floor.max(least).min(asked_tokens);
    let rungs: Vec<u32> = (budget_at(asked_lanes, asked_tokens).buckets.into_iter())
        .chain([seats_floor, asked_tokens])
        .filter(|&rung| (seats_floor..=asked_tokens).contains(&rung))
        .collect();
    let fit = |owed: bool, scoped: bool, seats: bool| -> Result<Option<(u32, u32)>> {
        let fits = |lanes: u32, tokens: u32| -> Result<bool> {
            Ok(working_at(lanes, tokens, scoped)? <= room_at(tokens, owed)?)
        };
        let on = |rows: u32| crate::api::on_lattice(&engine, asked.max_tokens, rows);
        let tokens = if seats {
            widest_fitting(&rungs, |tokens| fits(asked_lanes, tokens))?
        } else {
            halved(asked_tokens, floor, on, |tokens| fits(asked_lanes, tokens))?
        };
        let room = room_at(tokens, owed)?;
        // At these rows the workspace planned at every lane count already
        // (the loop above), so a refusal here has surfaced.
        let lanes = crate::store::tokens_within(asked_lanes.min(tokens), 1, room, |lanes| {
            working_at(lanes, tokens, scoped).unwrap_or(u64::MAX)
        });
        // A 1024-lane boot of MiniMax-M3.1-Flash mini60 on an H100 cut its fires to
        // 1024 rows at 1024 lanes, then the lanes to 512: one 717-token prompt a fire.
        // Back at 8192 rows: pf64-512 7.05k -> 10.35k tok/s (vLLM 9.03k at 1024
        // sequences), pf1024-512 7.92k -> 10.37k (9.00k), c1024 2.69k -> 2.71k (2.72k).
        // The rows grow back toward the top rung the load chose, never past it:
        // the lattice's top above it is a rung the choice already weighed and
        // passed over, and what the load reserved for (the activation span,
        // the guests' carve) is the chosen top's.
        let tokens = if lanes < asked_lanes {
            if seats {
                widest_fitting(&rungs, |wider| fits(lanes, wider))?
            } else {
                widened(tokens, asked_tokens, on, |wider| fits(lanes, wider))?
            }
        } else {
            tokens
        };
        Ok(fits(lanes, tokens)?.then_some((tokens, lanes)))
    };
    // The tile stays whole while the half can be met with it; only one
    // sequence is worth the fused-dequant arm.
    let fitted = |seats: bool| -> Result<(bool, Option<(u32, u32)>)> {
        Ok(match fit(true, false, seats)? {
            Some(fitted) => (false, Some(fitted)),
            None => (true, fit(false, true, seats)?),
        })
    };
    if working_at(asked_lanes, asked_tokens, false)? <= room_at(asked_tokens, true)? {
        return Ok((compiled, budgets, tiles_of(&planes, false)));
    }
    // (a load whose seats' floor fits nowhere is served as the uniform fit
    // would be, its top halved past what a lane of its seats fires, and
    // says so: it starts where a token load's starts)
    let (scoped, fitted) = match fitted(least > 0)? {
        (_, None) if least > 0 => {
            let halved = fitted(false)?;
            if let (_, Some((tokens, _))) = halved
                && tokens < least
            {
                tracing::warn!(
                    "the fire top is cut to {tokens} rows once the weights are down, under the \
                     {least} a lane of the inputs as seated fires: a request past what {tokens} \
                     rows hold is refused"
                );
            }
            halved
        }
        fitted => fitted,
    };
    if scoped {
        for (stream, plane) in planes.iter().enumerate() {
            if plane.widest > plane.at_tokens {
                tracing::info!(
                    "the decoded-weight tile on stream {stream} is held to {} MiB, \
                     the widest plane fired at token rows, not the {} MiB plane fired at \
                     readout rows: at {asked_lanes} lanes it leaves no room for one sequence on \
                     this card. A plane past the tile is served by the fused-dequant arm.",
                    crate::store::decoded_weight_reserve(plane.at_tokens, 1) >> 20,
                    crate::store::decoded_weight_reserve(plane.widest, 1) >> 20,
                );
            }
        }
    }
    let Some((tokens, lanes)) = fitted else {
        return Ok((compiled, budgets, tiles_of(&planes, true)));
    };
    if (lanes, tokens) == (asked_lanes, asked_tokens) {
        return Ok((compiled, budgets, tiles_of(&planes, scoped)));
    }
    tracing::info!(
        "a fire of {} tokens and {asked_lanes} lanes is served at {tokens} \
         and {lanes}: at the asked budgets a fire's working set (activation arena, attention \
         workspaces, decoded-weight tiles) takes {} MiB of the {} MiB this \
         card has after the weight tier under the load's allowance, past the half the cache \
         rows are owed and what one sequence at the declared context needs.",
        asked_tokens,
        working_at(asked_lanes, asked_tokens, scoped)? >> 20,
        live >> 20,
    );
    boot.budget = budget_at(lanes, tokens);
    let budgets = budgets_at(&boot.budget, &boot.patches);
    let compiled = poem_compiler::compile_axes(&boot.trace, &budgets, profile)?;
    let planes = decoded_weight_planes(&boot.trace, &compiled, table_elements(table));
    Ok((compiled, budgets, tiles_of(&planes, scoped)))
}

/// A plan whose pool, once it was laid, came short: the lanes, rows, voxel rows
/// and patches of its widest fire, the bytes it lacked, and whether it lacked them to
/// hold its weights alone.
#[derive(Debug, Clone)]
pub(super) struct Laid {
    pub(super) lanes: u32,
    pub(super) tokens: u32,
    pub(super) voxels: Option<poem_compiler::VoxelLadder>,
    pub(super) patches: Option<poem_compiler::PatchLadder>,
    /// What the next plan gives back: `short`, and the grain it is seated in.
    pub(super) lacked: u64,
    pub(super) short: u64,
    /// Whether its rows were halved already, for what lies beside the arena.
    pub(super) halved: bool,
    pub(super) holding: bool,
}

/// The fewest lanes and rows a fire is narrowed to.
#[derive(Debug, Clone, Copy)]
pub(super) struct Fewest {
    pub(super) lanes: u32,
    pub(super) rows: u32,
}

impl Fewest {
    /// Of a load that would be refused, one lane; of one that would stream its
    /// weights (`holding`), what serves faster than that. Never under the
    /// `least` rows a lane of its inputs fires.
    pub(super) fn of(holding: bool, least: u32) -> Fewest {
        let (lanes, rows) = if holding { (64, 256) } else { (1, 64) };
        Fewest {
            lanes,
            rows: least.max(rows),
        }
    }
}

/// The widest fire tried under the `lanes` and rows laid that `fits`. Its rows
/// give an eighth at a time, to half; then its lanes halve, every row whole again
/// for each, since no row given frees what goes by the lanes; then, at the `fewest` lanes, its rows go on to the fewest.
/// Stepped down from the top: a plan of few rows may not compile where a wider
/// one does. `None` where none fits.
pub(super) fn narrowed(
    (lanes, tokens): (u32, u32),
    fewest: Fewest,
    mut fits: impl FnMut(u32, u32) -> Result<bool>,
) -> Result<Option<(u32, u32)>> {
    let stepped = |rows: u32, least: u32| (rows - rows.div_ceil(8)).max(least);
    let half = (tokens / 2).max(fewest.rows).min(tokens);
    let mut at = lanes;
    loop {
        // (as laid, it is no candidate; at fewer lanes every row is)
        let mut rows = tokens;
        if at == lanes {
            if rows == half {
                rows = 0;
            } else {
                rows = stepped(rows, half);
            }
        }
        while rows > 0 {
            if fits(at, rows)? {
                return Ok(Some((at, rows)));
            }
            rows = if rows == half { 0 } else { stepped(rows, half) };
        }
        if at <= fewest.lanes {
            break;
        }
        at = (at / 2).max(fewest.lanes);
    }
    let mut rows = half;
    while rows > fewest.rows {
        rows = stepped(rows, fewest.rows);
        if fits(at, rows)? {
            return Ok(Some((at, rows)));
        }
    }
    Ok(None)
}

/// The fire laid after one of `lanes` and `tokens` rows came short: the widest
/// [`narrowed`] one, and where the arena gives nothing for its rows, half of
/// them. A picture's tower may be what fills it, whatever the text's rows; what
/// is laid beside it, the kernels' workspaces and the staged inputs, still goes by
/// them, and only a plan laid says by how much.
pub(super) fn next_laid(
    (lanes, tokens): (u32, u32),
    fewest: Fewest,
    halved: bool,
    fits: impl FnMut(u32, u32) -> Result<bool>,
) -> Result<Option<(u32, u32)>> {
    let half = tokens / 2;
    let halves = !halved && half >= fewest.rows;
    Ok(narrowed((lanes, tokens), fewest, fits)?
        .or_else(|| halves.then_some((lanes.min(half), half))))
}

/// The pictures' budget (`patches`) at the most patches that `fit`, a
/// thirty-second of it given at a time and a quarter at most: a larger picture is
/// scaled to it, and held weights serve every token faster. `None` where a
/// quarter does not hold them.
pub(super) fn fewer_patches(
    patches: Option<&poem_compiler::PatchLadder>,
    mut fit: impl FnMut(&poem_compiler::PatchLadder) -> Result<bool>,
) -> Result<Option<poem_compiler::PatchLadder>> {
    let Some(whole) = patches else {
        return Ok(None);
    };
    for given in 1..=8 {
        let most = whole.max_patches - (whole.max_patches / 32) * given;
        let mut ladder = whole.clone();
        ladder.max_patches = most;
        ladder.buckets.retain(|&rung| rung < most);
        ladder.buckets.push(most);
        ladder.max_images = ladder.max_images.min(most);
        if fit(&ladder)? {
            return Ok(Some(ladder));
        }
    }
    Ok(None)
}

/// The rows a fire over its room is cut to on the token rule: halving on the
/// lattice (`on`, the rung at or below) from `top` toward `floor` while it
/// does not `fit`.
pub(super) fn halved(
    top: u32,
    floor: u32,
    on: impl Fn(u32) -> u32,
    mut fits: impl FnMut(u32) -> Result<bool>,
) -> Result<u32> {
    let mut tokens = top;
    while tokens > floor && !fits(tokens)? {
        tokens = on(tokens / 2).max(floor);
    }
    Ok(tokens)
}

/// The rows a fire whose lanes were cut grows back to: doubling on the
/// lattice (`on`, the rung at or below) while the wider fire `fits`, up to
/// `top`, the rung the load chose and reserved for, and never past it.
pub(super) fn widened(
    tokens: u32,
    top: u32,
    on: impl Fn(u32) -> u32,
    mut fits: impl FnMut(u32) -> Result<bool>,
) -> Result<u32> {
    let mut tokens = tokens;
    while tokens < top {
        let wider = on(tokens.saturating_mul(2).min(top));
        if wider <= tokens || !fits(wider)? {
            break;
        }
        tokens = wider;
    }
    Ok(tokens)
}

/// The budget of a fire of `lanes` and `tokens` rows a load is refitted: `base`
/// at them, over the buckets it `asked`.
pub(super) fn refit_budget(
    base: &Budget,
    asked: &Budget,
    engine: &crate::chip::Engine,
    (lanes, tokens): (u32, u32),
) -> Budget {
    let mut budget = base.clone();
    budget.max_lanes = lanes.min(tokens);
    budget.max_tokens = tokens;
    let mut buckets: Vec<u32> = (asked.buckets.iter().copied())
        .filter(|bucket| *bucket < tokens)
        .collect();
    buckets.push(tokens);
    budget.buckets = crate::api::lattice(
        buckets,
        tokens,
        engine.lattice_steps,
        engine.prefill_lattice_from,
        engine.prefill_lattice_steps,
    );
    budget
}

/// What a fire's working set is counted by, its weights down.
pub(super) struct Fire<'a> {
    pub(super) trace: &'a poem_ir::Trace,
    pub(super) profile: &'a DeviceProfile,
    pub(super) facts: &'a kv::Facts,
    pub(super) device: crate::kernels_cuda::attn::plan::Device,
    pub(super) toggles: crate::kernels_cuda::attn::plan::Toggles,
    pub(super) engine: &'a crate::chip::Engine,
    pub(super) page_size: u32,
    pub(super) context: u32,
}

impl Fire<'_> {
    /// The bytes the widest fire of `budgets` takes, its decoded tiles held to
    /// the planes fired at token rows where `scoped`: past every room where its
    /// plan does not compile, which is said. A workspace the plan refuses fails
    /// the refit by name.
    pub(super) fn takes(
        &self,
        budgets: &Budgets,
        elements: impl Fn(usize) -> Option<u64>,
        scoped: bool,
    ) -> Result<u64> {
        let budget = &budgets.tokens;
        let compiled = match poem_compiler::compile_axes(self.trace, budgets, self.profile) {
            Ok(compiled) => compiled,
            Err(why) => {
                tracing::warn!(
                    "a fire of {} rows and {} lanes is no candidate, whatever room it has: its \
                     plan does not compile: {why}",
                    budget.max_tokens,
                    budget.max_lanes,
                );
                return Ok(u64::MAX);
            }
        };
        let attention = crate::inputs::attention_workspace_bytes(
            budget,
            self.engine.fire_lanes_of(budget.max_lanes),
            self.page_size,
            self.facts,
            &self.device,
            self.toggles,
            &schedule_streams(self.trace, &compiled),
        )?;
        let tiles: Vec<u64> = decoded_weight_planes(self.trace, &compiled, elements)
            .iter()
            .map(|plane| {
                if scoped {
                    plane.at_tokens
                } else {
                    plane.widest
                }
            })
            .collect();
        let takes = refit_working(
            self.trace,
            &compiled,
            budget,
            self.context,
            &tiles,
            attention,
        );
        tracing::debug!(
            rows = budget.max_tokens,
            lanes = budget.max_lanes,
            arena = compiled.arena_bytes(),
            attention,
            ?tiles,
            takes,
            "a fire's working set"
        );
        Ok(takes)
    }
}

/// What the smallest body of each class of `compiled` takes: a launch for
/// every node the class runs ([`crate::record::weighed_at`]).
pub(super) fn least_bodies(compiled: &CompiledModel) -> u64 {
    let runs = |class: usize| {
        let masks = compiled.classes.node_mask.iter();
        masks.filter(|mask| mask.contains(class)).count() as u64
    };
    crate::record::weighed_at((0..compiled.classes.classes.len()).map(runs).sum())
}

/// A fire's working set as the refit sizes it, at `budget`: the arena a load
/// of `compiled` backs, the attention workspace (`attention`, as the device states
/// it), the index scores of a `context`, the decoded tiles (`tiles`, each
/// plane's bytes), the readout's indices (eight bytes a lane and row), and
/// the states a scan walks in copies ([`scan_copies`]).
pub(super) fn refit_working(
    trace: &poem_ir::Trace,
    compiled: &CompiledModel,
    budget: &Budget,
    context: u32,
    tiles: &[u64],
    attention: u64,
) -> u64 {
    let tiles = (tiles.iter())
        .map(|plane| crate::store::decoded_weight_reserve(*plane, 1))
        .fold(0u64, u64::saturating_add);
    compiled
        .arena_bytes()
        .saturating_add(attention)
        .saturating_add(crate::inputs::index_scores_bytes(
            trace,
            budget.max_tokens,
            context,
        ))
        .saturating_add(tiles)
        .saturating_add(super::readout_indices(budget.max_lanes, budget.max_tokens))
        .saturating_add(scan_copies(trace, budget.max_lanes))
}

/// The scratch a prefill of a Kimi delta attention walks its lanes' states
/// in where some may not fold: a copy of one op's state a lane, a slab every
/// such op takes in turn (`attn.ssm_kda_work`). Heads 128 wide scan by
/// chunks and lay none, nor do ROCm's scans.
fn scan_copies(trace: &poem_ir::Trace, max_lanes: u32) -> u64 {
    let states = trace.nodes.iter().filter_map(|node| match &node.op {
        poem_ir::Operation::Ssm(poem_ir::Ssm::Kda {
            heads, head_dim, ..
        }) if *head_dim != 128 => Some(4 * u64::from(*heads) * u64::from(*head_dim).pow(2)),
        _ => None,
    });
    let state = states.max().filter(|_| !cfg!(feature = "rocm"));
    state
        .unwrap_or(0)
        .saturating_mul(u64::from(crate::window::lane_capacity(max_lanes)))
}

/// The widest of `rungs` (the lattice's, from the floor to the rung the
/// load chose and reserved for, never past it) at which a fire `fits`,
/// found by halving the span between the widest that fits and the
/// narrowest that does not: a fire a few MiB over its room keeps a top a
/// rung under the chosen one, not half of it. The narrowest where none
/// fits, which the pool's own fit then refuses by name.
pub(super) fn widest_fitting(
    rungs: &[u32],
    mut fits: impl FnMut(u32) -> Result<bool>,
) -> Result<u32> {
    let mut rungs = rungs.to_vec();
    rungs.sort_unstable();
    rungs.dedup();
    let Some(&narrowest) = rungs.first() else {
        return Ok(0);
    };
    // (`rungs[..held]` fit, `rungs[past..]` do not)
    let (mut held, mut past) = (1, rungs.len());
    while held < past {
        let mid = held + (past - held) / 2;
        if fits(rungs[mid])? {
            held = mid + 1;
        } else {
            past = mid;
        }
    }
    Ok(rungs.get(held - 1).copied().unwrap_or(narrowest))
}

pub(super) fn footprint(shell: &Shell, device_total: u64, free_before: u64) -> Footprint {
    Footprint {
        total: device_total,
        before: device_total.saturating_sub(free_before),
        weights: shell.weights.bytes(),
        arena: shell.arena.bytes(),
        inputs: shell.inputs.bytes(),
        buffers: shell.buffer_bytes(),
        workspaces: (shell.workspace.as_ref()).map_or(0, |workspace| workspace.bytes),
        readout: shell.readout_rows.bytes() as u64,
        experts: shell.expert_staging.bytes(),
        cache_rows: shell.pools.committed_bytes(),
        bodies: shell.cache.body_stats().census.bytes as u64,
    }
}

/// The device's memory as this load holds it ([`engine::memory`]): each
/// owner under its class, over what the device has for this process (all of
/// it but what others held before the load began).
pub(super) fn ledger(shell: &Shell, device_total: u64, free_before: u64) -> engine::memory::Ledger {
    use engine::memory::{Class, Ledger};
    let held = footprint(shell, device_total, free_before);
    let mut ledger = Ledger::new(shell.pools.chunk_bytes(1), device_total);
    ledger.enter(Class::Model, "weights", held.weights);
    let workspaces = shell
        .workspace
        .as_ref()
        .map_or(0, |workspace| workspace.bytes);
    let rs_scratch = shell
        .buffers
        .as_ref()
        .map_or(0, |buffers| buffers.scratch_bytes());
    ledger.enter(Class::Fire, "activation", held.arena);
    ledger.enter(Class::Fire, "workspaces", workspaces);
    ledger.enter(Class::Fire, "rs scratch", rs_scratch);
    if crate::device::elastic::mapped_on_demand() {
        ledger.enter(Class::State, "cache rows", held.cache_rows);
    } else {
        // A flat range is backed whole once allocated: the state's chunks
        // hold the device whether committed or not, and so does the
        // activation's span past the carve, the workspaces and the rs
        // scratch laid in it.
        let span = shell.pools.activation_span_bytes();
        ledger.enter(
            Class::State,
            "cache rows",
            shell.pools.backed_bytes().saturating_sub(span),
        );
        ledger.enter(
            Class::Fire,
            "activation span spare",
            span.saturating_sub(
                held.arena + workspaces + rs_scratch + shell.staged_runs().iter().sum::<u64>(),
            ),
        );
    }
    // Each run staged in the activation's span past the workspaces, under
    // its own name: what a flat range's span spare leaves out is entered.
    let [
        inputs,
        readouts,
        voxels,
        predicates,
        experts,
        arenas,
        scores,
        rings,
    ] = shell.staged_runs();
    for (name, bytes) in [
        ("inputs", inputs),
        ("readout rows", readouts),
        ("voxels", voxels),
        ("predicates", predicates),
        ("staged experts", experts),
        ("lane arenas", arenas),
        ("capture table", scores),
        ("ring runs", rings),
    ] {
        ledger.enter(Class::Fire, name, bytes);
    }
    ledger.enter(Class::Outside, "graph bodies", held.bodies);
    ledger.enter(Class::Outside, "before the load", held.before);
    // Where the allocator's own takes are known, the driver's and its
    // libraries' (streams' queues, code objects) are measured as what the
    // device holds past them, the bodies apart; the audit then states only
    // what this load allocated that no owner entered.
    if let (Some(malloced), Some(free)) = (
        crate::device::held::malloced_since(),
        crate::device::alloc::free_bytes(),
    ) {
        let in_use = device_total.saturating_sub(free);
        let library = crate::device::held::blas_library_since();
        if library > 0 {
            ledger.enter(Class::Outside, "hipBLASLt", library);
        }
        ledger.enter(
            Class::Outside,
            "driver",
            in_use
                .saturating_sub(held.before)
                .saturating_sub(malloced)
                .saturating_sub(held.bodies)
                .saturating_sub(library),
        );
    }
    ledger
}

/// What holds the device when the cache rows come to be declared, in bytes:
/// what was in use before this load began (other processes, and this one's
/// context) and each thing the load has put down since. The elastic budget
/// is what the load's allowance leaves after all of it.
pub(super) struct Footprint {
    pub(super) total: u64,
    pub(super) before: u64,
    pub(super) weights: u64,
    pub(super) arena: u64,
    pub(super) inputs: u64,
    pub(super) buffers: u64,
    /// The scratch slabs a size-only walk asked for, once it has.
    pub(super) workspaces: u64,
    pub(super) readout: u64,
    /// The host-resident experts' staging (`experts::staging`).
    pub(super) experts: u64,
    pub(super) cache_rows: u64,
    pub(super) bodies: u64,
}

impl core::fmt::Display for Footprint {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "the device holds {} bytes, {} of them in use before this load began; this load \
             put down weights {}, activation arena {}, inputs {}, buffered activations {}, \
             kernels' workspaces {}, readout rows {}, staged experts {}, cache rows {}, graph bodies {}",
            self.total,
            self.before,
            self.weights,
            self.arena,
            self.inputs,
            self.buffers,
            self.workspaces,
            self.readout,
            self.experts,
            self.cache_rows,
            self.bodies,
        )
    }
}

/// The bytes an element of each weight of `table` decodes to: two for a
/// split plane read row-major, four for a ternary bank (two bf16 tiles
/// stacked by row, its weights' leading bf16 and the rest of their fp16
/// scale); none for any other row.
pub(super) fn table_elements(table: &crate::run::WeightTable) -> impl Fn(usize) -> Option<u64> {
    |w| match table.0.get(w).and_then(Option::as_ref)? {
        crate::run::WeightRow::Planes {
            repacked: false,
            lanes: false,
            ..
        } => Some(2),
        crate::run::WeightRow::Dense(t) if t.dtype == poem_ir::Dtype::Ptq1_0 => Some(4),
        _ => None,
    }
}

/// What [`table_elements`] can say of `trace`'s weights before any is
/// down, at most: every weight stored in a format other than a float (or
/// the repacked tile, which has kernels of its own) is a split plane, and
/// a ternary bank its four bytes; none that the load decodes whole
/// (`decode_dense`, [`crate::weights::decodes_at_load`]). A row the load
/// lays in a matrix core's order (ROCm's) is counted too, so this is a
/// bound, not the figure.
pub(super) fn stated_elements(
    trace: &poem_ir::Trace,
    decode_dense: bool,
) -> impl Fn(usize) -> Option<u64> {
    move |w| match trace.params.get(w)?.dtype {
        _ if decode_dense && crate::weights::decodes_at_load(trace.params.get(w)?) => None,
        poem_ir::Dtype::F32
        | poem_ir::Dtype::F16
        | poem_ir::Dtype::Bf16
        | poem_ir::Dtype::U4g64tiled => None,
        poem_ir::Dtype::Ptq1_0 => Some(4),
        _ => Some(2),
    }
}

/// The widest plane one stream decodes to bf16 before a dense gemm, and the
/// widest among those fired at token rows: the lm_head is fired at readout
/// rows and is the widest plane of a text model by far.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct DecodedPlanes {
    pub(super) widest: u64,
    pub(super) at_tokens: u64,
}

/// Per stream, the planes the linear and attention nodes launched on it
/// decode to bf16 before a dense gemm, at the `[n, k]` the trace declares,
/// two bytes an element; an embedding gathers from the codes and a repacked
/// plane has its own kernels. A linear's plane is fired at the rows its
/// output lands. Index 0 is the main stream, `n` the `n`th side stream.
/// `element` is the bytes an element of weight `w` decodes to, `None` for
/// one that decodes no tile: [`table_elements`] once the weights are down,
/// [`stated_elements`] before.
pub(super) fn decoded_weight_planes(
    trace: &poem_ir::Trace,
    compiled: &CompiledModel,
    element: impl Fn(usize) -> Option<u64>,
) -> Vec<DecodedPlanes> {
    use poem_ir::Operands;

    let plane_bytes = |id: poem_ir::ValueId| -> Option<u64> {
        let decl = trace.values.get(id.0 as usize)?;
        let poem_ir::Def::Weight(w) = &decl.def else {
            return None;
        };
        let poem_ir::Ty::Tensor { shape, .. } = &decl.ty else {
            return None;
        };
        let element = element(*w as usize)?;
        Some(
            shape
                .iter()
                .map(|dim| match dim {
                    poem_ir::Dim::Const(n) => *n,
                    _ => 1,
                })
                .fold(element, u64::saturating_mul),
        )
    };
    let token_rows = |id: poem_ir::ValueId| -> bool {
        let Some(decl) = trace.values.get(id.0 as usize) else {
            return false;
        };
        let poem_ir::Ty::Tensor { shape, .. } = &decl.ty else {
            return false;
        };
        matches!(
            shape.first(),
            Some(dim) if dim.axis().is_some()
                && !matches!(
                    dim,
                    poem_ir::Dim::Lanes | poem_ir::Dim::LanesPlus(_) | poem_ir::Dim::Readouts
                )
        )
    };
    let mut planes: Vec<DecodedPlanes> =
        vec![DecodedPlanes::default(); compiled.streams.streams.max(1) as usize];
    let mut inputs: Vec<poem_ir::ValueId> = Vec::new();
    let mut outputs: Vec<poem_ir::ValueId> = Vec::new();
    for region in compiled.template() {
        let Some(slot) = planes.get_mut(region.stream as usize) else {
            continue;
        };
        for node in region.nodes.clone() {
            let Some(node) = trace.nodes.get(node as usize) else {
                continue;
            };
            let at_tokens = match &node.op {
                // A low-precision product decodes no bf16 tile.
                #[cfg(not(feature = "rocm"))]
                poem_ir::Operation::Linear(
                    poem_ir::Linear::Matmul {
                        quant: Some(_),
                        logits: false,
                        ..
                    }
                    | poem_ir::Linear::IndexedMatmul {
                        bias: None,
                        quantized: true,
                        quant: Some(_),
                        ..
                    },
                ) => continue,
                // A routed select reads its bank's codes as they are, whatever
                // the arm (the register-dequant and staged kernels, the
                // grouped and per-route ones): it decodes no bf16 tile.
                #[cfg(not(feature = "rocm"))]
                poem_ir::Operation::Linear(
                    poem_ir::Linear::IndexedMatmul {
                        bias: None,
                        quantized: false,
                        quant: None,
                        ..
                    }
                    | poem_ir::Linear::IndexedMatmul {
                        bias: Some(_),
                        quantized: false,
                        quant: None,
                        ..
                    }
                    | poem_ir::Linear::IndexedMatmul {
                        bias: None,
                        quantized: true,
                        quant: None,
                        ..
                    },
                ) => continue,
                poem_ir::Operation::Linear(_) => {
                    outputs.clear();
                    node.op.outputs(&mut outputs);
                    outputs.iter().any(|id| token_rows(*id))
                }
                poem_ir::Operation::Attn(_) | poem_ir::Operation::Ssm(_) => true,
                _ => continue,
            };
            inputs.clear();
            node.op.inputs(&mut inputs);
            for id in &inputs {
                if let Some(bytes) = plane_bytes(*id) {
                    slot.widest = slot.widest.max(bytes);
                    if at_tokens {
                        slot.at_tokens = slot.at_tokens.max(bytes);
                    }
                }
            }
            // On ROCm an fp8b128 projection is one dense e4m3 plane, decoded
            // to bf16 for a prefill's GEMM like a split-plane one; on CUDA
            // without tcgen05 so is its W8A16 product past
            // `w8a16::GEMM_UNTIL` rows.
            #[cfg(feature = "rocm")]
            let decoded = true;
            #[cfg(all(feature = "cuda", not(feature = "rocm")))]
            let decoded = !crate::kernels_cuda::linear::gemm_sm100::supported();
            #[cfg(any(feature = "rocm", feature = "cuda"))]
            if decoded
                && let poem_ir::Operation::Linear(poem_ir::Linear::Matmul {
                    w,
                    scales: Some(_),
                    quant: Some(_),
                    logits: false,
                    ..
                }) = &node.op
                && let Some(poem_ir::Ty::Tensor { shape, .. }) =
                    trace.values.get(w.0 as usize).map(|decl| &decl.ty)
            {
                let bytes = shape
                    .iter()
                    .map(|dim| match dim {
                        poem_ir::Dim::Const(n) => *n,
                        _ => 1,
                    })
                    .fold(2u64, u64::saturating_mul);
                slot.widest = slot.widest.max(bytes);
                if at_tokens {
                    slot.at_tokens = slot.at_tokens.max(bytes);
                }
            }
        }
    }
    planes
}

/// What each pack call a load's ledger ([`voxel_slabs`]) weighs states
/// it asks, by where it is asked ([`Ask`]) and all of it a fire's rows
/// change: its values' rows and the counts it carries. The trace, the call
/// otherwise and the packs are one load's, so a call asked again at the
/// same rows (at another rung, share or top the fit weighs) is answered
/// without its `configure`, nor the call as `configure` reads it built.
#[derive(Default)]
pub(super) struct Asked {
    #[cfg(feature = "device")]
    stated: std::sync::Mutex<Known>,
}

/// The answers so far, of each place asked by its rows.
#[cfg(feature = "device")]
type Known = std::collections::HashMap<
    Ask,
    std::sync::Arc<std::collections::BTreeMap<Vec<u32>, crate::plugins::StatedScratch>>,
>;

/// One fire's asking of [`Asked`]: the answers known as it began, read with
/// no lock, and those it found, handed in together as it ends
/// ([`Asked::keep`]). The rungs of a fit are asked side by side, a call a
/// node, and a lock a call is what they would wait on.
#[cfg(feature = "device")]
struct Asking {
    known: Known,
    found: Vec<(Ask, Vec<u32>, crate::plugins::StatedScratch)>,
}

/// Where the ledger asks a pack call: an op's own (by its node), a paged
/// attention's at a lane bound (its node, the bound, the call's place
/// among that bound's), a cover's realization (the cover, the candidate).
#[cfg(feature = "device")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Ask {
    Node(usize),
    Paged(usize, u32, usize),
    Cover(usize, usize),
}

#[cfg(feature = "device")]
impl Asked {
    fn asking(&self) -> Asking {
        Asking {
            known: (self.stated.lock()).map_or_else(|_| Known::new(), |known| known.clone()),
            found: Vec::new(),
        }
    }

    fn keep(&self, asking: Asking) {
        let Asking { known, found } = asking;
        drop(known);
        if found.is_empty() {
            return;
        }
        if let Ok(mut stated) = self.stated.lock() {
            for (ask, at, answer) in found {
                std::sync::Arc::make_mut(stated.entry(ask).or_default()).insert(at, answer);
            }
        }
    }
}

#[cfg(feature = "device")]
impl Asking {
    /// What `call`, asked at `ask`, states at `rows`: the answer known, or
    /// `state`'s.
    fn stated(
        &mut self,
        ask: Ask,
        call: &poem_ir::BoundCall,
        rows: &dyn Fn(poem_ir::ValueId) -> u32,
        state: impl FnOnce() -> crate::plugins::StatedScratch,
    ) -> crate::plugins::StatedScratch {
        let mut at: Vec<u32> = (call.ins.iter().chain(call.outs.iter()))
            .map(|value| value.map_or(u32::MAX, rows))
            .collect();
        at.extend(call.attrs.iter().filter_map(|attr| match attr {
            poem_ir::BoundAttr::U32(n) => Some(*n),
            _ => None,
        }));
        if let Some(stated) = self.known.get(&ask).and_then(|known| known.get(&at)) {
            return *stated;
        }
        let stated = state();
        self.found.push((ask, at, stated));
        stated
    }
}

/// What of a device its kernels' scratch is sized by: the workspace its
/// products' cuBLASLt takes a stream (`workspace_mb`, MiB), and the walk
/// its gated-delta scans take (`gdn`, [`crate::kernels_cuda::ssm_walk`]),
/// and the run the unfused leg's products are laid at a stream
/// (`anchor_run`, bytes: `gemm::UNFUSED_BYTES`, less only where a stated
/// size would otherwise be lost).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Kernels {
    pub(super) workspace_mb: u32,
    pub(super) anchor_run: u64,
    pub(super) gdn: crate::kernels_cuda::ssm_walk::GdnDevice,
}

/// The scratch a fire of `compiled` at `budgets`' ceilings asks over its
/// voxel clips, by slab name, at the rows the arena carves its values, each
/// name's slabs as many as a fire lays of it: what a size-only walk lays,
/// so the one ledger the voxel fit counts before the walk and the boot
/// holds the walk to ([`walk_past_ledger`]). Of the kernels a dispatch runs
/// itself, each slab it names ([`crate::dispatch::stated_scratch`]), one for
/// each region that asks it or one for each stream its regions run on
/// ([`crate::dispatch::Laid`]), each at the most an op there asks; where it
/// runs products, the slabs they ask one a stream whatever their rows
/// ([`crate::kernels_cuda::linear::gemm::stream_slabs`], cuBLASLt's
/// workspace at `kernels.workspace_mb`); and of the kernel packs, each op's pack
/// call ([`crate::dispatch::pack_call::pack_call`]) as the pack's
/// `configure` states it ([`crate::plugins::LoadedPacks::stated_scratch`]),
/// one slab a stream holding every launch's in turn, so the most one launch
/// asks; each at fires landing at most `snapshots` snapshot rows a lane,
/// each gated-delta scan's planes of the walk `kernels.gdn` takes. Empty
/// where `budgets` seat no voxel axis.
pub(super) fn voxel_ledger(
    trace: &poem_ir::Trace,
    compiled: &CompiledModel,
    budgets: &Budgets,
    packs: &crate::plugins::LoadedPacks,
    kernels: Kernels,
    snapshots: u32,
    asked: &Asked,
) -> std::collections::BTreeMap<&'static str, u64> {
    let mut ledger = std::collections::BTreeMap::new();
    for ((name, _, _), bytes) in
        voxel_slabs(trace, compiled, budgets, packs, kernels, snapshots, asked)
    {
        let total = ledger.entry(name).or_insert(0u64);
        *total = total.saturating_add(bytes);
    }
    ledger
}

/// [`voxel_ledger`]'s slabs each as its take keys it: by name, and by the
/// region (its index) or the stream (its index) that lays it; each slab a
/// kernel runs in pieces of (`gemm::ADAPTIVE`) at what it needs to work.
/// A side stream's slabs (those taken by stream or lane past the main
/// stream) are counted at the widest fire that forks onto it
/// ([`forking_fire`]), not at the ceilings: a fire wider, or one holding
/// voxel or patch rows, runs in order on the main stream. A body recorded
/// at that fire replays its slabs' addresses at fewer live rows, its takes
/// checked only as it was recorded, so a slab laid on a side stream must
/// need no more at fewer rows: each counted here does (the products' run
/// grows with its rows and runs in pieces of what is laid, the products'
/// workspace and the packs' scratch are the most at any rung up to it).
pub(super) fn voxel_slabs(
    trace: &poem_ir::Trace,
    compiled: &CompiledModel,
    budgets: &Budgets,
    packs: &crate::plugins::LoadedPacks,
    kernels: Kernels,
    snapshots: u32,
    asked: &Asked,
) -> std::collections::BTreeMap<(&'static str, crate::dispatch::Laid, u32), u64> {
    if budgets.voxels.is_none() {
        return std::collections::BTreeMap::new();
    }
    let on_side = |&(_, laid, at): &(&'static str, crate::dispatch::Laid, u32)| {
        !matches!(laid, crate::dispatch::Laid::Region) && at != 0
    };
    let mut slabs = slabs_at(trace, compiled, budgets, packs, kernels, snapshots, asked);
    slabs.retain(|key, _| !on_side(key));
    if let Some(side) = forking_fire(compiled, budgets) {
        let forked = slabs_at(trace, compiled, &side, packs, kernels, snapshots, asked);
        // (a kernel whose side-stream slab needs more at fewer rows would be
        // replayed past what is laid: every narrower forking fire's is asked)
        #[cfg(debug_assertions)]
        for rung in side.tokens.buckets.iter().copied() {
            if rung >= side.tokens.max_tokens || !forks_at(compiled, rung) {
                continue;
            }
            let fewer = slabs_at(
                trace,
                compiled,
                &fire_of(&side.tokens, rung),
                packs,
                kernels,
                snapshots,
                asked,
            );
            for (key, bytes) in fewer.into_iter().filter(|(key, _)| on_side(key)) {
                let laid = forked.get(&key).copied().unwrap_or(0);
                debug_assert!(
                    bytes <= laid,
                    "the side-stream slab {key:?} needs {bytes} bytes at {rung} rows, \
                     past the {laid} laid at {} rows",
                    side.tokens.max_tokens
                );
            }
        }
        slabs.extend(forked.into_iter().filter(|(key, _)| on_side(key)));
    }
    slabs
}

/// The budgets of the widest fire that forks onto the side streams, as
/// the walk walks it ([`crate::record::walked_schedules`]): one holding
/// no voxel or patch rows, at the widest bucket of `budgets` a fire of
/// which forks; `None` where none does.
fn forking_fire(compiled: &CompiledModel, budgets: &Budgets) -> Option<Budgets> {
    let tokens = &budgets.tokens;
    let bucket = (std::iter::once(tokens.max_tokens).chain(tokens.buckets.iter().copied()))
        .filter(|&bucket| bucket <= tokens.max_tokens)
        .filter(|&bucket| forks_at(compiled, bucket))
        .max()?;
    Some(fire_of(tokens, bucket))
}

/// Whether the walk walks a fire of `bucket` rows holding no voxel or
/// patch rows forked.
fn forks_at(compiled: &CompiledModel, bucket: u32) -> bool {
    let key = crate::record::BodyKey {
        bucket,
        media: false,
        ..crate::record::BodyKey::default()
    };
    crate::record::walked_schedules(compiled, &key).contains(&true)
}

/// The budgets of a fire of `bucket` rows of `tokens`' ladder.
fn fire_of(tokens: &Budget, bucket: u32) -> Budgets {
    let mut side = tokens.clone();
    side.max_tokens = bucket;
    side.max_lanes = side.max_lanes.min(bucket);
    side.buckets.retain(|&rung| rung <= bucket);
    Budgets::of(side)
}

/// [`voxel_slabs`]'s slabs, every one counted at the fires of `budgets`.
fn slabs_at(
    trace: &poem_ir::Trace,
    compiled: &CompiledModel,
    budgets: &Budgets,
    packs: &crate::plugins::LoadedPacks,
    kernels: Kernels,
    snapshots: u32,
    asked: &Asked,
) -> std::collections::BTreeMap<(&'static str, crate::dispatch::Laid, u32), u64> {
    #[cfg(feature = "device")]
    {
        use crate::dispatch::Laid;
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
        let width = |value: poem_ir::ValueId| {
            trace
                .values
                .get(value.0 as usize)
                .and_then(|decl| decl.ty.row_shape())
                .map_or(0, |(_, width)| u32::try_from(width).unwrap_or(u32::MAX))
        };
        // (as the load holds it: bf16 where its walk lands f32,
        // `narrow::gdn_out_bf16`)
        let dtype = |value: poem_ir::ValueId| held(trace, value);
        let adapter = |value: poem_ir::ValueId| {
            let decl = trace.values.get(value.0 as usize);
            decl.is_some_and(|decl| matches!(decl.def, poem_ir::Def::Bank(_)))
        };
        // A load that buffers its recurrences' rows runs each chunked scan
        // over its fire's extended run, a lane's replayed rows ahead of its
        // own (`store::rs::Buffers::rows_ext`, twice the fire's rows): its
        // planes are laid at those rows.
        let buffers = matches!(crate::store::rs::read(trace, 1), Ok(Some(_)));
        let extended = |value: poem_ir::ValueId| crate::store::rs::Buffers::rows_ext(rows(value));
        let runs_extended = |node: &poem_ir::Node| {
            buffers
                && matches!(
                    node.op,
                    poem_ir::Operation::Ssm(poem_ir::Ssm::GatedDelta { .. })
                )
                && !poem_compiler::regime::is_step_arm(trace, node)
        };
        // Each slab as its take keys it: by name, and by the region or the
        // stream that lays it.
        let mut slabs = std::collections::BTreeMap::<(&'static str, Laid, u32), u64>::new();
        let mut lay = |name, laid, at, bytes: u64| {
            let most = slabs.entry((name, laid, at)).or_insert(0);
            *most = (*most).max(bytes);
        };
        // The streams a slab of one a stream is taken on: the main stream
        // (a fire wider than the side streams run for runs every region on
        // it), and each whose regions run a node `takes`.
        let streams_taking = |takes: &dyn Fn(u32, &poem_ir::Operation) -> bool| {
            let mut streams = std::collections::BTreeSet::from([0u32]);
            for region in &compiled.regions {
                if region.nodes.clone().any(|node| {
                    trace
                        .nodes
                        .get(node as usize)
                        .is_some_and(|n| takes(node, &n.op))
                }) {
                    streams.insert(region.stream);
                }
            }
            streams
        };
        for (at, region) in compiled.regions.iter().enumerate() {
            for node in region.nodes.clone() {
                let Some(node) = trace.nodes.get(node as usize) else {
                    continue;
                };
                let rows: &dyn Fn(poem_ir::ValueId) -> u32 = if runs_extended(node) {
                    &extended
                } else {
                    &rows
                };
                let stated = crate::dispatch::stated_scratch(
                    &node.op,
                    rows,
                    &width,
                    &dtype,
                    &adapter,
                    budgets.tokens.max_lanes,
                    snapshots,
                    kernels.gdn,
                );
                for (name, bytes, laid) in stated {
                    match laid {
                        Laid::Region => {
                            lay(name, laid, u32::try_from(at).unwrap_or(u32::MAX), bytes)
                        }
                        // (a fire wider than the side streams run for, or
                        // a conditional body, runs every region on the main
                        // stream, as lane 0: its slab is laid there too)
                        Laid::Stream | Laid::Shared => {
                            for stream in [0, region.stream] {
                                lay(name, laid, stream, bytes);
                            }
                        }
                    }
                }
            }
        }
        let tokens = poem_compiler::arena::FireRows::ceilings(budgets).tokens;
        for (region, bytes) in crate::dispatch::copy::slabs(trace, compiled, tokens) {
            lay(crate::dispatch::copy::SLAB, Laid::Region, region, bytes);
        }
        // Each product's rows at the ceilings and its columns (its weight's
        // rows, every part of them).
        let shapes: Vec<(u32, u64)> = (trace.nodes.iter())
            .filter_map(|node| match &node.op {
                poem_ir::Operation::Linear(poem_ir::Linear::Matmul { act, y, .. }) => {
                    Some((rows(*act), u64::from(width(*y))))
                }
                _ => None,
            })
            .collect();
        let product_slabs = products(trace)
            .map(|widest| {
                crate::kernels_cuda::linear::gemm::stream_slabs(
                    kernels.workspace_mb,
                    widest,
                    &shapes,
                    kernels.anchor_run,
                )
            })
            .into_iter()
            .flatten();
        let product_streams = streams_taking(&|_, op| matches!(op, poem_ir::Operation::Linear(_)));
        for (name, bytes, laid) in product_slabs {
            for &stream in &product_streams {
                lay(name, laid, stream, bytes);
            }
        }
        // A pack's slabs are one a stream, each the most any launch asks: of
        // every op's pack call, every cover's pack-bound realization and
        // every plain paged attention (prefill or decode), at the ceilings,
        // at each token rung the lattice fires, and at each power of two of
        // rows below them: a class launches over its own rows of a fire, no
        // rung's, and a split's partials are widest at a narrow launch (up
        // to 16 rows of sixteen splits, one split past them).
        let ceilings = poem_compiler::arena::FireRows::ceilings(budgets);
        let widths: std::collections::BTreeSet<u32> = (budgets.tokens.buckets.iter().copied())
            .chain((0..u32::BITS).map(|bit| 1 << bit))
            .filter(|&rows| rows <= budgets.tokens.max_tokens)
            .collect();
        let fires = std::iter::once(ceilings).chain((widths.iter()).map(|&bucket| {
            poem_compiler::arena::FireRows {
                tokens: u64::from(bucket),
                lanes: u64::from(bucket.min(budgets.tokens.max_lanes)),
                ..ceilings
            }
        }));
        let mut stated_packs = Vec::<crate::plugins::StatedScratch>::new();
        for fire in fires {
            let rows = |value: poem_ir::ValueId| {
                carved
                    .get(value.0 as usize)
                    .copied()
                    .flatten()
                    .map_or(0, |rows| u32::try_from(rows.at(fire)).unwrap_or(u32::MAX))
            };
            // A paged attention of one shape at one bucket is asked once:
            // every layer of it asks the same.
            let mut paged = std::collections::BTreeSet::new();
            let mut asking = asked.asking();
            poem::star::pattern::configure_scope(|| {
                for (at, node) in trace.nodes.iter().enumerate() {
                    if let Some(call) = crate::dispatch::pack_call::pack_call(&node.op, &rows) {
                        stated_packs.push(asking.stated(Ask::Node(at), &call, &rows, || {
                            packs.stated_scratch(trace, &call, &rows)
                        }));
                    }
                    if let poem_ir::Operation::Attn(op @ poem_ir::Attn::Paged { q, o, .. }) =
                        &node.op
                        && paged.insert((rows(*o), width(*q), paged_shape(op)))
                    {
                        for lanes in lane_bounds(rows(*o)) {
                            for (k, call) in paged_calls(op, &width, lanes).enumerate() {
                                let ask = Ask::Paged(at, lanes, k);
                                stated_packs.push(asking.stated(ask, &call, &rows, || {
                                    packs.stated_scratch(trace, &call, &rows)
                                }));
                            }
                        }
                    }
                }
                for (c, cover) in trace.covers.iter().enumerate() {
                    for (k, cand) in cover.candidates.iter().enumerate() {
                        let state = || packs.stated_cover_scratch(trace, cand, &rows);
                        stated_packs.push(match cand.call.as_ref() {
                            Some(call) => asking.stated(Ask::Cover(c, k), call, &rows, state),
                            None => state(),
                        });
                    }
                }
            });
            asked.keep(asking);
        }
        let packed = stated_packs.iter().map(|s| s.scratch).max().unwrap_or(0);
        let pool = (stated_packs.iter())
            .map(|s| s.step_plan_pool)
            .max()
            .unwrap_or(0);
        let one = |_: poem_ir::ValueId| 1;
        let pack_streams = streams_taking(&|node, op| {
            crate::dispatch::pack_call::pack_call(op, &one).is_some()
                || matches!(op, poem_ir::Operation::Attn(poem_ir::Attn::Paged { .. }))
                || (trace.covers.iter())
                    .any(|cover| !cover.candidates.is_empty() && cover.span.contains(&node))
        });
        for (name, bytes) in [
            (PACK_SCRATCH, packed),
            (crate::plugins::STEP_PLAN_POOL, pool),
        ] {
            if bytes > 0 {
                for &stream in &pack_streams {
                    lay(name, Laid::Stream, stream, bytes);
                }
            }
        }
        slabs
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = (trace, compiled, budgets, packs, kernels, snapshots, asked);
        std::collections::BTreeMap::new()
    }
}

/// The slabs whose bytes laid (`laid`, every key of a name together)
/// differ from what the fit's ledger counts of them (`slabs`), each with
/// both: empty where every slab is laid at what the fit charged for it.
#[cfg(feature = "device")]
pub(super) fn laid_against_ledger(
    laid: &[(crate::kernels_cuda::jit::SlabKey, usize)],
    slabs: &std::collections::BTreeMap<(&'static str, crate::dispatch::Laid, u32), u64>,
) -> Vec<(&'static str, u64, u64)> {
    let mut by_name = std::collections::BTreeMap::<&'static str, (u64, u64)>::new();
    for (key, bytes) in laid {
        by_name.entry(key.name).or_default().0 += u64::try_from(*bytes).unwrap_or(u64::MAX);
    }
    for (&(name, _, _), &counted) in slabs {
        by_name.entry(name).or_default().1 += counted;
    }
    by_name
        .into_iter()
        .filter(|&(_, (laid, counted))| laid != counted)
        .map(|(name, (laid, counted))| (name, laid, counted))
        .collect()
}

/// A walk's placements (`placed`) raised to the fit's ledger (`slabs`,
/// [`voxel_slabs`]): each slab the walk took laid at the most the ledger
/// counts of it, and each region's slab the ledger counts but no synthetic
/// fire reached laid as well, so a fire the fit admits past the widest the
/// walk fired finds its scratch laid rather than refused unplaced, in a walk
/// that took none too. A slab is one of `arena`'s,
/// keyed as its take keys it (`Ctx::scratch`, `scratch_stream`,
/// `scratch_shared`): a region's by its index; a stream's by its stream,
/// `streams[i]` the handle of stream `i` (the main stream first), or by the
/// lane a shared slab is keyed under.
#[cfg(feature = "device")]
pub(super) fn placed_at_ledger(
    placed: Vec<(crate::kernels_cuda::jit::SlabKey, usize)>,
    slabs: &std::collections::BTreeMap<(&'static str, crate::dispatch::Laid, u32), u64>,
    arena: u32,
    streams: &[usize],
) -> Vec<(crate::kernels_cuda::jit::SlabKey, usize)> {
    use crate::dispatch::Laid;
    use crate::kernels_cuda::jit::SlabKey;
    use crate::kernels_cuda::jit::ctx::{NO_REGION, SHARED_REGION};
    let lanes = SHARED_REGION.saturating_sub(1 << 8);
    let keyed = |key: &SlabKey| -> Option<(Laid, u32)> {
        if key.region == NO_REGION {
            let stream = streams.iter().position(|&handle| handle == key.scope)?;
            Some((Laid::Stream, u32::try_from(stream).ok()?))
        } else if key.region >= lanes && key.region <= SHARED_REGION {
            Some((Laid::Shared, SHARED_REGION - key.region))
        } else {
            Some((Laid::Region, key.region))
        }
    };
    let mut placed = placed;
    for (key, bytes) in &mut placed {
        if let Some((laid, at)) = keyed(key)
            && let Some(&counted) = slabs.get(&(key.name, laid, at))
        {
            let counted = usize::try_from(counted).unwrap_or(usize::MAX);
            // (a slab its kernel runs in pieces of is laid at what the fit
            // counted of it, whatever the walk's fires asked)
            *bytes = if crate::kernels_cuda::linear::gemm::ADAPTIVE.contains(&key.name) {
                counted
            } else {
                (*bytes).max(counted)
            };
        }
    }
    let taken: std::collections::BTreeSet<(&'static str, Laid, u32)> = (placed.iter())
        .filter_map(|(key, _)| keyed(key).map(|(laid, at)| (key.name, laid, at)))
        .collect();
    // A slab the walk never took is keyed as its kernel takes it: by its
    // region, its stream's handle, or its lane, on a stream the load runs.
    let mut added = Vec::new();
    for (&(name, laid, at), &counted) in slabs {
        if counted == 0 || taken.contains(&(name, laid, at)) {
            continue;
        }
        let (region, scope) = match laid {
            Laid::Region => (at, 0),
            Laid::Stream => match streams.get(at as usize) {
                Some(&handle) => (NO_REGION, handle),
                None => continue,
            },
            Laid::Shared if (at as usize) < streams.len() => (SHARED_REGION - at, 0),
            Laid::Shared => continue,
        };
        added.push((
            SlabKey {
                arena,
                name,
                region,
                scope,
            },
            usize::try_from(counted).unwrap_or(usize::MAX),
        ));
    }
    placed.extend(added);
    placed
}

/// The element `trace` holds `value` at (bf16 where it is no plane).
#[cfg_attr(not(feature = "device"), allow(dead_code))]
fn held(trace: &poem_ir::Trace, value: poem_ir::ValueId) -> poem_ir::Dtype {
    match trace.values.get(value.0 as usize).map(|decl| &decl.ty) {
        Some(poem_ir::Ty::Tensor { dtype, .. }) => *dtype,
        _ => poem_ir::Dtype::Bf16,
    }
}

/// The lane counts a launch of `bucket` rows may bound its lanes to, for
/// a load to ask a pack's `configure` at each: a fire's own lanes, a
/// captured body's carve, or a lane a row (`Run::lane_bound`), so any of
/// 1..=`bucket`. A plan's shape turns on its lanes only through the rows a
/// lane holds at most past the others' one each (`bucket - lanes + 1`), at
/// thresholds of a power of two; each count a power of two from either end
/// stands for the run of counts between, the widest of each.
#[cfg(feature = "device")]
fn lane_bounds(bucket: u32) -> std::collections::BTreeSet<u32> {
    let bucket = bucket.max(1);
    let mut lanes = std::collections::BTreeSet::from([1, bucket]);
    let mut p = 1u32;
    while p <= bucket {
        lanes.insert(p);
        lanes.insert(bucket - p + 1);
        if p < bucket {
            lanes.insert(bucket - p);
        }
        p = p.saturating_mul(2);
        if p == u32::MAX {
            break;
        }
    }
    lanes
}

/// What of a paged attention its pack's plan reads past its rows: its
/// heads, head width and mask.
#[cfg(feature = "device")]
fn paged_shape(op: &poem_ir::Attn) -> (u32, u32, bool) {
    match op {
        poem_ir::Attn::Paged {
            head_dim,
            kv_heads,
            mask,
            ..
        } => (*head_dim, *kv_heads, mask.is_some()),
        _ => (0, 0, false),
    }
}

/// The `attn.paged` calls a plain paged attention `op` binds, its prefill
/// and its decode, at `lanes` a fire: its strides equal, as a pool's are
/// (their figure enters no slab a `configure` states).
#[cfg(feature = "device")]
fn paged_calls(
    op: &poem_ir::Attn,
    width: &dyn Fn(poem_ir::ValueId) -> u32,
    lanes: u32,
) -> impl Iterator<Item = poem_ir::BoundCall> {
    let (q, head_dim, kv_heads, masked) = match op {
        poem_ir::Attn::Paged {
            q,
            head_dim,
            kv_heads,
            mask,
            ..
        } => (*q, *head_dim, *kv_heads, mask.is_some()),
        _ => (poem_ir::ValueId(0), 0, 0, false),
    };
    let stride = head_dim.saturating_mul(kv_heads);
    [false, true].into_iter().filter_map(move |is_decode| {
        (head_dim > 0).then_some(())?;
        crate::dispatch::pack_call::paged_call(
            op,
            crate::dispatch::pack_call::Paged {
                q_heads: width(q) / head_dim,
                max_lanes: lanes.max(1),
                k_stride: stride,
                v_stride: stride,
                is_decode,
                hnd_layout: false,
                has_mask: masked,
                chunk_floor_tokens: 0,
            },
        )
    })
}

/// [`voxel_ledger`]'s bytes, all its slabs together.
pub(super) fn voxel_scratch(
    trace: &poem_ir::Trace,
    compiled: &CompiledModel,
    budgets: &Budgets,
    packs: &crate::plugins::LoadedPacks,
    kernels: Kernels,
    snapshots: u32,
    asked: &Asked,
) -> u64 {
    voxel_ledger(trace, compiled, budgets, packs, kernels, snapshots, asked)
        .values()
        .fold(0, |sum, &bytes| sum.saturating_add(bytes))
}

/// The slabs a size-only walk laid (`walked`: by name, every slab of it
/// together) past what the voxel fit's ledger counts of them (`ledger`),
/// each with what the walk laid and what the ledger counted: a voxel load
/// whose walk lays more than its fit counted would hold the card past the
/// room the fit seated its classes in. Empty where the walk is within it.
pub(super) fn walk_past_ledger<'a>(
    walked: &[(&'a str, usize)],
    ledger: &std::collections::BTreeMap<&'static str, u64>,
) -> Vec<(&'a str, u64, u64)> {
    walked
        .iter()
        .filter(|(name, _)| !crate::kernels_cuda::linear::gemm::ADAPTIVE.contains(name))
        .filter_map(|&(name, bytes)| {
            let counted = ledger.get(name).copied().unwrap_or(0);
            let laid = u64::try_from(bytes).unwrap_or(u64::MAX);
            (laid > counted).then_some((name, laid, counted))
        })
        .collect()
}

/// The slabs the voxel fit's ledger counts (`ledger`) that a size-only walk
/// laid less of (`walked`: by name, every slab of it together), each with
/// what the walk laid and what the ledger counted: a fire the fit admits
/// past the walk's own asks more of such a slab than was laid.
pub(super) fn walk_short_of_ledger(
    walked: &[(&'static str, usize)],
    ledger: &std::collections::BTreeMap<&'static str, u64>,
) -> Vec<(&'static str, u64, u64)> {
    ledger
        .iter()
        .filter_map(|(&name, &counted)| {
            let laid = (walked.iter())
                .find(|&&(walked, _)| walked == name)
                .map_or(0, |&(_, bytes)| u64::try_from(bytes).unwrap_or(u64::MAX));
            (laid < counted).then_some((name, laid, counted))
        })
        .collect()
}

/// The widest row of a value `trace` reads or writes, where it runs a
/// product (a `Linear` op): what the slabs its products ask one a stream
/// are as wide as. `None` where it runs none.
fn products(trace: &poem_ir::Trace) -> Option<u64> {
    trace
        .nodes
        .iter()
        .any(|node| matches!(node.op, poem_ir::Operation::Linear(_)))
        .then(|| {
            (trace.values.iter())
                .filter_map(|decl| decl.ty.row_shape().map(|(_, width)| width))
                .max()
                .unwrap_or(0)
        })
}

/// The slab a kernel pack's `configure` lays its scratch in, one a stream
/// ([`crate::plugins::LoadedPacks::stated_scratch`] prices it).
pub(super) const PACK_SCRATCH: &str = "poem.configure.scratch";

/// The slabs [`voxel_scratch`] counts over `trace`, by name: each a
/// dispatch states, the products' stream slabs, and the packs'.
pub(super) fn counted_slabs(trace: &poem_ir::Trace) -> std::collections::BTreeSet<&'static str> {
    use crate::kernels_cuda::ssm_walk::GdnDevice;
    let one = |_: poem_ir::ValueId| 1;
    // (each walk a device may take of a gated-delta scan, its output landed
    // wide: one taking the two-launch scan, one the three launches)
    let walks = [
        GdnDevice {
            fused: true,
            smem_optin: Some(u32::MAX),
            ..GdnDevice::default()
        },
        GdnDevice::default(),
    ];
    trace
        .nodes
        .iter()
        .flat_map(|node| {
            walks.into_iter().flat_map(|gdn| {
                let none = |_| false;
                let named = |dtype: &dyn Fn(poem_ir::ValueId) -> poem_ir::Dtype| {
                    crate::dispatch::stated_scratch(&node.op, &one, &one, dtype, &none, 1, 0, gdn)
                };
                // (and the walks an f32 scan's rows take)
                let mut slabs = named(&|_| poem_ir::Dtype::Bf16);
                slabs.extend(named(&|value| held(trace, value)));
                slabs
            })
        })
        .map(|(name, bytes, _)| (name, bytes))
        .chain(
            products(trace)
                .map(|widest| crate::kernels_cuda::linear::gemm::stream_slabs(0, widest, &[], 0))
                .into_iter()
                .flatten()
                .map(|(name, bytes, _)| (name, bytes)),
        )
        .map(|(name, _)| name)
        .chain([
            PACK_SCRATCH,
            crate::plugins::STEP_PLAN_POOL,
            crate::dispatch::copy::SLAB,
        ])
        .collect()
}

/// Of the slabs laid apart from the ledger (`against`, [`laid_against_ledger`]:
/// name, laid, counted), those the ledger prices: a slab it counts none of
/// is one its walk lays and no stated scratch names (ROCm's
/// `linear.moe_lt_in` and `_out`, `linear.quant.gemm_part`, and
/// `linear.rocblas_workspace`), not a miscount of one it claims.
#[cfg(any(feature = "device", test))]
pub(super) fn priced_miscounts<'a>(against: &[(&'a str, u64, u64)]) -> Vec<(&'a str, u64, u64)> {
    (against.iter())
        .filter(|&&(_, _, counted)| counted > 0)
        .copied()
        .collect()
}

/// The slabs a size-only walk laid (`walked`, by name) that the voxel fit
/// does not count (`counted`): a slab of a voxel load the fit never priced,
/// which would leave the fit past the card. Empty where it counts them all.
pub(super) fn unpriced_slabs<'a>(
    walked: &[(&'a str, usize)],
    counted: &std::collections::BTreeSet<&'static str>,
) -> Vec<&'a str> {
    walked
        .iter()
        .map(|(name, _)| *name)
        .filter(|name| !counted.contains(name))
        .collect()
}

#[cfg(test)]
mod refit_tests {
    use super::widest_fitting;

    /// The refit counts the arena the load lays: under side streams of few rows
    /// alone, the larger of theirs and the one of the fires in order.
    #[test]
    fn a_refit_counts_the_arena_its_load_lays() {
        let bf16 = poem_ir::Dtype::Bf16;
        let trace = poem_compiler::catalog::trace_of(
            "qwen3(size=0p6b)",
            bf16,
            bf16,
            poem_ir::Platform::Cuda,
        );
        let budget = poem_compiler::Budget::new(8, 256);
        let budgets = poem_compiler::Budgets::of(budget.clone());
        let profile = poem_compiler::DeviceProfile::default();
        let mut compiled =
            poem_compiler::compile_axes(&trace, &budgets, &profile).expect("compiles");
        let takes =
            |plan: &super::CompiledModel| super::refit_working(&trace, plan, &budget, 256, &[], 0);
        let (in_order, arena) = (takes(&compiled), compiled.arena.bytes);
        for (streams, more) in [(arena / 2, 0), (arena * 3, arena * 2)] {
            compiled.arena_forked = Some(poem_compiler::ArenaMap {
                bytes: streams,
                ..compiled.arena.clone()
            });
            assert_eq!(takes(&compiled), in_order + more, "{streams} of {arena}");
        }
    }

    /// The first narrower fire that fits is taken, whatever a narrower one yet
    /// does: a plan of few rows that does not compile hides none above it. Where
    /// the lanes are what takes the room they give before the rows are starved,
    /// to one where the load would be refused, and no further than serves faster
    /// than streamed weights where it holds them.
    #[test]
    fn a_plan_short_of_the_card_steps_down_from_its_top() {
        use super::{Fewest, narrowed, next_laid};
        let at = |holding, fits: &dyn Fn(u32, u32) -> bool| {
            let fewest = Fewest::of(holding, 0);
            narrowed((256, 862), fewest, |lanes, rows| Ok(fits(lanes, rows))).unwrap()
        };
        let few = |_: u32, rows: u32| (600..=800).contains(&rows);
        assert_eq!(at(true, &few), Some((256, 754)));
        assert_eq!(at(true, &|_, _| true), Some((256, 754)));
        // What goes by the lanes: half of them and every row, not few rows.
        assert_eq!(at(true, &|lanes, _| lanes <= 128), Some((128, 862)));
        let small = |lanes: u32, rows: u32| lanes * rows <= 64 * 300;
        assert_eq!(at(true, &small), Some((64, 287)));
        assert_eq!(at(true, &|lanes, _| lanes < 64), None);
        assert_eq!(at(false, &|lanes, _| lanes < 2), Some((1, 862)));
        assert_eq!(at(false, &|_, _| false), None);
        let least = Fewest::of(false, 862);
        let never = narrowed((1, 862), least, |_, _| Ok(true)).unwrap();
        assert_eq!(never, None, "no narrower than a lane of its inputs");
        // An arena no row frees is laid again at half of them, to the fewest.
        let stuck =
            |laid, halved| next_laid(laid, Fewest::of(true, 0), halved, |_, _| Ok(false)).unwrap();
        assert_eq!(stuck((256, 862), false), Some((256, 431)));
        assert_eq!(stuck((256, 431), true), None);
        assert_eq!(stuck((64, 300), false), None);
    }

    /// GLM-5.3-Flash's tower takes 61440 bytes a patch of the 32000 its program
    /// asks: 96 MiB are a twentieth of them, a picture a fortieth narrower. No
    /// more than a quarter is given, and none of a load without pictures.
    #[test]
    fn the_pictures_budget_gives_a_little_for_the_weights() {
        use super::fewer_patches;
        const PATCH: u64 = 61_440;
        let mut ladder = poem_compiler::PatchLadder::new(32_000, 64);
        ladder.buckets = vec![256, 16_384, 32_000];
        let gives = |mib: u64| {
            let most = 32_000 * PATCH - (mib << 20);
            fewer_patches(Some(&ladder), |at| {
                Ok(u64::from(at.max_patches) * PATCH <= most)
            })
            .unwrap()
        };
        let given = gives(96).expect("a budget");
        assert_eq!(given.max_patches, 30_000);
        assert_eq!(given.buckets, [256, 16_384, 30_000]);
        assert_eq!(gives(468).map(|at| at.max_patches), Some(24_000));
        assert_eq!(gives(469), None);
        assert_eq!(fewer_patches(None, |_| Ok(true)).unwrap(), None);
    }

    /// Krea-2 (MXFP8) on a 32 GB card: the fire's working set is owed half
    /// of the 9324 MiB past the weights, and 7513 rows at 512 lanes take
    /// 4682 MiB of it, 20 over. A 1024² picture's lane fires 4113 rows, the
    /// floor its seats keep. Halving the top cut it to 3445, under the
    /// seats, and grew none of it back; the widest rung that fits keeps a
    /// top a rung under the chosen one, and never goes under the floor.
    #[test]
    fn a_fire_a_little_over_its_room_keeps_the_widest_top_that_fits() {
        let mib = |n: u64| n << 20;
        let room = mib(9324) / 2;
        let working = |rows: u32| u64::from(rows) * mib(4682) / 7513;
        let rungs = [4113, 4608, 5120, 5632, 6144, 6656, 7168, 7513];
        let top = widest_fitting(&rungs, |rows| Ok(working(rows) <= room)).unwrap();
        assert_eq!(top, 7168);
        assert_eq!(widest_fitting(&rungs, |_| Ok(false)).unwrap(), 4113);
        assert_eq!(widest_fitting(&rungs, |_| Ok(true)).unwrap(), 7513);
        assert_eq!(super::super::seats_floor(7513, 512, 0, 4096, 17), 4113);
        assert_eq!(super::super::seats_floor(7513, 512, 0, 0, 17), 512);
    }

    /// A load the voxel fit seats no input of (a token load, or one the
    /// uniform fit serves) is cut as the uniform fit cuts it: the same figures halve
    /// its top to 3756 and grow none of it back with its lanes uncut, the
    /// start the uniform fit's makes, where a seated load keeps 7168.
    #[test]
    fn a_load_seating_no_input_is_cut_as_a_token_load_is() {
        use super::{halved, widened};
        let mib = |n: u64| n << 20;
        let room = mib(9324) / 2;
        let fits = |rows: u32| Ok(u64::from(rows) * mib(4682) / 7513 <= room);
        let top = halved(7513, 1024, |rows| rows, fits).unwrap();
        assert_eq!(top, 3756);
        assert_eq!(
            widened(top, 7513, |rows| rows, |_| Ok(false)).unwrap(),
            3756
        );
        assert_eq!(
            halved(7513, 1024, |rows| rows, |_| Ok(false)).unwrap(),
            1024
        );
    }
}

#[cfg(test)]
mod weight_tests {
    use super::weights_down;
    use crate::store::weights_lie;

    /// What its header states refuses a load, no device asked and nothing
    /// compiled: a mixture's banks, which may stream, only where it is told to
    /// stream none.
    #[test]
    fn a_header_tells_the_weights_no_fit_moves_off_the_card() {
        // (dense banks: whether packed ones stream is the device's to say)
        let trace = poem_compiler::testing::deployment("qwen3_moe(size=30b_a3b)-bf16-kv-bf16")
            .trace(poem_ir::Platform::Cuda);
        let plan = crate::experts::Plan::default();
        let (whole, cached) =
            weights_down(&trace, &plan, &crate::Knobs::default()).expect("its weights");
        assert!(whole > 0 && cached > whole, "{whole} beside {cached}");
        let free = 4 * (whole + cached);
        let refused = |weights| weights_lie(weights, whole, Some(whole), free).is_err();
        assert!(!refused(whole), "its banks stream");
        assert!(refused(whole + cached), "told to stream none");
    }
}

#[cfg(test)]
mod slab_tests {
    #[cfg(feature = "device")]
    use super::held;
    use super::unpriced_slabs;

    /// Two heads 32 wide keep 8 KiB of state, which a prefill copies for
    /// each lane its table holds; heads 128 wide scan by chunks.
    #[cfg(not(feature = "rocm"))]
    #[test]
    fn a_scan_s_copies_are_counted_where_it_walks_them() {
        use poem_compiler::testing::paired::{CASES, Laid};
        let case = CASES.iter().find(|case| case.name == "kda");
        let (narrow, _) = (case.expect("a case")).trace(poem_ir::Platform::Cuda, Laid::Apart);
        assert_eq!(super::scan_copies(&narrow, 512), 1024 << 13);
        let wide = poem_compiler::catalog::trace_of(
            "glm5_next(size=v5p3_flash,layers=2,vision=false)",
            poem_ir::Dtype::Bf16,
            poem_ir::Dtype::Bf16,
            poem_ir::Platform::Cuda,
        );
        assert_eq!(super::scan_copies(&wide, 512), 0);
    }

    /// A side stream's slabs are priced at the widest fire that forks onto
    /// it, as the walk walks it: no voxel or patch rows, at the widest
    /// bucket within `dag_streams_until` (one past it runs in order), or at
    /// the top where nothing bounds it; none where no fire forks.
    #[test]
    fn a_hashed_table_no_memory_holds_is_refused_with_the_form_that_fits() {
        const GIB: u64 = 1 << 30;
        let trace = poem_compiler::catalog::trace_of(
            "qwen4(size=35b_a3b)",
            poem_ir::Dtype::Bf16,
            poem_ir::Dtype::Bf16,
            poem_ir::Platform::Cuda,
        );
        let plan = crate::experts::Plan::of(&trace, &crate::experts::Attachments::new());
        let tables = plan
            .and_then(|plan| plan.hashed_tables(&trace))
            .expect("sized");
        let said = |have| super::tables_refusal(&trace, &tables, 24 * GIB, have);
        assert_eq!(said(64 * GIB), None, "main memory holds it");
        let why = said(30 * GIB).expect("30 GiB does not hold 38");
        for named in [
            "`ple.table` takes 38.1 GiB",
            "the card has 24.0 GiB",
            "main memory has 30.0 GiB",
            "`--precision u8g64`, 20.3 GiB in all, main memory holds",
        ] {
            assert!(why.contains(named), "{named}: {why}");
        }
        let why = said(8 * GIB).expect("nor does 8 GiB");
        assert!(why.contains("u4g32`, 11.9 GiB in all, the least"), "{why}");
    }

    #[test]
    fn a_side_stream_is_priced_at_the_widest_fire_that_forks_onto_it() {
        let source = poem_compiler::testing::sized_source("hunyuan_video.poem")
            .expect("the miniature's sizes");
        let trace = poem_compiler::catalog::open_spelled(&source, "hunyuan_video(size=mini)")
            .unwrap_or_else(|why| panic!("{}", why.0))
            .trace(
                "hunyuan_video_mini",
                poem::Platform::Cuda,
                &poem::star::Knobs::default(),
            )
            .unwrap_or_else(|why| panic!("{why:#}"));
        let ladder = poem_compiler::VoxelLadder::of(&trace, Some(4096), None, 4)
            .expect("the program reads voxels");
        let mut tokens = poem_compiler::Budget::new(4, 2048);
        tokens.buckets = vec![8, 64, 65, 2048];
        let budgets = poem_compiler::Budgets::of(tokens).with_voxels(ladder);
        let side = |dag_streams: bool, until: u32| {
            let profile = poem_compiler::DeviceProfile {
                dag_streams,
                dag_streams_until: until,
                ..poem_compiler::DeviceProfile::default()
            };
            let compiled =
                poem_compiler::compile_axes(&trace, &budgets, &profile).expect("the plan bakes");
            super::forking_fire(&compiled, &budgets)
        };
        let bounded = side(true, 64).expect("a fire of 64 tokens forks");
        assert_eq!(
            (bounded.tokens.max_tokens, bounded.tokens.buckets.as_slice()),
            (64, [8, 64].as_slice()),
            "the widest within the bound, not the one past it"
        );
        assert!(
            bounded.voxels.is_none() && bounded.patches.is_none(),
            "a fire forking holds no voxel or patch rows"
        );
        let unbounded = side(true, 0).expect("every bucket forks");
        assert_eq!(unbounded.tokens.max_tokens, 2048);
        assert!(unbounded.voxels.is_none());
    }

    /// A debug build holds a slab the ledger prices to its count, and only
    /// those: one no stated scratch names (a ROCm kernel's own) is laid at
    /// the walk's ask and warned of, not a miscount.
    #[test]
    fn only_a_slab_the_ledger_prices_is_held_to_its_count() {
        let against = [
            ("linear.moe_lt_in", 4096, 0),
            ("attn.ragged.schedule", 8192, 4096),
        ];
        assert_eq!(
            super::priced_miscounts(&against),
            vec![("attn.ragged.schedule", 8192, 4096)]
        );
    }

    /// A walk's slabs are laid at the ledger's: a region's slab the walk
    /// took at less, raised; a stream's, by its stream's handle or a shared
    /// slab's lane, raised; a region's slab no synthetic fire reached, laid,
    /// and a stream's on a stream the load runs, keyed as the walk took it
    /// on another; a slab the ledger does not count, as the walk asked.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_walks_slabs_are_laid_at_the_ledgers() {
        use crate::dispatch::Laid;
        use crate::kernels_cuda::jit::SlabKey;
        use crate::kernels_cuda::jit::ctx::{NO_REGION, SHARED_REGION};
        let key = |name, region, scope| SlabKey {
            arena: 7,
            name,
            region,
            scope,
        };
        let slabs = std::collections::BTreeMap::from([
            (("attn.ragged.schedule", Laid::Region, 3), 13328),
            (("attn.ragged.schedule", Laid::Region, 9), 4096),
            (("linear.lt_workspace", Laid::Stream, 0), 1 << 20),
            (("linear.lt_workspace", Laid::Stream, 1), 1 << 20),
            (("linear.anchor_products", Laid::Stream, 5), 1 << 20),
            (("poem.configure.scratch", Laid::Stream, 0), 5000),
            (("poem.configure.scratch", Laid::Stream, 1), 5000),
            (("ssm.gdn_chunk_g", Laid::Shared, 0), 3000),
            (("ssm.gdn_chunk_g", Laid::Shared, 1), 3000),
            (("ssm.gdn_chunk_w", Laid::Shared, 1), 7000),
        ]);
        // (the walk took the scan's g planes on lane 0 at less, and never
        // reached its w planes: a guard it did not take)
        let walked = vec![
            (key("attn.ragged.schedule", 3, 0), 12240),
            (key("linear.lt_workspace", NO_REGION, 0xbeef), 1 << 10),
            (key("poem.configure.scratch", NO_REGION, 0xcafe), 4000),
            (key("ssm.gdn_chunk_g", SHARED_REGION, 0), 1000),
            (key("fallback.copy", 5, 0), 64),
        ];
        let laid = super::placed_at_ledger(walked, &slabs, 7, &[0xcafe, 0xbeef]);
        assert_eq!(
            laid,
            vec![
                (key("attn.ragged.schedule", 3, 0), 13328),
                (key("linear.lt_workspace", NO_REGION, 0xbeef), 1 << 20),
                (key("poem.configure.scratch", NO_REGION, 0xcafe), 5000),
                (key("ssm.gdn_chunk_g", SHARED_REGION, 0), 3000),
                (key("fallback.copy", 5, 0), 64),
                (key("attn.ragged.schedule", 9, 0), 4096),
                (key("linear.lt_workspace", NO_REGION, 0xcafe), 1 << 20),
                (key("poem.configure.scratch", NO_REGION, 0xbeef), 5000),
                (key("ssm.gdn_chunk_g", SHARED_REGION - 1, 0), 3000),
                (key("ssm.gdn_chunk_w", SHARED_REGION - 1, 0), 7000),
            ]
        );
        // every slab the ledger counts on a stream the load runs is laid at it
        let mut named: std::collections::BTreeMap<(&str, Laid, u32), u64> = slabs
            .into_iter()
            .filter(|((_, laid, at), _)| *laid == Laid::Region || *at < 2)
            .collect();
        named.insert(("fallback.copy", Laid::Region, 5), 64);
        assert!(super::laid_against_ledger(&laid, &named).is_empty());
    }

    /// A slab its kernel runs in pieces of is laid at what the fit counted
    /// of it (the run it chose, here the least), not at the most the walk's
    /// fires asked: what is laid is what was counted.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_slab_run_in_pieces_is_laid_at_its_count_not_the_walks_ask() {
        use crate::dispatch::Laid;
        use crate::kernels_cuda::jit::SlabKey;
        use crate::kernels_cuda::jit::ctx::NO_REGION;
        use crate::kernels_cuda::linear::gemm::{ANCHOR_PRODUCTS, ANCHOR_WORKING_BYTES};
        let key = |scope| SlabKey {
            arena: 7,
            name: ANCHOR_PRODUCTS,
            region: NO_REGION,
            scope,
        };
        let slabs = std::collections::BTreeMap::from([(
            (ANCHOR_PRODUCTS, Laid::Stream, 0),
            ANCHOR_WORKING_BYTES,
        )]);
        let laid = super::placed_at_ledger(vec![(key(0xcafe), 256 << 20)], &slabs, 7, &[0xcafe]);
        assert_eq!(laid, vec![(key(0xcafe), 16 << 20)]);
        // (a walk that took no slab leaves it laid all the same)
        let laid = super::placed_at_ledger(Vec::new(), &slabs, 7, &[0xcafe]);
        assert_eq!(laid, vec![(key(0xcafe), 16 << 20)]);
        assert!(super::laid_against_ledger(&laid, &slabs).is_empty());
    }

    /// The deployments past the catalog's plain targets the device tests
    /// sweep: a model whose voxels are a part of it.
    #[cfg(feature = "device")]
    const PARTS: &[&str] = &["haru-audio-bf16-kv-bf16"];

    /// Families the ledger test must seat among every target it sweeps: a
    /// token model, a video model whose causal convolutions keep frame
    /// caches, a speech model's codec beside its gated-delta trunk, a
    /// picture model, a picture model whose text encoder attends paged, a
    /// speech model whose banks route grouped and one beside its flow.
    #[cfg(feature = "device")]
    const LEDGERED: &[&str] = &[
        "qwen3",
        "wan2",
        "haru",
        "sd15",
        "krea2",
        "qwen3_tts",
        "voxcpm2",
    ];

    /// A load buffering its recurrences' rows runs a chunked scan over the
    /// fire's extended run, its lanes' replayed rows ahead of their own:
    /// haru on the L40S (a 38968-token top, 512 lanes) laid its scan's
    /// `u` and `w` planes at 638976000 bytes each, the run's 77936 rows
    /// and a chunk, where the ledger counted the fire's 38968. The ledger
    /// counts what the walk lays, of the walk the card takes: the L40S's
    /// two-launch scan, none of the three launches' planes (its walk laid
    /// none of them), no step's (its widths step fused), no head repeat.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_buffering_loads_scan_is_counted_over_its_extended_run() {
        let packs = crate::plugins::LoadedPacks::stating(&[], l40s());
        let counted = poem_compiler::testing::sweep_over(
            poem_compiler::testing::rows(PARTS),
            poem_ir::Platform::Cuda,
            |row, trace| {
                let mut budgets =
                    poem_compiler::Budgets::of(poem_compiler::Budget::new(512, 38968));
                if let Some(ladder) = poem_compiler::VoxelLadder::of(&trace, Some(4096), None, 512)
                {
                    budgets = budgets.with_voxels(ladder);
                }
                let profile = poem_compiler::DeviceProfile {
                    dag_streams: true,
                    dag_streams_until: 256,
                    ..poem_compiler::DeviceProfile::default()
                };
                let compiled = poem_compiler::compile_axes(&trace, &budgets, &profile)
                    .unwrap_or_else(|why| panic!("{}: {why}", row.name));
                let ledger = super::voxel_ledger(
                    &trace,
                    &compiled,
                    &budgets,
                    &packs,
                    L40S,
                    0,
                    &Default::default(),
                );
                for plane in ["attn.ssm_gdn_chunk_u", "attn.ssm_gdn_chunk_w"] {
                    assert_eq!(
                        ledger.get(plane),
                        Some(&638_976_000),
                        "{}: `{plane}`",
                        row.name
                    );
                }
                for plane in [
                    "attn.ssm_gdn_chunk_qb",
                    "attn.ssm_gdn_chunk_kb",
                    "attn.ssm_gdn_chunk_kt",
                    "attn.ssm_gdn_chunk_vnt",
                    "attn.ssm_gdn_chunk_hct",
                    "attn.ssm_gdn_chunk_repeat",
                    "attn.ssm_gdn_step_qk",
                    "attn.ssm_gdn_step_v",
                    "attn.ssm_gdn_step_gates",
                ] {
                    assert_eq!(ledger.get(plane), None, "{}: `{plane}`", row.name);
                }
            },
        );
        assert_eq!(counted.len(), PARTS.len());
    }

    /// An L40S's gated-delta walks (`profiles/sm89.toml`): the two-launch
    /// scan, a quarter head a block in its 99 KiB, 32 rows at most scanned
    /// in order; no tcgen05.
    #[cfg(feature = "device")]
    const L40S_GDN: crate::kernels_cuda::ssm_walk::GdnDevice =
        crate::kernels_cuda::ssm_walk::GdnDevice {
            tc5: false,
            fused: true,
            smem_optin: Some(99 * 1024),
            scan_until: 32,
            wide: false,
        };

    /// An L40S's kernels, its products' workspace at 8 MiB.
    #[cfg(feature = "device")]
    const L40S: super::Kernels = super::Kernels {
        workspace_mb: 8,
        anchor_run: crate::kernels_cuda::linear::gemm::UNFUSED_BYTES as u64,
        gdn: L40S_GDN,
    };

    /// The card the packs' `configure` states scratch for: an L40S's.
    #[cfg(feature = "device")]
    fn l40s() -> crate::plugins::DeviceMeta {
        crate::plugins::DeviceMeta {
            sm_count: 142,
            sm_arch: 89,
            sm_major: 8,
            sm_minor: 9,
            max_smem: 100 * 1024,
            max_smem_optin: 99 * 1024,
            max_cluster: 1,
            ..Default::default()
        }
    }

    /// A fire just past `compiler.dag_streams_until` runs every region on the
    /// main stream, as lane 0, so a slab its dispatch states one a stream or
    /// one a lane (a causal conv's frame cache, a gated-delta scan's planes)
    /// is taken there whichever stream's regions state it: the ledger counts
    /// every such slab on the main stream too, where the walk lays it.
    #[cfg(feature = "device")]
    #[test]
    fn a_serial_fire_finds_every_stated_stream_slab_on_the_main_stream() {
        use crate::dispatch::Laid;
        let formats = [(poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16)];
        let packs = crate::plugins::LoadedPacks::stating(&[], l40s());
        let until = 64;
        let counted = poem_compiler::testing::sweep_over(
            poem_compiler::testing::targets(&formats)
                .filter(|row| LEDGERED.iter().any(|name| row.name.starts_with(name))),
            poem_ir::Platform::Cuda,
            |row, trace| {
                let mut budgets = poem_compiler::Budgets::of(poem_compiler::Budget::new(4, 2048));
                if let Some(ladder) = poem_compiler::VoxelLadder::of(&trace, Some(4096), None, 4) {
                    budgets = budgets.with_voxels(ladder);
                }
                let profile = poem_compiler::DeviceProfile {
                    dag_streams: true,
                    dag_streams_until: until,
                    ..poem_compiler::DeviceProfile::default()
                };
                let compiled = poem_compiler::compile_axes(&trace, &budgets, &profile)
                    .unwrap_or_else(|why| panic!("{}: {why}", row.name));
                assert!(
                    !crate::record::forks(
                        &compiled,
                        &crate::record::BodyKey {
                            bucket: until + 1,
                            ..Default::default()
                        }
                    ),
                    "{}: a fire past {until} rows runs in order",
                    row.name
                );
                let slabs = super::voxel_slabs(
                    &trace,
                    &compiled,
                    &budgets,
                    &packs,
                    L40S,
                    0,
                    &Default::default(),
                );
                for &(name, laid, at) in slabs.keys() {
                    if laid != Laid::Region {
                        assert!(
                            slabs.contains_key(&(name, laid, 0)),
                            "{}: `{name}`, counted on stream {at}, is not counted on the main \
                             stream",
                            row.name
                        );
                    }
                }
                slabs
                    .keys()
                    .filter(|(_, laid, _)| *laid != Laid::Region)
                    .count()
            },
        );
        // (the voxel families among them count such slabs)
        assert!(
            counted.iter().filter(|&&n| n > 0).count() >= 3,
            "{counted:?}"
        );
    }

    /// The unfused leg's products run in pieces of whatever is laid of
    /// them: the fit counts that slab at the run it is given (the full 256
    /// MiB of its widest product's rows, or the whole product where less;
    /// 16 MiB at the least), and a narrower run counts less.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_slab_run_in_pieces_is_counted_at_its_run() {
        use crate::kernels_cuda::linear::gemm::{ANCHOR_PRODUCTS, ANCHOR_WORKING_BYTES};
        let formats = [(poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16)];
        let packs = crate::plugins::LoadedPacks::stating(&[], l40s());
        let counted = poem_compiler::testing::sweep_over(
            poem_compiler::testing::targets(&formats).filter(|row| row.name.starts_with("flux2")),
            poem_ir::Platform::Cuda,
            |row, trace| {
                let mut budgets = poem_compiler::Budgets::of(poem_compiler::Budget::new(4, 2048));
                if let Some(ladder) = poem_compiler::VoxelLadder::of(&trace, Some(4096), None, 4) {
                    budgets = budgets.with_voxels(ladder);
                }
                let compiled = poem_compiler::compile_axes(
                    &trace,
                    &budgets,
                    &poem_compiler::DeviceProfile::default(),
                )
                .unwrap_or_else(|why| panic!("{}: {why}", row.name));
                let anchors = |anchor_run: u64| -> Vec<u64> {
                    let kernels = super::Kernels { anchor_run, ..L40S };
                    super::voxel_slabs(
                        &trace,
                        &compiled,
                        &budgets,
                        &packs,
                        kernels,
                        0,
                        &Default::default(),
                    )
                    .into_iter()
                    .filter(|((name, ..), _)| *name == ANCHOR_PRODUCTS)
                    .map(|(_, bytes)| bytes)
                    .collect()
                };
                let (most, least) = (anchors(L40S.anchor_run), anchors(ANCHOR_WORKING_BYTES));
                assert!(!least.is_empty(), "{}: no products' slab", row.name);
                for (&most, &least) in most.iter().zip(&least) {
                    // (its rows are far narrower than 8 MiB: a run of them
                    // fills most of the run)
                    assert!(
                        least <= ANCHOR_WORKING_BYTES && least * 2 >= ANCHOR_WORKING_BYTES,
                        "{}: counted {least} bytes, not a working run",
                        row.name
                    );
                    assert!(
                        most > least && most <= L40S.anchor_run,
                        "{}: counted {most} bytes at the full run",
                        row.name
                    );
                }
                least.len()
            },
        );
        assert!(!counted.is_empty());
    }

    /// The pack scratch a voxel load's ledger counts holds the widest plan
    /// any walk of its rungs asks, at any lane count a launch bounds its
    /// lanes to. Krea-2's text encoder (32 query heads over 8 key heads of
    /// 128) on a card of 82 SMs splits its prefill at a narrow rung: the
    /// walk launched it at a 305-row bucket bounded to 256 lanes, a plan of
    /// 70553600 bytes, in a load whose budget names 240 lanes. The ledger
    /// counts at least that.
    #[cfg(feature = "device")]
    #[test]
    fn the_ledger_holds_a_split_prefill_at_any_lane_bound() {
        let specs: Vec<poem_ir::KernelSpec> = crate::specs()
            .iter()
            .filter(|spec| {
                !spec.symbol.starts_with("fused.")
                    && matches!(spec.impl_, poem_ir::KernelImpl::PoemConfigure(_))
            })
            .cloned()
            .collect();
        let card = crate::plugins::DeviceMeta {
            sm_count: 82,
            sm_arch: 120,
            sm_major: 12,
            sm_minor: 0,
            ..l40s()
        };
        let packs = crate::plugins::LoadedPacks::stating(&specs, card);
        let formats = [(poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16)];
        let checked = poem_compiler::testing::sweep_over(
            poem_compiler::testing::targets(&formats).filter(|row| row.name.starts_with("krea2")),
            poem_ir::Platform::Cuda,
            |_, trace| {
                let mut tokens = poem_compiler::Budget::new(240, 305);
                tokens.buckets = vec![256, 280, 305];
                let mut budgets = poem_compiler::Budgets::of(tokens);
                if let Some(ladder) = poem_compiler::VoxelLadder::of(&trace, Some(4096), None, 4) {
                    budgets = budgets.with_voxels(ladder);
                }
                let compiled = poem_compiler::compile_axes(
                    &trace,
                    &budgets,
                    &poem_compiler::DeviceProfile::default(),
                )
                .expect("krea2 compiles");
                // the walk's launch: the encoder's attention at 305 rows, 256 lanes
                let op = (trace.nodes.iter())
                    .find_map(|node| match &node.op {
                        poem_ir::Operation::Attn(op @ poem_ir::Attn::Paged { q, head_dim, .. })
                            if trace.values[q.0 as usize]
                                .ty
                                .row_shape()
                                .is_some_and(|(_, width)| width == 32 * u64::from(*head_dim)) =>
                        {
                            Some(op.clone())
                        }
                        _ => None,
                    })
                    .expect("the text encoder's paged attention");
                let width = |v: poem_ir::ValueId| {
                    (trace.values[v.0 as usize].ty.row_shape())
                        .map_or(0, |(_, width)| u32::try_from(width).unwrap_or(0))
                };
                let walked = super::paged_calls(&op, &width, 256)
                    .map(|call| packs.stated_scratch(&trace, &call, &|_| 305).scratch)
                    .max()
                    .unwrap_or(0);
                let ledger = super::voxel_ledger(
                    &trace,
                    &compiled,
                    &budgets,
                    &packs,
                    L40S,
                    0,
                    &Default::default(),
                );
                (
                    walked,
                    ledger.get(super::PACK_SCRATCH).copied().unwrap_or(0),
                )
            },
        );
        assert_eq!(checked.len(), 1);
        let (walked, counted) = checked[0];
        // (what CUDA's manifest plans; ROCm's asks its own)
        #[cfg(feature = "cuda")]
        assert_eq!(walked, 70_553_600);
        assert!(walked > 0, "the attention's plan asks scratch");
        assert!(
            counted >= walked,
            "the ledger counts {counted}, the walk lays {walked}"
        );
    }

    // The voxel fit charges each family exactly the ledger the boot holds
    // its walk to: the scratch the fit counts is the ledger's bytes, a walk
    // within the ledger passes, and one byte past any of its slabs is
    // refused by that slab's name, but one its kernel runs in pieces of
    // (`gemm::ADAPTIVE`), whose walk lays what it works in, not what the
    // ledger counts. A token model seats no voxels and is
    // charged none; a slab its take keys by stream is counted once a stream,
    // not once a region that asks it.
    #[cfg(feature = "device")]
    #[test]
    fn the_voxel_fit_charges_the_ledger_the_walk_is_held_to() {
        use super::{voxel_ledger, voxel_scratch, walk_past_ledger, walk_short_of_ledger};
        use crate::store::rs::SNAPSHOTS;
        let formats = [(poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16)];
        let specs: Vec<poem_ir::KernelSpec> = crate::specs()
            .iter()
            .filter(|spec| {
                !spec.symbol.starts_with("fused.")
                    && matches!(spec.impl_, poem_ir::KernelImpl::PoemConfigure(_))
            })
            .cloned()
            .collect();
        let packs = crate::plugins::LoadedPacks::stating(&specs, l40s());
        let checked = poem_compiler::testing::sweep_over(
            poem_compiler::testing::targets(&formats).chain(poem_compiler::testing::rows(PARTS)),
            poem_ir::Platform::Cuda,
            |row, trace| {
                let entry = row.name.split('-').next().unwrap_or(&row.name).to_string();
                let mut budgets = poem_compiler::Budgets::of(poem_compiler::Budget::new(4, 2048));
                if let Some(ladder) = poem_compiler::VoxelLadder::of(&trace, Some(4096), None, 4) {
                    budgets = budgets.with_voxels(ladder);
                }
                let compiled = poem_compiler::compile_axes(
                    &trace,
                    &budgets,
                    &poem_compiler::DeviceProfile::default(),
                )
                .map_err(|why| format!("{entry}: {why}"));
                Some(compiled.and_then(|compiled| {
                    let ledger = voxel_ledger(
                        &trace,
                        &compiled,
                        &budgets,
                        &packs,
                        L40S,
                        SNAPSHOTS,
                        &Default::default(),
                    );
                    let scratch = voxel_scratch(
                        &trace,
                        &compiled,
                        &budgets,
                        &packs,
                        L40S,
                        SNAPSHOTS,
                        &Default::default(),
                    );
                    let total: u64 = ledger.values().sum();
                    if scratch != total {
                        return Err(format!(
                            "{entry}: the fit charges {scratch}, its ledger {total}"
                        ));
                    }
                    // A paged text encoder beside the voxels lays its
                    // split partials and step plans in the packs' slabs.
                    let paged = trace.nodes.iter().any(|node| {
                        matches!(
                            node.op,
                            poem_ir::Operation::Attn(poem_ir::Attn::Paged { .. })
                        )
                    });
                    if budgets.voxels.is_some()
                        && paged
                        && [super::PACK_SCRATCH, crate::plugins::STEP_PLAN_POOL]
                            .iter()
                            .any(|slab| ledger.get(slab).is_none_or(|&bytes| bytes == 0))
                    {
                        return Err(format!(
                            "{entry}: its paged attention's pack slabs: {ledger:?}"
                        ));
                    }
                    if budgets.voxels.is_none() {
                        return if ledger.is_empty() {
                            Ok(entry)
                        } else {
                            Err(format!("{entry}: a token model charged {ledger:?}"))
                        };
                    }
                    let walked: Vec<(&str, usize)> = ledger
                        .iter()
                        .map(|(name, bytes)| (*name, usize::try_from(*bytes).unwrap_or(usize::MAX)))
                        .collect();
                    if !walk_past_ledger(&walked, &ledger).is_empty() {
                        return Err(format!("{entry}: a walk of its own ledger is refused"));
                    }
                    for (at, (name, bytes)) in walked.iter().enumerate() {
                        let mut over = walked.clone();
                        over[at] = (name, bytes + 1);
                        let past = walk_past_ledger(&over, &ledger);
                        let refused: &[&str] =
                            if crate::kernels_cuda::linear::gemm::ADAPTIVE.contains(name) {
                                &[]
                            } else {
                                &[*name]
                            };
                        if past
                            .iter()
                            .map(|(name, _, _)| *name)
                            .ne(refused.iter().copied())
                        {
                            return Err(format!(
                                "{entry}: one byte past `{name}` refused as {past:?}"
                            ));
                        }
                        // (and a walk short of a slab names it alone)
                        let mut under = walked.clone();
                        under[at] = (name, bytes.saturating_sub(1));
                        let short = walk_short_of_ledger(&under, &ledger);
                        if *bytes > 0 && short.iter().map(|(name, _, _)| *name).ne([*name]) {
                            return Err(format!(
                                "{entry}: one byte short of `{name}` named as {short:?}"
                            ));
                        }
                    }
                    if !walk_short_of_ledger(&walked, &ledger).is_empty() {
                        return Err(format!("{entry}: a walk of its own ledger is short of it"));
                    }
                    let streams = compiled
                        .regions
                        .iter()
                        .map(|region| region.stream)
                        .collect::<std::collections::BTreeSet<_>>()
                        .len() as u64;
                    let one = |_: poem_ir::ValueId| 1;
                    let cached = trace.nodes.iter().any(|node| {
                        crate::dispatch::stated_scratch(
                            &node.op,
                            &one,
                            &one,
                            &|value| held(&trace, value),
                            &|_| false,
                            1,
                            0,
                            L40S_GDN,
                        )
                        .iter()
                        .any(|(name, _, _)| *name == "conv.conv3d.frame_cache")
                    });
                    let frames = ledger.get("conv.conv3d.frame_cache").copied();
                    match (cached, frames) {
                        (false, None) => Ok(entry),
                        (true, Some(bytes)) if bytes > 0 => {
                            let carved = poem_compiler::arena::value_rows(
                                &trace,
                                &compiled.classes,
                                &compiled.voxel_growth,
                            );
                            let rows = |value: poem_ir::ValueId| {
                                carved
                                    .get(value.0 as usize)
                                    .copied()
                                    .flatten()
                                    .map_or(0, |rows| {
                                        u32::try_from(rows.max(&budgets)).unwrap_or(u32::MAX)
                                    })
                            };
                            let width = |value: poem_ir::ValueId| {
                                trace.values[value.0 as usize]
                                    .ty
                                    .row_shape()
                                    .map_or(0, |(_, width)| {
                                        u32::try_from(width).unwrap_or(u32::MAX)
                                    })
                            };
                            let widest = trace
                                .nodes
                                .iter()
                                .flat_map(|node| {
                                    crate::dispatch::stated_scratch(
                                        &node.op,
                                        &rows,
                                        &width,
                                        &|value| held(&trace, value),
                                        &|_| false,
                                        4,
                                        0,
                                        L40S_GDN,
                                    )
                                })
                                .filter(|(name, _, _)| *name == "conv.conv3d.frame_cache")
                                .map(|(_, bytes, _)| bytes)
                                .max()
                                .unwrap_or(0);
                            if bytes <= widest * streams {
                                Ok(entry)
                            } else {
                                Err(format!(
                                    "{entry}: {bytes} bytes of frame caches, past one of {widest} \
                                     on each of {streams} streams"
                                ))
                            }
                        }
                        (cached, frames) => Err(format!(
                            "{entry}: frame caches stated {cached}, ledgered {frames:?}"
                        )),
                    }
                }))
            },
        );
        let (seated, failed): (Vec<_>, Vec<_>) =
            checked.into_iter().flatten().partition(Result::is_ok);
        assert!(failed.is_empty(), "{failed:?}");
        let seated: std::collections::BTreeSet<String> = seated.into_iter().flatten().collect();
        for family in LEDGERED {
            assert!(seated.contains(*family), "{family}: not seated, {seated:?}");
        }
    }

    #[test]
    fn a_slab_the_voxel_fit_does_not_count_is_named() {
        let counted = ["conv.conv3d.frame_cache"].into_iter().collect();
        let walked = [("conv.conv3d.frame_cache", 1), ("conv.unstated", 2)];
        assert_eq!(unpriced_slabs(&walked, &counted), ["conv.unstated"]);
        assert!(unpriced_slabs(&walked[..1], &counted).is_empty());
    }

    /// The decode classes an L40S seated past `conv.upsample`'s guard under
    /// the one-stream rule, by the program's stem: `(stem, class, its
    /// widest value's rows)`, each failing its walk there.
    #[cfg(feature = "device")]
    const CARD: &[(&str, usize, u32)] = &[
        ("sd15", 4, 11_568_614),
        ("sdxl", 5, 14_151_656),
        ("z_image", 6, 9_101_802),
    ];

    /// Lanes a card has served in one fire, past what any value's elements
    /// fit in 32 bits: `(stem, input, voxels)` (kokoro's 56.7 s of `sines`
    /// at 24 kHz, and 28.8 s).
    #[cfg(feature = "device")]
    const SERVED: &[(&str, &str, u64)] =
        &[("kokoro", "sines", 1_360_800), ("kokoro", "sines", 691_800)];

    /// Programs whose every stated lane its kernels take whole: speech, and
    /// the transcribers' long recordings.
    #[cfg(feature = "device")]
    const WHOLE: &[&str] = &[
        "kokoro",
        "parakeet",
        "nemotron_asr",
        "qwen3_asr",
        "qwen3_tts",
        "chatterbox",
        "stable_audio",
    ];

    /// A class is bounded by what its kernels decline (`class_bounds`),
    /// whatever its program states: seated at its bound beside every other
    /// class at theirs, no op of any catalog voxel program binds a pack its
    /// `configure` declines. At the rows the L40S gave sd15's, sdxl's and
    /// z_image's decodes ([`CARD`]) `conv.upsample` declines, and each is
    /// bounded below them; the lanes a card has served ([`SERVED`]) and
    /// every lane speech and the transcribers state ([`WHOLE`]) sit within.
    #[cfg(feature = "device")]
    #[test]
    fn a_class_is_bounded_by_what_its_kernels_decline() {
        let specs: Vec<poem_ir::KernelSpec> = crate::specs()
            .iter()
            .filter(|spec| {
                !spec.symbol.starts_with("fused.")
                    && matches!(spec.impl_, poem_ir::KernelImpl::PoemConfigure(_))
            })
            .cloned()
            .collect();
        let packs = crate::plugins::LoadedPacks::stating(&specs, l40s());
        let formats = [(poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16)];
        let checked = poem_compiler::testing::sweep_over(
            poem_compiler::testing::targets(&formats).chain(poem_compiler::testing::rows(PARTS)),
            poem_ir::Platform::Cuda,
            |row, trace| {
                let ladder = poem_compiler::VoxelLadder::of(&trace, Some(4096), None, 4)?;
                let entry = row.name.split('-').next().unwrap_or(&row.name).to_string();
                let stem = entry.split('(').next().unwrap_or(&entry).to_string();
                let tokens = 2048;
                let budget = poem_compiler::Budgets::of(poem_compiler::Budget::new(4, tokens));
                let profile = poem_compiler::DeviceProfile::default();
                let compile = |budgets: &poem_compiler::Budgets| {
                    poem_compiler::compile_axes(&trace, budgets, &profile)
                        .map_err(|why| format!("{entry}: {why}"))
                };
                // (the packs an op of the fire binds, declined at its rows)
                let declined = |budgets: &poem_compiler::Budgets| -> Result<Vec<String>, String> {
                    let compiled = compile(budgets)?;
                    let carved = poem_compiler::arena::value_rows(
                        &trace,
                        &compiled.classes,
                        &compiled.voxel_growth,
                    );
                    let rows = |value: poem_ir::ValueId| {
                        (carved.get(value.0 as usize).copied().flatten()).map_or(0, |rows| {
                            u32::try_from(rows.max(budgets)).unwrap_or(u32::MAX)
                        })
                    };
                    Ok(poem::star::pattern::configure_scope(|| {
                        (trace.nodes.iter())
                            .filter_map(|node| {
                                crate::dispatch::pack_call::pack_call(&node.op, &rows)
                            })
                            .filter(|call| packs.has_primitive(&call.symbol))
                            .filter(|call| !packs.stated_scratch(&trace, call, &rows).taken)
                            .map(|call| call.symbol)
                            .collect()
                    }))
                };
                Some((|| {
                    let budgets = budget.clone().with_voxels(ladder.clone());
                    let plan = compile(&budgets)?;
                    let lanes = poem_exec::feeds::lane_classes(&trace, &plan, &[]);
                    let bounds =
                        super::super::class_bounds(&trace, (&plan, &budgets), &lanes, &packs);
                    let bound = |class: usize| super::super::bound(&bounds, class);
                    if let Some(&(_, class, rows)) = CARD.iter().find(|(name, ..)| *name == stem) {
                        if bound(class) >= rows {
                            return Err(format!(
                                "{entry}: class {class} bound {} holds the card's {rows}",
                                bound(class)
                            ));
                        }
                        let mut held: Vec<u32> = vec![4096; bounds.len()];
                        held[class] = rows;
                        let declined = declined(
                            &budget
                                .clone()
                                .with_voxels(ladder.clone().with_class_rows(held)),
                        )?;
                        if !declined.iter().any(|symbol| symbol == "conv.upsample") {
                            return Err(format!(
                                "{entry}: class {class} at {rows} rows declines {declined:?}"
                            ));
                        }
                    }
                    // Every class at its bound, the rung 2^24 rows (past
                    // any class's need): a class's carve growth, its growth
                    // times the widest rows over its own, passes u32 there
                    // (stable_audio's decoder grows a latent 2048 times,
                    // mimi's a frame 1920), and keeps its ratio.
                    let seated: Vec<super::super::VoxelClass> = (lanes.classes.iter())
                        .enumerate()
                        .filter(|(_, lane)| lane.voxel_rows.is_some())
                        .map(|(class, _)| super::super::VoxelClass {
                            class,
                            growth: (1, 1),
                            floor: 1,
                            need: None,
                            input: String::new(),
                            read: Vec::new(),
                            readings: Vec::new(),
                        })
                        .collect();
                    let at = super::super::bounded(ladder.clone().at(1 << 24), &bounds, &seated);
                    let declined = declined(&budget.clone().with_voxels(at))?;
                    if !declined.is_empty() {
                        return Err(format!(
                            "{entry}: its packs decline {declined:?} at its bounds"
                        ));
                    }
                    let needs = poem_exec::feeds::voxel_needs(&trace, &plan);
                    let rows_of = |input: &str, voxels: u64| -> Vec<(usize, u64)> {
                        (needs.iter().filter(|need| need.input == input))
                            .map(|need| {
                                let (n, d) =
                                    (plan.voxel_growth.get(need.class).copied()).unwrap_or((1, 1));
                                (
                                    need.class,
                                    (voxels * u64::from(n)).div_ceil(u64::from(d.max(1))),
                                )
                            })
                            .collect()
                    };
                    let served = (SERVED.iter().filter(|(name, ..)| *name == stem))
                        .flat_map(|&(_, input, voxels)| rows_of(input, voxels));
                    let stated = (needs.iter().filter(|_| WHOLE.contains(&stem.as_str())))
                        .filter_map(|need| {
                            Some((need.input.as_str(), need.need?.voxels(tokens, 1)))
                        })
                        .flat_map(|(input, voxels)| rows_of(input, voxels));
                    for (class, rows) in served.chain(stated) {
                        if u64::from(bound(class)) < rows {
                            return Err(format!(
                                "{entry}: class {class} bound {} under a whole lane's {rows}",
                                bound(class)
                            ));
                        }
                    }
                    Ok(stem)
                })())
            },
        );
        let (seen, failed): (Vec<_>, Vec<_>) =
            checked.into_iter().flatten().partition(Result::is_ok);
        assert!(failed.is_empty(), "{failed:?}");
        let seen: Vec<String> = seen.into_iter().flatten().collect();
        for name in (CARD.iter().map(|(name, ..)| *name)).chain(WHOLE.iter().copied()) {
            assert!(seen.iter().any(|stem| stem == name), "{name}: not swept");
        }
    }
}
