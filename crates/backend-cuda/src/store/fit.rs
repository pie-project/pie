//! How the pool fits the card: the room a load has, the working set it
//! seats, the declared context it serves, and the activation's span.

#[allow(clippy::wildcard_imports)]
use super::*;

/// What `Pools::fit_the_card` takes of the card's room for one working set:
/// its chunks and their bytes backed, what is held for the bodies and the
/// guests' programs beside it, the room past those holds, and the whole map
/// units of it the chunks are fitted in.
pub(super) struct WorkingSet {
    pub(super) least: u32,
    pub(super) need: u64,
    pub(super) bodies: u64,
    pub(super) programs: u64,
    pub(super) room: u64,
    pub(super) limit: u64,
    /// The claim is one sequence and the weights held, both whole.
    pub(super) both: bool,
    /// What the room lacks to hold the weights beside it ([`unheld`]); none
    /// where it holds them, or a budget states the pool.
    pub(super) unheld: u64,
}

/// The bodies' hold on a load that has not yet armed them: everything the
/// card has past the claim (one working set and the weights the pool seats
/// whole), so arming takes what the bodies take and cannot come short of
/// spare memory while the card holds them; the kv pool fills what they
/// leave, once they are captured ([`Pools::fit_and_state`]).
pub const MEASURING: u64 = u64::MAX;

/// What the fit holds beside its claim, ahead of the kv pool's fill: the
/// bodies first (what they take where it is measured, every byte past the
/// claim where they are still to arm, [`MEASURING`]), then the guests'
/// programs. `live` is the card's room for the claim and the holds; the kv
/// pool fills only what is past the holds. Returns `(bodies, programs)`.
///
/// # Errors
/// What the card has past the claim, where the bodies' measured figure is
/// more than that.
pub fn holds(
    claim: u64,
    live: u64,
    bodies: u64,
    programs: u64,
) -> core::result::Result<(u64, u64), u64> {
    let spare = live.saturating_sub(claim);
    let bodies = match bodies {
        MEASURING => spare.saturating_sub(programs),
        bodies if bodies > spare => return Err(spare),
        bodies => bodies,
    };
    Ok((bodies, programs.min(spare - bodies)))
}

/// What bodies `held` by [`holds`] keep where those still to arm (`asked`
/// [`MEASURING`]) take `most` at the most ([`Pools::price_bodies`]): the rest
/// is the pool's, its weights' and its state's.
pub(super) const fn priced(asked: u64, held: u64, most: u64) -> u64 {
    if asked == MEASURING && most < held {
        most
    } else {
        held
    }
}

/// What a fit holds the `bodies` where backing the claim takes `lacks` bytes
/// more of the card than is left beside them: those still to arm (`asked`
/// [`MEASURING`]) were held every byte past the claim, the activation counted
/// in it by its chunks, and give what its whole map units take past those;
/// ones measured do not. `None` where they cannot.
pub(super) fn yielded(asked: u64, bodies: u64, lacks: u64) -> Option<u64> {
    match (lacks, asked) {
        (0, _) => Some(bodies),
        (_, MEASURING) => bodies.checked_sub(lacks),
        _ => None,
    }
}

/// The pool's claim where no budget states it: one working set (`need`)
/// and beside it the `weights` the pool would hold, where `live` holds them
/// with the guests' `programs`; else the working set alone, and the weights
/// stream (the runtime's call).
///
/// Bodies still to arm ([`MEASURING`]) take every byte past the claim, so
/// where the card holds the weights but not a working set beside them, the
/// claim is still what seats the weights whole: `seated`, the backing of
/// the pool's first chunk, the weights' and one past them, as the fit's
/// growth counts it. The cache rows are then
/// what the bodies leave, as on a load that reads their measured figure,
/// and a first boot holds the weights a later one does.
///
/// Where the card holds both, the claim is no less than `seated` either:
/// the working set's bytes and the weights' added are not what backing
/// their chunks grows the range by (the activation's span ahead of them,
/// whole pages), and a working set of a few chunks (a model of no kv rows)
/// leaves the fit a chunk short of the weights and the one past them.
pub(super) fn claim(
    need: u64,
    weights: u64,
    seated: Option<u64>,
    live: u64,
    programs: u64,
    bodies: u64,
) -> u64 {
    let seated = seated.map(|seated| seated.max(need));
    let bytes = need.saturating_add(weights);
    let whole = bytes.max(seated.unwrap_or(0));
    match seated {
        _ if live >= whole.saturating_add(programs) => whole,
        // A card between their bytes and that backing still claims their
        // bytes: the pool is a weights' size wider, whether it seats them.
        _ if live >= bytes.saturating_add(programs) => bytes,
        Some(seated) if bodies == MEASURING && live >= seated.saturating_add(programs) => seated,
        _ => need,
    }
}

/// Refuses a load whose `weights` that lie on the card for its life pass the
/// `room` it has of the bytes `free` there ([`engine::fit::weights_lie`]).
pub fn weights_lie(weights: u64, room: u64, budget: Option<u64>, free: u64) -> Result<()> {
    let free = free.saturating_sub(elastic::safety_floor_bytes());
    engine::fit::weights_lie(weights, room, budget, Some(free))
        .map_err(|short| Fault::Card(short.to_string()))
}

/// Refuses a load told its weights are never streamed (`stay`) where `weights`
/// bytes of them do not lie in the `room` they have, with what they lack.
pub fn stays(stay: bool, weights: u64, room: u64) -> Result<()> {
    let lacks = weights.saturating_sub(room);
    if !stay || lacks == 0 {
        return Ok(());
    }
    Err(Fault::Residency(format!(
        "this load would stream its weights, and `[engine.memory] stream_weights = false` has it \
         hold them: they lack {} MiB of the card. Raise `budget_device`, serve a smaller size of \
         the model or a quantized one, or omit the key.",
        lacks.div_ceil(1 << 20)
    )))
}

/// What `live` lacks for [`claim`] to seat the `weights` whole beside `need`
/// and the `programs`; none where it does, or there are none.
pub(super) fn unheld(
    need: u64,
    weights: u64,
    seated: Option<u64>,
    live: u64,
    programs: u64,
    bodies: u64,
) -> u64 {
    if weights == 0 || claim(need, weights, seated, live, programs, bodies) > need {
        return 0;
    }
    let bytes = need.saturating_add(weights);
    let least = match seated {
        Some(seated) if bodies == MEASURING => seated.max(need).min(bytes),
        _ => bytes,
    };
    least.saturating_add(programs).saturating_sub(live)
}

/// The bytes a fit lacks of a card that `holds` so many, for a claim of
/// `need` beside what it has `taken` already: the activation and what it
/// keeps for programs and bodies, which may pass all there is by
/// themselves. The fit after it is cut by all of them, not by the claim's
/// alone.
const fn shortfall(need: u64, taken: u64, holds: u64) -> u64 {
    need.saturating_add(taken).saturating_sub(holds)
}

/// The bytes `chunks` chunks of `chunk` bytes take backed: the last map
/// unit of `unit` bytes whole.
fn backed(chunks: u64, chunk: u64, unit: u64) -> u64 {
    let unit = unit.max(1);
    chunks
        .saturating_mul(chunk)
        .div_ceil(unit)
        .saturating_mul(unit)
}

/// What the pool's `weight_chunks` grow its claim by beside a working set
/// of `least` chunks: the backing of both together, in whole map units,
/// past the working set's own. Their bytes alone, added to a working set
/// already rounded up to a map unit, are lost again where the room is
/// rounded down to whole map units: a pool of no kv rows, whose working set
/// is its first chunks, then fits no chunk past them for its weights, and
/// streams a table it would hold.
pub(super) fn weights_claim(least: u32, weight_chunks: u64, chunk: u64, unit: u64) -> u64 {
    let least = u64::from(least);
    backed(least.saturating_add(weight_chunks), chunk, unit)
        .saturating_sub(backed(least, chunk, unit))
}

/// What a load the card is short of can be served by, as its refusal says
/// it: one reading voxels (a picture's or a clip's) takes its room by their
/// rows, and the context is only its text's; one whose fires hold a still whole
/// (`stills`) may serve without it.
pub(crate) const fn shorter(voxels: bool, stills: bool) -> &'static str {
    if voxels {
        "Raise `[engine.memory] budget_device`, serve a smaller size of the model or a \
         quantized one (pictures and clips of fewer pixels or frames take less room), or free \
         what else holds the device; a lower `[engine] max_context` shortens only the text it \
         reads."
    } else if stills {
        "Lower `[engine] max_context`, raise `[engine.memory] budget_device`, serve a \
         quantized deployment of the model or, where it can be, the model without its pictures, \
         or free what else holds the device."
    } else {
        "Lower `[engine] max_context`, raise `[engine.memory] budget_device`, serve a \
         quantized deployment of the model, or free what else holds the device."
    }
}

/// Whether backing `boundary` bytes of the pool from the load leaves enough of
/// the `room` it and its load's bodies share: half of it.
const fn states_whole(boundary: u64, room: u64) -> bool {
    boundary <= room / 2
}

/// What the card has left to grow the pool's range by, in whole pages of
/// `page`: its `free` bytes past the activation's span still to back
/// (`unbacked`) and what is `held` beside the pool, counted once.
pub(super) fn growth_room(free: u64, unbacked: u64, held: u64, page: u64) -> u64 {
    free.saturating_sub(unbacked.saturating_add(held)) / page.max(1)
}

/// The most chunks from `least` up to `most` whose backing grows the range
/// by no more than `have` pages of `page` bytes, a chunk taking `chunk`
/// bytes; `least` where none does. Stepped down by the bytes it is over,
/// then back up a chunk at a time: a range backs whole map units, so the
/// step can pass chunks that share a unit already backed, and grow it by
/// nothing.
pub(super) fn most_grown(
    least: u32,
    most: u32,
    have: u64,
    page: u64,
    chunk: u64,
    growth: impl Fn(u32) -> Result<u64>,
) -> Result<u32> {
    let mut fitted = most;
    while fitted > least {
        let grows = growth(fitted)?;
        if grows <= have {
            break;
        }
        let over = (grows - have).saturating_mul(page).div_ceil(chunk);
        fitted = fitted.saturating_sub(u32::try_from(over).unwrap_or(u32::MAX).max(1));
    }
    let mut fitted = fitted.max(least);
    while fitted < most && growth(fitted + 1)? <= have {
        fitted += 1;
    }
    Ok(fitted)
}

/// What a pool takes of the card's room (`live`: free bytes and what the
/// range backs, past the fires' `activation`) where backing it grows the
/// range by `growth` pages of `page` beside the `backed` bytes it holds:
/// the claim [`growth_room`] leaves exactly that growth for, once the card
/// holds its claim and everything past it is held for others.
pub(super) fn claim_of(growth: u64, page: u64, backed: u64, activation: u64) -> u64 {
    growth
        .saturating_mul(page.max(1))
        .saturating_add(backed.saturating_sub(activation))
}

/// The largest token budget at or under `max_tokens`, halving toward
/// `floor`, whose working set (`working`, the activation arena and the
/// attention workspaces at that budget) fits `room`. Halving keeps the
/// bucket lattice a prefix of what the operator asked for.
#[must_use]
pub fn tokens_within(max_tokens: u32, floor: u32, room: u64, working: impl Fn(u32) -> u64) -> u32 {
    let mut tokens = max_tokens;
    while tokens > floor && working(tokens) > room {
        tokens = (tokens / 2).max(floor);
    }
    tokens
}

/// What the decoded-weight tiles take on this load: a plane stored in codes
/// and scales is decoded to bf16 before a prefill's dense gemm reads it,
/// into one tile a stream the size of the widest plane fired on it, rounded
/// up to 8 MiB: a plane up to the tile decodes into it, one past it takes
/// the fused-dequant arm. The tile is a slab laid with the kernels'
/// workspaces.
#[must_use]
pub fn decoded_weight_reserve(widest_plane_bytes: u64, streams: u32) -> u64 {
    const GRAIN: u64 = 8 << 20;
    widest_plane_bytes
        .checked_next_multiple_of(GRAIN)
        .unwrap_or(u64::MAX)
        .saturating_mul(u64::from(streams.max(1)))
}

/// The most pages `bytes` of cache rows could hold, the ceiling the pool's
/// address space is reserved for: `bytes` over the least a page adds to the
/// rows. A full row adds the page; a windowed one at most half of it, since
/// its window grows by a page for every two past the first sequence.
pub fn page_ceiling(trace: &Trace, page_size: u32, context: u32, bytes: u64) -> Result<u64> {
    let mut page: u64 = 0;
    for row in &trace.caches {
        if let CacheRow::Kv {
            name,
            planes,
            dtype,
            window,
            ..
        } = row
        {
            let cells = u64::from(page_size) / if window.is_some() { 2 } else { 1 };
            let element = elem_bytes(name, *dtype)?;
            for width in planes {
                page = page.saturating_add(cells * width * element);
            }
        }
    }
    let one_sequence = u64::from(context.div_ceil(page_size.max(1)));
    Ok(match page {
        0 => one_sequence,
        page => (bytes / page).clamp(one_sequence, u64::from(u32::MAX)),
    })
}

/// A model's declared context shortened to what the load's room holds: the
/// longest whole number of pages, at most `declared`, at which one sequence
/// takes no more than half of `live`, the room the load's own room line
/// leaves past the weight tier (read after this process's context and
/// modules took theirs): the activations and a second sequence have the
/// other half. The most a declared context is served at: the fit shortens it
/// to what it seats (`Pools::declare_context`). Never under one page.
pub fn declared_context_within(
    trace: &Trace,
    page_size: u32,
    declared: u32,
    live: u64,
) -> Result<u32> {
    let page_size = page_size.max(1);
    let window = window_of(trace)?;
    // A sequence as it is held between fires: a windowed row its window
    // alone; a fire's rows past it are the activations' half, weighed per
    // rung once the rung is ruled (`PoolTables::own_rows`).
    let one = |pages: u32| -> Result<u64> {
        let paging = Paging::of(page_size, pages.saturating_mul(page_size), 1, 1)?.held(window);
        one_slot_bytes(trace, paging)
    };
    let room = live / 2;
    let most = declared.div_ceil(page_size).max(1);
    if one(most)? <= room {
        return Ok(declared);
    }
    let mut refused = None;
    let fits = longest(1, u64::from(most), |pages| match one(pages as u32) {
        Ok(bytes) => bytes <= room,
        Err(why) => {
            refused.get_or_insert(why);
            false
        }
    });
    if let Some(why) = refused {
        return Err(why);
    }
    Ok((fits as u32).saturating_mul(page_size))
}

/// The most of `fits ..= over - 1` that `seats` holds, by bisection: `seats`
/// holds `fits` and no more than it holds below `over`.
pub(super) fn longest(mut fits: u64, mut over: u64, seats: impl FnMut(u64) -> bool) -> u64 {
    let mut seats = seats;
    while over - fits > 1 {
        let mid = fits + (over - fits) / 2;
        if seats(mid) {
            fits = mid;
        } else {
            over = mid;
        }
    }
    fits
}

/// The line a load states when it serves a model's declared context cut
/// to `serving` tokens, `why` the room that cut it.
/// The most pages from `shortest` under `whole` one sequence is seated at
/// beside the bodies' `floor`, and whether it is beside it: where that would
/// be under half of what is seated without it, the context goes first.
/// `None` where `whole` is seated beside it, or nothing is.
pub(super) fn context_beside(
    shortest: u64,
    whole: u64,
    floor: u64,
    seats: impl Fn(u64, u64) -> bool,
) -> Option<(u64, bool)> {
    let most = |floor: u64| {
        if seats(whole, floor) {
            return Some(whole);
        }
        (shortest < whole && seats(shortest, floor))
            .then(|| longest(shortest, whole, |pages| seats(pages, floor)))
    };
    let alone = most(0)?;
    let (fits, beside) = match most(floor) {
        Some(fits) if fits >= alone.div_ceil(2) => (fits, true),
        _ => (alone, false),
    };
    (fits < whole).then_some((fits, beside))
}

pub(crate) fn say_context_cut(declared: u32, serving: u32, why: &str) {
    tracing::info!(
        "the model declares a {declared}-token context and {why}; serving \
         {serving} tokens. State `[engine] max_context` to choose."
    );
}

/// The staging ring for a host tier of this rank, known before the load
/// measures the device: a piece for each stage a move's piece passes for
/// each of the `frames` the engine keeps in flight ([`host::staging_ring`]),
/// a piece the largest chunk the pool's recipe may lay, so any shape's slot
/// moves through one whole ([`poem_compiler::chunk::ChunkProfile::range`]);
/// within what the tier may take (the operator's `host` bytes shared by
/// `ranks`, else half of what the host has free, as
/// [`crate::Shell::seat_host_kv`] bounds its default). The ring holds the
/// copies in flight, not a sequence: a move of any size goes through it a
/// piece at a time. `None` where no tier is stated.
pub fn staging_ring_for(host: Option<u64>, ranks: u32, frames: u8) -> Result<Option<RingSize>> {
    let ranks = u64::from(ranks.max(1));
    let free = crate::weights::available_memory() / ranks;
    let budget = match host {
        Some(0) => return Ok(None),
        Some(bytes) => (bytes / ranks).min(free),
        None => free / 2,
    };
    let (_, piece) = poem_compiler::chunk::ChunkProfile::SERVER_CUDA.range();
    Ok(Some(host::staging_ring(piece, frames, budget)))
}

pub fn one_slot_bytes(trace: &Trace, paging: Paging) -> Result<u64> {
    let mut bytes: u64 = 0;
    for row in &trace.caches {
        match row {
            CacheRow::Kv {
                name,
                planes,
                dtype,
                window,
                ..
            } => {
                let element = elem_bytes(name, *dtype)?;
                let pages = match (window, paging.window) {
                    (Some(_), Some(_)) => paging.window_ring(),
                    _ => paging.pages_per_slot,
                };
                let cells = u64::from(pages) * u64::from(paging.page_size);
                for width in planes {
                    bytes = bytes.saturating_add(cells * width * element);
                }
            }
            CacheRow::State { .. } => {}
        }
    }
    Ok(bytes.saturating_add(state_bytes(trace)?))
}

/// What the state rows of a record hold ([`poem_compiler::frames`]).
pub(crate) fn state_bytes(trace: &Trace) -> Result<u64> {
    let mut rows = Vec::with_capacity(trace.caches.len());
    for row in &trace.caches {
        rows.push(match row {
            CacheRow::State {
                name, slab, dtype, ..
            } => slab.iter().product::<u64>() * elem_bytes(name, *dtype)?,
            CacheRow::Kv { .. } => 0,
        });
    }
    Ok(poem_compiler::frames::record_bytes(trace, |row| rows[row]))
}

/// One working set's cache rows: its kv pages at the declared context and
/// its recurrent record, the least `Pools::fit_the_card` seats before
/// refusing.
pub fn least_sequence_bytes(trace: &Trace, paging: Paging) -> Result<u64> {
    one_slot_bytes(trace, paging)
}

/// What the fires' voxel classes may take of the `after_weights` bytes the
/// card has past the weights: `percent` of them, and never what one
/// `sequence` takes of the pool to start.
#[must_use]
pub fn voxel_room(after_weights: u64, percent: u32, sequence: u64) -> u64 {
    (after_weights / 100 * u64::from(percent)).min(after_weights.saturating_sub(sequence))
}

pub fn admit_the_card(
    allowance: engine::Allowance,
    weights: u64,
    extra_resident: u64,
    trace: &Trace,
    paging: Paging,
    kv_bytes: Option<u64>,
) -> Result<Accounting> {
    let accounting = Accounting::of(
        device_memory()?.1,
        allowance,
        weight_tier_bytes(trace, weights, extra_resident)?,
        match kv_bytes {
            Some(budget) => budget,
            None => one_slot_bytes(trace, paging)?,
        },
    );
    accounting.admit()?;
    Ok(accounting)
}

/// The bytes this load's weight tier puts on the device: every plane the
/// trace declares, or (`stated`, nonzero) what the load's plan keeps there
/// once the weight cache's planes leave, plus what else rides along
/// resident.
pub fn weight_tier_bytes(trace: &Trace, stated: u64, extra_resident: u64) -> Result<u64> {
    let full: u64 = crate::weights::plane_bytes(trace)?
        .iter()
        .map(|plane| plane.next_multiple_of(crate::weights::ALIGN))
        .sum();
    Ok(match stated {
        0 => full,
        stated => stated.min(full),
    }
    .saturating_add(extra_resident))
}

/// What the bound card may hold in all while a load under `allowance` runs
/// ([`elastic::ceiling_of`]), resolved on the card as it is now, before the
/// load takes anything. What this process took before its loads
/// ([`crate::device::own::before_loads`]) is not held before: a stated
/// budget counts it, and only what other processes and this one's earlier
/// loads hold lies outside it; where the driver does not say what this
/// process took, all the card holds lies outside it, said by name. `latch`
/// says a load is resolving its one ceiling, not a reading ahead of it.
pub fn load_ceiling(allowance: engine::Allowance, latch: bool) -> Result<u64> {
    crate::device::card::stated(allowance.budget);
    if latch
        && allowance.budget.is_none()
        && let Some(terms) = crate::device::card::integrated()?
    {
        let mib = |bytes: u64| bytes >> 20;
        tracing::info!(
            "integrated device: capacity {} MiB = min(dedicated {} MiB - held {} MiB, Windows commit available within physical memory {} MiB), less the driver's {} MiB floor; the system memory the driver lends it is not counted (state [engine.memory] budget_device to size by it)",
            mib(terms.free()),
            mib(terms.dedicated),
            mib(terms.held),
            mib(terms.commit_available),
            mib(elastic::safety_floor_bytes()),
        );
    }
    let (free, total) = device_memory()?;
    // Where what this process holds is unknown, all the card holds is
    // counted another's: the budget then counts what the load takes from
    // here, not the context made before it.
    let own = crate::device::own::before_loads(latch)?.unwrap_or(0);
    let held = (total - free).saturating_sub(own);
    // The load's ceiling: what the other holders hold is frozen with it, so
    // the room read against it later is this process's own past it. Under
    // a stated budget what this process holds is frozen instead: the room
    // is then the budget less what the load puts down, whoever else comes
    // and goes (`elastic::budget_room`).
    if latch {
        crate::device::own::freeze_others()?;
        if let Some(budget) = allowance.budget {
            crate::device::own::freeze_charged(own)?;
            let room = free.saturating_sub(elastic::safety_floor_bytes());
            if room < budget.saturating_sub(own) {
                let mib = |bytes: u64| bytes >> 20;
                tracing::warn!(
                    "`[engine.memory] budget_device` states {} MiB, and the card has {} MiB free \
                     past the driver's {} MiB floor as the load begins: {} MiB of its {} MiB are \
                     held by other processes (or by one still giving its memory back). The load \
                     takes what is free when it reads the room, up to the budget",
                    mib(budget),
                    mib(room),
                    mib(elastic::safety_floor_bytes()),
                    mib(held),
                    mib(total),
                );
            }
        }
    }
    Ok(elastic::ceiling_of(total, held, allowance))
}

/// The device's free and total bytes, as the driver reports them now.
pub fn device_memory() -> Result<(u64, u64)> {
    crate::device::card::memory()
}

impl Pools {
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.chunks.bytes()
    }

    /// The watermark the pool reaches: the chunks the fit left it, as the
    /// map units the range backs them in.
    #[must_use]
    pub fn declared_bytes(&self) -> u64 {
        self.chunk_bytes(self.fitted)
    }

    /// The bytes `chunks` chunks take backed: the last map unit whole.
    pub(crate) fn chunk_bytes(&self, chunks: u32) -> u64 {
        backed(
            u64::from(chunks),
            self.chunks.layout().chunk_bytes,
            self.chunks.map_unit(),
        )
    }

    #[must_use]
    pub fn map_unit_bytes(&self) -> u64 {
        self.pool.map_unit_bytes()
    }

    /// The map units the pool may still take beside the bodies while they
    /// arm: none once the load backed it whole.
    #[must_use]
    pub fn arming_margin_bytes(&self) -> u64 {
        if self.whole {
            0
        } else {
            self.pool.map_unit_bytes().saturating_mul(16)
        }
    }

    /// What the cache rows may still take of the device: the bytes the fit
    /// declared them, or the most their segments ever backed, past what
    /// they back now. The activation's held spans are no part of it: they
    /// are backed already, out of what the device has free.
    pub(super) fn segment_reserve(&self) -> u64 {
        self.declared_bytes()
            .max(self.chunks.segment_high_water_bytes())
            .saturating_sub(self.committed_bytes())
    }

    pub fn spare_bytes(&self) -> Result<u64> {
        self.pool.spare_bytes(self.segment_reserve())
    }

    /// What the bodies may still take while the lattice arms: the device's
    /// free bytes past the cache rows' reserve, or `room` where the device
    /// has that free.
    pub fn spare_bytes_for_bodies(&self, room: u64) -> Result<u64> {
        let live = self.pool.spare_bytes(0)?;
        Ok(live
            .saturating_sub(self.segment_reserve())
            .max(live.min(room)))
    }

    /// What the load's ceiling still leaves past the chunks fitted and the
    /// activation's span, counted as the fit that settles them counts it: in
    /// whole map units, and one more where the pool parts. At the fit the
    /// bodies arm after it is what they are allowed; whatever else arming
    /// takes of the card (kernels a walk loads, what the driver keeps of a
    /// body given back) comes out of it.
    pub fn spare_past_pool(&self) -> Result<u64> {
        let live = (self.pool.spare_bytes(0)?)
            .saturating_add(self.chunks.backed_bytes())
            .saturating_sub(self.chunks.activation_bytes());
        let unit = self.chunks.map_unit().max(1);
        let pool = self.chunk_bytes(self.fitted_chunks());
        Ok(live.saturating_sub(pool.next_multiple_of(unit).saturating_add(unit)))
    }

    /// The kv pages `chunks` chunks hold beside the weights they seat
    /// whole, as the fit counts them.
    pub(super) fn pages_within(&self, chunks: u32) -> u64 {
        let layout = self.chunks.layout();
        let kv_chunks = chunks.saturating_sub(self.weights_within(chunks));
        pages_in(layout, &self.paging, kv_chunks, 0, 1, self.ceiling)
    }

    /// What backing the pool's first `chunks` chunks takes of the card, as
    /// the fit counts the room it grows by: the pages the range would back
    /// for them anew (whole map units of its segments as `placed` lays
    /// them, [`chunks::Chunks::growth_for`]), beside what it backs already
    /// but for the `activation` bytes of it that are the fires'. A flat
    /// range is one allocation in chunk-sized pieces: exactly their bytes.
    pub(super) fn backing_bytes(&self, chunks: u32, placed: bool, activation: u64) -> Result<u64> {
        if !elastic::mapped_on_demand() {
            return Ok(self.chunk_bytes(chunks));
        }
        let growth = self
            .chunks
            .growth_for(chunks, placed.then_some(self.contiguous))?;
        Ok(claim_of(
            growth,
            self.pool.page_bytes(),
            self.chunks.backed_bytes(),
            activation,
        ))
    }

    /// Pledges the pool the chunks the runtime is stated, beside what its
    /// other arenas hold now.
    pub(super) fn pledge(&mut self) {
        let chunks = self
            .stated
            .map_or(self.fitted, |stated| stated.max(self.fitted));
        let others = self
            .pool
            .committed_pages()
            .saturating_sub(elastic::pages_for_bytes(self.committed_bytes()));
        self.pool
            .pledge(elastic::pages_for_bytes(self.chunk_bytes(chunks)).saturating_add(others));
    }

    /// The bytes of the chunks stated to the runtime that the fit does not
    /// hold for the cache rows now. None but on a load that arms its bodies
    /// at the starting weight residency, after it stated its pool
    /// ([`Pools::state_whole`]): every other load states the chunks its
    /// last fit backed ([`Pools::fit_and_state`]).
    #[must_use]
    pub fn kept_back_bytes(&self) -> u64 {
        self.stated.map_or(0, |stated| {
            self.chunk_bytes(stated)
                .saturating_sub(self.chunk_bytes(self.fitted_chunks()))
        })
    }

    /// The activation's span no fire has backed.
    #[must_use]
    pub fn activation_unheld_bytes(&self) -> u64 {
        self.chunks.activation_unheld_bytes()
    }

    /// Whether the range is stated whole, past what the fit holds
    /// ([`Pools::state_whole`]).
    #[must_use]
    pub fn stated_whole(&self) -> bool {
        self.stated.is_some()
    }

    /// The range stays where it lies from here on: a body captured over it
    /// names its addresses.
    pub(crate) fn pin(&mut self) {
        self.pinned = true;
    }

    /// What a load's synthetic fires may name, inside the chunks the fit
    /// left the pool: of `records` recurrent records and `pages` kv pages
    /// wanted, the most records beside every page, or one record and the
    /// most pages; and the windowed pages beside those pages, the null page
    /// among them. A synthetic lane's rows are never read back, so lanes
    /// may share what they name; the fit holds one working set, so one
    /// record and its pages always fit.
    #[must_use]
    pub fn synthetic_room(&self, records: u32, pages: u64) -> (u32, u64, u64) {
        let fitted = self.fitted_chunks();
        let room = fitted.saturating_sub(self.chunks.weight_chunks_under(fitted));
        let layout = self.chunks.layout();
        let state = self.has_record();
        let fits = |records: u32, pages: u64| {
            chunks_at(layout, &self.paging, pages, if state { records } else { 0 }) <= room
        };
        let largest = |lo: u64, hi: u64, ok: &dyn Fn(u64) -> bool| {
            let (mut lo, mut hi) = (lo, hi);
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                if ok(mid) { lo = mid } else { hi = mid - 1 }
            }
            lo
        };
        let records = records.max(1);
        let pages = pages.max(1);
        let (records, pages) = if fits(records, pages) {
            (records, pages)
        } else if fits(1, pages) {
            let most = largest(1, u64::from(records), &|r| fits(r as u32, pages));
            (u32::try_from(most).unwrap_or(1), pages)
        } else {
            (1, largest(1, pages, &|p| fits(1, p)))
        };
        (records, pages, self.paging.window_pages_at(pages))
    }

    /// The model's declared context stands unstated by the operator: any fit
    /// before the pool is stated to the runtime (`self.stated.is_none()`,
    /// including the post-arming `fit_and_state` refit) shortens it to what
    /// the remaining state pool seats.
    pub fn declare_context(&mut self) {
        self.declared = true;
    }

    /// What the program's default request decodes, its room claimed beside
    /// its decoder's record where `claims` ([`claimed_at`]).
    pub fn claim_decode(&mut self, decode: Option<poem_ir::Decode>, claims: bool) {
        self.decode = decode;
        self.claims_decode = claims;
        // (its largest item lies in one run, past the null chunk)
        if let Some(decode) = decode {
            let ring = ring_chunks(self.chunks.layout().chunk_bytes, decode);
            self.chunks
                .keep_runs(u32::try_from(ring + 2).unwrap_or(u32::MAX));
        }
    }

    /// Claims `chunks` for one guest's pass over the longest clip the load seats,
    /// the most of them in a run of `run`.
    pub fn claim_guest(&mut self, chunks: u64, run: u64) {
        self.guest = u32::try_from(chunks).unwrap_or(u32::MAX);
        let run = u32::try_from(run + 2).unwrap_or(u32::MAX);
        if run > self.chunks.run_chunks() {
            self.chunks.keep_runs(run);
        }
    }

    /// The bytes of the pool a guest's state may take: its chunks but those of
    /// weights held.
    #[must_use]
    pub fn state_room(&self) -> u64 {
        let fitted = self.fitted_chunks();
        self.chunk_bytes(fitted.saturating_sub(self.weights_within(fitted)))
    }

    /// Says how far a run of the pool's chunks may lie, then
    /// whether the pool, as last fitted, decodes what the program's
    /// default request draws where its decoder keeps a record or makes a clip
    /// in one pass, and where it
    /// does not, the largest frame it decodes a clip of the default length at.
    pub fn say_decode(&self) {
        if let Some(decode) = self.decode {
            let layout = self.chunks.layout();
            tracing::info!(
                "the largest value of the default request's widest decode pass lies in a run of {} \
                 chunks; a run of up to {} chunks may cross {} segments of the pool",
                ring_chunks(layout.chunk_bytes, decode),
                self.chunks.run_chunks(),
                self.chunks.run_chunks() / layout.segment_chunks.max(1),
            );
        }
        let record = self.has_record();
        let Some(decode) = self.decode.filter(|at| record || at.in_one_pass()) else {
            return;
        };
        let layout = self.chunks.layout();
        let fitted = self.fitted_chunks();
        let have = fitted.saturating_sub(self.weights_within(fitted));
        let at = |frame: u64| {
            let whole = u64::from(decode.frame.max(1));
            let of = |bytes: u64| (bytes.saturating_mul(frame)).div_ceil(whole);
            let (latent, beside) = (of(decode.latent), of(decode.beside));
            let frame = u32::try_from(frame).unwrap_or(u32::MAX);
            decoded_at(
                layout,
                &self.paging,
                poem_ir::Decode {
                    frame,
                    latent,
                    beside,
                    ..decode
                },
            )
        };
        let need = at(u64::from(decode.frame));
        if need <= have {
            tracing::info!(
                "a request at the program's default size is decoded in the pool: {need} of its \
                 {have} chunks, its decoder's state and what the decode holds beside it"
            );
            return;
        }
        let most = longest(0, u64::from(decode.frame), |frame| at(frame) <= have);
        let serves = if at(most) <= have && most > 0 {
            format!("the largest frame it decodes at the default length is {most} pixels")
        } else {
            "it decodes a frame of no size".to_string()
        };
        tracing::warn!(
            "a request at the program's default size, {} pixels a frame, is not decoded by this \
             deployment: its decoder's state and what the decode holds beside it take {need} \
             chunks of {} MiB, and the pool has {have}; {serves}. Raise `[engine.memory] \
             budget_device`, or serve a quantized deployment of the model",
            decode.frame,
            layout.chunk_bytes >> 20,
        );
    }

    /// Leaves the bodies still to arm at least `bytes`, where a declared
    /// context would take them: a context is cut a little shorter for them,
    /// one the operator stated is not.
    pub fn floor_bodies(&mut self, bytes: u64) {
        self.bodies_floor = bytes;
    }

    /// Holds the bodies still to arm no more than `most` bytes, where no fit
    /// follows their arming to give the pool what they leave.
    pub fn price_bodies(&mut self, most: u64) {
        self.bodies_most = most;
    }

    /// What the fit takes of `live` for one working set of `pages` kv pages
    /// beside the null chunk (its kv pages, its windowed pages and its
    /// recurrent record), and what it holds for the bodies and the guests'
    /// programs beside it.
    /// Errs with what the card has past the claim where that is under the
    /// bodies' measured figure ([`holds`]).
    /// `stated` is what backing a stated pool's chunks takes of the card
    /// ([`Pools::backing_bytes`]): its claim, in place of their bytes.
    pub(super) fn working_set(
        &self,
        pages: u64,
        bodies: u64,
        programs: u64,
        live: u64,
        stated: Option<u64>,
        seated: Option<u64>,
    ) -> core::result::Result<WorkingSet, u64> {
        let slots = u32::from(self.has_record());
        let decode = self.decode.filter(|_| self.claims_decode);
        let least = claimed_at(self.chunks.layout(), &self.paging, pages, slots, decode)
            .saturating_add(self.guest);
        let need = self.chunk_bytes(least);
        // A stated budget is the pool's before the bodies and programs are
        // held anything; with none, one working set is, and beside it every
        // weight the pool would hold wherever the card holds them with the
        // programs (the activation's span already out of `live`): the
        // bodies are held out of what is left after the weights, so their
        // allowance never turns weights that fit into weights that stream.
        // A card short of that streams them (the runtime's call).
        let chunk = self.chunks.layout().chunk_bytes;
        let weights = weights_claim(
            least,
            self.weight_pool_bytes() / chunk.max(1),
            chunk,
            self.chunks.map_unit(),
        );
        let stated = stated.or(self.budget);
        let unheld = match stated {
            Some(_) => 0,
            None => unheld(need, weights, seated, live, programs, bodies),
        };
        // (weights that stream pass through slots of their own, which the
        // runtime keeps out of the cache rows' for the load's life)
        let (least, need) = match unheld {
            0 => (least, need),
            _ => {
                let least = least.saturating_add(self.staging_chunks());
                (least, self.chunk_bytes(least))
            }
        };
        let claim = stated.unwrap_or_else(|| match unheld {
            0 => claim(need, weights, seated, live, programs, bodies),
            _ => need,
        });
        let both = claim >= need.saturating_add(weights);
        let (held, programs) = holds(claim, live, bodies, programs)?;
        let bodies = priced(bodies, held, self.bodies_most);
        let room = live.saturating_sub(programs.saturating_add(bodies));
        // Whole map units of the room, in whole chunks, of the range's.
        let unit = self.chunks.map_unit().max(1);
        Ok(WorkingSet {
            unheld,
            least,
            need,
            bodies,
            programs,
            room,
            // Stated tokens are exactly their chunks, never a map unit's
            // round number of them.
            limit: match (self.stated_kv, self.budget) {
                (Some(_), Some(budget)) => budget,
                (_, budget) => budget.unwrap_or(room) / unit * unit,
            },
            both,
        })
    }

    /// Sizes the pool to the card: every whole chunk the card has room for,
    /// each any shape's to take, provided they seat one working set at the
    /// declared context ([`engine::chunk::fit`]). The room is the elastic
    /// budget as it stands now, so the fit is called once everything else
    /// this load puts on the device is resident, and again after arming,
    /// when the bodies have taken what they take and the rest is the pool's.
    /// `programs` is held for the guests' programs throughout; `bodies` is
    /// held ahead of the kv pool's fill ([`holds`]): what they took where
    /// that is measured, refused by name where the card does not hold it
    /// beside one working set, and everything past that working set where
    /// they are still to arm ([`MEASURING`]). `resident` spells what is on
    /// the device already, for the refusal when not even that fits.
    /// `settled` says the activation has reached its high water: every
    /// composition fired while the bodies armed.
    ///
    /// This fit claims the pool's room and states nothing: before the
    /// bodies arm it is what arming's fires seat their rows in and what
    /// the bodies are kept out of, and the load's last fit is
    /// [`Pools::fit_and_state`]. Only a load that arms after it stated its
    /// pool keeps this one's chunks, and settles them with another.
    pub fn fit_the_card(
        &mut self,
        bodies: u64,
        programs: u64,
        settled: bool,
        resident: &dyn core::fmt::Display,
    ) -> Result<Fitted> {
        let whole = self.stated_whole();
        self.fit(bodies, programs, settled, false, whole, resident)
    }

    /// Whether the range may be stated whole ([`Pools::state_whole`]): the
    /// state's chunks of the segment its activation starts in are backed from
    /// the load then, whatever the fit takes, and a pool of less than a segment
    /// would leave the bodies still to arm nothing.
    pub fn may_state_whole(&self) -> Result<bool> {
        let free = self.pool.spare_bytes(0)?;
        let room = free.saturating_sub(self.chunks.activation_unbacked_bytes());
        Ok(states_whole(self.chunks.boundary_unbacked_bytes(0), room))
    }

    /// [`Pools::fit_the_card`] for a pool then stated whole
    /// ([`Pools::state_whole`]): the fit leaves the card room to back the
    /// state's chunks in the segment the activation starts in beside the
    /// chunks it fits, since the runtime counts that segment committed from
    /// the load ([`chunks::Chunks::hold_boundary`]).
    pub fn fit_to_state_whole(
        &mut self,
        bodies: u64,
        programs: u64,
        resident: &dyn core::fmt::Display,
    ) -> Result<Fitted> {
        let fitted = self.last_fit((bodies, programs), (false, false, true), resident)?;
        self.state_whole();
        Ok(fitted)
    }

    /// The load's last fit, once everything it puts on the device is there
    /// (its bodies captured, where it records any): the pool is the chunks
    /// the card backs now, and the range is stated as exactly those
    /// ([`chunks::Chunks::state_fitted`]). The range was reserved for every chunk
    /// the card could have backed, since a body names its base and the
    /// activation above it and neither may move; the chunks it holds past
    /// this fit are skipped, named by no chunk id and never backed. So the
    /// chunks stated are the chunks [`Pools::back_whole`] backs, whatever
    /// the bodies took: nothing is held back, and nothing was held for a
    /// figure the bodies did not use.
    ///
    /// `bodies` is held out of it only for a load whose bodies arm after
    /// it has stated its pool and that states no more than it backs.
    pub fn fit_and_state(
        &mut self,
        bodies: u64,
        programs: u64,
        settled: bool,
        resident: &dyn core::fmt::Display,
    ) -> Result<Fitted> {
        // What the load's own fires seated past where the pool parts goes
        // back first: the fit reads the card without it.
        self.chunks
            .clear_past_parting(&mut self.pool, self.contiguous)?;
        let fitted = self.last_fit((bodies, programs), (settled, true, false), resident)?;
        self.chunks
            .state_fitted(self.fitted_chunks(), self.contiguous)?;
        Ok(fitted)
    }

    /// [`Pools::fit`] with everything else down, where no narrower plan is
    /// left to try: a card short by what arming took beside its bodies gives
    /// up the default request's decode, which [`Pools::say_decode`] then says
    /// it does or does not hold, never the load.
    fn last_fit(
        &mut self,
        (bodies, programs): (u64, u64),
        (settled, placed, whole): (bool, bool, bool),
        resident: &dyn core::fmt::Display,
    ) -> Result<Fitted> {
        match self.fit(bodies, programs, settled, placed, whole, resident) {
            Err(why) if self.claims_decode => {
                tracing::warn!(
                    "what the load put down since leaves the pool short of the room a request \
                     at the program's default size is decoded in ({why}): it is fitted without it"
                );
                self.claims_decode = false;
                self.fit(bodies, programs, settled, placed, whole, resident)
            }
            fitted => fitted,
        }
    }

    /// The pool's chunks stay in one run from the range's base, where
    /// another worker reads its pages in place ([`Pools::export_kv`]): the
    /// chunks skipped past the fit are those right under the activation,
    /// and no rung lends its span to state.
    pub fn keep_contiguous(&mut self) {
        self.contiguous = true;
    }

    /// The bytes the last fit lacked of the card, where it refused for them.
    #[must_use]
    pub fn short(&self) -> u64 {
        self.lacked
    }

    /// The bytes of a chunk, the least the pool is seated in.
    #[must_use]
    pub fn chunk(&self) -> u64 {
        self.chunks.layout().chunk_bytes
    }

    /// The bytes the last fit lacked to hold the weight cache's weights whole
    /// ([`unheld`]): it seats what they stream through in their stead.
    #[must_use]
    pub const fn unheld(&self) -> u64 {
        self.unheld
    }

    /// The pages backing the pool's first `chunks` chunks takes of the card,
    /// as [`Pools::fit`] places them.
    fn grows(&self, chunks: u32, placed: bool, whole: bool) -> Result<u64> {
        let boundary = if whole {
            let page = self.pool.page_bytes().max(1);
            self.chunks.boundary_unbacked_bytes(chunks).div_ceil(page)
        } else {
            0
        };
        Ok(self
            .chunks
            .growth_for(chunks, placed.then_some(self.contiguous))?
            .saturating_add(boundary))
    }

    /// `whole`: the pool is stated whole past this fit, so the state's
    /// chunks of the segment the activation starts in are backed whatever
    /// it fits ([`chunks::Chunks::boundary_unbacked_bytes`]).
    pub(super) fn fit(
        &mut self,
        bodies: u64,
        programs: u64,
        settled: bool,
        placed: bool,
        whole: bool,
        resident: &dyn core::fmt::Display,
    ) -> Result<Fitted> {
        // What the load dropped and the process keeps for reuse is free
        // room, not the card's use.
        crate::device::held::release_idle();
        // The room is what the card has free plus every byte the range has
        // backed (its committed segments and held spans; a flat range, once
        // allocated, the whole of it: the chunks the kv rows have not yet
        // taken are backed too, and so not free), less the activation the
        // cache rows never take. Until the activation is settled that is its
        // whole span, held or still to be (the first fire's activation, and
        // the room held for the bodies, must find it); once settled (every
        // composition armed, the activation at its high water), only the
        // spans held backed in it (the arena's prefix a fire backed, the
        // carves laid at its end, the workspaces, the staged runs): what
        // nothing holds is no fire's, and the cache rows take it. A flat
        // range's one allocation backs the whole span.
        let activation = if settled && elastic::mapped_on_demand() {
            self.chunks.activation_held_bytes()
        } else {
            self.chunks.activation_bytes()
        };
        // The card's free bytes, read once: the room and what backing the
        // chunks fitted may grow by are counted from the same figure.
        let free = self.pool.spare_bytes(0)?;
        let holds = free.saturating_add(self.chunks.backed_bytes());
        let live = holds.saturating_sub(activation);
        // The activation's span no fire has backed yet, still to come out
        // of what the card has free while the bodies arm.
        let unbacked = if settled {
            0
        } else {
            self.chunks.activation_unbacked_bytes()
        };
        let layout = self.chunks.layout();
        let chunk = layout.chunk_bytes;
        // A stated pool claims what backing its chunks takes of the card,
        // counted as the growth below counts it, not their bytes alone.
        let stated = match self.stated_kv {
            Some(kv) => Some(self.backing_bytes(
                kv.chunks(),
                placed,
                activation.saturating_sub(unbacked),
            )?),
            None => None,
        };
        // What backing the chunks a held load's weights seat in takes of
        // the card, counted as the growth below counts it: the pool's first
        // chunk, which seats none, the weights' and what comes before them
        // ([`Pools::preseat_plan`]). A range that cannot grow to them has
        // none, and the weights stream.
        let weight_seats = self.weight_pool_bytes() / chunk.max(1);
        let seated = (weight_seats > 0)
            .then(|| {
                let beside = u64::from(self.kept_beside_held().max(1));
                let chunks = u32::try_from(weight_seats + 1 + beside).ok()?;
                self.backing_bytes(chunks, placed, activation.saturating_sub(unbacked))
                    .ok()
            })
            .flatten();
        // One working set at the declared context beside the null chunk:
        // its kv pages, its windowed pages and its recurrent record.
        let mut one_slot = u64::from(self.paging.pages_per_slot).min(self.ceiling);
        // A declared context is the model's, not the operator's: until the
        // pool has been stated to the runtime (`self.stated.is_none()`), if a
        // fit — including the post-arming `fit_and_state` refit — does not
        // seat one working set at it beside the programs and bodies, it is
        // served at the longest context the remaining pool seats. An
        // operator-stated `[engine] max_context` (`!self.declared`) is never
        // shortened and is refused by name below.
        if can_shorten_declared_context(self.declared, self.stated.is_some()) {
            // Weights that fit beside a shorter context but not beside this one
            // are held all the same, and the bodies still to arm offered all
            // that is past them: one sequence would reach what they leave. The
            // context is cut to where it sits beside both, if any does.
            let both = |pages: u64| {
                self.working_set(pages, bodies, programs, live, stated, seated)
                    .is_ok_and(|set| set.both)
            };
            let seats = |pages: u64, floor: u64, beside: bool| {
                let Ok(set) = self.working_set(pages, bodies, programs, live, stated, seated)
                else {
                    return false;
                };
                let page = self.pool.page_bytes().max(1);
                let held = set.programs.saturating_add(set.bodies);
                let have = growth_room(free, unbacked, held, page);
                let backs = |grows: u64| {
                    let lacks = grows.saturating_sub(have).saturating_mul(page);
                    yielded(bodies, set.bodies, lacks).is_some_and(|left| left >= floor)
                };
                set.programs >= programs
                    && set.bodies >= floor
                    && (set.both || !beside)
                    && engine::chunk::fit(set.limit, chunk, 0, set.least).is_ok()
                    && (!elastic::mapped_on_demand()
                        || self.grows(set.least, placed, whole).is_ok_and(backs))
            };
            // Never down to a window the rows are read through.
            let shortest = self.paging.window.map_or(1, |window| {
                u64::from(window.tokens / self.paging.page_size.max(1)) + 1
            });
            // (what the bodies took is known once they are armed)
            let floor = if bodies == MEASURING && !settled {
                self.bodies_floor
            } else {
                0
            };
            let weights = !settled && stated.is_none() && self.budget.is_none() && both(shortest);
            let seats = |pages: u64, floor: u64| seats(pages, floor, weights);
            if let Some((fits, beside)) = context_beside(shortest, one_slot, floor, seats) {
                let declared = self.paging.context();
                one_slot = fits;
                self.paging.pages_per_slot = u32::try_from(fits).unwrap_or(u32::MAX);
                let why = if settled {
                    "after arming its graph bodies, the remaining state pool does not seat one \
                     sequence at it"
                } else {
                    "with everything else this load puts on the device resident, the card does \
                     not seat one sequence at it beside the weights it holds, the guests' \
                     programs and the graph bodies"
                };
                say_context_cut(declared, self.paging.context(), why);
                if floor > 0 && !beside {
                    tracing::warn!(
                        "no context leaves its graph bodies the {} MiB the smallest of each kind \
                         take without halving it: they arm in what is left, and fires with no \
                         body run slower",
                        floor >> 20
                    );
                }
            }
        }
        // A declared context the fit cannot seat even shortened is the
        // card's refusal by name, not a residency fault: the load asked the
        // model's context, and the card holds no sequence of it.
        let declared = self.declared;
        let short = |why: String| {
            if declared {
                Fault::Card(why)
            } else {
                Fault::Residency(why)
            }
        };
        let asked = bodies;
        let WorkingSet {
            unheld,
            least,
            need,
            mut bodies,
            programs,
            room,
            limit,
            ..
        } = self
            .working_set(one_slot, bodies, programs, live, stated, seated)
            .map_err(|spare| {
                short(format!(
                    "the card does not hold this deployment's graph bodies: {resident}; past \
                     one working set at the declared context and the weights the pool seats it \
                     has {spare} bytes, and the bodies took {bodies} when this deployment last \
                     armed whole. {}",
                    shorter(self.voxels, self.stills)
                ))
            })?;
        self.unheld = unheld;
        let held = programs.saturating_add(bodies);
        if let (Some(kv), Some(backing)) = (self.stated_kv, stated) {
            kv.admit(room, backing, self.chunks.map_unit())?;
        } else if let Some(budget) = self.budget.filter(|&budget| budget > room) {
            return Err(Fault::Residency(
                engine::fit::Short::Budget { budget, room }.to_string(),
            ));
        }
        // Before arming a fresh range may be reserved anew up to the asked
        // count. Once armed it never moves, fresh or not: the bodies name
        // addresses in it.
        let most = if !settled && !self.pinned && self.chunks.fresh() {
            self.asked_chunks.max(self.chunks.total())
        } else {
            self.chunks.total()
        };
        let fitted = match engine::chunk::fit(limit, chunk, 0, least) {
            Ok(chunks) => chunks.min(most),
            Err(_) if self.budget.is_some() => {
                return Err(Fault::Residency(
                    engine::fit::Short::Sequence {
                        budget: self.budget.unwrap_or(0),
                        least: need,
                    }
                    .to_string(),
                ));
            }
            Err(_) => {
                self.lacked = shortfall(need, activation.saturating_add(held), holds)
                    .max(self.chunks.map_unit());
                return Err(short(format!(
                    "the card does not hold this deployment: {resident}; under the load's \
                     allowance that leaves {room} bytes for the state pool, and one working set \
                     at the declared context needs {need}. {}",
                    shorter(self.voxels, self.stills)
                )));
            }
        };
        // The room counts every backed byte as the pool's to reuse, and a
        // span held elsewhere in the range (the boundary of an earlier fit,
        // a workspace) is not under the chunks fitted. What backing these
        // chunks really asks of the card is counted from the range itself,
        // and the fit is the most chunks whose growth the card holds beside
        // the activation still to back and what is held for the bodies.
        let fitted = if elastic::mapped_on_demand() {
            let page = self.pool.page_bytes().max(1);
            // In whole pages of what is left, counted once: pages of each
            // part rounded apart would come a page short of a claim that
            // is exactly its growth.
            let have = growth_room(free, unbacked, held, page);
            let growth = |chunks: u32| self.grows(chunks, placed, whole);
            let fitted = most_grown(least, fitted, have, page, chunk, growth)?;
            let lacks = (growth(fitted)?.saturating_sub(have)).saturating_mul(page);
            if let Some(left) = yielded(asked, bodies, lacks) {
                bodies = left;
            } else {
                // (past what the bodies still to arm could give)
                self.lacked = if asked == MEASURING {
                    lacks - bodies
                } else {
                    lacks
                };
                return Err(short(format!(
                    "the card does not hold this deployment: {resident}; one working set at the \
                     declared context is {need} bytes of the state pool, and backing it beside a \
                     fire's activation, in map units of {} bytes, takes {} bytes more of the card \
                     than the load has left. {}",
                    self.chunks.map_unit(),
                    self.lacked,
                    shorter(self.voxels, self.stills),
                )));
            }
            fitted
        } else {
            fitted
        };
        self.fitted = fitted;
        // The kv pages the shell's own seats may name: what the chunks hold
        // were every one the kv rows', but those the weights take. Weights
        // the fitted chunks seat whole the runtime holds for the load's life
        // (`store::weights::boot_cache`), whatever the claim was, a stated
        // budget's too, so no kv row ever takes their chunks; counted as the
        // rows', they are pages admission hands out that no chunk backs, and
        // a load filling them starves with nothing to discard. Where they
        // leave less than one working set at the declared context, the
        // pages are what they leave.
        let weights_held = self.weights_within(fitted);
        let kv_chunks = fitted.saturating_sub(weights_held);
        let layout = self.chunks.layout();
        let floor = if kv_chunks >= least {
            one_slot
        } else {
            if settled {
                // The null page is none of a sequence's.
                let reach = pages_in(
                    layout,
                    &self.paging,
                    kv_chunks,
                    u32::from(self.has_record()),
                    1,
                    one_slot,
                );
                tracing::info!(
                    "the weights this card holds whole leave the cache rows {} MiB, \
                     under one sequence at the context asked ({} MiB): one request reaches {} \
                     tokens at most, and one past that is refused. Lower `[engine.memory] \
                     budget_device` to stream the weights and serve longer ones, slower.",
                    (u64::from(kv_chunks) * chunk) >> 20,
                    need >> 20,
                    reach.saturating_mul(u64::from(self.paging.page_size)),
                );
                // Of a context the model declares, what one request reaches
                // is what is served, and a request past it is refused by
                // that bound; one the operator states stands.
                if can_shorten_declared_context(self.declared, self.stated.is_some()) {
                    self.paging.pages_per_slot = u32::try_from(reach).unwrap_or(u32::MAX);
                }
            }
            1
        };
        // A stated pool's pages are counted beside the records it was
        // sized with, as [`StatedKv::of`] counted them.
        let records = self.stated_kv.map_or(0, |kv| kv.records);
        let fits = pages_in(
            layout,
            &self.paging,
            kv_chunks,
            records,
            floor,
            self.ceiling,
        );
        // A pool stated for more than this fit holds keeps the pages of
        // what it stated: the runtime names them, and a count that moved
        // under live tables would not be the one they were laid by.
        if let Some(kv) = self.stated_kv.filter(|kv| kv.pages != fits) {
            let backing = stated.unwrap_or(kv.bytes());
            return Err(kv.short(room, backing, self.chunks.map_unit(), Some(fits)));
        }
        if self.stated.is_none() {
            self.paging.pages = fits;
        }
        // A flat range is one allocation made on its first commit: of the
        // fitted chunks, not of every chunk the asked count reserved.
        // A range mapped on demand only reserves addresses, and a body
        // recorded over it names its base and the activation above it, so
        // it is reserved before the bodies arm for every chunk the card
        // could back were nothing more to arrive: what it has free and
        // what the range has backed, less the activation's prefix a fire
        // backed. The load's last fit backs what the card then has and
        // skips the rest ([`Pools::fit_and_state`]); reserved to this fit
        // alone, that one could never grow past it.
        let flat = !elastic::mapped_on_demand();
        let reserved = if flat || settled {
            fitted
        } else {
            let backable = self
                .pool
                .spare_bytes(0)?
                .saturating_add(self.chunks.backed_bytes())
                .saturating_sub(
                    self.chunks
                        .activation_bytes()
                        .saturating_sub(self.chunks.activation_unheld_bytes()),
                )
                .div_ceil(chunk);
            u32::try_from(backable)
                .unwrap_or(u32::MAX)
                .max(fitted)
                .min(most)
        };
        let reshape = flat || (self.whole_fit && reserved != self.chunks.total());
        // Never once a body names the range ([`Pools::pin`]): reshaped, its
        // planes would lie where the bodies captured over it no longer look.
        if reshape && !self.pinned && self.chunks.fresh() {
            self.chunks.reshape(&mut self.pool, reserved)?;
        }
        self.chunks
            .limit(self.stated.map_or(fitted, |stated| stated.max(fitted)));
        // The runtime admits frames against this watermark, so the pool is
        // pledged it beside what its other arenas hold now: a frame inside
        // it is a frame the fit already sized the card for, and what a fire
        // allocates beside the pool later is not its refusal to answer.
        self.pledge();
        Ok(Fitted {
            asked: self.asked,
            fit: fits,
            room,
            held,
            bodies,
            spare: live.saturating_sub(need).saturating_sub(programs),
            chunks: fitted,
        })
    }

    /// Whether no segment is backed yet: a fit before arming may still
    /// reserve the range anew (its held activation laid again).
    #[must_use]
    pub fn fresh(&self) -> bool {
        self.chunks.fresh()
    }

    /// Where a fire's activation starts: under the state pool's end.
    #[must_use]
    pub fn activation_base(&self) -> u64 {
        self.chunks.activation_base()
    }

    /// Backs the first `bytes` of the activation's span, beside the pool's
    /// budget where `beside` and the budget refuses them.
    pub(crate) fn hold_activation(&mut self, bytes: u64, beside: bool) -> Result<()> {
        match self.chunks.hold_activation(&mut self.pool, bytes, beside)? {
            Commit::Committed => Ok(()),
            refusal => Err(refuse(&self.pool, refusal)),
        }
    }

    /// Reserves the range anew to the fit even where it maps on demand. The
    /// chunks it keeps past the settled fit, under the activation, are
    /// stated to no runtime ([`chunks::Chunks::skip_past`]).
    pub fn fit_range_whole(&mut self) {
        self.whole_fit = true;
    }

    /// The bytes of the activation's span under the pool's end.
    #[must_use]
    pub fn activation_bytes(&self) -> u64 {
        self.chunks.activation_bytes()
    }

    /// Reserves the range anew with `bytes` more of activation
    /// ([`Chunks::widen_activation`]).
    pub(crate) fn widen_activation(&mut self, bytes: u64) -> Result<u64> {
        self.chunks.widen_activation(&mut self.pool, bytes)
    }

    /// Backs `bytes` of the activation's span from `offset` into it.
    pub(crate) fn hold_activation_at(
        &mut self,
        offset: u64,
        bytes: u64,
        beside: bool,
    ) -> Result<()> {
        match self
            .chunks
            .hold_activation_at(&mut self.pool, offset, bytes, beside)?
        {
            Commit::Committed => Ok(()),
            refusal => Err(refuse(&self.pool, refusal)),
        }
    }

    #[must_use]
    pub fn committed_bytes(&self) -> u64 {
        self.chunks.committed_bytes()
    }

    /// Every byte the range has backed: on a flat range, all of it.
    #[must_use]
    pub fn backed_bytes(&self) -> u64 {
        self.chunks.backed_bytes()
    }

    /// The bytes of the activation's span, under the range's end.
    #[must_use]
    pub fn activation_span_bytes(&self) -> u64 {
        u64::from(self.chunks.act_chunks()) * self.chunks.layout().chunk_bytes
    }

    #[must_use]
    pub fn high_water_bytes(&self) -> u64 {
        self.chunks.high_water_bytes()
    }

    #[must_use]
    pub fn state_slot_bytes(&self) -> u64 {
        self.state_bytes
    }
}

/// Whether `Pools::fit` may shorten `pages_per_slot` to fit the remaining
/// state pool: permitted whenever the context is model-declared (`declared`,
/// not explicitly stated by the operator) and the pool has not yet been
/// stated to the runtime (`!stated`, which covers both pre-arming fits and
/// the post-arming `fit_and_state` refit, while still forbidding retroactive
/// shrinking in `settle_fit` after `state_whole`).
#[must_use]
pub(crate) const fn can_shorten_declared_context(declared: bool, stated: bool) -> bool {
    declared && !stated
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declared_context_shortens_until_pool_is_stated_never_when_operator_stated() {
        // Pre-arming and post-arming `fit_and_state` (pool not yet stated to runtime):
        // model-declared context may shrink to fit the remaining pool.
        assert!(can_shorten_declared_context(true, false));
        // Explicitly stated `[engine] max_context` must never shrink (refused by name).
        assert!(!can_shorten_declared_context(false, false));
        // After `state_whole` (`settle_fit`), the runtime already owns the published
        // context and pool geometry, so shrinking is forbidden.
        assert!(!can_shorten_declared_context(true, true));
        assert!(!can_shorten_declared_context(false, true));
    }

    const MIB: u64 = 1 << 20;

    /// A load whose kernels' workspaces came 3 GiB past the card lacks those
    /// and its claim, not the claim alone.
    #[test]
    fn a_fit_lacks_what_was_laid_past_the_card_with_its_claim() {
        let (holds, claim) = (9500 * MIB, 64 * MIB);
        let lacks = |taken: u64| shortfall(claim, taken * MIB, holds) / MIB;
        assert_eq!(lacks(12_572), 3072 + 64);
        assert_eq!(lacks(9480), 44);
        assert_eq!(lacks(4000), 0);
    }

    /// MOSS-TTS Realtime alone at 20 GiB: 6216 MiB past its weights, fires
    /// and staged runs, a page of 16 tokens at 4 MiB. Its declared 32768
    /// tokens are cut to what one sequence takes all of, and no body armed.
    #[test]
    fn a_declared_context_leaves_the_smallest_bodies_their_room() {
        let (whole, live) = (2048, 6216 * MIB);
        let seats = |live: u64| move |pages: u64, floor: u64| pages * 4 * MIB + floor <= live;
        let cut = |floor| context_beside(1, whole, floor * MIB, seats(live));
        assert_eq!(cut(0), Some((1554, true)));
        assert_eq!(cut(200), Some((1504, true)));
        // past half of the context, the context goes first
        assert_eq!(cut(4000), Some((1554, false)));
        // a card that seats the whole of it beside them cuts nothing
        assert_eq!(context_beside(1, whole, 200 * MIB, seats(8400 * MIB)), None);
        // one that seats nothing is refused by the fit, not here
        assert_eq!(context_beside(1, whole, 200 * MIB, seats(MIB)), None);
    }

    /// A tower at 1700 MiB streams its experts: its bodies were held all 635
    /// MiB past its claim and took 174, and a guest's three chunks were never
    /// found in a pool of one. Priced, they leave the pool the rest.
    #[test]
    fn a_streamed_load_holds_its_bodies_their_price_and_no_more() {
        let (chunk, claim, most) = (19_464_192, 80 * MIB, 300 * MIB);
        let live = claim + 635 * MIB;
        let (all, _) = holds(claim, live, MEASURING, 0).expect("held");
        assert_eq!(all, 635 * MIB);
        let held = priced(MEASURING, all, most);
        assert!((live - claim - held) / chunk >= 3, "{held}");
        assert_eq!(priced(MEASURING, 174 * MIB, most), 174 * MIB);
        assert_eq!(priced(500 * MIB, 500 * MIB, most), 500 * MIB, "a record's");
    }

    /// A tower at 1500 MiB has 509 MiB for its pool and its bodies, under one
    /// segment of 1024: stated whole it backed them all and was refused. Of a
    /// room of 8 GiB no segment is more than an eighth.
    #[test]
    fn a_pool_of_less_than_a_segment_is_not_stated_whole() {
        assert!(!states_whole(509 * MIB, 509 * MIB));
        assert!(states_whole(1024 * MIB, 8192 * MIB));
    }

    /// A thinker at 26 GiB: its weights held leave 1769 MiB, where one
    /// sequence at the context asked takes 2624. The claim is the weights'
    /// alone there, so the bodies were offered it all and a sequence reached
    /// 12672 tokens of 99680. Cut to where both sit, it keeps over half.
    #[test]
    fn a_declared_context_is_cut_to_sit_beside_the_weights_held() {
        let (weights, whole, floor) = (17_712 * MIB, 6230, 300 * MIB);
        let live = weights + 1769 * MIB;
        let need = |pages: u64| pages * 2624 * MIB / whole;
        let seats = |beside: bool| {
            move |pages: u64, floor: u64| {
                let need = need(pages);
                let seated = Some(weights + 32 * MIB);
                let claim = claim(need, weights, seated, live, 0, MEASURING);
                live - claim >= floor && (claim >= need + weights || !beside)
            }
        };
        assert_eq!(context_beside(1, whole, floor, seats(false)), None);
        let (fits, beside) = context_beside(1, whole, floor, seats(true)).expect("a cut");
        assert!(beside && fits > whole / 2, "{fits}");
        assert!(need(fits) + weights + floor <= live);
        assert!(need(fits + 1) + weights + floor > live);
    }

    /// A load told never to stream is refused by the key, with what its weights
    /// lack, and one told nothing is not.
    #[test]
    fn a_load_told_to_hold_its_weights_says_what_they_lack() {
        assert!(stays(true, 100 * MIB, 100 * MIB).is_ok());
        assert!(stays(false, 168 * MIB, 100 * MIB).is_ok());
        let why = stays(true, 168 * MIB, 100 * MIB).expect_err("refused");
        let why = why.to_string();
        assert!(why.contains("they lack 68 MiB"), "{why}");
        assert!(why.contains("stream_weights = false"), "{why}");
    }

    /// GLM-5.3-Flash of ten layers on 37 GiB: 1053 chunks of weights in the
    /// 31400 MiB past its weight tier. Laid with 3000 MiB of activation the
    /// pool was left its working set alone, 6 chunks past the first, where the
    /// weights stream through 9. What it lacked, given back, holds them.
    #[test]
    fn a_plan_that_loses_its_held_weights_says_what_holds_them() {
        const CHUNK: u64 = 28_557_312;
        const PAGE: u64 = 2 * MIB;
        let (need, programs) = (7 * CHUNK, 96 * MIB);
        let weights = weights_claim(7, 1053, CHUNK, PAGE);
        let seated = Some(backed(1 + 1053 + 6, CHUNK, PAGE));
        for bodies in [MEASURING, 512 * MIB] {
            let lacks = |live| unheld(need, weights, seated, live, programs, bodies);
            let claims = |live| claim(need, weights, seated, live, programs, bodies);
            let live = (31_400 - 3000) * MIB;
            assert_eq!(claims(live), need, "the working set alone");
            let lacked = lacks(live);
            assert!(lacked > 0 && lacked < 1000 * MIB, "{lacked}");
            assert!(claims(live + lacked) >= weights, "held");
            assert_eq!(claims(live + lacked - 1), need);
            assert_eq!(lacks(live + lacked), 0);
        }
        assert_eq!(
            unheld(need, 0, None, 0, programs, MEASURING),
            0,
            "none to hold"
        );
    }

    /// Two layers read through a window of 4096 tokens leave the voxel
    /// classes the same room at a context of 262144 as at 32768; counted
    /// whole, their rows would take all of it.
    #[test]
    fn a_windowed_kv_row_takes_its_window_of_the_voxel_room() {
        let trace =
            poem_compiler::testing::deployment("llama(layers=2,size=mistral_7b_v0p1)-bf16-kv-bf16")
                .trace(poem_ir::Platform::Cuda);
        let paging = |context| Paging::of(16, context, 4, 1).expect("the paging");
        let whole = least_sequence_bytes(&trace, paging(262_144)).expect("its rows");
        let window = window_of(&trace).expect("its window");
        let room = |context| {
            let sequence = least_sequence_bytes(&trace, paging(context).held(window));
            voxel_room(whole, 90, sequence.expect("its rows"))
        };
        assert_eq!(room(262_144), whole / 100 * 90);
        assert_eq!(room(262_144), room(32_768));
    }

    /// A model of no kv rows whose tables take more than one chunk (an
    /// 82M-parameter speech model's voices and text encoder's: three 8 MiB
    /// chunks beside a working set of the pool's first three, in 32 MiB map
    /// units): the pool fitted to its claim seats every weight chunk past
    /// the first, with one to spare, where the weights' bytes added alone
    /// fitted four chunks and the tables streamed.
    #[test]
    fn a_pool_of_no_kv_rows_seats_a_table_of_several_chunks() {
        let (chunk, unit, least, weight_chunks) = (8 * MIB, 32 * MIB, 3u32, 3u64);
        let need = backed(u64::from(least), chunk, unit);
        let room = need + weights_claim(least, weight_chunks, chunk, unit);
        let fitted = room / unit * unit / chunk;
        // The first chunk seats none ([`Pools::preseat_plan`]).
        assert!(
            1 + weight_chunks < fitted,
            "{fitted} chunks seat the first, {weight_chunks} of weights and one past"
        );
        assert!(
            fitted >= u64::from(least) + weight_chunks,
            "and the working set beside them: {fitted} chunks"
        );
        // A claim already in whole map units is the weights' bytes exactly.
        assert_eq!(weights_claim(least, 8, chunk, unit), 8 * chunk);
    }

    /// A mixture held whole on a tight card: 276 chunks lie in 32 MiB units
    /// already backed and one more takes a unit, past the 3 MiB free.
    /// Stepped down by those bytes the pool stopped at 275, a chunk short
    /// of a request's own state, and refused every one.
    #[test]
    fn a_fit_keeps_every_chunk_a_backed_unit_holds() {
        let (page, chunk) = (2 * MIB, 29_859_840);
        let growth = |chunks: u32| Ok(u64::from(chunks.saturating_sub(276)) * 16);
        let fitted = |least, most| most_grown(least, most, 1, page, chunk, growth).expect("fits");
        assert_eq!(fitted(70, 277), 276);
        assert_eq!(fitted(70, 280), 276);
        assert_eq!(fitted(70, 200), 200);
        assert_eq!(fitted(278, 280), 278, "never under the least");
    }

    /// A 0.6B masked-diffusion speech model of no kv rows on a 48 GB card,
    /// with room for everything: a working set of four 11 MiB chunks, the
    /// weights' 28 beside it. The working set's bytes and the weights' came
    /// to 32 chunks, but backing them grows the range past the activation's
    /// span still to back, so the fit stopped at 29: the first chunk and
    /// the weights' 28, none past them, and the held weights streamed from
    /// the host for the load's life. The claim is what seats them.
    #[test]
    fn a_roomy_fit_claims_the_backing_that_seats_the_weights() {
        let (page, chunk) = (2 * MIB, 11 * MIB);
        let (free, backed, activation, unbacked) = (44_000 * MIB, 0, 1_600 * MIB, 1_600 * MIB);
        let live = free + backed - activation;
        let (need, weights, programs) = (4 * chunk, 28 * chunk, 64 * MIB);
        // The range's pages for the first chunk, the weights' 28 and one
        // past them, from a base the activation's span sits ahead of.
        let growth = 30 * chunk / page + 24;
        let seated = claim_of(growth, page, backed, activation - unbacked);
        assert!(seated > need + weights, "their bytes alone fall short");

        let claimed = claim(need, weights, Some(seated), live, programs, MEASURING);
        let (bodies, programs) = holds(claimed, live, MEASURING, programs).expect("held");
        assert!(
            growth_room(free, unbacked, bodies + programs, page) >= growth,
            "the fit grows the range to the 30 chunks that seat the weights: claimed {} MiB",
            claimed / MIB
        );
        // A card between their bytes and that backing claims their bytes,
        // as before; one byte under them, the working set alone.
        let tight = need + weights + programs;
        assert_eq!(
            claim(need, weights, Some(seated), tight, programs, MEASURING),
            need + weights
        );
        assert_eq!(
            claim(need, weights, Some(seated), tight - 1, programs, MEASURING),
            need
        );
        // A working set wider than that claims its own bytes and the
        // weights', as before.
        let wide = 64 * chunk;
        assert_eq!(
            claim(wide, weights, Some(seated), live, programs, MEASURING),
            wide + weights
        );
    }

    /// gpt-oss-20b on a 16 GB budget of a 48 GB card, as a first boot found the
    /// card: its experts take 768 of the pool's 13 MB chunks and are held,
    /// and one sequence at the declared context takes 960 MiB beside them,
    /// past what the card has. Measured, its bodies took 682 MiB, and the
    /// pool held the experts whole. A first boot, with no record of the
    /// bodies, claimed the working set alone: the bodies' allowance took the
    /// rest, the pool held 73 of the 768 weight chunks, and the experts
    /// streamed for the boot's life.
    #[test]
    fn a_measuring_fit_claims_the_weights_it_holds() {
        let (page, chunk) = (2 * MIB, 13_236_480);
        // The range's backing past the activation's span and the fires'
        // span still to back, as the card stood.
        let (free, backed, activation, unbacked) =
            (11_390_459_904, 503_316_480, 728_006_400, 235_705_856);
        let live = free + backed - activation;
        let (need, weights, programs) = (960 * MIB, 768 * chunk, 0);
        // The range's pages for the first chunk, the weights' 768 and one
        // past them, in whole map units from its base.
        let growth = 4864;
        let seated = claim_of(growth, page, backed, activation - unbacked);
        assert!(
            live < need + weights + programs,
            "the working set does not fit beside them"
        );

        let claimed = claim(need, weights, Some(seated), live, programs, MEASURING);
        let (bodies, programs) = holds(claimed, live, MEASURING, programs).expect("held");
        assert!(
            growth_room(free, unbacked, bodies + programs, page) >= growth,
            "the fit grows the range to the 770 chunks that seat the weights: claimed {} MiB",
            claimed / MIB
        );
        assert!(
            bodies >= 682 * MIB,
            "the bodies arm in what is left: {} MiB",
            bodies / MIB
        );

        // A recorded figure claims as before: the working set, the bodies'
        // figure held past it, the pool the rest.
        assert_eq!(
            claim(need, weights, Some(seated), live, programs, 682 * MIB),
            need
        );
        // Room for both: the working set and the weights, whatever the
        // bodies.
        let roomy = need + weights + programs;
        assert_eq!(
            claim(need, weights, Some(seated), roomy, programs, MEASURING),
            need + weights
        );
        // A card that holds not even the weights streams them, as does a
        // range that cannot grow to them.
        assert_eq!(
            claim(need, weights, Some(seated), weights, programs, MEASURING),
            need
        );
        assert_eq!(claim(need, weights, None, live, programs, MEASURING), need);
    }

    /// What the fit counts of a plan, one working set and its activation, is
    /// no less than the pool backs to start on it: of 24 MiB chunks, wherever
    /// the state's range ends and whichever unit it is mapped in, the units
    /// either touches. A video model's fit under 20 GiB counted its set in
    /// units of 26 MiB where the pool mapped 32, and was refused for 16 MiB.
    #[test]
    fn a_plan_is_counted_no_less_than_the_pool_backs_of_it() {
        use crate::store::{most_backed, span_backed};
        const MIB: u64 = 1 << 20;
        let (chunk, units) = (24 * MIB, (24 * MIB, 32 * MIB));
        for (set, act) in [(123, 131), (123, 139), (3, 1)] {
            let counted =
                most_backed(set * chunk, units) + span_backed(act * chunk - MIB, chunk, units);
            for unit in (24..=32).step_by(2).map(|unit| unit * MIB) {
                for total in set..set + 64 {
                    let state = (set * chunk).div_ceil(unit);
                    let (from, to) = (total * chunk / unit, ((total + act) * chunk).div_ceil(unit));
                    let backed = (state + (to - from.max(state))) * unit;
                    assert!(backed <= counted, "{unit} {total}: {backed} of {counted}");
                }
            }
        }
        assert_eq!(super::backed(123, chunk, 30 * MIB), 2970 * MIB);
        assert!(most_backed(123 * chunk, units) >= 2976 * MIB);
    }

    /// A video model's load under 20 GiB on an L40S: 182 chunks of 24 MiB lie
    /// under its activation of 126, so the arena's prefix is backed from the
    /// middle of a 32 MiB unit, 16 MiB of it none of the span's. The bodies,
    /// held all the card had past the claim, left backing it those 16 short,
    /// and the load was refused with 150 to spare: they give them. Bodies
    /// measured, or a card with less than that, do not.
    #[test]
    fn bodies_still_to_arm_give_what_backing_the_claim_takes_past_it() {
        const MIB: u64 = 1 << 20;
        let (chunk, unit) = (24 * MIB, 32 * MIB);
        let lacks = 182 * chunk % unit;
        assert_eq!(lacks, 16 * MIB);
        let claim = super::backed(123, chunk, unit);
        let live = 6150 * MIB - 126 * chunk;
        let (bodies, _) = holds(claim, live, MEASURING, 0).expect("held");
        assert_eq!(bodies, 150 * MIB);
        assert_eq!(yielded(MEASURING, bodies, lacks), Some(134 * MIB));
        assert_eq!(yielded(MEASURING, 8 * MIB, lacks), None);
        assert_eq!(yielded(512 * MIB, 512 * MIB, lacks), None);
        assert_eq!(yielded(512 * MIB, 512 * MIB, 0), Some(512 * MIB));
    }
}
