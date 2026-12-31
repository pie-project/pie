use engine::fire::{FoldLen, Masking, RsReset, RsVerb};
use engine::frame::{Demand, Shell as FrameShell};
use engine::rs::{LaneFold, WindowSpan};
use poem_exec::fire::rings;
use poem_exec::fire::rows::{Memory, ReadOut, Reads, RowPlan, Stated, Writes, indices, ints};
use poem_exec::fire::{FireDescriptor, Lane as FireLane, compose_axes_at};

use crate::error::{Fault, Result};
use crate::record;
use crate::run::RsMove;
use crate::store::kv::{self, Seat};
use crate::window::Windows;

use super::{
    Enqueued, InputFeedPlan, MROPE_COORDS, Media, MergeLand, PATCH_ROUTE_DROP, Prepared, RsFire,
    Seated, Settled, Shell, StepView, VoxelFeedPlan,
};

const WINDOWS_MEMO: usize = 8;

/// A fire's lanes as the row plan reads them, in the composition's order.
struct LaneRows<'i> {
    seats: &'i [Seat],
    tables: &'i [std::borrow::Cow<'i, [u32]>],
    /// Per window list, per lane: its pages.
    window_tables: &'i [Vec<Vec<u32>>],
    turned: &'i [Vec<u32>],
    placed: &'i [Option<[Vec<u32>; 2]>],
    /// The page a beam's rows name until the device says theirs.
    stand_in: Option<u32>,
}

impl Shell {
    /// What a lane of class `class` reads out, `named` the rows it states.
    fn reads_out<'r>(&self, class: u32, named: Option<&'r [u32]>) -> Reads<'r> {
        match named {
            None => Reads::Last,
            // (read at its own rows, nothing gathers them, and beside another
            // request's lane of a readout plane they would pass its ceiling)
            Some(named) if self.exports.rows_in_place(class as usize) => Reads::InPlace(named),
            Some(named) => Reads::Named(named),
        }
    }

    /// The fire's rows worked out ([`RowPlan`]) for each of the load's page
    /// tables.
    fn row_plan(
        &self,
        composition: &poem_exec::fire::Composition,
        lanes: &[Seated<'_>],
        media: &[Option<&Media<'_>>],
        beams: &[Option<usize>],
        rows: &LaneRows<'_>,
    ) -> Result<RowPlan> {
        let paging = self.pools.paging();
        // (a lane that names no pages keeps its slot's own run of them)
        let runs = (rows.seats.iter().zip(rows.tables))
            .map(
                |(seat, table)| match table.is_empty() && !seat.kv_less && self.page_tables > 0 {
                    true => paging.run(seat.slot, seat.have.saturating_add(seat.rows)),
                    false => Ok(Vec::new()),
                },
            )
            .collect::<std::result::Result<Vec<Vec<u32>>, _>>()?;
        let list = |at: usize| match rows.tables[at].is_empty() {
            true => runs[at].as_slice(),
            false => &*rows.tables[at],
        };
        let held: Vec<Vec<&[u32]>> = (0..rows.seats.len())
            .map(|at| {
                (0..self.page_tables)
                    .map(|table| match self.pools.geometry_window(table) {
                        Some(window) => (rows.window_tables.get(window))
                            .map_or(&[][..], |lists| lists[at].as_slice()),
                        None => list(at),
                    })
                    .collect()
            })
            .collect();
        let page_sizes = vec![paging.page_size; self.page_tables];
        let window = poem_exec::store::kv::declared_window(&self.trace);
        let plan = RowPlan::of(composition, &page_sizes, |at, row| {
            let source = row.source as usize;
            let seated = &lanes[source];
            let writes = match &rows.placed[at] {
                _ if seated.pageless => Writes::windowed(0, rows.seats[at].have, window),
                _ if beams[source].is_some() => Writes::Device {
                    from: seated.folded / paging.page_size.max(1),
                    stand_in: rows.stand_in,
                },
                Some([pages, offsets]) => Writes::Stated {
                    pages,
                    offsets,
                    of: list(at),
                    page_size: paging.page_size,
                },
                None => Writes::Behind,
            };
            let shot = media.get(source).copied().flatten();
            Stated {
                memory: if seated.kv_less {
                    Memory::Nothing
                } else {
                    Memory::Kept {
                        have: rows.seats[at].have,
                        pages: &held[at],
                        without: &[],
                        writes,
                    }
                },
                set: (seated.set, seated.folded),
                positions: &rows.turned[at],
                triples: shot
                    .filter(|_| self.mrope_seat)
                    .map_or(&[][..], |shot| shot.token_positions),
                ends: shot
                    .filter(|_| self.ends_seat)
                    .map_or(&[][..], |shot| shot.ends),
                reads: self.reads_out(row.class, seated.readout),
            }
        })?;
        // (lanes seated by slot, as the fires a load arms, may share one)
        let seated_by_slot = |(seat, table): (&Seat, &std::borrow::Cow<'_, [u32]>)| {
            !seat.kv_less && table.is_empty()
        };
        if cfg!(debug_assertions)
            && !self.arming
            && !rows.seats.iter().zip(rows.tables).any(seated_by_slot)
        {
            (plan.check()).map_err(|why| Fault::program("fire::rows", why))?;
        }
        Ok(plan)
    }
}

pub(super) struct WindowsMemo {
    tables: [poem_exec::fire::WindowTable; 3],
    indptr_host: Vec<i32>,
    bucket: u32,
    copies: bool,
    windows: Windows,
    /// Shared with the steps it serves: a fresh prompt's table is megabytes
    /// of carve, and a copy a step cost a millisecond where its pages
    /// faulted.
    packed: std::sync::Arc<Vec<i32>>,
}

impl FrameShell for Shell {
    type Step<'a> = StepView<'a>;
    type Prepared<'a> = Prepared<'a>;
    type Enqueued<'a> = Enqueued<'a>;
    type Settled = Settled;
    type Error = Fault;

    fn prepare<'a>(
        &mut self,
        step: StepView<'a>,
        prev: Option<&Prepared<'a>>,
    ) -> Result<Prepared<'a>>
    where
        Self: 'a,
    {
        let _ = prev;
        // A step refused here fires nothing: what its lanes' device-counted
        // folds left ahead goes back to where the step found it.
        let ahead = self.rs_ahead.clone();
        // Nor does it carry any set's written end.
        let written = self.written.clone();
        // Its prologues run ahead began it (`resolve_step_control`).
        if !self.skip_next_prologues {
            self.prologues.begin();
        }
        let built = crate::kernels_cuda::tally::counts().built;
        let prepared = self.prepare_step(step);
        self.count_built_in_fire(built);
        // The prologues run ahead were this step's, refused before it took
        // them or not: the next step runs its own.
        self.skip_next_prologues = false;
        if let Err(fault) = &prepared {
            self.rs_ahead = ahead;
            self.written = written;
            // Refused lanes are refused after the prologues ran: the passes
            // beside them, submitted again, run theirs once; a prologue that
            // did not commit runs again.
            if let Some(refused) = fault.refused_lanes() {
                for fault in &self.guest_faults {
                    self.prologues.faulted(fault.instance);
                }
                self.prologues.refused(&refused);
            }
        }
        prepared
    }

    fn enqueue<'a>(&mut self, prepared: Prepared<'a>) -> Result<Enqueued<'a>>
    where
        Self: 'a,
    {
        let mut p = prepared;
        let slot = p
            .slot
            .take()
            .expect("a `Prepared` holds its staging slot until `enqueue` borrows it");
        let built = crate::kernels_cuda::tally::counts().built;
        let enqueued = self.enqueue_on(&mut p, &slot);
        self.count_built_in_fire(built);
        match enqueued {
            Ok((launches, readback)) => {
                p.slot = Some(slot);
                Ok(Enqueued {
                    prepared: p,
                    launches,
                    readback,
                })
            }
            Err(fault) => {
                let _ = self.device.synchronize();
                drop(slot);
                Err(fault)
            }
        }
    }

    fn settle<'a>(&mut self, enqueued: Enqueued<'a>) -> Result<Settled>
    where
        Self: 'a,
    {
        self.settle_step(enqueued, None)
    }
}

impl Shell {
    /// Counts what this thread built since `before` (the kernels' tally) as
    /// built on a serving fire's path: an instantiation no walk of the load
    /// resolved (`engine::live::Tally::BuiltInFire`). An arming fire, and
    /// any before the load sealed its bodies, builds as the load does.
    pub(super) fn count_built_in_fire(&mut self, before: u64) {
        if self.arming || !self.cache.bodies_sealed() {
            return;
        }
        let built = crate::kernels_cuda::tally::counts().built - before;
        if built == 0 {
            return;
        }
        self.live.tally(engine::live::Tally::BuiltInFire, built);
        let total = self.live.tallied(engine::live::Tally::BuiltInFire);
        if total.is_power_of_two() || built >= total {
            tracing::warn!(
                "a serving fire built {built} kernel instantiation(s) no \
                 walk of the load resolved; {total} so far (Tally::BuiltInFire). Every one a \
                 fire can reach is built before ready"
            );
        }
    }
}

fn stated_fold(len: FoldLen, lane: usize, port: Option<&[u32]>) -> Result<u32> {
    Ok(match len {
        FoldLen::Host(n) => n,
        FoldLen::Device => {
            let cells = port.ok_or_else(|| {
                Fault::program(
                    "serve::rs",
                    format!(
                        "lane {lane} states a device-resident fold length, and the program \
                         attached to it resolved no `fold` port"
                    ),
                )
            })?;
            fold_cell(cells, lane).ok_or_else(|| {
                Fault::program(
                    "serve::rs",
                    format!(
                        "lane {lane} states a device-resident fold length on a `fold` port \
                         whose cell carries {} entries",
                        cells.len()
                    ),
                )
            })?
        }
    })
}

/// Lane `lane`'s fold in a `fold` port's cell: a cell of one entry states
/// every lane's fold, a longer one a fold a lane, and a lane past it none.
fn fold_cell(cells: &[u32], lane: usize) -> Option<u32> {
    match cells {
        [every] => Some(*every),
        cells => cells.get(lane).copied(),
    }
}

/// The pages of a lane's rs buffer its fire names, of `tokens` rows each:
/// from the one its first replayed or own row lies in through its last. Its
/// kernels read their addresses with no bound of their own.
fn buffer_pages(
    reads: &[std::ops::Range<u32>],
    own: std::ops::Range<u32>,
    tokens: u32,
) -> std::ops::Range<usize> {
    let spans = || reads.iter().chain(std::iter::once(&own));
    let first = spans().map(|span| span.start).min().unwrap_or(0) / tokens;
    let end = spans().map(|span| span.end).max().unwrap_or(0);
    first as usize..end.div_ceil(tokens).max(first + 1) as usize
}

fn narrow(n: u64) -> i32 {
    i32::try_from(n).unwrap_or(i32::MAX)
}

/// What a class of a body's ladder reads out at its rung.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BodyReads {
    /// Its lanes' last rows, through the readout plane: one a lane.
    Last,
    /// A drafter's verify (a class no plain request lands): a row it checks
    /// a lane, up to the readouts a lane takes, through the readout plane.
    Verify,
    /// Every row of its rung, off a tokens-shaped plane.
    Rows,
}

/// The readout rows a body carries, and what makes them up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BodyReadouts {
    last: u32,
    verified: u32,
    every: u32,
    ceiling: u32,
}

/// The readout rows a body of `reads` (each class's reading at its rung)
/// carries. The readout plane's rows (last rows and verified rows) are the
/// lanes', which every class of the fire shares: summed over the classes,
/// they are capped once at `plane`, the rows the arena lays the plane for,
/// so the carve never passes the slot. Rows read off a tokens-shaped plane
/// add on; no readout passes the fire's `bucket`.
fn body_readouts(
    reads: &[(BodyReads, u32)],
    lane_ceiling: u32,
    max_lanes: u32,
    per_lane: u32,
    plane: u32,
    bucket: u32,
) -> BodyReadouts {
    let (mut last, mut verified, mut every) = (0u32, 0u32, 0u32);
    for &(reads, rung) in reads {
        match reads {
            BodyReads::Last => last += rung.min(lane_ceiling),
            BodyReads::Verify => verified += rung.min(lane_ceiling.saturating_mul(per_lane)),
            BodyReads::Rows => every += rung,
        }
    }
    let readout = (last.min(max_lanes) + verified).min(plane);
    BodyReadouts {
        last,
        verified,
        every,
        ceiling: (readout + every).min(bucket),
    }
}

/// The rows a fire's kernels write through its readout plane: a readout as
/// tall as the fire is launched at the fire's bucket, so the plane must
/// hold the bucket, not only the rows read out.
/// A fire that reads nothing out (an idle expert-parallel rank's) writes
/// nothing through it.
fn readout_extent(rows: u32, bucket: u32, readouts: usize) -> u64 {
    if readouts == 0 {
        return 0;
    }
    let pad = crate::kernels_cuda::Pad { rows, bucket };
    u64::from(pad.extent(u32::try_from(readouts).unwrap_or(u32::MAX)))
}

impl Shell {
    /// Prepares a step: its lanes' pages, records and tables, ahead of its
    /// fire.
    #[inline]
    fn prepare_step<'a>(&mut self, step: StepView<'a>) -> Result<Prepared<'a>> {
        let StepView {
            lanes,
            cleared,
            attachments,
            media,
            shape,
            ..
        } = step;
        let arming = self.arming;
        let copies = self.copies;
        let tapped = lanes.iter().any(|seated| seated.tap.is_some());
        if tapped && (arming || !self.taps_kv()) {
            return Err(Fault::Unsupported(
                "a lane asks for a tap, and this load reads no layer out as it goes".to_string(),
            ));
        }

        for (index, attached) in attachments.iter().enumerate() {
            if attached.lane as usize >= lanes.len() {
                return Err(Fault::program(
                    "serve::prepare",
                    format!(
                        "attachment {index} names lane {} of the {} this fire has",
                        attached.lane,
                        lanes.len()
                    ),
                ));
            }
            if attachments[..index]
                .iter()
                .any(|earlier| earlier.instance == attached.instance)
            {
                return Err(Fault::program(
                    "serve::prepare",
                    format!(
                        "instance {} is attached twice to one fire, at attachment \
                         {index}; a program's stages are one pass with one commit, so \
                         firing it twice would gate against cursors the first pass \
                         already advanced",
                        attached.instance
                    ),
                ));
            }
        }

        // The lanes an attachment's pass spans.
        let span = |attached: &super::Attached| {
            let first = (attached.lane as usize).min(lanes.len());
            let end = first
                .saturating_add(attached.lanes as usize)
                .min(lanes.len());
            &lanes[first..end]
        };
        let can_runahead = self.runahead.runs_ahead()
            && attachments.iter().all(|attached| {
                match self.programs.geometry_of(attached.instance) {
                    None | Some(eta_ir::registry::GeometryClass::Host) => true,
                    Some(eta_ir::registry::GeometryClass::DecodeEnvelope) => {
                        self.programs
                            .token_device_source(attached.instance)
                            .is_some()
                            && !self.programs.reads_mask_on_host(attached.instance)
                            && lanes.get(attached.lane as usize).is_some_and(|seated| {
                                seated.lane.tokens.len() == 1
                                    && !matches!(
                                        seated.rs,
                                        RsVerb::Buffer {
                                            fold: FoldLen::Device,
                                            ..
                                        }
                                    )
                            })
                    }
                    Some(eta_ir::registry::GeometryClass::DeviceGeometry) => false,
                }
            });

        // A device-carried descriptor is read off its ring on the host, so owed
        // epilogues writing a ring this fire resolves settle first; one feeding only
        // device copies (a draft into the next verify) leaves the fire free.
        let resolves_owed = |owed: &super::GuestBatch| {
            let puts: std::collections::HashSet<usize> = owed
                .instances()
                .flat_map(|instance| self.programs.shared_puts(instance))
                .collect();
            attachments.iter().any(|attached| {
                self.programs
                    .host_resolved_rings(attached.instance)
                    .iter()
                    .any(|ring| puts.contains(ring))
            })
        };
        if !can_runahead
            && self.owed.iter().any(resolves_owed)
            && attachments.iter().any(|attached| {
                self.programs
                    .geometry_of(attached.instance)
                    .is_some_and(|class| class != eta_ir::registry::GeometryClass::Host)
            })
        {
            self.reap_guests_at("prepare")?;
        }
        super::btrace::mark("reap");
        // A prologue that moves a channel runs before the ports resolve.
        if !std::mem::take(&mut self.skip_next_prologues) {
            self.prologue(attachments, |attached| {
                attached.pass(|lane| {
                    let seated = lanes.get(lane as usize)?;
                    let lane = &seated.lane;
                    Some((lane.slot, lane.tokens, seated.positions))
                })
            })?;
        }
        super::btrace::mark("prologue");
        let mut resolved: Vec<engine::ports::Envelope> = Vec::new();
        let mut token_src_of: Vec<Option<(u64, u32)>> = vec![None; lanes.len()];
        let mut envelope_of: Vec<Option<(usize, usize)>> = vec![None; lanes.len()];
        let mut fold_at: Vec<Option<u64>> = vec![None; lanes.len()];
        // A decode envelope's mask the device carries: each lane's rows of its
        // cell, `(address, keys)` in bool bytes a row.
        let mut mask_src_of: Vec<Option<(u64, u32)>> = vec![None; lanes.len()];
        // The lanes whose positions the program computes on the device.
        let mut positions_on_device = vec![false; lanes.len()];
        // A decode envelope's beam groups (`serve::pages`): each one's lanes,
        // its parents cell and its state; and each lane's group.
        let mut page_groups: Vec<super::pages::PageGroup> = Vec::new();
        let mut group_of: Vec<Option<usize>> = vec![None; lanes.len()];
        // Each beam's entry of the fire's beam rows (`channel::RsRows`):
        // its group's first, then the group's beams in order.
        let mut beam_row: Vec<u32> = vec![0; lanes.len()];
        let mut beam_rows = 0u32;
        for attached in attachments {
            let first = attached.lane as usize;
            let src = self.programs.token_device_source(attached.instance);
            let envelope_class = self.programs.geometry_of(attached.instance)
                == Some(eta_ir::registry::GeometryClass::DecodeEnvelope);
            let spanned = span(attached);
            if self
                .programs
                .resolves(attached.instance, eta_ir::registry::Port::Positions)
            {
                positions_on_device[first..first + spanned.len()].fill(true);
            }
            // A decode envelope's device-carried tokens span the lanes of its
            // pass, a lane's rows each; a class that places its own lanes
            // carries them whole, at its first.
            if !envelope_class {
                if first < lanes.len() {
                    token_src_of[first] = src;
                }
            } else if let Some((src, native)) = src {
                let rows: u32 = spanned
                    .iter()
                    .map(|seated| seated.lane.tokens.len() as u32)
                    .sum();
                if rows * 4 != native {
                    return Err(Fault::program(
                        "serve::prepare",
                        format!(
                            "instance {} carries {} token(s) on the device and its pass's {} \
                             lane(s) carry {rows} row(s); a decode envelope's tokens span its \
                             lanes' rows",
                            attached.instance,
                            native / 4,
                            spanned.len()
                        ),
                    ));
                }
                let mut at = 0u32;
                for (lane, seated) in spanned.iter().enumerate() {
                    let bytes = seated.lane.tokens.len() as u32 * 4;
                    token_src_of[first + lane] = Some((src + u64::from(at), bytes));
                    at += bytes;
                }
            }
            if let Some((mask_src, native)) = self.programs.mask_device_source(attached.instance) {
                let rows: u32 = spanned
                    .iter()
                    .map(|seated| seated.lane.tokens.len() as u32)
                    .sum();
                if rows == 0 || native % rows != 0 {
                    return Err(Fault::program(
                        "serve::prepare",
                        format!(
                            "instance {} carries its attention mask on the device in a \
                             {native}-byte cell and its {} lane(s) carry {rows} row(s); a \
                             mask holds a row of keys a row",
                            attached.instance,
                            spanned.len()
                        ),
                    ));
                }
                let keys = native / rows;
                let mut at = 0u32;
                for (lane, seated) in spanned.iter().enumerate() {
                    mask_src_of[first + lane] = Some((mask_src + u64::from(at * keys), keys));
                    at += seated.lane.tokens.len() as u32;
                }
            }
            if envelope_class
                && let Some((parents, native)) =
                    self.programs.parents_device_source(attached.instance)?
            {
                let Some((state, layout)) = self.programs.beam_state(attached.instance) else {
                    return Err(Fault::program(
                        "serve::prepare",
                        format!(
                            "instance {} states parents and holds no beam state",
                            attached.instance
                        ),
                    ));
                };
                if native != layout.lanes * 4 || spanned.len() as u32 != layout.lanes {
                    return Err(Fault::program(
                        "serve::prepare",
                        format!(
                            "instance {} states parents for {} beam(s) in a {native}-byte cell \
                             and runs {} lane(s); every beam runs every fire",
                            attached.instance,
                            layout.lanes,
                            spanned.len()
                        ),
                    ));
                }
                for lane in 0..spanned.len() {
                    group_of[first + lane] = Some(page_groups.len());
                    beam_row[first + lane] = beam_rows + lane as u32;
                }
                page_groups.push(super::pages::PageGroup {
                    instance: attached.instance,
                    parents,
                    state,
                    layout,
                    rows_at: beam_rows,
                    lanes: Vec::new(),
                });
                beam_rows += spanned.len() as u32;
            }
            if can_runahead && envelope_class {
                if first < lanes.len() {
                    fold_at[first] = self
                        .programs
                        .fold_device_source(attached.instance)
                        .map(|(cell, _)| cell);
                }
                continue;
            }
            let Some(mut envelope) = self.programs.envelope(attached.instance)? else {
                continue;
            };
            envelope.host_rows = lanes
                .iter()
                .skip(first)
                .take(attached.lanes.max(1) as usize)
                .map(|seated| seated.lane.tokens.len() as u32)
                .collect();
            let carried = envelope.lanes();
            // The ports state this attachment's lanes alone: one describing
            // more would set the next lanes' positions and slots.
            let owned = attached.lanes.max(1);
            if carried > owned as usize {
                return Err(Fault::Overreach {
                    instance: attached.instance,
                    lanes: attached.lane..attached.lane.saturating_add(owned),
                    carried,
                });
            }
            // The ids its ports resolve on the host are embedded as they
            // are: one past the token table would read another row.
            if let (Some(vocab), Some(tokens)) = (self.vocab, envelope.tokens.as_deref())
                && let Some(what) = engine::ports::out_of_range(tokens, vocab)
            {
                return Err(Fault::Untabled {
                    instance: attached.instance,
                    lanes: attached.lane..attached.lane.saturating_add(owned),
                    what,
                });
            }
            if first + carried > lanes.len() {
                return Err(Fault::program(
                    "serve::prepare",
                    format!(
                        "instance {} is attached at lane {first} and its `embed_indptr` \
                         port describes {carried} lane(s), which runs past the {} this \
                         fire carries",
                        attached.instance,
                        lanes.len()
                    ),
                ));
            }
            let held = resolved.len();
            for lane in 0..carried {
                if envelope_of[first + lane].is_some() {
                    return Err(Fault::program(
                        "serve::prepare",
                        format!(
                            "lane {} is claimed by two attached instances; a lane's \
                             descriptor ports have one author",
                            first + lane
                        ),
                    ));
                }
                envelope_of[first + lane] = Some((held, lane));
            }
            resolved.push(envelope);
        }

        let page_tokens = self.pools.paging().page_size.max(1);
        let mut device_pages: Vec<Option<Vec<u32>>> = vec![None; lanes.len()];
        let mut device_window: Vec<Option<Vec<u32>>> = vec![None; lanes.len()];
        let mut device_writes: Vec<Option<(Vec<u32>, Vec<u32>)>> = vec![None; lanes.len()];
        let mut device_masks: Vec<Option<Masking>> = vec![None; lanes.len()];
        let mut lane_rows: Vec<u32> = lanes
            .iter()
            .map(|seated| seated.lane.tokens.len() as u32)
            .collect();
        for source in 0..lanes.len() {
            let Some((held, at)) = envelope_of[source] else {
                continue;
            };
            let ports = resolved[held].lane(at, source)?;
            let table = lanes[source].translation;
            let translate = |page: u32, port: &str| -> Result<u32> {
                table.get(page as usize).copied().ok_or_else(|| {
                    Fault::program(
                        "serve::prepare",
                        format!(
                            "lane {source}'s `{port}` port names working-set page {page} and the \
                             table this fire was handed maps {} page(s); a guest holds relative \
                             indexes and the pool's ids are the runtime's, so an index past the \
                             table addresses somebody else's cache",
                            table.len()
                        ),
                    )
                })
            };
            if ports.owns_slots() {
                lane_rows[source] = ports.rows();
            }
            let rows = lane_rows[source] as usize;
            if let (Some(slots), Some(reach)) = (ports.slots(rows)?, ports.reach(rows)?) {
                let relative: Vec<u32> = (0..reach.div_ceil(page_tokens)).collect();
                device_pages[source] = Some(
                    relative
                        .iter()
                        .map(|&page| translate(page, "slots"))
                        .collect::<Result<Vec<u32>>>()?,
                );
                let window = lanes[source].window;
                if !window.is_empty() {
                    device_window[source] = Some(
                        relative
                            .iter()
                            .map(|&page| window.get(page as usize).copied().unwrap_or(0))
                            .collect(),
                    );
                }
                // The table is the working set's whole, to read through: a
                // row lands only in the slots the lane may write.
                let writable = lanes[source].folded..lanes[source].write_end;
                if let Some(why) = engine::fire::misplaced_write(writable, slots) {
                    return Err(Fault::KvWrite {
                        lane: source as u32,
                        why,
                    });
                }
                device_writes[source] = Some((
                    slots
                        .iter()
                        .map(|&slot| translate(slot / page_tokens, "slots"))
                        .collect::<Result<Vec<u32>>>()?,
                    slots.iter().map(|&slot| slot % page_tokens).collect(),
                ));
            }
            if let Some((cells, stride)) = ports.mask(rows)? {
                if rows != 1 {
                    return Err(Fault::program(
                        "serve::prepare",
                        format!(
                            "lane {source} resolves its attention mask from a channel and \
                             carries {rows} query rows; the expansion intersects each row \
                             with the order the cache is written in, and a lane that \
                             states its own slots has no such order this shell can derive"
                        ),
                    ));
                }
                device_masks[source] = Some(engine::ports::from_dense(cells, stride));
            }
        }

        // Each lane's clips (its first shot), and every shot it submits: one
        // a voxel input it lays from the host, each over the same clips.
        let mut clips_of: Vec<Option<crate::voxels::Clips<'_>>> = vec![None; lanes.len()];
        let mut shots_of: Vec<Vec<crate::voxels::Clips<'_>>> = vec![Vec::new(); lanes.len()];
        for shot in step.voxels {
            let at = shot.lane as usize;
            if at >= lanes.len() {
                return Err(Fault::VoxelPayload {
                    lane: shot.lane,
                    what: "the lane index is past the submission",
                });
            }
            if let Some(first) = clips_of[at]
                && (first.clips != shot.clips
                    || shots_of[at].iter().any(|held| held.input == shot.input))
            {
                return Err(Fault::VoxelPayload {
                    lane: shot.lane,
                    what: "a lane's clips are one submission, and each voxel input it lays \
                           one payload over them",
                });
            }
            if shot.clips.iter().any(|b| b.contains(&0)) {
                return Err(Fault::VoxelPayload {
                    lane: shot.lane,
                    what: "a clip's box has a zero side",
                });
            }
            clips_of[at].get_or_insert(*shot);
            shots_of[at].push(*shot);
        }

        let row_bytes = self.patch_seat.map_or(0, |seat| seat.row_bytes);
        let mut media_of: Vec<Option<&Media<'_>>> = vec![None; lanes.len()];
        for shot in media {
            let at = shot.lane as usize;
            if at >= lanes.len() {
                return Err(Fault::program(
                    "serve::prepare",
                    format!(
                        "images were submitted for lane {at} and this fire carries {}",
                        lanes.len()
                    ),
                ));
            }
            if media_of[at].is_some() {
                return Err(Fault::program(
                    "serve::prepare",
                    format!(
                        "lane {at} was handed two media rows, and a lane's images are one \
                         concatenation with one patch order"
                    ),
                ));
            }
            let patch_rows: u64 = shot.rows.iter().map(|&rows| u64::from(rows)).sum();
            let need = patch_rows * row_bytes;
            if need != shot.patches.len() as u64 || patch_rows != shot.routes.len() as u64 {
                return Err(Fault::PatchPayload {
                    lane: shot.lane,
                    need,
                    have: shot.patches.len() as u64,
                });
            }
            if shot.positions.len() as u64 != patch_rows * MROPE_COORDS as u64 {
                return Err(Fault::PatchPayload {
                    lane: shot.lane,
                    need: patch_rows * MROPE_COORDS as u64,
                    have: shot.positions.len() as u64,
                });
            }
            if !shot.token_positions.is_empty()
                && shot.token_positions.len() as u64
                    != u64::from(lane_rows[at]) * MROPE_COORDS as u64
            {
                return Err(Fault::PatchPayload {
                    lane: shot.lane,
                    need: u64::from(lane_rows[at]) * MROPE_COORDS as u64,
                    have: shot.token_positions.len() as u64,
                });
            }
            if !shot.marks.is_empty() && shot.marks.len() as u64 != u64::from(lane_rows[at]) {
                return Err(Fault::PatchPayload {
                    lane: shot.lane,
                    need: u64::from(lane_rows[at]),
                    have: shot.marks.len() as u64,
                });
            }
            let grids_owed = shot.rows.len() as u64 * MROPE_COORDS as u64;
            if shot.grids.len() as u64 != grids_owed {
                return Err(Fault::PatchPayload {
                    lane: shot.lane,
                    need: grids_owed,
                    have: shot.grids.len() as u64,
                });
            }
            let rows = lane_rows[at];
            let drop = self.drops_patch_rows;
            if let Some((j, &route)) = shot.routes.iter().enumerate().find(|&(_, &route)| {
                !(drop && route == PATCH_ROUTE_DROP) && (route < 0 || route as u32 >= rows)
            }) {
                return Err(Fault::from(poem_exec::Error::Fire(
                    poem_exec::fire::Fault::PatchRoute {
                        at: j as u32,
                        route,
                        rows,
                    },
                )));
            }
            media_of[at] = Some(shot);
        }

        super::btrace::mark("ports");
        let stamp_word = |mut word: u64, rows: u32| -> u64 {
            if arming {
                return word;
            }
            if let Some(bit) = self.desugared_single_token
                && rows == 1
            {
                word |= 1u64 << bit;
            }
            if self.desugared_lane_tokens
                && let Some(axis) = self
                    .trace
                    .facts
                    .scalar_axes
                    .iter()
                    .find(|a| a.field == poem_ir::ScalarField::LaneTokens)
            {
                let mut mask = 0u64;
                for (bit, fact) in self.trace.facts.table.iter().enumerate() {
                    if matches!(
                        fact,
                        poem_ir::Fact::ScalarInterval {
                            field: poem_ir::ScalarField::LaneTokens,
                            ..
                        }
                    ) {
                        mask |= 1u64 << bit;
                    }
                }
                if mask != 0 && (word & mask) == 0 {
                    let want = axis.interval_of(rows);
                    if let Some(bit) = self.trace.facts.table.iter().position(|fact| {
                        *fact
                            == poem_ir::Fact::ScalarInterval {
                                field: poem_ir::ScalarField::LaneTokens,
                                index: want,
                            }
                    }) {
                        word |= 1u64 << bit;
                    }
                }
            }
            word
        };
        let submitted: Vec<FireLane> = lanes
            .iter()
            .zip(&lane_rows)
            .enumerate()
            .map(|(at, (seated, &rows))| {
                let word = stamp_word(seated.lane.word, rows);
                match (media_of[at], clips_of[at]) {
                    (None, None) => FireLane::new(word, rows),
                    (Some(shot), _) => FireLane::with_images(
                        word,
                        rows,
                        shot.rows.len() as u32,
                        shot.rows.iter().sum(),
                    ),
                    (None, Some(clips)) => FireLane::with_clips(
                        word,
                        rows,
                        clips.clips.len() as u32,
                        u32::try_from(clips.voxels()).unwrap_or(u32::MAX),
                    ),
                }
            })
            .collect();
        // A buffering step with a prompt's rows composes at its stated rung,
        // where the walk recorded it: the stamped shape's,
        // else the rung its lanes' rows make (`Shell::buffered_rung`).
        let forced = self.forced_bucket.take();
        let mut at = forced.or_else(|| match shape {
            Some(shape) => self.stamped_bucket(shape),
            None => {
                let buffers = lanes
                    .iter()
                    .any(|seated| matches!(seated.rs, RsVerb::Buffer { .. }));
                let prompts = lane_rows.iter().any(|&rows| rows > 1);
                (buffers && prompts)
                    .then(|| self.buffered_rung(lane_rows.iter().sum()))
                    .flatten()
            }
        });
        // Scored classes arm at sparse decode (`[1, decode_top]`) and prefill
        // (`64, 256, 1024, ... + top`) rungs; a live pure-scored fire pads up
        // to the next armed rung of its kind and replays its recorded body
        // there. Mixed fires (plain lanes beside a capturing lane) keep their
        // natural bucket so plain lanes stay on their normal GEMM rung, and so
        // does a fire whose rung would carve past what the runtime cleared for
        // its rows (`Arena::pads_within`): it walks, with no body of its own.
        if forced.is_none()
            && !self.budget.buckets.is_empty()
            && !submitted.is_empty()
            && super::arming::targets::trace_supports_score_capture(&self.trace)
            && submitted
                .iter()
                .all(|lane| self.trace.facts.holds(lane.word, poem_ir::Builtin::Scores))
        {
            let rows = at.unwrap_or_else(|| lane_rows.iter().sum());
            let all_decode = lane_rows.iter().all(|&r| r == 1)
                && submitted.iter().all(|lane| {
                    self.compiled
                        .classes
                        .class_of(lane.word)
                        .is_some_and(|class| self.decoding.contains(class))
                });
            let rung = if all_decode {
                let ceiling = self.lane_ceiling();
                let decode_top = self.bucket_for(ceiling).unwrap_or(ceiling);
                super::arming::targets::scored_decode_bucket(&self.budget.buckets, decode_top, rows)
                    .or_else(|| {
                        super::arming::targets::scored_prefill_bucket(&self.budget.buckets, rows)
                    })
            } else {
                super::arming::targets::scored_prefill_bucket(&self.budget.buckets, rows)
            };
            if let Some(rung) = rung.filter(|&rung| self.arena.pads_within(rows, rung)) {
                at = Some(rung);
            }
        }
        // Pure-adapted prefill and mixed fires arm at power-of-two octave rungs
        // (`adapted_prefill_buckets`) to keep load-time arming compact; live
        // pure-adapted non-decode fires pad up to the next octave rung and
        // replay their recorded body there (all-decode adapted fires stay on
        // their exact decode bucket with zero padding).
        if forced.is_none()
            && !self.budget.buckets.is_empty()
            && !submitted.is_empty()
            && submitted.iter().all(|lane| {
                self.compiled
                    .classes
                    .class_of(lane.word)
                    .is_some_and(|class| {
                        self.tiers.plain.contains(class)
                            && !self.landing[class].iter().any(poem_ir::Request::plain)
                            && self.landing[class]
                                .iter()
                                .any(engine::load::armed::adapter_only)
                    })
            })
        {
            let all_decode = lane_rows.iter().all(|&r| r == 1)
                && submitted.iter().all(|lane| {
                    self.compiled
                        .classes
                        .class_of(lane.word)
                        .is_some_and(|class| self.decoding.contains(class))
                });
            if !all_decode {
                let rows = at.unwrap_or_else(|| lane_rows.iter().sum());
                if let Some(rung) =
                    super::arming::targets::adapted_prefill_bucket(&self.budget.buckets, rows)
                        .filter(|&rung| self.arena.pads_within(rows, rung))
                {
                    at = Some(rung);
                }
            }
        }
        let composition = compose_axes_at(&self.compiled, &self.budgets, &submitted, at)?;
        // Before anything of the step is seated: a fire whose classes lie
        // apart where a region asks one run refuses the lanes that break it.
        // Tables a memo holds passed the same checks in `Windows::of`, and
        // the last that passed here pass again.
        let laid = [
            composition.table(poem_ir::RowAxis::Tokens),
            composition.table(poem_ir::RowAxis::Patches),
            composition.table(poem_ir::RowAxis::Voxels),
        ];
        let same = |tables: &[poem_exec::fire::WindowTable; 3]| {
            tables.iter().zip(laid).all(|(held, laid)| held == laid)
        };
        if !(self.laid_whole.as_ref().is_some_and(same)
            || self.windows_memo.iter().any(|memo| same(&memo.tables)))
        {
            crate::window::lays_whole(&self.trace, &self.compiled, poem_ir::PerAxis::new(laid))
                .map_err(|fault| fault.of_lanes(composition.lanes()))?;
            self.laid_whole = Some(laid.map(Clone::clone));
        }
        let read_out = ReadOut::of(&composition, |row| {
            self.reads_out(row.class, lanes[row.source as usize].readout)
        })?;
        let mut readout_rows = ints(&read_out.rows, "readout rows")?;
        let readout_indptr = read_out.bounds;
        let mut readout_first = vec![0u32; lanes.len()];
        let mut readout_count = vec![0u32; lanes.len()];
        for (row, bounds) in composition.lanes().iter().zip(readout_indptr.windows(2)) {
            readout_first[row.source as usize] = bounds[0];
            readout_count[row.source as usize] = bounds[1] - bounds[0];
        }
        // Readout rows are gathered into the readouts-carved plane; a row or
        // voxel output is read off a tokens-shaped plane and is bounded by
        // the fire's own rows.
        let readouts_ceiling = composition
            .lanes()
            .iter()
            .filter(|row| readout_count[row.source as usize] > 0)
            .map(|row| match self.exports.readback(row.class as usize) {
                Some(out) if !out.decl.readout => u64::from(self.budget.max_tokens),
                Some(out) => self
                    .compiled
                    .arena
                    .readout_ceiling_of(out.values[0])
                    .unwrap_or_else(|| poem_compiler::arena::readouts_ceiling(&self.budget)),
                None if self.exports.reads_readout_rows() => {
                    poem_compiler::arena::readouts_ceiling(&self.budget)
                }
                None => u64::from(self.budget.max_tokens),
            })
            .min()
            .unwrap_or_else(|| poem_compiler::arena::readouts_ceiling(&self.budget));
        let received = !self.compiled.expert.is_empty();
        let launched = super::launched_rows(
            self.pads(),
            received,
            composition.rows(),
            composition.bucket(),
        );
        let readout_extent = readout_extent(composition.rows(), launched, readout_rows.len());
        if readout_extent > readouts_ceiling {
            return Err(Fault::Ceiling {
                what: "rows one fire reads out through its readout plane",
                need: readout_extent,
                have: readouts_ceiling,
            });
        }
        let descriptor = FireDescriptor::of(&composition);

        let lane_facts: Vec<poem_exec::fire::LaneFacts> = lanes
            .iter()
            .map(|seated| poem_exec::fire::LaneFacts {
                group: seated.group,
            })
            .collect();
        let (group_of_lane, packings) = if self.feeds.selections.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            let groups = poem_exec::fire::group_of_lane(composition.lanes(), &lane_facts);
            let mut packings = Vec::with_capacity(self.feeds.selections.len());
            let boxes = |source: u32| {
                (clips_of.get(source as usize).copied().flatten())
                    .map_or_else(Vec::new, |shot| shot.clips.to_vec())
            };
            (self.feeds.check_clips(composition.lanes(), &boxes))
                .map_err(poem_exec::Error::Fire)?;
            for &key in &self.feeds.selections {
                let packed = poem_exec::fire::pack(
                    key,
                    composition.lanes(),
                    &groups,
                    composition.rows(),
                    &boxes,
                )
                .map_err(poem_exec::Error::Fire)?;
                packings.push(packed);
            }
            (groups, packings)
        };
        let group_masks =
            self.group_masks_of(lanes, &composition, &group_of_lane, &packings, &clips_of)?;
        // (before the fire holds anything, so the step goes again without
        // the lane)
        masks_have_room(
            composition.lanes(),
            &group_of_lane,
            &group_masks,
            |row| {
                let seated = &lanes[row.source as usize];
                seated.kv_less && seated.mask.is_some()
            },
            self.inputs.group_mask_bytes(),
        )?;

        let mut merge_lands: Vec<MergeLand> = Vec::new();
        for (fire_lane, row) in composition.lanes().iter().enumerate() {
            let seated = &lanes[row.source as usize];
            for merged in &self.feeds.merged {
                if !merged.select.holds(row.word) {
                    continue;
                }
                let fed = seated.inputs.iter().any(|feed| feed.id == merged.seat.id);
                merge_lands.push(MergeLand {
                    merge: merged.merge,
                    seat: merged.seat,
                    first: if merged.seat.per_lane() {
                        fire_lane as u32
                    } else {
                        row.row_offset
                    },
                    rows: if merged.seat.per_lane() { 1 } else { row.rows },
                    fed,
                });
            }
        }

        let mut input_feeds: Vec<InputFeedPlan> = Vec::new();
        let mut voxel_feeds: Vec<VoxelFeedPlan> = Vec::new();
        for (fire_lane, row) in composition.lanes().iter().enumerate() {
            let seated = &lanes[row.source as usize];
            for feed in seated.inputs {
                if self.feeds.seat(feed.id).is_none() {
                    return Err(Fault::program(
                        "serve::inputs",
                        format!(
                            "lane {} feeds guest input {} and this plan reads no such input",
                            row.source, feed.id
                        ),
                    ));
                }
            }
            for (seat, readers) in &self.feeds.inputs {
                if !readers.contains(row.class as usize) {
                    continue;
                }
                let Some(feed) = seated.inputs.iter().find(|feed| feed.id == seat.id) else {
                    if arming {
                        continue;
                    }
                    if seat.voxel()
                        && shots_of.get(row.source as usize).is_some_and(|shots| {
                            shots
                                .iter()
                                .any(|shot| shot.input == seat.id && !shot.payload.is_empty())
                        })
                    {
                        continue;
                    }
                    return Err(Fault::program(
                        "serve::inputs",
                        format!(
                            "lane {} runs a class that reads guest input {} and feeds it no \
                             channel; a lane feeds every input its class reads from a channel \
                             cell at every submit (`Lane::inputs`)",
                            row.source, seat.id
                        ),
                    ));
                };
                let instance = attachments
                    .iter()
                    .find(|attached| {
                        (attached.lane..attached.lane + attached.lanes).contains(&row.source)
                    })
                    .map(|attached| attached.instance)
                    .ok_or_else(|| {
                        Fault::program(
                            "serve::inputs",
                            format!(
                                "lane {} feeds guest input {} off channel {} but attaches no \
                                 instance; an input's cell is read through the instance that \
                                 carries the channel",
                                row.source, seat.id, feed.channel
                            ),
                        )
                    })?;
                let rows = if seat.voxel() {
                    row.voxels
                } else if seat.per_lane() {
                    1
                } else {
                    row.rows
                };
                let bytes = u64::from(rows) * seat.row_bytes();
                let f32_bytes = u64::from(rows) * u64::from(seat.width) * 4;
                let cell = self.programs.feed_cell_bytes(instance, feed.channel)?;
                let cast = cell != bytes && seat.dtype == poem_ir::Dtype::Bf16 && cell == f32_bytes;
                if cell != bytes && !cast {
                    return Err(Fault::program(
                        "serve::inputs",
                        format!(
                            "lane {} feeds guest input {} off channel {} whose cell is {cell} \
                             bytes, and the input wants {rows} row(s) x {} {:?} = {bytes} \
                             bytes (the lane's rows by the input's width; an f32 cell of \
                             {f32_bytes} bytes would be cast)",
                            row.source, seat.id, feed.channel, seat.width, seat.dtype
                        ),
                    ));
                }
                if seat.voxel() {
                    voxel_feeds.push(VoxelFeedPlan {
                        lane: row.source,
                        first: row.voxel_offset,
                        rows,
                        width: seat.width,
                        input: seat.id,
                        cast,
                        bytes,
                        channel: feed.channel,
                        instance,
                    });
                    continue;
                }
                input_feeds.push(InputFeedPlan {
                    seat: *seat,
                    first: if seat.per_lane() {
                        fire_lane as u32
                    } else {
                        row.row_offset
                    },
                    rows,
                    bytes,
                    cast,
                    channel: feed.channel,
                    instance,
                });
            }
        }
        // Each voxel input a channel feeds: the fire stages each its own rows.
        let mut fed: Vec<u32> = Vec::new();
        for feed in &voxel_feeds {
            if !fed.contains(&feed.input) {
                fed.push(feed.input);
            }
        }
        let voxel_tables = if composition.voxel_rows() == 0 {
            // Token rows reading their cells need a token grid even with no clips: one empty clip.
            match self.voxels.as_ref() {
                Some(store) if store.seat().token_patch.is_some() => crate::voxels::Tables {
                    grid: vec![0; 4],
                    token_grid: vec![0; 4],
                    clip_lanes: vec![0],
                    ..crate::voxels::Tables::default()
                },
                _ => crate::voxels::Tables::default(),
            }
        } else {
            let Some(store) = self.voxels.as_ref() else {
                return Err(Fault::VoxelPayload {
                    lane: clips_of.iter().position(Option::is_some).unwrap_or(0) as u32,
                    what: "this load seats no voxel axis",
                });
            };
            crate::voxels::Tables::of(&store.seat(), composition.lanes(), &shots_of, &fed)?
        };
        let clip_starts = (self.clip_rows).starts(&voxel_tables.grid, composition.lanes());

        // The patch rows the fire launches over, the padded ones inert.
        let patch_rows = super::launched_rows(
            self.pads(),
            false,
            composition.patch_rows(),
            composition.patch_bucket(),
        ) as usize;
        let (
            patch_payload,
            patch_segments,
            patch_routes,
            patch_positions,
            patch_grids,
            patch_places,
            run_segments,
        ) = if composition.patch_rows() == 0 {
            Default::default()
        } else {
            let stride = row_bytes as usize;
            let mut payload = vec![0u8; patch_rows * stride];
            let mut routes = vec![
                if self.drops_patch_rows {
                    PATCH_ROUTE_DROP
                } else {
                    0
                };
                patch_rows
            ];
            let mut positions = vec![0i32; patch_rows * MROPE_COORDS];
            let fold = (self.patch_fold as usize).max(1);
            let mut grids = vec![0i32; composition.images() as usize * MROPE_COORDS];
            let mut per_image = vec![0u32; composition.images() as usize];
            let mut places = vec![-1i32; patch_rows * 4];
            let mut runs = vec![None; composition.images() as usize];
            for row in composition.lanes() {
                let Some(shot) = media_of[row.source as usize] else {
                    continue;
                };
                let at = row.patch_offset as usize * stride;
                payload[at..at + shot.patches.len()].copy_from_slice(shot.patches);
                let landed = (row.patch_offset as usize) / fold;
                let live = shot.rows.iter().map(|rows| *rows as usize).sum::<usize>() / fold;
                for (j, &route) in shot.routes.iter().take(live).enumerate() {
                    routes[landed + j] = if route < 0 {
                        route
                    } else {
                        route + row.row_offset as i32
                    };
                }
                let triples = row.patch_offset as usize * MROPE_COORDS;
                positions[triples..triples + shot.positions.len()].copy_from_slice(shot.positions);
                let at_grids = row.image_offset as usize * MROPE_COORDS;
                grids[at_grids..at_grids + shot.grids.len()].copy_from_slice(shot.grids);
                for (i, &rows) in shot.rows.iter().enumerate() {
                    per_image[row.image_offset as usize + i] = rows;
                    runs[row.image_offset as usize + i] =
                        shot.runs.get(i).map(|&run| (row.source, run));
                }
                let at_places = row.patch_offset as usize * 4;
                places[at_places..at_places + shot.places.len()].copy_from_slice(shot.places);
            }
            let run_segments = engine::fire::run_segments(&per_image, &runs);
            let mut segments = Vec::with_capacity(per_image.len() + 1);
            let mut at = 0i32;
            segments.push(at);
            for rows in per_image {
                at += rows as i32;
                segments.push(at);
            }
            (
                payload,
                segments,
                routes,
                positions,
                grids,
                places,
                run_segments,
            )
        };
        let rows = composition.rows();

        let mut seats: Vec<Seat> = Vec::with_capacity(lanes.len());
        let mut tables: Vec<std::borrow::Cow<'_, [u32]>> = Vec::with_capacity(lanes.len());
        let mut window_ids: Vec<std::borrow::Cow<'_, [u32]>> = Vec::with_capacity(lanes.len());
        // Each lane's slot refs of the window lists past the first.
        let mut kv_less_seats: Vec<bool> = Vec::with_capacity(lanes.len());
        let mut masks: Vec<crate::mask::LaneMask<'_>> = Vec::with_capacity(lanes.len());
        // Whether some lane's class reads the fire's masks: then every lane
        // states its entry, a mask or none.
        let mut reads_masks = false;
        let mut tokens: Vec<i32> = Vec::with_capacity(rows as usize);
        let mut token_injects: Vec<crate::inputs::TokenInject> = Vec::new();
        // Each lane's own positions, none where its rows count them, and the
        // cells of each that places its rows itself.
        let mut turned: Vec<Vec<u32>> = Vec::with_capacity(lanes.len());
        let mut placed: Vec<Option<[Vec<u32>; 2]>> = Vec::with_capacity(lanes.len());
        let mut slot_ids: Vec<i32> = Vec::with_capacity(lanes.len());
        let mut fresh: Vec<u32> = Vec::new();
        let mut rs_moves: Vec<RsMove<'a>> = Vec::with_capacity(lanes.len());
        let mut rs_pages: Vec<u32> = Vec::new();
        let mut rs_reads: Vec<Vec<std::ops::Range<u32>>> = vec![Vec::new(); lanes.len()];
        let mut rs_folded: Vec<Option<u32>> = vec![None; lanes.len()];
        // Each beam group's fold: the slot its
        // set's state is folded to before any of its lanes reads it, as its
        // first lane states it; and the folds the fire runs, a representative
        // fire lane and its rows (buffer tokens) each.
        let mut beam_to: Vec<Option<u32>> = vec![None; page_groups.len()];
        let mut group_folds: Vec<(usize, std::ops::Range<u32>)> = Vec::new();
        // Per lane, one past the last slot its rows land at, where a port
        // says where they land: what its report tells the runtime.
        let mut rs_ends: Vec<Option<u32>> = vec![None; lanes.len()];
        let mut rs_lens: Vec<i32> = Vec::with_capacity(lanes.len());
        let mut rs_order: Vec<u32> = vec![0; lanes.len()];
        // Each lane's rs buffer's first slot and its pages, where it buffers
        // rows (a hybrid beam's page table starts there, and its rows lie on
        // any of the set's pages, `serve::pages`).
        let mut rs_bases: Vec<Option<(u32, &[u32])>> = vec![None; lanes.len()];
        // Each seat's lane, and where its rings stand and how far its fire
        // folds them (`super::ring`), a seat each.
        let mut seat_sources: Vec<usize> = Vec::with_capacity(lanes.len());
        let mut window_folds: Vec<Option<(u32, u32)>> = Vec::with_capacity(lanes.len());
        // Where each lane's fold leaves its record: kept once all are staged,
        // for lanes of one record each read it as the fire found it.
        let mut records_left: Vec<(u32, Option<u32>)> = Vec::with_capacity(lanes.len());
        let mut seat_masked: Vec<bool> = Vec::with_capacity(lanes.len());
        let ringed_load = self.pools.ring().is_some();
        let mut snapshots = crate::store::rs::SnapTable {
            indptr: vec![0],
            ..Default::default()
        };
        let mut adapter_routes: Vec<i32> = Vec::new();
        let any_adapter = lanes.iter().any(|seated| seated.adapter.is_some());
        if any_adapter {
            adapter_routes.reserve(rows as usize);
        }
        // A lane whose mask the device carries stages a cleared row of keys
        // its cell's bits are packed over.
        let carried_masks: Vec<Option<Masking>> = mask_src_of
            .iter()
            .map(|carried| {
                carried.map(|(_, keys)| {
                    Masking::Extent(engine::Mask::new(vec![keys], u64::from(keys)))
                })
            })
            .collect();
        // `(the lane's index in masks, its row of the device cell, keys)`.
        let mut pending_mask_injects: Vec<(usize, u64, u32)> = Vec::new();
        // What each lane writes and reads of its set (`engine::extent`).
        let mut extents = engine::extent::FireExtents::default();
        for row in composition.lanes() {
            let source = row.source as usize;
            let seated = &lanes[source];
            let lane = &seated.lane;
            let ports = match envelope_of[source] {
                Some((held, at)) => Some(resolved[held].lane(at, source)?),
                None => None,
            };
            let have = match ports.as_ref().filter(|ports| ports.owns_slots()) {
                _ if seated.kv_less => 0,
                Some(ports) => {
                    let after = ports.reach(row.rows as usize)?.ok_or_else(|| {
                        Fault::program(
                            "serve::prepare",
                            format!(
                                "lane {source} states where its rows land and reaches no \
                                 slot; the page count, the last page's fill and the \
                                 attention schedules are all carved from what it reads"
                            ),
                        )
                    })?;
                    if after < row.rows {
                        return Err(Fault::program(
                            "serve::prepare",
                            format!(
                                "lane {source} reads a KV extent of {after} and this fire \
                                 writes {} row(s) into it; the extent is AFTER the append, \
                                 so it can never be shorter than what the append adds",
                                row.rows
                            ),
                        ));
                    }
                    after - row.rows
                }
                None => match seated.held {
                    Some(held) => held,
                    None => self
                        .held
                        .get(lane.slot as usize)
                        .copied()
                        .ok_or(Fault::Ceiling {
                            what: "slots",
                            need: u64::from(lane.slot) + 1,
                            have: self.held.len() as u64,
                        })?,
                },
            };
            debug_assert_eq!(
                row.row_offset as usize,
                tokens.len(),
                "a lane's rows stand where the composition placed them"
            );
            // A kv-less lane takes no seat: the slot it names is no record
            // of its own, and holding no rows starts none.
            let begins = match seated.rs_reset {
                RsReset::Inferred => !seated.kv_less && have == 0,
                RsReset::Fresh => true,
                RsReset::Held => false,
            };
            if begins {
                fresh.push(seated.rs_slot.unwrap_or(lane.slot));
            }
            if let Some(group) = group_of[source] {
                page_groups[group].lanes.push(super::pages::GroupLane {
                    source,
                    seat: seats.len(),
                    row_offset: row.row_offset,
                    have,
                    rows: row.rows,
                });
            }
            seats.push(Seat {
                slot: lane.slot,
                have,
                rows: row.rows,
                kv_less: seated.kv_less,
            });
            kv_less_seats.push(seated.kv_less);
            tables.push(match &device_pages[source] {
                // (what it never reads, it names by the null page)
                _ if seated.pageless => {
                    let page = self.pools.paging().page_size.max(1);
                    let pages = have.saturating_add(row.rows).div_ceil(page).max(1);
                    std::borrow::Cow::Owned(vec![0; pages as usize])
                }
                Some(pages) => std::borrow::Cow::Owned(pages.clone()),
                None => std::borrow::Cow::Borrowed(seated.pages),
            });
            window_ids.push(match (&device_pages[source], &device_window[source]) {
                (_, Some(ids)) => std::borrow::Cow::Owned(ids.clone()),
                (Some(_), None) => std::borrow::Cow::Borrowed(&[][..]),
                (None, None) => std::borrow::Cow::Borrowed(seated.window),
            });
            // A kv-less lane's mask goes to the group-packed attention, not the paged prefill.
            let masking = if seated.kv_less {
                None
            } else {
                device_masks[source]
                    .as_ref()
                    .or(seated.mask)
                    .or(carried_masks[source].as_ref())
            };
            // A port has one source: the runtime states a mask it resolved, and
            // the engine resolves only one the program computes on the device.
            if !seated.kv_less
                && seated.mask.is_some()
                && (device_masks[source].is_some() || carried_masks[source].is_some())
            {
                return Err(Fault::program(
                    "serve::prepare",
                    format!(
                        "lane {source} states an attention mask and its program computes one \
                         on the device; a port is resolved by one side"
                    ),
                ));
            }
            if positions_on_device[source] && !seated.positions.is_empty() {
                return Err(Fault::program(
                    "serve::prepare",
                    format!(
                        "lane {source} states positions and its program computes them on the \
                         device; a port is resolved by one side"
                    ),
                ));
            }
            if !seated.kv_less
                && let Some((src, _)) = mask_src_of[source]
            {
                if row.rows != 1 {
                    return Err(Fault::program(
                        "serve::prepare",
                        format!(
                            "lane {source} carries its attention mask on the device and {} \
                             query rows; a row's keys are packed as its cell holds them, with \
                             no causal bound, so only a lane's one row reads them",
                            row.rows
                        ),
                    ));
                }
                // The guest's cell holds the lane's buffer, then its row:
                // columns from its committed boundary on.
                let extent = have
                    .saturating_sub(seated.folded.min(have))
                    .saturating_add(row.rows);
                pending_mask_injects.push((masks.len(), src, extent));
            }
            let runs_masked_arm = self.masked.contains(row.class as usize);
            reads_masks |= self.mask_read.contains(row.class as usize);
            let reads_group_mask = self.group_masked.contains(row.class as usize);
            if masking.is_some() && self.masked.is_empty() && self.group_masked.is_empty() {
                return Err(Fault::Maskless { lane: row.source });
            }
            // The mask is per-lane data: a lane stating none reads every key
            // in a masked arm too. One stated where no arm applies it is
            // refused; a group's mask is the lane's to state on any class
            // that reads one.
            if masking.is_some() && !runs_masked_arm && !reads_group_mask {
                return Err(Fault::MaskUnread {
                    lane: row.source,
                    word: row.word,
                });
            }
            // Whether the lane tells its rows apart by a mask of its own,
            // however it came (stated, carried, or resolved on the device),
            // or a group's (`super::ring::shared_pool`).
            seat_masked.push(masking.is_some() || seated.group.is_some());
            masks.push(crate::mask::LaneMask {
                // A mask a group's rows read only is staged with the group
                // masks (`group_masks`), not over the lane's keys.
                mask: masking.filter(|_| runs_masked_arm),
                have,
                folded: seated.folded.min(have),
                rows: row.rows,
                wide: self.wide.contains(row.class as usize),
            });
            slot_ids.push(seated.rs_slot.unwrap_or(lane.slot) as i32);
            if !seated.rs_snapshots.is_empty() && row.rows as usize != lane.tokens.len() {
                return Err(Fault::program(
                    "serve::rs",
                    format!(
                        "lane {} snapshots its recurrent state at rows of its own and runs \
                         {} of its {} rows in this fire",
                        row.source,
                        row.rows,
                        lane.tokens.len()
                    ),
                ));
            }
            // A load of rings alone lands them itself (`super::ring`): no
            // kernel reads the table, and its length bounds no fire.
            let in_table = self.lands_snapshots();
            for &(row, slot) in seated.rs_snapshots.iter().filter(|_| in_table) {
                snapshots.rows.push(narrow(u64::from(row)));
                snapshots.slots.push(narrow(u64::from(slot)));
            }
            snapshots.indptr.push(narrow(snapshots.rows.len() as u64));
            let fire_lane = rs_moves.len();
            rs_order[row.source as usize] = fire_lane as u32;
            let port = envelope_of[source].and_then(|(held, _)| resolved[held].fold.as_deref());
            // The lane's rings: folded where its runtime states, or where a
            // fold counted on the device not yet settled left them, and
            // advanced by the fold its fire states.
            seat_sources.push(source);
            let slot = seated.rs_slot.unwrap_or(lane.slot);
            let fresh = match seated.rs_reset {
                RsReset::Inferred => have == 0,
                RsReset::Fresh => true,
                RsReset::Held => false,
            };
            let held = self.rs_ahead.get(&slot).copied().filter(|_| !fresh);
            // (a snapshot stands at its own row, whatever its slot held)
            records_left.extend(seated.rs_snapshots.iter().map(|&(_, slot)| (slot, None)));
            let cell = envelope_of[source].map_or(fire_lane, |(_, at)| at);
            let rings = match &seated.window_fold {
                Some(stated) if ringed_load => {
                    let counted = match stated.fold {
                        FoldLen::Host(_) => None,
                        FoldLen::Device => Some(stated_fold(stated.fold, cell, port)?),
                    };
                    let span =
                        WindowSpan::of(stated.fold, seated.folded, have, row.rows, counted, held);
                    Some(span.map_err(|error| {
                        Fault::program("serve::ring", format!("lane {}: {error}", row.source))
                    })?)
                }
                _ => None,
            };
            window_folds.push(rings.map(|span| (span.folded, span.fold)));
            let (verb, folded) = match &seated.rs {
                RsVerb::Fold => {
                    // A lane that folds its rows itself leaves nothing ahead
                    // but what its rings' own fold does: a working set new to
                    // this record starts so. A kv-less lane names no record,
                    // and leaves its slot's as it is.
                    if !seated.kv_less {
                        records_left.push((slot, rings.and_then(|span| span.left)));
                    }
                    (RsMove::None, row.rows)
                }
                RsVerb::Buffer {
                    pages, base, fold, ..
                } => {
                    rs_pages.extend_from_slice(pages);
                    rs_bases[row.source as usize] = Some((*base, pages.as_slice()));
                    let stated = match &ports {
                        Some(ports) => ports.slots(row.rows as usize)?,
                        None => None,
                    };
                    let first = stated
                        .and_then(|slots| slots.first().copied())
                        .unwrap_or(have);
                    let counted = match *fold {
                        FoldLen::Host(_) => None,
                        FoldLen::Device => Some(stated_fold(*fold, cell, port)?),
                    };
                    // A beam group's lanes share their set's state: what its
                    // first lane folds is folded once for all of them, from
                    // its buffered rows, before any reads. A beam group's fold
                    // moves its set's state and buffer, never its kv working
                    // set's folded point, which anchors its pool.
                    let (done, folds) = match group_of[source] {
                        Some(group) => LaneFold::grouped(
                            &seated.rs,
                            row.rows,
                            first,
                            masking,
                            counted,
                            held,
                            &mut beam_to[group],
                        ),
                        None => LaneFold::of(&seated.rs, row.rows, first, masking, counted, held)
                            .map(|done| (done, None)),
                    }
                    .map_err(|error| {
                        Fault::program("serve::rs", format!("lane {}: {error}", row.source))
                    })?;
                    if let Some(rows) = folds {
                        group_folds.push((fire_lane, rows.start - base..rows.end - base));
                    }
                    records_left.push((slot, done.left));
                    let (replay, fold) = (done.plan.replay, done.plan.commit);
                    rs_folded[source] = Some(done.plan.froze);
                    rs_ends[source] = Some(first + row.rows);
                    rs_reads[fire_lane] = (done.plan.gathers.iter())
                        .map(|run| run.from..run.from + run.count)
                        .collect();
                    (
                        RsMove::Scatter {
                            pages: pages.as_slice(),
                            at: first - base,
                            fold,
                        },
                        if fold == 0 { replay + row.rows } else { fold },
                    )
                }
            };
            if verb != RsMove::None && self.buffers.is_none() {
                return Err(Fault::Unbound {
                    what: format!(
                        "lane {}'s recurrent verb, against a plan that declares no chunked \
                         recurrence to buffer",
                        row.source
                    ),
                });
            }
            // A lane that folds nothing reads the state as it stood before
            // the fire, while the lane beside it folds into the record the
            // fire writes: the two never meet in one row.
            // A beam group's lanes read the record the fire writes, which
            // its fold, if any, has written before them.
            if matches!(verb, RsMove::Scatter { fold: 0, .. })
                && group_of[source].is_none()
                && let Some(read) = seated.rs_read
                && let Some(named) = slot_ids.last_mut()
            {
                *named = read as i32;
            }
            rs_moves.push(verb);
            rs_lens.push(narrow(u64::from(folded)));
            let runs_correction = self.corrected.contains(row.class as usize);
            if seated.adapter.is_some() && self.corrected.is_empty() {
                return Err(Fault::Adapterless { lane: row.source });
            }
            let unreachable = seated.adapter.is_some()
                && !runs_correction
                && !self
                    .compiled
                    .classes
                    .correction_reaches(&self.corrected, row.word);
            if seated.adapter.is_some() != runs_correction && !unreachable {
                return Err(Fault::AdapterWord {
                    lane: row.source,
                    word: row.word,
                    runs_correction,
                });
            }
            if any_adapter {
                let id = seated
                    .adapter
                    .map_or(-1, |id| i32::try_from(id).unwrap_or(-1));
                adapter_routes.extend(std::iter::repeat_n(id, row.rows as usize));
            }

            let rows_here = row.rows as usize;
            match ports.as_ref() {
                Some(ports) => {
                    ports.check_extent(have.saturating_add(row.rows))?;
                    let dst_off = tokens.len() as u64 * 4;
                    if let Some((src, native)) = token_src_of[source]
                        && native as usize == rows_here * 4
                    {
                        token_injects.push(crate::inputs::TokenInject {
                            dst_off,
                            src,
                            bytes: native as usize,
                        });
                    }
                    for &token in ports.tokens_for(rows_here)? {
                        tokens.push(token as i32);
                    }
                    // One source a port: positions the runtime resolved ride the
                    // lane (checked above), and the envelope carries only ones
                    // the program computes on the device.
                    let own = ports.positions_for(have, rows_here)?;
                    turned.push(own.unwrap_or(seated.positions).to_vec());
                    placed.push(
                        (device_writes[source].as_ref())
                            .map(|(pages, offsets)| [pages.clone(), offsets.clone()]),
                    );
                }
                None => {
                    let dst_off = tokens.len() as u64 * 4;
                    if let Some((src, native)) = token_src_of[source]
                        && native as usize == rows_here * 4
                    {
                        token_injects.push(crate::inputs::TokenInject {
                            dst_off,
                            src,
                            bytes: native as usize,
                        });
                    }
                    turned.push(seated.positions.to_vec());
                    placed.push(None);
                    tokens.extend(lane.tokens.iter().map(|&token| token as i32));
                }
            }
            if !seated.kv_less {
                let reach = have.saturating_add(row.rows);
                let set = (seated.set, seated.readable);
                match ports
                    .as_ref()
                    .map(|ports| ports.slots(rows_here))
                    .transpose()?
                {
                    Some(Some(slots)) => extents.lane(
                        &self.written,
                        source,
                        lane.slot,
                        set,
                        slots.iter().map(|&slot| slot..slot.saturating_add(1)),
                        reach,
                    ),
                    _ => extents.lane(
                        &self.written,
                        source,
                        lane.slot,
                        set,
                        std::iter::once(have..reach),
                        reach,
                    ),
                }
            }
        }
        for (slot, at) in engine::rs::merged(records_left) {
            match at {
                Some(at) => self.rs_ahead.insert(slot, at),
                None => self.rs_ahead.remove(&slot),
            };
        }
        // A page holds what its last owner left until its set writes it: no
        // lane reads past what its set holds written.
        extents
            .check()
            .map_err(|why| Fault::program("serve::prepare", why))?;
        self.written.commit(extents);

        // Each token row's image mark: 0 but where a lane's media marks it.
        let mut image_marks = if !self.marks_seat {
            Vec::new()
        } else {
            let mut marks = vec![0i32; rows as usize];
            for row in composition.lanes() {
                let Some(shot) = media_of[row.source as usize] else {
                    continue;
                };
                if shot.marks.is_empty() {
                    continue;
                }
                let at = row.row_offset as usize;
                let here = shot.marks.len().min(row.rows as usize);
                marks[at..at + here].copy_from_slice(&shot.marks[..here]);
            }
            marks
        };
        super::btrace::mark("lanes");
        let page_size = u64::from(self.pools.paging().page_size).max(1);
        let kv_less = self.page_tables == 0;
        // The lanes that hold pages of the kv list: not one that reads no kv
        // (a float lane of a kv model), nor one that names the null page for
        // the rows no reading of its takes from the list.
        let paged: Vec<bool> = (seat_sources.iter())
            .map(|&source| !lanes[source].kv_less && !lanes[source].pageless)
            .collect();
        let demand = Demand {
            kv_pages: if kv_less {
                0
            } else {
                seats
                    .iter()
                    .zip(&tables)
                    .zip(&paged)
                    .filter(|(_, paged)| **paged)
                    .map(|((seat, table), _)| {
                        let after = u64::from(seat.have).saturating_add(u64::from(seat.rows));
                        let pages = after.div_ceil(page_size).max(1);
                        if table.is_empty() {
                            self.pools.paging().base(seat.slot).saturating_add(pages)
                        } else {
                            table
                                .iter()
                                .take(pages as usize)
                                .copied()
                                .max()
                                .map_or(0, |page| u64::from(page).saturating_add(1))
                        }
                    })
                    .max()
                    .map_or(0, |pages| u32::try_from(pages).unwrap_or(u32::MAX))
            },
            state_slots: slot_ids
                .iter()
                .map(|&row| (row as u32).saturating_add(1))
                .max()
                .unwrap_or(0),
            workspace: 0,
        };
        let mut kv_ranges: Vec<(u64, u64)> = Vec::new();
        for ((seat, table), _) in seats
            .iter()
            .zip(&tables)
            .zip(&paged)
            .filter(|(_, paged)| !kv_less && **paged)
        {
            let after = u64::from(seat.have).saturating_add(u64::from(seat.rows));
            let pages = after.div_ceil(page_size).max(1);
            if table.is_empty() {
                kv_ranges.push((self.pools.paging().base(seat.slot), pages));
            } else {
                for &page in table.iter().take(pages as usize) {
                    kv_ranges.push((u64::from(page), 1));
                }
            }
        }
        let paging = self.pools.paging();
        // A load with windowed rows serves them as ring + buffer and
        // composes each lane's one windowed table (`super::ring`): its
        // entries are page ids already, and its window pages the buffer
        // slots it names.
        let mut window_tables: Vec<Vec<Vec<u32>>> = Vec::with_capacity(1);
        let mut ring_work = super::ring::Work::default();
        let mut ring_buffers: Vec<u64> = Vec::new();
        let ringed = self.pools.ring_window();
        if let Some((window, page)) = ringed {
            let planes = self.pools.ring_planes();
            let keys: Vec<u32> = seat_sources
                .iter()
                .map(|&source| lanes[source].rs_slot.unwrap_or(lanes[source].lane.slot))
                .collect();
            let mut null = [0i32];
            self.pools.page_ids(1, &mut null)?;
            let null = null[0];
            let mut own_next = 0u32;
            // A record a group of lanes shares folds once: the group's
            // common rows, which its lanes read from slots they share. Each record's fold, as its first lane states.
            let mut record_folds: std::collections::HashMap<u32, (u32, u32)> =
                std::collections::HashMap::new();
            let pooled: Vec<(u64, u32, bool)> = (0..seats.len())
                .map(|lane| {
                    let seated = &lanes[seat_sources[lane]];
                    (
                        seated.set,
                        keys[lane],
                        seated.window_fold.is_some()
                            && seat_masked.get(lane).copied().unwrap_or(false),
                    )
                })
                .collect();
            if let Some((one, other)) = super::ring::shared_pool(&pooled) {
                return Err(Fault::Unbound {
                    what: format!(
                        "lanes {} and {} read one pool of buffered rows as separate hypotheses \
                         (one working set, each lane's rows told apart by its mask) on a model \
                         with windowed layers: a window cuts such a pool by its slots, not by \
                         each hypothesis's positions. Windowed beams are served by a page list \
                         a lane",
                        seat_sources[one], seat_sources[other]
                    ),
                });
            }
            let mut composed_tables: Vec<Vec<u32>> = Vec::with_capacity(seats.len());
            let reading = rings::Window {
                page,
                rows: window,
                // (a masked attention reads each row of a page)
                whole_pages: true,
            };
            // (a debug build's, held to one ring a record below)
            let mut ring_lanes: Vec<(u64, rings::Composed, u32)> = Vec::new();
            for (lane, seat) in seats.iter().enumerate() {
                let seated = &lanes[seat_sources[lane]];
                if kv_less_seats[lane] || seated.recordless {
                    composed_tables.push(tables[lane].to_vec());
                    continue;
                }
                let buffer_empty = window_ids[lane].is_empty();
                let (base, folded, fold) = match (&seated.window_fold, window_folds[lane]) {
                    // A lane with no buffer slot reads every row below its
                    // fire from its ring: its buffer starts at its fold's
                    // page, whatever base it states.
                    (Some(_), Some((folded, fold))) if buffer_empty => {
                        (folded / page * page, folded, fold)
                    }
                    (Some(stated), Some((folded, fold))) => (stated.base, folded, fold),
                    // A runtimeless lane folds every row it writes.
                    _ => {
                        let base = seat.have / page * page;
                        (base, seat.have, seat.rows)
                    }
                };
                let ring = self.pools.ring_pages(keys[lane])?;
                // A lane no runtime states a fold for (a runtimeless or an
                // arming lane) buffers nothing: it folds every row it
                // writes, on a record of its own.
                let stated = seated.window_fold.is_some();
                let buffer = window_ids[lane]
                    .iter()
                    .filter(|_| stated)
                    .map(|&slot| {
                        ring_buffers.push(u64::from(slot));
                        self.pools.window_slot(slot)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let alone = !stated || keys.iter().filter(|&&key| key == keys[lane]).count() == 1;
                if !alone && folded + fold > seat.have {
                    return Err(Fault::program(
                        "serve::ring",
                        format!(
                            "lanes sharing a record fold rows [{folded}, {}) into it, past \
                             row {} where one of them computes its own in this fire: a group \
                             folds only the rows its lanes share",
                            folded + fold,
                            seat.have
                        ),
                    ));
                }
                // The runtime states a group's fold with its first lane and
                // none with the rest, whatever order they are seated in: one
                // that states none reads what the others fold.
                let first_fold = match record_folds.get(&keys[lane]).filter(|_| stated) {
                    _ if stated && fold == 0 => !seated.rs_snapshots.is_empty(),
                    None => {
                        record_folds.insert(keys[lane], (folded, fold));
                        true
                    }
                    Some(&stated) if stated == (folded, fold) => false,
                    Some(&(was, by)) => {
                        return Err(Fault::program(
                            "serve::ring",
                            format!(
                                "lanes sharing a record fold it from {was} by {by} and from \
                                 {folded} by {fold}: a record folds once a fire"
                            ),
                        ));
                    }
                };
                // The snapshots the lane's fire lands: each onto its
                // record's ring pages.
                let snap_rings = seated
                    .rs_snapshots
                    .iter()
                    .map(|&(row, slot)| Ok((row, self.pools.ring_pages(slot)?)))
                    .collect::<Result<Vec<_>>>()?;
                if snap_rings
                    .iter()
                    .any(|(_, rings)| rings.len() != ring.len())
                {
                    return Err(Fault::program(
                        "serve::ring",
                        "a snapshot's record holds another ring than its lane's",
                    ));
                }
                let (snapshots, snap_rings): (Vec<u32>, Vec<Vec<(i32, u64)>>) =
                    snap_rings.into_iter().unzip();
                let made = rings::compose(
                    &rings::Lane {
                        ring: ring.len() as u32,
                        slots: buffer.len() as u32,
                        base,
                        have: seat.have,
                        rows: seat.rows,
                        folded,
                        fold,
                        alone,
                        snapshots: &snapshots,
                    },
                    reading,
                )
                .map_err(|why| Fault::program("serve::ring", format!("lane {lane}: {why}")))?;
                let own = (own_next..own_next + made.own)
                    .map(|at| Ok((self.pools.own_page_id(at)?, self.pools.own_page_at(at)?)))
                    .collect::<Result<Vec<_>>>()?;
                own_next += made.own;
                let pages = super::ring::Pages {
                    ring: &ring,
                    slots: &buffer,
                    own: &own,
                    null,
                };
                let direct = (made.table.iter().skip((seat.have / page) as usize))
                    .filter(|at| matches!(at, rings::Page::Ring(_)))
                    .count();
                let over = (made.folds.iter()).filter(|run| made.table.contains(&run.to));
                self.ring_seen.direct += direct as u64;
                self.ring_seen.own += u64::from(made.own);
                self.ring_seen.read_then_folded += over.count() as u64;
                ring_work.fill(&made, &pages, &planes)?;
                // The group's fold is its first lane's; the others read.
                if first_fold {
                    ring_work.fold(&made, &pages, &snap_rings, &planes)?;
                    self.ring_seen.snapshots += snapshots.len() as u64;
                } else if !snapshots.is_empty() {
                    // A record's ring work is its first lane's; another's
                    // snapshot would be dropped with the rest of its work.
                    // (The runtime snapshots a pass of one lane only.)
                    return Err(Fault::program(
                        "serve::ring",
                        format!(
                            "lane {} snapshots the rings of a record another lane of the fire \
                             folds: a record's snapshots are its folding lane's",
                            seat_sources[lane]
                        ),
                    ));
                }
                let table = pages.table(&made)?;
                if cfg!(debug_assertions) && stated {
                    ring_lanes.push((u64::from(keys[lane]), made, seat.have));
                }
                composed_tables.push(table);
            }
            rings::check(&ring_lanes, reading).map_err(|why| Fault::program("fire::rings", why))?;
            window_tables.push(composed_tables);
        }
        // The window buffer's pages this fire's tables name, backed as they
        // are first used.
        let window_pages: Vec<Vec<u64>> = if ringed.is_some() {
            vec![ring_buffers]
        } else {
            Vec::new()
        };
        // A fire's extended run holds the widest bucket's tokens of
        // replayed rows (`store::rs::Buffers::rows_ext`), what each rung
        // states it holds (`ChunkFacts::act_replay`'s `carried_max`, the
        // runtime choosing a rung by the same `engine::fire::rung_holds`):
        // one that replays more is refused here, before a page is committed
        // or a row written.
        // A decoding lane's carried rows take none of the run: its decode
        // steps read them as a linear attention.
        let in_run = |fire_lane: usize| {
            composition
                .lanes()
                .get(fire_lane)
                .is_none_or(|row| !self.decoding.contains(row.class as usize))
        };
        let replayed: u32 = rs_reads
            .iter()
            .enumerate()
            .filter(|(fire_lane, _)| in_run(*fire_lane))
            .map(|(_, reads)| crate::run::replayed(reads))
            .sum();
        let holds = engine::RungReplay {
            carried_max: Some(self.budget.max_tokens),
            own_max: None,
            scratch: engine::ScratchBytes::default(),
        };
        let count = engine::ReplayRows {
            carried: replayed,
            ..engine::ReplayRows::default()
        };
        // The runtime's count of this fire's replay against this one, in
        // debug builds or under PIE_CHECK_REPLAY (`engine::fire::replay_agrees`):
        // the runtime counting less (a fire it priced held that this engine
        // refuses, or compact where this one lays it wide) is a contract bug,
        // named with both counts. Compactness here is the load's alone
        // (`ChunkFacts::rs_scratch_per_fire` is false: a decoding lane's
        // carried rows never take the run).
        if engine::fire::replay_check_on() {
            let snapshots = lanes.iter().any(|seated| !seated.rs_snapshots.is_empty());
            // As `Shell::chunk_facts` states it (`ChunkFacts::rs_compact`).
            let compact = self.buffers.is_some();
            engine::fire::replay_agrees(
                composition
                    .lanes()
                    .iter()
                    .map(|row| (row.rows, lanes[row.source as usize].replay_stated)),
                &holds,
                count,
                compact,
                compact,
                false,
                snapshots,
            )
            .map_err(|why| Fault::program("serve::prepare", why))?;
        }
        if let Err(past) = engine::fire::rung_holds(&holds, count) {
            return Err(Fault::Ceiling {
                what: "buffered recurrent rows a fire replays ahead of its own",
                need: past.rows,
                have: past.max,
            });
        }
        self.pools.commit_frame(demand, &kv_ranges, &window_pages)?;
        // The rs buffer pages the lanes name, seated before a row lands.
        self.pools.seat_rs(&rs_pages)?;
        // How the lanes treat their recurrent rows (the body's key) and the
        // tables its kernels address them through: where each lane's rows
        // land (its pages' slots) and which buffered rows it replays. An
        // arming fire states the treatment it records, its lanes landing
        // and replaying nothing.
        let rs_replays: Vec<u32> = rs_reads
            .iter()
            .map(|reads| crate::run::replayed(reads))
            .collect();
        // Whether a lane buffers rows: the stamped shape's treatment, else
        // the lanes' moves (a fire built by hand); the two agree.
        let moves = rs_moves.iter().any(|verb| !matches!(verb, RsMove::None));
        let rs_lands = shape.map_or(moves, |shape| shape.treatment == engine::Treatment::Buffers);
        debug_assert_eq!(
            rs_lands,
            moves,
            "a fire stamped {shape:?} whose lanes {} buffer rows",
            if moves { "do" } else { "do not" }
        );
        // A decoding lane replays its carried rows in its decode step's own
        // kernels (`dispatch::ssm`, `crate::kernels_cuda::ssm::Carry`), in the body
        // that buffers; only a wider lane's replay runs extended.
        let rs_extends = composition
            .lanes()
            .iter()
            .zip(&rs_replays)
            .any(|(row, replay)| *replay > 0 && !self.decoding.contains(row.class as usize));
        // A decoding lane carrying more than a chunk of rows (a beam lane's
        // run-ahead) splits its carried reads, in a body of its own: a
        // fire at the natural lag keeps the plain grid.
        let rs_splits = self
            .buffers
            .as_ref()
            .is_some_and(|buffers| rs_replays.iter().any(|&replay| buffers.splits(replay)));
        let rs_ext_total: u32 = composition
            .lanes()
            .iter()
            .enumerate()
            .map(|(fire_lane, row)| {
                let r = if in_run(fire_lane) {
                    rs_replays[fire_lane]
                } else {
                    0
                };
                r.saturating_add(row.rows)
            })
            .sum();
        let rs_scan_until = super::gdn_scan_until(self.device.ctx().tuning());
        let rs_body = match self.arm_rs {
            armed if arming && armed.buffers() => armed,
            _ if rs_extends
                && rs_ext_total <= rs_scan_until
                && composition.bucket() <= rs_scan_until =>
            {
                record::RsBody::ReplaysShort
            }
            _ if rs_extends => record::RsBody::Replays,
            _ if rs_lands && rs_splits => record::RsBody::Splits,
            _ if rs_lands => record::RsBody::Buffers,
            _ => record::RsBody::Folds,
        };
        let mut rs_lanes: Vec<crate::kernels_cuda::runtime::channel::RsLane> = Vec::new();
        // The slot addresses of the pages the lanes alone on their sets read
        // or write, a lane's after another's.
        let mut lane_pages: Vec<u64> = Vec::new();
        // Each lane's replayed rows as (start, count) spans of its buffer
        // tokens, in order (`crate::kernels_cuda::ssm::Carry::replay_spans`).
        let mut rs_spans: Vec<u32> = Vec::new();
        let mut rs_folds: Vec<crate::kernels_cuda::ssm::GroupFold> = Vec::new();
        if rs_body.buffers() {
            let buffers = self.buffers.as_ref().ok_or_else(|| Fault::Unbound {
                what: "the rs buffer of a fire whose lanes buffer recurrent rows, against a \
                       plan that declares no chunked recurrence to buffer"
                    .to_string(),
            })?;
            // Each lane's extended rows, its replayed then its own, lie past
            // every earlier lane's in the fire's extended run.
            let mut ext = 0u32;
            for (fire_lane, (verb, row)) in rs_moves.iter().zip(composition.lanes()).enumerate() {
                let begin = ext;
                ext += if in_run(fire_lane) {
                    rs_replays[fire_lane]
                } else {
                    0
                } + row.rows;
                let RsMove::Scatter { pages, at, .. } = verb else {
                    rs_lanes.push(crate::kernels_cuda::runtime::channel::RsLane {
                        ext: begin,
                        ..crate::kernels_cuda::runtime::channel::RsLane::INERT
                    });
                    continue;
                };
                let replay_off = rs_spans.len() as u32;
                // No table holds an entry a row. A beam's rows resolve on the
                // device through its entry of the fire's lane rows
                // (`channel::RsRows`), through its group's list; any
                // other lane's through the pages of its buffer the fire reads
                // or writes, from the one holding its first replayed or own
                // row (its tokens then count from that page), laid beside
                // the beams' sets' pages (`PageWork::bases`).
                let (page_off, skip) = if group_of[row.source as usize].is_some() {
                    (
                        crate::kernels_cuda::runtime::channel::RsLane::ROWS
                            | beam_row[row.source as usize],
                        0,
                    )
                } else {
                    let tokens = buffers.page_tokens().max(1);
                    let reads = &rs_reads[fire_lane];
                    let named = buffer_pages(reads, *at..*at + row.rows, tokens);
                    let from = named.start;
                    let slots = pages
                        .get(named.clone())
                        .ok_or(Fault::Ceiling {
                            what: "rs buffer pages a lane's rows lie in",
                            need: named.end as u64,
                            have: pages.len() as u64,
                        })?
                        .iter()
                        .map(|&page| buffers.slot(&self.pools, page))
                        .collect::<Result<Vec<u64>>>()?;
                    let page_off = lane_pages.len() as u32;
                    lane_pages.extend(slots);
                    (page_off, from as u32 * tokens)
                };
                for span in &rs_reads[fire_lane] {
                    rs_spans.extend([span.start - skip, span.end - span.start]);
                }
                rs_lanes.push(crate::kernels_cuda::runtime::channel::RsLane {
                    at: *at - skip,
                    replay: rs_replays[fire_lane],
                    replay_off,
                    page_off,
                    ext: begin,
                });
            }
            // Each beam group's fold rows, past every lane's replayed
            // ones, read through its representative lane's pages.
            for (lane, rows) in &group_folds {
                rs_folds.push(crate::kernels_cuda::ssm::GroupFold {
                    lane: *lane as u32,
                    fold_off: rs_spans.len() as u32,
                    rows: rows.len() as u32,
                });
                rs_spans.extend([rows.start, rows.end - rows.start]);
            }
        }
        // The records as the kernels read them: each row's pieces by the
        // ids of the slots they lie in, table after table.
        let device_slot_ids = self.pools.state_tables(&slot_ids)?;
        snapshots.slots = self.pools.snapshot_tables(&snapshots.slots)?;
        self.pools.fence_swaps(self.device.stream(), &kv_ranges)?;
        super::btrace::mark("commit_frame");

        let mut indptr_host = vec![0];
        indptr_host.extend(
            (composition.lanes().iter()).map(|row| narrow(u64::from(row.row_offset + row.rows))),
        );
        let stand_in = match page_groups.is_empty() {
            true => None,
            false => self.pools.stand_in_page()?,
        };
        let plan = self.row_plan(
            &composition,
            lanes,
            &media_of,
            &group_of,
            &LaneRows {
                seats: &seats,
                tables: &tables,
                window_tables: &window_tables,
                turned: &turned,
                placed: &placed,
                stand_in,
            },
        )?;
        let mut geometries = (plan.tables.iter())
            .map(|table| plan.geometry(table))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        super::btrace::mark("page_arith");
        // The kernels bound a row's reads by its lane's tables, and turn it by
        // its position, or by its triple where the fire lays them.
        let mut positions = plan.turns()?;
        let mut mrope_positions: Vec<i32> = match self.mrope_seat {
            true => plan.triple.iter().flat_map(|triple| triple.0).collect(),
            false => Vec::new(),
        };
        // Each row's last key: its own, a picture's rows its last one's.
        let mut picture_ends = match self.ends_seat {
            true => indices(&plan.last)?,
            false => Vec::new(),
        };
        let pages = geometries
            .first()
            .map_or(0, |geometry| geometry.indices.len() as u32);
        // The tables as the kernels read them: each page by the id of the
        // slot it is seated on in the state pool.
        let mut device_geometries = geometries.clone();
        for (table, geometry) in device_geometries.iter_mut().enumerate() {
            let list = self
                .pools
                .geometry_window(table)
                .map_or(0, |window| window as u8 + 1);
            // A composed windowed table names page ids already.
            if list > 0 {
                continue;
            }
            self.pools.page_ids(list, &mut geometry.indices)?;
            self.pools.page_ids(list, &mut geometry.write_page)?;
        }
        let page_work = if page_groups.is_empty() {
            super::pages::PageWork::of_lanes(lane_pages)
        } else {
            // A group's lanes are seated in lane order: its beams.
            for group in &mut page_groups {
                group.lanes.sort_by_key(|lane| lane.source);
                let Some(first) = group.lanes.first() else {
                    continue;
                };
                let seated = &lanes[first.source];
                let f0 = (seated.folded / paging.page_size.max(1)) as usize;
                if let Some(whole) = seated.translation.get(f0..) {
                    let backed = super::pages::backed(
                        group.layout.lanes,
                        first.have,
                        seated.folded,
                        paging.page_size,
                        group.layout.frames,
                        whole.len() as u32,
                    );
                    if !self.pools.page_planes().is_empty() {
                        self.pools.seat_kv_pages(&whole[..backed as usize])?;
                    }
                }
            }
            let windowed = (0..device_geometries.len())
                .any(|table| self.pools.geometry_window(table).is_some());
            let planes = self.pools.page_planes();
            let pools = &self.pools;
            // A hybrid's beams: their rs page tables as this fire
            // stages them, and the planes a fork copies.
            let rs_fire = match self.buffers.as_ref() {
                Some(buffers) if !rs_lanes.is_empty() => Some(super::pages::RsFire {
                    lanes: &rs_lanes,
                    order: &rs_order,
                    page_tokens: buffers.page_tokens(),
                    base: &|source| {
                        rs_bases
                            .get(source)
                            .copied()
                            .flatten()
                            .map(|(base, _)| base)
                    },
                    set: &|source| {
                        rs_bases.get(source).copied().flatten().map_or_else(
                            || Ok(Vec::new()),
                            |(_, pages)| {
                                pages
                                    .iter()
                                    .map(|&page| buffers.slot(pools, page))
                                    .collect()
                            },
                        )
                    },
                    planes: buffers.page_planes()?,
                }),
                _ => None,
            };
            super::pages::plan(
                &page_groups,
                &device_geometries,
                windowed,
                paging.page_size,
                &|source| lanes[source].translation.to_vec(),
                &|source| lanes[source].folded,
                &planes,
                rs_fire.as_ref(),
                &mut |ids| pools.page_ids(0, ids),
                &mut |page| pools.page_base(0, page),
                lane_pages,
            )?
        };
        super::btrace::mark("admit");
        let bucket = self
            .budget
            .buckets
            .iter()
            .position(|&rows| rows == composition.bucket())
            .unwrap_or(0) as u32;
        let token_axis = composition.axis(poem_ir::RowAxis::Tokens);
        // A fire of prompts alone pads to `engine.prefill_lanes`, not every lane the load seats.
        let max_lanes = match self.prefill_lanes {
            cap if cap > 0
                && token_axis
                    .classes
                    .present_in_order()
                    .all(|class| !self.decoding.contains(class as usize)) =>
            {
                self.budget.max_lanes.min(cap)
            }
            _ => self.budget.max_lanes,
        };
        let lane_ceiling = self.lane_ceiling().min(max_lanes);
        let key = record::BodyKey::for_fire(
            &composition,
            &self.decoding,
            lane_ceiling,
            &self.tiers,
            self.towered,
            rs_body,
        );
        let copies_here = copies
            && key
                .classes
                .rungs()
                .iter()
                .all(|(class, _)| !self.wide.contains(*class as usize));
        let staged = crate::mask::stage(&masks, reads_masks)
            .map_err(|fault| fault.of_rows(composition.lanes()))?;
        let mask_injects: Vec<crate::inputs::MaskInject> = match &staged {
            Some(staged) => pending_mask_injects
                .iter()
                .map(|&(at, src, bits)| crate::inputs::MaskInject {
                    dst_off: staged.indptr[at] as u64,
                    src,
                    bits,
                })
                .collect(),
            None => Vec::new(),
        };
        super::btrace::mark("mask");

        let class_tables = [
            composition.table(poem_ir::RowAxis::Tokens),
            composition.table(poem_ir::RowAxis::Patches),
            composition.table(poem_ir::RowAxis::Voxels),
        ];
        let held = self.windows_memo.iter().position(|memo| {
            memo.bucket == bucket
                && memo.copies == copies_here
                && memo.indptr_host == indptr_host
                && memo.tables[0] == *class_tables[0]
                && memo.tables[1] == *class_tables[1]
                && memo.tables[2] == *class_tables[2]
        });
        let (mut windows, boundaries) = match held {
            Some(at) => {
                let memo = &self.windows_memo[at];
                (memo.windows.clone(), std::sync::Arc::clone(&memo.packed))
            }
            None => {
                let windows = Windows::of(
                    &self.trace,
                    &self.compiled,
                    poem_ir::PerAxis::new([class_tables[0], class_tables[1], class_tables[2]]),
                    &indptr_host,
                    crate::window::Copies {
                        bucket,
                        enabled: copies_here,
                        page_tables: &device_geometries,
                        mask: staged
                            .as_ref()
                            .map(|staged| (&staged.indptr[..], &staged.origins[..])),
                    },
                    self.inputs.window_slots(),
                    (self.arming || cfg!(debug_assertions)).then(|| composition.lanes()),
                )?;
                let packed = std::sync::Arc::new(windows.packed());
                if windows.copied() == 0 {
                    if self.windows_memo.len() >= WINDOWS_MEMO {
                        self.windows_memo.remove(0);
                    }
                    self.windows_memo.push(WindowsMemo {
                        tables: [
                            class_tables[0].clone(),
                            class_tables[1].clone(),
                            class_tables[2].clone(),
                        ],
                        indptr_host: indptr_host.clone(),
                        bucket,
                        copies: copies_here,
                        windows: windows.clone(),
                        packed: std::sync::Arc::clone(&packed),
                    });
                }
                (windows, packed)
            }
        };
        super::btrace::mark("windows_of");

        let totals = poem_ir::PerAxis::from_fn(|axis| composition.axis(axis).rows);
        // The widened table, as `segmentation` holds it: what a body was
        // recorded under is what it replays under.
        let key = key.with_islands(&record::widen(
            &self.compiled,
            &windows.admits_axes(totals, &self.shifted, &self.lane_shifted, self.staging()),
        ));
        let records_bodies = self.records_bodies();
        let (admits, world): (std::sync::Arc<[crate::window::Admit]>, bool) = if records_bodies {
            self.segmentation(&key, &windows, totals, copies_here)
        } else {
            (Vec::new().into(), true)
        };
        super::btrace::mark("segmentation");
        // A tapped fire is walked, so the walk can mark where each layer
        // ends on the stream.
        let snapshots_fit = snapshots.rows.len() <= crate::store::rs::SNAPSHOTS as usize;
        // Pure-adapted classes (`adapter_only`) live in `tiers.plain` and replay
        // captured CUDA graph bodies; only compound adapted classes outside
        // `tiers.plain` (`self.eager_classes`, e.g., adapted+media or adapted+scored)
        // stay stated eager. Likewise, arming only records standalone
        // 1-lane, 1-image folded plain media compositions in `tower_keys`
        // (subject to `patch_bucket.div_ceil(patch_fold) <= token_bucket` and
        // `images == 1`, since `attn::ragged` bakes image count into its
        // captured schedule), so any other media composition (mixed with
        // decode/text, buffered, multi-image like A3 interleaved cuts,
        // multi-lane, non-plain media, or patch-padding overshoot) walks
        // eagerly by statement.
        let token_axis_comp = composition.axis(poem_ir::RowAxis::Tokens);
        let patch_axis_comp = composition.axis(poem_ir::RowAxis::Patches);
        let token_classes = &token_axis_comp.classes;
        let stated_eager = token_classes
            .present_in_order()
            .any(|class| self.eager_classes.contains(class as usize))
            || is_stated_eager_media(
                token_classes.present_in_order(),
                &self.media,
                &self.tiers.plain,
                MediaFireShape {
                    rs: rs_body,
                    lanes: composition.lanes().len() as u32,
                    images: composition.images(),
                    token_bucket: token_axis_comp.bucket,
                    patch_bucket: patch_axis_comp.bucket,
                    patch_fold: self.patch_fold,
                },
            )
            || is_stated_eager_group(token_classes.present_in_order(), &self.grouped)
            || token_axis_comp.bucket > self.tiers.widest;
        let bodied = records_bodies
            && !self.size_force_eager
            && !stated_eager
            && !tapped
            && snapshots_fit
            && world
            && !self.cache.body_refused(&key)
            && self.cuttable(&key, admits.as_ref());
        super::btrace::mark("cuttable");
        // A class reading out readout rows reads its lanes' last rows; a
        // drafter's verify (a class no plain request lands) reads one out a
        // row it checks, up to the readouts a lane takes; one reading a row
        // output beside one over the readout rows reads every row of its
        // rung, as the eager ceiling above lets it. Every readout names one
        // of the fire's rows, so the rows read out never pass its bucket:
        // the rungs summed over
        // the classes do (a mixed bucket-256 fire's two classes rung 256
        // each), and the carve a fire of the bucket takes (the forked arena,
        // an activation rung) holds no more readout rows than its tokens.
        // An unlisted ladder (a class no plain request lands, as a DiT's) is
        // the whole-bucket body: every class present at the bucket.
        let whole: Vec<(u32, u32)>;
        let rungs = if key.classes.rungs().is_empty() {
            whole = token_axis
                .classes
                .present_in_order()
                .map(|class| (class, token_axis.bucket))
                .collect();
            whole.as_slice()
        } else {
            key.classes.rungs()
        };
        let per_lane = self.budget.readouts_per_lane.max(1);
        let reads: Vec<(BodyReads, u32)> = rungs
            .iter()
            .map(|&(class, rung)| {
                let reads = match self.exports.readback(class as usize) {
                    Some(out) if !out.decl.readout => {
                        if self.exports.rows_in_place(class as usize) {
                            BodyReads::Last
                        } else {
                            BodyReads::Rows
                        }
                    }
                    None if !self.exports.reads_readout_rows() => BodyReads::Rows,
                    _ if !self.landing[class as usize]
                        .iter()
                        .any(poem_ir::Request::plain)
                        && self.landing[class as usize]
                            .iter()
                            .any(engine::load::armed::drafts_only) =>
                    {
                        BodyReads::Verify
                    }
                    _ => BodyReads::Last,
                };
                (reads, rung)
            })
            .collect();
        let plane_cap = self
            .exports
            .outputs
            .iter()
            .filter(|out| out.decl.readout)
            .filter_map(|out| {
                out.values
                    .first()
                    .and_then(|&v| self.compiled.arena.readout_ceiling_of(v))
            })
            .min()
            .map_or(composition.bucket(), |cap| {
                u32::try_from(cap)
                    .unwrap_or(u32::MAX)
                    .min(composition.bucket())
            });
        let BodyReadouts {
            last: last_rows,
            verified,
            every: every_row,
            ceiling: readout_ceiling,
        } = body_readouts(
            &reads,
            lane_ceiling,
            max_lanes,
            per_lane,
            u32::try_from(poem_compiler::arena::readouts_ceiling(&self.budget)).unwrap_or(u32::MAX),
            plane_cap,
        );
        let readouts_fit = readout_rows.len() <= readout_ceiling as usize;
        let lanes_fit = composition.lane_count() <= crate::window::lane_capacity(max_lanes);
        // Why a fire of a load that records bodies walks its plan, for the
        // warning it raises (`Bodies::eager_unbodied`).
        let unbodied =
            (records_bodies && !arming && !stated_eager && !(bodied && readouts_fit && lanes_fit))
                .then(|| {
                    let why = if tapped {
                        "it is tapped"
                    } else if !snapshots_fit {
                        "it takes more snapshots than a body holds"
                    } else if !world {
                        "its expert group is not whole"
                    } else if self.cache.body_refused(&key) {
                        "its body was refused when it was captured"
                    } else if !bodied {
                        "its admitted set cannot be cut to a body"
                    } else if !readouts_fit {
                        "it reads out more rows than its bucket's body carries"
                    } else {
                        "it has more lanes than a body's window table holds"
                    };
                    if bodied && !readouts_fit {
                        format!(
                            "{key}: {why} ({} rows read out over {} lanes; the body carries {}: \
                         {last_rows} last rows under {max_lanes} lanes, {verified} verified \
                         rows, {every_row} every row, lane ceiling {lane_ceiling})",
                            readout_rows.len(),
                            composition.lane_count(),
                            readout_ceiling,
                        )
                    } else {
                        format!("{key}: {why}")
                    }
                });
        let bodied = bodied && readouts_fit && lanes_fit;
        #[cfg(feature = "test-pins")]
        record::laid::note(
            bodied,
            &admits,
            &windows,
            totals,
            &self.trace,
            &self.compiled,
        );
        let readout_live = readout_rows.len() as u32;
        if bodied {
            readout_rows.resize(readout_ceiling as usize, 0);
        } else {
            // An eager fire's readout rows are carved to what its readout
            // launches over (`readout_extent`), the padded ones row 0.
            readout_rows.resize(readout_rows.len().max(readout_extent as usize), 0);
        }

        if arming {
            self.armed_body = bodied.then(|| key.clone());
        }

        // Every per-row table is carved to the rows the fire launches over.
        let carve_rows = launched;
        let mut lane_of_row = ints(&plan.lanes, "lanes")?;
        lane_of_row.resize(carve_rows as usize, 0);
        if carve_rows > rows {
            tokens.resize(carve_rows as usize, 0);
            positions.resize(carve_rows as usize, 0);
            if !mrope_positions.is_empty() {
                mrope_positions.resize(carve_rows as usize * MROPE_COORDS, 0);
            }
            if !image_marks.is_empty() {
                image_marks.resize(carve_rows as usize, 0);
            }
            if !picture_ends.is_empty() {
                picture_ends.resize(carve_rows as usize, 0);
            }
            if any_adapter {
                pad_adapter_routes(&mut adapter_routes, carve_rows as usize);
            }
            for geometry in geometries.iter_mut().chain(&mut device_geometries) {
                geometry.write_page.resize(carve_rows as usize, -1);
                geometry.write_offset.resize(carve_rows as usize, -1);
            }
        }

        let mut qo_absolute: Vec<i32> = Vec::new();
        let mut lane_carve = composition.lane_count();
        if bodied {
            let capacity = crate::window::lane_capacity(max_lanes);
            lane_carve = lane_carve.max(capacity);
            for geometry in geometries.iter_mut().chain(&mut device_geometries) {
                geometry.pad_to(capacity as usize);
            }
            qo_absolute = windows.qo_absolute_host().to_vec();
            kv::pad_indptr(&mut qo_absolute, capacity as usize);
            windows.stage_qo_absolute(capacity);
        }
        let geometries = geometries;
        // Refused before anything of the fire is staged: a carve past what
        // the runtime cleared for its frame would lay values over state.
        let side_streams = !self.device.side_ctx().is_empty();
        let (map, forked) = super::fire_arena(&self.compiled, side_streams, &key);
        let lanes_carved = super::carved_lanes(
            &self.compiled,
            &self.budget,
            forked,
            lane_carve,
            composition.lane_count(),
        );
        self.arena.cleared(
            map,
            (forked, self.compiled.arena_forked.as_ref()),
            poem_compiler::FireRows::text_only(u64::from(launched), u64::from(lanes_carved)),
            &descriptor.classes.present_in_order().collect::<Vec<u32>>(),
            cleared,
            |under| self.pools.lent_bytes(under),
        )?;

        super::btrace::mark("windows");
        let slot = self.inputs.claim()?;
        let packing_fires: Vec<crate::inputs::PackingFire<'_>> = packings
            .iter()
            .map(|packed| crate::inputs::PackingFire {
                group_indptr: &packed.group_indptr,
                lane_indptr: &packed.lane_indptr,
                lane_bounds: &packed.lane_bounds,
                permutation: &packed.permutation,
            })
            .collect();
        let staged_lens = self.inputs.write_host(
            &slot,
            &crate::inputs::Fire {
                tokens: &tokens,
                positions: &positions,
                windows: &boundaries,
                readout_rows: &readout_rows,
                readout_live,
                qo_absolute: &qo_absolute,
                live: if bodied { windows.live() } else { &[] },
                slot_ids: &slot_ids,
                state_ids: &device_slot_ids,
                page_tables: &device_geometries,
                mask: staged.as_ref(),
                adapter_routes: any_adapter.then_some(adapter_routes.as_slice()),
                live_rows: rows,
                lane_reach: lane_carve,
                lane_of_row: &lane_of_row,
                group_of_lane: &group_of_lane,
                packings: &packing_fires,
                rs: rs_body.buffers().then_some(crate::inputs::RsFire {
                    lanes: &rs_lanes,
                    replay_spans: &rs_spans,
                    folds: &rs_folds,
                }),
            },
        )?;

        // A buffering fire's recurrences take its commit lengths and its
        // fold predicate whatever its lanes fold, so one body serves every
        // fold. Short replays (`RsBody::ReplaysShort`, total extended rows
        // within `ssm_gdn_scan_until`) bound their extended scratch to that
        // short ceiling so conv1d/gates/GDN launch small grids and take the
        // serial scan; wider replays lay the widest bucket's run.
        let rs_rows_ext = match rs_body {
            record::RsBody::Folds => 0,
            record::RsBody::ReplaysShort => super::gdn_scan_until(self.device.ctx().tuning())
                .min(crate::store::rs::Buffers::rows_ext(self.budget.max_tokens)),
            record::RsBody::Buffers | record::RsBody::Splits | record::RsBody::Replays => {
                crate::store::rs::Buffers::rows_ext(self.budget.max_tokens)
            }
        };
        let placed = match geometries.as_slice() {
            [table] if !self.pools.windowed_geometry(0) => Some(table),
            _ => None,
        };
        let kv_reports: Vec<super::KvReport> = composition
            .lanes()
            .iter()
            .filter(|row| lanes[row.source as usize].reports != 0)
            .map(|row| {
                let fold = rs_folded[row.source as usize].or_else(|| {
                    envelope_of[row.source as usize].and_then(|(held, at)| {
                        let cells = resolved[held].fold.as_ref()?;
                        fold_cell(cells, at)
                    })
                });
                let report = super::KvReport {
                    tag: lanes[row.source as usize].reports,
                    first_row: row.row_offset,
                    tokens: Some(Vec::new()),
                    positions: Vec::new(),
                    pages: Vec::new(),
                    offsets: Vec::new(),
                    fold,
                    fold_at: fold_at[row.source as usize].filter(|_| fold.is_none()),
                    end: rs_ends[row.source as usize],
                };
                let Some(table) = placed else {
                    return report;
                };
                let unsigned = |values: &[i32]| values.iter().map(|&v| v as u32).collect();
                let span = row.row_offset as usize..(row.row_offset + row.rows) as usize;
                let fed = token_injects
                    .iter()
                    .any(|inject| inject.dst_off == u64::from(row.row_offset) * 4);
                super::KvReport {
                    tokens: (!fed).then(|| unsigned(&tokens[span.clone()])),
                    positions: unsigned(&positions[span.clone()]),
                    pages: unsigned(&table.write_page[span.clone()]),
                    offsets: unsigned(&table.write_offset[span]),
                    ..report
                }
            })
            .collect();
        Ok(Prepared {
            ring_work,
            slot: Some(slot),
            lengths: staged_lens,
            token_injects,
            mask_injects,
            page_work,
            page_faults: None,
            kv_reports,
            bodied,
            unbodied,
            stated_eager,
            admits,
            key,
            lane_ceiling,
            lanes,
            attachments,
            composition,
            readout_rows,
            readout_first,
            readout_count,
            readout_indptr,
            descriptor,
            patch_payload,
            clip_starts,
            voxel_tables,
            patch_segments,
            patch_routes,
            patch_positions,
            patch_grids,
            patch_places,
            run_segments,
            mrope_positions,
            image_marks,
            picture_ends,
            packings,
            group_masks,
            input_feeds,
            voxel_feeds,
            merge_lands,
            lane_carve,
            windows,
            seats,
            tables,
            kv_less_seats,
            geometries,
            pages,
            fresh,
            demand,
            rs: RsFire {
                write_state: rs_body.buffers()
                    || rs_moves
                        .iter()
                        .any(|verb| !matches!(verb, RsMove::Scatter { fold: 0, .. })),
                // Every fire on a load with recurrent state is gated, whatever
                // its lanes: a prologue's commit holds back its lane's fold on
                // any body, so every body the load records lays the gate
                // (`Run::lay_gate`) and none is keyed by whether a lane gates.
                // A load with none reads no gate.
                predicated: self.pools.has_state(),
                truncates: rs_body.buffers(),
                body: rs_body,
                group_folds: !rs_folds.is_empty(),
                moves: rs_moves,
                lens: rs_lens,
                order: rs_order,
                rows_ext: rs_rows_ext,
                snapshots,
            },
        })
    }

    /// A fire's group masks, one a packing an attention stating a mask
    /// reads, in the load's order (`Shell::stated_feeds`;
    /// `Inputs::stage_group_masks` stages the `i`th in the `i`th stretch),
    /// where some lane's class reads them (`group_masked`): the masks are
    /// data its one body reads, every ragged attention's. A group no lane of
    /// which states a mask has the offset -1, which the kernel reads as
    /// "none" (every row of the group admitted, no bit read); a lane stating
    /// none in a group beside one stating a mask admits every row.
    fn group_masks_of(
        &self,
        lanes: &[super::lanes::Seated<'_>],
        composition: &poem_exec::fire::Composition,
        group_of_lane: &[i32],
        packings: &[poem_exec::fire::Packed],
        clips_of: &[Option<crate::voxels::Clips<'_>>],
    ) -> Result<
        Vec<(
            poem_ir::Selection,
            poem_ir::Selection,
            poem_exec::fire::GroupMask,
        )>,
    > {
        let stated: Vec<Option<poem_exec::fire::LaneMask>> = lanes
            .iter()
            .map(|seated| {
                seated
                    .mask
                    .filter(|_| seated.kv_less)
                    .map(|masking| poem_exec::fire::LaneMask {
                        rows: masking
                            .masks()
                            .iter()
                            .map(|mask| mask.admitted(0..mask.total).collect())
                            .collect(),
                    })
            })
            .collect();
        let reads = composition
            .lanes()
            .iter()
            .any(|row| self.group_masked.contains(row.class as usize));
        if !reads && stated.iter().all(Option::is_none) {
            return Ok(Vec::new());
        }
        (self.feeds)
            .check_group_masks(composition.lanes(), |lane| stated[lane as usize].is_some())
            .map_err(poem_exec::Error::Fire)?;
        // No lane states one: every group's offset says "none".
        let unmasked = || poem_exec::fire::GroupMask {
            bits: Vec::new(),
            indptr: std::iter::repeat_n(-1, poem_exec::fire::groups_of(group_of_lane) as usize)
                .chain([0])
                .collect(),
        };
        if stated.iter().all(Option::is_none) {
            return Ok(self
                .stated_feeds
                .iter()
                .map(|&(q, kv)| (q, kv, unmasked()))
                .collect());
        }
        let mut guests = vec![poem_exec::fire::GuestRows::default(); lanes.len()];
        for row in composition.lanes() {
            let patch = self
                .voxels
                .as_ref()
                .and_then(|store| store.seat().patch_for_class(row.class as usize));
            let clips = clips_of
                .get(row.source as usize)
                .copied()
                .flatten()
                .map(|clips| clips.clips);
            guests[row.source as usize] =
                poem_exec::fire::guest_rows(row, clips, patch).map_err(poem_exec::Error::Fire)?;
        }
        let stated: Vec<poem_exec::fire::LaneMask> = stated
            .into_iter()
            .zip(&guests)
            .map(|(mask, guest)| {
                mask.unwrap_or_else(|| poem_exec::fire::LaneMask {
                    rows: vec![vec![0..u64::MAX]; guest.count as usize],
                })
            })
            .collect();
        let masks: Vec<Option<&poem_exec::fire::LaneMask>> = stated.iter().map(Some).collect();
        let packed = |select: poem_ir::Selection| {
            packings
                .iter()
                .find(|packed| packed.key == poem_exec::fire::PackingKey::of(select))
                .ok_or_else(|| {
                    Fault::program(
                        "serve::mask",
                        format!("no packing of selection {select:?} was staged for this fire"),
                    )
                })
        };
        let mut staged = Vec::new();
        for &(q, kv) in &self.stated_feeds {
            // An attention none of the fire's lanes reach reads no row of
            // its stretch.
            let mask = poem_exec::fire::group_mask(
                composition.lanes(),
                group_of_lane,
                packed(q)?,
                packed(kv)?,
                &masks,
                &guests,
            )
            .map_err(poem_exec::Error::Fire)?
            .unwrap_or_else(unmasked);
            staged.push((q, kv, mask));
        }
        Ok(staged)
    }
}

/// Whether each of a fire's `masks` over groups fits the `room` its attention
/// has of the load (`Inputs::stage_group_masks`); where one does not, the
/// lane that asks for the most of it is refused, of those that state one.
fn masks_have_room(
    lanes: &[poem_exec::fire::LaneRow],
    group_of_lane: &[i32],
    masks: &[(
        poem_ir::Selection,
        poem_ir::Selection,
        poem_exec::fire::GroupMask,
    )],
    states: impl Fn(&poem_exec::fire::LaneRow) -> bool,
    room: u64,
) -> Result<()> {
    let past = (masks.iter())
        .map(|(_, _, mask)| mask)
        .find(|mask| mask.bits.len() as u64 > room);
    let Some(mask) = past else {
        return Ok(());
    };
    match poem_exec::fire::widest_masked(lanes, group_of_lane, [mask], states) {
        Some(lane) => Err(Fault::LaneRoom {
            lane,
            what: "bytes of masks over groups",
            need: mask.bits.len() as u64,
            have: room,
            alone: poem_exec::fire::masked_bytes(lanes, group_of_lane, [mask], lane) > room,
        }),
        None => Ok(()),
    }
}

/// Shape parameters of a fire checked by [`is_stated_eager_media`] against
/// what `tower_keys` arms (`BodySynth::Tower`: standalone 1-lane, 1-image
/// folded plain media with `patch_bucket.div_ceil(patch_fold) <= token_bucket`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct MediaFireShape {
    pub rs: record::RsBody,
    pub lanes: u32,
    pub images: u32,
    pub token_bucket: u32,
    pub patch_bucket: u32,
    pub patch_fold: u32,
}

/// Whether a fire whose present token classes are `present` and shape is
/// `shape` carries a media class in a combination that arming states eager:
/// - mixed with any other token class (e.g. image prefill beside decoding or
///   text-prefill lanes),
/// - non-plain media class (e.g. media + custom mask / scores),
/// - non-folding recurrent state (`RsBody::Buffers`/`Splits`/`Replays`),
/// - multi-lane (`lanes != 1`) or multi-image (`images != 1`, e.g. A3 span-cut
///   interleaved 8x64px fires, since `attn::ragged` bakes `groups = images`
///   into the captured tower graph and `grew_past` declines `images > 1`), or
/// - unarmed patch-padding overshoot (`patch_bucket == 0` or
///   `patch_bucket.div_ceil(patch_fold) > token_bucket`, which `tower_keys`
///   skips as unfireable).
///
/// Standalone 1-lane, 1-image folded plain-media fires within `tower_keys`'s
/// `owed <= token_bucket` guard return `false` and replay their armed
/// `BodySynth::Tower` CUDA graphs.
pub(crate) fn is_stated_eager_media(
    present: impl IntoIterator<Item = u32>,
    media: &poem_ir::ClassSet,
    plain: &poem_ir::ClassSet,
    shape: MediaFireShape,
) -> bool {
    let mut count = 0usize;
    let mut has_media = false;
    let mut all_plain = true;
    for class in present {
        count += 1;
        if media.contains(class as usize) {
            has_media = true;
        }
        if !plain.contains(class as usize) {
            all_plain = false;
        }
    }
    if !has_media {
        return false;
    }
    let fold = shape.patch_fold.max(1);
    let owed = shape.patch_bucket.div_ceil(fold).max(1);
    count > 1
        || !all_plain
        || shape.rs != record::RsBody::Folds
        || shape.lanes != 1
        || shape.images != 1
        || shape.patch_bucket == 0
        || owed > shape.token_bucket
}

/// Whether a fire whose present token classes are `present` holds two or more
/// classes one attention group joins (`exports::grouped_classes`): its rows
/// split between their windows as its groups do, which no armed body's grids
/// hold, so it walks eagerly by statement.
pub(crate) fn is_stated_eager_group(
    present: impl IntoIterator<Item = u32>,
    grouped: &poem_ir::ClassSet,
) -> bool {
    present
        .into_iter()
        .filter(|&class| grouped.contains(class as usize))
        .nth(1)
        .is_some()
}

/// Pads an adapted fire's per-row adapter routing table out to `carve_rows`
/// (the padded bucket width, e.g., power-of-two octave for adapted prefill)
/// with `-1` so padding rows never apply any adapter correction.
fn pad_adapter_routes(adapter_routes: &mut Vec<i32>, carve_rows: usize) {
    if carve_rows > adapter_routes.len() {
        adapter_routes.resize(carve_rows, -1);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MediaFireShape, buffer_pages, fold_cell, is_stated_eager_group, is_stated_eager_media,
        masks_have_room, readout_extent,
    };
    use crate::record::RsBody;

    /// A step whose masks over groups pass the load's room is refused for the
    /// lane that asks for the most alone, wherever it stands, so the rest of
    /// the step goes again; a lane stating no mask is never the one. It is the
    /// request's own fault where its group alone passes the room.
    #[test]
    fn a_step_whose_masks_have_no_room_refuses_the_lane_that_asks_the_most() {
        use poem_exec::fire::{GuestRows, LaneFacts, LaneMask, LaneRow, PackingKey};
        const ALWAYS: poem_ir::Selection = poem_ir::Selection::ALL;
        // (each lane's rows, its group, and whether it states a mask)
        let refused = |lanes: &[(u32, u32, bool)], room: u64| {
            let mut at = 0;
            let rows: Vec<LaneRow> = (0u32..)
                .zip(lanes)
                .map(|(source, &(rows, ..))| {
                    at += rows;
                    LaneRow {
                        source,
                        rows,
                        row_offset: at - rows,
                        ..LaneRow::default()
                    }
                })
                .collect();
            let facts: Vec<LaneFacts> = (lanes.iter())
                .map(|&(_, group, _)| LaneFacts { group: Some(group) })
                .collect();
            let groups = poem_exec::fire::group_of_lane(&rows, &facts);
            let key = PackingKey::of(ALWAYS);
            let packed = poem_exec::fire::pack(key, &rows, &groups, at, &|_| Vec::new())
                .expect("the lanes pack");
            let every = |rows: u32| LaneMask {
                rows: vec![vec![0..u64::MAX]; rows as usize],
            };
            let stated: Vec<LaneMask> = lanes.iter().map(|&(rows, ..)| every(rows)).collect();
            let stated: Vec<Option<&LaneMask>> = stated.iter().map(Some).collect();
            let guests: Vec<GuestRows> = (lanes.iter())
                .map(|&(rows, ..)| GuestRows {
                    count: u64::from(rows),
                    of_token: None,
                })
                .collect();
            let mask =
                poem_exec::fire::group_mask(&rows, &groups, &packed, &packed, &stated, &guests)
                    .expect("the masks lay out")
                    .expect("a lane states one");
            masks_have_room(
                &rows,
                &groups,
                &[(ALWAYS, ALWAYS, mask)],
                |row| lanes[row.source as usize].2,
                room,
            )
            .err()
            .map(|why| match crate::api::fault(why) {
                engine::Error::Lanes(lanes) => {
                    // (else a shortage, by the words a driver tells one by)
                    let own = |why: &str| {
                        let own = why.starts_with("[invalid_request] ");
                        assert_ne!(own, why.contains(" exhausted: "), "{why}");
                        own
                    };
                    (lanes.iter())
                        .map(|fault| (fault.lane, own(&fault.reason)))
                        .collect()
                }
                whole => panic!("the step is refused whole: {whole}"),
            })
        };
        // (320 rows by a context of 64, as the slab lays them)
        let room = 320 * 64 / 8;
        let (long, short) = ((256, 0, true), (16, 1, true));
        assert_eq!(refused(&[short, long], room), Some(vec![(1, true)]));
        assert_eq!(refused(&[long, short], room), Some(vec![(0, true)]));
        assert_eq!(
            refused(&[short, (32, 2, true)], room),
            None::<Vec<(u32, bool)>>
        );
        // (more rows, but in groups of fewer)
        let many = [(100, 0, true), (60, 1, true), (160, 1, false)];
        assert_eq!(refused(&many, room), Some(vec![(1, true)]));
        // (each fits by itself: past the room for what stands beside it)
        let beside = [(100, 0, true), (120, 1, true)];
        assert_eq!(refused(&beside, room), Some(vec![(1, false)]));
        let masked_beside = [(256, 0, false), short];
        assert_eq!(refused(&masked_beside, room), Some(vec![(1, false)]));
    }

    /// A lane names every page its replayed and own rows lie in, so a buffer
    /// stated a page short is refused where its pages are taken.
    #[test]
    fn a_buffer_a_page_short_of_its_lane_s_rows_is_refused() {
        // Sixteen rows replayed and sixteen of its own, across pages of 16.
        let replayed = 20..36;
        let named = buffer_pages(std::slice::from_ref(&replayed), 36..52, 16);
        assert_eq!(named, 1..4);
        assert!([7u32, 8, 9, 10].get(named.clone()).is_some());
        assert!([7u32, 8, 9].get(named).is_none());
        assert_eq!(buffer_pages(&[], 0..1, 16), 0..1);
    }

    /// A diffusion transformer's denoise fire (its caption lane beside its
    /// latents lane, one attention group) is stated eager at load, since no
    /// armed body replays its split; each of its classes alone keeps the
    /// armed bodies the lattice records; and a text model joins no classes.
    #[test]
    fn a_diffusion_denoise_composition_is_stated_eager_and_a_text_models_none() {
        let compiled = |name: &str| {
            let trace = poem_compiler::testing::deployment(name).trace(poem::Platform::Cuda);
            let budgets = poem_compiler::Budgets::of(poem_compiler::Budget::new(4, 256))
                .with_voxels(poem_compiler::VoxelLadder {
                    max_voxels: 1024,
                    buckets: vec![256, 1024],
                    max_clips: 4,
                    class_rows: Vec::new(),
                });
            let compiled = poem_compiler::compile_axes(
                &trace,
                &budgets,
                &poem_compiler::DeviceProfile::default(),
            )
            .unwrap_or_else(|why| panic!("{name} bakes: {why}"));
            crate::exports::grouped_classes(&trace, &compiled)
        };
        let grouped = compiled("z_image(size=turbo)-bf16-kv-bf16");
        let classes: Vec<u32> = grouped.iter().map(|class| class as u32).collect();
        assert!(
            classes.len() >= 2,
            "the denoiser's joint attention joins its caption and latents classes: {classes:?}"
        );
        for (at, &a) in classes.iter().enumerate() {
            assert!(!is_stated_eager_group([a], &grouped));
            for &b in &classes[at + 1..] {
                assert!(is_stated_eager_group([a, b], &grouped), "c{a}+c{b}");
            }
        }
        let text = compiled("qwen35(size=d0p8b)-bf16-kv-bf16");
        assert!(text.is_empty(), "a text model joins no classes: {text:?}");
        assert!(!is_stated_eager_group([0, 1], &text));
    }

    #[test]
    fn mixed_or_buffered_media_fires_are_stated_eager_while_standalone_folded_tower_is_bodied() {
        let media = poem_ir::ClassSet::of([1usize, 5]);
        let plain = poem_ir::ClassSet::of([0usize, 1, 16]);
        let standalone_1img = MediaFireShape {
            rs: RsBody::Folds,
            lanes: 1,
            images: 1,
            token_bucket: 1024,
            patch_bucket: 4096,
            patch_fold: 4,
        };
        // Standalone 1x1024px folded plain media fire -> armed tower body (NOT stated eager).
        assert!(!is_stated_eager_media([1], &media, &plain, standalone_1img));
        // Text-only decode / prefill / mixed fires -> armed bodies (NOT stated eager).
        let text_shape = MediaFireShape {
            images: 0,
            patch_bucket: 0,
            ..standalone_1img
        };
        assert!(!is_stated_eager_media([16], &media, &plain, text_shape));
        assert!(!is_stated_eager_media([0, 16], &media, &plain, text_shape));
        assert!(!is_stated_eager_media(
            [0, 16],
            &media,
            &plain,
            MediaFireShape {
                rs: RsBody::Buffers,
                ..text_shape
            }
        ));
        // A3 8x64px interleaved multi-image fires (b664+p2048, b4096+p2048) -> stated eager.
        assert!(is_stated_eager_media(
            [1],
            &media,
            &plain,
            MediaFireShape {
                images: 8,
                token_bucket: 664,
                patch_bucket: 2048,
                ..standalone_1img
            }
        ));
        assert!(is_stated_eager_media(
            [1],
            &media,
            &plain,
            MediaFireShape {
                images: 4,
                token_bucket: 4096,
                patch_bucket: 2048,
                ..standalone_1img
            }
        ));
        // Multi-lane concurrent media batch -> stated eager.
        assert!(is_stated_eager_media(
            [1],
            &media,
            &plain,
            MediaFireShape {
                lanes: 2,
                images: 2,
                ..standalone_1img
            }
        ));
        // Patch-padding overshoot (e.g. 272 patches -> p512, owed=128 > b96) -> stated eager.
        assert!(is_stated_eager_media(
            [1],
            &media,
            &plain,
            MediaFireShape {
                token_bucket: 96,
                patch_bucket: 512,
                ..standalone_1img
            }
        ));
        // Non-plain media class (e.g. media + custom_mask) -> stated eager.
        assert!(is_stated_eager_media([5], &media, &plain, standalone_1img));
        // Media + decoding lane (e.g. `b128[c1:128 c16:128]+p256[c1:256]`) -> stated eager.
        assert!(is_stated_eager_media(
            [1, 16],
            &media,
            &plain,
            MediaFireShape {
                lanes: 2,
                token_bucket: 128,
                patch_bucket: 256,
                ..standalone_1img
            }
        ));
        // Media + text prefill or text prefill + decode -> stated eager.
        assert!(is_stated_eager_media(
            [0, 1],
            &media,
            &plain,
            standalone_1img
        ));
        assert!(is_stated_eager_media(
            [0, 1, 16],
            &media,
            &plain,
            standalone_1img
        ));
        // Buffered/split/replay recurrent state with media -> stated eager.
        assert!(is_stated_eager_media(
            [1],
            &media,
            &plain,
            MediaFireShape {
                rs: RsBody::Buffers,
                ..standalone_1img
            }
        ));
        assert!(is_stated_eager_media(
            [1, 16],
            &media,
            &plain,
            MediaFireShape {
                rs: RsBody::Replays,
                ..standalone_1img
            }
        ));
    }

    #[test]
    fn a_fold_cell_states_every_lanes_fold_or_a_fold_a_lane() {
        assert_eq!(fold_cell(&[3], 0), Some(3));
        assert_eq!(fold_cell(&[3], 5), Some(3));
        assert_eq!(fold_cell(&[3, 4], 1), Some(4));
        assert_eq!(fold_cell(&[3, 4], 2), None);
        assert_eq!(fold_cell(&[], 0), None);
    }

    #[test]
    fn a_readout_as_tall_as_the_fire_holds_the_bucket() {
        assert_eq!(readout_extent(133, 256, 133), 256);
        assert_eq!(readout_extent(133, 256, 5), 5);
        assert_eq!(readout_extent(133, 133, 133), 133);
        assert_eq!(readout_extent(0, 64, 0), 0);
    }
}
