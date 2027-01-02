#![allow(unsafe_code)]
use poem_compiler::VoxelLadder;
use poem_exec::fire::LaneRow;
use poem_ir::Dtype;

use crate::device::Buffer;
use crate::error::{Fault, Result};
use crate::kernels_cuda::Tensor;

#[derive(Debug, Clone)]
pub struct Seat {
    pub rows: u64,
    pub clips: u64,
    /// Each voxel input the plan reads, by id: each sized and staged at
    /// its own width and element.
    pub inputs: Vec<poem_exec::feeds::Seat>,
    pub token_patch: Option<[u32; 3]>,
    pub class_patches: Vec<Option<[u32; 3]>>,
    /// Each class's voxel rows a fire carries (`poem_ir::LaneClass::voxel_rows`),
    /// by class; empty, every class the seat's rows.
    pub class_rows: Vec<Option<u64>>,
    /// Each voxel input's reading classes, by input id
    /// ([`poem_exec::feeds::Feeds::inputs`]); an input not named here is
    /// read by every class.
    pub readers: Vec<(u32, Vec<usize>)>,
}

/// One voxel input's rectangle in a payload: its id, its first byte past
/// the payload's start, and the rows it holds ([`Seat::input_rows`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Region {
    pub id: u32,
    pub first: u64,
    pub rows: u64,
}

/// Where each voxel input's rows lie in a payload: one rectangle an input,
/// in the order the seat names them, each at its own width and element (a
/// fire may feed several), each of its own rows ([`Seat::input_rows`]).
fn regions(seat: &Seat) -> (Vec<Region>, u64) {
    let mut at = 0u64;
    let regions = (seat.inputs.iter())
        .map(|input| {
            let first = at;
            let rows = seat.input_rows(input.id);
            at += (rows * input.row_bytes()).next_multiple_of(256);
            Region {
                id: input.id,
                first,
                rows,
            }
        })
        .collect();
    (regions, at)
}

impl Seat {
    /// The voxel input `id`.
    #[must_use]
    pub fn input(&self, id: u32) -> Option<poem_exec::feeds::Seat> {
        (self.inputs.iter()).find(|seat| seat.id == id).copied()
    }

    /// The bytes of every voxel input's rows, each its own rectangle of
    /// its own rows ([`Seat::input_rows`]).
    #[must_use]
    pub fn payload_bytes(&self) -> u64 {
        regions(self).1
    }

    /// The rows voxel input `id`'s rectangle holds: the widest of the
    /// classes that read it, no more than the seat's. A fire carries no
    /// more rows than the least of its lanes' classes ([`Seat::rows_for`]),
    /// and an input is fed by a lane of a class reading it, so no fire
    /// feeding it carries more. The seat's rows where a class reading it
    /// states none, or no class reads it (a channel may still feed it).
    #[must_use]
    pub fn input_rows(&self, id: u32) -> u64 {
        let Some((_, readers)) = self.readers.iter().find(|(at, _)| *at == id) else {
            return self.rows;
        };
        let rows = |class: &usize| self.class_rows.get(*class).copied().flatten();
        match readers.iter().map(rows).collect::<Option<Vec<u64>>>() {
            Some(each) if !each.is_empty() => each.into_iter().max().unwrap_or(self.rows),
            _ => self.rows,
        }
        .min(self.rows)
    }

    /// The seat over `classes`: each class's patch and voxel rows, the seat
    /// holding the widest class's rows; and each voxel input's reading
    /// classes (`feeds`, [`poem_exec::feeds::Feeds::inputs`]: an input read
    /// by several readings, one entry each, reads by all of theirs).
    #[must_use]
    pub fn with_classes(
        mut self,
        classes: &poem_ir::LaneClasses,
        feeds: &[(poem_exec::feeds::Seat, poem_ir::check::classes::ClassSet)],
    ) -> Self {
        self.class_patches = classes.classes.iter().map(|c| c.patch).collect();
        self.class_rows = classes.classes.iter().map(|c| c.voxel_rows).collect();
        if let Some(widest) = self.class_rows.iter().flatten().max() {
            self.rows = *widest;
        }
        let mut readers: Vec<(u32, Vec<usize>)> = Vec::new();
        for (input, reading) in feeds.iter().filter(|(input, _)| input.voxel()) {
            let at = match readers.iter().position(|(id, _)| *id == input.id) {
                Some(at) => at,
                None => {
                    readers.push((input.id, Vec::new()));
                    readers.len() - 1
                }
            };
            for class in reading.iter() {
                if !readers[at].1.contains(&class) {
                    readers[at].1.push(class);
                }
            }
        }
        self.readers = readers;
        self
    }

    /// The voxel rows a fire of `lanes` carries: the least of its voxel
    /// lanes' classes' rows, the seat's where it states none.
    #[must_use]
    pub fn rows_for(&self, lanes: &[LaneRow]) -> u64 {
        lanes
            .iter()
            .filter(|lane| lane.voxels > 0)
            .filter_map(|lane| self.class_rows.get(lane.class as usize).copied().flatten())
            .min()
            .unwrap_or(self.rows)
            .min(self.rows)
    }

    #[must_use]
    pub fn patch_for_class(&self, class: usize) -> Option<[u32; 3]> {
        if self.class_patches.is_empty() {
            self.token_patch
        } else {
            self.class_patches.get(class).copied().flatten()
        }
    }

    /// The seat a load of `compiled` at `ladder` lays: its classes' rows
    /// and each input's readers ([`Seat::with_classes`]), as the fit prices
    /// it and the store reserves it.
    #[must_use]
    pub fn laid(
        trace: &poem_ir::Trace,
        compiled: &poem_compiler::CompiledModel,
        ladder: &VoxelLadder,
    ) -> Seat {
        let classes = poem_exec::feeds::lane_classes(trace, compiled, &[]);
        let feeds = poem_exec::feeds::Feeds::of(trace, compiled);
        Seat::of(trace, ladder).with_classes(&classes, &feeds.inputs)
    }

    /// The seat of `trace`'s voxel inputs at `ladder`'s top.
    #[must_use]
    pub fn of(trace: &poem_ir::Trace, ladder: &VoxelLadder) -> Seat {
        let token_patch = trace.values.iter().find_map(|decl| match decl.def {
            poem_ir::Def::Input(poem_ir::RuntimeInput::TokenGrid { p }) => Some(p),
            _ => None,
        });
        Seat {
            rows: u64::from(ladder.max_voxels),
            clips: u64::from(ladder.max_clips),
            inputs: poem_exec::feeds::voxel_inputs(trace),
            token_patch,
            class_patches: Vec::new(),
            class_rows: Vec::new(),
            readers: Vec::new(),
        }
    }
}

pub struct Store {
    seat: Seat,
    buffer: Buffer,
    grid: u64,
    token_grid: u64,
    clip_lanes: u64,
    /// Each voxel input's rectangle, past `payload`.
    regions: Vec<Region>,
    payload: u64,
}

#[derive(Debug, Clone)]
pub struct Handles {
    pub grid: Tensor,
    pub token_grid: Option<Tensor>,
    /// Each voxel input the fire feeds, by id, over the fire's voxel rows.
    pub voxels: Vec<(u32, Tensor)>,
    /// Each clip's lane: its row in the fire's recurrent lane tables.
    pub clip_lanes: Tensor,
}

impl Handles {
    /// The rows of the voxel input `id`, where the fire feeds it.
    #[must_use]
    pub fn voxel(&self, id: u32) -> Option<Tensor> {
        (self.voxels.iter())
            .find(|(fed, _)| *fed == id)
            .map(|(_, t)| *t)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Clips<'a> {
    pub lane: u32,
    pub clips: &'a [[u32; 3]],
    pub payload: &'a [u8],
    /// The voxel input a host `payload` feeds.
    pub input: u32,
}

impl Clips<'_> {
    #[must_use]
    pub fn voxels(&self) -> u64 {
        self.clips
            .iter()
            .map(|[t, h, w]| u64::from(*t) * u64::from(*h) * u64::from(*w))
            .sum()
    }
}

/// A voxel input a fire feeds: its seat, and its rows laid from the host
/// (none where a channel feeds them on the device).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fed {
    pub input: poem_exec::feeds::Seat,
    pub payload: Vec<u8>,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Tables {
    pub grid: Vec<i32>,
    pub token_grid: Vec<i32>,
    /// Each voxel input the fire feeds, in the order first fed.
    pub fed: Vec<Fed>,
    pub rows: u64,
    /// The voxel rows a fire of its lanes' classes carries ([`Seat::rows_for`]).
    pub ceiling: u64,
    /// Each clip's lane in the fire ([`Handles::clip_lanes`]).
    pub clip_lanes: Vec<i32>,
}

impl Tables {
    /// The tables of a fire of `lanes`: each lane's clips (its first shot
    /// of `of_lane`; every shot of a lane states the same clips), each
    /// voxel input a shot lays from the host at the lane's rows, and each
    /// input a channel feeds (`fed`), every input its own rows. A clip names
    /// its lane by the row of `lanes`, as the fire's lane tables are laid,
    /// not by the order the lanes were submitted in.
    pub fn of(
        seat: &Seat,
        lanes: &[LaneRow],
        of_lane: &[Vec<Clips<'_>>],
        fed: &[u32],
    ) -> Result<Tables> {
        let clips_total: usize = lanes.iter().map(|lane| lane.clips as usize).sum();
        let voxels_total: usize = lanes.iter().map(|lane| lane.voxels as usize).sum();
        let reads = !seat.inputs.is_empty();
        let mut inputs: Vec<Fed> = Vec::new();
        if reads {
            for &id in fed {
                let Some(input) = seat.input(id) else {
                    return Err(Fault::VoxelPayload {
                        lane: lanes.first().map_or(0, |lane| lane.source),
                        what: "the channel-fed voxel input is not one the plan reads",
                    });
                };
                if !inputs.iter().any(|held| held.input.id == id) {
                    inputs.push(Fed {
                        input,
                        payload: Vec::new(),
                    });
                }
            }
            for lane in lanes {
                let shots = of_lane
                    .get(lane.source as usize)
                    .map_or(&[][..], Vec::as_slice);
                for shot in shots.iter().filter(|shot| !shot.payload.is_empty()) {
                    let Some(named) = seat.input(shot.input).filter(|named| {
                        shot.payload.len() as u64 == shot.voxels() * named.row_bytes()
                    }) else {
                        return Err(Fault::VoxelPayload {
                            lane: lane.source,
                            what: "the payload is not one row per voxel of the clips of a voxel \
                                   input the plan reads",
                        });
                    };
                    let row_bytes = named.row_bytes() as usize;
                    let at = match inputs.iter().position(|held| held.input.id == named.id) {
                        Some(at) => at,
                        None => {
                            inputs.push(Fed {
                                input: named,
                                payload: Vec::new(),
                            });
                            inputs.len() - 1
                        }
                    };
                    let payload = &mut inputs[at].payload;
                    if payload.is_empty() {
                        payload.resize(voxels_total * row_bytes, 0);
                    }
                    let first = lane.voxel_offset as usize * row_bytes;
                    payload[first..first + shot.payload.len()].copy_from_slice(shot.payload);
                }
            }
        }
        let mut grid = vec![0i32; clips_total * 4];
        let mut token_grid = if seat.token_patch.is_some() {
            vec![0i32; clips_total * 4]
        } else {
            Vec::new()
        };
        let mut clip_lanes = vec![0i32; clips_total];
        for (at_lane, lane) in lanes.iter().enumerate() {
            let shots = of_lane
                .get(lane.source as usize)
                .map_or(&[][..], Vec::as_slice);
            let Some(shot) = shots.first().copied() else {
                continue;
            };
            if shot.clips.len() != lane.clips as usize
                || shot.voxels() != u64::from(lane.voxels)
                || shots.iter().any(|other| other.clips != shot.clips)
            {
                return Err(Fault::VoxelPayload {
                    lane: lane.source,
                    what: "the clips composed are not the clips submitted",
                });
            }
            let patch = seat.patch_for_class(lane.class as usize);
            let mut row: i64 = i64::from(lane.voxel_offset);
            let mut token_row: i64 = i64::from(lane.row_offset);
            for (c, [t, h, w]) in shot.clips.iter().enumerate() {
                clip_lanes[lane.clip_offset as usize + c] = at_lane as i32;
                let at = (lane.clip_offset as usize + c) * 4;
                grid[at..at + 4].copy_from_slice(&[*t as i32, *h as i32, *w as i32, row as i32]);
                row += i64::from(*t) * i64::from(*h) * i64::from(*w);
                if let Some(p) = patch {
                    if p.contains(&0) || t % p[0] != 0 || h % p[1] != 0 || w % p[2] != 0 {
                        return Err(Fault::VoxelPayload {
                            lane: lane.source,
                            what: "a clip's box does not divide by the plan's token patch",
                        });
                    }
                    let [tt, th, tw] = [t / p[0], h / p[1], w / p[2]];
                    token_grid[at..at + 4].copy_from_slice(&[
                        tt as i32,
                        th as i32,
                        tw as i32,
                        token_row as i32,
                    ]);
                    token_row += i64::from(tt) * i64::from(th) * i64::from(tw);
                }
            }
            // A lane whose class reads no token grid is one row (a VAE's);
            // one that does carries its clips' patches, then any pad rows.
            if patch.is_some()
                && lane.rows != 1
                && token_row > i64::from(lane.row_offset) + i64::from(lane.rows)
            {
                return Err(Fault::VoxelPayload {
                    lane: lane.source,
                    what: "the lane's clips have more patches than the lane has token rows",
                });
            }
        }
        Ok(Tables {
            grid,
            token_grid,
            fed: inputs,
            rows: voxels_total as u64,
            ceiling: seat.rows_for(lanes),
            clip_lanes,
        })
    }
}

impl Store {
    pub fn reserve(seat: Seat) -> Result<Store> {
        let align = |bytes: u64| bytes.next_multiple_of(256);
        let grid = 0u64;
        let token_grid = align(seat.clips * 16);
        let clip_lanes = token_grid
            + if seat.token_patch.is_some() {
                align(seat.clips * 16)
            } else {
                0
            };
        let payload = clip_lanes + align(seat.clips * 4);
        let (regions, bytes) = regions(&seat);
        let total = payload + bytes;
        Ok(Store {
            seat,
            // A run of the activation's span, laid by the load.
            buffer: Buffer::lent(total as usize),
            grid,
            token_grid,
            clip_lanes,
            regions,
            payload,
        })
    }

    #[must_use]
    pub fn seat(&self) -> Seat {
        self.seat.clone()
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.buffer.bytes() as u64
    }

    /// The store lies at `base` from here on: a run of the activation's
    /// span the load holds backed and zeroed, of [`Store::bytes`].
    pub fn lay(&mut self, base: u64) {
        self.buffer.lay(base);
    }

    pub fn stage(&mut self, stream: *mut core::ffi::c_void, tables: &Tables) -> Result<Handles> {
        let clips = (tables.grid.len() / 4) as u64;
        if clips > self.seat.clips {
            return Err(Fault::Ceiling {
                what: "clips",
                need: clips,
                have: self.seat.clips,
            });
        }
        let rows = tables.rows;
        let have = tables.ceiling.min(self.seat.rows);
        if rows > have {
            return Err(Fault::Ceiling {
                what: "voxel rows of the fire's classes",
                need: rows,
                have,
            });
        }
        let base = self.buffer.ptr();
        // Each table is staged to every clip the seat holds, those past the
        // fire's empty: a body recorded over more clips than this fire
        // carries reads every row of its tables, and a row a wider fire
        // staged before would name a clip this one never fed.
        let seated = usize::try_from(self.seat.clips).unwrap_or(usize::MAX);
        let padded = |table: &[i32], width: usize| to_seat(table, width, seated);
        self.buffer
            .stage(stream, self.grid, i32_bytes(&padded(&tables.grid, 4)))?;
        if !tables.token_grid.is_empty() {
            self.buffer.stage(
                stream,
                self.token_grid,
                i32_bytes(&padded(&tables.token_grid, 4)),
            )?;
        }
        self.buffer.stage(
            stream,
            self.clip_lanes,
            i32_bytes(&padded(&tables.clip_lanes, 1)),
        )?;
        let mut voxels = Vec::with_capacity(tables.fed.len());
        for fed in &tables.fed {
            let Some(&Region {
                first, rows: held, ..
            }) = (self.regions.iter()).find(|region| region.id == fed.input.id)
            else {
                return Err(Fault::VoxelPayload {
                    lane: 0,
                    what: "a voxel input the fire feeds is not one the store seats",
                });
            };
            within(
                Region {
                    id: fed.input.id,
                    first,
                    rows: held,
                },
                fed,
                rows,
            )?;
            if !fed.payload.is_empty() {
                self.buffer
                    .stage(stream, self.payload + first, &fed.payload)?;
            }
            let rows = rows as u32;
            let at = base + self.payload + first;
            voxels.push((
                fed.input.id,
                Tensor::new(at, rows, fed.input.width, fed.input.dtype),
            ));
        }
        Ok(Handles {
            grid: Tensor::new(base + self.grid, clips as u32, 4, Dtype::I32),
            token_grid: (!tables.token_grid.is_empty())
                .then(|| Tensor::new(base + self.token_grid, clips as u32, 4, Dtype::I32)),
            voxels,
            clip_lanes: Tensor::new(base + self.clip_lanes, clips as u32, 1, Dtype::I32),
        })
    }
}

/// Whether a fire of `rows` voxel rows feeding `fed` writes and binds
/// within its input's rectangle (`region`, the rows of the widest class
/// reading it): refused by the input's name where it would not, so no fire
/// writes, or a body reads, the rectangle after it.
fn within(region: Region, fed: &Fed, rows: u64) -> Result<()> {
    let row_bytes = fed.input.row_bytes();
    let bytes = (fed.payload.len() as u64).max(rows * row_bytes);
    if rows > region.rows || bytes > region.rows * row_bytes {
        return Err(Fault::Unbound {
            what: format!(
                "voxel input {}'s rows: this fire carries {rows} ({bytes} bytes) and the \
                 store's rectangle for it holds {}, the widest class reading it",
                region.id, region.rows
            ),
        });
    }
    Ok(())
}

/// `table`, a row of `width` words a clip, padded with empty rows to the
/// `seated` clips a seat holds: what [`Store::stage`] writes, so no row past
/// a fire's clips names a clip an earlier fire staged.
fn to_seat(table: &[i32], width: usize, seated: usize) -> Vec<i32> {
    let mut padded = table.to_vec();
    padded.resize(seated.saturating_mul(width).max(table.len()), 0);
    padded
}

/// Each grid a grid rule of a trace makes, to the grid it reads and the
/// rule ([`grid_makers`]): found once a trace, a fire's chains read it.
pub(crate) type GridMakers =
    std::collections::HashMap<poem_ir::ValueId, (poem_ir::ValueId, poem_ir::GridRule)>;

/// The [`GridMakers`] of `trace`: each grid's first maker.
pub(crate) fn grid_makers(trace: &poem_ir::Trace) -> GridMakers {
    use poem_ir::{Conv, Operation};

    trace
        .nodes
        .iter()
        .filter_map(|node| match &node.op {
            Operation::Conv(Conv::Grid { grid, rule, y }) => Some((*y, (*grid, *rule))),
            _ => None,
        })
        .rev()
        .collect()
}

/// The grid rules `grid` is made by from the fire's grid, in order (over
/// its trace's `makers`); none where another op made it.
fn chain(
    trace: &poem_ir::Trace,
    makers: &GridMakers,
    grid: poem_ir::ValueId,
) -> Option<Vec<poem_ir::GridRule>> {
    use poem_ir::{Def, RuntimeInput};

    let mut rules = Vec::new();
    let mut at = grid;
    loop {
        if matches!(
            trace.values[at.0 as usize].def,
            Def::Input(RuntimeInput::Grid)
        ) {
            break;
        }
        let step = *makers.get(&at)?;
        rules.push(step.1);
        at = step.0;
        if rules.len() > trace.values.len() {
            return None;
        }
    }
    rules.reverse();
    Some(rules)
}

#[must_use]
pub(crate) fn host_grid(
    trace: &poem_ir::Trace,
    makers: &GridMakers,
    fire_grid: &[i32],
    grid: poem_ir::ValueId,
) -> Option<Vec<i32>> {
    let mut table = fire_grid.to_vec();
    for rule in chain(trace, makers, grid)? {
        table = rule.apply(&table)?;
    }
    Some(table)
}

/// Whether a fire of one clip, `fire_grid`, writes no more of `rule`'s out
/// rows than they are carved at: `ceil(voxels x num / den)` of the fire's
/// voxels, the share the chain to `grid` and `rule` make together. A clip
/// short of a stride makes a whole out row of a fraction of one; alone in
/// its fire, that row is the one the carve rounds up to.
fn fits_alone(
    trace: &poem_ir::Trace,
    makers: &GridMakers,
    fire_grid: &[i32],
    grid: poem_ir::ValueId,
    rule: poem_ir::GridRule,
    extent: [u32; 3],
) -> bool {
    let [clip] = fire_grid.as_chunks::<4>().0 else {
        return false;
    };
    let (Some(rules), Some(out)) = (chain(trace, makers, grid), rule.out_extent(extent)) else {
        return false;
    };
    let vol = |e: [u64; 3]| e[0] * e[1] * e[2];
    let (num, den) = rules.iter().chain([&rule]).fold((1u64, 1u64), |(n, d), r| {
        let (rn, rd) = r.row_scale();
        (n * u64::from(rn), d * u64::from(rd))
    });
    let voxels = vol([clip[0], clip[1], clip[2]].map(|n| u64::try_from(n).unwrap_or(0)));
    vol(out.map(u64::from)) <= (voxels * num).div_ceil(den)
}

/// Whether node `at` of `trace` computes over a row of `class`: its guard
/// holds for a word of the class (which a guard stated before the program
/// splits into readings does for every class, whichever needs it). Every
/// node does over a class `classes` does not name.
pub(crate) fn runs_over(
    trace: &poem_ir::Trace,
    classes: &poem_ir::ClassTable,
    at: usize,
    class: usize,
) -> bool {
    match (trace.nodes.get(at), classes.classes.get(class)) {
        (Some(node), Some(class)) => class.words.iter().any(|&word| node.guard.holds(word)),
        _ => true,
    }
}

/// Whether every grid rule of `trace` its chain reaches from the fire's grid
/// maps a clip of `extent`, within the share its planes are carved at, and
/// every tiling pads the clip it reaches within its share: the clips a fire
/// passes [`check_grid_rules`] with. Only the nodes `runs` keeps (by their
/// index) are rules: a class's own, where a block is a class's. A load
/// asks [`ClipRules`] found once; its tests ask this, a walk a probe.
#[cfg(test)]
pub(crate) fn maps_clip(
    trace: &poem_ir::Trace,
    makers: &GridMakers,
    runs: &dyn Fn(usize) -> bool,
    extent: [u32; 3],
) -> bool {
    ClipRules::of(trace, makers, runs).maps(extent)
}

/// The spatial block each class's synthetic clips are laid in, found once a
/// class of a trace: what a load's walk, sizing and arming lay every
/// synthetic fire of the class in, which only the trace decides.
#[derive(Default)]
pub(crate) struct Blocks {
    blocks: std::sync::Mutex<std::collections::BTreeMap<usize, [u32; 3]>>,
    frames: std::sync::Mutex<std::collections::BTreeMap<usize, Frames>>,
}

/// The frames a class's synthetic clips may hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Frames {
    /// Whether one may hold more than its block ([`ClipRules::longer`]).
    pub longer: bool,
    /// The fewest one holds ([`ClipRules::least_frames`]).
    pub least: u32,
}

impl Blocks {
    /// `class`'s block, `find` finding it the first time it is asked.
    pub(crate) fn of(&self, class: usize, find: impl FnOnce() -> [u32; 3]) -> [u32; 3] {
        let mut found = (self.blocks.lock()).expect("the voxel blocks' lock poisoned");
        *found.entry(class).or_insert_with(find)
    }

    /// The frames `class`'s clips may hold, `find` finding them the first
    /// time it is asked.
    pub(crate) fn frames(&self, class: usize, find: impl FnOnce() -> Frames) -> Frames {
        let mut found = (self.frames.lock()).expect("the voxel blocks' lock poisoned");
        *found.entry(class).or_insert_with(find)
    }
}

/// What a clip meets of a trace, as a fire's clips pass
/// [`check_grid_rules`]: each grid rule, tiling and reflecting conv the
/// nodes `runs` keeps hold, beside the chain of rules its grid is made by
/// from the fire's. Found once, a search over extents asks each one
/// arithmetic alone.
pub(crate) struct ClipRules {
    checks: Vec<(Vec<poem_ir::GridRule>, ClipCheck)>,
}

/// A grid rule's own check of the extent its grid reaches, or a tiling's;
/// a conv reflecting its pads, which mirrors only a box each reflected side
/// is shorter than ([`poem_ir::PadMode::refusal`]); or group bounds read at
/// a grid each extent divided by `down` makes (`GeomKind::GroupIndptrAt`),
/// which a clip `down` divides alone reaches (a fire's are refused at
/// `Feeds::check_clips`; a load's synthetic clips are laid so).
enum ClipCheck {
    Rule(poem_ir::GridRule),
    Tiling(poem_ir::Tiling),
    Mirrors {
        at: usize,
        modes: [poem_ir::PadMode; 3],
        pad: [u32; 3],
        pad_back: [u32; 3],
        causal_t: bool,
    },
    Divides([u32; 3]),
    /// An op reading, row beside row, values of two grids: the box this
    /// chain reaches is the check's own (a picture's encoder whose shortcut
    /// folds two frames its convolution keeps reads clips of one).
    Meets(Vec<poem_ir::GridRule>),
}

/// The grid each value of `trace` with voxel rows lies on, where the nodes
/// `runs` keeps tell it: its op's own, or that of what it was made of.
fn grids_of(trace: &poem_ir::Trace, runs: &dyn Fn(usize) -> bool) -> Vec<Option<poem_ir::ValueId>> {
    use poem_ir::{Conv, Def, Operands, Operation, Ty, ValueId};

    let voxel = |v: ValueId| {
        matches!(&trace.values[v.0 as usize].ty, Ty::Tensor { shape, .. }
            if shape.first().and_then(|dim| dim.axis()) == Some(poem_ir::RowAxis::Voxels))
    };
    fn of(
        trace: &poem_ir::Trace,
        grids: &[Option<ValueId>],
        v: ValueId,
    ) -> Option<poem_ir::ValueId> {
        match &trace.values[v.0 as usize].def {
            Def::Merge(arms) => arms.iter().find_map(|(arm, _)| of(trace, grids, *arm)),
            _ => grids[v.0 as usize],
        }
    }
    let mut grids = vec![None; trace.values.len()];
    let (mut read, mut made) = (Vec::new(), Vec::new());
    for (_, node) in trace.nodes.iter().enumerate().filter(|&(at, _)| runs(at)) {
        let laid = match &node.op {
            Operation::Conv(conv) => match conv {
                Conv::Conv3d { y_grid, .. }
                | Conv::Upsample { y_grid, .. }
                | Conv::ResizeBilinear { y_grid, .. }
                | Conv::PixelShuffle { y_grid, .. }
                | Conv::PixelUnshuffle { y_grid, .. }
                | Conv::AvgDown { y_grid, .. }
                | Conv::MaxDown { y_grid, .. } => Some(*y_grid),
                Conv::GroupNorm { grid, .. }
                | Conv::CacheStore { grid, .. }
                | Conv::OfClip { grid, .. }
                | Conv::Unpatchify { grid, .. }
                | Conv::Unwindows { grid, .. } => Some(*grid),
                // (a window's rows lie by windows, no longer as a clip's)
                Conv::Windows { .. }
                | Conv::Grid { .. }
                | Conv::Patchify { .. }
                | Conv::Cells { .. } => None,
            },
            op => {
                read.clear();
                op.inputs(&mut read);
                (read.iter().filter(|&&v| voxel(v))).find_map(|&v| of(trace, &grids, v))
            }
        };
        made.clear();
        node.op.outputs(&mut made);
        for &v in made.iter().filter(|&&v| voxel(v)) {
            grids[v.0 as usize] = laid;
        }
    }
    for at in 0..grids.len() {
        if grids[at].is_none() {
            grids[at] = of(trace, &grids, ValueId(at as u32));
        }
    }
    grids
}

impl ClipRules {
    pub(crate) fn of(
        trace: &poem_ir::Trace,
        makers: &GridMakers,
        runs: &dyn Fn(usize) -> bool,
    ) -> ClipRules {
        use poem_ir::{Conv, Operation};

        let mut checks: Vec<(Vec<poem_ir::GridRule>, ClipCheck)> = (trace.nodes.iter().enumerate())
            .filter(|&(at, _)| runs(at))
            .filter_map(|(at, node)| {
                let (grid, check) = match &node.op {
                    Operation::Conv(
                        Conv::Windows { grid, tiling, .. } | Conv::Unwindows { grid, tiling, .. },
                    ) => (*grid, ClipCheck::Tiling(*tiling)),
                    Operation::Conv(Conv::Grid { grid, rule, .. }) => {
                        (*grid, ClipCheck::Rule(*rule))
                    }
                    Operation::Conv(Conv::Conv3d {
                        grid,
                        pad,
                        pad_back,
                        causal_t,
                        pad_mode,
                        ..
                    }) if pad_mode.contains(&poem_ir::PadMode::Reflect) => (
                        *grid,
                        ClipCheck::Mirrors {
                            at,
                            modes: *pad_mode,
                            pad: *pad,
                            pad_back: *pad_back,
                            causal_t: *causal_t,
                        },
                    ),
                    _ => return None,
                };
                // A grid another op made: no rule of the fire's reaches it.
                Some((chain(trace, makers, grid)?, check))
            })
            .collect();
        let mut read = Vec::new();
        for (_, node) in trace.nodes.iter().enumerate().filter(|&(at, _)| runs(at)) {
            read.clear();
            poem_ir::Operands::inputs(&node.op, &mut read);
            for value in &read {
                if let Some(poem_ir::Def::Input(poem_ir::RuntimeInput::Geometry {
                    kind: poem_ir::GeomKind::GroupIndptrAt { down, .. },
                })) = trace.values.get(value.0 as usize).map(|decl| &decl.def)
                {
                    checks.push((Vec::new(), ClipCheck::Divides(*down)));
                }
            }
        }
        let grids = grids_of(trace, runs);
        for (_, node) in trace.nodes.iter().enumerate().filter(|&(at, _)| runs(at)) {
            if !matches!(node.op, Operation::Elemwise(_)) {
                continue;
            }
            read.clear();
            poem_ir::Operands::inputs(&node.op, &mut read);
            let mut laid = (read.iter())
                .filter_map(|v| grids[v.0 as usize])
                .collect::<Vec<_>>();
            laid.sort_unstable();
            laid.dedup();
            let mut chains = laid.iter().filter_map(|&grid| chain(trace, makers, grid));
            let Some(first) = chains.next() else { continue };
            for other in chains.filter(|other| *other != first) {
                let known = checks.iter().any(|(chain, check)| {
                    *chain == first && matches!(check, ClipCheck::Meets(held) if *held == other)
                });
                if !known {
                    checks.push((first.clone(), ClipCheck::Meets(other)));
                }
            }
        }
        ClipRules { checks }
    }

    /// Whether the values an op reads beside each other all lie alike of a
    /// clip of `extent` ([`ClipCheck::Meets`]).
    pub(crate) fn meets(&self, extent: [u32; 3]) -> bool {
        self.checks.iter().all(|(chain, check)| match check {
            ClipCheck::Meets(other) => {
                let (one, other) = (reached(chain, extent), reached(other, extent));
                one.zip(other).is_none_or(|(one, other)| one == other)
            }
            _ => true,
        })
    }

    /// Whether a clip of several of `block`'s frames is one these rules'
    /// values lie alike of, as one of its own is.
    pub(crate) fn longer(&self, block: [u32; 3]) -> bool {
        (2..=LONGER).all(|n| self.meets([block[0].saturating_mul(n), block[1], block[2]]))
    }

    /// Whether every rule maps a clip of `extent`, every tiling pads it
    /// within its share and every conv reflecting its pads mirrors it.
    pub(crate) fn maps(&self, extent: [u32; 3]) -> bool {
        self.holds(extent, true)
    }

    /// The frames a clip holds a whole number of: what divides its time
    /// where group bounds are read ([`ClipCheck::Divides`]), every one's.
    pub(crate) fn frames(&self) -> u32 {
        let divides = self.checks.iter().filter_map(|(_, check)| match check {
            ClipCheck::Divides(down) => Some(down[0].max(1)),
            _ => None,
        });
        divides.fold(1, |frames, down| {
            let mut whole = frames;
            while !whole.is_multiple_of(down) {
                whole += frames;
            }
            whole
        })
    }

    /// The fewest frames of which every rule makes one at least: a
    /// speech encoder's strides over time take 3200 samples to a frame, and
    /// of fewer a convolution of them lands no row. One where none is found.
    pub(crate) fn least_frames(&self) -> u32 {
        let made = |rules: &[poem_ir::GridRule], last: Option<&poem_ir::GridRule>, n: u32| {
            (rules.iter().chain(last))
                .try_fold(n, |n, rule| rule.out_along(0, n).filter(|&n| n > 0))
                .is_some()
        };
        (1..=LONGEST_STRIDES)
            .find(|&n| {
                self.checks.iter().all(|(chain, check)| match check {
                    ClipCheck::Rule(rule) => made(chain, Some(rule), n),
                    _ => made(chain, None, n),
                })
            })
            .unwrap_or(1)
    }

    /// Whether some rule makes nothing of a clip of `extent`, or refuses it.
    #[cfg(test)]
    pub(crate) fn empties(&self, extent: [u32; 3]) -> bool {
        self.checks.iter().any(|(chain, check)| {
            let last = match check {
                ClipCheck::Rule(rule) => Some(rule),
                _ => None,
            };
            (chain.iter().chain(last))
                .try_fold(extent, |extent, rule| rule.out_extent(extent))
                .is_none_or(|made| made.contains(&0))
        })
    }

    /// Whether a conv these rules gather reflects its pads.
    pub(crate) fn mirrors(&self) -> bool {
        (self.checks.iter()).any(|(_, check)| matches!(check, ClipCheck::Mirrors { .. }))
    }

    /// [`ClipRules::maps`] of a block's plane: a reflecting conv's time is
    /// the clips' to meet, laid along it ([`ClipRules::unmirrored`]).
    pub(crate) fn maps_plane(&self, extent: [u32; 3]) -> bool {
        self.holds(extent, false)
    }

    /// Why a clip of `extent` can't be read by a conv reflecting its pads
    /// ([`poem_ir::PadMode::refusal`]): the conv, the words, and the least
    /// box it reads that it mirrors. None where every one mirrors it.
    pub(crate) fn unmirrored(&self, extent: [u32; 3]) -> Option<String> {
        self.checks.iter().find_map(|(chain, check)| {
            let ClipCheck::Mirrors {
                at,
                modes,
                pad,
                pad_back,
                causal_t,
            } = check
            else {
                return None;
            };
            let read = reached(chain, extent)?;
            let why = poem_ir::PadMode::refusal(*modes, *pad, *pad_back, *causal_t, read)?;
            let least: [u32; 3] = std::array::from_fn(|axis| {
                let back = if *causal_t && axis == 0 {
                    0
                } else {
                    pad_back[axis]
                };
                if modes[axis] == poem_ir::PadMode::Reflect {
                    pad[axis].max(back) + 1
                } else {
                    1
                }
            });
            Some(format!(
                "node {at}, a conv reflecting its pads, reads a {}x{}x{} box of a {}x{}x{} clip: \
                 {why}; it mirrors a box of {}x{}x{} or more",
                read[0],
                read[1],
                read[2],
                extent[0],
                extent[1],
                extent[2],
                least[0],
                least[1],
                least[2]
            ))
        })
    }

    fn holds(&self, extent: [u32; 3], time: bool) -> bool {
        let clip = extent;
        self.checks.iter().all(|(chain, check)| {
            // A box an earlier rule (checked itself) refuses.
            let Some(extent) = reached(chain, clip) else {
                return true;
            };
            match check {
                ClipCheck::Meets(other) => reached(other, clip).is_none_or(|other| other == extent),
                ClipCheck::Tiling(tiling) => tiling.admits(extent),
                ClipCheck::Rule(rule) => rule.out_extent(extent).is_some() && rule.admits(extent),
                ClipCheck::Mirrors {
                    modes,
                    pad,
                    pad_back,
                    causal_t,
                    ..
                } => {
                    let mut modes = *modes;
                    if !time {
                        modes[0] = poem_ir::PadMode::Zero;
                    }
                    poem_ir::PadMode::refusal(modes, *pad, *pad_back, *causal_t, extent).is_none()
                }
                ClipCheck::Divides(down) => (0..3).all(|a| extent[a] % down[a].max(1) == 0),
            }
        })
    }
}

/// The blocks of frames, laid end to end, a class is asked of whether its
/// clips may be longer than one: past the strides in time a chain takes.
const LONGER: u32 = 9;

/// The most frames looked for of which a class's strides make one.
const LONGEST_STRIDES: u32 = 1 << 14;

/// The box a clip of `extent` is where `chain`'s rules, applied in turn,
/// take it; none where one refuses it.
fn reached(chain: &[poem_ir::GridRule], extent: [u32; 3]) -> Option<[u32; 3]> {
    let [t, h, w] = extent.map(|n| i32::try_from(n).unwrap_or(i32::MAX));
    let mut table = vec![t, h, w, 0];
    for rule in chain {
        table = rule.apply(&table)?;
    }
    Some([table[0], table[1], table[2]].map(|n| u32::try_from(n).unwrap_or(0)))
}

/// Refuses a fire whose clips some grid rule of the trace does not admit
/// ([`poem_ir::GridRule::admits`]): its out rows would pass the share the
/// rule's planes were carved at. A clip meets only the rules that run over
/// its lane's class (`clip_classes`, a class a clip, `u32::MAX` for one no
/// lane claims, which meets every rule): another reading's never sees its
/// grid.
pub(crate) fn check_grid_rules(
    trace: &poem_ir::Trace,
    makers: &GridMakers,
    classes: &poem_ir::ClassTable,
    clip_classes: &[u32],
    fire_grid: &[i32],
) -> Result<()> {
    use poem_ir::{Conv, Operation};

    // A side reflected as wide as its axis, where a conv reads the clip, has
    // no voxels to mirror ([`poem_exec::feeds::reflect_refusal`]).
    for (k, clip) in fire_grid.as_chunks::<4>().0.iter().enumerate() {
        let class = clip_classes
            .get(k)
            .map_or(usize::MAX, |&class| class as usize);
        let extent = [clip[0], clip[1], clip[2]].map(|n| u32::try_from(n).unwrap_or(0));
        if let Some(why) = poem_exec::feeds::reflect_refusal(trace, classes, class, extent) {
            return Err(Fault::Program {
                at: "voxel grid",
                why,
            });
        }
    }
    for (at, node) in trace.nodes.iter().enumerate() {
        // (ahead of its guard: few nodes hold a rule, and every fire asks)
        if !matches!(
            node.op,
            Operation::Conv(Conv::Windows { .. } | Conv::Unwindows { .. } | Conv::Grid { .. })
        ) {
            continue;
        }
        let meets = |clip: usize| {
            clip_classes
                .get(clip)
                .is_none_or(|&class| runs_over(trace, classes, at, class as usize))
        };
        if !(0..fire_grid.len() / 4).any(meets) {
            continue;
        }
        // A tiling pads each clip within the share its window-major rows are
        // carved at ([`poem_ir::Tiling::admits`]).
        if let Operation::Conv(
            Conv::Windows { grid, tiling, .. } | Conv::Unwindows { grid, tiling, .. },
        ) = &node.op
        {
            let Some(table) = host_grid(trace, makers, fire_grid, *grid) else {
                continue;
            };
            for (_, clip) in table
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
                .filter(|(k, _)| meets(*k))
            {
                let extent = [clip[0], clip[1], clip[2]].map(|n| u32::try_from(n).unwrap_or(0));
                if !tiling.admits(extent) {
                    return Err(Fault::Program {
                        at: "voxel grid",
                        why: format!(
                            "a {}x{}x{} clip pads past the {:?} share {tiling:?} carves its \
                             windows at (use extents whose padding stays within it)",
                            extent[0],
                            extent[1],
                            extent[2],
                            tiling.row_scale(),
                        ),
                    });
                }
            }
            continue;
        }
        let Operation::Conv(Conv::Grid { grid, rule, .. }) = &node.op else {
            continue;
        };
        // A grid this rule's chain does not reach from the fire's (another
        // op made it) or a box an earlier rule maps to nothing writes no out
        // rows of this rule's to check.
        let Some(table) = host_grid(trace, makers, fire_grid, *grid) else {
            continue;
        };
        for (_, clip) in table
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .filter(|(k, _)| meets(*k))
        {
            let extent = [clip[0], clip[1], clip[2]].map(|n| u32::try_from(n).unwrap_or(0));
            if !rule.admits(extent) && !fits_alone(trace, makers, fire_grid, *grid, *rule, extent) {
                return Err(Fault::Program {
                    at: "voxel grid",
                    why: format!(
                        "a {}x{}x{} clip is outside what {rule:?} admits: its out rows would \
                         pass the {:?} share its planes are carved at (use extents its \
                         strides divide; the fire's grid opens {:?})",
                        extent[0],
                        extent[1],
                        extent[2],
                        rule.row_scale(),
                        &fire_grid[..fire_grid.len().min(12)]
                    ),
                });
            }
        }
    }
    Ok(())
}

fn i32_bytes(values: &[i32]) -> &[u8] {
    // SAFETY: `i32` has no padding and any bit pattern is a valid byte.
    unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4) }
}

pub(crate) fn relabel_conv_weights(
    device: &crate::device::Context,
    trace: &poem_ir::Trace,
    weights: &crate::run::WeightTable,
) -> Result<()> {
    for (at, param) in trace.params.iter().enumerate() {
        let poem_ir::ParamLayout::ConvTapsMajor { c_in, taps } = param.layout else {
            continue;
        };
        let Some(crate::run::WeightRow::Dense(handle)) = weights.0.get(at).copied().flatten()
        else {
            return Err(Fault::Unbound {
                what: format!(
                    "`{}`, a convolution weight that did not land as one dense plane",
                    param.name
                ),
            });
        };
        let bytes = usize::try_from(handle.elements() * handle.dtype.bits().div_ceil(8))
            .unwrap_or(usize::MAX);
        let aside = Buffer::zeroed(bytes)?;
        crate::device::alloc::copy_d2d(device.stream(), aside.ptr(), handle.ptr, bytes)?;
        let natural = Tensor::new(aside.ptr(), handle.rows, handle.width, handle.dtype);
        let mut relabelled = handle;
        crate::kernels_cuda::conv::conv_weight_taps_major(
            device.ctx(),
            natural,
            c_in,
            taps,
            &mut relabelled,
        )
        .map_err(|fault| Fault::Unbound {
            what: format!("`{}`: {fault}", param.name),
        })?;
        device.synchronize()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Clips, Seat, Tables, to_seat};
    use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, trace_hybrid};
    use poem_exec::fire::LaneRow;

    /// A stem's f32 pixels and a head's bf16 features, rows of one byte
    /// width, and a decoder's i32 codes: three voxel inputs.
    struct PixelsAndFeatures;

    impl ForwardHybrid for PixelsAndFeatures {
        fn states(&self) -> StateRows {
            StateRows::new()
        }
        fn forward(&self, inputs: Input) {
            let pixels = inputs.input("pixels", Dtype::F32, poem_ir::InputAxis::Voxel, 4, None);
            let features =
                inputs.input("features", Dtype::Bf16, poem_ir::InputAxis::Voxel, 8, None);
            let codes = inputs.input("codes", Dtype::I32, poem_ir::InputAxis::Voxel, 1, None);
            poem::output("pixels", &pixels, None);
            poem::output("features", &features, None);
            poem::output("codes", &codes, None);
        }
    }

    /// Two voxel classes, each reading its own input: a `wide` stream of
    /// up to 64 voxels a lane and a `narrow` one of up to 8.
    struct TwoReaders;

    impl ForwardHybrid for TwoReaders {
        fn states(&self) -> StateRows {
            StateRows::new()
        }
        fn forward(&self, inputs: Input) {
            use poem_ir::{InputAxis::Voxel, RowCount::Most};
            inputs
                .recorder()
                .declare_switch("stream", &["wide", "narrow"]);
            let wide = poem::fact::switch_is("stream", "wide");
            // (each arm read by a node, and its own output: a class reads
            // an input its nodes read)
            for (arm, name, most) in [
                (inputs.on(wide.clone()), "wide", 64),
                (inputs.on(!wide), "narrow", 8),
            ] {
                let x = arm.input(name, Dtype::Bf16, Voxel, 4, Some(Most(most)));
                let x = poem::ops::elemwise::cast(&x, Dtype::F32);
                poem::output("pixels", &x, Some(&arm.grid()));
            }
        }
    }

    /// Each voxel input's rectangle holds the rows of the widest class that
    /// reads it, not the seat's: the narrow class's input is laid at its 8
    /// rows beside the wide one's 64, and a fire carrying more rows of an
    /// input than its rectangle holds (two classes' lanes in one fire) is
    /// refused by the input's name before it writes.
    #[test]
    fn each_voxel_input_is_laid_at_the_rows_of_the_classes_reading_it() {
        let trace = trace_hybrid("two-readers", &TwoReaders, Platform::Cuda);
        let ladder = poem_compiler::VoxelLadder::new(64, 4);
        let compile = |ladder: &poem_compiler::VoxelLadder| {
            let budgets = poem_compiler::Budgets::of(poem_compiler::Budget::new(4, 64))
                .with_voxels(ladder.clone());
            poem_compiler::compile_axes(&trace, &budgets, &poem_compiler::DeviceProfile::default())
                .expect("the two readers compile")
        };
        let plan = compile(&ladder);
        let needs = poem_exec::feeds::voxel_needs(&trace, &plan);
        let class_of = |input: &str| {
            (needs.iter().find(|need| need.input == input))
                .unwrap_or_else(|| panic!("a class reads `{input}`: {needs:?}"))
                .class
        };
        let (wide, narrow) = (class_of("wide"), class_of("narrow"));
        assert_ne!(wide, narrow, "each stream its own class");
        let classes = poem_exec::feeds::lane_classes(&trace, &plan, &[])
            .classes
            .len();
        let mut held = vec![0u32; classes];
        (held[wide], held[narrow]) = (64, 8);
        let ladder = ladder.with_class_rows(held);
        let seat = Seat::laid(&trace, &compile(&ladder), &ladder);
        let id = |name: &str| {
            (trace.inputs.iter().position(|input| input.name == name))
                .and_then(|id| u32::try_from(id).ok())
                .expect("an input of the name")
        };
        assert_eq!(seat.rows, 64, "the seat holds the widest class's rows");
        assert_eq!(
            (seat.input_rows(id("wide")), seat.input_rows(id("narrow"))),
            (64, 8)
        );
        // 4 bf16 a row: 64 rows of 8 bytes and 8 of 8, each aligned to 256
        assert_eq!(seat.payload_bytes(), 512 + 256);
        let (regions, _) = super::regions(&seat);
        let narrow_region = *regions.iter().find(|r| r.id == id("narrow")).unwrap();
        // A fire of the narrow class's 8 rows lies within its rectangle; one
        // of 16 (its lanes beside the wide class's) does not.
        let fed = |rows: u64| super::Fed {
            input: seat.input(id("narrow")).unwrap(),
            payload: vec![0; usize::try_from(rows * 8).unwrap()],
        };
        assert!(super::within(narrow_region, &fed(8), 8).is_ok());
        let refused = super::within(narrow_region, &fed(16), 16).expect_err("past the rectangle");
        assert!(
            refused
                .to_string()
                .contains(&format!("voxel input {}", id("narrow")))
        );
        // A fire of lanes of both classes carries no more rows than the least
        // of theirs.
        let lane = |class: usize| LaneRow {
            class: u32::try_from(class).unwrap(),
            voxels: 4,
            clips: 1,
            ..LaneRow::default()
        };
        assert_eq!(seat.rows_for(&[lane(wide), lane(narrow)]), 8);
        assert_eq!(seat.rows_for(&[lane(wide)]), 64);
    }

    #[test]
    fn each_voxel_input_is_staged_at_its_own_element() {
        let trace = trace_hybrid("pixels-and-features", &PixelsAndFeatures, Platform::Cuda);
        let seat = Seat::of(&trace, &poem_compiler::VoxelLadder::new(4, 1));
        let named: Vec<(u32, Dtype)> = seat.inputs.iter().map(|s| (s.width, s.dtype)).collect();
        assert_eq!(named, [(4, Dtype::F32), (8, Dtype::Bf16), (1, Dtype::I32)]);
        assert_eq!(
            seat.payload_bytes(),
            3 * 256,
            "each input its own rectangle, every one aligned"
        );
        let lane = LaneRow {
            voxels: 4,
            clips: 1,
            ..LaneRow::default()
        };
        let clips = [[1, 2, 2]];
        // Four voxels of 16 bytes each: the pixels' or the features', by the
        // input the payload names.
        let payload = vec![0u8; 4 * 16];
        for (input, staged) in [(0, (4, Dtype::F32)), (1, (8, Dtype::Bf16))] {
            let shot = Clips {
                lane: 0,
                clips: &clips,
                payload: &payload,
                input: seat.inputs[input].id,
            };
            let tables = Tables::of(&seat, &[lane], &[vec![shot]], &[]).expect("staged");
            let fed: Vec<_> = (tables.fed.iter())
                .map(|fed| (fed.input.width, fed.input.dtype, fed.payload.clone()))
                .collect();
            assert_eq!(fed, [(staged.0, staged.1, payload.clone())]);
        }
    }

    #[test]
    fn a_lane_feeds_two_voxel_inputs_of_two_elements_in_one_fire() {
        let trace = trace_hybrid("pixels-and-features", &PixelsAndFeatures, Platform::Cuda);
        let seat = Seat::of(&trace, &poem_compiler::VoxelLadder::new(4, 1));
        let lane = LaneRow {
            voxels: 4,
            clips: 1,
            ..LaneRow::default()
        };
        let clips = [[1, 2, 2]];
        let (_, codes) = poem_exec::feeds::voxel_payload(
            &seat.inputs,
            seat.inputs[2].id,
            &[3.0, 1.0, 4.0, 1.0],
            4,
        )
        .expect("i32 codes");
        assert_eq!(&codes[4..8], &1i32.to_le_bytes());
        let pixels: Vec<u8> = (0..16u32).flat_map(|v| (v as f32).to_le_bytes()).collect();
        let shot = |input: usize, payload| Clips {
            lane: 0,
            clips: &clips,
            payload,
            input: seat.inputs[input].id,
        };
        let tables = Tables::of(
            &seat,
            &[lane],
            &[vec![shot(2, &codes), shot(0, &pixels)]],
            &[],
        )
        .expect("both inputs");
        let fed: Vec<_> = (tables.fed.iter())
            .map(|fed| (fed.input.id, fed.input.dtype, fed.payload.clone()))
            .collect();
        assert_eq!(
            fed,
            [
                (seat.inputs[2].id, Dtype::I32, codes.clone()),
                (seat.inputs[0].id, Dtype::F32, pixels.clone()),
            ]
        );
        // A channel beside them: its input staged, its rows the device's.
        let tables = Tables::of(
            &seat,
            &[lane],
            &[vec![shot(2, &codes)]],
            &[seat.inputs[1].id],
        )
        .expect("a channel beside a payload");
        let fed: Vec<_> = (tables.fed.iter())
            .map(|fed| (fed.input.dtype, fed.payload.len()))
            .collect();
        assert_eq!(fed, [(Dtype::Bf16, 0), (Dtype::I32, 16)]);
    }

    /// The fire's lane tables are laid as its lanes are seated: a clip of the
    /// lane submitted second and seated first reads the first record.
    #[test]
    fn a_clip_names_its_lane_as_it_is_seated() {
        let trace = trace_hybrid("pixels-and-features", &PixelsAndFeatures, Platform::Cuda);
        let seat = Seat::of(&trace, &poem_compiler::VoxelLadder::new(64, 4));
        let clip = [[1, 2, 2]];
        let shot = |lane| {
            vec![Clips {
                lane,
                clips: &clip,
                payload: &[],
                input: seat.inputs[0].id,
            }]
        };
        // Lane 1 carries no clip, and is seated between the two that do.
        let row = |source, clip_offset, clips| LaneRow {
            source,
            clip_offset,
            clips,
            voxels: 4 * clips,
            voxel_offset: 4 * clip_offset,
            ..LaneRow::default()
        };
        let lanes = [row(2, 0, 1), row(1, 1, 0), row(0, 1, 1)];
        let shots = [shot(0), Vec::new(), shot(2)];
        let tables = Tables::of(&seat, &lanes, &shots, &[]).expect("staged");
        assert_eq!(tables.clip_lanes, [0, 2]);
    }

    /// A fire of fewer clips than one before it stages every row of the
    /// seat: its own clips, then empty rows where the wider fire's were,
    /// which a body recorded over the seat's clips reads as no clip.
    #[test]
    fn a_narrower_fire_after_a_wider_one_stages_empty_rows_past_its_clips() {
        let trace = trace_hybrid("pixels-and-features", &PixelsAndFeatures, Platform::Cuda);
        let seat = Seat::of(&trace, &poem_compiler::VoxelLadder::new(64, 4));
        let seated = usize::try_from(seat.clips).expect("a seat's clips");
        assert_eq!(seated, 4);
        let tables = |clips: &[[u32; 3]]| {
            let lanes: Vec<LaneRow> = (0..clips.len())
                .map(|lane| LaneRow {
                    voxels: 4,
                    clips: 1,
                    source: u32::try_from(lane).expect("a lane"),
                    clip_offset: u32::try_from(lane).expect("a lane"),
                    voxel_offset: 4 * u32::try_from(lane).expect("a lane"),
                    ..LaneRow::default()
                })
                .collect();
            let shots: Vec<Vec<Clips<'_>>> = clips
                .iter()
                .enumerate()
                .map(|(lane, clip)| {
                    vec![Clips {
                        lane: u32::try_from(lane).expect("a lane"),
                        clips: core::slice::from_ref(clip),
                        payload: &[],
                        input: seat.inputs[0].id,
                    }]
                })
                .collect();
            Tables::of(&seat, &lanes, &shots, &[]).expect("staged")
        };
        let wide = tables(&[[1, 2, 2], [1, 2, 2], [1, 2, 2]]);
        let narrow = tables(&[[1, 2, 2]]);
        let (wide, narrow) = (
            to_seat(&wide.grid, 4, seated),
            to_seat(&narrow.grid, 4, seated),
        );
        assert_eq!(wide.len(), narrow.len());
        assert!(wide[4..12].iter().any(|&word| word != 0), "{wide:?}");
        assert_eq!(&narrow[..4], &wide[..4]);
        assert!(narrow[4..].iter().all(|&word| word == 0), "{narrow:?}");
    }
}
