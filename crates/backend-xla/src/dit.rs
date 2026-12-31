//! Voxel axis, guest inputs, group packings and float exports for the diffusion and video families.

use crate::emit::Emit;
use crate::handle::Tensor;
use poem_compiler::CompiledModel;
use poem_exec::feeds::{Feeds, Seat};
use poem_exec::fire::{Composition, LaneFacts, LaneRow};
use poem_ir::{ClassSet, Def, Dtype, RuntimeInput, Trace, ValueId};

use crate::error::{Fault, Result};
use crate::inputs::Inputs;
use crate::run::{DitBindings, GroupMask, InputBinding, PackingBindings};
use crate::trace::Handles;

#[derive(Debug, Clone, Copy)]
pub struct Clips<'a> {
    pub lane: u32,
    pub clips: &'a [[u32; 3]],
    pub payload: &'a [u8],
    /// The voxel input `payload` feeds.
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

#[derive(Debug, Clone, Copy)]
pub struct InputCell<'a> {
    pub id: u32,
    pub bytes: &'a [u8],
}

/// What a lane decoded: its pixel rows (f32) and the output box of each of
/// its clips.
pub type Pixels = (Vec<f32>, Vec<[u32; 3]>);

#[derive(Debug, Clone)]
struct VoxelSeat {
    /// Each voxel input, by id: staged at its own width and element.
    inputs: Vec<Seat>,
}

#[derive(Debug, Clone)]
struct PixelsExport {
    plane: ValueId,
    grid: ValueId,
    classes: ClassSet,
}

/// What a load reads off its plan for these families.
#[derive(Debug, Clone, Default)]
pub struct Dit {
    feeds: Feeds,
    voxel: Option<VoxelSeat>,
    pixels: Vec<PixelsExport>,
    /// The token patch each class cuts its clips and reads its cells by, and its first read of
    /// a clip's own grid or rows (`poem_exec::feeds`), where it has one.
    token_patches: Vec<Option<[u32; 3]>>,
    clip_reads: Vec<Option<u32>>,
    /// The classes that keep a convolution's frames in a lane's record.
    frame_caches: ClassSet,
}

/// One lane's feeds, as the fire hands them to [`Dit::stage`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Feed<'a> {
    /// The lane's slot of each record piece (`crate::store::Pools::records`).
    pub slots: &'a [u32],
    pub group: Option<u32>,
    pub inputs: &'a [InputCell<'a>],
    pub clips: Option<Clips<'a>>,
    /// Every record of the lane's clips: one a voxel input it lays.
    pub shots: &'a [Clips<'a>],
    /// A kv-less lane's stated mask, over its attention group's rows.
    pub mask: Option<&'a engine::fire::Masking>,
}

/// A merge over a guest input; a lane that feeds none lands zeros.
#[derive(Debug, Clone, Copy)]
pub struct Land {
    pub merge: ValueId,
    pub first: u32,
    pub rows: u32,
    pub input: Option<Tensor>,
}

/// Where a fire's pixels come back from.
#[derive(Debug, Clone)]
pub struct PixelsSeat {
    pub plane: ValueId,
    pub grid: ValueId,
    /// Per real lane: its first clip and clip count.
    pub lane_clips: Vec<(u32, u32)>,
}

/// One fire's staged inputs for these families.
#[derive(Debug, Default)]
pub struct Staged {
    pub bindings: DitBindings,
    /// The fire's clips' boxes, as its grid states them.
    pub clip_boxes: Vec<i32>,
    /// Each record piece's table of the clips' slots.
    pub clip_slots: Vec<Tensor>,
    pub lands: Vec<Land>,
    pub pixels: Option<PixelsSeat>,
    /// Where a lane states a mask over its group, the lane that asks for the
    /// most of the fire's, the bytes of its own group's, and of them all.
    pub masked: Option<(u32, u64, u64)>,
    /// What of this staging the program text depends on.
    pub key: String,
}

fn program(why: String) -> Fault {
    Fault::Program {
        at: "serve::dit",
        why,
    }
}

fn bf16_bits(value: f32) -> u16 {
    if value.is_nan() {
        return 0x7fc0;
    }
    let bits = value.to_bits();
    let rounding = 0x7fff + ((bits >> 16) & 1);
    ((bits + rounding) >> 16) as u16
}

fn float_bytes(values: &[f32], dtype: Dtype) -> Vec<u8> {
    match dtype {
        Dtype::Bf16 => values
            .iter()
            .flat_map(|&v| bf16_bits(v).to_le_bytes())
            .collect(),
        _ => values.iter().flat_map(|&v| v.to_le_bytes()).collect(),
    }
}

pub fn payload_bytes(values: &[f32], element: Dtype) -> std::result::Result<Vec<u8>, &'static str> {
    match element {
        Dtype::Bf16 | Dtype::F32 => Ok(float_bytes(values, element)),
        _ => Err("a float input whose element is neither `bf16` nor `f32`"),
    }
}

pub fn cell_bytes(
    cell: &eta_exec::Value,
    element: Dtype,
) -> std::result::Result<Vec<u8>, &'static str> {
    match (cell, element) {
        (eta_exec::Value::F32(values), _) => payload_bytes(values, element),
        (eta_exec::Value::I32(values), Dtype::I32) => {
            Ok(values.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        _ => Err("a guest input fed a cell of another dtype than its element"),
    }
}

impl Dit {
    /// Every guest input a fire may stage: the id, whether a lane's row or
    /// a row a token, and the bytes a row takes.
    #[must_use]
    pub fn input_seats(&self) -> Vec<(u32, bool, usize)> {
        self.feeds
            .seats()
            .into_iter()
            .map(|seat| (seat.id, seat.per_lane(), seat.row_bytes() as usize))
            .collect()
    }

    pub fn of(trace: &Trace, compiled: &CompiledModel) -> Result<Dit> {
        let mut dit = Dit {
            feeds: Feeds::of(trace, compiled),
            token_patches: poem_exec::feeds::token_patches(trace, &compiled.classes),
            clip_reads: poem_exec::feeds::clip_reads(trace, &compiled.classes),
            frame_caches: poem_exec::feeds::classes_running(trace, compiled, |op| {
                matches!(
                    op,
                    poem_ir::Operation::Conv(
                        poem_ir::Conv::Conv3d { cache: Some(_), .. }
                            | poem_ir::Conv::CacheStore { .. }
                    )
                )
            }),
            ..Dit::default()
        };
        if let Some(value) = dit.feeds.unlanded.first() {
            return Err(program(format!(
                "value {}, a merge over a runtime input this shell cannot land: only a lane or \
                 row guest input under a conjunction of facts is landed in a merged column \
                 before the walk",
                value.0
            )));
        }
        let inputs = poem_exec::feeds::voxel_inputs(trace);
        let grids = trace.values.iter().any(|decl| {
            matches!(
                decl.def,
                Def::Input(RuntimeInput::Grid | RuntimeInput::TokenGrid { .. })
            )
        });
        dit.voxel = (grids || !inputs.is_empty()).then_some(VoxelSeat { inputs });

        dit.pixels = trace
            .outputs
            .iter()
            .filter_map(|output| {
                Some(PixelsExport {
                    plane: output.value,
                    grid: output.grid?,
                    classes: poem_exec::feeds::writer_classes(trace, compiled, output.value),
                })
            })
            .collect();
        Ok(dit)
    }

    /// The voxel inputs the plan reads, by id.
    #[must_use]
    pub fn voxel_inputs(&self) -> &[Seat] {
        self.voxel.as_ref().map_or(&[], |seat| &seat.inputs)
    }

    #[must_use]
    pub fn seat(&self, id: u32) -> Option<Seat> {
        self.feeds.seat(id)
    }

    #[must_use]
    pub fn feeds(&self) -> &Feeds {
        &self.feeds
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.feeds.inputs.is_empty()
            && self.feeds.selections.is_empty()
            && self.feeds.merged.is_empty()
            && self.voxel.is_none()
    }

    /// Stages one fire: `feeds` holds one entry per submitted lane (padding
    /// lanes past `feeds.len()` feed nothing), `rows` is the fire's token
    /// rows as composed. A `sizing` fire is staged and never walked, so no
    /// lane of it needs the clip its class reads.
    #[allow(clippy::too_many_lines)]
    pub fn stage(
        &self,
        composition: &Composition,
        feeds: &[Feed<'_>],
        sizing: bool,
        inputs: &mut Inputs,
        handles: &Handles,
    ) -> Result<Staged> {
        let mut staged = Staged::default();
        if self.is_empty() && composition.voxel_rows() == 0 {
            return Ok(staged);
        }
        let rows = composition.rows();
        let lanes = composition.lanes();
        let lane_count = lanes.len() as u32;
        let feed_of = |row: &LaneRow| feeds.get(row.source as usize).copied();
        let mut key = String::new();

        // ---- the voxel axis
        if composition.voxel_rows() > 0 {
            let (tables, pixels) = self.stage_voxels(composition, feeds)?;
            staged.bindings.grid = Some(inputs.i32s(handles, &tables.grid, 4));
            staged.clip_boxes = tables.grid;
            if !tables.token_grid.is_empty() {
                staged.bindings.token_grid = Some(inputs.i32s(handles, &tables.token_grid, 4));
            }
            key.push_str(&format!(
                "vox{}x{}t{}",
                composition.voxel_rows(),
                composition.clips(),
                u8::from(!tables.token_grid.is_empty())
            ));
            for fed in tables.fed {
                key.push_str(&format!("i{}c{}{:?}", fed.id, fed.width, fed.dtype));
                let tensor = inputs.raw(
                    handles,
                    fed.dtype,
                    composition.voxel_rows(),
                    fed.width,
                    fed.payload,
                );
                staged.bindings.voxels.push((fed.id, tensor));
            }
            key.push(';');
            staged.clip_slots = (tables.slots.iter())
                .map(|slots| inputs.i32s(handles, slots, 1))
                .collect();
            staged.pixels = pixels;
        } else {
            for (at, feed) in feeds.iter().enumerate() {
                if feed.clips.is_some() {
                    return Err(program(format!(
                        "lane {at} carries clips and the fire composed no voxel rows"
                    )));
                }
            }
            for row in lanes {
                if let Some(value) = self.clip_reads[row.class as usize].filter(|_| !sizing) {
                    return Err(program(format!(
                        "lane {} is of class {}, which reads value {value} of a clip's own grid \
                         or rows, and no lane of this fire carries a clip",
                        row.source, row.class
                    )));
                }
            }
            // A row off every clip reads its cell off the token grid in a
            // fire of no clips too: one clip of no rows, as CUDA stages it.
            if (lanes.iter()).any(|row| self.token_patches[row.class as usize].is_some()) {
                staged.bindings.token_grid = Some(inputs.i32s(handles, &[0; 4], 4));
                key.push_str("vox0t1;");
            }
        }

        // ---- guest inputs
        let mut planes: Vec<(Seat, Vec<u8>)> = self
            .feeds
            .seats()
            .into_iter()
            .map(|seat| {
                let extent = if seat.per_lane() { lane_count } else { rows };
                (seat, vec![0u8; extent as usize * seat.row_bytes() as usize])
            })
            .collect();
        for (fire_lane, row) in lanes.iter().enumerate() {
            let Some(feed) = feed_of(row) else {
                continue;
            };
            for cell in feed.inputs {
                if self.feeds.seat(cell.id).is_none() {
                    return Err(program(format!(
                        "lane {} feeds guest input {} and this plan reads no such input",
                        row.source, cell.id
                    )));
                }
            }
            for (seat, plane) in &mut planes {
                if !self
                    .feeds
                    .readers(seat.id)
                    .is_some_and(|readers| readers.contains(row.class as usize))
                {
                    continue;
                }
                let Some(cell) = feed.inputs.iter().find(|cell| cell.id == seat.id) else {
                    return Err(program(format!(
                        "lane {} runs a class that reads guest input {} and feeds it no \
                         channel; a declared input is fed from a channel cell at every submit \
                         (`Lane::inputs`)",
                        row.source, seat.id
                    )));
                };
                let (first, count) = if seat.per_lane() {
                    (fire_lane as u32, 1)
                } else {
                    (row.row_offset, row.rows)
                };
                let row_bytes = seat.row_bytes() as usize;
                let want = count as usize * row_bytes;
                if cell.bytes.len() != want {
                    return Err(program(format!(
                        "lane {} feeds guest input {} a cell of {} byte(s), and the input wants \
                         {count} row(s) x {} x {:?} = {want} (the lane's rows by the input's \
                         width)",
                        row.source,
                        seat.id,
                        cell.bytes.len(),
                        seat.width,
                        seat.dtype
                    )));
                }
                let at = first as usize * row_bytes;
                plane[at..at + want].copy_from_slice(cell.bytes);
            }
        }
        for (seat, plane) in planes {
            let extent = if seat.per_lane() { lane_count } else { rows };
            let tensor = inputs.raw(handles, seat.dtype, extent, seat.width, plane);
            staged.bindings.inputs.push(InputBinding {
                id: seat.id,
                tensor,
            });
            key.push_str(&format!("i{}x{};", seat.id, seat.width));
        }

        // ---- merges over guest inputs
        for (fire_lane, row) in lanes.iter().enumerate() {
            for merged in &self.feeds.merged {
                if !merged.select.holds(row.word) {
                    continue;
                }
                let fed = feed_of(row)
                    .is_some_and(|feed| feed.inputs.iter().any(|cell| cell.id == merged.seat.id));
                let (first, count) = if merged.seat.per_lane() {
                    (fire_lane as u32, 1)
                } else {
                    (row.row_offset, row.rows)
                };
                let input = fed
                    .then(|| {
                        staged
                            .bindings
                            .inputs
                            .iter()
                            .find(|bound| bound.id == merged.seat.id)
                            .map(|bound| bound.tensor)
                    })
                    .flatten();
                staged.lands.push(Land {
                    merge: merged.merge,
                    first,
                    rows: count,
                    input,
                });
                key.push_str(&format!(
                    "m{}@{first}+{count}{};",
                    merged.merge.0,
                    if input.is_some() { "f" } else { "z" }
                ));
            }
        }

        // ---- attention-group packings
        (self.feeds)
            .check_group_masks(lanes, |lane| {
                (feeds.get(lane as usize)).is_some_and(|feed| feed.mask.is_some())
            })
            .map_err(poem_exec::Error::Fire)?;
        if !self.feeds.selections.is_empty() {
            let facts: Vec<LaneFacts> = (0..lanes
                .iter()
                .map(|row| row.source as usize + 1)
                .max()
                .unwrap_or(0))
                .map(|source| {
                    feeds
                        .get(source)
                        .map_or(LaneFacts { group: None }, |feed| LaneFacts {
                            group: feed.group,
                        })
                })
                .collect();
            let mut groups = poem_exec::fire::group_of_lane(lanes, &facts);
            groups.resize(lane_count as usize, -1);
            staged.bindings.group_of_lane = Some(inputs.i32s(handles, &groups, 1));
            let mut packings = Vec::with_capacity(self.feeds.selections.len());
            let boxes = |source: u32| {
                (feeds.get(source as usize))
                    .and_then(|feed| feed.clips)
                    .map_or_else(Vec::new, |clips| clips.clips.to_vec())
            };
            (self.feeds.check_clips(lanes, &boxes)).map_err(poem_exec::Error::Fire)?;
            for &packing in &self.feeds.selections {
                let packed = poem_exec::fire::pack(packing, lanes, &groups, rows, &boxes)
                    .map_err(poem_exec::Error::Fire)?;
                let lane_table = |table: &[i32]| -> Vec<i32> {
                    let mut out = table.to_vec();
                    let last = table.last().copied().unwrap_or(0);
                    out.resize(lane_count as usize + 1, last);
                    out
                };
                let row_table = |table: &[i32]| -> Vec<i32> {
                    let mut out = table.to_vec();
                    out.resize(rows as usize, -1);
                    out
                };
                let mut lane_bounds = packed.lane_bounds.clone();
                lane_bounds.resize(lane_count as usize, [0; 2]);
                let bindings = PackingBindings {
                    group_indptr: inputs.i32s(handles, &lane_table(&packed.group_indptr), 1),
                    lane_indptr: inputs.i32s(handles, &lane_table(&packed.lane_indptr), 1),
                    lane_bounds: inputs.i32s(handles, lane_bounds.as_flattened(), 2),
                    permutation: inputs.i32s(handles, &row_table(&packed.permutation), 1),
                };
                staged.bindings.packings.push((packing, bindings));
                packings.push(packed);
            }
            key.push_str(&format!("pk{};", self.feeds.selections.len()));
            let masks = self.group_masks_of(lanes, &groups, &packings, feeds)?;
            let states =
                |row: &LaneRow| (feeds.get(row.source as usize)).is_some_and(|f| f.mask.is_some());
            let bits = masks.iter().map(|(_, _, mask)| mask);
            let bytes = bits.clone().map(|mask| mask.bits.len() as u64).sum();
            staged.masked = poem_exec::fire::widest_masked(lanes, &groups, bits.clone(), states)
                .map(|lane| {
                    let own = poem_exec::fire::masked_bytes(lanes, &groups, bits, lane);
                    (lane, own, bytes)
                });
            for (q, kv, mask) in masks {
                let len = u32::try_from(mask.bits.len().max(1)).unwrap_or(u32::MAX);
                // A byte offset a segment, as the packings' tables are laid: the
                // padding lanes' segments are empty, from the mask's end.
                let mut mask_indptr = mask.indptr.clone();
                let end = i32::try_from(mask.bits.len()).unwrap_or(i32::MAX);
                mask_indptr.resize((lane_count as usize + 1).max(mask_indptr.len()), end);
                let mut bits = mask.bits;
                bits.resize(len as usize, 0);
                key.push_str(&format!("gm{len};"));
                staged.bindings.group_masks.push(GroupMask {
                    q,
                    kv,
                    bits: inputs.raw(handles, Dtype::U8, len, 1, bits),
                    indptr: inputs.i32s(handles, &mask_indptr, 1),
                });
            }
        }

        staged.key = key;
        Ok(staged)
    }

    /// Each group-packed attention's custom mask, or none when no lane states one.
    fn group_masks_of(
        &self,
        lanes: &[LaneRow],
        group_of_lane: &[i32],
        packings: &[poem_exec::fire::Packed],
        feeds: &[Feed<'_>],
    ) -> Result<
        Vec<(
            poem_ir::Selection,
            poem_ir::Selection,
            poem_exec::fire::GroupMask,
        )>,
    > {
        let stated: Vec<Option<poem_exec::fire::LaneMask>> = feeds
            .iter()
            .map(|feed| {
                feed.mask.map(|masking| poem_exec::fire::LaneMask {
                    rows: masking
                        .masks()
                        .iter()
                        .map(|mask| mask.admitted(0..mask.total).collect())
                        .collect(),
                })
            })
            .collect();
        if stated.iter().all(Option::is_none) {
            return Ok(Vec::new());
        }
        // A guest row a lane the fire seats, its padding lanes too: a group's
        // mask walks every lane of it (`group_mask`), not only the fed ones.
        let seats = (lanes.iter())
            .map(|row| row.source as usize + 1)
            .max()
            .unwrap_or(0)
            .max(feeds.len());
        let mut guests = vec![poem_exec::fire::GuestRows::default(); seats];
        for row in lanes {
            let Some(guest) = guests.get_mut(row.source as usize) else {
                continue;
            };
            // A lane outside the token grid reads its rows as they are.
            let patch = self.token_patches[row.class as usize];
            let clips = feeds
                .get(row.source as usize)
                .and_then(|feed| feed.clips)
                .filter(|_| patch.is_some())
                .map(|clips| clips.clips);
            *guest =
                poem_exec::fire::guest_rows(row, clips, patch).map_err(poem_exec::Error::Fire)?;
        }
        let masks: Vec<Option<&poem_exec::fire::LaneMask>> =
            stated.iter().map(Option::as_ref).collect();
        let packed = |select: poem_ir::Selection| {
            packings
                .iter()
                .find(|packed| packed.key == poem_exec::fire::PackingKey::of(select))
                .ok_or_else(|| {
                    program(format!(
                        "no packing of selection {select:?} was staged for this fire"
                    ))
                })
        };
        let mut staged = Vec::new();
        for &(q, kv) in &self.feeds.ragged {
            if let Some(mask) = poem_exec::fire::group_mask(
                lanes,
                group_of_lane,
                packed(q)?,
                packed(kv)?,
                &masks,
                &guests,
            )
            .map_err(poem_exec::Error::Fire)?
            {
                staged.push((q, kv, mask));
            }
        }
        Ok(staged)
    }

    /// The clip tables (backend-cuda `voxels::Tables::of`).
    fn stage_voxels(
        &self,
        composition: &Composition,
        feeds: &[Feed<'_>],
    ) -> Result<(VoxelTables, Option<PixelsSeat>)> {
        let Some(seat) = self.voxel.as_ref() else {
            return Err(program(
                "a lane carries clips and this plan declares no voxel axis".to_string(),
            ));
        };
        let lanes = composition.lanes();
        let clips_total = composition.clips() as usize;
        let voxels_total = composition.voxel_rows() as usize;
        // Each voxel input the fire's lanes lay: its own rows, at its own
        // width and element.
        let mut fed: Vec<FedVoxels> = Vec::new();
        for row in lanes {
            let Some(feed) = feeds.get(row.source as usize) else {
                continue;
            };
            for shot in feed.shots.iter().filter(|shot| !shot.payload.is_empty()) {
                let named = (seat.inputs.iter())
                    .find(|input| input.id == shot.input)
                    .filter(|input| shot.payload.len() as u64 == shot.voxels() * input.row_bytes());
                let Some(named) = named else {
                    return Err(program(format!(
                        "lane {}'s voxel payload is not one row per voxel of its clips of a \
                         voxel input the plan reads (it names guest input {})",
                        row.source, shot.input
                    )));
                };
                let row_bytes = named.row_bytes() as usize;
                let at = match fed.iter().position(|held| held.id == named.id) {
                    Some(at) => at,
                    None => {
                        fed.push(FedVoxels {
                            id: named.id,
                            width: named.width,
                            dtype: named.dtype,
                            payload: vec![0u8; voxels_total * row_bytes],
                        });
                        fed.len() - 1
                    }
                };
                let first = row.voxel_offset as usize * row_bytes;
                fed[at].payload[first..first + shot.payload.len()].copy_from_slice(shot.payload);
            }
        }
        if fed.is_empty() && !seat.inputs.is_empty() {
            return Err(program(
                "the fire's clips carry no voxel payload and feed no voxel input, and this plan \
                 reads its voxels off the input"
                    .to_string(),
            ));
        }
        let mut grid = vec![0i32; clips_total * 4];
        let mut token_grid = if self.token_patches.iter().any(Option::is_some) {
            vec![0i32; clips_total * 4]
        } else {
            Vec::new()
        };
        // A padding clip's slot is none: it holds no voxel.
        let pieces = feeds.iter().map(|f| f.slots.len()).max().unwrap_or(0);
        let mut slots = vec![vec![-1i32; clips_total]; pieces];
        for row in lanes {
            let Some(feed) = feeds.get(row.source as usize) else {
                continue;
            };
            let Some(shot) = feed.clips else {
                continue;
            };
            if shot.clips.len() != row.clips as usize || shot.voxels() != u64::from(row.voxels) {
                return Err(program(format!(
                    "lane {}: the clips composed are not the clips submitted",
                    row.source
                )));
            }
            if shot.clips.len() > 1 && self.frame_caches.contains(row.class as usize) {
                return Err(program(format!(
                    "lane {} carries {} clips, and its record keeps one clip's frames for its \
                     convolutions' next fire: a streamed clip takes a lane of its own",
                    row.source,
                    shot.clips.len()
                )));
            }
            if feed.shots.iter().any(|other| other.clips != shot.clips) {
                return Err(program(format!(
                    "lane {}: its records lay other clips",
                    row.source
                )));
            }
            let mut voxel_row = i64::from(row.voxel_offset);
            let mut token_row = i64::from(row.row_offset);
            let patch = self.token_patches[row.class as usize];
            for (c, [t, h, w]) in shot.clips.iter().enumerate() {
                let clip = row.clip_offset as usize + c;
                for (table, &slot) in slots.iter_mut().zip(feed.slots) {
                    table[clip] = slot as i32;
                }
                grid[clip * 4..clip * 4 + 4].copy_from_slice(&[
                    *t as i32,
                    *h as i32,
                    *w as i32,
                    voxel_row as i32,
                ]);
                voxel_row += i64::from(*t) * i64::from(*h) * i64::from(*w);
                if let Some(p) = patch {
                    if p.contains(&0) || t % p[0] != 0 || h % p[1] != 0 || w % p[2] != 0 {
                        return Err(program(format!(
                            "lane {}: a clip's box {:?} does not divide by its class's token \
                             patch {p:?}",
                            row.source,
                            [t, h, w]
                        )));
                    }
                    let [tt, th, tw] = [t / p[0], h / p[1], w / p[2]];
                    token_grid[clip * 4..clip * 4 + 4].copy_from_slice(&[
                        tt as i32,
                        th as i32,
                        tw as i32,
                        token_row as i32,
                    ]);
                    token_row += i64::from(tt) * i64::from(th) * i64::from(tw);
                }
            }
            if token_row > i64::from(row.row_offset) + i64::from(row.rows) {
                return Err(program(format!(
                    "lane {}: its {} token rows are fewer than its clips' patches",
                    row.source, row.rows
                )));
            }
        }

        // Each lane's pixels come back from its own class's export: the one
        // its class reads out (a lone export serves every class). A fire
        // whose classes read out two exports is refused: one plane a fire.
        let export_of = |class: u32| {
            self.pixels
                .iter()
                .position(|p| p.classes.contains(class as usize))
                .or_else(|| (self.pixels.len() == 1).then_some(0))
        };
        let mut export: Option<usize> = None;
        for row in lanes.iter().filter(|row| row.clips > 0) {
            match (export, export_of(row.class)) {
                (Some(have), Some(own)) if have != own => {
                    return Err(program(format!(
                        "lane {}'s class reads its pixels out of another plane than an earlier \
                         lane of the fire's (one pixels plane a fire)",
                        row.source
                    )));
                }
                (None, own) => export = own,
                _ => {}
            }
        }
        let pixels = export.map(|at| {
            let export = &self.pixels[at];
            let mut lane_clips = vec![(0u32, 0u32); feeds.len()];
            for row in lanes.iter().filter(|row| export_of(row.class) == Some(at)) {
                if let Some(slot) = lane_clips.get_mut(row.source as usize) {
                    *slot = (row.clip_offset, row.clips);
                }
            }
            PixelsSeat {
                plane: export.plane,
                grid: export.grid,
                lane_clips,
            }
        });
        Ok((
            VoxelTables {
                grid,
                token_grid,
                fed,
                slots,
            },
            pixels,
        ))
    }
}

/// A voxel input a fire's lanes lay, and its rows.
struct FedVoxels {
    id: u32,
    width: u32,
    dtype: Dtype,
    payload: Vec<u8>,
}

struct VoxelTables {
    grid: Vec<i32>,
    token_grid: Vec<i32>,
    /// Each voxel input the fire is fed, in the order first laid.
    fed: Vec<FedVoxels>,
    slots: Vec<Vec<i32>>,
}

pub fn land(
    ctx: &dyn Emit,
    handles: &Handles,
    slots: &crate::run::SlotTable,
    lands: &[Land],
) -> Result<()> {
    for land in lands {
        let whole = slots.0[land.merge.0 as usize].ok_or_else(|| Fault::Unbound {
            what: format!(
                "value {}, a merge over a guest input, which the carve gave no rectangle",
                land.merge.0
            ),
        })?;
        let at = handles.cut(whole, land.first, land.rows);
        let from = land
            .input
            .map(|input| handles.cut(input, land.first, land.rows));
        ctx.emit(&mut |cx| {
            let v = match from {
                Some(input) => cx.read(input)?,
                None => {
                    let elem = crate::lower::stablehlo::elem_of("serve.land", at.dtype)?;
                    cx.const_f(elem, 0.0, &[i64::from(at.rows), i64::from(at.width)])
                }
            };
            cx.write(at, v)
        })
        .map_err(|why| {
            program(format!(
                "landing merge {} over a guest input: {why:?}",
                land.merge.0
            ))
        })?;
    }
    Ok(())
}

/// Each lane's pixels, out of the downloaded plane and grid (backend-cuda
/// `serve/settle.rs`).
pub fn pixels_of(
    seat: &PixelsSeat,
    plane: &[u8],
    plane_width: usize,
    grid: &[u8],
    real: usize,
) -> Vec<Pixels> {
    let grid: Vec<i32> = grid
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| i32::from_le_bytes(*w))
        .collect();
    let row_bytes = plane_width * 4;
    let mut out: Vec<Pixels> = vec![(Vec::new(), Vec::new()); real];
    for (lane, &(first, count)) in seat.lane_clips.iter().enumerate().take(real) {
        let mut values = Vec::new();
        let mut boxes = Vec::with_capacity(count as usize);
        for clip in first..first + count {
            let at = clip as usize * 4;
            let Some(cell) = grid.get(at..at + 4) else {
                continue;
            };
            let [t, h, w, off] = [cell[0], cell[1], cell[2], cell[3]];
            let voxels = t.max(0) as usize * h.max(0) as usize * w.max(0) as usize;
            boxes.push([t as u32, h as u32, w as u32]);
            let from = (off.max(0) as usize * row_bytes).min(plane.len());
            let to = (from + voxels * row_bytes).min(plane.len());
            values.extend(
                plane[from..to]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c)),
            );
        }
        out[lane] = (values, boxes);
    }
    out
}

#[cfg(test)]
mod tests {
    use poem::{ForwardHybrid, Input, Platform, StateRows};
    use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
    use poem_exec::fire::{Lane, compose_axes};

    use super::*;

    struct Plane;

    impl ForwardHybrid for Plane {
        fn states(&self) -> StateRows {
            StateRows::new()
        }

        fn forward(&self, inputs: Input) {
            let grid = inputs.grid();
            let x = inputs.input("x", Dtype::Bf16, poem_ir::InputAxis::Voxel, 2, None);
            poem::output("x", &x, Some(&grid));
        }
    }

    /// Caches of two sizes lie in two pieces of a lane's record: each piece's
    /// table names every clip's slot of that piece, a lane's clips the lane's.
    #[test]
    fn each_record_piece_names_the_clips_slots_of_its_own() {
        let trace = poem::trace_hybrid("a plane", &Plane, Platform::Xla);
        let budgets = Budgets::of(Budget::new(4, 16)).with_voxels(VoxelLadder::new(64, 4));
        let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default()).unwrap();
        let dit = Dit::of(&trace, &compiled).unwrap();
        let lanes = [Lane::with_clips(0, 1, 2, 12), Lane::with_clips(0, 1, 1, 4)];
        let fire = compose_axes(&compiled, &budgets, &lanes).unwrap();
        let payload = [0u8; 12 * 4];
        let boxes: [&[[u32; 3]]; 2] = [&[[2, 2, 2], [1, 2, 2]], &[[4, 1, 1]]];
        let shots = [0usize, 1].map(|lane| Clips {
            lane: lane as u32,
            clips: boxes[lane],
            payload: &payload[..if lane == 0 { 48 } else { 16 }],
            input: 0,
        });
        let feeds = [0usize, 1].map(|lane| Feed {
            slots: [&[5, 70], &[6, 80]][lane],
            clips: Some(shots[lane]),
            shots: std::slice::from_ref(&shots[lane]),
            ..Feed::default()
        });
        let (tables, _) = dit.stage_voxels(&fire, &feeds).unwrap();
        let (mut first, mut second) = (Vec::new(), Vec::new());
        for row in fire.lanes() {
            let at = row.clip_offset as usize..(row.clip_offset + row.clips) as usize;
            first.push((row.source, tables.slots[0][at.clone()].to_vec()));
            second.push((row.source, tables.slots[1][at].to_vec()));
        }
        first.sort_unstable();
        second.sort_unstable();
        assert_eq!(first, [(0, vec![5, 5]), (1, vec![6])]);
        assert_eq!(second, [(0, vec![70, 70]), (1, vec![80])]);
    }
}
