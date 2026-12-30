use poem_ir::Selection;

use super::Fault;
use super::compose::LaneRow;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LaneFacts {
    pub group: Option<u32>,
}

/// What a fire's packing tables are staged for: a selection, and where its
/// group bounds are read at a grid of the voxel rows, the division of each
/// extent that grid is (`None`: on the fire's own rows).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PackingKey {
    pub select: Selection,
    pub down: Option<[u32; 3]>,
}

impl PackingKey {
    /// `select`'s tables on the fire's own rows.
    #[must_use]
    pub const fn of(select: Selection) -> PackingKey {
        PackingKey { select, down: None }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Packed {
    pub key: PackingKey,
    pub origin: u32,
    pub rows: u32,
    pub lanes: u32,
    pub group_indptr: Vec<i32>,
    pub lane_indptr: Vec<i32>,
    /// Each selected lane's packed rows, `[first, end)`, in seat order: row
    /// `k` of a pool is seat `k`'s. `lane_indptr` bounds the same segments in
    /// packing order, group by group, whose place `k` is another lane's
    /// where the groups are not seated in order; what makes one row a lane
    /// reads its rows here.
    pub lane_bounds: Vec<[i32; 2]>,
    pub permutation: Vec<i32>,
}

#[must_use]
pub fn group_of_lane(lanes: &[LaneRow], facts: &[LaneFacts]) -> Vec<i32> {
    let mut stated: Vec<(u32, i32)> = Vec::new();
    let mut next = 0i32;
    lanes
        .iter()
        .map(|row| {
            let group = facts.get(row.source as usize).and_then(|facts| facts.group);
            match group {
                Some(id) => match stated.iter().find(|(seen, _)| *seen == id) {
                    Some((_, dense)) => *dense,
                    None => {
                        let dense = next;
                        next += 1;
                        stated.push((id, dense));
                        dense
                    }
                },
                None => {
                    let dense = next;
                    next += 1;
                    dense
                }
            }
        })
        .collect()
}

#[must_use]
pub fn groups_of(group_of_lane: &[i32]) -> u32 {
    group_of_lane
        .iter()
        .map(|&group| u32::try_from(group + 1).unwrap_or(0))
        .max()
        .unwrap_or(0)
}

/// The packing tables `key` reads over the fire's `lanes`; where its group
/// bounds are read at a grid, each lane's clips (`boxes`, by the lane's
/// source) laid there in voxel order, each extent divided by its `down`.
///
/// # Errors
///
/// The selection's lanes in more than one run of the fire's rows, or of
/// its voxel rows in group order.
pub fn pack(
    key: PackingKey,
    lanes: &[LaneRow],
    group_of_lane: &[i32],
    fire_rows: u32,
    boxes: &dyn Fn(u32) -> Vec<[u32; 3]>,
) -> Result<Packed, Fault> {
    let mut packed = pack_rows(key.select, lanes, group_of_lane, fire_rows)?;
    packed.key = key;
    if let Some(down) = key.down {
        packed.group_indptr = bounds_at(key.select, down, lanes, group_of_lane, boxes)?;
    }
    Ok(packed)
}

/// The group bounds of `select` over the voxel rows of the grid each extent
/// divided by `down` makes: every voxel lane's clips laid there in voxel
/// order, each group's lanes following its group's before.
fn bounds_at(
    select: Selection,
    down: [u32; 3],
    lanes: &[LaneRow],
    group_of_lane: &[i32],
    boxes: &dyn Fn(u32) -> Vec<[u32; 3]>,
) -> Result<Vec<i32>, Fault> {
    // (a clip `down` leaves a remainder of is refused before any node reads
    // these, `Feeds::check_clips`: a lane no reader runs over packs them
    // unread)
    let rows_at = |row: &LaneRow| -> u32 {
        (boxes(row.source).iter())
            .map(|extent| (0..3).map(|a| extent[a] / down[a].max(1)).product::<u32>())
            .sum()
    };
    let mut voxel: Vec<usize> = (0..lanes.len())
        .filter(|&at| lanes[at].voxels > 0)
        .collect();
    voxel.sort_unstable_by_key(|&at| lanes[at].voxel_offset);
    let mut first: Vec<Option<(u32, u32)>> = vec![None; lanes.len()];
    let mut row = 0u32;
    for at in voxel {
        let rows = rows_at(&lanes[at]);
        first[at] = Some((row, rows));
        row += rows;
    }
    // (a lane with no rows at the grid, one a size-only walk seats without
    // clips, takes none and stands anywhere)
    let laid = |at: usize| first[at].filter(|&(_, rows)| rows > 0);
    let chosen = chosen(select, lanes, group_of_lane);
    let groups = groups_of(group_of_lane) as usize;
    let mut end = (chosen.iter())
        .find_map(|&(_, at)| laid(at))
        .map_or(0, |(row, _)| row);
    let mut bounds = vec![0i32; groups + 1];
    let mut run = 0usize;
    for (g, start) in bounds.iter_mut().take(groups).enumerate() {
        *start = end as i32;
        while run < chosen.len() && chosen[run].0 as usize == g {
            let at = chosen[run].1;
            if let Some((row, rows)) = laid(at) {
                if row != end {
                    return Err(Fault::UnlaidSelection {
                        mask: select.mask,
                        value: select.value,
                        lane: lanes[at].source,
                    });
                }
                end += rows;
            }
            run += 1;
        }
    }
    bounds[groups] = end as i32;
    Ok(bounds)
}

fn pack_rows(
    select: Selection,
    lanes: &[LaneRow],
    group_of_lane: &[i32],
    fire_rows: u32,
) -> Result<Packed, Fault> {
    let groups = groups_of(group_of_lane) as usize;
    let chosen = chosen(select, lanes, group_of_lane);

    let mut by_row: Vec<(u32, u32)> = chosen
        .iter()
        .map(|&(_, at)| (lanes[at].row_offset, lanes[at].rows))
        .collect();
    by_row.sort_unstable();
    let origin = by_row.first().map_or(0, |(offset, _)| *offset);
    let mut end = origin;
    for (offset, rows) in &by_row {
        if *offset != end {
            return Err(Fault::ScatteredSelection {
                mask: select.mask,
                value: select.value,
                at: *offset,
                expected: end,
            });
        }
        end += rows;
    }
    let rows = end - origin;

    let mut group_indptr = vec![0i32; groups + 1];
    let mut lane_indptr = Vec::with_capacity(chosen.len() + 1);
    let mut permutation = vec![-1i32; fire_rows as usize];

    let mut packed = origin;
    lane_indptr.push(packed as i32);
    let mut bounds: Vec<(usize, [i32; 2])> = Vec::with_capacity(chosen.len());
    for &(_, at) in &chosen {
        let row = &lanes[at];
        bounds.push((at, [packed as i32, (packed + row.rows) as i32]));
        for j in 0..row.rows {
            permutation[(packed + j) as usize] = (row.row_offset + j) as i32;
        }
        packed += row.rows;
        lane_indptr.push(packed as i32);
    }
    bounds.sort_unstable_by_key(|&(at, _)| at);
    let lane_bounds = bounds.into_iter().map(|(_, rows)| rows).collect();
    let mut bound = origin as i32;
    let mut run = 0usize;
    for (g, start) in group_indptr.iter_mut().take(groups).enumerate() {
        *start = bound;
        let mut count = 0u32;
        while run < chosen.len() && chosen[run].0 as usize == g {
            count += lanes[chosen[run].1].rows;
            run += 1;
        }
        bound += count as i32;
    }
    group_indptr[groups] = bound;
    debug_assert_eq!(bound, (origin + rows) as i32);

    Ok(Packed {
        key: PackingKey::of(select),
        origin,
        rows,
        lanes: chosen.len() as u32,
        group_indptr,
        lane_indptr,
        lane_bounds,
        permutation,
    })
}

/// The lanes `select` holds, as (group, composition index), in packing order.
fn chosen(select: Selection, lanes: &[LaneRow], group_of_lane: &[i32]) -> Vec<(i32, usize)> {
    let mut chosen: Vec<(i32, usize)> = lanes
        .iter()
        .enumerate()
        .filter(|(_, row)| select.holds(row.word))
        .map(|(at, _)| (group_of_lane.get(at).copied().unwrap_or(0), at))
        .collect();
    chosen.sort_unstable();
    chosen
}

/// Per guest row, the ascending column ranges of the attention group it attends; a group's
/// columns are its lanes' guest rows, lane after lane in the pass's order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LaneMask {
    pub rows: Vec<Vec<std::ops::Range<u64>>>,
}

/// `of_token`: for a voxel lane, the guest row (voxel) each token row attends as.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GuestRows {
    pub count: u64,
    pub of_token: Option<Vec<u64>>,
}

impl GuestRows {
    fn of(&self, token: u32) -> u64 {
        match &self.of_token {
            Some(rows) => rows.get(token as usize).copied().unwrap_or(u64::MAX),
            None => u64::from(token),
        }
    }
}

/// A voxel lane's token rows are its clips' patches of `patch` voxels, (t, h, w) row-major,
/// clip after clip; each attends as its patch's first voxel.
pub fn guest_rows(
    lane: &LaneRow,
    clips: Option<&[[u32; 3]]>,
    patch: Option<[u32; 3]>,
) -> Result<GuestRows, Fault> {
    let Some(clips) = clips.filter(|clips| !clips.is_empty()) else {
        return Ok(GuestRows {
            count: u64::from(lane.rows),
            of_token: None,
        });
    };
    let refused = || Fault::MaskPatches {
        lane: lane.source,
        tokens: lane.rows,
        clips: clips.len() as u32,
    };
    let [pt, ph, pw] = patch.ok_or_else(refused)?;
    let mut of_token = Vec::with_capacity(lane.rows as usize);
    let mut base = 0u64;
    for &[t, h, w] in clips {
        if pt == 0
            || ph == 0
            || pw == 0
            || !t.is_multiple_of(pt)
            || !h.is_multiple_of(ph)
            || !w.is_multiple_of(pw)
        {
            return Err(refused());
        }
        let (h64, w64) = (u64::from(h), u64::from(w));
        for i in 0..t / pt {
            for j in 0..h / ph {
                for k in 0..w / pw {
                    of_token.push(
                        base + u64::from(i * pt) * h64 * w64
                            + u64::from(j * ph) * w64
                            + u64::from(k * pw),
                    );
                }
            }
        }
        base += u64::from(t) * h64 * w64;
    }
    if of_token.len() != lane.rows as usize {
        return Err(refused());
    }
    Ok(GuestRows {
        count: base,
        of_token: Some(of_token),
    })
}

/// One bit per (query, key) pair of a group's rows, query-major, group `g` from byte `indptr[g]`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GroupMask {
    pub bits: Vec<u8>,
    pub indptr: Vec<i32>,
}

/// Byte `at` of a fire's group masks as the kernels' `int` offset holds it.
fn mask_offset(at: usize) -> Result<i32, Fault> {
    i32::try_from(at).map_err(|_| Fault::MaskBytes { bytes: at as u64 })
}

/// `None` when no lane states a mask; a lane stating none attends every row of its group.
pub fn group_mask(
    lanes: &[LaneRow],
    group_of_lane: &[i32],
    q: &Packed,
    kv: &Packed,
    masks: &[Option<&LaneMask>],
    guests: &[GuestRows],
) -> Result<Option<GroupMask>, Fault> {
    let source = |at: usize| lanes[at].source as usize;
    let stated = |at: usize| masks.get(source(at)).copied().flatten();
    let q_chosen = chosen(q.key.select, lanes, group_of_lane);
    let kv_chosen = chosen(kv.key.select, lanes, group_of_lane);
    if !q_chosen.iter().any(|&(_, at)| stated(at).is_some()) {
        return Ok(None);
    }
    for &(_, at) in &q_chosen {
        if let Some(mask) = stated(at) {
            let rows = guests.get(source(at)).map_or(0, |guest| guest.count);
            if mask.rows.len() as u64 != rows {
                return Err(Fault::MaskRows {
                    lane: lanes[at].source,
                    stated: mask.rows.len(),
                    rows,
                });
            }
        }
    }
    // A lane's guest rows start after those of its group's earlier lanes.
    let offset = |at: usize| -> u64 {
        let group = group_of_lane.get(at).copied().unwrap_or(0);
        (0..lanes.len())
            .filter(|&other| {
                group_of_lane.get(other).copied().unwrap_or(0) == group
                    && lanes[other].source < lanes[at].source
            })
            .map(|other| guests.get(source(other)).map_or(0, |guest| guest.count))
            .sum()
    };
    let groups = groups_of(group_of_lane) as usize;
    let mut bits: Vec<u8> = Vec::new();
    let mut indptr = Vec::with_capacity(groups + 1);
    for g in 0..groups {
        indptr.push(mask_offset(bits.len())?);
        let keys: Vec<u64> = kv_chosen
            .iter()
            .filter(|&&(group, _)| group as usize == g)
            .flat_map(|&(_, at)| {
                let base = offset(at);
                let guest = &guests[source(at)];
                (0..lanes[at].rows).map(move |token| base + guest.of(token))
            })
            .collect();
        let queries: Vec<(usize, u32)> = q_chosen
            .iter()
            .filter(|&&(group, _)| group as usize == g)
            .flat_map(|&(_, at)| (0..lanes[at].rows).map(move |token| (at, token)))
            .collect();
        let cells = queries.len() as u64 * keys.len() as u64;
        let base = bits.len();
        bits.resize(
            base + usize::try_from(cells.div_ceil(8)).unwrap_or(usize::MAX),
            0,
        );
        for (row, &(at, token)) in queries.iter().enumerate() {
            let first = row as u64 * keys.len() as u64;
            let mut set = |key: usize| {
                let cell = first + key as u64;
                bits[base + (cell / 8) as usize] |= 1 << (cell % 8);
            };
            match stated(at) {
                None => (0..keys.len()).for_each(&mut set),
                Some(mask) => {
                    let ranges = &mask.rows[guests[source(at)].of(token) as usize];
                    for (key, &column) in keys.iter().enumerate() {
                        let next = ranges.partition_point(|span| span.end <= column);
                        if ranges.get(next).is_some_and(|span| span.start <= column) {
                            set(key);
                        }
                    }
                }
            }
        }
    }
    indptr.push(mask_offset(bits.len())?);
    Ok(Some(GroupMask { bits, indptr }))
}

/// The lane a fire's group `masks` take the most room for: of the groups with
/// a lane that states a mask (`states`), the one whose masks are the most
/// bytes, and of its lanes that state one, the one of the most rows. None
/// states one: `None`.
pub fn widest_masked<'m>(
    lanes: &[LaneRow],
    group_of_lane: &[i32],
    masks: impl IntoIterator<Item = &'m GroupMask>,
    states: impl Fn(&LaneRow) -> bool,
) -> Option<u32> {
    let bytes = group_bytes(group_of_lane, masks);
    (lanes.iter().zip(group_of_lane))
        .filter(|(row, _)| states(row))
        .max_by_key(|&(row, &group)| {
            let held = usize::try_from(group).ok().and_then(|at| bytes.get(at));
            (held.copied().unwrap_or(0), row.rows)
        })
        .map(|(row, _)| row.source)
}

/// The bytes the group of `lane` takes of a fire's group `masks`: what it
/// asks alone.
pub fn masked_bytes<'m>(
    lanes: &[LaneRow],
    group_of_lane: &[i32],
    masks: impl IntoIterator<Item = &'m GroupMask>,
    lane: u32,
) -> u64 {
    let bytes = group_bytes(group_of_lane, masks);
    (lanes.iter().zip(group_of_lane))
        .find(|(row, _)| row.source == lane)
        .and_then(|(_, &group)| bytes.get(usize::try_from(group).ok()?))
        .map_or(0, |&held| held.unsigned_abs())
}

/// The bytes each group takes of `masks`.
fn group_bytes<'m>(
    group_of_lane: &[i32],
    masks: impl IntoIterator<Item = &'m GroupMask>,
) -> Vec<i64> {
    let mut bytes = vec![0i64; groups_of(group_of_lane) as usize];
    // (an attention no lane masks has no bytes, and offsets of -1)
    for mask in masks.into_iter().filter(|mask| !mask.bits.is_empty()) {
        for (held, at) in bytes.iter_mut().zip(mask.indptr.windows(2)) {
            *held += i64::from(at[1]) - i64::from(at[0]);
        }
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lane named is of the group whose mask takes the most bytes, which
    /// a neighbour that states none may make: 60 rows beside its 160 take
    /// more than 100 alone.
    #[test]
    fn the_widest_masked_lane_is_of_the_group_with_the_most_bytes() {
        let widest = |lanes: &[(u32, u32, bool)]| {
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
            let groups = group_of_lane(&rows, &facts);
            let key = PackingKey::of(Selection::ALL);
            let packed = pack(key, &rows, &groups, at, &|_| Vec::new()).unwrap();
            let stated: Vec<LaneMask> = (lanes.iter())
                .map(|&(rows, ..)| LaneMask {
                    rows: vec![vec![0..u64::MAX]; rows as usize],
                })
                .collect();
            let masks: Vec<Option<&LaneMask>> = (stated.iter().zip(lanes))
                .map(|(mask, &(.., states))| states.then_some(mask))
                .collect();
            let guests: Vec<GuestRows> = (lanes.iter())
                .map(|&(rows, ..)| GuestRows {
                    count: u64::from(rows),
                    of_token: None,
                })
                .collect();
            let mask = group_mask(&rows, &groups, &packed, &packed, &masks, &guests).unwrap();
            let none = GroupMask {
                bits: Vec::new(),
                indptr: vec![-1, -1, 0],
            };
            let states = |row: &LaneRow| lanes[row.source as usize].2;
            widest_masked(&rows, &groups, mask.iter().chain([&none]), states)
        };
        assert_eq!(
            widest(&[(100, 0, true), (60, 1, true), (160, 1, false)]),
            Some(1)
        );
        assert_eq!(widest(&[(16, 0, true), (100, 1, true)]), Some(1));
        assert_eq!(widest(&[(200, 0, false), (16, 1, true)]), Some(1));
        assert_eq!(widest(&[(200, 0, false), (16, 1, false)]), None);
    }

    /// A fire's group masks past an `int` byte offset are refused by name,
    /// not clamped to the last offset.
    #[test]
    fn group_masks_past_an_int_offset_are_refused_by_name() {
        assert_eq!(mask_offset(i32::MAX as usize).ok(), Some(i32::MAX));
        let past = i32::MAX as usize + 1;
        assert!(matches!(
            mask_offset(past),
            Err(Fault::MaskBytes { bytes }) if bytes == past as u64
        ));
    }

    fn row(source: u32, word: u64, row_offset: u32, rows: u32) -> LaneRow {
        LaneRow {
            source,
            word,
            class: 0,
            row_offset,
            rows,
            ..LaneRow::default()
        }
    }

    const TEXT: u64 = 1;
    const IMAGE: u64 = 2;

    #[test]
    fn packing_every_case() {
        a_class_selection_packs_at_its_own_window();
        a_lane_s_bounds_stand_at_its_seat();
        a_group_mask_runs_over_its_group_in_lane_order();
        group_bounds_at_a_grid_are_each_group_s_clips_rows_there();
        a_clip_a_grid_does_not_divide_packs_unread();
        a_clip_its_readers_grid_does_not_divide_is_refused_by_name();
    }

    fn a_clip_its_readers_grid_does_not_divide_is_refused_by_name() {
        // (bit 1 the latents' stream: the node reading the bounds runs over
        // it; a lane of another word packs them unread)
        let feeds = crate::feeds::Feeds {
            bounds_at: vec![([1, 2, 2], poem_ir::Guard::Fact(1))],
            ..crate::feeds::Feeds::default()
        };
        let lane = |word, side: u32| {
            let mut lane = row(1, word, 0, side * side);
            lane.voxels = side * side;
            lane.clips = 1;
            (lane, move |_: u32| vec![[1, side, side]])
        };
        let (odd, boxes) = lane(IMAGE, 63);
        let refused = feeds.check_clips(&[odd], &boxes).unwrap_err();
        assert_eq!(
            refused,
            Fault::IndivisibleClip {
                lane: 1,
                extent: [1, 63, 63],
                down: [1, 2, 2],
            }
        );
        assert!(
            refused.to_string().contains("1x63x63 clip does not divide"),
            "{refused}"
        );
        // (the lane's own: it alone is refused, the request's to resize)
        assert_eq!(refused.lane(), Some(1));
        let (even, boxes) = lane(IMAGE, 64);
        assert_eq!(feeds.check_clips(&[even], &boxes), Ok(()));
        let (unread, boxes) = lane(TEXT, 63);
        assert_eq!(feeds.check_clips(&[unread], &boxes), Ok(()));
    }

    // Guidance's two pictures: a context lane and a latents lane a group,
    // the latents' 8x8 clips laid one after the other on the voxel rows.
    fn guided(side: u32) -> ([LaneRow; 4], Vec<i32>, impl Fn(u32) -> Vec<[u32; 3]>) {
        let cells = side * side;
        let voxels = |mut lane: LaneRow, offset: u32| {
            lane.voxel_offset = offset;
            lane.voxels = cells;
            lane.clips = 1;
            lane
        };
        let lanes = [
            row(0, TEXT, 0, 5),
            row(2, TEXT, 5, 5),
            voxels(row(1, IMAGE, 10, cells), 0),
            voxels(row(3, IMAGE, 10 + cells, cells), cells),
        ];
        let facts = [
            LaneFacts { group: Some(0) },
            LaneFacts { group: Some(0) },
            LaneFacts { group: Some(1) },
            LaneFacts { group: Some(1) },
        ];
        let groups = group_of_lane(&lanes, &facts);
        let boxes = move |source: u32| {
            if source % 2 == 1 {
                vec![[1, side, side]]
            } else {
                Vec::new()
            }
        };
        (lanes, groups, boxes)
    }

    fn group_bounds_at_a_grid_are_each_group_s_clips_rows_there() {
        let (lanes, groups, boxes) = guided(8);
        let image = Selection { mask: 2, value: 2 };
        for (down, want) in [
            ([1, 1, 1], vec![0, 64, 128]),
            ([1, 2, 2], vec![0, 16, 32]),
            ([1, 8, 8], vec![0, 1, 2]),
        ] {
            let key = PackingKey {
                select: image,
                down: Some(down),
            };
            let packed = pack(key, &lanes, &groups, 138, &boxes).unwrap();
            assert_eq!(packed.group_indptr, want, "{down:?}");
            assert_eq!(packed.key, key);
        }
        // (a size-only walk seats the lanes without their clips)
        let key = PackingKey {
            select: image,
            down: Some([1, 2, 2]),
        };
        let walked = pack(key, &lanes, &groups, 138, &|_| Vec::new()).unwrap();
        assert_eq!(walked.group_indptr, vec![0, 0, 0]);
    }

    fn a_clip_a_grid_does_not_divide_packs_unread() {
        // (another reading's lanes, which the attention reading the bounds
        // does not run over, and the backend's clip rules refuse where it does)
        let (lanes, groups, boxes) = guided(6);
        let key = PackingKey {
            select: Selection { mask: 2, value: 2 },
            down: Some([1, 4, 4]),
        };
        assert_eq!(
            pack(key, &lanes, &groups, 82, &boxes).map(|packed| packed.group_indptr),
            Ok(vec![0, 1, 2])
        );
    }

    fn keeps(mask: &GroupMask, group: usize, keys: u64, q: u64, k: u64) -> bool {
        let cell = q * keys + k;
        (mask.bits[mask.indptr[group] as usize + (cell / 8) as usize] >> (cell % 8)) & 1 == 1
    }

    fn a_group_mask_runs_over_its_group_in_lane_order() {
        let lanes = [
            row(0, IMAGE, 0, 2),
            row(1, TEXT, 2, 1),
            row(2, IMAGE, 3, 2),
            row(3, TEXT, 5, 1),
        ];
        let facts = [
            LaneFacts { group: Some(0) },
            LaneFacts { group: Some(0) },
            LaneFacts { group: Some(1) },
            LaneFacts { group: Some(1) },
        ];
        let groups = group_of_lane(&lanes, &facts);
        let packed = pack(PackingKey::of(Selection::ALL), &lanes, &groups, 6, &|_| {
            Vec::new()
        })
        .unwrap();
        let guests: Vec<GuestRows> = lanes
            .iter()
            .map(|lane| guest_rows(lane, None, None).unwrap())
            .collect();
        let image = LaneMask {
            rows: vec![vec![2..3], vec![0..3]],
        };
        let masks = [Some(&image), None, None, None];
        let mask = group_mask(&lanes, &groups, &packed, &packed, &masks, &guests)
            .unwrap()
            .unwrap();
        assert_eq!(mask.indptr.len(), 3);
        assert!(!keeps(&mask, 0, 3, 0, 0));
        assert!(!keeps(&mask, 0, 3, 0, 1));
        assert!(keeps(&mask, 0, 3, 0, 2));
        assert!((0..3).all(|k| keeps(&mask, 0, 3, 1, k)));
        assert!((0..3).all(|k| keeps(&mask, 0, 3, 2, k)));
        assert!((0..3).all(|q| (0..3).all(|k| keeps(&mask, 1, 3, q, k))));
        let unmasked = [None, None, None, None];
        assert_eq!(
            group_mask(&lanes, &groups, &packed, &packed, &unmasked, &guests).unwrap(),
            None
        );
    }

    // The image class seats the second pass's lane alone, so its group packs
    // first: the text class, seating the first pass's lane before it, packs
    // the two the other way round, a lane of no rows among them.
    fn a_lane_s_bounds_stand_at_its_seat() {
        let lanes = [
            row(1, IMAGE, 0, 2),
            row(0, TEXT, 2, 3),
            row(3, TEXT, 5, 0),
            row(2, TEXT, 5, 4),
        ];
        let facts = [0, 1, 1, 2].map(|group| LaneFacts { group: Some(group) });
        let groups = group_of_lane(&lanes, &facts);
        assert_eq!(groups, vec![0, 1, 2, 0]);
        let text = Selection { mask: 1, value: 1 };
        let packed = pack(PackingKey::of(text), &lanes, &groups, 9, &|_| Vec::new()).unwrap();
        assert_eq!(packed.lane_indptr, vec![2, 6, 9, 9]);
        assert_eq!(packed.lane_bounds, vec![[6, 9], [9, 9], [2, 6]]);
    }

    fn a_class_selection_packs_at_its_own_window() {
        let lanes = [row(0, TEXT, 0, 3), row(2, TEXT, 3, 2), row(1, IMAGE, 5, 4)];
        let facts = [
            LaneFacts { group: Some(1) },
            LaneFacts { group: Some(1) },
            LaneFacts { group: None },
        ];
        let groups = group_of_lane(&lanes, &facts);
        assert_eq!(groups, vec![0, 1, 0]);
        let image = Selection { mask: 2, value: 2 };
        let packed = pack(PackingKey::of(image), &lanes, &groups, 9, &|_| Vec::new()).unwrap();
        assert_eq!(packed.origin, 5);
        assert_eq!(packed.rows, 4);
        assert_eq!(packed.group_indptr, vec![5, 9, 9]);
        assert_eq!(packed.lane_indptr, vec![5, 9]);
        assert_eq!(packed.permutation, vec![-1, -1, -1, -1, -1, 5, 6, 7, 8]);
    }
}
