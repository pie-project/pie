use poem_ir::{Def, Operands, Operation, Trace, ValueId};

use crate::budget::DeviceProfile;
use crate::compiled::{EventId, Lowering, Phase, Region};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamPlan {
    pub pairs: Vec<(u32, u32)>,
    pub events: u32,
    pub streams: u32,
    /// The widest fire, in rows, a backend runs the side streams for; wider
    /// ones walk every region on the main stream. 0: every fire.
    pub forked_until: u32,
}

/// Whether each unit's regions may run on side streams (by unit, as
/// `units_of` numbers them): every unit but the voxel axis's. Side streams
/// are for fires of few rows (`compiler.dag_streams_until` counts tokens);
/// a voxel pass of few tokens carries a picture's or a clip's rows, and
/// laid side by side its chains would hold those rows apart in an arena of
/// their own. A class with voxel rows runs on one stream, whatever its
/// tokens.
pub(crate) fn sided_units(units: &[crate::RowAxis]) -> Vec<bool> {
    (units.iter())
        .map(|&axis| axis != crate::RowAxis::Voxels)
        .collect()
}

/// Whether region `at` may run on a side stream: its unit's
/// ([`sided_units`]).
fn sided(units_of: &[u32], sided: &[bool], at: usize) -> bool {
    let unit = units_of.get(at).copied().unwrap_or(0) as usize;
    sided.get(unit).copied().unwrap_or(true)
}

/// The regions forked onto side streams, of the units `sided` says may.
pub(crate) fn fork_with(
    trace: &Trace,
    regions: &mut [Region],
    units_of: &[u32],
    sided_by_unit: &[bool],
    profile: &DeviceProfile,
) -> StreamPlan {
    if profile.side_streams == 0 || regions.len() < 3 {
        return StreamPlan {
            pairs: Vec::new(),
            events: 0,
            streams: 1,
            forked_until: 0,
        };
    }

    let touches = Touches::of(trace, regions, profile);
    let ordered = closure(regions, &touches);
    let costs: Vec<f32> = regions
        .iter()
        .map(|region| crate::lowering::region_us(trace, region, profile))
        .collect();

    let mut forks = StreamPlan {
        pairs: Vec::new(),
        events: 0,
        streams: 1,
        forked_until: 0,
    };
    let mut at = 0usize;
    while at < regions.len() {
        let Some(group) = group_at(regions, units_of, &ordered, at)
            .filter(|_| sided(units_of, sided_by_unit, at))
        else {
            at += 1;
            continue;
        };
        if group.end < regions.len()
            && regions[group.end].phase == Phase::Capture
            && units_of.get(group.end) == units_of.get(group.start)
        {
            seat(regions, &costs, profile, group.clone(), &mut forks);
        }
        at = group.end;
    }

    forks.pairs.sort_unstable();
    forks.pairs.dedup();
    forks
}

/// Every region list-scheduled by its dependencies and priced cost onto the
/// main and `side_streams` side streams: a launchable region starts on the
/// lane it can start soonest (the main one on ties, so scratch stays the main
/// stream's), waiting on the last region it follows on each other lane; an
/// unforkable region (and the last) runs on the main lane after every lane.
///
/// With `fixed` (each node's lane), a forkable region takes its first
/// node's lane rather than choosing one.
pub(crate) fn fork_dag(
    trace: &Trace,
    regions: &mut [Region],
    units_of: &[u32],
    sided_by_unit: &[bool],
    profile: &DeviceProfile,
    fixed: Option<&[u32]>,
) -> StreamPlan {
    let n = regions.len();
    let mut plan = StreamPlan {
        pairs: Vec::new(),
        events: 0,
        streams: 1,
        forked_until: 0,
    };
    if profile.side_streams == 0 || n < 3 {
        return plan;
    }
    plan.forked_until = profile.dag_streams_until;
    let lanes = 1 + profile.side_streams as usize;
    let touches = Touches::of(trace, regions, profile);
    let ordered = closure(regions, &touches);
    let costs: Vec<f32> = regions
        .iter()
        .map(|region| crate::lowering::region_us(trace, region, profile).max(0.5))
        .collect();
    let eligible: Vec<bool> = regions
        .iter()
        .enumerate()
        .map(|(at, region)| {
            forkable(region) && !touches.barrier[at] && sided(units_of, sided_by_unit, at)
        })
        .collect();

    // Priced per request class: a fire runs one class, so regions of
    // classes apart (a decode arm and a prefill one) never hold a lane
    // against each other.
    let classes = regions
        .iter()
        .filter_map(|r| r.mask.iter().max())
        .max()
        .map_or(1, |c| c + 1);
    let mut finish = vec![vec![0f32; classes]; n];
    let mut free = vec![vec![0f32; classes]; lanes];
    let mut lane_of = vec![0usize; n];
    let mut last: Vec<Option<usize>> = vec![None; lanes];
    // `synced[l][t]`: the latest region of lane `t` lane `l` has waited past.
    let mut synced: Vec<Vec<Option<usize>>> = vec![vec![None; lanes]; lanes];
    // Each wait's source region, for the order below.
    let mut sources: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut unit_start = 0usize;
    for r in 0..n {
        if regions[r].phase != Phase::Capture {
            continue;
        }
        let unit = units_of.get(r).copied().unwrap_or(0);
        let unit_first = r == 0
            || regions[r - 1].phase != Phase::Capture
            || units_of.get(r - 1).copied().unwrap_or(0) != unit;
        if unit_first {
            unit_start = r;
            free.iter_mut().for_each(|lane| lane.fill(0.0));
            last.fill(None);
            for row in &mut synced {
                row.fill(None);
            }
        }
        let unit_last = r + 1 == n
            || regions[r + 1].phase != Phase::Capture
            || units_of.get(r + 1).copied().unwrap_or(0) != unit;

        let mut ready = vec![0f32; classes];
        let mut need: Vec<Option<usize>> = vec![None; lanes];
        for a in unit_start..r {
            if !ordered.path(a, r) {
                continue;
            }
            for (at, held) in ready.iter_mut().zip(&finish[a]) {
                *at = at.max(*held);
            }
            let l = lane_of[a];
            need[l] = Some(need[l].map_or(a, |held| held.max(a)));
        }
        let barrier = !eligible[r] || unit_first || unit_last;
        let lane = if barrier {
            0
        } else if let Some(fixed) = fixed {
            fixed
                .get(regions[r].nodes.start as usize)
                .map_or(0, |&l| (l as usize).min(lanes - 1))
        } else {
            // A side lane only where the region starts sooner there in every
            // class it runs in.
            let start = |l: usize| -> f32 {
                regions[r]
                    .mask
                    .iter()
                    .map(|c| ready[c].max(free[l][c]))
                    .sum()
            };
            let sooner = |l: usize| {
                !regions[r].mask.is_empty()
                    && regions[r]
                        .mask
                        .iter()
                        .all(|c| ready[c].max(free[l][c]) < ready[c].max(free[0][c]))
            };
            (1..lanes)
                .filter(|&l| sooner(l))
                .min_by(|&x, &y| start(x).total_cmp(&start(y)).then_with(|| x.cmp(&y)))
                .unwrap_or(0)
        };
        if barrier {
            for (t, held) in last.iter().enumerate() {
                if let Some(a) = *held {
                    need[t] = Some(need[t].map_or(a, |b| b.max(a)));
                }
            }
        }
        // A side lane's first region follows the main lane's last at least:
        // its stream joins the fire there.
        if lane != 0
            && last[lane].is_none()
            && (0..lanes).all(|t| t == lane || need[t].is_none())
            && let Some(a) = last[0]
        {
            need[0] = Some(a);
        }
        for t in 0..lanes {
            if t == lane {
                continue;
            }
            let Some(a) = need[t] else { continue };
            if synced[lane][t].is_some_and(|held| held >= a) {
                continue;
            }
            let event = match regions[a].close {
                Some(event) => event,
                None => {
                    let event = EventId(plan.events);
                    plan.events += 1;
                    regions[a].close = Some(event);
                    event
                }
            };
            regions[r].wait.push(event);
            sources[r].push(a);
            synced[lane][t] = Some(a);
        }
        for c in regions[r].mask.iter() {
            finish[r][c] = ready[c].max(free[lane][c]) + costs[r];
            free[lane][c] = finish[r][c];
        }
        lane_of[r] = lane;
        regions[r].stream = lane as u32;
        last[lane] = Some(r);
        plan.streams = plan.streams.max(lane as u32 + 1);
    }

    // Side by side: regions on different lanes neither orders (lane order
    // and waits, transitively).
    let words = n.div_ceil(64);
    let mut before: Vec<Vec<u64>> = vec![vec![0u64; words]; n];
    let mut prev: Vec<Option<usize>> = vec![None; lanes];
    for r in 0..n {
        if regions[r].phase != Phase::Capture {
            continue;
        }
        let unit = units_of.get(r).copied().unwrap_or(0);
        if r == 0
            || regions[r - 1].phase != Phase::Capture
            || units_of.get(r - 1).copied().unwrap_or(0) != unit
        {
            prev.fill(None);
        }
        let mut set = vec![0u64; words];
        let add = |set: &mut Vec<u64>, a: usize, before: &Vec<Vec<u64>>| {
            set[a / 64] |= 1 << (a % 64);
            for (word, other) in set.iter_mut().zip(&before[a]) {
                *word |= *other;
            }
        };
        if let Some(p) = prev[lane_of[r]] {
            add(&mut set, p, &before);
        }
        for &a in &sources[r] {
            add(&mut set, a, &before);
        }
        before[r] = set;
        prev[lane_of[r]] = Some(r);
        for a in 0..r {
            if regions[a].phase == Phase::Capture
                && units_of.get(a).copied().unwrap_or(0) == unit
                && lane_of[a] != lane_of[r]
                && before[r][a / 64] & (1 << (a % 64)) == 0
            {
                plan.pairs.push((a as u32, r as u32));
            }
        }
    }
    plan
}

/// Each node's lane as [`fork_dag`] schedules `regions` (a region an op).
pub(crate) fn dag_lanes(
    trace: &Trace,
    regions: &mut [Region],
    units_of: &[u32],
    sided_by_unit: &[bool],
    profile: &DeviceProfile,
) -> (Vec<u32>, std::collections::BTreeSet<u32>) {
    fork_dag(trace, regions, units_of, sided_by_unit, profile, None);
    let mut lanes = vec![0u32; trace.nodes.len()];
    // Where a coarser region must still break: where the lane changes,
    // before a node that waits on another lane (a region waits at its start)
    // and after one another lane waits on (a region closes at its end).
    let mut breaks = std::collections::BTreeSet::new();
    for region in regions.iter() {
        for node in region.nodes.clone() {
            if let Some(lane) = lanes.get_mut(node as usize) {
                *lane = region.stream;
            }
        }
        if !region.wait.is_empty() {
            breaks.insert(region.nodes.start);
        }
        if region.close.is_some() {
            breaks.insert(region.nodes.end);
        }
    }
    for j in 1..lanes.len() {
        if lanes[j] != lanes[j - 1] {
            breaks.insert(j as u32);
        }
    }
    (lanes, breaks)
}

fn seat(
    regions: &mut [Region],
    costs: &[f32],
    profile: &DeviceProfile,
    group: core::ops::Range<usize>,
    forks: &mut StreamPlan,
) {
    let main = group.start;
    let mut seated: Vec<(usize, u32)> = Vec::new();
    let mut next = 0u32;
    for member in group.clone().skip(1) {
        if costs[main].min(costs[member]) < profile.fork_floor_us {
            continue;
        }
        let stream = 1 + next % profile.side_streams;
        next += 1;
        seated.push((member, stream));
    }
    if seated.is_empty() {
        return;
    }

    let enter = EventId(forks.events);
    forks.events += 1;
    debug_assert!(regions[main].open.is_none(), "a region opens one group");
    regions[main].open = Some(enter);

    let mut exits: Vec<EventId> = Vec::new();
    for &(member, stream) in &seated {
        let exit = EventId(forks.events);
        forks.events += 1;
        regions[member].stream = stream;
        regions[member].wait.push(enter);
        regions[member].close = Some(exit);
        exits.push(exit);
        forks.streams = forks.streams.max(stream + 1);
    }

    for exit in exits {
        regions[group.end].wait.push(exit);
    }

    let streams: Vec<(usize, u32)> = core::iter::once((main, 0u32))
        .chain(seated.iter().copied())
        .collect();
    for (i, (a, sa)) in streams.iter().enumerate() {
        for (b, sb) in &streams[i + 1..] {
            if sa != sb {
                forks.pairs.push((*a as u32, *b as u32));
            }
        }
    }
}

fn group_at(
    regions: &[Region],
    units_of: &[u32],
    ordered: &Ordered,
    at: usize,
) -> Option<core::ops::Range<usize>> {
    if !forkable(&regions[at]) {
        return None;
    }
    let unit = units_of.get(at);
    let mut end = at + 1;
    while end < regions.len()
        && forkable(&regions[end])
        && units_of.get(end) == unit
        && (at..end).all(|held| candidates(regions, ordered, held, end))
    {
        end += 1;
    }
    (end - at >= 2).then_some(at..end)
}

fn forkable(region: &Region) -> bool {
    region.launches()
        && region.lowering == Lowering::AlwaysLaunch
        && region.stream == 0
        && region.wait.is_empty()
        && region.open.is_none()
        && region.close.is_none()
}

fn candidates(regions: &[Region], ordered: &Ordered, a: usize, b: usize) -> bool {
    !ordered.path(a, b) && !ordered.path(b, a) && regions[a].mask.disjoint(&regions[b].mask)
}

struct Touches {
    reads: Vec<Vec<ValueId>>,
    writes: Vec<Vec<ValueId>>,
    /// The cache rows (`Def::Cache`) each region reads or writes.
    rows: Vec<Vec<u32>>,
    barrier: Vec<bool>,
    exclusive: Vec<bool>,
}

impl Touches {
    fn of(trace: &Trace, regions: &[Region], profile: &DeviceProfile) -> Touches {
        // A cache or state row is ordered by its own bytes: two regions meet
        // there only where they touch the same row. Its page table and write
        // positions are read-only fire inputs, so rows sharing them never wait.
        let rows_of: Vec<Option<u32>> = trace
            .values
            .iter()
            .map(|value| match value.def {
                Def::Cache(row) => Some(row),
                _ => None,
            })
            .collect();

        let mut through: Vec<Option<Vec<ValueId>>> = vec![None; trace.values.len()];
        for at in 0..trace.values.len() {
            resolve(trace, &mut through, ValueId(at as u32));
        }

        let mut touches = Touches {
            reads: Vec::with_capacity(regions.len()),
            writes: Vec::with_capacity(regions.len()),
            rows: Vec::with_capacity(regions.len()),
            barrier: Vec::with_capacity(regions.len()),
            exclusive: Vec::with_capacity(regions.len()),
        };
        let mut scratch = Vec::new();
        for region in regions {
            let (mut reads, mut writes, mut rows) = (Vec::new(), Vec::new(), Vec::new());
            let mut barrier = false;
            let mut exclusive = false;
            for node in region.nodes.clone() {
                let Some(node) = trace.nodes.get(node as usize) else {
                    continue;
                };
                barrier |= matches!(node.op, Operation::Collective(_));
                exclusive |= profile
                    .exclusive
                    .iter()
                    .any(|named| named == node.op.name());
                scratch.clear();
                node.op.inputs(&mut scratch);
                for &named in &scratch {
                    for &value in arms(&through, named) {
                        match rows_of.get(value.0 as usize).copied().flatten() {
                            Some(row) => rows.push(row),
                            None => reads.push(value),
                        }
                    }
                }
                scratch.clear();
                node.op.outputs(&mut scratch);
                for &value in &scratch {
                    match rows_of.get(value.0 as usize).copied().flatten() {
                        Some(row) => rows.push(row),
                        None => writes.push(value),
                    }
                }
            }
            reads.sort_unstable();
            reads.dedup();
            writes.sort_unstable();
            writes.dedup();
            rows.sort_unstable();
            rows.dedup();
            touches.reads.push(reads);
            touches.writes.push(writes);
            touches.rows.push(rows);
            touches.barrier.push(barrier);
            touches.exclusive.push(exclusive);
        }
        touches
    }

    #[cfg(test)]
    fn edge(&self, regions: &[Region], a: usize, b: usize) -> bool {
        if self.barrier[a] || self.barrier[b] {
            return true;
        }
        if self.exclusive[a] && self.exclusive[b] {
            return true;
        }
        if meets(&self.writes[a], &self.reads[b])
            || meets(&self.writes[a], &self.writes[b])
            || meets(&self.reads[a], &self.writes[b])
        {
            return true;
        }
        meets(&self.rows[a], &self.rows[b]) && !regions[a].mask.disjoint(&regions[b].mask)
    }
}

fn resolve(trace: &Trace, through: &mut Vec<Option<Vec<ValueId>>>, value: ValueId) {
    let at = value.0 as usize;
    if through.get(at).is_some_and(Option::is_some) {
        return;
    }
    let Some(decl) = trace.values.get(at) else {
        return;
    };
    through[at] = Some(vec![value]);
    let Def::Merge(arm_list) = &decl.def else {
        return;
    };
    let mut all = Vec::new();
    for (arm, _) in arm_list {
        resolve(trace, through, *arm);
        if let Some(Some(reached)) = through.get(arm.0 as usize) {
            all.extend_from_slice(reached);
        }
    }
    all.sort_unstable();
    all.dedup();
    if !all.is_empty() {
        through[at] = Some(all);
    }
}

fn arms(through: &[Option<Vec<ValueId>>], value: ValueId) -> &[ValueId] {
    match through.get(value.0 as usize) {
        Some(Some(reached)) => reached,
        _ => &[],
    }
}

#[cfg(test)]
fn meets<T: Ord>(a: &[T], b: &[T]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            core::cmp::Ordering::Less => i += 1,
            core::cmp::Ordering::Greater => j += 1,
            core::cmp::Ordering::Equal => return true,
        }
    }
    false
}

struct Ordered {
    after: Vec<Vec<u64>>,
}

impl Ordered {
    fn path(&self, a: usize, b: usize) -> bool {
        a < b && self.after[a][b / 64] & (1 << (b % 64)) != 0
    }
}

fn closure(regions: &[Region], touches: &Touches) -> Ordered {
    use std::collections::HashMap;

    let n = regions.len();
    let words = n.div_ceil(64);
    let mut after: Vec<Vec<u64>> = vec![vec![0u64; words]; n];
    if n < 2 {
        return Ordered { after };
    }

    let mut readers: HashMap<ValueId, Vec<usize>> = HashMap::new();
    let mut writers: HashMap<ValueId, Vec<usize>> = HashMap::new();
    let mut row_users: HashMap<u32, Vec<usize>> = HashMap::new();
    for r in 0..n {
        for &v in &touches.reads[r] {
            readers.entry(v).or_default().push(r);
        }
        for &v in &touches.writes[r] {
            writers.entry(v).or_default().push(r);
        }
        for &row in &touches.rows[r] {
            row_users.entry(row).or_default().push(r);
        }
    }

    let mut next_barrier: Vec<Option<usize>> = vec![None; n];
    let mut next_exclusive: Vec<Option<usize>> = vec![None; n];
    let mut seen_barrier: Option<usize> = None;
    let mut seen_exclusive: Option<usize> = None;
    for r in (0..n).rev() {
        next_barrier[r] = seen_barrier;
        next_exclusive[r] = seen_exclusive;
        if touches.barrier[r] {
            seen_barrier = Some(r);
        }
        if touches.exclusive[r] {
            seen_exclusive = Some(r);
        }
    }

    let mut out: Vec<usize> = Vec::new();
    for a in (0..n).rev() {
        if touches.barrier[a] {
            // A barrier reaches every later region `(a + 1)..n`.
            let start = a + 1;
            if start < n {
                let first_w = start / 64;
                let last_w = (n - 1) / 64;
                let start_mask = !0u64 << (start % 64);
                let end_bits = n % 64;
                let end_mask = if end_bits == 0 {
                    !0u64
                } else {
                    (1u64 << end_bits) - 1
                };
                if first_w == last_w {
                    after[a][first_w] = start_mask & end_mask;
                } else {
                    after[a][first_w] = start_mask;
                    after[a][(first_w + 1)..last_w].fill(!0u64);
                    after[a][last_w] = end_mask;
                }
            }
            continue;
        }

        out.clear();
        if let Some(b) = next_barrier[a] {
            out.push(b);
        }
        if touches.exclusive[a]
            && let Some(b) = next_exclusive[a]
        {
            out.push(b);
        }
        for &v in &touches.writes[a] {
            if let Some(list) = readers.get(&v) {
                let pos = list.partition_point(|&r| r <= a);
                out.extend_from_slice(&list[pos..]);
            }
            if let Some(list) = writers.get(&v) {
                let pos = list.partition_point(|&r| r <= a);
                if let Some(&b) = list.get(pos) {
                    out.push(b);
                }
            }
        }
        for &v in &touches.reads[a] {
            if let Some(list) = writers.get(&v) {
                let pos = list.partition_point(|&r| r <= a);
                if let Some(&b) = list.get(pos) {
                    out.push(b);
                }
            }
        }
        for &row in &touches.rows[a] {
            if let Some(list) = row_users.get(&row) {
                let pos = list.partition_point(|&r| r <= a);
                for &b in &list[pos..] {
                    if !regions[a].mask.disjoint(&regions[b].mask) {
                        out.push(b);
                    }
                }
            }
        }

        out.sort_unstable();
        out.dedup();
        for &b in &out {
            if after[a][b / 64] & (1u64 << (b % 64)) != 0 {
                continue;
            }
            after[a][b / 64] |= 1u64 << (b % 64);
            let (head, tail) = after.split_at_mut(b);
            for (word, reached) in head[a].iter_mut().zip(&tail[0]) {
                *word |= *reached;
            }
        }
    }
    Ordered { after }
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem_ir::ClassSet;

    fn closure_reference(regions: &[Region], touches: &Touches) -> Ordered {
        let n = regions.len();
        let words = n.div_ceil(64);
        let mut after: Vec<Vec<u64>> = vec![vec![0u64; words]; n];
        for a in (0..n).rev() {
            for b in a + 1..n {
                if !touches.edge(regions, a, b) {
                    continue;
                }
                after[a][b / 64] |= 1 << (b % 64);
                let (head, tail) = after.split_at_mut(b);
                for (word, reached) in head[a].iter_mut().zip(&tail[0]) {
                    *word |= *reached;
                }
            }
        }
        Ordered { after }
    }

    #[test]
    fn fast_closure_matches_reference_bitwise() {
        let n = 135;
        let mut regions = Vec::with_capacity(n);
        let mut touches = Touches {
            reads: Vec::with_capacity(n),
            writes: Vec::with_capacity(n),
            rows: Vec::with_capacity(n),
            barrier: Vec::with_capacity(n),
            exclusive: Vec::with_capacity(n),
        };
        for i in 0..n {
            let mut mask = ClassSet::default();
            mask.insert(i % 4);
            if i % 7 == 0 {
                mask.insert((i + 1) % 4);
            }
            regions.push(Region {
                nodes: (i as u32)..(i as u32 + 1),
                mask,
                phase: Phase::Capture,
                axis: None,
                lowering: Lowering::AlwaysLaunch,
                stream: 0,
                wait: Vec::new(),
                open: None,
                close: None,
                collective: false,
                ep_collective: false,
                eager_only: false,
            });
            let mut r = Vec::new();
            let mut w = Vec::new();
            let mut rows = Vec::new();
            if i > 0 {
                r.push(ValueId((i * 7 % 23) as u32));
            }
            if i % 3 == 0 {
                w.push(ValueId((i * 5 % 23) as u32));
            }
            if i % 5 == 0 {
                rows.push((i / 5 % 4) as u32);
            }
            r.sort_unstable();
            r.dedup();
            w.sort_unstable();
            w.dedup();
            rows.sort_unstable();
            rows.dedup();
            touches.reads.push(r);
            touches.writes.push(w);
            touches.rows.push(rows);
            touches.barrier.push(i == 42 || i == 110);
            touches.exclusive.push(i % 11 == 3);
        }

        let fast = closure(&regions, &touches);
        let naive = closure_reference(&regions, &touches);
        assert_eq!(fast.after, naive.after);
    }
}
