//! Two regions a fire may run at once, on two streams neither orders before
//! the other (stream order and the waits on each other's events,
//! transitively), share no arena bytes: every value one of them touches
//! lies apart from every value the other does, in the arena a forked fire
//! lays, but for values live in classes no fire holds together. And a
//! region reading a value another stream makes runs after it.
//! Over every program at a bucket the side streams fork at.

use poem_compiler::arena::Placement;
use poem_compiler::{Budget, Budgets, CompiledModel, DeviceProfile, VoxelLadder, compile_axes};
use poem_ir::{Dtype, Operands, Platform, Trace, ValueId};

fn forking() -> DeviceProfile {
    DeviceProfile {
        dag_streams: true,
        dag_streams_until: 256,
        branches: true,
        ..DeviceProfile::default()
    }
}

/// Each region's regions run before it starts, as bits: the one before it
/// on its stream, and every region whose open or close event it waits on,
/// with theirs.
fn ordered(compiled: &CompiledModel) -> Vec<Vec<u64>> {
    let regions = &compiled.regions;
    let words = regions.len().div_ceil(64);
    let mut recorded: std::collections::HashMap<u32, (usize, bool)> = Default::default();
    for (at, region) in regions.iter().enumerate() {
        if let Some(event) = region.open {
            recorded.insert(event.0, (at, false));
        }
        if let Some(event) = region.close {
            recorded.insert(event.0, (at, true));
        }
    }
    let mut before: Vec<Vec<u64>> = Vec::with_capacity(regions.len());
    let mut last: std::collections::HashMap<u32, usize> = Default::default();
    for (at, region) in regions.iter().enumerate() {
        let mut set = vec![0u64; words];
        let add = |set: &mut Vec<u64>, from: usize, whole: bool, before: &[Vec<u64>]| {
            if whole {
                set[from / 64] |= 1 << (from % 64);
            }
            for (word, other) in set.iter_mut().zip(&before[from]) {
                *word |= *other;
            }
        };
        if let Some(&previous) = last.get(&region.stream) {
            add(&mut set, previous, true, &before);
        }
        for event in &region.wait {
            if let Some(&(from, closed)) = recorded.get(&event.0)
                && from < at
            {
                add(&mut set, from, closed, &before);
            }
        }
        before.push(set);
        last.insert(region.stream, at);
    }
    before
}

/// What `trace` breaks at `compiled`'s side-by-side regions: bytes two of
/// them share, and reads of another stream's value made after the read.
fn hazards(trace: &Trace, compiled: &CompiledModel) -> Vec<String> {
    let regions = &compiled.regions;
    let before = ordered(compiled);
    let runs_before = |a: usize, b: usize| before[b][a / 64] >> (a % 64) & 1 == 1;
    let arena = compiled.arena_forked.as_ref().unwrap_or(&compiled.arena);
    // (a value and the values it views share their bytes by design)
    let mut root: Vec<usize> = (0..trace.values.len()).collect();
    fn find(root: &mut [usize], at: usize) -> usize {
        let mut at = at;
        while root[at] != at {
            root[at] = root[root[at]];
            at = root[at];
        }
        at
    }
    for node in &trace.nodes {
        let mut aliases = Vec::new();
        node.op.aliases(&mut aliases);
        for (a, b) in aliases {
            let (a, b) = (find(&mut root, a.0 as usize), find(&mut root, b.0 as usize));
            root[a] = b;
        }
    }
    let mut made_in = vec![None; trace.values.len()];
    let mut touched: Vec<Vec<(usize, u64, u64, usize)>> = Vec::with_capacity(regions.len());
    for (at, region) in regions.iter().enumerate() {
        let mut values: Vec<ValueId> = Vec::new();
        for node in region.nodes.clone() {
            let op = &trace.nodes[node as usize].op;
            let mut outs = Vec::new();
            op.outputs(&mut outs);
            for value in &outs {
                made_in[value.0 as usize] = Some(at);
            }
            op.inputs(&mut values);
            values.extend(outs);
        }
        values.sort();
        values.dedup();
        touched.push(
            values
                .into_iter()
                .filter_map(|value| match arena.placements.get(value.0 as usize) {
                    Some(Placement::Arena { offset, bytes, .. }) if *bytes > 0 => Some((
                        find(&mut root, value.0 as usize),
                        *offset,
                        offset + bytes,
                        value.0 as usize,
                    )),
                    _ => None,
                })
                .collect(),
        );
    }
    let mut found = Vec::new();
    for b in 0..regions.len() {
        for a in 0..b {
            if regions[a].stream == regions[b].stream || runs_before(a, b) || runs_before(b, a) {
                continue;
            }
            for &(x, from, to, value) in &touched[a] {
                // (values live in classes no fire holds together share
                // their bytes by design: co-tenants)
                let apart = |other: usize| {
                    let (here, there) = (&arena.live_in[value], &arena.live_in[other]);
                    !here.is_empty() && !there.is_empty() && here.disjoint(there)
                };
                if let Some(&(y, ..)) = touched[b]
                    .iter()
                    .find(|&&(y, at, end, other)| y != x && at < to && from < end && !apart(other))
                {
                    found.push(format!(
                        "regions {a} (stream {}) and {b} (stream {}) run side by side over \
                         the bytes of values {x} and {y}",
                        regions[a].stream, regions[b].stream
                    ));
                }
            }
        }
        for node in regions[b].nodes.clone() {
            let mut ins = Vec::new();
            trace.nodes[node as usize].op.inputs(&mut ins);
            for value in ins {
                if let Some(maker) = made_in[value.0 as usize]
                    && maker != b
                    && regions[maker].stream != regions[b].stream
                    && !runs_before(maker, b)
                {
                    found.push(format!(
                        "region {b} (stream {}) reads value {} before region {maker} \
                         (stream {}) has made it",
                        regions[b].stream, value.0, regions[maker].stream
                    ));
                }
            }
        }
    }
    found
}

#[test]
fn regions_side_by_side_share_no_bytes() {
    let formats = [(Dtype::Bf16, Dtype::Bf16)];
    let checked = poem_compiler::testing::sweep_over(
        poem_compiler::testing::targets(&formats),
        Platform::Cuda,
        |row, trace| {
            let mut budgets = Budgets::of(Budget::new(4, 64));
            if let Some(ladder) = VoxelLadder::of(&trace, Some(4096), None, 4) {
                budgets = budgets.with_voxels(ladder);
            }
            let compiled = compile_axes(&trace, &budgets, &forking())
                .map_err(|why| format!("{}: does not compile: {why}", row.name))?;
            let forked = compiled.regions.iter().any(|region| region.stream != 0);
            Ok((row.name.clone(), forked, hazards(&trace, &compiled)))
        },
    );
    let (checked, refused): (Vec<_>, Vec<_>) = checked.into_iter().partition(Result::is_ok);
    let refused: Vec<String> = refused.into_iter().filter_map(Result::err).collect();
    assert!(
        refused.is_empty(),
        "a program the sweep cannot compile is one it checks nothing of: {refused:#?}"
    );
    let checked: Vec<_> = checked.into_iter().filter_map(Result::ok).collect();
    assert!(
        checked.iter().filter(|(_, forked, _)| *forked).count() > 10,
        "few programs fork at this bucket, so the sweep checks little"
    );
    let failed: Vec<String> = checked
        .into_iter()
        .filter(|(_, _, found)| !found.is_empty())
        .map(|(name, _, found)| format!("{name}: {} ({} in all)", found[0], found.len()))
        .collect();
    assert!(failed.is_empty(), "{failed:#?}");
}
