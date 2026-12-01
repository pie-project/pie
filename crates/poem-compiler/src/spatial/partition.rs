//! Graph-based partitioning of a flat [`Trace`] into repeating block stages
//! (`Entry / Block { stack, index } / Between / Exit`) using dataflow alone —
//! no manual `fold_layers` or `node.layer` tags required.
//!
//! Each residual block in a Transformer, SSM, MoE, or Diffusion Transformer is
//! anchored by a sequence mixer (`Attn::*` or `Ssm::{GatedDelta, Kda, Mamba2}`)
//! whose residual skip-add combines a descendant of the mixer with a skip
//! tensor that is also an ancestor of the mixer. Walking backward to the skip
//! producers and forward along the block's residual-add chain recovers exact
//! `[start, end]` node spans and stack boundaries purely from the IR DAG.

use std::collections::HashSet;

use poem_ir::{Attn, BinaryOp, Def, Elemwise, Guard, Operands, Operation, Ssm, Trace, ValueId};

/// A repeating block discovered from the trace's dataflow graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockId {
    /// Contiguous stack index (`0, 1, ...`), incremented when a `Between` stage
    /// or stream-guard layout change separates two runs of blocks.
    pub stack: u32,
    /// Block index within `stack` (`0, 1, ...`), used to normalize parameter
    /// names across isomorphic blocks.
    pub index: u32,
    /// Flat sequential block ordinal across all stacks (`0, 1, ...`).
    pub ordinal: u32,
}

/// Whether `op` is a sequence mixer that anchors a repeating block.
#[must_use]
pub fn is_mixer(op: &Operation) -> bool {
    matches!(
        op,
        Operation::Attn(
            Attn::Paged { .. }
                | Attn::Dense { .. }
                | Attn::PagedReadout { .. }
                | Attn::Ragged { .. }
                | Attn::MlaDecode { .. }
                | Attn::MlaPrefill { .. },
        ) | Operation::Ssm(Ssm::GatedDelta { .. } | Ssm::Kda { .. } | Ssm::Mamba2 { .. })
    )
}

/// If `v` is the aliased output of a skipped (`!running[n]`) op such as
/// `Linear::LoraCorrect`, unwrap it transparently to its aliased input.
fn resolve_alias(trace: &Trace, running: &[bool], mut v: ValueId) -> ValueId {
    let mut pairs = Vec::new();
    for _ in 0..8 {
        let Some(Def::Op(n)) = trace.values.get(v.0 as usize).map(|d| &d.def) else {
            break;
        };
        let idx = *n as usize;
        if running.get(idx).copied().unwrap_or(false) {
            break;
        }
        pairs.clear();
        trace.nodes[idx].op.aliases(&mut pairs);
        if let Some(src) = pairs.iter().find_map(|&(a, b)| {
            if a == v {
                Some(b)
            } else if b == v {
                Some(a)
            } else {
                None
            }
        }) {
            v = src;
        } else {
            break;
        }
    }
    v
}

/// Strip at most one widening `Elemwise::Cast` around `v` (such as the input
/// `bf16 -> f32` cast inside `residual_add`), never stripping an earlier
/// block's narrowing `f32 -> bf16` output cast.
fn strip_input_cast(trace: &Trace, running: &[bool], v: ValueId) -> ValueId {
    let v = resolve_alias(trace, running, v);
    let Some(Def::Op(n)) = trace.values.get(v.0 as usize).map(|d| &d.def) else {
        return v;
    };
    let idx = *n as usize;
    if running.get(idx).copied().unwrap_or(false)
        && let Some(Operation::Elemwise(Elemwise::Cast { x, y, .. })) =
            trace.nodes.get(idx).map(|node| &node.op)
        && matches!(
            trace.values.get(y.0 as usize).map(|d| &d.ty),
            Some(poem_ir::Ty::Tensor {
                dtype: poem_ir::Dtype::F32,
                ..
            })
        )
    {
        return resolve_alias(trace, running, *x);
    }
    v
}

/// Producer node indices of `v` (flattening active arms of `Def::Merge` and
/// skipped in-place alias ops).
fn producer_nodes(trace: &Trace, running: &[bool], v: ValueId, out: &mut Vec<usize>) {
    let mut stack = vec![v];
    let mut seen = HashSet::new();
    while let Some(cur) = stack.pop() {
        let cur = resolve_alias(trace, running, cur);
        if !seen.insert(cur) {
            continue;
        }
        match trace.values.get(cur.0 as usize).map(|d| &d.def) {
            Some(Def::Op(n)) => {
                let idx = *n as usize;
                if running.get(idx).copied().unwrap_or(false) {
                    out.push(idx);
                }
            }
            Some(Def::Merge(arms)) => {
                for &(arm, _) in arms {
                    stack.push(arm);
                }
            }
            _ => {}
        }
    }
}

/// All values that lie on a dataflow path feeding into node `target` (walking
/// backwards through `Def::Op`, `Def::Merge`, and skipped alias ops).
fn ancestors_of(trace: &Trace, running: &[bool], target: usize) -> HashSet<ValueId> {
    let mut visited_vals = HashSet::new();
    let mut visited_nodes = HashSet::new();
    let mut work = Vec::new();
    let mut ins = Vec::new();

    trace.nodes[target].op.inputs(&mut ins);
    for v in ins.drain(..) {
        work.push(v);
    }
    while let Some(v) = work.pop() {
        let v = resolve_alias(trace, running, v);
        if !visited_vals.insert(v) {
            continue;
        }
        match trace.values.get(v.0 as usize).map(|d| &d.def) {
            Some(Def::Op(n)) => {
                let idx = *n as usize;
                if running.get(idx).copied().unwrap_or(false) && visited_nodes.insert(idx) {
                    trace.nodes[idx].op.inputs(&mut ins);
                    for iv in ins.drain(..) {
                        work.push(iv);
                    }
                }
            }
            Some(Def::Merge(arms)) => {
                for &(arm, _) in arms {
                    work.push(arm);
                }
            }
            _ => {}
        }
    }
    visited_vals
}

/// If `z` is immediately cast at `add_node + 1` (or shortly after by a single
/// `Elemwise::Cast` reading `z`), return `(cast_out, cast_node)`; else `(z, add_node)`.
fn follow_post_add_cast(
    trace: &Trace,
    running: &[bool],
    add_node: usize,
    z: ValueId,
    limit: usize,
) -> (ValueId, usize) {
    let end = (add_node + 8).min(limit);
    for (i, node) in trace.nodes.iter().enumerate().take(end).skip(add_node + 1) {
        if !running[i] {
            continue;
        }
        if let Operation::Elemwise(Elemwise::Cast { x, y, .. }) = &node.op
            && resolve_alias(trace, running, *x) == z
        {
            return (*y, i);
        }
    }
    (z, add_node)
}

/// True if `v` (or any active `Def::Merge` arm / skipped alias of it) is in `set`.
fn value_in_set(trace: &Trace, running: &[bool], v: ValueId, set: &HashSet<ValueId>) -> bool {
    let v = resolve_alias(trace, running, v);
    if set.contains(&v) {
        return true;
    }
    if let Some(Def::Merge(arms)) = trace.values.get(v.0 as usize).map(|d| &d.def) {
        return arms.iter().any(|&(arm, _)| {
            let resolved = resolve_alias(trace, running, arm);
            let active = match trace.values.get(resolved.0 as usize).map(|d| &d.def) {
                Some(Def::Op(n)) => running.get(*n as usize).copied().unwrap_or(false),
                _ => true,
            };
            active && value_in_set(trace, running, resolved, set)
        });
    }
    false
}

/// Find the residual skip-add(s) immediately closing mixer `m` before `limit`.
/// Returns `(skip_values, post_add_values_and_nodes, add_guards)`.
fn mixer_skip_adds(
    trace: &Trace,
    running: &[bool],
    m: usize,
    limit: usize,
) -> (Vec<ValueId>, Vec<(ValueId, usize)>, Vec<Guard>) {
    let ancestors = ancestors_of(trace, running, m);
    let mut after_m: HashSet<ValueId> = HashSet::new();
    let mut outs = Vec::new();
    trace.nodes[m].op.outputs(&mut outs);
    for v in outs.drain(..) {
        after_m.insert(v);
    }

    let mut skips = Vec::new();
    let mut post_adds = Vec::new();
    let mut guards: Vec<Guard> = Vec::new();
    let mut ins = Vec::new();

    for i in (m + 1)..limit {
        if !running[i] {
            continue;
        }
        let node = &trace.nodes[i];
        if let Operation::Elemwise(Elemwise::Binary {
            x,
            y,
            op: BinaryOp::Add,
            z,
        }) = &node.op
        {
            let x_from_m = value_in_set(trace, running, *x, &after_m);
            let y_from_m = value_in_set(trace, running, *y, &after_m);
            if x_from_m ^ y_from_m {
                let other = if x_from_m { *y } else { *x };
                let skip = strip_input_cast(trace, running, other);
                let is_weight = matches!(
                    trace.values.get(skip.0 as usize).map(|d| &d.def),
                    Some(Def::Weight(_))
                );
                if !is_weight
                    && !value_in_set(trace, running, skip, &after_m)
                    && value_in_set(trace, running, skip, &ancestors)
                {
                    skips.push(skip);
                    post_adds.push(follow_post_add_cast(trace, running, i, *z, limit));
                    if !guards.contains(&node.guard) {
                        guards.push(node.guard.clone());
                    }
                    // Do not propagate past the attention skip-add so subsequent
                    // MLP residual adds on the same stream are not matched here.
                    continue;
                }
            }
        }
        ins.clear();
        node.op.inputs(&mut ins);
        if ins
            .iter()
            .any(|&v| value_in_set(trace, running, v, &after_m))
        {
            outs.clear();
            node.op.outputs(&mut outs);
            for v in outs.drain(..) {
                after_m.insert(v);
            }
        }
    }
    (skips, post_adds, guards)
}

/// Walk a block's residual chain forward from its post-mixer skip-add output(s)
/// (`attn_outs`) up to `limit`, advancing across each subsequent residual `Add`
/// (MLP, MoE, PLE) on the same stream(s). Returns the last residual-add node
/// index (including its immediate post-add `Cast`).
fn walk_residual_tail(
    trace: &Trace,
    running: &[bool],
    attn_outs: &[(ValueId, usize)],
    limit: usize,
) -> usize {
    let mut best_end = attn_outs.iter().map(|&(_, n)| n).max().unwrap_or(0);
    let mut streams: Vec<ValueId> = attn_outs.iter().map(|&(v, _)| v).collect();
    let mut start = attn_outs.iter().map(|&(_, n)| n).min().unwrap_or(0) + 1;

    while start < limit {
        let mut next_start = None;
        for i in start..limit {
            if !running[i] {
                continue;
            }
            if let Operation::Elemwise(Elemwise::Binary {
                x,
                y,
                op: BinaryOp::Add,
                z,
            }) = &trace.nodes[i].op
            {
                let sx = strip_input_cast(trace, running, *x);
                let sy = strip_input_cast(trace, running, *y);
                let matched = streams
                    .iter()
                    .position(|&s| s == sx)
                    .map(|idx| (idx, sy))
                    .or_else(|| streams.iter().position(|&s| s == sy).map(|idx| (idx, sx)));
                if let Some((idx, branch)) = matched {
                    let branch_is_activation = matches!(
                        trace.values.get(branch.0 as usize).map(|d| &d.def),
                        Some(Def::Op(_) | Def::Merge(_))
                    );
                    if branch_is_activation {
                        let (out_v, out_n) = follow_post_add_cast(trace, running, i, *z, limit);
                        streams[idx] = out_v;
                        best_end = best_end.max(out_n);
                        next_start = Some(i + 1);
                        break;
                    }
                }
            }
        }
        let Some(next) = next_start else {
            break;
        };
        start = next;
    }
    best_end
}

/// Partition `trace` (restricted to active nodes `running`) into repeating
/// blocks purely from its dataflow graph.
///
/// Returns `blocks[at]`: `Some(BlockId)` if node `at` belongs to a repeating
/// block, or `None` if it lies in `Entry`, `Between`, `Exit`, or shared
/// cross-block setup (e.g., `embed`, `attn.plan`, `ple` relay, lane vectors).
#[must_use]
pub fn partition(trace: &Trace, running: &[bool]) -> Vec<Option<BlockId>> {
    let n = trace.nodes.len();
    let mut out = vec![None; n];

    // 1. Locate active sequence mixers in topological order.
    let mixers: Vec<usize> = (0..n)
        .filter(|&at| running.get(at).copied().unwrap_or(false) && is_mixer(&trace.nodes[at].op))
        .collect();
    if mixers.is_empty() {
        return out;
    }

    // 2. For each mixer, find its residual skip inputs and post-mixer outputs.
    struct RawBlock {
        first_mixer: usize,
        last_mixer: usize,
        skip_end: Option<usize>,
        attn_outs: Vec<(ValueId, usize)>,
        guards: Vec<Guard>,
        start: usize,
        end: usize,
        last_add: usize,
    }

    let mut blocks: Vec<RawBlock> = Vec::with_capacity(mixers.len());
    for (idx, &m) in mixers.iter().enumerate() {
        let limit = mixers.get(idx + 1).copied().unwrap_or(n);
        let (skips, attn_outs, guards) = mixer_skip_adds(trace, running, m, limit);
        if attn_outs.is_empty() {
            continue;
        }
        let mut prod = Vec::new();
        for &s in &skips {
            producer_nodes(trace, running, s, &mut prod);
        }
        let skip_end = prod.into_iter().max();

        // Merge mutually exclusive guarded mixers belonging to the same block
        // (same skip producer boundary).
        if let Some(prev) = blocks.last_mut()
            && prev.skip_end == skip_end
            && prev.skip_end.is_some()
        {
            prev.last_mixer = m;
            prev.attn_outs.extend(attn_outs);
            for g in guards {
                if !prev.guards.contains(&g) {
                    prev.guards.push(g);
                }
            }
            continue;
        }

        blocks.push(RawBlock {
            first_mixer: m,
            last_mixer: m,
            skip_end,
            attn_outs,
            guards,
            start: 0,
            end: 0,
            last_add: 0,
        });
    }
    if blocks.is_empty() {
        return out;
    }

    // 3. Determine exact `[start, end]` for every block.
    let nb = blocks.len();
    for k in 0..nb {
        let next_mixer = if k + 1 < nb {
            blocks[k + 1].first_mixer
        } else {
            n
        };
        let last_add = walk_residual_tail(trace, running, &blocks[k].attn_outs, next_mixer);
        blocks[k].last_add = last_add;
        blocks[k].end = last_add;
    }

    // For each block `k > 0`, if its `skip_end` lies between `blocks[k-1].last_add`
    // and `blocks[k].first_mixer`, check whether `skip_end` is just trailing ops of
    // block `k-1` (e.g., Gemma 4 `layer_scalar` multiply right after `Add_ple`) vs
    // an independent `Between` stage (e.g., `z_image` `x_embed` on a new stream).
    for k in 1..nb {
        let Some(se) = blocks[k].skip_end else {
            continue;
        };
        let prev_add = blocks[k - 1].last_add;
        if se > prev_add && se < blocks[k].first_mixer {
            // Check whether `se` depends directly on `prev_add` (trailing op on
            // block `k-1`'s residual stream, like `layer_scalar`).
            let anc = ancestors_of(trace, running, se);
            let mut prev_outs = Vec::new();
            trace.nodes[prev_add].op.outputs(&mut prev_outs);
            let follows_prev = prev_outs
                .iter()
                .any(|&v| value_in_set(trace, running, v, &anc));
            if follows_prev {
                blocks[k - 1].end = se;
            }
        }
    }

    // Mirror any post-add trailing ops (e.g. `layer_scalar` multiply) onto the
    // final block `nb - 1` (or the final block of a stack whose predecessor had
    // trailing ops after `last_add`).
    if nb >= 2 {
        let prev_tail: Vec<&'static str> = ((blocks[nb - 2].last_add + 1)..=blocks[nb - 2].end)
            .filter(|&i| running[i])
            .map(|i| trace.nodes[i].op.name())
            .collect();
        if !prev_tail.is_empty() {
            let cand_nodes: Vec<usize> = ((blocks[nb - 1].last_add + 1)..n)
                .filter(|&i| running[i])
                .take(prev_tail.len())
                .collect();
            let cand_ops: Vec<&'static str> = cand_nodes
                .iter()
                .map(|&i| trace.nodes[i].op.name())
                .collect();
            if cand_ops == prev_tail
                && let Some(&last_node) = cand_nodes.last()
            {
                blocks[nb - 1].end = last_node;
            }
        }
    } else if nb == 1 {
        // Single-block model: absorb an immediate scalar-weight multiply on the
        // residual output (e.g., `gemma4-e4b-mini-l1` `layer_scalar`) if present.
        let last_add = blocks[0].last_add;
        let mut add_outs = Vec::new();
        trace.nodes[last_add].op.outputs(&mut add_outs);
        if let Some(&res_v) = add_outs.first() {
            let limit = (last_add + 6).min(n);
            let mut cur = res_v;
            let mut best = last_add;
            for i in (last_add + 1)..limit {
                if !running[i] {
                    continue;
                }
                match &trace.nodes[i].op {
                    Operation::Elemwise(Elemwise::Cast { x, y, .. }) if *x == cur => {
                        cur = *y;
                    }
                    Operation::Elemwise(Elemwise::Binary {
                        x,
                        y,
                        op: BinaryOp::Mul,
                        z,
                    }) if *x == cur || *y == cur => {
                        let other = if *x == cur { *y } else { *x };
                        let other_base = strip_input_cast(trace, running, other);
                        let is_scalar_weight = matches!(
                            trace.values.get(other_base.0 as usize).map(|d| &d.def),
                            Some(Def::Weight(p))
                                if trace.params[*p as usize].shape.iter().product::<u64>() == 1
                        );
                        if is_scalar_weight {
                            let (out_v, out_n) = follow_post_add_cast(trace, running, i, *z, limit);
                            cur = out_v;
                            best = out_n;
                        }
                    }
                    _ => {}
                }
            }
            blocks[0].end = best;
        }
    }

    // 4. Collect direct consumers of every node so shared cross-block setup
    //    DAGs (e.g., `attn.plan`, `rope_scaling`, Gemma4 `ple` relay, Flux2
    //    `temb`) are recognized and kept outside individual blocks.
    let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut ins = Vec::new();
    let mut prod = Vec::new();
    for (at, node) in trace.nodes.iter().enumerate() {
        if !running[at] {
            continue;
        }
        ins.clear();
        node.op.inputs(&mut ins);
        for &v in &ins {
            prod.clear();
            producer_nodes(trace, running, v, &mut prod);
            for p in prod.drain(..) {
                consumers[p].push(at);
            }
        }
    }

    // Mark nodes in `floor..first_m` that belong to a shared cross-block setup
    // DAG: any node with a direct consumer past `end_k`, or whose direct
    // consumers are all themselves shared setup nodes.
    let mut shared_before: Vec<Vec<bool>> = Vec::with_capacity(nb);
    for k in 0..nb {
        let floor = blocks[k].skip_end.map_or(0, |s| s + 1);
        let floor = if k > 0 {
            floor.max(blocks[k - 1].end + 1)
        } else {
            floor
        };
        let end_k = blocks[k].end;
        let first_m = blocks[k].first_mixer;
        let mut shared = vec![false; first_m.saturating_sub(floor)];
        for at in (floor..first_m).rev() {
            if !running[at] {
                continue;
            }
            let is_plan = matches!(
                trace.nodes[at].op,
                Operation::Attn(Attn::Plan { .. } | Attn::MlaPlan { .. })
            );
            let direct_past = consumers[at].iter().any(|&c| c > end_k);
            let all_shared = !consumers[at].is_empty()
                && consumers[at]
                    .iter()
                    .all(|&c| c > end_k || (c >= floor && c < first_m && shared[c - floor]));
            if is_plan || direct_past || all_shared {
                shared[at - floor] = true;
            }
        }
        let mut start = first_m;
        for at in floor..first_m {
            if running[at] && !shared[at - floor] {
                start = at;
                break;
            }
        }
        blocks[k].start = start;
        shared_before.push(shared);
    }

    // 5. Assign `(stack, index, ordinal)` to each block and tag every node in
    //    `start..=end` (excluding shared cross-block setup nodes).
    let mut stack = 0u32;
    let mut index = 0u32;
    for (k, blk) in blocks.iter().enumerate() {
        let floor = blk.skip_end.map_or(0, |s| s + 1);
        let floor = if k > 0 {
            floor.max(blocks[k - 1].end + 1)
        } else {
            floor
        };
        if k > 0 {
            let prev = &blocks[k - 1];
            let has_between_row_op = ((prev.end + 1)..blk.start).any(|at| {
                running[at]
                    && !(at >= floor && at < blk.first_mixer && shared_before[k][at - floor])
                    && !matches!(
                        trace.nodes[at].op,
                        Operation::Attn(Attn::Plan { .. } | Attn::MlaPlan { .. })
                    )
            });
            let guard_changed = blk.guards.len() != prev.guards.len()
                || blk.guards.iter().any(|g| !prev.guards.contains(g));
            if has_between_row_op || guard_changed {
                stack += 1;
                index = 0;
            } else {
                index += 1;
            }
        }
        let bid = BlockId {
            stack,
            index,
            ordinal: k as u32,
        };
        for at in blk.start..=blk.end {
            if !running[at] {
                continue;
            }
            if at >= floor && at < blk.first_mixer && shared_before[k][at - floor] {
                continue;
            }
            out[at] = Some(bid);
        }
    }

    out
}

/// Locate the language model's token embedding node: the first active
/// unweighted `Gather::Embed` reading `RuntimeInput::Tokens`.
#[must_use]
pub fn token_embed(trace: &Trace, running: &[bool]) -> Option<usize> {
    trace
        .nodes
        .iter()
        .enumerate()
        .find(|(at, n)| {
            running.get(*at).copied().unwrap_or(false)
                && matches!(
                    n.op,
                    Operation::Gather(poem_ir::Gather::Embed {
                        ids,
                        weights: None,
                        ..
                    }) if matches!(
                        trace.values.get(ids.0 as usize).map(|d| &d.def),
                        Some(Def::Input(poem_ir::RuntimeInput::Tokens))
                    )
                )
        })
        .map(|(at, _)| at)
}

/// Partition only the language trunk starting at [`token_embed`] (ignoring any
/// multimodal encoder blocks such as a vision tower that precede token
/// embedding).
#[must_use]
pub fn partition_trunk(trace: &Trace, running: &[bool]) -> (Option<usize>, Vec<Option<BlockId>>) {
    let embed = token_embed(trace, running);
    let mut trunk_running = running.to_vec();
    if let Some(e) = embed {
        for flag in trunk_running.iter_mut().take(e) {
            *flag = false;
        }
    }
    (embed, partition(trace, &trunk_running))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_partition_recovers_blocks_across_architectures() {
        for (name, stream, expected_blocks, expected_stacks) in [
            ("llama31-8b-bf16-kv-bf16", false, 32u32, 1u32),
            ("qwen35-d0.8b-bf16-kv-bf16", false, 24u32, 1u32),
            ("gemma4-e2b-bf16-kv-bf16", false, 35u32, 1u32),
            ("flux2-mini-bf16-kv-bf16", true, 4u32, 2u32),
        ] {
            let t = crate::catalog::repository()
                .parse(name)
                .unwrap()
                .trace(poem_ir::Platform::Cerebras);
            let running: Vec<bool> = if stream {
                let cs = crate::spatial::layer::stream::classes(&t, "denoise", 64);
                (0..t.nodes.len())
                    .map(|i| cs.iter().any(|c| t.nodes[i].guard.holds(c.word)))
                    .collect()
            } else {
                t.nodes
                    .iter()
                    .map(|n| crate::spatial::layer::single_token(&t, &n.guard))
                    .collect()
            };
            let p = if stream {
                partition(&t, &running)
            } else {
                partition_trunk(&t, &running).1
            };
            let blocks = p
                .iter()
                .flatten()
                .map(|b| b.ordinal)
                .max()
                .map_or(0, |m| m + 1);
            let stacks = p
                .iter()
                .flatten()
                .map(|b| b.stack)
                .max()
                .map_or(0, |m| m + 1);
            assert_eq!(blocks, expected_blocks, "{name} block count");
            assert_eq!(stacks, expected_stacks, "{name} stack count");
        }
    }
}
