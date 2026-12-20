//! Physical layout of joined `[gate | up]` weights: a gated unit's kernel
//! whose pattern states `gate_up_block` (`TensorReq::gate_up_block`) reads
//! its weight with the gate's and the up's rows interleaved in blocks of
//! that many rows, one contiguous run a tile, so its product is the plain
//! product's over the stored rows and only its epilogue pairs a gate column
//! with its up. The block is the kernel's to state (the rows one tile reads
//! of each half); this pass lays exactly the weights such a pattern is then
//! the realization of, on the platform whose catalog holds it, and
//! [`interleaved`] is what a load gathers the canonical artifact's rows
//! into, so the trace and the planes it reads agree.

use std::collections::{BTreeMap, BTreeSet};

use poem_ir::{Def, Operands, ParamLayout, RealizeGuard, Trace};

use crate::fuse::select::CompiledCatalog;

/// The params of `trace` [`interleave`] lays out over `tp` ranks, by name,
/// with the block each is laid in.
#[must_use]
pub fn interleaved(trace: &Trace, tp: u32) -> Vec<(String, u32)> {
    laid(trace, tp)
        .into_iter()
        .map(|(p, block)| (trace.params[p as usize].name.clone(), block))
        .collect()
}

/// `trace` over `tp` ranks with each joined `[gate | up]` weight its
/// platform's gated-unit kernel reads interleaved stored so.
#[must_use]
pub fn interleave(mut trace: Trace, tp: u32) -> Trace {
    for (p, block) in laid(&trace, tp) {
        trace.params[p as usize].layout = ParamLayout::GateUpBlocks { block };
    }
    trace
}

/// The first weight `trace` (annotated with the covers a load serves it by)
/// stores interleaved ([`ParamLayout::GateUpBlocks`]) and reads otherwise
/// than as the operand of a realization stating that order, by name, with
/// the node that reads it so: a load that would read its rows in the wrong
/// order.
#[must_use]
pub fn misread(trace: &Trace, catalog: &CompiledCatalog) -> Option<(String, u32)> {
    let wants = wants(catalog);
    let stored: BTreeSet<u32> = trace
        .params
        .iter()
        .enumerate()
        .filter(|(_, p)| matches!(p.layout, ParamLayout::GateUpBlocks { .. }))
        .map(|(p, _)| p as u32)
        .collect();
    let read = read_as_stated(trace, &wants, &stored);
    read.into_iter()
        .find_map(|(p, at)| at.map(|at| (trace.params[p as usize].name.clone(), at)))
}

/// `(symbol, slot, block)` of every pattern of `catalog` reading a weight
/// laid in blocks.
fn wants(catalog: &CompiledCatalog) -> Vec<(String, usize, u32)> {
    let mut wants: Vec<(String, usize, u32)> = Vec::new();
    for pattern in &catalog.patterns {
        let reqs = pattern
            .require
            .iter()
            .chain(pattern.alts.iter().flat_map(|alt| alt.require.iter()));
        for (slot, req) in reqs {
            let Some(block) = req.gate_up_block else {
                continue;
            };
            if let Some(at) = pattern.ins.iter().position(|name| name == slot) {
                let want = (pattern.symbol.clone(), at, block);
                if !wants.contains(&want) {
                    wants.push(want);
                }
            }
        }
    }
    wants
}

/// For each weight of `params` `trace` reads, `None` where every node
/// reading it is realized, whatever the load's rows, by a call in `wants`
/// taking it in the slot its pattern states the block for, else the first
/// node that reads it otherwise.
fn read_as_stated(
    trace: &Trace,
    wants: &[(String, usize, u32)],
    params: &BTreeSet<u32>,
) -> BTreeMap<u32, Option<u32>> {
    let owner = poem_ir::cover::cover_of_node(&trace.covers, trace.nodes.len());
    let mut read: BTreeMap<u32, Option<u32>> = BTreeMap::new();
    let mut ins = Vec::new();
    for (at, node) in trace.nodes.iter().enumerate() {
        ins.clear();
        node.op.inputs(&mut ins);
        for v in &ins {
            let Def::Weight(p) = trace.values[v.0 as usize].def else {
                continue;
            };
            if !params.contains(&p) {
                continue;
            }
            let ParamLayout::GateUpBlocks { block } = trace.params[p as usize].layout else {
                continue;
            };
            // The realization a load takes is the owning cover's first, and
            // only an unconditional one is taken at every row count.
            let stated = owner[at]
                .and_then(|cid| trace.covers[cid.0 as usize].candidates.first())
                .filter(|first| {
                    !first.may_decline && matches!(first.guard, RealizeGuard::Unconditional)
                })
                .and_then(|first| first.call.as_ref())
                .is_some_and(|call| {
                    wants.iter().any(|(symbol, slot, b)| {
                        *b == block
                            && call.symbol == *symbol
                            && call.ins.get(*slot).copied().flatten() == Some(*v)
                    })
                });
            let entry = read.entry(p).or_insert(None);
            if !stated && entry.is_none() {
                *entry = Some(at as u32);
            }
        }
    }
    read
}

/// `(param, block)`: each weight a pattern stating `gate_up_block` is the
/// realization of wherever the weight is read, once laid in that block.
/// None over more than one rank: one rank holds each weight whole, and a cut
/// one is read by its rank's rows.
fn laid(trace: &Trace, tp: u32) -> Vec<(u32, u32)> {
    if tp != 1 || crate::kernels::reference_floor_enabled() {
        return Vec::new();
    }
    let catalog = crate::kernels::load_catalog(trace.platform.backend());
    let wants = wants(&catalog);
    let blocks: BTreeSet<u32> = wants.iter().map(|(_, _, block)| *block).collect();
    let mut out: Vec<(u32, u32)> = Vec::new();
    for block in blocks {
        // Every two-axis plane whose halves the block cuts, tried laid: the
        // patterns' own requirements say which they take.
        let mut tried = trace.clone();
        tried.covers.clear();
        let mut trying = BTreeSet::new();
        for (p, param) in tried.params.iter_mut().enumerate() {
            let fits = param.layout == ParamLayout::Natural
                && param.experts.is_none()
                && matches!(param.shape[..], [rows, _] if rows % (2 * u64::from(block)) == 0)
                && !out.iter().any(|&(q, _)| q as usize == p);
            if fits {
                param.layout = ParamLayout::GateUpBlocks { block };
                trying.insert(p as u32);
            }
        }
        if trying.is_empty() {
            continue;
        }
        let annotated = crate::fuse::select::annotate_specs(tried, &catalog, &BTreeMap::new());
        let read = read_as_stated(&annotated, &wants, &trying);
        out.extend(
            read.into_iter()
                .filter(|(_, misread)| misread.is_none())
                .map(|(p, _)| (p, block)),
        );
    }
    out.sort_unstable();
    out
}
