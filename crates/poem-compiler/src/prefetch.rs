use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use poem_ir::{Def, Linear, Operands, Operation, Platform, Trace, ValueId};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reads {
    pub param: usize,
    pub span: Range<u32>,
    pub reads: u32,
}

impl Reads {
    #[must_use]
    pub const fn unread(&self) -> bool {
        self.reads == 0
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Schedule {
    reads: Vec<Reads>,
}

impl Schedule {
    #[must_use]
    pub fn of(trace: &Trace) -> Schedule {
        let mut span: Vec<Option<Range<u32>>> = vec![None; trace.params.len()];
        let mut reads: Vec<u32> = vec![0; trace.params.len()];
        let mut inputs: Vec<ValueId> = Vec::new();
        for (at, node) in trace.nodes.iter().enumerate() {
            let at = u32::try_from(at).unwrap_or(u32::MAX);
            inputs.clear();
            node.op.inputs(&mut inputs);
            for id in &inputs {
                let Some(param) = weight_of(trace, *id) else {
                    continue;
                };
                reads[param] += 1;
                span[param] = Some(match span[param].clone() {
                    None => at..at + 1,
                    Some(had) => had.start.min(at)..had.end.max(at + 1),
                });
            }
        }
        let mut rows: Vec<Reads> = (0..trace.params.len())
            .map(|param| Reads {
                param,
                span: span[param].clone().unwrap_or(0..0),
                reads: reads[param],
            })
            .collect();
        rows.sort_by_key(|row| (row.unread(), row.span.start, row.param));
        Schedule { reads: rows }
    }

    #[must_use]
    pub fn order(&self) -> Vec<usize> {
        self.reads.iter().map(|row| row.param).collect()
    }
}

fn weight_of(trace: &Trace, id: ValueId) -> Option<usize> {
    match trace.values.get(id.0 as usize).map(|decl| &decl.def) {
        Some(Def::Weight(w)) => Some(*w as usize),
        _ => None,
    }
}

/// The plane order an import writes into a serving `.zt` file for `platform`:
/// on CUDA/ROCm, dense planes in first-read schedule order followed by packed
/// routed expert bank groups and dense routed expert banks (`None` on other
/// platforms, which lay out planes in trace order).
#[must_use]
pub fn serving_sequence(trace: &Trace, platform: Platform) -> Option<Vec<String>> {
    if platform != Platform::Cuda {
        return None;
    }
    const ALIGN: u64 = 256;
    let at: BTreeMap<&str, usize> = trace
        .params
        .iter()
        .enumerate()
        .map(|(idx, param)| (param.name.as_str(), idx))
        .collect();
    let mut pairings: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (codes, param) in trace.params.iter().enumerate() {
        let mut companions = Vec::new();
        if let Some(&scales) = at.get(poem::scales_name(&param.name).as_str()) {
            companions.push(scales);
        }
        if let Some(&biases) = at.get(poem::biases_name(&param.name).as_str()) {
            companions.push(biases);
        }
        if !companions.is_empty() {
            pairings.insert(codes, companions);
        }
    }

    let bytes: Vec<u64> = trace
        .params
        .iter()
        .map(crate::chunk::weights::plane_bytes)
        .collect();
    let mut seen: BTreeSet<usize> = BTreeSet::new();
    let mut banks: Vec<usize> = Vec::new();
    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut arity: Option<u32> = None;

    for node in &trace.nodes {
        let Operation::Linear(op) = &node.op else {
            continue;
        };
        let (bank, dense) = match op {
            Linear::IndexedMatmul {
                bank,
                bias: None,
                quantized: false,
                quant: None,
                ..
            } => (*bank, true),
            Linear::IndexedMatmul {
                bank,
                bias: Some(_),
                quantized: false,
                quant: None,
                ..
            }
            | Linear::IndexedMatmul {
                bank,
                bias: None,
                quantized: true,
                quant: None,
                ..
            }
            | Linear::IndexedMatmul {
                bank,
                bias: None,
                quantized: true,
                quant: Some(_),
                ..
            } => (*bank, false),
            _ => continue,
        };
        if matches!(
            trace.values.get(bank.0 as usize).map(|decl| &decl.def),
            Some(Def::Bank(_))
        ) {
            continue;
        }
        let param_idx = weight_of(trace, bank)?;
        if !seen.insert(param_idx) {
            continue;
        }
        let param = &trace.params[param_idx];
        let experts = u32::try_from(param.shape.first().copied().unwrap_or(0)).unwrap_or(0);
        if experts == 0 || param.shape.len() < 2 {
            return None;
        }
        match arity {
            None => arity = Some(experts),
            Some(first) if first != experts => return None,
            Some(_) => {}
        }
        if dense {
            let plane = bytes[param_idx];
            if plane == 0 || !plane.is_multiple_of(u64::from(experts)) {
                return None;
            }
            banks.push(param_idx);
            continue;
        }
        let companions = pairings.get(&param_idx)?;
        let mut all: Vec<usize> = std::iter::once(param_idx)
            .chain(companions.iter().copied())
            .collect();
        all.sort_unstable();
        all.dedup();
        let total: u64 = all
            .iter()
            .map(|&idx| bytes[idx].next_multiple_of(ALIGN))
            .sum();
        if total == 0 {
            return None;
        }
        groups.push((param_idx, all));
    }

    banks.sort_unstable();
    groups.sort_by_key(|(param_idx, _)| *param_idx);
    let packed: Vec<usize> = groups.into_iter().flat_map(|(_, all)| all).collect();

    let routed: BTreeSet<usize> = banks
        .iter()
        .copied()
        .chain(packed.iter().copied())
        .collect();
    let rank: BTreeMap<usize, usize> = Schedule::of(trace)
        .order()
        .into_iter()
        .enumerate()
        .map(|(pos, param)| (param, pos))
        .collect();
    let mut dense: Vec<usize> = (0..trace.params.len())
        .filter(|idx| !routed.contains(idx))
        .collect();
    dense.sort_by_key(|idx| (rank.get(idx).copied().unwrap_or(usize::MAX), *idx));
    Some(
        dense
            .into_iter()
            .chain(packed)
            .chain(banks)
            .filter_map(|idx| trace.params.get(idx))
            .map(|param| param.name.clone())
            .collect(),
    )
}
