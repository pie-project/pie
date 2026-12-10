//! Where a program draws its token: the one op its logits reach that everything else it keeps
//! needs only through. The wafer answers that op, and the host never sees the logits.

use std::collections::{HashMap, HashSet};

use eta_compiler::codegen::launch::{LaunchOp, LaunchPackage, ValueOrigin};
use eta_ir::op::{Op, tags};

/// A program's draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Draw {
    /// The value holding each row's token.
    pub value: u32,
    /// The token is the argmax of the logits themselves (through reshapes).
    pub argmax: bool,
    /// The token is a Gumbel draw over every logit, its scale and rng state each read from a
    /// channel as it is (through reshapes): what the wafer's VM lane draws itself.
    pub garg: Option<Garg>,
}

/// A Gumbel draw's channels: its scale (one lane) and its rng state (key, counter).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Garg {
    pub scale: u32,
    pub state: u32,
}

/// What a stage's puts need, a value at `leaf` taken as given.
pub fn needed(
    puts: impl IntoIterator<Item = u32>,
    by_result: &HashMap<u32, &LaunchOp>,
    leaf: u32,
) -> HashSet<u32> {
    let mut seen = HashSet::new();
    let mut todo: Vec<u32> = puts.into_iter().collect();
    while let Some(v) = todo.pop() {
        if !seen.insert(v) || v == leaf {
            continue;
        }
        if let Some(op) = by_result.get(&v) {
            todo.extend(op.reads());
        }
    }
    seen
}

/// `package`'s draw over output `output`, where it has one: it reads the output once, the
/// logits reach one argmax, and what it puts needs them only through that.
#[must_use]
pub fn draw(package: &LaunchPackage, output: &str) -> Option<Draw> {
    let mut tainted = HashSet::new();
    for v in &package.values {
        if v.source == ValueOrigin::Output {
            if v.output.as_deref() != Some(output) {
                return None;
            }
            tainted.insert(v.id);
        }
    }
    if tainted.len() != 1 {
        return None;
    }
    let ops: Vec<&LaunchOp> = package.stages.iter().flat_map(|s| &s.ops).collect();
    let by_result: HashMap<u32, &LaunchOp> = ops.iter().map(|o| (o.result_id, *o)).collect();
    let mut draws = Vec::new();
    for op in &ops {
        if op.reads().any(|r| tainted.contains(&r)) {
            if matches!(op.tag, tags::REDUCE_ARGMAX | tags::GUMBEL_ARGMAX) {
                draws.push(*op);
            } else {
                tainted.insert(op.result_id);
            }
        }
    }
    let [op] = draws[..] else { return None };
    let puts = package
        .stages
        .iter()
        .flat_map(|s| s.puts.iter().map(|p| p.value));
    if needed(puts, &by_result, op.result_id)
        .iter()
        .any(|v| tainted.contains(v))
    {
        return None;
    }
    // a value through reshapes: the value it reshapes, where no op makes it
    let root = |mut v: u32| loop {
        match by_result.get(&v) {
            Some(o) if o.tag == tags::RESHAPE => v = o.reads().next()?,
            Some(_) => return None,
            None => return package.values.get(v as usize),
        }
    };
    let is = |v: u32, origin: ValueOrigin| root(v).filter(|x| x.source == origin);
    let read = |v: u32| {
        root(v)
            .filter(|x| {
                matches!(
                    x.source,
                    ValueOrigin::ChannelRead | ValueOrigin::ChannelTake
                )
            })
            .map(|x| x.channel)
    };
    let garg = match op.to_op() {
        Some(Op::GumbelArgmax {
            logits,
            keep,
            scale,
            state,
        }) if is(logits, ValueOrigin::Output).is_some()
            && is(keep, ValueOrigin::Const).is_some_and(|k| k.literal_bits == 1) =>
        {
            read(scale)
                .zip(read(state))
                .map(|(scale, state)| Garg { scale, state })
        }
        _ => None,
    };
    let argmax = op.tag == tags::REDUCE_ARGMAX
        && op
            .reads()
            .next()
            .is_some_and(|v| is(v, ValueOrigin::Output).is_some());
    Some(Draw {
        value: op.result_id,
        argmax,
        garg,
    })
}
