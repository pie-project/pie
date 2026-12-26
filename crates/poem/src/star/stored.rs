//! What an import to a target stores each weight at. By the op reading it: a
//! product's weight inside a repeated stack (`layers.#.…`), and a routed
//! expert's, at the target; a table's rows, a head's logits, a router's
//! scores, a weight that stands once and an optional part (a tower, a codec)
//! at the dtype it is computed in. A drafter is of the trunk. A family's
//! importer states what departs from it, by path:
//!
//! ```python
//! def precisions(target, m):
//!     return {"embed": target, "layers.*.mlp.router": at_least_8_bits(target)}
//! ```
//!
//! The later of two that match holds. `*` is any run of a name's letters,
//! `**` any names, none among them; an expert is reached by its own name
//! alone, never by a closing `**`.

use std::collections::{BTreeMap, BTreeSet};

use poem_ir::{Def, Gather, Linear, Operands, Operation, Trace};

use crate::Dtype;

/// How far a product's scores may pass through elementwise ops, gathers and
/// merges before the route that reads them.
const REACH: usize = 6;

/// The weights of `trace` that a table's gather, a head, a router or any op
/// but a product reads, by name.
pub(crate) fn read_otherwise(trace: &Trace) -> BTreeSet<String> {
    let weight = |v: poem_ir::ValueId| match trace.values[v.0 as usize].def {
        Def::Weight(at) => Some(at as usize),
        _ => None,
    };
    let routed = routed(trace);
    let mut others = BTreeSet::new();
    let mut ins = Vec::new();
    for node in &trace.nodes {
        ins.clear();
        node.op.inputs(&mut ins);
        let multiplies = match &node.op {
            Operation::Linear(Linear::Matmul { y, logits, .. }) => {
                !logits && !routed.contains(&y.0)
            }
            op => op.name().contains("matmul") || op.name().contains("mla_absorb"),
        };
        if !multiplies {
            others.extend(ins.iter().filter_map(|&v| weight(v)));
        }
    }
    others
        .into_iter()
        .map(|at: usize| trace.params[at].name.clone())
        .collect()
}

/// The values of `trace` a route scores its experts by.
fn routed(trace: &Trace) -> BTreeSet<u32> {
    let mut scores = BTreeSet::new();
    let mut made: BTreeMap<u32, usize> = BTreeMap::new();
    let mut vs = Vec::new();
    for (at, node) in trace.nodes.iter().enumerate() {
        vs.clear();
        node.op.outputs(&mut vs);
        made.extend(vs.iter().map(|v| (v.0, at)));
    }
    let mut next: BTreeSet<u32> = BTreeSet::new();
    for node in &trace.nodes {
        if let Operation::Linear(Linear::MoeRoute { logits, .. }) = &node.op {
            next.insert(logits.0);
        }
    }
    for _ in 0..REACH {
        let mut before = BTreeSet::new();
        for v in std::mem::take(&mut next) {
            if !scores.insert(v) {
                continue;
            }
            if let Def::Merge(arms) = &trace.values[v as usize].def {
                before.extend(arms.iter().map(|(arm, _)| arm.0));
            }
            if let Some(&at) = made.get(&v)
                && matches!(
                    trace.nodes[at].op,
                    Operation::Elemwise(_) | Operation::Gather(_)
                )
                && !matches!(trace.nodes[at].op, Operation::Gather(Gather::Embed { .. }))
            {
                vs.clear();
                trace.nodes[at].op.inputs(&mut vs);
                before.extend(vs.iter().map(|v| v.0));
            }
        }
        next = before;
    }
    scores
}

/// Whether the weight at `path` lies in a repeated stack.
pub(crate) fn repeated(path: &str) -> bool {
    path.split('.').any(|name| name.parse::<u32>().is_ok())
}

/// The departures an importer states, in its order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Stored(pub(crate) Vec<(String, Option<Dtype>)>);

impl Stored {
    /// What is stated of the weight at `path`, a routed expert's where
    /// `expert`: `None` where nothing is, `Some(None)` where it is stored as
    /// its release stores it.
    pub(crate) fn of(&self, path: &str, expert: bool) -> Option<Option<Dtype>> {
        (self.0.iter().rev())
            .find(|(pattern, _)| !(expert && pattern.ends_with("**")) && matches(pattern, path))
            .map(|(_, dtype)| *dtype)
    }
}

/// Whether `pattern` names the weight at `path`.
pub(crate) fn matches(pattern: &str, path: &str) -> bool {
    fn names(pattern: &[&str], path: &[&str]) -> bool {
        match (pattern.split_first(), path.split_first()) {
            (None, None) => true,
            (Some((&"**", rest)), _) => {
                names(rest, path) || path.split_first().is_some_and(|(_, p)| names(pattern, p))
            }
            (Some((p, rest)), Some((n, path))) => {
                name(p.as_bytes(), n.as_bytes()) && names(rest, path)
            }
            _ => false,
        }
    }
    fn name(pattern: &[u8], text: &[u8]) -> bool {
        match (pattern.split_first(), text.split_first()) {
            (None, None) => true,
            (Some((b'*', rest)), _) => {
                name(rest, text) || text.split_first().is_some_and(|(_, t)| name(pattern, t))
            }
            (Some((p, rest)), Some((t, text))) => p == t && name(rest, text),
            _ => false,
        }
    }
    let pattern: Vec<&str> = pattern.split('.').collect();
    let path: Vec<&str> = path.split('.').collect();
    names(&pattern, &path)
}

#[cfg(test)]
mod tests {
    use super::{Stored, matches};
    use crate::Dtype;

    #[test]
    fn a_pattern_names_weights_by_their_path() {
        assert!(matches("tower.**", "tower.blocks.3.fc1.w"));
        assert!(matches("layers.*.*_norm.**", "layers.12.attn_norm.gate_up"));
        assert!(!matches("layers.*.router", "layers.1.mlp.router"));
        assert!(!matches("embed", "te.embed"));
        let stored = Stored(vec![
            ("layers.**".into(), None),
            ("layers.*.mlp.up".into(), Some(Dtype::Mxfp4)),
        ]);
        assert_eq!(stored.of("layers.0.mlp.up", true), Some(Some(Dtype::Mxfp4)));
        assert_eq!(stored.of("layers.0.mlp.down", true), None);
        assert_eq!(stored.of("layers.0.mlp.down", false), Some(None));
    }
}
