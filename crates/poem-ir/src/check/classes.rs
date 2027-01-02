use std::collections::HashMap;
use std::fmt::{self, Display, Formatter};

use serde::{Deserialize, Serialize};

use crate::check::V;
use crate::ops::{Attn, Conv, Gather, Ssm};
use crate::{CacheRow, Def, Guard, Operands, Operation, Trace, ValueId};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Class {
    pub words: Vec<u64>,
    pub live: Vec<u32>,
}

impl Class {
    #[must_use]
    pub fn word(&self) -> u64 {
        self.words[0]
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ClassSet {
    words: Vec<u64>,
}

impl ClassSet {
    #[must_use]
    pub fn of(classes: impl IntoIterator<Item = usize>) -> ClassSet {
        let mut set = ClassSet::default();
        for class in classes {
            set.insert(class);
        }
        set
    }

    pub fn insert(&mut self, class: usize) {
        let (w, bit) = (class / 64, class % 64);
        if self.words.len() <= w {
            self.words.resize(w + 1, 0);
        }
        self.words[w] |= 1 << bit;
    }

    #[must_use]
    pub fn disjoint(&self, other: &ClassSet) -> bool {
        !self.iter().any(|class| other.contains(class))
    }

    #[must_use]
    pub fn contains(&self, class: usize) -> bool {
        self.words
            .get(class / 64)
            .is_some_and(|w| w & (1 << (class % 64)) != 0)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|w| *w == 0)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(w, &bits)| {
            (0..64)
                .filter(move |b| bits & (1 << b) != 0)
                .map(move |b| w * 64 + b)
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassTable {
    pub classes: Vec<Class>,
    pub node_mask: Vec<ClassSet>,
    pub merges: Vec<ValueId>,
    pub merge_arm: Vec<Vec<Option<u8>>>,
    pub mask: u64,
    pub dead: Vec<u32>,
}

impl ClassTable {
    #[must_use]
    pub fn arms_of(&self, merge: ValueId) -> Option<&[Option<u8>]> {
        let row = self.merges.binary_search(&merge).ok()?;
        Some(&self.merge_arm[row])
    }

    #[must_use]
    pub fn class_of(&self, word: u64) -> Option<usize> {
        self.classes.iter().position(|c| c.words.contains(&word))
    }
}

fn written_in_class(trace: &Trace, id: ValueId, word: u64) -> bool {
    let Some(Def::Merge(arms)) = trace.values.get(id.0 as usize).map(|decl| &decl.def) else {
        return true;
    };
    if arms.iter().any(|(_, cond)| cond.holds(word)) {
        return true;
    }
    let conds: Vec<Guard> = arms.iter().map(|(_, cond)| cond.clone()).collect();
    let common = Guard::implied(&conds);
    matches!(common, Guard::Always) || common.holds(word)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fault {
    Uncovered {
        merge: ValueId,
        word: u64,
    },
    Ambiguous {
        merge: ValueId,
        word: u64,
        arms: (u8, u8),
    },
    /// Node `reader` runs in a class where the op that makes `value` does not.
    Unmade {
        value: ValueId,
        reader: usize,
        word: u64,
    },
}

impl Fault {
    /// The value whose rows are at fault.
    #[must_use]
    pub fn value(&self) -> ValueId {
        match self {
            Fault::Uncovered { merge, .. } | Fault::Ambiguous { merge, .. } => *merge,
            Fault::Unmade { value, .. } => *value,
        }
    }

    #[must_use]
    pub fn word(&self) -> u64 {
        match self {
            Fault::Uncovered { word, .. }
            | Fault::Ambiguous { word, .. }
            | Fault::Unmade { word, .. } => *word,
        }
    }

    #[must_use]
    pub fn say(&self, trace: &Trace) -> String {
        let width = fact_width(trace).max(1);
        let word = format!("0b{:0width$b}", self.word());
        match self {
            Fault::Uncovered { merge, .. } => format!(
                "merge {} is demanded for fact word {word}, and no arm holds \
                 there — those rows are never written",
                V(*merge),
            ),
            Fault::Ambiguous { merge, arms, .. } => format!(
                "merge {}: arms {} and {} both hold for fact word {word} — two \
                 writers of one row range, and which one lands is a race",
                V(*merge),
                arms.0,
                arms.1,
            ),
            Fault::Unmade { value, reader, .. } => {
                let made = match trace.values[value.0 as usize].def {
                    Def::Op(node) => op_named(trace, node as usize),
                    _ => V(*value).to_string(),
                };
                format!(
                    "{} reads what {made} makes, and a lane of {} makes none: \
                     its rows are never written",
                    op_named(trace, *reader),
                    lane_named(trace, self.word()),
                )
            }
        }
    }
}

impl Display for Fault {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Fault::Uncovered { merge, word } => write!(
                f,
                "merge {} is demanded for fact word {word:#b}, and no arm holds \
                 there — those rows are never written",
                V(*merge),
            ),
            Fault::Ambiguous { merge, word, arms } => write!(
                f,
                "merge {}: arms {} and {} both hold for fact word {word:#b} — \
                 two writers of one row range, and which one lands is a race",
                V(*merge),
                arms.0,
                arms.1,
            ),
            Fault::Unmade {
                value,
                reader,
                word,
            } => write!(
                f,
                "node {reader} reads {} for fact word {word:#b}, where the op that \
                 makes it does not run — those rows are never written",
                V(*value),
            ),
        }
    }
}

impl std::error::Error for Fault {}

/// The op of `node` and the weights and caches it reads, by name.
fn op_named(trace: &Trace, node: usize) -> String {
    let op = &trace.nodes[node].op;
    let mut ins = Vec::new();
    op.inputs(&mut ins);
    let of: Vec<String> = (ins.iter())
        .filter_map(|id| match trace.values.get(id.0 as usize)?.def {
            Def::Weight(k) => Some(format!("`{}`", trace.params.get(k as usize)?.name)),
            Def::Cache(k) => match trace.caches.get(k as usize)? {
                CacheRow::Kv { name, .. } | CacheRow::State { name, .. } => {
                    Some(format!("`{name}`"))
                }
            },
            _ => None,
        })
        .collect();
    let of = if of.is_empty() {
        String::new()
    } else {
        format!(" of {}", of.join(", "))
    };
    format!("`{}`{of} (node {node})", op.name())
}

/// The facts that hold for a lane of `word`, as a program spells them: of a
/// switch at none of the values the program asks for, those it may be at.
fn lane_named(trace: &Trace, word: u64) -> String {
    let facts = &trace.facts;
    let mut holds: Vec<String> = (facts.table.iter().enumerate())
        .filter(|(bit, _)| word & (1 << bit) != 0)
        .map(|(_, fact)| match fact {
            crate::Fact::Builtin(fact) => format!("{fact:?}"),
            crate::Fact::Switch { name, value } => format!("{name}={value}"),
            crate::Fact::ScalarInterval { field, index } => format!("{field:?} interval {index}"),
        })
        .collect();
    for switch in &facts.switches {
        let bit = |value: &String| {
            let (name, value) = (switch.name.clone(), value.clone());
            let fact = crate::Fact::Switch { name, value };
            facts.table.iter().position(|held| *held == fact)
        };
        let (asked, rest): (Vec<&String>, Vec<&String>) =
            (switch.values.iter()).partition(|value| bit(value).is_some());
        let none = (asked.iter()).all(|value| bit(value).is_none_or(|k| word & (1 << k) == 0));
        if none && !asked.is_empty() && !rest.is_empty() {
            let rest: Vec<&str> = rest.into_iter().map(String::as_str).collect();
            holds.push(format!("{}={}", switch.name, rest.join(" or ")));
        }
    }
    if holds.is_empty() {
        "no fact".to_string()
    } else {
        holds.join(", ")
    }
}

#[must_use]
pub fn fact_width(trace: &Trace) -> usize {
    let nodes = trace.nodes.iter().map(|node| &node.guard);
    let arms = trace
        .values
        .iter()
        .filter_map(|decl| match &decl.def {
            Def::Merge(arms) => Some(arms),
            Def::Op(_) | Def::Input(_) | Def::Weight(_) | Def::Bank(_) | Def::Cache(_) => None,
        })
        .flatten()
        .map(|(_, cond)| cond);
    nodes
        .chain(arms)
        .filter_map(|cond| cond.referenced_bits().last().copied())
        .max()
        .map_or(0, |top| usize::from(top) + 1)
}

/// The most fact words a plan's classes are swept over.
pub const MAX_FACT_WORDS: usize = 1 << 20;

/// How many fact words `trace`'s classes are swept over: of a switch a lane
/// holds one value, so its facts multiply them by its values and not by two
/// each.
#[must_use]
pub fn fact_word_count(trace: &Trace) -> usize {
    let facts = fact_width(trace);
    let choices = choices(facts, &switch_masks(trace, facts));
    (choices.iter()).fold(1, |count, choices| count.saturating_mul(choices.len()))
}

/// Of each switch and partitioned axis `trace` guards on, its bits among the
/// first `facts`, and whether they are all its values.
fn switch_masks(trace: &Trace, facts: usize) -> Vec<(u64, bool)> {
    let mut switch_masks: Vec<(u64, bool)> = trace
        .facts
        .switches
        .iter()
        .filter_map(|decl| {
            let mut mask = 0u64;
            for (bit, fact) in trace.facts.table.iter().enumerate() {
                if bit < facts
                    && matches!(fact, crate::Fact::Switch { name, .. } if name == &decl.name)
                {
                    mask |= 1u64 << bit;
                }
            }
            let present = mask.count_ones() as usize;
            (present > 0).then_some((mask, present == decl.values.len()))
        })
        .collect();
    // Partitioned `ScalarAxis` intervals are strictly 1-hot (K + 1 states, never 2^K).
    for axis in &trace.facts.scalar_axes {
        let mut mask = 0u64;
        for (bit, fact) in trace.facts.table.iter().enumerate() {
            if bit < facts
                && matches!(fact, crate::Fact::ScalarInterval { field, .. } if *field == axis.field)
            {
                mask |= 1u64 << bit;
            }
        }
        let present = mask.count_ones() as usize;
        if present > 0 {
            switch_masks.push((mask, present == axis.intervals()));
        }
    }
    switch_masks
}

/// What a lane may hold of each fact that is no switch's, and of each switch.
fn choices(facts: usize, switches: &[(u64, bool)]) -> Vec<Vec<u64>> {
    let bits = |mask: u64| {
        (0..64)
            .map(|bit| 1u64 << bit)
            .filter(move |bit| mask & bit != 0)
    };
    let held = switches.iter().fold(0, |held, (mask, _)| held | mask);
    let all = u64::MAX.checked_shr(64 - facts as u32).unwrap_or(0);
    let alone = bits(all & !held).map(|bit| vec![0, bit]);
    let switched = switches.iter().map(|&(mask, asks_all)| {
        let none = (!asks_all).then_some(0);
        none.into_iter().chain(bits(mask)).collect()
    });
    alone.chain(switched).collect()
}

/// The words of `facts` bits a lane may hold, from the least up. Each of
/// `switches` is the bits of one switch, of which a lane holds one, or none
/// where the program does not ask for every value (`false`).
fn fact_words(facts: usize, switches: &[(u64, bool)]) -> Vec<u64> {
    let mut words = vec![0u64];
    for choices in choices(facts, switches) {
        let count = words.len() * choices.len();
        assert!(count <= MAX_FACT_WORDS, "a plan over {count} fact words");
        words = (words.iter())
            .flat_map(|word| choices.iter().map(move |choice| word | choice))
            .collect();
    }
    words.sort_unstable();
    words
}

#[must_use = "the classes are P1's output; dropping them re-runs the sweep"]
pub fn resolve_classes(trace: &Trace) -> Result<ClassTable, Vec<Fault>> {
    let facts = fact_width(trace);

    let mut guards: Vec<&Guard> = Vec::new();
    let node_guard: Vec<usize> = trace
        .nodes
        .iter()
        .map(|node| intern(&mut guards, &node.guard))
        .collect();

    let mut merges: Vec<ValueId> = Vec::new();
    let mut merge_row: Vec<Option<usize>> = vec![None; trace.values.len()];
    for (idx, decl) in trace.values.iter().enumerate() {
        let Def::Merge(arms) = &decl.def else {
            continue;
        };
        assert!(
            arms.len() <= u8::MAX as usize + 1,
            "merge v{idx} has {} arms; an arm is named by a u8",
            arms.len(),
        );
        merge_row[idx] = Some(merges.len());
        merges.push(ValueId(idx as u32));
        for (_, cond) in arms {
            intern(&mut guards, cond);
        }
    }

    let mut classes: Vec<Class> = Vec::new();
    let mut seen: HashMap<Vec<u64>, usize> = HashMap::new();
    for word in fact_words(facts, &switch_masks(trace, facts)) {
        let mut signature = vec![0u64; guards.len().div_ceil(64)];
        for (g, cond) in guards.iter().enumerate() {
            if cond.holds(word) {
                signature[g / 64] |= 1 << (g % 64);
            }
        }
        match seen.get(&signature) {
            Some(&c) => classes[c].words.push(word),
            None => {
                let live = node_guard
                    .iter()
                    .enumerate()
                    .filter(|&(_, &g)| signature[g / 64] & (1 << (g % 64)) != 0)
                    .map(|(j, _)| j as u32)
                    .collect();
                seen.insert(signature, classes.len());
                classes.push(Class {
                    words: vec![word],
                    live,
                });
            }
        }
    }

    let mut node_mask = vec![ClassSet::default(); trace.nodes.len()];
    let mut merge_arm = vec![vec![None; classes.len()]; merges.len()];
    let mut faults = Vec::new();
    let mut ins: Vec<ValueId> = Vec::new();

    // Top-level covers whose nodes all share the same guard execute atomically
    // as a single fused kernel, so demanding any output of the cover in class `c`
    // demands the entire cover span in class `c` (preserving homogeneous
    // `node_mask` across multi-output covers while still rejecting malformed
    // covers whose nodes carry distinct guards or phases).
    let cover_of = crate::cover::cover_of_node(&trace.covers, trace.nodes.len());
    let uniform_cover_span: Vec<Option<(usize, usize)>> = cover_of
        .iter()
        .map(|cid| {
            let cid = (*cid)?;
            let span = &trace.covers[cid.0 as usize].span;
            let s = span.start as usize;
            let e = (span.end as usize).min(trace.nodes.len());
            if s >= e {
                return None;
            }
            let g0 = &trace.nodes[s].guard;
            let same_guard = trace.nodes[s..e].iter().all(|n| &n.guard == g0);
            same_guard.then_some((s, e))
        })
        .collect();

    for (c, class) in classes.iter().enumerate() {
        let word = class.word();
        let mut walk = Walk {
            trace,
            class: c,
            word,
            node: vec![false; trace.nodes.len()],
            value: vec![false; trace.values.len()],
            read: vec![false; trace.values.len()],
            stack: Vec::new(),
            ins: &mut ins,
            uniform_cover_span: &uniform_cover_span,
        };

        for &j in &class.live {
            let op = &trace.nodes[j as usize].op;
            if writes_cache(op) || spans_classes(op) {
                walk.demand(j as usize, &mut node_mask);
            }
        }
        for output in &trace.outputs {
            walk.stack.extend(
                output
                    .values()
                    .filter(|id| written_in_class(trace, *id, word))
                    .map(|id| (id, None)),
            );
        }

        while let Some((id, reader)) = walk.stack.pop() {
            let Some(decl) = trace.values.get(id.0 as usize) else {
                continue;
            };
            // (once as it is demanded, and once as it is read: a value an
            // output names may be read by an op beside)
            let at = id.0 as usize;
            if walk.read[at] || (reader.is_none() && walk.value[at]) {
                continue;
            }
            walk.value[at] = true;
            walk.read[at] = reader.is_some();
            match &decl.def {
                Def::Input(_) | Def::Weight(_) | Def::Bank(_) | Def::Cache(_) => {}
                Def::Op(i) => {
                    let i = *i as usize;
                    if trace.nodes.get(i).is_some_and(|n| n.guard.holds(word)) {
                        walk.demand(i, &mut node_mask);
                    } else if let Some(through) = passes_through(trace, i, id) {
                        walk.stack.push((through, reader));
                    } else if let Some(reader) = reader {
                        faults.push(Fault::Unmade {
                            value: id,
                            reader,
                            word,
                        });
                    }
                }
                Def::Merge(arms) => {
                    let mut holds = arms
                        .iter()
                        .enumerate()
                        .filter(|(_, (_, cond))| cond.holds(word))
                        .map(|(k, (arm, _))| (k as u8, *arm));
                    match (holds.next(), holds.next()) {
                        (None, _) => faults.push(Fault::Uncovered { merge: id, word }),
                        (Some((k, arm)), None) => {
                            if let Some(row) = merge_row[id.0 as usize] {
                                merge_arm[row][c] = Some(k);
                            }
                            walk.stack.push((arm, reader));
                        }
                        (Some((a, _)), Some((b, _))) => faults.push(Fault::Ambiguous {
                            merge: id,
                            word,
                            arms: (a, b),
                        }),
                    }
                }
            }
        }
    }

    if !faults.is_empty() {
        faults.sort_by_key(|f| (f.value().0, f.word()));
        faults.dedup();
        return Err(faults);
    }

    let dead = node_mask
        .iter()
        .enumerate()
        .filter(|(_, mask)| mask.is_empty())
        .map(|(j, _)| j as u32)
        .collect();

    Ok(ClassTable {
        classes,
        node_mask,
        merges,
        merge_arm,
        mask: (1u64 << facts) - 1,
        dead,
    })
}

struct Walk<'a> {
    trace: &'a Trace,
    class: usize,
    word: u64,
    node: Vec<bool>,
    value: Vec<bool>,
    /// The values an op reads in its own rows.
    read: Vec<bool>,
    /// Each value demanded, and the node that reads it in its own rows (none:
    /// an output, or an operand of other lanes' rows).
    stack: Vec<(ValueId, Option<usize>)>,
    ins: &'a mut Vec<ValueId>,
    uniform_cover_span: &'a [Option<(usize, usize)>],
}

impl Walk<'_> {
    fn demand(&mut self, node: usize, node_mask: &mut [ClassSet]) {
        if self.node[node] {
            return;
        }
        let span = self
            .uniform_cover_span
            .get(node)
            .copied()
            .flatten()
            .unwrap_or((node, node + 1));
        for k in span.0..span.1 {
            if self.node[k] {
                continue;
            }
            self.node[k] = true;
            node_mask[k].insert(self.class);
            self.ins.clear();
            let op = &self.trace.nodes[k].op;
            op.inputs(self.ins);
            let own = !spans_classes(op);
            let packed = packed_beside(op);
            let read = |&id: &ValueId| (id, (own && packed != Some(id)).then_some(k));
            // (other lanes' rows of a merge no lane of this class writes)
            let written = |(id, reader): &(ValueId, Option<usize>)| {
                reader.is_some() || written_in_class(self.trace, *id, self.word)
            };
            let reads = self.ins.iter().map(read).filter(written);
            self.stack.extend(reads);
        }
    }
}

fn intern<'a>(guards: &mut Vec<&'a Guard>, cond: &'a Guard) -> usize {
    guards.iter().position(|g| *g == cond).unwrap_or_else(|| {
        guards.push(cond);
        guards.len() - 1
    })
}

fn passes_through(trace: &Trace, i: usize, id: ValueId) -> Option<ValueId> {
    let mut aliases = Vec::new();
    trace.nodes.get(i)?.op.aliases(&mut aliases);
    aliases
        .into_iter()
        .find(|(out, _)| *out == id)
        .map(|(_, input)| input)
}

fn spans_classes(op: &Operation) -> bool {
    matches!(
        op,
        Operation::Attn(Attn::Ragged { .. })
            | Operation::Gather(Gather::PackRows { .. } | Gather::UnpackRows { .. })
    )
}

/// The operand of `op` that holds the rows its request's other lanes packed,
/// zeros where they packed none.
fn packed_beside(op: &Operation) -> Option<ValueId> {
    match op {
        Operation::Gather(Gather::GroupFirst { x, .. }) => Some(*x),
        _ => None,
    }
}

fn writes_cache(op: &Operation) -> bool {
    match op {
        Operation::Attn(op) => match op {
            Attn::KvAppend { .. }
            | Attn::MlaKvAppend { .. }
            | Attn::PoolKvAppend { .. }
            | Attn::PoolStateWrite { .. } => true,
            Attn::ReplayFloor { .. } => true,
            Attn::Plan { .. }
            | Attn::Paged { .. }
            | Attn::Dense { .. }
            | Attn::Ragged { .. }
            | Attn::Voxel { .. }
            | Attn::VoxelWindow { .. }
            | Attn::RelPos { .. }
            | Attn::Channel { .. }
            | Attn::ScoreCapture { .. }
            | Attn::ScorePages { .. }
            | Attn::MlaPlan { .. }
            | Attn::MlaAbsorbQ { .. }
            | Attn::MlaAbsorbOut { .. }
            | Attn::MlaPaged { .. }
            | Attn::KvEnds { .. }
            | Attn::WindowSink { .. }
            | Attn::IndexTopk { .. }
            | Attn::IndexBlockMean { .. }
            | Attn::PoolBoundary { .. }
            | Attn::PoolGather { .. }
            | Attn::PoolLse {
                selection: None, ..
            }
            | Attn::PoolLse {
                selection: Some(_), ..
            } => false,
        },
        Operation::Conv(op) => match op {
            Conv::Conv3d { cache, .. } => cache.is_some(),
            Conv::CacheStore { .. } => true,
            _ => false,
        },
        Operation::Gather(Gather::NgramIds { .. }) => true,
        // A pipeline edge is a wire message both ends take in step: the
        // receiver consumes it whether or not its own nodes read the value,
        // so a recv is a root in every class its guard holds, as the send is.
        Operation::Collective(crate::Collective::Send { .. } | crate::Collective::Recv { .. }) => {
            true
        }
        Operation::Linear(_)
        | Operation::Elemwise(_)
        | Operation::Gather(_)
        | Operation::Collective(_)
        | Operation::Sampling(_) => false,
        Operation::Ssm(op) => !matches!(op, Ssm::DynConv { .. }),
    }
}

impl ClassTable {
    #[must_use]
    pub fn adapter_fact(&self, corrected: &ClassSet) -> Option<u32> {
        if corrected.is_empty() {
            return None;
        }
        let domain = self.correction_domain(corrected);
        let reachable = |class: &Class| class.words.iter().any(|word| word & !domain == 0);
        let mut found = None;
        for bit in 0..u64::BITS {
            if self.mask & (1u64 << bit) == 0 {
                continue;
            }
            let decides = self.classes.iter().enumerate().all(|(at, class)| {
                if !reachable(class) {
                    return true;
                }
                let runs = corrected.contains(at);
                class
                    .words
                    .iter()
                    .all(|word| ((word >> bit) & 1 == 1) == runs)
            });
            if decides {
                if found.is_some() {
                    return None;
                }
                found = Some(bit);
            }
        }
        found
    }

    #[must_use]
    pub fn correction_domain(&self, corrected: &ClassSet) -> u64 {
        self.classes
            .iter()
            .enumerate()
            .filter(|(at, _)| corrected.contains(*at))
            .flat_map(|(_, class)| class.words.iter().copied())
            .fold(0u64, |acc, word| acc | word)
    }

    #[must_use]
    pub fn correction_reaches(&self, corrected: &ClassSet, word: u64) -> bool {
        word & self.mask & !self.correction_domain(corrected) == 0
    }

    #[must_use]
    pub fn adapted_word(&self, corrected: &ClassSet, bit: u32, word: u64) -> Option<u64> {
        if !self.correction_reaches(corrected, word) {
            return Some(word);
        }
        let adapted = word | (1u64 << bit);
        let class = self.class_of(adapted & self.mask)?;
        corrected.contains(class).then_some(adapted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::Elemwise;
    use crate::{Dim, Dtype, Node, RuntimeInput, Ty, ValueDecl};

    struct Build {
        trace: Trace,
        inputs: u32,
    }

    fn act() -> Ty {
        Ty::Tensor {
            shape: vec![Dim::Tokens],
            dtype: Dtype::Bf16,
        }
    }

    fn fact(bit: u8) -> Guard {
        Guard::Fact(bit)
    }

    impl Build {
        fn new() -> Build {
            Build {
                trace: Trace {
                    facts: Default::default(),
                    name: "hand-built".to_string(),
                    platform: crate::Platform::Cuda,
                    params: Vec::new(),
                    caches: vec![crate::CacheRow::State {
                        name: "state".to_string(),
                        slab: vec![1],
                        dtype: crate::Dtype::Bf16,
                        shard: crate::trace::Split::Replicated,
                    }],
                    values: Vec::new(),
                    nodes: Vec::new(),
                    outputs: Vec::new(),
                    drafter: None,
                    inputs: Vec::new(),
                    covers: Vec::new(),
                    banks: Vec::new(),
                    drafting: Default::default(),
                    token_rows: Vec::new(),
                    patches: None,
                    ragged_axes: Vec::new(),
                },
                inputs: 0,
            }
        }

        fn value(&mut self, def: Def) -> ValueId {
            self.trace.values.push(ValueDecl { def, ty: act() });
            ValueId((self.trace.values.len() - 1) as u32)
        }

        fn input(&mut self) -> ValueId {
            self.inputs += 1;
            let which = RuntimeInput::Guest {
                id: self.inputs - 1,
                axis: crate::InputAxis::Row,
                width: 1,
                dtype: Dtype::Bf16,
            };
            self.trace.inputs.push(crate::GuestInput {
                name: format!("in{}", self.inputs - 1),
                rows: None,
                default: None,
                grid: None,
                behind: false,
            });
            self.value(Def::Input(which))
        }

        fn op(&mut self, x: ValueId, guard: Guard) -> ValueId {
            let node = self.trace.nodes.len() as u32;
            let y = self.value(Def::Op(node));
            self.trace.nodes.push(Node {
                op: Elemwise::Unary {
                    x,
                    op: poem_ir::UnaryOp::Silu,
                    y,
                }
                .into(),
                guard,
            });
            y
        }

        fn recv(&mut self, tag: u32, guard: Guard) -> usize {
            let node = self.trace.nodes.len() as u32;
            let y = self.value(Def::Op(node));
            self.trace.nodes.push(Node {
                op: crate::Operation::Collective(crate::Collective::Recv {
                    comm: crate::CommId(1),
                    src_stage: 0,
                    tag,
                    y,
                }),
                guard,
            });
            self.trace.nodes.len() - 1
        }

        fn merge(&mut self, arms: &[(ValueId, Guard)]) -> ValueId {
            self.value(Def::Merge(arms.to_vec()))
        }

        fn out(&mut self, v: ValueId) -> &mut Build {
            self.trace.outputs.push(crate::Output {
                name: "logits".to_string(),
                value: v,
                grid: None,
                planes: Vec::new(),
            });
            self
        }

        fn resolve(&self) -> Result<ClassTable, Vec<Fault>> {
            resolve_classes(&self.trace)
        }
    }

    #[test]
    fn classes_every_case() {
        a_gap_in_the_arms_is_uncovered_and_names_the_word();
        two_arms_holding_at_once_are_ambiguous();
        a_recv_nobody_reads_still_takes_its_message_where_its_guard_holds();
        a_bound_every_arm_implies_holds_though_one_arm_drops_it();
        a_read_where_its_value_is_not_made_names_both_ops();
        a_merge_other_lanes_pack_may_have_no_arm_here();
        the_words_swept_are_those_a_lane_may_hold();
    }

    /// Keys one stream's lanes make are packed with another's rows: a class of
    /// the other writes none, whichever of two arms the first's lanes take.
    fn a_merge_other_lanes_pack_may_have_no_arm_here() {
        let mut b = Build::new();
        let q = b.input();
        let (plain, corrected) = (Guard::and(fact(0), !fact(1)), Guard::and(fact(0), fact(1)));
        let arms = [plain, corrected].map(|arm| (b.op(q, arm.clone()), arm));
        let keys = b.merge(&arms);
        let node = b.trace.nodes.len() as u32;
        let packed = b.value(Def::Op(node));
        let pack = Gather::PackRows {
            x: keys,
            perm: q,
            y: packed,
        };
        b.trace.nodes.push(Node {
            op: pack.into(),
            guard: Guard::Always,
        });
        b.out(packed);
        b.resolve().expect("a lane that writes no key packs none");

        // A gap among the arms its own lanes take is one still.
        let gapped = Guard::and(arms[1].1.clone(), fact(2));
        b.trace.values[keys.0 as usize].def =
            Def::Merge(vec![arms[0].clone(), (arms[1].0, gapped)]);
        let faults = b.resolve().expect_err("lanes of both facts have no arm");
        let missed = Fault::Uncovered {
            merge: keys,
            word: 0b11,
        };
        assert_eq!(faults, vec![missed]);
    }

    fn the_words_swept_are_those_a_lane_may_hold() {
        // Bit 2 is of no switch; the program asks for each value of the first
        // switch and not for each of the second.
        let switches = [(0b11, true), (0b11000, false)];
        let held = |word: &u64| {
            let of = |mask: u64| (word & mask).count_ones();
            of(0b11) == 1 && of(0b11000) <= 1
        };
        let each: Vec<u64> = (0..1 << 5).filter(held).collect();
        assert_eq!(fact_words(5, &switches), each);
        assert_eq!(fact_words(0, &[]), [0]);

        // Forty facts of four switches are ten thousand words, not 2^40.
        let wide: Vec<(u64, bool)> = (0..4).map(|n| (0x3ff << (10 * n), true)).collect();
        assert_eq!(fact_words(40, &wide).len(), 10_000);
    }

    fn a_bound_every_arm_implies_holds_though_one_arm_drops_it() {
        // a merge over the rows `¬(f0 ∧ f1)`, split by `f1`: the `¬f1` arms
        // need not spell the bound, they imply it. An output reading the merge
        // on `f0 ∧ f1` reads rows no arm was meant to write.
        let mut b = Build::new();
        let q = b.input();
        let bound = !Guard::and(fact(0), fact(1));
        let masked = Guard::and(fact(1), bound.clone());
        let scored = Guard::and(!fact(1), fact(2));
        let rest = Guard::and(!fact(1), !fact(2));
        let m = b.op(q, masked.clone());
        let s = b.op(q, scored.clone());
        let r = b.op(q, rest.clone());
        let o = b.merge(&[(m, masked), (s, scored), (r, rest)]);
        b.out(o);

        b.resolve()
            .expect("the merge is bounded by what every arm implies");
    }

    fn a_read_where_its_value_is_not_made_names_both_ops() {
        let mut b = Build::new();
        b.trace
            .facts
            .declare("mode", &["text", "seen"])
            .expect("valid switch");
        let seen = b.trace.facts.switch("mode", "seen");
        let q = b.input();
        let row = b.op(q, seen.clone());
        let kept = b.op(row, seen);
        b.out(kept);
        b.resolve().expect("read where it is made");

        b.trace.nodes[1].guard = Guard::Always;
        let faults = b.resolve().expect_err("a lane of text makes no such row");
        assert_eq!(faults.len(), 1);
        assert_eq!(
            faults[0].say(&b.trace),
            "`elemwise.unary` (node 1) reads what `elemwise.unary` (node 0) makes, and a \
             lane of mode=text makes none: its rows are never written",
        );

        // Made for lanes of `seen`, read by those of text alone for their output.
        b.trace.nodes[1].guard = !b.trace.facts.switch("mode", "seen");
        let faults = b.resolve().expect_err("text needs a row made for `seen`");
        let read = |fault: &Fault| matches!(fault, Fault::Unmade { value, reader: 1, .. } if *value == row);
        assert!(faults.len() == 1 && read(&faults[0]), "{faults:?}");

        // So it is where an output names that row too.
        b.out(row);
        let faults = b.resolve().expect_err("text still needs the row");
        assert!(faults.len() == 1 && read(&faults[0]), "{faults:?}");

        // Read by an op whose result no lane needs, it is no fault.
        let mut b = Build::new();
        let q = b.input();
        let row = b.op(q, fact(0));
        b.op(row, Guard::Always);
        let out = b.op(q, Guard::Always);
        b.out(out);
        b.resolve().expect("no lane needs what is read");
    }

    fn a_gap_in_the_arms_is_uncovered_and_names_the_word() {
        let mut b = Build::new();
        let q = b.input();
        let d = b.op(q, fact(0));
        let m = b.op(q, Guard::and(!fact(0), fact(1)));
        let o = b.merge(&[(d, fact(0)), (m, Guard::and(!fact(0), fact(1)))]);
        b.out(o);

        let faults = b.resolve().expect_err("a hole is a fault");
        assert_eq!(faults, vec![Fault::Uncovered { merge: o, word: 0 }]);
        assert_eq!(
            faults[0].say(&b.trace),
            "merge v3 is demanded for fact word 0b00, and no arm holds there — \
             those rows are never written",
        );
    }

    fn two_arms_holding_at_once_are_ambiguous() {
        let mut b = Build::new();
        let q = b.input();
        let a = b.op(q, Guard::Always);
        let d = b.op(q, fact(0));
        let o = b.merge(&[(a, Guard::Always), (d, fact(0))]);
        b.out(o);

        let faults = b.resolve().expect_err("a race is a fault");
        assert_eq!(
            faults,
            vec![Fault::Ambiguous {
                merge: o,
                word: 1,
                arms: (0, 1),
            }],
        );
    }

    /// A pipeline stage's recv consumes its wire message in step with the
    /// sender's send, so a recv whose value this stage never reads (a value
    /// read only under another class, or none) still runs wherever its guard
    /// holds: dropping it would leave the next recv to take this message.
    fn a_recv_nobody_reads_still_takes_its_message_where_its_guard_holds() {
        let mut b = Build::new();
        b.trace
            .facts
            .declare("mode", &["a", "b"])
            .expect("valid switch");
        let ga = b.trace.facts.switch("mode", "a");
        let gb = b.trace.facts.switch("mode", "b");
        let q = b.input();
        let unread = b.recv(2, Guard::Always);
        let read = b.recv(3, Guard::Always);
        let ya = b.op(ValueId(b.trace.values.len() as u32 - 1), ga.clone());
        let yb = b.op(q, gb.clone());
        let m = b.merge(&[(ya, ga), (yb, gb)]);
        b.out(m);

        let classes = b.resolve().expect("one arm per class");
        assert_eq!(classes.classes.len(), 2);
        for class in 0..classes.classes.len() {
            assert!(
                classes.node_mask[unread].contains(class),
                "the unread recv takes its message in class {class}"
            );
            assert!(
                classes.node_mask[read].contains(class),
                "and so does the recv only class a reads, in class {class}"
            );
        }
        assert!(!classes.dead.contains(&(unread as u32)));
    }
}
