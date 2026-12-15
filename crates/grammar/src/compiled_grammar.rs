use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Result, bail};
use lru::LruCache;
use rustc_hash::FxHasher;

use crate::bitmask;
use crate::compiler::GrammarLimits;
use crate::fsm::{Automaton, DfaTable, FsmEdge, StateId, build_rule_fsms};
use crate::grammar::Grammar;
use crate::grammar::normalize::normalize_grammar;
use tokenizer::Tokenizer;

const BITMASK_CACHE_BUDGET_BYTES: usize = 32 * 1024 * 1024;
const BITMASK_CACHE_MAX_ENTRIES: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StateFlags(pub(crate) u8);

impl StateFlags {
    pub(crate) const CHAR_EDGES: u8 = 1;
    pub(crate) const RULE_REF: u8 = 2;
    pub(crate) const ACCEPTING: u8 = 4;
    pub(crate) const PASS_THROUGH: u8 = 8;

    #[inline(always)]
    pub(crate) fn has_char_edges(self) -> bool {
        self.0 & Self::CHAR_EDGES != 0
    }
    #[inline(always)]
    pub(crate) fn has_rule_ref(self) -> bool {
        self.0 & Self::RULE_REF != 0
    }
    #[inline(always)]
    pub(crate) fn is_accepting(self) -> bool {
        self.0 & Self::ACCEPTING != 0
    }
    #[inline(always)]
    pub(crate) fn is_pass_through(self) -> bool {
        self.0 & Self::PASS_THROUGH != 0
    }
}

#[derive(Debug, Clone)]
pub(crate) struct StateAction {
    pub(crate) flags: StateFlags,
    pub(crate) rule_refs: Vec<(u16, u16)>,
}

pub(crate) struct AdaptiveTokenMask {
    pub(crate) accepted_mask: Vec<u32>,
    /// Some token's place is not told by this rule's own states: a mask
    /// walks the vocabulary for it.
    pub(crate) undecided: bool,
}

/// A rule's masks, one for each state of its DFA.
type RuleMasks = Vec<Arc<AdaptiveTokenMask>>;

#[cfg(test)]
enum TokenClass {
    Accepted,
    Rejected,
    Uncertain,
}

pub struct CompiledGrammar {
    pub(crate) tokenizer: Arc<Tokenizer>,
    pub(crate) grammar: Arc<Grammar>,
    pub(crate) rule_dfas: Vec<Automaton<DfaTable>>,
    pub(crate) state_actions: Vec<StateAction>,
    pub(crate) state_action_offsets: Vec<u32>,
    pub(crate) has_self_ref_chains: bool,
    pub(crate) is_single_dfa: bool,
    pub(crate) token_masks: HashMap<(u32, u32), Arc<AdaptiveTokenMask>>,
    bitmask_cache: Mutex<LruCache<Vec<u64>, Vec<u32>>>,
}

impl CompiledGrammar {
    pub fn grammar(&self) -> &Grammar {
        &self.grammar
    }

    /// The tokens a matcher's mask covers: its tokenizer's vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    #[inline(always)]
    pub(crate) fn action(&self, rule_id: u16, dfa_state: u16) -> &StateAction {
        &self.state_actions
            [self.state_action_offsets[rule_id as usize] as usize + dfa_state as usize]
    }
}

/// The CPU time this thread has used, which a compilation is limited by: a
/// host whose CPUs are taken makes one slow, not costly. Wall time where
/// the platform has no such clock, and none on wasm32, whose `Instant::now`
/// panics: no deadline is armed there.
pub(crate) fn thread_time() -> Option<Duration> {
    #[cfg(target_arch = "wasm32")]
    {
        None
    }
    #[cfg(unix)]
    {
        let time = rustix::time::clock_gettime(rustix::time::ClockId::ThreadCPUTime);
        Some(Duration::new(time.tv_sec as u64, time.tv_nsec as u32))
    }
    #[cfg(not(any(unix, target_arch = "wasm32")))]
    {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        Some(START.get_or_init(std::time::Instant::now).elapsed())
    }
}

impl CompiledGrammar {
    pub fn new(grammar: &Grammar, tokenizer_info: &Arc<Tokenizer>) -> Self {
        Self::try_new(
            grammar,
            tokenizer_info,
            &GrammarLimits::default(),
            thread_time(),
        )
        .expect("grammar exceeds default compilation limits")
    }

    pub(crate) fn try_new(
        grammar: &Grammar,
        tokenizer_info: &Arc<Tokenizer>,
        limits: &GrammarLimits,
        started: Option<Duration>,
    ) -> Result<Self> {
        let deadline = started.and_then(|started| started.checked_add(limits.max_compile_duration));
        check_deadline(deadline)?;
        let vocab_size = tokenizer_info.vocab_size();
        let normalized = Arc::new(normalize_grammar(grammar));

        let nfa_fsms = build_rule_fsms(&normalized);
        for nfa in &nfa_fsms {
            if nfa.fsm.num_states() > limits.max_nfa_states_per_rule {
                bail!(
                    "NFA has {} states; per-rule limit is {}",
                    nfa.fsm.num_states(),
                    limits.max_nfa_states_per_rule
                );
            }
        }
        check_deadline(deadline)?;

        let mut rule_dfas = Vec::with_capacity(nfa_fsms.len());
        let mut total_dfa_states = 0usize;
        for nfa in &nfa_fsms {
            let dfa = nfa
                .to_dfa_limited(limits.max_dfa_states_per_rule)?
                .to_compact();
            check_deadline(deadline)?;
            total_dfa_states = total_dfa_states
                .checked_add(dfa.fsm.num_states())
                .ok_or_else(|| anyhow::anyhow!("total DFA state count overflow"))?;
            if total_dfa_states > limits.max_total_dfa_states {
                bail!(
                    "grammar has {} total DFA states; limit is {}",
                    total_dfa_states,
                    limits.max_total_dfa_states
                );
            }
            rule_dfas.push(dfa);
        }
        let runtime_rules = find_runtime_rules(&normalized, &rule_dfas);
        let runtime_state_count: usize = rule_dfas
            .iter()
            .enumerate()
            .filter(|(index, _)| runtime_rules[*index])
            .map(|(_, dfa)| dfa.fsm.num_states())
            .sum();
        let mask_bytes = runtime_state_count
            .checked_mul(bitmask::bitmask_size(vocab_size))
            .and_then(|words| words.checked_mul(size_of::<u32>()))
            .ok_or_else(|| anyhow::anyhow!("token-mask memory estimate overflow"))?;
        if mask_bytes > limits.max_token_mask_bytes {
            bail!(
                "token masks require at least {} bytes; limit is {}",
                mask_bytes,
                limits.max_token_mask_bytes
            );
        }
        check_deadline(deadline)?;

        let (state_actions, state_action_offsets, has_self_ref_chains) =
            compute_state_actions(&rule_dfas);

        let token_masks = precompute_token_masks(
            &rule_dfas,
            tokenizer_info,
            &state_actions,
            &state_action_offsets,
            &runtime_rules,
            deadline,
        )?;

        let is_single_dfa = {
            let root_id = normalized.root_rule().0 as usize;
            let root_offset = state_action_offsets[root_id] as usize;
            let root_end = state_action_offsets
                .get(root_id + 1)
                .copied()
                .unwrap_or(state_actions.len() as u32) as usize;
            state_actions[root_offset..root_end]
                .iter()
                .all(|a| !a.flags.has_rule_ref())
        };

        Ok(CompiledGrammar {
            tokenizer: tokenizer_info.clone(),
            grammar: normalized,
            rule_dfas,
            state_actions,
            state_action_offsets,
            has_self_ref_chains,
            is_single_dfa,
            token_masks,
            bitmask_cache: Mutex::new(LruCache::new(bitmask_cache_capacity(vocab_size))),
        })
    }

    pub(crate) fn get_cached_bitmask(&self, key: &[u64], bitmask: &mut [u32]) -> bool {
        let mut cache = self
            .bitmask_cache
            .lock()
            .expect("bitmask cache lock poisoned");
        if let Some(cached) = cache.get(key) {
            bitmask.copy_from_slice(cached);
            true
        } else {
            false
        }
    }

    pub(crate) fn cache_bitmask(&self, key: &[u64], bitmask: &[u32]) {
        let mut cache = self
            .bitmask_cache
            .lock()
            .expect("bitmask cache lock poisoned");
        cache.put(key.to_vec(), bitmask.to_vec());
    }
}

fn bitmask_cache_capacity(vocab_size: usize) -> NonZeroUsize {
    let mask_bytes = bitmask::bitmask_size(vocab_size)
        .saturating_mul(size_of::<u32>())
        .max(1);
    let entries = (BITMASK_CACHE_BUDGET_BYTES / mask_bytes).clamp(1, BITMASK_CACHE_MAX_ENTRIES);
    NonZeroUsize::new(entries).unwrap()
}

fn check_deadline(deadline: Option<Duration>) -> Result<()> {
    if deadline.is_some() && thread_time() > deadline {
        bail!("grammar compilation deadline exceeded");
    }
    Ok(())
}

fn compute_state_actions(rule_dfas: &[Automaton<DfaTable>]) -> (Vec<StateAction>, Vec<u32>, bool) {
    let mut actions = Vec::new();
    let mut offsets = Vec::with_capacity(rule_dfas.len());
    let mut has_self_ref_chains = false;

    assert!(
        rule_dfas.len() <= u16::MAX as usize,
        "too many rules ({}) — StackState.rule_id is u16 (max {})",
        rule_dfas.len(),
        u16::MAX,
    );
    for dfa in rule_dfas {
        assert!(
            dfa.fsm.num_states() <= u16::MAX as usize,
            "DFA has too many states ({}) — StackState.dfa_state is u16 (max {})",
            dfa.fsm.num_states(),
            u16::MAX,
        );
    }

    for (rule_idx, dfa) in rule_dfas.iter().enumerate() {
        offsets.push(actions.len() as u32);
        for si in 0..dfa.fsm.num_states() {
            let state = StateId(si as u32);
            let edges = dfa.fsm.edges(state);
            let has_char = edges.iter().any(|e| matches!(e, FsmEdge::CharRange { .. }));
            let has_rr = edges.iter().any(|e| matches!(e, FsmEdge::RuleRef { .. }));
            let accepting = dfa.ends.get(si).copied().unwrap_or(false);
            let pass_through = accepting && !has_char && !has_rr;

            let mut flags = 0u8;
            if has_char {
                flags |= StateFlags::CHAR_EDGES;
            }
            if has_rr {
                flags |= StateFlags::RULE_REF;
            }
            if accepting {
                flags |= StateFlags::ACCEPTING;
            }
            if pass_through {
                flags |= StateFlags::PASS_THROUGH;
            }

            let mut rule_refs = Vec::new();
            for edge in edges {
                if let FsmEdge::RuleRef { rule, target } = edge {
                    rule_refs.push((rule.0 as u16, target.0 as u16));
                    if rule.0 as usize == rule_idx && pass_through {
                        has_self_ref_chains = true;
                    }
                }
            }

            actions.push(StateAction {
                flags: StateFlags(flags),
                rule_refs,
            });
        }
    }

    (actions, offsets, has_self_ref_chains)
}

fn find_runtime_rules(grammar: &Grammar, rule_dfas: &[Automaton<DfaTable>]) -> Vec<bool> {
    let mut runtime_rules = vec![false; rule_dfas.len()];
    let root = grammar.root_rule().0 as usize;
    runtime_rules[root] = true;
    let mut queue = VecDeque::from([root]);

    while let Some(rule_index) = queue.pop_front() {
        let dfa = &rule_dfas[rule_index];
        for state_index in 0..dfa.fsm.num_states() {
            for edge in dfa.fsm.edges(StateId(state_index as u32)) {
                if let FsmEdge::RuleRef { rule, .. } = edge {
                    let referenced = rule.0 as usize;
                    if !runtime_rules[referenced] {
                        runtime_rules[referenced] = true;
                        queue.push_back(referenced);
                    }
                }
            }
        }
    }

    runtime_rules
}

/// What `token_bytes` is from `start_state`, read on its own: what
/// [`classify_tokens`] says of it among its neighbours.
#[cfg(test)]
fn classify_token(
    dfa: &Automaton<DfaTable>,
    start_state: StateId,
    token_bytes: &[u8],
    actions_offset: usize,
    state_actions: &[StateAction],
) -> TokenClass {
    let mut cur = start_state;
    let mut saw_end = dfa
        .ends
        .get(start_state.0 as usize)
        .copied()
        .unwrap_or(false);

    for &byte in token_bytes.iter() {
        match dfa.fsm.next_state(cur, byte) {
            Some(next) => {
                cur = next;
                if dfa.ends.get(cur.0 as usize).copied().unwrap_or(false) {
                    saw_end = true;
                }
            }
            None => {
                if saw_end || dfa.ends.get(cur.0 as usize).copied().unwrap_or(false) {
                    return TokenClass::Uncertain;
                }
                if state_actions[actions_offset + cur.0 as usize]
                    .flags
                    .has_rule_ref()
                {
                    return TokenClass::Uncertain;
                }
                return TokenClass::Rejected;
            }
        }
    }

    TokenClass::Accepted
}

/// How many leading bytes each of the sorted tokens shares with the one
/// before it (none for the first).
fn shared_prefixes(tokenizer_info: &Tokenizer) -> Vec<u32> {
    let mut before: &[u8] = &[];
    tokenizer_info
        .sorted_token_ids()
        .iter()
        .map(|&token| {
            let bytes = sorted_bytes(tokenizer_info, token);
            let shared = before.iter().zip(bytes).take_while(|(a, b)| a == b).count();
            before = bytes;
            shared as u32
        })
        .collect()
}

fn sorted_bytes(tokenizer_info: &Tokenizer, token: u32) -> &[u8] {
    tokenizer_info
        .decoded_token_bytes(token)
        .expect("sorted token IDs have decoded bytes")
}

/// Sorts the vocabulary by what each token is from `start_state`: wholly
/// inside the rule (a bit of the mask), maybe past the rule's end or a rule
/// it refers to (whether there is any), or neither.
///
/// The tokens are walked in sorted order, so a token starts where it leaves
/// the one before it, and the byte no edge takes settles every token that
/// shares the prefix up to it.
fn classify_tokens(
    dfa: &Automaton<DfaTable>,
    start_state: StateId,
    tokenizer_info: &Tokenizer,
    shared: &[u32],
    state_actions: &[StateAction],
) -> AdaptiveTokenMask {
    let ends = |state: StateId| dfa.ends.get(state.0 as usize).copied().unwrap_or(false);
    let sorted = tokenizer_info.sorted_token_ids();
    let mut accepted = vec![0u32; tokenizer_info.vocab_size().div_ceil(32)];
    let mut undecided = false;
    // The state after each byte of the token being read, and whether the
    // rule could have ended by then.
    let mut path = vec![(start_state, ends(start_state))];

    let mut i = 0;
    'tokens: while i < sorted.len() {
        let bytes = sorted_bytes(tokenizer_info, sorted[i]);
        path.truncate(shared[i] as usize + 1);
        for (at, &byte) in bytes.iter().enumerate().skip(path.len() - 1) {
            let (state, ended) = path[at];
            if let Some(next) = dfa.fsm.next_state(state, byte) {
                path.push((next, ended || ends(next)));
                continue;
            }
            let alike = shared[i + 1..]
                .iter()
                .take_while(|&&shared| shared as usize > at)
                .count();
            undecided |= ended || state_actions[state.0 as usize].flags.has_rule_ref();
            i += 1 + alike;
            continue 'tokens;
        }
        bitmask::set_bit(&mut accepted, sorted[i] as usize);
        i += 1;
    }
    AdaptiveTokenMask {
        accepted_mask: accepted,
        undecided,
    }
}

fn hash_dfa(dfa: &Automaton<DfaTable>) -> u64 {
    let mut hasher = FxHasher::default();
    dfa.start.0.hash(&mut hasher);
    dfa.ends.hash(&mut hasher);
    dfa.fsm.byte_table().hash(&mut hasher);
    for si in 0..dfa.fsm.num_states() {
        dfa.fsm
            .edges(StateId(si as u32))
            .iter()
            .any(|edge| matches!(edge, FsmEdge::RuleRef { .. }))
            .hash(&mut hasher);
    }
    hasher.finish()
}

fn dfa_mask_equivalent(left: &Automaton<DfaTable>, right: &Automaton<DfaTable>) -> bool {
    left.start == right.start
        && left.ends == right.ends
        && left.fsm.byte_table() == right.fsm.byte_table()
        && (0..left.fsm.num_states()).all(|state| {
            let has_rule_ref = |dfa: &Automaton<DfaTable>| {
                dfa.fsm
                    .edges(StateId(state as u32))
                    .iter()
                    .any(|edge| matches!(edge, FsmEdge::RuleRef { .. }))
            };
            has_rule_ref(left) == has_rule_ref(right)
        })
}

fn precompute_token_masks(
    rule_dfas: &[Automaton<DfaTable>],
    tokenizer_info: &Tokenizer,
    state_actions: &[StateAction],
    state_action_offsets: &[u32],
    runtime_rules: &[bool],
    deadline: Option<Duration>,
) -> Result<HashMap<(u32, u32), Arc<AdaptiveTokenMask>>> {
    let mut masks = HashMap::new();
    let vocab_size = tokenizer_info.vocab_size();
    let bitmask_words = vocab_size.div_ceil(32);
    let shared = shared_prefixes(tokenizer_info);

    let mut dfa_cache: HashMap<u64, Vec<(usize, RuleMasks)>> = HashMap::new();

    for (rule_idx, dfa) in rule_dfas.iter().enumerate() {
        check_deadline(deadline)?;
        if !runtime_rules[rule_idx] {
            continue;
        }
        let dfa_hash = hash_dfa(dfa);

        if let Some((_, cached)) = dfa_cache.get(&dfa_hash).and_then(|bucket| {
            bucket
                .iter()
                .find(|(source_rule, _)| dfa_mask_equivalent(&rule_dfas[*source_rule], dfa))
        }) {
            for (state_idx, mask) in cached.iter().enumerate() {
                masks.insert((rule_idx as u32, state_idx as u32), mask.clone());
            }
            continue;
        }

        let mut rule_masks = Vec::with_capacity(dfa.fsm.num_states());

        for state_idx in 0..dfa.fsm.num_states() {
            let dfa_state = StateId(state_idx as u32);

            let edges = dfa.fsm.edges(dfa_state);
            if edges.is_empty() && !dfa.ends.get(state_idx).copied().unwrap_or(false) {
                rule_masks.push(Arc::new(AdaptiveTokenMask {
                    accepted_mask: vec![0u32; bitmask_words],
                    undecided: false,
                }));
                continue;
            }

            let offset = state_action_offsets[rule_idx] as usize;
            let flags = state_actions[offset + state_idx].flags;
            let state_has_rule_ref = flags.has_rule_ref();
            let only_rule_ref = !flags.has_char_edges() && state_has_rule_ref;

            rule_masks.push(Arc::new(if only_rule_ref {
                AdaptiveTokenMask {
                    accepted_mask: vec![0u32; bitmask_words],
                    undecided: !tokenizer_info.sorted_token_ids().is_empty(),
                }
            } else {
                classify_tokens(
                    dfa,
                    dfa_state,
                    tokenizer_info,
                    &shared,
                    &state_actions[offset..],
                )
            }));
        }

        for (state_idx, mask) in rule_masks.iter().enumerate() {
            masks.insert((rule_idx as u32, state_idx as u32), mask.clone());
        }
        dfa_cache
            .entry(dfa_hash)
            .or_default()
            .push((rule_idx, rule_masks));
    }

    Ok(masks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn a_compilation_waiting_for_a_cpu_uses_none_of_its_time() {
        let before = thread_time().unwrap();
        std::thread::sleep(Duration::from_millis(300));
        let waited = thread_time().unwrap();
        assert!(waited - before < Duration::from_millis(100));
        let mut sum = 0u64;
        while thread_time().unwrap() < waited + Duration::from_millis(5) {
            sum = std::hint::black_box(sum + 1);
        }
        assert!(sum > 0, "work counts");
    }

    /// Every string of one to three of these, longest first, so no token is
    /// next to its prefixes but by the sort.
    fn vocabulary() -> Arc<Tokenizer> {
        let letters = ["{", "}", "\"", ":", ",", " ", "\n", "a", "b", "1", "-", "é"];
        let one: Vec<String> = letters.iter().map(ToString::to_string).collect();
        let longer = |of: &[String]| -> Vec<String> {
            of.iter()
                .flat_map(|head| letters.iter().map(move |tail| format!("{head}{tail}")))
                .collect()
        };
        let two = longer(&one);
        let vocab: Vec<String> = [longer(&two), two, one].concat();
        Arc::new(Tokenizer::from_vocab(&vocab))
    }

    #[test]
    fn the_vocabulary_walked_whole_is_sorted_as_its_tokens_read_one_by_one() {
        let json = r#"root ::= value
value ::= "{" ws (pair (ws "," ws pair)* ws)? "}" | string | "-"? [0-9]+
pair ::= string ws ":" ws value
string ::= "\"" [^"\n]* "\""
ws ::= [ \n]{0,3}"#;
        let tokenizer = vocabulary();
        let (mut states, mut undecided) = (0, 0);
        for ebnf in [
            json,
            r#"root ::= "a"* "b""#,
            r#"root ::= "ab" | sub "1"
sub ::= "a" | "aa" sub"#,
            r#"root ::= ([^{] | "{" [^a])* "{a""#,
        ] {
            let grammar = Grammar::from_ebnf(ebnf, "root").unwrap();
            let compiled = CompiledGrammar::new(&grammar, &tokenizer);
            for (&(rule, state), mask) in &compiled.token_masks {
                let dfa = &compiled.rule_dfas[rule as usize];
                let offset = compiled.state_action_offsets[rule as usize] as usize;
                let flags = compiled.state_actions[offset + state as usize].flags;
                let mut want = vec![0u32; mask.accepted_mask.len()];
                let mut some = false;
                for &token in tokenizer.sorted_token_ids() {
                    let bytes = tokenizer.decoded_token_bytes(token).unwrap();
                    if flags.has_rule_ref() && !flags.has_char_edges() {
                        some = true;
                        continue;
                    }
                    let state = StateId(state);
                    match classify_token(dfa, state, bytes, offset, &compiled.state_actions) {
                        TokenClass::Accepted => bitmask::set_bit(&mut want, token as usize),
                        TokenClass::Uncertain => some = true,
                        TokenClass::Rejected => {}
                    }
                }
                assert_eq!(
                    mask.accepted_mask, want,
                    "{ebnf}: rule {rule} state {state}"
                );
                assert_eq!(mask.undecided, some, "{ebnf}: rule {rule} state {state}");
                states += 1;
                undecided += usize::from(some);
            }
        }
        // Both kinds of state were read.
        assert!(
            undecided > 10 && states - undecided > 2,
            "{undecided} of {states}"
        );
    }
}
