//! A grammar that holds only after a trigger: structural tags, as vLLM and
//! SGLang serve them for tool calling.
//!
//! Generation runs free until the text it makes contains one of the
//! triggers. The structures whose `begin` starts with that trigger are the
//! candidates: the rest of the `begin` is forced, then the structure's JSON
//! Schema holds, then its `end` is forced, and generation is free again,
//! watching for the next trigger. A structure's schema lets go as soon as
//! its grammar could end (an object at its closing brace), so a schema
//! whose documents can grow past a complete one (a bare number) is cut at
//! the first.
//!
//! The grammars only see tokens, never text. A trigger whose token runs on
//! past the whole `begin` into the schema leaves that occurrence free: what
//! it ran on with cannot be fed to the schema's matcher.
//!
//! Plain state ([`Trigger`]) and free functions over it. A driver asks
//! [`mask`] before each fire (an empty mask while free: any token) and
//! hands each sampled token to [`accept`]. The text logic is pure
//! ([`scan`], [`narrow`]); the matchers are the host's.

use crate::grammar::{Grammar, Matcher};
use crate::mask::bit_allowed;

/// One structure a trigger may open.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Structure {
    pub begin: String,
    /// A JSON Schema document.
    pub schema: String,
    pub end: String,
}

enum Phase {
    /// Unconstrained; `tail` is the text since the last structure, as much
    /// of it as could still hold the start of a trigger.
    Free {
        tail: String,
    },
    /// The rest of a `begin`: `candidates` are the structures with their
    /// rests, `tokens` what was sampled toward them.
    Begin {
        candidates: Vec<(usize, String)>,
        matcher: Matcher,
        tokens: Vec<u32>,
    },
    Schema {
        structure: usize,
        matcher: Matcher,
    },
    /// A structure's `end`.
    End {
        matcher: Matcher,
    },
}

/// A structural tag in progress.
pub struct Trigger {
    structures: Vec<Structure>,
    triggers: Vec<String>,
    /// The tokens a matcher allows exactly where its grammar could end (the
    /// model's stop tokens).
    stops: Vec<u32>,
    phase: Phase,
}

impl Trigger {
    #[must_use]
    pub fn new(structures: Vec<Structure>, triggers: Vec<String>, stops: Vec<u32>) -> Self {
        Self {
            structures,
            triggers,
            stops,
            phase: Phase::Free {
                tail: String::new(),
            },
        }
    }
}

/// Whether a grammar holds the next token.
#[must_use]
pub fn constrained(t: &Trigger) -> bool {
    !matches!(t.phase, Phase::Free { .. })
}

/// The tokens allowed next as a packed bitmask, empty for any.
#[must_use]
pub fn mask(t: &Trigger) -> Vec<u32> {
    match &t.phase {
        Phase::Free { .. } => Vec::new(),
        Phase::Begin { matcher, .. } | Phase::Schema { matcher, .. } | Phase::End { matcher } => {
            matcher.mask()
        }
    }
}

/// Advance past a sampled `token`.
pub fn accept(t: &mut Trigger, token: u32) -> Result<(), String> {
    let phase = std::mem::replace(
        &mut t.phase,
        Phase::Free {
            tail: String::new(),
        },
    );
    t.phase = match phase {
        Phase::Free { tail } => {
            let text = decode(&[token]);
            match scan(&t.triggers, &t.structures, tail, &text) {
                Scan::Free(tail) => Phase::Free { tail },
                Scan::Opened(candidates) => begin(t, candidates)?,
            }
        }
        Phase::Begin {
            candidates,
            matcher,
            mut tokens,
        } => {
            take(&matcher, token)?;
            tokens.push(token);
            let spelled = decode(&tokens);
            match narrow(candidates, &spelled) {
                Narrowed::Spelled(structure) => schema(t, structure)?,
                Narrowed::Toward(candidates) => Phase::Begin {
                    candidates,
                    matcher,
                    tokens,
                },
            }
        }
        Phase::Schema { structure, matcher } => {
            take(&matcher, token)?;
            if complete(&t.stops, &matcher) {
                end(t, structure)?
            } else {
                Phase::Schema { structure, matcher }
            }
        }
        Phase::End { matcher } => {
            take(&matcher, token)?;
            if complete(&t.stops, &matcher) {
                Phase::Free {
                    tail: String::new(),
                }
            } else {
                Phase::End { matcher }
            }
        }
    };
    Ok(())
}

/// What free text did.
#[derive(Debug, PartialEq, Eq)]
pub enum Scan {
    /// No trigger yet: the tail that could still start one.
    Free(String),
    /// A trigger: the structures it may open, each with the rest of its
    /// `begin` past what the text spelled.
    Opened(Vec<(usize, String)>),
}

/// `text` freshly generated in the free phase, after `tail`: the earliest
/// trigger (the longest of those at one place) opens its structures.
#[must_use]
pub fn scan(triggers: &[String], structures: &[Structure], mut tail: String, text: &str) -> Scan {
    tail.push_str(text);
    let found = triggers
        .iter()
        .filter_map(|trigger| tail.find(trigger.as_str()).map(|at| (at, trigger)))
        .min_by_key(|&(at, trigger)| (at, std::cmp::Reverse(trigger.len())));
    let Some((at, trigger)) = found else {
        // Only the end can still be the start of a trigger.
        let longest = triggers.iter().map(String::len).max().unwrap_or(0);
        let mut cut = tail.len().saturating_sub(longest.saturating_sub(1));
        while !tail.is_char_boundary(cut) {
            cut -= 1;
        }
        return Scan::Free(tail[cut..].to_string());
    };
    let opened = &tail[at..];
    Scan::Opened(
        structures
            .iter()
            .enumerate()
            .filter(|(_, s)| s.begin.starts_with(trigger.as_str()))
            .filter_map(|(i, s)| {
                s.begin
                    .strip_prefix(opened)
                    .map(|rest| (i, rest.to_string()))
            })
            .collect(),
    )
}

/// What a `begin`'s tokens spelled.
#[derive(Debug, PartialEq, Eq)]
pub enum Narrowed {
    /// The whole rest of this structure's `begin`.
    Spelled(usize),
    /// The candidates still on their way.
    Toward(Vec<(usize, String)>),
}

/// The candidates past `spelled`, what the tokens toward a `begin` decoded to.
#[must_use]
pub fn narrow(candidates: Vec<(usize, String)>, spelled: &str) -> Narrowed {
    match candidates.iter().find(|(_, rest)| rest == spelled) {
        Some(&(structure, _)) => Narrowed::Spelled(structure),
        None => Narrowed::Toward(
            candidates
                .into_iter()
                .filter(|(_, rest)| rest.starts_with(spelled))
                .collect(),
        ),
    }
}

/// Toward the rest of a candidate `begin`: a structure whose `begin` the
/// trigger already spelled opens its schema; none left leaves the
/// occurrence free.
fn begin(t: &Trigger, candidates: Vec<(usize, String)>) -> Result<Phase, String> {
    if let Some(&(structure, _)) = candidates.iter().find(|(_, rest)| rest.is_empty()) {
        return schema(t, structure);
    }
    if candidates.is_empty() {
        return Ok(Phase::Free {
            tail: String::new(),
        });
    }
    let rests: Vec<&str> = candidates.iter().map(|(_, rest)| rest.as_str()).collect();
    Ok(Phase::Begin {
        matcher: literal(&rests)?,
        candidates,
        tokens: Vec::new(),
    })
}

fn schema(t: &Trigger, structure: usize) -> Result<Phase, String> {
    let grammar = Grammar::from_json_schema(&t.structures[structure].schema)
        .map_err(|e| format!("structural tag schema: {e:?}"))?;
    Ok(Phase::Schema {
        structure,
        matcher: Matcher::new(&grammar),
    })
}

/// Past a structure's schema: its `end`, or free where it has none.
fn end(t: &Trigger, structure: usize) -> Result<Phase, String> {
    let end = &t.structures[structure].end;
    if end.is_empty() {
        return Ok(Phase::Free {
            tail: String::new(),
        });
    }
    Ok(Phase::End {
        matcher: literal(&[end.as_str()])?,
    })
}

/// A matcher over exactly one of `alternatives`.
fn literal(alternatives: &[&str]) -> Result<Matcher, String> {
    let body: Vec<String> = alternatives.iter().map(|a| ebnf_literal(a)).collect();
    let grammar = Grammar::from_ebnf(&format!("root ::= {}", body.join(" | ")))
        .map_err(|e| format!("structural tag literal: {e:?}"))?;
    Ok(Matcher::new(&grammar))
}

fn take(matcher: &Matcher, token: u32) -> Result<(), String> {
    matcher
        .accept_tokens(&[token])
        .map_err(|e| format!("token {token} rejected: {e:?}"))
}

/// Whether `matcher`'s grammar could end here.
fn complete(stops: &[u32], matcher: &Matcher) -> bool {
    let mask = matcher.mask();
    stops.iter().any(|&stop| bit_allowed(&mask, stop as usize))
}

fn decode(tokens: &[u32]) -> String {
    crate::model::decode(tokens).unwrap_or_default()
}

/// `text` as an EBNF string literal.
#[must_use]
pub fn ebnf_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tag() -> (Vec<String>, Vec<Structure>) {
        let s = |begin: &str| Structure {
            begin: begin.into(),
            schema: "{}".into(),
            end: "</function>".into(),
        };
        (
            vec!["<function=".into()],
            vec![s("<function=get_weather>"), s("<function=get_time>")],
        )
    }

    #[test]
    fn free_text_keeps_only_what_could_start_a_trigger() {
        let (triggers, structures) = tag();
        assert_eq!(
            scan(&triggers, &structures, String::new(), "hello <func"),
            Scan::Free("llo <func".into())
        );
    }

    #[test]
    fn a_trigger_opens_the_structures_it_begins() {
        let (triggers, structures) = tag();
        assert_eq!(
            scan(&triggers, &structures, "x <func".into(), "tion=get"),
            Scan::Opened(vec![(0, "_weather>".into()), (1, "_time>".into())])
        );
        assert_eq!(
            scan(
                &triggers,
                &structures,
                String::new(),
                "<function=get_time>{"
            ),
            Scan::Opened(Vec::new()),
            "a trigger run on into the schema leaves the occurrence free"
        );
    }

    #[test]
    fn a_begin_narrows_to_the_structure_it_spells() {
        let candidates = vec![(0, "_weather>".to_string()), (1, "_time>".to_string())];
        assert_eq!(
            narrow(candidates.clone(), "_w"),
            Narrowed::Toward(vec![(0, "_weather>".into())])
        );
        assert_eq!(narrow(candidates, "_time>"), Narrowed::Spelled(1));
    }

    #[test]
    fn a_literal_escapes_what_ebnf_reads() {
        assert_eq!(ebnf_literal("a\"b\\\n\u{1}"), "\"a\\\"b\\\\\\n\\x01\"");
    }
}
