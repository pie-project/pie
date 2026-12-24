//! The grammar a request holds its answer to, as far as it is no family's
//! own: a forced call's tools, a `response_format`'s document or structural
//! tag, and the rules that join them. A family writes its calls' grammar
//! (and holds a document its own way where its turns ask it); the rest is
//! here.

use crate::{ChatRequest, ResponseFormat, StructuralTag, ToolChoice};
use inferlet::grammar::Grammar;
use inferlet::guide::Guide;
use inferlet::trigger::{self, Trigger};

/// A call `tool_choice` forces.
pub struct Forced {
    /// The tools the call may name.
    pub callable: Vec<String>,
    /// A tool named is called once; `required` may call several times.
    pub one: bool,
}

impl Forced {
    /// The tools the call may name, of which there must be one.
    pub fn tools(&self) -> Result<&[String], String> {
        if self.callable.is_empty() {
            return Err("tool_choice names a tool that is not in `tools`".into());
        }
        Ok(&self.callable)
    }
}

/// The call `req` forces, if it forces one; a `response_format` cannot
/// also constrain it.
pub fn forced(req: &ChatRequest) -> Result<Option<Forced>, String> {
    if !req.forces_tool_call() {
        return Ok(None);
    }
    if req.response_format != ResponseFormat::Text {
        return Err(
            "a forced tool call and a response_format cannot both constrain one response".into(),
        );
    }
    Ok(Some(Forced {
        callable: req.callable_tools(),
        one: matches!(req.tool_choice, ToolChoice::Named(_)),
    }))
}

/// The schema of `json_object`: any object, where the host's own JSON grammar
/// takes any value.
const ANY_OBJECT: &str = r#"{"type": "object", "additionalProperties": true}"#;

/// What a `response_format` holds the answer to.
pub enum Format<'a> {
    /// Nothing: the answer is free.
    Text,
    /// Documents its triggers open, a structural tag (validated).
    Tag(&'a StructuralTag),
    /// One document, the whole answer.
    Document(Grammar),
}

/// What `req`'s `response_format` holds the answer to.
pub fn format(req: &ChatRequest) -> Result<Format<'_>, String> {
    Ok(match &req.response_format {
        ResponseFormat::Text => Format::Text,
        ResponseFormat::StructuralTag(tag) => {
            tag.validate()?;
            Format::Tag(tag)
        }
        ResponseFormat::JsonObject => Format::Document(schema(ANY_OBJECT)?),
        ResponseFormat::JsonSchema(stated) => Format::Document(schema(stated)?),
    })
}

fn schema(schema: &str) -> Result<Grammar, String> {
    Grammar::from_json_schema(schema).map_err(|e| format!("response_format schema: {e:?}"))
}

/// A structural tag's guide, each document able to end at `ends`.
pub fn tag(tag: &StructuralTag, ends: Vec<u32>) -> Guide {
    let structures = tag
        .structures
        .iter()
        .map(|s| trigger::Structure {
            begin: s.begin.clone(),
            schema: s.schema.clone(),
            end: s.end.clone(),
        })
        .collect();
    Guide::by(Trigger::new(structures, tag.triggers.clone(), ends))
}

/// The grammar a family's call grammar `source` writes.
pub fn calls(source: &str) -> Result<Grammar, String> {
    Grammar::from_ebnf(source).map_err(|e| format!("tool grammar: {e:?}"))
}

/// A packed bitmask of `words` words that allows `ids` alone.
pub fn only(ids: &[u32], words: usize) -> Vec<u32> {
    let mut mask = vec![0; words];
    for &id in ids {
        mask[id as usize / 32] |= 1 << (id % 32);
    }
    mask
}

/// The guide of `req`'s `response_format` alone, its turn ending at
/// `stops`: a document is the whole answer, and a tag's documents can end
/// where the turn could (the host's list named each stop twice, as its
/// stops and its seal).
pub fn formatted(req: &ChatRequest, stops: &[u32]) -> Result<Option<Guide>, String> {
    Ok(match format(req)? {
        Format::Text => None,
        Format::Tag(t) => Some(tag(t, [stops, stops].concat())),
        Format::Document(grammar) => Some(Guide::whole(&grammar, stops)),
    })
}

/// The guide of `req`, its turn ending at `stops`: a forced call held as
/// the family's `call` holds one to the tools it may name (and whether
/// once), else its `response_format`'s ([`formatted`]).
pub fn guide(
    req: &ChatRequest,
    stops: &[u32],
    call: impl FnOnce(&[String], bool) -> Result<Guide, String>,
) -> Result<Option<Guide>, String> {
    match forced(req)? {
        Some(forced) => call(forced.tools()?, forced.one).map(Some),
        None => formatted(req, stops),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_forced_call_refuses_a_response_format_and_wants_a_tool() {
        let mut req = ChatRequest::new(Vec::new());
        assert!(forced(&req).unwrap().is_none());
        req.tool_choice = ToolChoice::Required;
        let call = forced(&req).unwrap().unwrap();
        assert!(!call.one);
        assert!(call.tools().unwrap_err().contains("not in `tools`"));
        req.response_format = ResponseFormat::JsonObject;
        assert!(forced(&req).is_err_and(|e| e.contains("both constrain")));
    }

    #[test]
    fn a_text_format_holds_nothing() {
        let req = ChatRequest::new(Vec::new());
        assert!(matches!(format(&req), Ok(Format::Text)));
    }

    #[test]
    fn a_json_object_is_any_object_and_nothing_else() {
        let bytes = std::sync::Arc::new(tokenizer::Tokenizer::from_vocab(&[]));
        let object = grammar::compiler::GrammarCompiler::new(bytes)
            .compile_json_schema(ANY_OBJECT, &Default::default())
            .unwrap();
        let admits = |text: &str| {
            let mut m = grammar::matcher::GrammarMatcher::with_compiled(object.clone(), vec![], 0);
            m.accept_string(text) && m.can_terminate()
        };
        for text in [
            "{}",
            r#"{"a": "b"}"#,
            "{\n  \"a\": [1, {\"b\": null}, \"c\"],\n  \"d\": {\"e\": -1.5e3, \"f\": []}\n}",
        ] {
            assert!(admits(text), "{text}");
        }
        for text in [
            " {}",
            r#""a""#,
            "[]",
            r#"[{"a": 1}]"#,
            "1",
            "null",
            r#"{"a"}"#,
            "{",
        ] {
            assert!(!admits(text), "{text}");
        }
    }
}
