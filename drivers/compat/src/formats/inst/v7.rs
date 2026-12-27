//! Single turns of the V7 instruction template.

use super::{BOS, EOS, Format, Ids, TOOL_CALLS, Variant};
use crate::ToolCall;
use inferlet::pieces::{Pieces, Span};

impl Variant {
    /// Opens a V7 chat without tools at `time` (unix seconds); later turns do not check this.
    pub fn open(
        &self,
        p: &mut Pieces,
        system: Option<&str>,
        tools: &[String],
        time: u64,
    ) -> Result<(), String> {
        if self.format != Format::V7 || !tools.is_empty() {
            return Err("single turns require V7 without tools".into());
        }
        let default =
            (system.is_none() && !self.default_system.is_empty()).then(|| self.default_text(time));
        self.opening(p, default.as_deref());
        if let Some(text) = system {
            self.system(p, text);
        }
        Ok(())
    }

    pub(super) fn opening(&self, p: &mut Pieces, default: Option<&str>) {
        p.control(BOS);
        if let Some(text) = default {
            p.control("[SYSTEM_PROMPT]")
                .control(text)
                .control("[/SYSTEM_PROMPT]")
                .close();
        }
    }

    pub fn system(&self, p: &mut Pieces, text: &str) {
        p.control("[SYSTEM_PROMPT]")
            .data(text)
            .control("[/SYSTEM_PROMPT]")
            .close();
    }

    /// Join adjacent user messages with a blank line before writing; pictures precede text.
    pub fn user(&self, p: &mut Pieces, text: &str, pictures: &[Span]) {
        self.user_parts(p, &[(pictures, text)]);
    }

    pub(super) fn user_parts(&self, p: &mut Pieces, parts: &[(&[Span], impl AsRef<str>)]) {
        p.control("[INST]");
        for (pictures, text) in parts {
            for span in *pictures {
                p.span(span.clone());
            }
            p.data(text.as_ref());
        }
        p.control("[/INST]");
    }

    /// A V7 answer; the template does not replay separate reasoning.
    pub fn assistant_parts(
        &self,
        p: &mut Pieces,
        _thought: &str,
        answer: &str,
        calls: &[ToolCall],
        _current: bool,
    ) -> Result<(), String> {
        if !calls.is_empty() {
            return Err("single turns write no calls".into());
        }
        assistant(p, answer, &[], &mut Ids::default());
        Ok(())
    }

    pub fn cue(&self, p: &mut Pieces, _thinking: bool) {
        p.close();
    }

    pub fn cue_opens(&self, _thinking: bool) -> bool {
        false
    }
}

pub(super) fn assistant(p: &mut Pieces, answer: &str, calls: &[&ToolCall], ids: &mut Ids) {
    p.data(answer);
    if !calls.is_empty() {
        p.control(TOOL_CALLS);
        super::calls(p, calls, ids);
    }
    p.control(EOS).close();
}
