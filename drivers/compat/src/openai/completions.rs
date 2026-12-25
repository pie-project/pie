//! OpenAI legacy Completions (`POST /v1/completions`): the prompt is
//! continued verbatim, with no chat template.
//!
//! Supported: `prompt` (one string, or a one-element array), `max_tokens`
//! (default 16), `temperature`, `speculative` (as chat completions take
//! it), `top_p`, `top_k`, `stop`, `seed`, `echo`,
//! the penalties, `stream`, `stream_options.include_usage`, `ignore_eos`
//! (vLLM's and SGLang's extension), vLLM's `min_tokens` and `min_p`, `n`,
//! vLLM's `response_format` (as chat completions take it, `structural_tag`
//! among them),
//! and `logprobs` (an integer, up to 20: the legacy `tokens`,
//! `token_logprobs`, `top_logprobs`, `text_offset` lists).
//!
//! With `echo`, `logprobs` covers the prompt too, as OpenAI's did: the
//! echoed text's tokens come first, scored under the tokens before them,
//! the first `null` where nothing precedes it (a model whose raw prompts
//! open on a prefix such as BOS scores even the first). vLLM's
//! `prompt_logprobs` (an integer, unstreamed) puts every prompt token, the
//! prefix among them, in a choice's `prompt_logprobs` in vLLM's shape.
//! Either costs a prefill read out row by row, apart from the prefix cache.
//!
//! A prompt may be token ids (one array, or an array of one array), used as
//! they are.
//!
//! Refused with 400: more than one prompt, `echo` on token ids, `suffix` and
//! a non-empty `logit_bias`. Anything a thinking model emits as a thinking block is returned
//! as text: this API has no other place for it.

use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    PendingIds, alternatives, choices, invalid, no_logit_bias, stop_reason, stop_sequences,
    usage_of,
};
use crate::error::ApiError;
use crate::reply::{Finish, Finished, Host, Logprob, Token};
use crate::request::{ChatRequest, Options};
use crate::sse::SseEvent;

#[derive(Deserialize, Default)]
#[serde(default)]
struct Body {
    prompt: Option<Value>,
    max_tokens: Option<usize>,
    min_tokens: usize,
    ignore_eos: bool,
    temperature: Option<f32>,
    speculative: Option<bool>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    stop: Option<Value>,
    stop_token_ids: Option<Vec<u32>>,
    include_stop_str_in_output: bool,
    response_format: Option<Value>,
    seed: Option<i64>,
    n: Option<u32>,
    logprobs: Option<Value>,
    logprobs_mode: Option<String>,
    prompt_logprobs: Option<i64>,
    min_p: Option<f32>,
    echo: bool,
    suffix: Option<String>,
    stream: bool,
    stream_options: Option<StreamOptions>,
    return_token_ids: bool,
    return_tokens_as_token_ids: bool,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    logit_bias: Option<Value>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct StreamOptions {
    include_usage: bool,
}

/// The normalized request: the prompt and its echo, the legacy logprobs and
/// vLLM's `prompt_logprobs` in [`ChatRequest::options`].
pub(crate) fn parse(body: Value) -> Result<ChatRequest, ApiError> {
    let body: Body =
        serde_json::from_value(body).map_err(|e| invalid(format!("request body: {e}"), None))?;
    let ids = |items: &[Value]| -> Option<Vec<u32>> {
        items
            .iter()
            .map(|v| v.as_u64().and_then(|t| u32::try_from(t).ok()))
            .collect()
    };
    let (prompt, prompt_tokens) = match body.prompt {
        None | Some(Value::Null) => (String::new(), None),
        Some(Value::String(s)) => (s, None),
        Some(Value::Array(items)) => match items.as_slice() {
            [Value::String(s)] => (s.clone(), None),
            [] => (String::new(), None),
            [Value::Array(one)] => match ids(one) {
                Some(tokens) => (String::new(), Some(tokens)),
                None => return Err(invalid("token ids must be integers", Some("prompt"))),
            },
            items if items.iter().all(Value::is_number) => match ids(items) {
                Some(tokens) => (String::new(), Some(tokens)),
                None => return Err(invalid("token ids must be integers", Some("prompt"))),
            },
            _ => {
                return Err(invalid(
                    "only one prompt per request is supported",
                    Some("prompt"),
                ));
            }
        },
        Some(_) => return Err(invalid("`prompt` must be a string", Some("prompt"))),
    };
    if prompt_tokens.is_some() && body.echo {
        return Err(invalid(
            "`echo` with a token-array prompt is not supported",
            Some("echo"),
        ));
    }
    let n = choices(body.n)?;
    let logprobs = match body.logprobs {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .and_then(|k| u32::try_from(k).ok())
                .ok_or_else(|| invalid("`logprobs` must be an integer", Some("logprobs")))?,
        ),
    };
    no_logit_bias(&body.logit_bias)?;
    if body.suffix.is_some() {
        return Err(invalid("`suffix` is not supported", Some("suffix")));
    }
    let mut req = ChatRequest::new(Vec::new());
    match prompt_tokens {
        Some(tokens) => req.prompt_tokens = Some(tokens),
        None => req.raw_prompt = Some(prompt.clone()),
    }
    req.stream = body.stream;
    req.return_token_ids = body.return_token_ids;
    req.max_tokens = body.max_tokens.unwrap_or(16);
    req.ignore_eos = body.ignore_eos;
    if req.max_tokens == 0 {
        return Err(invalid("max_tokens must be at least 1", Some("max_tokens")));
    }
    req.min_tokens = body.min_tokens;
    if let Some(t) = body.temperature {
        req.sampling.temperature = Some(t);
    }
    if let Some(enabled) = body.speculative {
        req.sampling.speculative = enabled;
        // Asked for outright, it holds above temperature zero too.
        req.sampling.speculative_sampled = enabled;
    }
    if let Some(p) = body.top_p {
        req.sampling.top_p = Some(p);
    }
    if let Some(k) = body.top_k {
        req.sampling.top_k = Some(k);
    }
    if let Some(p) = body.presence_penalty {
        req.sampling.presence_penalty = p;
    }
    if let Some(p) = body.frequency_penalty {
        req.sampling.frequency_penalty = p;
    }
    if let Some(p) = body.repetition_penalty {
        req.sampling.repetition_penalty = p;
    }
    if let Some(p) = body.min_p {
        req.sampling.min_p = p;
    }
    req.sampling.logprobs = logprobs;
    req.sampling.logprobs_mode = super::logprobs_mode(body.logprobs_mode)?;
    let echo_logprobs = logprobs.filter(|_| body.echo);
    let prompt_logprobs = super::prompt_logprobs(body.prompt_logprobs, body.stream)?;
    req.sampling.prompt_logprobs = echo_logprobs.max(prompt_logprobs);
    if let Some(seed) = body.seed {
        req.sampling.set_seed(seed);
    }
    req.sampling.validate().map_err(|e| invalid(e, None))?;
    req.stop = stop_sequences(body.stop)?;
    req.stop_token_ids = body.stop_token_ids.unwrap_or_default();
    req.include_stop_str_in_output = body.include_stop_str_in_output;
    req.response_format = super::response_format(body.response_format)?;
    req.options = Options {
        n,
        include_usage: body.stream_options.is_some_and(|o| o.include_usage),
        tokens_as_ids: body.return_tokens_as_token_ids,
        echo: body.echo,
        legacy_logprobs: logprobs,
        prompt_logprobs,
        prompt,
        include_thoughts: false,
    };
    Ok(req)
}

fn finish_reason(finish: Finish) -> &'static str {
    match finish {
        Finish::Stop | Finish::StopSequence | Finish::ToolCalls => "stop",
        Finish::Length => "length",
        Finish::Abort => "abort",
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Ids {
    id: String,
    created: u64,
    model: String,
}

impl Ids {
    fn of(host: &Host) -> Self {
        Self {
            id: format!("cmpl-{}", host.short_id),
            created: host.created,
            model: host.model.clone(),
        }
    }

    fn chunk(&self, index: u32, text: &str, finish: Option<&str>, logprobs: Value) -> Value {
        json!({
            "id": self.id,
            "object": "text_completion",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": index, "text": text, "logprobs": logprobs, "finish_reason": finish}],
        })
    }
}

/// The legacy logprobs lists, built a run of tokens at a time: each token,
/// its logprob, its [`alternatives`] and the character its text starts at,
/// `null`s for a token nothing scored.
#[derive(Default)]
struct Legacy {
    as_ids: bool,
    tokens: Vec<String>,
    values: Vec<Value>,
    tops: Vec<Value>,
    offsets: Vec<usize>,
}

impl Legacy {
    fn new(as_ids: bool) -> Self {
        Self {
            as_ids,
            ..Self::default()
        }
    }

    /// `steps` with the first token's text starting at character `offset`,
    /// each with at most `top` alternatives.
    fn push<'a>(
        &mut self,
        steps: impl IntoIterator<Item = (&'a Token, Option<&'a Logprob>)>,
        offset: usize,
        top: usize,
    ) -> &mut Self {
        let mut at = offset;
        for (token, lp) in steps {
            self.offsets.push(at);
            at += token.shown().chars().count();
            self.tokens.push(token.label(self.as_ids));
            let Some(lp) = lp else {
                self.values.push(Value::Null);
                self.tops.push(Value::Null);
                continue;
            };
            let lp = Logprob {
                top: lp.top.iter().take(top).cloned().collect(),
                ..lp.clone()
            };
            let mut alts = serde_json::Map::new();
            for (alt, alt_lp) in alternatives(token, &lp) {
                alts.entry(alt.label(self.as_ids))
                    .or_insert(json!(alt_lp.max(-9999.0)));
            }
            self.values.push(json!(lp.logprob.max(-9999.0)));
            self.tops.push(Value::Object(alts));
        }
        self
    }

    fn sampled(&mut self, steps: &[(Token, Logprob)], offset: usize) -> &mut Self {
        let top = steps.first().map_or(0, |(_, lp)| lp.top.len());
        self.push(steps.iter().map(|(t, lp)| (t, Some(lp))), offset, top)
    }

    fn json(&mut self) -> Value {
        let this = std::mem::take(self);
        json!({"tokens": this.tokens, "token_logprobs": this.values, "top_logprobs": this.tops, "text_offset": this.offsets})
    }
}

/// The echoed prompt is scored for the legacy lists.
fn echo_logprobs(options: &Options) -> Option<u32> {
    options.legacy_logprobs.filter(|_| options.echo)
}

/// The echoed prompt's tokens and their scores: the prompt's, past the
/// model's prefix, which the echoed text does not spell.
fn echoed(prompt: &[(Token, Option<Logprob>)], prefix: usize) -> &[(Token, Option<Logprob>)] {
    prompt.get(prefix..).unwrap_or_default()
}

/// Legacy logprobs over sampled `steps`, the first token's text starting at
/// character `offset`.
fn legacy_logprobs(options: &Options, steps: &[(Token, Logprob)], offset: usize) -> Value {
    Legacy::new(options.tokens_as_ids)
        .sampled(steps, offset)
        .json()
}

/// Legacy logprobs over the echoed prompt (where scored), then the sampled
/// `steps` after the echoed text.
fn echoed_legacy_logprobs(
    options: &Options,
    prefix: usize,
    prompt: &[(Token, Option<Logprob>)],
    steps: &[(Token, Logprob)],
) -> Value {
    let mut legacy = Legacy::new(options.tokens_as_ids);
    if let Some(top) = echo_logprobs(options) {
        let prompt = echoed(prompt, prefix)
            .iter()
            .map(|(t, lp)| (t, lp.as_ref()));
        legacy.push(prompt, 0, top as usize);
    }
    legacy.sampled(steps, text_offset(options)).json()
}

/// Where a choice's generated text starts, in characters: after the prompt
/// where it is echoed.
fn text_offset(options: &Options) -> usize {
    if options.echo {
        options.prompt.chars().count()
    } else {
        0
    }
}

/// One choice's stream: its chunks under its index.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Stream {
    ids: Ids,
    index: u32,
    options: Options,
    prefix: usize,
    asked: bool,
    token_ids: bool,
    offset: usize,
    pending: Vec<(Token, Logprob)>,
    pending_ids: PendingIds,
}

impl Stream {
    pub(crate) fn new(req: &ChatRequest, host: &Host) -> Self {
        Self {
            ids: Ids::of(host),
            index: req.choice,
            options: req.options.clone(),
            prefix: host.prefix_tokens,
            asked: req.sampling.logprobs.is_some(),
            token_ids: req.return_token_ids,
            offset: text_offset(&req.options),
            pending: Vec::new(),
            pending_ids: PendingIds::default(),
        }
    }

    fn send(&mut self, mut chunk: Value) -> Vec<SseEvent> {
        if self.token_ids {
            self.pending_ids.attach(&mut chunk, true);
        }
        vec![SseEvent::data(chunk)]
    }

    /// An echo the prompt's scores do not wait for goes out first.
    pub(crate) fn start(&mut self) -> Vec<SseEvent> {
        if self.options.echo && echo_logprobs(&self.options).is_none() {
            return vec![SseEvent::data(self.ids.chunk(
                self.index,
                &self.options.prompt,
                None,
                Value::Null,
            ))];
        }
        Vec::new()
    }

    pub(crate) fn content(&mut self, piece: &str) -> Vec<SseEvent> {
        let logprobs = if self.asked {
            let lp = legacy_logprobs(&self.options, &self.pending, self.offset);
            self.pending.clear();
            lp
        } else {
            Value::Null
        };
        self.offset += piece.chars().count();
        let chunk = self.ids.chunk(self.index, piece, None, logprobs);
        self.send(chunk)
    }

    pub(crate) fn logprobs(&mut self, steps: &[(Token, Logprob)]) {
        self.pending.extend_from_slice(steps);
    }

    /// Scored, the echo waits for its scores, which come before any token.
    pub(crate) fn prompt_logprobs(&mut self, prompt: &[(Token, Option<Logprob>)]) -> Vec<SseEvent> {
        if echo_logprobs(&self.options).is_none() {
            return Vec::new();
        }
        let logprobs = echoed_legacy_logprobs(&self.options, self.prefix, prompt, &[]);
        let chunk = self
            .ids
            .chunk(self.index, &self.options.prompt, None, logprobs);
        self.send(chunk)
    }

    pub(crate) fn prompt_tokens(&mut self, prompt: &[u32]) {
        self.pending_ids.prompt = Some(prompt.to_vec());
    }

    pub(crate) fn tokens(&mut self, tokens: &[u32]) {
        self.pending_ids.tokens.extend_from_slice(tokens);
    }

    pub(crate) fn finish(&mut self, outcome: &Finished) -> Vec<SseEvent> {
        let logprobs = if self.asked {
            legacy_logprobs(&self.options, &self.pending, self.offset)
        } else {
            Value::Null
        };
        let mut last = self.ids.chunk(
            self.index,
            "",
            Some(finish_reason(outcome.finish)),
            logprobs,
        );
        last["choices"][0]["stop_reason"] = stop_reason(outcome);
        self.send(last)
    }
}

/// The frames that end a streamed reply, after every choice finished.
pub(crate) fn done(req: &ChatRequest, host: &Host, outcomes: &[Finished]) -> Vec<SseEvent> {
    let ids = Ids::of(host);
    let mut frames = Vec::new();
    if req.options.include_usage {
        frames.push(SseEvent::data(json!({
            "id": ids.id, "object": "text_completion", "created": ids.created, "model": ids.model,
            "choices": [], "usage": usage_of(outcomes),
        })));
    }
    frames.push(SseEvent::raw("[DONE]"));
    frames
}

/// The `text_completion` body of every choice, in order.
pub(crate) fn body(req: &ChatRequest, host: &Host, outcomes: &[Finished]) -> String {
    let ids = Ids::of(host);
    let options = &req.options;
    let asked = req.sampling.logprobs.is_some();
    let total = usage_of(outcomes);
    // Only the first choice scored the prompt ([`ChatRequest::choice_request`]).
    let first_scored = outcomes
        .first()
        .map(|o| o.prompt_logprobs.clone())
        .unwrap_or_default();
    let scored = &first_scored;
    let choices: Vec<Value> = outcomes
        .iter()
        .zip(0u32..)
        .map(|(outcome, index)| {
            let text = if options.echo {
                format!("{}{}", options.prompt, outcome.content)
            } else {
                outcome.content.clone()
            };
            let logprobs = if asked {
                echoed_legacy_logprobs(options, host.prefix_tokens, scored, &outcome.logprobs)
            } else {
                Value::Null
            };
            let mut choice = json!({"index": index, "text": text, "logprobs": logprobs, "finish_reason": finish_reason(outcome.finish), "stop_reason": stop_reason(outcome)});
            if let Some(top) = options.prompt_logprobs {
                choice["prompt_logprobs"] = super::vllm_prompt_logprobs(scored, top as usize);
            }
            if req.return_token_ids {
                choice["prompt_token_ids"] = json!(outcome.prompt_token_ids);
                choice["token_ids"] = json!(outcome.token_ids);
            }
            choice
        })
        .collect();
    json!({
        "id": ids.id,
        "object": "text_completion",
        "created": ids.created,
        "model": ids.model,
        "choices": choices,
        "usage": total,
    })
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::ResponseFormat;

    #[test]
    fn an_echo_with_logprobs_scores_the_prompt_with_as_many_alternatives() {
        let req = parse(json!({"prompt": "Hi", "echo": true, "logprobs": 3})).unwrap();
        assert_eq!(req.sampling.prompt_logprobs, Some(3));
        assert_eq!(echo_logprobs(&req.options), Some(3));
        assert_eq!(req.options.prompt_logprobs, None);
    }

    #[test]
    fn logprobs_without_echo_leave_the_prompt_unscored() {
        for body in [
            json!({"prompt": "Hi", "logprobs": 3}),
            json!({"prompt": "Hi", "echo": true}),
        ] {
            let req = parse(body).unwrap();
            assert_eq!(req.sampling.prompt_logprobs, None);
            assert_eq!(echo_logprobs(&req.options), None);
        }
    }

    #[test]
    fn prompt_logprobs_beside_an_echo_score_with_the_wider_of_the_two() {
        let req = parse(json!({
            "prompt": "Hi", "echo": true, "logprobs": 2, "prompt_logprobs": 5,
        }))
        .unwrap();
        assert_eq!(req.sampling.prompt_logprobs, Some(5));
        assert_eq!(echo_logprobs(&req.options), Some(2));
        assert_eq!(req.options.prompt_logprobs, Some(5));
    }

    #[test]
    fn a_structural_tag_reads_its_structures_and_triggers() {
        let req = parse(json!({
            "prompt": "Hi",
            "response_format": {
                "type": "structural_tag",
                "structures": [{"begin": "<function=f>", "schema": {"type": "object"}, "end": "</function>"}],
                "triggers": ["<function="],
            },
        }))
        .unwrap();
        let ResponseFormat::StructuralTag(tag) = req.response_format else {
            panic!("not a structural tag");
        };
        assert_eq!(tag.triggers, vec!["<function=".to_string()]);
        assert_eq!(tag.structures[0].begin, "<function=f>");
        assert_eq!(tag.structures[0].schema, r#"{"type":"object"}"#);
        assert_eq!(tag.structures[0].end, "</function>");
    }

    #[test]
    fn a_structural_tag_without_structures_or_with_a_lone_trigger_is_refused() {
        for format in [
            json!({"type": "structural_tag", "structures": [], "triggers": ["<f"]}),
            json!({"type": "structural_tag", "structures": [{"begin": "<f>", "schema": {}}]}),
            json!({"type": "structural_tag", "structures": [{"begin": "<f>"}], "triggers": ["<f"]}),
            json!({"type": "structural_tag", "structures": [{"begin": "<f>", "schema": {}}], "triggers": ["<g"]}),
            json!({"type": "structural_tag", "format": {"type": "triggered_tags"}}),
        ] {
            assert!(parse(json!({"prompt": "Hi", "response_format": format})).is_err());
        }
    }

    #[test]
    fn prompt_logprobs_streamed_negative_or_past_the_cap_are_refused() {
        for body in [
            json!({"prompt": "Hi", "prompt_logprobs": 1, "stream": true}),
            json!({"prompt": "Hi", "prompt_logprobs": -1}),
            json!({"prompt": "Hi", "prompt_logprobs": 21}),
        ] {
            assert!(parse(body).is_err());
        }
    }
}
