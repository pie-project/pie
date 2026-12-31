//! The normalized chat request every protocol parses its wire format into.

use crate::image::Picture;
use crate::numbers::{self, LARGEST};
use crate::reply::Finish;
use inferlet::pieces::Mark;
use serde::Deserialize;
use serde_json::Value;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    /// A tool's result, replayed after the assistant turn that called it.
    Tool,
}

/// One tool call, as the model emitted it or as the client replays it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    /// The wire-level id: [`crate::call_id`] for a call the model made,
    /// whatever the client sent for a replayed one.
    pub id: String,
    pub name: String,
    /// The arguments as a JSON document.
    pub arguments: String,
}

/// One part of a message's content.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Part {
    Text(String),
    /// A picture: its index in [`Message::images`].
    Image(usize),
    /// A clip: its index in [`Message::clips`].
    Audio(usize),
    /// A video: its index in [`Message::videos`]. A template sees none: each
    /// is pictures and what is said between them by then ([`crate::clips`]).
    Video(usize),
    /// What a model's release writes about a video's frames.
    Said(Mark, String),
}

/// A picture of a message.
#[derive(Clone, Debug)]
pub enum Still {
    /// As the client sent it (PNG, JPEG, ...).
    Encoded(Vec<u8>),
    /// Frames of a video, sized as the model reads them.
    Frames(Rc<Group>),
}

/// The frames of a video a model reads as one picture, and the tokens its
/// run is spelled with: before it, its rows' own, after it.
#[derive(Debug)]
pub struct Group {
    pub frames: inferlet::media::Frames,
    pub span: [String; 3],
    /// Its place among those its tower reads together: one past the first
    /// goes on in the run before it.
    pub time: u32,
}

impl Still {
    /// The bytes the client sent.
    ///
    /// # Errors
    ///
    /// Frames of a video, which came as none.
    pub fn bytes(&self) -> Result<&[u8], String> {
        match self {
            Still::Encoded(bytes) => Ok(bytes),
            Still::Frames(_) => Err("this model reads no video here".into()),
        }
    }
}

impl From<Vec<u8>> for Still {
    fn from(bytes: Vec<u8>) -> Still {
        Still::Encoded(bytes)
    }
}

impl PartialEq for Still {
    fn eq(&self, other: &Still) -> bool {
        match (self, other) {
            (Still::Encoded(a), Still::Encoded(b)) => a == b,
            (Still::Frames(a), Still::Frames(b)) => Rc::ptr_eq(a, b),
            _ => false,
        }
    }
}

/// How often a request asks a video to be looked at; the model's release's
/// way where it says nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pace {
    pub fps: Option<f64>,
    pub frames: Option<u32>,
}

/// A video, encoded.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Video {
    pub bytes: Vec<u8>,
    pub pace: Pace,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: Role,
    /// The content as the client sent it: its texts, pictures and clips, in
    /// order. `content`, `images` and `clips` say the same without the order
    /// between them; the `push_*` functions keep them all.
    pub parts: Vec<Part>,
    /// Whether the client sent the content as a list of parts: to some
    /// templates a list of one is not the same as its text alone.
    pub listed: bool,
    /// The texts of `parts`, joined.
    pub content: String,
    /// The reasoning an assistant turn carried (`reasoning_content`), which a
    /// template that replays reasoning writes back inside its thinking block.
    /// `None` where the request states none: an empty one it does state is
    /// `Some`, and [`Message::inline`] tells the two apart.
    pub reasoning: Option<String>,
    /// The pictures of a user turn's `parts`.
    pub images: Vec<Still>,
    /// The pictures given by URL, each an index in `images` (empty until
    /// fetched) and its URL; [`crate::fetch::media`] fetches them.
    pub remote: Vec<(usize, String)>,
    /// The encoded clips (WAV) of a user turn's `parts`, and those given by
    /// URL, as `remote`'s pictures are.
    pub clips: Vec<Vec<u8>>,
    pub remote_clips: Vec<(usize, String)>,
    /// The videos of a user turn's `parts`, and those given by URL, as
    /// `remote`'s pictures are.
    pub videos: Vec<Video>,
    pub remote_videos: Vec<(usize, String)>,
    /// Tool calls an assistant turn made (empty for every other role).
    pub tool_calls: Vec<ToolCall>,
    /// For a [`Role::Tool`] message: the name of the tool that answered.
    pub tool_name: Option<String>,
    /// For a [`Role::Tool`] message: the id of the call it answers, as the
    /// client sent it. None where it sent none, or the API has none (Gemini).
    pub tool_call_id: Option<String>,
}

/// When a template takes an assistant turn's reasoning out of its text, up to
/// a `</think>` there, and so leaves no such mark in the answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Splits {
    /// Never: the text is the answer, whatever it quotes.
    Never,
    /// Where the request states no reasoning ([`Message::reasoning`]).
    Unstated,
    /// Whatever the request states.
    Always,
}

impl Message {
    /// The reasoning stated, empty where there is none.
    #[must_use]
    pub fn thought(&self) -> &str {
        self.reasoning.as_deref().unwrap_or_default()
    }

    /// The reasoning and the answer a template that `splits` reads out of
    /// this turn's text: the one up to the first `close`, the other after the
    /// last. `None` where it writes the text whole.
    #[must_use]
    pub fn inline(&self, splits: Splits, open: &str, close: &str) -> Option<(&str, &str)> {
        match splits {
            Splits::Never => return None,
            Splits::Unstated if self.reasoning.is_some() => return None,
            Splits::Unstated | Splits::Always => {}
        }
        let (head, _) = self.content.split_once(close)?;
        let (_, answer) = self.content.rsplit_once(close)?;
        let reasoning = head.rsplit_once(open).map_or(head, |(_, after)| after);
        Some((reasoning, answer))
    }

    /// A message with no content yet.
    pub fn new(role: Role) -> Self {
        Self {
            role,
            parts: Vec::new(),
            listed: false,
            content: String::new(),
            reasoning: None,
            images: Vec::new(),
            remote: Vec::new(),
            clips: Vec::new(),
            remote_clips: Vec::new(),
            videos: Vec::new(),
            remote_videos: Vec::new(),
            tool_calls: Vec::new(),
            tool_name: None,
            tool_call_id: None,
        }
    }

    /// A message of one text.
    pub fn text(role: Role, content: impl Into<String>) -> Self {
        let mut message = Self::new(role);
        message.push_text(content);
        message
    }

    /// Whether the content is several parts, or a list of any number.
    pub fn in_parts(&self) -> bool {
        self.listed || self.parts.len() > 1
    }

    /// Appends a text part.
    pub fn push_text(&mut self, text: impl Into<String>) {
        let text = text.into();
        self.content.push_str(&text);
        self.parts.push(Part::Text(text));
    }

    /// Appends an encoded picture.
    pub fn push_image(&mut self, bytes: Vec<u8>) {
        self.parts.push(Part::Image(self.images.len()));
        self.images.push(bytes.into());
    }

    /// Appends a picture: its bytes, or its URL to fetch them from.
    pub fn push_picture(&mut self, picture: Picture) {
        match picture {
            Picture::Bytes(bytes) => self.push_image(bytes),
            Picture::Remote(url) => {
                self.remote.push((self.images.len(), url));
                self.push_image(Vec::new());
            }
        }
    }

    /// Appends a video: its bytes, or its URL to fetch them from.
    pub fn push_video(&mut self, video: Picture, pace: Pace) {
        let at = self.videos.len();
        self.parts.push(Part::Video(at));
        let bytes = match video {
            Picture::Bytes(bytes) => bytes,
            Picture::Remote(url) => {
                self.remote_videos.push((at, url));
                Vec::new()
            }
        };
        self.videos.push(Video { bytes, pace });
    }

    /// Appends a clip: its bytes, or its URL to fetch them from.
    pub fn push_clip(&mut self, clip: Picture) {
        let at = self.clips.len();
        self.parts.push(Part::Audio(at));
        self.clips.push(match clip {
            Picture::Bytes(bytes) => bytes,
            Picture::Remote(url) => {
                self.remote_clips.push((at, url));
                Vec::new()
            }
        });
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum ToolChoice {
    /// The model decides (the default when tools are given).
    #[default]
    Auto,
    /// Tools are described but the model must not call one.
    None,
    /// The model must call some tool (grammar-forced).
    Required,
    /// The model must call this tool (grammar-forced).
    Named(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum ResponseFormat {
    #[default]
    Text,
    /// Any JSON object (grammar-forced).
    JsonObject,
    /// A JSON document matching this JSON Schema (grammar-forced).
    JsonSchema(String),
    /// Free text whose structures are grammar-forced once a trigger opens
    /// them ([`crate::trigger`]).
    StructuralTag(StructuralTag),
}

/// One structure of a [`StructuralTag`]: `begin`, a document `schema`
/// admits, then `end`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Structure {
    pub begin: String,
    /// A JSON Schema document.
    pub schema: String,
    pub end: String,
}

/// Structures the output may hold anywhere in free text, each opened by
/// the first trigger its `begin` starts with: vLLM's and SGLang's
/// `structural_tag`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructuralTag {
    pub structures: Vec<Structure>,
    pub triggers: Vec<String>,
}

impl StructuralTag {
    /// Every trigger opens something, and every structure is opened by a
    /// trigger.
    pub fn validate(&self) -> Result<(), String> {
        if self.triggers.is_empty() || self.triggers.iter().any(String::is_empty) {
            return Err("a structural tag needs non-empty triggers".into());
        }
        if let Some(lone) = self.structures.iter().find(|s| {
            !self
                .triggers
                .iter()
                .any(|t| s.begin.starts_with(t.as_str()))
        }) {
            return Err(format!(
                "structure `{}` begins with none of the triggers",
                lone.begin
            ));
        }
        if let Some(idle) = self.triggers.iter().find(|t| {
            !self
                .structures
                .iter()
                .any(|s| s.begin.starts_with(t.as_str()))
        }) {
            return Err(format!("trigger `{idle}` begins no structure"));
        }
        Ok(())
    }
}

/// How hard a thinking request asks the model to think; a template that
/// states an instruction for it writes that into the system turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    Xhigh,
    High,
    Medium,
    Low,
}

/// Model reasoning ("thinking") for a request: on, off, or whatever the
/// model does on its own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Thinking {
    #[default]
    ModelDefault,
    Enabled,
    Disabled,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChatRequest {
    pub messages: Vec<Message>,
    /// A raw completion prompt: the text is tokenized as-is after the
    /// model's prefix, with no chat template, and `messages` and `tools`
    /// are empty.
    pub raw_prompt: Option<String>,
    /// A completion prompt given as token ids: used as they are, as vLLM
    /// and SGLang do, with no prefix added.
    pub prompt_tokens: Option<Vec<u32>>,
    /// Tool definitions as JSON documents in the OpenAI function shape
    /// (`{"type":"function","function":{"name":…,"parameters":…}}`), which
    /// is what the chat templates embed verbatim.
    pub tools: Vec<String>,
    pub tool_choice: ToolChoice,
    pub response_format: ResponseFormat,
    pub sampling: Sampling,
    pub max_tokens: usize,
    /// Tokens generated before a stop token may end the generation; a stop
    /// token sampled earlier is dropped and generation goes on.
    pub min_tokens: usize,
    /// Stop tokens never end the generation (they are dropped), so it runs
    /// to `max_tokens` or a stop sequence.
    pub ignore_eos: bool,
    /// Stop sequences: generation ends when the content ends with one, and
    /// it is cut from the content unless `include_stop_str_in_output`.
    pub stop: Vec<String>,
    pub stop_token_ids: Vec<u32>,
    pub include_stop_str_in_output: bool,
    pub thinking: Thinking,
    /// [`ChatRequest::thinking`] is off for want of a word on it, as the
    /// request's API reads that (Messages): a model that always thinks answers
    /// it, where one asked not to refuses ([`ChatRequest::asks_not_to_think`]).
    pub thinking_unasked: bool,
    /// None where the request states none: the model's own default.
    pub effort: Option<Effort>,
    /// The request states its effort as `none`, which switched
    /// [`ChatRequest::thinking`] off unless the request also asked for
    /// thinking by name: the two conflict, and a driver whose release refuses
    /// the conflict reads it here.
    pub effort_none: bool,
    /// The effort was stated as `minimal`, which a template that has none of
    /// it reads as [`Effort::Low`].
    pub effort_minimal: bool,
    /// Whether the history's reasoning is replayed to the model
    /// (`chat_template_kwargs.preserve_thinking`); None where the request
    /// does not say: the template's own default. For a driver whose release
    /// template reads it.
    pub preserve_thinking: Option<bool>,
    pub stream: bool,
    pub return_token_ids: bool,
    /// Which of a request's choices this is, 0 for the first: it keeps the
    /// choices' tool-call ids apart.
    pub choice: u32,
    /// What the wire asks of the reply rather than of the generation.
    pub options: Options,
}

/// What a request asks of its reply's shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    /// How many choices (OpenAI's `n`), each its own generation. A driver
    /// does not continue a request of several: their tokens would
    /// interleave in what its frames name.
    pub n: u32,
    /// A streamed reply ends with a usage chunk (`stream_options`).
    pub include_usage: bool,
    /// Logprob entries name tokens as `token_id:<id>`
    /// (`return_tokens_as_token_ids`).
    pub tokens_as_ids: bool,
    /// A completion's text starts with its prompt.
    pub echo: bool,
    /// How many alternatives a completion's legacy `logprobs` lists carry.
    pub legacy_logprobs: Option<u32>,
    /// How many alternatives vLLM's `prompt_logprobs` carries, as asked
    /// (a completion's sampling may score the prompt wider for its echo).
    pub prompt_logprobs: Option<u32>,
    /// A completion's prompt text, for its echo.
    pub prompt: String,
    /// Thought parts are returned (Gemini's `includeThoughts`).
    pub include_thoughts: bool,
    /// A video it sent holds sound, which the model is not given.
    pub unheard: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            n: 1,
            include_usage: false,
            tokens_as_ids: false,
            echo: false,
            legacy_logprobs: None,
            prompt_logprobs: None,
            prompt: String::new(),
            include_thoughts: false,
            unheard: false,
        }
    }
}

/// The cap when a request names none. OpenAI's default is "up to the
/// context window"; an offline single-model server picks something finite
/// so a runaway generation does not hold the KV pool forever.
const DEFAULT_MAX_TOKENS: usize = 1024;

impl ChatRequest {
    pub fn new(messages: Vec<Message>) -> Self {
        Self {
            messages,
            raw_prompt: None,
            prompt_tokens: None,
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            response_format: ResponseFormat::Text,
            sampling: Sampling::default(),
            max_tokens: DEFAULT_MAX_TOKENS,
            min_tokens: 0,
            ignore_eos: false,
            stop: Vec::new(),
            stop_token_ids: Vec::new(),
            include_stop_str_in_output: false,
            thinking: Thinking::ModelDefault,
            thinking_unasked: false,
            effort: None,
            effort_none: false,
            effort_minimal: false,
            preserve_thinking: None,
            stream: false,
            return_token_ids: false,
            choice: 0,
            options: Options::default(),
        }
    }

    /// Whether the turn's `nth` token (from 1), `id`, ends it: how, and the
    /// stop token the request asked for if that did. `stops` are the model's
    /// own; `read` reads the token's text and answers whether a stop
    /// sequence was in it.
    pub fn read_token(
        &self,
        stops: &[u32],
        id: u32,
        nth: usize,
        read: impl FnOnce() -> bool,
    ) -> Option<(Finish, Option<u32>)> {
        if stops.contains(&id) {
            return (!self.ignore_eos && nth > self.min_tokens).then_some((Finish::Stop, None));
        }
        let asked = self.stop_token_ids.contains(&id) && nth > self.min_tokens;
        if (!asked || self.include_stop_str_in_output) && read() {
            return Some((Finish::StopSequence, None));
        }
        asked.then_some((Finish::StopSequence, Some(id)))
    }

    /// The request of the `index`-th choice: its own random stream. The
    /// prompt is the same for every choice, so unstreamed only the first
    /// scores it and the reply gives its scores to all. A request with no
    /// seed keeps none: the driver draws each choice's.
    pub fn choice_request(&self, index: u32) -> Self {
        let mut req = self.clone();
        req.sampling.seed = req
            .sampling
            .seed
            .map(|seed| seed.wrapping_add(index.wrapping_mul(0x9e37_79b9)));
        if index > 0 && !req.stream {
            req.sampling.prompt_logprobs = None;
        }
        req.choice = index;
        req
    }

    /// The tools the model may call: all of them, one of them, or none.
    pub fn callable_tools(&self) -> Vec<String> {
        match &self.tool_choice {
            ToolChoice::None => Vec::new(),
            ToolChoice::Named(name) => self
                .tools
                .iter()
                .filter(|tool| tool_name(tool).as_deref() == Some(name.as_str()))
                .cloned()
                .collect(),
            ToolChoice::Auto | ToolChoice::Required => self.tools.clone(),
        }
    }

    /// The request asks by name for an answer without thinking.
    #[must_use]
    pub fn asks_not_to_think(&self) -> bool {
        self.thinking == Thinking::Disabled && !self.thinking_unasked
    }

    pub fn forces_tool_call(&self) -> bool {
        matches!(
            self.tool_choice,
            ToolChoice::Required | ToolChoice::Named(_)
        )
    }
}

/// The `function.name` (or top-level `name`) of a tool definition.
pub(crate) fn tool_name(tool: &str) -> Option<String> {
    let parsed: serde_json::Value = serde_json::from_str(tool).ok()?;
    parsed
        .get("function")
        .and_then(|f| f.get("name"))
        .or_else(|| parsed.get("name"))
        .and_then(|n| n.as_str())
        .map(str::to_string)
}

/// What a step's logprobs score (vLLM's `logprobs_mode`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LogprobsMode {
    #[default]
    RawLogprobs,
    RawLogits,
    ProcessedLogprobs,
    ProcessedLogits,
}

impl LogprobsMode {
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "raw_logprobs" => Self::RawLogprobs,
            "raw_logits" => Self::RawLogits,
            "processed_logprobs" => Self::ProcessedLogprobs,
            "processed_logits" => Self::ProcessedLogits,
            _ => return None,
        })
    }

    /// Scores the row the draw was made from, not the model's.
    #[must_use]
    pub fn processed(self) -> bool {
        matches!(self, Self::ProcessedLogprobs | Self::ProcessedLogits)
    }

    /// Lands the values themselves, not their log-softmax.
    #[must_use]
    pub fn logits(self) -> bool {
        matches!(self, Self::RawLogits | Self::ProcessedLogits)
    }
}

/// The most alternatives a step reports, as OpenAI caps `top_logprobs`.
pub const MAX_TOP_LOGPROBS: u32 = 20;

/// How each token is drawn.
#[derive(Clone, Debug, PartialEq)]
pub struct Sampling {
    /// Draft with the model's drafter where it pays; on unless the request
    /// turns it off.
    pub speculative: bool,
    /// The request asks for speculation outright: a drafter not worth it
    /// everywhere (the model's own head) drafts too, where the request begins
    /// with no other beside it.
    pub speculative_asked: bool,
    /// Its route says to draft so beside others too (`speculative = "always"`).
    pub speculative_beside: bool,
    /// `None`, as of `top_p` and `top_k`: the request names none, and the
    /// model's release says ([`Sampling::or_release`]).
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    /// 0 means off.
    pub top_k: Option<u32>,
    /// `None`: the request names none, and the driver draws one fresh.
    pub seed: Option<u32>,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// 1.0 means off.
    pub repetition_penalty: f32,
    /// Keep tokens at least this fraction as likely as the likeliest after
    /// temperature; 0 means off.
    pub min_p: f32,
    /// Land each sampled token's logprob and this many likeliest
    /// alternatives' (`Some(0)`: the sampled token's alone).
    pub logprobs: Option<u32>,
    pub logprobs_mode: LogprobsMode,
    /// Score every prompt token after the first under the rows before it,
    /// with its rank and this many likeliest alternatives (vLLM's
    /// `prompt_logprobs`); a text prompt only.
    pub prompt_logprobs: Option<u32>,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            speculative: true,
            speculative_asked: false,
            speculative_beside: false,
            temperature: None,
            top_p: None,
            top_k: None,
            seed: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            min_p: 0.0,
            logprobs: None,
            logprobs_mode: LogprobsMode::RawLogprobs,
            prompt_logprobs: None,
        }
    }
}

/// What a release samples by where a request says nothing: the `sampling` of
/// its model's meta.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Release {
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
}

impl Sampling {
    /// Each of the temperature, top-p and top-k the request does not name, as
    /// the release whose model states `meta` says, where it does.
    ///
    /// # Errors
    ///
    /// The model states a `sampling` that is not one.
    pub fn or_release(&mut self, meta: &Value) -> Result<(), String> {
        let Some(stated) = meta.get("sampling") else {
            return Ok(());
        };
        let release = Release::deserialize(stated).map_err(|why| why.to_string());
        release
            .and_then(|release| {
                self.temperature = self.temperature.or(release.temperature);
                self.top_p = self.top_p.or(release.top_p);
                self.top_k = self.top_k.or(release.top_k);
                self.validate()
            })
            .map_err(|why| format!("the model's `sampling` is {stated}: {why}"))
    }

    /// A request's seed, folded to the sampler's 32 bits.
    pub fn set_seed(&mut self, seed: i64) {
        self.seed = Some((seed as u64 as u32) ^ ((seed as u64 >> 32) as u32));
    }

    pub fn validate(&self) -> Result<(), String> {
        let held = |name, x: f32, within| numbers::held(name, x.into(), &within);
        if let Some(t) = self.temperature {
            held("temperature", t, 0.0..=LARGEST)?;
        }
        if self.top_p.is_some_and(|p| !(p > 0.0 && p <= 1.0)) {
            return Err("top_p must be in (0, 1]".into());
        }
        held(
            "presence_penalty",
            self.presence_penalty,
            -LARGEST..=LARGEST,
        )?;
        held(
            "frequency_penalty",
            self.frequency_penalty,
            -LARGEST..=LARGEST,
        )?;
        held("repetition_penalty", self.repetition_penalty, 0.0..=LARGEST)?;
        if self.repetition_penalty <= 0.0 {
            return Err("repetition_penalty must be > 0".into());
        }
        held("min_p", self.min_p, 0.0..=1.0)?;
        if [self.logprobs, self.prompt_logprobs]
            .iter()
            .any(|k| k.is_some_and(|k| k > MAX_TOP_LOGPROBS))
        {
            return Err(format!(
                "logprobs are at most {MAX_TOP_LOGPROBS} alternatives a token"
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Reasoning a request states and pie does not replay is stated all the
    /// same, so no template looks for it in the text.
    #[test]
    fn each_api_says_whether_a_turn_s_reasoning_is_stated() {
        use crate::chat::Pictures::User;
        use crate::{anthropic, gemini, openai};
        use serde_json::json;
        let chat = |turn| {
            let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}, turn]});
            openai::chat::parse(body, User)
        };
        let messages = |content| {
            let turns = json!([{"role": "user", "content": "hi"}, {"role": "assistant", "content": content}]);
            anthropic::parse(
                json!({"model": "m", "max_tokens": 9, "messages": turns}),
                User,
            )
        };
        let responses = |items: &[Value]| {
            let said = json!({"role": "assistant", "content": "a"});
            let input = [&[json!({"role": "user", "content": "hi"})], items, &[said]].concat();
            openai::responses::parse(json!({"model": "m", "input": input}), User)
        };
        let contents = |parts| {
            gemini::parse(
                &json!({"contents": [{"role": "model", "parts": parts}]}),
                User,
            )
        };
        let text = json!({"type": "text", "text": "a"});
        for (got, want) in [
            (
                chat(json!({"role": "assistant", "content": "a", "reasoning_content": "r"})),
                Some("r"),
            ),
            (
                chat(json!({"role": "assistant", "content": "a", "reasoning_content": ""})),
                Some(""),
            ),
            (
                chat(json!({"role": "assistant", "content": "a", "reasoning_content": null})),
                None,
            ),
            (chat(json!({"role": "assistant", "content": "a"})), None),
            (
                messages(json!([{"type": "thinking", "thinking": "r"}, text])),
                Some(""),
            ),
            (messages(json!([text])), None),
            (
                responses(&[json!({"type": "reasoning", "summary": []})]),
                Some(""),
            ),
            (responses(&[]), None),
            (
                contents(json!([{"text": "r", "thought": true}, {"text": "a"}])),
                Some(""),
            ),
            (contents(json!([{"text": "a"}])), None),
        ] {
            let req = got.unwrap_or_else(|why| panic!("{}", why.body));
            assert_eq!(req.messages.last().unwrap().reasoning.as_deref(), want);
        }
    }

    #[test]
    fn a_number_past_its_range_is_refused_by_name() {
        let past = f32::INFINITY;
        let mut each = [(); 5].map(|()| Sampling::default());
        each[0].temperature = Some(past);
        each[1].presence_penalty = past;
        each[2].frequency_penalty = -past;
        each[3].repetition_penalty = past;
        each[4].min_p = past;
        let names = ["temperature", "presence_penalty", "frequency_penalty"];
        for (sampling, name) in
            (each.iter()).zip(names.iter().chain(&["repetition_penalty", "min_p"]))
        {
            let why = sampling.validate().expect_err(name);
            assert!(why.contains(name), "{why}");
        }
        assert_eq!(Sampling::default().validate(), Ok(()));
    }

    #[test]
    fn a_turn_ends_at_the_models_stop_the_one_asked_for_or_a_stop_sequence() {
        const STOP: u32 = 2;
        const ASKED: u32 = 7;
        let mut req = ChatRequest::new(vec![]);
        req.stop_token_ids = vec![ASKED];
        let unread = || panic!("no part of the content");
        assert_eq!(
            req.read_token(&[STOP], STOP, 1, unread),
            Some((Finish::Stop, None))
        );
        assert_eq!(
            req.read_token(&[STOP], ASKED, 1, unread),
            Some((Finish::StopSequence, Some(ASKED)))
        );
        assert_eq!(req.read_token(&[STOP], 5, 1, || false), None);
        assert_eq!(
            req.read_token(&[STOP], 5, 1, || true),
            Some((Finish::StopSequence, None))
        );

        // Asked to be in the output, it is read first.
        req.include_stop_str_in_output = true;
        let mut read = 0;
        let ended = req.read_token(&[STOP], ASKED, 1, || {
            read += 1;
            false
        });
        assert_eq!(
            (ended, read),
            (Some((Finish::StopSequence, Some(ASKED))), 1)
        );
    }

    #[test]
    fn a_stop_token_ends_nothing_short_of_the_tokens_asked_for() {
        let mut req = ChatRequest::new(vec![]);
        req.stop_token_ids = vec![7];
        req.min_tokens = 3;
        for nth in 1..=3 {
            assert_eq!(
                req.read_token(&[2], 2, nth, || panic!("a stop's text")),
                None
            );
            assert_eq!(req.read_token(&[2], 7, nth, || false), None);
        }
        assert!(req.read_token(&[2], 2, 4, || false).is_some());
        assert!(req.read_token(&[2], 7, 4, || false).is_some());
        req.ignore_eos = true;
        assert_eq!(req.read_token(&[2], 2, 4, || false), None);
    }

    #[test]
    fn a_value_is_the_request_s_else_the_release_s_else_the_api_s() {
        let release = json!({"sampling": {"temperature": 0.6, "top_k": 20}});
        let none = json!({"format": "f"});
        let asked = |temperature, top_p, top_k| Sampling {
            temperature,
            top_p,
            top_k,
            ..Sampling::default()
        };
        for (mut request, meta, used) in [
            (asked(None, None, None), &none, (1.0, 1.0, 0)),
            (asked(None, None, None), &release, (0.6, 1.0, 20)),
            (asked(Some(0.0), None, None), &release, (0.0, 1.0, 20)),
            (asked(Some(1.0), Some(0.5), None), &release, (1.0, 0.5, 20)),
            (asked(None, None, Some(0)), &release, (0.6, 1.0, 0)),
        ] {
            request.or_release(meta).unwrap();
            let step = crate::turn::sampling::sampling(&request);
            assert_eq!((step.temperature, step.top_p, step.top_k), used);
        }
        for stated in [
            json!(1),
            json!({"temperature": "warm"}),
            json!({"top_p": 0}),
            json!({"repetition_penalty": 1.05}),
        ] {
            let why = Sampling::default().or_release(&json!({"sampling": stated}));
            assert!(why.unwrap_err().contains("`sampling`"), "{stated}");
        }
    }

    #[test]
    fn a_seed_folds_and_each_choice_turns_it() {
        let mut sampling = Sampling::default();
        assert_eq!(sampling.seed, None);
        sampling.set_seed(0x1_0000_0002);
        assert_eq!(sampling.seed, Some(3));
        let mut req = ChatRequest::new(vec![]);
        req.sampling = sampling;
        assert_eq!(req.choice_request(0).sampling.seed, Some(3));
        assert_eq!(
            req.choice_request(1).sampling.seed,
            Some(3u32.wrapping_add(0x9e37_79b9))
        );
        assert_eq!(req.choice_request(2).choice, 2);
        let unseeded = ChatRequest::new(vec![]);
        assert_eq!(unseeded.choice_request(1).sampling.seed, None);
    }
}
