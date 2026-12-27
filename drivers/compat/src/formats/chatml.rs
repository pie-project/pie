//! The ChatML template as the Qwen 3.5–3.8 and Qwen3-Next releases write it,
//! token for token: turns `<|im_start|>{role}\n{body}<|im_end|>\n`, tools
//! described in the system turn, calls written in `<tool_call>`s and results
//! as `<tool_response>`s in a user turn. Where the releases differ, a
//! [`Variant`] (the route's `args`, never the model) says which:
//! Qwen3-Coder's XML calls or Hermes JSON ones, whether past reasoning is
//! replayed, Qwen3.8's reasoning-effort instruction, and whether a thinking
//! request's cue ends inside an open `<think>\n`.
//!
//! It writes a prompt as [`Pieces`], which the model's own tokenizer encodes a
//! turn at a time: the marks the template writes are its tokens, and one a
//! message, a tool or a call spells is text.

pub mod demux;

pub mod prompt;

use crate::args::Args;
use crate::vision::Vision;
use crate::{Effort, Message};
use inferlet::pieces::{Encoded, Mark, Pieces};
use serde_json::Value;

pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const TOOL_CALL_OPEN: &str = "<tool_call>";
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";

/// Qwen3's (and Qwen3-Next's) Hermes tool description, word for word.
const HERMES_TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const HERMES_TOOLS_TAIL: &str = "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
/// Nanbeige 4.3's, behind the Hermes head.
const HERMES_XML_TOOLS_TAIL: &str = "\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>";
/// Qwen3.8's `chat_template.jinja`, word for word; `medium` writes none.
const EFFORT_XHIGH: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
const EFFORT_LOW: &str = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";

/// How a release describes its tools, and what calls and results it writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolSyntax {
    /// `"json"`: Hermes, each tool and call as JSON (Qwen 2.5, Qwen 3, Qwen
    /// 3.6's 27B and 35B-A3B, Qwen3-Next).
    Json,
    /// `"xml"`: each tool as JSON ahead of the system message, its calls in
    /// Qwen3-Coder's XML (Qwen 3.5 and later).
    Xml,
    /// `"coder"`: Qwen3-Coder's own, each tool as nested XML behind the
    /// system message.
    Coder,
    /// `"hermes_xml"`: each tool as JSON where Hermes puts them, its calls in
    /// Qwen3-Coder's XML. The template that has it (Nanbeige 4.3's) also runs
    /// its own system text into the tools with no line between, trims an
    /// assistant's text and reasoning whatever it keeps of others, and
    /// refuses a system message past the first.
    HermesXml,
    /// `"none"`: the template writes no tools, calls or results (Qwen2.5-VL),
    /// so a request with any is refused.
    None,
}

impl ToolSyntax {
    fn of_arg(value: &Value) -> Result<Self, String> {
        match value.as_str() {
            Some("json") => Ok(Self::Json),
            Some("xml") => Ok(Self::Xml),
            Some("coder") => Ok(Self::Coder),
            Some("hermes_xml") => Ok(Self::HermesXml),
            Some("none") => Ok(Self::None),
            _ => Err(format!(
                "`args.tools` is \"json\", \"xml\", \"coder\", \"hermes_xml\" or \
                 \"none\", not {value}"
            )),
        }
    }

    /// Whether calls are XML, not Hermes JSON.
    pub fn xml_calls(self) -> bool {
        !matches!(self, Self::Json | Self::None)
    }
}

/// Where the ChatML releases differ, as a route's `args` state
/// it: `{ format, preserve_thinking, tools, reasoning_effort, think_cue, thinks,
/// think_default, default_system, default_tools_system, trims, later_systems }`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Variant {
    /// Every past assistant turn is replayed with its reasoning (Qwen 3.6's
    /// 27B and 35B-A3B, Qwen3.8), not only the current tool loop's.
    pub preserve_thinking: bool,
    pub tools: ToolSyntax,
    /// XML call scalars written as Python's `str`, with lists and tables as JSON.
    pub python_scalars: bool,
    /// A thinking request's system turn opens with its reasoning-effort
    /// instruction, and an empty system message writes no turn (Qwen3.8).
    pub reasoning_effort: bool,
    /// A thinking request's cue ends inside an open `<think>\n`; without it
    /// (Qwen 3) the model opens its own block.
    pub think_cue: bool,
    /// A request that says neither thinks (not Qwen 3.5's smallest, which
    /// think only where asked to).
    pub think_default: bool,
    /// The model thinks whatever a request asks, and one that asks not to is
    /// refused (Qwen3.8 Max, Qwen 3's Thinkings, QwQ).
    pub always_thinks: bool,
    /// A turn of the current tool loop is replayed with its reasoning; without
    /// it none is (QwQ, whose template drops every past turn's).
    pub replays_loop: bool,
    /// The template knows thinking blocks. Where it does not (Qwen 2.5, whose
    /// tokenizer has no tokens for one; Qwen 3's 2507 Instructs and
    /// Qwen3-Coder, whose templates never write them), none is cued, replayed
    /// or read, and one spelled in a message is its text.
    pub thinks: bool,
    /// The system text of a request that has no system message, and of one
    /// that also offers tools; `None` writes no text (Qwen 2.5 states both,
    /// Qwen3-Coder the second).
    pub default_system: Option<String>,
    pub default_tools_system: Option<String>,
    /// A message is written without its outer spaces; otherwise as it came
    /// (Qwen 2.5, Qwen 3 and its 2507 Instructs, Qwen3-Coder).
    pub trims: bool,
    /// A system message past the first is a turn of its own; otherwise the
    /// template writes the first alone (Qwen3-VL).
    pub later_systems: bool,
    /// How the release reads a picture; `None` refuses one.
    pub vision: Option<Vision>,
}

const QWEN: &str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
const QWEN_CODER: &str =
    "You are Qwen, a helpful AI assistant that can interact with a computer to solve tasks.";
const NANBEIGE: &str = "你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。";
const NANBEIGE_TOOLS: &str = "你是一位工具函数调用专家，你会得到一个问题和一组可能的工具函数。根据问题，你需要进行一个或多个函数/工具调用以实现目的，请尽量尝试探索通过工具解决问题。\n如果没有一个函数可以使用，请直接使用自然语言回复用户。\n如果给定的问题缺少函数所需的参数，请使用自然语言进行提问，向用户询问必要信息。\n如果调用结果已经足够回答用户问题，请对历史结果进行总结，使用自然语言回复用户。";

/// A format's name, and what it reads as.
type Named = (&'static str, fn() -> Variant);

/// What a model's `format` names.
const FORMATS: &[Named] = &[
    ("qwen25", || Variant {
        default_system: Some(QWEN.into()),
        default_tools_system: Some(QWEN.into()),
        ..qwen3_instruct()
    }),
    ("qwen25_vl", || Variant {
        tools: ToolSyntax::None,
        vision: Some(Vision::qwen25()),
        default_system: Some("You are a helpful assistant.".into()),
        ..qwen3_instruct()
    }),
    ("qwen3", || Variant {
        trims: false,
        ..qwen3()
    }),
    // Qwen 3's 2507 Thinkings and Qwen3-Next's: the block is always open.
    ("qwen3_thinking", || Variant {
        think_cue: true,
        always_thinks: true,
        trims: false,
        ..qwen3()
    }),
    // Its tools open on an empty system text's blank line.
    ("qwq", || Variant {
        think_cue: true,
        always_thinks: true,
        replays_loop: false,
        default_tools_system: Some(String::new()),
        trims: false,
        ..qwen3()
    }),
    ("qwen3_instruct", qwen3_instruct),
    ("qwen3_coder", || Variant {
        tools: ToolSyntax::Coder,
        default_tools_system: Some(QWEN_CODER.into()),
        ..qwen3_instruct()
    }),
    ("qwen3_vl", || Variant {
        later_systems: false,
        vision: Some(Vision::qwen()),
        ..qwen3_instruct()
    }),
    ("qwen3_vl_thinking", || Variant {
        think_cue: true,
        always_thinks: true,
        trims: false,
        vision: Some(Vision::qwen()),
        ..qwen3()
    }),
    // Qwen 3.6's too.
    ("qwen35", || Variant {
        vision: Some(Vision::qwen()),
        ..qwen35()
    }),
    ("qwen35_small", || Variant {
        think_default: false,
        python_scalars: true,
        vision: Some(Vision::qwen()),
        ..qwen35()
    }),
    ("qwen35_python", || Variant {
        python_scalars: true,
        vision: Some(Vision::qwen()),
        ..qwen35()
    }),
    // Qwen3.8's 27B and Flash, and the Bonsai over Qwen 3.6's 27B.
    ("qwen38", qwen38),
    ("qwen38_max", || Variant {
        always_thinks: true,
        vision: None,
        ..qwen38()
    }),
    ("ornith15", || Variant {
        preserve_thinking: true,
        vision: Some(Vision::qwen()),
        ..qwen35()
    }),
    ("nanbeige43", || Variant {
        preserve_thinking: true,
        tools: ToolSyntax::HermesXml,
        default_system: Some(NANBEIGE.into()),
        default_tools_system: Some(NANBEIGE_TOOLS.into()),
        trims: false,
        ..qwen35()
    }),
];

fn qwen35() -> Variant {
    Variant {
        preserve_thinking: false,
        tools: ToolSyntax::Xml,
        python_scalars: false,
        reasoning_effort: false,
        think_cue: true,
        think_default: true,
        always_thinks: false,
        replays_loop: true,
        thinks: true,
        default_system: None,
        default_tools_system: None,
        trims: true,
        later_systems: true,
        vision: None,
    }
}

fn qwen38() -> Variant {
    Variant {
        preserve_thinking: true,
        reasoning_effort: true,
        vision: Some(Vision::qwen()),
        ..qwen35()
    }
}

fn qwen3() -> Variant {
    Variant {
        tools: ToolSyntax::Json,
        think_cue: false,
        ..qwen35()
    }
}

/// Qwen 3's 2507 Instructs, and Qwen3-Next's.
fn qwen3_instruct() -> Variant {
    Variant {
        thinks: false,
        trims: false,
        ..qwen3()
    }
}

impl Variant {
    /// The variant `args` states. Refused by name: what this driver
    /// does not read, and a block cued or preserved by a template that knows
    /// none.
    pub fn stated(model: &Value, args: &Value) -> Result<Self, String> {
        let mut args = Args::of("ChatML", model, args)?;
        let mut variant = args.format(FORMATS)?();
        if let Some(tools) = args.take("tools") {
            variant.tools = ToolSyntax::of_arg(&tools)?;
        }
        args.flag("thinks", &mut variant.thinks)?;
        if !variant.thinks {
            (variant.think_cue, variant.preserve_thinking) = (false, false);
        }
        args.flag("think_cue", &mut variant.think_cue)?;
        args.flag("think_default", &mut variant.think_default)?;
        args.flag("preserve_thinking", &mut variant.preserve_thinking)?;
        args.flag("reasoning_effort", &mut variant.reasoning_effort)?;
        args.flag("trims", &mut variant.trims)?;
        args.flag("later_systems", &mut variant.later_systems)?;
        if let Some(text) = args.text("default_system")? {
            variant.default_system = Some(text);
        }
        if let Some(text) = args.text("default_tools_system")? {
            variant.default_tools_system = Some(text);
        }
        args.finish()?;
        for (key, stated) in [
            ("think_cue", variant.think_cue),
            ("preserve_thinking", variant.preserve_thinking),
        ] {
            if stated && !variant.thinks {
                return Err(format!(
                    "`args.{key}` is of a thinking block, and `thinks` is false: the \
                     template knows none"
                ));
            }
        }
        Ok(variant)
    }
}

/// Qwen 3.5–3.8's `chat_template.jinja`, word for word.
const XML_TOOLS_HEAD: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const XML_TOOLS_TAIL: &str = "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// The special tokens the template marks turns and blocks with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Specials {
    pub im_start: u32,
    pub im_end: u32,
    pub endoftext: u32,
    /// `<think>` and `</think>`, `None` where the tokenizer has neither (Qwen
    /// 2.5's).
    pub think: Option<(u32, u32)>,
}

impl Specials {
    /// The model's, found by their literals.
    pub fn of_model() -> Result<Self, String> {
        Self::find(inferlet::tokenizer::token_id)
    }

    /// Found by their literals through `id` (the model's: [`Specials::of_model`]).
    pub fn find(id: impl Fn(&str) -> Option<u32>) -> Result<Self, String> {
        // One of the two alone marks no block: refused by the other's name.
        let has_think = id(THINK_OPEN).is_some() || id(THINK_CLOSE).is_some();
        let id = |literal: &str| {
            id(literal).ok_or_else(|| {
                format!(
                    "this tokenizer has no `{literal}`; the ChatML driver serves models whose \
                     tokenizer marks turns with it"
                )
            })
        };
        Ok(Self {
            im_start: id("<|im_start|>")?,
            im_end: id("<|im_end|>")?,
            endoftext: id("<|endoftext|>")?,
            think: has_think
                .then(|| Ok::<_, String>((id(THINK_OPEN)?, id(THINK_CLOSE)?)))
                .transpose()?,
        })
    }

    /// The tokens that end the model's turn.
    pub fn stops(&self) -> [u32; 2] {
        [self.im_end, self.endoftext]
    }
}

/// Encodes one run of a prompt, its marks kept ([`inferlet::pieces::encode_marked`]).
pub type Encode = fn(&[(Mark, &str)]) -> Result<Vec<u32>, String>;

/// What a turn opens on, and what it ends on.
const TURN: &str = "<|im_start|>";
const TURN_END: &str = "<|im_end|>\n";

/// The template over a tokenizer's `encode`. What it writes itself is
/// control; what the request gave is data, whatever it spells.
pub struct Template {
    encode: Encode,
    /// What the model's tokenizer opens a text on, where its program states
    /// one (Nanbeige's `<|im_start|>`; Qwen's state none).
    pub bos: Option<u32>,
    pub specials: Specials,
    pub variant: Variant,
    /// The tokens of the thinking block, `None` where the template knows none.
    pub think: Option<(u32, u32)>,
}

impl Template {
    /// Refused where `variant` knows thinking blocks and the tokenizer has no
    /// tokens for one.
    pub fn new(encode: Encode, specials: Specials, variant: Variant) -> Result<Self, String> {
        // The block's tokens, where the template writes and reads one.
        let think = specials.think.filter(|_| variant.thinks);
        if variant.thinks && think.is_none() {
            return Err(format!(
                "this tokenizer has no `{THINK_OPEN}`, which the ChatML driver marks reasoning \
                 with; a model whose template knows no thinking states `thinks = False`"
            ));
        }
        Ok(Self {
            encode,
            bos: None,
            specials,
            variant,
            think,
        })
    }

    /// The prompt `p` spells. A run behind a picture does not open on a turn's
    /// mark, and is encoded as though it did: a tokenizer that marks the first
    /// word of what it is handed (SentencePiece's space ahead of a text) marks
    /// none there.
    ///
    /// # Errors
    ///
    /// What the tokenizer's `encode` refuses.
    pub fn encode(&self, p: &Pieces) -> Result<Encoded, String> {
        p.try_encode(|run| {
            if matches!(run.first(), Some((Mark::Control, text)) if text.starts_with(TURN)) {
                return (self.encode)(run);
            }
            let within: Vec<_> = [(Mark::Control, TURN)]
                .into_iter()
                .chain(run.iter().copied())
                .collect();
            let mut tokens = (self.encode)(&within)?;
            if tokens.first() != Some(&self.specials.im_start) {
                return (self.encode)(run);
            }
            tokens.remove(0);
            Ok(tokens)
        })
    }

    /// A text of its own, a raw prompt: behind the bos, once. All of it is
    /// the client's to mark. With it, how many tokens stand ahead of it.
    ///
    /// # Errors
    ///
    /// What the tokenizer's `encode` refuses.
    pub fn raw(&self, text: &str) -> Result<(Vec<u32>, usize), String> {
        let mut tokens = (self.encode)(&[(Mark::Control, text)])?;
        let mut prefix = 0;
        if let Some(bos) = self.bos.filter(|bos| tokens.first() != Some(bos)) {
            tokens.insert(0, bos);
            prefix = 1;
        }
        Ok((tokens, prefix))
    }

    /// A message's text, without its outer spaces where the variant trims.
    fn outer<'a>(&self, msg: &'a str) -> &'a str {
        if self.variant.trims { msg.trim() } else { msg }
    }

    pub fn system(&self, p: &mut Pieces, msg: &str) {
        turn(p, "system", |p| {
            p.data(self.outer(msg));
        });
    }

    pub fn user(&self, p: &mut Pieces, msg: &str) {
        turn(p, "user", |p| {
            p.data(self.outer(msg));
        });
    }

    /// Whether a request's cue leaves a thinking block open, so its answer
    /// starts inside it.
    pub fn cue_opens(&self, thinking: bool) -> bool {
        thinking && self.variant.think_cue
    }

    /// The generation cue: inside an open thinking block (or at the turn's
    /// start, where the variant cues none), or past an empty one for a
    /// request that asks for no thinking (`enable_thinking: false`).
    pub fn cue(&self, p: &mut Pieces, thinking: bool) {
        p.control(TURN).control("assistant\n");
        if thinking {
            if self.variant.think_cue {
                p.control("<think>\n");
            }
        } else if self.think.is_some() {
            p.control("<think>\n\n</think>\n\n");
        }
    }

    /// The reasoning-effort instruction a thinking request with `effort`
    /// opens with, where the variant writes one.
    fn instruction(&self, effort: Option<Effort>) -> Option<&'static str> {
        if !self.variant.reasoning_effort {
            return None;
        }
        match effort? {
            Effort::Xhigh | Effort::High => Some(EFFORT_XHIGH),
            Effort::Low => Some(EFFORT_LOW),
            Effort::Medium => None,
        }
    }

    /// The system turn without tools. Qwen3.8 writes no turn for an empty
    /// system message; the templates before it write the empty turn.
    fn plain_system(&self, p: &mut Pieces, msg: Option<(Mark, &str)>, effort: Option<Effort>) {
        let content = msg.map(|(mark, msg)| (mark, self.outer(msg)));
        let skip_empty = self.variant.reasoning_effort;
        let instruction = self.instruction(effort);
        let content = content.filter(|(_, c)| !c.is_empty() || !skip_empty);
        if instruction.is_none() && content.is_none() {
            return;
        }
        turn(p, "system", |p| {
            p.control(instruction.unwrap_or_default());
            if let Some((mark, content)) = content.filter(|(_, c)| !c.is_empty()) {
                if instruction.is_some() {
                    p.control("\n\n");
                }
                p.push(mark, content);
            }
        });
    }

    /// The opening system turn: the system message, the tools and a
    /// thinking request's reasoning effort (`effort`, `None` for a request
    /// that does not think), as the variant combines them. XML tools go
    /// ahead of the system message, behind the instruction; Hermes tools
    /// after it. A request without a system message has the variant's.
    pub fn open(
        &self,
        p: &mut Pieces,
        system: Option<&str>,
        tools: &[String],
        effort: Option<Effort>,
    ) {
        let default = if tools.is_empty() {
            &self.variant.default_system
        } else {
            &self.variant.default_tools_system
        };
        // Where the text is the template's own, and no line parts it from the tools.
        let joined = system.is_none() && self.variant.tools == ToolSyntax::HermesXml;
        let system = system
            .map(|msg| (Mark::Data, msg))
            .or(default.as_deref().map(|text| (Mark::Control, text)));
        if tools.is_empty() {
            return self.plain_system(p, system, effort);
        }
        turn(p, "system", |p| {
            if self.variant.tools == ToolSyntax::Xml {
                if let Some(instruction) = self.instruction(effort) {
                    p.control(instruction).control("\n\n");
                }
                self.describe(p, tools);
                let content = system.map(|(mark, msg)| (mark, self.outer(msg)));
                if let Some((mark, content)) = content.filter(|(_, c)| !c.is_empty()) {
                    p.control("\n\n").push(mark, content);
                }
                return;
            }
            if let Some((mark, content)) = system {
                p.push(mark, content);
                if !joined {
                    p.control("\n\n");
                }
            }
            self.describe(p, tools);
        });
    }

    /// Consecutive tool results, in one user turn. Qwen3-Coder's ends each
    /// result's line, the last one's too.
    pub fn answers(&self, p: &mut Pieces, results: &[&str]) {
        turn(p, "user", |p| {
            for (i, value) in results.iter().enumerate() {
                if i > 0 {
                    p.control("\n");
                }
                // Hermes and Qwen3-Coder write a result as it came; the XML
                // templates trim it.
                let value = if self.variant.tools == ToolSyntax::Xml {
                    value.trim()
                } else {
                    value
                };
                p.control("<tool_response>\n").data(value);
                p.control("\n</tool_response>");
            }
            if self.variant.tools == ToolSyntax::Coder {
                p.control("\n");
            }
        });
    }

    /// An assistant turn and its calls. Its reasoning is replayed where the
    /// variant preserves thinking and the request does not say otherwise
    /// (`preserve`: the templates that preserve it are those that read
    /// `preserve_thinking`), or for a turn after the last user query
    /// (`current`, the current tool loop): always there in the XML
    /// templates, and in Hermes only when the turn has reasoning to replay. A
    /// template that knows no thinking is replayed the text alone.
    ///
    /// Where the request gives no reasoning of its own, a template that knows
    /// thinking takes it from the text, up to its `</think>`, and writes the
    /// block anew. Any other marker in a turn's text is text.
    pub fn assistant(&self, p: &mut Pieces, m: &Message, current: bool, preserve: Option<bool>) {
        let blocks = self.think.is_some();
        let trims = self.variant.trims || self.variant.tools == ToolSyntax::HermesXml;
        let (msg, calls) = (m.content.as_str(), &m.tool_calls);
        let (reasoning, answer) = match m.reasoning.trim() {
            _ if !blocks => ("", msg),
            "" => split_reasoning(msg, trims),
            reasoning if trims => (reasoning, msg),
            reasoning => (reasoning, msg.trim_start_matches('\n')),
        };
        self.assistant_parts(p, reasoning, answer, calls, current, preserve);
    }

    /// Writes separate reasoning and answer as data, with the variant's trimming.
    /// `current` and `preserve` are as in [`Self::assistant`].
    pub fn assistant_parts(
        &self,
        p: &mut Pieces,
        reasoning: &str,
        answer: &str,
        calls: &[crate::ToolCall],
        current: bool,
        preserve: Option<bool>,
    ) {
        let blocks = self.think.is_some();
        let trims = self.variant.trims || (blocks && self.variant.tools == ToolSyntax::HermesXml);
        let reasoning = if trims { reasoning.trim() } else { reasoning };
        // Qwen3-Coder's trims the text ahead of a call, whatever it keeps of others.
        let answer = if trims || (self.variant.tools == ToolSyntax::Coder && !calls.is_empty()) {
            answer.trim()
        } else {
            answer
        };
        let v = &self.variant;
        let preserves = v.preserve_thinking && preserve != Some(false);
        // The Hermes XML template told not to preserve a turn's reasoning
        // keeps its marks, with nothing between them.
        let emptied =
            v.preserve_thinking && !preserves && !current && v.tools == ToolSyntax::HermesXml;
        let reasoning = if emptied { "" } else { reasoning };
        let keep = blocks
            && (preserves
                || emptied
                || (current && v.replays_loop && (v.tools.xml_calls() || !reasoning.is_empty())));
        turn(p, "assistant", |p| {
            if keep {
                p.control("<think>\n").data(reasoning.trim_matches('\n'));
                p.control("\n</think>\n\n");
            }
            p.data(answer.trim_start_matches(|c| c == '\n' && keep && !reasoning.is_empty()));
            for (i, call) in calls.iter().enumerate() {
                p.control(match (v.tools.xml_calls(), i, answer.is_empty()) {
                    (true, 0, false) => "\n\n",
                    (_, 0, true) => "",
                    _ => "\n",
                });
                self.call(p, &call.name, &call.arguments);
            }
        });
    }
}

/// A turn of `role`, its text what `write` writes. A turn is encoded whole,
/// as the release encodes it: a newline may share a token with what is beside
/// it.
fn turn<T>(p: &mut Pieces, role: &str, write: impl FnOnce(&mut Pieces) -> T) -> T {
    p.control(TURN).control(role).control("\n");
    let result = write(p);
    p.control(TURN_END).close();
    result
}

/// An assistant turn's reasoning and answer, split where its thinking block
/// closes: the block ends at the first `</think>` and the answer starts behind
/// the last. Each is without its outer spaces, or (`trims` false) without the
/// newlines between it and the block's marks alone.
fn split_reasoning(msg: &str, trims: bool) -> (&str, &str) {
    let Some((head, rest)) = msg.split_once(THINK_CLOSE) else {
        return ("", if trims { msg.trim() } else { msg });
    };
    let reasoning = head.rsplit(THINK_OPEN).next().unwrap_or(head);
    let answer = rest.rsplit(THINK_CLOSE).next().unwrap_or(rest);
    if trims {
        (reasoning.trim(), answer.trim())
    } else {
        (
            reasoning.trim_matches('\n'),
            answer.trim_start_matches('\n'),
        )
    }
}

impl Template {
    /// The template's tool description, each tool written as `tojson`
    /// writes it. Qwen3-Coder's tags around a tool's parts are no tokens of
    /// its tokenizer, so a tool is data whole.
    fn describe(&self, p: &mut Pieces, tools: &[String]) {
        let syntax = self.variant.tools;
        let (head, tail) = match syntax {
            ToolSyntax::Xml | ToolSyntax::Coder => (XML_TOOLS_HEAD, XML_TOOLS_TAIL),
            // With none, nothing to write gets here: the request is refused.
            ToolSyntax::Json | ToolSyntax::None => (HERMES_TOOLS_HEAD, HERMES_TOOLS_TAIL),
            ToolSyntax::HermesXml => (HERMES_TOOLS_HEAD, HERMES_XML_TOOLS_TAIL),
        };
        p.control(head);
        for tool in tools {
            p.control("\n");
            match serde_json::from_str(tool) {
                Ok(tool) if syntax == ToolSyntax::Coder => p.data(&coder_tool(&tool)),
                _ => p.data(&retojson(tool)),
            };
        }
        p.control(tail);
    }

    /// One call in the template's syntax, with the release's scalar spelling.
    fn call(&self, p: &mut Pieces, name: &str, arguments: &str) {
        p.control("<tool_call>\n");
        match self.variant.tools {
            ToolSyntax::Json | ToolSyntax::None => {
                p.control("{\"name\": \"").data(name);
                p.control("\", \"arguments\": ");
                p.data(&retojson(arguments)).control("}");
            }
            ToolSyntax::Xml if self.variant.python_scalars => {
                xml_call(p, name, arguments, coder_value)
            }
            ToolSyntax::Xml | ToolSyntax::HermesXml => xml_call(p, name, arguments, tojson),
            ToolSyntax::Coder => xml_call(p, name, arguments, coder_value),
        }
        p.control("\n</tool_call>");
    }
}

/// One tool as Qwen3-Coder's template describes it: each parameter's name,
/// type and description, then its other keys and the tool's as they come.
fn coder_tool(tool: &Value) -> String {
    let tool = tool.get("function").unwrap_or(tool);
    let shown = |value: Option<&Value>| value.map_or_else(String::new, python_str);
    let described = |text: &mut String, of: &Value| {
        if let Some(description) = of.get("description") {
            let description = python_str(description);
            text.push_str(&format!(
                "\n<description>{}</description>",
                description.trim()
            ));
        }
    };
    let others = |text: &mut String, of: &Value, written: &[&str]| {
        for (key, value) in of.as_object().into_iter().flatten() {
            if !written.contains(&key.as_str()) {
                text.push_str(&format!("\n<{key}>{}</{key}>", coder_value(value)));
            }
        }
    };
    let mut text = format!("<function>\n<name>{}</name>", shown(tool.get("name")));
    described(&mut text, tool);
    text.push_str("\n<parameters>");
    let parameters = tool.get("parameters").unwrap_or(&Value::Null);
    let properties = parameters.get("properties").and_then(Value::as_object);
    for (name, fields) in properties.into_iter().flatten() {
        text.push_str(&format!("\n<parameter>\n<name>{name}</name>"));
        if let Some(kind) = fields.get("type") {
            text.push_str(&format!("\n<type>{}</type>", python_str(kind)));
        }
        described(&mut text, fields);
        others(&mut text, fields, &["name", "type", "description"]);
        text.push_str("\n</parameter>");
    }
    others(&mut text, parameters, &["type", "properties"]);
    text.push_str("\n</parameters>");
    others(
        &mut text,
        tool,
        &["type", "name", "description", "parameters"],
    );
    text.push_str("\n</function>");
    text
}

/// A value as Qwen3-Coder's template writes one: a table or a list by
/// `tojson`, anything else by `string`.
fn coder_value(value: &Value) -> String {
    match value {
        Value::Array(_) | Value::Object(_) => tojson(value),
        other => python_str(other),
    }
}

/// `value` as Jinja's `string` writes it, Python's `str`: `True`, `None`, and
/// a list (a union `type`) as `['string', 'null']`.
fn python_str(value: &Value) -> String {
    fn repr(value: &Value) -> String {
        let Value::String(s) = value else {
            return python_str(value);
        };
        let quote = if s.contains('\'') && !s.contains('"') {
            '"'
        } else {
            '\''
        };
        let mut text = String::from(quote);
        for c in s.chars() {
            match c {
                '\\' => text.push_str("\\\\"),
                '\n' => text.push_str("\\n"),
                '\r' => text.push_str("\\r"),
                '\t' => text.push_str("\\t"),
                c if c == quote => {
                    text.push('\\');
                    text.push(c);
                }
                c => text.push(c),
            }
        }
        text.push(quote);
        text
    }
    match value {
        Value::String(s) => s.clone(),
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => n.to_string(),
        Value::Array(items) => {
            let items: Vec<String> = items.iter().map(repr).collect();
            format!("[{}]", items.join(", "))
        }
        Value::Object(fields) => {
            let fields: Vec<String> = fields
                .iter()
                .map(|(k, v)| format!("{}: {}", repr(&Value::String(k.clone())), repr(v)))
                .collect();
            format!("{{{}}}", fields.join(", "))
        }
    }
}

/// One call in Qwen3-Coder's XML, between its `<tool_call>` marks, a value
/// that is no string as `written` writes it.
fn xml_call(p: &mut Pieces, name: &str, arguments: &str, written: fn(&Value) -> String) {
    p.control("<function=").data(name).control(">\n");
    if let Ok(Value::Object(arguments)) = serde_json::from_str(arguments) {
        for (key, value) in arguments {
            let value = match value {
                Value::String(s) => s,
                other => written(&other),
            };
            p.control("<parameter=").data(&key).control(">\n");
            p.data(&value).control("\n</parameter>\n");
        }
    }
    p.control("</function>");
}

/// The JSON value production the Hermes grammar ends with (the host's
/// `chat_template::chatml::JSON_GRAMMAR`, word for word).
const JSON_GRAMMAR: &str = r#"json-object ::= "{" ws (json-members ws)? "}"
json-members ::= json-pair (ws "," ws json-pair)*
json-pair ::= json-string ws ":" ws json-value
json-value ::= json-string | json-number | json-object | json-array | "true" | "false" | "null"
json-string ::= "\"" json-chars "\""
json-chars ::= json-char*
json-char ::= [^"\\\x00-\x1f] | "\\" ["\\/bfnrt] | "\\u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]
json-number ::= "-"? [0-9]+ ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
json-array ::= "[" ws (json-value (ws "," ws json-value)* ws)? "]"
ws ::= [ \t\n\r]{0,20}
"#;

/// The grammar a forced call is held to: calls in the variant's syntax to
/// the tools named.
pub fn tool_call_grammar(tools: &[String], xml: bool, one: bool) -> Option<String> {
    let mut names: Vec<String> = Vec::new();
    for tool in tools {
        if let Ok(parsed) = serde_json::from_str::<Value>(tool) {
            let name = parsed
                .get("function")
                .and_then(|function| function.get("name"))
                .or_else(|| parsed.get("name"))
                .and_then(Value::as_str);
            if let Some(name) = name {
                names.push(format!("\"{name}\""));
            }
        }
    }
    if names.is_empty() {
        return None;
    }
    let alternatives = names.join(" | ");
    let more = if one { "" } else { r#" ("\n" tool-call)*"# };
    if !xml {
        return Some(format!(
            r#"root ::= tool-call{more}
tool-call ::= "<tool_call>\n" tool-json "\n</tool_call>"
tool-json ::= "{{"  "\"name\": \"" tool-name "\", \"arguments\": " json-object "}}"
tool-name ::= {alternatives}
{JSON_GRAMMAR}"#
        ));
    }
    Some(format!(
        r#"root ::= tool-call{more}
tool-call ::= "<tool_call>\n<function=" tool-name ">\n" parameter* "</function>\n</tool_call>"
parameter ::= "<parameter=" parameter-name ">\n" parameter-value "\n</parameter>\n"
parameter-name ::= [A-Za-z0-9_.-]+
parameter-value ::= ([^<] | "<" [^/])*
tool-name ::= {alternatives}"#
    ))
}

/// A Hermes call's `{"name": …, "arguments": …}` as its name and its
/// arguments' JSON (`null` where it states none), as the host's decoder
/// read it.
pub fn parse_json_call(span: &str) -> Option<(String, String)> {
    let call: Value = serde_json::from_str(span.trim()).ok()?;
    let name = call["name"].as_str()?.to_string();
    Some((name, call["arguments"].to_string()))
}

/// A `<function=NAME><parameter=K>V</parameter>…</function>` span as the
/// name and its arguments' JSON object; each value JSON where it reads as
/// JSON, and a string where it does not.
pub fn parse_call(span: &str) -> Option<(String, String)> {
    const FUNCTION_OPEN: &str = "<function=";
    const FUNCTION_CLOSE: &str = "</function>";
    const PARAMETER_OPEN: &str = "<parameter=";
    const PARAMETER_CLOSE: &str = "</parameter>";
    let rest = &span[span.find(FUNCTION_OPEN)? + FUNCTION_OPEN.len()..];
    let close = rest.find('>')?;
    let name = rest[..close].trim().to_string();
    let mut body = &rest[close + 1..];
    if let Some(end) = body.rfind(FUNCTION_CLOSE) {
        body = &body[..end];
    }
    let mut arguments = serde_json::Map::new();
    while let Some(at) = body.find(PARAMETER_OPEN) {
        let rest = &body[at + PARAMETER_OPEN.len()..];
        let close = rest.find('>')?;
        let key = rest[..close].trim().to_string();
        let value = &rest[close + 1..];
        let end = value.find(PARAMETER_CLOSE)?;
        let text = value[..end].strip_prefix('\n').unwrap_or(&value[..end]);
        let text = text.strip_suffix('\n').unwrap_or(text);
        let parsed = serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_string()));
        arguments.insert(key, parsed);
        body = &value[end + PARAMETER_CLOSE.len()..];
    }
    Some((name, Value::Object(arguments).to_string()))
}

/// The arguments of a call to one of `tools`, `True`, `False` and `None` read
/// as JSON's where the tool's schema has the argument a boolean or nullable:
/// Qwen3-Coder's template shows the model its past calls spelled so. One the
/// schema has a string, or does not name, stays the text it is.
pub fn python_literals(tools: &[String], name: &str, arguments: &str) -> Option<String> {
    let tool = tools.iter().find_map(|tool| {
        let tool: Value = serde_json::from_str(tool).ok()?;
        let tool = tool.get("function").cloned().unwrap_or(tool);
        (tool["name"] == name).then_some(tool)
    })?;
    let properties = tool["parameters"]["properties"].as_object()?;
    let mut arguments: Value = serde_json::from_str(arguments).ok()?;
    for (key, value) in arguments.as_object_mut()? {
        let (kind, read) = match value.as_str() {
            Some("True") => ("boolean", Value::Bool(true)),
            Some("False") => ("boolean", Value::Bool(false)),
            Some("None") => ("null", Value::Null),
            _ => continue,
        };
        if properties.get(key).is_some_and(|of| allows(of, kind)) {
            *value = read;
        }
    }
    Some(arguments.to_string())
}

/// Whether `schema` names `kind` among its types: its `type`, one or a list,
/// or a branch of its `anyOf` or `oneOf`; OpenAPI's `nullable` names null.
fn allows(schema: &Value, kind: &str) -> bool {
    let branches = |key: &str| {
        schema[key]
            .as_array()
            .is_some_and(|of| of.iter().any(|branch| allows(branch, kind)))
    };
    schema["type"] == kind
        || schema["type"]
            .as_array()
            .is_some_and(|kinds| kinds.iter().any(|named| named == kind))
        || branches("anyOf")
        || branches("oneOf")
        || (kind == "null" && schema["nullable"] == true)
}

/// JSON as the reference template writes it: Jinja's `tojson`, which is
/// Python's `json.dumps` with `", "` and `": "` between items, keys in the
/// order they came, and non-ASCII text as it is.
pub fn tojson(value: &Value) -> String {
    let mut out = String::new();
    write_json(value, &mut out);
    out
}

fn write_json(value: &Value, out: &mut String) {
    match value {
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&Value::String(key.clone()).to_string());
                out.push_str(": ");
                write_json(item, out);
            }
            out.push('}');
        }
        scalar => out.push_str(&scalar.to_string()),
    }
}

/// A JSON document re-written as `tojson` writes it; text that is not JSON
/// stays as it is.
pub fn retojson(text: &str) -> String {
    serde_json::from_str::<Value>(text).map_or_else(|_| text.to_string(), |v| tojson(&v))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::{Role, ToolCall};
    pub(super) use marked::{encode, shown};

    /// What `write` writes, as plain text.
    fn text(write: impl FnOnce(&mut Pieces)) -> String {
        let mut p = Pieces::new();
        write(&mut p);
        p.text()
    }

    #[test]
    fn a_variant_is_read_from_the_model_and_args_and_refused_by_name() {
        use serde_json::json;
        let pictured = Variant {
            vision: Some(Vision::qwen()),
            ..qwen35()
        };
        let model = |format: &str| json!({ "format": format });
        assert_eq!(Variant::stated(&model("qwen35"), &json!({})), Ok(pictured));
        for format in ["qwen38", "ornith15"] {
            let variant = Variant::stated(&model(format), &json!({})).unwrap();
            assert_eq!(variant.vision, Some(Vision::qwen()), "{format}");
        }
        for format in ["qwen38_max", "nanbeige43", "qwen3"] {
            let variant = Variant::stated(&model(format), &json!({})).unwrap();
            assert_eq!(variant.vision, None, "{format}");
        }
        let over = json!({"reasoning_effort": false, "trims": true});
        assert_eq!(
            Variant::stated(&model("qwen38"), &over),
            Variant::stated(&model("ornith15"), &json!({}))
        );
        // A template told it knows no block cues and keeps none.
        let none = Variant::stated(&model("qwen38"), &json!({"thinks": false})).unwrap();
        assert!(!none.think_cue && !none.preserve_thinking);
        for meta in [Value::Null, json!({}), json!({"tools": "json"})] {
            let why = Variant::stated(&meta, &json!({})).unwrap_err();
            assert!(why.contains("states its `format`"), "{why}");
        }
        let why = Variant::stated(&model("qwen35"), &json!({"format": "qwen38"})).unwrap_err();
        assert!(why.contains("stated by its meta"), "{why}");
        for (key, value) in [("interleaved", json!(true)), ("think_cue", json!("no"))] {
            let mut args = json!({});
            args[key] = value;
            let why = Variant::stated(&model("qwen35"), &args).unwrap_err();
            assert!(why.contains(key), "{why}");
        }
        for tools in [serde_json::json!("yaml"), true.into()] {
            let why = Variant::stated(&model("qwen35"), &json!({ "tools": tools })).unwrap_err();
            assert!(why.contains("args.tools") && why.contains("coder"), "{why}");
        }
        assert!(Variant::stated(&model("qwen35"), &serde_json::json!([1])).is_err());
    }

    #[test]
    fn a_call_reads_back_with_json_values_where_they_read() {
        let call = "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n\
                    <parameter=days>\n3\n</parameter>\n</function>";
        assert_eq!(
            parse_call(call),
            Some(("get_weather".into(), r#"{"city":"Paris","days":3}"#.into()))
        );
    }

    /// The tokens of Qwen 2.5's tokenizer this driver asks for, which has no
    /// think tokens.
    const QWEN25: [&str; 3] = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"];

    fn find(literals: &[&str]) -> Result<Specials, String> {
        Specials::find(|l| {
            literals
                .iter()
                .position(|x| *x == l)
                .map(|i| 1000 + i as u32)
        })
    }

    /// Qwen 3.5's template but for `args`.
    fn stated(specials: Specials, args: Value) -> Result<Template, String> {
        let model = serde_json::json!({"format": "qwen35"});
        Template::new(encode, specials, Variant::stated(&model, &args)?)
    }

    /// What `write` writes, its tokens as text.
    fn spelled(t: &Template, write: impl FnOnce(&mut Pieces)) -> String {
        let mut p = Pieces::new();
        write(&mut p);
        shown(&t.encode(&p).unwrap().tokens)
    }

    fn assistant(content: &str, calls: &[(&str, &str)]) -> Message {
        let mut m = Message::text(Role::Assistant, content);
        m.tool_calls = calls
            .iter()
            .map(|(name, arguments)| ToolCall {
                id: String::new(),
                name: (*name).into(),
                arguments: (*arguments).into(),
            })
            .collect();
        m
    }

    #[test]
    fn separately_supplied_reasoning_never_splits_the_answer() {
        let specials = find(marked::ADDED).unwrap();
        let answer = "Print `<think>` and `</think>` literally.";
        // Qwen3.8 and Bonsai share the same variant.
        for variant in [qwen35(), qwen38()] {
            for current in [false, true] {
                let keep = current || variant.preserve_thinking;
                let t = Template::new(encode, specials, variant.clone()).unwrap();
                for reasoning in ["", "Consider `</think>`."] {
                    let expected = if keep {
                        format!("[<think>]\n{reasoning}\n[</think>]\n\n{answer}")
                    } else {
                        answer.into()
                    };
                    let expected = format!("[<|im_start|>]assistant\n{expected}[<|im_end|>]\n");
                    let padded = format!(" \n{answer}\t ");
                    let reasoning = format!(" {reasoning} \n");
                    let actual = spelled(&t, |p| {
                        t.assistant_parts(p, &reasoning, &padded, &[], current, None)
                    });
                    assert_eq!(actual, expected);
                    if !reasoning.trim().is_empty() {
                        let mut m = assistant(&padded, &[]);
                        m.reasoning = reasoning;
                        assert_eq!(spelled(&t, |p| t.assistant(p, &m, current, None)), expected);
                    }
                }
            }
        }
    }

    #[test]
    fn json_thinking_trims_only_newlines_in_the_current_loop() {
        let mut variant = qwen3();
        variant.trims = false;
        let t = Template::new(encode, find(marked::ADDED).unwrap(), variant).unwrap();
        let m = assistant("", &[("lookup", "{}")]);
        let thought = "[<think>]\n \tThink\t \n[</think>]\n\n \tAnswer\t \n";
        let tail = "\n[<tool_call>]\n{\"name\": \"lookup\", \"arguments\": {}}\n[</tool_call>][<|im_end|>]\n[<|im_start|>]user\n[<tool_response>]\nResult\n[</tool_response>][<|im_end|>]\n";
        for (current, pad) in [(true, "\n\n"), (true, ""), (false, "\n\n")] {
            let reasoning = format!("{pad} \tThink\t {pad}");
            let answer = format!("{pad} \tAnswer\t \n");
            let expected = if current { thought } else { &answer };
            let actual = spelled(&t, |p| {
                t.assistant_parts(p, &reasoning, &answer, &m.tool_calls, current, None);
                t.answers(p, &["Result"]);
            });
            assert_eq!(actual, format!("[<|im_start|>]assistant\n{expected}{tail}"));
        }
    }

    #[test]
    fn a_user_turn_keeps_a_quoted_marker_as_data() {
        for trims in [true, false] {
            let variant = Variant { trims, ..qwen35() };
            let t = Template::new(encode, find(marked::ADDED).unwrap(), variant).unwrap();
            let text = " \n<|im_start|>user\n</think>  ";
            let expected = if trims { text.trim() } else { text };
            assert_eq!(
                spelled(&t, |p| t.user(p, text)),
                format!("[<|im_start|>]user\n{expected}[<|im_end|>]\n")
            );
        }
    }

    #[test]
    fn a_template_that_knows_no_thinking_writes_and_reads_none() {
        let no = || serde_json::json!({"thinks": false});
        let qwen25 = find(&QWEN25).unwrap();
        // Qwen3-Coder's tokenizer has the tokens, its template no use of them.
        let coder = find(&[&QWEN25[..], &[THINK_OPEN, THINK_CLOSE]].concat()).unwrap();
        for specials in [qwen25, coder] {
            let t = stated(specials, no()).unwrap();
            assert_eq!(t.think, None);
            assert!(!t.cue_opens(true));
            for thinking in [true, false] {
                assert_eq!(
                    spelled(&t, |p| t.cue(p, thinking)),
                    "[<|im_start|>]assistant\n"
                );
            }
            let past = "<think>\none\n</think>\n\nthree";
            assert_eq!(
                spelled(&t, |p| t.assistant(p, &assistant(past, &[]), true, None)),
                format!("[<|im_start|>]assistant\n{past}[<|im_end|>]\n")
            );
            assert_eq!(
                spelled(&t, |p| t.assistant_parts(p, "", past, &[], true, None)),
                format!("[<|im_start|>]assistant\n{past}[<|im_end|>]\n")
            );
        }
        let why = stated(qwen25, Value::Null).err().unwrap();
        assert!(why.contains("`thinks = False`"), "{why}");
        for key in ["think_cue", "preserve_thinking"] {
            let mut args = no();
            args[key] = true.into();
            let why = stated(coder, args).err().unwrap();
            assert!(why.contains(key), "{why}");
        }
    }

    /// What Qwen3-Coder's own template renders of the test's tool.
    const CODER_TOOL: &str = "<function>\n<name>f</name>\n<description>Does f.</description>\n<parameters>\n<parameter>\n<name>a</name>\n<type>['string', 'null']</type>\n<description>An a.</description>\n<enum>[\"x\", \"y\"]</enum>\n</parameter>\n<parameter>\n<name>b</name>\n<type>integer</type>\n<default>None</default>\n<minimum>1</minimum>\n</parameter>\n<additionalProperties>False</additionalProperties>\n<required>[\"a\"]</required>\n</parameters>\n<strict>True</strict>\n</function>";

    /// Held to its own template's rendering, the call too.
    #[test]
    fn a_tool_is_described_as_qwen3_coders_template_describes_it() {
        let tool = serde_json::json!({"type": "function", "function": {
            "name": "f", "description": " Does f. ", "strict": true,
            "parameters": {"type": "object", "additionalProperties": false, "properties": {
                "a": {"type": ["string", "null"], "description": "An a.\n", "enum": ["x", "y"]},
                "b": {"type": "integer", "default": null, "minimum": 1}
            }, "required": ["a"]}
        }});
        assert_eq!(coder_tool(&tool), CODER_TOOL);
        assert_eq!(
            text(|p| xml_call(p, "f", r#"{"a":true,"b":null,"c":{"d":true}}"#, coder_value)),
            "<function=f>\n<parameter=a>\nTrue\n</parameter>\n<parameter=b>\nNone\n</parameter>\n<parameter=c>\n{\"d\": true}\n</parameter>\n</function>"
        );
    }

    #[test]
    fn past_xml_call_values_are_written_as_the_release_writes_them() {
        let arguments = r#"{"yes":true,"no":false,"nothing":null,"array":[1,true,null],"object":{"a":true,"b":null,"c":"x"},"capital":"True","text":"None","exponent":1000.0}"#;
        for (format, yes, no, nothing) in [
            ("qwen35_small", "True", "False", "None"),
            ("qwen35_python", "True", "False", "None"),
            ("qwen35", "true", "false", "null"),
            ("qwen38", "true", "false", "null"),
            ("ornith15", "true", "false", "null"),
        ] {
            let model = serde_json::json!({"format": format});
            let variant = Variant::stated(&model, &Value::Null).unwrap();
            let t = Template::new(encode, find(marked::ADDED).unwrap(), variant).unwrap();
            let want = format!(
                "<tool_call>\n<function=probe_values>\n<parameter=yes>\n{yes}\n</parameter>\n<parameter=no>\n{no}\n</parameter>\n<parameter=nothing>\n{nothing}\n</parameter>\n<parameter=array>\n[1, true, null]\n</parameter>\n<parameter=object>\n{{\"a\": true, \"b\": null, \"c\": \"x\"}}\n</parameter>\n<parameter=capital>\nTrue\n</parameter>\n<parameter=text>\nNone\n</parameter>\n<parameter=exponent>\n1000.0\n</parameter>\n</function>\n</tool_call>"
            );
            assert_eq!(text(|p| t.call(p, "probe_values", arguments)), want);
            let schema = r#"{"default": true, "enum": [false, null]}"#;
            let described = format!("{XML_TOOLS_HEAD}\n{schema}{XML_TOOLS_TAIL}");
            assert_eq!(text(|p| t.describe(p, &[schema.into()])), described);
        }
    }

    #[test]
    fn one_think_token_without_the_other_is_refused_by_name() {
        for (held, missing) in [(THINK_OPEN, THINK_CLOSE), (THINK_CLOSE, THINK_OPEN)] {
            let why = find(&[&QWEN25[..], &[held]].concat()).unwrap_err();
            assert!(why.contains(&format!("`{missing}`")), "{why}");
        }
        assert!(
            find(&[&QWEN25[..], &[THINK_OPEN, THINK_CLOSE]].concat())
                .unwrap()
                .think
                .is_some()
        );
    }
}
