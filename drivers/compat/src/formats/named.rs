//! A chat format by its name, for a guest that is no driver: the prompt a
//! release's template writes for a conversation, and the tokens that end the
//! model's turn. Named as `drivers/README.md` names them, `<driver>/<format>`
//! (`chatml/qwen3`); a bare format names one where no other driver has it.

use std::cell::RefCell;
use std::sync::OnceLock;

use crate::{ChatRequest, Message, Role, Thinking};
use inferlet::pieces::{Encoded, Pieces, Span};
use inferlet::tokenizer::token_id;
use serde_json::json;

use crate::prompt;

use super::{
    chatml, deepseek, gemma, glm, inkling, inst, invoke, lfm, llama, minimax, nemotron, qwen4,
    turns,
};

/// Every chat format, `<driver>/<format>`.
pub const NAMES: &[&str] = &[
    "chatml/nanbeige43",
    "chatml/ornith15",
    "chatml/qwen25",
    "chatml/qwen25_vl",
    "chatml/qwen3",
    "chatml/qwen35",
    "chatml/qwen35_python",
    "chatml/qwen35_small",
    "chatml/qwen38",
    "chatml/qwen38_max",
    "chatml/qwen3_coder",
    "chatml/qwen3_instruct",
    "chatml/qwen3_thinking",
    "chatml/qwen3_vl",
    "chatml/qwen3_vl_thinking",
    "chatml/qwq",
    "deepseek/r1",
    "deepseek/r1_0528",
    "deepseek/r1_distill",
    "deepseek/v3",
    "deepseek/v32",
    "deepseek/v4",
    "deepseek/v41",
    "gemma/gemma2",
    "gemma/gemma3",
    "gemma/gemma4",
    "gemma/gemma4_e",
    "glm/glm45",
    "glm/glm47",
    "glm/glm53",
    "glm/glm53_flash",
    "inkling/inkling",
    "inkling/inkling2",
    "inst/devstral",
    "inst/mistral_small_3p1",
    "inst/sys",
    "inst/v1",
    "inst/v15",
    "inst/v3",
    "inst/v3_tight",
    "invoke/dots",
    "invoke/ernie",
    "invoke/gigachat",
    "invoke/minicpm",
    "lfm/lfm2",
    "lfm/lfm25",
    "lfm/lfm3",
    "llama/llama3",
    "llama/llama31",
    "llama/llama32",
    "llama/llama4",
    "minimax/m25",
    "minimax/m27",
    "minimax/m3",
    "minimax/m3p1",
    "nemotron/nano",
    "nemotron/super",
    "nemotron/ultra",
    "nemotron/cascade3",
    "qwen4/qwen4",
    "turns/falcon",
    "turns/granite_docling",
    "turns/moondream2",
    "turns/paddleocr_vl",
    "turns/phi4",
    "turns/phi4_mini",
    "turns/phi4_mini_reasoning",
    "turns/phi4_reasoning",
    "turns/unlimited_ocr",
];

/// The full name `name` stands for: itself, or the one full name a bare
/// format has.
///
/// # Errors
///
/// A name no format has, or a bare one two drivers share, listing the
/// names it might be.
pub fn resolve(name: &str) -> Result<&'static str, String> {
    if let Some(full) = NAMES.iter().find(|full| **full == name) {
        return Ok(full);
    }
    let bare: Vec<&'static str> = NAMES
        .iter()
        .copied()
        .filter(|full| {
            full.split_once('/')
                .is_some_and(|(_, format)| format == name)
        })
        .collect();
    match bare[..] {
        [one] => Ok(one),
        [] => Err(format!(
            "no chat format is named `{name}`; the formats are {}",
            NAMES.join(", ")
        )),
        _ => Err(format!(
            "`{name}` is a format of more than one driver: name one of {}",
            bare.join(", ")
        )),
    }
}

/// The literals [`chatml::Specials`] and [`deepseek::Specials`] find the
/// model's stops and `<bos>` by.
const CHATML_STOPS: [&str; 2] = ["<|im_end|>", "<|endoftext|>"];
const DEEPSEEK_BOS: &str = "<｜begin▁of▁sentence｜>";
const DEEPSEEK_END_OF_SENTENCE: &str = "<｜end▁of▁sentence｜>";
const DEEPSEEK_END_OF_TURN: &str = "<|EOT|>";

/// A family's template, as its format reads.
#[derive(Clone, Debug)]
enum Family {
    Chatml(chatml::Variant),
    Deepseek(deepseek::Variant),
    Gemma(gemma::Variant),
    Glm(glm::Variant),
    Inkling(inkling::Format),
    Inst(inst::Variant),
    Invoke(invoke::Format),
    Lfm(lfm::Variant),
    Llama(llama::Variant),
    Minimax(minimax::Variant),
    Nemotron(nemotron::Variant),
    Qwen4,
    Turns(turns::Template),
}

/// A chat format: what a release's template writes, by name.
#[derive(Clone, Debug)]
pub struct Format {
    name: &'static str,
    family: Family,
    stops: OnceLock<Vec<u32>>,
}

impl Format {
    /// The format `name` names (see [`resolve`]).
    ///
    /// # Errors
    ///
    /// A name [`resolve`] refuses.
    pub fn named(name: &str) -> Result<Self, String> {
        let name = resolve(name)?;
        let (driver, format) = name
            .split_once('/')
            .expect("every name is <driver>/<format>");
        let model = json!({ "format": format });
        let args = json!({});
        let family = match driver {
            "chatml" => Family::Chatml(chatml::Variant::stated(&model, &args)?),
            "deepseek" => Family::Deepseek(deepseek::Variant::stated(&model, &args)?),
            "gemma" => Family::Gemma(gemma::Variant::stated(&model, &args)?),
            "glm" => Family::Glm(glm::Variant::stated(&model, &args)?),
            "inkling" => Family::Inkling(inkling::Format::stated(&model, &args)?),
            "inst" => Family::Inst(inst::Variant::stated(&model, &args)?),
            "invoke" => Family::Invoke(invoke::Format::stated(&model, &args)?),
            "lfm" => Family::Lfm(lfm::Variant::stated(&model, &args)?),
            "llama" => Family::Llama(llama::Variant::stated(&model, &args)?),
            "minimax" => Family::Minimax(minimax::Variant::stated(&model, &args)?),
            "nemotron" => Family::Nemotron(nemotron::Variant::stated(&model, &args)?),
            "qwen4" => Family::Qwen4,
            "turns" => {
                let template = turns::Template::stated(&model, &args)?;
                if template.chat.is_none() {
                    return Err(format!("`{name}` completes text and writes no chat"));
                }
                Family::Turns(template)
            }
            _ => unreachable!("`{driver}` is a driver of NAMES"),
        };
        Ok(Self {
            name,
            family,
            stops: OnceLock::new(),
        })
    }

    /// The format a guest's input names, `None` refused with the names.
    ///
    /// # Errors
    ///
    /// No name, or one [`Format::named`] refuses.
    pub fn asked(name: Option<&str>) -> Result<Self, String> {
        match name {
            Some(name) => Self::named(name),
            None => Err(format!(
                "name the model's chat format (`format`), one of {}",
                NAMES.join(", ")
            )),
        }
    }

    /// How the release it names reads a picture, where it reads any: the
    /// release's own, a miniature's square side not stated.
    #[must_use]
    pub fn vision(&self) -> Option<crate::vision::Vision> {
        match &self.family {
            Family::Chatml(v) => v.vision.clone(),
            Family::Gemma(v) => v.vision.clone(),
            Family::Glm(v) => v.vision.clone(),
            Family::Inkling(f) => f.vision.clone(),
            Family::Turns(t) => t.vision.clone(),
            Family::Inst(v) => v.vision.clone(),
            Family::Llama(v) => v.vision.clone(),
            Family::Qwen4 => Some(crate::vision::Vision::qwen()),
            _ => None,
        }
    }

    /// Its full name, `<driver>/<format>`.
    #[must_use]
    pub fn name(&self) -> &'static str {
        self.name
    }

    /// The literals of the tokens that end the model's turn: those the
    /// model must have, and those it may.
    #[must_use]
    pub fn stop_literals(&self) -> (Vec<&str>, Vec<&str>) {
        let all = |stops: &[&'static str]| (stops.to_vec(), Vec::new());
        match &self.family {
            Family::Chatml(_) | Family::Qwen4 => all(&CHATML_STOPS),
            Family::Deepseek(_) => (vec![DEEPSEEK_END_OF_SENTENCE], vec![DEEPSEEK_END_OF_TURN]),
            Family::Turns(t) => {
                let stated = t.stop.iter().chain(&t.end);
                (stated.map(String::as_str).collect(), Vec::new())
            }
            Family::Gemma(v) => all(v.stops()),
            Family::Glm(_) => all(&glm::STOPS),
            Family::Inkling(_) => all(&inkling::STOPS),
            Family::Inst(v) => all(v.stops()),
            Family::Invoke(f) => all(f.stops()),
            Family::Lfm(_) => all(&lfm::STOPS),
            Family::Llama(v) => all(v.stops()),
            Family::Minimax(_) => all(&minimax::STOPS),
            Family::Nemotron(_) => all(&nemotron::STOPS),
        }
    }

    /// The model's tokens that end its turn.
    ///
    /// # Errors
    ///
    /// One the model must have and its tokenizer has no token for: the
    /// format is not the model's.
    pub fn stop_tokens(&self) -> Result<Vec<u32>, String> {
        let (must, may) = self.stop_literals();
        let mut stops = must
            .iter()
            .map(|literal| {
                token_id(literal).ok_or_else(|| {
                    format!(
                        "the model has no token `{literal}`, which `{}` ends a turn on: it is \
                         not this model's format",
                        self.name
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        stops.extend(may.iter().filter_map(|literal| token_id(literal)));
        Ok(stops)
    }

    /// Whether `token` ends the model's turn: one of [`Format::stop_tokens`],
    /// read once.
    #[must_use]
    pub fn is_stop(&self, token: u32) -> bool {
        self.stops
            .get_or_init(|| self.stop_tokens().unwrap_or_default())
            .contains(&token)
    }

    /// What a raw completion prompt opens on, as the template writes it.
    #[must_use]
    pub fn bos(&self) -> Bos {
        match &self.family {
            Family::Gemma(_) => Bos::Literal(gemma::BOS),
            Family::Inst(_) => Bos::Literal(inst::BOS),
            Family::Llama(_) => Bos::Literal(llama::BOS),
            Family::Deepseek(_) => Bos::Literal(DEEPSEEK_BOS),
            Family::Invoke(f) => f.bos().map_or(Bos::None, Bos::Literal),
            Family::Chatml(_) | Family::Lfm(_) | Family::Turns(_) => Bos::Role,
            Family::Glm(_) | Family::Inkling(_) | Family::Minimax(_) | Family::Nemotron(_) => {
                Bos::None
            }
            Family::Qwen4 => Bos::None,
        }
    }

    /// What a raw completion prompt opens on: the model's `<bos>` where the
    /// template writes one, else nothing. A raw prompt is
    /// `prefix() ++ encode(text)`.
    #[must_use]
    pub fn prefix(&self) -> Vec<u32> {
        match self.bos() {
            Bos::Literal(literal) => token_id(literal).into_iter().collect(),
            Bos::Role => inferlet::model::role("bos").into_iter().collect(),
            Bos::None => Vec::new(),
        }
    }

    /// A system message and a user's, then the cue: thinking as `thinking`
    /// asks, the model's default where it is `None`.
    ///
    /// # Errors
    ///
    /// What the template refuses of the request.
    pub fn prompt(
        &self,
        system: Option<&str>,
        user: &str,
        thinking: Option<bool>,
    ) -> Result<Vec<u32>, String> {
        let mut messages = Vec::new();
        if let Some(system) = system {
            messages.push(Message::text(Role::System, system));
        }
        messages.push(Message::text(Role::User, user));
        let mut req = ChatRequest::new(messages);
        req.thinking = match thinking {
            None => Thinking::ModelDefault,
            Some(true) => Thinking::Enabled,
            Some(false) => Thinking::Disabled,
        };
        let encoded = self.render(&req, |_| unreachable!("a prompt of text holds no picture"))?;
        Ok(encoded.tokens)
    }

    /// `req`'s conversation and the cue, as the template writes it, each
    /// picture as the span `see` gives its bytes; or a completion's prompt,
    /// its ids as they came or its text after the model's `<bos>`.
    ///
    /// # Errors
    ///
    /// What the template refuses of the request, or `see` of a picture, the
    /// format named.
    pub fn render(
        &self,
        req: &ChatRequest,
        see: impl FnMut(&[u8]) -> Result<Span, String>,
    ) -> Result<Encoded, String> {
        self.rendered(req, see)
            .map_err(|why| format!("`{}`: {why}", self.name))
    }

    fn rendered(
        &self,
        req: &ChatRequest,
        see: impl FnMut(&[u8]) -> Result<Span, String>,
    ) -> Result<Encoded, String> {
        let see = RefCell::new(see);
        let see = |bytes: &[u8]| (see.borrow_mut())(bytes);
        if let Some(tokens) = self.encoded_as_written(req, Tokenizer::model, &see) {
            return tokens;
        }
        let text = |raw: &str| {
            let bos = self.prefix().first().copied();
            prompt::after_bos(raw, bos, inferlet::model::encode)
        };
        let pieces = match prompt::completion(req, text) {
            Some((pieces, _)) => pieces,
            None => {
                let spans = (req.messages.iter())
                    .map(|m| m.images.iter().map(|b| see(b)).collect())
                    .collect::<Result<Vec<_>, String>>()?;
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_secs());
                self.pieces(req, &spans, now)?
            }
        };
        prompt::encoded(&pieces, inferlet::pieces::encode_marked, || {
            inferlet::model::role("bos")
        })
    }

    /// `req` encoded by a template that encodes as it writes (ChatML's,
    /// DeepSeek's, Qwen 4's) over `tokenizer`; `None` for one that writes pieces
    /// ([`Format::pieces`]).
    fn encoded_as_written(
        &self,
        req: &ChatRequest,
        tokenizer: impl Fn() -> Tokenizer,
        see: See<'_>,
    ) -> Option<Result<Encoded, String>> {
        let chatml = |variant: &chatml::Variant| {
            let tokenizer = tokenizer();
            let specials = chatml::Specials::find(tokenizer.id)?;
            let mut t = chatml::Template::new(tokenizer.marked, specials, variant.clone())?;
            t.bos = tokenizer.bos;
            let built = chatml::prompt::build_with(req, &t, |bytes| Ok((see(bytes)?, ())))?;
            Ok(Encoded {
                tokens: built.tokens,
                ends: built.ends,
                media: built.at,
            })
        };
        let deepseek = |variant: &deepseek::Variant| {
            if req.messages.iter().any(|m| !m.images.is_empty()) {
                return Err("this model's template writes no pictures".into());
            }
            let tokenizer = tokenizer();
            let specials = deepseek::Specials::find(tokenizer.id)?;
            let t = deepseek::Template::new(tokenizer.plain, specials, *variant)?;
            deepseek::prompt::tools_written(req, &t)?;
            let built = deepseek::prompt::build(req, &t)?;
            Ok(Encoded {
                tokens: built.tokens,
                ends: built.ends,
                media: Vec::new(),
            })
        };
        match &self.family {
            Family::Chatml(variant) => Some(chatml(variant)),
            Family::Deepseek(variant) => Some(deepseek(variant)),
            Family::Qwen4 => Some(
                qwen4::prompt::build_with(req, tokenizer().marked, |bytes| Ok((see(bytes)?, ())))
                    .map(|built| Encoded {
                        tokens: built.tokens,
                        ends: built.ends,
                        media: built.at,
                    }),
            ),
            _ => None,
        }
    }

    /// `req`'s conversation and the cue as the template writes it, at `time`
    /// (unix seconds), each message's pictures as `spans` holds them.
    ///
    /// # Errors
    ///
    /// What the template refuses of the request.
    pub fn pieces(
        &self,
        req: &ChatRequest,
        spans: &[Vec<Span>],
        time: u64,
    ) -> Result<Pieces, String> {
        Ok(match &self.family {
            Family::Chatml(_) | Family::Deepseek(_) | Family::Qwen4 => {
                return Err(format!(
                    "`{}`'s template encodes as it writes: render it (`Format::render`)",
                    self.name
                ));
            }
            Family::Gemma(v) => v.write(req, spans)?.0,
            Family::Glm(v) => {
                let mut pictures = spans.iter().flatten().cloned();
                v.write(req, &mut |_| {
                    pictures
                        .next()
                        .ok_or_else(|| "a picture past those seen".to_string())
                })?
            }
            Family::Inkling(f) => f.write(req, spans)?,
            Family::Inst(v) => v.write(req, time, spans)?,
            Family::Invoke(f) => f.write(req)?,
            Family::Lfm(v) => v.write(req)?,
            Family::Llama(v) => v.write(req, time, spans)?,
            Family::Minimax(v) => v.write(req)?,
            Family::Nemotron(v) => v.write(req)?,
            Family::Turns(t) => {
                if let Some(why) = t.refuses(req) {
                    return Err(why);
                }
                let chat = t
                    .chat
                    .as_ref()
                    .expect("a turns format of NAMES writes chat");
                let mut pictures = spans.iter().flatten().cloned();
                chat.write(req, |p, _, _| {
                    let span = pictures
                        .next()
                        .ok_or_else(|| "a picture past those seen".to_string())?;
                    p.span(span);
                    Ok(())
                })?
            }
        })
    }
}

/// What reads a picture's bytes: the span it stands as.
type See<'a> = &'a dyn Fn(&[u8]) -> Result<Span, String>;

/// The tokenizer a template that encodes as it writes reads: the model's,
/// or the table's test's recording.
struct Tokenizer {
    marked: chatml::Encode,
    plain: fn(&str) -> Vec<u32>,
    id: fn(&str) -> Option<u32>,
    bos: Option<u32>,
}

impl Tokenizer {
    fn model() -> Self {
        Self {
            marked: inferlet::pieces::encode_marked,
            plain: inferlet::model::encode,
            id: token_id,
            bos: inferlet::model::role("bos"),
        }
    }
}

/// What a raw completion prompt opens on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bos {
    /// The token this literal spells.
    Literal(&'static str),
    /// The token the model gives the role `bos`, where it gives one.
    Role,
    /// Nothing.
    None,
}

#[cfg(test)]
mod table;

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use serde_json::Value;

    use super::*;
    use crate::formats::latent;

    /// The literals named here are those the families' specials find.
    #[test]
    fn the_stops_named_here_are_those_the_specials_find() {
        let literals = [
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            DEEPSEEK_BOS,
            "<｜User｜>",
            "<｜Assistant｜>",
            DEEPSEEK_END_OF_SENTENCE,
            DEEPSEEK_END_OF_TURN,
        ];
        let id = |literal: &str| {
            literals
                .iter()
                .position(|l| *l == literal)
                .map(|i| i as u32)
        };
        let chatml = chatml::Specials::find(id).unwrap();
        assert_eq!(chatml.stops().map(|i| literals[i as usize]), CHATML_STOPS);
        let deepseek = deepseek::Specials::find(id).unwrap();
        assert_eq!(deepseek.bos, 3);
        let stops: Vec<&str> = deepseek
            .stops()
            .iter()
            .map(|i| literals[*i as usize])
            .collect();
        assert_eq!(stops, [DEEPSEEK_END_OF_SENTENCE, DEEPSEEK_END_OF_TURN]);
    }

    #[test]
    fn every_name_opens_its_family_s_format() {
        for name in NAMES {
            let format = Format::named(name).unwrap_or_else(|why| panic!("{name}: {why}"));
            assert_eq!(format.name(), *name);
        }
    }

    /// Each route `drivers/README.md` lists, as `(program, driver)`: the
    /// program's spelling (`qwen3(size=8b)`) and its driver's name.
    fn routes() -> Vec<(String, String)> {
        let readme = include_str!("../../../README.md");
        readme
            .lines()
            .filter_map(|line| {
                let program = line.strip_prefix("| `")?.split('`').next()?;
                let driver = line.split("driver = \"").nth(1)?.split('"').next()?;
                let driver = driver.trim_end_matches(".wasm");
                Some((program.to_string(), driver.to_string()))
            })
            .collect()
    }

    /// The program `spelling` names.
    fn program(spelling: &str) -> poem::star::Program {
        let models = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models");
        let (stem, args) = spelling.split_once('(').unwrap_or((spelling, ")"));
        let args = args
            .strip_suffix(')')
            .expect("a spelling closes its arguments");
        let args = if args.is_empty() {
            poem::Args::new()
        } else {
            poem::Args::parse(args.split(',')).expect("a spelling's arguments parse")
        };
        let source = poem::star::Source::dir(models);
        poem::star::Program::open_with_args(&source, &format!("{stem}.poem"), &args)
            .unwrap_or_else(|e| panic!("`{spelling}`: {e:#}"))
    }

    /// What the program `spelling` publishes of itself (its meta).
    fn meta(spelling: &str) -> Value {
        serde_json::from_str(&program(spelling).meta()).expect("meta is JSON")
    }

    #[test]
    fn qwen_sizes_state_their_past_call_format() {
        for (size, format) in [
            ("d4b", "qwen35_python"),
            ("d27b", "qwen35_python"),
            ("3p6_27b", "qwen35"),
            ("3p6_35b_a3b", "qwen35"),
        ] {
            let spelling = format!("qwen35(size={size})");
            assert_eq!(meta(&spelling)["format"], format, "{size}");
        }
    }

    /// A format whose template writes no system message refuses one to an
    /// inferlet too, by the format's name, not writing the prompt without it.
    #[test]
    fn a_message_a_template_cannot_hold_is_refused_not_left_out() {
        let format = Format::named("turns/phi4_reasoning").unwrap();
        let user = ChatRequest::new(vec![Message::text(Role::User, "hi")]);
        let written = format.pieces(&user, &[], 0).unwrap().text();
        assert!(written.contains("hi"), "{written}");
        assert_eq!(
            format.prompt(Some("Be brief."), "hi", None).unwrap_err(),
            "`turns/phi4_reasoning`: this model's template writes no system message"
        );
    }

    /// A program the turns driver serves with no chat format states the
    /// token its text ends on, its tokenizer's `eos`, where a route states
    /// no `stop`: those that state none, named.
    #[test]
    fn every_base_program_states_its_eos() {
        let unstated: Vec<String> = routes()
            .into_iter()
            .filter(|(program, driver)| driver == "turns" && meta(program).get("format").is_none())
            .filter(|(spelling, _)| {
                let program = program(spelling);
                let mut specs = program.tokenizers().values();
                !specs.any(|(spec, _)| spec.roles.contains_key("eos"))
            })
            .map(|(program, _)| program)
            .collect();
        assert!(unstated.is_empty(), "no `eos` stated: {unstated:?}");
    }

    /// Every program a format driver serves states the format it is
    /// written in, one that driver holds; a turns model may state none and
    /// serve completions alone. The names are those formats, each once.
    #[test]
    fn every_served_program_states_a_format_its_driver_holds() {
        let drivers: BTreeSet<&str> = NAMES.iter().filter_map(|n| n.split('/').next()).collect();
        let mut stated = BTreeSet::new();
        for (program, driver) in routes() {
            let meta = meta(&program);
            // (a one-step restorer reads no prompt)
            if driver == "latent" && meta.pointer("/latent/restore").is_some() {
                continue;
            }
            if driver == "latent" {
                let read = latent::stated(&meta, &json!({}));
                assert!(read.is_ok(), "{program}: {}", read.unwrap_err());
                continue;
            }
            if !drivers.contains(driver.as_str()) {
                if driver == "harmony" {
                    assert_eq!(meta["format"], driver.as_str(), "{program}");
                }
                continue;
            }
            let Some(format) = meta.get("format") else {
                assert_eq!(driver, "turns", "{program} states no format");
                continue;
            };
            let name = format!("{driver}/{}", format.as_str().expect("a format is a name"));
            Format::named(&name).unwrap_or_else(|why| panic!("{program}: {why}"));
            stated.insert(name);
        }
        let names: BTreeSet<String> = NAMES.iter().map(|n| (*n).to_string()).collect();
        assert_eq!(names.len(), NAMES.len(), "a name is listed twice");
        assert_eq!(names, stated);
    }

    /// Every size of a chat driver's families states a `sampling` a request
    /// takes its unnamed values from, or none.
    #[test]
    fn every_size_states_a_sampling_a_request_reads() {
        const OTHERS: [&str; 5] = ["asr", "embed", "latent", "marked", "tts"];
        let models = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models");
        let source = poem::star::Source::dir(models);
        let families: BTreeSet<String> = routes()
            .into_iter()
            .filter(|(_, driver)| !OTHERS.contains(&driver.as_str()))
            .filter_map(|(program, _)| program.split('(').next().map(str::to_string))
            .collect();
        let mut stated = 0;
        for family in families {
            let entry = format!("{family}.poem");
            let args = poem::Args::new();
            let program = poem::star::Program::open_with_args(&source, &entry, &args)
                .unwrap_or_else(|e| panic!("`{family}`: {e:#}"));
            for size in program.sizes() {
                let meta = meta(&format!("{family}(size={size})"));
                let mut sampling = crate::Sampling::default();
                sampling
                    .or_release(&meta)
                    .unwrap_or_else(|why| panic!("`{family}` `{size}`: {why}"));
                stated += usize::from(sampling != crate::Sampling::default());
            }
        }
        assert!(stated > 0);
    }

    #[test]
    fn a_bare_format_names_the_one_driver_that_has_it() {
        assert_eq!(resolve("qwen3"), Ok("chatml/qwen3"));
        assert_eq!(resolve("llama/llama31"), Ok("llama/llama31"));
        assert_eq!(resolve("gemma4_e"), Ok("gemma/gemma4_e"));
    }

    #[test]
    fn a_bare_format_two_drivers_have_is_refused_naming_both() {
        let why = resolve("v3").unwrap_err();
        assert!(
            why.contains("deepseek/v3") && why.contains("inst/v3"),
            "{why}"
        );
    }

    #[test]
    fn an_unknown_name_is_refused_listing_every_format() {
        for asked in ["qwen9", "chatml/qwen9", "nope/qwen3"] {
            let why = Format::named(asked).unwrap_err();
            assert!(why.contains(asked), "{why}");
            assert!(NAMES.iter().all(|n| why.contains(n)), "{why}");
        }
        let why = Format::asked(None).unwrap_err();
        assert!(NAMES.iter().all(|n| why.contains(n)), "{why}");
    }

    #[test]
    fn qwen4_keeps_message_ends_and_picture_offsets() {
        let mut req = ChatRequest::new(vec![Message::text(Role::User, "before")]);
        req.messages[0].push_image(vec![7]);
        req.messages[0].push_text("after");
        let tokenizer = || Tokenizer {
            marked: |_| Ok(vec![0]),
            plain: |_| unreachable!(),
            id: |_| unreachable!(),
            bos: None,
        };
        let format = Format::named("qwen4").unwrap();
        let built =
            format.encoded_as_written(&req, tokenizer, &|_| Ok(Span::new(&[1], 2, 1, &[3])));
        assert!(matches!(built, Some(Ok(e)) if e.ends == [3, 10] && e.media == [6]));
    }
}
