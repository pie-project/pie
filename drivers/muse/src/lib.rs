//! The muse driver: Muse Glimmer and Muse Spark chat over the OpenAI, Anthropic and
//! Gemini APIs.
//!
//! Its `main` reads each request and serves it by [`compat::turn`]:
//! the prompt is the template's ([`template`]), the answer read by the
//! message each token is in ([`demux`]).

pub use compat::formats::muse as template;
pub use compat::formats::muse::demux;

use compat::guide::Format;
use compat::turn::{Named, Opened};
use compat::vision::Vision;
use compat::{ApiError, ChatProtocol, ChatRequest, Host};
use inferlet::guide::Guide;

use crate::demux::{Demux, Marks};
use crate::template::{BOS, STOPS};

#[inferlet::driver]
async fn serve(
    req: inferlet::Request,
    args: serde_json::Value,
) -> Result<inferlet::Response, inferlet::Response> {
    let (call, model) = compat::turn::open(&req, &args, false, Model::load).await?;
    let reply = compat::turn::serve(call, &model.stops, |protocol, req, host| {
        model.open(protocol, req, host)
    });
    Ok(reply.await)
}

/// What the template says of the loaded model.
struct Model {
    marks: Marks,
    /// The tokens that end its turn.
    stops: Vec<u32>,
    bos: u32,
    vision: Option<Vision>,
    format: template::Format,
    /// The day the system message states.
    time: u64,
}

impl Model {
    fn load(args: &serde_json::Value, time: u64) -> Result<Self, String> {
        let format = template::stated(&inferlet::meta::meta_value()?, args)?;
        Ok(Self {
            vision: Vision::of_model()?,
            ..Self::find(inferlet::tokenizer::token_id, format, time)?
        })
    }

    /// Its tokens found by their literals through `id`.
    fn find(
        id: impl Fn(&str) -> Option<u32>,
        format: template::Format,
        time: u64,
    ) -> Result<Self, String> {
        let id = |literal: &str| {
            id(literal).ok_or_else(|| {
                format!(
                    "this tokenizer has no `{literal}`; the muse driver serves models whose \
                     tokenizer frames messages with it"
                )
            })
        };
        Ok(Self {
            marks: Marks {
                start: id("<|start|>")?,
                message: id("<|message|>")?,
                eom: id("<|eom|>")?,
            },
            stops: STOPS.iter().map(|s| id(s)).collect::<Result<_, _>>()?,
            bos: id(BOS)?,
            vision: None,
            format,
            time,
        })
    }

    /// The grammar a request holds the output to, live: a completion's
    /// document whole, or a structural tag's where its triggers open them.
    /// A chat's answer is a message among others, which no grammar here
    /// holds: its schema is stated in the system message, as the template
    /// states it.
    fn guide(&self, req: &ChatRequest) -> Result<Option<Guide>, String> {
        if compat::guide::forced(req)?.is_some() {
            return Err(
                "this model's driver holds no call to the tool `tool_choice` names: let the \
                 model choose (`auto`)"
                    .into(),
            );
        }
        let stops = self.stops.as_slice();
        let raw = req.raw_prompt.is_some() || req.prompt_tokens.is_some();
        Ok(match compat::guide::format(req)? {
            Format::Text => None,
            Format::Tag(tag) => Some(compat::guide::tag(tag, [stops, stops].concat())),
            Format::Document(grammar) if raw => Some(Guide::whole(&grammar, stops)),
            Format::Document(_) => None,
        })
    }

    fn open(
        &self,
        protocol: &ChatProtocol,
        req: &ChatRequest,
        host: &Host,
    ) -> Result<Opened<Named<Demux>>, ApiError> {
        // A grammar that cannot be built and a conversation the template
        // refuses are the request's mistakes, a 400 in its protocol's shape.
        let invalid = |e: String| protocol.invalid(e);
        let guide = self.guide(req).map_err(invalid)?;
        let text =
            |raw: &str| compat::prompt::after_bos(raw, Some(self.bos), inferlet::model::encode);
        let prompt = compat::prompt::build_heard(req, text, |images, clips| {
            let media = template::Media {
                pictures: compat::prompt::pictures(self.vision.as_ref(), req, images)?,
                clips: compat::prompt::clips(req, clips)?,
            };
            (self.format.write)(req, self.time, &media)
        })
        .map_err(invalid)?;
        let raw = req.raw_prompt.is_some() || req.prompt_tokens.is_some();
        let callable = !req.callable_tools().is_empty();
        let bytes = inferlet::tokenizer::said;
        let demux = Demux::new(bytes, self.marks, callable, raw).spark(self.format.spark);
        Ok(Opened {
            prompt,
            guide,
            read: Named::new(demux, host, req),
        })
    }
}
