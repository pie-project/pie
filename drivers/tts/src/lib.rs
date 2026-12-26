//! The tts driver: OpenAI's `/v1/audio/speech` over a speech-synthesis
//! model.
//!
//! The request is read from its JSON ([`request`]), its voice found among
//! the speakers the model's meta states ([`voice`]), spoken by the model's
//! program and streamed as it is decoded, chunked, in the asked encoding
//! ([`encode`]). The program is the one the meta states: a talker speaking
//! a frame at a time ([`speech`], [`speech::Meta`]), a clip unmasked whole
//! over steps ([`unmask`], [`unmask::Meta`], where the meta states
//! `unmask`), or continuous latents in its one voice ([`latent`], where the
//! meta states `latent`), each found by its readings and markers. The
//! response opens with the first piece of audio, so a failure before it is
//! answered whole with its status. `serve` only moves these between the
//! request and the response.
//!
//! Speech that stops at the most a request may speak (its frames, codes or
//! patches), short of its end, is cut: the text may not all be said. Every
//! path that can stop so answers [`CUT`] ([`cut`]): in its headers, where
//! the cut is known before they are sent. A streamed answer whose headers
//! went out before it says so on stderr instead, as the host carries no
//! trailer. A durations model, a reference-voice model and an unmasked clip
//! are not cut: each reckons its whole clip from its text before speaking.
//!
//! A model whose meta states a `flow` ([`flow::FlowMeta`]) speaks by its
//! speech LM and then a flow-matching decoder and vocoder ([`flow`]), in the
//! one voice it holds, its audio answered whole. One whose meta states a
//! `reference` ([`voiced::Meta`]) speaks by a flow-matching decoder in a
//! reference voice the route states ([`voiced`]), its audio answered whole.
//!
//! A model whose meta states a `tower` speaks a frame's first code as its
//! trunk's next token and draws the later ones by a tower over the trunk's
//! rows ([`tower`]), as one of the speakers it numbers.
//!
//! A model whose meta states `delayed` draws a row of every book's codes at
//! once ([`delayed`]) and decodes them by its codec's stages ([`codec`]), in
//! a voice its checkpoint holds, or, where it holds none, in that of a clip
//! of the route's `references` where it hears one ([`clip`]), or in one the
//! seed's draws find, which `instructions` may describe.
//!
//! A model whose meta states `durations` is spoken whole instead, by the
//! non-autoregressive path [`durations`] reads: its `input` the phonemes
//! the model reads (the release's G2P is the client's), its voices its
//! meta's.
//!
//! The route's args:
//! - `voices`: OpenAI voice names (or any) to the model's speakers, as
//!   `{"alloy": "serena"}` (for a model prompted by a reference, to the
//!   route's `references`);
//! - `references`: for a model prompted by a reference voice, its voices
//!   by name, each a clip (`audio`, a base64 WAV) and its transcript
//!   (`text`), as `{"amy": {"audio": "UklGR...", "text": "What it says."}}`;
//! - `default_voice`: the speaker an OpenAI voice the map does not name
//!   speaks in (by default the meta's `default_speaker`);
//! - `max_frames`: the most frames (a latent model's: patches) a request
//!   speaks, under the most the model's meta states its release speaks (the
//!   talker's `max_frames`, the flow LM's `max_codes`, the latent's
//!   `max_patches`; an unmasked clip speaks as long as its meta's `duration`
//!   reckons its text, beside its turn within the meta's `max_positions`);
//! - `temperature`, `top_k`, `repetition_penalty`: how each code is drawn
//!   (by default the meta's `sampling`, or its `unmask` temperature;
//!   temperature 0 takes the argmax). An unmasked clip draws by the
//!   temperature alone;
//! - `steps`, `cfg`, `sway`: how a reference-voice model's flow samples
//!   (by default its meta's `sampling`: its Euler steps, their guidance,
//!   its schedule's sway).

pub mod clip;
pub mod codec;
pub mod delayed;
pub mod depth;
pub mod durations;
pub mod encode;
pub mod flow;
pub mod hear;
pub mod kv;
pub mod latent;
pub mod mel;
pub mod reference;
pub mod request;
pub mod sample;
pub mod sampler;
pub mod speech;
pub mod tower;
pub mod unmask;
pub mod voiced;

use compat::{ApiError, voices};
use inferlet::serve::{BodyStream, Message, Method};
use inferlet::{Request, Response};
use request::SpeechRequest;
use serde::Deserialize;
use speech::{Meta, Sampling, Speaker};
use std::cell::Cell;
use std::collections::BTreeMap;

/// The route's args.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Args {
    pub voices: BTreeMap<String, String>,
    pub default_voice: Option<String>,
    pub max_frames: Option<usize>,
    pub temperature: Option<f32>,
    pub top_k: Option<u32>,
    pub repetition_penalty: Option<f32>,
    pub references: BTreeMap<String, Reference>,
    pub steps: Option<u32>,
    pub cfg: Option<f32>,
    pub sway: Option<f32>,
}

/// A reference voice the route states: a clip (base64 WAV) and what it says.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reference {
    pub audio: String,
    pub text: String,
}

/// The speakers and languages a model's meta states.
pub trait Voices {
    type Speaker;
    /// Its speakers' names.
    fn names(&self) -> Vec<&str>;
    /// The speaker `name`, if the model has one by that name.
    fn speaker(&self, name: &str) -> Option<&Self::Speaker>;
    /// The speaker an unnamed voice speaks in.
    fn default_speaker(&self) -> &str;
    /// The meta key of language `name` (a key or an English name), none
    /// for a language the model is not told.
    fn language(&self, name: &str) -> Option<&str>;
}

impl Voices for Meta {
    type Speaker = Speaker;

    fn names(&self) -> Vec<&str> {
        self.speakers.keys().map(String::as_str).collect()
    }

    fn speaker(&self, name: &str) -> Option<&Speaker> {
        Meta::speaker(self, name)
    }

    fn default_speaker(&self) -> &str {
        &self.default_speaker
    }

    fn language(&self, name: &str) -> Option<&str> {
        Meta::language(self, name)
    }
}

/// The speaker `voice` names, by the route's map, the model's own names,
/// or (for one of OpenAI's) the route's default over the model's.
pub fn voice<'m, M: Voices>(
    voice: &str,
    args: &Args,
    meta: &'m M,
) -> Result<&'m M::Speaker, ApiError> {
    let unknown = |name: &str| {
        ApiError::openai(
            format!(
                "this model has no voice `{name}`: it speaks as {}",
                meta.names().join(", ")
            ),
            Some("voice"),
        )
    };
    let name = match args.voices.get(voice) {
        Some(mapped) => mapped.as_str(),
        None if meta.speaker(voice).is_some() => voice,
        None if voices::is_openai(voice) => args
            .default_voice
            .as_deref()
            .unwrap_or(meta.default_speaker()),
        None => return Err(unknown(voice)),
    };
    meta.speaker(name).ok_or_else(|| unknown(name))
}

/// Whether `voice` is one of the route's references, a clip the model hears,
/// and none of its own: of a model that holds no voice, any but `default`.
fn cloned<M: Voices>(voice: &str, args: &Args, meta: &M) -> bool {
    if meta.names().is_empty() {
        return !args.references.is_empty() && !voice.eq_ignore_ascii_case("default");
    }
    held_reference(voice, args)
}

/// Whether `voice` names one of the route's `references`: by its own name,
/// or as the route maps it.
fn held_reference(voice: &str, args: &Args) -> bool {
    let held = |name: &str| (args.references.keys()).any(|n| n.eq_ignore_ascii_case(name));
    match args.voices.get(voice) {
        Some(mapped) => held(mapped),
        None if held(voice) => true,
        None => voices::is_openai(voice) && args.default_voice.as_deref().is_some_and(held),
    }
}

/// The voice of a model that holds none: `default`, or any of OpenAI's names,
/// is the one its draws find.
fn drawn_voice<T>(voice: &str) -> Result<Option<T>, ApiError> {
    let name = voice.to_ascii_lowercase();
    if name == "default" || voices::is_openai(&name) {
        return Ok(None);
    }
    Err(ApiError::openai(
        format!(
            "this model holds no voice `{voice}`: it speaks as `default`, a voice the seed draws \
             and `instructions` describe"
        ),
        Some("voice"),
    ))
}

/// The meta key of the language the request says, none for the model to
/// find.
///
/// A request that names no language, or names `auto`, leaves it to the
/// model: `auto` is the request's word for that, not a fact of any model,
/// so it is read here and no model's meta states it. Any other name is a
/// key or a name the model's meta states, or refused by name.
pub fn language<'m, M: Voices>(
    ask: &SpeechRequest,
    meta: &'m M,
) -> Result<Option<&'m str>, ApiError> {
    let name = match ask.language.as_deref() {
        None => return Ok(None),
        Some(name) if name.eq_ignore_ascii_case("auto") => return Ok(None),
        Some(name) => name,
    };
    meta.language(name).map(Some).ok_or_else(|| {
        ApiError::openai(
            format!("this model is not told the language `{name}`"),
            Some("language"),
        )
    })
}

/// How the route draws each code: its args over the model's `own`.
pub fn sampling(args: &Args, own: Sampling) -> Result<Sampling, ApiError> {
    let by = Sampling {
        temperature: args.temperature.unwrap_or(own.temperature),
        top_k: args.top_k.unwrap_or(own.top_k),
        top_p: own.top_p,
        repetition_penalty: args.repetition_penalty.unwrap_or(own.repetition_penalty),
    };
    let wrong = |what: String| ApiError::openai_unservable(format!("the route's args: {what}"));
    if by.temperature.is_nan() || by.temperature < 0.0 || by.temperature.is_infinite() {
        return Err(wrong(format!(
            "temperature {} is not 0 or more",
            by.temperature
        )));
    }
    if by.top_k == 0 {
        return Err(wrong(
            "top_k is 0: a draw is among one code at least".into(),
        ));
    }
    let penalty = by.repetition_penalty;
    if penalty.is_nan() || penalty <= 0.0 || penalty.is_infinite() {
        return Err(wrong(format!(
            "repetition_penalty {} is not above 0",
            by.repetition_penalty
        )));
    }
    Ok(by)
}

/// The most frames a request speaks: `stated`, the most the model's
/// release speaks as its meta states it, or the route's `max_frames` where
/// that is fewer.
pub fn max_frames(args: &Args, stated: usize) -> usize {
    args.max_frames.map_or(stated, |most| most.min(stated))
}

/// The frames a request prefilling `rows` speaks, at most `frames`, where
/// one pass carries `pass` rows and a sequence `most` (each 0: unbounded):
/// a text the pass cannot hold, or the sequence leaves no frame after, is
/// refused as too long.
pub fn fits(rows: usize, frames: usize, pass: usize, most: usize) -> Result<usize, ApiError> {
    let too_long = |room: usize| {
        ApiError::openai(
            format!(
                "`input` is too long for this model: it reads as {rows} rows, and the model \
                 holds {room}"
            ),
            Some("input"),
        )
    };
    if pass > 0 && rows > pass {
        return Err(too_long(pass));
    }
    if most == 0 {
        return Ok(frames);
    }
    match most.saturating_sub(rows).min(frames) {
        0 => Err(too_long(most)),
        frames => Ok(frames),
    }
}

#[inferlet::driver]
async fn serve(req: Request, args: Args) -> Result<Response, ApiError> {
    if !matches!(req.method, Method::Post) {
        return Err(ApiError::openai("speech is a POST", None).with_status(405));
    }
    if !req.path.trim_end_matches('/').ends_with("/audio/speech") {
        return Err(ApiError::openai(
            format!(
                "`{}` is not served here: the tts driver serves /v1/audio/speech",
                req.path
            ),
            None,
        )
        .with_status(404));
    }
    let ask = request::parse(&compat::incoming::whole(&req).await?.bytes())?;
    // What the artifact lacks, not what failed: a 501 whose reason the
    // client reads.
    let unread = |why: String| {
        ApiError::openai_unservable(format!(
            "this model has no speech program the tts driver reads: {why}"
        ))
    };
    let stated = inferlet::meta::meta_value().map_err(unread)?;
    let delayed = delayed::Meta::of(&stated).map_err(unread)?;
    if !ask.context.is_empty() && stated.get("depth").is_none() {
        return Err(ApiError::openai(
            "earlier turns are not heard by this model",
            Some("context"),
        ));
    }
    let instructed = delayed.as_ref().is_some_and(delayed::Meta::instructed)
        || stated.get("attributes").is_some()
        || stated.pointer("/prompt/instruct").is_some();
    if ask.instructions.is_some() && !instructed {
        return Err(ApiError::openai(
            "instructions are not read by this model",
            Some("instructions"),
        ));
    }
    if let Some(meta) = durations::Meta::of(&stated) {
        return speak_durations(&ask, &args, &meta.map_err(unread)?).await;
    }
    unhurried(&ask)?;
    if let Some(meta) = voiced::Meta::of(&stated).map_err(unread)? {
        let voiced = voiced::Voiced::bind(meta).map_err(unread)?;
        return speak_referenced(&ask, &args, &voiced).await;
    }
    if let Some(flow) = flow::FlowMeta::of(&stated).map_err(unread)? {
        let flow = flow::Flow::bind(flow).map_err(unread)?;
        return speak_flow(&ask, &args, &flow).await;
    }
    if let Some(meta) = depth::Meta::of(&stated) {
        return speak_depth(&ask, &args, &meta.map_err(unread)?).await;
    }
    if unmask::Meta::states(&stated) {
        let meta = unmask::Meta::of(&stated).map_err(unread)?;
        let program = unmask::Unmasker::bind(&meta).map_err(unread)?;
        return speak_unmasked(&ask, &args, &program).await;
    }
    let tower = tower::Meta::of(&stated).transpose().map_err(unread)?;
    let seed = seed(&ask);
    let headers = headers(&ask, seed);
    // Whether speech was cut, once it stops: the stream's headers say so
    // where it opens after.
    let stopped: Cell<Option<(String, String)>> = Cell::new(None);
    let answered = |stopped: &Cell<Option<(String, String)>>| {
        let mut all = headers.to_vec();
        all.extend(stopped.take());
        all
    };
    let mut stream: Option<BodyStream> = None;
    let mut sink = |rate: u32, piece: &[f32]| -> inferlet::Result<()> {
        if piece.is_empty() {
            return Ok(());
        }
        let body = match &stream {
            Some(body) => body,
            None => {
                let body = Response::stream(200, &answered(&stopped))
                    .map_err(|_| "the host opens no stream".to_string())?;
                body.write(&Message::Binary(encode::stream_head(ask.encoding, rate)));
                stream.insert(body)
            }
        };
        body.write(&Message::Binary(encode::pcm16(piece)));
        Ok(())
    };
    // A causal prefill is cut a fire at a time, so only the sequence bounds
    // a prompt.
    let sequence = inferlet::model::max_sequence_tokens() as usize;
    let rate = if let Some(meta) = &delayed {
        // Told no language: the text's own is what it speaks.
        let clip = (meta.clip.as_ref()).filter(|_| cloned(&ask.voice, &args, meta));
        let reference = match (clip, meta.voices.is_empty()) {
            (Some(_), _) => None,
            (None, true) => drawn_voice(&ask.voice)?,
            (None, false) => Some(*voice(&ask.voice, &args, meta)?),
        };
        language(&ask, meta)?;
        let own = meta.sampling;
        let by = sampling(
            &args,
            Sampling {
                temperature: own.temperature,
                top_k: own.top_k as u32,
                top_p: own.top_p,
                repetition_penalty: own.repetition_penalty,
            },
        )?;
        let by = sample::CodeSampling {
            temperature: by.temperature,
            top_k: by.top_k as usize,
            repetition_penalty: by.repetition_penalty,
            ..own
        };
        let stages = meta.codec.stages.iter().map(String::as_str);
        hear::held(stages, &meta.codec.release).map_err(unread)?;
        let program = delayed::Talker::bind(meta).map_err(unread)?;
        let heard = match clip {
            Some(clip) => {
                hear::held(clip.readings(), &meta.codec.release).map_err(unread)?;
                let (samples, rate, text) = stated_clip(&ask.voice, &args)?;
                let samples = media::clip::resample(&samples, rate, clip.rate());
                let bounds = clip.bounds(inferlet::model::max_pass_rows());
                if let Some(why) = clip.refusal(samples.len(), bounds) {
                    let why = format!("the clip of the voice `{}` is {why}", ask.voice);
                    return Err(ApiError::openai(why, Some("voice")));
                }
                let heard = clip.hear(&samples, text).await;
                Some(heard.map_err(ApiError::openai_server)?)
            }
            None => None,
        };
        let instructions = ask.instructions.as_deref();
        let prompt = program
            .prompt(&ask.input, reference, heard.as_ref(), instructions)
            .await
            .map_err(ApiError::openai_server)?;
        let most = max_frames(&args, meta.frames_of(&ask.input));
        let most = fits(prompt.rows(), most, 0, sequence)?;
        program
            .speak(
                prompt,
                most,
                by,
                seed,
                &mut |spoken| stopped.set(cut(spoken, most)),
                &mut |piece| sink(meta.rate, piece),
            )
            .await
            .map_err(ApiError::openai_server)?;
        meta.rate
    } else if let Some(meta) = &tower {
        untold(&ask)?;
        let speaker = depth_speaker(&ask.voice, &args, meta.default_speaker)?;
        if speaker >= meta.speakers.count {
            return Err(ApiError::openai(
                format!(
                    "this model's voices are its speakers 0 to {}, not {speaker}",
                    meta.speakers.count - 1
                ),
                Some("voice"),
            ));
        }
        if args.repetition_penalty.is_some() {
            return Err(ApiError::openai_unservable(
                "the route's args: repetition_penalty is not how this model draws its codes",
            ));
        }
        let own = meta.sampling;
        let by = sampling(
            &args,
            Sampling {
                temperature: own.temperature,
                top_k: own.top_k as u32,
                top_p: own.top_p,
                repetition_penalty: 1.0,
            },
        )?;
        let by = sample::Within {
            temperature: by.temperature,
            top_k: by.top_k as usize,
            top_p: own.top_p,
        };
        hear::held(tower::CODEC, &meta.codec.release).map_err(unread)?;
        let program = tower::Talker::bind(meta).map_err(unread)?;
        let turn = program
            .turn(speaker, &ask.input)
            .map_err(ApiError::openai_server)?;
        let most = max_frames(&args, meta.max_frames);
        let most = fits(turn.len(), most, 0, sequence)?;
        program
            .speak(
                &turn,
                most,
                by,
                seed,
                &mut |spoken| stopped.set(cut(spoken, most)),
                &mut |piece| sink(meta.rate, piece),
            )
            .await
            .map_err(ApiError::openai_server)?;
        meta.rate
    } else if latent::Meta::states(&stated) {
        // Continuous latents: one voice, the language the model finds.
        let meta = latent::Meta::of(&stated).map_err(unread)?;
        let voice = latent::Voice::bind(&meta).map_err(unread)?;
        let prompt = voice.prompt(&ask.input).map_err(ApiError::openai_server)?;
        let most = fits(
            prompt.tokens.len(),
            max_frames(&args, meta.latent.max_patches),
            0,
            sequence,
        )?;
        let rate = voice.rate();
        let most = voice.patches(&prompt, most);
        voice
            .speak(
                &prompt,
                most,
                seed,
                &mut |spoken| stopped.set(cut(spoken, most)),
                &mut |piece| sink(rate, piece),
            )
            .await
            .map_err(ApiError::openai_server)?;
        rate
    } else {
        let meta = Meta::of(&stated).map_err(unread)?;
        let speaker = voice(&ask.voice, &args, &meta)?;
        let language = language(&ask, &meta)?;
        let by = sampling(&args, meta.sampling)?;
        let program = speech::Talker::bind(&meta).map_err(unread)?;
        let turn = program
            .turn(&ask.input, ask.instructions.as_deref())
            .map_err(ApiError::openai_server)?;
        let max_frames = fits(turn.rows(), max_frames(&args, meta.max_frames), 0, sequence)?;
        let speech = speech::Speech {
            turn: &turn,
            speaker: speaker.id,
            language: meta.spoken(speaker, language),
            max_frames,
            seed,
            sampling: by,
            book_sampling: meta.book_sampling,
        };
        let rate = program.rate();
        program
            .speak(
                &speech,
                &mut |spoken| stopped.set(cut(spoken, max_frames)),
                &mut |piece| sink(rate, piece),
            )
            .await
            .map_err(ApiError::openai_server)?;
        rate
    };
    Ok(match stream {
        Some(body) => {
            // Its headers went out before speech stopped.
            if let Some((name, value)) = stopped.take() {
                eprintln!("{name}: {value} (a streamed answer, its headers sent)");
            }
            BodyStream::finish(body)
        }
        // Nothing was said: a whole, empty clip.
        None => Response::bytes(
            200,
            &answered(&stopped),
            &encode::whole(ask.encoding, rate, &[]),
        ),
    })
}

/// The reference `voice` names among the route's ([`voices::reference`]).
pub fn reference<'a>(voice: &str, args: &'a Args) -> Result<(&'a str, &'a Reference), ApiError> {
    let default = args.default_voice.as_deref();
    voices::reference(voice, &args.voices, default, &args.references)
}

/// The clip `voice` names among the route's references ([`reference`]): its
/// samples, their rate and what it says.
fn stated_clip<'a>(voice: &str, args: &'a Args) -> Result<(Vec<f32>, u32, &'a str), ApiError> {
    let (name, stated) = reference(voice, args)?;
    let broken =
        |why: String| ApiError::openai_unservable(format!("the route's reference `{name}`: {why}"));
    let (samples, rate) = sent_clip(&stated.audio).map_err(broken)?;
    Ok((samples, rate, &stated.text))
}

/// The samples of `audio`, a base64 WAV, at the rate it was sent at.
fn sent_clip(audio: &str) -> Result<(Vec<f32>, u32), String> {
    let wav = compat::image::base64(audio.trim())?;
    media::clip::wav_as_sent(&wav).map_err(|f| f.to_string())
}

/// The name of the one voice a flow model holds.
pub const FLOW_VOICE: &str = "default";

/// `ask` spoken by a flow model ([`flow::Flow`]): its one voice, under an
/// OpenAI voice's name or its own, in the language it is told (English),
/// each code drawn as the route's args say over the model's own sampling.
async fn speak_flow(
    ask: &SpeechRequest,
    args: &Args,
    flow: &flow::Flow,
) -> Result<Response, ApiError> {
    let name = args
        .voices
        .get(&ask.voice)
        .unwrap_or(&ask.voice)
        .to_ascii_lowercase();
    if name != FLOW_VOICE && !voices::is_openai(&name) {
        return Err(ApiError::openai(
            format!("this model has no voice `{name}`: it speaks as {FLOW_VOICE}"),
            Some("voice"),
        ));
    }
    if let Some(language) = ask.language.as_deref()
        && !["auto", "en", "english"].contains(&language.to_ascii_lowercase().as_str())
    {
        return Err(ApiError::openai(
            format!("this model is not told the language `{language}`: it speaks English"),
            Some("language"),
        ));
    }
    if args.top_k.is_some() {
        return Err(ApiError::openai_unservable(
            "the route's args: top_k is not how this model draws its codes",
        ));
    }
    let own = flow.meta.speech.sampling;
    let by = sample::CodeSampling {
        temperature: args.temperature.unwrap_or(own.temperature),
        repetition_penalty: args.repetition_penalty.unwrap_or(own.repetition_penalty),
        ..own
    };
    sampling(
        args,
        Sampling {
            temperature: by.temperature,
            top_k: 1,
            top_p: 1.0,
            repetition_penalty: by.repetition_penalty,
        },
    )?;
    let text = flow.text(&ask.input).map_err(ApiError::openai_server)?;
    let max_codes = fits(
        text.len() + 64,
        max_frames(args, flow.meta.speech.max_codes),
        // Its LM's prefill is cut a fire at a time.
        0,
        inferlet::model::max_sequence_tokens() as usize,
    )?;
    let mut audio = Vec::new();
    let seed = seed(ask);
    let spoken = flow
        .speak(&text, max_codes, by, seed, &mut |piece| {
            audio.extend_from_slice(piece);
            Ok(())
        })
        .await
        .map_err(ApiError::openai_server)?;
    let mut headers = headers(ask, seed).to_vec();
    headers.extend(cut(spoken, max_codes));
    Ok(Response::bytes(
        200,
        &headers,
        &encode::whole(ask.encoding, flow.rate(), &audio),
    ))
}

/// `ask` spoken by a backbone and depth decoder ([`depth`]), its audio
/// answered whole, by the speaker its voice names ([`depth_speaker`]).
async fn speak_depth(
    ask: &SpeechRequest,
    args: &Args,
    meta: &depth::Meta,
) -> Result<Response, ApiError> {
    untold(ask)?;
    if args.repetition_penalty.is_some() {
        return Err(ApiError::openai_unservable(
            "the route's args: repetition_penalty is not how this model draws its codes",
        ));
    }
    let by = sampling(args, meta.sampling)?;
    let books = sampling(args, meta.depth.sampling)?;
    let program = depth::Backbone::bind(meta).map_err(ApiError::openai_unservable)?;
    let longest = program.longest().map_err(ApiError::openai_unservable)?;
    let heard = |what: &str, param, samples: Vec<f32>, rate| {
        let samples = media::clip::resample(&samples, rate, meta.rate);
        let seconds = |samples: usize| samples as f64 / f64::from(meta.rate);
        match longest {
            _ if samples.is_empty() => {
                Err(ApiError::openai(format!("{what} is empty"), Some(param)))
            }
            Some(most) if samples.len() > most => Err(ApiError::openai(
                format!(
                    "{what} is {:.1} s long, and this deployment hears one of at most {:.1} s",
                    seconds(samples.len()),
                    seconds(most)
                ),
                Some(param),
            )),
            _ => Ok(samples),
        }
    };
    // A reference's voice is its clip, spoken before by the default speaker.
    let speaks = |voice: &str| match held_reference(voice, args) {
        true => Ok(meta.default_speaker),
        false => depth_speaker(voice, args, meta.default_speaker),
    };
    let speaker = speaks(&ask.voice)?;
    let mut before = Vec::new();
    if held_reference(&ask.voice, args) {
        let (samples, rate, text) = stated_clip(&ask.voice, args)?;
        let what = format!("the clip of the voice `{}`", ask.voice);
        before.push(depth::Spoken {
            speaker,
            text: text.to_string(),
            samples: heard(&what, "voice", samples, rate)?,
        });
    }
    for (at, turn) in ask.context.iter().enumerate() {
        let what = format!("the audio of `context` {at}");
        let (samples, rate) = sent_clip(&turn.audio)
            .map_err(|why| ApiError::openai(format!("{what}: {why}"), Some("context")))?;
        before.push(depth::Spoken {
            speaker: speaks(&turn.voice)?,
            text: turn.text.clone(),
            samples: heard(&what, "context", samples, rate)?,
        });
    }
    let prompt = program
        .prompt(&before, speaker, &ask.input)
        .await
        .map_err(ApiError::openai_server)?;
    let most = fits(
        prompt.len(),
        max_frames(args, meta.max_frames),
        // Its backbone's prefill is cut a fire at a time.
        0,
        inferlet::model::max_sequence_tokens() as usize,
    )?;
    let seed = seed(ask);
    let (audio, spoken) = program
        .speak(&prompt, most, seed, by, books)
        .await
        .map_err(ApiError::openai_server)?;
    let mut headers = headers(ask, seed).to_vec();
    headers.extend(cut(spoken, most));
    Ok(Response::bytes(
        200,
        &headers,
        &encode::whole(ask.encoding, program.rate(), &audio),
    ))
}

/// The voice `voice` names among a durations model's: by the route's map,
/// the model's own names, or (for one of the API's stock voices) the
/// route's default over the model's.
pub fn durations_voice(
    voice: &str,
    args: &Args,
    meta: &durations::Meta,
) -> Result<usize, ApiError> {
    let name = match args.voices.get(voice) {
        Some(mapped) => mapped.as_str(),
        None if meta.voice(voice).is_some() => voice,
        None if voices::is_openai(voice) => {
            args.default_voice.as_deref().unwrap_or(&meta.default_voice)
        }
        None => voice,
    };
    meta.voice(name).ok_or_else(|| {
        ApiError::openai(
            format!(
                "this model has no voice `{name}`: it speaks as {}",
                meta.voices.join(", ")
            ),
            Some("voice"),
        )
    })
}

/// A model told no language speaks the text's: a request naming one (but
/// `auto`, the model's to find) is refused by name.
fn untold(ask: &SpeechRequest) -> Result<(), ApiError> {
    match ask.language.as_deref() {
        None => Ok(()),
        Some(name) if name.eq_ignore_ascii_case("auto") => Ok(()),
        Some(name) => Err(ApiError::openai(
            format!("this model is told no language, `{name}` neither: it speaks the text's"),
            Some("language"),
        )),
    }
}

/// The speaker number a depth decoder's or a tower's request names: by the route's map,
/// else as asked; one of OpenAI's voices, which a client names without
/// knowing the model, the route's default (else the model's); any other
/// name refused, naming the route's (the first few, and their count).
fn depth_speaker(voice: &str, args: &Args, default_speaker: u32) -> Result<u32, ApiError> {
    let number = |said: &str, what: &str| {
        said.trim().parse::<u32>().map_err(|_| {
            ApiError::openai_unservable(format!(
                "the route's args: {what} `{said}` is no speaker number"
            ))
        })
    };
    if let Some(mapped) = args.voices.get(voice) {
        return number(mapped, "voices");
    }
    if let Ok(n) = voice.trim().parse::<u32>() {
        return Ok(n);
    }
    if voices::is_openai(voice) {
        return match &args.default_voice {
            Some(d) => number(d, "default_voice"),
            None => Ok(default_speaker),
        };
    }
    const SHOWN: usize = 8;
    let names: Vec<&str> = args.voices.keys().map(String::as_str).collect();
    let listed = match names.len() {
        0 => "a speaker number".to_string(),
        n if n <= SHOWN => format!("a speaker number, or one of {}", names.join(", ")),
        n => format!(
            "a speaker number, or one of its {n} voices ({}, ...)",
            names[..SHOWN].join(", ")
        ),
    };
    Err(ApiError::openai(
        format!("this model has no voice `{voice}`: name {listed}"),
        Some("voice"),
    ))
}

/// A talker or a flow model speaks at its own pace: a request for another
/// speed is refused by name.
fn unhurried(ask: &SpeechRequest) -> Result<(), ApiError> {
    if ask.speed == 1.0 {
        return Ok(());
    }
    Err(ApiError::openai(
        format!(
            "speed {} is not spoken by this model: it speaks at its own pace, speed 1",
            ask.speed
        ),
        Some("speed"),
    ))
}

/// A durations model's speech of the request's phonemes, whole.
async fn speak_durations(
    ask: &SpeechRequest,
    args: &Args,
    meta: &durations::Meta,
) -> Result<Response, ApiError> {
    untold(ask)?;
    let voice = durations_voice(&ask.voice, args, meta)?;
    durations::tokens(meta, &ask.input).map_err(|why| ApiError::openai(why, Some("input")))?;
    let seed = seed(ask);
    let wave = durations::speak(meta, &ask.input, voice, ask.speed, seed)
        .await
        .map_err(ApiError::openai_server)?
        .map_err(|long| ApiError::openai(long.to_string(), Some("input")))?;
    let headers = headers(ask, seed);
    Ok(Response::bytes(
        200,
        &headers,
        &encode::whole(ask.encoding, meta.rate, &wave),
    ))
}

/// `ask` spoken by a model prompted by a reference voice
/// ([`voiced::Voiced`]): the route's reference the request's voice names,
/// sampled as the route's args say over the model's own sampling.
async fn speak_referenced(
    ask: &SpeechRequest,
    args: &Args,
    voiced: &voiced::Voiced,
) -> Result<Response, ApiError> {
    untold(ask)?;
    let mut by = voiced.meta.sampling.clone();
    by.steps = args.steps.unwrap_or(by.steps);
    by.guidance = args.cfg.unwrap_or(by.guidance);
    if let Some(sway) = args.sway {
        if !by.schedule.contains_key("sway") {
            return Err(ApiError::openai_unservable(
                "the route's args: this model's schedule is not swayed",
            ));
        }
        by.schedule.insert("sway".into(), sway);
    }
    let (samples, rate, text) = stated_clip(&ask.voice, args)?;
    let voice = reference::Reference {
        samples,
        rate,
        text: text.to_string(),
    };
    // Both lanes of a step ride one fire.
    let frames = voiced.frames(&voice, &ask.input);
    if let Err(bound) = voiced.fits(frames) {
        return Err(ApiError::openai(
            format!(
                "`input` is too long for this model: a chunk of it speaks in {frames} frames \
                 beside its reference, a lane each with its guidance, and {bound}"
            ),
            Some("input"),
        ));
    }
    let seed = seed(ask);
    let audio = voiced
        .speak(&voice, &ask.input, &by, seed)
        .await
        .map_err(ApiError::openai_server)?;
    let headers = headers(ask, seed);
    Ok(Response::bytes(
        200,
        &headers,
        &encode::whole(ask.encoding, voiced.rate(), &audio),
    ))
}

/// `ask` spoken by a masked-diffusion model ([`unmask::Unmasker`]): in the
/// voice and language its meta states, each code drawn at the route's
/// temperature over the model's own, its audio answered whole.
async fn speak_unmasked(
    ask: &SpeechRequest,
    args: &Args,
    program: &unmask::Unmasker,
) -> Result<Response, ApiError> {
    let meta = program.meta();
    let speaker = voice(&ask.voice, args, meta)?;
    let language = language(ask, meta)?;
    if args.top_k.is_some() || args.repetition_penalty.is_some() {
        return Err(ApiError::openai_unservable(
            "the route's args: an unmasked clip draws by its temperature alone, not \
             top_k or repetition_penalty",
        ));
    }
    let temperature = args.temperature.unwrap_or(meta.unmask.temperature);
    if temperature.is_nan() || temperature < 0.0 || temperature.is_infinite() {
        return Err(ApiError::openai_unservable(format!(
            "the route's args: temperature {temperature} is not 0 or more"
        )));
    }
    let seed = seed(ask);
    let described = (meta.attributes)
        .resolve(
            speaker.voice.as_deref(),
            ask.instructions.as_deref(),
            &ask.input,
        )
        .map_err(|why| ApiError::openai(why, Some("instructions")))?;
    let speech = unmask::Speech {
        text: &ask.input,
        voice: described.as_deref(),
        language,
        max_frames: max_frames(args, meta.max_positions),
        seed,
        temperature,
    };
    let turn = program.turn(&speech).map_err(ApiError::openai_server)?;
    // The backbone reads the turn and the clip within its positions: a
    // text it reckons past them is the request's to shorten.
    let reckoned = meta.duration.frames(&ask.input);
    if turn.len() + reckoned > meta.max_positions {
        return Err(ApiError::openai(
            past_positions(reckoned, turn.len(), meta.max_positions),
            Some("input"),
        ));
    }
    // A step reads the turn and the clip beside the clip alone: the turn
    // and the clip are its widest group.
    let frames = fits(
        turn.len(),
        program.frames(&ask.input, speech.max_frames),
        0,
        inferlet::model::max_sequence_tokens() as usize,
    )?;
    fits(
        turn.len() + 2 * frames,
        frames,
        inferlet::model::max_pass_rows() as usize,
        0,
    )?;
    let audio = program
        .speak(&speech, &turn, frames)
        .await
        .map_err(ApiError::openai_server)?;
    let headers = headers(ask, seed);
    Ok(Response::bytes(
        200,
        &headers,
        &encode::whole(ask.encoding, program.rate(), &audio),
    ))
}

/// The seed of a request's draws: the one it states, else one of the
/// clock's. It is answered in the response's `x-seed` header, so a request
/// can be spoken again as it was.
fn seed(ask: &SpeechRequest) -> u64 {
    ask.seed.unwrap_or_else(|| {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        now.as_nanos() as u64
    })
}

/// The header speech cut at the most a request may speak answers.
pub const CUT: &str = "x-speech-cut";

/// The header ([`CUT`]) speech of `spoken` frames (codes, patches) answers,
/// where it stopped at `most`, the most it may speak, short of its end: it
/// may not have said all its text. Each path's speech ends before its cap
/// where it reads its own end, which is not among what it spoke.
pub fn cut(spoken: usize, most: usize) -> Option<(String, String)> {
    (spoken >= most).then(|| (CUT.to_string(), format!("max_frames={most}")))
}

/// A response's headers: its audio's content type, and the seed it was
/// drawn by.
fn headers(ask: &SpeechRequest, seed: u64) -> [(String, String); 2] {
    [
        (
            "content-type".to_string(),
            encode::content_type(ask.encoding).to_string(),
        ),
        ("x-seed".to_string(), seed.to_string()),
    ]
}

/// Why an `input` of `reckoned` frames beside a `turn`-row turn is past the
/// `positions` the model reads.
fn past_positions(reckoned: usize, turn: usize, positions: usize) -> String {
    format!(
        "`input` is too long for this model: it speaks in {reckoned} frames beside a \
         {turn}-row turn, and the model reads at most {positions} positions"
    )
}

#[cfg(test)]
mod tests {
    /// A depth decoder's voice is a speaker number, a name the route maps
    /// to one, or one of OpenAI's (the default); any other name is refused,
    /// naming the route's voices, the first few and their count.
    #[test]
    fn a_depth_voice_no_route_names_is_refused_naming_its_voices() {
        let mut args = super::Args::default();
        assert_eq!(super::depth_speaker("3", &args, 0), Ok(3));
        assert_eq!(super::depth_speaker("Alloy", &args, 5), Ok(5));
        let why = super::depth_speaker("maria", &args, 0).unwrap_err();
        assert_eq!(why.status, 400);
        assert!(
            why.message().contains("a speaker number"),
            "{}",
            why.message()
        );
        args.voices = (0..12)
            .map(|i| (format!("v{i:02}"), i.to_string()))
            .collect();
        assert_eq!(super::depth_speaker("v07", &args, 0), Ok(7));
        let why = super::depth_speaker("maria", &args, 0)
            .unwrap_err()
            .message()
            .to_string();
        assert!(
            why.contains("its 12 voices (v00, v01,") && !why.contains("v11"),
            "{why}"
        );
    }

    /// A model told no language refuses one a request names, but `auto`,
    /// and passes none.
    #[test]
    fn a_language_a_model_is_not_told_is_refused_by_name() {
        let ask = |language: &str| {
            crate::request::parse(
                format!(r#"{{"input": "hi", "voice": "alloy"{language}}}"#).as_bytes(),
            )
            .expect("a request")
        };
        assert!(super::untold(&ask("")).is_ok());
        assert!(super::untold(&ask(r#", "language": null"#)).is_ok());
        assert!(super::untold(&ask(r#", "language": "auto""#)).is_ok());
        let why = super::untold(&ask(r#", "language": "fr""#)).unwrap_err();
        assert_eq!(why.body["error"]["param"], "language");
    }

    use super::*;

    #[test]
    fn a_text_past_the_positions_is_refused_in_one_line() {
        assert_eq!(
            past_positions(4000, 120, 4096),
            "`input` is too long for this model: it speaks in 4000 frames beside a 120-row \
             turn, and the model reads at most 4096 positions"
        );
    }

    #[test]
    fn speech_stopped_at_its_cap_is_answered_as_cut() {
        let said = |most: usize| Some((CUT.to_string(), format!("max_frames={most}")));
        assert_eq!(cut(125, 125), said(125));
        assert_eq!(cut(8, 8), said(8));
        // Its end read before the cap: all said.
        assert_eq!(cut(124, 125), None);
        assert_eq!(cut(0, 125), None);
    }

    fn ask(language: Option<&str>) -> SpeechRequest {
        SpeechRequest {
            model: None,
            input: "Hi".into(),
            voice: "ryan".into(),
            encoding: request::Encoding::Wav,
            language: language.map(str::to_string),
            speed: 1.0,
            seed: None,
            instructions: None,
            context: Vec::new(),
        }
    }

    /// A clip speaks at most what the model's release does (qwen3_tts's
    /// `max_new_tokens`, 8192 frames, as its meta states it), or the
    /// route's fewer; never more.
    #[test]
    fn a_clip_stops_at_the_release_cap_or_the_routes_tighter_one() {
        let meta = speech::tests::qwen3_tts();
        assert_eq!(meta.max_frames, 8192);
        assert_eq!(max_frames(&Args::default(), meta.max_frames), 8192);
        let fewer: Args = serde_json::from_str(r#"{"max_frames": 300}"#).unwrap();
        assert_eq!(max_frames(&fewer, meta.max_frames), 300);
        let more: Args = serde_json::from_str(r#"{"max_frames": 100000}"#).unwrap();
        assert_eq!(max_frames(&more, meta.max_frames), 8192);
    }

    #[test]
    fn a_response_answers_the_seed_it_was_drawn_by() {
        let mut stated = ask(None);
        stated.seed = Some(42);
        assert_eq!(seed(&stated), 42);
        let headers = headers(&stated, 42);
        assert!(headers.contains(&("x-seed".to_string(), "42".to_string())));
    }

    #[test]
    fn a_talker_refuses_a_speed_it_does_not_speak() {
        assert!(unhurried(&ask(None)).is_ok());
        let fast = SpeechRequest {
            speed: 1.5,
            ..ask(None)
        };
        assert!(unhurried(&fast).is_err());
    }

    #[test]
    fn a_voice_is_the_routes_the_models_or_the_default() {
        let meta = speech::tests::qwen3_tts();
        let none = Args::default();
        assert_eq!(voice("Serena", &none, &meta).unwrap().id, 3066);
        assert_eq!(voice("alloy", &none, &meta).unwrap().id, 3061);
        let args: Args = serde_json::from_str(
            r#"{"voices": {"alloy": "vivian", "bad": "nobody"}, "default_voice": "eric"}"#,
        )
        .unwrap();
        assert_eq!(voice("alloy", &args, &meta).unwrap().id, 3065);
        assert_eq!(voice("echo", &args, &meta).unwrap().id, 2875);
        let unknown = voice("zork", &none, &meta).unwrap_err();
        assert_eq!(unknown.param(), Some("voice"));
        assert!(unknown.message().contains("serena"));
        assert!(
            voice("bad", &args, &meta)
                .unwrap_err()
                .message()
                .contains("nobody")
        );
    }

    #[test]
    fn a_language_is_told_or_found() {
        let meta = speech::tests::qwen3_tts();
        assert_eq!(language(&ask(None), &meta).unwrap(), None);
        assert_eq!(language(&ask(Some("auto")), &meta).unwrap(), None);
        assert_eq!(language(&ask(Some("AUTO")), &meta).unwrap(), None);
        assert_eq!(language(&ask(Some("en")), &meta).unwrap(), Some("en"));
        assert_eq!(language(&ask(Some("Chinese")), &meta).unwrap(), Some("zh"));
        let unknown = language(&ask(Some("xx")), &meta).unwrap_err();
        assert_eq!(unknown.param(), Some("language"));
        assert!(unknown.message().contains("`xx`"), "{}", unknown.message());
    }

    #[test]
    fn a_text_the_model_cannot_hold_is_refused_and_its_frames_bounded() {
        assert_eq!(fits(50, 300, 0, 0).unwrap(), 300);
        assert_eq!(fits(50, 300, 64, 200).unwrap(), 150);
        assert_eq!(fits(65, 300, 64, 0).unwrap_err().param(), Some("input"));
        assert_eq!(fits(200, 300, 0, 200).unwrap_err().param(), Some("input"));
    }

    #[test]
    fn a_code_is_drawn_as_the_model_does_unless_the_route_says() {
        let own = speech::tests::qwen3_tts().sampling;
        assert_eq!(sampling(&Args::default(), own).unwrap(), own);
        let args: Args =
            serde_json::from_str(r#"{"temperature": 0, "top_k": 10, "repetition_penalty": 1}"#)
                .unwrap();
        assert_eq!(
            sampling(&args, own).unwrap(),
            Sampling {
                temperature: 0.0,
                top_k: 10,
                top_p: 1.0,
                repetition_penalty: 1.0
            }
        );
        for bad in [
            r#"{"temperature": -1}"#,
            r#"{"top_k": 0}"#,
            r#"{"repetition_penalty": 0}"#,
        ] {
            let args: Args = serde_json::from_str(bad).unwrap();
            // the server's setup: a 501 whose reason the client reads
            let refused = sampling(&args, own).unwrap_err();
            assert_eq!(refused.status, 501, "{bad}");
            assert!(refused.message().starts_with("the route's args: "), "{bad}");
        }
    }

    #[test]
    fn a_reference_voice_is_named_mapped_or_the_routes_one() {
        let one: Args =
            serde_json::from_str(r#"{"references": {"amy": {"audio": "", "text": "Hi."}}}"#)
                .unwrap();
        assert_eq!(reference("Amy", &one).unwrap().0, "amy");
        assert_eq!(reference("alloy", &one).unwrap().0, "amy");
        assert_eq!(reference("zork", &one).unwrap_err().param(), Some("voice"));
        let two: Args = serde_json::from_str(
            r#"{"references": {"amy": {"audio": "", "text": "Hi."},
                "bo": {"audio": "", "text": "Yo."}}, "voices": {"echo": "bo"}}"#,
        )
        .unwrap();
        assert_eq!(reference("echo", &two).unwrap().0, "bo");
        assert!(
            reference("alloy", &two)
                .unwrap_err()
                .message()
                .contains("amy, bo")
        );
        assert!(
            reference("amy", &Args::default())
                .unwrap_err()
                .message()
                .contains("no `references`")
        );
    }
}
