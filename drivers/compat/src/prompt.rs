//! What every driver's prompt is made of apart from its template: a
//! completion's prompt (the client's token ids, or its text), the pictures a
//! chat's messages carry, and the encoding of the whole that a prefill can
//! take. A family's template writes the rest ([`crate::formats`]).

use crate::hear::{Clip, Ear};
use crate::{ChatRequest, Part};
use inferlet::media;
use inferlet::pieces::{Encoded, Mark, Pieces, Span};

use crate::request::Still;
use crate::vision::Vision;

/// A request rendered to tokens.
pub struct Prompt<P = media::Picture> {
    pub tokens: Vec<u32>,
    /// Each picture, in the order its span sits in `tokens`.
    pub images: Vec<P>,
    /// Where each picture's run starts in `tokens`.
    pub at: Vec<u32>,
    /// Where each message ends: the prefill's checkpoints.
    pub ends: Vec<u32>,
    /// Each clip, where the first of its rows sits in `tokens`.
    pub clips: Vec<(u32, Clip)>,
    /// How many tokens stand ahead of a completion's text (a bos the
    /// tokenizer opens it on): a completion's echo does not spell them.
    pub prefix: usize,
}

/// A completion's text as a tokenizer opens it: its pieces, and how many
/// tokens stand ahead of the text.
pub type Opened = (Pieces, usize);

/// `req` rendered: a completion's prompt, its text as `text` writes it, or
/// a chat as `chat` writes it, each picture `chat` reads kept in the
/// vector it is given. Encoded as the model's tokenizer encodes marked text.
///
/// # Errors
///
/// What `chat` refuses, a model of no one tokenizer, or an empty prompt for
/// a model with no bos to stand for it.
pub fn build(
    req: &ChatRequest,
    text: impl FnOnce(&str) -> Opened,
    chat: impl FnOnce(&mut Vec<media::Picture>) -> Result<Pieces, String>,
) -> Result<Prompt, String> {
    build_heard(req, text, |images, _| chat(images))
}

/// [`build`] for a template that writes clips too: `chat` keeps each it
/// hears ([`clips`]) in the second vector.
///
/// # Errors
///
/// As [`build`].
pub fn build_heard(
    req: &ChatRequest,
    text: impl FnOnce(&str) -> Opened,
    chat: impl FnOnce(&mut Vec<media::Picture>, &mut Vec<Clip>) -> Result<Pieces, String>,
) -> Result<Prompt, String> {
    let mut clips = Vec::new();
    let mut prompt = build_encoded(req, text, |images| {
        chat(images, &mut clips)?.try_encode(inferlet::pieces::encode_marked)
    })?;
    if !clips.is_empty() {
        let (at, starts) = apart(req, &prompt.at);
        prompt.at = at;
        prompt.clips = starts.into_iter().zip(clips).collect();
    }
    (prompt.images, prompt.at) = crate::vision::joined(prompt.images, prompt.at);
    Ok(prompt)
}

/// `starts`, where each picture's and clip's run starts, a chat's in order:
/// the pictures', and the clips'.
fn apart(req: &ChatRequest, starts: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let parts = req.messages.iter().flat_map(|m| &m.parts);
    let runs = parts.filter(|part| matches!(part, Part::Image(_) | Part::Audio(_)));
    let (sounds, pictures): (Vec<_>, Vec<_>) =
        (runs.zip(starts)).partition(|(part, _)| matches!(part, Part::Audio(_)));
    let starts = |runs: Vec<(&Part, &u32)>| runs.into_iter().map(|(_, start)| *start).collect();
    (starts(pictures), starts(sounds))
}

/// [`build`] for a template that encodes a chat its own way: `chat` gives
/// its tokens.
///
/// # Errors
///
/// As [`build`].
pub fn build_encoded(
    req: &ChatRequest,
    text: impl FnOnce(&str) -> Opened,
    chat: impl FnOnce(&mut Vec<media::Picture>) -> Result<Encoded, String>,
) -> Result<Prompt, String> {
    let mut images = Vec::new();
    let (encoded, prefix) = match completion(req, text) {
        Some((pieces, prefix)) => (pieces.try_encode(inferlet::pieces::encode_marked)?, prefix),
        None => (chat(&mut images)?, 0),
    };
    let encoded = nonempty(encoded, || inferlet::model::role("bos"))?;
    Ok(Prompt {
        tokens: encoded.tokens,
        images,
        at: encoded.media,
        ends: encoded.ends,
        clips: Vec::new(),
        prefix,
    })
}

/// A completion's prompt, where `req` is one: its token ids as they came,
/// or its text as `text` writes it. `None` for a chat.
pub fn completion(req: &ChatRequest, text: impl FnOnce(&str) -> Opened) -> Option<Opened> {
    if let Some(ids) = &req.prompt_tokens {
        let mut pieces = Pieces::new();
        pieces.tokens(ids.clone()).close();
        Some((pieces, 0))
    } else {
        req.raw_prompt.as_deref().map(text)
    }
}

/// A completion's text for a tokenizer that puts nothing ahead of a text.
pub fn as_is(raw: &str) -> Opened {
    let mut pieces = Pieces::new();
    pieces.control(raw).close();
    (pieces, 0)
}

/// A completion's text through `encode`, opening on `bos` unless it already
/// does: as a tokenizer that opens a text on `bos` encodes it. Encoded once,
/// with the count of the tokens put ahead of it.
pub fn after_bos(raw: &str, bos: Option<u32>, encode: impl FnOnce(&str) -> Vec<u32>) -> Opened {
    let mut pieces = Pieces::new();
    let body = encode(raw);
    let mut prefix = 0;
    if let Some(bos) = bos.filter(|bos| body.first() != Some(bos)) {
        pieces.tokens(vec![bos]);
        prefix = 1;
    }
    pieces.tokens(body).close();
    (pieces, prefix)
}

/// The picture `still` as `vision` reads it, kept in `images`: its span.
/// A model that reads no pictures refuses it.
pub fn picture(
    vision: Option<&Vision>,
    still: &Still,
    images: &mut Vec<media::Picture>,
) -> Result<Span, String> {
    let vision = vision.ok_or("this model reads no pictures")?;
    let (span, picture) = vision.read(still)?;
    images.push(picture);
    Ok(span)
}

/// Each message's pictures as their spans, message by message, one that is
/// cut into tiles a span each, each kept in `images` in that order.
pub fn pictures(
    vision: Option<&Vision>,
    req: &ChatRequest,
    images: &mut Vec<media::Picture>,
) -> Result<Vec<Vec<Span>>, String> {
    req.messages
        .iter()
        .map(|m| {
            let mut spans = Vec::new();
            for bytes in &m.images {
                match vision.filter(|vision| vision.tiles.is_some()) {
                    Some(vision) => {
                        for (span, still) in vision.stills(bytes, &mut None)? {
                            images.push(still);
                            spans.push(span);
                        }
                    }
                    None => spans.push(picture(vision, bytes, images)?),
                }
            }
            Ok(spans)
        })
        .collect()
}

/// Each message's clips as their spans, each kept in `clips` in that order.
/// A model that hears none refuses one.
pub fn clips(req: &ChatRequest, clips: &mut Vec<Clip>) -> Result<Vec<Vec<Span>>, String> {
    let sounds = req.messages.iter().any(|m| !m.clips.is_empty());
    let ear = if sounds { Ear::of_model()? } else { None };
    let mut listen = |bytes: &Vec<u8>| {
        let (span, clip) = ear
            .as_ref()
            .ok_or("this model hears no audio")?
            .listen(bytes)?;
        clips.push(clip);
        Ok(span)
    };
    (req.messages.iter())
        .map(|m| m.clips.iter().map(&mut listen).collect())
        .collect()
}

/// `pieces` through `encode`, at least one token long, as the prefill needs:
/// an empty prompt is the model's `bos` alone.
///
/// # Errors
///
/// What `encode` refuses, or an empty prompt for a model with no `bos`.
pub fn encoded(
    pieces: &Pieces,
    encode: impl FnMut(&[(Mark, &str)]) -> Result<Vec<u32>, String>,
    bos: impl FnOnce() -> Option<u32>,
) -> Result<Encoded, String> {
    nonempty(pieces.try_encode(encode)?, bos)
}

/// `encoded`, at least one token long, as the prefill needs: an empty
/// prompt is the model's `bos` alone, asked for only then.
///
/// # Errors
///
/// An empty prompt for a model with no `bos`.
pub fn nonempty(
    mut encoded: Encoded,
    bos: impl FnOnce() -> Option<u32>,
) -> Result<Encoded, String> {
    if encoded.tokens.is_empty() {
        encoded.tokens.push(bos().ok_or(EMPTY)?);
    }
    Ok(encoded)
}

/// Why an empty prompt is refused.
pub const EMPTY: &str = "the prompt is empty, and this model has no bos token to stand for one: \
                         send a prompt of at least one token";

#[cfg(test)]
mod tests {
    use crate::{Message, Role};

    use super::*;

    fn bytes(run: &[(Mark, &str)]) -> Vec<u32> {
        run.iter()
            .flat_map(|(_, text)| text.bytes().map(u32::from))
            .collect()
    }

    fn ok_bytes(run: &[(Mark, &str)]) -> Result<Vec<u32>, String> {
        Ok(bytes(run))
    }

    #[test]
    fn a_completion_is_its_ids_or_its_text_and_a_chat_none() {
        let mut req = ChatRequest::new(vec![Message::text(Role::User, "hi")]);
        assert!(completion(&req, as_is).is_none());
        req.raw_prompt = Some("ab".into());
        let (text, prefix) = completion(&req, as_is).unwrap();
        assert_eq!((text.encode(bytes).tokens, prefix), (vec![97, 98], 0));
        req.prompt_tokens = Some(vec![5, 6]);
        let (ids, _) = completion(&req, |_| unreachable!("ids come first")).unwrap();
        assert_eq!(ids.encode(bytes).tokens, [5, 6]);
    }

    #[test]
    fn a_clips_run_is_told_from_the_pictures_beside_it() {
        let mut first = Message::text(Role::User, "a");
        first.push_clip(crate::image::Picture::Bytes(vec![0]));
        first.push_image(vec![0]);
        let mut second = Message::text(Role::User, "b");
        second.push_image(vec![0]);
        second.push_clip(crate::image::Picture::Bytes(vec![0]));
        let req = ChatRequest::new(vec![first, second]);
        assert_eq!(apart(&req, &[3, 5, 8, 9]), (vec![5, 8], vec![3, 9]));
    }

    #[test]
    fn a_text_opens_on_the_bos_once() {
        let encode = |raw: &str| raw.bytes().map(u32::from).collect::<Vec<_>>();
        let tokens = |bos| {
            let (pieces, prefix) = after_bos("ab", bos, encode);
            (pieces.encode(bytes).tokens, prefix)
        };
        assert_eq!(tokens(Some(1)), (vec![1, 97, 98], 1));
        assert_eq!(tokens(Some(97)), (vec![97, 98], 0));
        assert_eq!(tokens(None), (vec![97, 98], 0));
        assert_eq!(after_bos("", Some(1), encode).0.encode(bytes).tokens, [1]);
    }

    #[test]
    fn an_empty_prompt_is_the_bos_or_refused() {
        assert_eq!(
            encoded(&Pieces::new(), ok_bytes, || Some(2))
                .unwrap()
                .tokens,
            [2]
        );
        assert!(encoded(&Pieces::new(), ok_bytes, || None).is_err());
        let unasked = || unreachable!("a prompt of tokens asks for no bos");
        assert_eq!(
            encoded(&as_is("a").0, ok_bytes, unasked).unwrap().tokens,
            [97]
        );
    }
}
