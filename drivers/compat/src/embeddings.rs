//! OpenAI's `/v1/embeddings`: texts (or token ids) in, one vector each out.
//!
//! `input` is a string, an array of strings, an array of token ids, or an
//! array of such arrays. An item of an array may also be a content part, as
//! a chat message's: `{"type": "text", "text": ...}`, or `{"type":
//! "image_url", "image_url": {"url": ...}}`, a picture to embed by its
//! `data:` URL or an http(s) one ([`crate::image::url`]). `encoding_format` is `float` (the default) or
//! `base64` (each vector's little-endian f32 bytes). `dimensions`, where a
//! request names it, is the model's own width or a shorter one it trained its
//! vectors to be cut to ([`Widths`]): cut there and back at length 1 ([`cut`]).
//!
//! Beyond OpenAI's fields a request may name a `prefix`, written verbatim
//! ahead of each text input (an embedder's instruction, `"query: "` or
//! `"Instruct: …\nQuery:"`): the instruction comes from the request, never
//! from the model's name.

use serde_json::{Map, Value, json};

use crate::error::ApiError;
use crate::image::{Picture, to_base64};

/// The most inputs one request embeds, as OpenAI allows.
pub const MAX_INPUTS: usize = 2048;

/// One input: a text to encode, the ids a request already encoded, or a
/// picture.
#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    Text(String),
    Tokens(Vec<u32>),
    Image(Picture),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    Float,
    Base64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EmbeddingRequest {
    pub inputs: Vec<Input>,
    pub encoding: Encoding,
    pub dimensions: Option<u32>,
    pub prefix: Option<String>,
}

fn invalid(message: impl Into<String>, param: &str) -> ApiError {
    ApiError::openai(message, Some(param))
}

fn ids(items: &[Value]) -> Option<Vec<u32>> {
    items
        .iter()
        .map(|v| v.as_u64().and_then(|v| u32::try_from(v).ok()))
        .collect()
}

fn inputs(input: &Value) -> Result<Vec<Input>, ApiError> {
    let bad = || {
        invalid(
            "`input` is a string, an array of strings, an array of token ids, or an array of \
             token-id arrays or content parts (`text`, `image_url`)",
            "input",
        )
    };
    let one = |v: &Value| -> Result<Input, ApiError> {
        match v {
            Value::String(s) if s.is_empty() => Err(invalid("an `input` is empty", "input")),
            Value::String(s) => Ok(Input::Text(s.clone())),
            Value::Array(a) if a.is_empty() => Err(invalid("an `input` is empty", "input")),
            Value::Array(a) => ids(a).map(Input::Tokens).ok_or_else(bad),
            Value::Object(part) => match part.get("type").and_then(Value::as_str) {
                Some("text") => match part.get("text").and_then(Value::as_str) {
                    Some("") => Err(invalid("an `input` is empty", "input")),
                    Some(text) => Ok(Input::Text(text.into())),
                    None => Err(invalid("a `text` part carries no `text`", "input")),
                },
                Some("image_url") => {
                    let url = part
                        .get("image_url")
                        .and_then(|u| u.get("url").or(Some(u)))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    crate::image::url(url)
                        .map(Input::Image)
                        .map_err(|e| invalid(e, "input"))
                }
                _ => Err(bad()),
            },
            _ => Err(bad()),
        }
    };
    let all = match input {
        Value::String(_) => vec![one(input)?],
        Value::Array(a) if a.is_empty() => return Err(invalid("`input` is empty", "input")),
        // An array of ids is one input; an array of strings or arrays, many.
        Value::Array(a) if a.iter().all(Value::is_number) => vec![one(input)?],
        Value::Array(a) => a.iter().map(one).collect::<Result<_, _>>()?,
        Value::Object(_) => vec![one(input)?],
        Value::Null => return Err(invalid("`input` is required", "input")),
        _ => return Err(bad()),
    };
    if all.len() > MAX_INPUTS {
        return Err(invalid(
            format!("`input` holds {} inputs; at most {MAX_INPUTS}", all.len()),
            "input",
        ));
    }
    Ok(all)
}

pub fn parse(body: &Value) -> Result<EmbeddingRequest, ApiError> {
    let Some(body) = body.as_object() else {
        return Err(ApiError::openai("the body must be a JSON object", None));
    };
    let inputs = inputs(body.get("input").unwrap_or(&Value::Null))?;
    let encoding = match body.get("encoding_format") {
        None | Some(Value::Null) => Encoding::Float,
        Some(Value::String(s)) if s == "float" => Encoding::Float,
        Some(Value::String(s)) if s == "base64" => Encoding::Base64,
        Some(other) => {
            return Err(invalid(
                format!("`encoding_format` is `float` or `base64`, not {other}"),
                "encoding_format",
            ));
        }
    };
    let dimensions = match body.get("dimensions") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v > 0)
                .ok_or_else(|| invalid("`dimensions` must be a positive integer", "dimensions"))?,
        ),
    };
    let prefix = match body.get("prefix") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err(invalid("`prefix` must be a string", "prefix")),
    };
    Ok(EmbeddingRequest {
        inputs,
        encoding,
        dimensions,
        prefix,
    })
}

/// The widths under its own a model trained its vectors to be cut to.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Widths {
    /// None stated: a vector is whole.
    #[default]
    Whole,
    /// Any, from this one up.
    From(u32),
    /// These.
    Of(Vec<u32>),
}

/// A 400 for a request whose `dimensions` is neither the model's `width` nor
/// one of the `shorter` it supports.
pub fn dimensions_fit(asked: Option<u32>, width: u32, shorter: &Widths) -> Result<(), ApiError> {
    let Some(asked) = asked.filter(|&asked| asked != width) else {
        return Ok(());
    };
    let supported = match shorter {
        Widths::Whole => {
            return Err(invalid(
                format!(
                    "this model's vectors are {width} wide, not {asked}, and no shorter width is \
                     configured for it (`format` in the route's `args`)"
                ),
                "dimensions",
            ));
        }
        Widths::From(least) if (*least..width).contains(&asked) => return Ok(()),
        Widths::Of(widths) if asked < width && widths.contains(&asked) => return Ok(()),
        Widths::From(least) => format!("{least} to {width}"),
        Widths::Of(widths) => {
            let widths: Vec<String> = widths.iter().map(u32::to_string).collect();
            format!("{} or {width}", widths.join(", "))
        }
    };
    Err(invalid(
        format!("this model's `dimensions` is {supported}, not {asked}"),
        "dimensions",
    ))
}

/// `vector`'s first `width` values at length 1, its mean taken off first
/// where `centered`: a whole vector is as it came.
pub fn cut(vector: &mut Vec<f32>, width: usize, centered: bool) {
    if width >= vector.len() {
        return;
    }
    let mean = if centered {
        vector.iter().map(|&x| f64::from(x)).sum::<f64>() / vector.len() as f64
    } else {
        0.0
    };
    vector.truncate(width);
    let values: Vec<f64> = vector.iter().map(|&x| f64::from(x) - mean).collect();
    let norm = values.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 0.0 {
        for (to, x) in vector.iter_mut().zip(values) {
            *to = (x / norm) as f32;
        }
    }
}

/// A 400 for input `index`, `len` tokens long, past what one sequence of
/// this deployment holds (`seat`; 0: unbounded).
pub fn input_fits(index: usize, len: u32, seat: u32) -> Result<(), ApiError> {
    if seat > 0 && len > seat {
        return Err(invalid(
            format!(
                "input {index} is {len} tokens; a sequence of this deployment holds at most \
                 {seat}: shorten it"
            ),
            "input",
        ));
    }
    Ok(())
}

/// The reply: each vector at its input's index, and the tokens they took.
pub fn body(model: &str, vectors: &[Vec<f32>], encoding: Encoding, tokens: u64) -> String {
    let data: Vec<Value> = vectors
        .iter()
        .enumerate()
        .map(|(index, v)| {
            let embedding = match encoding {
                Encoding::Float => json!(v),
                Encoding::Base64 => {
                    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                    Value::String(to_base64(&bytes))
                }
            };
            json!({"object": "embedding", "index": index, "embedding": embedding})
        })
        .collect();
    let mut out = Map::new();
    out.insert("object".into(), json!("list"));
    out.insert("data".into(), Value::Array(data));
    out.insert("model".into(), json!(model));
    out.insert(
        "usage".into(),
        json!({"prompt_tokens": tokens, "total_tokens": tokens}),
    );
    Value::Object(out).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_cannot_be_embedded_is_refused() {
        for body in [
            json!({}),
            json!({"input": ""}),
            json!({"input": []}),
            json!({"input": [[]]}),
            json!({"input": [-1]}),
            json!({"input": [{"a": 1}]}),
            json!({"input": [{"type": "text", "text": ""}]}),
            json!({"input": [{"type": "image_url", "image_url": {"url": "ftp://a/b.png"}}]}),
            json!({"input": [{"type": "input_audio"}]}),
            json!({"input": "x", "encoding_format": "f16"}),
            json!({"input": "x", "dimensions": 0}),
            json!({"input": "x", "prefix": 3}),
        ] {
            let e = parse(&body).unwrap_err();
            assert_eq!(e.status, 400, "{body}");
        }
        assert!(parse(&json!({"input": vec!["a"; MAX_INPUTS + 1]})).is_err());
        assert_eq!(input_fits(2, 513, 512).unwrap_err().status, 400);
        assert!(input_fits(0, 513, 0).is_ok());
    }

    #[test]
    fn a_picture_is_an_input_beside_texts() {
        let png = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}});
        let req = parse(&json!({"input": ["a", png, {"type": "text", "text": "b"}]})).unwrap();
        assert_eq!(
            req.inputs,
            [
                Input::Text("a".into()),
                Input::Image(Picture::Bytes(b"hi".to_vec())),
                Input::Text("b".into()),
            ]
        );
        let one = parse(&json!({"input": png})).unwrap();
        assert_eq!(one.inputs, [Input::Image(Picture::Bytes(b"hi".to_vec()))]);
    }

    #[test]
    fn a_width_is_taken_where_the_model_supports_it() {
        let whole = Widths::Whole;
        let from = Widths::From(32);
        let of = Widths::Of(vec![64, 256]);
        for (asked, shorter, why) in [
            (None, &whole, None),
            (Some(384), &whole, None),
            (Some(256), &whole, Some("`format` in the route's `args`")),
            (Some(32), &from, None),
            (Some(383), &from, None),
            (Some(31), &from, Some("is 32 to 384, not 31")),
            (Some(385), &from, Some("is 32 to 384, not 385")),
            (Some(64), &of, None),
            (Some(384), &of, None),
            (Some(128), &of, Some("is 64, 256 or 384, not 128")),
        ] {
            let fit = dimensions_fit(asked, 384, shorter);
            match why {
                None => assert!(fit.is_ok(), "{asked:?} {shorter:?}"),
                Some(why) => {
                    let e = fit.unwrap_err();
                    let message = e.body["error"]["message"].as_str().unwrap();
                    assert!(e.status == 400 && message.contains(why), "{message}");
                }
            }
        }
    }

    #[test]
    fn a_cut_vector_is_its_first_values_at_length_one() {
        let cut = |width, centered| {
            let mut v = vec![3.0, 4.0, 5.0, 0.0];
            super::cut(&mut v, width, centered);
            v
        };
        assert_eq!(cut(2, false), [0.6, 0.8]);
        // Less the mean of all four, 3.
        assert_eq!(cut(2, true), [0.0, 1.0]);
        assert_eq!(cut(4, true), [3.0, 4.0, 5.0, 0.0]);
    }
}
