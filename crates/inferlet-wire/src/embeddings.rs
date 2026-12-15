//! OpenAI's `/v1/embeddings`: texts (or token ids) in, one vector each out.
//!
//! `input` is a string, an array of strings, an array of token ids, or an
//! array of such arrays. `encoding_format` is `float` (the default) or
//! `base64` (each vector's little-endian f32 bytes). `dimensions`, where a
//! request names it, must be the model's own width: nothing here truncates
//! a vector the model did not train to be cut.
//!
//! Beyond OpenAI's fields a request may name a `prefix`, written verbatim
//! ahead of each text input (an embedder's instruction, `"query: "` or
//! `"Instruct: …\nQuery:"`): the instruction comes from the request, never
//! from the model's name.

use serde_json::{Map, Value, json};

use crate::error::ApiError;
use crate::image::to_base64;

/// The most inputs one request embeds, as OpenAI allows.
pub const MAX_INPUTS: usize = 2048;

/// One input: a text to encode, or the ids a request already encoded.
#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    Text(String),
    Tokens(Vec<u32>),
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
             token-id arrays",
            "input",
        )
    };
    let one = |v: &Value| -> Result<Input, ApiError> {
        match v {
            Value::String(s) if s.is_empty() => Err(invalid("an `input` is empty", "input")),
            Value::String(s) => Ok(Input::Text(s.clone())),
            Value::Array(a) if a.is_empty() => Err(invalid("an `input` is empty", "input")),
            Value::Array(a) => ids(a).map(Input::Tokens).ok_or_else(bad),
            _ => Err(bad()),
        }
    };
    let all = match input {
        Value::String(_) => vec![one(input)?],
        Value::Array(a) if a.is_empty() => return Err(invalid("`input` is empty", "input")),
        // An array of ids is one input; an array of strings or arrays, many.
        Value::Array(a) if a.iter().all(Value::is_number) => vec![one(input)?],
        Value::Array(a) => a.iter().map(one).collect::<Result<_, _>>()?,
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

/// A 400 for a request whose `dimensions` is not the model's `width`.
pub fn dimensions_fit(asked: Option<u32>, width: u32) -> Result<(), ApiError> {
    match asked {
        Some(asked) if asked != width => Err(invalid(
            format!("this model embeds in {width} dimensions, not {asked}"),
            "dimensions",
        )),
        _ => Ok(()),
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
    fn every_input_shape_reads() {
        let read = |input: Value| parse(&json!({"input": input})).unwrap().inputs;
        assert_eq!(read(json!("hi")), vec![Input::Text("hi".into())]);
        assert_eq!(
            read(json!(["a", "b"])),
            vec![Input::Text("a".into()), Input::Text("b".into())]
        );
        assert_eq!(read(json!([1, 2, 3])), vec![Input::Tokens(vec![1, 2, 3])]);
        assert_eq!(
            read(json!([[1], [2, 3]])),
            vec![Input::Tokens(vec![1]), Input::Tokens(vec![2, 3])]
        );
        let req = parse(&json!({"input": "x", "encoding_format": "base64", "dimensions": 384, "prefix": "query: "})).unwrap();
        assert_eq!(req.encoding, Encoding::Base64);
        assert_eq!(req.dimensions, Some(384));
        assert_eq!(req.prefix.as_deref(), Some("query: "));
    }

    #[test]
    fn what_cannot_be_embedded_is_refused() {
        for body in [
            json!({}),
            json!({"input": ""}),
            json!({"input": []}),
            json!({"input": [[]]}),
            json!({"input": [-1]}),
            json!({"input": [{"a": 1}]}),
            json!({"input": "x", "encoding_format": "f16"}),
            json!({"input": "x", "dimensions": 0}),
            json!({"input": "x", "prefix": 3}),
        ] {
            let e = parse(&body).unwrap_err();
            assert_eq!(e.status, 400, "{body}");
        }
        assert!(parse(&json!({"input": vec!["a"; MAX_INPUTS + 1]})).is_err());
        assert_eq!(dimensions_fit(Some(256), 384).unwrap_err().status, 400);
        assert!(dimensions_fit(Some(384), 384).is_ok() && dimensions_fit(None, 384).is_ok());
        assert_eq!(input_fits(2, 513, 512).unwrap_err().status, 400);
        assert!(input_fits(0, 513, 0).is_ok());
    }

    #[test]
    fn the_reply_carries_each_vector_in_either_encoding() {
        let v = vec![vec![1.0f32, -0.5], vec![0.25, 0.0]];
        let float: Value = serde_json::from_str(&body("m", &v, Encoding::Float, 7)).unwrap();
        assert_eq!(float["data"][1]["index"], 1);
        assert_eq!(float["data"][0]["embedding"], json!([1.0, -0.5]));
        assert_eq!(float["usage"]["prompt_tokens"], 7);
        let b64: Value = serde_json::from_str(&body("m", &v, Encoding::Base64, 7)).unwrap();
        let bytes: Vec<u8> = [1.0f32, -0.5]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        assert_eq!(b64["data"][0]["embedding"], json!(to_base64(&bytes)));
    }
}
