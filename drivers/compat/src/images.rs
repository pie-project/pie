//! OpenAI's `/v1/images/generations`: a prompt in, `n` pictures out as
//! base64 PNGs (`b64_json`).
//!
//! Beyond OpenAI's fields a request may name the sampler's `seed` (0 by
//! default; picture `i` is seeded `seed + i`), its `steps` and `guidance`,
//! and `trace: true`, which returns what the sampler handed the host.
//! `response_format: "url"` is refused: nothing here hosts a file.

use serde_json::{Map, Value, json};

use crate::error::ApiError;
use crate::image::to_base64;

/// The most pictures one request makes, as OpenAI's DALL·E 2 allows.
pub const MAX_IMAGES: u32 = 10;
/// The size a request that names none (or `auto`) gets.
pub const DEFAULT_SIZE: (u32, u32) = (1024, 1024);

#[derive(Clone, Debug, PartialEq)]
pub struct ImageRequest {
    pub prompt: String,
    pub n: u32,
    pub width: u32,
    pub height: u32,
    pub seed: u32,
    pub steps: Option<u32>,
    pub guidance: Option<f32>,
    pub trace: bool,
}

fn invalid(message: impl Into<String>, param: &str) -> ApiError {
    ApiError::openai(message, Some(param))
}

fn uint(body: &Map<String, Value>, key: &str) -> Result<Option<u32>, ApiError> {
    match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .map(Some)
            .ok_or_else(|| invalid(format!("`{key}` must be a non-negative integer"), key)),
    }
}

/// `WIDTHxHEIGHT`, or `auto`.
fn size(text: &str) -> Option<(u32, u32)> {
    if text == "auto" {
        return Some(DEFAULT_SIZE);
    }
    let (w, h) = text.split_once('x')?;
    let (w, h) = (w.parse().ok()?, h.parse().ok()?);
    (w > 0 && h > 0).then_some((w, h))
}

pub fn parse(body: &Value) -> Result<ImageRequest, ApiError> {
    let Some(body) = body.as_object() else {
        return Err(ApiError::openai("the body must be a JSON object", None));
    };
    let prompt = match body.get("prompt") {
        Some(Value::String(p)) if !p.is_empty() => p.clone(),
        Some(Value::String(_)) => return Err(invalid("`prompt` is empty", "prompt")),
        _ => return Err(invalid("`prompt` is required", "prompt")),
    };
    let n = uint(body, "n")?.unwrap_or(1);
    if !(1..=MAX_IMAGES).contains(&n) {
        return Err(invalid(format!("`n` must be 1 to {MAX_IMAGES}"), "n"));
    }
    let (width, height) = match body.get("size") {
        None | Some(Value::Null) => DEFAULT_SIZE,
        Some(Value::String(s)) => size(s)
            .ok_or_else(|| invalid(format!("`size` is `WIDTHxHEIGHT`, not `{s}`"), "size"))?,
        Some(_) => return Err(invalid("`size` must be a string", "size")),
    };
    match body.get("response_format").and_then(Value::as_str) {
        None | Some("b64_json") => {}
        Some("url") => {
            return Err(invalid(
                "`response_format: url` is not served; ask for `b64_json`",
                "response_format",
            ));
        }
        Some(other) => {
            return Err(invalid(
                format!("unknown `response_format` `{other}`"),
                "response_format",
            ));
        }
    }
    match body.get("output_format").and_then(Value::as_str) {
        None | Some("png") => {}
        Some(other) => {
            return Err(invalid(
                format!("`output_format` `{other}` is not served; ask for `png`"),
                "output_format",
            ));
        }
    }
    let guidance = match body.get("guidance") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_f64()
                .ok_or_else(|| invalid("`guidance` must be a number", "guidance"))?
                as f32,
        ),
    };
    let trace = match body.get("trace") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(invalid("`trace` must be a boolean", "trace")),
    };
    Ok(ImageRequest {
        prompt,
        n,
        width,
        height,
        seed: uint(body, "seed")?.unwrap_or(0),
        steps: uint(body, "steps")?,
        guidance,
        trace,
    })
}

/// A 400 for a request that names no `steps`, of a model that states no count
/// of its own.
#[must_use]
pub fn steps_required() -> ApiError {
    invalid(
        "`steps` is required: this model states no number of its own",
        "steps",
    )
}

/// A 400 for a size whose denoising pass binds more rows than one fire of
/// this deployment carries (`max`, `model.max-pass-rows()`), or more in one
/// lane than a lane's seat holds (`seat`, `model.max-sequence-tokens()`; 0:
/// unbounded), naming the figures: a request too large for the deployment,
/// not a server fault.
pub fn rows_fit(total: u32, widest: u32, max: u32, seat: u32) -> Result<(), ApiError> {
    if total > max {
        return Err(invalid(
            format!(
                "this `size` denoises {total} rows in one pass; this deployment carries at \
                 most {max}: ask for a smaller `size`"
            ),
            "size",
        ));
    }
    if seat > 0 && widest > seat {
        return Err(invalid(
            format!(
                "this `size` denoises {widest} rows in one picture; a sequence of this \
                 deployment holds at most {seat}: ask for a smaller `size`"
            ),
            "size",
        ));
    }
    Ok(())
}

/// The reply: each PNG as `b64_json`, and the trace where one was asked for.
pub fn body(created: u64, pngs: &[Vec<u8>], trace: Option<Value>) -> String {
    let data: Vec<Value> = pngs
        .iter()
        .map(|png| json!({"b64_json": to_base64(png)}))
        .collect();
    let mut reply = json!({"created": created, "data": data});
    if let Some(trace) = trace {
        reply["trace"] = trace;
    }
    reply.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_reads_with_its_defaults() {
        let r = parse(&json!({"prompt": "a fox"})).unwrap();
        assert_eq!(
            r,
            ImageRequest {
                prompt: "a fox".into(),
                n: 1,
                width: 1024,
                height: 1024,
                seed: 0,
                steps: None,
                guidance: None,
                trace: false,
            }
        );
        let r = parse(
            &json!({"prompt": "a fox", "n": 2, "size": "512x256", "seed": 7,
            "steps": 4, "guidance": 3.5, "trace": true, "response_format": "b64_json"}),
        )
        .unwrap();
        assert_eq!((r.n, r.width, r.height, r.seed), (2, 512, 256, 7));
        assert_eq!((r.steps, r.guidance, r.trace), (Some(4), Some(3.5), true));
    }

    #[test]
    fn a_pass_wider_than_the_deployment_is_refused_naming_both_figures() {
        assert_eq!(rows_fit(4118, 4096, 65536, 4096), Ok(()));
        assert_eq!(rows_fit(16406, 16384, 65536, 0), Ok(()));
        for (refused, figures) in [
            (rows_fit(65558, 65536, 65536, 4096), ["65558", "65536"]),
            (rows_fit(16406, 16384, 65536, 4096), ["16384", "4096"]),
        ] {
            let refused = refused.unwrap_err();
            assert_eq!(refused.status, 400);
            let message = refused.body["error"]["message"].as_str().unwrap();
            assert!(figures.iter().all(|f| message.contains(f)), "{message}");
            assert_eq!(refused.body["error"]["param"], "size");
        }
    }

    #[test]
    fn what_cannot_be_served_is_refused() {
        let param = |body: Value| parse(&body).unwrap_err().body["error"]["param"].clone();
        assert_eq!(param(json!({})), "prompt");
        assert_eq!(param(json!({"prompt": "x", "n": 0})), "n");
        assert_eq!(param(json!({"prompt": "x", "n": 11})), "n");
        assert_eq!(param(json!({"prompt": "x", "size": "big"})), "size");
        assert_eq!(
            param(json!({"prompt": "x", "response_format": "url"})),
            "response_format"
        );
        assert_eq!(
            param(json!({"prompt": "x", "output_format": "jpeg"})),
            "output_format"
        );
        assert_eq!(param(json!({"prompt": "x", "trace": 1})), "trace");
    }

    #[test]
    fn the_reply_carries_each_picture() {
        let v: Value = serde_json::from_str(&body(5, &[b"hi".to_vec()], None)).unwrap();
        assert_eq!(v, json!({"created": 5, "data": [{"b64_json": "aGk="}]}));
        let v: Value = serde_json::from_str(&body(5, &[], Some(json!({"a": 1})))).unwrap();
        assert_eq!(v["trace"], json!({"a": 1}));
    }
}
