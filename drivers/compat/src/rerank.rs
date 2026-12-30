//! `/v1/rerank`: a query and its documents in, each document's relevance to
//! the query out, as Cohere's, Jina's and vLLM's rerank APIs have it in
//! common.
//!
//! A request names `query` (a string), `documents` (strings, or objects with
//! a `text`), of a model of texts and pictures either a picture too
//! (`{"image_url": {"url": ...}}`), and may name `top_n` (the most results answered, at least 1; a
//! count past the documents' answers them all) and `return_documents`
//! (each result carries its document's text; off by default). Beyond them a
//! request may name its own `instruction`, for a release whose pair writes
//! one ([`Rule::instruction`] is its default). The answer is `results`: each
//! document's `index` and `relevance_score`, highest first.
//!
//! How a release writes a pair and reads its score is the model's to state,
//! in its meta's `rerank` ([`Rule`]):
//!
//! ```json
//! {"rerank": {"pair": {"before": "<|im_start|>user\n",
//!                      "text": "<Query>: {query}\n<Document>: {document}",
//!                      "after": "<|im_end|>\n"},
//!             "instruction": "...", "score": {"yes": "yes", "no": "no"}, "cut": "tail"}}
//! {"rerank": {"pair": "roles", "score": "sigmoid", "cut": "longest_first"}}
//! ```
//!
//! A `pair` that is a template writes its `before` and `after` and the
//! words of its `text` as the template's own, and the query, the document
//! and the instruction as text, whatever they spell ([`Mark`]); `"roles"`
//! wraps them as the tokenizer's `bos`, `eos` and `sep` say (`bos q eos sep d
//! eos`). `score` is the sigmoid of the `yes` word's logit less the `no`
//! word's, read at the pair's last token, or `"sigmoid"`, the sigmoid of the
//! one label. A pair past what a sequence holds is cut as its release cuts
//! it: `"tail"` drops the end of the template's `text` (its document's tail),
//! `"longest_first"` the longer of query and document, as Hugging Face's
//! tokenizers cut it (a query too: no refusal).
//!
//! A model of two towers states its meta's `similarity` instead
//! ([`Similarity`]): `"sigmoid"` or `"softmax"`, what its vectors' cosine,
//! scaled and shifted as it learned them, is read through. A picture against
//! its labels is then zero-shot classification, each score a probability.

use inferlet::pieces::Mark;
use serde_json::{Map, Value, json};

use crate::embeddings::Input;
use crate::error::ApiError;
use crate::image::{Picture, to_base64};

/// The most documents one request ranks, as Cohere allows.
pub const MAX_DOCUMENTS: usize = 1000;

#[derive(Clone, Debug, PartialEq)]
pub struct RerankRequest {
    pub query: Input,
    pub documents: Vec<Input>,
    /// The most results answered: all where the request names none.
    pub top_n: usize,
    pub return_documents: bool,
    pub instruction: Option<String>,
}

fn invalid(message: impl Into<String>, param: &str) -> ApiError {
    ApiError::openai(message, Some(param))
}

/// A text the request names under `key`: a string, not empty.
fn text(value: Option<&Value>, key: &str) -> Result<Option<String>, ApiError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) if s.is_empty() => Err(invalid(format!("`{key}` is empty"), key)),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(other) => Err(invalid(format!("`{key}` is a string, not {other}"), key)),
    }
}

/// The picture an object names under `image_url`, as a chat's part does.
fn picture(object: &Map<String, Value>, param: &str) -> Option<Result<Input, ApiError>> {
    let url = object.get("image_url")?;
    let url = url.get("url").unwrap_or(url).as_str().unwrap_or_default();
    Some(
        crate::image::url(url)
            .map(Input::Image)
            .map_err(|why| invalid(why, param)),
    )
}

/// A document: a string, or an object whose `text` is one, not empty, or
/// that names a picture.
fn document(index: usize, value: &Value) -> Result<Input, ApiError> {
    if let Some(picture) = value.as_object().and_then(|o| picture(o, "documents")) {
        return picture;
    }
    let text = match value {
        Value::String(s) => Some(s.as_str()),
        Value::Object(o) => o.get("text").and_then(Value::as_str),
        _ => None,
    };
    match text {
        Some("") => Err(invalid(format!("document {index} is empty"), "documents")),
        Some(s) => Ok(Input::Text(s.to_string())),
        None => Err(invalid(
            format!(
                "document {index} is a string or an object with a `text` or an `image_url`, \
                 not {value}"
            ),
            "documents",
        )),
    }
}

/// The request in `body`.
///
/// # Errors
///
/// A 400 naming the field it cannot take.
pub fn parse(body: &Value) -> Result<RerankRequest, ApiError> {
    let Some(body) = body.as_object() else {
        return Err(ApiError::openai("the body must be a JSON object", None));
    };
    let query = match body.get("query") {
        Some(Value::Object(o)) if o.contains_key("image_url") => {
            picture(o, "query").expect("it names one")?
        }
        query => Input::Text(
            text(query, "query")?.ok_or_else(|| invalid("`query` is required", "query"))?,
        ),
    };
    let documents = match body.get("documents") {
        None | Some(Value::Null) => return Err(invalid("`documents` is required", "documents")),
        Some(Value::Array(a)) if a.is_empty() => {
            return Err(invalid("`documents` is empty", "documents"));
        }
        Some(Value::Array(a)) if a.len() > MAX_DOCUMENTS => {
            return Err(invalid(
                format!("`documents` holds {}; at most {MAX_DOCUMENTS}", a.len()),
                "documents",
            ));
        }
        Some(Value::Array(a)) => a
            .iter()
            .enumerate()
            .map(|(i, v)| document(i, v))
            .collect::<Result<Vec<_>, _>>()?,
        Some(other) => {
            return Err(invalid(
                format!("`documents` is an array, not {other}"),
                "documents",
            ));
        }
    };
    let top_n = match body.get("top_n") {
        None | Some(Value::Null) => documents.len(),
        Some(v) => match v.as_u64() {
            Some(0) => return Err(invalid("`top_n` is at least 1, not 0", "top_n")),
            Some(n) => usize::try_from(n).map_or(documents.len(), |n| n.min(documents.len())),
            None => {
                return Err(invalid(
                    format!("`top_n` is a positive integer, not {v}"),
                    "top_n",
                ));
            }
        },
    };
    let return_documents = match body.get("return_documents") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(other) => {
            return Err(invalid(
                format!("`return_documents` is true or false, not {other}"),
                "return_documents",
            ));
        }
    };
    let instruction = text(body.get("instruction"), "instruction")?;
    Ok(RerankRequest {
        query,
        documents,
        top_n,
        return_documents,
        instruction,
    })
}

impl RerankRequest {
    /// The query and the documents, each a text, for a model that reads them
    /// in pairs.
    ///
    /// # Errors
    ///
    /// One is a picture.
    pub fn texts(&self) -> Result<(&str, Vec<&str>), ApiError> {
        fn text<'a>(input: &'a Input, param: &str) -> Result<&'a str, ApiError> {
            match input {
                Input::Text(text) => Ok(text),
                _ => Err(invalid(
                    "this model ranks texts by a text: it sees no picture",
                    param,
                )),
            }
        }
        let documents = (self.documents.iter())
            .map(|document| text(document, "documents"))
            .collect::<Result<_, _>>()?;
        Ok((text(&self.query, "query")?, documents))
    }
}

/// How a model of two towers reads their vectors' cosine, scaled and shifted
/// as it learned them (its output `match`: the scale and the shift).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Similarity {
    /// Each document by itself: how likely it is of the query.
    Sigmoid,
    /// The documents against each other: their shares sum to one.
    Softmax,
}

impl Similarity {
    /// The `similarity` the model's meta `meta` states, if any.
    ///
    /// # Errors
    ///
    /// It states one this driver does not read.
    pub fn of_meta(meta: &Value) -> Result<Option<Self>, String> {
        match meta.get("similarity") {
            None => Ok(None),
            Some(Value::String(s)) if s == "sigmoid" => Ok(Some(Self::Sigmoid)),
            Some(Value::String(s)) if s == "softmax" => Ok(Some(Self::Softmax)),
            Some(other) => Err(format!(
                "the model's `similarity` is \"sigmoid\" or \"softmax\", not {other}"
            )),
        }
    }

    /// Each document's probability, of its vector's cosine with the query's.
    #[must_use]
    pub fn scores(self, cosines: &[f32], scale: f32, shift: f32) -> Vec<f32> {
        let logits: Vec<f32> = cosines.iter().map(|cos| cos * scale + shift).collect();
        match self {
            Self::Sigmoid => logits.into_iter().map(sigmoid).collect(),
            Self::Softmax => {
                let most = logits.iter().copied().fold(f32::MIN, f32::max);
                let shares: Vec<f32> = logits.iter().map(|x| (x - most).exp()).collect();
                let sum: f32 = shares.iter().sum();
                shares.into_iter().map(|share| share / sum).collect()
            }
        }
    }
}

/// How a release writes a pair ([`Rule::pair`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pair {
    /// `before`, then `text` with its `{instruction}`, `{query}` and
    /// `{document}` filled, then `after`.
    Template {
        before: String,
        text: String,
        after: String,
    },
    /// `bos q eos sep d eos`, by the tokenizer's roles.
    Roles,
}

/// How a release reads a pair's score ([`Rule::score`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Score {
    /// The sigmoid of the `yes` word's logit less the `no` word's.
    YesNo { yes: String, no: String },
    /// The sigmoid of the one label.
    Sigmoid,
}

impl Score {
    /// The output a pair's row is read from: the next token's `logits` for
    /// words, a classifier's `scores` (one a label) for a label. A host
    /// reads `logits` as a vocabulary's, so a label is never one.
    #[must_use]
    pub fn output(&self) -> &'static str {
        match self {
            Score::YesNo { .. } => "logits",
            Score::Sigmoid => "scores",
        }
    }
}

/// How a release cuts a pair past what a sequence holds ([`Rule::cut`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cut {
    /// The end of the template's `text`: its document's tail.
    Tail,
    /// From the longer of query and document, as Hugging Face's tokenizers
    /// cut `longest_first`: a query is cut too, never refused.
    LongestFirst,
}

/// The model's `rerank`: how its release pairs and scores.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rule {
    pub pair: Pair,
    /// The instruction a template's `{instruction}` takes where a request
    /// gives none.
    pub instruction: Option<String>,
    pub score: Score,
    pub cut: Cut,
}

/// The tokenizer's ids a `"roles"` pair is wrapped in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Roles {
    pub bos: u32,
    pub eos: u32,
    pub sep: u32,
}

fn string(table: &Value, key: &str) -> Result<String, String> {
    table
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| format!("the model's `rerank.pair` states `{key}` as a string"))
}

impl Rule {
    /// The `rerank` the model's meta `meta` states; `None` where it states
    /// none (it is no reranker).
    ///
    /// # Errors
    ///
    /// It states one this driver cannot read, by what it cannot.
    pub fn of_meta(meta: &Value) -> Result<Option<Self>, String> {
        let Some(rule) = meta.get("rerank") else {
            return Ok(None);
        };
        let pair = match rule.get("pair") {
            Some(Value::String(s)) if s == "roles" => Pair::Roles,
            Some(table @ Value::Object(_)) => Pair::Template {
                before: string(table, "before")?,
                text: string(table, "text")?,
                after: string(table, "after")?,
            },
            other => {
                return Err(format!(
                    "the model's `rerank.pair` is \"roles\" or a template table, not {}",
                    other.map_or("absent".into(), Value::to_string)
                ));
            }
        };
        let instruction = match rule.get("instruction") {
            None => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(other) => return Err(format!("the model's `rerank.instruction` is {other}")),
        };
        let score = match rule.get("score") {
            Some(Value::String(s)) if s == "sigmoid" => Score::Sigmoid,
            Some(Value::Object(o)) => match (o.get("yes"), o.get("no")) {
                (Some(Value::String(yes)), Some(Value::String(no))) if o.len() == 2 => {
                    Score::YesNo {
                        yes: yes.clone(),
                        no: no.clone(),
                    }
                }
                _ => {
                    return Err(format!(
                        "the model's `rerank.score` table states `yes` and `no` as words, not {}",
                        Value::Object(o.clone())
                    ));
                }
            },
            other => {
                return Err(format!(
                    "the model's `rerank.score` is \"sigmoid\" or {{\"yes\", \"no\"}}, not {}",
                    other.map_or("absent".into(), Value::to_string)
                ));
            }
        };
        let cut = match rule.get("cut").and_then(Value::as_str) {
            Some("tail") => Cut::Tail,
            Some("longest_first") => Cut::LongestFirst,
            _ => {
                return Err(format!(
                    "the model's `rerank.cut` is \"tail\" or \"longest_first\", not {}",
                    rule.get("cut").map_or("absent".into(), Value::to_string)
                ));
            }
        };
        match (&pair, cut) {
            (Pair::Template { text, .. }, Cut::Tail) => {
                for slot in ["{query}", "{document}"] {
                    if text.matches(slot).count() != 1 {
                        return Err(format!(
                            "the model's `rerank.pair.text` writes `{slot}` once, not {} times",
                            text.matches(slot).count()
                        ));
                    }
                }
                if !text.ends_with("{document}") {
                    return Err(
                        "a `tail` cut drops a document's tail: the model's `rerank.pair.text` \
                         ends with `{document}`"
                            .into(),
                    );
                }
                if text.contains("{instruction}") && instruction.is_none() {
                    return Err(
                        "the model's `rerank.pair.text` writes `{instruction}` and its `rerank` \
                         states no `instruction`"
                            .into(),
                    );
                }
            }
            (Pair::Roles, Cut::LongestFirst) => {}
            (Pair::Template { .. }, Cut::LongestFirst) => {
                return Err("a template's pair is cut at its `tail`, not `longest_first`".into());
            }
            (Pair::Roles, Cut::Tail) => {
                return Err("a `roles` pair is cut `longest_first`, not at a `tail`".into());
            }
        }
        Ok(Some(Self {
            pair,
            instruction,
            score,
            cut,
        }))
    }
}

/// The template's `text` as the pieces it is written by: its own words the
/// template's, the values text.
fn filled<'a>(text: &'a str, values: [(&str, &'a str); 3]) -> Vec<(Mark, &'a str)> {
    let mut run = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let next = values
            .iter()
            .filter_map(|(slot, value)| rest.find(slot).map(|at| (at, *slot, *value)))
            .min_by_key(|(at, ..)| *at);
        let Some((at, slot, value)) = next else {
            run.push((Mark::Control, rest));
            break;
        };
        if at > 0 {
            run.push((Mark::Control, &rest[..at]));
        }
        run.push((Mark::Data, value));
        rest = &rest[at + slot.len()..];
    }
    run
}

/// The ids of the pair `query`, `document` as `rule` writes it, cut to
/// `most` tokens (0: unbounded) as it cuts: `encode` the model's tokens of
/// a run of pieces, `roles` its tokenizer's for a `"roles"` pair.
///
/// # Errors
///
/// A template's query and words leave no room for a document's token (a
/// `"roles"` pair is cut, query too, and never refused), or the tokenizer
/// cannot encode.
pub fn pair(
    rule: &Rule,
    instruction: &str,
    query: &str,
    document: &str,
    most: usize,
    roles: Option<Roles>,
    encode: &impl Fn(&[(Mark, &str)]) -> Result<Vec<u32>, String>,
) -> Result<Vec<u32>, String> {
    let most = if most == 0 { usize::MAX } else { most };
    match &rule.pair {
        Pair::Template {
            before,
            text,
            after,
        } => {
            let before = encode(&[(Mark::Control, before)])?;
            let after = encode(&[(Mark::Control, after)])?;
            let fill = |document| {
                filled(
                    text,
                    [
                        ("{instruction}", instruction),
                        ("{query}", query),
                        ("{document}", document),
                    ],
                )
            };
            let mut middle = encode(&fill(document))?;
            let room = most.saturating_sub(before.len() + after.len());
            if middle.len() > room {
                let asked = encode(&fill(""))?.len();
                if asked >= room {
                    return Err(format!(
                        "the query takes {} of the {most} tokens a pair holds, with the \
                         template's: none is left for a document",
                        asked + before.len() + after.len()
                    ));
                }
                middle.truncate(room);
            }
            Ok([before, middle, after].concat())
        }
        Pair::Roles => {
            let roles = roles.ok_or(
                "a `roles` pair needs the tokenizer's `bos`, `eos` and `sep`, and the model \
                 states not all of them",
            )?;
            let mut q = encode(&[(Mark::Data, query)])?;
            let mut d = encode(&[(Mark::Data, document)])?;
            let (keep_q, keep_d) = longest_first(q.len(), d.len(), most.saturating_sub(4));
            q.truncate(keep_q);
            d.truncate(keep_d);
            let mut ids = Vec::with_capacity(q.len() + d.len() + 4);
            ids.push(roles.bos);
            ids.extend(q);
            ids.extend([roles.eos, roles.sep]);
            ids.extend(d);
            ids.push(roles.eos);
            Ok(ids)
        }
    }
}

/// How many of a query's `q` and a document's `d` tokens a pair of `room`
/// keeps, as Hugging Face's tokenizers cut `longest_first`: the shorter whole
/// where the longer fits beside it, else both to half, the longer of the two
/// as given (the document, on a tie) the odd one.
fn longest_first(q: usize, d: usize, room: usize) -> (usize, usize) {
    if q + d <= room {
        return (q, d);
    }
    let swap = q > d;
    let mut short = q.min(d);
    let mut long = if short > room {
        short
    } else {
        short.max(room - short)
    };
    if short + long > room {
        short = room / 2;
        long = short + room % 2;
    }
    if swap { (long, short) } else { (short, long) }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// A pair's score from its row of [`Score::output`], as `score` reads it:
/// `words` the ids of the `yes` and `no` words where it names them.
///
/// # Errors
///
/// The row holds no logit of a word, or not one label for a `"sigmoid"`, or
/// it scores no number.
pub fn score(score: &Score, row: &[f32], words: Option<(u32, u32)>) -> Result<f32, String> {
    let read = match score {
        Score::YesNo { .. } => {
            let (yes, no) = words.ok_or("a yes/no score reads its words' ids")?;
            match (row.get(yes as usize), row.get(no as usize)) {
                (Some(yes), Some(no)) => Ok(sigmoid(yes - no)),
                _ => Err(format!(
                    "the model's logits are {} wide, short of its score words' ids {yes} and {no}",
                    row.len()
                )),
            }
        }
        Score::Sigmoid => match row {
            [label] => Ok(sigmoid(*label)),
            _ => Err(format!(
                "a `sigmoid` score reads one label, and the model writes {}",
                row.len()
            )),
        },
    }?;
    // A NaN would rank first (`total_cmp`) and answer as `null`.
    if read.is_nan() {
        return Err("the model's score is not a number".into());
    }
    Ok(read)
}

/// The answer: the `top_n` highest of `scores` (one a document of `req`,
/// in its order), highest first, each with its document's text where
/// `return_documents` asks.
#[must_use]
pub fn body(req: &RerankRequest, scores: &[f32]) -> String {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let results: Vec<Value> = order
        .into_iter()
        .take(req.top_n)
        .map(|index| {
            let mut result = json!({"index": index, "relevance_score": scores[index]});
            if req.return_documents {
                result["document"] = match &req.documents[index] {
                    Input::Text(text) => json!({ "text": text }),
                    Input::Tokens(ids) => json!({ "tokens": ids }),
                    Input::Image(Picture::Remote(url)) => json!({"image_url": {"url": url}}),
                    Input::Image(Picture::Bytes(bytes)) => {
                        json!({"image_url": {"url": format!("data:;base64,{}", to_base64(bytes))}})
                    }
                };
            }
            result
        })
        .collect();
    json!({ "results": results }).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule(meta: Value) -> Rule {
        Rule::of_meta(&json!({ "rerank": meta })).unwrap().unwrap()
    }

    fn qwen() -> Rule {
        rule(json!({
            "pair": {"before": "<s>", "text": "I: {instruction}\nQ: {query}\nD: {document}", "after": "</s>"},
            "instruction": "rank", "score": {"yes": "yes", "no": "no"}, "cut": "tail"
        }))
    }

    /// A stand-in tokenizer: each character a token, its id the
    /// character's, a template's own pieces' ids past 1000; what the pieces
    /// were is kept.
    fn chars(run: &[(Mark, &str)]) -> Result<Vec<u32>, String> {
        Ok(run
            .iter()
            .flat_map(|(mark, text)| {
                let off = if *mark == Mark::Control { 1000 } else { 0 };
                text.chars().map(move |c| c as u32 + off)
            })
            .collect())
    }

    fn spelled(ids: &[u32]) -> String {
        ids.iter()
            .map(|&id| {
                let c = char::from_u32(id % 1000).unwrap();
                if id >= 1000 {
                    c
                } else {
                    c.to_ascii_uppercase()
                }
            })
            .collect()
    }

    #[test]
    fn a_request_reads_its_documents_and_refuses_what_it_cannot_rank() {
        let req =
            parse(&json!({"query": "q", "documents": ["a", {"text": "b"}], "top_n": 9})).unwrap();
        assert_eq!(req.texts().unwrap(), ("q", vec!["a", "b"]));
        let seen = parse(&json!({
            "query": {"image_url": {"url": "data:image/png;base64,aGk="}}, "documents": ["a"]
        }));
        assert!(seen.unwrap().texts().is_err());
        assert_eq!((req.top_n, req.return_documents), (2, false));
        for (body, param) in [
            (json!([]), None),
            (json!({"documents": ["a"]}), Some("query")),
            (json!({"query": "", "documents": ["a"]}), Some("query")),
            (json!({"query": "q"}), Some("documents")),
            (json!({"query": "q", "documents": []}), Some("documents")),
            (json!({"query": "q", "documents": [""]}), Some("documents")),
            (json!({"query": "q", "documents": [3]}), Some("documents")),
            (
                json!({"query": "q", "documents": [{"text": 3}]}),
                Some("documents"),
            ),
            (json!({"query": "q", "documents": "a"}), Some("documents")),
            (
                json!({"query": "q", "documents": ["a"], "top_n": 0}),
                Some("top_n"),
            ),
            (
                json!({"query": "q", "documents": ["a"], "top_n": -1}),
                Some("top_n"),
            ),
            (
                json!({"query": "q", "documents": ["a"], "return_documents": 1}),
                Some("return_documents"),
            ),
            (
                json!({"query": "q", "documents": ["a"], "instruction": 2}),
                Some("instruction"),
            ),
        ] {
            let e = parse(&body).unwrap_err();
            assert_eq!(e.status, 400, "{body}");
            assert_eq!(e.body["error"]["param"].as_str(), param, "{body}");
        }
        let many = json!({"query": "q", "documents": vec!["a"; MAX_DOCUMENTS + 1]});
        assert_eq!(parse(&many).unwrap_err().status, 400);
    }

    #[test]
    fn the_answer_is_the_highest_first_its_ties_in_order() {
        let mut req =
            parse(&json!({"query": "q", "documents": ["a", "b", "c"], "top_n": 2})).unwrap();
        let body: Value = serde_json::from_str(&super::body(&req, &[0.2, 0.9, 0.9])).unwrap();
        assert_eq!(
            body,
            json!({"results": [{"index": 1, "relevance_score": 0.9f32}, {"index": 2, "relevance_score": 0.9f32}]})
        );
        req.return_documents = true;
        let body: Value = serde_json::from_str(&super::body(&req, &[0.2, 0.1, 0.3])).unwrap();
        assert_eq!(body["results"][0]["document"]["text"], "c");
    }

    #[test]
    fn a_template_writes_its_own_words_and_the_request_s_as_text() {
        let ids = pair(&qwen(), "rank", "<s>q", "d", 0, None, &chars).unwrap();
        // The query's `<s>` is text: upper-cased here, as a request's piece.
        // Deliberately unlike the releases' own code, which spells a request's control token as its id.
        assert_eq!(spelled(&ids), "<s>I: RANK\nQ: <S>Q\nD: D</s>");
        let roles = Roles {
            bos: 1001,
            eos: 1002,
            sep: 1003,
        };
        let r = rule(json!({"pair": "roles", "score": "sigmoid", "cut": "longest_first"}));
        let ids = pair(&r, "", "q", "dd", 0, Some(roles), &chars).unwrap();
        assert_eq!(
            ids,
            [1001, 'q' as u32, 1002, 1003, 'd' as u32, 'd' as u32, 1002]
        );
    }

    #[test]
    fn a_pair_past_its_sequence_is_cut_as_its_release_cuts_it() {
        // Tail: the template's 7 and the text's 13 before its document,
        // then the document's first two; its tail goes.
        let ids = pair(&qwen(), "r", "q", "abcdef", 7 + 13 + 2, None, &chars).unwrap();
        assert_eq!(spelled(&ids), "<s>I: R\nQ: Q\nD: AB</s>");
        let e = pair(&qwen(), "r", "q", "abcdef", 7 + 13, None, &chars).unwrap_err();
        assert!(e.contains("none is left for a document"), "{e}");
        // Longest first: the longer is cut to what the shorter leaves.
        let roles = Some(Roles {
            bos: 1,
            eos: 2,
            sep: 3,
        });
        let r = rule(json!({"pair": "roles", "score": "sigmoid", "cut": "longest_first"}));
        let ids = pair(&r, "", "qqqq", "dddddd", 4 + 6, roles, &chars).unwrap();
        assert_eq!(ids.iter().filter(|&&id| id == 'q' as u32).count(), 3);
        assert_eq!(ids.iter().filter(|&&id| id == 'd' as u32).count(), 3);
        // A tie of 4 and 4 in 5: the document keeps the odd one, as the
        // release's tokenizer cuts it.
        let ids = pair(&r, "", "qqqq", "dddd", 4 + 5, roles, &chars).unwrap();
        assert_eq!(ids.iter().filter(|&&id| id == 'q' as u32).count(), 2);
        assert_eq!(ids.iter().filter(|&&id| id == 'd' as u32).count(), 3);
        // A query past the sequence is cut too: no refusal.
        let ids = pair(&r, "", "qqqqqqqqqq", "dd", 4 + 6, roles, &chars).unwrap();
        assert_eq!(ids.iter().filter(|&&id| id == 'q' as u32).count(), 4);
        assert_eq!(ids.iter().filter(|&&id| id == 'd' as u32).count(), 2);
        assert_eq!(longest_first(5, 5, 7), (3, 4));
        assert_eq!(longest_first(9, 3, 5), (3, 2));
    }

    #[test]
    fn a_score_is_read_as_its_rule_says() {
        let yes_no = Score::YesNo {
            yes: "yes".into(),
            no: "no".into(),
        };
        assert_eq!(score(&yes_no, &[0.0, 2.0, 2.0], Some((1, 2))).unwrap(), 0.5);
        assert!(
            (score(&yes_no, &[0.0, 3.0, 1.0], Some((1, 2))).unwrap() - sigmoid(2.0)).abs() < 1e-7
        );
        assert!(score(&yes_no, &[0.0], Some((1, 2))).is_err());
        assert_eq!(score(&Score::Sigmoid, &[0.0], None).unwrap(), 0.5);
        assert!(score(&Score::Sigmoid, &[0.0, 1.0], None).is_err());
        assert!(score(&Score::Sigmoid, &[f32::NAN], None).is_err());
    }

    #[test]
    fn a_rule_the_driver_cannot_read_is_refused_by_what_it_lacks() {
        assert_eq!(Rule::of_meta(&json!({"format": "qwen3"})), Ok(None));
        for (meta, why) in [
            (json!({"score": "sigmoid", "cut": "tail"}), "`rerank.pair`"),
            (
                json!({"pair": "roles", "score": "raw", "cut": "longest_first"}),
                "`rerank.score`",
            ),
            (
                json!({"pair": "roles", "score": {"yes": 9693, "no": 2152}, "cut": "longest_first"}),
                "as words",
            ),
            (json!({"pair": "roles", "score": "sigmoid"}), "`rerank.cut`"),
            (
                json!({"pair": "roles", "score": "sigmoid", "cut": "tail"}),
                "`roles` pair",
            ),
            (
                json!({"pair": {"before": "", "text": "{document} {query}", "after": ""}, "score": "sigmoid", "cut": "tail"}),
                "ends with",
            ),
            (
                json!({"pair": {"before": "", "text": "{instruction}{query}{document}", "after": ""}, "score": "sigmoid", "cut": "tail"}),
                "no `instruction`",
            ),
        ] {
            let e = Rule::of_meta(&json!({ "rerank": meta })).unwrap_err();
            assert!(e.contains(why), "{meta}: {e}");
        }
    }

    /// SigLIP's documents each by itself, CLIP's against each other.
    #[test]
    fn a_cosine_is_read_as_the_model_learned_it() {
        let read = |s: Similarity, shift| s.scores(&[0.3, 0.1], 10.0, shift);
        let [a, b] = read(Similarity::Sigmoid, -2.0)[..] else {
            panic!("a score a document");
        };
        assert!((a - 0.731_058_6).abs() < 1e-6 && (b - 0.268_941_4).abs() < 1e-6);
        let [a, b] = read(Similarity::Softmax, 0.0)[..] else {
            panic!("a score a document");
        };
        assert!((a - 0.880_797).abs() < 1e-6 && (a + b - 1.0).abs() < 1e-6);
    }
}
