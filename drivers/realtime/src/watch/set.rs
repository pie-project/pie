//! What a watching model states of itself ([`Watch`]), and what its session
//! is set to ([`Video`]).

use inferlet::pieces::{Mark, encode_marked};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// What the model states (`meta.watch`).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Watch {
    /// Who it is where nobody says.
    pub system: String,
    /// The token that says it has nothing to say.
    pub silence: String,
    /// How a conversation opens, `{system}` and the first `{question}` in it,
    /// and how a later question is put, up to where the model speaks.
    pub open: String,
    pub ask: String,
    /// How a frame stands in the text: before it, `{seconds}` when it was
    /// seen; its one token; after it.
    pub frame: [String; 3],
    /// The seconds of frames a session goes on with once its room is full.
    pub window_seconds: f64,
}

impl Watch {
    /// `meta.watch`.
    ///
    /// # Errors
    /// It does not read.
    pub fn of(meta: &Value) -> Result<Watch, String> {
        Watch::deserialize(&meta["watch"])
            .map_err(|why| format!("this model's meta `watch`: {why}"))
    }

    /// The tokens a stream opens with: `system`, the model's own where it is
    /// empty, and the first `question`.
    ///
    /// # Errors
    /// The model states no place for one of them.
    pub fn opening(&self, system: &str, question: &str) -> Result<Vec<u32>, String> {
        let system = if system.is_empty() {
            &self.system
        } else {
            system
        };
        let given = [("{system}", system), ("{question}", question)];
        self.spelled(&self.open, &given)
    }

    /// The tokens a later `question` is put in.
    ///
    /// # Errors
    /// As [`Self::opening`]'s.
    pub fn asking(&self, question: &str) -> Result<Vec<u32>, String> {
        self.spelled(&self.ask, &[("{question}", question)])
    }

    /// The tokens a frame of second `at` stands in, and which is its own.
    ///
    /// # Errors
    /// The frame's token is not one.
    pub fn seeing(&self, at: f64) -> Result<(Vec<u32>, usize), String> {
        let [before, own, after] = &self.frame;
        let before = before.replace("{seconds}", &format!("{at:.1}"));
        let mut tokens = encode_marked(&[(Mark::Control, before.as_str())])?;
        let pad = tokens.len();
        tokens.push(one(own)?);
        tokens.extend(encode_marked(&[(Mark::Control, after)])?);
        Ok((tokens, pad))
    }

    fn spelled(&self, text: &str, given: &[(&str, &str)]) -> Result<Vec<u32>, String> {
        encode_marked(&written(text, given, &self.silence)?)
    }
}

/// The one token `text` is.
///
/// # Errors
/// It is none, or several.
pub fn one(text: &str) -> Result<u32, String> {
    match encode_marked(&[(Mark::Control, text)])?[..] {
        [token] => Ok(token),
        _ => Err(format!(
            "this model's tokenizer spells `{text}` as other than one token"
        )),
    }
}

/// `text` with each `{name}` in it given. What is given is text whatever it
/// spells, but for the `silence` a `{system}` tells the model to keep.
fn written<'a>(
    text: &'a str,
    given: &[(&str, &'a str)],
    silence: &'a str,
) -> Result<Vec<(Mark, &'a str)>, String> {
    let (mut run, mut rest) = (Vec::new(), text);
    for &(name, value) in given {
        let (before, after) = rest.split_once(name).ok_or_else(|| {
            format!("this model's meta `watch` states no `{name}` where one goes")
        })?;
        run.push((Mark::Control, before));
        if name == "{system}" {
            for (k, part) in value.split(silence).enumerate() {
                run.extend((k > 0).then_some((Mark::Control, silence)));
                run.push((Mark::Data, part));
            }
        } else {
            run.push((Mark::Data, value));
        }
        rest = after;
    }
    run.push((Mark::Control, rest));
    run.retain(|(_, text)| !text.is_empty());
    Ok(run)
}

/// What the route states of a stream, and a client's `session.video` updates
/// but for its room and its queue.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Video {
    /// The seconds of frames kept once the room is full; none: the model's.
    pub window_seconds: Option<f64>,
    /// The rows held for frames, taken as the session begins; none: three
    /// quarters of the engine's context, 24,576 at most.
    pub room: Option<u32>,
    /// Frames waiting to be read at most: past it the oldest is dropped.
    pub waiting: usize,
    /// What the model says at most.
    pub tokens_per_second: f64,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub repetition_penalty: f32,
}

impl Default for Video {
    fn default() -> Video {
        Video {
            window_seconds: None,
            room: None,
            waiting: 256,
            tokens_per_second: 12.0,
            temperature: 0.0,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.0,
        }
    }
}

impl Video {
    /// This with the fields of `update`.
    ///
    /// # Errors
    /// One that is not a client's to set, or out of range.
    pub fn updated(&self, update: &Value) -> Result<Video, String> {
        let fields = update.as_object().ok_or("`video` is an object")?;
        let mut video = serde_json::to_value(self).map_err(|why| why.to_string())?;
        for (key, value) in fields {
            if ["room", "waiting"].contains(&key.as_str()) && video[key] != *value {
                return Err(format!("`video.{key}` is set by the route"));
            }
            video[key] = value.clone();
        }
        let video: Video =
            serde_json::from_value(video).map_err(|why| format!("`video`: {why}"))?;
        video.checked()
    }

    /// This, where each number is one it may be.
    ///
    /// # Errors
    /// The first that is not.
    pub fn checked(self) -> Result<Video, String> {
        let rules = [
            (
                self.window_seconds.is_none_or(|s| s >= 0.0),
                "window_seconds",
                "at least 0",
            ),
            (self.waiting > 0, "waiting", "at least 1"),
            (self.tokens_per_second > 0.0, "tokens_per_second", "above 0"),
            (self.temperature >= 0.0, "temperature", "at least 0"),
            (
                self.top_p > 0.0 && self.top_p <= 1.0,
                "top_p",
                "above 0 and at most 1",
            ),
            (
                self.repetition_penalty > 0.0,
                "repetition_penalty",
                "above 0",
            ),
        ];
        match rules.iter().find(|(holds, ..)| !holds) {
            Some((_, name, what)) => Err(format!("`video.{name}` is {what}")),
            None => Ok(self),
        }
    }
}

/// What a session is set to.
#[derive(Clone, Debug, PartialEq)]
pub struct Set {
    pub instructions: String,
    pub video: Video,
}

impl Set {
    /// This with `update`'s fields; `begun` once a frame or a question came.
    ///
    /// # Errors
    /// What `update` asks that this model does not do.
    pub fn updated(&self, update: &Value, begun: bool) -> Result<Set, String> {
        let mut set = self.clone();
        for (key, value) in update.as_object().into_iter().flatten() {
            match key.as_str() {
                "type" if value == "realtime" => {}
                "output_modalities" if *value == json!(["text"]) => {}
                "tools" if value.as_array().is_some_and(Vec::is_empty) => {}
                "instructions" => {
                    let text = value.as_str().ok_or("`instructions` is text")?;
                    if begun && text != set.instructions {
                        let why = "`instructions` are read as the stream begins, and it has";
                        return Err(why.into());
                    }
                    set.instructions = text.into();
                }
                "video" => set.video = set.video.updated(value)?,
                _ if value.is_null() => {}
                "output_modalities" => return Err("this model answers in [\"text\"]".into()),
                _ => return Err(format!("`{key}` is not served by a model that watches")),
            }
        }
        Ok(set)
    }

    /// The session as its client is told it, `room` rows held for frames.
    #[must_use]
    pub fn told(&self, id: &str, model: &str, room: u32, window: f64) -> Value {
        let mut video = json!(self.video);
        video["room"] = room.into();
        video["window_seconds"] = window.into();
        json!({
            "type": "realtime",
            "object": "realtime.session",
            "id": id,
            "model": model,
            "output_modalities": ["text"],
            "instructions": self.instructions,
            "tools": [],
            "video": video,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_system_text_names_the_silence_and_a_question_only_spells_it() {
        let given = [
            ("{system}", "keep <s> or speak"),
            ("{question}", "what is <s>?"),
        ];
        let run = written("[{system}][{question}]", &given, "<s>").unwrap();
        let (c, d) = (Mark::Control, Mark::Data);
        let system = [
            (c, "["),
            (d, "keep "),
            (c, "<s>"),
            (d, " or speak"),
            (c, "]["),
        ];
        assert_eq!(
            run,
            [&system[..], &[(d, "what is <s>?"), (c, "]")]].concat()
        );
        assert!(
            written("[{question}]", &given, "<s>")
                .unwrap_err()
                .contains("{system}")
        );
    }

    #[test]
    fn a_client_sets_what_is_its_own_and_is_refused_the_rest_by_name() {
        let set = Set {
            instructions: "a".into(),
            video: Video::default(),
        };
        let asked = json!({"type": "realtime", "video": {"window_seconds": 30.0, "top_k": 5}});
        let video = set.updated(&asked, true).unwrap().video;
        assert_eq!(
            (video.window_seconds, video.top_k, video.waiting),
            (Some(30.0), 5, 256)
        );
        for (asked, says) in [
            (json!({"instructions": "b"}), "instructions"),
            (json!({"video": {"room": 9}}), "video.room"),
            (json!({"video": {"top_p": 0.0}}), "video.top_p"),
            (json!({"video": {"fps": 1}}), "fps"),
            (json!({"audio": {}}), "`audio`"),
            (json!({"output_modalities": ["audio"]}), "text"),
        ] {
            let why = set.updated(&asked, true).unwrap_err();
            assert!(why.contains(says), "{asked}: {why}");
        }
    }
}
