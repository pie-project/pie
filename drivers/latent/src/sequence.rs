//! A picture that is a sequence of its model's own: its prompt's words, a row
//! of the timestep, then its latents, all read by the one trunk.
//!
//! A model states it (`sequence`): the parts it is `written` in, each encoded
//! alone, `{}` the prompt and `{size}` the size drawn, by its place in `sizes`,
//! the only ones its release draws (`[width, height]`); and the token its
//! unconditional has at each of the prompt's (`unconditional`). The words are
//! read once, in `text`, and each step writes its two streams, `timestep` and
//! `latents`, after them ([`Stored`]). A part that is a name in braces is its
//! release's text of that name ([`TEXTS`]).
//!
//! One that edits states how a picture stands among them (`{pictures}`), and
//! one that writes before it draws, what (`{writes}`): [`opened`](crate::opened)
//! reads the one and samples the other.

use compat::ApiError;
use inferlet::lane::prefill_cuts;
use inferlet::latent::prelude::*;
use inferlet::pieces::{Pieces, encode_marked_by};
use serde_json::Value;

use crate::Failed;
use crate::stored::Stored;

/// The texts a sequence names: what a release reads before every request.
const TEXTS: &[(&str, &str)] = &[
    // HunyuanImage 3 Instruct's `unified_system_prompt_en`, under the Tencent
    // Hunyuan Community License
    // (tencent/HunyuanImage-3.0-Instruct@2ec2c78b system_prompt.py).
    (
        "hunyuan_image3_instruct",
        include_str!("sequence/hunyuan_image3_instruct.txt"),
    ),
];

/// A part of what a sequence is written as, encoded alone, as its release
/// does.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Part {
    /// The release's own text; `{size}` in it is the size drawn's place.
    Text(String),
    /// Where the request's prompt goes, the pictures it edits, and what the
    /// model writes of both before it draws.
    Prompt,
    Pictures,
    Writes,
}

impl Part {
    /// The part `written` so: any other name in braces is one of [`TEXTS`],
    /// read without the space around it, as its release does.
    fn of(written: &str) -> std::result::Result<Part, String> {
        let named = written.strip_prefix('{').and_then(|w| w.strip_suffix('}'));
        Ok(match named {
            None => Part::Text(written.into()),
            Some("") => Part::Prompt,
            Some("pictures") => Part::Pictures,
            Some("writes") => Part::Writes,
            Some(name) => Part::Text(
                (TEXTS.iter().find(|(known, _)| *known == name))
                    .ok_or_else(|| {
                        format!("`sequence.written` has `{written}`, a text not known here")
                    })?
                    .1
                    .trim()
                    .into(),
            ),
        })
    }
}

pub struct Sequence {
    parts: Vec<Part>,
    unconditional: String,
    sizes: Vec<(u32, u32)>,
    pub pictures: Option<Shown>,
    pub writes: Option<Writes>,
}

/// How an edit's picture is written (`sequence.pictures`): `open`, a timestep
/// of zero, its latents, `between`, its patches, `patches` rows of them whatever
/// it has, of `patch` pixels a side, and `close`. At `most` so many a request.
#[derive(Clone, Debug, serde::Deserialize)]
pub struct Shown {
    pub open: String,
    pub between: String,
    pub close: String,
    pub patch: u32,
    pub patches: u32,
    pub most: usize,
}

/// What the model writes before it draws (`sequence.writes`): from `open` to
/// `close`, and after each of `turns`' first tokens, its second. It is sampled
/// as its release does, `max_tokens` in all at most.
#[derive(Clone, Debug, serde::Deserialize)]
pub struct Writes {
    pub open: String,
    pub turns: Vec<(String, String)>,
    pub close: String,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
}

/// What fills a sequence's parts: the prompt, or `None` for its unconditional,
/// as many tokens as `beside`; the rows its pictures take, a token 0 each; and
/// what the model wrote, each token with whether it is a mark of its
/// release's, all that is kept of it where the sequence is not the `guided`
/// one but what it is guided away from.
#[derive(Clone, Copy)]
pub struct Words<'a> {
    pub prompt: Option<&'a str>,
    pub beside: &'a str,
    pub pictures: u32,
    pub said: &'a [(u32, bool)],
    pub guided: bool,
}

impl Sequence {
    /// The one `meta` states, if any.
    pub fn of(meta: &Value) -> std::result::Result<Option<Sequence>, String> {
        let Some(stated) = meta.get("sequence") else {
            return Ok(None);
        };
        let parts: Vec<Part> = (stated["written"].as_array().into_iter().flatten())
            .filter_map(Value::as_str)
            .map(Part::of)
            .collect::<std::result::Result<_, _>>()?;
        if parts.iter().filter(|&part| *part == Part::Prompt).count() != 1 {
            return Err("`sequence.written` has one `{}`, where the prompt goes".into());
        }
        let shown = parts.iter().position(|part| *part == Part::Pictures);
        if shown.is_some_and(|at| parts.get(at + 1) != Some(&Part::Prompt)) {
            return Err("`sequence.written` has its `{pictures}` just before its `{}`".into());
        }
        let read = |key: &str| stated.get(key).cloned();
        let sizes = (stated["sizes"].as_array().into_iter().flatten())
            .map(|size| {
                let side = |at: usize| u32::try_from(size[at].as_u64()?).ok().filter(|&n| n > 0);
                Some((side(0)?, side(1)?))
            })
            .collect::<Option<Vec<_>>>()
            .filter(|sizes| !sizes.is_empty())
            .ok_or("`sequence.sizes` lists `[width, height]`s")?;
        let said = |key: &str, e: serde_json::Error| format!("`sequence.{key}`: {e}");
        Ok(Some(Sequence {
            parts,
            unconditional: (stated["unconditional"].as_str())
                .ok_or("`sequence.unconditional` is a token's text")?
                .into(),
            sizes,
            pictures: (read("pictures").map(serde_json::from_value).transpose())
                .map_err(|e| said("pictures", e))?,
            writes: (read("writes").map(serde_json::from_value).transpose())
                .map_err(|e| said("writes", e))?,
        }))
    }

    /// The sizes it draws, `(width, height)`.
    pub fn sizes(&self) -> &[(u32, u32)] {
        &self.sizes
    }

    /// The size a picture asked at `(width, height)` is drawn at, and its
    /// place: the nearest in height over width, the first of two as near.
    pub fn nearest(&self, (width, height): (u32, u32)) -> (usize, (u32, u32)) {
        let ratio = |(w, h): (u32, u32)| f64::from(h) / f64::from(w);
        let off = |size| (ratio(size) - ratio((width, height))).abs();
        let mut best = 0;
        for (at, &size) in self.sizes.iter().enumerate() {
            if off(size) < off(self.sizes[best]) {
                best = at;
            }
        }
        (best, self.sizes[best])
    }

    /// The tokens a picture of the size at `size` is drawn after: an
    /// unconditional's are as many as its prompt's.
    pub fn tokens(
        &self,
        size: usize,
        words: Words<'_>,
        encode: impl Fn(&Pieces) -> std::result::Result<Vec<u32>, String>,
    ) -> std::result::Result<Vec<u32>, String> {
        self.laid(&self.parts, size, words, encode)
    }

    /// The tokens before the request's prompt, and those before what the
    /// model writes, or before its answer where it writes nothing.
    pub fn before(
        &self,
        words: Words<'_>,
        encode: impl Fn(&Pieces) -> std::result::Result<Vec<u32>, String>,
    ) -> std::result::Result<[Vec<u32>; 2], String> {
        let at = |end: Part| self.parts.iter().position(|part| *part == end);
        let to = |end: usize| self.laid(&self.parts[..end], 0, words, &encode);
        let prompt = at(Part::Prompt).unwrap_or(0);
        let writes = at(Part::Writes).unwrap_or(self.answers());
        Ok([to(prompt)?, to(writes)?])
    }

    /// The tokens after what the model writes, for a picture of the size at
    /// `size`: the last is the size's own.
    pub fn answer(
        &self,
        size: usize,
        encode: impl Fn(&Pieces) -> std::result::Result<Vec<u32>, String>,
    ) -> std::result::Result<Vec<u32>, String> {
        let words = Words {
            prompt: None,
            beside: "",
            pictures: 0,
            said: &[],
            guided: true,
        };
        self.laid(&self.parts[self.answers()..], size, words, encode)
    }

    /// The part its answer opens at: past all that is the request's.
    fn answers(&self) -> usize {
        let text = |part: &Part| matches!(part, Part::Text(_));
        self.parts
            .iter()
            .rposition(|part| !text(part))
            .map_or(0, |at| at + 1)
    }

    fn laid(
        &self,
        parts: &[Part],
        size: usize,
        words: Words<'_>,
        encode: impl Fn(&Pieces) -> std::result::Result<Vec<u32>, String>,
    ) -> std::result::Result<Vec<u32>, String> {
        let control = |text: &str| {
            let mut pieces = Pieces::new();
            pieces.control(text);
            encode(&pieces)
        };
        let data = |text: &str| {
            let mut pieces = Pieces::new();
            pieces.data(text);
            encode(&pieces)
        };
        let blank = control(&self.unconditional)?;
        let mut tokens = Vec::new();
        for part in parts {
            match (part, words.prompt) {
                (Part::Text(text), _) => {
                    tokens.extend(control(&text.replace("{size}", &size.to_string()))?);
                }
                (Part::Pictures, _) => {
                    tokens.resize(tokens.len() + words.pictures as usize, 0);
                }
                (Part::Prompt, Some(prompt)) => tokens.extend(data(prompt)?),
                (Part::Prompt, None) => {
                    for _ in data(words.beside)? {
                        tokens.extend(&blank);
                    }
                }
                (Part::Writes, _) => {
                    for &(token, mark) in words.said {
                        if mark || words.guided {
                            tokens.push(token);
                        } else {
                            tokens.extend(&blank);
                        }
                    }
                }
            }
        }
        Ok(tokens)
    }
}

/// `pieces` in the tokens of the model's text tokenizer.
pub fn encoded(pieces: &Pieces) -> std::result::Result<Vec<u32>, String> {
    let tok = model::text_tokenizer()?;
    let read = pieces.try_encode(|run| Ok::<_, String>(encode_marked_by(&tok, run)))?;
    Ok(read.tokens)
}

/// Reads `words` on `pipe`, those past the `held` rows a fork of the set it
/// gives holds: the slots they take and the timestep's after them, which each
/// step writes.
pub fn read(
    pipe: &Pipeline,
    words: &[u32],
    held: Option<(&WorkingSet, u32)>,
) -> std::result::Result<Stored, Failed> {
    let (set, from) = match held {
        None => (WorkingSet::new(), 0),
        Some((set, rows)) => (set.fork(pipe)?, rows),
    };
    read_on(pipe, &set, &words[from as usize..])?;
    Ok(Stored {
        set,
        slots: words.len() as u32 + 1,
        position: None,
    })
}

/// Reads `words` after what `set` holds.
pub fn read_on(
    pipe: &Pipeline,
    set: &WorkingSet,
    words: &[u32],
) -> std::result::Result<(), Failed> {
    let reading = model::text_reading()?;
    for cut in prefill_cuts(words.len() as u32, model::max_pass_rows()) {
        let part = &words[cut.start as usize..cut.end as usize];
        let ids: Vec<i32> = part.iter().map(|&id| id as i32).collect();
        let pass = ForwardPass::new();
        pass.switch(0, "reading", &reading)?;
        pass.embed(
            &Channel::from(ids),
            &Channel::from([0u32, part.len() as u32]),
        )?;
        pass.state(&[set], StateGeometry::folding())?;
        pass.epilogue(move || {});
        pass.submit(pipe)?;
    }
    Ok(())
}

/// The refusal of a picture of `drawn` latents whose sequence, `slots` before
/// them, passes the `seat` tokens one holds here (0: unbounded).
pub fn refusal(slots: u32, drawn: u32, seat: u32) -> Option<ApiError> {
    let whole = slots + drawn;
    (seat > 0 && whole > seat).then(|| {
        ApiError::openai(
            format!(
                "this prompt is {slots} tokens and its picture {drawn}, {whole} in all; a \
                 sequence holds at most {seat} here: send a shorter prompt, or serve it with \
                 `[engine] max_context` {whole}"
            ),
            Some("prompt"),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (a word a token: its second letter, or its only one)
    fn letters(pieces: &Pieces) -> std::result::Result<Vec<u32>, String> {
        let read = pieces.try_encode(|run| {
            Ok::<_, String>(
                (run.iter())
                    .flat_map(|(_, text)| text.split(' '))
                    .map(|word| u32::from(word.as_bytes()[word.len().min(2) - 1]))
                    .collect(),
            )
        })?;
        Ok(read.tokens)
    }

    fn ids(text: &str) -> Vec<u32> {
        text.bytes().map(u32::from).collect()
    }

    #[test]
    fn a_prompt_and_its_unconditional_are_as_long() {
        let meta = serde_json::json!({"sequence": {
            "written": ["<s>", "{}", "<at_{size}>"],
            "unconditional": "<none>",
            "sizes": [[2048, 512], [1024, 1024], [512, 2048]],
        }});
        let sequence = Sequence::of(&meta).unwrap().unwrap();
        let (size, drawn) = sequence.nearest((1000, 900));
        assert_eq!((size, drawn), (1, (1024, 1024)));
        let read = |prompt| {
            let words = Words {
                prompt,
                beside: "a red fox",
                pictures: 0,
                said: &[],
                guided: prompt.is_some(),
            };
            sequence.tokens(size, words, letters).unwrap()
        };
        assert_eq!(read(Some("a red fox")), ids("saeoa"));
        assert_eq!(read(None), ids("snnna"));
    }

    /// An unconditional keeps its pictures and the marks of what was written.
    #[test]
    fn what_a_model_writes_stands_between_its_prompt_and_its_picture() {
        let meta = serde_json::json!({"sequence": {
            "written": ["<s>", "{pictures}", "{}", "<u>", "{writes}", "<w> <{size}>"],
            "unconditional": "<none>",
            "sizes": [[1024, 1024], [512, 2048]],
            "writes": {"open": "<t>", "turns": [["</t>", "<r>"]], "close": "</r>",
                       "max_tokens": 8, "temperature": 0.6, "top_p": 0.95, "top_k": 4},
        }});
        let sequence = Sequence::of(&meta).unwrap().unwrap();
        let said = [('t', true), ('x', false), ('y', false), ('r', true)];
        let said = said.map(|(c, mark)| (u32::from(c), mark));
        let words = |guided: bool| Words {
            prompt: guided.then_some("a red"),
            beside: "a red",
            pictures: 2,
            said: &said,
            guided,
        };
        let all = |guided| sequence.tokens(1, words(guided), letters).unwrap();
        assert_eq!(all(true), ids("s\0\0aeutxyrw1"));
        assert_eq!(all(false), ids("s\0\0nnutnnrw1"));
        let before = sequence.before(words(true), letters).unwrap();
        assert_eq!(before, [ids("s\0\0"), ids("s\0\0aeu")]);
        assert_eq!(sequence.answer(0, letters).unwrap(), ids("w0"));
    }

    #[test]
    fn a_release_s_own_text_stands_before_the_prompt_by_its_name() {
        let of = |name: &str| {
            Sequence::of(&serde_json::json!({"sequence": {
                "written": ["<s>", name, "{}"], "unconditional": "<none>", "sizes": [[1, 1]],
            }}))
        };
        let why = of("{says}").err().expect("refused");
        assert!(why.contains("`{says}`"), "{why}");
        let name = "{hunyuan_image3_instruct}";
        let model = include_str!("../../../models/hunyuan3_image.poem");
        assert!(model.contains(name), "its model names another");
        let words = Words {
            prompt: Some("a fox"),
            beside: "a fox",
            pictures: 0,
            said: &[],
            guided: true,
        };
        let bytes = |pieces: &Pieces| {
            let read = pieces.try_encode(|run| {
                Ok::<_, String>(run.iter().flat_map(|(_, text)| ids(text)).collect())
            })?;
            Ok(read.tokens)
        };
        let [before, _] = of(name).unwrap().unwrap().before(words, bytes).unwrap();
        let text = String::from_utf8(before.iter().map(|&b| b as u8).collect()).unwrap();
        let (opens, closes) = ("<s>You are an advanced multimodal model", "of appearance.");
        assert!(text.starts_with(opens) && text.ends_with(closes), "{text}");
        assert_eq!(text.len(), 3 + 5673);
    }
}
