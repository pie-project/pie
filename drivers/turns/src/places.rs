//! Places: a program that reads a box's or a point's place off its hidden
//! row publishes `places` in its meta ([`Meta`]), and a request asks for
//! them by a task's template at the start of its last user message: the
//! task's opening, as the meta's tokens spell it, and the object's text.
//! Anywhere else, a template is text like any other. The task is read off
//! that message and its picture alone, the conversation before it unread,
//! and greedily. What the chat's template cannot hold is refused first.
//!
//! The prompt is the picture's run and the task's tokens, the object's text
//! after a space and the meta's close, prefilled under the `places =
//! spatial` reading. While the last token read is not the turn's end, fewer
//! than the meta's `most` places are read and the request's `max_tokens`
//! holds another whole place: the hidden row's coordinate is read as `x`,
//! written back on a row of the coordinate's token, read as `y`, written
//! back; a task the meta says is sized reads a size and writes it back on a
//! row of the size's token; one more row's logits give the next token. The
//! answer is the picture's places in its own pixels, as JSON: `{"bboxes":
//! [[x0, y0, x1, y1], ...], "labels": [...]}` (a box centred on its
//! coordinate), or `{"points": [[x, y], ...], "labels": [...]}`; one cut
//! short of its end finishes `length`.

use compat::{ChatProtocol, ChatRequest, Finish, Finished, Host, Role};
use inferlet::eta::prelude::*;
use inferlet::pieces::{Pieces, encode_marked};
use inferlet::{media, model};
use serde_json::{Value, json};

use crate::template::Template;

/// The switch a place's rows are read under, and its reading.
const SWITCH: (&str, &str) = ("places", "spatial");

/// What the program publishes of its places (its meta's `places`).
#[derive(Clone, Debug, PartialEq)]
pub struct Meta {
    /// Each task's name and the tokens its prompt opens on.
    pub tasks: Vec<(String, Vec<u32>)>,
    /// The tokens a task's prompt closes on.
    pub close: Vec<u32>,
    /// The tasks that read a box's size beside its centre.
    pub sized: Vec<String>,
    pub coord_token: u32,
    pub size_token: u32,
    /// A coordinate's bins: bin `b` is `b / coord_bins`.
    pub coord_bins: u32,
    /// A size's bins: bin `b` is `2^(lo + b / size_steps · (hi - lo))`.
    pub size_steps: u32,
    pub size_log2: (f64, f64),
    /// The most places a task reads.
    pub most: usize,
}

impl Meta {
    /// The `places` the program's meta states; `None` where it states none.
    ///
    /// # Errors
    ///
    /// A `places` that is not as a program states one.
    pub fn of(meta: &Value) -> std::result::Result<Option<Meta>, String> {
        let Some(p) = meta.get("places") else {
            return Ok(None);
        };
        let bad = |what: &str| format!("the model's meta `places` states no {what}");
        let ids = |v: &Value| -> Option<Vec<u32>> {
            v.as_array()?
                .iter()
                .map(|t| t.as_u64().and_then(|t| u32::try_from(t).ok()))
                .collect()
        };
        let num = |key: &str| {
            p.get(key)
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| bad(&format!("`{key}`")))
        };
        let tasks = p
            .get("tasks")
            .and_then(Value::as_object)
            .ok_or_else(|| bad("`tasks`"))?
            .iter()
            .map(|(name, opening)| {
                ids(opening)
                    .filter(|o| !o.is_empty())
                    .map(|o| (name.clone(), o))
                    .ok_or_else(|| bad(&format!("opening of the task `{name}`")))
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if tasks.is_empty() {
            return Err(bad("task"));
        }
        let sized = p
            .get("sized")
            .and_then(Value::as_array)
            .ok_or_else(|| bad("`sized`"))?
            .iter()
            .map(|t| {
                t.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| bad("`sized` name"))
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let log2 = p
            .get("size_log2")
            .and_then(Value::as_array)
            .and_then(|l| Some((l.first()?.as_f64()?, l.get(1)?.as_f64()?)))
            .ok_or_else(|| bad("`size_log2` pair"))?;
        Ok(Some(Meta {
            tasks,
            close: p.get("close").and_then(ids).ok_or_else(|| bad("`close`"))?,
            sized,
            coord_token: num("coord_token")?,
            size_token: num("size_token")?,
            coord_bins: num("coord_bins")?,
            size_steps: num("size_steps")?,
            size_log2: log2,
            most: num("most")? as usize,
        }))
    }

    /// The coordinate bin `bin` stands for.
    #[must_use]
    pub fn coordinate(&self, bin: u32) -> f32 {
        bin as f32 / self.coord_bins as f32
    }

    /// The size bin `bin` stands for.
    #[must_use]
    pub fn size(&self, bin: u32) -> f32 {
        let (lo, hi) = (self.size_log2.0 as f32, self.size_log2.1 as f32);
        2f32.powf(bin as f32 / self.size_steps as f32 * (hi - lo) + lo)
    }
}

/// A task a request asks: its name, whether it reads a size, its opening's
/// tokens and its object's text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Task {
    pub name: String,
    pub sized: bool,
    pub opening: Vec<u32>,
    pub object: String,
}

/// The task `text` (a last user message's) asks, each task's opening spelled
/// by `spell`: `None` where it opens on none, a question. A text opening on
/// what every task's opening opens on but on no whole one, or a task's with
/// no object after it, is refused, naming the forms.
///
/// # Errors
///
/// As above.
pub fn asked(
    meta: &Meta,
    text: &str,
    spell: impl Fn(&[u32]) -> String,
) -> std::result::Result<Option<Task>, String> {
    let spelled: Vec<(String, String, &Vec<u32>)> = (meta.tasks.iter())
        .map(|(name, ids)| (name.clone(), spell(ids), ids))
        .collect();
    let forms = || {
        let mut forms: Vec<String> = (spelled.iter())
            .map(|(_, opening, _)| format!("`{opening} <object>`"))
            .collect();
        forms.push("a question as it is".into());
        forms.join(", ")
    };
    let text = text.trim_start();
    if let Some((name, opening, ids)) = spelled
        .iter()
        .find(|(_, o, _)| text.starts_with(o.as_str()))
    {
        let object = text[opening.len()..].trim();
        if object.is_empty() {
            return Err(format!("`{opening}` names no object: ask {}", forms()));
        }
        return Ok(Some(Task {
            name: name.clone(),
            sized: meta.sized.contains(name),
            opening: (*ids).clone(),
            object: object.to_string(),
        }));
    }
    let first = spell(&meta.tasks[0].1[..1]);
    let shared = meta
        .tasks
        .iter()
        .all(|(_, ids)| ids[0] == meta.tasks[0].1[0]);
    if shared && !first.is_empty() && text.starts_with(&first) {
        return Err(format!("no task of this model opens so: ask {}", forms()));
    }
    Ok(None)
}

/// A place read, as fractions of the picture: a box's centre and size, or
/// a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    pub x: f32,
    pub y: f32,
    pub size: Option<(f32, f32)>,
}

/// The places on a picture `width` by `height` pixels, each labelled
/// `label`, as the answer's JSON.
#[must_use]
pub fn answer(places: &[Place], sized: bool, label: &str, width: u32, height: u32) -> Value {
    let (w, h) = (f64::from(width), f64::from(height));
    let labels: Vec<&str> = places.iter().map(|_| label).collect();
    if sized {
        let boxes: Vec<Value> = (places.iter())
            .map(|p| {
                let (bw, bh) = p.size.unwrap_or_default();
                let (x, y, bw, bh) = (f64::from(p.x), f64::from(p.y), f64::from(bw), f64::from(bh));
                json!([
                    (x - bw / 2.0) * w,
                    (y - bh / 2.0) * h,
                    (x + bw / 2.0) * w,
                    (y + bh / 2.0) * h
                ])
            })
            .collect();
        json!({"bboxes": boxes, "labels": labels})
    } else {
        let points: Vec<Value> = (places.iter())
            .map(|p| json!([f64::from(p.x) * w, f64::from(p.y) * h]))
            .collect();
        json!({"points": points, "labels": labels})
    }
}

/// The index of the largest of `row`, the first of equals (torch's argmax).
#[must_use]
pub fn argmax(row: &[f32]) -> u32 {
    let mut at = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[at] {
            at = i;
        }
    }
    at as u32
}

/// The places the bound program publishes; `None` where it publishes none.
///
/// # Errors
///
/// A `places` misread.
pub fn stated() -> std::result::Result<Option<Meta>, String> {
    Meta::of(&model::meta_value()?)
}

/// The task the request's last user message asks of `meta`'s: `None` for
/// a question, served as a chat.
///
/// # Errors
///
/// The message's template refused ([`asked`]).
pub fn task_of(meta: &Meta, req: &ChatRequest) -> std::result::Result<Option<Task>, String> {
    let Some(last) = req.messages.iter().rev().find(|m| m.role == Role::User) else {
        return Ok(None);
    };
    let spell =
        |ids: &[u32]| String::from_utf8_lossy(&model::token_bytes(ids).concat()).into_owned();
    asked(meta, &last.content, spell)
}

/// `task` answered over the picture of the request's last user message.
pub async fn serve(
    protocol: &ChatProtocol,
    req: &mut ChatRequest,
    template: &Template,
    stops: &[u32],
    host: Host,
    meta: &Meta,
    task: &Task,
) -> inferlet::Response {
    if let Some(why) = unread(req, task) {
        return protocol.invalid(why).into();
    }
    // The program publishes its places whether or not its weights hold them.
    if model::lane_of(&[SWITCH]).is_err() {
        return protocol
            .unservable(format!(
                "this model's weights hold no region model, so it reads no `{}`: import its \
                 release again to ask for places; questions are answered as they are",
                task.name
            ))
            .into();
    }
    if let Err(why) = compat::fetch::media(req).await {
        return protocol.invalid(why).into();
    }
    let said = match prompt(req, template, meta, task) {
        Ok(prompt) => read(meta, task, stops, req.max_tokens, prompt)
            .await
            .map_err(|why| protocol.server(why)),
        Err(why) => Err(protocol.invalid(why)),
    };
    let said = match said {
        Ok(said) => said,
        Err(error) => return error.into(),
    };
    let mut done = Finished::new(said.finish, said.content);
    done.prompt_tokens = said.prompt_tokens;
    done.completion_tokens = said.rows;
    // A stream is answered whole: the places are read at the end.
    compat::turn::whole(protocol, req, &host, &[done])
}

/// What a request states that a task's places cannot answer, by name.
fn unread(req: &ChatRequest, task: &Task) -> Option<String> {
    let name = &task.name;
    if (req.messages.iter()).any(|m| !m.clips.is_empty() || !m.videos.is_empty()) {
        return Some(format!("`{name}` reads one picture, and no audio or video"));
    }
    if req.options.n > 1 {
        return Some(format!(
            "`n` asks for {} answers, and `{name}` reads its places once, greedily",
            req.options.n
        ));
    }
    if req.sampling.logprobs.is_some() || req.sampling.prompt_logprobs.is_some() {
        return Some(format!("`{name}` reads places, which have no `logprobs`"));
    }
    if req.response_format != compat::ResponseFormat::Text {
        return Some(format!(
            "`{name}` answers its places' own JSON, under no `response_format`"
        ));
    }
    None
}

/// A task's prompt, and the picture's own size (width, height).
struct Prompt {
    tokens: Vec<u32>,
    picture: media::Picture,
    at: u32,
    size: (u32, u32),
}

/// The prompt of `task`: the picture's run, opening on the conversation's
/// opening where the model reads it so, then the task's tokens, a space and
/// the object's text, and the close.
fn prompt(
    req: &ChatRequest,
    template: &Template,
    meta: &Meta,
    task: &Task,
) -> std::result::Result<Prompt, String> {
    let missing = || {
        format!(
            "`{}` asks for places on a picture: send one picture in the message",
            task.name
        )
    };
    let last = (req.messages.iter().rev())
        .find(|m| m.role == Role::User)
        .ok_or_else(missing)?;
    let [still] = &last.images[..] else {
        return Err(missing());
    };
    let vision = template
        .vision
        .as_ref()
        .ok_or("this model reads no pictures")?;
    let open = template
        .chat
        .as_ref()
        .map(|c| c.open.as_str())
        .filter(|o| !o.is_empty());
    let mut bare = vision.clone();
    bare.span[2].clear();
    let mut opening = open;
    let mut stills = bare.stills(still, &mut opening)?;
    let (_, (height, width)) = bare.frames(still.bytes()?)?;
    let (span, picture) = match stills.len() {
        1 => stills.remove(0),
        n => return Err(format!("a place's picture is one run, and this one is {n}")),
    };
    let mut pieces = Pieces::new();
    if let Some(open) = opening {
        pieces.control(open);
    }
    pieces
        .span(span)
        .tokens(task.opening.clone())
        .data(&format!(" {}", task.object))
        .tokens(meta.close.clone());
    let encoded = compat::prompt::encoded(&pieces, encode_marked, || None)?;
    Ok(Prompt {
        tokens: encoded.tokens,
        picture,
        at: encoded
            .media
            .first()
            .copied()
            .ok_or("the picture's run is not laid")?,
        size: (width, height),
    })
}

/// What a task read.
struct Said {
    content: String,
    finish: Finish,
    prompt_tokens: usize,
    /// The rows read past the prompt.
    rows: usize,
}

/// One row's reads: its coordinate's and its size's bins and its likeliest
/// token.
struct Row {
    coord: Vec<f32>,
    size: Vec<f32>,
    next: u32,
}

/// A pass over `tokens` (each row's `spatial` pair beside it) appended to
/// `ws`, its last row's reads.
async fn row(
    ws: &WorkingSet,
    pipe: &Pipeline,
    tokens: &[u32],
    spatial: &[f32],
    picture: Option<(&media::Picture, u32)>,
) -> std::result::Result<Row, String> {
    let n = tokens.len() as u32;
    let pass = ForwardPass::new();
    pass.release_on_drop();
    pass.switch(0, SWITCH.0, SWITCH.1)?;
    let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
    pass.embed(&Channel::from(ids), &Channel::from([0u32, n]))?;
    if let Some((picture, at)) = picture {
        pass.media(
            0,
            &[media::At {
                token_offset: at,
                span: picture.span(),
            }],
        )?;
    }
    pass.state(&[ws], StateGeometry::folding())?;
    pass.input(0, "spatial", &Channel::from_shaped([n, 2], spatial))?;
    pass.readout(&Channel::from([n - 1]))?;
    let lane = model::lane_of(&[SWITCH])?;
    let width = |name: &str| {
        (lane.outputs.iter())
            .find(|o| o.name == name)
            .map(|o| o.width)
            .ok_or(format!("the `places` reading writes no `{name}`"))
    };
    let (cw, sw) = (width("coord")?, width("size")?);
    let coord = Channel::new([1, cw], dtype::f32);
    let size = Channel::new([1, sw], dtype::f32);
    let next = Channel::new([1], dtype::i32);
    pass.epilogue(move || {
        coord.put(intrinsics::output_rows(0, "coord", 1));
        size.put(intrinsics::output_rows(0, "size", 1));
        let (_, ids) = top_k(
            reshape(
                intrinsics::output_rows(0, "logits", 1),
                [model::output_vocab_size()],
            ),
            1,
        );
        next.put(cast(&ids, dtype::i32));
    });
    pass.submit(pipe)
        .map_err(|e| format!("a place's pass: {e}"))?;
    Ok(Row {
        coord: coord.take_host().await?,
        size: size.take_host().await?,
        next: next
            .take_host::<Vec<i32>>()
            .await?
            .first()
            .copied()
            .ok_or("a place's pass read no next token")? as u32,
    })
}

/// The places `task` reads off the prompt, until a token of `stops` (the
/// model's turn's ends), each place whole within `max_tokens` rows past the
/// prompt.
async fn read(
    meta: &Meta,
    task: &Task,
    stops: &[u32],
    max_tokens: usize,
    prompt: Prompt,
) -> std::result::Result<Said, String> {
    let ended = |token: u32| stops.contains(&token);
    let n = prompt.tokens.len();
    // A place's rows: its coordinates', and its size's where it reads one.
    let rows_per = 2 + usize::from(task.sized);
    let budget = inferlet::step::answer_room(n)?.min(max_tokens);
    let ws = WorkingSet::new();
    let pipe = Pipeline::new();
    let mut at = row(
        &ws,
        &pipe,
        &prompt.tokens,
        &vec![0.0; 2 * n],
        Some((&prompt.picture, prompt.at)),
    )
    .await?;
    let mut places = Vec::new();
    let mut rows = 0;
    let bins = meta.coord_bins as usize;
    while !ended(at.next) && places.len() < meta.most {
        if rows + rows_per > budget {
            break;
        }
        let x = meta.coordinate(argmax(&at.coord));
        at = row(&ws, &pipe, &[meta.coord_token], &[x, 0.0], None).await?;
        let y = meta.coordinate(argmax(&at.coord));
        at = row(&ws, &pipe, &[meta.coord_token], &[y, 0.0], None).await?;
        rows += 2;
        let size = if task.sized {
            let (w, h) = at.size.split_at(at.size.len().min(bins));
            let size = (meta.size(argmax(w)), meta.size(argmax(h)));
            at = row(&ws, &pipe, &[meta.size_token], &[size.0, size.1], None).await?;
            rows += 1;
            Some(size)
        } else {
            None
        };
        places.push(Place { x, y, size });
    }
    pipe.close();
    let finish = if ended(at.next) {
        Finish::Stop
    } else {
        Finish::Length
    };
    let (width, height) = prompt.size;
    Ok(Said {
        content: answer(&places, task.sized, &task.object, width, height).to_string(),
        finish,
        prompt_tokens: n,
        rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use compat::Message;

    fn meta() -> Meta {
        Meta::of(&json!({"places": {
            "tasks": {"detect": [1, 7235, 476, 2], "point": [1, 2581, 2]},
            "close": [3],
            "sized": ["detect"],
            "coord_token": 5,
            "size_token": 6,
            "coord_bins": 1024,
            "size_steps": 1023,
            "size_log2": [-10.0, 0.0],
            "most": 50,
        }}))
        .unwrap()
        .unwrap()
    }

    fn spell(ids: &[u32]) -> String {
        ids.iter()
            .map(|id| match id {
                1 => "<|md_reserved_0|>",
                2 => "<|md_reserved_1|>",
                7235 => "det",
                476 => "ect",
                2581 => "point",
                _ => "?",
            })
            .collect()
    }

    #[test]
    fn a_task_is_asked_only_at_the_start_of_the_message() {
        let m = meta();
        let detect = asked(
            &m,
            "<|md_reserved_0|>detect<|md_reserved_1|> red car",
            spell,
        )
        .unwrap();
        assert_eq!(
            detect,
            Some(Task {
                name: "detect".into(),
                sized: true,
                opening: vec![1, 7235, 476, 2],
                object: "red car".into(),
            })
        );
        let point = asked(&m, "<|md_reserved_0|>point<|md_reserved_1|>face", spell).unwrap();
        assert_eq!(
            point.map(|t| (t.name, t.sized)),
            Some(("point".into(), false))
        );
        let inside = "what does <|md_reserved_0|>detect<|md_reserved_1|> face mean?";
        assert_eq!(asked(&m, inside, spell).unwrap(), None);
        assert_eq!(asked(&m, "how many cats?", spell).unwrap(), None);
    }

    #[test]
    fn an_unknown_task_or_an_empty_object_names_the_forms() {
        let m = meta();
        for text in [
            "<|md_reserved_0|>count<|md_reserved_1|> cats",
            "<|md_reserved_0|>detect<|md_reserved_1|>  ",
        ] {
            let why = asked(&m, text, spell).unwrap_err();
            for form in [
                "`<|md_reserved_0|>detect<|md_reserved_1|> <object>`",
                "`<|md_reserved_0|>point<|md_reserved_1|> <object>`",
                "a question as it is",
            ] {
                assert!(why.contains(form), "{why}");
            }
        }
    }

    #[test]
    fn a_task_refuses_what_its_places_leave_unread() {
        let task = Task {
            name: "detect".into(),
            sized: true,
            opening: vec![1, 7235, 476, 2],
            object: "cat".into(),
        };
        let plain = ChatRequest::new(vec![Message::text(Role::User, "")]);
        assert_eq!(unread(&plain, &task), None);
        let mut heard = ChatRequest::new(vec![Message::text(Role::User, "")]);
        heard.messages[0].clips.push(b"RIFF".to_vec());
        let why = unread(&heard, &task).unwrap();
        assert!(why.contains("no audio"), "{why}");
        let mut twice = plain;
        twice.options.n = 2;
        let why = unread(&twice, &task).unwrap();
        assert!(why.contains("`n` asks for 2"), "{why}");
    }

    #[test]
    fn a_bin_is_its_release_s_place() {
        let m = meta();
        assert_eq!(m.coordinate(512), 0.5);
        assert_eq!(m.coordinate(1023), 1023.0 / 1024.0);
        assert_eq!(m.size(1023), 1.0);
        assert_eq!(m.size(0), 1.0 / 1024.0);
        assert_eq!(argmax(&[0.0, 2.0, 2.0, 1.0]), 1);
    }

    #[test]
    fn a_box_is_centred_on_its_coordinate_in_the_picture_s_pixels() {
        let p = Place {
            x: 0.5,
            y: 0.25,
            size: Some((0.5, 0.5)),
        };
        assert_eq!(
            answer(&[p], true, "cat", 200, 100),
            json!({"bboxes": [[50.0, 0.0, 150.0, 50.0]], "labels": ["cat"]})
        );
        assert_eq!(
            answer(&[p], false, "cat", 200, 100),
            json!({"points": [[100.0, 25.0]], "labels": ["cat"]})
        );
        assert_eq!(
            answer(&[], true, "cat", 200, 100),
            json!({"bboxes": [], "labels": []})
        );
    }
}
