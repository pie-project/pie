//! The florence driver: Florence-2 over the OpenAI chat API, as the
//! release's processor and generation config run it.
//!
//! A request's last user message carries a picture and a task token
//! (`<OCR>`, `<CAPTION>`, `<OD>`, ...), or a task token and its input, or a
//! prompt of its own ([`task::prompt`]). The picture is stretched to the
//! release's 768 x 768 (bicubic) and read by the `see` reading, the tower:
//! its mean row and its rows lead the prompt (`<s> prompt </s>`) through the
//! `encode` reading, one lane. The encoder's rows are then the memory every
//! `decode` fire reads beside the decoder's own tokens, one attention group
//! of two lanes. The decoder opens on `</s>` with `<s>` forced after
//! it and writes greedily, never repeating a trigram (the release's
//! `no_repeat_ngram_size`), until `</s>`. The answer is the task's, as the
//! processor's `post_process_generation` reads it: a text, or for a
//! detection task `{"bboxes": [[x0, y0, x1, y1], ...], "labels": [...]}`
//! in the picture's own pixels, as JSON.
//!
//! The route's args: `side`, the square a picture is stretched to (768 by
//! default, the release's).

pub mod task;

use compat::vision::{Frame, Vision};
use compat::{ChatRequest, Finish, Finished, Host, Role, emit_json, reply};
use inferlet::eta::prelude::*;
use inferlet::{media, model};

/// The tower's stride: a plane of `side / STRIDE` a side.
const STRIDE: u32 = 32;
/// The release's processor's square.
const SIDE: u32 = 768;

#[inferlet::driver]
async fn serve(
    req: inferlet::Request,
    args: serde_json::Value,
) -> std::result::Result<inferlet::Response, inferlet::Response> {
    let (mut call, florence) = compat::turn::open(&req, &args, true, Florence::load)?;
    let ask = Ask::of(&call.req)
        .map_err(|why| -> inferlet::Response { call.protocol.invalid(why).into() })?;
    let max_tokens = call.req.max_tokens;
    let said = florence
        .answer(&ask, max_tokens)
        .await
        .map_err(|why| -> inferlet::Response { call.protocol.server(why).into() })?;
    let mut done = Finished::new(said.finish, said.content);
    done.prompt_tokens = said.prompt_tokens;
    done.completion_tokens = said.tokens.len();
    done.token_ids = said.tokens;
    let host = Host {
        short_id: call.short_id.clone(),
        created: call.incoming.time,
        model: model::name(),
        prefix_tokens: 0,
    };
    // A stream is answered whole: the answer is the task's, read at the end.
    call.req.stream = false;
    Ok(reply(&emit_json(&call.protocol, &call.req, &host, &[done])))
}

/// What a request asks: its last user message's text and picture.
struct Ask {
    text: String,
    picture: Option<Vec<u8>>,
}

impl Ask {
    fn of(req: &ChatRequest) -> std::result::Result<Ask, String> {
        let last = req
            .messages
            .iter()
            .rev()
            .find(|m| m.role == Role::User)
            .ok_or("Florence-2 answers a user message: this request has none")?;
        if last.images.len() > 1 {
            return Err(format!(
                "Florence-2 reads one picture a task, and this message carries {}",
                last.images.len()
            ));
        }
        Ok(Ask {
            text: last.content.clone(),
            picture: last.images.first().cloned(),
        })
    }
}

/// What the model said: the answer, its tokens and why it stopped.
struct Said {
    content: String,
    tokens: Vec<u32>,
    prompt_tokens: usize,
    finish: Finish,
}

/// The tokens the release's generation runs on, as the model states them.
struct Tokens {
    /// The `eos` role's: the release's `decoder_start_token_id` and its
    /// `eos_token_id`.
    end: u32,
    /// The `bos` role's: the release's `forced_bos_token_id`, the decoder's
    /// first token.
    bos: u32,
    /// `<pad>`: what a still's encoder rows stand in for, the tower's rows
    /// taking their places (the `"still"` input marks them).
    pad: u32,
    /// The first of the processor's added tokens (`<od>`), as the model's
    /// meta states it.
    added_from: u32,
}

impl Tokens {
    /// The model's, refused where it states one of them none.
    fn of_model() -> std::result::Result<Tokens, String> {
        let added_from = inferlet::meta::meta_value()
            .get("added_from")
            .and_then(serde_json::Value::as_u64)
            .and_then(|id| u32::try_from(id).ok())
            .ok_or(
                "this model's meta states no `added_from`, the first id of the tokens \
                 Florence-2's processor adds",
            )?;
        Ok(Tokens {
            end: inferlet::tokenizer::role("eos")?,
            bos: inferlet::tokenizer::role("bos")?,
            pad: inferlet::tokenizer::token_id("<pad>")
                .ok_or("this model's tokenizer has no `<pad>`")?,
            added_from,
        })
    }
}

/// Florence-2's two readings, as the model bound states them.
struct Florence {
    /// The encoder's output width.
    hidden: u32,
    /// The memory a decode fire reads, by the name the model gives it.
    memory: String,
    vocab: u32,
    side: u32,
    tokens: Tokens,
}

impl Florence {
    fn load(args: &serde_json::Value, _time: u64) -> std::result::Result<Florence, String> {
        let encode = model::lane_of(&[("reading", "encode")])
            .map_err(|why| format!("this model has no `encode` reading: {why}"))?;
        let hidden = encode
            .outputs
            .iter()
            .find(|o| o.name == "hidden")
            .ok_or("the `encode` reading writes no `hidden`")?
            .width;
        let memory = model::lane_of(&[("reading", "decode"), ("stream", "memory")])
            .map_err(|why| format!("this model has no memory to decode over: {why}"))?
            .inputs
            .into_iter()
            .find(|i| i.axis == model::InputAxis::Row)
            .ok_or("the decoder's memory lane takes no rows")?;
        if memory.width != hidden {
            return Err(format!(
                "the encoder writes {hidden} wide and the decoder reads {} wide",
                memory.width
            ));
        }
        let seen = model::lane_of(&[("reading", "see")])
            .map_err(|why| format!("this model has no `see` reading: {why}"))?;
        if let Some(o) = seen.outputs.iter().find(|o| o.width != hidden) {
            return Err(format!(
                "the tower writes `{}` {} wide and the encoder reads {hidden}",
                o.name, o.width
            ));
        }
        let side = match args.get("side") {
            None => SIDE,
            Some(v) => v
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .filter(|v| *v > 0 && v % STRIDE == 0)
                .ok_or(format!(
                    "`side` is a count of pixels, a multiple of {STRIDE}"
                ))?,
        };
        Ok(Florence {
            hidden,
            memory: memory.name,
            vocab: model::output_vocab_size(),
            side,
            tokens: Tokens::of_model()?,
        })
    }

    async fn answer(&self, ask: &Ask, max_tokens: usize) -> std::result::Result<Said, String> {
        let Tokens { end, bos, pad, .. } = self.tokens;
        let (prompt, answer) = task::prompt(&ask.text);
        let mut text = model::encode(&prompt);
        if text.first() != Some(&bos) {
            text.insert(0, bos);
        }
        if text.last() != Some(&end) {
            text.push(end);
        }
        let pipe = Pipeline::new();
        let (image, size) = match &ask.picture {
            Some(bytes) => {
                let (frames, size) = self.picture(bytes)?;
                (self.see(&frames, &pipe).await?, size)
            }
            None => (Vec::new(), (0, 0)),
        };
        let run = image.len() / self.hidden as usize;
        let mut tokens = vec![pad; run];
        tokens.extend_from_slice(&text);

        let memory = self.encode(&tokens, &image, &pipe).await?;
        let rows = tokens.len() as u32;
        let memory = Channel::from_shaped([rows, self.hidden], memory.as_slice());

        let ws = WorkingSet::new();
        ws.reserve(max_tokens as u32 + 2)
            .map_err(|e| format!("reserve the decoder's slots: {e}"))?;
        // The memory lane's set: its rows hold slots it never writes.
        let beside = WorkingSet::new();
        beside
            .reserve(rows)
            .map_err(|e| format!("reserve the memory's slots: {e}"))?;
        let mut ids = vec![end, bos];
        let mut logits = self.step(&ids, 0, &memory, rows, [&ws, &beside], &pipe)?;
        let mut finish = Finish::Length;
        while ids.len() - 1 < max_tokens {
            let mut row: Vec<f32> = logits.take_host().await?;
            for t in task::banned(&ids) {
                if let Some(v) = row.get_mut(t as usize) {
                    *v = f32::NEG_INFINITY;
                }
            }
            let next = argmax(&row);
            ids.push(next);
            if next == end {
                finish = Finish::Stop;
                break;
            }
            logits = self.step(
                &[next],
                ids.len() as u32 - 1,
                &memory,
                rows,
                [&ws, &beside],
                &pipe,
            )?;
        }
        pipe.close();

        let written = task::spelled(&ids, self.tokens.added_from, |run| {
            model::decode(run).unwrap_or_default()
        });
        let content = match task::answer(&written, answer, size.0, size.1) {
            serde_json::Value::String(text) => text,
            v => v.to_string(),
        };
        Ok(Said {
            content,
            // What the decoder wrote, its start token not among them.
            tokens: ids[1..].to_vec(),
            prompt_tokens: tokens.len(),
            finish,
        })
    }

    /// The picture of `bytes` stretched to the square (bicubic, as the
    /// release's processor resamples), and its own size (width, height).
    fn picture(&self, bytes: &[u8]) -> std::result::Result<(media::Frames, (u32, u32)), String> {
        let stretched = Vision {
            frame: Frame::Fixed {
                height: self.side,
                width: self.side,
            },
            filter: media::Filter::Bicubic,
            prefix: "",
            pad: "",
            suffix: "",
        };
        let (frames, (height, width)) = stretched.frames(bytes)?;
        Ok((frames, (width, height)))
    }

    /// The tower's rows of the stretched picture `frames`: its mean row,
    /// then its rows in raster order.
    async fn see(
        &self,
        frames: &media::Frames,
        pipe: &Pipeline,
    ) -> std::result::Result<Vec<f32>, String> {
        let pass = ForwardPass::new();
        pass.release_on_drop();
        pass.switch(0, "reading", "see")?;
        // Seeded host-side by `set_frames`: no fire produces it.
        let pixels = Channel::seeded([self.side, self.side, 3], dtype::f32);
        pixels.set_frames(frames)?;
        pass.input(0, "pixels", &pixels)?;
        let (hidden, cells) = (self.hidden, (self.side / STRIDE).pow(2));
        let mean = Channel::new([1, hidden], dtype::f32);
        let rows = Channel::new([cells, hidden], dtype::f32);
        pass.epilogue(move || {
            mean.put(intrinsics::output_rows(0, "mean", 1));
            rows.put(intrinsics::output_rows(0, "image", cells));
        });
        pass.submit(pipe)
            .map_err(|e| format!("the see pass: {e}"))?;
        let mut seen: Vec<f32> = mean.take_host().await?;
        seen.extend(rows.take_host::<Vec<f32>>().await?);
        Ok(seen)
    }

    /// The encoder's rows for `tokens`, the tower's rows `image` standing
    /// in for those at their head.
    async fn encode(
        &self,
        tokens: &[u32],
        image: &[f32],
        pipe: &Pipeline,
    ) -> std::result::Result<Vec<f32>, String> {
        let n = tokens.len() as u32;
        let width = self.hidden as usize;
        let pass = ForwardPass::new();
        pass.release_on_drop();
        pass.switch(0, "reading", "encode")?;
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        pass.embed(&Channel::from(ids), &Channel::from([0u32, n]))?;
        let held = image.len() / width;
        let still: Vec<f32> = (0..n as usize)
            .map(|r| if r < held { 1.0 } else { 0.0 })
            .collect();
        let mut rows = image.to_vec();
        rows.resize(n as usize * width, 0.0);
        pass.input(0, "still", &Channel::from_shaped([n, 1], still.as_slice()))?;
        // The encoder attends its lane's rows as one group.
        pass.group(0, 0)?;
        pass.input(
            0,
            "image",
            &Channel::from_shaped([n, self.hidden], rows.as_slice()),
        )?;
        let out = Channel::new([n, self.hidden], dtype::f32);
        pass.epilogue(move || out.put(intrinsics::output_rows(0, "hidden", n)));
        pass.submit(pipe)
            .map_err(|e| format!("the encode pass: {e}"))?;
        out.take_host::<Vec<f32>>().await
    }

    /// One decode fire over `tokens` at slots `from..`, beside the encoder's
    /// rows `memory`: the last token's logits.
    fn step(
        &self,
        tokens: &[u32],
        from: u32,
        memory: &Channel,
        rows: u32,
        sets: [&WorkingSet; 2],
        pipe: &Pipeline,
    ) -> std::result::Result<Channel, String> {
        let to = from + tokens.len() as u32;
        let pass = ForwardPass::new();
        for (lane, stream) in [(0, "tokens"), (1, "memory")] {
            pass.switch(lane, "reading", "decode")?;
            pass.switch(lane, "stream", stream)?;
            pass.group(lane, 0)?;
        }
        // The memory lane's rows are its input's: the ids it binds are none
        // it reads.
        let k = tokens.len() as u32;
        let ids: Vec<i32> = tokens
            .iter()
            .map(|&t| t as i32)
            .chain(std::iter::repeat_n(self.tokens.pad as i32, rows as usize))
            .collect();
        pass.embed(&Channel::from(ids), &Channel::from([0u32, k, k + rows]))?;
        pass.input(1, &self.memory, memory)?;
        // The token lane's last row: the memory lane reads out nothing.
        pass.readout(&Channel::from([k - 1]))?;
        // The memory lane writes nothing: its rows at its own set's slots
        // from 0.
        let at = Channel::from_iter((from..to).chain(0..rows));
        let kv_len = Channel::from([to, rows]);
        // The decoder's rows fold; the memory lane's stay unfrozen, its slots
        // rewritten every fire.
        let fold = Channel::from([to, 0u32]);
        pass.state(
            &sets,
            StateGeometry {
                positions: Some(&at),
                slots: Some(&at),
                kv_len: Some(&kv_len),
                fold: Fold::Count(&fold),
                ..StateGeometry::default()
            },
        )?;
        let vocab = self.vocab;
        let out = Channel::new([vocab], dtype::f32);
        pass.epilogue(move || out.put(reshape(intrinsics::output(0, "logits"), [vocab])));
        pass.submit(pipe)
            .map_err(|e| format!("a decode fire: {e}"))?;
        Ok(out)
    }
}

/// The likeliest token of `row`, the first of a tie.
fn argmax(row: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best as u32
}
