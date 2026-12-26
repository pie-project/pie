//! An encoder-decoder's two calls: [`encode`] reads an encoder's rows out
//! of a pass the caller builds (a picture's, a clip's, a text's), and
//! [`Seated::decode`] writes over them, the rows seated once
//! ([`Attending::seat`]) as the first rows of the decoder's own sequence:
//! one pass of the stream `memory` appends their keys and values to its kv
//! at slots `0..n`, and every token after (at `n` on) reads them there.

use inferlet::eta::prelude::*;
use inferlet::model;
use std::cell::{Cell, RefCell};

/// `rows` rows, `width` wide, of lane 0's output `output` of `pass`, a pass
/// the caller has bound, submitted on `pipe`: an encoder's rows, row-major.
pub async fn encode(
    pass: ForwardPass,
    output: &'static str,
    rows: u32,
    width: u32,
    pipe: &Pipeline,
) -> std::result::Result<Vec<f32>, String> {
    let out = Channel::new([rows, width], dtype::f32);
    pass.epilogue(move || out.put(intrinsics::output_rows(0, output, rows)));
    pass.submit(pipe)
        .map_err(|e| format!("the `{output}` pass: {e}"))?;
    out.take_host::<Vec<f32>>().await
}

/// The bound model's decoder over memory: its reading, and the input its
/// `memory` stream takes the rows on.
#[derive(Clone, Debug)]
pub struct Attending {
    reading: String,
    input: String,
    width: u32,
    /// The decoder keeps its rows (a kv cache): a fire carries only its new
    /// tokens. A decoder keeping none is fired over every token so far.
    keeps: bool,
    /// The memory's lane binds ids (none it reads) where its class embeds.
    memory_embeds: bool,
    /// The rows its learned position tables hold (the meta's `positions`),
    /// where it reads one: a text's, and a decode's tokens'.
    positions: Option<usize>,
}

impl Attending {
    /// The bound model's, where its reading `reading` has a `memory` stream
    /// that takes rows.
    pub fn of_model(reading: &str) -> std::result::Result<Attending, String> {
        let lane = model::lane_of(&[("reading", reading), ("stream", "memory")])
            .map_err(|why| format!("this model has no memory to decode over: {why}"))?;
        let keeps = model::lane_of(&[("reading", reading), ("stream", "tokens")])
            .map_err(|why| format!("this model has no decoder to write with: {why}"))?
            .state;
        let input = lane
            .inputs
            .iter()
            .find(|&i| i.axis == model::InputAxis::Row)
            .cloned()
            .ok_or("the decoder's memory lane takes no rows")?;
        Ok(Attending {
            reading: reading.to_string(),
            input: input.name,
            width: input.width,
            keeps,
            memory_embeds: lane.embeds,
            positions: model::meta_value()
                .ok()
                .and_then(|meta| meta.get("positions")?.as_u64())
                .map(|rows| rows as usize),
        })
    }

    /// The width of a memory row.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The bound model's decoder, at its reading `decode`.
    pub fn of_decode() -> std::result::Result<Attending, String> {
        Attending::of_model("decode")
    }

    /// The most tokens a decode that opens on `tokens` writes over a memory
    /// of `rows` rows: the memory's pass holds its rows, and the first fire
    /// the tokens it opens on; past them a fire holds its new token alone.
    ///
    /// # Errors
    ///
    /// One fire holds fewer. The refusal leads with the code a chat route
    /// answers as a 400 ([`crate::ApiError`]).
    pub fn room(&self, rows: usize, tokens: usize) -> std::result::Result<usize, String> {
        room(rows, tokens, model::max_pass_rows() as usize, self.keeps)
    }

    /// The most tokens a decode opening on `opening` tokens writes over a
    /// memory of `rows` rows: what the lane's context leaves past the memory
    /// and the opening, and what the learned table leaves past the opening.
    ///
    /// # Errors
    ///
    /// The memory is longer than the table a text is read by, or the memory
    /// and the opening fill the context. The refusal leads with the code a
    /// chat route answers as a 400 ([`crate::ApiError`]).
    pub fn answer_room(&self, rows: usize, opening: usize) -> std::result::Result<usize, String> {
        answer_bound(
            model::max_sequence_tokens() as usize,
            self.positions,
            rows,
            opening,
        )
    }

    /// `rows`, row-major, seated as the memory of a decode of at most
    /// `slots` tokens: the decoder's sequence holds them first. A decoder
    /// keeping no rows (T5's) binds `filler` for the ids of the memory's
    /// lane, which it never reads.
    pub fn seat(
        &self,
        rows: &[f32],
        slots: u32,
        filler: u32,
    ) -> std::result::Result<Seated, String> {
        let count = (rows.len() / self.width as usize) as u32;
        if count == 0 || rows.len() != (count * self.width) as usize {
            return Err(format!(
                "{} values are no whole rows of the decoder's memory, {} wide",
                rows.len(),
                self.width
            ));
        }
        let ws = WorkingSet::new();
        ws.reserve(count + slots)
            .map_err(|e| format!("reserve the decoder's slots: {e}"))?;
        Ok(Seated {
            at: Cell::new(0),
            fired: RefCell::new(Vec::new()),
            attending: self.clone(),
            memory: RefCell::new(Some(Channel::from_shaped([count, self.width], rows))),
            rows: count,
            ws,
            filler,
        })
    }
}

/// What a fire reads out of its last row.
#[derive(Clone, Copy, Debug)]
pub enum Readout {
    /// Its logits, `[vocab]` f32.
    Logits,
    /// Its likeliest next token, `[1]` i32.
    Argmax,
    /// A draw of its next token at `temperature` (Gumbel-max), `[1]` i32,
    /// the `draw`-th of the stream `seed`.
    Draw {
        temperature: f32,
        seed: u32,
        draw: u32,
    },
}

/// How a decode picks each next token.
pub enum Pick<'a> {
    /// The likeliest, on the device.
    Greedy,
    /// A draw at `temperature` (Gumbel-max) on the device, the stream `seed`.
    Draw { temperature: f32, seed: u32 },
    /// The likeliest of the logits, on the host, after `ban` has seen the
    /// tokens so far (the prompt's and the written) and its logits, which
    /// it may change (a token it bans to `-inf`).
    Banned(&'a mut dyn FnMut(&[u32], &mut [f32])),
}

/// A decode over seated memory: the decoder's working set, its memory's
/// rows (held until the memory pass is fired, with the first fire), and the
/// count of tokens it has fired.
pub struct Seated {
    at: Cell<u32>,
    /// Every token fired so far, where the decoder keeps no rows (T5's,
    /// until its decoder holds its memory as the others do).
    fired: RefCell<Vec<u32>>,
    attending: Attending,
    memory: RefCell<Option<Channel>>,
    rows: u32,
    ws: WorkingSet,
    filler: u32,
}

impl Seated {
    /// The tokens the decoder has fired so far.
    pub fn len(&self) -> u32 {
        self.at.get()
    }

    /// Whether it has fired none.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The tokens the decoder writes after `prompt` (fired first, after
    /// what it has fired already), up to the first of `stops` (not among
    /// them) or `max_tokens`, picked by `pick`. `on_token` hears the
    /// written tokens after each.
    pub async fn decode(
        &self,
        prompt: &[u32],
        stops: &[u32],
        max_tokens: usize,
        mut pick: Pick<'_>,
        pipe: &Pipeline,
        on_token: &mut dyn FnMut(&[u32]),
    ) -> std::result::Result<Vec<u32>, String> {
        let mut seen = prompt.to_vec();
        let mut out: Vec<u32> = Vec::new();
        let mut fired = prompt.to_vec();
        for step in 0..max_tokens {
            let draw = step as u32 + 1;
            let token = match &mut pick {
                Pick::Greedy => {
                    self.fire(&fired, Readout::Argmax, pipe)?
                        .take_host::<i32>()
                        .await? as u32
                }
                Pick::Draw { temperature, seed } => {
                    let readout = Readout::Draw {
                        temperature: *temperature,
                        seed: *seed,
                        draw,
                    };
                    self.fire(&fired, readout, pipe)?.take_host::<i32>().await? as u32
                }
                Pick::Banned(ban) => {
                    let mut row: Vec<f32> = self
                        .fire(&fired, Readout::Logits, pipe)?
                        .take_host()
                        .await?;
                    ban(&seen, &mut row);
                    argmax(&row)
                }
            };
            if stops.contains(&token) {
                break;
            }
            out.push(token);
            seen.push(token);
            on_token(&out);
            fired = vec![token];
        }
        Ok(out)
    }

    /// A fire of a decoder keeping no rows (T5's, until its decoder holds
    /// its memory as the others do): every token so far, beside the memory's
    /// lane, one attention group of the two.
    fn fire_whole<R>(
        &self,
        tokens: &[u32],
        pipe: &Pipeline,
        read: impl FnOnce(&ForwardPass) -> R,
    ) -> std::result::Result<R, String> {
        let history = {
            let mut fired = self.fired.borrow_mut();
            fired.extend_from_slice(tokens);
            fired.clone()
        };
        let memory = self.memory.borrow();
        let memory = memory.as_ref().ok_or("the decoder's memory is gone")?;
        let rows = self.rows;
        let pass = ForwardPass::new();
        for (lane, stream) in [(0, "tokens"), (1, "memory")] {
            pass.switch(lane, "reading", &self.attending.reading)?;
            pass.switch(lane, "stream", stream)?;
            pass.group(lane, 0)?;
        }
        let k = history.len() as u32;
        let ids: Vec<i32> = history
            .iter()
            .map(|&t| t as i32)
            .chain(std::iter::repeat_n(self.filler as i32, rows as usize))
            .collect();
        pass.embed(&Channel::from(ids), &Channel::from([0u32, k, k + rows]))?;
        pass.input(1, &self.attending.input, memory)?;
        pass.readout(&Channel::from([k - 1]))?;
        let out = read(&pass);
        pass.submit(pipe)
            .map_err(|e| format!("a decode fire: {e}"))?;
        self.at.set(k);
        Ok(out)
    }

    /// The memory pass: the memory's rows at the decoder's slots `0..n`,
    /// their keys and values appended once to its kv, nothing read out.
    fn fire_memory(&self, memory: &Channel, pipe: &Pipeline) -> std::result::Result<(), String> {
        let n = self.rows;
        let pass = ForwardPass::new();
        pass.switch(0, "reading", &self.attending.reading)?;
        pass.switch(0, "stream", "memory")?;
        // Its rows are its input's: the ids it binds, where its class
        // embeds, are none it reads.
        if self.attending.memory_embeds {
            pass.embed(
                &Channel::from(vec![self.filler as i32; n as usize]),
                &Channel::from([0u32, n]),
            )?;
        }
        pass.input(0, &self.attending.input, memory)?;
        let at = Channel::from_iter(0..n);
        let kv_len = Channel::from([n]);
        pass.state(
            &[&self.ws],
            StateGeometry {
                positions: Some(&at),
                slots: Some(&at),
                kv_len: Some(&kv_len),
                fold: Fold::Count(&kv_len),
                ..StateGeometry::default()
            },
        )?;
        pass.submit(pipe)
            .map_err(|e| format!("the memory pass: {e}"))
    }

    /// One fire of the decoder over `tokens` at its next slots, past the
    /// memory: what `readout` reads of the last token's row.
    pub fn fire(
        &self,
        tokens: &[u32],
        readout: Readout,
        pipe: &Pipeline,
    ) -> std::result::Result<Channel, String> {
        self.fire_with(tokens, pipe, |pass| read_out(pass, readout))
    }

    /// [`Self::fire`], its last token's row read by the stage `read` puts
    /// on the pass: what `read` answers.
    pub fn fire_with<R>(
        &self,
        tokens: &[u32],
        pipe: &Pipeline,
        read: impl FnOnce(&ForwardPass) -> R,
    ) -> std::result::Result<R, String> {
        if tokens.is_empty() {
            return Err("a decode fire of no tokens".to_string());
        }
        if !self.attending.keeps {
            return self.fire_whole(tokens, pipe, read);
        }
        let n = self.rows;
        if let Some(memory) = self.memory.borrow_mut().take() {
            self.fire_memory(&memory, pipe)?;
        }
        let from = self.at.get();
        let k = tokens.len() as u32;
        let to = from + k;
        let pass = ForwardPass::new();
        pass.switch(0, "reading", &self.attending.reading)?;
        pass.switch(0, "stream", "tokens")?;
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        pass.embed(&Channel::from(ids), &Channel::from([0u32, k]))?;
        // Each token reads the tokens from slot `n` on, and the memory to its
        // last row.
        pass.input(
            0,
            "memory_rows",
            &Channel::from_shaped([k, 1], vec![n as i32; k as usize]),
        )?;
        pass.input(
            0,
            "memory_last",
            &Channel::from_shaped([k, 1], vec![n as i32 - 1; k as usize]),
        )?;
        pass.readout(&Channel::from([k - 1]))?;
        // A token's slot, and its position, are past the memory's rows; its
        // program counts its own for a learned table.
        let slots = Channel::from_iter(n + from..n + to);
        let kv_len = Channel::from([n + to]);
        let fold = Channel::from([n + to]);
        pass.state(
            &[&self.ws],
            StateGeometry {
                positions: Some(&slots),
                slots: Some(&slots),
                kv_len: Some(&kv_len),
                fold: Fold::Count(&fold),
                ..StateGeometry::default()
            },
        )?;
        let out = read(&pass);
        pass.submit(pipe)
            .map_err(|e| format!("a decode fire: {e}"))?;
        self.at.set(to);
        Ok(out)
    }
}

/// What `readout` reads of lane 0's last row of `pass`, put in a channel.
fn read_out(pass: &ForwardPass, readout: Readout) -> Channel {
    match readout {
        Readout::Logits => {
            let vocab = model::output_vocab_size();
            let out = Channel::new([vocab], dtype::f32);
            pass.epilogue(move || out.put(reshape(intrinsics::output(0, "logits"), [vocab])));
            out
        }
        Readout::Argmax => {
            let out = Channel::new([1], dtype::i32);
            pass.epilogue(move || {
                out.put(reshape(reduce_argmax(intrinsics::output(0, "logits")), [1]))
            });
            out
        }
        Readout::Draw {
            temperature,
            seed,
            draw,
        } => {
            let out = Channel::new([1], dtype::i32);
            let rng = Channel::from([seed, draw]);
            pass.epilogue(move || {
                let logits = intrinsics::output(0, "logits");
                out.put(reshape(gumbel_max(&logits / temperature, rng.take()), [1]))
            });
            out
        }
    }
}

/// [`Attending::room`] where one fire holds `most` rows and the decoder
/// `keeps` its own or not.
fn room(
    rows: usize,
    tokens: usize,
    most: usize,
    keeps: bool,
) -> std::result::Result<usize, String> {
    if !keeps {
        // Every fire holds the memory beside every token so far; the last
        // token written is fired by none.
        if let Some(left) = most.checked_sub(rows + tokens) {
            return Ok(left + 1);
        }
    } else if rows <= most && tokens <= most {
        return Ok(usize::MAX);
    }
    Err(format!(
        "[context_length_exceeded] the memory is {rows} rows and the decoder opens on \
         {tokens} tokens; one fire of this engine holds {most}"
    ))
}

/// [`Attending::answer_room`] in a context of `context` rows (0: none bounds
/// it) and a learned table of `positions` rows, where one is read.
fn answer_bound(
    context: usize,
    positions: Option<usize>,
    rows: usize,
    opening: usize,
) -> std::result::Result<usize, String> {
    if let Some(most) = positions.filter(|&most| rows > most) {
        return Err(format!(
            "[context_length_exceeded] the text is {rows} tokens, past the {most} this model \
             reads; send fewer tokens"
        ));
    }
    // The last token written is fed by none.
    let in_context =
        match context {
            0 => usize::MAX,
            _ => context.checked_sub(rows + opening).ok_or_else(|| {
                format!(
                    "[context_length_exceeded] the memory is {rows} rows and the decoder opens on \
                 {opening} tokens, past the {context} one sequence holds on this engine"
                )
            })? + 1,
        };
    let in_table = positions.map_or(usize::MAX, |most| most.saturating_sub(opening) + 1);
    Ok(in_context.min(in_table))
}

/// The likeliest of `row`, the first of a tie.
fn argmax(row: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::{answer_bound, room};

    /// BART's context of twice its table (1024), a memory of 600 rows: the
    /// answer stops where the table does, not where the context would; a
    /// text past the table, or a memory that fills the context, is refused.
    #[test]
    fn an_answer_stops_at_the_smaller_of_its_context_and_its_table() {
        assert_eq!(answer_bound(2048, Some(1024), 600, 2), Ok(1023));
        assert_eq!(answer_bound(1500, Some(1024), 600, 2), Ok(899));
        assert_eq!(answer_bound(0, None, 600, 2), Ok(usize::MAX));
        let text = answer_bound(2048, Some(1024), 1025, 2).unwrap_err();
        assert!(
            text.contains("text is 1025 tokens") && text.contains("1024"),
            "{text}"
        );
        let full = answer_bound(600, None, 600, 2).unwrap_err();
        assert!(
            full.starts_with("[context_length_exceeded] the memory is 600 rows"),
            "{full}"
        );
    }

    #[test]
    fn a_memory_past_what_one_fire_holds_is_refused_naming_the_most() {
        assert_eq!(room(1024, 2, 1024, true), Ok(usize::MAX));
        assert_eq!(room(1000, 1, 1024, false), Ok(24));
        let why = room(1025, 2, 1024, true).unwrap_err();
        assert!(why.starts_with("[context_length_exceeded] "), "{why}");
        assert!(
            why.contains("memory is 1025 rows") && why.contains("holds 1024"),
            "{why}"
        );
    }
}
