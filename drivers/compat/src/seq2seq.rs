//! An encoder-decoder's two calls: [`encode`] reads an encoder's rows out
//! of a pass the caller builds (a picture's, a clip's, a text's), and
//! [`Seated::decode`] writes over them, the rows seated once
//! ([`Attending::seat`]) as the memory every fire of the decoder reads
//! beside its own tokens (the stream `memory`, one attention group of two
//! lanes), as the model states it.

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
            .into_iter()
            .find(|i| i.axis == model::InputAxis::Row)
            .ok_or("the decoder's memory lane takes no rows")?;
        Ok(Attending {
            reading: reading.to_string(),
            input: input.name,
            width: input.width,
            keeps,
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
    /// of `rows` rows: each fire holds the whole memory beside its tokens,
    /// every token so far where the decoder keeps no rows.
    ///
    /// # Errors
    ///
    /// One fire holds fewer. The refusal leads with the code a chat route
    /// answers as a 400 ([`crate::ApiError`]).
    pub fn room(&self, rows: usize, tokens: usize) -> std::result::Result<usize, String> {
        room(rows, tokens, model::max_pass_rows() as usize, self.keeps)
    }

    /// `rows`, row-major, seated as the memory of a decode of at most
    /// `slots` tokens. The memory lane binds `filler` for ids it never reads.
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
        ws.reserve(slots)
            .map_err(|e| format!("reserve the decoder's slots: {e}"))?;
        // The memory lane's set: its rows hold slots it never writes.
        let beside = WorkingSet::new();
        beside
            .reserve(count)
            .map_err(|e| format!("reserve the memory's slots: {e}"))?;
        Ok(Seated {
            at: Cell::new(0),
            fired: RefCell::new(Vec::new()),
            attending: self.clone(),
            memory: Channel::from_shaped([count, self.width], rows),
            rows: count,
            ws,
            beside,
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

/// A decode over seated memory: the decoder's working set and the memory's,
/// and the slot its next token takes.
pub struct Seated {
    at: Cell<u32>,
    /// Every token fired so far, where the decoder keeps no rows of them.
    fired: RefCell<Vec<u32>>,
    attending: Attending,
    memory: Channel,
    rows: u32,
    ws: WorkingSet,
    beside: WorkingSet,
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

    /// One fire of the decoder over `tokens` at its next slots, beside the
    /// memory: what `readout` reads of the last token's row.
    pub fn fire(
        &self,
        tokens: &[u32],
        readout: Readout,
        pipe: &Pipeline,
    ) -> std::result::Result<Channel, String> {
        if tokens.is_empty() {
            return Err("a decode fire of no tokens".to_string());
        }
        // A decoder keeping no rows reads every token so far, from slot 0.
        let history;
        let (tokens, from) = if self.attending.keeps {
            (tokens, self.at.get())
        } else {
            let mut fired = self.fired.borrow_mut();
            fired.extend_from_slice(tokens);
            history = fired.clone();
            (history.as_slice(), 0)
        };
        let rows = self.rows;
        let pass = ForwardPass::new();
        for (lane, stream) in [(0, "tokens"), (1, "memory")] {
            pass.switch(lane, "reading", &self.attending.reading)?;
            pass.switch(lane, "stream", stream)?;
            pass.group(lane, 0)?;
        }
        // The memory lane's rows are its input's: the ids it binds are none
        // it reads.
        let k = tokens.len() as u32;
        let ids: Vec<i32> = tokens
            .iter()
            .map(|&t| t as i32)
            .chain(std::iter::repeat_n(self.filler as i32, rows as usize))
            .collect();
        pass.embed(&Channel::from(ids), &Channel::from([0u32, k, k + rows]))?;
        pass.input(1, &self.attending.input, &self.memory)?;
        // The token lane's last row: the memory lane reads out nothing.
        pass.readout(&Channel::from([k - 1]))?;
        // The memory lane writes nothing: its rows at its own set's slots
        // from 0.
        let to = from + k;
        let at = Channel::from_iter((from..to).chain(0..rows));
        let kv_len = Channel::from([to, rows]);
        // The decoder's rows fold; the memory lane's stay unfrozen, its slots
        // rewritten every fire.
        let fold = Channel::from([to, 0u32]);
        if self.attending.keeps {
            pass.state(
                &[&self.ws, &self.beside],
                StateGeometry {
                    positions: Some(&at),
                    slots: Some(&at),
                    kv_len: Some(&kv_len),
                    fold: Fold::Count(&fold),
                    ..StateGeometry::default()
                },
            )?;
        }
        let out = match readout {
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
        };
        pass.submit(pipe)
            .map_err(|e| format!("a decode fire: {e}"))?;
        self.at.set(to);
        Ok(out)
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
    if let Some(left) = most.checked_sub(rows + tokens) {
        // The last token written is fired by none.
        return Ok(if keeps { usize::MAX } else { left + 1 });
    }
    Err(format!(
        "[context_length_exceeded] the prompt is {rows} tokens, past the {} one fire of this \
         engine holds beside the {tokens} the decoder opens on; send fewer tokens",
        most.saturating_sub(tokens)
    ))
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
    use super::room;

    #[test]
    fn a_memory_past_what_one_fire_holds_is_refused_naming_the_most() {
        assert_eq!(room(1024, 2, 1026, true), Ok(usize::MAX));
        assert_eq!(room(1000, 1, 1024, false), Ok(24));
        let why = room(1023, 2, 1024, true).unwrap_err();
        assert!(why.starts_with("[context_length_exceeded] "), "{why}");
        assert!(
            why.contains("1023") && why.contains("past the 1022"),
            "{why}"
        );
    }
}
