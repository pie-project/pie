//! A frame's codes drawn on the device, one after another: each pass of the
//! small transformer draws a book's code off its logits and feeds it to the
//! next, the last to the body's next row. So the host waits for no code of a
//! frame before the last of its passes is sent.
//!
//! The draw is [`CodeSampling::draw`]'s, cut by the same numbers, so a seed
//! says the same as it would there.

use crate::kv::Kv;
use crate::sample::{CodeSampling, Rng};
use inferlet::eta::prelude::*;
use inferlet::lane::Lane;

/// The code drawn off the `n` `logits` as [`CodeSampling::draw`] draws it:
/// `said` is 1 at each code penalized, `unit` the draw in [0, 1).
pub fn draw(
    logits: &Tensor,
    n: u32,
    by: CodeSampling,
    said: Option<&Tensor>,
    unit: &Tensor,
) -> Tensor {
    let logits = match said {
        Some(said) if by.repetition_penalty != 1.0 => select(
            gt(said, 0.5f32),
            select(
                lt(logits, 0.0f32),
                logits * by.repetition_penalty,
                logits / by.repetition_penalty,
            ),
            logits,
        ),
        _ => logits * 1.0f32,
    };
    if by.temperature == 0.0 {
        return reshape(reduce_argmax(&logits), [1]);
    }
    let k = match by.top_k as u32 {
        k if (1..n).contains(&k) => k,
        _ => n,
    };
    // The last code first, so that of codes as likely as each other the later
    // is ahead (a sort keeps the earlier).
    let turned = broadcast(n - 1, [n]) - iota(n);
    let row = gather(&logits, &turned);
    let (top, at) = top_k(&row, k);
    let rank = |of: &Tensor, at: u32| gather(of, broadcast(at, [1]));
    let least = rank(&top, k - 1);
    let mut mass = exp((&top - broadcast(rank(&top, 0), [k])) / by.temperature);
    if by.min_p > 0.0 {
        mass = select(lt(&mass, by.min_p), 0.0f32, &mass);
    }
    // The codes likelier than the last kept, and all as likely as it: of
    // coarse logits these may be many times `top_k`.
    let each = rank(&mass, k - 1);
    let mut likelier = select(gt(&top, broadcast(&least, [k])), &mass, 0.0f32);
    let tied = select(
        eq(&row, broadcast(&least, [n])),
        1.0f32,
        broadcast(0.0f32, [n]),
    );
    let mut ties = &tied * broadcast(&each, [n]);
    if by.top_p < 1.0 {
        // The likeliest that hold `top_p` of the mass: those before a code
        // hold less.
        let before = reshape(reduce_sum(&likelier), [1]);
        // (codes all as likely may meet the cut exactly: one there is kept
        // where the f32 of `top_p` lies past the number written, beyond what
        // these sums round by)
        let past = f64::from(by.top_p) >= (f64::from(by.top_p) * 1e6).round() / 1e6;
        let edge = if past { 1.0 + 1e-6 } else { 1.0 - 1e-6 };
        let held = (&before + reshape(reduce_sum(&tied), [1]) * &each) * (by.top_p * edge);
        let ahead = cumsum(&likelier) - &likelier;
        likelier = select(lt(&ahead, broadcast(&held, [k])), &likelier, 0.0f32);
        let ahead = broadcast(&before, [n]) + (cumsum(&tied) - &tied) * broadcast(&each, [n]);
        ties = select(lt(&ahead, broadcast(&held, [n])), &ties, 0.0f32);
    }
    // The cut falls among the codes in their own order.
    let code = broadcast(n - 1, [k]) - &at;
    let all = scatter_set(broadcast(0.0f32, [n]), &code, &likelier) + gather(&ties, &turned);
    let upto = cumsum(&all);
    let cut = gather(&upto, broadcast(n - 1, [1])) * unit;
    let past = gt(&upto, broadcast(&cut, [n]));
    reshape(
        reduce_argmax(select(past, 1.0f32, broadcast(0.0f32, [n]))),
        [1],
    )
}

/// The codes said that a draw penalizes, held on the device: a frame's own,
/// which the body's next pass hands to the next frame's (few passes may share
/// a channel).
#[derive(Clone, Copy)]
enum Past {
    Nothing,
    /// Each book's of the last `window` frames, a ring of them a book.
    Window {
        codes: Channel,
        window: u32,
    },
    /// Every code each book said, 1 at each.
    All(Channel),
}

/// How a model draws a frame's books, as [`crate::framed`]'s meta states it.
#[derive(Clone, Copy)]
pub struct Books {
    pub books: u32,
    /// A book's rows of the code table, its codes the first `codes`.
    pub stride: u32,
    pub codes: u32,
    /// The row that reads the body's hidden, and the one after it that opens
    /// a frame, where one does.
    pub seed: u32,
    pub start: Option<u32>,
    /// What tells of speech's end: a draw off the first row (1 ends it), or
    /// a code of the first book.
    pub gate: Option<CodeSampling>,
    pub end: Option<u32>,
    pub by: CodeSampling,
}

/// The drawing of a request's frames.
pub struct Drawing<'a> {
    of: Books,
    lane: &'a Lane,
    /// The width of a row's seed.
    width: u32,
    past: Past,
    /// What the history starts as, which the first body pass hands on.
    before: Option<Channel>,
}

/// What the body's next row reads of a frame: its codes as rows of the code
/// table, to sum and for the codes said.
#[derive(Clone, Copy)]
pub struct Handed {
    pub rows: Channel,
    said: Channel,
    past: Past,
}

/// A frame on its way.
pub struct Frame {
    /// The body's hidden, which its first row reads.
    hidden: Channel,
    pub handed: Handed,
    gate: Option<Channel>,
    /// Its first book's code, and the later books'.
    first: Channel,
    later: Channel,
    /// The cache its passes write, held until they land.
    kv: Kv,
}

/// A pass and how many times it runs.
pub type Runs = Vec<(ForwardPass, usize)>;

impl Past {
    /// The history of `frames`, and what it starts as.
    fn of(of: Books, frames: &[u32]) -> (Past, Option<Channel>) {
        let (books, by) = (of.books as usize, of.by);
        if by.repetition_penalty == 1.0 {
            return (Past::Nothing, None);
        }
        let rows = frames.chunks_exact(books);
        if by.repetition_window == 0 {
            let mut marks = vec![0f32; books * of.stride as usize];
            for row in rows {
                for (book, &code) in row.iter().enumerate() {
                    marks[book * of.stride as usize + code as usize] = 1.0;
                }
            }
            let held = Channel::new([marks.len() as u32], dtype::f32).queued();
            return (Past::All(held), Some(Channel::from(marks)));
        }
        let window = by.repetition_window;
        // (the last row of a book is no code it draws)
        let mut ring = vec![of.stride - 1; books * window];
        for (at, row) in rows.enumerate() {
            for (book, &code) in row.iter().enumerate() {
                ring[book * window + at % window] = code;
            }
        }
        let past = Past::Window {
            codes: Channel::new([ring.len() as u32], dtype::u32).queued(),
            window: window as u32,
        };
        (past, Some(Channel::from(ring)))
    }

    /// As it is held, for another frame.
    fn anew(self) -> Past {
        let like = |held: Channel| Channel::new(held.shape(), held.dtype()).queued();
        match self {
            Past::Nothing => Past::Nothing,
            Past::Window { codes, window } => Past::Window {
                codes: like(codes),
                window,
            },
            Past::All(marks) => Past::All(like(marks)),
        }
    }

    /// `before`, what it starts as.
    fn starts(self, before: &Tensor) {
        match self {
            Past::Nothing => {}
            Past::Window { codes, .. } => {
                codes.put(before);
            }
            Past::All(marks) => {
                marks.put(before);
            }
        }
    }

    /// 1 at each of `book`'s codes that is penalized.
    fn marks(self, book: &Tensor, stride: u32) -> Option<Tensor> {
        match self {
            Past::Nothing => None,
            Past::Window { codes, window } => {
                let held = codes.take();
                let own = gather(&held, iota(window) + broadcast(book * window, [window]));
                codes.put(&held);
                Some(scatter_set(
                    broadcast(0.0f32, [stride]),
                    &own,
                    broadcast(1.0f32, [window]),
                ))
            }
            Past::All(marks) => {
                let held = marks.take();
                let own = gather(&held, iota(stride) + broadcast(book * stride, [stride]));
                marks.put(&held);
                Some(own)
            }
        }
    }

    /// This and frame `at`'s `rows` of the code table, as `next` starts.
    fn say(self, rows: &Tensor, at: u32, of: Books, next: Past) {
        match self {
            Past::Nothing => {}
            Past::Window { codes, window } => {
                let books = iota(of.books);
                let said = cast(rows, dtype::u32) - &books * of.stride;
                let held = codes.take();
                next.starts(&scatter_set(&held, &books * window + at % window, &said));
            }
            Past::All(marks) => {
                let held = marks.take();
                next.starts(&scatter_set(
                    &held,
                    cast(rows, dtype::u32),
                    broadcast(1.0f32, [of.books]),
                ));
            }
        }
    }
}

impl<'a> Drawing<'a> {
    /// The drawing of what follows `frames`, the codes said before.
    ///
    /// # Errors
    ///
    /// A reading that takes no seed.
    pub fn new(of: Books, lane: &'a Lane, frames: &[u32]) -> Result<Drawing<'a>> {
        let width = lane.input("seed")?.width;
        let (past, before) = Past::of(of, frames);
        Ok(Drawing {
            of,
            lane,
            width,
            past,
            before,
        })
    }

    /// The end of a body's `pass`: its last row's hidden to `next`, and
    /// where it read a frame (`read`, the frame's place), that frame said; the
    /// first, which read none, starts the history.
    pub fn after(&self, pass: &ForwardPass, next: &Frame, read: Option<(Handed, u32)>) {
        let (of, width, hidden, past) = (self.of, self.width, next.hidden, next.handed.past);
        let before = self.before.filter(|_| read.is_none());
        pass.epilogue(move || {
            hidden.put(reshape(intrinsics::output(0, "hidden"), [1, width]));
            if let Some(before) = before {
                past.starts(&before.take());
            }
            if let Some((frame, at)) = read {
                frame.past.say(&frame.said.take(), at, of, past);
            }
        });
    }

    /// A frame's passes in order, each with how many times it runs, drawn by
    /// `rng`'s next numbers; the gate ends speech only where that is `floor`
    /// as likely as going on.
    ///
    /// # Errors
    ///
    /// A pass the runtime does not build.
    pub fn frame(&self, floor: f32, rng: &mut Rng) -> Result<(Frame, Runs)> {
        let (mut of, past) = (self.of, self.past.anew());
        if let Some(gate) = &mut of.gate {
            gate.min_p = gate.min_p.max(floor);
        }
        let (books, stride) = (of.books, of.stride);
        let logits = self.lane.width("logits")?;
        let gated = u32::from(of.gate.is_some());
        // (below 1 as f32 holds it)
        let units: Vec<f32> = (0..books + gated)
            .map(|_| (rng.unit() as f32).min(1.0 - f32::EPSILON))
            .collect();
        // (a channel the host fills is one pass's: the first hands it on)
        let numbers = Channel::from(units);
        let units = Channel::new([books + gated], dtype::f32).queued();
        let frame = Frame {
            hidden: Channel::new([1, self.width], dtype::f32).queued(),
            handed: Handed {
                rows: Channel::new([1, books], dtype::i32).queued(),
                said: Channel::new([books], dtype::i32).queued(),
                past,
            },
            gate: of.gate.map(|_| Channel::new([1], dtype::i32)),
            first: Channel::new([1], dtype::i32),
            later: Channel::new([1], dtype::i32).capacity(books),
            kv: Kv::new(self.lane.clone(), books + 1)?,
        };
        let Handed { rows, said, .. } = frame.handed;
        let (opening, later) = (frame.first, frame.later);
        let token = Channel::new([1], dtype::i32).queued();
        let at = Channel::new([1], dtype::u32).queued();

        // `book`'s code off a row's logits, handed on, and to the host by `out`.
        let drawn = move |book: &Tensor, before: &Tensor, held: &Tensor, out: Channel| {
            let all = reshape(intrinsics::output(0, "logits"), [logits]);
            let index = iota(stride);
            let own = gather(&all, &index + broadcast(book * stride, [stride]));
            let mut allowed = lt(&index, of.codes);
            if let Some(end) = of.end {
                let first = lt(broadcast(book, [stride]), 1u32);
                allowed = or(allowed, and(eq(&index, end), first));
            }
            let unit = gather(held, book + gated);
            units.put(held);
            // (only a code is penalized: a book's other rows are its end's and
            // what an empty history holds)
            let marks = past
                .marks(book, stride)
                .map(|said| select(lt(&index, of.codes), &said, 0.0f32));
            let code = draw(
                &mask_apply(&own, allowed),
                stride,
                of.by,
                marks.as_ref(),
                &unit,
            );
            out.put(&code);
            let row = &code + cast(book * stride, dtype::i32);
            token.put(&row);
            let sum = scatter_set(before, book, &row);
            rows.put(reshape(&sum, [1, books]));
            said.put(&sum);
            at.put(book + 1u32);
        };
        let one = |row: u32, place: u32, seed: &Channel| {
            frame
                .kv
                .pass(&Channel::from([row as i32]), 1, place, &[("seed", seed)])
        };
        let opens = move |held: &Tensor| {
            let none = broadcast(0i32, [books]);
            drawn(&broadcast(0u32, [1]), &none, held, opening);
        };

        // A seed that says nothing.
        let none = vec![0f32; self.width as usize];
        let nothing = Channel::from_shaped([1, self.width], none.as_slice());
        let first = one(of.seed, 0, &frame.hidden)?;
        let gate = of.gate.zip(frame.gate);
        let alone = of.start.is_none();
        first.epilogue(move || {
            let held = numbers.take();
            if let Some((by, gate)) = gate {
                let unit = gather(&held, broadcast(0u32, [1]));
                let ends = reshape(intrinsics::output(0, "gate"), [2]);
                gate.put(draw(&ends, 2, by, None, &unit));
            }
            if alone {
                opens(&held);
            } else {
                units.put(&held);
            }
        });
        let mut passes = vec![(first, 1)];
        if let Some(start) = of.start {
            let start = one(start, 1, &nothing)?;
            start.epilogue(move || opens(&units.take()));
            passes.push((start, 1));
        }
        if books > 1 {
            // One pass, run once a later book: what it leaves is what it
            // reads next.
            let from = passes.len() as u32;
            let (place, len) = (Channel::from([from]), Channel::from([from + 1]));
            let pass = self.lane.pass()?;
            pass.embed(&token, &Channel::from([0u32, 1]))?;
            pass.input(0, "seed", &nothing)?;
            pass.state(
                &[&frame.kv.ws],
                StateGeometry {
                    positions: Some(&place),
                    slots: Some(&place),
                    kv_len: Some(&len),
                    fold: Fold::All,
                    ..StateGeometry::default()
                },
            )?;
            pass.epilogue(move || {
                let book = at.take();
                rows.take();
                let before = said.take();
                drawn(&book, &before, &units.take(), later);
                let next = place.take() + 1u32;
                place.put(&next);
                len.put(&next + 1u32);
            });
            passes.push((pass, books as usize - 1));
        }
        Ok((frame, passes))
    }
}

impl Frame {
    /// Its codes once they land, none where speech ends ahead of it.
    ///
    /// # Errors
    ///
    /// A fire that failed.
    pub async fn read(&self, of: Books) -> Result<Option<Vec<u32>>> {
        let one = |held: Vec<i32>| held.first().map_or(0, |&code| code as u32);
        if let Some(gate) = &self.gate
            && one(gate.take_host().await.context("a frame's gate")?) == 1
        {
            return Ok(None);
        }
        let mut codes = Vec::with_capacity(of.books as usize);
        for book in 0..of.books {
            let code = if book == 0 { &self.first } else { &self.later };
            codes.push(one(code.take_host().await.context("a frame's codes")?));
        }
        let ends = of.end.is_some_and(|end| codes[0] == end);
        Ok((!ends).then_some(codes))
    }
}
