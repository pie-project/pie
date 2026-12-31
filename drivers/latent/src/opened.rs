//! What is read, and written, before a picture that is a sequence of its
//! model's own is drawn ([`sequence`](crate::sequence)): the pictures an edit
//! reads, each its latents and its patches in one run of rows, then what the
//! model writes of them and of the prompt.
//!
//! A picture's latents (`vae.encode`) are made rows by the drawing's own way
//! in, at time zero (`cells`); its patches, by the model's tower (`look`),
//! with one row more, `blank`, that stands for each it has not. The rows are
//! then read together (`picture`), each at its place: a grid's cells about the
//! middle of the slots they take, any other row at its own.
//!
//! What the model writes is sampled over a fork of the set that holds the
//! pictures, as the drawing goes on from others, so they are read once. Where
//! no size is asked, the size is the likeliest the model names after it.

use std::rc::Rc;

use compat::ApiError;
use compat::images::ImageRequest;
use inferlet::latent::prelude::*;
use inferlet::media::{Filter, Frames};
use inferlet::step;

use crate::sequence::{self, Sequence, Shown, Words, encoded, read_on};
use crate::{Failed, MORE_MEMORY, lane, on, once, reference, stored};

/// What a drawing goes on from.
pub struct Opened {
    pub pipe: Rc<Pipeline>,
    /// Its set, and the rows it holds: all before the prompt.
    pub set: WorkingSet,
    pub rows: u32,
    /// The rows of those its pictures take.
    pub pictures: u32,
    /// What the model wrote ([`Words::said`]).
    pub said: Vec<(u32, bool)>,
    /// The place of the size drawn.
    pub size: usize,
    /// The size the picture is answered at, where that is not the one drawn.
    pub answered: Option<(u32, u32)>,
    /// The passes run, for the trace.
    pub passes: Vec<String>,
}

/// An edit's picture as its model reads it: at the size nearest its own of
/// those drawn, for its latents, and at the one its tower reads.
struct Seen {
    size: usize,
    latents: Frames,
    looked: Frames,
    /// As it was sent, `(width, height)`.
    sent: (u32, u32),
}

/// `width x height` in whole patches of `patch` a side, as near `most` of them
/// as its shape allows, each side rounded up to one (transformers'
/// `get_image_size_for_max_num_patches`).
fn patched(width: u32, height: u32, patch: u32, most: u32) -> (u32, u32) {
    let side = |n: u32, scale: f64| {
        let p = f64::from(patch);
        ((f64::from(n) * scale / p).ceil() * p).max(p) as u32
    };
    let (mut low, mut high) = (1e-6, 100.0);
    while high - low >= 1e-5 {
        let scale = (low + high) / 2.0;
        let cells = side(width, scale) / patch * (side(height, scale) / patch);
        if cells <= most {
            low = scale;
        } else {
            high = scale;
        }
    }
    (side(width, low), side(height, low))
}

/// How `(width, height)` is scaled and where it is cut to fill `(tw, th)`
/// about its middle.
fn covering((w, h): (u32, u32), (tw, th): (u32, u32)) -> ((u32, u32), (i32, i32)) {
    let [w, h, wide, high] = [w, h, tw, th].map(f64::from);
    let round = |x: f64| x.round_ties_even();
    let (rw, rh) = if h / w < high / wide {
        (round(high / h * w), high)
    } else {
        (wide, round(wide / w * h))
    };
    let left = round((rw - wide) / 2.0) as i32;
    let top = round((rh - high) / 2.0) as i32;
    ((rw as u32, rh as u32), (left, top))
}

/// The place, `(row, column)`, of each cell of a `height x width` grid whose
/// first takes `slot`.
fn grid(slot: u32, height: u32, width: u32) -> impl Iterator<Item = f32> {
    let first = |side: u32| slot + (height * width - side) / 2;
    let (down, across) = (first(height), first(width));
    (0..height)
        .flat_map(move |r| (0..width).flat_map(move |c| [(down + r) as f32, (across + c) as f32]))
}

/// The place of each row of a picture whose first takes `slot`: its latents'
/// `cells`, the separator, its tower's `patches`, and as many blanks as make
/// those `most`.
fn places(slot: u32, cells: (u32, u32), patches: (u32, u32), most: u32) -> Vec<f32> {
    let between = slot + cells.0 * cells.1;
    let look = between + 1;
    let own = |slot: u32| [slot as f32; 2];
    grid(slot, cells.0, cells.1)
        .chain(own(between))
        .chain(grid(look, patches.0, patches.1))
        .chain((patches.0 * patches.1..most).flat_map(|k| own(look + k)))
        .collect()
}

/// The size a picture `sent` is answered at in the shape it was sent in, its
/// area that of the model's square of `base` a side: `None` where the size
/// drawn, `(width, height)`, has that shape.
fn aligned(sent: (u32, u32), drawn: (u32, u32), area: f64) -> Option<(u32, u32)> {
    let ratio = |(w, h): (u32, u32)| f64::from(h) / f64::from(w);
    if (ratio(sent) - ratio(drawn)).abs() < 0.01 {
        return None;
    }
    let (w, h) = (f64::from(sent.0), f64::from(sent.1));
    let scale = (area / (w * h)).sqrt();
    let side = |n: f64| (n * scale).round_ties_even() as u32;
    Some((side(w), side(h)))
}

/// Reads the pictures of `req` and has the model write, for a picture of the
/// sequence `own`: `None` where the model does neither. A size not asked is
/// the model's to name, and the pictures are then read whole, stretched to the
/// sizes it reads, where one asked cuts them to them.
pub async fn open(
    req: &ImageRequest,
    body: &inferlet::serve::Blob,
    own: &Sequence,
) -> std::result::Result<Option<Opened>, Failed> {
    if own.pictures.is_none() && own.writes.is_none() {
        return Ok(None);
    }
    let (asked, _) = own.nearest((req.width, req.height));
    let seen = match &own.pictures {
        Some(shown) => pictures(req, body, own, shown).await?,
        None => Vec::new(),
    };
    let sc = model::latent()?.map_or(1, |space| space.spatial_compression.max(1));
    let one = |text: &str| -> std::result::Result<u32, String> {
        match control(text)?[..] {
            [token] => Ok(token),
            _ => Err(format!(
                "`{text}` is no one token of this model's tokenizer"
            )),
        }
    };

    // Each picture's rows: its opening's tokens, the timestep's, its own, and
    // its closing's.
    let mut runs = Vec::with_capacity(seen.len());
    if let Some(shown) = &own.pictures {
        for picture in &seen {
            let open = control(&shown.open.replace("{size}", &picture.size.to_string()))?;
            let cells = (picture.latents.height() / sc, picture.latents.width() / sc);
            runs.push((open, cells, cells.0 * cells.1 + 1 + shown.patches));
        }
    }
    let close = match &own.pictures {
        Some(shown) if !seen.is_empty() => control(&shown.close)?,
        _ => Vec::new(),
    };
    let taken = (runs.iter())
        .map(|(open, _, rows)| open.len() as u32 + 1 + rows + close.len() as u32)
        .sum();
    let words = |said| Words {
        prompt: Some(&req.prompt),
        beside: &req.prompt,
        pictures: taken,
        said,
        guided: true,
    };
    let [before, mut ids] = own.before(words(&[]), encoded)?;
    let answer = own.answer(asked, encoded)?;

    // What it writes is held to what the prompt and the picture leave of the
    // sequence: none left is the request's to mend.
    let drawn = if req.sized {
        area(own.sizes()[asked], sc)
    } else {
        own.sizes()
            .iter()
            .map(|&size| area(size, sc))
            .max()
            .unwrap_or(0)
    };
    let seat = model::max_sequence_tokens();
    let turns = own
        .writes
        .as_ref()
        .map_or(0, |writes| writes.turns.len() as u32);
    // (its marks, a token at least between them, and the timestep's row)
    let fixed = ids.len() as u32 + answer.len() as u32 + turns + 3;
    let each = runs.iter().map(|&(.., rows)| rows).max();
    let refused = match each {
        Some(each) => stored::refusal(fixed, drawn, seat, (runs.len() as u32, each)),
        None => sequence::refusal(fixed, drawn, seat),
    };
    if let Some(refused) = refused {
        return Err(refused.into());
    }
    let pass = model::max_pass_rows();
    if let Some(&(.., rows)) = (runs.iter()).find(|(.., rows)| pass > 0 && *rows > pass) {
        return Err(ApiError::openai(
            format!(
                "this model reads a picture as {rows} rows at once, and one pass carries {pass} \
                 here: {MORE_MEMORY}"
            ),
            Some("image"),
        )
        .into());
    }

    let pipe = Rc::new(Pipeline::new());
    let set = WorkingSet::new();
    let mut passes = Vec::new();
    // (the pictures stand after the release's own words, which are what is
    // before the prompt but their rows)
    let mut at = before.len() as u32 - taken;
    read_on(&pipe, &set, &before[..at as usize])?;
    passes.push("text".into());
    if let Some(shown) = &own.pictures {
        let between = one(&shown.between)?;
        for (picture, (open, cells, rows)) in seen.iter().zip(&runs) {
            read_on(&pipe, &set, open)?;
            zero_time(&pipe, &set)?;
            at += open.len() as u32 + 1;
            let run = Run {
                at,
                rows: *rows,
                cells: *cells,
                between,
                shown,
            };
            run.read(&pipe, &set, picture).await?;
            read_on(&pipe, &set, &close)?;
            at += rows + close.len() as u32;
            passes.extend(
                [
                    "text",
                    "timestep",
                    "vae.encode",
                    "cells",
                    "look",
                    "picture",
                    "text",
                ]
                .map(String::from),
            );
        }
    }

    let mut said = Vec::new();
    let mut held = Held {
        pipe: &pipe,
        set: &set,
        rows: before.len() as u32,
        seed: req.seed,
    };
    if let Some(writes) = &own.writes {
        let turns = (writes.turns.iter())
            .map(|(from, to)| Ok((one(from)?, one(to)?)))
            .collect::<std::result::Result<Vec<_>, String>>()?;
        let (open, close) = (one(&writes.open)?, one(&writes.close)?);
        let mut left = writes.max_tokens;
        if seat > 0 {
            left = left.min((seat - fixed - drawn) as usize + 1);
        }
        let sampling = step::Sampling {
            temperature: writes.temperature,
            top_p: writes.top_p,
            top_k: writes.top_k,
            ..Default::default()
        };
        let marks = Marks { open, turns, close };
        let from = ids.len();
        ids.push(open);
        held.write(&mut ids, &marks, sampling, left).await?;
        passes.push("text".into());
        said = marks.said(&ids[from..]);
    }

    let size = if req.sized {
        asked
    } else {
        passes.push("text".into());
        held.named(own, ids).await?
    };
    let drawn = own.sizes()[size];
    // (a picture naming no size answers in the shape of the first it edits
    // that it is drawn nearest to)
    let square = own
        .sizes()
        .iter()
        .map(|&(w, h)| u64::from(w) * u64::from(h));
    let square = square.max().unwrap_or(0) as f64;
    let answered = (seen.iter())
        .filter(|_| !req.sized)
        .find(|picture| picture.size == size)
        .and_then(|picture| aligned(picture.sent, drawn, square));
    Ok(Some(Opened {
        pipe,
        rows: before.len() as u32,
        set,
        pictures: taken,
        said,
        size,
        answered,
        passes,
    }))
}

/// The latents of a picture of `(width, height)`.
fn area((width, height): (u32, u32), sc: u32) -> u32 {
    (width / sc) * (height / sc)
}

fn control(text: &str) -> std::result::Result<Vec<u32>, String> {
    let mut pieces = inferlet::pieces::Pieces::new();
    pieces.control(text);
    encoded(&pieces)
}

/// The request's pictures, each at the sizes its model reads it at.
async fn pictures(
    req: &ImageRequest,
    body: &inferlet::serve::Blob,
    own: &Sequence,
    shown: &Shown,
) -> std::result::Result<Vec<Seen>, Failed> {
    let sent = req.references.len();
    if sent > shown.most {
        return Err(ApiError::openai(
            format!(
                "this model edits at most {} pictures a request; {sent} were sent",
                shown.most
            ),
            Some("image"),
        )
        .into());
    }
    let mut seen = Vec::with_capacity(sent);
    for (i, reference) in req.references.iter().enumerate() {
        let picture = reference::picture(i, reference, body).await?;
        let refused = |why: String| ApiError::openai(format!("image {i}: {why}"), Some("image"));
        let sent = (picture.width(), picture.height());
        let (size, to) = own.nearest(sent);
        let latents = if req.sized {
            let (scaled, (left, top)) = covering(sent, to);
            (picture.resize(scaled.0, scaled.1, Filter::Lanczos))
                .and_then(|p| p.crop(left, top, to.0, to.1, (0, 0, 0)))
        } else {
            picture.resize(to.0, to.1, Filter::Lanczos)
        }
        .map_err(refused)?;
        let (w, h) = patched(sent.0, sent.1, shown.patch, shown.patches);
        let looked = (picture.resize(w, h, Filter::Bilinear)).map_err(refused)?;
        if let Some(refused) = reference::refusal(i, (latents.width(), latents.height()))? {
            return Err(refused.into());
        }
        seen.push(Seen {
            size,
            latents,
            looked,
            sent,
        });
    }
    Ok(seen)
}

/// Reads the timestep of a picture given, zero, after what `set` holds.
fn zero_time(pipe: &Pipeline, set: &WorkingSet) -> std::result::Result<(), Failed> {
    let pass = ForwardPass::new();
    on(&pass, 0, "denoise", "timestep")?;
    pass.input(0, "timestep", &Channel::from([0f32]))?;
    pass.embed(&Channel::from([0i32]), &Channel::from([0u32, 1]))?;
    pass.state(&[set], StateGeometry::folding())?;
    pass.epilogue(move || {});
    pass.submit(pipe)?;
    Ok(())
}

/// One picture's rows, `rows` of them from slot `at`: its latents', `cells`
/// of them, the token `between`, and its patches'.
struct Run<'a> {
    at: u32,
    rows: u32,
    cells: (u32, u32),
    between: u32,
    shown: &'a Shown,
}

impl Run<'_> {
    async fn read(
        &self,
        pipe: &Pipeline,
        set: &WorkingSet,
        picture: &Seen,
    ) -> std::result::Result<(), Failed> {
        let reading = lane("picture", "latents")?;
        let hidden = (reading.inputs.iter())
            .find(|i| i.name == "rows")
            .map(|i| i.width)
            .ok_or("a picture's lane reads no `rows`")?;
        let (rows, n) = (self.rows, self.cells.0 * self.cells.1);
        let made = once([rows, hidden]);

        let latents = reference::encode(pipe, &picture.latents).await?;
        let pass = ForwardPass::new();
        on(&pass, 0, "cells", "latents")?;
        pass.input(0, "timestep", &Channel::from([0f32]))?;
        pass.input(0, "latents", &latents)?;
        pass.epilogue(move || {
            let none = broadcast(Tensor::constant([0f32]), [rows, hidden]);
            let own = cast(intrinsics::output_rows(0, "cells", n), dtype::f32);
            made.put(scatter_set(none, iota(n), own));
        });
        pass.submit(pipe)?;

        let (height, width) = (picture.looked.height(), picture.looked.width());
        let patches = (height / self.shown.patch, width / self.shown.patch);
        let looked = patches.0 * patches.1;
        let all = Channel::seeded([1, height * width * 3], dtype::f32);
        all.set_frames(&picture.looked)?;
        let pass = ForwardPass::new();
        on(&pass, 0, "look", "latents")?;
        let pixels = Channel::new([1, height, width, 3], dtype::f32).queued();
        pass.input(0, "pixels", &pixels)?;
        pass.readout(&Channel::from([0u32]))?;
        pass.prologue(move || {
            pixels.put(reshape(all.read(), [1, height, width, 3]));
        });
        let from = n + 1;
        let blanks = self.shown.patches - looked;
        pass.epilogue(move || {
            pixels.take();
            let own = cast(intrinsics::output_rows(0, "patches", looked), dtype::f32);
            let mut all = scatter_set(made.take(), iota(looked) + from, own);
            if blanks > 0 {
                let blank = cast(intrinsics::output(0, "blank"), dtype::f32);
                let blank = broadcast(reshape(blank, [1, hidden]), [blanks, hidden]);
                all = scatter_set(all, iota(blanks) + (from + looked), blank);
            }
            made.put(all);
        });
        pass.submit(pipe)?;

        let (mut given, mut ids) = (vec![1f32; rows as usize], vec![0i32; rows as usize]);
        (given[n as usize], ids[n as usize]) = (0.0, self.between as i32);
        let place = places(self.at, self.cells, patches, self.shown.patches);
        let pass = ForwardPass::new();
        on(&pass, 0, "picture", "latents")?;
        pass.input(0, "given", &Channel::from_shaped([rows, 1], given))?;
        pass.input(0, "rows", &made)?;
        pass.input(0, "place", &Channel::from_shaped([rows, 2], place))?;
        pass.embed(&Channel::from(ids), &Channel::from([0u32, rows]))?;
        pass.state(&[set], StateGeometry::folding())?;
        pass.epilogue(move || {
            made.take();
        });
        pass.submit(pipe)?;
        Ok(())
    }
}

/// The tokens that mark what a model writes ([`Writes`](crate::sequence::Writes)).
struct Marks {
    open: u32,
    turns: Vec<(u32, u32)>,
    close: u32,
}

impl Marks {
    /// What follows `token`, the last of `ids`, the marks among them each
    /// turned on once: the token of the next part, or the end.
    fn after(&self, ids: &[u32], token: u32) -> After {
        if token == self.close {
            return After::End;
        }
        let first = ids.iter().filter(|&&id| id == token).count() == 1;
        match self.turns.iter().find(|&&(from, _)| from == token) {
            Some(&(_, to)) if first => After::Turn(to),
            _ => After::Goes,
        }
    }

    /// `ids`, each with whether it is a mark.
    fn said(&self, ids: &[u32]) -> Vec<(u32, bool)> {
        let turns = self.turns.iter().flat_map(|&(from, to)| [from, to]);
        let marks: Vec<u32> = turns.chain([self.open, self.close]).collect();
        ids.iter().map(|&id| (id, marks.contains(&id))).collect()
    }
}

#[derive(Debug, PartialEq, Eq)]
enum After {
    Goes,
    Turn(u32),
    End,
}

/// The rows a model's writing goes on from.
struct Held<'a> {
    pipe: &'a Rc<Pipeline>,
    set: &'a WorkingSet,
    rows: u32,
    seed: u32,
}

impl Held<'_> {
    /// A generation after `ids`, which begin with the rows held.
    async fn run(
        &self,
        ids: &[u32],
        sampling: step::Sampling,
        most: usize,
        mask: Option<&[u32]>,
    ) -> std::result::Result<step::Run, Failed> {
        let kept = step::Kept {
            ws: Rc::new(self.set.fork(self.pipe)?),
            rows: self.rows,
        };
        let prompt = step::Prompt {
            tokens: ids,
            images: &[],
            at: &[],
            ends: &[],
            heard: &[],
            kept: Some(kept),
            inputs: None,
        };
        Ok(step::prefill(self.pipe.clone(), prompt, sampling, most, mask).await?)
    }

    /// Writes after `ids` until `marks` end it, or for `left` tokens. A turn
    /// is another generation, over what stands before it: the one that made it
    /// ran ahead.
    async fn write(
        &mut self,
        ids: &mut Vec<u32>,
        marks: &Marks,
        sampling: step::Sampling,
        mut left: usize,
    ) -> std::result::Result<(), Failed> {
        let from = ids.len();
        while left > 0 {
            let sampling = step::Sampling {
                seed: self.seed,
                ..sampling
            };
            // (each generation's draws are its own)
            self.seed = self.seed.wrapping_add(1);
            let mut run = self.run(ids, sampling, left, None).await?;
            let mut after = After::Goes;
            while after == After::Goes {
                while step::wants_fire(&run) {
                    step::fire(&mut run, None)?;
                }
                let Some((token, _)) = step::take(&mut run).await? else {
                    break;
                };
                left -= 1;
                ids.push(token);
                after = marks.after(&ids[from..], token);
            }
            step::stop(&mut run);
            match after {
                After::Turn(to) => ids.push(to),
                After::Goes | After::End => break,
            }
        }
        Ok(())
    }

    /// The place of the size the model names after `ids`.
    async fn named(&self, own: &Sequence, mut ids: Vec<u32>) -> std::result::Result<usize, Failed> {
        let mut names = Vec::with_capacity(own.sizes().len());
        for size in 0..own.sizes().len() {
            let mut answer = own.answer(size, encoded)?;
            names.push(answer.pop().ok_or("a size drawn has no token of its own")?);
            if size == 0 {
                ids.extend(answer);
            }
        }
        let vocab = model::output_vocab_size() as usize;
        let mut mask = vec![0u32; inferlet::mask::mask_words(vocab)];
        for &name in &names {
            *mask
                .get_mut(name as usize / 32)
                .ok_or("a size's token is past the vocabulary")? |= 1 << (name % 32);
        }
        let likeliest = step::Sampling {
            temperature: 0.0,
            ..Default::default()
        };
        let mut run = self.run(&ids, likeliest, 1, Some(&mask)).await?;
        let (token, _) = step::take(&mut run)
            .await?
            .ok_or("the model named no size")?;
        (names.iter().position(|&name| name == token))
            .ok_or_else(|| format!("the model named token {token}, no size of its").into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As transformers' `get_image_size_for_max_num_patches` of 1024 patches
    /// of 16 pixels sizes them.
    #[test]
    fn a_tower_reads_a_picture_in_as_many_patches_as_its_shape_allows() {
        for (sent, (width, height)) in [
            ((1024, 1024), (512, 512)),
            ((1920, 1080), (672, 384)),
            ((3000, 200), (1920, 128)),
            ((64, 48), (576, 432)),
        ] {
            assert_eq!(
                patched(sent.0, sent.1, 16, 1024),
                (width, height),
                "{sent:?}"
            );
        }
    }

    #[test]
    fn a_picture_covers_its_size_about_its_middle() {
        assert_eq!(
            covering((1000, 500), (1024, 1024)),
            ((2048, 1024), (512, 0))
        );
        assert_eq!(
            covering((500, 1000), (1024, 1024)),
            ((1024, 2048), (0, 512))
        );
        assert_eq!(covering((1024, 1024), (1024, 1024)), ((1024, 1024), (0, 0)));
    }

    #[test]
    fn a_picture_s_rows_stand_about_the_middle_of_the_slots_they_take() {
        let place = places(10, (2, 3), (1, 2), 4);
        let at: Vec<(f32, f32)> = place.chunks(2).map(|p| (p[0], p[1])).collect();
        let cells = [
            (12., 11.),
            (12., 12.),
            (12., 13.),
            (13., 11.),
            (13., 12.),
            (13., 13.),
        ];
        assert_eq!(at[..6], cells);
        assert_eq!(
            at[6..],
            [(16., 16.), (17., 17.), (17., 18.), (19., 19.), (20., 20.)]
        );
    }

    #[test]
    fn an_edit_naming_no_size_answers_in_its_picture_s_shape() {
        let area = 1024.0 * 1024.0;
        assert_eq!(aligned((2048, 2040), (1024, 1024), area), None);
        assert_eq!(aligned((1000, 960), (1024, 1024), area), Some((1045, 1003)));
    }

    #[test]
    fn a_mark_turns_what_is_written_once() {
        let marks = Marks {
            open: 1,
            turns: vec![(2, 3)],
            close: 4,
        };
        assert_eq!(marks.after(&[1, 9], 9), After::Goes);
        assert_eq!(marks.after(&[1, 9, 2], 2), After::Turn(3));
        assert_eq!(marks.after(&[1, 9, 2, 3, 2], 2), After::Goes);
        assert_eq!(marks.after(&[1, 9, 2, 3, 4], 4), After::End);
        assert_eq!(marks.said(&[1, 9, 2]), [(1, true), (9, false), (2, true)]);
    }
}
