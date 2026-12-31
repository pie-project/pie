//! A model's lane by its reading (and stream): what it takes and writes,
//! a pass switched to it, one fire of it over bound inputs, the one
//! token a marker encodes to, and where a causal prefill is cut into fires.

use core::ops::Range;
use std::collections::VecDeque;

use eta_dsl::{IntoConst, Shape};

use crate::eta::{
    Channel, ForwardPass, HeardRun, Pipeline, Run, broadcast, dtype, gather, intrinsics, iota,
    reshape,
};
use crate::frames::Frames;
use crate::model::{self, ClipCut, ClipPiece, InputAxis, InputDecl, LaneDecl, OutputDecl};
use crate::{Context, Result};

/// A clip of `extent` cells, a row a cell, along time, then height, then
/// width.
#[derive(Clone, Copy)]
pub struct Clip<'a> {
    pub rows: Held<'a>,
    pub extent: [u32; 3],
    /// The frames of its output not asked for: made before, of a clip this one
    /// goes on from.
    pub made: u32,
}

/// Where a clip's rows are.
#[derive(Clone, Copy)]
pub enum Held<'a> {
    /// In a channel, from its row this on.
    Channel(Channel, u32),
    /// In a channel, each cell in the row said for it.
    Rows(Channel, &'a [u32]),
    /// With the guest.
    Host(&'a [f32]),
}

impl Clip<'_> {
    /// The whole clip in `channel`, from its row `first` on.
    #[must_use]
    pub fn whole(channel: Channel, first: u32, extent: [u32; 3]) -> Clip<'static> {
        Clip {
            rows: Held::Channel(channel, first),
            extent,
            made: 0,
        }
    }
}

/// What one pass made of an output: its cells `at..at + extent` of the whole
/// clip's, a row a cell.
pub struct Part {
    pub at: [u32; 3],
    pub extent: [u32; 3],
    pub values: Vec<f32>,
}

/// A pass over a piece, on its way: what it reads out, frames of `frame`
/// cells, and the channels that end with it.
struct Flying {
    piece: ClipPiece,
    frame: [u32; 2],
    out: Channel,
    ends: Vec<Channel>,
}

/// The passes [`Lane::read`] has in flight at most.
const AHEAD: usize = 2;

/// A lane of reading `reading`, on `stream` where the reading has streams.
#[derive(Clone)]
pub struct Lane {
    pub reading: String,
    pub stream: Option<String>,
    pub decl: LaneDecl,
}

impl Lane {
    pub fn of(reading: &str) -> Result<Lane> {
        Lane::on(reading, None)
    }

    pub fn on(reading: &str, stream: Option<&str>) -> Result<Lane> {
        let mut switches = vec![("reading", reading)];
        switches.extend(stream.map(|s| ("stream", s)));
        let decl = model::lane_of(&switches).map_err(|why| match stream {
            Some(s) => format!("this model has no `{reading}` lane on stream `{s}`: {why}"),
            None => format!("this model has no `{reading}` lane: {why}"),
        })?;
        Ok(Lane {
            reading: reading.to_string(),
            stream: stream.map(str::to_string),
            decl,
        })
    }

    /// The switches that select it.
    fn switches(&self) -> Vec<(String, String)> {
        let mut switches = vec![("reading".to_string(), self.reading.clone())];
        switches.extend(self.stream.clone().map(|s| ("stream".to_string(), s)));
        switches
    }

    /// Its input `name`.
    pub fn input(&self, name: &str) -> Result<&InputDecl> {
        self.decl
            .inputs
            .iter()
            .find(|i| i.name == name)
            .ok_or_else(|| format!("the `{}` lane takes no input `{name}`", self.reading))
    }

    /// Its input on `axis`.
    pub fn input_on(&self, axis: InputAxis) -> Result<&InputDecl> {
        self.decl
            .inputs
            .iter()
            .find(|i| i.axis == axis)
            .ok_or_else(|| format!("the `{}` lane takes no {axis:?} input", self.reading))
    }

    /// The width of its output `name`.
    pub fn width(&self, name: &str) -> Result<u32> {
        self.decl
            .outputs
            .iter()
            .find(|o| o.name == name)
            .map(|o| o.width)
            .ok_or_else(|| format!("the `{}` lane writes no `{name}`", self.reading))
    }

    /// The one output it writes.
    pub fn output(&self) -> Result<&OutputDecl> {
        match &self.decl.outputs[..] {
            [output] => Ok(output),
            _ => Err(format!(
                "the `{}` lane writes {} outputs, not one",
                self.reading,
                self.decl.outputs.len()
            )),
        }
    }

    /// Sets lane `at` of `pass` to this lane's reading and stream.
    pub fn switch(&self, pass: &ForwardPass, at: u32) -> Result<()> {
        pass.switch(at, "reading", &self.reading)?;
        if let Some(stream) = &self.stream {
            pass.switch(at, "stream", stream)?;
        }
        Ok(())
    }

    /// A pass of this lane alone.
    pub fn pass(&self) -> Result<ForwardPass> {
        let pass = ForwardPass::new();
        self.switch(&pass, 0)?;
        Ok(pass)
    }

    /// Binds `pass`'s token rows where this lane embeds, `rows` of them that
    /// its row input stands in for.
    pub fn stand_in(&self, pass: &ForwardPass, rows: u32) -> Result<()> {
        if self.decl.embeds {
            let (pads, ends) = (vec![0i32; rows as usize], [0u32, rows]);
            pass.embed(&Channel::from(pads), &Channel::from(ends))?;
        }
        Ok(())
    }

    /// `rows` rows of `clip` as a pass of this lane stated it heard them
    /// ([`ForwardPass::heard`] with the same `how`), for
    /// [`crate::eta::WorkingSet::hold`].
    pub fn heard<'a>(&self, clip: &'a crate::media::Audio, rows: u32, how: &[u8]) -> Run<'a> {
        let switches = self.switches();
        Run::Heard(HeardRun {
            clip,
            rows,
            switches,
            how: how.to_vec(),
        })
    }

    /// One fire of this lane, its `inputs` bound, answering `outputs`
    /// (`(name, rows)`) in order, row-major.
    pub async fn fire(
        &self,
        inputs: &[(&str, &Channel)],
        outputs: &[(&str, u32)],
        pipe: &Pipeline,
    ) -> Result<Vec<Vec<f32>>> {
        let pass = self.pass()?;
        pass.release_on_drop();
        for &(name, data) in inputs {
            pass.input(0, name, data)?;
        }
        let mut chans = Vec::new();
        for &(name, rows) in outputs {
            chans.push((
                Channel::new([rows, self.width(name)?], dtype::f32),
                name.to_string(),
                rows,
            ));
        }
        let puts = chans.clone();
        pass.epilogue(move || {
            for (ch, name, rows) in &puts {
                ch.put(intrinsics::output_rows(0, name, *rows));
            }
        });
        pass.submit(pipe)
            .with_context(|| format!("the `{}` fire", self.reading))?;
        let mut out = Vec::new();
        for (ch, _, _) in chans {
            out.push(ch.take_host::<Vec<f32>>().await?);
        }
        Ok(out)
    }

    /// One fire of this lane over a clip of `frames` frames, its `inputs`
    /// each a row a frame at the element its input reads (features as f32,
    /// codes as i32), shaped as its axis reads them ([`Lane::clip_shape`]),
    /// answering `outputs` (`(name, rows)`) in order.
    pub async fn clip<'a, T>(
        &self,
        frames: u32,
        inputs: &[(&str, &'a [T])],
        outputs: &[(&str, u32)],
        pipe: &Pipeline,
    ) -> Result<Vec<Vec<f32>>>
    where
        &'a [T]: IntoConst,
    {
        let mut bound = Vec::with_capacity(inputs.len());
        for &(name, data) in inputs {
            let shape = self.clip_shape(frames, name, data.len())?;
            bound.push((name, Channel::from_shaped(shape, data)));
        }
        let inputs: Vec<(&str, &Channel)> = bound.iter().map(|(n, c)| (*n, c)).collect();
        self.fire(&inputs, outputs, pipe).await
    }

    /// How output `output` is made of a clip of `extent` cells on `input`,
    /// from its frame `made` on ([`model::cut_clip`]): in one pass where a
    /// fire holds it, else in the pieces that make the same. Refused where
    /// neither can be.
    pub fn cut(&self, input: &str, output: &str, extent: [u32; 3], made: u32) -> Result<ClipCut> {
        let switches = self.switches();
        model::cut_clip(&switches, input, output, extent.into(), made)
    }

    /// Output `output` of `clip` on `input`, whatever the clip's size: read
    /// in as many passes as [`Lane::cut`] says, each part handed to `each` as
    /// it lands. The output's extent.
    pub async fn read(
        &self,
        input: &str,
        clip: Clip<'_>,
        output: &str,
        pipe: &Pipeline,
        mut each: impl FnMut(Part) -> Result<()>,
    ) -> Result<[u32; 3]> {
        let cut = self.cut(input, output, clip.extent, clip.made)?;
        let mut flying: VecDeque<Flying> = VecDeque::new();
        for piece in &cut.pieces {
            if flying.len() == AHEAD
                && let Some(landing) = flying.pop_front()
            {
                each(landing.landed().await?)?;
            }
            flying.push_back(self.fire_piece(input, clip, output, piece, pipe)?);
        }
        for landing in flying {
            each(landing.landed().await?)?;
        }
        Ok(cut.extent.into())
    }

    /// `clip`'s pixels, three values a cell in `-1..=1`, as frames: read as
    /// [`Lane::read`] reads them.
    pub async fn frames(
        &self,
        input: &str,
        clip: Clip<'_>,
        output: &str,
        fps: f32,
        pipe: &Pipeline,
    ) -> Result<Frames> {
        let cut = self.cut(input, output, clip.extent, clip.made)?;
        let (count, height, width) = cut.extent;
        if let [whole] = cut.pieces.as_slice() {
            // (one pass: its pixels stay on the host's side)
            let flying = self.fire_piece(input, clip, output, whole, pipe)?;
            let frames = flying.out.take_frames(width, height, count, fps);
            flying.end();
            return frames;
        }
        let mut pixels = vec![0u8; (count * height * width) as usize * 3];
        self.read(input, clip, output, pipe, |part| {
            let [frames, h, w] = part.extent;
            let row = w as usize * 3;
            for (at, from) in (0..frames * h).zip(part.values.chunks_exact(row)) {
                let (t, y) = (part.at[0] + at / h, part.at[1] + at % h);
                let to = (((t * height + y) * width + part.at[2]) * 3) as usize;
                for (pixel, value) in pixels[to..to + row].iter_mut().zip(from) {
                    // (as a channel's own pixels are rounded: `take_frames`)
                    *pixel = (((value + 1.0) * 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
            Ok(())
        })
        .await?;
        Frames::from_rgb8(&pixels, width, height, count, fps)
    }

    /// A pass over `piece` of `clip`, reading out the frames it keeps, each
    /// of the height and width it makes.
    fn fire_piece(
        &self,
        input: &str,
        clip: Clip<'_>,
        output: &str,
        piece: &ClipPiece,
        pipe: &Pipeline,
    ) -> Result<Flying> {
        let [t, h, w]: [u32; 3] = piece.read.extent.into();
        let made: [u32; 3] = self.cut(input, output, [t, h, w], 0)?.extent.into();
        let (width, out_width) = (self.input(input)?.width, self.width(output)?);
        let pass = self.pass()?;
        let shape = [t, h, w, width];
        let (part, rows) = match clip.rows {
            Held::Host(all) => {
                let cells: Vec<f32> = (rows_of(clip.extent, piece).into_iter())
                    .flat_map(|row| &all[(row * width) as usize..((row + 1) * width) as usize])
                    .copied()
                    .collect();
                let part = Channel::from_shaped(shape, cells);
                pass.input(0, input, &part)?;
                (part, None)
            }
            Held::Channel(from, _) | Held::Rows(from, _) => {
                let part = Channel::new(shape, dtype::f32).queued();
                pass.input(0, input, &part)?;
                let held = from.shape().numel() as u32 / width;
                let rows = rows_of(clip.extent, piece).into_iter();
                let rows: Vec<u32> = match clip.rows {
                    Held::Rows(_, at) => rows.map(|cell| at[cell as usize]).collect(),
                    Held::Channel(_, first) => rows.map(|cell| first + cell).collect(),
                    Held::Host(_) => rows.collect(),
                };
                // (the channel's own rows, in order: none to gather)
                let rows = (!rows.iter().copied().eq(0..held)).then(|| Channel::from(rows));
                pass.prologue(move || {
                    let cells = reshape(from.read(), [held, width]);
                    let cells = match rows {
                        Some(rows) => gather(cells, rows.read()),
                        None => cells,
                    };
                    part.put(reshape(cells, shape));
                });
                (part, rows)
            }
        };
        let queued = !matches!(clip.rows, Held::Host(_));
        let frame = made[1] * made[2];
        let (skip, kept) = (piece.kept.start.0 * frame, piece.kept.extent.0 * frame);
        let all = made[0] * frame;
        let out = Channel::new([kept, out_width], dtype::f32);
        let name = output.to_string();
        let skip = (kept < all).then(|| Channel::from([skip]));
        pass.epilogue(move || {
            if queued {
                part.take();
            }
            let read = intrinsics::output_rows(0, &name, all);
            out.put(match skip {
                Some(skip) => gather(read, iota(kept) + &broadcast(skip.read(), [kept])),
                None => read,
            });
        });
        pass.submit(pipe)
            .with_context(|| format!("the `{}` fire", self.reading))?;
        Ok(Flying {
            piece: *piece,
            frame: [made[1], made[2]],
            out,
            ends: [Some(part), Some(out), rows, skip]
                .into_iter()
                .flatten()
                .collect(),
        })
    }

    /// The first channel of `output`, a sound, of `rows`, a row a frame of
    /// `input`, all but what their first `heard` frames made. Refused where
    /// more frames would change what those made, which was played.
    pub async fn sound(
        &self,
        input: &str,
        rows: &[f32],
        heard: u32,
        output: &str,
        pipe: &Pipeline,
    ) -> Result<Vec<f32>> {
        let frames = rows.len() as u32 / self.input(input)?.width;
        let channels = self.width(output)? as usize;
        let made = match heard {
            0 => 0,
            _ => {
                let before = self.cut(input, output, [heard, 1, 1], 0)?;
                if before.settled < before.extent.0 {
                    return Err(format!(
                        "the `{}` lane reads frames ahead of its own: the {heard} heard don't \
                         make their sound as it will be",
                        self.reading
                    ));
                }
                before.extent.0
            }
        };
        let clip = Clip {
            rows: Held::Host(rows),
            extent: [frames, 1, 1],
            made,
        };
        let mut wave = Vec::new();
        self.read(input, clip, output, pipe, |part| {
            wave.extend(part.values.iter().step_by(channels));
            Ok(())
        })
        .await?;
        Ok(wave)
    }

    /// The shape `frames` frames of input `name` (`len` values) are fired
    /// in: a voxel input's frames as voxels (`[frames, 1, 1, width]`), any
    /// other's as rows (`[frames, width]`).
    pub fn clip_shape(&self, frames: u32, name: &str, len: usize) -> Result<Shape> {
        let input = self.input(name)?;
        let width = input.width;
        if len != (frames * width) as usize {
            return Err(format!(
                "the `{}` lane's `{name}` is {width} wide: {len} values do not make {frames} frames",
                self.reading
            ));
        }
        let dims: &[u32] = match input.axis {
            InputAxis::Voxel => &[frames, 1, 1, width],
            _ => &[frames, width],
        };
        Shape::new(dims).ok_or_else(|| {
            format!(
                "the `{}` lane's `{name}`: {frames} frames make no shape",
                self.reading
            )
        })
    }
}

/// The rows of a clip of `[_, height, width]` cells that `piece` is given.
fn rows_of([_, height, width]: [u32; 3], piece: &ClipPiece) -> Vec<u32> {
    let ([t, h, w], [nt, nh, nw]): ([u32; 3], [u32; 3]) =
        (piece.read.start.into(), piece.read.extent.into());
    (t..t + nt)
        .flat_map(|t| (h..h + nh).map(move |h| (t * height + h) * width + w))
        .flat_map(|row| row..row + nw)
        .collect()
}

impl Flying {
    /// The part it read out, once it lands.
    async fn landed(self) -> Result<Part> {
        let read = self.out.take_host::<Vec<f32>>().await?;
        let part = Part {
            at: self.piece.at.into(),
            extent: self.piece.kept.extent.into(),
            values: cropped(read, self.frame, &self.piece),
        };
        self.end();
        Ok(part)
    }

    fn end(self) {
        self.ends.into_iter().for_each(Channel::release);
    }
}

/// `read`, frames of `height` by `width` cells, cropped to those `piece` keeps.
fn cropped(read: Vec<f32>, [height, width]: [u32; 2], piece: &ClipPiece) -> Vec<f32> {
    let ([_, top, left], [frames, h, w]): ([u32; 3], [u32; 3]) =
        (piece.kept.start.into(), piece.kept.extent.into());
    if [h, w] == [height, width] {
        return read;
    }
    let cell = read.len() / (frames * height * width) as usize;
    (0..frames)
        .flat_map(|t| (top..top + h).map(move |y| (t * height + y) * width + left))
        .flat_map(|at| &read[at as usize * cell..(at + w) as usize * cell])
        .copied()
        .collect()
}

/// The one token `text`, a marker, encodes to.
pub fn one(text: &str) -> Result<u32> {
    match model::encode(text).as_slice() {
        [id] => Ok(*id),
        ids => Err(format!("`{text}` encodes to {ids:?}, not one marker")),
    }
}

/// What one lane brings to a pass a request will make: its token rows and the
/// voxels of its clips.
#[derive(Clone, Copy)]
pub struct Brings<'a> {
    pub lane: &'a Lane,
    pub rows: u32,
    pub voxels: u32,
}

/// Why this deployment holds no pass: what it takes, and the most a pass
/// here does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unheld {
    pub takes: u64,
    pub holds: u32,
    /// What is counted: rows, or voxels.
    pub of: &'static str,
}

impl core::fmt::Display for Unheld {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let Unheld { takes, holds, of } = self;
        write!(
            f,
            "a pass of {takes} {of}, and this deployment holds {holds} at most"
        )
    }
}

/// Why this deployment holds no pass of `lanes` together, where it does not,
/// by what the load states a pass binds. A request that makes several passes
/// asks each before the first runs: one found past them is a refusal its
/// sender can act on, one found on the way an answer lost.
///
/// # Errors
///
/// A lane the model has not.
pub fn unheld(lanes: &[Brings<'_>]) -> Result<Option<Unheld>> {
    let mut seats = Vec::with_capacity(lanes.len());
    for at in lanes.iter().filter(|at| at.voxels > 0) {
        let switches = at.lane.switches();
        seats.push((at.voxels, model::max_pass_voxels(&switches)?));
    }
    let rows = lanes.iter().map(|at| at.rows);
    Ok(past(rows, model::max_pass_rows(), &seats))
}

/// [`unheld`] of lanes of `rows` token rows where a pass binds `most`, and of
/// `voxels`, each beside the most a pass of its lane does (0 bounds none): a
/// pass of several voxel lanes holds the least of theirs.
fn past(rows: impl Iterator<Item = u32>, most: u32, voxels: &[(u32, u32)]) -> Option<Unheld> {
    let short = |takes: u64, holds: u32, of| {
        (holds > 0 && takes > u64::from(holds)).then_some(Unheld { takes, holds, of })
    };
    let least = voxels
        .iter()
        .map(|&(_, seat)| seat)
        .filter(|&seat| seat > 0);
    short(rows.map(u64::from).sum(), most, "rows").or_else(|| {
        let takes = voxels.iter().map(|&(takes, _)| u64::from(takes)).sum();
        short(takes, least.min().unwrap_or(0), "voxels")
    })
}

/// The most rows one pass of a lane of `decl` reads out (0 bounds none):
/// what [`prefill_cuts`] cuts a prompt by whose every row is read out. A load
/// may read out fewer rows than a pass holds.
pub fn most_read(decl: &LaneDecl) -> u32 {
    least_read(model::max_pass_rows(), decl)
}

fn least_read(pass: u32, decl: &LaneDecl) -> u32 {
    let read = (decl.outputs.iter())
        .filter(|output| output.axis != InputAxis::Lane)
        .map(|output| output.max_rows);
    let bounds = read.chain([pass]).filter(|&most| most > 0);
    bounds.min().unwrap_or(0)
}

/// The fires a causal prefill of `rows` rows over a kv cache is cut into,
/// in order, each at most `most` rows (`model::max_pass_rows()`; 0 bounds
/// none): a row attends only to those before it, so the prompt may be cut
/// anywhere.
pub fn prefill_cuts(rows: u32, most: u32) -> Vec<Range<u32>> {
    let most = if most == 0 { rows.max(1) } else { most };
    (0..rows)
        .step_by(most as usize)
        .map(|from| from..from.saturating_add(most).min(rows))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pass_past_what_a_deployment_holds_says_both_numbers() {
        let rows = |most, voxels: &[(u32, u32)]| past([8192, 4096].into_iter(), most, voxels);
        assert_eq!(rows(12_288, &[]), None);
        assert_eq!(rows(0, &[]), None);
        let why = rows(10_240, &[]).expect("its lanes' rows together");
        assert_eq!(
            why.to_string(),
            "a pass of 12288 rows, and this deployment holds 10240 at most"
        );
        assert_eq!(rows(0, &[(4096, 4096)]), None);
        assert_eq!(rows(0, &[(4096, 0)]), None);
        let why = rows(0, &[(4096, 8192), (100, 4100)]).expect("the least of the lanes'");
        assert_eq!((why.takes, why.holds, why.of), (4196, 4100, "voxels"));
    }
    use crate::model::{Cells, OutputDecl};
    use crate::pie::inferlet::types::Dtype;

    fn lane() -> Lane {
        let input = |name: &str, axis| InputDecl {
            name: name.into(),
            axis,
            width: 4,
            dtype: Dtype::F32,
            rows: None,
        };
        Lane {
            reading: "flow".into(),
            stream: None,
            decl: LaneDecl {
                inputs: vec![input("mel", InputAxis::Voxel), input("x", InputAxis::Row)],
                state: false,
                embeds: false,
                outputs: vec![OutputDecl {
                    name: "hidden".into(),
                    axis: InputAxis::Row,
                    width: 8,
                    dtype: Dtype::F32,
                    layers: 0,
                    max_rows: 16,
                    readout: false,
                    planes: vec![],
                }],
            },
        }
    }

    #[test]
    fn a_prompt_read_out_whole_is_cut_by_what_its_load_reads_out() {
        let mut decl = lane().decl;
        let cuts = |pass, decl: &LaneDecl| prefill_cuts(40, least_read(pass, decl));
        assert_eq!(cuts(64, &decl), [0..16, 16..32, 32..40]);
        assert_eq!(cuts(10, &decl).len(), 4);
        // An output a lane holds one row of bounds none of its others.
        decl.outputs[0].axis = InputAxis::Lane;
        assert_eq!(cuts(64, &decl).len(), 1);
        assert_eq!(cuts(0, &decl).len(), 1);
    }

    /// A lane answers what it declares and refuses, by name, what it does not;
    /// a clip whose values make no whole frames is refused before it fires.
    #[test]
    fn a_lane_answers_its_declaration_by_name() {
        let lane = lane();
        assert_eq!(lane.input("x").unwrap().axis, InputAxis::Row);
        assert_eq!(lane.input_on(InputAxis::Voxel).unwrap().name, "mel");
        assert_eq!(lane.width("hidden"), Ok(8));
        assert_eq!(
            lane.input("y").err().as_deref(),
            Some("the `flow` lane takes no input `y`")
        );
        assert_eq!(
            lane.width("logits").err().as_deref(),
            Some("the `flow` lane writes no `logits`")
        );
        assert_eq!(
            lane.clip_shape(3, "mel", 10).err().as_deref(),
            Some("the `flow` lane's `mel` is 4 wide: 10 values do not make 3 frames")
        );
    }

    /// A clip fires each input in the shape its axis reads: a voxel input's
    /// frames as voxels, a row input's as rows.
    #[test]
    fn a_clip_shapes_each_input_by_its_axis() {
        let lane = lane();
        let dims = |name| lane.clip_shape(3, name, 12).map(|s| s.dims().to_vec());
        assert_eq!(dims("mel"), Ok(vec![3, 1, 1, 4]));
        assert_eq!(dims("x"), Ok(vec![3, 4]));
    }

    /// A piece is given its box of the clip and keeps its box of the frames it reads out.
    #[test]
    fn a_piece_reads_and_keeps_its_own_cells() {
        let cells = |start, extent| Cells { start, extent };
        let piece = ClipPiece {
            read: cells((1, 0, 1), (2, 2, 2)),
            kept: cells((3, 1, 0), (2, 1, 2)),
            at: (4, 1, 1),
        };
        assert_eq!(rows_of([3, 2, 3], &piece), [7, 8, 10, 11, 13, 14, 16, 17]);
        // Two frames of 2 by 3 cells, two values each.
        let read: Vec<f32> = (0..24u8).map(f32::from).collect();
        assert_eq!(
            cropped(read, [2, 3], &piece),
            [6.0, 7.0, 8.0, 9.0, 18.0, 19.0, 20.0, 21.0]
        );
    }

    /// A prefill within one fire is one piece; a longer one is cut every
    /// `most` rows, its last piece the rest; none is no piece.
    // The cuts are ranges of rows: one in a list is one piece, not its rows.
    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn a_causal_prefill_is_cut_every_fire() {
        assert_eq!(prefill_cuts(0, 8), vec![]);
        assert_eq!(prefill_cuts(15, 0), vec![0..15]);
        assert_eq!(prefill_cuts(15, 15), vec![0..15]);
        assert_eq!(prefill_cuts(15, 8), vec![0..8, 8..15]);
        assert_eq!(prefill_cuts(16, 8), vec![0..8, 8..16]);
        assert_eq!(prefill_cuts(5, 2), vec![0..2, 2..4, 4..5]);
    }
}
