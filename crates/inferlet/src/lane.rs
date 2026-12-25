//! A model's lane by its reading (and stream): what it takes and writes,
//! a pass switched to it, one fire of it over bound inputs, the one
//! token a marker encodes to, and where a causal prefill is cut into fires.

use core::ops::Range;

use eta_dsl::{IntoConst, Shape};

use crate::eta::{Channel, ForwardPass, HeardRun, Pipeline, Run, dtype, intrinsics};
use crate::model::{self, InputAxis, InputDecl, LaneDecl};
use crate::{Context, Result};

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
        let mut switches = vec![("reading".to_string(), self.reading.clone())];
        switches.extend(self.stream.clone().map(|s| ("stream".to_string(), s)));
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

    /// The shape `frames` frames of input `name` (`len` values) are fired
    /// in: a voxel input's frames as voxels (`[frames, 1, 1, width]`), any
    /// other's as rows (`[frames, width]`).
    fn clip_shape(&self, frames: u32, name: &str, len: usize) -> Result<Shape> {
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

/// The one token `text`, a marker, encodes to.
pub fn one(text: &str) -> Result<u32> {
    match model::encode(text).as_slice() {
        [id] => Ok(*id),
        ids => Err(format!("`{text}` encodes to {ids:?}, not one marker")),
    }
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
    use crate::model::OutputDecl;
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
