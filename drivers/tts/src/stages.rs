//! Who speaks a clip, by an encoder gated by the clip's means: read in stages,
//! each over frames near its own alone, the means between them taken here, so a
//! clip of any length is read in passes that make what one pass would.

use crate::clip::{holds, pooled};
use crate::mel::Slaney;
use inferlet::eta::prelude::*;
use inferlet::lane::{Clip, Held, Lane};
use inferlet::model::InputAxis;
use serde::Deserialize;

/// The stages' readings: the `stem` over the clip's `mel`; `blocks`, whose
/// output `rows{i}` is what the block `i` of `count` makes of what the one
/// before it left, and `gates`, whose `gate{i}` is its gate, over the mean of
/// that; the `mix` of the blocks' rows, side by side; the `score` of each of
/// its rows beside the clip's mean and deviation; and the `voice` those pool to.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Staged {
    pub stem: String,
    pub blocks: String,
    pub gates: String,
    pub count: usize,
    pub mix: String,
    pub score: String,
    pub voice: String,
    pub mel: Slaney,
}

/// `output` of `reading` over a clip's `rows`, a row a frame: in as many
/// passes as it takes.
async fn read(reading: &str, output: &str, rows: &[f32], pipe: &Pipeline) -> Result<Vec<f32>> {
    let lane = Lane::of(reading)?;
    let input = lane.input_on(InputAxis::Voxel)?;
    let clip = Clip {
        rows: Held::Host(rows),
        extent: [rows.len() as u32 / input.width, 1, 1],
        made: 0,
    };
    let mut made = Vec::new();
    (lane.read(&input.name, clip, output, pipe, |part| {
        made.extend(part.values);
        Ok(())
    }))
    .await?;
    Ok(made)
}

/// `output` of `reading` over the one row `row`.
async fn once(reading: &str, output: &str, row: &[f32], pipe: &Pipeline) -> Result<Vec<f32>> {
    let lane = Lane::of(reading)?;
    let input = lane.input_on(InputAxis::Row)?;
    let made = lane
        .clip(1, &[(input.name.as_str(), row)], &[(output, 1)], pipe)
        .await?;
    Ok(made.concat())
}

impl Staged {
    /// Whether this deployment reads a clip of `samples`.
    ///
    /// # Errors
    ///
    /// A reading the model has not.
    pub fn holds(&self, samples: usize) -> Result<bool> {
        let frames = self.mel.frames(samples).max(1);
        Ok(holds(&self.stem, "rows", frames)?
            && holds(&self.blocks, "rows0", frames)?
            && holds(&self.mix, "rows", frames)?
            && holds(&self.score, "rows", frames)?)
    }

    /// The speaker of `samples`, at the mel's rate.
    ///
    /// # Errors
    ///
    /// A clip of no frame, or a fire the runtime refuses.
    pub async fn hear(&self, samples: &[f32], pipe: &Pipeline) -> Result<Vec<f32>> {
        let (mel, frames) = self.mel.rows(samples);
        if frames == 0 {
            return Err(format!("the clip is {} samples: too few", samples.len()));
        }
        let mut held = read(&self.stem, "rows", &mel, pipe).await?;
        let width = held.len() / frames;
        let mut beside = Vec::with_capacity(self.count);
        for i in 0..self.count {
            let made = read(&self.blocks, &format!("rows{i}"), &held, pipe).await?;
            let mean = &pooled(&made, &vec![0.0; made.len()], width, 0.0)[..width];
            let gate = once(&self.gates, &format!("gate{i}"), mean, pipe).await?;
            for (held, made) in held.chunks_mut(width).zip(made.chunks(width)) {
                for ((held, made), gate) in held.iter_mut().zip(made).zip(&gate) {
                    *held += made * gate;
                }
            }
            beside.push(held.clone());
        }
        let joined: Vec<f32> = (0..frames)
            .flat_map(|at| {
                beside
                    .iter()
                    .flat_map(move |rows| &rows[at * width..][..width])
            })
            .copied()
            .collect();
        drop(beside);
        let rows = read(&self.mix, "rows", &joined, pipe).await?;
        let width = rows.len() / frames;
        let whole = pooled(&rows, &vec![0.0; rows.len()], width, 1e-12);
        let beside: Vec<f32> = (rows.chunks(width))
            .flat_map(|row| row.iter().chain(&whole))
            .copied()
            .collect();
        let scores = read(&self.score, "rows", &beside, pipe).await?;
        once(
            &self.voice,
            "hidden",
            &pooled(&rows, &scores, width, 1e-12),
            pipe,
        )
        .await
    }
}
