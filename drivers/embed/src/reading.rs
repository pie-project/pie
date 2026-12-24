//! Which reading of the model takes a picture's pixels, found by its lane's
//! shape. The reading that sees a picture takes its pixels alone and writes
//! its `embeddings` ([`Reading::sees`]); the rows it makes of them, a
//! `patch`-pixel square each and the `plus` rows of its own past them, are
//! its to make; `compat::look` reads the size they are read at out of the
//! model's meta.
//!
//! Pictures go to the device in groups, as texts do; `patch` and `plus`,
//! where the meta states them, count a picture's rows for its group
//! (unstated, a picture is a fire's own).

use inferlet::model::{self, InputAxis, LaneDecl};

/// One reading of the model: the switch that selects it (none for a model
/// of one path) and its lane.
pub struct Reading {
    pub switch: Option<(String, String)>,
    pub lane: LaneDecl,
}

impl Reading {
    /// Every reading the model binds, one a value of each switch it states;
    /// its one lane where it states none.
    pub fn all() -> Vec<Reading> {
        let switches = model::switches();
        if switches.is_empty() {
            return model::lane_of(&[])
                .map(|lane| Reading { switch: None, lane })
                .into_iter()
                .collect();
        }
        switches
            .iter()
            .flat_map(|decl| {
                decl.values.iter().filter_map(|value| {
                    model::lane_of(&[(decl.name.as_str(), value.as_str())])
                        .ok()
                        .map(|lane| Reading {
                            switch: Some((decl.name.clone(), value.clone())),
                            lane,
                        })
                })
            })
            .collect()
    }

    /// Its `embeddings` output's width, where it writes one.
    pub fn width(&self) -> Option<u32> {
        self.output("embeddings")
    }

    /// The width of its output `name`, where it writes one (a reranker's
    /// `logits` or `scores`).
    pub fn output(&self, name: &str) -> Option<u32> {
        self.lane
            .outputs
            .iter()
            .find(|o| o.name == name)
            .map(|o| o.width)
    }

    /// Whether it reads tokens.
    pub fn embeds(&self) -> bool {
        self.lane.embeds
    }

    /// The input it reads a picture's pixels by: its one input, of three
    /// channels on the voxel axis.
    pub fn pixels(&self) -> Option<&str> {
        match self.lane.inputs.as_slice() {
            [input] if input.axis == InputAxis::Voxel && input.width == 3 => {
                Some(input.name.as_str())
            }
            _ => None,
        }
    }

    /// Whether it sees a picture: it takes the pixels and writes
    /// `embeddings`.
    pub fn sees(&self) -> bool {
        self.pixels().is_some() && self.width().is_some()
    }
}
