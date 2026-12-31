//! The blocks a denoiser's lanes leave out, where its program states it reads
//! them (its meta's `skips`: `{"input", "blocks", "unconditional"}`): the lane
//! input a number a block binds, 1 where the block is left out; how many
//! blocks there are; and those its release's unconditional leaves out where a
//! request says nothing. A request names its own (`negative_skip_layers`, `[]`
//! for none), and skip-layer guidance (`skip_layer_guidance`): the prompt
//! denoised once more without `layers`, and pushed away from by `scale`. From
//! `start` to `stop` of the steps, both.

use compat::ApiError;
use compat::images::SkipLayerGuidance;
use serde::Deserialize;
use serde_json::Value;

use crate::video::invalid;

/// What a program states of the blocks its lanes may skip.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
struct Stated {
    input: String,
    blocks: u32,
    #[serde(default)]
    unconditional: Vec<u32>,
}

/// The skips a loop runs with: the input every lane binds, and what each of
/// a group's branches binds it as.
#[derive(Clone, Debug, PartialEq)]
pub struct Skips {
    pub input: String,
    blocks: u32,
    /// Those the unconditional skips.
    unconditional: Vec<u32>,
    /// Those the third branch skips, and the scale it is pushed away by.
    pub beside: Option<(Vec<u32>, f32)>,
    start: f32,
    stop: f32,
}

impl Skips {
    /// What `meta` states, as a request asks it (`negative`, `beside`), its
    /// unconditional run or not (`cfg`). `None` where the program states none.
    ///
    /// # Errors
    ///
    /// A request asks it of a program that states none, or a block it lacks,
    /// or an unconditional that isn't run.
    pub fn asked(
        meta: &Value,
        negative: Option<&[u32]>,
        beside: Option<&SkipLayerGuidance>,
        cfg: bool,
    ) -> Result<Option<Skips>, ApiError> {
        const NEGATIVE: &str = "negative_skip_layers";
        const BESIDE: &str = "skip_layer_guidance";
        let Some(stated) = meta.get("skips") else {
            let named = (negative.map(|_| NEGATIVE)).or(beside.map(|_| BESIDE));
            return match named {
                None => Ok(None),
                Some(key) => Err(invalid(
                    format!("`{key}` is not read by this model: its program skips no block"),
                    key,
                )),
            };
        };
        let stated = Stated::deserialize(stated)
            .map_err(|why| ApiError::openai_unservable(format!("the model's `skips`: {why}")))?;
        let held = |layers: &[u32], key: &str| match layers.iter().find(|&&l| l >= stated.blocks) {
            None => Ok(layers.to_vec()),
            Some(past) => Err(invalid(
                format!(
                    "`{key}` names the block {past}: this model's are 0 to {}",
                    stated.blocks - 1
                ),
                key,
            )),
        };
        if negative.is_some_and(|layers| !layers.is_empty()) && !cfg {
            return Err(invalid(
                format!(
                    "`{NEGATIVE}` is not read here: no negative runs beside the prompt but at a \
                     `guidance` past 1"
                ),
                NEGATIVE,
            ));
        }
        let unconditional = held(negative.unwrap_or(&stated.unconditional), NEGATIVE)?;
        let (start, stop) = beside.map_or((0.0, 1.0), |b| (b.start, b.stop));
        let beside = match beside.filter(|b| !b.layers.is_empty() && b.scale > 0.0) {
            None => None,
            Some(b) => Some((held(&b.layers, BESIDE)?, b.scale)),
        };
        Ok(Some(Skips {
            input: stated.input,
            blocks: stated.blocks,
            unconditional,
            beside,
            start,
            stop,
        }))
    }

    /// Whether step `i` of `steps` skips anything.
    #[must_use]
    pub fn at(&self, i: u32, steps: u32) -> bool {
        let at = f64::from(i) / f64::from(steps);
        f64::from(self.start) <= at && at < f64::from(self.stop)
    }

    /// What `branch` binds the input as, at a step that skips or doesn't.
    #[must_use]
    pub fn row(&self, branch: Branch, skipping: bool) -> Vec<f32> {
        let layers: &[u32] = match (branch, &self.beside) {
            _ if !skipping => &[],
            (Branch::Unconditional, _) => &self.unconditional,
            (Branch::Skipped, Some((layers, _))) => layers,
            _ => &[],
        };
        (0..self.blocks)
            .map(|block| f32::from(u8::from(layers.contains(&block))))
            .collect()
    }
}

/// What one of an item's groups denoises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Branch {
    /// Its prompt.
    Prompt,
    /// Its negative.
    Unconditional,
    /// Its prompt again, without some blocks.
    Skipped,
}

impl Branch {
    /// An item's, in the order its groups are laid.
    #[must_use]
    pub fn all(cfg: bool, skipped: bool) -> Vec<Branch> {
        let beside = [(cfg, Branch::Unconditional), (skipped, Branch::Skipped)];
        std::iter::once(Branch::Prompt)
            .chain(beside.into_iter().filter_map(|(run, b)| run.then_some(b)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn beside(layers: &[u32], scale: f32) -> SkipLayerGuidance {
        SkipLayerGuidance {
            layers: layers.to_vec(),
            scale,
            start: 0.0,
            stop: 0.5,
        }
    }

    #[test]
    fn a_request_s_skips_are_its_own_and_else_its_release_s() {
        let meta = json!({"skips": {"input": "skips", "blocks": 4, "unconditional": [2]}});
        let asked = |negative: Option<&[u32]>, beside: Option<&SkipLayerGuidance>, cfg| {
            Skips::asked(&meta, negative, beside, cfg)
        };
        let own = asked(None, None, true).unwrap().unwrap();
        assert_eq!(own.row(Branch::Unconditional, true), [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(own.row(Branch::Unconditional, false), [0.0; 4]);
        assert_eq!(own.row(Branch::Prompt, true), [0.0; 4]);
        let none = asked(Some(&[]), None, true).unwrap().unwrap();
        assert_eq!(none.row(Branch::Unconditional, true), [0.0; 4]);
        let third = asked(None, Some(&beside(&[1, 3], 2.5)), true)
            .unwrap()
            .unwrap();
        assert_eq!(third.row(Branch::Skipped, true), [0.0, 1.0, 0.0, 1.0]);
        assert_eq!([0, 4, 5].map(|i| third.at(i, 10)), [true, true, false]);

        let param = |refused: Result<Option<Skips>, ApiError>| {
            let refused = refused.expect_err("refused");
            (refused.status, refused.param().map(str::to_string))
        };
        let named = |key: &str| (400, Some(key.to_string()));
        assert_eq!(
            param(asked(Some(&[4]), None, true)),
            named("negative_skip_layers")
        );
        assert_eq!(
            param(asked(Some(&[1]), None, false)),
            named("negative_skip_layers")
        );
        assert_eq!(
            param(asked(None, Some(&beside(&[4], 1.0)), true)),
            named("skip_layer_guidance")
        );
        assert_eq!(
            param(Skips::asked(&json!({}), Some(&[]), None, true)),
            named("negative_skip_layers")
        );
        assert_eq!(Skips::asked(&json!({}), None, None, true).unwrap(), None);
    }
}
