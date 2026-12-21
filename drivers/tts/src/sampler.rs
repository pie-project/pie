//! The flow-matching sampler, as a model's meta states it ([`Sampling`]):
//! Euler steps over the times the model's schedule reading lays out, each
//! step's guided and unguided velocities blended by the guidance weight,
//! CFG-Zero* where stated. The flow path ([`crate::flow`]) samples its mel
//! and latent speech ([`crate::latent`]) its patches through it.

use crate::sample::Form;
use inferlet::eta::prelude::*;
use inferlet::lane::Lane;
use serde::Deserialize;
use std::collections::BTreeMap;

/// How a flow samples: its Euler steps over the schedule (and the
/// schedule's shaping inputs past `steps`, as a sway), the guidance weight
/// and the form its release combines the velocities in ([`Form`],
/// [`crate::sample`]'s), and
/// CFG-Zero*: the unguided velocity first scaled by its projection on the
/// guided one, and the first `zero_init` share of the times standing still.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Sampling {
    pub steps: u32,
    pub guidance: f32,
    pub form: Form,
    #[serde(default)]
    pub schedule: BTreeMap<String, f32>,
    #[serde(default)]
    pub zero_star: bool,
    #[serde(default)]
    pub zero_init: f32,
}

impl Sampling {
    /// The schedule `lane`'s times for the steps: `steps + 1` of them. Each
    /// input the lane takes past `steps` is the schedule's of its name.
    ///
    /// # Errors
    ///
    /// Steps the schedule's row does not hold, or an input it takes that
    /// the schedule does not state.
    pub async fn times(&self, lane: &Lane) -> Result<Vec<f32>> {
        let width = lane.width("t")?;
        if self.steps == 0 || self.steps >= width {
            return Err(format!(
                "{} steps: the schedule holds 1 to {}",
                self.steps,
                width - 1
            ));
        }
        let pass = lane.pass()?;
        pass.release_on_drop();
        for decl in &lane.decl.inputs {
            let value = if decl.name == "steps" {
                self.steps as f32
            } else {
                *self.schedule.get(&decl.name).ok_or_else(|| {
                    format!(
                        "the `{}` schedule takes `{}`, and the meta states none",
                        lane.reading, decl.name
                    )
                })?
            };
            pass.input(
                0,
                &decl.name,
                &Channel::from_shaped([1, 1], [value].as_slice()),
            )?;
        }
        let out = Channel::new([1, width], dtype::f32);
        pass.epilogue(move || out.put(intrinsics::output_rows(0, "t", 1)));
        let pipe = Pipeline::new();
        pass.submit(&pipe)?;
        let row = out.take_host::<Vec<f32>>().await?;
        pipe.close();
        Ok(row[..=self.steps as usize].to_vec())
    }

    /// Whether step `k` (from 1) of the steps between `times` times moves.
    #[must_use]
    pub fn moves(&self, k: usize, times: usize) -> bool {
        !self.zero_star || k > ((times as f32 * self.zero_init) as usize).max(1)
    }

    /// One Euler step of `x` by `dt` (the next time less this one), along
    /// the guided velocity `cond` and the unguided `uncond`.
    pub fn step(&self, x: &mut [f32], dt: f32, cond: &[f32], uncond: &[f32]) {
        let st = if self.zero_star {
            let dot: f32 = cond.iter().zip(uncond).map(|(c, u)| c * u).sum();
            let norm: f32 = uncond.iter().map(|u| u * u).sum::<f32>() + 1e-8;
            dot / norm
        } else {
            1.0
        };
        let (form, w) = (self.form, self.guidance);
        for ((x, c), u) in x.iter_mut().zip(cond).zip(uncond) {
            *x += dt * form.guide(*c, u * st, w);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_guided_step_combines_and_cfg_zero_star_projects_and_waits() {
        let plain: Sampling = serde_json::from_value(
            serde_json::json!({"steps": 10, "guidance": 2.0, "form": "push"}),
        )
        .unwrap();
        let mut x = vec![1.0, 1.0];
        plain.step(&mut x, -0.5, &[2.0, 0.0], &[1.0, 1.0]);
        // v = c + 2 (c - u) = [4, -2]
        assert_eq!(x, [-1.0, 2.0]);
        assert!(plain.moves(1, 11));
        let star: Sampling = serde_json::from_value(serde_json::json!({
            "steps": 10, "guidance": 2.0, "form": "from_uncond", "schedule": {"sway": 1.0},
            "zero_star": true, "zero_init": 0.04
        }))
        .unwrap();
        assert_eq!(star.schedule["sway"], 1.0);
        let mut y = vec![0.0];
        // st = (2 * 1) / 1, u' = 2: v = 2 + 2 (2 - 2) = 2
        star.step(&mut y, 1.0, &[2.0], &[1.0]);
        assert_eq!(y, [2.0]);
        assert!(!star.moves(1, 11) && star.moves(2, 11));
        let unstated = serde_json::json!({"steps": 10, "guidance": 2.0});
        assert!(serde_json::from_value::<Sampling>(unstated).is_err());
    }
}
