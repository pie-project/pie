//! The flow-matching sampler, as a model's meta states it ([`Sampling`]):
//! Euler steps over the times the model's schedule reading lays out, each
//! step's guided and unguided velocities blended by the guidance weight,
//! CFG-Zero* where stated. The flow path ([`crate::flow`]) samples its mel
//! and latent speech ([`crate::latent`]) its patches through it.

use crate::sample::{Form, Held};
use inferlet::eta::prelude::*;
use inferlet::lane::Lane;
use serde::Deserialize;
use std::collections::BTreeMap;

/// How a flow samples: its Euler steps over the schedule (and the
/// schedule's shaping inputs past `steps`, as a sway), the guidance weight
/// and the form its release combines the velocities in ([`Form`],
/// [`crate::sample`]'s), CFG-Zero*: the unguided velocity first scaled by
/// its projection on the guided one, and the first `zero_init` share of the
/// times standing still; and the `dtype` its release holds the noise, the state, the time the
/// model reads and each step's sums in ([`Held`]).
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Sampling {
    pub steps: u32,
    pub guidance: f32,
    pub form: Form,
    pub dtype: Held,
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
        let (form, w, held) = (self.form, self.guidance, self.dtype);
        let dt = held.round(dt);
        for ((x, c), u) in x.iter_mut().zip(cond).zip(uncond) {
            *x = held.round(*x + held.round(dt * form.guide_held(*c, u * st, w, held)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_f32_held_step_is_the_plain_euler_sum() {
        let blend: Sampling = serde_json::from_value(
            serde_json::json!({"steps": 10, "guidance": 0.7, "form": "blend", "dtype": "f32"}),
        )
        .unwrap();
        let mut z = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            z ^= z << 13;
            z ^= z >> 7;
            z ^= z << 17;
            ((z >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 7.3
        };
        for _ in 0..4096 {
            let (c, u, dt) = (next(), next(), next());
            let mut x = [u];
            blend.step(&mut x, dt, &[c], &[u]);
            // Chatterbox's `x = x + dt * dphi_dt`, bit for bit.
            assert_eq!(
                x[0].to_bits(),
                (u + dt * ((1.0 + 0.7) * c - 0.7 * u)).to_bits()
            );
        }
    }

    #[test]
    fn a_half_held_flow_lands_each_sum_on_an_f16() {
        let h = Held::F16;
        assert_eq!(h.round(1.0 / 3.0), 0.333_251_95);
        assert_eq!(h.round(65519.0), 65504.0);
        assert_eq!(h.round(65520.0), f32::INFINITY);
        // ties to even: 2049 between 2048 and 2050, 2051 between 2050 and 2052
        assert_eq!((h.round(2049.0), h.round(2051.0)), (2048.0, 2052.0));
        // subnormals on the 2^-24 grid
        assert_eq!((h.round(1e-8), h.round(4.5e-8)), (0.0, 5.960_464_5e-8));
        assert_eq!(Held::Bf16.round(1.0 / 3.0), 0.333_984_38);
        assert_eq!(Held::Bf16.round(1.0 + 1.0 / 256.0), 1.0);
        let unstated = serde_json::json!({"steps": 10, "guidance": 2.0, "form": "push"});
        assert!(serde_json::from_value::<Sampling>(unstated).is_err());
        let half: Sampling = serde_json::from_value(
            serde_json::json!({"steps": 10, "guidance": 2.0, "form": "push", "dtype": "f16"}),
        )
        .unwrap();
        let full = Sampling {
            dtype: Held::F32,
            ..half.clone()
        };
        let (c, u) = ([0.3f32, -1.7, 2.2], [0.1f32, 0.4, -0.9]);
        let (mut a, mut b) = ([0.5f32, -0.25, 1.1].map(|x| h.round(x)), [0.0f32; 3]);
        b.copy_from_slice(&a);
        half.step(
            &mut a,
            0.031,
            &c.map(|x| h.round(x)),
            &u.map(|x| h.round(x)),
        );
        full.step(
            &mut b,
            0.031,
            &c.map(|x| h.round(x)),
            &u.map(|x| h.round(x)),
        );
        // torch's half sums: `pred - null` .. `* cfg` .. `pred +`, `dt * f0`, `y0 + dy`
        for (k, x) in a.iter().enumerate() {
            let r = |x: f32| h.round(x);
            let (ck, uk) = (r(c[k]), r(u[k]));
            let v = r(ck + r(r(ck - uk) * 2.0));
            let y = r(r([0.5f32, -0.25, 1.1][k]) + r(r(0.031) * v));
            assert_eq!(x.to_bits(), y.to_bits());
        }
        assert_ne!(a, b);
    }

    #[test]
    fn a_guided_step_combines_and_cfg_zero_star_projects_and_waits() {
        let plain: Sampling = serde_json::from_value(
            serde_json::json!({"steps": 10, "guidance": 2.0, "form": "push", "dtype": "f32"}),
        )
        .unwrap();
        let mut x = vec![1.0, 1.0];
        plain.step(&mut x, -0.5, &[2.0, 0.0], &[1.0, 1.0]);
        // v = c + 2 (c - u) = [4, -2]
        assert_eq!(x, [-1.0, 2.0]);
        assert!(plain.moves(1, 11));
        let star: Sampling = serde_json::from_value(serde_json::json!({
            "steps": 10, "guidance": 2.0, "form": "from_uncond", "dtype": "f32", "schedule": {"sway": 1.0},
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
