/// What an older package's `generation(...)` states of a generative model.
/// A program states the same by name (`model(..., facts = ...)`).
#[derive(Debug, Clone, PartialEq)]
pub struct Generative {
    pub latent: Option<LatentSpace>,
    pub schedule: Option<ScheduleFact>,
    /// Each denoiser input a prompt makes, by the input's name.
    pub conditions: Vec<(String, Condition)>,
}

/// What a denoiser input is made of from a prompt: blocks of rows one after
/// another, each block's encodings side by side, zero-padded to `width`
/// where one is stated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Condition {
    pub blocks: Vec<Vec<Encoding>>,
    pub width: Option<u32>,
}

/// A prompt as one text reading writes it: tokenized by the model's
/// tokenizer `tokenizer`, cut or padded to `tokens` ids, read out of the
/// reading's output `output`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Encoding {
    pub reading: String,
    pub tokenizer: String,
    pub output: String,
    pub tokens: u32,
    pub rows: Rows,
}

/// Which of an encoding's rows a condition takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rows {
    /// Every row.
    All,
    /// The row of the prompt's last token, its end of text.
    End,
}

impl Generative {
    /// These facts by the names a program states them by: `latent.*`,
    /// `schedule.*`, and a stream's shift as `schedule.stream_shift.<stream>`.
    #[must_use]
    pub fn facts(&self) -> crate::facts::Facts {
        use crate::facts::FactValue::{Float, Floats, Int, Text};
        let mut facts = Vec::new();
        let mut put = |name: &str, value| facts.push((name.to_string(), value));
        if let Some(l) = self.latent {
            put("latent.channels", Int(l.channels.into()));
            put(
                "latent.spatial_compression",
                Int(l.spatial_compression.into()),
            );
            put(
                "latent.temporal_compression",
                Int(l.temporal_compression.into()),
            );
            put("latent.first_frames", Int(l.first_frames.into()));
        }
        if let Some(s) = &self.schedule {
            let kind = match s.kind {
                ScheduleKind::Flow => "flow",
                ScheduleKind::Epsilon => "epsilon",
                ScheduleKind::V => "v",
            };
            put("schedule.kind", Text(kind.to_string()));
            put("schedule.shift", Float(s.shift.into()));
            put("schedule.train_steps", Int(s.train_steps.into()));
            if let Some(boundary) = s.boundary {
                put("schedule.boundary", Float(boundary.into()));
            }
            if !s.pinned_sigmas.is_empty() {
                let pinned = s.pinned_sigmas.iter().map(|&x| f64::from(x)).collect();
                put("schedule.pinned_sigmas", Floats(pinned));
            }
            for (stream, shift) in &s.stream_shifts {
                put(
                    &format!("schedule.stream_shift.{stream}"),
                    Float((*shift).into()),
                );
            }
        }
        facts.sort_by(|a, b| a.0.cmp(&b.0));
        facts
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LatentSpace {
    pub channels: u32,
    pub spatial_compression: u32,
    pub temporal_compression: u32,
    pub first_frames: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScheduleFact {
    pub kind: ScheduleKind,
    pub shift: f32,
    pub train_steps: u32,
    pub boundary: Option<f32>,
    pub pinned_sigmas: Vec<f32>,
    /// The shift a lane whose `stream` switch takes `value` advances at.
    pub stream_shifts: Vec<(String, f32)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScheduleKind {
    Flow,
    Epsilon,
    V,
}

impl ScheduleFact {
    /// A flow schedule's sigmas for `steps` steps over `rows` image rows, then 0: the pinned
    /// sigmas resampled to `steps`, else `1 - i / steps` under the (dynamic) shift. Step `i`
    /// feeds timestep `sigmas[i] · train_steps` and moves the latent by
    /// `(sigmas[i + 1] - sigmas[i]) · velocity`.
    pub fn flow_sigmas(&self, steps: u32, rows: Option<u32>) -> Result<Vec<f32>, String> {
        if self.kind != ScheduleKind::Flow {
            return Err(format!(
                "a flow schedule integrates; this one is {:?}",
                self.kind
            ));
        }
        let steps = steps.max(1);
        let mut sigmas: Vec<f32> = if self.pinned_sigmas.is_empty() {
            let shift = match rows {
                Some(rows) if self.shift > 0.0 => dynamic_shift(rows, self.shift),
                _ => self.shift,
            };
            (0..steps)
                .map(|i| {
                    let sigma = 1.0 - i as f32 / steps as f32;
                    if shift <= 0.0 || shift == 1.0 {
                        sigma
                    } else {
                        shift * sigma / (1.0 + (shift - 1.0) * sigma)
                    }
                })
                .collect()
        } else {
            let pinned = &self.pinned_sigmas;
            if pinned.len() == steps as usize || pinned.len() < 2 {
                pinned.clone()
            } else {
                (0..steps as usize)
                    .map(|i| {
                        let at = i as f32 * (pinned.len() - 1) as f32 / (steps.max(2) - 1) as f32;
                        let lo = at.floor() as usize;
                        let hi = (lo + 1).min(pinned.len() - 1);
                        let frac = at - lo as f32;
                        pinned[lo] * (1.0 - frac) + pinned[hi] * frac
                    })
                    .collect()
            }
        };
        sigmas.push(0.0);
        Ok(sigmas)
    }
}

/// The shift of a schedule's base `mu` at `rows` image rows (inferlet `dynamic_shift`).
fn dynamic_shift(rows: u32, base_mu: f32) -> f32 {
    const BASE_ROWS: f32 = 256.0;
    const MAX_ROWS: f32 = 4096.0;
    const MAX_MU: f32 = 1.15;
    let slope = (MAX_MU - base_mu) / (MAX_ROWS - BASE_ROWS);
    (slope * rows as f32 + (base_mu - slope * BASE_ROWS)).exp()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::facts::FactValue::{Float, Floats, Int, Text};

    #[test]
    fn a_package_s_generative_facts_are_named_as_a_program_states_them() {
        let generative = Generative {
            latent: Some(LatentSpace {
                channels: 16,
                spatial_compression: 8,
                temporal_compression: 4,
                first_frames: 1,
            }),
            schedule: Some(ScheduleFact {
                kind: ScheduleKind::Flow,
                shift: 3.0,
                train_steps: 1000,
                boundary: Some(0.875),
                pinned_sigmas: vec![1.0, 0.5],
                stream_shifts: vec![("video".into(), 12.0)],
            }),
            conditions: Vec::new(),
        };
        let named = |name: &str, value| (name.to_string(), value);
        assert_eq!(
            generative.facts(),
            vec![
                named("latent.channels", Int(16)),
                named("latent.first_frames", Int(1)),
                named("latent.spatial_compression", Int(8)),
                named("latent.temporal_compression", Int(4)),
                named("schedule.boundary", Float(0.875)),
                named("schedule.kind", Text("flow".into())),
                named("schedule.pinned_sigmas", Floats(vec![1.0, 0.5])),
                named("schedule.shift", Float(3.0)),
                named("schedule.stream_shift.video", Float(12.0)),
                named("schedule.train_steps", Int(1000)),
            ]
        );
        let none = Generative {
            latent: None,
            schedule: None,
            conditions: Vec::new(),
        };
        assert!(none.facts().is_empty());
    }
}
