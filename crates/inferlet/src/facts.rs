//! The facts a model states by name ([`model::facts`]), read into what a
//! guest runs by: a block drafter's shape (`draft.*`), a diffusion model's
//! latent space (`latent.*`) and noise schedule (`schedule.*`). The host
//! names none of them but `draft.*`; the program states the rest
//! (`model(..., facts = ...)`).
//!
//! [`model::facts`]: crate::pie::inferlet::model::facts

pub use crate::pie::inferlet::model::{Fact, FactValue, facts};

/// What a guest needs to seed a block drafter's draft pass: the rows one
/// pass carries (the anchor and `rows - 1` mask slots), the id every row but
/// the first carries in, and the first row whose readout is a proposal (1
/// when the anchor row proposes nothing, 0 when every row does). Facts the
/// head was trained at, not policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockDrafter {
    pub rows: u32,
    pub mask_token: u32,
    pub proposals_from: u32,
}

/// The VAE's `[t, h, w, channels]` latent; latent frame 0 covers
/// `first_frames` pixel frames, each later one `temporal_compression`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatentSpace {
    pub channels: u32,
    pub spatial_compression: u32,
    pub temporal_compression: u32,
    pub first_frames: u32,
}

/// The prediction target a schedule's velocity is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleKind {
    /// Rectified flow: `x <- x + (sigma' - sigma) · v`.
    Flow,
    /// Epsilon prediction.
    Epsilon,
    /// v-prediction.
    V,
}

/// The shift one stream's sigma grid is built at (`schedule.stream_shift.<lane>`).
#[derive(Clone, Debug, PartialEq)]
pub struct StreamShift {
    /// A `stream` switch value.
    pub lane: String,
    pub shift: f32,
}

/// The noise schedule the denoiser was trained under: `shift` is the
/// trained timestep shift (1.0 = none; a flow model's base `mu` when it
/// shifts by token count), `train_steps` scales the timestep axis,
/// `boundary` is the sigma a two-backbone family hands over at,
/// `pinned_sigmas` a distilled model's fixed sigma list, descending, without
/// the final 0 (empty when the guest builds its own), and `stream_shifts`
/// the shift of each stream a family advances on a schedule of its own.
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduleFact {
    pub kind: ScheduleKind,
    pub shift: f32,
    pub train_steps: u32,
    pub boundary: Option<f32>,
    pub pinned_sigmas: Vec<f32>,
    pub stream_shifts: Vec<StreamShift>,
}

/// The value of the fact `name` among `facts`.
#[must_use]
pub fn find<'a>(facts: &'a [Fact], name: &str) -> Option<&'a FactValue> {
    facts.iter().find(|f| f.name == name).map(|f| &f.value)
}

/// The fact `name` the bound model states.
#[must_use]
pub fn fact(name: &str) -> Option<FactValue> {
    facts()
        .into_iter()
        .find(|f| f.name == name)
        .map(|f| f.value)
}

fn int(facts: &[Fact], name: &str) -> Option<u32> {
    match find(facts, name)? {
        FactValue::Int(i) => u32::try_from(*i).ok(),
        _ => None,
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "a stated float is read at the f32 the guest computes in"
)]
fn float(facts: &[Fact], name: &str) -> Option<f32> {
    match find(facts, name)? {
        FactValue::Float(f) => Some(*f as f32),
        #[expect(clippy::cast_precision_loss, reason = "a stated count read as a float")]
        FactValue::Int(i) => Some(*i as f32),
        _ => None,
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "stated floats are read at the f32 the guest computes in"
)]
fn floats(facts: &[Fact], name: &str) -> Option<Vec<f32>> {
    match find(facts, name)? {
        FactValue::Floats(fs) => Some(fs.iter().map(|&f| f as f32).collect()),
        FactValue::Ints(is) => Some(is.iter().map(|&i| i as f32).collect()),
        _ => None,
    }
}

impl BlockDrafter {
    /// The block drafter `facts` state (`draft.rows`, `draft.mask_token`,
    /// `draft.proposals_from`), where they state one.
    #[must_use]
    pub fn of(facts: &[Fact]) -> Option<BlockDrafter> {
        Some(BlockDrafter {
            rows: int(facts, "draft.rows").filter(|&rows| rows > 0)?,
            mask_token: int(facts, "draft.mask_token")?,
            proposals_from: int(facts, "draft.proposals_from")?,
        })
    }
}

impl LatentSpace {
    /// The latent space `facts` state (`latent.channels`,
    /// `latent.spatial_compression`, `latent.temporal_compression`,
    /// `latent.first_frames`), where they state one.
    #[must_use]
    pub fn of(facts: &[Fact]) -> Option<LatentSpace> {
        Some(LatentSpace {
            channels: int(facts, "latent.channels")?,
            spatial_compression: int(facts, "latent.spatial_compression")?,
            temporal_compression: int(facts, "latent.temporal_compression")?,
            first_frames: int(facts, "latent.first_frames")?,
        })
    }
}

impl ScheduleFact {
    /// The schedule `facts` state (`schedule.kind`, `schedule.shift`,
    /// `schedule.train_steps`; `schedule.boundary`, `schedule.pinned_sigmas`
    /// and `schedule.stream_shift.<stream>` where it has them), where they
    /// state one.
    #[must_use]
    pub fn of(facts: &[Fact]) -> Option<ScheduleFact> {
        let kind = match find(facts, "schedule.kind")? {
            FactValue::Text(kind) => match kind.as_str() {
                "flow" => ScheduleKind::Flow,
                "epsilon" => ScheduleKind::Epsilon,
                "v" => ScheduleKind::V,
                _ => return None,
            },
            _ => return None,
        };
        Some(ScheduleFact {
            kind,
            shift: float(facts, "schedule.shift")?,
            train_steps: int(facts, "schedule.train_steps")?,
            boundary: float(facts, "schedule.boundary"),
            pinned_sigmas: floats(facts, "schedule.pinned_sigmas").unwrap_or_default(),
            stream_shifts: facts
                .iter()
                .filter_map(|f| {
                    let lane = f.name.strip_prefix("schedule.stream_shift.")?;
                    Some(StreamShift {
                        lane: lane.to_string(),
                        shift: float(facts, &f.name)?,
                    })
                })
                .collect(),
        })
    }
}

/// The bound model's block drafter, where it has one; `None` for a model
/// with no block drafter (a chained head reads its drafts out as an output).
#[must_use]
pub fn draft_block() -> Option<BlockDrafter> {
    BlockDrafter::of(&facts())
}

/// The latent space the bound model denoises in, where it states one.
#[must_use]
pub fn latent() -> Option<LatentSpace> {
    LatentSpace::of(&facts())
}

/// The noise schedule the bound model was trained under, where it states
/// one (a model whose schedule is a reading states none).
#[must_use]
pub fn schedule() -> Option<ScheduleFact> {
    ScheduleFact::of(&facts())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stated(facts: &[(&str, FactValue)]) -> Vec<Fact> {
        facts
            .iter()
            .map(|(name, value)| Fact {
                name: (*name).to_string(),
                value: value.clone(),
            })
            .collect()
    }

    #[test]
    fn a_block_drafter_is_read_from_its_draft_facts() {
        let facts = stated(&[
            ("draft.mask_token", FactValue::Int(151_669)),
            ("draft.proposals_from", FactValue::Int(1)),
            ("draft.rows", FactValue::Int(16)),
        ]);
        assert_eq!(
            BlockDrafter::of(&facts),
            Some(BlockDrafter {
                rows: 16,
                mask_token: 151_669,
                proposals_from: 1,
            })
        );
        assert_eq!(BlockDrafter::of(&facts[..2]), None, "no rows, no drafter");
        assert_eq!(BlockDrafter::of(&[]), None);
    }

    #[test]
    fn a_latent_space_is_read_from_its_latent_facts() {
        let facts = stated(&[
            ("latent.channels", FactValue::Int(32)),
            ("latent.first_frames", FactValue::Int(1)),
            ("latent.spatial_compression", FactValue::Int(8)),
            ("latent.temporal_compression", FactValue::Int(4)),
        ]);
        assert_eq!(
            LatentSpace::of(&facts),
            Some(LatentSpace {
                channels: 32,
                spatial_compression: 8,
                temporal_compression: 4,
                first_frames: 1,
            })
        );
        let text = stated(&[("latent.channels", FactValue::Text("32".into()))]);
        assert_eq!(
            LatentSpace::of(&text),
            None,
            "a fact of another type is none"
        );
    }

    #[test]
    fn a_schedule_is_read_from_its_schedule_facts() {
        let facts = stated(&[
            ("schedule.boundary", FactValue::Float(0.875)),
            ("schedule.kind", FactValue::Text("flow".into())),
            ("schedule.pinned_sigmas", FactValue::Floats(vec![1.0, 0.5])),
            ("schedule.shift", FactValue::Float(f64::from(3.1_f32))),
            ("schedule.stream_shift.audio", FactValue::Float(3.0)),
            ("schedule.stream_shift.video", FactValue::Float(12.0)),
            ("schedule.train_steps", FactValue::Int(1000)),
        ]);
        assert_eq!(
            ScheduleFact::of(&facts),
            Some(ScheduleFact {
                kind: ScheduleKind::Flow,
                shift: 3.1,
                train_steps: 1000,
                boundary: Some(0.875),
                pinned_sigmas: vec![1.0, 0.5],
                stream_shifts: vec![
                    StreamShift {
                        lane: "audio".into(),
                        shift: 3.0,
                    },
                    StreamShift {
                        lane: "video".into(),
                        shift: 12.0,
                    },
                ],
            })
        );
        let bare = stated(&[
            ("schedule.kind", FactValue::Text("v".into())),
            ("schedule.shift", FactValue::Int(1)),
            ("schedule.train_steps", FactValue::Int(1000)),
        ]);
        let bare = ScheduleFact::of(&bare).unwrap();
        assert_eq!((bare.kind, bare.boundary), (ScheduleKind::V, None));
        assert!(bare.pinned_sigmas.is_empty() && bare.stream_shifts.is_empty());
    }
}
