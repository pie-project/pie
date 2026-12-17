//! What a model publishes of itself to its guests ([`model::meta`]: the
//! JSON its program states, `program(..., meta = {...})`), read into what a
//! guest runs by: a draft head's depth and a block drafter's shape
//! (`draft`), a diffusion model's latent space (`latent`), noise schedule
//! (`schedule`) and what a prompt makes of its inputs (`conditions`). The
//! host reads none of it.
//!
//! [`model::meta`]: crate::pie::inferlet::model::meta

use serde_json::Value;

/// The bound model's meta, parsed: an empty object where it states none
/// or states it unreadably.
#[must_use]
pub fn meta_value() -> Value {
    serde_json::from_str(&crate::pie::inferlet::model::meta())
        .unwrap_or_else(|_| Value::Object(serde_json::Map::new()))
}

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

/// The shift one stream's sigma grid is built at (`schedule.stream_shifts`).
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

/// A prompt as the text reading `reading` writes it: tokenized by the
/// model's tokenizer `tokenizer` (`tokenizer.get`), cut or padded to
/// `tokens` ids, its output `output` read out: only the row of its last
/// token where `end_row` (where a CLIP pools), else every row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Encoding {
    pub reading: String,
    pub tokenizer: String,
    pub output: String,
    pub tokens: u32,
    pub end_row: bool,
}

/// What the denoiser's input `input` is made of from a prompt: `blocks` of
/// rows one after another, each block's encodings side by side and
/// zero-padded to `width` columns where one is given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Condition {
    pub input: String,
    pub blocks: Vec<Vec<Encoding>>,
    pub width: Option<u32>,
}

fn at<'a>(meta: &'a Value, path: &[&str]) -> Option<&'a Value> {
    path.iter().try_fold(meta, |v, key| v.get(key))
}

fn int(v: Option<&Value>) -> Option<u32> {
    u32::try_from(v?.as_u64()?).ok()
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "a stated float is read at the f32 the guest computes in"
)]
fn float(v: Option<&Value>) -> Option<f32> {
    v?.as_f64().map(|f| f as f32)
}

impl BlockDrafter {
    /// The block drafter `meta` states (`draft.block`: `rows`,
    /// `mask_token`, `proposals_from`), where it states one.
    #[must_use]
    pub fn of(meta: &Value) -> Option<BlockDrafter> {
        let block = at(meta, &["draft", "block"])?;
        Some(BlockDrafter {
            rows: int(block.get("rows")).filter(|&rows| rows > 0)?,
            mask_token: int(block.get("mask_token"))?,
            proposals_from: int(block.get("proposals_from"))?,
        })
    }
}

impl LatentSpace {
    /// The latent space `meta` states (`latent`: `channels`,
    /// `spatial_compression`, `temporal_compression`, `first_frames`),
    /// where it states one.
    #[must_use]
    pub fn of(meta: &Value) -> Option<LatentSpace> {
        let latent = meta.get("latent")?;
        Some(LatentSpace {
            channels: int(latent.get("channels"))?,
            spatial_compression: int(latent.get("spatial_compression"))?,
            temporal_compression: int(latent.get("temporal_compression"))?,
            first_frames: int(latent.get("first_frames"))?,
        })
    }
}

impl ScheduleFact {
    /// The schedule `meta` states (`schedule`: `kind`, `shift`,
    /// `train_steps`; `boundary`, `pinned_sigmas` and `stream_shifts`, a
    /// stream's name to its shift, where it has them), where it states one.
    #[must_use]
    pub fn of(meta: &Value) -> Option<ScheduleFact> {
        let schedule = meta.get("schedule")?;
        let kind = match schedule.get("kind")?.as_str()? {
            "flow" => ScheduleKind::Flow,
            "epsilon" => ScheduleKind::Epsilon,
            "v" => ScheduleKind::V,
            _ => return None,
        };
        let pinned_sigmas = match schedule.get("pinned_sigmas") {
            Some(Value::Array(sigmas)) => sigmas
                .iter()
                .map(|s| float(Some(s)))
                .collect::<Option<_>>()?,
            _ => Vec::new(),
        };
        let stream_shifts = match schedule.get("stream_shifts") {
            Some(Value::Object(shifts)) => shifts
                .iter()
                .map(|(lane, shift)| {
                    Some(StreamShift {
                        lane: lane.clone(),
                        shift: float(Some(shift))?,
                    })
                })
                .collect::<Option<_>>()?,
            _ => Vec::new(),
        };
        Some(ScheduleFact {
            kind,
            shift: float(schedule.get("shift"))?,
            train_steps: int(schedule.get("train_steps"))?,
            boundary: float(schedule.get("boundary")),
            pinned_sigmas,
            stream_shifts,
        })
    }
}

impl Encoding {
    fn of(e: &Value) -> Option<Encoding> {
        let text = |key: &str| e.get(key)?.as_str().map(str::to_string);
        Some(Encoding {
            reading: text("reading")?,
            tokenizer: text("tokenizer")?,
            output: text("output").unwrap_or_else(|| "hidden".to_string()),
            tokens: int(e.get("tokens")).filter(|&t| t > 0)?,
            end_row: match e.get("rows").and_then(Value::as_str) {
                None | Some("all") => false,
                Some("end") => true,
                Some(_) => return None,
            },
        })
    }
}

impl Condition {
    /// Each denoiser input a prompt makes that `meta` states
    /// (`conditions`: a list of `{input, blocks, width}`, each block a list
    /// of `{reading, tokenizer, output, tokens, rows}`), in the order it
    /// states them; empty where it states none, or one unreadably.
    #[must_use]
    pub fn all_of(meta: &Value) -> Vec<Condition> {
        let Some(Value::Array(conditions)) = meta.get("conditions") else {
            return Vec::new();
        };
        let read = |c: &Value| -> Option<Condition> {
            let blocks = c
                .get("blocks")?
                .as_array()?
                .iter()
                .map(|block| {
                    block
                        .as_array()?
                        .iter()
                        .map(Encoding::of)
                        .collect::<Option<Vec<_>>>()
                })
                .collect::<Option<Vec<_>>>()?;
            if blocks.is_empty() || blocks.iter().any(Vec::is_empty) {
                return None;
            }
            Some(Condition {
                input: c.get("input")?.as_str()?.to_string(),
                blocks,
                width: int(c.get("width")),
            })
        };
        conditions
            .iter()
            .map(read)
            .collect::<Option<_>>()
            .unwrap_or_default()
    }
}

/// How many tokens a chained draft head proposes in one pass, each fed the
/// one before it, as `meta` states (`draft.depth`); 0 where it states none.
#[must_use]
pub fn draft_depth_of(meta: &Value) -> u32 {
    int(at(meta, &["draft", "depth"])).unwrap_or(0)
}

/// How many tokens the model's own draft head proposes in one pass, each
/// fed the one before it: the leading entries of the `mtp.drafts` output
/// that are a chain, whatever width that output has. A guest drafting from
/// the head drafts at most this many a round. 0 for a model that states no
/// draft head.
#[must_use]
pub fn draft_depth() -> u32 {
    draft_depth_of(&meta_value())
}

/// The bound model's block drafter, where it states one and its deployment
/// serves it (its `reading` switch reads a `draft`); `None` for a model with
/// no block drafter (a chained head reads its drafts out as an output).
#[must_use]
pub fn draft_block() -> Option<BlockDrafter> {
    let served = crate::pie::inferlet::model::switches()
        .iter()
        .any(|s| s.name == "reading" && s.values.iter().any(|v| v == "draft"));
    served.then(|| BlockDrafter::of(&meta_value())).flatten()
}

/// The latent space the bound model denoises in, where it states one.
#[must_use]
pub fn latent() -> Option<LatentSpace> {
    LatentSpace::of(&meta_value())
}

/// The noise schedule the bound model was trained under, where it states
/// one (a model whose schedule is a reading states none).
#[must_use]
pub fn schedule() -> Option<ScheduleFact> {
    ScheduleFact::of(&meta_value())
}

/// Each input a prompt makes, in the order the model states them; empty
/// where it states none, its prompt the `text` reading's `hidden` rows.
#[must_use]
pub fn conditions() -> Vec<Condition> {
    Condition::all_of(&meta_value())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(json: &str) -> Value {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn a_block_drafter_is_read_from_its_draft_block() {
        let stated = meta(
            r#"{"draft": {"block": {"rows": 16, "mask_token": 151669, "proposals_from": 1}}}"#,
        );
        assert_eq!(
            BlockDrafter::of(&stated),
            Some(BlockDrafter {
                rows: 16,
                mask_token: 151_669,
                proposals_from: 1,
            })
        );
        let rowless = meta(r#"{"draft": {"block": {"mask_token": 1, "proposals_from": 1}}}"#);
        assert_eq!(BlockDrafter::of(&rowless), None, "no rows, no drafter");
        assert_eq!(BlockDrafter::of(&meta("{}")), None);
        assert_eq!(draft_depth_of(&stated), 0);
        assert_eq!(draft_depth_of(&meta(r#"{"draft": {"depth": 2}}"#)), 2);
    }

    #[test]
    fn a_latent_space_is_read_from_its_latent() {
        let stated = meta(
            r#"{"latent": {"channels": 32, "first_frames": 1, "spatial_compression": 8, "temporal_compression": 4}}"#,
        );
        assert_eq!(
            LatentSpace::of(&stated),
            Some(LatentSpace {
                channels: 32,
                spatial_compression: 8,
                temporal_compression: 4,
                first_frames: 1,
            })
        );
        let text = meta(r#"{"latent": {"channels": "32"}}"#);
        assert_eq!(
            LatentSpace::of(&text),
            None,
            "a value of another type is none"
        );
    }

    #[test]
    fn a_schedule_is_read_from_its_schedule() {
        let stated = meta(
            r#"{"schedule": {"boundary": 0.875, "kind": "flow", "pinned_sigmas": [1.0, 0.5],
                "shift": 3.1, "stream_shifts": {"audio": 3.0, "video": 12.0}, "train_steps": 1000}}"#,
        );
        assert_eq!(
            ScheduleFact::of(&stated),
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
        let bare = meta(r#"{"schedule": {"kind": "v", "shift": 1, "train_steps": 1000}}"#);
        let bare = ScheduleFact::of(&bare).unwrap();
        assert_eq!((bare.kind, bare.boundary), (ScheduleKind::V, None));
        assert!(bare.pinned_sigmas.is_empty() && bare.stream_shifts.is_empty());
    }

    #[test]
    fn conditions_are_read_in_the_order_stated() {
        let stated = meta(
            r#"{"conditions": [
                {"input": "context", "width": 4096, "blocks": [
                    [{"reading": "text", "tokenizer": "tokenizer", "output": "penultimate", "tokens": 77, "rows": "all"}],
                    [{"reading": "text_3", "tokenizer": "tokenizer_3", "tokens": 256}]]},
                {"input": "pooled", "blocks": [
                    [{"reading": "clip", "tokenizer": "tokenizer", "output": "hidden", "tokens": 77, "rows": "end"}]]}]}"#,
        );
        let conditions = Condition::all_of(&stated);
        assert_eq!(
            conditions
                .iter()
                .map(|c| c.input.as_str())
                .collect::<Vec<_>>(),
            ["context", "pooled"]
        );
        assert_eq!(conditions[0].width, Some(4096));
        assert_eq!(conditions[0].blocks[1][0].output, "hidden");
        assert!(!conditions[0].blocks[0][0].end_row && conditions[1].blocks[0][0].end_row);
        assert_eq!(conditions[1].width, None);
        let unreadable = meta(r#"{"conditions": [{"input": "x", "blocks": [[]]}]}"#);
        assert!(Condition::all_of(&unreadable).is_empty());
        assert!(Condition::all_of(&meta("{}")).is_empty());
    }
}
