//! What a model publishes of itself to its guests ([`model::meta`]: the
//! JSON its program states, `program(..., meta = {...})`), read into what a
//! guest runs by: a draft head's depth and a block drafter's shape
//! (`draft`), a diffusion model's latent space (`latent`), noise schedule
//! (`schedule`) and what a prompt makes of its inputs (`conditions`). The
//! host reads none of it.
//!
//! [`model::meta`]: crate::pie::inferlet::model::meta

use serde_json::Value;

/// The bound model's meta, parsed: an empty object where it states none.
///
/// # Errors
///
/// It states one that does not read as JSON, said with why.
pub fn meta_value() -> Result<Value, String> {
    meta_of(&crate::pie::inferlet::model::meta())
}

/// `text` read as a model's meta: an empty object where it is empty.
fn meta_of(text: &str) -> Result<Value, String> {
    if text.trim().is_empty() {
        return Ok(Value::Object(serde_json::Map::new()));
    }
    serde_json::from_str(text)
        .map_err(|why| format!("the model's meta does not read as JSON: {why}"))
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
    /// The denoiser's context rows attend only those of their own before
    /// them, the latents every row of their group (`context = "causal"`);
    /// else every row attends its group.
    pub causal_context: bool,
    /// What the denoiser reads unconditioned under guidance, where a request
    /// names no negative, is zeros where a prompt's inputs go (`negative =
    /// "zeros"`), not the empty prompt's; a negative named is its text's.
    pub zero_negative: bool,
    /// How the denoiser is guided (`guidance`).
    pub guidance: Guidance,
}

/// How a latent space's denoiser is guided (`latent.guidance`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Guidance {
    /// It reads the request's `guidance` as an input of its own
    /// (`"embedded"`): one pass a step, never beside an unconditional.
    Embedded,
    /// Free of a classifier (`"cfg"`): where `guidance` is past 1, each
    /// step denoises beside the unconditional and mixes the two.
    Cfg,
    /// Not at all (`"none"`): its release samples without guidance, distilled
    /// free of it, and its denoiser reads no `guidance`.
    Unguided,
}

/// The waveform a latent decodes to, where the model's VAE decodes audio:
/// `channels` interleaved channels at `sample_rate` Hz, one latent frame
/// covering the latent's `temporal_compression` samples; the `longest` sound
/// its release makes, in samples a channel, where it bounds one; and the
/// `window` its release denoises whatever sound is asked, in samples too, the
/// sound cut from its start, where it denoises one length alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioSpace {
    pub sample_rate: u32,
    pub channels: u32,
    pub longest: Option<u32>,
    pub window: Option<u32>,
}

/// The prediction target a schedule's velocity is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleKind {
    /// Rectified flow: `x <- x + (sigma' - sigma) · v`.
    Flow,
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
/// shifts by its latent's extent, read over the latent's cells: a
/// picture's latent pixels, a clip's voxels, `t · h · w`), `train_steps` scales the timestep axis,
/// `boundary` is the sigma a two-backbone family hands over at,
/// `pinned_sigmas` a distilled model's fixed sigma list, descending, without
/// the final 0 (empty when the guest builds its own), and `stream_shifts`
/// the shift of each stream a family advances on a schedule of its own.
/// `sigma_data` is the data's standard deviation a v-prediction model's
/// sigmas are preconditioned by (k-diffusion's `c_in`, `c_skip`, `c_out`),
/// where it states one.
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduleFact {
    pub kind: ScheduleKind,
    pub sigma_data: Option<f32>,
    pub shift: f32,
    pub train_steps: u32,
    pub boundary: Option<f32>,
    pub pinned_sigmas: Vec<f32>,
    pub stream_shifts: Vec<StreamShift>,
}

/// The solver a release's scheduler integrates its schedule with
/// (`sampling.solver`), as its scheduler config states it: a name, or an
/// object naming it (`kind`) with its parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solver {
    /// Euler steps of a flow's velocity (diffusers'
    /// `FlowMatchEulerDiscreteScheduler`): `"euler"`, and what a model
    /// stating no solver steps with.
    Euler,
    /// DPM-Solver++ 2M (k-diffusion's `sample_dpmpp_2m`) over a v model's
    /// sigmas: `"dpmpp_2m"`.
    Dpmpp2m,
    /// UniPC (diffusers' `UniPCMultistepScheduler`, `predict_x0`) over a
    /// flow's sigmas: `{"kind": "unipc", "order", "variant",
    /// "lower_order_final"}`, the config's `solver_order`, `solver_type`
    /// (`bh2`: `B(h) = e^h - 1`; `bh1`: `h`) and `lower_order_final`.
    UniPc {
        order: u32,
        bh2: bool,
        lower_order_final: bool,
    },
    /// The explicit midpoint rule over a flow (torchdiffeq's `midpoint`):
    /// `"midpoint"`, each of its steps two evaluations, the second half way
    /// along.
    Midpoint,
}

impl Solver {
    /// The solver `meta` states (`sampling.solver`); Euler where it states
    /// none.
    ///
    /// # Errors
    ///
    /// A solver this sampler does not step, or one stated without its
    /// parameters.
    pub fn of(meta: &Value) -> Result<Solver, String> {
        let Some(stated) = at(meta, &["sampling", "solver"]) else {
            return Ok(Solver::Euler);
        };
        let kind = stated
            .as_str()
            .or_else(|| stated.get("kind")?.as_str())
            .ok_or("`sampling.solver` is a solver's name, or an object naming it (`kind`)")?;
        match kind {
            "euler" => Ok(Solver::Euler),
            "dpmpp_2m" => Ok(Solver::Dpmpp2m),
            "midpoint" => Ok(Solver::Midpoint),
            "unipc" => {
                let stated = |key: &str| {
                    stated
                        .get(key)
                        .ok_or_else(|| format!("UniPC states its `{key}` (`sampling.solver`)"))
                };
                let order = int(Some(stated("order")?)).unwrap_or(0);
                if !(1..=2).contains(&order) {
                    return Err(format!(
                        "UniPC of order {order}: this sampler steps it to order 2"
                    ));
                }
                let bh2 = match stated("variant")?.as_str() {
                    Some("bh2") => true,
                    Some("bh1") => false,
                    _ => return Err("UniPC's `variant` is `bh1` or `bh2`".into()),
                };
                let lower_order_final = stated("lower_order_final")?
                    .as_bool()
                    .ok_or("UniPC's `lower_order_final` is true or false")?;
                Ok(Solver::UniPc {
                    order,
                    bh2,
                    lower_order_final,
                })
            }
            other => Err(format!(
                "`sampling.solver` names `{other}`; this sampler steps `euler`, `dpmpp_2m`, \
                 `unipc` and `midpoint`"
            )),
        }
    }
}

/// The solver the bound model's release samples with ([`Solver::of`]).
///
/// # Errors
///
/// As [`meta_value`] and [`Solver::of`].
pub fn solver() -> Result<Solver, String> {
    Solver::of(&meta_value()?)
}

/// Where a sample's noise starts against its grid's first flow sigma `s`
/// (`σ / (1 + σ)` of an epsilon schedule's `σ`), as the release's
/// scheduler config spaces its timesteps (`sampling.timestep_spacing`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    /// At the sigma, `noise · s`: a flow from pure noise (`s` = 1), and
    /// timesteps spaced `trailing` or `linspace`, or none stated.
    Sigma,
    /// At unit variance, `noise · sqrt(s² + (1 - s)²)`: timesteps spaced
    /// `leading`, whose first sits short of the last trained one, its
    /// sample still part signal (an epsilon scheduler's
    /// `init_noise_sigma`, `sqrt(σ² + 1)`, read as a flow's).
    UnitVariance,
}

impl Start {
    /// The start `meta` states (`sampling.timestep_spacing`).
    ///
    /// # Errors
    ///
    /// A spacing other than `leading`, `trailing` and `linspace`.
    pub fn of(meta: &Value) -> Result<Start, String> {
        match at(meta, &["sampling", "timestep_spacing"]).map(|v| v.as_str()) {
            None | Some(Some("trailing" | "linspace")) => Ok(Start::Sigma),
            Some(Some("leading")) => Ok(Start::UnitVariance),
            Some(other) => Err(format!(
                "`sampling.timestep_spacing` is `leading`, `trailing` or `linspace`, not {other:?}"
            )),
        }
    }

    /// The noise's scale at the first flow sigma `s`.
    #[must_use]
    pub fn scale(self, s: f32) -> f32 {
        match self {
            Start::Sigma => s,
            Start::UnitVariance => (s * s + (1.0 - s) * (1.0 - s)).sqrt(),
        }
    }
}

/// Where the bound model's samples start ([`Start::of`]).
///
/// # Errors
///
/// As [`meta_value`] and [`Start::of`].
pub fn start() -> Result<Start, String> {
    Start::of(&meta_value()?)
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
    /// `spatial_compression`, `temporal_compression`, `first_frames`, and
    /// `context` where it is `"causal"`, `negative` where it is `"zeros"`,
    /// and `guidance`, `"embedded"`, `"cfg"` or `"none"`), where it states one.
    ///
    /// # Errors
    ///
    /// A `negative` other than `"zeros"`; a `guidance` unstated, or neither
    /// `"embedded"`, `"cfg"` nor `"none"`: the space states how its release
    /// guides, never left to a default.
    pub fn of(meta: &Value) -> Result<Option<LatentSpace>, String> {
        let Some(latent) = meta.get("latent") else {
            return Ok(None);
        };
        let (
            Some(channels),
            Some(spatial_compression),
            Some(temporal_compression),
            Some(first_frames),
        ) = (
            int(latent.get("channels")),
            int(latent.get("spatial_compression")),
            int(latent.get("temporal_compression")),
            int(latent.get("first_frames")),
        )
        else {
            return Ok(None);
        };
        let zero_negative = match latent.get("negative") {
            None => false,
            Some(Value::String(said)) if said == "zeros" => true,
            Some(said) => {
                return Err(format!(
                    "the model's `latent.negative` is `zeros` where it states one, not {said}"
                ));
            }
        };
        let guidance = match latent.get("guidance") {
            None => {
                return Err("the model's latent space states no `latent.guidance` \
                            (`embedded`, `cfg` or `none`, as its release guides)"
                    .into());
            }
            Some(Value::String(said)) if said == "embedded" => Guidance::Embedded,
            Some(Value::String(said)) if said == "cfg" => Guidance::Cfg,
            Some(Value::String(said)) if said == "none" => Guidance::Unguided,
            Some(said) => {
                return Err(format!(
                    "the model's `latent.guidance` is `embedded`, `cfg` or `none`, not {said}"
                ));
            }
        };
        Ok(Some(LatentSpace {
            channels,
            spatial_compression,
            temporal_compression,
            first_frames,
            causal_context: latent.get("context").and_then(Value::as_str) == Some("causal"),
            zero_negative,
            guidance,
        }))
    }
}

impl AudioSpace {
    /// The waveform `meta` states (`audio`: `sample_rate`, `channels`,
    /// `longest` and `window`), where it states one.
    #[must_use]
    pub fn of(meta: &Value) -> Option<AudioSpace> {
        let audio = meta.get("audio")?;
        Some(AudioSpace {
            sample_rate: int(audio.get("sample_rate")).filter(|&r| r > 0)?,
            channels: int(audio.get("channels")).filter(|&c| c > 0)?,
            longest: int(audio.get("longest")),
            window: int(audio.get("window")).filter(|&w| w > 0),
        })
    }
}

impl ScheduleFact {
    /// The schedule `meta` states (`schedule`: `kind`, `shift`,
    /// `train_steps`; `sigma_data`, `boundary`, `pinned_sigmas` and `stream_shifts`, a
    /// stream's name to its shift, where it has them), where it states one.
    #[must_use]
    pub fn of(meta: &Value) -> Option<ScheduleFact> {
        let schedule = meta.get("schedule")?;
        let kind = match schedule.get("kind")?.as_str()? {
            "flow" => ScheduleKind::Flow,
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
            sigma_data: float(schedule.get("sigma_data")),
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
///
/// # Errors
///
/// The model's meta does not read ([`meta_value`]).
pub fn draft_depth() -> Result<u32, String> {
    Ok(draft_depth_of(&meta_value()?))
}

/// The bound model's block drafter, where it states one and its deployment
/// serves it (its `reading` switch reads a `draft`); `None` for a model with
/// no block drafter (a chained head reads its drafts out as an output).
///
/// # Errors
///
/// The model's meta does not read ([`meta_value`]).
pub fn draft_block() -> Result<Option<BlockDrafter>, String> {
    let served = crate::pie::inferlet::model::switches()
        .iter()
        .any(|s| s.name == "reading" && s.values.iter().any(|v| v == "draft"));
    if !served {
        return Ok(None);
    }
    Ok(BlockDrafter::of(&meta_value()?))
}

/// The latent space the bound model denoises in, where it states one.
///
/// # Errors
///
/// The model's meta does not read ([`meta_value`]), or its latent space
/// states a fact this does not read ([`LatentSpace::of`]).
pub fn latent() -> Result<Option<LatentSpace>, String> {
    LatentSpace::of(&meta_value()?)
}

/// The waveform the bound model's latent decodes to, where it states one.
///
/// # Errors
///
/// The model's meta does not read ([`meta_value`]).
pub fn audio() -> Result<Option<AudioSpace>, String> {
    Ok(AudioSpace::of(&meta_value()?))
}

/// Where a release's tokenizer cuts a prompt too long for it: the whole
/// sequence its template writes, at its end (`"end"`, keeping an `eos` it
/// ended with), or the prompt's own ids alone, the template's text after
/// the prompt kept whole (`"prompt"`), the sequence `tokens` in all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextCut {
    pub tokens: u32,
    pub span: CutSpan,
}

/// What a [`TextCut`] cuts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutSpan {
    End,
    Prompt,
}

/// Where the model's release cuts a prompt (`meta.text.max_tokens`, a
/// count of tokens or `"none"` where it cuts nowhere, and `meta.text.cut`
/// with a count, `"end"` or `"prompt"`): none where it cuts nowhere.
///
/// # Errors
///
/// The model's meta does not read ([`meta_value`]); it states no
/// `text.max_tokens`, one neither a count nor `"none"`, a count without
/// its `text.cut`, or a `text.cut` without a count: a model reading its
/// prompt through `text` states where and how its release cuts, never left
/// to a default.
pub fn text_cut() -> Result<Option<TextCut>, String> {
    cut_of(&meta_value()?)
}

fn cut_of(meta: &Value) -> Result<Option<TextCut>, String> {
    let cut = at(meta, &["text", "cut"]);
    let tokens = match at(meta, &["text", "max_tokens"]) {
        None => {
            return Err(
                "the model states no `text.max_tokens` (a count, or `none` where its \
                        release cuts nowhere)"
                    .into(),
            );
        }
        Some(Value::String(said)) if said == "none" => {
            return match cut {
                None => Ok(None),
                Some(cut) => Err(format!(
                    "`text.cut` is {cut}, but `text.max_tokens` is `none`: nothing is cut"
                )),
            };
        }
        Some(said) => int(Some(said)).filter(|&n| n > 0).ok_or_else(|| {
            format!("`text.max_tokens` is a count of tokens or `none`, not {said}")
        })?,
    };
    let span = match cut {
        Some(Value::String(said)) if said == "end" => CutSpan::End,
        Some(Value::String(said)) if said == "prompt" => CutSpan::Prompt,
        None => {
            return Err(format!(
                "the model cuts a prompt at {tokens} tokens (`text.max_tokens`) and states no \
                 `text.cut` (`end` or `prompt`, as its release cuts)"
            ));
        }
        Some(said) => return Err(format!("`text.cut` is `end` or `prompt`, not {said}")),
    };
    Ok(Some(TextCut { tokens, span }))
}

/// How the model's text encoder pads a prompt, where its release reads the
/// padding (`meta.text.pad`; `"none"` where it reads none, or masks its pads
/// out of both its text encoder and its denoiser): out to the next multiple of `multiple` rows
/// (no further than `text.max_tokens`), each pad the tokenizer's `pad`
/// token. No row attends a pad; a pad reads at its own index, or at
/// `position` where stated. Every row, the pads too, is the prompt's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextPad {
    pub multiple: u32,
    pub position: Option<u32>,
}

impl TextPad {
    /// The padding `meta` states: none where it states `"none"`; one
    /// unstated, or stated unreadably, is refused.
    pub fn of(meta: &Value) -> Result<Option<TextPad>, String> {
        let pad = match at(meta, &["text", "pad"]) {
            None => {
                return Err(
                    "the model states no `text.pad` (a `multiple`, or `none` where its \
                            release reads its prompt unpadded)"
                        .into(),
                );
            }
            Some(Value::String(said)) if said == "none" => return Ok(None),
            Some(pad) => pad,
        };
        let multiple = int(pad.get("multiple"))
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("`text.pad` states no `multiple` of rows: {pad}"))?;
        let position = match pad.get("position") {
            None => None,
            stated => Some(
                int(stated)
                    .ok_or_else(|| format!("`text.pad.position` is a row position, not {pad}"))?,
            ),
        };
        if let Some(key) = pad
            .as_object()
            .and_then(|o| o.keys().find(|k| *k != "multiple" && *k != "position"))
        {
            return Err(format!("`text.pad` states `{key}`, which is not read"));
        }
        Ok(Some(TextPad { multiple, position }))
    }

    /// The rows a prompt of `own` ids is read at: `own` padded out to the
    /// multiple, no further than `max` (where stated) nor short of `own`.
    #[must_use]
    pub fn rows(&self, own: u32, max: Option<u32>) -> u32 {
        let to = own.next_multiple_of(self.multiple);
        max.map_or(to, |max| to.min(max)).max(own)
    }
}

/// The reading that encodes a prompt for the denoiser, as `meta.text.reading`
/// names it: a model that states none is refused, no reading taken for it by
/// its name.
pub fn text_reading_of(meta: &Value) -> Result<String, String> {
    match at(meta, &["text", "reading"]) {
        Some(Value::String(name)) => Ok(name.clone()),
        Some(said) => Err(format!("`text.reading` is a reading's name, not {said}")),
        None => {
            Err("the model states no `text.reading`, the reading a prompt is encoded by".into())
        }
    }
}

/// The reading that encodes a prompt for the bound model's denoiser
/// ([`text_reading_of`]).
pub fn text_reading() -> Result<String, String> {
    text_reading_of(&meta_value()?)
}

/// The name of the tokenizer the `text` reading reads a prompt by, of the
/// model's `names`: the one `meta.text.tokenizer` states, else the model's
/// only one. A model of several states which (no first one, nor one by its
/// name, is taken for it), and a name it does not have is refused.
pub fn text_tokenizer_of(meta: &Value, names: &[String]) -> Result<String, String> {
    match at(meta, &["text", "tokenizer"]) {
        Some(Value::String(name)) if names.contains(name) => Ok(name.clone()),
        Some(Value::String(name)) => Err(format!(
            "`text.tokenizer` is `{name}`, which the model has not: it has {names:?}"
        )),
        Some(said) => Err(format!(
            "`text.tokenizer` is a tokenizer's name, not {said}"
        )),
        None => match names {
            [one] => Ok(one.clone()),
            [] => Err("the model has no tokenizer to read a prompt by".into()),
            _ => Err(format!(
                "the model has the tokenizers {names:?} and states no `text.tokenizer`, the \
                 one its `text` reading reads a prompt by"
            )),
        },
    }
}

/// The tokenizer the bound model's `text` reading reads a prompt by
/// ([`text_tokenizer_of`]).
pub fn text_tokenizer() -> Result<crate::tokenizer::Tokenizer, String> {
    let name = text_tokenizer_of(&meta_value()?, &crate::tokenizer::list())?;
    crate::tokenizer::get(&name)
        .ok_or_else(|| format!("the model lists the tokenizer `{name}` and gives none"))
}

/// How the bound model's text encoder pads a prompt ([`TextPad`]).
pub fn text_pad() -> Result<Option<TextPad>, String> {
    TextPad::of(&meta_value()?)
}

/// The noise schedule the bound model was trained under, where it states
/// one (a model whose schedule is a reading states none).
///
/// # Errors
///
/// The model's meta does not read ([`meta_value`]).
pub fn schedule() -> Result<Option<ScheduleFact>, String> {
    Ok(ScheduleFact::of(&meta_value()?))
}

/// Each input a prompt makes, in the order the model states them; empty
/// where it states none, its prompt the `text` reading's `hidden` rows.
///
/// # Errors
///
/// The model's meta does not read ([`meta_value`]).
pub fn conditions() -> Result<Vec<Condition>, String> {
    Ok(Condition::all_of(&meta_value()?))
}

#[cfg(test)]
mod meta_tests {
    use super::{Guidance, LatentSpace, meta_of};

    #[test]
    fn a_latent_space_states_how_it_is_guided_or_is_refused() {
        let space = |guidance: serde_json::Value| {
            let mut latent = serde_json::json!({
                "channels": 4, "spatial_compression": 8,
                "temporal_compression": 1, "first_frames": 1,
            });
            if !guidance.is_null() {
                latent["guidance"] = guidance;
            }
            LatentSpace::of(&serde_json::json!({ "latent": latent }))
                .map(|space| space.map(|space| space.guidance))
        };
        assert_eq!(space("embedded".into()), Ok(Some(Guidance::Embedded)));
        assert_eq!(space("cfg".into()), Ok(Some(Guidance::Cfg)));
        assert_eq!(space("none".into()), Ok(Some(Guidance::Unguided)));
        let why = space(serde_json::Value::Null).unwrap_err();
        assert!(why.contains("states no `latent.guidance`"), "{why}");
        let why = space("cfg-ish".into()).unwrap_err();
        assert!(why.contains("not \"cfg-ish\""), "{why}");
        assert_eq!(LatentSpace::of(&serde_json::json!({})), Ok(None));
    }

    #[test]
    fn a_meta_that_does_not_read_is_refused_with_why() {
        assert_eq!(meta_of(""), Ok(serde_json::json!({})));
        assert_eq!(
            meta_of("{\"format\": \"qwen3\"}"),
            Ok(serde_json::json!({"format": "qwen3"}))
        );
        let why = meta_of("{\"format\": ").unwrap_err();
        assert!(
            why.contains("does not read as JSON") && why.contains("EOF"),
            "{why}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_leading_schedule_starts_at_unit_variance_and_a_flow_at_its_sigma() {
        let of = |meta: Value| Start::of(&meta);
        assert_eq!(of(json!({})), Ok(Start::Sigma));
        let spaced = |s: &str| of(json!({"sampling": {"timestep_spacing": s}}));
        assert_eq!(spaced("trailing"), Ok(Start::Sigma));
        assert_eq!(spaced("leading"), Ok(Start::UnitVariance));
        assert!(spaced("karras").is_err());
        // a flow from pure noise starts at it either way
        assert_eq!(Start::UnitVariance.scale(1.0), 1.0);
        // diffusers' own at sdxl's 4 leading steps (t = 751 of 1000,
        // scaled-linear betas): its first sigma 4.1166983 and
        // `init_noise_sigma` 4.236414, in the flow's space over 1 + σ
        let sigma = 4.116_698_3_f32;
        let s = sigma / (1.0 + sigma);
        assert!((Start::UnitVariance.scale(s) - 4.236_414 / (1.0 + sigma)).abs() < 1e-6);
        // and at 50 (t = 981): 13.120416 and 13.158469
        let sigma = 13.120_416_f32;
        let at_50 = sigma / (1.0 + sigma);
        assert!((Start::UnitVariance.scale(at_50) - 13.158_469 / (1.0 + sigma)).abs() < 1e-6);
        assert_eq!(Start::Sigma.scale(s), s);
    }

    #[test]
    fn the_reading_a_prompt_is_encoded_by_is_the_one_named() {
        let read = |meta: Value| super::text_reading_of(&meta);
        assert_eq!(read(json!({"text": {"reading": "te"}})), Ok("te".into()));
        let why = read(json!({"text": {"max_tokens": 512}})).unwrap_err();
        assert!(why.contains("states no `text.reading`"), "{why}");
        let why = read(json!({"text": {"reading": 2}})).unwrap_err();
        assert!(why.contains("a reading's name"), "{why}");
    }

    #[test]
    fn the_text_readings_tokenizer_is_the_one_stated_else_the_models_only_one() {
        let names = |n: &[&str]| n.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let two = names(&["tokenizer", "tokenizer_2"]);
        let read = |meta: Value, names: &[String]| super::text_tokenizer_of(&meta, names);
        assert_eq!(read(json!({}), &names(&["t5"])), Ok("t5".into()));
        let why = read(json!({}), &two).unwrap_err();
        assert!(why.contains("states no `text.tokenizer`"), "{why}");
        let stated = json!({"text": {"tokenizer": "tokenizer"}});
        assert_eq!(read(stated, &two), Ok("tokenizer".into()));
        let why = read(json!({"text": {"tokenizer": "clip"}}), &two).unwrap_err();
        assert!(why.contains("which the model has not"), "{why}");
        let why = read(json!({"text": {"tokenizer": 2}}), &two).unwrap_err();
        assert!(why.contains("a tokenizer's name"), "{why}");
        let why = read(json!({}), &[]).unwrap_err();
        assert!(why.contains("no tokenizer"), "{why}");
    }

    #[test]
    fn a_stated_pad_pads_to_its_multiple_and_no_further_than_the_most_tokens() {
        let of = |meta: Value| TextPad::of(&meta);
        assert_eq!(of(json!({"text": {"pad": "none"}})), Ok(None));
        let why = of(json!({"text": {"max_tokens": 512}})).unwrap_err();
        assert!(why.contains("states no `text.pad`"), "{why}");
        let to_512 = of(json!({"text": {"pad": {"multiple": 512}}}))
            .unwrap()
            .unwrap();
        assert_eq!(to_512.position, None);
        assert_eq!(to_512.rows(16, Some(512)), 512);
        let by_80 = of(json!({"text": {"pad": {"multiple": 80, "position": 1}}}))
            .unwrap()
            .unwrap();
        assert_eq!(by_80.position, Some(1));
        assert_eq!(by_80.rows(80, None), 80);
        assert_eq!(by_80.rows(81, None), 160);
        assert_eq!(by_80.rows(4090, Some(4096)), 4096);
        for (pad, named) in [
            (json!({}), "`multiple`"),
            (json!({"multiple": 0}), "`multiple`"),
            (
                json!({"multiple": 8, "position": -1}),
                "`text.pad.position`",
            ),
            (json!({"multiple": 8, "side": "left"}), "`side`"),
        ] {
            let why = of(json!({"text": {"pad": pad}})).unwrap_err();
            assert!(why.contains(named), "{pad}: {why}");
        }
    }

    #[test]
    fn a_cut_is_stated_where_and_how_or_none() {
        let cut = |text: Value| cut_of(&json!({ "text": text }));
        let end = TextCut {
            tokens: 77,
            span: CutSpan::End,
        };
        assert_eq!(cut(json!({"max_tokens": 77, "cut": "end"})), Ok(Some(end)));
        let prompt = TextCut {
            tokens: 546,
            span: CutSpan::Prompt,
        };
        assert_eq!(
            cut(json!({"max_tokens": 546, "cut": "prompt"})),
            Ok(Some(prompt))
        );
        assert_eq!(cut(json!({"max_tokens": "none"})), Ok(None));
        for (text, named) in [
            (json!({"pad": "none"}), "states no `text.max_tokens`"),
            (json!({"max_tokens": 0, "cut": "end"}), "not 0"),
            (json!({"max_tokens": 77}), "states no `text.cut`"),
            (json!({"max_tokens": 77, "cut": "middle"}), "not \"middle\""),
            (
                json!({"max_tokens": "none", "cut": "end"}),
                "nothing is cut",
            ),
        ] {
            let why = cut(text.clone()).unwrap_err();
            assert!(why.contains(named), "{text}: {why}");
        }
    }
}
