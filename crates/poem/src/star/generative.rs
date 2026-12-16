use std::fmt;

use allocative::Allocative;
use starlark::any::ProvidesStaticType;
use starlark::environment::GlobalsBuilder;
use starlark::starlark_simple_value;
use starlark::values::ValueLike;
use starlark::values::float::UnpackFloat;
use starlark::values::list::UnpackList;
use starlark::values::none::NoneOr;
use starlark::values::tuple::UnpackTuple;
use starlark::values::{NoSerialize, StarlarkValue, UnpackValue, Value};
use starlark_derive::{starlark_module, starlark_value};

use crate::generative::{
    Condition, Encoding, Generative, LatentSpace, Rows, ScheduleFact, ScheduleKind,
};

/// A fact of a generative model a layout states.
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub(crate) struct Stated(#[allocative(skip)] pub(crate) Fact);

#[derive(Debug, Clone)]
pub(crate) enum Fact {
    Latent(LatentSpace),
    Schedule(ScheduleFact),
    Generative(Generative),
    Encoding(Encoding),
    Condition(Condition),
}

starlark_simple_value!(Stated);

impl fmt::Display for Stated {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

#[starlark_value(type = "generative_fact")]
impl<'v> StarlarkValue<'v> for Stated {}

macro_rules! fact_of {
    ($vis:vis $fn:ident, $variant:ident, $t:ty, $what:literal) => {
        $vis fn $fn(v: Value<'_>) -> anyhow::Result<$t> {
            match v.downcast_ref::<Stated>() {
                Some(Stated(Fact::$variant(t))) => Ok(t.clone()),
                _ => Err(anyhow::anyhow!(
                    concat!($what, " was wanted, not {}"),
                    v.get_type()
                )),
            }
        }
    };
}

fact_of!(pub(crate) latent_of, Latent, LatentSpace, "a latent space");
fact_of!(schedule_of, Schedule, ScheduleFact, "a schedule");
fact_of!(pub(crate) generative_of, Generative, Generative, "a generative model's facts");
fact_of!(encoding_of, Encoding, Encoding, "an `encoded(...)`");
fact_of!(pub(crate) condition_of, Condition, Condition, "a `condition(...)`");

use crate::star::bind::word as spelled;

#[starlark_module]
pub(crate) fn generative(builder: &mut GlobalsBuilder) {
    /// The latent space a model denoises in.
    fn latent_space(
        #[starlark(require = named)] channels: u32,
        #[starlark(require = named)] spatial_compression: u32,
        #[starlark(require = named)] temporal_compression: u32,
        #[starlark(require = named)] first_frames: u32,
    ) -> anyhow::Result<Stated> {
        Ok(Stated(Fact::Latent(LatentSpace {
            channels,
            spatial_compression,
            temporal_compression,
            first_frames,
        })))
    }

    /// The noise schedule a model was trained on.
    fn schedule(
        #[starlark(require = pos)] kind: &str,
        #[starlark(require = named)] shift: UnpackFloat,
        #[starlark(require = named)] train_steps: u32,
        #[starlark(require = named, default = UnpackList::default())] pinned_sigmas: UnpackList<
            UnpackFloat,
        >,
        #[starlark(require = named, default = UnpackList::default())] stream_shifts: UnpackList<
            UnpackTuple<Value<'_>>,
        >,
    ) -> anyhow::Result<Stated> {
        let stream_shifts = stream_shifts
            .items
            .into_iter()
            .map(|pair| match pair.items[..] {
                [s, x] => {
                    let s = s
                        .unpack_str()
                        .ok_or_else(|| anyhow::anyhow!("a stream is named"))?;
                    let x = UnpackFloat::unpack_value_err(x).map_err(|e| anyhow::anyhow!("{e}"))?;
                    Ok((s.to_string(), x.0 as f32))
                }
                _ => Err(anyhow::anyhow!(
                    "a stream's shift is a (stream, shift) pair"
                )),
            })
            .collect::<anyhow::Result<_>>()?;
        Ok(Stated(Fact::Schedule(ScheduleFact {
            kind: spelled(
                kind,
                "a schedule",
                &[
                    ("flow", ScheduleKind::Flow),
                    ("epsilon", ScheduleKind::Epsilon),
                    ("v", ScheduleKind::V),
                ],
            )?,
            shift: shift.0 as f32,
            train_steps,
            boundary: None,
            pinned_sigmas: pinned_sigmas
                .items
                .into_iter()
                .map(|s| s.0 as f32)
                .collect(),
            stream_shifts,
        })))
    }

    /// A prompt as the text reading `reading` writes it: tokenized by the
    /// model's tokenizer `tokenizer` (the field of its state that holds it),
    /// cut or padded to `tokens` ids as its release's pipeline does, its
    /// `output` read out: every row, or the row of its last token
    /// (`rows = "end"`), where a CLIP pools.
    fn encoded(
        #[starlark(require = pos)] reading: &str,
        #[starlark(require = named)] tokenizer: &str,
        #[starlark(require = named)] tokens: u32,
        #[starlark(require = named, default = "hidden")] output: &str,
        #[starlark(require = named, default = "all")] rows: &str,
    ) -> anyhow::Result<Stated> {
        if tokens == 0 {
            anyhow::bail!("`encoded({reading:?}, ...)`: a prompt is at least one token");
        }
        Ok(Stated(Fact::Encoding(Encoding {
            reading: reading.to_string(),
            tokenizer: tokenizer.to_string(),
            output: output.to_string(),
            tokens,
            rows: spelled(
                rows,
                "an encoding's rows",
                &[("all", Rows::All), ("end", Rows::End)],
            )?,
        })))
    }

    /// What a denoiser input is made of from a prompt: `blocks` of rows one
    /// after another, each a list of `encoded(...)` side by side, each
    /// zero-padded to `width` columns where it is stated.
    fn condition(
        #[starlark(require = pos)] blocks: UnpackList<UnpackList<Value<'_>>>,
        #[starlark(require = named, default = NoneOr::None)] width: NoneOr<u32>,
    ) -> anyhow::Result<Stated> {
        let blocks: Vec<Vec<Encoding>> = (blocks.items.into_iter())
            .map(|block| block.items.into_iter().map(encoding_of).collect())
            .collect::<anyhow::Result<_>>()?;
        if blocks.is_empty() || blocks.iter().any(Vec::is_empty) {
            anyhow::bail!("`condition(...)`: each block holds an encoding, and there is one");
        }
        Ok(Stated(Fact::Condition(Condition {
            blocks,
            width: width.into_option(),
        })))
    }

    fn generation(
        #[starlark(require = named, default = NoneOr::None)] latent: NoneOr<Value<'_>>,
        #[starlark(require = named, default = NoneOr::None)] schedule: NoneOr<Value<'_>>,
    ) -> anyhow::Result<Stated> {
        Ok(Stated(Fact::Generative(Generative {
            latent: latent.into_option().map(latent_of).transpose()?,
            schedule: schedule.into_option().map(schedule_of).transpose()?,
            conditions: Vec::new(),
        })))
    }
}
