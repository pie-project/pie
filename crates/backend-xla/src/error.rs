use std::fmt;

use poem_exec::KernelError;

#[derive(Debug)]
pub enum Fault {
    Deviceless,

    Device {
        call: &'static str,

        why: String,
    },

    Xla {
        what: &'static str,

        why: String,
    },

    NoDevice {
        detail: String,
    },

    Shader {
        file: &'static str,

        entrypoint: &'static str,

        why: String,
    },

    Ceiling {
        what: &'static str,

        need: u64,

        have: u64,
    },

    PatchPayload {
        lane: u32,

        what: &'static str,

        have: u64,

        want: u64,
    },

    Bake(poem_compiler::Error),

    Load(checkpoint::error::Error),

    Fire(poem_exec::Error),

    Param {
        name: String,

        why: &'static str,
    },

    Fragmented {
        region: u32,

        runs: usize,

        promised: Option<u32>,
    },

    Straddled {
        value: u32,

        node: u32,

        planned: String,

        consumed: String,
    },

    /// More of `what` than the load keeps for one fire: the lane that asks
    /// for the most of it, and whether it asks for more than that `alone`.
    LaneRoom {
        lane: u32,

        what: &'static str,

        need: u64,

        have: u64,

        alone: bool,
    },

    Mask {
        lane: u32,

        stated: u64,

        extent: u64,
    },

    Maskless {
        lane: u32,
    },

    MaskRows {
        lane: u32,

        stated: u64,

        rows: u32,
    },

    Positions {
        lane: u32,

        stated: u64,

        rows: u64,
    },

    MaskUnread {
        lane: u32,
        word: u64,
    },

    Adapterless {
        lane: u32,
    },

    AdapterWord {
        lane: u32,

        word: u64,

        runs_correction: bool,
    },

    Program {
        at: &'static str,

        why: String,
    },

    Adapter {
        bank: String,

        why: String,
    },

    Unaffine {
        slot: u32,

        point: String,

        at: String,

        why: String,
    },

    Unstructured {
        slot: u32,

        why: String,
    },

    Unbound {
        what: String,
    },

    Residency(String),

    Backing {
        step: &'static str,

        bytes: u64,

        why: String,
    },

    Mapped {
        step: &'static str,

        what: String,

        why: String,
    },

    Blocking {
        call: &'static str,
    },

    Recipe(String),
}

impl Fault {
    /// The lane of its step a fault refuses for its own sake, where one
    /// does: what the lane states (its word, mask, positions, adapter,
    /// payload) is what this load cannot serve, and every other lane of
    /// the step could be ([`engine::Error::Lanes`]).
    #[must_use]
    pub fn lane(&self) -> Option<u32> {
        match self {
            Self::PatchPayload { lane, .. }
            | Self::LaneRoom { lane, .. }
            | Self::Mask { lane, .. }
            | Self::Maskless { lane, .. }
            | Self::MaskRows { lane, .. }
            | Self::Positions { lane, .. }
            | Self::MaskUnread { lane, .. }
            | Self::Adapterless { lane, .. }
            | Self::AdapterWord { lane, .. } => Some(*lane),
            Self::Fire(error) => error.lane(),
            _ => None,
        }
    }

    /// Whether the fault is a number its lane's request states: a mask of
    /// rows its pass does not hold, more than a fire of it alone has room
    /// for, or a fire fault the request's own
    /// ([`poem_exec::Error::requests_own`]). Every other lane fault is this
    /// load's.
    #[must_use]
    pub fn requests_own(&self) -> bool {
        match self {
            Self::MaskRows { .. } => true,
            Self::LaneRoom { alone, .. } => *alone,
            Self::Fire(error) => error.requests_own(),
            _ => false,
        }
    }

    /// A mask staging's fault, its lane counted in `rows`' order, named by
    /// the step's lane that row is of.
    #[must_use]
    pub fn of_rows(mut self, rows: &[poem_exec::fire::LaneRow]) -> Fault {
        if let Self::Mask { lane, .. } | Self::MaskRows { lane, .. } = &mut self
            && let Some(row) = rows.get(*lane as usize)
        {
            *lane = row.source;
        }
        self
    }
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Deviceless => write!(f, "no PJRT device is open on this engine"),
            Self::Xla { what, why } => write!(f, "`{what}` refused: {why}"),
            Self::NoDevice { detail } => write!(f, "no PJRT device to open: {detail}"),
            Self::Device { call, why } => write!(f, "`{call}` refused: {why}"),
            Self::Shader {
                file,
                entrypoint,
                why,
            } => write!(f, "`{entrypoint}` of `{file}`: {why}"),
            Self::Ceiling { what, need, have } => write!(
                f,
                "this fire asks for {need} {what} and the load reserved {have}"
            ),
            // (worded as every pool short of room just now: sent again, the
            // request may land)
            Self::LaneRoom {
                lane,
                what,
                need,
                have,
                alone: false,
            } => write!(
                f,
                "room for {what} exhausted: a step's lanes ask for {need} together, lane {lane} \
                 for the most of them, and the load keeps {have} for all a fire stages; each may be served \
                 apart"
            ),
            Self::LaneRoom {
                lane,
                what,
                need,
                have,
                ..
            } => write!(
                f,
                "lane {lane} asks the most of a step's {need} {what}, and the load keeps \
                 {have} for all a fire stages: ask for fewer"
            ),
            Self::PatchPayload {
                lane,
                what,
                have,
                want,
            } => write!(
                f,
                "lane {lane}'s media carries {have} {what} and its own geometry owes \
                 {want} — its spans and its payload disagree"
            ),
            Self::Bake(refusal) => write!(f, "the plan does not bake: {refusal}"),
            Self::Load(error) => write!(f, "the checkpoint does not land: {error}"),
            Self::Fire(error) => write!(f, "the fire is refused: {error}"),
            Self::Param { name, why } => write!(f, "param `{name}`: {why}"),
            Self::Fragmented {
                region,
                runs,
                promised,
            } => match promised {
                None => write!(
                    f,
                    "region {region} covers {runs} runs of the fire's rows and P4 wrote \
                     it no fallback row — it seriated so that this mask takes exactly \
                     one encode, and this fire's class order did not come from that \
                     seriation"
                ),
                Some(promised) => write!(
                    f,
                    "region {region} covers {runs} runs of the fire's rows where P4 \
                     counted {promised} on the order it shipped — a fire's order is \
                     that order with the absent classes dropped, and dropping a class \
                     cannot open a gap"
                ),
            },
            Self::Straddled {
                value,
                node,
                planned,
                consumed,
            } => write!(
                f,
                "value {value} is planned for classes {planned} and node {node} reads it \
                 under {consumed}; mint a second schedule"
            ),
            Self::Mask {
                lane,
                stated,
                extent,
            } => write!(
                f,
                "lane {lane} states a mask over {stated} keys and will read {extent}; a \
                 mask must REACH the extent (a longer one is fine and is clipped)"
            ),
            Self::Maskless { lane } => write!(
                f,
                "lane {lane} carries a mask and this artifact bakes no masked class"
            ),
            Self::MaskRows { lane, stated, rows } => write!(
                f,
                "lane {lane} states a per-row attention mask (`Masking::Rows`) of \
                 {stated} rows and feeds {rows}; the form is parallel to the lane's \
                 tokens, and serving a short one as row zero's mask on every row is \
                 the substitution the form exists to end"
            ),
            Self::Positions { lane, stated, rows } => write!(
                f,
                "lane {lane} states {stated} token positions and feeds {rows} tokens; a \
                 stated run is parallel to the lane's tokens or it is not stated at all"
            ),
            Self::MaskUnread { lane, word } => write!(
                f,
                "lane {lane} states an attention mask and its word {word:#x} reads it in no \
                 arm this engine applies a mask in: another reading of the model may, and a \
                 bias's arms take none"
            ),
            Self::Adapterless { lane } => write!(
                f,
                "lane {lane} routes to an adapter bank and this load's artifact bakes \
                 no corrected class: an adapter axis is a fact the MODEL declares \
                 and this plan has no `linear.lora_correct` arm for the id \
                 to reach"
            ),
            Self::AdapterWord {
                lane,
                word,
                runs_correction,
            } => {
                if *runs_correction {
                    write!(
                        f,
                        "lane {lane}'s word {word:#x} puts it in a class that runs \
                         `linear.lora_correct`, and it names no adapter for that arm to \
                         route with"
                    )
                } else {
                    write!(
                        f,
                        "lane {lane} routes to an adapter and its word {word:#x} puts \
                         it in a class outside the correction's window, so the id would \
                         be staged and never read and the lane would answer with the \
                         base model"
                    )
                }
            }
            Self::Backing { step, bytes, why } => write!(
                f,
                "this load streams {bytes} bytes of routed experts and the temporary file \
                 that would hold them does not `{step}`: {why}"
            ),
            Self::Mapped { step, what, why } => write!(
                f,
                "the artifact `{what}` is served from its own mapped pages and does not \
                 `{step}`: {why}"
            ),

            Self::Blocking { call } => write!(
                f,
                "`{call}` would wait on the GPU, and this host never waits: a browser \
                 answers by callback or not at all"
            ),
            Self::Recipe(refusal) => f.write_str(refusal),
            Self::Adapter { bank, why } => write!(f, "adapter bank `{bank}`: {why}"),
            Self::Program { at, why } => write!(f, "`{at}` refused: {why}"),
            Self::Unaffine {
                slot,
                point,
                at,
                why,
            } => write!(
                f,
                "slot {slot} ({point}): {at} is not affine in the descriptor — {why}"
            ),
            Self::Unstructured { slot, why } => write!(
                f,
                "two compositions do not walk the same template at slot {slot}: {why}"
            ),
            Self::Unbound { what } => write!(
                f,
                "the plan names {what}, which this shell binds no seat for"
            ),
            Self::Residency(why) => write!(f, "{why}"),
        }
    }
}

impl std::error::Error for Fault {}

impl From<poem_exec::fire::rows::Refused> for Fault {
    fn from(refused: poem_exec::fire::rows::Refused) -> Fault {
        use poem_exec::fire::rows::Refused;
        match refused {
            Refused::Positions { lane, stated, rows } => Fault::Positions { lane, stated, rows },
            Refused::Misstated(why) => Fault::Program {
                at: "serve::prepare",
                why,
            },
            Refused::Held(fault) => fault.into(),
        }
    }
}

impl From<poem_exec::adapter::AdapterError> for Fault {
    fn from(error: poem_exec::adapter::AdapterError) -> Self {
        Self::Adapter {
            bank: error.bank,
            why: error.why,
        }
    }
}

impl From<poem_compiler::Error> for Fault {
    fn from(refusal: poem_compiler::Error) -> Self {
        Self::Bake(refusal)
    }
}

impl From<checkpoint::error::Error> for Fault {
    fn from(error: checkpoint::error::Error) -> Self {
        Self::Load(error)
    }
}

impl From<poem_exec::Error> for Fault {
    fn from(error: poem_exec::Error) -> Self {
        Self::Fire(error)
    }
}

impl From<poem_exec::KernelError> for Fault {
    fn from(error: poem_exec::KernelError) -> Self {
        Self::Fire(poem_exec::Error::from(error))
    }
}

pub type Result<T> = std::result::Result<T, Fault>;

impl From<crate::lower::stablehlo::Error> for Fault {
    fn from(error: crate::lower::stablehlo::Error) -> Self {
        Fault::from(kernel(error))
    }
}

pub fn kernel(error: crate::lower::stablehlo::Error) -> KernelError {
    match error {
        crate::lower::stablehlo::Error::Unsupported { op } => KernelError::Unsupported { op },
        crate::lower::stablehlo::Error::DtypeUnsupported { op, dtype } => {
            KernelError::DtypeUnsupported { op, dtype }
        }
        crate::lower::stablehlo::Error::Backend { op, detail } => {
            KernelError::Backend { op, detail }
        }
        crate::lower::stablehlo::Error::Malformed(m) => KernelError::Backend {
            op: "stablehlo",
            detail: m.to_string(),
        },
    }
}

impl From<crate::lower::stablehlo::hlo::Malformed> for Fault {
    fn from(m: crate::lower::stablehlo::hlo::Malformed) -> Self {
        Fault::from(crate::lower::stablehlo::Error::from(m))
    }
}

impl From<crate::pjrt::Error> for Fault {
    fn from(error: crate::pjrt::Error) -> Self {
        Fault::Xla {
            what: "pjrt",
            why: error.to_string(),
        }
    }
}
