//! What the wafer does not run, refused by name at load or submit: one table, so nothing it
//! cannot serve is silently dropped.

use poem_ir::{BankKind, Dtype, Trace};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// A PEFT adapter: a registration or a lane naming one.
    Adapters(String),
    /// A bank streamed from DRAM: the wafer holds its weights stationary.
    StreamedBank(String),
    /// A row attending a set of positions other than its lane's causal history.
    NonCausalMask {
        lane: usize,
        row: usize,
        position: usize,
    },
    /// A weight encoding no tile unpacks.
    Encoding { param: String, dtype: Dtype },
    /// An op no tile runs.
    Op(&'static str),
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refusal::Adapters(what) => write!(f, "cerebras serves no adapter: {what}"),
            Refusal::StreamedBank(name) => {
                write!(f, "cerebras streams no bank from DRAM: bank {name}")
            }
            Refusal::NonCausalMask {
                lane,
                row,
                position,
            } => write!(
                f,
                "lane {lane} row {row} (position {position}) attends a non-causal set of \
                 positions; cerebras runs causal attention over a lane's own history only"
            ),
            Refusal::Encoding { param, dtype } => {
                write!(f, "cerebras unpacks no {dtype:?} weights: {param}")
            }
            Refusal::Op(op) => write!(f, "cerebras runs no `{op}`"),
        }
    }
}

impl std::error::Error for Refusal {}

/// Whether the tiles unpack weights of `dtype`.
fn unpacks(dtype: Dtype) -> bool {
    matches!(
        dtype,
        Dtype::F32 | Dtype::F16 | Dtype::Bf16 | Dtype::Mxfp4 | Dtype::E8m0
    )
}

/// The code width of an affine group encoding (`code · scale + bias`, each group's bf16 scale and
/// bias in the weight's `.scales` and `.biases`), which a load lands as bf16 before it cuts.
pub fn affine_bits(dtype: Dtype) -> Option<u32> {
    match dtype {
        Dtype::U8g64 => Some(8),
        Dtype::U4g64 | Dtype::U4g32 => Some(4),
        Dtype::U2g32 | Dtype::U2g64 | Dtype::U2g128 => Some(2),
        _ => None,
    }
}

/// Whether `p` is a weight the load lands as bf16: an affine encoding beside its scales and
/// biases.
fn affine(trace: &Trace, p: &poem_ir::Param) -> bool {
    affine_bits(p.dtype).is_some()
        && [".scales", ".biases"].iter().all(|s| {
            let name = format!("{}{s}", p.name);
            trace.params.iter().any(|q| q.name == name)
        })
}

/// What a trace may ask of the wafer beyond the ops every backend runs: none. No tile pools a
/// lane's rows to one (an alias of another row would read the wrong one), nor runs
/// relative-position or channel attention (a plain attention over the clip would silently stand
/// in for it), and no stage fills each token row's image mark (a zero read in its place would
/// leave the rows a model fills itself unfilled).
const SERVES: &[poem_exec::Feature] = &[];

/// The first thing `trace` states that the wafer does not run, refused before anything compiles.
/// An adapter bank is not: the model's own weights run without one, and an adapter a registration
/// or a lane names is refused where it is named.
pub fn admit(trace: &Trace) -> Result<(), Refusal> {
    if let Some(bank) = trace
        .banks
        .iter()
        .find(|b| matches!(b.kind, BankKind::Experts))
    {
        return Err(Refusal::StreamedBank(bank.name.clone()));
    }
    if let Err(poem_exec::KernelError::Unsupported { op }) = poem_exec::admit(trace, SERVES) {
        return Err(Refusal::Op(op));
    }
    match trace
        .params
        .iter()
        .find(|p| !unpacks(p.dtype) && !affine(trace, p))
    {
        Some(p) => Err(Refusal::Encoding {
            param: p.name.clone(),
            dtype: p.dtype,
        }),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use poem::{ForwardHybrid, Input, Platform, StateRows, Weight, trace_hybrid};
    use poem_ir::InputAxis;

    use super::*;

    struct RelPos;

    impl ForwardHybrid for RelPos {
        fn states(&self) -> StateRows {
            StateRows::new()
        }
        fn forward(&self, inputs: Input) {
            let grid = inputs.grid();
            let x = inputs.input("x", Dtype::Bf16, InputAxis::Voxel, 64, None);
            let o = poem::ops::attn::rel_pos(
                &x,
                &x,
                &x,
                &grid,
                &Weight::sym("rel_k", [64, 64], Dtype::Bf16),
                &Weight::sym("bias_u", [2, 32], Dtype::F32),
                &Weight::sym("bias_v", [2, 32], Dtype::F32),
                0.125,
                None,
                None,
                None,
            )
            .unwrap();
            poem::output("o", &o, Some(&grid));
        }
    }

    /// A stored format `Platform::reads_stored` says the wafer reads is one
    /// its load takes.
    #[test]
    fn a_format_said_to_be_read_is_one_a_load_takes() {
        for stored in Dtype::ALL.into_iter().filter(|d| !d.placed()) {
            let packed = poem::import::paired(stored).is_some() || stored.gguf_block().is_some();
            let Some(read) = Platform::Cerebras
                .reads_stored(stored, 2)
                .filter(|_| packed)
            else {
                continue;
            };
            assert!(unpacks(read) || affine_bits(read).is_some(), "{stored:?}");
        }
    }

    /// A table `Platform::gathers_stored` says the wafer reads as stored is
    /// one its cut reads (bf16 or f32) or its load decodes to bf16.
    #[test]
    fn a_table_said_to_be_gathered_is_one_the_cut_reads() {
        for read in Dtype::ALL.into_iter().filter(|d| !d.placed()) {
            if Platform::Cerebras.gathers_stored(read) {
                let cut = matches!(read, Dtype::Bf16 | Dtype::F32);
                assert!(cut || affine_bits(read).is_some(), "{read:?}");
            }
        }
    }

    #[test]
    fn a_relative_position_attention_is_refused_by_name() {
        let trace = trace_hybrid("rel-pos", &RelPos, Platform::Cerebras);
        assert_eq!(admit(&trace), Err(Refusal::Op("attn.rel_pos")));
    }
}
