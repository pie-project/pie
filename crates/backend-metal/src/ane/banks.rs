//! The GPU's banks of a split, all views into the whole banks: the leading
//! `keep` rows of gate and up (or of a projection) by offset, and the
//! leading `keep` columns of down by a row stride wider than the width.
#![allow(unsafe_code)]

use crate::kernels_metal::{Bank, Tensor};
use poem_ir::Dtype;

use crate::device::{Buffer, Context, Handles};
use crate::error::Result;

#[derive(Clone, Copy)]
pub struct Split {
    pub gate: Bank,
    pub up: Bank,
    pub down: Bank,
    /// The intermediate channels the GPU keeps.
    pub keep: u32,
}

/// One dense MLP the compiler fused, with its weights as Q4 banks.
pub struct Mlp<B = Bank> {
    /// The MLP's index among the fused ones, in trace order; the weight
    /// sets alternate by its parity.
    pub layer: u32,
    /// The op's `gate_up` value, which is how a dispatch names the layer.
    pub key: poem_ir::ValueId,
    /// The op's `down` weight value, also owned by this MLP split.
    pub down_key: poem_ir::ValueId,
    pub gate_up: B,
    pub down: B,
    pub intermediate: u32,
}

/// What site discovery reads of a bank: the codes plane's rows, width and
/// dtype, and its quantization. A load reads it off its bound banks; a
/// prepare, off the artifact's metadata (`weights::bank_facts`).
pub(crate) trait Quant: Copy {
    fn facts(&self) -> crate::weights::BankFacts;
}

impl Quant for Bank {
    fn facts(&self) -> crate::weights::BankFacts {
        crate::weights::BankFacts {
            rows: self.codes.rows,
            width: self.codes.width,
            dtype: self.codes.dtype,
            bits: self.bits,
            group: self.group,
        }
    }
}

impl Quant for crate::weights::BankFacts {
    fn facts(&self) -> crate::weights::BankFacts {
        *self
    }
}

/// A load's banks by param, as its weight table holds them.
pub(crate) fn table_banks(
    weights: &crate::weights::Weights,
) -> impl Fn(usize) -> Option<Bank> + '_ {
    |at| match weights.table().0.get(at).copied().flatten() {
        Some(crate::run::WeightRow::Planes(bank)) => Some(bank),
        _ => None,
    }
}

/// The affine 4-bit bank in groups of 64 behind `id`, which is what the
/// hand-off kernels dequantize, if that is what `id` is.
fn q4_bank<B: Quant>(
    trace: &poem_ir::Trace,
    banks: &impl Fn(usize) -> Option<B>,
    id: poem_ir::ValueId,
) -> Option<B> {
    match trace.values[id.0 as usize].def {
        poem_ir::Def::Weight(at) => banks(at as usize).filter(|bank| {
            let facts = bank.facts();
            facts.bits == 4 && facts.group == 64 && facts.dtype == Dtype::U4g64
        }),
        _ => None,
    }
}

/// Every dense SwiGLU MLP's `(gate_up, down, intermediate)` weight ids in
/// `trace`, in trace order.
pub(crate) fn mlp_weight_keys(
    trace: &poem_ir::Trace,
) -> Vec<(poem_ir::ValueId, poem_ir::ValueId, u32)> {
    use poem_ir::{GluAct, Linear, Operation};
    let mut found = Vec::new();
    for at in 0..trace.nodes.len() {
        let Operation::Linear(Linear::Matmul {
            w: gate_up,
            input_scales: None,
            scales: None,
            quant: None,
            logits: false,
            y: packed,
            ..
        }) = &trace.nodes[at].op
        else {
            continue;
        };
        let Some((
            glu_len,
            poem_ir::GluMatch {
                packed: Some(p),
                gate: None,
                up: None,
                weights: None,
                intermediate,
                act: GluAct::Swiglu,
                limit: None,
                y: h,
            },
        )) = poem_ir::decode_glu_prefix(&trace.nodes[at + 1..], &trace.values)
        else {
            continue;
        };
        let Some(Operation::Linear(Linear::Matmul {
            act: down_act,
            w: down,
            input_scales: None,
            scales: None,
            quant: None,
            logits: false,
            ..
        })) = trace.nodes.get(at + 1 + glu_len).map(|n| &n.op)
        else {
            continue;
        };
        if p == *packed && *down_act == h {
            found.push((*gate_up, *down, intermediate));
        }
    }
    found
}

/// Every dense SwiGLU MLP whose weights are affine 4-bit planes in groups
/// of 64.
pub fn mlps<B: Quant>(trace: &poem_ir::Trace, banks: &impl Fn(usize) -> Option<B>) -> Vec<Mlp<B>> {
    let bank = |id| q4_bank(trace, banks, id);
    mlp_weight_keys(trace)
        .into_iter()
        .enumerate()
        .filter_map(|(layer, (gate_up, down, intermediate))| {
            Some(Mlp {
                layer: layer as u32,
                key: gate_up,
                down_key: down,
                gate_up: bank(gate_up)?,
                down: bank(down)?,
                intermediate,
            })
        })
        .collect()
}

/// Returns `true` if `w` belongs to an MLP already claimed for ANE MLP
/// splitting (`gate_up` or `down`), so plain projection splitting must not
/// claim it or overwrite `Key::Mlp` in `Private::keys`.
pub(crate) fn is_claimed_by_mlp(
    w: poem_ir::ValueId,
    claimed: &[(poem_ir::ValueId, poem_ir::ValueId)],
) -> bool {
    claimed
        .iter()
        .any(|&(gate_up, down)| w == gate_up || w == down)
}

/// A plain projection the Neural Engine may take trailing columns of.
pub struct Projection<B = Bank> {
    /// The projection's index among those of its shape, in trace order.
    pub layer: u32,
    /// The op's weight value, which is how a dispatch names it.
    pub key: poem_ir::ValueId,
    pub bank: B,
}

/// Every `linear.matmul` over an affine 4-bit bank of at least `min_columns`
/// columns (`kernel.ane.min_columns`) not already claimed by `mlps`, grouped by
/// `(contraction, columns)` and numbered within the group.
#[cfg(target_vendor = "apple")]
pub fn projections<B: Quant>(
    trace: &poem_ir::Trace,
    banks: &impl Fn(usize) -> Option<B>,
    min_columns: u32,
    mlps: &[Mlp<B>],
) -> Vec<((u32, u32), Vec<Projection<B>>)> {
    let claimed: Vec<(poem_ir::ValueId, poem_ir::ValueId)> =
        mlps.iter().map(|m| (m.key, m.down_key)).collect();
    let mut groups: Vec<((u32, u32), Vec<Projection<B>>)> = Vec::new();
    for node in &trace.nodes {
        let poem_ir::Operation::Linear(poem_ir::Linear::Matmul {
            w,
            quant: None,
            logits: false,
            ..
        }) = &node.op
        else {
            continue;
        };
        // Non-destructive `Cover` keeps the primitive `gate_up`/`down` matmuls
        // in `trace.nodes`; skip weights already owned by `mlps` so projection
        // sites never duplicate them or overwrite `Key::Mlp`.
        if is_claimed_by_mlp(*w, &claimed) {
            continue;
        }
        let Some(bank) = q4_bank(trace, banks, *w) else {
            continue;
        };
        let (k, n) = (bank.facts().width, bank.facts().rows);
        if n < min_columns
            || !n.is_multiple_of(crate::kernels_metal::ane::ffn::UNIT)
            || crate::kernels_metal::ane::mil::segment_of(k).is_none()
        {
            continue;
        }
        let group = match groups.iter_mut().find(|(shape, _)| *shape == (k, n)) {
            Some((_, group)) => group,
            None => {
                groups.push(((k, n), Vec::new()));
                &mut groups.last_mut().expect("just pushed").1
            }
        };
        group.push(Projection {
            layer: group.len() as u32,
            key: *w,
            bank,
        });
    }
    groups
}

/// `rows` rows of the bank from `start`, as views.
pub fn rows_of(handles: &Handles, bank: &Bank, start: u32, rows: u32) -> Result<Bank> {
    let plane = |t: Tensor, bits: u32| -> Result<Tensor> {
        let row = u64::from(t.width) * u64::from(bits) / 8;
        let buf = if start == 0 {
            t.buf
        } else {
            handles.cut(t.buf, row * u64::from(start), row * u64::from(rows))?
        };
        Ok(Tensor::new(buf, rows, t.width, t.dtype))
    };
    Ok(Bank {
        codes: plane(bank.codes, bank.bits)?,
        mpp_codes: None,
        scales: plane(bank.scales, 16)?,
        biases: bank.biases.map(|b| plane(b, 16)).transpose()?,
        group: bank.group,
        bits: bank.bits,
        ld: bank.ld,
    })
}

/// The leading `cols` columns of every row of the bank: the same planes
/// read `cols` wide at the bank's own row stride.
#[must_use]
pub fn columns_of(bank: &Bank, cols: u32) -> Bank {
    let narrow = |t: Tensor, width: u32| Tensor::new(t.buf, t.rows, width, t.dtype);
    let groups = cols / bank.group;
    Bank {
        codes: narrow(bank.codes, cols),
        mpp_codes: bank.mpp_codes,
        scales: narrow(bank.scales, groups),
        biases: bank.biases.map(|b| narrow(b, groups)),
        group: bank.group,
        bits: bank.bits,
        ld: bank.ld,
    }
}

pub fn split(handles: &Handles, mlp: &Mlp, keep: u32) -> Result<Split> {
    Ok(Split {
        gate: rows_of(handles, &mlp.gate_up, 0, keep)?,
        up: rows_of(handles, &mlp.gate_up, mlp.intermediate, keep)?,
        down: columns_of(&mlp.down, keep),
        keep,
    })
}

#[allow(clippy::mut_from_ref)]
pub fn host(buffer: &Buffer) -> Result<&mut [u8]> {
    #[cfg(target_vendor = "apple")]
    {
        use objc2_metal::MTLBuffer;
        let len = buffer.bytes() as usize;
        let base = buffer.raw().contents().as_ptr().cast::<u8>();
        // SAFETY: a zeroed buffer is shared storage, so its contents are
        // host-visible for its whole life; the slice is as long as it is.
        Ok(unsafe { std::slice::from_raw_parts_mut(base, len) })
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = buffer;
        Err(crate::error::Fault::Deviceless)
    }
}

/// The buffers an ANE load keeps alive, and how many of their bytes are the
/// model's (weight and scale surfaces); the rest are a fire's (activation
/// surfaces, partials, staging).
#[derive(Debug, Default)]
pub struct Keep {
    pub buffers: Vec<Buffer>,
    pub model: u64,
    /// Of the rest, the staging tensors' ([`staging`]): plain buffers, not
    /// surfaces, a ledger line of their own.
    pub staging: u64,
}

impl Keep {
    pub fn push(&mut self, buffer: Buffer) {
        self.buffers.push(buffer);
    }

    /// The buffer pushed last.
    pub fn last(&self) -> &Buffer {
        self.buffers.last().expect("a buffer was kept")
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.buffers.iter().map(Buffer::bytes).sum()
    }
}

/// A zeroed `rows x width` buffer of `dtype`, bound as a tensor.
pub fn staging(
    device: &Context,
    handles: &Handles,
    rows: u32,
    width: u32,
    dtype: Dtype,
    keep: &mut Keep,
) -> Result<Tensor> {
    let bytes = u64::from(rows) * u64::from(width) * dtype.bits() / 8;
    // A fixed buffer for the load's life, outside the pool by ruling: the
    // staging tensors of the opt-in Neural Engine path, kept beside its
    // IOSurfaces (the accepted exception) and entered in the ledger as a line
    // of their own (`ane staging`), not laid in the tables run.
    let buffer = Buffer::zeroed(device, bytes)?;
    keep.staging += bytes;
    let tensor = Tensor::new(handles.bind(&buffer, 0, bytes)?, rows, width, dtype);
    keep.push(buffer);
    Ok(tensor)
}
