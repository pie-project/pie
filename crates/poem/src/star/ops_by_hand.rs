//! The bindings `tools/bind_ops.py` cannot write, by hand: an op whose
//! parameters or result are of types it does not spell (`norm_gate`'s
//! optional pairs, `conv3d`'s shape, `split_qkv_padded`'s arrays, the
//! `bool`-valued input methods), or whose packages' spelling keeps an order
//! or a default its signature does not (the causal convolutions take
//! `state` and `conv_width` before their optional `bias`; `kv_append` finds
//! a state's write positions itself). Each is named in
//! the generator's `BY_HAND`, so it is generated nowhere else.

use crate::AdapterWeight;
use crate::ops;
use crate::ops::rows::{Kept, Within};
use crate::star::bind::spelled::*;
use crate::star::bind::{Arg, Op, Row, result};
use crate::star::forward::{ValueHandle, dsl, dsl_try, held, root_input};
use crate::star::values::{AdapterWeightValue, weight};
use starlark::values::{UnpackValue, Value as Star, ValueLike};

enum MatmulWeight {
    Weight(Weight),
    Adapter(AdapterWeight),
}

impl<'v> Arg<'v> for MatmulWeight {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        let v = v
            .filter(|v| !v.is_none())
            .ok_or_else(|| anyhow::anyhow!("is not given"))?;
        if let Some(a) = v.downcast_ref::<AdapterWeightValue>() {
            return Ok(Self::Adapter(a.0.clone()));
        }
        weight(v).map(Self::Weight)
    }
}

enum SplitWidths {
    Two(u32),
    Many(Vec<u32>),
}

impl<'v> Arg<'v> for SplitWidths {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        let v = v
            .filter(|v| !v.is_none())
            .ok_or_else(|| anyhow::anyhow!("is not given"))?;
        if let Some(n) = v.unpack_i32() {
            return u32::try_from(n)
                .map(Self::Two)
                .map_err(|_| anyhow::anyhow!("split width {n} must be non-negative"));
        }
        let widths: Vec<u32> = Arg::arg(Some(v))?;
        Ok(Self::Many(widths))
    }
}

enum ScaleFactor {
    Scalar(f32),
    Weight(Weight),
}

impl<'v> Arg<'v> for ScaleFactor {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        let v = v
            .filter(|v| !v.is_none())
            .ok_or_else(|| anyhow::anyhow!("is not given"))?;
        if let Some(f) = starlark::values::float::UnpackFloat::unpack_value_opt(v) {
            return Ok(Self::Scalar(f.0 as f32));
        }
        weight(v).map(Self::Weight)
    }
}

enum MulOperand {
    Value(Value),
    Adapter(AdapterWeight),
}

impl<'v> Arg<'v> for MulOperand {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        let v = v
            .filter(|v| !v.is_none())
            .ok_or_else(|| anyhow::anyhow!("is not given"))?;
        if let Some(h) = v.downcast_ref::<ValueHandle>() {
            return Ok(Self::Value(held(*h)));
        }
        if let Some(w) = v.downcast_ref::<crate::star::values::WeightValue>() {
            return crate::star::forward::lift_weight(&w.0).map(Self::Value);
        }
        if let Some(a) = v.downcast_ref::<AdapterWeightValue>() {
            return Ok(Self::Adapter(a.0.clone()));
        }
        anyhow::bail!(
            "a value, weight, or adapter_weight was wanted, not {}",
            v.get_type()
        )
    }
}

/// An attention's keys or values: rows this pass computes, or a state's.
enum Keys {
    Rows(Value),
    Kept(Kept),
}

impl<'v> Arg<'v> for Keys {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        match Kept::arg(v) {
            Ok(kept) => Ok(Self::Kept(kept)),
            Err(_) => Value::arg(v).map(Self::Rows),
        }
    }
}

/// What narrows an attention: the mask its request states (`True`), or one
/// the model does.
enum Masked {
    Own(bool),
    As(RaggedMask),
}

impl<'v> Arg<'v> for Masked {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        match v.and_then(|v| v.unpack_bool()) {
            Some(own) => Ok(Self::Own(own)),
            None => RaggedMask::arg(v).map(Self::As),
        }
    }
}

impl<'v> Arg<'v> for Within {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        let word = v.and_then(|v| v.unpack_str()).unwrap_or("nothing");
        crate::star::bind::word(
            word,
            "an attention's `within`",
            &[
                ("request", Within::Request),
                ("stream", Within::Stream),
                ("run", Within::Run),
            ],
        )
    }
}

pub(crate) static OPS: &[Op] = &[
    Op {
        module: "attn",
        name: "kv_append",
        params: &["k", "v", "pages", "write_page", "write_offset"],
        call: |a, heap| {
            let k: Value = a.next()?;
            let v: Option<Value> = a.next()?;
            let pages: Row = a.next()?;
            let write_page: Option<Value> = a.next()?;
            let write_offset: Option<Value> = a.next()?;
            // A state is written where the forward's rows land in it,
            // unless the call says where.
            let (write_page, write_offset) = match (write_page, write_offset, pages.name) {
                (Some(page), Some(offset), _) => (page, offset),
                (None, None, Some(name)) => {
                    let input = root_input()?;
                    dsl("attn.kv_append", || {
                        (input.write_page(&name), input.write_offset(&name))
                    })?
                }
                _ => anyhow::bail!(
                    "`ops.attn.kv_append` writes a cache at the `write_page` and \
                     `write_offset` it is given, both, and a state where its rows land"
                ),
            };
            result(
                heap,
                dsl("attn.kv_append", || {
                    ops::attn::kv_append(&k, v.as_ref(), pages.id, &write_page, &write_offset)
                })?,
            )
        },
    },
    Op {
        module: "attn",
        name: "attention",
        params: &[
            "q",
            "k",
            "v",
            "head_dim",
            "sm_scale",
            "within",
            "mask",
            "grid",
            "window",
            "lse",
            "causal",
            "ahead",
            "floor",
            "ceiling",
            "selection",
            "ratio",
            "per_head",
            "bias",
            "extent",
            "log_scaling",
            "pictures",
        ],
        call: |a, heap| {
            let q: Value = a.next()?;
            let (k, v): (Keys, Keys) = (a.next()?, a.next()?);
            let head_dim: u32 = a.next()?;
            let sm_scale: f32 = a.next()?;
            let within: Option<Within> = a.next()?;
            let mask: Option<Masked> = a.next()?;
            let grid: Option<Value> = a.next()?;
            let window: Option<u32> = a.next()?;
            let lse: Option<bool> = a.next()?;
            let causal: Option<bool> = a.next()?;
            let ahead: Option<u32> = a.next()?;
            let floor: Option<Value> = a.next()?;
            let ceiling: Option<Value> = a.next()?;
            let selection: Option<Value> = a.next()?;
            let ratio: Option<u32> = a.next()?;
            let per_head: Option<bool> = a.next()?;
            let bias: Option<Value> = a.next()?;
            let extent: Option<u32> = a.next()?;
            let log_scaling: Option<(u32, f32)> = a.next()?;
            let pictures: Option<bool> = a.next()?;
            let (k, v) = match (k, v) {
                (Keys::Rows(k), Keys::Rows(v)) => (k, v),
                (Keys::Kept(k), Keys::Kept(v)) if k.cache == v.cache => {
                    anyhow::ensure!(
                        within.is_none() && grid.is_none(),
                        "an attention over kept rows reads its sequence's, `within` and `grid` \
                         say which of the pass's rows one over those reads"
                    );
                    let masked = match mask {
                        None => false,
                        Some(Masked::Own(masked)) => masked,
                        Some(Masked::As(_)) => anyhow::bail!(
                            "an attention over kept rows reads its request's own mask (`mask = \
                             True`), or none"
                        ),
                    };
                    let opts = ops::attn::PagedOpts {
                        window,
                        lse: lse.unwrap_or(false),
                        mask: None,
                        causal: causal.unwrap_or(true),
                        ahead,
                        floor: floor.as_ref(),
                        ceiling: ceiling.as_ref(),
                        selection: selection.as_ref(),
                        ratio,
                        per_head: per_head.unwrap_or(false),
                        bias: bias.as_ref(),
                        extent,
                        log_scaling,
                    };
                    let reads = ops::rows::Reads {
                        masked,
                        pictures: pictures.unwrap_or(false),
                    };
                    return result(
                        heap,
                        dsl_try("attention", || {
                            ops::rows::attention_kept(&q, k, head_dim, sm_scale, reads, opts)
                        })?,
                    );
                }
                _ => anyhow::bail!(
                    "`k` and `v` are both this pass's rows, or both what one state keeps"
                ),
            };
            anyhow::ensure!(
                window.is_none()
                    && lse.is_none()
                    && causal.is_none()
                    && ahead.is_none()
                    && floor.is_none()
                    && ceiling.is_none()
                    && selection.is_none()
                    && ratio.is_none()
                    && per_head.is_none()
                    && bias.is_none()
                    && extent.is_none()
                    && log_scaling.is_none()
                    && pictures.is_none(),
                "only an attention over kept rows is windowed, bounded, biased or causal: one \
                 over the pass's rows takes a `mask`"
            );
            let mask = match mask {
                None | Some(Masked::Own(false)) => None,
                Some(Masked::Own(true)) => Some(RaggedMask::Stated),
                Some(Masked::As(mask)) => Some(mask),
            };
            result(
                heap,
                dsl_try("attention", || {
                    ops::rows::attention(
                        &q,
                        &k,
                        &v,
                        head_dim,
                        sm_scale,
                        within.unwrap_or(Within::Request),
                        mask,
                        grid.as_ref(),
                    )
                })?,
            )
        },
    },
    Op {
        module: "attn",
        name: "capture",
        params: &["q", "k", "head_dim", "sm_scale", "observe"],
        call: |a, heap| {
            let q: Value = a.next()?;
            let k: Kept = a.next()?;
            let head_dim: u32 = a.next()?;
            let sm_scale: f32 = a.next()?;
            let observe: u32 = a.next()?;
            result(
                heap,
                dsl("attn.capture", || {
                    ops::rows::capture(&q, k, head_dim, sm_scale, observe)
                })?,
            )
        },
    },
    Op {
        module: "attn",
        name: "paged",
        params: &[
            "q",
            "plan",
            "pages",
            "window",
            "head_dim",
            "kv_heads",
            "sm_scale",
            "lse",
            "mask",
            "causal",
            "floor",
            "selection",
            "ratio",
            "per_head",
            "bias",
            "extent",
            "log_scaling",
            "ahead",
            "ceiling",
        ],
        call: |a, heap| {
            let q: Value = a.next()?;
            let plan: Value = a.next()?;
            let pages: ValueId = a.next()?;
            let window: Option<u32> = a.next()?;
            let head_dim: u32 = a.next()?;
            let kv_heads: u32 = a.next()?;
            let sm_scale: f32 = a.next()?;
            let lse: Option<bool> = a.next()?;
            let mask: Option<Value> = a.next()?;
            let causal: Option<bool> = a.next()?;
            let floor: Option<Value> = a.next()?;
            let selection: Option<Value> = a.next()?;
            let ratio: Option<u32> = a.next()?;
            let per_head: Option<bool> = a.next()?;
            let bias: Option<Value> = a.next()?;
            let extent: Option<u32> = a.next()?;
            let log_scaling: Option<(u32, f32)> = a.next()?;
            let ahead: Option<u32> = a.next()?;
            let ceiling: Option<Value> = a.next()?;
            let opts = ops::attn::PagedOpts {
                window,
                lse: lse.unwrap_or(false),
                mask: mask.as_ref(),
                causal: causal.unwrap_or(true),
                ahead,
                floor: floor.as_ref(),
                ceiling: ceiling.as_ref(),
                selection: selection.as_ref(),
                ratio,
                per_head: per_head.unwrap_or(false),
                bias: bias.as_ref(),
                extent,
                log_scaling,
            };
            result(
                heap,
                dsl_try("attn.paged", || {
                    ops::attn::paged(&q, &plan, pages, head_dim, kv_heads, sm_scale, opts)
                })?,
            )
        },
    },
    Op {
        module: "ssm",
        name: "causal_conv1d",
        params: &[
            "x",
            "weight",
            "state",
            "conv_width",
            "bias",
            "residual",
            "plain",
        ],
        call: |a, heap| {
            let x: Value = a.next()?;
            let weight: Weight = a.next()?;
            let state: ValueId = a.next()?;
            let conv_width: u32 = a.next()?;
            let bias: Option<Weight> = a.next()?;
            let residual: Option<bool> = a.next()?;
            let plain: Option<bool> = a.next()?;
            result(
                heap,
                dsl("ssm.causal_conv1d", || {
                    let epilogue = match (residual.unwrap_or(false), plain.unwrap_or(false)) {
                        (false, false) => poem_ir::ConvOut::Silu,
                        (true, false) => poem_ir::ConvOut::Residual,
                        (false, true) => poem_ir::ConvOut::Plain,
                        (true, true) => panic!(
                            "a conv lands with its input added back (`residual`) or alone \
                             (`plain`), not both"
                        ),
                    };
                    ops::ssm::causal_conv1d_epilogue(
                        &x,
                        &weight,
                        bias.as_ref(),
                        state,
                        conv_width,
                        1,
                        epilogue,
                    )
                })?,
            )
        },
    },
    Op {
        module: "ssm",
        name: "causal_conv1d_dilated",
        params: &["x", "weight", "state", "conv_width", "dilation"],
        call: |a, heap| {
            let x: Value = a.next()?;
            let weight: Weight = a.next()?;
            let state: ValueId = a.next()?;
            let conv_width: u32 = a.next()?;
            let dilation: u32 = a.next()?;
            result(
                heap,
                dsl("ssm.causal_conv1d_dilated", || {
                    ops::ssm::causal_conv1d_dilated(&x, &weight, None, state, conv_width, dilation)
                })?,
            )
        },
    },
    Op {
        module: "gather",
        name: "split_qkv_padded",
        params: &[
            "packed", "q_heads", "kv_heads", "qk_width", "v_width", "head_dim",
        ],
        call: |a, heap| {
            let packed: Value = a.next()?;
            let heads: [u32; 2] = [a.next()?, a.next()?];
            let widths: [u32; 2] = [a.next()?, a.next()?];
            let head_dim: u32 = a.next()?;
            result(
                heap,
                dsl("gather.split_qkv_padded", || {
                    ops::gather::split_qkv_padded(&packed, heads, widths, head_dim)
                })?,
            )
        },
    },
    Op {
        module: "gather",
        name: "split_cols",
        params: &["x", "widths"],
        call: |a, heap| {
            let x: Value = a.next()?;
            let widths: SplitWidths = a.next()?;
            match widths {
                SplitWidths::Two(width) => result(
                    heap,
                    dsl("gather.split_cols", || ops::gather::split_rows(&x, width))?,
                ),
                SplitWidths::Many(widths) => {
                    let outs = dsl("gather.split_cols", || ops::gather::split_cols(&x, &widths))?;
                    let handles: Vec<Star<'_>> = outs
                        .into_iter()
                        .map(|v| heap.alloc(crate::star::forward::hold(v)))
                        .collect();
                    Ok(heap.alloc(handles))
                }
            }
        },
    },
    Op {
        module: "gather",
        name: "rows",
        params: &["x", "rows"],
        call: |a, heap| {
            let x: Value = a.next()?;
            let rows: Value = a.next()?;
            result(
                heap,
                dsl("gather.rows", || ops::gather::gather_rows(&x, &rows))?,
            )
        },
    },
    Op {
        module: "gather",
        name: "reshape",
        params: &["x", "dims"],
        call: |a, heap| {
            let x: Value = a.next()?;
            let dims: Vec<u64> = a.next()?;
            result(
                heap,
                dsl("gather.reshape", || ops::gather::reshape(&x, &dims))?,
            )
        },
    },
    Op {
        module: "gather",
        name: "slice",
        params: &["x", "offset", "width"],
        call: |a, heap| {
            let x: Value = a.next()?;
            let offset: u32 = a.next()?;
            let width: u32 = a.next()?;
            result(
                heap,
                dsl("gather.slice", || ops::gather::slice(&x, offset, width))?,
            )
        },
    },
    Op {
        module: "gather",
        name: "transpose",
        params: &["x", "perm"],
        call: |a, heap| {
            let x: Value = a.next()?;
            let perm: Vec<u32> = a.next()?;
            let perm_u8: Vec<u8> = perm
                .into_iter()
                .map(|p| {
                    u8::try_from(p).map_err(|_| anyhow::anyhow!("transpose axis {p} out of range"))
                })
                .collect::<anyhow::Result<_>>()?;
            result(
                heap,
                dsl("gather.transpose", || ops::gather::transpose(&x, &perm_u8))?,
            )
        },
    },
    Op {
        module: "linear",
        name: "matmul",
        params: &["act", "w"],
        call: |a, heap| {
            let act: Value = a.next()?;
            let w: MatmulWeight = a.next()?;
            result(
                heap,
                dsl("linear.matmul", || match &w {
                    MatmulWeight::Weight(w) => ops::linear::matmul(&act, w),
                    MatmulWeight::Adapter(bank) => ops::linear::adapter_matmul(&act, bank),
                })?,
            )
        },
    },
    Op {
        module: "elemwise",
        name: "scale",
        params: &["s", "x"],
        call: |a, heap| {
            let s: ScaleFactor = a.next()?;
            let x: Value = a.next()?;
            result(
                heap,
                dsl("elemwise.scale", || match &s {
                    ScaleFactor::Scalar(c) => ops::elemwise::mul_scalar(*c, &x),
                    ScaleFactor::Weight(w) => ops::elemwise::scale(w, &x),
                })?,
            )
        },
    },
    Op {
        module: "elemwise",
        name: "mul",
        params: &["x", "y"],
        call: |a, heap| {
            let x: MulOperand = a.next()?;
            let y: MulOperand = a.next()?;
            let out = match (&x, &y) {
                (MulOperand::Value(x), MulOperand::Value(y)) => {
                    dsl("elemwise.mul", || ops::elemwise::mul(x, y))?
                }
                (MulOperand::Value(x), MulOperand::Adapter(bank))
                | (MulOperand::Adapter(bank), MulOperand::Value(x)) => {
                    dsl("elemwise.mul", || ops::elemwise::adapter_scale(x, bank))?
                }
                (MulOperand::Adapter(_), MulOperand::Adapter(_)) => {
                    anyhow::bail!(
                        "`ops.elemwise.mul` cannot multiply two adapter_weights without an activation"
                    )
                }
            };
            result(heap, out)
        },
    },
    Op {
        module: "linear",
        name: "einsum",
        params: &["spec", "a", "b"],
        call: |a, heap| {
            let spec: String = a.next()?;
            let x: Value = a.next()?;
            let w: Weight = a.next()?;
            let y = ops::linear::try_einsum(&spec, &x, &w)
                .map_err(|why| anyhow::anyhow!("`ops.einsum` rejected `{spec}`: {why}"))?;
            result(heap, y)
        },
    },
    Op {
        module: "conv",
        name: "conv3d",
        params: &["x", "grid", "w", "bias", "conv", "cache"],
        call: |a, heap| {
            let x: Value = a.next()?;
            let grid: Value = a.next()?;
            let w: Weight = a.next()?;
            let bias: Option<Weight> = a.next()?;
            let conv: ConvShape = a.next()?;
            let cache: Option<ValueId> = a.next()?;
            result(
                heap,
                dsl("conv.conv3d", || {
                    ops::conv::conv3d(&x, &grid, &w, bias.as_ref(), conv, cache)
                })?,
            )
        },
    },
    Op {
        module: "conv",
        name: "upsample_nearest",
        params: &["x", "grid", "factor", "keep_first_frame"],
        call: |a, heap| {
            let x: Value = a.next()?;
            let grid: Value = a.next()?;
            let factor: [u32; 3] = a.next()?;
            let keep_first_frame: bool = a.next()?;
            result(
                heap,
                dsl("conv.upsample", || {
                    ops::conv::upsample_nearest(&x, &grid, factor, keep_first_frame)
                })?,
            )
        },
    },
];

pub(crate) static INPUTS: &[Op] = &[
    // (`lanes`, the lanes one pass that is never cut carries of it,
    // `grid`, the `[h, w]` every picture of it is, `default`, the voxels a
    // lane reads at the default size its meta publishes, and `behind`, that
    // each row's value is a slot of its lane's cache behind it, are the
    // package's to state or not, past the rows)
    Op {
        module: "inputs",
        name: "input",
        params: &[
            "inputs", "name", "dtype", "axis", "width", "rows", "lanes", "grid", "default",
            "behind",
        ],
        call: |a, heap| {
            let inputs: Input = a.next()?;
            let name: String = a.next()?;
            let dtype: Dtype = a.next()?;
            let axis: poem_ir::InputAxis = a.next()?;
            let width: u32 = a.next()?;
            let rows: Option<poem_ir::RowCount> = a.next()?;
            let lanes: Option<u32> = a.next()?;
            let grid: Option<[u32; 2]> = a.next()?;
            let default: Option<u32> = a.next()?;
            let behind: Option<bool> = a.next()?;
            result(
                heap,
                dsl("inputs.input", || {
                    let stated = poem_ir::GuestInput {
                        name,
                        rows,
                        default,
                        lanes,
                        grid,
                        behind: behind.unwrap_or(false),
                    };
                    inputs.input_passed(stated, dtype, axis, width)
                })?,
            )
        },
    },
    // (`lanes`, the lanes one pass of them no fire may cut carries, and
    // `most`, the rows a lane of it reads at most, are the package's to
    // state or not)
    Op {
        module: "inputs",
        name: "tokens",
        params: &["inputs", "lanes", "most"],
        call: |a, heap| {
            let inputs: Input = a.next()?;
            let lanes: Option<u32> = a.next()?;
            let most: Option<u32> = a.next()?;
            result(
                heap,
                dsl("inputs.tokens", || inputs.tokens_passed(lanes, most))?,
            )
        },
    },
    Op {
        module: "inputs",
        name: "route_hints",
        params: &["inputs"],
        call: |a, heap| {
            let inputs: Input = a.next()?;
            Ok(heap.alloc(inputs.route_hints()))
        },
    },
    Op {
        module: "inputs",
        name: "readout_attention",
        params: &["inputs"],
        call: |a, heap| {
            let inputs: Input = a.next()?;
            Ok(heap.alloc(inputs.readout_attention()))
        },
    },
];
