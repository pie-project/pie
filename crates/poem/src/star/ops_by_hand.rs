//! The bindings `tools/bind_ops.py` cannot write, by hand: an op whose
//! parameters or result are of types it does not spell (`norm_gate`'s
//! optional pairs, `conv3d`'s shape, `split_qkv_padded`'s arrays, the
//! `bool`-valued input methods), or whose packages' spelling keeps an order
//! or a default its signature does not (the causal convolutions take
//! `state` and `conv_width` before their optional `bias`; `kv_append` finds
//! a state's write positions itself). Each is named in
//! the generator's `BY_HAND`, so it is generated nowhere else.

use crate::AdapterWeight;
use crate::handed::Said;
use crate::ops;
use crate::ops::rows::{Kept, Within};
use crate::star::bind::spelled::*;
use crate::star::bind::{Arg, Op, Row, StatedRows, result};
use crate::star::forward::{ValueHandle, dsl, dsl_try, held, root_input};
use crate::star::values::{AdapterWeightValue, weight};
use starlark::values::{UnpackValue, Value as Star, ValueLike};

/// What a lane reads of an input at the program's default size.
enum AtDefault {
    /// A voxel input's clip, its frames, height and width.
    Clip([u32; 3]),
    /// A row input's rows.
    Rows(u32),
}

impl<'v> Arg<'v> for AtDefault {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        if let Ok(rows) = u32::arg(v) {
            return Ok(Self::Rows(rows));
        }
        <[u32; 3]>::arg(v).map(Self::Clip).map_err(|why| {
            anyhow::anyhow!("a default is `[frames, height, width]` or a count of rows: {why}")
        })
    }
}

impl AtDefault {
    /// Whether the program's meta tells the most a lane reads of it by the
    /// size it is at.
    fn sized(&self) -> bool {
        matches!(self, Self::Clip(_)) && crate::meta::sizes().is_some()
    }

    /// The clip its most is counted in ([`crate::meta::Sizes::clip`]); its
    /// rows, a row input's.
    fn clip(&self) -> anyhow::Result<Option<[u32; 3]>> {
        Ok(match *self {
            Self::Rows(_) => None,
            Self::Clip(cells) => match crate::meta::sizes() {
                Some(sizes) => sizes.clip(cells),
                None => Some(cells),
            },
        })
    }

    /// The rows an input of `axis` states and its default in voxels or rows.
    /// One stating a clip and no most (`rows` none, or a multiple they are
    /// padded to) has it of the largest size the program's meta publishes
    /// ([`crate::meta::Sizes`]). A program of clips states no floor by it.
    fn on(
        self,
        axis: poem_ir::InputAxis,
        rows: Option<poem_ir::RowCount>,
    ) -> anyhow::Result<(Option<poem_ir::RowCount>, Option<u32>)> {
        match (self, axis) {
            (Self::Clip(cells), poem_ir::InputAxis::Voxel) => {
                let voxels = (cells.iter())
                    .try_fold(1u32, |held, &n| held.checked_mul(n))
                    .ok_or_else(|| {
                        anyhow::anyhow!("a default clip of {cells:?} is past every load")
                    })?;
                let Some(sizes) = crate::meta::sizes() else {
                    return Ok((rows, Some(voxels)));
                };
                let rows = match rows {
                    None => sizes.rows(cells, None)?,
                    Some(poem_ir::RowCount::Multiple(n)) => sizes.rows(cells, Some(n))?.or(rows),
                    stated => stated,
                };
                Ok((rows, (!sizes.clips()).then_some(voxels)))
            }
            (Self::Rows(n), poem_ir::InputAxis::Row | poem_ir::InputAxis::Lane) => {
                Ok((rows, Some(n)))
            }
            (Self::Rows(_), poem_ir::InputAxis::Voxel) => anyhow::bail!(
                "a voxel input's default is a clip's `[frames, height, width]`, not a count"
            ),
            (Self::Clip(_), _) => anyhow::bail!("a default of rows is a count, not a clip"),
        }
    }
}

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

/// Where an op writes the row `pages`: where the forward's rows land in a
/// state, unless the call says where.
fn lands(
    pages: &Row,
    page: Option<Value>,
    offset: Option<Value>,
) -> anyhow::Result<(Value, Value)> {
    match (page, offset, &pages.name) {
        (Some(page), Some(offset), _) => Ok((page, offset)),
        (None, None, Some(name)) => {
            let input = root_input()?;
            dsl("a state write", || {
                (input.write_page(name), input.write_offset(name))
            })
        }
        _ => anyhow::bail!(
            "a cache is written at the `write_page` and `write_offset` given, both, and a state \
             where its rows land"
        ),
    }
}

/// `given`, or what `table` finds of the rows `of` is on.
fn table(given: Option<Value>, of: &Value, table: fn(&Input) -> Value) -> anyhow::Result<Value> {
    match given {
        Some(given) => Ok(given),
        None => dsl("a table", || table(&Input::of(of))),
    }
}

pub(crate) static OPS: &[Op] = &[
    Op {
        module: "attn",
        name: "index_kv_append",
        params: &["k", "keys", "write_page", "write_offset"],
        call: |a, heap| {
            let k: Value = a.next()?;
            let keys: Row = a.next()?;
            let (page, offset) = lands(&keys, a.next()?, a.next()?)?;
            result(
                heap,
                dsl("attn.index_kv_append", || {
                    ops::attn::index_kv_append(&k, keys.id, &page, &offset)
                })?,
            )
        },
    },
    Op {
        module: "attn",
        name: "mla_kv_append",
        params: &["kv_c", "k_pe", "pages", "write_page", "write_offset"],
        call: |a, heap| {
            let kv_c: Value = a.next()?;
            let k_pe: Value = a.next()?;
            let pages: Row = a.next()?;
            let (page, offset) = lands(&pages, a.next()?, a.next()?)?;
            result(
                heap,
                dsl("attn.mla_kv_append", || {
                    ops::attn::mla_kv_append(&kv_c, &k_pe, pages.id, &page, &offset)
                })?,
            )
        },
    },
    Op {
        module: "attn",
        name: "pool_kv_append",
        params: &[
            "entries",
            "boundary_pos",
            "boundary_req",
            "pool",
            "ratio",
            "write_page",
            "write_offset",
        ],
        call: |a, heap| {
            let entries: Value = a.next()?;
            let at: Value = a.next()?;
            let of: Value = a.next()?;
            let pool: Row = a.next()?;
            let ratio: u32 = a.next()?;
            let (page, offset) = lands(&pool, a.next()?, a.next()?)?;
            result(
                heap,
                dsl("attn.pool_kv_append", || {
                    ops::attn::pool_kv_append(&entries, &at, &of, pool.id, &page, &offset, ratio)
                })?,
            )
        },
    },
    Op {
        module: "attn",
        name: "pool_state_write",
        params: &[
            "kv",
            "score",
            "pages",
            "head_dim",
            "ratio",
            "write_page",
            "write_offset",
        ],
        call: |a, heap| {
            let kv: Value = a.next()?;
            let score: Value = a.next()?;
            let pages: Row = a.next()?;
            let head_dim: u32 = a.next()?;
            let ratio: u32 = a.next()?;
            let (page, offset) = lands(&pages, a.next()?, a.next()?)?;
            result(
                heap,
                dsl("attn.pool_state_write", || {
                    ops::attn::pool_state_write(
                        &kv, &score, pages.id, &page, &offset, head_dim, ratio,
                    )
                })?,
            )
        },
    },
    Op {
        module: "attn",
        name: "pool_boundary",
        params: &["positions", "ratio", "row_valid"],
        call: |a, heap| {
            let positions: Value = a.next()?;
            let ratio: u32 = a.next()?;
            let valid = table(a.next()?, &positions, Input::row_valid)?;
            result(
                heap,
                dsl("attn.pool_boundary", || {
                    ops::attn::pool_boundary(&positions, &valid, ratio)
                })?,
            )
        },
    },
    Op {
        module: "attn",
        name: "pool_lse",
        params: &[
            "q",
            "positions",
            "entries",
            "ratio",
            "heads",
            "head_dim",
            "sm_scale",
            "selection",
            "top_k",
            "request_of_token",
        ],
        call: |a, heap| {
            let q: Value = a.next()?;
            let positions: Value = a.next()?;
            let entries: ValueId = a.next()?;
            let ratio: u32 = a.next()?;
            let heads: u32 = a.next()?;
            let head_dim: u32 = a.next()?;
            let sm_scale: f32 = a.next()?;
            let selection: Option<Value> = a.next()?;
            let top_k: Option<u32> = a.next()?;
            let requests = table(a.next()?, &q, Input::request_of_token)?;
            result(
                heap,
                dsl_try("attn.pool_lse", || {
                    ops::attn::pool_lse(
                        &q,
                        &positions,
                        &requests,
                        entries,
                        ratio,
                        heads,
                        head_dim,
                        sm_scale,
                        selection.as_ref(),
                        top_k,
                    )
                })?,
            )
        },
    },
    // (each of `of`'s rows' lane's last key)
    Op {
        module: "attn",
        name: "kv_ends",
        params: &["of", "pages"],
        call: |a, heap| {
            let of: Input = a.next()?;
            let pages: ValueId = a.next()?;
            result(
                heap,
                dsl("attn.kv_ends", || {
                    ops::attn::kv_ends(&of.request_of_token(), pages)
                })?,
            )
        },
    },
    Op {
        module: "attn",
        name: "window_sink",
        params: &[
            "q",
            "positions",
            "pages",
            "sink",
            "window",
            "head_dim",
            "sm_scale",
        ],
        call: |a, heap| {
            let q: Value = a.next()?;
            let positions: Value = a.next()?;
            let pages: ValueId = a.next()?;
            let sink: Weight = a.next()?;
            let window: u32 = a.next()?;
            let head_dim: u32 = a.next()?;
            let sm_scale: f32 = a.next()?;
            let requests = table(None, &q, Input::request_of_token)?;
            result(
                heap,
                dsl("attn.window_sink", || {
                    ops::attn::window_sink(
                        &q, &positions, &requests, pages, &sink, window, head_dim, sm_scale,
                    )
                })?,
            )
        },
    },
    Op {
        module: "attn",
        name: "latent_attention",
        params: &[
            "q",
            "q_pe",
            "pages",
            "heads",
            "kv_lora_rank",
            "sm_scale",
            "window",
            "lse",
            "selection",
        ],
        call: |a, heap| {
            let q: Value = a.next()?;
            let q_pe: Value = a.next()?;
            let pages: ValueId = a.next()?;
            let heads: u32 = a.next()?;
            let kv_lora_rank: u32 = a.next()?;
            let sm_scale: f32 = a.next()?;
            let window: Option<u32> = a.next()?;
            let lse: Option<bool> = a.next()?;
            let selection: Option<Value> = a.next()?;
            result(
                heap,
                dsl("attn.latent_attention", || {
                    ops::rows::latent_attention(
                        &q,
                        &q_pe,
                        pages,
                        heads,
                        kv_lora_rank,
                        sm_scale,
                        window,
                        lse.unwrap_or(false),
                        selection.as_ref(),
                    )
                })?,
            )
        },
    },
    // (`segments`, the bounds another op gives of rows that lie between them)
    Op {
        module: "attn",
        name: "dense",
        params: &["q", "k", "v", "head_dim", "sm_scale", "within", "segments"],
        call: |a, heap| {
            let q: Value = a.next()?;
            let k: Value = a.next()?;
            let v: Value = a.next()?;
            let head_dim: u32 = a.next()?;
            let sm_scale: f32 = a.next()?;
            let within: Option<Within> = a.next()?;
            let segments: Option<Value> = a.next()?;
            anyhow::ensure!(
                within.is_none() || segments.is_none(),
                "`within` says which rows an attention packs, `segments` where rows already \
                 packed end"
            );
            result(
                heap,
                dsl_try("attn.dense", || {
                    ops::rows::dense(
                        &q,
                        &k,
                        &v,
                        head_dim,
                        sm_scale,
                        within.unwrap_or(Within::Request),
                        segments.as_ref(),
                    )
                })?,
            )
        },
    },
    Op {
        module: "gather",
        name: "grid_taps",
        params: &["positions", "kind", "side"],
        call: |a, heap| {
            let positions: Value = a.next()?;
            let kind: TapKind = a.next()?;
            let side: u32 = a.next()?;
            result(
                heap,
                dsl("gather.grid_taps", || {
                    let rows = Input::of(&positions);
                    let (grids, segments) = (rows.image_grids(), rows.patch_segments());
                    ops::gather::grid_taps(&positions, &grids, &segments, kind, side)
                })?,
            )
        },
    },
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
            let (write_page, write_offset) = lands(&pages, write_page, write_offset)?;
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
        module: "linear",
        name: "lm_head",
        params: &["act", "w"],
        call: |a, heap| {
            let act: Value = a.next()?;
            let w: Weight = a.next()?;
            let y = dsl("linear.lm_head", || ops::linear::lm_head(&act, &w))?;
            let path = crate::star::paths::head_at(&w);
            let y = match (crate::star::method::asked_at(&path), &w.shape[..]) {
                (Some((method, rank)), &[out_dim, in_dim]) => {
                    let banks = method.laid(&path, [out_dim, in_dim], None, rank)?;
                    dsl("linear.lm_head", || method.correct(&banks, &act, &y))??
                }
                _ => y,
            };
            result(heap, y)
        },
    },
    Op {
        module: "linear",
        name: "indexed_matmul",
        params: &["x", "bank", "routes", "top_k", "bias"],
        call: |a, heap| {
            let x: Value = a.next()?;
            let bank: Weight = a.next()?;
            let routes: Value = a.next()?;
            let top_k: u32 = a.next()?;
            let bias: Option<Weight> = a.next()?;
            let y = dsl("linear.indexed_matmul", || {
                ops::linear::indexed_matmul(&x, &bank, &routes, top_k, bias.as_ref())
            })?;
            let y = match (crate::star::method::asked_at(&bank.name), &bank.shape[..]) {
                (Some((method, rank)), &[experts, out_dim, in_dim]) => {
                    let banks = method.laid(&bank.name, [out_dim, in_dim], Some(experts), rank)?;
                    dsl("linear.indexed_matmul", || {
                        let correct = || method.correct(&banks, &x, &y);
                        ops::linear::by_expert(&routes, experts, top_k, correct)
                    })??
                }
                _ => y,
            };
            result(heap, y)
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
    // (`dtype`, its rows' where it is not the one the program computes in;
    // `grid`, the `[h, w]` every picture of it is, `default`, what a lane
    // reads at the default size its meta publishes (a voxel input's clip,
    // `[frames, height, width]` of it; a row input's rows), and `behind`, that
    // each row's value is a slot of its lane's cache behind it, are the
    // package's to state or not, past the rows)
    Op {
        module: "inputs",
        name: "input",
        params: &[
            "inputs", "name", "axis", "width", "dtype", "rows", "grid", "default", "behind",
        ],
        call: |a, heap| {
            let inputs: Input = a.next()?;
            let name: String = a.next()?;
            let axis: poem_ir::InputAxis = a.next()?;
            let width: u32 = a.next()?;
            let dtype: Option<Dtype> = a.next()?;
            let dtype = dtype.map_or_else(|| crate::star::layout::own_dtype("an input"), Ok)?;
            let stated: Option<StatedRows> = a.next()?;
            let grid: Option<[u32; 2]> = a.next()?;
            let default: Option<AtDefault> = a.next()?;
            let behind: Option<bool> = a.next()?;
            let clip = stated.as_ref().and_then(|stated| stated.clip);
            let rows = stated.map(|stated| stated.rows);
            let said = match (&default, clip, grid) {
                // (what a later reading reads of it, `crate::handed`)
                (Some(at), None, _) if at.sized() || rows.is_some() => at.clip()?.map(Said::Clip),
                (_, Some(clip), _) => Some(Said::Clip(clip)),
                (_, _, Some([h, w])) => Some(Said::Clip([1, h, w])),
                _ => rows.is_none().then_some(Said::Nothing),
            };
            let (rows, default) = match default {
                Some(at) => at.on(axis, rows)?,
                None => (rows, None),
            };
            // (a voxel input stating nothing has no most a lane: each
            // deployment seats it from the room its stated needs leave)
            let silent = axis == poem_ir::InputAxis::Voxel && grid.is_none();
            let rows = rows.or(silent.then_some(poem_ir::RowCount::Unbounded));
            result(
                heap,
                dsl("inputs.input", || {
                    let stated = poem_ir::GuestInput {
                        name,
                        rows,
                        default,
                        grid,
                        behind: behind.unwrap_or(false),
                    };
                    inputs.input_passed(stated, said, dtype, axis, width)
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
        params: &["inputs", "most", "default"],
        call: |a, heap| {
            let inputs: Input = a.next()?;
            let most: Option<u32> = a.next()?;
            let default: Option<u32> = a.next()?;
            result(
                heap,
                dsl("inputs.tokens", || inputs.tokens_stated(most, default))?,
            )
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
