//! What a format may use: the names and attributes of the checkpoint it
//! recognizes, and the reads that land its tensors on a deployment's weights.
//!
//! A read is stated, not performed: `formats(m)` names what lands where,
//! and the builder the contract is built by performs it, refusing a missing or
//! misshapen tensor.

use std::cell::RefCell;
use std::fmt;
use std::sync::Arc;

use crate::Weight;
use crate::import::format::{Stated, attribute, config};
use allocative::Allocative;
use either::Either;
use starlark::any::ProvidesStaticType;
use starlark::environment::{GlobalsBuilder, Methods, MethodsBuilder};
use starlark::starlark_simple_value;
use starlark::values::ValueLike;
use starlark::values::dict::UnpackDictEntries;
use starlark::values::float::UnpackFloat;
use starlark::values::list::UnpackList;
use starlark::values::none::{NoneOr, NoneType};
use starlark::values::structs::AllocStruct;
use starlark::values::{Heap, NoSerialize, StarlarkValue, Value};
use starlark_derive::{starlark_module, starlark_value};

use crate::star::values::DtypeValue;
use checkpoint::codec::coded::{Code, Levels};
use checkpoint::codec::trellis::{Rates, Tiles, Trellis};
use checkpoint::contract::{Expr, TensorContract, TensorType};
use checkpoint::types::Encoding;

/// One read a format states.
pub(crate) enum Read {
    One(Weight, String),
    Concat(Weight, Vec<String>),
    ConcatPadded(Weight, Vec<String>),
    Stack(Weight, Vec<Vec<String>>),
    Over(Weight, String, Expr),
    Expr(Weight, Expr),
    /// (its first column, their count, and the columns of the whole row)
    Columns(Weight, String, i64, i64, Option<i64>),
    Rows(Weight, String, i64, i64),
    Gathered(Weight, String, Vec<i64>),
    Scaled(Weight, String, f32),
    Own(Weight, Option<crate::import::Within>),
    Push(TensorContract),
    Extend(Vec<TensorContract>),
}

impl Read {
    /// Lands this read on `b`.
    pub(crate) fn onto(
        self,
        b: &mut crate::import::Builder<'_>,
    ) -> Result<(), crate::import::Error> {
        match self {
            Read::One(w, from) => b.read(&w, from),
            Read::Concat(w, from) => b.read_concat(&w, from),
            Read::ConcatPadded(w, from) => b.read_concat_padded(&w, from),
            Read::Stack(w, rows) => b.read_stack(&w, rows),
            Read::Over(w, from, over) => b.read_over(&w, from, |_| over),
            Read::Expr(w, expr) => b.read_expr(&w, expr),
            Read::Columns(w, from, start, len, row) => b.read_columns(&w, from, start, len, row),
            Read::Rows(w, from, start, len) => b.read_rows(&w, from, start, len),
            Read::Gathered(w, from, rows) => b.read_gathered(&w, from, rows),
            Read::Scaled(w, from, factor) => b.read_scaled(&w, from, factor),
            Read::Own(w, within) => b.read_held(&w, within.as_ref()),
            Read::Push(t) => b.push(t),
            Read::Extend(ts) => b.extend(ts),
        }
    }
}

/// A release's quantized leg as its format states it (`layout(...)`).
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct LayoutValue(#[allocative(skip)] pub(crate) crate::import::layout::Layout);

starlark_simple_value!(LayoutValue);

impl fmt::Display for LayoutValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "layout({:?}, {:?})", self.0.scheme, self.0.dtype)
    }
}

#[starlark_value(type = "layout")]
impl<'v> StarlarkValue<'v> for LayoutValue {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        match attribute {
            "dtype" => Some(heap.alloc(DtypeValue(self.0.dtype))),
            _ => crate::import::layout::Plane::named(attribute).map(|plane| {
                self.0
                    .planes
                    .get(&plane)
                    .map_or_else(Value::new_none, |name| heap.alloc(name.as_str()))
            }),
        }
    }
}

/// A tensor a read computes from the checkpoint's.
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct ExprValue(#[allocative(skip)] pub(crate) Expr);

starlark_simple_value!(ExprValue);

impl fmt::Display for ExprValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "expr({})", self.0.node_name())
    }
}

#[starlark_value(type = "expr")]
impl<'v> StarlarkValue<'v> for ExprValue {
    fn get_methods() -> Option<&'static Methods> {
        Some(EXPR_METHODS_STATICS.methods())
    }
}

fn expr_of(v: Value<'_>) -> anyhow::Result<Expr> {
    v.downcast_ref::<ExprValue>()
        .map(|e| e.0.clone())
        .ok_or_else(|| anyhow::anyhow!("an expr was wanted, not {}", v.get_type()))
}

/// A tensor a contract states whole: its name, what computes it, its shape
/// and encoding, and what scales it.
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct TensorValue(#[allocative(skip)] pub(crate) TensorContract);

starlark_simple_value!(TensorValue);

impl fmt::Display for TensorValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "tensor({:?})", self.0.name)
    }
}

#[starlark_value(type = "tensor")]
impl<'v> StarlarkValue<'v> for TensorValue {}

/// How a tensor's bytes are stored.
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct EncodingValue(#[allocative(skip)] pub(crate) Encoding);

starlark_simple_value!(EncodingValue);

impl fmt::Display for EncodingValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

#[starlark_value(type = "encoding")]
impl<'v> StarlarkValue<'v> for EncodingValue {
    fn get_methods() -> Option<&'static Methods> {
        Some(ENCODING_METHODS_STATICS.methods())
    }

    fn equals(&self, other: Value<'v>) -> starlark::Result<bool> {
        Ok(other
            .downcast_ref::<EncodingValue>()
            .is_some_and(|other| other.0 == self.0))
    }
}

/// A checkpoint attribute as Starlark spells it.
fn cbor<'v>(v: &ztensor::format::cbor::Value, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
    use ztensor::format::cbor::Value as C;
    Ok(match v {
        C::Bool(b) => Value::new_bool(*b),
        C::Uint(n) => heap.alloc(*n),
        C::Nint(n) => heap.alloc(-1 - i64::try_from(*n)?),
        C::Float(x) => heap.alloc(*x),
        C::Text(t) => heap.alloc(t.as_str()),
        C::Array(items) => {
            let items = items
                .iter()
                .map(|item| cbor(item, heap))
                .collect::<anyhow::Result<Vec<_>>>()?;
            heap.alloc(items)
        }
        other => anyhow::bail!("an attribute of {other:?} has no Starlark spelling here"),
    })
}

#[starlark_module]
fn encoding_methods(builder: &mut MethodsBuilder) {
    /// The dtype of plain values, or `None` for a quantized encoding.
    #[starlark(attribute)]
    fn raw(this: &EncodingValue) -> anyhow::Result<NoneOr<DtypeValue>> {
        Ok(match this.0 {
            Encoding::Raw(dtype) => NoneOr::Other(DtypeValue(dtype)),
            _ => NoneOr::None,
        })
    }
}

fn tensor_of(v: Value<'_>) -> anyhow::Result<TensorContract> {
    v.downcast_ref::<TensorValue>()
        .map(|t| t.0.clone())
        .ok_or_else(|| anyhow::anyhow!("a tensor was wanted, not {}", v.get_type()))
}

fn axis(axis: u32) -> anyhow::Result<u8> {
    u8::try_from(axis).map_err(|_| anyhow::anyhow!("axis {axis} is past any tensor's"))
}

#[starlark_module]
fn expr_methods(builder: &mut MethodsBuilder) {
    /// `len` items of `axis` from `start`.
    fn slice(
        this: &ExprValue,
        #[starlark(require = pos)] axis: u32,
        #[starlark(require = pos)] start: i64,
        #[starlark(require = pos)] len: i64,
    ) -> anyhow::Result<ExprValue> {
        Ok(ExprValue(this.0.clone().slice(
            self::axis(axis)?,
            start,
            len,
        )))
    }

    /// `len` items of `axis` from `start`, every `step`-th.
    fn stride(
        this: &ExprValue,
        #[starlark(require = pos)] axis: u32,
        #[starlark(require = pos)] start: i64,
        #[starlark(require = pos)] len: i64,
        #[starlark(require = pos)] step: i64,
    ) -> anyhow::Result<ExprValue> {
        Ok(ExprValue(this.0.clone().stride(
            self::axis(axis)?,
            start,
            len,
            step,
        )))
    }

    /// The items of `axis` at `indices`.
    fn gather(
        this: &ExprValue,
        #[starlark(require = pos)] axis: u32,
        #[starlark(require = pos)] indices: UnpackList<i64>,
    ) -> anyhow::Result<ExprValue> {
        Ok(ExprValue(
            this.0.clone().gather(self::axis(axis)?, indices.items),
        ))
    }

    /// The same bytes read as `shape` (`-1` the one extent left to infer)
    /// of `encoding`.
    fn transmute(
        this: &ExprValue,
        #[starlark(require = pos)] shape: UnpackList<i64>,
        #[starlark(require = pos)] encoding: &EncodingValue,
    ) -> anyhow::Result<ExprValue> {
        Ok(ExprValue(this.0.clone().transmute(TensorType::new(
            shape.items,
            encoding.0.clone(),
        ))))
    }

    /// The values of a `shape` tensor of `encoding` with its axes put in the
    /// order `axes` (`y[i0, i1, ..] = x[.., i_k at axes[k], ..]`), the output
    /// axes in `flip` run backwards: one gather over the whole tensor.
    fn permute(
        this: &ExprValue,
        #[starlark(require = pos)] shape: UnpackList<i64>,
        #[starlark(require = pos)] axes: UnpackList<u32>,
        #[starlark(require = pos)] encoding: &EncodingValue,
        #[starlark(require = named, default = UnpackList::default())] flip: UnpackList<u32>,
    ) -> anyhow::Result<ExprValue> {
        Ok(ExprValue(crate::import::permuted(
            &this.0,
            shape.items,
            axes.items,
            &encoding.0,
            &flip.items,
        )?))
    }

    /// This `[rows, cols]` tensor turned, `[cols, rows]`, element by element.
    fn turned(
        this: &ExprValue,
        #[starlark(require = pos)] shape: UnpackList<i64>,
        #[starlark(require = pos)] encoding: &EncodingValue,
    ) -> anyhow::Result<ExprValue> {
        Ok(ExprValue(this.0.clone().repack(
            checkpoint::types::RepackLayout::Transposed,
            TensorType::new(shape.items, encoding.0.clone()),
        )))
    }

    /// These `[rows, cols / 8]` words, each eight 4-bit values along its row,
    /// the low one first, as a byte each, turned: `shape`, `[cols, rows]`.
    fn turned_nibbles(
        this: &ExprValue,
        #[starlark(require = pos)] shape: UnpackList<i64>,
    ) -> anyhow::Result<ExprValue> {
        Ok(ExprValue(this.0.clone().repack(
            checkpoint::types::RepackLayout::GptqU4Zeros,
            TensorType::new(shape.items, crate::import::encoding(crate::Dtype::U8)),
        )))
    }

    /// The values re-encoded as `encoding`. A release's block-scaled FP8
    /// source states the block `factors` its codes are scaled by (the
    /// checkpoint's tensor of that name), and the `chunks` its rows are
    /// stored cut into, each under factors of its own.
    fn cast(
        this: &ExprValue,
        #[starlark(require = pos)] encoding: &EncodingValue,
        #[starlark(require = named, default = 0)] chunks: u32,
        #[starlark(require = named, default = NoneOr::None)] factors: NoneOr<String>,
    ) -> anyhow::Result<ExprValue> {
        if let NoneOr::Other(factors) = factors {
            let codes: Vec<String> = this.0.sources().into_iter().map(str::to_string).collect();
            let [codes] = &codes[..] else {
                anyhow::bail!(
                    "a cast stating `factors = {factors:?}` reads one tensor of codes, not {codes:?}"
                );
            };
            crate::import::layout::scaled(codes, &factors);
        }
        Ok(ExprValue(
            this.0.clone().cast_chunked(encoding.0.clone(), chunks),
        ))
    }

    /// The values times `factor`.
    fn scale(
        this: &ExprValue,
        #[starlark(require = pos)] factor: UnpackFloat,
    ) -> anyhow::Result<ExprValue> {
        Ok(ExprValue(this.0.clone().scale(factor.0 as f32)))
    }

    /// The values times `by`, a tensor of factors each blocking an equal
    /// part of every axis (one factor of shape `[1, 1]` scales the whole).
    fn scale_by<'v>(
        this: &ExprValue,
        #[starlark(require = pos)] by: Value<'v>,
    ) -> anyhow::Result<ExprValue> {
        Ok(ExprValue(this.0.clone().scale_per_block(expr_of(by)?)))
    }

    /// The values plus `by`, a declared tensor (`out(name)`) of addends of
    /// the values' rank, each adding to an equal block of every axis, some
    /// block wider than an element (`scale_by`'s twin): a table tiled over
    /// the values is the values read with its period as an axis of its own.
    fn bias_by<'v>(
        this: &ExprValue,
        #[starlark(require = pos)] by: Value<'v>,
    ) -> anyhow::Result<ExprValue> {
        Ok(ExprValue(this.0.clone().bias_per_block(expr_of(by)?)))
    }

    /// The values of a `[.., h, w]` tensor, its last two axes resized to
    /// `size` (`[h', w']`) as torch's `F.interpolate(mode="bicubic",
    /// align_corners=False)` resizes them (`checkpoint::bicubic`): f32
    /// `[b, h', w']`, the leading axes one (`b` their product). `shape` and
    /// `encoding` are the tensor's own: by default, a `src(name)`'s as the
    /// checkpoint stores it. A resize is a load step of its own: a read
    /// states it as a tensor (`tensor(name, ..)`) and reads that (`out`).
    /// `antialias`: as with `antialias=True`.
    fn resize_bicubic(
        this: &ExprValue,
        #[starlark(require = pos)] size: UnpackList<i64>,
        #[starlark(require = named, default = false)] antialias: bool,
        #[starlark(require = named, default = NoneOr::None)] shape: NoneOr<UnpackList<i64>>,
        #[starlark(require = named, default = NoneOr::None)] encoding: NoneOr<&EncodingValue>,
    ) -> anyhow::Result<ExprValue> {
        let stored = |what: &str| match &this.0 {
            Expr::Src(name) => tensor(name, Clone::clone),
            other => anyhow::bail!(
                "a resize of {} states the {what} it reads (`{what} = ..`)",
                other.node_name()
            ),
        };
        let shape = match shape {
            NoneOr::Other(shape) => shape.items,
            NoneOr::None => (stored("shape")?.0.into_iter())
                .map(i64::try_from)
                .collect::<Result<_, _>>()?,
        };
        let encoding = match encoding {
            NoneOr::Other(encoding) => encoding.0.clone(),
            NoneOr::None => stored("encoding")?.1.map_err(|why| {
                anyhow::Error::new(Unlike(format!(
                    "a resize reads a tensor stored in terms no reader names ({why})"
                )))
            })?,
        };
        Ok(ExprValue(resized_bicubic(
            this.0.clone(),
            &shape,
            &encoding,
            &size.items,
            antialias,
        )?))
    }

    /// The values plus `by`.
    fn bias(
        this: &ExprValue,
        #[starlark(require = pos)] by: UnpackFloat,
    ) -> anyhow::Result<ExprValue> {
        Ok(ExprValue(this.0.clone().bias(by.0 as f32)))
    }

    /// The values at least `floor`.
    fn at_least(
        this: &ExprValue,
        #[starlark(require = pos)] floor: UnpackFloat,
    ) -> anyhow::Result<ExprValue> {
        use checkpoint::contract::UnaryOp;
        Ok(ExprValue(
            this.0
                .clone()
                .unary(UnaryOp::AtLeast((floor.0 as f32).to_bits())),
        ))
    }

    /// The values modulo `m`, non-negative (integers exactly): a cut's
    /// expert ids folded into the `m` experts it keeps.
    fn rem(this: &ExprValue, #[starlark(require = pos)] m: u32) -> anyhow::Result<ExprValue> {
        use checkpoint::contract::UnaryOp;
        anyhow::ensure!(m > 0, "a remainder is modulo a positive count, not 0");
        Ok(ExprValue(this.0.clone().unary(UnaryOp::Rem(m))))
    }

    /// The values put through `op`: "neg_ln" (`ln(-x)`), "sqrt", "rsqrt",
    /// "sigmoid", "square" or "recip" (`1 / x`).
    fn unary(this: &ExprValue, #[starlark(require = pos)] op: &str) -> anyhow::Result<ExprValue> {
        use checkpoint::contract::UnaryOp;
        let op = match op {
            "neg_ln" => UnaryOp::NegLn,
            "sqrt" => UnaryOp::Sqrt,
            "rsqrt" => UnaryOp::Rsqrt,
            "sigmoid" => UnaryOp::Sigmoid,
            "square" => UnaryOp::Square,
            "recip" => UnaryOp::Recip,
            other => {
                anyhow::bail!(
                    "a unary op is neg_ln, sqrt, rsqrt, sigmoid, square or recip, not {other:?}"
                )
            }
        };
        Ok(ExprValue(this.0.clone().unary(op)))
    }

    /// The values summed over `axes` (each kept at extent 1), accumulated
    /// and held in f32.
    fn sum(
        this: &ExprValue,
        #[starlark(require = pos)] axes: UnpackList<u32>,
    ) -> anyhow::Result<ExprValue> {
        Ok(ExprValue(this.0.clone().sum(axes.items)))
    }

    /// The f32 values codes on a table of `levels` hold, a row `cols` of them
    /// under a gain a `group` (`gains`, a declared tensor). Rows are stored
    /// `band` together, `block` columns at a time, a block its `planes`
    /// (`(bits, run)`) in turn, each the next bits of a code from the lowest:
    /// `run` columns at a time, every row's in turn, the first column in the
    /// lowest bits; gains group by group, every row's of a band in turn.
    fn levels<'v>(
        this: &ExprValue,
        #[starlark(require = pos)] levels: UnpackList<UnpackFloat>,
        #[starlark(require = named)] gains: Value<'v>,
        #[starlark(require = named)] cols: u32,
        #[starlark(require = named)] group: u32,
        #[starlark(require = named)] planes: UnpackList<(u32, u32)>,
        #[starlark(require = named, default = NoneOr::None)] block: NoneOr<u32>,
        #[starlark(require = named, default = 1)] band: u32,
    ) -> anyhow::Result<ExprValue> {
        let code = Code::Levels(Levels {
            levels: bits_of(levels),
            cols,
            band,
            block: block.into_option().unwrap_or(cols),
            planes: planes.items,
            group,
        });
        coded(this, vec![gains], code)
    }

    /// The f32 values tail-biting trellis streams hold, a row `cols` of them
    /// under a gain of its own (`gains`, `[rows]`, or `[experts, rows]` with
    /// a `rates` table, `[experts, n]` u32, whose columns `rate` and `at` are
    /// each expert's rate and first byte). A stream is `steps` codes of
    /// `rate` bits, the highest bit first; the state at each, the last bits
    /// up to its end, is mixed (`s ^= s >> shift`, `s *= by` for each
    /// `(shift, by)` of `mix`) and names from its lowest bits a row of
    /// `table` (i8, times `unit`), a sign for each of the row's values and a
    /// turn of them. With `tiles` (`(rows, steps)`), that many rows are
    /// stored together, that many steps of each at a time, in planes of 16,
    /// 8, 4 and 2 bytes.
    fn trellis<'v>(
        this: &ExprValue,
        #[starlark(require = named)] table: Value<'v>,
        #[starlark(require = named)] gains: Value<'v>,
        #[starlark(require = named)] cols: u32,
        #[starlark(require = named)] steps: u32,
        #[starlark(require = named)] mix: UnpackList<(u32, u32)>,
        #[starlark(require = named)] unit: UnpackFloat,
        #[starlark(require = named)] rate: u32,
        #[starlark(require = named, default = 0)] at: u32,
        #[starlark(require = named, default = NoneOr::None)] rates: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] tiles: NoneOr<(u32, u32)>,
    ) -> anyhow::Result<ExprValue> {
        let rates = rates.into_option();
        let code = Code::Trellis(Trellis {
            steps,
            mix: mix.items,
            unit: (unit.0 as f32).to_bits(),
            cols,
            rates: match rates {
                Some(_) => Rates::PerExpert { rate, at },
                None => Rates::Uniform(rate),
            },
            tiles: (tiles.into_option()).map(|(rows, steps)| Tiles { rows, steps }),
        });
        coded(
            this,
            [gains, table].into_iter().chain(rates).collect(),
            code,
        )
    }

    /// The f32 values of a weight whose input side is stored turned, turned
    /// back: stored are `W Kᵀ` of `K = (mix ⊗ H) signs`, `signs` one an
    /// input, `mix` the `[n, n]` orthogonal mix across `n` equal blocks and
    /// `H` the normalised Sylvester Hadamard of a block (both declared
    /// tensors).
    fn turned_back<'v>(
        this: &ExprValue,
        #[starlark(require = named)] signs: Value<'v>,
        #[starlark(require = named)] mix: Value<'v>,
    ) -> anyhow::Result<ExprValue> {
        coded(this, vec![signs, mix], Code::Turned)
    }

    /// The f32 values of a matrix plus the product of `a` and `b`, declared
    /// tensors.
    fn plus_product<'v>(
        this: &ExprValue,
        #[starlark(require = pos)] a: Value<'v>,
        #[starlark(require = pos)] b: Value<'v>,
    ) -> anyhow::Result<ExprValue> {
        coded(this, vec![a, b], Code::LowRank)
    }

    /// The rows of a matrix at the places `at` holds (a declared u32
    /// tensor): `gather`, its indices the checkpoint's own. With `tables` (a
    /// declared u8 tensor), a row's place is in the table that names, each
    /// table's first row in `starts`.
    fn rows_at<'v>(
        this: &ExprValue,
        #[starlark(require = pos)] at: Value<'v>,
        #[starlark(require = named, default = NoneOr::None)] tables: NoneOr<Value<'v>>,
        #[starlark(require = named, default = UnpackList::default())] starts: UnpackList<u32>,
    ) -> anyhow::Result<ExprValue> {
        let by = std::iter::once(at).chain(tables.into_option()).collect();
        let starts = starts.items;
        coded(this, by, Code::Rows { starts })
    }

    /// This rank's share along `axis`.
    fn shard(this: &ExprValue, #[starlark(require = pos)] axis: u32) -> anyhow::Result<ExprValue> {
        Ok(ExprValue(this.0.clone().shard(self::axis(axis)?)))
    }
}

fn bits_of(values: UnpackList<UnpackFloat>) -> Vec<u32> {
    let bits = values.items.iter().map(|v| (v.0 as f32).to_bits());
    bits.collect()
}

/// The f32 values `plane` holds, read as `code` states with the declared
/// tensors `by`.
fn coded(plane: &ExprValue, by: Vec<Value<'_>>, code: Code) -> anyhow::Result<ExprValue> {
    let by = by.into_iter().map(expr_of).collect::<anyhow::Result<_>>()?;
    let to = Encoding::Raw(checkpoint::types::DType::F32);
    Ok(ExprValue(plane.0.clone().coded(by, code, to)))
}

/// `expr`, a `shape` tensor of `encoding`, its last two axes resized to
/// `size` by [`checkpoint::bicubic`]: read as f32, its leading axes one
/// batch, `[batch, h', w']` (the repack outermost, the step a plan runs).
pub(crate) fn resized_bicubic(
    expr: Expr,
    shape: &[i64],
    encoding: &Encoding,
    size: &[i64],
    antialias: bool,
) -> anyhow::Result<Expr> {
    use checkpoint::types::{DType, RepackLayout};
    let ([.., h, w], [to_h, to_w]) = (shape, size) else {
        return Err(Unlike(format!(
            "a bicubic resize reads [.., h, w] into [h', w'], not {shape:?} into {size:?}"
        ))
        .into());
    };
    anyhow::ensure!(
        shape.iter().chain(size).all(|&n| n > 0),
        "a bicubic resize of {shape:?} to {size:?} has an empty axis"
    );
    let from = match encoding {
        Encoding::Raw(dtype @ (DType::F32 | DType::Bf16 | DType::F16)) => *dtype,
        other => {
            let why = format!("a bicubic resize reads f32, bf16 or f16 values, not {other:?}");
            return Err(Unlike(why).into());
        }
    };
    let batch: i64 = shape[..shape.len() - 2].iter().product();
    let planes = vec![batch, *h, *w];
    let expr = if shape == planes {
        expr
    } else {
        expr.transmute(TensorType::new(planes, encoding.clone()))
    };
    Ok(expr.repack(
        RepackLayout::Bicubic { from, antialias },
        TensorType::new(vec![batch, *to_h, *to_w], Encoding::Raw(DType::F32)),
    ))
}

/// What a format may read of a checkpoint without reading its bytes: its
/// tensors' names, shapes and stored encodings, and its attributes.
pub(crate) struct Snapshot {
    names: std::collections::HashSet<String>,
    tensors: std::collections::HashMap<String, (Vec<u64>, Result<Encoding, String>)>,
    attributes: Option<ztensor::format::cbor::Value>,
    /// What each file states of itself, once each ([`Source::attributes_of`]),
    /// and the one each tensor's file states, by its index there.
    ///
    /// [`Source::attributes_of`]: ztensor::Source::attributes_of
    stated: Vec<ztensor::format::cbor::Value>,
    stated_by: std::collections::HashMap<String, usize>,
}

/// What a survey for adapters tells of a program's weights ([`ADAPTING`]).
#[derive(Default)]
pub(crate) struct Adapting {
    /// The released tensors the adapters correct, all the survey knows of the
    /// checkpoint.
    pub(crate) shapes: crate::import::lay::Shapes,
    /// Whether every plain weight asked after is taken to be there too: what a
    /// release may hold and need not.
    pub(crate) whole: bool,
    /// How each weight reading any of them reads it, where its reader says.
    pub(crate) laid: std::collections::BTreeMap<String, Expr>,
    /// The program's `linear`s and `expert_bank`s, by their weights' names: the
    /// path of each, its experts (1 of a `linear`), and its rows, every
    /// expert's under the last one's, by its columns.
    pub(crate) linears: std::collections::BTreeMap<String, (String, usize, [usize; 2])>,
    /// Whether any format told all it reads.
    pub(crate) told: bool,
    /// The formats that did not, each with why.
    pub(crate) failed: Vec<String>,
}

impl Adapting {
    fn corrects(&self, names: &[String]) -> bool {
        names.iter().any(|name| self.shapes.contains_key(name))
    }
}

/// Notes that the `linear` or `expert_bank` at `path` holds the weight `w`,
/// where a survey for adapters asks.
pub(crate) fn note_linear(path: &str, w: &Weight) {
    ADAPTING.with(|a| {
        let (experts, rows, cols) = match w.shape[..] {
            [rows, cols] => (1, rows, cols),
            [experts, rows, cols] => (experts, experts * rows, cols),
            _ => return,
        };
        if let Some(adapting) = a.borrow_mut().as_mut() {
            let site = (
                path.to_string(),
                experts as usize,
                [rows as usize, cols as usize],
            );
            adapting.linears.insert(w.name.clone(), site);
        }
    });
}

impl Snapshot {
    /// The checkpoint a survey for adapters knows of: the tensors they
    /// correct, where one runs.
    pub(crate) fn assumed() -> Option<Arc<Snapshot>> {
        ADAPTING.with(|a| {
            let a = a.borrow();
            let shapes = &a.as_ref()?.shapes;
            let plain = Ok(Encoding::Raw(checkpoint::types::DType::Bf16));
            let tensors = (shapes.iter())
                .map(|(name, shape)| {
                    let shape = shape.iter().map(|&n| n as u64).collect();
                    (name.clone(), (shape, plain.clone()))
                })
                .collect();
            Some(Arc::new(Snapshot {
                names: shapes.keys().cloned().collect(),
                tensors,
                attributes: None,
                stated: Vec::new(),
                stated_by: std::collections::HashMap::new(),
            }))
        })
    }

    /// A checkpoint holding nothing: what a program's formats are probed
    /// over before one is at hand.
    pub(crate) fn empty() -> Arc<Snapshot> {
        Arc::new(Snapshot {
            names: std::collections::HashSet::new(),
            tensors: std::collections::HashMap::new(),
            attributes: None,
            stated: Vec::new(),
            stated_by: std::collections::HashMap::new(),
        })
    }

    /// `src`'s headers: the one copy of them while they are [`Shared`].
    pub(crate) fn of(src: &ztensor::Source) -> Arc<Snapshot> {
        let shared = SHARED.with(|s| {
            s.borrow()
                .as_ref()
                .filter(|(of, _)| std::ptr::eq(*of, src))
                .map(|(_, snapshot)| snapshot.clone())
        });
        shared.unwrap_or_else(|| Arc::new(Snapshot::copied(src)))
    }

    fn copied(src: &ztensor::Source) -> Snapshot {
        let tensors = src
            .names()
            .filter_map(|name| {
                let tensor = src.get(name)?;
                let encoding =
                    checkpoint::file::encoding_of(&tensor).map_err(|why| why.to_string());
                Some((name.to_string(), (tensor.shape().to_vec(), encoding)))
            })
            .collect();
        let mut seen: Vec<*const ztensor::format::cbor::Value> = Vec::new();
        let mut stated = Vec::new();
        let mut stated_by = std::collections::HashMap::new();
        for name in src.names() {
            let Some(own) = src.attributes_of(name) else {
                continue;
            };
            let at = seen.iter().position(|&p| std::ptr::eq(p, own));
            let at = at.unwrap_or_else(|| {
                seen.push(std::ptr::from_ref(own));
                stated.push(own.clone());
                stated.len() - 1
            });
            stated_by.insert(name.to_string(), at);
        }
        Snapshot {
            names: src.names().map(str::to_string).collect(),
            tensors,
            attributes: src.attributes().cloned(),
            stated,
            stated_by,
        }
    }
}

/// While held, every program read over `src` on this thread reads one copy of
/// its headers: a release stored expert by expert names some 200,000 tensors,
/// and trying many programs over it would copy them many times.
pub struct Shared<'a> {
    was: Option<(*const ztensor::Source, Arc<Snapshot>)>,
    _src: std::marker::PhantomData<&'a ztensor::Source>,
}

impl<'a> Shared<'a> {
    #[must_use]
    pub fn over(src: &'a ztensor::Source) -> Shared<'a> {
        let snapshot = Snapshot::of(src);
        Shared {
            was: SHARED.with(|s| s.borrow_mut().replace((std::ptr::from_ref(src), snapshot))),
            _src: std::marker::PhantomData,
        }
    }
}

impl Drop for Shared<'_> {
    fn drop(&mut self) {
        SHARED.with(|s| *s.borrow_mut() = self.was.take());
    }
}

/// The reads a program states that the checkpoint being probed cannot fill:
/// each weight's name and why, the first ending the probe where it `stops`.
#[derive(Default)]
pub(crate) struct Fitting {
    pub(crate) stops: bool,
    pub(crate) unfit: Vec<(String, String)>,
}

/// Why `read`, one a program states by `b`'s own methods (which read no
/// part's weights, so the model needs it), cannot be read of the checkpoint
/// being probed: a tensor it lacks, or, where the read lands one tensor as it
/// is stored, one of another shape. Only what an import would refuse too;
/// what else it checks is not told here.
fn unfit(read: &Read) -> Option<String> {
    let (w, names) = read.sources()?;
    source(|src| {
        if let Some(name) = names.iter().find(|n| !src.names.contains(*n)) {
            return Some(format!("it misses `{}` (no tensor `{name}`)", w.name));
        }
        let name = match read {
            Read::One(_, name) => name,
            Read::Expr(_, Expr::Src(name)) => name,
            _ => return None,
        };
        let (shape, encoding) = src.tensors.get(name)?;
        let count = |shape: &[u64]| shape.iter().product::<u64>();
        // Packed codes' last axis counts words or bytes, not columns.
        let plain = matches!(
            encoding,
            Ok(Encoding::Raw(
                checkpoint::types::DType::F32
                    | checkpoint::types::DType::F16
                    | checkpoint::types::DType::Bf16
            ))
        );
        let rows = shape.len() > 1 && w.shape.len() > 1 && shape[0] != w.shape[0];
        (rows || (plain && count(shape) != count(&w.shape))).then(|| {
            format!(
                "its `{}` is {:?}, and the tensor `{name}` is {shape:?}",
                w.name, w.shape
            )
        })
    })
    .ok()
    .flatten()
}

/// States `read`, refusing one the checkpoint cannot fill where a program is
/// only asked whether it fits ([`FITTING`]).
fn state(read: Read) -> anyhow::Result<NoneType> {
    let stop = FITTING.with(|f| match f.borrow_mut().as_mut() {
        Some(fitting) => match unfit(&read) {
            Some(why) => {
                let weight = read
                    .sources()
                    .map_or_else(String::new, |(w, _)| w.name.clone());
                fitting.unfit.push((weight, why));
                fitting.stops
            }
            None => false,
        },
        None => false,
    });
    if stop {
        return Err(Unlike("the checkpoint is another model's".into()).into());
    }
    READS.with(|r| r.borrow_mut().push(read));
    Ok(NoneType)
}

/// What a checkpoint holds otherwise than its reader asks: no fault of the
/// reader's, where any other error out of a word it calls is.
#[derive(Debug)]
struct Unlike(String);

impl std::fmt::Display for Unlike {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Unlike {}

/// An importer that stopped by a fault of its own.
#[derive(Debug)]
pub(crate) struct Broken(String);

impl std::fmt::Display for Broken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Broken {}

/// `said` of an importer stopped by `e`: a [`Broken`] one, but where it
/// refuses the checkpoint in its own words (`fail`), or the checkpoint holds
/// otherwise than it asks ([`Unlike`]).
pub(crate) fn stopped(e: &starlark::Error, said: String) -> anyhow::Error {
    use starlark::ErrorKind::{Fail, Native, Other};
    let of_the_checkpoint = match e.kind() {
        Fail(_) => true,
        Native(why) | Other(why) => why.downcast_ref::<Unlike>().is_some(),
        _ => false,
    };
    match of_the_checkpoint {
        true => anyhow::anyhow!(said),
        false => anyhow::Error::new(Broken(said)),
    }
}

/// A tensor a format asked of a checkpoint that does not hold it.
pub(crate) fn missed() -> Option<String> {
    MISSED.with(|m| m.borrow_mut().take())
}

fn tensor<R>(
    name: &str,
    f: impl FnOnce(&(Vec<u64>, Result<Encoding, String>)) -> R,
) -> anyhow::Result<R> {
    source(|src| src.tensors.get(name).map(f))?.ok_or_else(|| {
        MISSED.with(|m| *m.borrow_mut() = Some(name.to_string()));
        anyhow::Error::new(Unlike(format!("the checkpoint holds no tensor `{name}`")))
    })
}

/// Whether the reads are surveyed of a release taken to hold what they ask
/// after ([`Adapting::whole`]).
fn taken_whole() -> bool {
    ADAPTING.with(|a| a.borrow().as_ref().is_some_and(|a| a.whole))
}

/// Whether the reads are surveyed with no checkpoint at hand, `name` a tensor
/// nothing is known of.
fn unknown(name: &str) -> anyhow::Result<bool> {
    let surveyed = ADAPTING.with(|a| a.borrow().is_some());
    Ok(surveyed && source(|src| !src.tensors.contains_key(name))?)
}

/// The tensors each part of a program reads, by part: a name, or a prefix
/// (`true`) a bank's experts share.
pub(crate) type PartReads = std::collections::BTreeMap<String, Vec<(String, bool)>>;

/// The tensors each weight reads, by the weight's name: the weight, the
/// names, in the order read, and the dtype its reader states its read
/// yields, where it states one.
pub(crate) type LeafReads =
    std::collections::BTreeMap<String, (Weight, Vec<String>, Option<crate::Dtype>)>;

/// Notes, where a survey for adapters asks of one of `names`, that `expr`
/// reads `w` of them.
fn note_lay(w: &Weight, names: &[String], expr: Expr) {
    ADAPTING.with(|a| {
        if let Some(adapting) = a.borrow_mut().as_mut()
            && adapting.corrects(names)
        {
            adapting.laid.insert(w.name.clone(), expr);
        }
    });
}

/// Notes, where the weights' reads are surveyed, that `w` reads `names`.
pub(crate) fn note_leaf(w: &Weight, names: impl IntoIterator<Item = String>) {
    note_leaf_yielding(w, names, None);
}

/// [`note_leaf`], the read stating the dtype it yields, `yields`, where it
/// lays the stored planes out anew (factors gathered a row each).
pub(crate) fn note_leaf_yielding(
    w: &Weight,
    names: impl IntoIterator<Item = String>,
    yields: Option<crate::Dtype>,
) {
    LEAVES.with(|l| {
        if let Some(leaves) = l.borrow_mut().as_mut() {
            let (_, read, stated) = leaves
                .entry(w.name.clone())
                .or_insert_with(|| (w.clone(), Vec::new(), None));
            for name in names {
                if !read.contains(&name) {
                    read.push(name);
                }
            }
            if yields.is_some() {
                *stated = yields;
            }
        }
    });
}

/// Notes, where the weights' reads are surveyed, the tensors each read `b`'s
/// own methods stated so far lands, and lets them go.
pub(crate) fn note_reads() {
    let reads = READS.with(|r| std::mem::take(&mut *r.borrow_mut()));
    for read in &reads {
        if let Some((w, names)) = read.sources() {
            let expr = match read {
                Read::One(_, name) => Some(Expr::src(name.clone())),
                Read::Expr(_, expr) => Some(expr.clone()),
                _ => None,
            };
            if let Some(expr) = expr {
                note_lay(w, &names, expr);
            }
            note_leaf(&read.packed_as(w), names);
        }
    }
}

/// The weights whose reads, surveyed, state no dtype they yield, with the
/// tensors each reads; none where no survey runs.
pub(crate) fn unstated_leaves() -> Vec<(Weight, Vec<String>)> {
    LEAVES.with(|l| {
        l.borrow().as_ref().map_or_else(Vec::new, |leaves| {
            leaves
                .values()
                .filter(|(_, _, stated)| stated.is_none())
                .map(|(w, names, _)| (w.clone(), names.clone()))
                .collect()
        })
    })
}

/// Whether the tensors `pushed` a read lands are `w`'s planes at its dtype:
/// its codes at their encoding, and, for FP8 codes, their f32 factors at
/// the extents its scaling counts. None where no plane layout of `w`'s dtype
/// is checked.
fn holds_planes(w: &Weight, pushed: &[&TensorContract]) -> Option<bool> {
    use crate::Dtype;
    let codes = pushed.iter().find(|t| t.name == w.name)?;
    let scales = pushed
        .iter()
        .find(|t| t.name == crate::scales_name(&w.name));
    Some(match w.dtype {
        d if crate::compute_dtype(d) == Some(d) => {
            codes.encoding == crate::import::encoding(d) && scales.is_none()
        }
        Dtype::E4m3tile128 | Dtype::E4m3g128 => {
            let pairing = crate::import::scaling(w);
            // Extents no whole number of blocks: no planes hold them.
            let Ok(counted) = crate::import::divided(
                &crate::import::extents(w),
                pairing.channel_axis,
                pairing.group_size,
                &w.name,
            ) else {
                return Some(false);
            };
            codes.encoding == Encoding::Raw(checkpoint::types::DType::E4m3)
                && scales.is_some_and(|s| {
                    s.encoding == Encoding::Raw(checkpoint::types::DType::F32)
                        && s.shape.as_deref() == Some(&counted[..])
                })
        }
        Dtype::Mxfp4
        | Dtype::U4g64
        | Dtype::U8g64
        | Dtype::U8g32
        | Dtype::U4g32
        | Dtype::I4g32
        | Dtype::I8g32
        | Dtype::U2g32
        | Dtype::U2g64
        | Dtype::U2g128 => codes.encoding == crate::import::encoding(w.dtype),
        _ => return None,
    })
}

/// Whether the reads `reads` land, for each weight a reader stated its read
/// yields the dtype of (`b.reads_leaf(w, names, yields = ...)`), the planes
/// that dtype holds: a statement the read does not keep is refused, both
/// dtypes named.
pub(crate) fn yields_kept(reads: &[Read]) -> Result<(), String> {
    let stated = YIELDED.with(|y| std::mem::take(&mut *y.borrow_mut()));
    let pushed: Vec<&TensorContract> = reads
        .iter()
        .flat_map(|r| match r {
            Read::Push(t) => std::slice::from_ref(t),
            Read::Extend(ts) => ts.as_slice(),
            _ => &[],
        })
        .collect();
    for w in stated {
        match holds_planes(&w, &pushed) {
            Some(true) => {}
            None if !pushed.iter().any(|t| t.name == w.name) => {
                return Err(format!(
                    "`{}`: its reader states its read yields {:?}, and the read pushes no `{}`",
                    w.name, w.dtype, w.name
                ));
            }
            None => {
                return Err(format!(
                    "`{}`: its reader states its read yields {:?}, whose planes no read is \
                     checked against",
                    w.name, w.dtype
                ));
            }
            Some(false) => {
                use crate::Dtype;
                let held = [
                    Dtype::Bf16,
                    Dtype::F32,
                    Dtype::E4m3g128,
                    Dtype::E4m3tile128,
                    Dtype::Mxfp4,
                    Dtype::U4g64,
                ]
                .into_iter()
                .filter(|d| *d != w.dtype)
                .find(|d| {
                    let mut at = w.clone();
                    at.dtype = *d;
                    holds_planes(&at, &pushed) == Some(true)
                });
                return Err(format!(
                    "`{}`: its reader states its read yields {:?}, and the read lands {}",
                    w.name,
                    w.dtype,
                    held.map_or(
                        "planes of no dtype it is checked against".to_string(),
                        |d| { format!("{d:?}") }
                    ),
                ));
            }
        }
    }
    Ok(())
}

impl Read {
    /// The weight this read lands and the checkpoint's tensors it reads,
    /// where it lands one.
    pub(crate) fn sources(&self) -> Option<(&Weight, Vec<String>)> {
        let one = |n: &String| vec![n.clone()];
        let of = |e: &Expr| e.sources().into_iter().map(str::to_string).collect();
        Some(match self {
            Read::One(w, n)
            | Read::Columns(w, n, ..)
            | Read::Rows(w, n, ..)
            | Read::Gathered(w, n, _)
            | Read::Scaled(w, n, _) => (w, one(n)),
            Read::Over(w, n, _) => (w, one(n)),
            Read::Concat(w, ns) | Read::ConcatPadded(w, ns) => (w, ns.clone()),
            Read::Stack(w, rows) => (w, rows.iter().flatten().cloned().collect()),
            Read::Expr(w, e) => (w, of(e)),
            Read::Own(..) | Read::Push(_) | Read::Extend(_) => return None,
        })
    }

    /// The weight a release's packed codes are told of: this read's, at the
    /// width of the row it reads some columns of.
    pub(crate) fn packed_as(&self, w: &Weight) -> Weight {
        let mut w = w.clone();
        if let (Read::Columns(.., Some(row)), Some(last)) = (self, w.shape.last_mut()) {
            *last = row.unsigned_abs();
        }
        w
    }
}

thread_local! {
    /// The parts an import serves, while it runs: what `b.variant` answers
    /// by once each `by_part` field is its served part's value.
    pub(crate) static SERVED: RefCell<Option<std::collections::BTreeSet<String>>> =
        const { RefCell::new(None) };
    /// The reads the format reading a checkpoint states.
    pub(crate) static READS: RefCell<Vec<Read>> = const { RefCell::new(Vec::new()) };
    /// The checkpoint a format is recognizing or reading.
    pub(crate) static SOURCE: RefCell<Option<Arc<Snapshot>>> = const { RefCell::new(None) };
    /// The one copy of a checkpoint's headers, while [`Shared`] holds it.
    static SHARED: RefCell<Option<(*const ztensor::Source, Arc<Snapshot>)>> =
        const { RefCell::new(None) };
    /// Set while a program is asked how it fits a checkpoint.
    pub(crate) static FITTING: RefCell<Option<Fitting>> = const { RefCell::new(None) };
    /// The tensor a format asked for and the checkpoint does not hold.
    static MISSED: RefCell<Option<String>> = const { RefCell::new(None) };
    /// The weights whose readers stated, while a checkpoint is read, the
    /// dtype their read yields, each at it: checked against what it lands.
    pub(crate) static YIELDED: RefCell<Vec<Weight>> = const { RefCell::new(Vec::new()) };
    /// Set while a program's declared weights are listed
    /// (`Program::declared_weights`): the weights an own read lands, in
    /// place of landing them.
    pub(crate) static DECLARING: RefCell<Option<Vec<Weight>>> = const { RefCell::new(None) };
    /// The weights the compiler joins for the deployment being read.
    pub(crate) static JOINS: RefCell<Vec<crate::Join>> = const { RefCell::new(Vec::new()) };
    /// The weights the compiler lays out tiled for the deployment being read.
    pub(crate) static TILED: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    /// The cuts the compiler inferred for the deployment being read.
    pub(crate) static CUTS: RefCell<Vec<(String, crate::Split)>> = const { RefCell::new(Vec::new()) };
    /// While a program's `checkpoints(b, s)` is probed, no weight read: the
    /// tensors each part reads, by part (a name, or a prefix: `true`).
    pub(crate) static PROBING: RefCell<Option<PartReads>> = const { RefCell::new(None) };
    /// How the names of the tensors the model's reader passes over begin.
    pub(crate) static PASSED: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    /// What a survey for the adapters a deployment loads asks and is told.
    pub(crate) static ADAPTING: RefCell<Option<Adapting>> = const { RefCell::new(None) };
    /// While a program's `checkpoints(b, s)` is probed for the dtypes its
    /// checkpoint stores its weights at: the tensors each weight reads, by
    /// the weight's name.
    pub(crate) static LEAVES: RefCell<Option<LeafReads>> = const { RefCell::new(None) };
    /// Set whenever `joined(...)` is queried during an import probe so the
    /// caller knows whether the lowering's join list could affect source lookups.
    pub(crate) static JOINED_READ: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The names `v` holds: a name, or lists (or tuples) of them, flattened.
fn flat_names(v: Value<'_>, out: &mut Vec<String>) -> anyhow::Result<()> {
    if let Some(s) = v.unpack_str() {
        out.push(s.to_string());
        return Ok(());
    }
    let items = starlark::values::list::ListRef::from_value(v)
        .map(|l| l.iter().collect::<Vec<_>>())
        .or_else(|| {
            starlark::values::tuple::TupleRef::from_value(v).map(|t| t.iter().collect::<Vec<_>>())
        })
        .ok_or_else(|| anyhow::anyhow!("a read names tensors by name, not {}", v.get_type()))?;
    for item in items {
        flat_names(item, out)?;
    }
    Ok(())
}

/// `w` as the deployment being read cuts it: as it states, else as the
/// compiler inferred, else whole.
pub(crate) fn resolved(mut w: Weight) -> Weight {
    if w.shard == crate::Split::Inferred {
        w.shard = CUTS.with(|cuts| {
            cuts.borrow()
                .iter()
                .find(|(name, _)| *name == w.name)
                .map_or(crate::Split::Replicated, |(_, cut)| cut.clone())
        });
    }
    w
}

/// Each weight below `value` (a program's named state) read as an artifact
/// of the program holds it: by its own name, this rank's share, cut as the
/// deployment being read cuts it.
pub(crate) fn own_reads(value: Value<'_>, out: &mut Vec<Read>) {
    if let Some(w) = value.downcast_ref::<crate::star::values::WeightValue>() {
        out.push(Read::Own(resolved(w.0.clone()), None));
    } else if let Some(m) = crate::star::module::Module::from_value(value) {
        own_reads(m.state, out);
    } else if let Some(s) = starlark::values::structs::StructRef::from_value(value) {
        s.iter().for_each(|(_, v)| own_reads(v, out));
    } else if let Some(l) = starlark::values::list::ListRef::from_value(value) {
        l.iter().for_each(|v| own_reads(v, out));
    }
}

/// The own reads `reads` as an artifact holding the weights `stored` joins as
/// one lands them on a rank of `tp`: a joined weight the load joins too
/// (`joins`) read whole, once, each leg of any other read out of it. So is
/// each of one the ranks cut whose legs do not all state their heads, which
/// no one cut of the whole says: the load joins their shares.
pub(crate) fn joined_reads(
    reads: Vec<Read>,
    stored: &[crate::Join],
    joins: &[crate::Join],
    tp: u32,
) -> Result<Vec<Read>, String> {
    let weights: std::collections::BTreeMap<String, Weight> = reads
        .iter()
        .filter_map(|read| match read {
            Read::Own(w, None) => Some((w.name.clone(), w.clone())),
            _ => None,
        })
        .collect();
    let mut out = Vec::with_capacity(reads.len());
    for read in reads {
        let Read::Own(w, None) = &read else {
            out.push(read);
            continue;
        };
        let Some((join, at)) = stored.iter().find_map(|join| {
            let at = join.legs.iter().position(|leg| *leg == w.name)?;
            Some((join, at))
        }) else {
            out.push(read);
            continue;
        };
        let legs = join
            .legs
            .iter()
            .map(|leg| weights.get(leg).cloned())
            .collect::<Option<Vec<Weight>>>()
            .ok_or_else(|| format!("`{}` joins a weight the model does not declare", join.name))?;
        let headed = |leg: &Weight| matches!(&leg.shard, crate::Split::Cut { heads, .. } if !heads.is_empty());
        let alike = legs.iter().all(|leg| headed(leg) == headed(&legs[0]));
        if joins.contains(join) && (tp == 1 || alike) {
            if at == 0 {
                let whole = Weight::joined_along(&join.name, &legs, Some(join.axis))?;
                out.push(Read::Own(whole, None));
            }
            continue;
        }
        let rows = |legs: &[Weight]| legs.iter().map(|leg| leg.shape[join.axis as usize]).sum();
        let within = crate::import::Within {
            joined: join.name.clone(),
            axis: join.axis,
            start: rows(&legs[..at]),
            rows: rows(&legs[at..=at]),
            of: rows(&legs),
        };
        out.push(Read::Own(w.clone(), Some(within)));
    }
    Ok(out)
}

/// The weight `value` is, cut as the deployment being read cuts it.
fn weight(value: Value<'_>) -> anyhow::Result<Weight> {
    crate::star::values::weight(value).map(resolved)
}

fn source<R>(f: impl FnOnce(&Snapshot) -> R) -> anyhow::Result<R> {
    SOURCE.with(|s| match s.borrow().as_ref() {
        Some(snapshot) => Ok(f(snapshot)),
        None => anyhow::bail!("a checkpoint is read only while a format recognizes one"),
    })
}

/// The checkpoint a format's test reads.
#[derive(Debug, Clone, Copy, ProvidesStaticType, NoSerialize, Allocative)]
pub struct SourceHandle;

starlark_simple_value!(SourceHandle);

impl fmt::Display for SourceHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "checkpoint")
    }
}

#[starlark_value(type = "checkpoint")]
impl<'v> StarlarkValue<'v> for SourceHandle {}

/// The reads of the format reading a checkpoint.
#[derive(Debug, Clone, Copy, ProvidesStaticType, NoSerialize, Allocative)]
pub struct ReadsHandle;

starlark_simple_value!(ReadsHandle);

impl fmt::Display for ReadsHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "reads")
    }
}

#[starlark_value(type = "reads")]
impl<'v> StarlarkValue<'v> for ReadsHandle {
    fn get_methods() -> Option<&'static Methods> {
        Some(READS_METHODS_STATICS.methods())
    }
}

#[starlark_module]
fn reads_methods(builder: &mut MethodsBuilder) {
    /// Whether these reads read weights: they do where a program's
    /// `checkpoints(b, s)` is read into a contract, and not while it is
    /// probed for its tokenizers and its parts.
    #[starlark(attribute)]
    fn reads_weights(this: &ReadsHandle) -> anyhow::Result<bool> {
        let _ = this;
        Ok(PROBING.with(|p| p.borrow().is_none()))
    }

    /// The model has no use for the checkpoint's tensors whose names begin
    /// `prefix`, though they are of a layer past its last (a draft head it is
    /// served without): any other such layer refuses the checkpoint.
    fn passes_over(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] prefix: String,
    ) -> anyhow::Result<NoneType> {
        PASSED.with(|p| p.borrow_mut().push(prefix));
        Ok(NoneType)
    }

    /// Note that the part `part` (a field of the state) reads the checkpoint's
    /// tensors `names` (a name, or lists of them), or, `prefix`, the tensors
    /// they begin; read only while the reads are probed.
    fn reads_part<'v>(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] part: String,
        #[starlark(require = pos)] names: Value<'v>,
        #[starlark(require = named, default = false)] prefix: bool,
    ) -> anyhow::Result<NoneType> {
        let mut read = Vec::new();
        flat_names(names, &mut read)?;
        PROBING.with(|p| match p.borrow_mut().as_mut() {
            Some(parts) => {
                parts
                    .entry(part)
                    .or_default()
                    .extend(read.into_iter().map(|n| (n, prefix)));
                Ok(NoneType)
            }
            None => anyhow::bail!(
                "`reads_part` notes a part's tensors while the reads are probed; read its \
                 weights by `read_weight(..., part = ...)`"
            ),
        })
    }

    /// The value of the part `part` of the field `field`, a `by_part`
    /// field's: while the reads are probed, the part's own value (each
    /// reader naming the part its checkpoint holds, by `has`); while a
    /// checkpoint is read, `field` itself where `part` is served, else
    /// `None`.
    fn variant<'v>(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] field: Value<'v>,
        #[starlark(require = pos)] part: &str,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(members) = crate::star::program::by_part_members(field) {
            return members
                .into_iter()
                .find(|(p, _)| p == part)
                .map(|(_, v)| v)
                .ok_or_else(|| {
                    anyhow::anyhow!("`b.variant(field, {part:?})`: the field is no part `{part}`'s")
                });
        }
        let served = SERVED.with(|s| s.borrow().as_ref().map(|s| s.contains(part)));
        Ok(match served {
            Some(false) => Value::new_none(),
            _ => field,
        })
    }

    /// Note that the weight `w` reads the checkpoint's tensors `names` (a
    /// name, or lists of them): read only while the reads are probed, where
    /// the dtypes the checkpoint stores its weights at are surveyed.
    ///
    /// A read laying the stored planes out anew (block factors gathered a
    /// row each) states the dtype it yields, `yields`: served as stored, `w`
    /// is held at it, not at what its stored tensors spell. Stated while a
    /// checkpoint is read too, where `w` is held at `yields`, the planes the
    /// read lands are checked to be that dtype's.
    fn reads_leaf<'v>(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] w: Value<'v>,
        #[starlark(require = pos)] names: Value<'v>,
        #[starlark(require = named, default = NoneOr::None)] yields: NoneOr<Value<'v>>,
    ) -> anyhow::Result<NoneType> {
        let yields = match yields.into_option() {
            Some(v) => Some(
                v.downcast_ref::<DtypeValue>()
                    .map(|d| d.0)
                    .ok_or_else(|| anyhow::anyhow!("`yields` is a dtype, not {}", v.get_type()))?,
            ),
            None => None,
        };
        let probing = PROBING.with(|p| p.borrow().is_some());
        if !probing && yields.is_none() {
            anyhow::bail!("`reads_leaf` notes a weight's tensors while the reads are probed");
        }
        if w.is_none() {
            return Ok(NoneType);
        }
        let w = weight(w)?;
        if !probing {
            if yields == Some(w.dtype) {
                YIELDED.with(|y| y.borrow_mut().push(w));
            }
            return Ok(NoneType);
        }
        let mut read = Vec::new();
        flat_names(names, &mut read)?;
        note_leaf_yielding(&w, read, yields);
        Ok(NoneType)
    }

    /// Whether a survey asks how a weight is read of any of `names` (a name,
    /// or lists of them): of the tensors a deployment's adapters correct.
    fn asks_lay<'v>(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] names: Value<'v>,
    ) -> anyhow::Result<bool> {
        let mut read = Vec::new();
        flat_names(names, &mut read)?;
        Ok(ADAPTING.with(|a| a.borrow().as_ref().is_some_and(|a| a.corrects(&read))))
    }

    /// Note that `expr` reads the weight `w` of the tensors `asks_lay` asked
    /// of.
    fn lays<'v>(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] w: Value<'v>,
        #[starlark(require = pos)] expr: &ExprValue,
    ) -> anyhow::Result<NoneType> {
        let names: Vec<String> = expr.0.sources().into_iter().map(str::to_string).collect();
        note_lay(&weight(w)?, &names, expr.0.clone());
        Ok(NoneType)
    }

    /// Read a program's tokenizer `field` from the first of `paths` the
    /// checkpoint holds: each a path relative to its directory, or
    /// `"gguf:tokenizer.ggml"` for the tables in a GGUF checkpoint's metadata.
    /// `elsewhere` names the release that holds the first of them where this
    /// one does not, at a commit (`"org/repo@commit"`, or
    /// `"org/repo@commit:file"` where it is `file` there): an import fetches it.
    fn read_tokenizer<'v>(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] field: Value<'v>,
        #[starlark(require = pos)] paths: UnpackList<String>,
        #[starlark(require = named, default = NoneOr::None)] elsewhere: NoneOr<String>,
    ) -> anyhow::Result<NoneType> {
        crate::star::tokenizers::IMPORTING.with(|i| {
            let mut i = i.borrow_mut();
            let importing = i.as_mut().ok_or_else(|| {
                anyhow::anyhow!(
                    "`read_tokenizer` reads a program's tokenizer, and none is imported"
                )
            })?;
            crate::star::tokenizers::record(importing, field, paths.items, elsewhere.into_option())
        })?;
        Ok(NoneType)
    }

    /// The program is served without `what` of the release, in words that follow
    /// "left out: " (`"what the model hears with"`): `at`, how the names of
    /// its tensors begin, or its files, or folders (`"drafter/"`). An import
    /// says so of a release that holds any it reads none of.
    fn leaves_out(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] what: String,
        #[starlark(require = pos)] at: UnpackList<String>,
    ) -> anyhow::Result<NoneType> {
        crate::star::tokenizers::IMPORTING.with(|i| {
            if let Some(importing) = i.borrow_mut().as_mut() {
                importing.left_out.push((what, at.items));
            }
        });
        Ok(NoneType)
    }

    /// The files of the checkpoint the import reads, each a path relative
    /// to its directory (a release shipping several checkpoints beside each
    /// other, their tensors named alike, read by the one this model is), a
    /// `*.index.json` for the shards it names:
    /// any other container beside them is not read. Those of `paths` that
    /// name a tensor alike are each read under their stem (`head.pt`'s
    /// `weight` is `head.weight`), a tensor saved alone as its stem. One that
    /// releases hold under several names is a list of them, the first the
    /// checkpoint holds read. `elsewhere` names, by one of a file's names, the
    /// release that holds it so where this one does not, as `read_tokenizer`'s
    /// does; an index, the shards beside it too. `or_whole`: a checkpoint holding none
    /// of `paths` is another layout of the release, all of it read. `refused`
    /// says, by its path, why a file the release holds beside them is not
    /// read: a checkpoint is refused in those words where it stands in the
    /// place of the first of `paths`.
    fn read_files(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] paths: UnpackList<Either<String, UnpackList<String>>>,
        #[starlark(require = named, default = UnpackDictEntries::default())]
        elsewhere: UnpackDictEntries<String, String>,
        #[starlark(require = named, default = false)] or_whole: bool,
        #[starlark(require = named, default = UnpackDictEntries::default())]
        refused: UnpackDictEntries<String, String>,
    ) -> anyhow::Result<NoneType> {
        let files: Vec<Vec<String>> = (paths.items.into_iter())
            .map(|file| file.either(|one| vec![one], |names| names.items))
            .collect();
        crate::star::tokenizers::IMPORTING.with(|i| {
            let mut i = i.borrow_mut();
            let importing = i.as_mut().ok_or_else(|| {
                anyhow::anyhow!("`read_files` names a checkpoint's files, and none is imported")
            })?;
            if files.is_empty() || files.iter().any(Vec::is_empty) {
                anyhow::bail!("`b.read_files(paths)`: name at least one file");
            }
            if let Some(bad) = (files.iter().flatten())
                .find(|p| p.is_empty() || p.starts_with('/') || p.split('/').any(|c| c == ".."))
            {
                anyhow::bail!(
                    "`b.read_files`: `{bad}` is no path within the checkpoint's directory"
                );
            }
            if importing.files.is_some() {
                anyhow::bail!("`b.read_files` names the checkpoint's files once");
            }
            if let Some((other, _)) = (elsewhere.entries.iter())
                .find(|(path, _)| !files.iter().flatten().any(|name| name == path))
            {
                anyhow::bail!("`b.read_files`: `{other}` lies elsewhere, and is none it reads");
            }
            for (path, repo) in &elsewhere.entries {
                crate::star::tokenizers::lies(repo, path)
                    .map_err(|why| anyhow::anyhow!("`b.read_files`: {why}"))?;
            }
            importing.elsewhere.extend(elsewhere.entries);
            importing.files = Some(files);
            importing.or_whole = or_whole;
            importing.refused = refused.entries.into_iter().collect();
            Ok(())
        })?;
        Ok(NoneType)
    }

    /// `w` lands the checkpoint's tensor `name`.
    fn read<'v>(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] w: Value<'v>,
        #[starlark(require = pos)] name: String,
    ) -> anyhow::Result<NoneType> {
        let w = weight(w)?;
        state(Read::One(w, name))
    }

    /// `w` lands columns `start .. start + len` (the last axis) of the
    /// checkpoint's tensor `name`. Of packed codes, `row` states the columns
    /// of a whole row: they are packed by it, and refused without it.
    fn read_columns<'v>(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] w: Value<'v>,
        #[starlark(require = pos)] name: String,
        #[starlark(require = pos)] start: i64,
        #[starlark(require = pos)] len: i64,
        #[starlark(require = named, default = NoneOr::None)] row: NoneOr<i64>,
    ) -> anyhow::Result<NoneType> {
        let w = weight(w)?;
        state(Read::Columns(w, name, start, len, row.into_option()))
    }

    /// `w` lands rows `start .. start + len` (the first axis) of the
    /// checkpoint's tensor `name`, packed codes included.
    fn read_rows<'v>(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] w: Value<'v>,
        #[starlark(require = pos)] name: String,
        #[starlark(require = pos)] start: i64,
        #[starlark(require = pos)] len: i64,
    ) -> anyhow::Result<NoneType> {
        let w = weight(w)?;
        state(Read::Rows(w, name, start, len))
    }

    /// `w` lands the rows `rows` (the first axis, in that order) of the
    /// checkpoint's tensor `name`, packed codes included.
    fn read_gathered<'v>(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] w: Value<'v>,
        #[starlark(require = pos)] name: String,
        #[starlark(require = pos)] rows: UnpackList<i64>,
    ) -> anyhow::Result<NoneType> {
        let w = weight(w)?;
        state(Read::Gathered(w, name, rows.items))
    }

    /// `w` lands the checkpoint's tensor `name` times `factor`: packed
    /// codes as stored, their scales and biases times it.
    fn read_scaled<'v>(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] w: Value<'v>,
        #[starlark(require = pos)] name: String,
        #[starlark(require = pos)] factor: UnpackFloat,
    ) -> anyhow::Result<NoneType> {
        let w = weight(w)?;
        let factor = factor.0 as f32;
        state(Read::Scaled(w, name, factor))
    }

    /// `w` lands what `expr` computes.
    fn read_expr<'v>(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] w: Value<'v>,
        #[starlark(require = pos)] expr: Value<'v>,
    ) -> anyhow::Result<NoneType> {
        let (w, expr) = (weight(w)?, expr_of(expr)?);
        state(Read::Expr(w, expr))
    }

    /// `w` lands what `over(src(name))` computes of the tensor `name`, as
    /// stored, then brought to `w`'s dtype.
    fn read_over<'v>(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] w: Value<'v>,
        #[starlark(require = pos)] name: String,
        #[starlark(require = pos)] over: Value<'v>,
        eval: &mut starlark::eval::Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<NoneType> {
        let w = weight(w)?;
        let from = eval.heap().alloc(ExprValue(Expr::src(name.clone())));
        let expr = eval
            .eval_function(over, &[from], &[])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let expr = expr_of(expr)?;
        state(Read::Over(w, name, expr))
    }

    /// `w` lands its rows from `rows`, each row's tensors joined.
    fn read_stack<'v>(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] w: Value<'v>,
        #[starlark(require = pos)] rows: UnpackList<UnpackList<String>>,
    ) -> anyhow::Result<NoneType> {
        let w = weight(w)?;
        let rows = rows.items.into_iter().map(|r| r.items).collect();
        state(Read::Stack(w, rows))
    }

    /// The contract states `tensor` as it is.
    fn push<'v>(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] tensor: Value<'v>,
    ) -> anyhow::Result<NoneType> {
        let t = tensor_of(tensor)?;
        READS.with(|r| r.borrow_mut().push(Read::Push(t)));
        Ok(NoneType)
    }

    /// The contract states each of `tensors` as it is.
    fn extend<'v>(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] tensors: UnpackList<Value<'v>>,
    ) -> anyhow::Result<NoneType> {
        let ts = tensors
            .items
            .into_iter()
            .map(tensor_of)
            .collect::<anyhow::Result<_>>()?;
        READS.with(|r| r.borrow_mut().push(Read::Extend(ts)));
        Ok(NoneType)
    }

    /// `w` lands as an artifact of it holds it: this rank's share, by name.
    fn read_own<'v>(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] w: Value<'v>,
    ) -> anyhow::Result<NoneType> {
        let w = weight(w)?;
        READS.with(|r| r.borrow_mut().push(Read::Own(w, None)));
        Ok(NoneType)
    }

    /// `w` lands the checkpoint's tensors `names`, joined along its first
    /// axis.
    fn read_concat<'v>(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] w: Value<'v>,
        #[starlark(require = pos)] names: UnpackList<String>,
    ) -> anyhow::Result<NoneType> {
        let w = weight(w)?;
        state(Read::Concat(w, names.items))
    }

    /// `w` lands the checkpoint's tensors `names`, joined along its first
    /// axis, its rows past theirs zero: a table its release stores unpadded.
    fn read_concat_padded<'v>(
        #[starlark(this)] _this: &ReadsHandle,
        #[starlark(require = pos)] w: Value<'v>,
        #[starlark(require = pos)] names: UnpackList<String>,
    ) -> anyhow::Result<NoneType> {
        let w = weight(w)?;
        state(Read::ConcatPadded(w, names.items))
    }
}

/// A value a checkpoint states of the model it holds.
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct StatedValue(#[allocative(skip)] pub(crate) Stated);

starlark_simple_value!(StatedValue);

impl fmt::Display for StatedValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

#[starlark_value(type = "stated")]
impl<'v> StarlarkValue<'v> for StatedValue {}

/// The words that tell a text a checkpoint states from another's.
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct WordingValue(#[allocative(skip)] pub(crate) crate::import::format::Want);

starlark_simple_value!(WordingValue);

impl fmt::Display for WordingValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

#[starlark_value(type = "wording")]
impl<'v> StarlarkValue<'v> for WordingValue {}

/// What only tells a release from another ([`Stated::tells`]).
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct TelltaleValue(#[allocative(skip)] pub(crate) crate::import::format::Want);

starlark_simple_value!(TelltaleValue);

impl fmt::Display for TelltaleValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "telltale({:?})", self.0)
    }
}

#[starlark_value(type = "telltale")]
impl<'v> StarlarkValue<'v> for TelltaleValue {}

/// What a `states` wants at a path: a number, a list of them, a text, a
/// `wording(...)`, or None for nothing; `None` of any other value.
pub(crate) fn wanted(want: Value<'_>) -> Option<crate::import::format::Want> {
    use crate::import::format::Want;
    use starlark::values::{UnpackValue as _, float::UnpackFloat};
    let number = |v: Value<'_>| UnpackFloat::unpack_value_opt(v).map(|n| n.0);
    if want.is_none() {
        return Some(Want::Nothing);
    }
    if let Some(wording) = want.downcast_ref::<WordingValue>() {
        return Some(wording.0.clone());
    }
    if let Some(text) = want.unpack_str() {
        return Some(Want::Text(text.to_string()));
    }
    if let Some(one) = number(want) {
        return Some(Want::Number(one));
    }
    let many = starlark::values::list::ListRef::from_value(want)?;
    Some(Want::Numbers(
        many.iter().map(number).collect::<Option<_>>()?,
    ))
}

#[starlark_module]
pub(crate) fn formats(builder: &mut GlobalsBuilder) {
    /// A text holding each of `has` and none of `lacks`, as a checkpoint's
    /// `states` tells its model by one (`{"chat_template": wording(has =
    /// ["<think>"])}`).
    fn wording(
        #[starlark(require = named, default = UnpackList::default())] has: UnpackList<String>,
        #[starlark(require = named, default = UnpackList::default())] lacks: UnpackList<String>,
    ) -> anyhow::Result<WordingValue> {
        Ok(WordingValue(crate::import::format::Want::Wording {
            has: has.items,
            lacks: lacks.items,
        }))
    }

    /// A value of a checkpoint's `states` that only tells releases apart, the
    /// program computing nothing of it (`{"model_type": telltale("mistral")}`):
    /// a tune named to be the model may state another.
    fn telltale<'v>(#[starlark(require = pos)] value: Value<'v>) -> anyhow::Result<TelltaleValue> {
        let want = wanted(value).ok_or_else(|| {
            anyhow::anyhow!("`telltale(value)` takes what a `states` holds, not {value}")
        })?;
        Ok(TelltaleValue(want))
    }

    /// A declarative checkpoint weight map for format `kind` (`"hf"`, `"gguf"`,
    /// or `"mlx"`): maps checkpoint tensor patterns `map` onto model weight
    /// paths via the importer codec's `mapped` (`importers/lib/codec.poem`), optionally guarded by
    /// `recognizes(checkpoint)`, asserting `states` (a list of `config`/
    /// `attribute` entries or a dict `{config_key: attr_path_or_number}`), and
    /// optionally calling `extra(reads, m)` for bespoke tails.
    fn checkpoint<'v>(
        #[starlark(require = pos)] name: &str,
        #[starlark(require = named, default = UnpackList::default())] map: UnpackList<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] recognizes: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] states: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] extra: NoneOr<Value<'v>>,
        #[starlark(require = named, default = "refuse")] quantized: &str,
        #[starlark(require = named, default = NoneOr::None)] told: NoneOr<Value<'v>>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if !matches!(name, "hf" | "gguf" | "mlx") {
            anyhow::bail!(
                "checkpoint format kind must be \"hf\", \"gguf\", or \"mlx\", not {name:?}"
            );
        }
        let recognizes = match recognizes {
            NoneOr::Other(f) => f,
            NoneOr::None => Value::new_none(),
        };
        let states = match states {
            NoneOr::Other(v) => v,
            NoneOr::None => Value::new_none(),
        };
        let extra = match extra {
            NoneOr::Other(f) => f,
            NoneOr::None => Value::new_none(),
        };
        Ok(heap.alloc(AllocStruct([
            ("name", heap.alloc(name)),
            ("map", heap.alloc(map.items)),
            ("recognizes", recognizes),
            ("states", states),
            ("extra", extra),
            ("quantized", heap.alloc(quantized)),
            (
                "told",
                match told {
                    NoneOr::Other(f) => f,
                    NoneOr::None => Value::new_none(),
                },
            ),
        ])))
    }

    /// The checkpoint's attribute `key` as Starlark spells it (a bool,
    /// number, text, or a list of them), or `None`.
    fn attribute_value<'v>(
        #[starlark(require = pos)] key: &str,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let found = source(|src| src.attributes.as_ref().and_then(|a| a.get(key)).cloned())?;
        Ok(match found {
            Some(v) => cbor(&v, heap)?,
            None => Value::new_none(),
        })
    }

    /// What the checkpoint's configuration holds at the dotted `path` (a
    /// pipeline's components under their prefix: `"vae.latents_mean"`) as
    /// Starlark spells it (a bool, number, text, or a list of them), or `None`
    /// where it holds nothing there. Unlike `config(path, want)`, which
    /// asserts one number and is not held against a checkpoint silent on it,
    /// it gives the value itself, for the caller to refuse by name where it
    /// is absent or not what it reads; unlike `attribute_value`, it reads
    /// into the configuration, not the container's own attributes. Where the
    /// reads are surveyed with no checkpoint at hand, `assumed`.
    fn config_value<'v>(
        #[starlark(require = pos)] path: &str,
        #[starlark(require = named, default = NoneOr::None)] assumed: NoneOr<Value<'v>>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let NoneOr::Other(assumed) = assumed
            && unknown(path)?
        {
            return Ok(assumed);
        }
        let found = source(|src| {
            (src.attributes.as_ref())
                .and_then(|a| crate::import::format::configured(a, path))
                .cloned()
        })?;
        match found {
            Some(v) => cbor(&v, heap).map_err(|why| {
                anyhow::Error::new(Unlike(format!(
                    "the configuration's `{path}` is no value read here: {why}"
                )))
            }),
            None => Ok(Value::new_none()),
        }
    }

    /// A tensor the contract states itself: `values` in `shape`, stored as
    /// raw `dtype`, each value rounded to it; `name` names it in a refusal.
    fn constant(
        #[starlark(require = pos)] name: &str,
        #[starlark(require = pos)] values: UnpackList<UnpackFloat>,
        #[starlark(require = pos)] shape: UnpackList<i64>,
        #[starlark(require = pos)] dtype: &DtypeValue,
    ) -> anyhow::Result<ExprValue> {
        let values: Vec<f32> = values.items.iter().map(|v| v.0 as f32).collect();
        crate::import::constant(name, &values, shape.items, dtype.0)
            .map(ExprValue)
            .map_err(|why| anyhow::anyhow!("{why}"))
    }

    /// Whether this import decodes the weights its release stores in codes and
    /// quantizes them again (`ztensor import --recode`): a reader then takes a
    /// quantized leg for a weight held at another format, else it refuses one.
    fn recoding() -> anyhow::Result<bool> {
        Ok(crate::star::layout::RECODES.with(std::cell::Cell::get))
    }

    /// The join leg `path` is one of: the joined weight's name, its legs'
    /// paths in order, and whether `path` is the first; `None` for a weight
    /// read as it is declared.
    fn joined<'v>(
        #[starlark(require = pos)] path: &str,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        JOINED_READ.with(|j| j.set(true));
        Ok(JOINS.with(|joins| {
            joins
                .borrow()
                .iter()
                .find(|join| join.legs.iter().any(|leg| leg == path))
                .map_or_else(Value::new_none, |join| {
                    heap.alloc(AllocStruct([
                        ("name", heap.alloc(join.name.as_str())),
                        ("legs", heap.alloc(join.legs.clone())),
                        ("first", heap.alloc(join.legs[0] == path)),
                        ("axis", heap.alloc(join.axis)),
                    ]))
                })
        }))
    }

    /// The weights `legs` joined along their rows into one named `name`;
    /// legs every rank holds whole, along `axis` (their rows, a bank's 1).
    fn join(
        #[starlark(require = pos)] legs: UnpackList<Value<'_>>,
        #[starlark(require = pos)] name: &str,
        #[starlark(require = named, default = 0)] axis: u32,
    ) -> anyhow::Result<crate::star::values::WeightValue> {
        let legs = legs
            .items
            .iter()
            .map(|leg| crate::star::values::weight(*leg).map(resolved))
            .collect::<anyhow::Result<Vec<_>>>()?;
        crate::Weight::joined_along(name, &legs, Some(axis))
            .map(crate::star::values::WeightValue::new)
            .map_err(|why| anyhow::anyhow!("{why}"))
    }

    /// The checkpoint's attribute `key`, as text, or `None`; with `of`, the
    /// one the file holding the tensor `of` states (a pipeline component's
    /// own), `None` where it holds no such tensor.
    fn text_attribute(
        #[starlark(require = pos)] key: &str,
        #[starlark(require = named, default = NoneOr::None)] of: NoneOr<String>,
    ) -> anyhow::Result<NoneOr<String>> {
        source(|src| {
            let attributes = match &of {
                NoneOr::None => src.attributes.as_ref(),
                NoneOr::Other(name) => src.stated_by.get(name).map(|&at| &src.stated[at]),
            };
            match attributes
                .and_then(|a| a.get(key))
                .and_then(|v| v.as_text())
            {
                Some(text) => NoneOr::Other(text.to_string()),
                None => NoneOr::None,
            }
        })
    }

    /// Whether the checkpoint holds a tensor named `name`.
    fn has(#[starlark(require = pos)] name: &str) -> anyhow::Result<bool> {
        Ok(source(|src| src.names.contains(name))? || (taken_whole() && name.ends_with(".weight")))
    }

    /// Whether the checkpoint holds a tensor whose name begins with `prefix`.
    fn has_prefix(#[starlark(require = pos)] prefix: &str) -> anyhow::Result<bool> {
        Ok(taken_whole() || source(|src| src.names.iter().any(|name| name.starts_with(prefix)))?)
    }

    /// The checkpoint's scale of the weight stored as `name`, a tensor of its
    /// own that is called one, or None: FP8 codes beside none are plain float8,
    /// as the plan of their import judges too.
    fn scale_beside(#[starlark(require = pos)] name: &str) -> anyhow::Result<NoneOr<String>> {
        source(|src| {
            let names = src.names.iter().map(|name| name.as_ref());
            match checkpoint::file::scale_beside(names, name) {
                Some(scale) => NoneOr::Other(scale.to_string()),
                None => NoneOr::None,
            }
        })
    }

    /// The shape the checkpoint stores its tensor `name` in: where the reads
    /// are surveyed with no checkpoint at hand, `assumed`.
    fn shape(
        #[starlark(require = pos)] name: &str,
        #[starlark(require = named, default = NoneOr::None)] assumed: NoneOr<UnpackList<u64>>,
    ) -> anyhow::Result<Vec<u64>> {
        match assumed.into_option() {
            Some(assumed) if unknown(name)? => Ok(assumed.items),
            _ => tensor(name, |(shape, _)| shape.clone()),
        }
    }

    /// How the checkpoint stores its tensor `name`: where the reads are
    /// surveyed with no checkpoint at hand, plain.
    fn stored(#[starlark(require = pos)] name: &str) -> anyhow::Result<EncodingValue> {
        if unknown(name)? {
            return Ok(EncodingValue(Encoding::Raw(checkpoint::types::DType::Bf16)));
        }
        tensor(name, |(_, encoding)| encoding.clone())?
            .map(EncodingValue)
            .map_err(|why| {
                anyhow::Error::new(Unlike(format!(
                    "`{name}` is stored in terms no reader here can name ({why})"
                )))
            })
    }

    /// The checkpoint's tensor `name`.
    fn src(#[starlark(require = pos)] name: String) -> anyhow::Result<ExprValue> {
        Ok(ExprValue(Expr::src(name)))
    }

    /// The contract's own tensor `name`, which another read computes.
    fn out(#[starlark(require = pos)] name: String) -> anyhow::Result<ExprValue> {
        Ok(ExprValue(Expr::out(name)))
    }

    /// `parts` joined along `axis`.
    fn concat<'v>(
        #[starlark(require = pos)] axis: u32,
        #[starlark(require = pos)] parts: UnpackList<Value<'v>>,
    ) -> anyhow::Result<ExprValue> {
        let parts = parts
            .items
            .into_iter()
            .map(expr_of)
            .collect::<anyhow::Result<_>>()?;
        Ok(ExprValue(Expr::concat(self::axis(axis)?, parts)))
    }

    /// A tensor of `shape` and `encoding` holding `value` throughout.
    fn fill(
        #[starlark(require = pos)] value: UnpackFloat,
        #[starlark(require = pos)] shape: UnpackList<i64>,
        #[starlark(require = pos)] encoding: &EncodingValue,
    ) -> anyhow::Result<ExprValue> {
        Ok(ExprValue(Expr::fill(
            value.0 as f32,
            TensorType::new(shape.items, encoding.0.clone()),
        )))
    }

    /// The tensor `name` of a contract, which `expr` computes, of `encoding`
    /// and `shape` (inferred from `expr` if not given); `scaling` names the
    /// quantized weight it holds the scales of, `tensor_scaling` the NVFP4
    /// weight it holds the per-row tensor scales of, `internal` keeps it
    /// from the artifact.
    fn tensor<'v>(
        #[starlark(require = pos)] name: String,
        #[starlark(require = pos)] expr: Value<'v>,
        #[starlark(require = pos)] encoding: &EncodingValue,
        #[starlark(require = named, default = NoneOr::None)] shape: NoneOr<UnpackList<i64>>,
        #[starlark(require = named, default = NoneOr::None)] scaling: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] tensor_scaling: NoneOr<Value<'v>>,
        #[starlark(require = named, default = false)] internal: bool,
    ) -> anyhow::Result<TensorValue> {
        let expr = expr_of(expr)?;
        let mut t = match shape.into_option() {
            Some(shape) => TensorContract::new(name, expr, shape.items, encoding.0.clone()),
            None => TensorContract::inferred(name, expr, encoding.0.clone()),
        };
        if let Some(w) = scaling.into_option() {
            let w = weight(w)?;
            t = t.scaling(crate::star::forward::dsl("scaling", || {
                crate::import::scaling(&w)
            })?);
        }
        if let Some(w) = tensor_scaling.into_option() {
            t = t.offsetting(weight(w)?.name);
        }
        if internal {
            t = t.internal();
        }
        Ok(TensorValue(t))
    }

    /// How a quantized bank `w` is stored, its blocked axis named.
    fn grouped<'v>(#[starlark(require = pos)] w: Value<'v>) -> anyhow::Result<EncodingValue> {
        let w = weight(w)?;
        crate::star::forward::dsl("grouped", || EncodingValue(crate::import::grouped(&w)))
    }

    /// The shape of `w`'s scales: its own, its blocked axis counted in
    /// blocks.
    fn scales_shape<'v>(#[starlark(require = pos)] w: Value<'v>) -> anyhow::Result<Vec<i64>> {
        let w = weight(w)?;
        Ok(crate::star::forward::dsl("scales_shape", || {
            let pairing = crate::import::scaling(&w);
            crate::import::divided(
                &crate::import::extents(&w),
                pairing.channel_axis,
                pairing.group_size,
                &w.name,
            )
        })??)
    }

    /// A release's quantized leg as its format states it (what its `told`
    /// returns): its codes stored in `scheme` (`"affine"`, `"fp8"`,
    /// `"mxfp8"`, `"mxfp4"`, `"nvfp4"`, `"int4"`, `"int8"`), making `dtype` served as
    /// stored, and the planes beside them by what each is (`scales`,
    /// `biases`, `factors`, `exponents`, `global_scale`, `input_scale`
    /// (or `global_divisor`, `input_divisor`, their reciprocals), `codes`, `zeros`, `order`), each the checkpoint's tensor of that name.
    fn layout<'v>(
        #[starlark(require = pos)] scheme: &str,
        #[starlark(require = pos)] dtype: &DtypeValue,
        #[starlark(kwargs)] planes: starlark::values::dict::DictRef<'v>,
    ) -> anyhow::Result<LayoutValue> {
        use crate::import::layout::{Layout, Plane, Scheme};
        let scheme = Scheme::named(scheme).ok_or_else(|| {
            anyhow::anyhow!(
                "a layout's scheme is \"affine\", \"fp8\", \"mxfp8\", \"mxfp4\", \"nvfp4\", \
                 \"int4\" or \"int8\", not {scheme:?}"
            )
        })?;
        let mut stated = std::collections::BTreeMap::new();
        for (key, name) in planes.iter() {
            let key = key.unpack_str().unwrap_or_default();
            let plane = Plane::named(key).ok_or_else(|| {
                anyhow::anyhow!(
                    "a layout's planes are `scales`, `biases`, `factors`, `exponents`, \
                     `global_scale`, `input_scale`, `global_divisor`, `input_divisor`, \
                     `codes`, `zeros` and `order`, not `{key}`"
                )
            })?;
            if name.is_none() {
                continue;
            }
            let name = name
                .unpack_str()
                .ok_or_else(|| anyhow::anyhow!("a layout's `{key}` is a tensor's name"))?;
            stated.insert(plane, name.to_string());
        }
        Ok(LayoutValue(Layout {
            scheme,
            dtype: dtype.0,
            planes: stated,
        }))
    }

    /// The name the scales of the weight `name` are held under.
    fn scales_name(#[starlark(require = pos)] name: &str) -> anyhow::Result<String> {
        Ok(crate::scales_name(name))
    }

    /// The name the biases of the weight `name` are held under.
    fn biases_name(#[starlark(require = pos)] name: &str) -> anyhow::Result<String> {
        Ok(crate::biases_name(name))
    }

    /// The name the per-row tensor scales of the NVFP4 weight `name` are
    /// held under.
    fn global_scales_name(#[starlark(require = pos)] name: &str) -> anyhow::Result<String> {
        Ok(crate::global_scales_name(name))
    }

    /// The name the activation scales of the NVFP4 weight `name` are held
    /// under.
    fn input_scales_name(#[starlark(require = pos)] name: &str) -> anyhow::Result<String> {
        Ok(crate::input_scales_name(name))
    }

    /// How a weight of `dtype` is stored.
    fn encoding(#[starlark(require = pos)] dtype: &DtypeValue) -> anyhow::Result<EncodingValue> {
        Ok(EncodingValue(crate::import::encoding(dtype.0)))
    }

    /// The dtype the values of `encoding` are, quantized or not.
    fn logical(#[starlark(require = pos)] encoding: &EncodingValue) -> anyhow::Result<DtypeValue> {
        Ok(DtypeValue(match &encoding.0 {
            Encoding::Raw(dtype) => *dtype,
            Encoding::Quant(spec) => spec.logical_dtype,
        }))
    }

    /// Plain values of `dtype`, one after another.
    fn raw(#[starlark(require = pos)] dtype: &DtypeValue) -> anyhow::Result<EncodingValue> {
        Ok(EncodingValue(Encoding::Raw(dtype.0)))
    }

    /// The configuration value at `path` is `want`, or at least `want`.
    fn config(
        #[starlark(require = pos)] path: &str,
        #[starlark(require = pos)] want: UnpackFloat,
        #[starlark(require = named, default = false)] or_deeper: bool,
    ) -> anyhow::Result<StatedValue> {
        let stated = config(path, want.0);
        Ok(StatedValue(if or_deeper {
            stated.or_deeper()
        } else {
            stated
        }))
    }

    /// The container attribute `key` is `want`, or at least `want`.
    fn attribute(
        #[starlark(require = pos)] key: &str,
        #[starlark(require = pos)] want: UnpackFloat,
        #[starlark(require = named, default = false)] or_deeper: bool,
    ) -> anyhow::Result<StatedValue> {
        let stated = attribute(key, want.0);
        Ok(StatedValue(if or_deeper {
            stated.or_deeper()
        } else {
            stated
        }))
    }
}
