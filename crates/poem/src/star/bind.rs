//! How an op is bound: the arguments a call passes, by place or by the
//! op's own parameter names, unpacked into what the op takes, and its result
//! held for the forward.

use std::fmt;

use allocative::Allocative;
use starlark::any::ProvidesStaticType;
use starlark::eval::{Arguments, Evaluator};
use starlark::starlark_simple_value;
use starlark::values::ValueLike;
use starlark::values::float::StarlarkFloat;
use starlark::values::list::ListRef;
use starlark::values::tuple::TupleRef;
use starlark::values::{Heap, NoSerialize, StarlarkValue, Value as Star};
use starlark_derive::{starlark_module, starlark_value};

use crate::star::forward::{
    CacheHandle, InputHandle, ValueHandle, held, hold, input_of, root_input,
};
use crate::star::state::{StateDecl, StateValue};
use crate::star::values::{DtypeValue, predicate, weight};
use crate::{ValueId, Weight};
use spelled::*;

/// The types an op's parameters are spelled in.
pub(crate) mod spelled {
    pub(crate) use super::StateName;
    pub(crate) use crate::fact::Predicate;
    pub(crate) use crate::ops::conv::ConvShape;
    pub(crate) use crate::ops::elemwise::{RopeScaling, Yarn};
    pub(crate) use crate::{
        Dtype, IndexScore, Input, MropeForm, PixelOrder, Pooling, RaggedMask, RopeForm, TapKind,
        Value, ValueId, VoxelSegment, Weight,
    };
    pub(crate) use poem_ir::{RouteScore, Turn};
}

/// One op of the DSL, as a forward calls it.
pub(crate) struct Op {
    pub(crate) module: &'static str,
    pub(crate) name: &'static str,
    pub(crate) params: &'static [&'static str],
    pub(crate) call: for<'v> fn(&mut Args<'v>, Heap<'v>) -> anyhow::Result<Star<'v>>,
}

/// The arguments one call passes, in the op's parameter order.
pub(crate) struct Args<'v> {
    op: &'static Op,
    given: Vec<Option<Star<'v>>>,
    at: usize,
}

impl<'v> Args<'v> {
    /// The next parameter's argument, unpacked as `T`.
    pub(crate) fn next<T: Arg<'v>>(&mut self) -> anyhow::Result<T> {
        let at = self.at;
        self.at += 1;
        T::arg(self.given[at]).map_err(|why| {
            anyhow::anyhow!(
                "`ops.{}.{}`'s `{}`: {why}",
                self.op.module,
                self.op.name,
                self.op.params[at]
            )
        })
    }
}

/// What a parameter of an op is unpacked as.
pub(crate) trait Arg<'v>: Sized {
    fn arg(given: Option<Star<'v>>) -> anyhow::Result<Self>;
}

fn given(v: Option<Star<'_>>) -> anyhow::Result<Star<'_>> {
    v.filter(|v| !v.is_none())
        .ok_or_else(|| anyhow::anyhow!("is not given"))
}

fn wanted<T>(what: &str, v: Star<'_>) -> anyhow::Result<T> {
    Err(anyhow::anyhow!("{what} was wanted, not {}", v.get_type()))
}

impl<'v> Arg<'v> for Value {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        let v = given(v)?;
        if let Some(h) = v.downcast_ref::<ValueHandle>() {
            return Ok(held(*h));
        }
        if let Some(w) = v.downcast_ref::<crate::star::values::WeightValue>() {
            return crate::star::forward::lift_weight(&w.0);
        }
        wanted("a value", v)
    }
}

impl<'v> Arg<'v> for Weight {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        weight(given(v)?)
    }
}

impl<'v> Arg<'v> for Predicate {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        predicate(given(v)?)
    }
}

/// A cache row an op reads or writes: a cache, or a state the layout
/// holds.
impl<'v> Arg<'v> for ValueId {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        let v = given(v)?;
        if let Some(s) = v.downcast_ref::<StateValue>() {
            return read(&s.0);
        }
        match v.downcast_ref::<CacheHandle>() {
            Some(h) => Ok(h.0),
            None => wanted("a cache or a state", v),
        }
    }
}

/// The cache row the state `s` lowers to, as the forward reads it.
fn read(s: &StateDecl) -> anyhow::Result<ValueId> {
    let input = root_input()?;
    crate::star::forward::dsl("a state read", || match s.per_token {
        Some(_) => input.kv(&s.name),
        None => input.state(&s.name),
    })
}

/// A kv row an op writes: a cache, or a state the layout holds, whose
/// name its write positions are found by.
pub(crate) struct Row {
    pub(crate) id: ValueId,
    pub(crate) name: Option<String>,
}

impl<'v> Arg<'v> for Row {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        let v = given(v)?;
        if let Some(s) = v.downcast_ref::<StateValue>() {
            return Ok(Row {
                id: read(&s.0)?,
                name: Some(s.0.name.clone()),
            });
        }
        Ok(Row {
            id: ValueId::arg(Some(v))?,
            name: None,
        })
    }
}

/// The rows `v` is on: a value's, or an arm of the forward's.
pub(crate) fn rows_of(v: Star<'_>, op: &str) -> anyhow::Result<Input> {
    if let Some(h) = v.downcast_ref::<InputHandle>() {
        return Ok(input_of(*h));
    }
    let v = Value::arg(Some(v)).map_err(|why| anyhow::anyhow!("`{op}`: {why}"))?;
    anyhow::ensure!(
        v.rows() == poem_ir::Dim::Tokens,
        "`{op}` lands on the rows of a request, not {:?}",
        v.rows()
    );
    Ok(Input::of(&v))
}

/// The name of a state the layout holds, where an op or an input method
/// finds a row by it.
pub(crate) struct StateName(pub(crate) String);

impl<'v> Arg<'v> for StateName {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        let v = given(v)?;
        if let Some(s) = v.downcast_ref::<StateValue>() {
            return Ok(StateName(s.0.name.clone()));
        }
        wanted("a state", v)
    }
}

impl<'v> Arg<'v> for Input {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        let v = given(v)?;
        match v.downcast_ref::<InputHandle>() {
            Some(h) => Ok(input_of(*h)),
            None => wanted("inputs", v),
        }
    }
}

impl<'v> Arg<'v> for u32 {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        let v = given(v)?;
        match v.unpack_i32() {
            Some(n) => u32::try_from(n).map_err(|_| anyhow::anyhow!("{n} is negative")),
            None => wanted("a count", v),
        }
    }
}

impl<'v> Arg<'v> for u8 {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        let n = u32::arg(v)?;
        u8::try_from(n).map_err(|_| anyhow::anyhow!("{n} is past a u8"))
    }
}

/// Text.
impl<'v> Arg<'v> for String {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        let v = given(v)?;
        match v.unpack_str() {
            Some(s) => Ok(s.to_string()),
            None => wanted("text", v),
        }
    }
}

impl<'v> Arg<'v> for u64 {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        let v = given(v)?;
        match <i64 as starlark::values::UnpackValue>::unpack_value(v) {
            Ok(Some(n)) => u64::try_from(n).map_err(|_| anyhow::anyhow!("{n} is negative")),
            _ => wanted("a count", v),
        }
    }
}

impl<'v> Arg<'v> for f32 {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        let v = given(v)?;
        if let Some(n) = v.unpack_i32() {
            return Ok(n as f32);
        }
        match v.downcast_ref::<StarlarkFloat>() {
            Some(x) => Ok(x.0 as f32),
            None => wanted("a number", v),
        }
    }
}

impl<'v> Arg<'v> for bool {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        let v = given(v)?;
        match v.unpack_bool() {
            Some(b) => Ok(b),
            None => wanted("a bool", v),
        }
    }
}

impl<'v> Arg<'v> for Dtype {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        let v = given(v)?;
        match v.downcast_ref::<DtypeValue>() {
            Some(d) => Ok(d.0),
            None => wanted("a dtype", v),
        }
    }
}

impl<'v, T: Arg<'v>> Arg<'v> for Option<T> {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        match v.filter(|v| !v.is_none()) {
            None => Ok(None),
            some => T::arg(some).map(Some),
        }
    }
}

fn items(v: Star<'_>) -> anyhow::Result<Vec<Star<'_>>> {
    if let Some(list) = ListRef::from_value(v) {
        return Ok(list.iter().collect());
    }
    match TupleRef::from_value(v) {
        Some(tuple) => Ok(tuple.iter().collect()),
        None => wanted("a list", v),
    }
}

impl<'v, T: Arg<'v>> Arg<'v> for Vec<T> {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        items(given(v)?)?
            .into_iter()
            .map(|item| T::arg(Some(item)))
            .collect()
    }
}

impl<'v, T: Arg<'v>, const N: usize> Arg<'v> for [T; N] {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        let items: Vec<T> = Vec::arg(v)?;
        let n = items.len();
        items
            .try_into()
            .map_err(|_| anyhow::anyhow!("{N} items were wanted, not {n}"))
    }
}

impl<'v, A: Arg<'v>, B: Arg<'v>> Arg<'v> for (A, B) {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        match items(given(v)?)?[..] {
            [a, b] => Ok((A::arg(Some(a))?, B::arg(Some(b))?)),
            ref other => Err(anyhow::anyhow!(
                "a pair was wanted, not {} items",
                other.len()
            )),
        }
    }
}

/// An enum a package spells by name.
fn spelled<T: Copy>(v: Option<Star<'_>>, what: &str, words: &[(&str, T)]) -> anyhow::Result<T> {
    let v = given(v)?;
    let Some(spelling) = v.unpack_str() else {
        return wanted(what, v);
    };
    word(spelling, what, words)
}

/// The `T` of `words` that `word` spells.
pub(crate) fn word<T: Copy>(word: &str, what: &str, words: &[(&str, T)]) -> anyhow::Result<T> {
    words
        .iter()
        .find(|(w, _)| *w == word)
        .map(|(_, t)| *t)
        .ok_or_else(|| {
            let known: Vec<&str> = words.iter().map(|(w, _)| *w).collect();
            anyhow::anyhow!("{what} is one of {known:?}, not {word:?}")
        })
}

impl<'v> Arg<'v> for poem_ir::InputAxis {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        use poem_ir::InputAxis::*;
        spelled(
            v,
            "an input's axis",
            &[("lane", Lane), ("row", Row), ("voxel", Voxel)],
        )
    }
}

/// A count is exactly that many rows; `multiple_of(n)` the fewest that are a multiple of `n`;
/// `most(n)` a voxel input's clips of at most `n` voxels;
/// `patches_plus(k, patches = n)` a voxel input's patches (exactly `n` where stated) and `k`
/// rows after them; `unbounded()` a voxel input whose release states no most.
impl<'v> Arg<'v> for poem_ir::RowCount {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        let v = given(v)?;
        if let Some(n) = v.unpack_i32() {
            return u32::try_from(n)
                .ok()
                .filter(|&n| n > 0)
                .map(poem_ir::RowCount::Exact)
                .ok_or_else(|| {
                    anyhow::anyhow!("a lane carries a positive count of rows, not {n}")
                });
        }
        match v.downcast_ref::<Whole>() {
            Some(Whole(Held::Rows(rows))) => Ok(*rows),
            _ => wanted(
                "a row count, `multiple_of(n)`, `most(n)`, `patches_plus(k)` or `unbounded()`",
                v,
            ),
        }
    }
}

impl<'v> Arg<'v> for IndexScore {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        use IndexScore::*;
        spelled(
            v,
            "an index score",
            &[
                ("pooled", Pooled),
                ("block_max", BlockMax),
                ("pooled_tokens", PooledTokens),
            ],
        )
    }
}

impl<'v> Arg<'v> for RopeForm {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        use RopeForm::*;
        spelled(
            v,
            "a rope form",
            &[
                ("interleaved", Interleaved),
                ("neox", Neox),
                ("split", Split),
                ("split_ladder", SplitLadder),
                ("interleaved_tiled", InterleavedTiled),
            ],
        )
    }
}

impl<'v> Arg<'v> for MropeForm {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        use MropeForm::*;
        spelled(
            v,
            "an mrope form",
            &[
                ("interleaved", Interleaved),
                ("blocked", Blocked),
                ("split", Split),
                ("sections", Sections),
            ],
        )
    }
}

impl<'v> Arg<'v> for PixelOrder {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        use PixelOrder::*;
        spelled(v, "a pixel order", &[("chw", Chw), ("hwc", Hwc)])
    }
}

impl<'v> Arg<'v> for Pooling {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        use Pooling::*;
        spelled(
            v,
            "a pooling",
            &[("first", First), ("last", Last), ("mean", Mean)],
        )
    }
}

impl<'v> Arg<'v> for TapKind {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        use TapKind::*;
        spelled(
            v,
            "a tap kind",
            &[
                ("corners", Corners),
                ("axes", Axes),
                ("centres_zeros", CentresZeros),
                ("centres_edge", CentresEdge),
            ],
        )
    }
}

/// A value of the DSL a package holds whole: a conv's geometry, a grid
/// rule, a rope's yarn scaling, a ragged mask, the turn a rope makes,
/// the scoring a router picks by.
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub(crate) struct Whole(#[allocative(skip)] pub(crate) Held);

#[derive(Debug, Clone)]
pub(crate) enum Held {
    ConvShape(ConvShape),
    Yarn(Yarn),
    Scaling(RopeScaling),
    Mask(RaggedMask),
    Segment(VoxelSegment),
    Turn(Turn),
    Routing(RouteScore),
    Rows(poem_ir::RowCount),
}

starlark_simple_value!(Whole);

impl fmt::Display for Whole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

#[starlark_value(type = "whole")]
impl<'v> StarlarkValue<'v> for Whole {}

macro_rules! whole {
    ($t:ty, $variant:ident, $what:literal) => {
        impl<'v> Arg<'v> for $t {
            fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
                let v = given(v)?;
                match v.downcast_ref::<Whole>() {
                    Some(Whole(Held::$variant(t))) => Ok(t.clone()),
                    _ => wanted($what, v),
                }
            }
        }
    };
}

whole!(ConvShape, ConvShape, "a conv");
whole!(Yarn, Yarn, "a yarn scaling");
whole!(RopeScaling, Scaling, "a rope scaling");
whole!(RaggedMask, Mask, "a ragged mask");
whole!(VoxelSegment, Segment, "a voxel segment");
whole!(Turn, Turn, "a rotary turn");
whole!(RouteScore, Routing, "a routing");

/// What an op's result is held as.
pub(crate) trait Result {
    fn star(self, heap: Heap<'_>) -> Star<'_>;
}

impl Result for Value {
    fn star(self, heap: Heap<'_>) -> Star<'_> {
        heap.alloc(hold(self))
    }
}

impl Result for (Value, Value) {
    fn star(self, heap: Heap<'_>) -> Star<'_> {
        heap.alloc((hold(self.0), hold(self.1)))
    }
}

/// A rope's queries alone, or its queries and keys.
impl Result for (Value, Option<Value>) {
    fn star(self, heap: Heap<'_>) -> Star<'_> {
        match self.1 {
            None => heap.alloc(hold(self.0)),
            Some(k) => heap.alloc((hold(self.0), hold(k))),
        }
    }
}

impl Result for (Value, Value, Value) {
    fn star(self, heap: Heap<'_>) -> Star<'_> {
        heap.alloc((hold(self.0), hold(self.1), hold(self.2)))
    }
}

impl Result for () {
    fn star(self, _heap: Heap<'_>) -> Star<'_> {
        Star::new_none()
    }
}

impl Result for ValueId {
    fn star(self, heap: Heap<'_>) -> Star<'_> {
        heap.alloc(CacheHandle(self))
    }
}

impl Result for RaggedMask {
    fn star(self, heap: Heap<'_>) -> Star<'_> {
        heap.alloc(Whole(Held::Mask(self)))
    }
}

pub(crate) fn result<R: Result>(heap: Heap<'_>, r: R) -> anyhow::Result<Star<'_>> {
    Ok(r.star(heap))
}

/// An op as the value a forward calls.
#[derive(Clone, Copy, ProvidesStaticType, NoSerialize, Allocative)]
pub(crate) struct OpValue(#[allocative(skip)] pub(crate) &'static Op);

impl fmt::Debug for OpValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ops.{}.{}", self.0.module, self.0.name)
    }
}

impl fmt::Display for OpValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ops.{}.{}({})",
            self.0.module,
            self.0.name,
            self.0.params.join(", ")
        )
    }
}

starlark_simple_value!(OpValue);

/// An `Input` method, bound to the rows it is called on.
#[derive(Clone, Copy, ProvidesStaticType, NoSerialize, Allocative)]
pub(crate) struct Bound(
    #[allocative(skip)] pub(crate) &'static Op,
    pub(crate) InputHandle,
);

impl fmt::Debug for Bound {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "inputs.{}", self.0.name)
    }
}

impl fmt::Display for Bound {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "inputs.{}({})",
            self.0.name,
            self.0.params[1..].join(", ")
        )
    }
}

starlark_simple_value!(Bound);

#[starlark_value(type = "bound_method")]
impl<'v> StarlarkValue<'v> for Bound {
    fn invoke(
        &self,
        _me: Star<'v>,
        args: &Arguments<'v, '_>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> starlark::Result<Star<'v>> {
        let this = eval.heap().alloc(self.1);
        call(self.0, &self.to_string(), Some(this), args, eval)
    }
}

/// Every op a package can spell: the generated bindings and those by hand.
pub(crate) fn every_op() -> impl Iterator<Item = &'static Op> {
    crate::star::ops::OPS
        .iter()
        .chain(crate::star::ops_by_hand::OPS)
}

/// Every `Input` method a package can spell, generated and by hand.
pub(crate) fn every_input() -> impl Iterator<Item = &'static Op> {
    crate::star::ops::INPUTS
        .iter()
        .chain(crate::star::ops_by_hand::INPUTS)
}

/// The `Input` method `name`, bound to `this`.
pub(crate) fn input_method<'v>(this: InputHandle, name: &str, heap: Heap<'v>) -> Option<Star<'v>> {
    every_input()
        .find(|op| op.name == name)
        .map(|op| heap.alloc(Bound(op, this)))
}

/// Calls `op` with `args`, after `this` if it is a method.
fn call<'v>(
    op: &'static Op,
    spelled: &str,
    this: Option<Star<'v>>,
    args: &Arguments<'v, '_>,
    eval: &mut Evaluator<'v, '_, '_>,
) -> starlark::Result<Star<'v>> {
    crate::star::module::require_forward(spelled).map_err(starlark::Error::new_other)?;
    let heap = eval.heap();
    let fail = |why: String| starlark::Error::new_other(anyhow::anyhow!("{why}"));
    let mut given: Vec<Option<Star<'v>>> = vec![None; op.params.len()];
    let skip = usize::from(this.is_some());
    given[..skip].copy_from_slice(&this.into_iter().map(Some).collect::<Vec<_>>());
    for (at, v) in args.positions(heap)?.enumerate() {
        let at = at + skip;
        if at >= op.params.len() {
            return Err(fail(format!(
                "{spelled} takes {} arguments",
                op.params.len() - skip
            )));
        }
        given[at] = Some(v);
    }
    for (name, v) in args.names_map()? {
        let name = name.as_str();
        let at = op.params[skip..]
            .iter()
            .position(|p| *p == name)
            .map(|at| at + skip)
            .ok_or_else(|| fail(format!("{spelled} takes no `{name}`")))?;
        if given[at].is_some() {
            return Err(fail(format!("{spelled} is given `{name}` twice")));
        }
        given[at] = Some(v);
    }
    let mut args = Args { op, given, at: 0 };
    (op.call)(&mut args, heap).map_err(starlark::Error::new_other)
}

#[starlark_value(type = "op")]
impl<'v> StarlarkValue<'v> for OpValue {
    fn invoke(
        &self,
        _me: Star<'v>,
        args: &Arguments<'v, '_>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> starlark::Result<Star<'v>> {
        call(self.0, &self.to_string(), None, args, eval)
    }
}

/// A conv's pad mode, "zero" or "replicate".
fn pad_mode(what: &str, mode: &str) -> anyhow::Result<poem_ir::PadMode> {
    match mode {
        "zero" => Ok(poem_ir::PadMode::Zero),
        "replicate" => Ok(poem_ir::PadMode::Replicate),
        "reflect" => Ok(poem_ir::PadMode::Reflect),
        other => anyhow::bail!("a conv's {what} is zero, replicate or reflect, not {other}"),
    }
}

fn axes(what: &str, v: Vec<u32>) -> anyhow::Result<[u32; 3]> {
    match v[..] {
        [h, w] => Ok([1, h, w]),
        [t, h, w] => Ok([t, h, w]),
        _ => Err(anyhow::anyhow!(
            "a conv's {what} is 2 or 3 axes, not {}",
            v.len()
        )),
    }
}

/// The builtins that make the whole values ops take.
#[starlark_module]
pub(crate) fn wholes(builder: &mut starlark::environment::GlobalsBuilder) {
    /// A conv of kernel `k`, `stride` and `pad` over 2 (h, w) or 3 (t, h, w)
    /// axes; `pad_back` pads the far side otherwise. `time_pad` is what time
    /// reads past its edges and on which: "zero", "replicate" or "reflect"
    /// on both sides as `pad` and `pad_back` state, or "causal zero",
    /// "causal replicate" or "causal reflect" on the near side only (as wide
    /// as the kernel, or as `pad` states where it states one), reading past
    /// frames alone. `space_pad` ("zero", "replicate" or "reflect") is what
    /// height and width read past their edges.
    fn conv<'v>(
        #[starlark(require = pos)] k: Star<'v>,
        #[starlark(require = pos)] stride: Star<'v>,
        #[starlark(require = pos)] pad: Star<'v>,
        #[starlark(require = named, default = starlark::values::none::NoneOr::None)]
        pad_back: starlark::values::none::NoneOr<Star<'v>>,
        #[starlark(require = named, default = "zero")] time_pad: &str,
        #[starlark(require = named, default = "zero")] space_pad: &str,
        #[starlark(require = named, default = 1)] dilation: u32,
        #[starlark(require = named, default = false)] depthwise: bool,
    ) -> anyhow::Result<Whole> {
        let two = Vec::<u32>::arg(Some(k))?.len() == 2;
        let (k, stride, pad) = (
            axes("kernel", Vec::arg(Some(k))?)?,
            axes("stride", Vec::arg(Some(stride))?)?,
            axes("pad", Vec::arg(Some(pad))?)?,
        );
        let mut conv = if two {
            ConvShape::conv2d([k[1], k[2]], [stride[1], stride[2]], [pad[1], pad[2]])
        } else {
            ConvShape::conv3d(k, stride, pad)
        };
        if let Some(back) = pad_back.into_option() {
            conv = conv.pad_back(axes("pad_back", Vec::arg(Some(back))?)?);
        }
        conv = match time_pad.strip_prefix("causal ") {
            Some(mode) if pad[0] > 0 => conv.causal_pad(pad[0], pad_mode("time_pad", mode)?),
            Some(mode) => conv.causal(pad_mode("time_pad", mode)?),
            None => conv.time_pad(pad_mode("time_pad", time_pad)?),
        };
        conv = conv.space_pad(pad_mode("space_pad", space_pad)?);
        // Spaced taps along time, the one axis a dilated conv here spreads.
        if dilation != 1 {
            conv = conv.dilated([dilation, 1, 1]);
        }
        if depthwise {
            conv = conv.depthwise();
        }
        Ok(Whole(Held::ConvShape(conv)))
    }

    /// A ragged attention's mask that lets each row attend only rows of its
    /// own group.
    fn group_block_diagonal() -> anyhow::Result<Whole> {
        Ok(Whole(Held::Mask(RaggedMask::GroupBlockDiagonal)))
    }

    /// A ragged attention's mask that lets each row attend rows of its own
    /// group, narrowed by the mask its lane states: the one attention a
    /// lane's stated mask reaches (a lane stating none attends its group).
    fn stated_group_mask() -> anyhow::Result<Whole> {
        Ok(Whole(Held::Mask(RaggedMask::Stated)))
    }

    fn multiple_of(#[starlark(require = pos)] n: u32) -> anyhow::Result<Whole> {
        anyhow::ensure!(n > 0, "rows are a multiple of a positive count, not 0");
        Ok(Whole(Held::Rows(poem_ir::RowCount::Multiple(n))))
    }

    /// At most `n` a lane, the most the program serves: a voxel input's
    /// clips' voxels, or a row input's rows; with `tile`, a lane of a voxel
    /// input past what one fire of it seats is read in tiles of at most
    /// `tile` voxels, a fire each; with `multiple`, a voxel input's patches
    /// padded to the fewest that are a multiple of it. `most` is for what
    /// the release's code refuses past; `made_for(n)` for its makers'
    /// largest, past which more may be served.
    fn most(
        #[starlark(require = pos)] n: u32,
        #[starlark(require = named)] tile: Option<u32>,
        #[starlark(require = named)] multiple: Option<u32>,
    ) -> anyhow::Result<Whole> {
        anyhow::ensure!(
            n > 0,
            "a lane carries at most a positive count of voxels or rows, not 0"
        );
        Ok(Whole(Held::Rows(match (tile, multiple) {
            (None, None) => poem_ir::RowCount::Most(n),
            (Some(_), Some(_)) => anyhow::bail!(
                "a lane read a tile a fire pads no tile to a multiple: `most` takes `tile` or \
                 `multiple`, not both"
            ),
            (None, Some(multiple)) => {
                anyhow::ensure!(
                    multiple > 0,
                    "rows are a multiple of a positive count, not 0"
                );
                poem_ir::RowCount::MultipleUpTo {
                    multiple,
                    most: n,
                    sized: false,
                }
            }
            (Some(tile), None) => {
                anyhow::ensure!(
                    tile > 0 && tile <= n,
                    "a tile is a positive count of voxels within the {n} a lane reads, not {tile}"
                );
                poem_ir::RowCount::Tiled { most: n, tile }
            }
        })))
    }

    /// A voxel input's clips, a lane's need sized at `n` voxels as `most(n)`
    /// sizes it, where `n` is the largest its makers state and its release's
    /// code refuses none larger (`most` is for what that code refuses past):
    /// nothing refuses a clip past `n` by it; the deployment's seat does.
    /// `tile` and `multiple` as `most`'s (a lane past one fire's seat is
    /// read in tiles, whatever its size). With `of`, `n` is one run of a
    /// clip of `of` voxels, which a lane reads a run a fire (a VAE's
    /// decode of a clip in time runs): a deployment seats it what it seats
    /// the clip, up to the run (a clip under one run, the clip).
    fn made_for(
        #[starlark(require = pos)] n: u32,
        #[starlark(require = named)] tile: Option<u32>,
        #[starlark(require = named)] multiple: Option<u32>,
        #[starlark(require = named)] of: Option<u32>,
    ) -> anyhow::Result<Whole> {
        anyhow::ensure!(
            n > 0,
            "a lane's need is sized at a positive count of voxels, not 0"
        );
        if let Some(of) = of {
            anyhow::ensure!(of > 0, "a clip is a positive count of voxels, not 0");
            anyhow::ensure!(
                tile.is_none() && multiple.is_none(),
                "a run of a clip (`of`) is read a run a fire: `made_for` takes `of` without \
                 `tile` or `multiple`"
            );
        }
        Ok(Whole(Held::Rows(match (tile, multiple) {
            (None, None) => poem_ir::RowCount::Sized { most: n, of },
            (Some(_), Some(_)) => anyhow::bail!(
                "a lane read a tile a fire pads no tile to a multiple: `made_for` takes `tile` or \
                 `multiple`, not both"
            ),
            (None, Some(multiple)) => {
                anyhow::ensure!(
                    multiple > 0,
                    "rows are a multiple of a positive count, not 0"
                );
                poem_ir::RowCount::MultipleUpTo {
                    multiple,
                    most: n,
                    sized: true,
                }
            }
            (Some(tile), None) => {
                anyhow::ensure!(
                    tile > 0 && tile <= n,
                    "a tile is a positive count of voxels within the {n} a lane reads, not {tile}"
                );
                poem_ir::RowCount::Tiled { most: n, tile }
            }
        })))
    }

    /// A voxel input whose release states no most a lane: each deployment
    /// seats it from the room its stated needs leave.
    fn unbounded() -> anyhow::Result<Whole> {
        Ok(Whole(Held::Rows(poem_ir::RowCount::Unbounded)))
    }

    /// A voxel input's rows: its clips' patches, then `k` rows the program
    /// makes from their index; exactly `patches` patches where a fixed
    /// position table reads them.
    fn patches_plus(
        #[starlark(require = pos)] k: u32,
        #[starlark(require = named)] patches: Option<u32>,
    ) -> anyhow::Result<Whole> {
        anyhow::ensure!(k > 0, "rows past the patches are a positive count, not 0");
        anyhow::ensure!(patches != Some(0), "a clip of 0 patches reads nothing");
        Ok(Whole(Held::Rows(poem_ir::RowCount::PatchesPlus {
            rows: k,
            patches,
        })))
    }

    /// A ragged attention's mask that masks nothing.
    fn unmasked() -> anyhow::Result<Whole> {
        Ok(Whole(Held::Mask(RaggedMask::None)))
    }

    /// A conv stated whole: kernel `k`, `stride`, `pad` before and
    /// `pad_back` after each (t, h, w) axis, `causal_t` reading only past
    /// frames, its time padded by `time_pad` and its height and width by
    /// `space_pad` ("zero", "replicate" or "reflect").
    fn conv3d<'v>(
        #[starlark(require = named)] k: Star<'v>,
        #[starlark(require = named)] stride: Star<'v>,
        #[starlark(require = named)] pad: Star<'v>,
        #[starlark(require = named)] pad_back: Star<'v>,
        #[starlark(require = named, default = false)] causal_t: bool,
        #[starlark(require = named, default = "zero")] time_pad: &str,
        #[starlark(require = named, default = "zero")] space_pad: &str,
    ) -> anyhow::Result<Whole> {
        let space = pad_mode("space_pad", space_pad)?;
        Ok(Whole(Held::ConvShape(ConvShape {
            k: <[u32; 3]>::arg(Some(k))?,
            stride: <[u32; 3]>::arg(Some(stride))?,
            pad: <[u32; 3]>::arg(Some(pad))?,
            pad_back: <[u32; 3]>::arg(Some(pad_back))?,
            causal_t,
            pad_mode: [pad_mode("time_pad", time_pad)?, space, space],
            dilation: [1, 1, 1],
            depthwise: false,
        })))
    }

    /// Yarn's rope scaling.
    fn yarn(
        #[starlark(require = named)] factor: Star<'_>,
        #[starlark(require = named)] beta_fast: Star<'_>,
        #[starlark(require = named)] beta_slow: Star<'_>,
        #[starlark(require = named)] original_max_position: u32,
    ) -> anyhow::Result<Whole> {
        Ok(Whole(Held::Yarn(Yarn {
            factor: f32::arg(Some(factor))?,
            beta_fast: f32::arg(Some(beta_fast))?,
            beta_slow: f32::arg(Some(beta_slow))?,
            original_max_position,
        })))
    }

    /// The rope scaling a checkpoint's `rope_scaling` (or
    /// `rope_parameters`) dict states, as `config.json` spells it;
    /// `max_position` is its `max_position_embeddings`, which dynamic NTK and
    /// LongRoPE also read. None where the dict scales nothing (no type,
    /// `"default"`, `"proportional"`).
    fn rope_scaling<'v>(
        #[starlark(require = pos)] scaling: Star<'v>,
        #[starlark(require = named, default = starlark::values::none::NoneOr::None)]
        max_position: starlark::values::none::NoneOr<u32>,
    ) -> anyhow::Result<starlark::values::none::NoneOr<Whole>> {
        if scaling.is_none() {
            return Ok(starlark::values::none::NoneOr::None);
        }
        let dict = starlark::values::dict::DictRef::from_value(scaling).ok_or_else(|| {
            anyhow::anyhow!("a rope scaling is a dict, as config.json states it, not {scaling}")
        })?;
        let read = Scalings(&dict);
        Ok(
            match crate::rope::RopeScaling::of(&read, max_position.into_option())? {
                Some(s) => starlark::values::none::NoneOr::Other(Whole(Held::Scaling(s))),
                None => starlark::values::none::NoneOr::None,
            },
        )
    }

    /// The rope scaling a deployment stretches this rope by (`-yarn{f}`): YaRN
    /// by its factor over the model's `native` context, as config.json states
    /// `{"rope_type": "yarn", "factor": f, "original_max_position_embeddings":
    /// native}`; None where it stretches nothing. A rope passed this is one
    /// the model states may be stretched.
    fn stretched(
        #[starlark(require = pos)] native: u32,
    ) -> anyhow::Result<starlark::values::none::NoneOr<Whole>> {
        let Some(factor) = crate::star::layout::STRETCH.with(std::cell::Cell::get) else {
            return Ok(starlark::values::none::NoneOr::None);
        };
        crate::star::layout::STRETCHED.with(|s| s.set(true));
        let scaling = crate::rope::RopeScaling::of(&Stretch { factor, native }, None)?
            .ok_or_else(|| anyhow::anyhow!("a YaRN stretch states a scaling"))?;
        Ok(starlark::values::none::NoneOr::Other(Whole(Held::Scaling(
            scaling,
        ))))
    }

    /// The voxels an attention reads: the whole clip, runs of `frames`, or
    /// (`causal`) each frame its clip's frames up to and through its own.
    fn segment(
        #[starlark(require = named, default = starlark::values::none::NoneOr::None)]
        frames: starlark::values::none::NoneOr<u32>,
        #[starlark(require = named, default = false)] causal: bool,
    ) -> anyhow::Result<Whole> {
        Ok(Whole(Held::Segment(match (frames.into_option(), causal) {
            (None, false) => VoxelSegment::Clip,
            (Some(n), false) => VoxelSegment::Frames(n),
            (None, true) => VoxelSegment::Causal,
            (Some(_), true) => {
                anyhow::bail!("a voxel segment is runs of frames or causal, not both")
            }
        })))
    }
}

/// A rope scaling's dict, read by key.
/// A YaRN stretch, read as its config.json dict reads.
struct Stretch {
    factor: u32,
    native: u32,
}

impl crate::rope::Entries for Stretch {
    fn number(&self, key: &str) -> anyhow::Result<Option<f64>> {
        Ok(match key {
            "factor" => Some(f64::from(self.factor)),
            "original_max_position_embeddings" => Some(f64::from(self.native)),
            _ => None,
        })
    }

    fn numbers(&self, _key: &str) -> anyhow::Result<Option<Vec<f64>>> {
        Ok(None)
    }

    fn text(&self, key: &str) -> anyhow::Result<Option<String>> {
        Ok((key == "rope_type").then(|| "yarn".to_string()))
    }

    fn flag(&self, _key: &str) -> anyhow::Result<Option<bool>> {
        Ok(None)
    }
}

struct Scalings<'a, 'v>(&'a starlark::values::dict::DictRef<'v>);

impl<'v> Scalings<'_, 'v> {
    fn get(&self, key: &str) -> Option<Star<'v>> {
        self.0
            .iter()
            .find(|(k, _)| k.unpack_str() == Some(key))
            .map(|(_, v)| v)
            .filter(|v| !v.is_none())
    }
}

fn number(key: &str, v: Star<'_>) -> anyhow::Result<f64> {
    if let Some(n) = v.unpack_i32() {
        return Ok(f64::from(n));
    }
    match v.downcast_ref::<starlark::values::float::StarlarkFloat>() {
        Some(f) => Ok(f.0),
        None => anyhow::bail!("rope scaling's `{key}` is a number, not {v}"),
    }
}

impl crate::rope::Entries for Scalings<'_, '_> {
    fn number(&self, key: &str) -> anyhow::Result<Option<f64>> {
        self.get(key).map(|v| number(key, v)).transpose()
    }

    fn numbers(&self, key: &str) -> anyhow::Result<Option<Vec<f64>>> {
        let Some(v) = self.get(key) else {
            return Ok(None);
        };
        let list = starlark::values::list::ListRef::from_value(v)
            .ok_or_else(|| anyhow::anyhow!("rope scaling's `{key}` is a list, not {v}"))?;
        list.iter()
            .map(|n| number(key, n))
            .collect::<anyhow::Result<_>>()
            .map(Some)
    }

    fn text(&self, key: &str) -> anyhow::Result<Option<String>> {
        self.get(key)
            .map(|v| {
                v.unpack_str()
                    .map(str::to_string)
                    .ok_or_else(|| anyhow::anyhow!("rope scaling's `{key}` is a string, not {v}"))
            })
            .transpose()
    }

    fn flag(&self, key: &str) -> anyhow::Result<Option<bool>> {
        self.get(key)
            .map(|v| {
                v.unpack_bool()
                    .ok_or_else(|| anyhow::anyhow!("rope scaling's `{key}` is a bool, not {v}"))
            })
            .transpose()
    }
}

#[cfg(test)]
mod tests {
    /// `src/star/ops.rs` is what `tools/bind_ops.py` writes, so a binding is
    /// changed in the op's signature or by hand in `ops_by_hand.rs`, never in
    /// the generated file.
    #[test]
    fn the_bindings_are_what_bind_ops_writes() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let checked = std::process::Command::new("python3")
            .arg("-I")
            .arg(root.join("tools/bind_ops.py"))
            .arg("--check")
            .output()
            .expect("python3 runs tools/bind_ops.py");
        assert!(
            checked.status.success(),
            "{}",
            String::from_utf8_lossy(&checked.stderr)
        );
    }

    /// Every op of `src/ops` is bound, but for the ones `tools/bind_ops.py`
    /// names as not spellable: a new op is one run of it away.
    #[test]
    fn every_op_a_package_can_spell_is_bound() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let generated = std::fs::read_to_string(root.join("src/star/ops.rs")).unwrap();
        let unbound: Vec<&str> = generated
            .lines()
            .take_while(|l| l.starts_with("//!"))
            .filter_map(|l| l.strip_prefix("//! `")?.strip_suffix('`'))
            .collect();
        let mut missing = Vec::new();
        for module in super::super::ops::MODULES {
            let text = std::fs::read_to_string(root.join(format!("src/ops/{module}.rs"))).unwrap();
            for line in text.lines() {
                let Some(rest) = line.strip_prefix("pub fn ") else {
                    continue;
                };
                let name = &rest[..rest.find(['(', '<']).unwrap()];
                let name = name.strip_suffix('_').unwrap_or(name);
                let bound = super::every_op().any(|op| op.module == *module && op.name == name);
                if !bound && !unbound.contains(&format!("{module}::{name}").as_str()) {
                    missing.push(format!("{module}::{name}"));
                }
            }
        }
        let forward = std::fs::read_to_string(root.join("src/forward.rs")).unwrap();
        let methods = &forward[forward.find("impl Input {").unwrap()..];
        let methods = &methods[..methods.find("\n}\n").unwrap()];
        for line in methods.lines() {
            let Some(rest) = line.strip_prefix("    pub fn ") else {
                continue;
            };
            let name = &rest[..rest.find(['(', '<']).unwrap()];
            let bound = super::every_input().any(|op| op.name == name);
            if !bound
                && !super::super::ops::NOT_GENERATED.contains(&name)
                && !unbound.contains(&format!("inputs::{name}").as_str())
            {
                missing.push(format!("Input::{name}"));
            }
        }
        assert!(
            missing.is_empty(),
            "run crates/poem/tools/bind_ops.py: {missing:?} are not bound"
        );
    }
}

/// The `rotary` namespace: the turns a rope makes of a head's dims.
#[starlark_module]
pub(crate) fn rotary(builder: &mut starlark::environment::GlobalsBuilder) {
    /// Every pair: `(i, i + head_dim/2)`, or `(2i, 2i + 1)` interleaved.
    fn full(
        #[starlark(require = named, default = false)] interleaved: bool,
    ) -> anyhow::Result<Whole> {
        Ok(Whole(Held::Turn(Turn::Full { interleaved })))
    }

    /// The first `rotary_dim/2` pairs, pair `i` being `(i, i + span)`;
    /// `span` is half the rotary width unless stated.
    fn partial(
        #[starlark(require = pos)] rotary_dim: u32,
        #[starlark(require = named)] span: Option<u32>,
    ) -> anyhow::Result<Whole> {
        Ok(Whole(Held::Turn(Turn::Partial {
            rotary_dim,
            span: span.unwrap_or(rotary_dim / 2),
        })))
    }

    /// The last `rotary_dim` dims (`inverse` turns them back), at
    /// frequencies `yarn` ramps where it is given.
    fn last<'v>(
        #[starlark(require = pos)] rotary_dim: u32,
        #[starlark(require = named, default = false)] interleaved: bool,
        #[starlark(require = named, default = false)] inverse: bool,
        #[starlark(require = named)] yarn: Option<Star<'v>>,
    ) -> anyhow::Result<Whole> {
        Ok(Whole(Held::Turn(Turn::Last {
            rotary_dim,
            interleaved,
            inverse,
            yarn: Option::<Yarn>::arg(yarn)?,
        })))
    }

    /// Every pair at `yarn`'s stretched frequencies, cos and sin scaled by
    /// `attention_factor`.
    fn yarn<'v>(
        #[starlark(require = pos)] yarn: Star<'v>,
        #[starlark(require = named)] attention_factor: Star<'v>,
        #[starlark(require = named, default = false)] interleaved: bool,
    ) -> anyhow::Result<Whole> {
        Ok(Whole(Held::Turn(Turn::Yarn {
            yarn: Yarn::arg(Some(yarn))?,
            attention_factor: f32::arg(Some(attention_factor))?,
            interleaved,
        })))
    }

    /// Multimodal: a `(t, h, w)` position a row, `sections` naming which
    /// pairs of the first `rotary_dim` turn by which axis, laid out as
    /// `form` says.
    fn mrope<'v>(
        #[starlark(require = pos)] sections: Star<'v>,
        #[starlark(require = pos)] form: Star<'v>,
        #[starlark(require = pos)] rotary_dim: u32,
    ) -> anyhow::Result<Whole> {
        Ok(Whole(Held::Turn(Turn::Mrope {
            sections: <[u32; 3]>::arg(Some(sections))?,
            form: MropeForm::arg(Some(form))?,
            rotary_dim,
        })))
    }
}

/// The `routing` namespace: how a router scores and weighs its experts.
#[starlark_module]
pub(crate) fn routing(builder: &mut starlark::environment::GlobalsBuilder) {
    /// Softmax over the experts.
    fn softmax() -> anyhow::Result<Whole> {
        Ok(Whole(Held::Routing(RouteScore::Softmax)))
    }

    /// Sigmoid scores, the top-k's weights renormalized where stated, then
    /// times `scaling`.
    fn sigmoid<'v>(
        #[starlark(require = named, default = false)] renormalize: bool,
        #[starlark(require = named)] scaling: Option<Star<'v>>,
    ) -> anyhow::Result<Whole> {
        Ok(Whole(Held::Routing(RouteScore::Sigmoid {
            renormalize,
            scaling: Option::<f32>::arg(scaling)?.unwrap_or(1.0),
        })))
    }

    /// Sigmoid scores with `sink` slots past the routed ones.
    fn sigmoid_sink<'v>(
        #[starlark(require = pos)] sink: u32,
        #[starlark(require = named)] scaling: Option<Star<'v>>,
    ) -> anyhow::Result<Whole> {
        Ok(Whole(Held::Routing(RouteScore::SigmoidSink {
            sink,
            scaling: Option::<f32>::arg(scaling)?.unwrap_or(1.0),
        })))
    }

    /// `sqrt(softplus(x))` scores.
    fn sqrt_softplus<'v>(
        #[starlark(require = named, default = false)] renormalize: bool,
        #[starlark(require = named)] scaling: Option<Star<'v>>,
    ) -> anyhow::Result<Whole> {
        Ok(Whole(Held::Routing(RouteScore::SqrtSoftplus {
            renormalize,
            scaling: Option::<f32>::arg(scaling)?.unwrap_or(1.0),
        })))
    }

    /// The routes a biased pick predicts; its weights are not read.
    fn predict() -> anyhow::Result<Whole> {
        Ok(Whole(Held::Routing(RouteScore::Predict)))
    }

    /// Experts looked up by token id in a `vocab`-row table, weighted by
    /// their scores.
    fn hash<'v>(
        #[starlark(require = pos)] vocab: u32,
        #[starlark(require = named, default = false)] renormalize: bool,
        #[starlark(require = named)] scaling: Option<Star<'v>>,
    ) -> anyhow::Result<Whole> {
        Ok(Whole(Held::Routing(RouteScore::Hash {
            vocab,
            renormalize,
            scaling: Option::<f32>::arg(scaling)?.unwrap_or(1.0),
        })))
    }
}
