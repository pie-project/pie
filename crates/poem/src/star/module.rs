//! Stage-0 composable modules (`module(s, forward)`), deferred path-bound leaf
//! constructors (`linear`, `embed`, `expert_bank`), and stage-enforced purity.
//!
//! Constructors (`weight`, `linear`, `embed`, `expert_bank`, `state`) are legal
//! only during layout declaration (`Stage::Declare`); `ops.*` are legal only
//! during tracing (`Stage::Forward`). `DeferredLeaf` descriptors are returned
//! before enclosing `struct`s assign their paths and materialize during
//! `paths::named`'s pre-order walk once their canonical path is known.

use std::cell::Cell;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use allocative::Allocative;
use starlark::any::ProvidesStaticType;
use starlark::coerce::Coerce;
use starlark::environment::{GlobalsBuilder, Methods, MethodsBuilder};
use starlark::eval::{Arguments, Evaluator};
use starlark::values::float::UnpackFloat;
use starlark::values::list::UnpackList;
use starlark::values::none::NoneOr;
use starlark::values::{
    Freeze, FreezeResult, Freezer, Heap, NoSerialize, StarlarkValue, Trace, Value, ValueLike,
};
use starlark::{starlark_complex_value, starlark_simple_value};
use starlark_derive::{starlark_module, starlark_value};

use crate::star::forward::ValueHandle;
use crate::star::layout::COMPUTE;
use crate::star::values::{WeightValue, precision};
use crate::{Precision, Weight};

/// The evaluation stage currently executing on this thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stage {
    /// Outside any package lifecycle stage (e.g., standalone Rust test helpers).
    None,
    /// Freezing top-level `.poem` module statements.
    TopLevel,
    /// Evaluating `layout(id, deploy)` / `declare(...)`.
    Declare,
    /// Evaluating `forward(m, inputs)`.
    Forward,
    /// Evaluating `formats(m)` / `LENSES`.
    Formats,
}

thread_local! {
    pub(crate) static STAGE: Cell<Stage> = const { Cell::new(Stage::None) };
}

/// RAII guard restoring the previous [`Stage`] on drop.
pub(crate) struct StageGuard(Stage);

impl StageGuard {
    pub(crate) fn enter(stage: Stage) -> Self {
        let prev = STAGE.with(|s| s.replace(stage));
        Self(prev)
    }
}

impl Drop for StageGuard {
    fn drop(&mut self) {
        STAGE.with(|s| s.set(self.0));
    }
}

/// Enforces that `ops.*` and module forward invocations run only inside
/// `forward(m, inputs)`.
pub(crate) fn require_forward(what: &str) -> anyhow::Result<()> {
    match STAGE.with(Cell::get) {
        Stage::Forward | Stage::None => Ok(()),
        Stage::Declare => anyhow::bail!("`{what}` is legal only inside `forward`, not `layout`/`declare`"),
        Stage::Formats => anyhow::bail!("`{what}` is legal only inside `forward`, not `formats`/`LENSES`"),
        Stage::TopLevel => anyhow::bail!("`{what}` is legal only inside `forward`, not module top-level"),
    }
}

/// Enforces that layout constructors (`weight`, `linear`, `embed`, `expert_bank`,
/// `state`) are not called during `forward`, `formats`, or top-level load.
pub(crate) fn require_declare(what: &str) -> anyhow::Result<()> {
    match STAGE.with(Cell::get) {
        Stage::Declare | Stage::None => Ok(()),
        Stage::Forward => anyhow::bail!("`{what}` is legal only inside `layout`/`declare`, not `forward`"),
        Stage::Formats => anyhow::bail!("`{what}` is legal only inside `layout`/`declare`, not `formats`/`LENSES`"),
        Stage::TopLevel => anyhow::bail!("`{what}` is legal only inside `layout`/`declare`, not module top-level"),
    }
}

static NEXT_LEAF_ID: AtomicU64 = AtomicU64::new(1);

fn next_leaf_id() -> u64 {
    NEXT_LEAF_ID.fetch_add(1, Ordering::Relaxed)
}

/// The kind of leaf a [`DeferredLeaf`] materializes into once its path is known.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum LeafKind {
    Linear { in_dim: u64, out_dim: u64 },
    Embed { vocab: u64, hidden: u64 },
    ExpertBank { experts: u64, out_dim: u64, in_dim: u64 },
}

impl LeafKind {
    pub(crate) fn shape(&self) -> Vec<u64> {
        match *self {
            Self::Linear { in_dim, out_dim } => vec![out_dim, in_dim],
            Self::Embed { vocab, hidden } => vec![vocab, hidden],
            Self::ExpertBank {
                experts,
                out_dim,
                in_dim,
            } => vec![experts, out_dim, in_dim],
        }
    }
}

/// A path-bound leaf descriptor returned by `linear(...)`, `embed(...)`, or
/// `expert_bank(...)` before its enclosing `struct` assigns its canonical path.
///
/// Materialized during `paths::named`'s pre-order walk. Calling `.as_linear()`
/// preserves `leaf_id` so canonical multi-path aliasing shares the underlying
/// weight (`ParamId`) with zero duplicate storage.
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub(crate) struct DeferredLeaf {
    pub(crate) leaf_id: u64,
    #[allocative(skip)]
    pub(crate) kind: LeafKind,
    #[allocative(skip)]
    pub(crate) dtype: Option<Precision>,
    pub(crate) values: Option<Vec<f32>>,
    pub(crate) as_linear: bool,
    #[allocative(skip)]
    pub(crate) turn: Option<Box<crate::Turn>>,
}

starlark_simple_value!(DeferredLeaf);

impl fmt::Display for DeferredLeaf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "deferred_leaf(#{}, {:?})", self.leaf_id, self.kind)
    }
}

#[starlark_value(type = "deferred_leaf")]
impl<'v> StarlarkValue<'v> for DeferredLeaf {
    fn get_methods() -> Option<&'static Methods> {
        Some(DEFERRED_LEAF_METHODS_STATICS.methods())
    }
}

#[starlark_module]
fn deferred_leaf_methods(builder: &mut MethodsBuilder) {
    /// Reuse this leaf's underlying weight as a linear projection (`matmul`),
    /// sharing its canonical path and storage (`AliasOf`).
    fn as_linear(this: &DeferredLeaf) -> anyhow::Result<DeferredLeaf> {
        let mut aliased = this.clone();
        aliased.as_linear = true;
        Ok(aliased)
    }

    /// The weight is stored against inputs turned by `H·S`, the blockwise
    /// Hadamard of `block` over the layout's `[1, width]` sign diagonal `signs`.
    fn turned<'v>(
        this: &DeferredLeaf,
        #[starlark(require = pos)] signs: Value<'v>,
        #[starlark(require = named)] block: u32,
    ) -> anyhow::Result<DeferredLeaf> {
        let mut out = this.clone();
        out.turn = Some(Box::new(crate::Turn {
            signs: crate::star::values::weight(signs)?,
            block,
            origin: crate::star::paths::origin(signs),
        }));
        Ok(out)
    }
}

impl DeferredLeaf {
    /// Materialize this descriptor into a [`Weight`] at its resolved canonical `name`.
    pub(crate) fn materialize(&self, name: String) -> anyhow::Result<Weight> {
        let stated = match self.dtype {
            Some(p) => p,
            None => Precision::of(COMPUTE.with(Cell::get).ok_or_else(|| {
                anyhow::anyhow!(
                    "`{name}` states no dtype and its deployment computes in none"
                )
            })?),
        };
        let shape = self.kind.shape();
        if let Some(values) = &self.values {
            let held: u64 = shape.iter().product();
            if values.len() as u64 != held {
                anyhow::bail!(
                    "`{name}` of shape {shape:?} holds {held} values, and states {}",
                    values.len()
                );
            }
        }
        Ok(Weight {
            shard: crate::Shard::Inferred,
            values: self.values.clone(),
            turn: self.turn.clone(),
            ..Weight::at(name, shape, stated)
        })
    }

    /// The forward callable attached to the materialized [`Module`].
    pub(crate) fn forward_fn<'v>(&self, heap: Heap<'v>) -> Value<'v> {
        if self.as_linear || matches!(self.kind, LeafKind::Linear { .. }) {
            heap.alloc(BuiltinForward::Linear)
        } else if matches!(self.kind, LeafKind::Embed { .. }) {
            heap.alloc(BuiltinForward::Embed)
        } else {
            heap.alloc(BuiltinForward::WeightPassthrough)
        }
    }
}

/// Built-in forward dispatchers for materialized `linear(...)` and `embed(...)` modules.
#[derive(Debug, Clone, Copy, ProvidesStaticType, NoSerialize, Allocative)]
pub(crate) enum BuiltinForward {
    Linear,
    Embed,
    WeightPassthrough,
}

starlark_simple_value!(BuiltinForward);

impl fmt::Display for BuiltinForward {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Linear => write!(f, "<linear forward>"),
            Self::Embed => write!(f, "<embed forward>"),
            Self::WeightPassthrough => write!(f, "<expert_bank>"),
        }
    }
}

#[starlark_value(type = "builtin_forward")]
impl<'v> StarlarkValue<'v> for BuiltinForward {
    fn invoke(
        &self,
        _me: Value<'v>,
        args: &Arguments<'v, '_>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> starlark::Result<Value<'v>> {
        let heap = eval.heap();
        let pos: Vec<Value<'v>> = args.positions(heap)?.collect();
        match self {
            Self::Linear => {
                require_forward("linear").map_err(starlark::Error::new_other)?;
                if pos.len() != 2 {
                    return Err(starlark::Error::new_other(anyhow::anyhow!(
                        "linear module expects 1 argument (x), got {}",
                        pos.len().saturating_sub(1)
                    )));
                }
                let w = crate::star::values::weight(pos[0])
                    .map_err(starlark::Error::new_other)?;
                let x = pos[1]
                    .downcast_ref::<ValueHandle>()
                    .ok_or_else(|| {
                        starlark::Error::new_other(anyhow::anyhow!(
                            "linear module expects a tensor Value, not {}",
                            pos[1].get_type()
                        ))
                    })?;
                let out = crate::star::forward::dsl("linear", || {
                    let xv = crate::star::forward::held(*x);
                    let y = crate::ops::linear::matmul(&xv, &w);
                    crate::star::forward::hold(y)
                })
                .map_err(starlark::Error::new_other)?;
                Ok(heap.alloc(out))
            }
            Self::Embed => {
                require_forward("embed").map_err(starlark::Error::new_other)?;
                if pos.len() != 2 {
                    return Err(starlark::Error::new_other(anyhow::anyhow!(
                        "embed module expects 1 argument (ids), got {}",
                        pos.len().saturating_sub(1)
                    )));
                }
                let w = crate::star::values::weight(pos[0])
                    .map_err(starlark::Error::new_other)?;
                let vocab = u32::try_from(w.shape[0]).map_err(|_| {
                    starlark::Error::new_other(anyhow::anyhow!("embed vocab overflows u32"))
                })?;
                let ids = pos[1]
                    .downcast_ref::<ValueHandle>()
                    .ok_or_else(|| {
                        starlark::Error::new_other(anyhow::anyhow!(
                            "embed module expects a tensor Value, not {}",
                            pos[1].get_type()
                        ))
                    })?;
                let out = crate::star::forward::dsl("embed", || {
                    let iv = crate::star::forward::held(*ids);
                    let y = crate::ops::gather::embed(&iv, &w, vocab);
                    crate::star::forward::hold(y)
                })
                .map_err(starlark::Error::new_other)?;
                Ok(heap.alloc(out))
            }
            Self::WeightPassthrough => Err(starlark::Error::new_other(anyhow::anyhow!(
                "expert_bank is a weight bank; pass it to MoE ops rather than calling it directly"
            ))),
        }
    }
}

/// A composable Stage-0 module pairing declared state `state` (a `struct`,
/// `WeightValue`, `DeferredLeaf`, etc.) with a `forward(s, ...)` callable.
///
/// - Attribute access (`m.q`, `m.weight`, `m.shape`, …) delegates transparently
///   to `self.state`.
/// - Calling `m(*args, **kwargs)` invokes `forward(self.state, *args, **kwargs)`.
/// - `paths::named`, `paths::stated`, and `state::declared` traverse `self.state`
///   at the module's own path, preserving exact canonical weight/state names.
#[derive(Debug, Clone, ProvidesStaticType, Trace, NoSerialize, Allocative, Coerce)]
#[repr(C)]
pub(crate) struct ModuleGen<V> {
    pub(crate) state: V,
    pub(crate) forward: V,
}

impl<V: fmt::Display> fmt::Display for ModuleGen<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "module({})", self.state)
    }
}

impl<'v> Freeze for ModuleGen<Value<'v>> {
    type Frozen = ModuleGen<starlark::values::FrozenValue>;
    fn freeze(self, freezer: &Freezer) -> FreezeResult<Self::Frozen> {
        Ok(ModuleGen {
            state: self.state.freeze(freezer)?,
            forward: self.forward.freeze(freezer)?,
        })
    }
}

starlark_complex_value!(pub(crate) Module);

#[starlark_value(type = "module")]
impl<'v, V: ValueLike<'v>> StarlarkValue<'v> for ModuleGen<V>
where
    Self: ProvidesStaticType<'v>,
{
    fn get_methods() -> Option<&'static Methods> {
        Some(MODULE_METHODS_STATICS.methods())
    }

    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        self.state.to_value().get_attr(attribute, heap).ok().flatten()
    }

    fn has_attr(&self, attribute: &str, heap: Heap<'v>) -> bool {
        attribute == "as_linear" || self.state.to_value().has_attr(attribute, heap)
    }

    fn dir_attr(&self) -> Vec<String> {
        self.state.to_value().dir_attr()
    }

    fn invoke(
        &self,
        _me: Value<'v>,
        args: &Arguments<'v, '_>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> starlark::Result<Value<'v>> {
        let heap = eval.heap();
        let mut positional = Vec::new();
        positional.push(self.state.to_value());
        positional.extend(args.positions(heap)?);
        let names_map = args.names_map()?;
        let named: Vec<(&str, Value<'v>)> = names_map
            .iter()
            .map(|(k, v)| (k.as_str(), *v))
            .collect();
        eval.eval_function(self.forward.to_value(), &positional, &named)
    }
}

#[starlark_module]
fn module_methods(builder: &mut MethodsBuilder) {
    /// Reuse a weight-backed module (such as `embed(...)`) as a linear
    /// projection (`matmul`), sharing its canonical path and storage.
    fn as_linear<'v>(this: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let m = Module::from_value(this)
            .ok_or_else(|| anyhow::anyhow!("expected a module"))?;
        let state = m.state;
        if let Some(leaf) = state.downcast_ref::<DeferredLeaf>() {
            let mut aliased = leaf.clone();
            aliased.as_linear = true;
            return Ok(heap.alloc(aliased));
        }
        if state.downcast_ref::<WeightValue>().is_some() {
            return Ok(heap.alloc(Module {
                state,
                forward: heap.alloc(BuiltinForward::Linear),
            }));
        }
        anyhow::bail!(
            "`as_linear()` requires a weight-backed module, not {}",
            state.get_type()
        )
    }
}

/// Starlark globals for `module`, `linear`, `embed`, and `expert_bank`.
#[starlark_module]
pub(crate) fn globals(builder: &mut GlobalsBuilder) {
    /// Pair declared state `s` with a `forward(s, ...)` function into a
    /// callable, path-transparent Stage-0 module.
    fn module<'v>(
        #[starlark(require = pos)] state: Value<'v>,
        #[starlark(require = pos)] forward: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        Ok(heap.alloc(Module { state, forward }))
    }

    /// Declare a deferred linear projection `[out_dim, in_dim]`, materialized
    /// at its canonical path during `paths::named` and callable as `proj(x)`.
    fn linear<'v>(
        #[starlark(require = pos)] in_dim: u64,
        #[starlark(require = pos)] out_dim: u64,
        #[starlark(require = pos, default = NoneOr::None)] dtype: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] values: NoneOr<UnpackList<UnpackFloat>>,
    ) -> anyhow::Result<DeferredLeaf> {
        require_declare("linear")?;
        let dtype = match dtype.into_option().filter(|d| !d.is_none()) {
            Some(d) => Some(precision(d)?),
            None => None,
        };
        let values = values
            .into_option()
            .map(|vs| vs.items.iter().map(|v| v.0 as f32).collect());
        Ok(DeferredLeaf {
            leaf_id: next_leaf_id(),
            kind: LeafKind::Linear { in_dim, out_dim },
            dtype,
            values,
            as_linear: false,
            turn: None,
        })
    }

    /// Declare a deferred embedding table `[vocab, hidden]`, materialized at
    /// its canonical path during `paths::named` and callable as `embed(ids)`.
    /// Call `.as_linear()` to share the exact weight as a tied LM head.
    fn embed<'v>(
        #[starlark(require = pos)] vocab: u64,
        #[starlark(require = pos)] hidden: u64,
        #[starlark(require = pos, default = NoneOr::None)] dtype: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] values: NoneOr<UnpackList<UnpackFloat>>,
    ) -> anyhow::Result<DeferredLeaf> {
        require_declare("embed")?;
        let dtype = match dtype.into_option().filter(|d| !d.is_none()) {
            Some(d) => Some(precision(d)?),
            None => None,
        };
        let values = values
            .into_option()
            .map(|vs| vs.items.iter().map(|v| v.0 as f32).collect());
        Ok(DeferredLeaf {
            leaf_id: next_leaf_id(),
            kind: LeafKind::Embed { vocab, hidden },
            dtype,
            values,
            as_linear: false,
            turn: None,
        })
    }

    /// Declare a deferred routed expert weight bank `[experts, out_dim, in_dim]`,
    /// materialized at its canonical path during `paths::named`.
    fn expert_bank<'v>(
        #[starlark(require = pos)] experts: u64,
        #[starlark(require = pos)] out_dim: u64,
        #[starlark(require = pos)] in_dim: u64,
        #[starlark(require = pos, default = NoneOr::None)] dtype: NoneOr<Value<'v>>,
    ) -> anyhow::Result<DeferredLeaf> {
        require_declare("expert_bank")?;
        let dtype = match dtype.into_option().filter(|d| !d.is_none()) {
            Some(d) => Some(precision(d)?),
            None => None,
        };
        Ok(DeferredLeaf {
            leaf_id: next_leaf_id(),
            kind: LeafKind::ExpertBank {
                experts,
                out_dim,
                in_dim,
            },
            dtype,
            values: None,
            as_linear: false,
            turn: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::star::{Deploy, Package, aliases};
    use crate::{Dtype, Platform, Precision};

    fn deploy_bf16() -> Deploy {
        Deploy {
            weights: vec![Precision::of(Dtype::Bf16)],
            kv: Dtype::Bf16,
            tp: 1,
            ep: 1,
            parts: Vec::new(),
            drafter: None,
            yarn: None,
            tap: None,
            layers: None,
            experts: None,
        }
    }

    fn trace_digest(t: &crate::Trace) -> String {
        let json = serde_json::to_vec(t).expect("trace serializes");
        blake3::hash(&json).to_hex().to_string()
    }

    #[test]
    fn module_deferred_leaf_aliasing_and_lenses_match_legacy_trace_and_contract_bit_for_bit() {
        let legacy_src = r#"
load("//pie/codec.poem", "mapped")

def layout(id, deploy):
    e = weight([64, 16], dtype.bf16)
    kv0 = state([1, 16], dtype.bf16)
    return struct(
        hidden = 16,
        vocab = 64,
        embed = e,
        head = e,
        layers = [
            struct(
                q = weight([16, 16], dtype.bf16),
                o = weight([16, 16], dtype.bf16),
                kv = kv0,
            ),
            struct(
                q = weight([16, 16], dtype.bf16),
                o = weight([16, 16], dtype.bf16),
                kv = kv0,
            ),
        ],
    )

def forward(m, inputs):
    x = ops.gather.embed(inputs.tokens(), m.embed, m.vocab)
    for l in m.layers:
        q = ops.linear.matmul(x, l.q)
        x = ops.linear.matmul(q, l.o)
    logits = ops.linear.matmul(x, m.head)
    output("logits", logits)

MAP = [
    ("embed.weight", "embed"),
    ("layers.{l}.q.weight", "layers.{l}.q"),
    ("layers.{l}.o.weight", "layers.{l}.o"),
]

def formats(m):
    return [format(
        "hf",
        recognizes = lambda ckpt: has("embed.weight"),
        read = lambda reads: mapped(reads, m, MAP),
        states = [config("hidden_size", m.hidden), config("num_hidden_layers", len(m.layers))],
    )]
"#;

        let modern_src = r#"
def proj_pair(hidden, dt, kv_state):
    s = struct(
        q = linear(hidden, hidden, dt),
        o = linear(hidden, hidden, dt),
        kv = kv_state,
    )
    def forward(s, x):
        return s.o(s.q(x))
    return module(s, forward)

def declare(id, deploy):
    e = embed(64, 16, dtype.bf16)
    kv0 = state([1, 16], dtype.bf16)
    return struct(
        hidden = 16,
        vocab = 64,
        embed = e,
        head = e.as_linear(),
        layers = [proj_pair(16, dtype.bf16, kv0) for _ in range(2)],
    )

def forward(m, inputs):
    x = m.embed(inputs.tokens())
    for l in m.layers:
        x = l(x)
    output("logits", m.head(x))

LENSES = [
    lens(
        "hf",
        recognizes = lambda ckpt: has("embed.weight"),
        states = {"hidden_size": "hidden", "num_hidden_layers": "len(layers)"},
        map = [
            ("embed.weight", "embed"),
            ("layers.{l}.q.weight", "layers.{l}.q"),
            ("layers.{l}.o.weight", "layers.{l}.o"),
        ],
    ),
]
"#;

        let legacy = Package::new("legacy", &[("model.poem", legacy_src)]).unwrap();
        let modern = Package::new("modern", &[("model.poem", modern_src)]).unwrap();
        let d = deploy_bf16();

        let t_legacy = legacy.trace("m", &d, "m", Platform::Cuda).unwrap();
        let (t_modern_res, found_aliases) =
            aliases(|| modern.trace("m", &d, "m", Platform::Cuda));
        let t_modern = t_modern_res.unwrap();

        assert_eq!(
            trace_digest(&t_legacy),
            trace_digest(&t_modern),
            "modern module(s, forward) + DeferredLeaf must emit bit-identical Trace"
        );
        // Canonical multi-path aliasing recorded for tied head and shared KV state.
        assert!(
            found_aliases
                .iter()
                .any(|a| a.path == "head" && a.canonical == "embed"),
            "expected head -> embed alias, got {found_aliases:?}"
        );
        assert!(
            found_aliases
                .iter()
                .any(|a| a.path == "layers.1.kv" && a.canonical == "layers.0.kv"),
            "expected layers.1.kv -> layers.0.kv alias, got {found_aliases:?}"
        );

        // Verify ModelContract parity via a synthetic ztensor checkpoint!
        let dir = tempfile::tempdir().unwrap();
        let ckpt_path = dir.path().join("model.zt");
        let mut writer = ztensor::Writer::create(&ckpt_path).unwrap();
        writer
            .add("embed.weight", vec![64, 16], ztensor::Leaf::BF16, &vec![0u8; 64 * 16 * 2])
            .unwrap();
        for l in 0..2 {
            writer
                .add(
                    &format!("layers.{l}.o.weight"),
                    vec![16, 16],
                    ztensor::Leaf::BF16,
                    &vec![0u8; 16 * 16 * 2],
                )
                .unwrap();
            writer
                .add(
                    &format!("layers.{l}.q.weight"),
                    vec![16, 16],
                    ztensor::Leaf::BF16,
                    &vec![0u8; 16 * 16 * 2],
                )
                .unwrap();
        }
        writer.finish().unwrap();
        let cfg = ztensor::format::cbor::Value::Map(vec![
            (
                ztensor::format::cbor::Value::Text("hidden_size".into()),
                ztensor::format::cbor::Value::Uint(16),
            ),
            (
                ztensor::format::cbor::Value::Text("num_hidden_layers".into()),
                ztensor::format::cbor::Value::Uint(2),
            ),
        ]);
        let src = ztensor::Source::open(&ckpt_path)
            .unwrap()
            .with_attribute("config", cfg);
        let c_legacy = legacy.import("m", &d, &src, Platform::Cuda).unwrap();
        let c_modern = modern.import("m", &d, &src, Platform::Cuda).unwrap();
        let d_legacy = format!("{c_legacy:?}");
        let d_modern = format!("{c_modern:?}");
        assert_eq!(
            blake3::hash(d_legacy.as_bytes()),
            blake3::hash(d_modern.as_bytes()),
            "declarative LENSES must emit bit-identical ModelContract"
        );
    }

    #[test]
    fn stage_purity_rejects_constructors_in_forward_and_ops_in_declare() {
        let bad_fwd = r#"
def declare(id, deploy):
    return struct(e = embed(8, 8, dtype.bf16))
def forward(m, inputs):
    _ = linear(8, 8, dtype.bf16)
    output("logits", m.e(inputs.tokens()))
"#;
        let pkg = Package::new("bad_fwd", &[("m.poem", bad_fwd)]).unwrap();
        let err = pkg
            .trace("m", &deploy_bf16(), "m", Platform::Cuda)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("legal only inside `layout`/`declare`"),
            "unexpected error: {err}"
        );

        let bad_decl = r#"
def declare(id, deploy):
    _ = ops.elemwise.fill(None, 1.0)
    return struct()
def forward(m, inputs):
    pass
"#;
        let pkg2 = Package::new("bad_decl", &[("m.poem", bad_decl)]).unwrap();
        let err2 = pkg2
            .trace("m", &deploy_bf16(), "m", Platform::Cuda)
            .unwrap_err()
            .to_string();
        assert!(
            err2.contains("legal only inside `forward`"),
            "unexpected error: {err2}"
        );
    }
}
