//! The rows a state keeps, as a forward adds to them and reads them back:
//! `k, v = s.kv.append(k, v)`, then an attention over `k` and `v`. Where a
//! row lands is the engine's; no op but an attention takes what is kept.

use std::fmt;

use allocative::Allocative;
use starlark::any::ProvidesStaticType;
use starlark::environment::{Methods, MethodsBuilder};
use starlark::starlark_simple_value;
use starlark::values::{Heap, NoSerialize, StarlarkValue, Value as Star, ValueLike};
use starlark_derive::{starlark_module, starlark_value};

use crate::ops::rows::Kept;
use crate::star::bind::{Arg, spelled::Value};
use crate::star::forward::{dsl, root_input};
use crate::star::state::{StateDecl, StateValue};

/// One plane of a state's kept rows: its keys, or its values.
#[derive(Debug, Clone, Copy, ProvidesStaticType, NoSerialize, Allocative)]
pub struct KeptHandle(#[allocative(skip)] pub(crate) Kept);

starlark_simple_value!(KeptHandle);

impl fmt::Display for KeptHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "kept#{}", self.0.cache.0)
    }
}

#[starlark_value(type = "kept rows")]
impl<'v> StarlarkValue<'v> for KeptHandle {}

impl<'v> Arg<'v> for Kept {
    fn arg(v: Option<Star<'v>>) -> anyhow::Result<Self> {
        v.and_then(|v| v.downcast_ref::<KeptHandle>())
            .map(|kept| kept.0)
            .ok_or_else(|| anyhow::anyhow!("is no state's kept rows"))
    }
}

pub(crate) fn methods() -> Option<&'static Methods> {
    Some(STATE_METHODS_STATICS.methods())
}

/// The kept planes of `widths`, as the forward takes them.
fn planes<'v>(cache: poem_ir::ValueId, widths: &[u64], heap: Heap<'v>) -> Star<'v> {
    let plane = |&width: &u64| heap.alloc(KeptHandle(Kept { cache, width }));
    match widths {
        [one] => plane(one),
        many => heap.alloc(starlark::values::tuple::AllocTuple(
            many.iter().map(plane).collect::<Vec<_>>(),
        )),
    }
}

/// `s`, where it keeps a row a token.
fn per_token(s: &StateDecl) -> anyhow::Result<()> {
    anyhow::ensure!(
        s.per_token.is_some(),
        "`{}` keeps one slab a sequence, not a row a token: an op takes it as it is",
        s.name
    );
    Ok(())
}

#[starlark_module]
fn state_methods(builder: &mut MethodsBuilder) {
    /// Keeps these rows after those the sequence has, and gives the rows it
    /// then keeps, a plane for each given: `k, v = s.kv.append(k, v)`, or a
    /// state of keys alone, `k = s.keys.append(k)`.
    fn append<'v>(
        this: &StateValue,
        #[starlark(require = pos)] k: Star<'v>,
        #[starlark(require = pos)] v: Option<Star<'v>>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Star<'v>> {
        per_token(&this.0)?;
        let k = Value::arg(Some(k))?;
        let v = Option::<Value>::arg(v)?;
        let (input, name) = (root_input()?, &this.0.name);
        let cache = dsl("append", || {
            let cache = input.kv(name);
            let (page, offset) = (input.write_page(name), input.write_offset(name));
            crate::ops::attn::kv_append(&k, v.as_ref(), cache, &page, &offset);
            cache
        })?;
        let widths: Vec<u64> = [Some(&k), v.as_ref()]
            .into_iter()
            .flatten()
            .map(Value::width)
            .collect();
        Ok(planes(cache, &widths, heap))
    }

    /// The rows the sequence keeps here, none added: a layer reading what
    /// another wrote.
    fn rows<'v>(this: &StateValue, heap: Heap<'v>) -> anyhow::Result<Star<'v>> {
        per_token(&this.0)?;
        let input = root_input()?;
        let cache = dsl("rows", || input.kv(&this.0.name))?;
        Ok(planes(cache, &this.0.planes, heap))
    }
}
