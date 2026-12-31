//! A deployment of a package traced and read: its layout evaluated, then the
//! forward it runs recorded into a trace over its states' rows, or the formats
//! of `formats(m)` read into a contract.

use std::cell::RefCell;

use crate::{Dtype, ForwardHybrid, Input, Platform, Precision, StateRows, Trace};
use starlark::eval::Evaluator;
use starlark::values::Value as Star;

use crate::star::forward::{TRAIL, Trail, hold_input};

/// How a deployment cuts a still: into `patch` × `patch` patches, of
/// `frames` frames each (a still's its one as often), in
/// `block` × `block` blocks, its tokens placed by mrope or in sequence, one
/// a block, `row_end` more after each row of blocks and `end` more after the
/// last.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageSpec {
    pub patch: u32,
    pub frames: u32,
    pub block: u32,
    pub mrope: bool,
    pub row_end: u32,
    pub end: u32,
    /// The blocks of the largest still it reads, 0 where it states none.
    pub most: u32,
}

impl ImageSpec {}

/// A deployment as a package's layout reads it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Deploy {
    pub weights: Vec<Precision>,
    pub kv: Dtype,
    pub tp: u32,
    /// The expert-parallel ranks a MoE layer's routed experts spread
    /// over, each holding its own tokens (`-ep{n}` in its name).
    pub ep: u32,
    pub parts: Vec<String>,
    pub drafter: Option<String>,
    /// The YaRN factor the deployment stretches the model's native context
    /// by, past what its package states (`-yarn{factor}` in its name).
    pub yarn: Option<u32>,
    /// The intermediate the forward ends at and reads out in place of its
    /// own result (`-tap.{key}` in its name), for a parity check.
    pub tap: Option<String>,
    /// A miniature's depth and routed expert count where its checkpoint is
    /// cut to others than its package's (`-l{n}`, `-e{n}` in its name).
    pub layers: Option<u32>,
    pub experts: Option<u32>,
}

impl Deploy {}

fn error(e: starlark::Error) -> anyhow::Error {
    let said = e.to_string();
    if said.contains("Object of type `weight` has no attribute") {
        return anyhow::anyhow!(
            "{said}\n(a weight has a value's methods once it is one: `w.cast(dtype.f32).max(0.0)`)"
        );
    }
    anyhow::anyhow!("{said}")
}

/// The trace of the root module `m`, its states `states`: over their rows as
/// the layout alone declares them, then, if it holds any, over the rows the
/// ops reading each lower them to.
pub(crate) fn traced_root<'v, 'e>(
    name: &str,
    states: Vec<crate::star::state::StateDecl>,
    eval: &mut Evaluator<'v, 'e, 'e>,
    m: Star<'v>,
    platform: Platform,
) -> anyhow::Result<Trace> {
    if states.is_empty() {
        return traced(name, StateRows::default(), eval, m, platform);
    }
    let first = crate::star::state::provisional(&states)?;
    let first = traced(name, first, eval, m, platform)?;
    let spec = crate::star::state::lowered(&states, &first)?;
    traced(name, spec, eval, m, platform)
}

/// The trace recorded by invoking the root module `m` over the cache rows
/// `spec` declares.
pub(crate) fn traced<'v, 'e>(
    name: &str,
    spec: StateRows,
    eval: &mut Evaluator<'v, 'e, 'e>,
    m: Star<'v>,
    platform: Platform,
) -> anyhow::Result<Trace> {
    TRAIL.with(|t| *t.borrow_mut() = Trail::default());
    let model = Model {
        spec,
        eval: RefCell::new(eval),
        m,
        failed: RefCell::new(None),
    };
    let traced = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::trace_hybrid(name, &model, platform)
    }));
    TRAIL.with(|t| *t.borrow_mut() = Trail::default());
    if let Some(why) = model.failed.borrow_mut().take() {
        return Err(why);
    }
    traced.map_err(|panic| {
        anyhow::anyhow!(
            "`{name}` does not trace: {}",
            crate::star::forward::panic_message(&*panic)
        )
    })
}

/// A package's forward, as the DSL traces a model.
struct Model<'a, 'v, 'e> {
    spec: StateRows,
    eval: RefCell<&'a mut Evaluator<'v, 'e, 'e>>,
    m: Star<'v>,
    failed: RefCell<Option<anyhow::Error>>,
}

impl ForwardHybrid for Model<'_, '_, '_> {
    fn states(&self) -> StateRows {
        self.spec.clone()
    }

    fn forward(&self, inputs: Input) {
        let _stage = crate::star::module::StageGuard::enter(crate::star::module::Stage::Forward);
        let mut eval = self.eval.borrow_mut();
        let handle = hold_input(inputs);
        let heap = eval.heap();
        let out = eval
            .eval_function(self.m, &[heap.alloc(handle)], &[])
            .map_err(error);
        // The trail's values hold the trace, which finishes once this returns.
        TRAIL.with(|t| {
            let mut t = t.borrow_mut();
            t.values.clear();
            t.inputs.clear();
        });
        if let Err(why) = out {
            // Past the recorder to `traced`, which returns it: no fault of
            // this build's for a panic hook to print.
            *self.failed.borrow_mut() = Some(why);
            std::panic::resume_unwind(Box::new("the forward failed"))
        }
    }
}
