use std::cell::RefCell;
use std::ops::Mul;
use std::rc::Rc;

use poem_ir::{
    CacheRow, Def, Dim, Dtype, Guard, InputAxis, Node, Operands, Operation, Output, Param,
    ParamLayout, Platform, RuntimeInput, Split, Trace, Ty, ValueDecl, ValueId,
};

use crate::declare::{AdapterWeight, Weight};
use crate::fact::Predicate;

const UNCLAIMED: u32 = u32::MAX;

/// An op a model may write: every family but `Fused`, which only the compiler
/// forms from these.
pub trait Primitive: Into<Operation> + sealed::Sealed {}

mod sealed {
    pub trait Sealed {}
}

macro_rules! primitive {
    ($($family:ty),+) => {
        $(
            impl sealed::Sealed for $family {}
            impl Primitive for $family {}
        )+
    };
}

primitive!(
    poem_ir::Attn,
    poem_ir::Linear,
    poem_ir::Sampling,
    poem_ir::Ssm,
    poem_ir::Elemwise,
    poem_ir::Gather,
    poem_ir::Collective,
    poem_ir::Conv
);

/// A value recorded once a trace, by its parts.
type Held = (ValueId, Option<Guard>, Ty);

#[derive(Clone)]
pub struct Recorder {
    inner: Rc<RefCell<Trace>>,

    /// The values recorded once a trace, by what they are: the host plans
    /// every layer's attention reads, the turned input sibling products
    /// share. Held as their parts, so no value outlives the trace through
    /// this.
    once: Rc<RefCell<std::collections::HashMap<String, Held>>>,

    /// True while tracing a fusion pattern template (`poem::pattern`), so
    /// width-derived scalar constants like `1.0 / width` stamp `Attr::ANY_F32`.
    pattern: bool,

    /// The first value each weight, bank and cache is, as far as the values
    /// have been read: they are only ever appended, and only an op's value
    /// is restated, so the first is the first for good.
    firsts: Rc<RefCell<Firsts>>,

    /// The values a program's numbers are (`x - 1.0`'s `1.0`): an op over
    /// a tensor and a number lands at the tensor's dtype, as torch's scalar
    /// operands retype nothing.
    numbers: Rc<RefCell<std::collections::HashSet<ValueId>>>,

    /// The dtype each weight's products compute in (their activations'),
    /// by the weight's name: a weight is read dequantized to one.
    computes: Rc<RefCell<std::collections::HashMap<String, Dtype>>>,

    /// The grid each value's voxel rows were found to lie on
    /// ([`Recorder::grid_under`]).
    grids: Rc<RefCell<std::collections::HashMap<ValueId, Option<ValueId>>>>,

    /// How the values' token rows lie, the fire's order or packed.
    orders: Rc<RefCell<crate::order::Orders>>,

    /// The arm each guest input was first read on, by its id.
    arms: Rc<RefCell<Vec<Guard>>>,

    /// What a package said of each guest input's rows, and every arm it is
    /// read on ([`crate::handed`]).
    said: Rc<RefCell<std::collections::BTreeMap<usize, crate::handed::Stated>>>,
}

/// [`Recorder::firsts`]: the values read so far, and the first of each
/// weight, bank and cache among them.
#[derive(Default)]
struct Firsts {
    read: usize,
    first: std::collections::HashMap<(u8, u32), ValueId>,
}

impl Firsts {
    fn key(def: &Def) -> Option<(u8, u32)> {
        match *def {
            Def::Weight(i) => Some((0, i)),
            Def::Bank(i) => Some((1, i)),
            Def::Cache(i) => Some((2, i)),
            _ => None,
        }
    }

    /// The first of `values` that is `def` (a weight, bank or cache), as
    /// `values.iter().position(..)` finds it.
    fn of(&mut self, values: &[ValueDecl], def: &Def) -> Option<ValueId> {
        for (at, decl) in values.iter().enumerate().skip(self.read) {
            if let Some(key) = Self::key(&decl.def) {
                self.first.entry(key).or_insert(ValueId(at as u32));
            }
        }
        self.read = values.len();
        self.first.get(&Self::key(def)?).copied()
    }
}

/// Whether no lane is on both of the arms `a` and `b`: a switch takes one value
/// on one, and on the other another or any but that.
fn apart(facts: &poem_ir::Facts, a: &Guard, b: &Guard) -> bool {
    let switches: Vec<(Guard, &str, &str)> = (facts.table.iter().enumerate())
        .filter_map(|(bit, fact)| match fact {
            poem_ir::Fact::Switch { name, value } => Some((
                Guard::Fact(u8::try_from(bit).ok()?),
                name.as_str(),
                value.as_str(),
            )),
            _ => None,
        })
        .collect();
    let refuses = |arm: &Guard, name: &str, value: &str| {
        switches.iter().any(|(fact, other, held)| {
            *other == name
                && if *held == value {
                    arm.implies(&!fact.clone())
                } else {
                    arm.implies(fact)
                }
        })
    };
    let parted = |a: &Guard, b: &Guard| {
        (switches.iter()).any(|(fact, name, value)| a.implies(fact) && refuses(b, name, value))
    };
    parted(a, b) || parted(b, a)
}

impl Recorder {
    pub(crate) fn new(name: &str, platform: Platform, caches: Vec<CacheRow>) -> Recorder {
        let drafting = caches
            .iter()
            .map(cache_name)
            .filter(|name| drafts(name))
            .map(str::to_string)
            .collect();
        Recorder {
            inner: Rc::new(RefCell::new(Trace {
                name: name.to_string(),
                platform,
                params: Vec::new(),
                caches,
                values: Vec::new(),
                nodes: Vec::new(),
                drafter: None,
                outputs: Vec::new(),
                facts: poem_ir::Facts::default(),
                inputs: Vec::new(),
                covers: Vec::new(),
                banks: Vec::new(),
                drafting,
                token_rows: Vec::new(),
                patches: None,
                ragged_axes: Vec::new(),
            })),
            once: Rc::default(),
            pattern: false,
            firsts: Rc::default(),
            numbers: Rc::default(),
            computes: Rc::default(),
            grids: Rc::default(),
            orders: Rc::default(),
            arms: Rc::default(),
            said: Rc::default(),
        }
    }

    pub(crate) fn new_pattern() -> Recorder {
        let mut rec = Self::new("pattern", Platform::Cuda, Vec::new());
        rec.pattern = true;
        rec
    }

    /// Notes that a product reads `w` computing in `dtype`. A weight is read
    /// dequantized to one compute dtype, so a product computing in another
    /// than the one before it is refused by the weight's name.
    pub(crate) fn computes_in(&self, w: &Weight, dtype: Dtype) {
        let before = *self
            .computes
            .borrow_mut()
            .entry(w.name.clone())
            .or_insert(dtype);
        assert!(
            before == dtype,
            "`{}` is read by a product computing in {before:?} and by one computing in \
             {dtype:?}; a weight is read at one compute dtype",
            w.name,
        );
    }

    /// Marks `id` a program's number.
    pub(crate) fn mark_number(&self, id: ValueId) {
        self.numbers.borrow_mut().insert(id);
    }

    /// Whether `id` is a program's number ([`Recorder::mark_number`]).
    #[must_use]
    pub(crate) fn is_number(&self, id: ValueId) -> bool {
        self.numbers.borrow().contains(&id)
    }

    #[must_use]
    pub(crate) fn is_pattern(&self) -> bool {
        self.pattern
    }

    /// The value `make` records, recorded the first time `key` is asked for:
    /// a host plan, built once and read by every caller asking for the same one.
    pub(crate) fn once(&self, key: String, make: impl FnOnce() -> Value) -> Value {
        self.shared(key, make)
    }

    /// The value `make` records, recorded the first time `key` is asked for,
    /// where it is: every reader asking for the same one reads it.
    pub(crate) fn shared(&self, key: String, make: impl FnOnce() -> Value) -> Value {
        if let Some((id, over, ty)) = self.once.borrow().get(&key).cloned() {
            return Value {
                rec: self.clone(),
                id,
                over,
                ty,
            };
        }
        let made = make();
        self.once
            .borrow_mut()
            .insert(key, (made.id, made.over.clone(), made.ty.clone()));
        made
    }

    /// The value last carried under `key` ([`Recorder::carry`]), if one is.
    pub(crate) fn carried(&self, key: &str) -> Option<Value> {
        let (id, over, ty) = self.once.borrow().get(key).cloned()?;
        Some(Value {
            rec: self.clone(),
            id,
            over,
            ty,
        })
    }

    /// Carries `value` under `key`, in place of what was: a value each layer
    /// adds to and the next reads.
    pub(crate) fn carry(&self, key: &str, value: &Value) {
        self.once.borrow_mut().insert(
            key.to_string(),
            (value.id, value.over.clone(), value.ty.clone()),
        );
    }

    /// The platform this trace is recorded for.
    #[must_use]
    pub fn platform(&self) -> Platform {
        self.inner.borrow().platform
    }

    pub fn fresh(&self, ty: Ty) -> Value {
        let mut p = self.inner.borrow_mut();
        p.values.push(ValueDecl {
            def: Def::Op(UNCLAIMED),
            ty: ty.clone(),
        });
        let id = ValueId((p.values.len() - 1) as u32);
        drop(p);
        Value {
            rec: self.clone(),
            id,
            over: None,
            ty,
        }
    }

    /// The type of the value `id`.
    pub(crate) fn type_of(&self, id: ValueId) -> Ty {
        self.inner.borrow().values[id.0 as usize].ty.clone()
    }

    pub fn push(&self, op: impl Primitive, ins: &[&Value]) {
        let op = op.into();
        if !matches!(
            op,
            Operation::Elemwise(
                poem_ir::Elemwise::Binary { .. } | poem_ir::Elemwise::Select { .. }
            )
        ) {
            for v in ins {
                v.unwidened(op.name());
            }
        }
        let cond = if joins_arms(&op) {
            join(ins)
        } else {
            let mut cond = Guard::Always;
            for v in ins {
                let c = v.cond();
                assert!(
                    compatible(&cond, &c),
                    "`{}` mixes values from different split arms",
                    op.name(),
                );
                cond = meet(cond, c);
            }
            cond
        };
        let mut outs = Vec::new();
        op.outputs(&mut outs);
        if !self.pattern {
            let trace = self.inner.borrow();
            self.orders.borrow_mut().land(&trace, &op, &outs);
        }
        let mut p = self.inner.borrow_mut();
        let index = p.nodes.len() as u32;
        for id in outs {
            if let Some(decl) = p.values.get_mut(id.0 as usize)
                && decl.def == Def::Op(UNCLAIMED)
            {
                decl.def = Def::Op(index);
            }
        }
        p.nodes.push(Node { op, guard: cond });
    }

    /// The plane `suffix` of `w` (its `.input_scales`, say) as a weight
    /// value of its own, for an op that reads it beside the codes.
    pub fn weight_plane(&self, w: &Weight, suffix: &str) -> ValueId {
        self.weight(w);
        let mut p = self.inner.borrow_mut();
        let name = format!("{}{suffix}", w.name);
        let at = p
            .params
            .iter()
            .position(|q| q.name == name)
            .unwrap_or_else(|| panic!("`{}` stores no `{name}` plane", w.name));
        let def = Def::Weight(at as u32);
        if let Some(seen) = self.firsts.borrow_mut().of(&p.values, &def) {
            return seen;
        }
        let param = &p.params[at];
        let ty = Ty::Tensor {
            shape: param.shape.iter().copied().map(Dim::Const).collect(),
            dtype: param.dtype,
        };
        p.values.push(ValueDecl { def, ty });
        ValueId((p.values.len() - 1) as u32)
    }

    pub fn weight(&self, w: &Weight) -> ValueId {
        let mut p = self.inner.borrow_mut();
        let w = &w.placed(p.platform);
        let mut first = None;
        for plane in w.planes() {
            let name = format!("{}{}", w.name, plane.suffix);
            let shard = restated(&w.shard, &w.shape, &plane.shape, &name);
            let format = (plane.suffix.is_empty() && plane.dtype != w.dtype).then_some(w.dtype);
            let index = intern(
                &mut p,
                name,
                plane.shape,
                shard,
                plane.dtype,
                w.layout,
                format,
            );
            first.get_or_insert(index);
            if drafts(&w.name) {
                let name = p.params[index as usize].name.clone();
                p.drafting.insert(name);
            }
        }
        let first = first.expect("a weight stores at least one plane");
        if let Some(seen) = self.firsts.borrow_mut().of(&p.values, &Def::Weight(first)) {
            return seen;
        }
        p.values.push(ValueDecl {
            def: Def::Weight(first),
            ty: Ty::Tensor {
                shape: w.shape.iter().copied().map(Dim::Const).collect(),
                dtype: w.compute_dtype(),
            },
        });
        ValueId((p.values.len() - 1) as u32)
    }

    /// Intern a declared [`AdapterWeight`] into `Trace::banks` (`BankKind::Adapter`)
    /// and return its `Def::Bank` value id.
    pub fn adapter_bank(&self, w: &AdapterWeight) -> ValueId {
        let mut p = self.inner.borrow_mut();
        let index = match p.banks.iter().position(|b| b.name == w.name) {
            Some(seen) => {
                let b = &p.banks[seen];
                assert!(
                    b.shape == w.shape && b.dtype == w.dtype && b.shard == w.shard,
                    "`{}` is declared twice as an adapter bank with two shapes",
                    w.name,
                );
                seen as u32
            }
            None => {
                // (a bank lies under the path of what it corrects)
                let path = w.name.rsplit_once('.').map_or("", |(path, _)| path);
                if drafts(&w.name) || drafts(path) || drafts(&format!("{path}.w")) {
                    p.drafting.insert(w.name.clone());
                }
                p.banks.push(poem_ir::BankDecl {
                    name: w.name.clone(),
                    kind: poem_ir::BankKind::Adapter,
                    shape: w.shape.clone(),
                    dtype: w.dtype,
                    shard: w.shard.clone(),
                });
                (p.banks.len() - 1) as u32
            }
        };
        if let Some(seen) = self.firsts.borrow_mut().of(&p.values, &Def::Bank(index)) {
            return seen;
        }
        p.values.push(ValueDecl {
            def: Def::Bank(index),
            ty: Ty::Tensor {
                shape: w.shape.iter().copied().map(Dim::Const).collect(),
                dtype: w.dtype,
            },
        });
        ValueId((p.values.len() - 1) as u32)
    }

    /// Each of `anchor`'s rows' adapter, on its guard: its lane's, a token
    /// row's (`RuntimeInput::AdapterRoutes`) or a readout's as the fire states
    /// them, a voxel row's read off its clip's (`RuntimeInput::ClipAdapters`).
    pub(crate) fn adapter_routes_for(&self, anchor: &Value) -> Value {
        if anchor.rows().axis() == Some(poem_ir::RowAxis::Voxels) {
            return self.clip_adapters_for(anchor);
        }
        let routes = self.input(
            RuntimeInput::AdapterRoutes,
            Ty::Tensor {
                shape: vec![Dim::Tokens],
                dtype: Dtype::I32,
            },
        );
        let cond = anchor.cond();
        let refined = if matches!(cond, Guard::Always) {
            routes
        } else {
            routes.refined(cond.clone())
        };
        if matches!(anchor.shape().first(), Some(Dim::Readouts)) {
            let key = format!("adapter_routes.readouts.{cond:?}");
            return self.once(key, || {
                let readout_rows = self.input(
                    RuntimeInput::ReadoutRows,
                    Ty::Tensor {
                        shape: vec![Dim::Readouts],
                        dtype: Dtype::I32,
                    },
                );
                let rr = if matches!(cond, Guard::Always) {
                    readout_rows
                } else {
                    readout_rows.refined(cond)
                };
                crate::ops::gather::gather_rows(&refined, &rr)
            });
        }
        refined
    }

    fn clip_adapters_for(&self, anchor: &Value) -> Value {
        let platform = self.inner.borrow().platform;
        assert!(
            platform == poem_ir::Platform::Metal,
            "an adapter corrects a clip's rows on Metal alone, not on {platform:?}"
        );
        let grid = self.grid_under(anchor.id()).unwrap_or_else(|| {
            panic!("an adapter corrects rows of a clip that lie on no one grid")
        });
        let cond = anchor.cond();
        self.once(format!("clip_adapters.{}.{cond:?}", grid.0), || {
            let of_clips = self.input(
                RuntimeInput::ClipAdapters,
                Ty::Tensor {
                    shape: vec![Dim::Clips],
                    dtype: Dtype::I32,
                },
            );
            let ty = self.inner.borrow().values[grid.0 as usize].ty.clone();
            let grid = Value {
                rec: self.clone(),
                id: grid,
                over: None,
                ty,
            };
            crate::ops::conv::of_clip(&of_clips.refined(cond.clone()), &grid.refined(cond), anchor)
        })
    }

    /// The grid whose boxes the voxel rows of `id` lie on: the clips' own, or
    /// the one the conv they come from lands them on. `None` where the arms
    /// of a merge lie on two.
    fn grid_under(&self, id: ValueId) -> Option<ValueId> {
        if let Some(&seen) = self.grids.borrow().get(&id) {
            return seen;
        }
        let voxels = |of: ValueId| match &self.inner.borrow().values[of.0 as usize].ty {
            Ty::Tensor { shape, .. } => {
                (shape.first().copied()).filter(|dim| dim.axis() == Some(poem_ir::RowAxis::Voxels))
            }
            Ty::Struct(_) => None,
        };
        let def = self.inner.borrow().values[id.0 as usize].def.clone();
        let found = match def {
            Def::Input(_) => Some(
                self.input(
                    RuntimeInput::Grid,
                    Ty::Tensor {
                        shape: vec![Dim::Clips, Dim::Const(4)],
                        dtype: Dtype::I32,
                    },
                )
                .id(),
            ),
            Def::Merge(arms) => {
                let mut grids = arms.iter().map(|(arm, _)| self.grid_under(*arm));
                let first = grids.next().flatten();
                first.filter(|_| grids.all(|grid| grid == first))
            }
            Def::Op(at) => {
                let (laid, mut read) = (None, Vec::new());
                let laid = match &self.inner.borrow().nodes[at as usize].op {
                    poem_ir::Operation::Conv(op) => op.laid_on(),
                    op => {
                        op.inputs(&mut read);
                        laid
                    }
                };
                laid.or_else(|| {
                    // (any other op makes a row of a row)
                    let rows = voxels(id);
                    (read.into_iter())
                        .filter(|&of| voxels(of) == rows)
                        .find_map(|of| self.grid_under(of))
                })
            }
            _ => None,
        };
        self.grids.borrow_mut().insert(id, found);
        found
    }

    /// The voxel rows a grid `id` boxes, as a share of the fire's voxel
    /// input (the input grid's 1/1, a derived grid its source's times its
    /// rule's [`poem_ir::GridRule::row_scale`]), and whether each clip keeps
    /// the input's frames on it. `None` for any other table.
    pub(crate) fn grid_share(&self, id: ValueId) -> Option<((u64, u64), bool)> {
        let t = self.inner.borrow();
        match &t.values.get(id.0 as usize)?.def {
            poem_ir::Def::Input(RuntimeInput::Grid) => Some(((1, 1), true)),
            poem_ir::Def::Merge(arms) => {
                let (first, _) = arms.first()?;
                let share = self.grid_share(*first)?;
                arms.iter()
                    .all(|(v, _)| self.grid_share(*v) == Some(share))
                    .then_some(share)
            }
            poem_ir::Def::Op(n) => match &t.nodes.get(*n as usize)?.op {
                poem_ir::Operation::Conv(poem_ir::Conv::Grid { grid, rule, .. }) => {
                    let (num, den) = rule.row_scale();
                    let ((n, d), frames) = self.grid_share(*grid)?;
                    let keeps = match *rule {
                        poem_ir::GridRule::Conv {
                            k,
                            stride,
                            pad,
                            pad_back,
                            causal_t,
                        } => {
                            let back = if causal_t { 0 } else { pad_back[0] };
                            k[0] == 1 && stride[0] == 1 && pad[0] == 0 && back == 0
                        }
                        poem_ir::GridRule::Upsample { factor, .. } => factor[0] == 1,
                        poem_ir::GridRule::Shuffle { r, trim_t } => r[0] == 1 && trim_t == 0,
                        poem_ir::GridRule::Unshuffle { r } => r[0] == 1,
                        poem_ir::GridRule::AvgDown { factor } => factor[0] == 1,
                    };
                    Some(((n * u64::from(num), d * u64::from(den)), frames && keeps))
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// What grid `id` divides each extent of the fire's voxel grid by: the
    /// input grid's `[1, 1, 1]`, a derived grid its source's times each
    /// rule's stride, where every rule on the way divides any extent its
    /// stride divides exactly (a strided conv that pads so, an unshuffle).
    /// Any other grid, or rule, is refused by name.
    pub(crate) fn grid_divisor(&self, id: ValueId) -> Result<[u32; 3], String> {
        let t = self.inner.borrow();
        match &t.values.get(id.0 as usize).map(|decl| &decl.def) {
            Some(poem_ir::Def::Input(RuntimeInput::Grid)) => Ok([1, 1, 1]),
            Some(poem_ir::Def::Merge(arms)) => {
                let arms: Vec<ValueId> = arms.iter().map(|(v, _)| *v).collect();
                drop(t);
                let first = self.grid_divisor(*arms.first().ok_or("a merge of no grids")?)?;
                for arm in &arms[1..] {
                    if self.grid_divisor(*arm)? != first {
                        return Err("a merge of grids divided apart".to_string());
                    }
                }
                Ok(first)
            }
            Some(poem_ir::Def::Op(n)) => match t.nodes.get(*n as usize).map(|node| &node.op) {
                Some(poem_ir::Operation::Conv(poem_ir::Conv::Grid { grid, rule, .. })) => {
                    let (grid, rule) = (*grid, *rule);
                    let step = match rule {
                        poem_ir::GridRule::Conv {
                            k,
                            stride,
                            pad,
                            pad_back,
                            causal_t,
                        } => {
                            let back = [
                                if causal_t { 0 } else { pad_back[0] },
                                pad_back[1],
                                pad_back[2],
                            ];
                            // `(n + pad + back - k) / s + 1` is `n / s` for every `n`
                            // `s` divides where `0 <= pad + back + s - k < s`.
                            let exact = (0..3).all(|a| {
                                let span =
                                    i64::from(pad[a]) + i64::from(back[a]) + i64::from(stride[a])
                                        - i64::from(k[a]);
                                stride[a] > 0 && (0..i64::from(stride[a])).contains(&span)
                            });
                            exact.then_some(stride)
                        }
                        poem_ir::GridRule::Unshuffle { r } => (!r.contains(&0)).then_some(r),
                        _ => None,
                    };
                    let step = step.ok_or_else(|| {
                        format!("a grid made by {rule:?}, which divides no extent exactly")
                    })?;
                    drop(t);
                    let below = self.grid_divisor(grid)?;
                    Ok([below[0] * step[0], below[1] * step[1], below[2] * step[2]])
                }
                _ => Err(format!("value {} is no grid", id.0)),
            },
            _ => Err(format!("value {} is no grid", id.0)),
        }
    }

    /// Lift a declared weight into a [`Value`] so broadcasting ops (`add`, `mul`,
    /// `select`, ...) can read weight rows `[W]` or scalars `[1]` directly.
    pub fn weight_value(&self, w: &Weight) -> Value {
        let id = self.weight(w);
        let ty = self.inner.borrow().values[id.0 as usize].ty.clone();
        Value {
            rec: self.clone(),
            id,
            over: None,
            ty,
        }
    }

    pub fn cache(&self, name: &str) -> ValueId {
        let mut p = self.inner.borrow_mut();
        let index = p
            .caches
            .iter()
            .position(|row| cache_name(row) == name)
            .unwrap_or_else(|| panic!("`{name}` is not a cache the model declares"))
            as u32;
        if let Some(seen) = self.firsts.borrow_mut().of(&p.values, &Def::Cache(index)) {
            return seen;
        }
        p.values.push(ValueDecl {
            def: Def::Cache(index),
            ty: Ty::Tensor {
                shape: Vec::new(),
                dtype: Dtype::U8,
            },
        });
        ValueId((p.values.len() - 1) as u32)
    }

    /// The rows the model keeps, as its trace declares them.
    pub(crate) fn caches(&self) -> Vec<CacheRow> {
        self.inner.borrow().caches.clone()
    }

    /// The patch token grid `id` cuts its clips by, where it is one.
    pub fn token_patch(&self, id: ValueId) -> Option<[u32; 3]> {
        match self.inner.borrow().values.get(id.0 as usize)?.def {
            Def::Input(RuntimeInput::TokenGrid { p }) => Some(p),
            _ => None,
        }
    }

    /// The patch that cuts the picture `y` is made of, whose lanes bring
    /// `past` rows beyond its patches from here on ([`RowCount::PatchesPlus`]),
    /// and its patches where the picture is of one size.
    ///
    /// [`RowCount::PatchesPlus`]: poem_ir::RowCount::PatchesPlus
    pub(crate) fn picture_past(
        &self,
        y: ValueId,
        past: u32,
    ) -> anyhow::Result<([u32; 3], Option<u32>)> {
        use poem_ir::{Conv, RowCount};
        let (mut cuts, mut pictures) = (
            std::collections::BTreeSet::new(),
            std::collections::BTreeSet::new(),
        );
        let mut p = self.inner.borrow_mut();
        {
            let (mut left, mut seen) = (vec![y], std::collections::BTreeSet::new());
            while let Some(id) = left.pop() {
                if !seen.insert(id.0) {
                    continue;
                }
                match &p.values[id.0 as usize].def {
                    Def::Op(node) => {
                        let op = &p.nodes[*node as usize].op;
                        if let Operation::Conv(Conv::Patchify { tgrid, .. }) = op {
                            cuts.insert(tgrid.0);
                        }
                        op.inputs(&mut left);
                    }
                    Def::Merge(arms) => left.extend(arms.iter().map(|(arm, _)| *arm)),
                    Def::Input(RuntimeInput::Guest {
                        id,
                        axis: InputAxis::Voxel,
                        ..
                    }) => {
                        pictures.insert(*id as usize);
                    }
                    _ => {}
                }
            }
            let (Some(&grid), 1, Some(&input), 1) =
                (cuts.first(), cuts.len(), pictures.first(), pictures.len())
            else {
                anyhow::bail!(
                    "`append` lays rows past the patches of one picture, and these are of {} cut \
                     by {} grids",
                    pictures.len(),
                    cuts.len()
                );
            };
            let Def::Input(RuntimeInput::TokenGrid { p: patch }) = p.values[grid as usize].def
            else {
                anyhow::bail!("`append` lays rows past the patches a token grid cuts");
            };
            let volume: u32 = patch.iter().product();
            let input = &mut p.inputs[input];
            let patches = input.grid.map(|[h, w]| h * w / volume);
            let stated = RowCount::PatchesPlus {
                rows: past,
                patches,
            };
            let silent = match input.grid {
                Some([h, w]) => RowCount::Most(h * w),
                None => RowCount::Unbounded,
            };
            anyhow::ensure!(
                [None, Some(silent), Some(stated)].contains(&input.rows),
                "`append` lays {past} rows past the patches of `{}`, whose rows are stated \
                 otherwise: {:?}",
                input.name,
                input.rows
            );
            input.rows = Some(stated);
            Ok((patch, patches))
        }
    }

    pub fn input(&self, which: RuntimeInput, ty: Ty) -> Value {
        let mut p = self.inner.borrow_mut();
        let id = match p.values.iter().position(|v| v.def == Def::Input(which)) {
            Some(seen) => {
                assert!(
                    p.values[seen].ty == ty,
                    "`{which:?}` is bound twice with two types",
                );
                ValueId(seen as u32)
            }
            None => {
                p.values.push(ValueDecl {
                    def: Def::Input(which),
                    ty: ty.clone(),
                });
                ValueId((p.values.len() - 1) as u32)
            }
        };
        drop(p);
        Value {
            rec: self.clone(),
            id,
            over: None,
            ty,
        }
    }

    /// States a token lane's rows ([`poem_ir::Trace::token_rows`]).
    pub fn token_rows(&self, stated: poem_ir::TokenRows) {
        let mut p = self.inner.borrow_mut();
        if !p.token_rows.contains(&stated) {
            p.token_rows.push(stated);
        }
    }

    /// States the patch rows one fire's pictures carry at most
    /// ([`poem_ir::Trace::patches`]).
    pub fn patches(&self, rows: poem_ir::RowCount) {
        self.inner.borrow_mut().patches = Some(rows);
    }

    /// The guest input `name` as stated: a read stated alike is the same
    /// input, one stated otherwise another, which no reading may read beside it.
    /// So is a clip a request sizes (one stating no `grid`) that arms no lane
    /// is on both of read (`over`; a denoiser and its decode): each is seated,
    /// and bounded, by the passes asked of it.
    pub(crate) fn guest(
        &self,
        stated: poem_ir::GuestInput,
        said: Option<crate::handed::Said>,
        over: &Guard,
        dtype: Dtype,
        axis: InputAxis,
        width: u32,
    ) -> Value {
        let id = {
            let mut p = self.inner.borrow_mut();
            let mut arms = self.arms.borrow_mut();
            let sized = axis == InputAxis::Voxel && stated.grid.is_none();
            let alike = |p: &Trace, id: usize| {
                p.inputs[id] == stated
                    && !(sized && apart(&p.facts, &arms[id], over))
                    && p.values.iter().any(|v| {
                        v.def
                            == Def::Input(RuntimeInput::Guest {
                                id: id as u32,
                                axis,
                                width,
                                dtype,
                            })
                    })
            };
            match (0..p.inputs.len()).find(|&id| alike(&p, id)) {
                Some(id) => id,
                None => {
                    p.inputs.push(stated);
                    arms.push(over.clone());
                    p.inputs.len() - 1
                }
            }
        };
        if let Some(said) = said {
            let mut held = self.said.borrow_mut();
            let held = held.entry(id).or_insert((said, Vec::new()));
            if !held.1.contains(over) {
                held.1.push(over.clone());
            }
        }
        self.input(
            RuntimeInput::Guest {
                id: u32::try_from(id).expect("fewer than 2^32 inputs"),
                axis,
                width,
                dtype,
            },
            Ty::Tensor {
                shape: vec![axis.dim(), Dim::Const(u64::from(width))],
                dtype,
            },
        )
    }

    pub fn block_drafter(&self, facts: poem_ir::BlockDrafter) {
        let mut inner = self.inner.borrow_mut();
        match inner.drafter {
            Some(prior) if prior != facts => {
                panic!("the text states two block drafters: {prior:?} and then {facts:?}")
            }
            _ => inner.drafter = Some(facts),
        }
    }

    pub fn output(&self, name: &str, value: &Value, grid: Option<&Value>) {
        self.output_in_planes(name, value, grid, &[]);
    }

    /// [`Recorder::output`], with how one entry's width factors
    /// ([`poem_ir::Output::planes`]).
    pub fn output_in_planes(
        &self,
        name: &str,
        value: &Value,
        grid: Option<&Value>,
        planes: &[u32],
    ) {
        value.unwidened("output");
        if !self.pattern {
            let trace = self.inner.borrow();
            (self.orders.borrow()).in_place(&trace, &[value.id], &format!("output {name}"));
        }
        self.inner.borrow_mut().outputs.push(Output {
            name: name.to_string(),
            value: value.id,
            grid: grid.map(|grid| grid.id),
            planes: planes.to_vec(),
        });
    }

    pub fn declare_switch(&self, name: &str, values: &[&str]) {
        if let Err(why) = self.inner.borrow_mut().facts.declare(name, values) {
            panic!("{why}");
        }
    }

    /// The guard over the rows `predicate` holds for, its facts given bits
    /// in the order the trace first reads them.
    #[must_use]
    pub fn guard_of(&self, predicate: &Predicate) -> Guard {
        predicate.guard(&mut self.inner.borrow_mut().facts)
    }

    pub fn finish(self) -> Trace {
        // The score row the layers added into, read out by key and by page:
        // the mass summed over the layers, averaged over the query heads.
        if let Some(keys) = self.carried(crate::ops::attn::SCORE_ROW) {
            let pages = crate::ops::attn::score_pages(&keys);
            self.output("attn.scores", &keys, None);
            self.output("attn.scores.pages", &pages, None);
        }
        self.once.borrow_mut().clear();
        crate::handed::follow(&mut self.inner.borrow_mut(), &self.said.borrow(), apart);
        let plan = Rc::try_unwrap(self.inner)
            .unwrap_or_else(|_| panic!("a Value outlived its trace"))
            .into_inner();
        if let Some(why) = unguarded_read(&plan) {
            panic!("`{}` did not trace to a valid plan: {why}", plan.name);
        }
        // An arm read again keeps a column of its own.
        let plan = poem_ir::arms::kept(plan);
        // The readings a program states in any order: each row axis's ops
        // run as one stretch where their dependencies allow.
        let mut plan = poem_ir::units::gather(plan);
        if let Err(faults) = poem_ir::check(&plan) {
            let mut msg = format!("`{}` did not trace to a valid plan:", plan.name);
            for fault in &faults {
                msg.push_str("\n  ");
                msg.push_str(&fault.to_string());
            }
            panic!("{msg}");
        }
        place(&mut plan);
        plan
    }

    pub(crate) fn declare_cache(&self, row: CacheRow) {
        let mut p = self.inner.borrow_mut();
        if drafts(cache_name(&row)) {
            p.drafting.insert(cache_name(&row).to_string());
        }
        p.caches.push(row);
    }

    pub(crate) fn finish_unchecked(self) -> Trace {
        Rc::try_unwrap(self.inner)
            .unwrap_or_else(|_| panic!("a Value outlived its trace"))
            .into_inner()
    }

    /// The writes landing in `id`'s column, each at its node with the node's
    /// guard ([`poem_ir::deps::column_writes`]). What the fire is handed (an
    /// input, a weight) lands before every node, at -1, under no node's
    /// guard.
    fn column_writes(&self, id: ValueId, sink: &mut Vec<(i64, Option<Guard>)>) {
        let trace = self.inner.borrow();
        let mut writes = Vec::new();
        poem_ir::deps::column_writes(&trace, id, &mut writes);
        sink.extend(writes.into_iter().map(|w| match w {
            Some((at, guard)) => (i64::from(at), Some(guard.clone())),
            None => (-1, None),
        }));
    }

    fn guard(&self, id: ValueId) -> Guard {
        let p = self.inner.borrow();
        match &p.values[id.0 as usize].def {
            Def::Op(i) => p
                .nodes
                .get(*i as usize)
                .map(|n| n.guard.clone())
                .unwrap_or(Guard::Always),
            _ => Guard::Always,
        }
    }
}

/// A node reading a buffer a lane may not carry, on rows whose lanes are not
/// known to carry it: only a runtime switch says which lanes carry a mask or adapter routes.
fn unguarded_read(plan: &Trace) -> Option<String> {
    let mut ins = Vec::new();
    for (j, node) in plan.nodes.iter().enumerate() {
        ins.clear();
        node.op.inputs(&mut ins);
        for id in &ins {
            // (The masks are per-lane data, a lane stating none among them:
            // any rows read them.)
            let (builtin, what) = match &plan.values[id.0 as usize].def {
                Def::Input(RuntimeInput::AdapterRoutes | RuntimeInput::ClipAdapters) => {
                    (poem_ir::Builtin::Adapted, "fact.adapter")
                }
                _ => continue,
            };
            if !plan.facts.implies(&node.guard, builtin) {
                return Some(format!(
                    "node {j} ({}) reads {builtin:?} input on rows {what} does not hold \
                     for; branch onto those rows with it first",
                    node.op.name()
                ));
            }
        }
    }
    None
}

fn intern(
    p: &mut Trace,
    name: String,
    shape: Vec<u64>,
    shard: Split,
    dtype: Dtype,
    layout: ParamLayout,
    format: Option<Dtype>,
) -> u32 {
    if let Some(i) = p.params.iter().position(|q| q.name == name) {
        let seen = &p.params[i];
        assert!(
            seen.shape == shape && seen.shard == shard && seen.dtype == dtype,
            "`{name}` is declared twice with two shapes"
        );
        assert!(
            seen.layout == layout,
            "`{name}` is declared twice with two device layouts"
        );
        assert!(
            seen.format == format,
            "`{name}` is declared twice with two formats"
        );
        return i as u32;
    }
    p.params.push(Param {
        name,
        shape,
        shard,
        dtype,
        layout,
        placement: poem_ir::ParamPlacement::Device,
        experts: None,
        format,
    });
    (p.params.len() - 1) as u32
}

/// Each param's placement, as the ops that read it say
/// ([`poem_ir::residency::placement`]): nothing an author declares.
fn place(plan: &mut Trace) {
    let residency = poem_ir::residency::residency(plan);
    let placement = poem_ir::residency::placement(plan, &residency);
    for (param, placement) in plan.params.iter_mut().zip(placement) {
        param.placement = placement;
    }
}

thread_local! {
    /// The dtype the program running computes in: its first stated dtype's
    /// (`compute`), a weight's where it states none.
    pub(crate) static COMPUTE: std::cell::Cell<Option<Dtype>> =
        const { std::cell::Cell::new(None) };
    /// The names of the weights and states the program being traced states
    /// its drafting heads hold alone (`program(..., drafting = ...)`).
    static DRAFTING: RefCell<std::collections::BTreeSet<String>> =
        const { RefCell::new(std::collections::BTreeSet::new()) };
}

/// The drafting heads' weights and states held while a program traces:
/// each param, cache and bank of theirs the trace records is in its
/// `drafting`.
pub(crate) struct Drafting;

impl Drafting {
    pub(crate) fn hold(names: std::collections::BTreeSet<String>) -> Drafting {
        DRAFTING.with(|d| *d.borrow_mut() = names);
        Drafting
    }
}

impl Drop for Drafting {
    fn drop(&mut self) {
        DRAFTING.with(|d| d.borrow_mut().clear());
    }
}

fn drafts(name: &str) -> bool {
    DRAFTING.with(|d| d.borrow().contains(name))
}

pub(crate) fn cache_name(row: &CacheRow) -> &str {
    match row {
        CacheRow::Kv { name, .. } | CacheRow::State { name, .. } => name,
    }
}

#[derive(Clone)]
pub struct Value {
    rec: Recorder,
    id: ValueId,
    over: Option<Guard>,
    ty: Ty,
}

impl Value {
    #[must_use]
    pub fn id(&self) -> ValueId {
        self.id
    }

    #[must_use]
    pub fn rec(&self) -> &Recorder {
        &self.rec
    }

    #[must_use]
    pub fn ty(&self) -> &Ty {
        &self.ty
    }

    #[must_use]
    pub fn rows(&self) -> Dim {
        let Ty::Tensor { shape, .. } = &self.ty else {
            panic!("a struct value has no rows");
        };
        *shape
            .first()
            .unwrap_or_else(|| panic!("a rank-0 value has no rows"))
    }

    #[must_use]
    pub fn width(&self) -> u64 {
        let Ty::Tensor { shape, .. } = &self.ty else {
            panic!("a struct value has no width");
        };
        if shape.len() >= 2 {
            let mut prod = 1u64;
            for dim in &shape[1..] {
                match dim {
                    Dim::Const(n) => {
                        prod = prod
                            .checked_mul(*n)
                            .unwrap_or_else(|| panic!("tensor trailing width overflows u64"));
                    }
                    other => {
                        panic!("a value's trailing axis is {other:?}, not the const a width needs")
                    }
                }
            }
            return prod;
        }
        match shape.last() {
            Some(Dim::Const(n)) => *n,
            Some(dim) => panic!("a value's trailing axis is {dim:?}, not the const a width needs"),
            None => panic!("a rank-0 value has no width"),
        }
    }

    #[must_use]
    pub fn shape(&self) -> &[Dim] {
        let Ty::Tensor { shape, .. } = &self.ty else {
            panic!("a struct value has no shape");
        };
        shape
    }

    /// Trailing static dimensions `shape[1..]` of a rowed Rank-N tensor.
    #[must_use]
    pub fn static_dims(&self) -> Vec<u64> {
        let shape = self.shape();
        if shape.len() < 2 {
            return Vec::new();
        }
        shape[1..]
            .iter()
            .map(|d| match d {
                Dim::Const(n) => *n,
                other => panic!("trailing axis {other:?} is not static"),
            })
            .collect()
    }

    /// Zero-copy view with a new Rank-N static trailing shape `[rows, d1, ..., dk]`,
    /// preserving `ValueId` (0 IR nodes, 0 Arena bytes, 0 kernel launches).
    #[must_use]
    pub fn with_static_dims(&self, dims: &[u64]) -> Value {
        assert!(
            !dims.is_empty(),
            "reshape requires at least one static trailing dimension"
        );
        let new_width = dims
            .iter()
            .try_fold(1u64, |acc, &d| {
                assert!(d > 0, "reshape dimension must be > 0");
                acc.checked_mul(d)
            })
            .expect("reshape dimensions overflow u64");
        assert_eq!(
            new_width,
            self.width(),
            "reshape trailing product {new_width} does not match input row width {}",
            self.width()
        );
        let mut shape = Vec::with_capacity(1 + dims.len());
        shape.push(self.rows());
        shape.extend(dims.iter().copied().map(Dim::Const));
        Value {
            rec: self.rec.clone(),
            id: self.id,
            over: self.over.clone(),
            ty: Ty::Tensor {
                shape,
                dtype: self.dtype(),
            },
        }
    }

    /// These rows as an op beside `width`-wide ones reads them, each column
    /// or the whole row `n` times: the same value, at the width it is read.
    pub(crate) fn widened(&self, n: u32) -> Value {
        if self.rec.is_pattern() {
            return self.clone();
        }
        assert!(n > 0, "a row read no time at all");
        let mut wide = self.clone();
        let Ty::Tensor { shape, dtype } = &self.ty else {
            panic!("a struct value has no width");
        };
        let shape = match shape.as_slice() {
            [Dim::Const(w)] => vec![Dim::Const(w * u64::from(n))],
            [rows, ..] => vec![*rows, Dim::Const(self.width() * u64::from(n))],
            [] => panic!("a rank-0 value has no width"),
        };
        wide.ty = Ty::Tensor {
            shape,
            dtype: *dtype,
        };
        wide
    }

    /// The columns a row of this value is computed with, where it is
    /// [`Self::widened`] to more.
    pub(crate) fn widened_from(&self) -> Option<u64> {
        let count = |ty: &Ty| match ty {
            Ty::Tensor { shape, .. } => shape
                .iter()
                .filter_map(|dim| match dim {
                    Dim::Const(n) => Some(*n),
                    _ => None,
                })
                .product(),
            Ty::Struct(_) => 1u64,
        };
        let held = count(&self.rec.type_of(self.id));
        (count(&self.ty) != held).then_some(held)
    }

    /// Refuses a [`Self::widened`] read by `op`, which reads a row as it is.
    fn unwidened(&self, op: &str) {
        if let Some(held) = self.widened_from() {
            panic!(
                "`{op}` reads a row as it is: `spread` and `tiled` say how an elementwise op \
                 reads {held} columns beside {}",
                self.width()
            );
        }
    }

    #[must_use]
    pub fn dtype(&self) -> Dtype {
        let Ty::Tensor { dtype, .. } = &self.ty else {
            panic!("a struct value has no dtype");
        };
        *dtype
    }

    pub(crate) fn cond(&self) -> Guard {
        match &self.over {
            Some(c) => c.clone(),
            None => self.rec.guard(self.id),
        }
    }

    /// The rows of this value `predicate` holds for.
    #[must_use]
    pub fn on(&self, predicate: Predicate) -> Value {
        self.refined(self.rec.guard_of(&predicate))
    }

    /// This value's rows parted by `cases`: each arm is the rows the first
    /// case to hold for them names, and the last is the rows none holds for.
    #[must_use]
    pub fn partition<const N: usize>(&self, cases: [Predicate; N]) -> ([Value; N], Value) {
        partition(self, &self.rec, cases)
    }

    /// Joins arms computed over disjoint rows into one value over all of
    /// them. [`switch`] is the form a branch takes; this is for arms a
    /// program carries apart over a longer span.
    #[must_use]
    pub fn merge(arms: Vec<Value>) -> Value {
        assert!(arms.len() >= 2, "a merge wants at least two arms");
        for arm in &arms {
            arm.unwidened("merge");
        }
        let writes: Vec<Vec<(i64, Option<Guard>)>> = (arms.iter())
            .map(|a| {
                let mut sink = Vec::new();
                a.rec.column_writes(a.id, &mut sink);
                sink
            })
            .collect();
        let first: Vec<i64> = (writes.iter())
            .map(|w| w.iter().map(|(at, _)| *at).min().unwrap_or(-1))
            .collect();
        let arms: Vec<Value> = (arms.iter().enumerate())
            .map(|(i, arm)| {
                let cond = arm.cond();
                let overwrites = writes[i].iter().any(|(at, guard)| {
                    guard.as_ref().is_some_and(|g| !g.implies(&cond))
                        && (arms.iter().enumerate())
                            .any(|(j, other)| other.id != arm.id && first[j] < *at)
                });
                if overwrites {
                    arm.confined()
                } else {
                    arm.clone()
                }
            })
            .collect();
        let rec = arms[0].rec.clone();
        let ty = arms[0].ty.clone();
        let joined = arms.iter().map(|a| (a.id, a.cond())).collect::<Vec<_>>();
        let cond = joined
            .iter()
            .skip(1)
            .fold(joined[0].1.clone(), |c, (_, a)| Guard::or(c, a.clone()))
            .simplified();
        let arms: Vec<Guard> = joined.iter().map(|(_, c)| c.clone()).collect();
        let shared = Guard::common(&arms);
        let cond = if matches!(shared, Guard::Always) || !shared.equivalent(&cond) {
            cond
        } else {
            shared
        };
        let mut p = rec.inner.borrow_mut();
        p.values.push(ValueDecl {
            def: Def::Merge(joined),
            ty: ty.clone(),
        });
        let id = ValueId((p.values.len() - 1) as u32);
        drop(p);
        Value {
            rec,
            id,
            over: Some(cond),
            ty,
        }
    }

    /// This value as an arm of a merge, copied over its own rows: the merge
    /// lands every arm in one column in place, and the copy writes no row of
    /// another arm where the value, or what it is written in place over,
    /// was computed over rows past its own after another arm held them.
    fn confined(&self) -> Value {
        match &self.ty {
            Ty::Tensor { dtype, .. } => crate::ops::elemwise::cast(self, *dtype),
            _ => self.clone(),
        }
    }

    pub(crate) fn under(&self, cond: Guard) -> Value {
        Value {
            rec: self.rec.clone(),
            id: self.id,
            over: Some(cond),
            ty: self.ty.clone(),
        }
    }

    #[must_use]
    pub fn everywhere(&self) -> Value {
        Value {
            rec: self.rec.clone(),
            id: self.id,
            over: Some(Guard::Always),
            ty: self.ty.clone(),
        }
    }
}

impl Refine for Value {
    fn refined(&self, cond: Guard) -> Value {
        Value {
            rec: self.rec.clone(),
            id: self.id,
            over: Some(Guard::narrow(self.cond(), cond)),
            ty: self.ty.clone(),
        }
    }
}

impl Mul<f32> for Value {
    type Output = Value;

    fn mul(self, rhs: f32) -> Value {
        crate::ops::elemwise::mul_scalar(rhs, &self)
    }
}

pub trait Refine: Sized {
    fn refined(&self, cond: Guard) -> Self;
}

/// Cases taken in order, each holding for the rows it is the first to hold
/// for.
#[derive(Default)]
pub(crate) struct FirstMatch {
    rest: Option<Guard>,
}

impl FirstMatch {
    /// The rows `holds` is the first case to hold for.
    pub(crate) fn case(&mut self, holds: Guard) -> Guard {
        let rest = self.rest.take().unwrap_or(Guard::Always);
        self.rest = Some(Guard::and(rest.clone(), !holds.clone()));
        Guard::and(rest, holds)
    }

    /// The rows no case holds for.
    pub(crate) fn rest(self) -> Guard {
        self.rest.unwrap_or(Guard::Always)
    }
}

pub(crate) fn partition<T: Refine, const N: usize>(
    of: &T,
    rec: &Recorder,
    cases: [Predicate; N],
) -> ([T; N], T) {
    let mut chain = FirstMatch::default();
    let arms = cases.map(|case| of.refined(chain.case(rec.guard_of(&case))));
    (arms, of.refined(chain.rest()))
}

/// What a [`switch`] arm computes: a value, or several, each joined across
/// the arms.
pub trait Arm: Sized {
    fn join(arms: Vec<Self>) -> Self;
}

impl Arm for Value {
    fn join(mut arms: Vec<Value>) -> Value {
        if arms.len() == 1 {
            return arms.remove(0);
        }
        Value::merge(arms)
    }
}

impl Arm for (Value, Value) {
    fn join(arms: Vec<(Value, Value)>) -> (Value, Value) {
        let (a, b) = arms.into_iter().unzip();
        (Value::join(a), Value::join(b))
    }
}

impl Arm for (Value, Value, Value) {
    fn join(arms: Vec<(Value, Value, Value)>) -> (Value, Value, Value) {
        let (mut a, mut b, mut c) = (Vec::new(), Vec::new(), Vec::new());
        for (x, y, z) in arms {
            a.push(x);
            b.push(y);
            c.push(z);
        }
        (Value::join(a), Value::join(b), Value::join(c))
    }
}

/// Branches the rows of `x`: each case computes over the rows it is the
/// first to hold for, and the arms are joined into one result over all of
/// them.
pub fn switch<T: Arm>(x: &Value) -> Switch<'_, T> {
    Switch {
        x,
        chain: FirstMatch::default(),
        arms: Vec::new(),
    }
}

#[must_use = "a switch computes nothing until it is ended"]
pub struct Switch<'a, T> {
    x: &'a Value,
    chain: FirstMatch,
    arms: Vec<T>,
}

impl<T: Arm> Switch<'_, T> {
    /// The rows `predicate` is the first case to hold for.
    pub fn case(mut self, predicate: Predicate, arm: impl FnOnce(&Value) -> T) -> Self {
        let rows = self
            .x
            .refined(self.chain.case(self.x.rec.guard_of(&predicate)));
        self.arms.push(arm(&rows));
        self
    }

    /// The rows no case holds for, and the joined result.
    pub fn otherwise(mut self, arm: impl FnOnce(&Value) -> T) -> T {
        let rows = self.x.refined(self.chain.rest());
        self.arms.push(arm(&rows));
        T::join(self.arms)
    }

    /// The joined result, rows no case holds for computing nothing.
    pub fn end(self) -> T {
        T::join(self.arms)
    }
}

fn restated(shard: &Split, logical: &[u64], plane: &[u64], name: &str) -> Split {
    restate(shard, logical, plane).unwrap_or_else(|why| panic!("`{name}`: {why}"))
}

/// The cut `shard` of a weight `logical` wide states of one of its planes,
/// stored `plane` wide: the same axis, its segments in the plane's blocks.
pub fn restate(shard: &Split, logical: &[u64], plane: &[u64]) -> Result<Split, String> {
    let Split::Cut {
        axis,
        segments,
        heads,
    } = shard
    else {
        return Ok(shard.clone());
    };
    let at = *axis as usize;
    let whole = *logical
        .get(at)
        .ok_or_else(|| format!("a cut names axis {at} of {logical:?}"))?;
    // A plane that stops short of the cut axis (an nvfp4 bank's per-row
    // and per-expert scales under a cut of its contracted axis) is held
    // whole by every rank.
    let Some(&stored) = plane.get(at) else {
        return Ok(Split::Replicated);
    };
    // An axis before the cut is stored verbatim, or (a block-fp8
    // projection's block exponents) one a 128- or 32-wide block.
    if !logical[..at]
        .iter()
        .zip(&plane[..at])
        .all(|(l, p)| p == l || *p == l.div_ceil(128) || *p == l.div_ceil(32))
    {
        return Err(format!(
            "the axes before its cut, {:?}, are stored {:?}",
            &logical[..at],
            &plane[..at],
        ));
    }
    if stored == 0 || !whole.is_multiple_of(stored) {
        return Err(format!(
            "axis {at} is {whole} logically and {stored} as stored"
        ));
    }
    let block = whole / stored;
    let segments = segments
        .iter()
        .map(|s| {
            if s.is_multiple_of(block) {
                Ok(s / block)
            } else {
                Err(format!(
                    "a segment of {s} is not a whole number of {block}-wide blocks"
                ))
            }
        })
        .collect::<Result<_, _>>()?;
    Ok(Split::Cut {
        axis: *axis,
        segments,
        heads: heads.clone(),
    })
}

/// Whether two values' rows are one set of rows, written alike or not.
fn compatible(a: &Guard, b: &Guard) -> bool {
    matches!(a, Guard::Always) || matches!(b, Guard::Always) || a == b || a.equivalent(b)
}

fn joins_arms(op: &Operation) -> bool {
    matches!(op, Operation::Attn(poem_ir::Attn::Ragged { .. }))
}

fn join(ins: &[&Value]) -> Guard {
    let mut distinct: Vec<Guard> = Vec::new();
    for c in ins.iter().map(|v| v.cond()) {
        if !matches!(c, Guard::Always) && !distinct.contains(&c) {
            distinct.push(c);
        }
    }
    let Some((first, rest)) = distinct.split_first() else {
        return Guard::Always;
    };
    let joined = rest
        .iter()
        .fold(first.clone(), |a, b| Guard::or(a, b.clone()))
        .simplified();
    let shared = Guard::common(&distinct);
    if matches!(shared, Guard::Always) || !shared.equivalent(&joined) {
        joined
    } else {
        shared
    }
}

fn meet(a: Guard, b: Guard) -> Guard {
    match (a, b) {
        (Guard::Always, x) | (x, Guard::Always) => x,
        (a, _) => a,
    }
}

#[cfg(test)]
mod formats {
    use super::*;

    /// A weight's codes state the format it is declared at, whichever raw
    /// dtype the plane itself is, down to a single block of it and over rows
    /// that are no whole number of blocks; its other planes state none.
    #[test]
    fn a_weight_s_codes_state_the_format_it_is_declared_at() {
        let mut split = 0;
        for dtype in Dtype::ALL {
            // Served, and not a representation a model text declares.
            if dtype == Dtype::E4m3row || crate::compute_dtype(dtype).is_none() {
                continue;
            }
            for shape in [
                vec![1, 256],
                vec![128, 256],
                vec![200, 256],
                vec![2, 256, 256],
            ] {
                // Blocks whose factors span rows of one projection.
                if shape.len() > 2
                    && matches!(dtype, Dtype::Fp8b128 | Dtype::Fp8b32 | Dtype::U4g64tiled)
                {
                    continue;
                }
                let p = Recorder::new("formats", Platform::Cuda, Vec::new());
                p.weight(&Weight::sym("w", shape.clone(), dtype));
                let trace = p.inner.borrow();
                let placed = Platform::Cuda.placement(dtype);
                assert_eq!(
                    trace.params[0].weight_format(),
                    placed,
                    "{dtype:?} {shape:?}"
                );
                split += usize::from(trace.params[0].format.is_some());
                for plane in &trace.params[1..] {
                    assert_eq!(plane.format, None, "{dtype:?} {shape:?}: `{}`", plane.name);
                }
            }
        }
        assert!(split > 0, "no format's codes are of another dtype");
    }
}
