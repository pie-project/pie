//! A correction method: a `.poem` that says what an adapter holds beside a
//! matrix, `banks(in_dim, out_dim, rank)`, and what it makes of the matrix'
//! answer, `forward(s, x, y)`, on the rows whose lane carries one. The host
//! lays its banks where a deployment asks (each `linear` of a path, or each
//! expert of an `expert_bank`), hands it those rows and merges what it
//! returns with the others.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::LazyLock;

use allocative::Allocative;
use starlark::any::ProvidesStaticType;
use starlark::environment::{FrozenModule, Module};
use starlark::eval::{Arguments, Evaluator};
use starlark::starlark_simple_value;
use starlark::values::structs::{AllocStruct, StructRef};
use starlark::values::{NoSerialize, StarlarkValue, Value as Star, ValueLike};
use starlark_derive::starlark_value;

use crate::star::forward::{ValueHandle, dsl, held, hold};
use crate::star::module::{Stage, StageGuard, require_forward};
use crate::star::package::Evaluated;
use crate::star::source::Source;
use crate::star::values::AdapterWeightValue;
use crate::{AdapterWeight, Value};

thread_local! {
    /// The methods the deployment's adapters correct by, each by the path of
    /// what it corrects; one not named is LoRA.
    pub(crate) static METHODS: std::cell::RefCell<BTreeMap<String, Method>> =
        const { std::cell::RefCell::new(BTreeMap::new()) };
    /// While set, a method states its banks.
    pub(crate) static STATING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The folder of the methods that ship, under the library.
const SHIPPED: &str = "lib/adapters";

#[derive(Clone)]
pub struct Method {
    name: String,
    /// Of its text and what it loads.
    digest: [u8; 32],
    module: FrozenModule,
    /// Whether it corrects a `linear` without a bias alone (`UNBIASED`).
    unbiased: bool,
}

impl PartialEq for Method {
    fn eq(&self, other: &Method) -> bool {
        self.digest == other.digest
    }
}

impl Eq for Method {}

impl fmt::Debug for Method {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.name)
    }
}

impl Method {
    /// LoRA's: the method of an adapter that names none.
    pub fn lora() -> &'static Method {
        static LORA: LazyLock<Method> = LazyLock::new(|| {
            let text = include_str!("../../../../models/lib/adapters/lora.poem");
            let source = Source::files([("lib/adapters/lora.poem", text)]).expect("one file");
            Method::of(&source, "lora.poem").unwrap_or_else(|why| panic!("{why:#}"))
        });
        &LORA
    }

    /// The method `file` names: one that ships (`"ia3.poem"`), under the
    /// models at `models`, or a path (`"./mine.poem"`), whose file loads its
    /// neighbours (`"./parts.poem"`) and the library (`"//lib/elemwise.poem"`).
    pub fn open(models: &Path, file: &str) -> anyhow::Result<Method> {
        if !file.contains('/') {
            return Method::of(&Source::dir(models), file);
        }
        let path = Path::new(file);
        let name = path.file_name().and_then(|name| name.to_str());
        let name = name.ok_or_else(|| anyhow::anyhow!("`{file}` names no file"))?;
        let mut files: BTreeMap<String, String> = (Source::dir(models).poems()?.into_iter())
            .filter(|(key, _)| key.starts_with("lib/"))
            .collect();
        let dir = (path.parent()).filter(|dir| !dir.as_os_str().is_empty());
        let dir = dir.unwrap_or(Path::new("."));
        let read = |why: std::io::Error| anyhow::anyhow!("`{file}`: {why}");
        for entry in std::fs::read_dir(dir).map_err(read)? {
            let at = entry.map_err(read)?.path();
            let Some(own) = at.file_name().and_then(|own| own.to_str()) else {
                continue;
            };
            if own.ends_with(".poem") && at.is_file() {
                let text = std::fs::read_to_string(&at).map_err(read)?;
                files.insert(format!("{SHIPPED}/{own}"), text);
            }
        }
        anyhow::ensure!(
            files.contains_key(&format!("{SHIPPED}/{name}")),
            "there is no `{file}`"
        );
        Method::of(&Source::files(files)?, name)
    }

    /// The method at `lib/adapters/<name>` of `source`.
    pub fn of(source: &Source, name: &str) -> anyhow::Result<Method> {
        let key = source.resolve(None, &format!("{SHIPPED}/{name}"))?;
        let mut files = Evaluated::default();
        files.freeze("", &key, source, Stage::Declare, &mut Vec::new())?;
        let mut hasher = blake3::Hasher::new();
        for file in &files.order {
            let text = source.read(file)?;
            hasher.update(&(text.len() as u64).to_le_bytes());
            hasher.update(text.as_bytes());
        }
        let module = files.modules[&key].clone();
        for (function, takes) in [("banks", "in_dim, out_dim, rank"), ("forward", "s, x, y")] {
            anyhow::ensure!(
                (module.get_option(function)).is_ok_and(|bound| bound.is_some()),
                "`{name}` is no correction method: it defines no `{function}({takes})`"
            );
        }
        let unbiased = (module.get_option("UNBIASED").ok().flatten())
            .is_some_and(|stated| stated.value().unpack_bool() == Some(true));
        Ok(Method {
            name: name.to_string(),
            digest: hasher.finalize().into(),
            module,
            unbiased,
        })
    }

    /// Its file's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// What it is, by content.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// Whether it corrects no `linear` that has a bias.
    #[must_use]
    pub fn unbiased(&self) -> bool {
        self.unbiased
    }

    /// The banks an adapter of `rank` holds beside a matrix of `[out_dim,
    /// in_dim]`, each its name and shape.
    pub fn banks(
        &self,
        [out_dim, in_dim]: [u64; 2],
        rank: u32,
    ) -> anyhow::Result<Vec<(String, Vec<u64>)>> {
        let said = |why: String| anyhow::anyhow!("`{}`: {why}", self.name);
        let function = self.module.get("banks").map_err(|e| said(format!("{e}")))?;
        STATING.set(true);
        let _stage = StageGuard::enter(Stage::Declare);
        let banks = Module::with_temp_heap(|module| {
            let heap = module.heap();
            let mut eval = Evaluator::new(&module);
            let function = heap.access_owned_frozen_value(&function);
            let asked = [heap.alloc(in_dim), heap.alloc(out_dim), heap.alloc(rank)];
            let stated = (eval.eval_function(function, &asked, &[]))
                .map_err(|e| said(format!("`banks({in_dim}, {out_dim}, {rank})`: {e}")))?;
            let fields = StructRef::from_value(stated).ok_or_else(|| {
                said(format!(
                    "`banks` returns {}, and it states a struct of `adapter_weight`s",
                    stated.get_type()
                ))
            })?;
            (fields.iter())
                .map(|(bank, held)| {
                    let bank = bank.as_str().to_string();
                    let held = held
                        .downcast_ref::<AdapterWeightValue>()
                        .ok_or_else(|| said(format!("its `{bank}` is no `adapter_weight`")))?;
                    Ok((bank, held.0.shape.clone()))
                })
                .collect::<anyhow::Result<Vec<_>>>()
        });
        STATING.set(false);
        let banks = banks?;
        anyhow::ensure!(!banks.is_empty(), "`{}`: it keeps no bank", self.name);
        Ok(banks)
    }

    /// Its banks at `path`, beside a matrix of `[out_dim, in_dim]` or, where
    /// `experts` are given, beside each of theirs: a page an expert.
    pub(crate) fn laid(
        &self,
        path: &str,
        shape: [u64; 2],
        experts: Option<u64>,
        rank: u32,
    ) -> anyhow::Result<Vec<(String, AdapterWeight)>> {
        let dtype = crate::star::layout::own_dtype("an adapter's bank")?;
        let banks = self.banks(shape, rank)?.into_iter().map(|(name, own)| {
            let shape = match (experts, &own[..]) {
                (None, _) => own,
                (Some(experts), &[width]) => vec![experts, 1, width],
                (Some(experts), _) => std::iter::once(experts).chain(own).collect(),
            };
            let bank = AdapterWeight::sym(format!("{path}.{name}"), shape, dtype);
            (name, bank)
        });
        Ok(banks.collect())
    }

    /// The answer `y` of `x`, corrected by `banks` on the rows whose lane
    /// carries an adapter.
    pub(crate) fn correct(
        &self,
        banks: &[(String, AdapterWeight)],
        x: &Value,
        y: &Value,
    ) -> anyhow::Result<Value> {
        let said = |why: String| anyhow::anyhow!("`{}`: {why}", self.name);
        let function = (self.module.get("forward")).map_err(|e| said(format!("{e}")))?;
        let carries = crate::fact::has(crate::fact::Adapter);
        let own = y.on(carries.clone());
        let corrected = Module::with_temp_heap(|module| {
            let heap = module.heap();
            let mut eval = Evaluator::new(&module);
            let function = heap.access_owned_frozen_value(&function);
            let state = heap
                .alloc(AllocStruct((banks.iter()).map(|(name, bank)| {
                    (name.as_str(), AdapterWeightValue(bank.clone()))
                })));
            let rows = |v: Value| heap.alloc(hold(v));
            let given = [state, rows(x.on(carries.clone())), rows(own.clone())];
            let made = (eval.eval_function(function, &given, &[]))
                .map_err(|e| said(format!("`forward`: {e}")))?;
            made.downcast_ref::<ValueHandle>().copied().ok_or_else(|| {
                said(format!(
                    "`forward` returns {}, and it answers for `y`",
                    made.get_type()
                ))
            })
        })?;
        let corrected = held(corrected);
        anyhow::ensure!(
            corrected.ty() == own.ty(),
            "`{}`: `forward` returns {:?} where the answer it corrects is {:?}",
            self.name,
            corrected.ty(),
            own.ty()
        );
        dsl("an adapter's rows", || {
            Value::merge(vec![corrected, y.on(!carries)])
        })
    }
}

/// The method the deployment's adapters correct `path` by, and its rank
/// there; none where they leave it alone.
pub(crate) fn asked_at(path: &str) -> Option<(Method, u32)> {
    let rank = crate::star::layout::ADAPTED.with(|a| a.borrow().get(path).copied())?;
    let method = METHODS.with(|m| m.borrow().get(path).cloned());
    Some((method.unwrap_or_else(|| Method::lora().clone()), rank))
}

/// A `linear`'s forward under a method.
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub(crate) struct Corrected {
    #[allocative(skip)]
    pub(crate) method: Method,
    #[allocative(skip)]
    pub(crate) banks: Vec<(String, AdapterWeight)>,
}

starlark_simple_value!(Corrected);

impl fmt::Display for Corrected {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<linear forward under {}>", self.method.name)
    }
}

#[starlark_value(type = "corrected_forward")]
impl<'v> StarlarkValue<'v> for Corrected {
    fn invoke(
        &self,
        _me: Star<'v>,
        args: &Arguments<'v, '_>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> starlark::Result<Star<'v>> {
        let heap = eval.heap();
        let refuse = |why: String| starlark::Error::new_other(anyhow::anyhow!(why));
        require_forward("linear").map_err(starlark::Error::new_other)?;
        let given: Vec<Star<'v>> = args.positions(heap)?.collect();
        let &[state, x] = &given[..] else {
            return Err(refuse(format!(
                "linear module expects 1 argument (x), got {}",
                given.len().saturating_sub(1)
            )));
        };
        let base = (state.get_attr("base", heap)?).expect("laid by `adapted`");
        let y = eval.eval_function(base, &[x], &[])?;
        let value = |v: Star<'v>| {
            v.downcast_ref::<ValueHandle>().copied().ok_or_else(|| {
                refuse(format!(
                    "linear module expects a tensor Value, not {}",
                    v.get_type()
                ))
            })
        };
        let (x, y) = (held(value(x)?), held(value(y)?));
        let corrected =
            (self.method.correct(&self.banks, &x, &y)).map_err(starlark::Error::new_other)?;
        Ok(heap.alloc(hold(corrected)))
    }
}
