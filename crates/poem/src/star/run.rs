//! A deployment of a package traced and read: its layout evaluated, then the
//! forward it runs recorded into a trace over its states' rows, or the formats
//! of `formats(m)` read into a contract.

use std::cell::RefCell;

use checkpoint::contract::ModelContract;

use crate::{Dtype, ForwardHybrid, Input, Platform, Precision, StateRows, Trace};
use starlark::environment::Module;
use starlark::eval::Evaluator;
use starlark::values::ValueLike;
use starlark::values::structs::AllocStruct;
use starlark::values::{Heap, Value as Star};

use crate::star::forward::{TRAIL, Trail, hold_input};
use crate::star::package::Package;
use crate::star::values::{DtypeValue, alloc_precision};

/// How a deployment cuts a still: into `patch` × `patch` patches in
/// `block` × `block` blocks, its tokens placed by mrope or in sequence, one
/// a block, `row_end` more after each row of blocks and `end` more after the
/// last.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageSpec {
    pub patch: u32,
    pub block: u32,
    pub mrope: bool,
    pub row_end: u32,
    pub end: u32,
}

impl ImageSpec {
    fn of<'v>(image: Star<'v>, heap: Heap<'v>) -> anyhow::Result<ImageSpec> {
        let field = |name: &str| -> anyhow::Result<Star<'v>> {
            image
                .get_attr(name, heap)
                .map_err(error)?
                .ok_or_else(|| anyhow::anyhow!("the image front end states no `{name}`"))
        };
        let int = |name: &str| -> anyhow::Result<u32> {
            field(name)?
                .unpack_i32()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| anyhow::anyhow!("`{name}` is a count"))
        };
        Ok(ImageSpec {
            patch: int("patch")?,
            block: int("block")?,
            mrope: field("mrope")?.to_bool(),
            // A package states neither: its stills are their blocks.
            row_end: 0,
            end: 0,
        })
    }
}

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

impl Deploy {
    fn alloc<'v>(&self, heap: Heap<'v>) -> Star<'v> {
        let weights: Vec<Star<'v>> = self
            .weights
            .iter()
            .map(|stated| alloc_precision(heap, *stated))
            .collect();
        heap.alloc(AllocStruct([
            ("weights", heap.alloc(weights)),
            ("kv", heap.alloc(DtypeValue(self.kv))),
            ("tp", heap.alloc(self.tp)),
            ("ep", heap.alloc(self.ep)),
            ("parts", heap.alloc(self.parts.clone())),
            (
                "drafter",
                match &self.drafter {
                    Some(d) => heap.alloc(d.as_str()),
                    None => Star::new_none(),
                },
            ),
            (
                "yarn",
                match self.yarn {
                    Some(factor) => heap.alloc(factor),
                    None => Star::new_none(),
                },
            ),
            (
                "tap",
                match &self.tap {
                    Some(key) => heap.alloc(key.as_str()),
                    None => Star::new_none(),
                },
            ),
            (
                "layers",
                self.layers.map_or(Star::new_none(), |n| heap.alloc(n)),
            ),
            (
                "experts",
                self.experts.map_or(Star::new_none(), |n| heap.alloc(n)),
            ),
        ]))
    }
}

fn error(e: starlark::Error) -> anyhow::Error {
    anyhow::anyhow!("{e}")
}

impl Package {
    /// The spec config `c` for `id`, if declared via `SPECS = [spec(...)]`,
    /// after verifying the spec admits `deploy` (its parts, drafter, taps,
    /// rank split, and weight precisions).
    fn spec_arg<'v>(&self, id: &str, deploy: &Deploy, heap: Heap<'v>) -> anyhow::Result<Star<'v>> {
        if let Some(spec) = self.manifest().model(id)
            && let Some(cfg) = &spec.spec_config
        {
            spec.admits(deploy)?;
            return Ok(heap.access_owned_frozen_value(cfg));
        }
        anyhow::bail!(
            "`{}` defines `model(c, deploy)` but `SPECS` contains no spec for `{id}`",
            self.name()
        )
    }

    /// The layout `id`'s deployment `deploy` takes, evaluated in `eval`.
    fn layout<'v>(
        &self,
        id: &str,
        deploy: &Deploy,
        module: &Module<'v>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Star<'v>> {
        let heap = module.heap();
        let model_fn = self.required("model")?;
        let c = self.spec_arg(id, deploy, heap)?;
        let layout = heap.access_owned_frozen_value(&model_fn);
        let compute = deploy
            .weights
            .first()
            .and_then(|stated| crate::compute_dtype(stated.dtype));
        let _stage = crate::star::module::StageGuard::enter(crate::star::module::Stage::Declare);
        let before = crate::star::layout::COMPUTE.with(|c| c.replace(compute));
        let kv_before = crate::star::layout::KV.with(|c| c.replace(Some(deploy.kv)));
        let m = eval.eval_function(layout, &[c, deploy.alloc(heap)], &[]);
        let res = m
            .map_err(error)
            .and_then(|m| {
                if crate::star::module::Module::from_value(m).is_none() {
                    anyhow::bail!(
                        "`{}`: `model(c, deploy)` must return `module(s, forward)`, not {}",
                        self.name(),
                        m.get_type()
                    );
                }
                crate::star::paths::named(heap, m)
            })
            .map(|m| {
                let root = crate::star::module::Module::from_value(m)
                    .expect("`paths::named` preserves `Module`");
                heap.alloc(crate::star::module::Module {
                    state: root.state,
                    forward: root.forward,
                    spec: c,
                    primary: root.primary,
                })
            });
        crate::star::layout::COMPUTE.with(|c| c.set(before));
        crate::star::layout::KV.with(|c| c.set(kv_before));
        res
    }

    /// What `id`'s deployment `deploy` states of itself as a generative
    /// model, if its package states it (`generative(m)`).
    pub fn generative(
        &self,
        id: &str,
        deploy: &Deploy,
    ) -> anyhow::Result<Option<crate::generative::Generative>> {
        self.stated(
            id,
            deploy,
            "generative",
            crate::star::generative::generative_of,
        )
    }

    fn stated<T>(
        &self,
        id: &str,
        deploy: &Deploy,
        function: &str,
        of: fn(Star<'_>) -> anyhow::Result<T>,
    ) -> anyhow::Result<Option<T>> {
        let Some(stating) = self.entry(function)? else {
            return Ok(None);
        };
        Module::with_temp_heap(|module| {
            let mut eval = Evaluator::new(&module);
            let m = self.layout(id, deploy, &module, &mut eval)?;
            let stating = module.heap().access_owned_frozen_value(&stating);
            let stated = eval.eval_function(stating, &[m], &[]).map_err(error)?;
            if stated.is_none() {
                return Ok(None);
            }
            of(stated).map(Some)
        })
    }

    /// How `id`'s deployment `deploy` reads a still, if its package
    /// states a `media(id, deploy)` with an `image`.
    pub fn image(&self, id: &str, deploy: &Deploy) -> anyhow::Result<Option<ImageSpec>> {
        self.with_image(id, deploy, |_, heap, image| ImageSpec::of(image, heap))
    }

    /// The tokens `id`'s deployment `deploy` spelled a still between and
    /// filled it with, `[prefix, placeholder, suffix]` (each empty for none),
    /// where it reads stills. The host reads none of them: a driver spells a
    /// still, and these are its package's record of what it spelled.
    pub fn markers(&self, id: &str, deploy: &Deploy) -> anyhow::Result<Option<[String; 3]>> {
        self.with_image(id, deploy, |_, heap, image| {
            let text = |name: &str| -> anyhow::Result<String> {
                image
                    .get_attr(name, heap)
                    .map_err(error)?
                    .and_then(|v| v.unpack_str().map(str::to_string))
                    .ok_or_else(|| anyhow::anyhow!("the image front end states no `{name}` text"))
            };
            Ok([text("prefix")?, text("placeholder")?, text("suffix")?])
        })
    }

    /// The size a `h` × `w` still is framed to before `id`'s deployment
    /// `deploy` reads it, under `budget` (`still` or `video`), as its package
    /// frames it. The host frames none: a driver lays a still out, and this
    /// is its package's record of how.
    pub fn frame(
        &self,
        id: &str,
        deploy: &Deploy,
        h: u32,
        w: u32,
        budget: &str,
    ) -> anyhow::Result<(u32, u32)> {
        self.with_image(id, deploy, |eval, heap, image| {
            let frame = image
                .get_attr("frame", heap)
                .map_err(error)?
                .ok_or_else(|| anyhow::anyhow!("the image front end states no `frame`"))?;
            let framed = eval
                .eval_function(
                    frame,
                    &[heap.alloc(h), heap.alloc(w), heap.alloc(budget)],
                    &[],
                )
                .map_err(error)?;
            let (fh, fw): (u32, u32) = starlark::values::UnpackValue::unpack_value_err(framed)
                .map_err(|e| anyhow::anyhow!("`frame` returns a `(height, width)` pair: {e}"))?;
            Ok((fh, fw))
        })?
        .ok_or_else(|| anyhow::anyhow!("`{id}` reads no stills"))
    }

    fn with_image<T>(
        &self,
        id: &str,
        deploy: &Deploy,
        f: impl for<'v> FnOnce(&mut Evaluator<'v, '_, '_>, Heap<'v>, Star<'v>) -> anyhow::Result<T>,
    ) -> anyhow::Result<Option<T>> {
        let Some(media) = self.entry("media")? else {
            return Ok(None);
        };
        Module::with_temp_heap(|module| {
            let mut eval = Evaluator::new(&module);
            let heap = module.heap();
            let media = heap.access_owned_frozen_value(&media);
            let c = self.spec_arg(id, deploy, heap)?;
            let stated = eval
                .eval_function(media, &[c, deploy.alloc(heap)], &[])
                .map_err(error)?;
            if stated.is_none() {
                return Ok(None);
            }
            let Some(image) = stated.get_attr("image", heap).map_err(error)? else {
                return Ok(None);
            };
            if image.is_none() {
                return Ok(None);
            }
            f(&mut eval, heap, image).map(Some)
        })
    }

    /// The trace of `id`'s deployment `deploy`, named `name`, on `platform`.
    ///
    /// A layout holding its state as `state(...)` handles is traced twice:
    /// once over its states' rows as the layout alone declares them, to read
    /// what the ops reading each say of it, then over the rows they lower to.
    pub fn trace(
        &self,
        id: &str,
        deploy: &Deploy,
        name: &str,
        platform: Platform,
    ) -> anyhow::Result<Trace> {
        Module::with_temp_heap(|module| {
            let mut eval = Evaluator::new(&module);
            let m = self.layout(id, deploy, &module, &mut eval)?;
            let states = crate::star::state::declared(m);

            if self.entry("caches")?.is_some() {
                anyhow::bail!(
                    "`{id}`'s package defines `caches()`, which poem no longer reads: declare \
                     each row as a `state(shape, dtype)` handle in the layout and pass the \
                     handle where the forward reads or writes it"
                );
            }
            let trace = traced_root(name, states, &mut eval, m, platform)?;
            if let Some(factor) = deploy.yarn
                && !stretched(&trace)
            {
                anyhow::bail!(
                    "`{name}` stretches its context {factor} times by YaRN, and `{id}`'s package \
                     turns no rotation at a scaling"
                );
            }
            Ok(trace)
        })
    }
}

impl Package {
    /// The precision each weight of `id`'s deployment `deploy` is held at,
    /// its activations' quantization with it, by the weight's path: what a
    /// program serving the deployment states by [`crate::star::Knobs`].
    pub fn precisions(
        &self,
        id: &str,
        deploy: &Deploy,
    ) -> anyhow::Result<std::collections::BTreeMap<String, crate::Precision>> {
        Module::with_temp_heap(|module| {
            let mut eval = Evaluator::new(&module);
            let m = self.layout(id, deploy, &module, &mut eval)?;
            Ok(crate::star::paths::weights(m)
                .into_iter()
                .map(|w| {
                    let precision = crate::Precision {
                        dtype: w.dtype,
                        act: w.act,
                    };
                    (w.name, precision)
                })
                .collect())
        })
    }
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

/// Whether some rotation of `trace` turns at stated frequencies.
fn stretched(trace: &Trace) -> bool {
    use poem_ir::{Elemwise, Operation};
    trace.nodes.iter().any(|node| {
        matches!(
            &node.op,
            Operation::Elemwise(Elemwise::Rope { freqs: Some(_), .. })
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
            let said = why.to_string();
            *self.failed.borrow_mut() = Some(why);
            panic!("{said}")
        }
    }
}

impl Package {
    /// The contract that reads `src` into `id`'s deployment `deploy`, by the
    /// one format of `formats(m)` that recognizes it.
    pub fn import(
        &self,
        id: &str,
        deploy: &Deploy,
        src: &ztensor::Source,
        platform: Platform,
    ) -> Result<checkpoint::contract::ModelContract, crate::import::Error> {
        self.import_lowered(id, deploy, src, platform, &crate::Lowering::default())
    }

    /// [`Package::import`], its weights stored as the compiler lowers them
    /// (`lowering`): the weights of each join read once, joined along their
    /// rows; the tiled ones in the tiled order.
    pub fn import_lowered(
        &self,
        id: &str,
        deploy: &Deploy,
        src: &ztensor::Source,
        platform: Platform,
        lowering: &crate::Lowering,
    ) -> Result<checkpoint::contract::ModelContract, crate::import::Error> {
        let joins = &lowering.joins;
        /// The joins a read reads, held while it runs.
        struct Held;
        impl Drop for Held {
            fn drop(&mut self) {
                crate::star::formats::JOINS.with(|j| j.borrow_mut().clear());
                crate::star::formats::TILED.with(|t| t.borrow_mut().clear());
                crate::star::formats::CUTS.with(|c| c.borrow_mut().clear());
            }
        }
        crate::star::formats::JOINS.with(|j| *j.borrow_mut() = joins.to_vec());
        crate::star::formats::TILED.with(|t| *t.borrow_mut() = lowering.tiled.clone());
        crate::star::formats::CUTS.with(|c| *c.borrow_mut() = lowering.cuts.clone());
        let _held = Held;
        let name = self.name();
        let mut contract = self.formats(id, deploy, src, platform, |built| {
            crate::import::format::read_one(name, src, built)
        })??;
        // A format that reads a joined weight's legs one by one (its own
        // reads, not the codec's rows) has them joined here, plane by plane.
        for join in joins {
            crate::import::join_read(src, &mut contract, join).map_err(|detail| {
                crate::import::Error::Illegible {
                    name: id.to_string(),
                    detail,
                }
            })?;
        }
        if let Some(read) = &lowering.read {
            crate::import::prune(&mut contract, read);
        }
        Ok(contract)
    }

    /// Like [`Package::import_lowered`], but probes the checkpoint without
    /// tracing the deployment's lowering first so unmatched deployments (such as
    /// packages without a `recognizes` predicate during catalog identification)
    /// fail immediately on the first missing tensor or illegible format instead
    /// of tracing dozens of layers in Starlark.
    pub fn import_lazy_lowered(
        &self,
        id: &str,
        deploy: &Deploy,
        src: &ztensor::Source,
        platform: Platform,
        lowering: impl FnOnce() -> crate::Lowering,
    ) -> Result<checkpoint::contract::ModelContract, crate::import::Error> {
        crate::star::formats::JOINED_READ.with(|j| j.set(false));
        let probe = self.import_lowered(id, deploy, src, platform, &crate::Lowering::default());
        let read_joins = crate::star::formats::JOINED_READ.with(std::cell::Cell::get);
        if let Err(
            err @ (crate::import::Error::Missing(_) | crate::import::Error::Illegible { .. }),
        ) = probe
            && !read_joins
        {
            return Err(err);
        }
        let lowering = lowering();
        self.import_lowered(id, deploy, src, platform, &lowering)
    }

    /// Whether `id`'s deployment `deploy` may read `src`: false only where
    /// [`Package::import_lowered`] refuses it under any lowering, for no
    /// format of it takes the checkpoint (or its layout, stated values or
    /// formats do not evaluate). It runs what the import runs before it
    /// reads, without the lowering, which costs a trace; a recognition that
    /// reads the lowering keeps the deployment, as its verdict could differ.
    #[must_use]
    pub fn may_read(
        &self,
        id: &str,
        deploy: &Deploy,
        src: &ztensor::Source,
        platform: Platform,
    ) -> bool {
        struct Unset;
        impl Drop for Unset {
            fn drop(&mut self) {
                crate::star::formats::UNLOWERED.with(|u| u.set(None));
            }
        }
        crate::star::formats::UNLOWERED.with(|u| u.set(Some(false)));
        let _unset = Unset;
        let takes = self.formats(id, deploy, src, platform, |built| {
            crate::import::format::any_takes(src, &built)
        });
        let touched = crate::star::formats::UNLOWERED.with(std::cell::Cell::get) == Some(true);
        touched || matches!(takes, Ok(true))
    }

    /// `then` of the formats of `formats(m)`, each reading `src` into
    /// `id`'s deployment `deploy`.
    fn formats<R>(
        &self,
        id: &str,
        deploy: &Deploy,
        src: &ztensor::Source,
        platform: Platform,
        then: impl FnOnce(Vec<crate::import::format::Format<'_, ModelContract>>) -> R,
    ) -> Result<R, crate::import::Error> {
        use crate::import::format::Format;

        let illegible = |detail: String| crate::import::Error::Illegible {
            name: id.to_string(),
            detail,
        };
        /// The checkpoint a format reads, held while this import runs.
        struct Held;
        impl Drop for Held {
            fn drop(&mut self) {
                crate::star::formats::SOURCE.with(|s| *s.borrow_mut() = None);
            }
        }
        crate::star::formats::SOURCE
            .with(|s| *s.borrow_mut() = Some(crate::star::formats::Snapshot::of(src)));
        let _held = Held;
        Module::with_temp_heap(|module| {
            let mut eval = Evaluator::new(&module);
            let heap = module.heap();
            let m = self
                .layout(id, deploy, &module, &mut eval)
                .map_err(|e| illegible(format!("{e:#}")))?;
            let _stage =
                crate::star::module::StageGuard::enter(crate::star::module::Stage::Formats);
            let stated = crate::star::paths::stated(m)
                .iter()
                .map(crate::import::stated)
                .collect::<Result<Vec<_>, _>>()?;
            let cp_fn = self
                .required("checkpoints")
                .map_err(|e| illegible(format!("{e:#}")))?;
            let cp_fn = heap.access_owned_frozen_value(&cp_fn);
            let listed = eval
                .eval_function(cp_fn, &[m], &[])
                .map_err(|e| illegible(format!("{e}")))?;
            let listed: Vec<Star<'_>> = listed
                .iterate(heap)
                .map_err(|e| illegible(format!("`checkpoints(m)` returned no list: {e}")))?
                .collect();
            let mapped_fn = self
                .codec_symbol("mapped")
                .map(|v| heap.access_owned_frozen_value(&v))
                .map_err(|e| illegible(format!("{e:#}")))?;

            let eval = RefCell::new(eval);
            let mut built = Vec::new();
            for format in listed {
                let field = |name: &str| {
                    format
                        .get_attr(name, heap)
                        .ok()
                        .flatten()
                        .ok_or_else(|| illegible(format!("a checkpoint states no `{name}`")))
                };
                let name: String = field("name")?
                    .unpack_str()
                    .ok_or_else(|| illegible("a checkpoint's format kind is text".to_string()))?
                    .to_string();
                let recognizes = field("recognizes")?;
                let states = resolve_states(m, field("states")?, heap, &illegible)?;
                let eval = &eval;
                let stated = &stated;
                let said = name.clone();
                let (map, extra, quantized) = (field("map")?, field("extra")?, field("quantized")?);
                let reads =
                    move || -> Result<checkpoint::contract::ModelContract, crate::import::Error> {
                        crate::star::formats::READS.with(|r| r.borrow_mut().clear());
                        crate::star::formats::missed();
                        let reads_handle = heap.alloc(crate::star::formats::ReadsHandle);
                        let eval_res = {
                            let mut ev = eval.borrow_mut();
                            let mut r = Ok(Star::new_none());
                            if !map.is_none() && map.length().unwrap_or(0) > 0 {
                                r = ev.eval_function(
                                    mapped_fn,
                                    &[reads_handle, m, map],
                                    &[("quantized", quantized)],
                                );
                            }
                            if r.is_ok() && !extra.is_none() {
                                r = ev.eval_function(extra, &[reads_handle, m], &[]);
                            }
                            r
                        };
                        eval_res.map_err(|e| match crate::star::formats::missed() {
                            Some(name) => crate::import::Error::Missing(name),
                            None => crate::import::Error::Illegible {
                                name: said.clone(),
                                detail: format!("{e}"),
                            },
                        })?;
                        let reads = crate::star::formats::READS
                            .with(|r| std::mem::take(&mut *r.borrow_mut()));
                        let tiled = crate::star::formats::TILED.with(|t| t.borrow().clone());
                        let mut b = crate::import::Builder::new(src, 1, platform).tiling(&tiled);
                        for t in stated {
                            crate::star::formats::Read::Push(t.clone()).onto(&mut b)?;
                        }
                        for read in reads {
                            read.onto(&mut b)?;
                        }
                        Ok(b.build())
                    };
                let format = if recognizes.is_none() {
                    Format::reading(name, reads)
                } else {
                    Format::new(
                        name,
                        move |_src| {
                            eval.borrow_mut()
                                .eval_function(
                                    recognizes,
                                    &[heap.alloc(crate::star::formats::SourceHandle)],
                                    &[],
                                )
                                .ok()
                                .and_then(|v| v.unpack_bool())
                                .unwrap_or(false)
                        },
                        reads,
                    )
                };
                built.push(format.stating(states));
            }
            Ok(then(built))
        })
    }
}

/// Resolves a format or lens's `states` specification into [`Stated`] entries:
/// supports `None`, a list of `config(...)`/`attribute(...)` `StatedValue`s, or
/// a declarative dict `{config_key: number | "attr.path" | "len(attr.path)"}`.
fn resolve_states<'v>(
    m: Star<'v>,
    raw: Star<'v>,
    heap: Heap<'v>,
    illegible: &impl Fn(String) -> crate::import::Error,
) -> Result<Vec<crate::import::format::Stated>, crate::import::Error> {
    if raw.is_none() {
        return Ok(Vec::new());
    }
    if let Some(dict) = starlark::values::dict::DictRef::from_value(raw) {
        let mut out = Vec::new();
        for (k, v) in dict.iter() {
            let key = k
                .unpack_str()
                .ok_or_else(|| illegible("lens `states` dict keys must be strings".into()))?;
            let resolved = if let Some(path) = v.unpack_str() {
                eval_attr_expr(m, path, heap, illegible)?
            } else {
                v
            };
            let num = <starlark::values::float::UnpackFloat as starlark::values::UnpackValue>::unpack_value_opt(resolved)
                .map(|f| f.0)
                .ok_or_else(|| {
                    illegible(format!(
                        "lens `states[{key:?}]` resolved to {}, expected a number",
                        resolved.get_type()
                    ))
                })?;
            out.push(crate::import::format::config(key, num));
        }
        return Ok(out);
    }
    raw.iterate(heap)
        .map_err(|e| illegible(format!("{e}")))?
        .map(|s| {
            s.downcast_ref::<crate::star::formats::StatedValue>()
                .map(|s| s.0.clone())
                .ok_or_else(|| {
                    illegible(format!(
                        "a format states {}, not a stated value",
                        s.get_type()
                    ))
                })
        })
        .collect()
}

/// Evaluates a simple layout path expression like `"hidden"`, `"rope.factor"`,
/// or `"len(layers)"` against `m` for declarative `LENSES` `states` dicts.
fn eval_attr_expr<'v>(
    m: Star<'v>,
    expr: &str,
    heap: Heap<'v>,
    illegible: &impl Fn(String) -> crate::import::Error,
) -> Result<Star<'v>, crate::import::Error> {
    let (take_len, path) = match expr.strip_prefix("len(").and_then(|s| s.strip_suffix(')')) {
        Some(inner) => (true, inner.trim()),
        None => (false, expr.trim()),
    };
    let mut cur = m;
    for part in path.split('.') {
        cur = cur
            .get_attr(part, heap)
            .map_err(|e| illegible(format!("{e}")))?
            .ok_or_else(|| illegible(format!("lens state path `{expr}` has no `{part}`")))?;
    }
    if take_len {
        let n = cur
            .length()
            .map_err(|e| illegible(format!("lens state `len({path})`: {e}")))?;
        Ok(heap.alloc(n))
    } else {
        Ok(cur)
    }
}
