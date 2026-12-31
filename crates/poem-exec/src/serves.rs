//! What a trace may ask of a backend beyond the ops and inputs every backend runs. Each backend
//! states the ones it serves, and a load checks its trace against them before anything lands, so
//! no fire of a trace it cannot run is planned.

use std::collections::{BTreeMap, BTreeSet};

use poem_ir::residency::Residency;
use poem_ir::{
    ActQuant, Attn, BinaryOp, Def, Dtype, Elemwise, Gather, Guard, Linear, Node, Operands,
    Operation, Platform, Request, RuntimeInput, Trace, Ty, ValueDecl, ValueId,
};

use crate::error::KernelError;

pub mod cerebras;
pub mod metal;
pub mod slang;

/// An op or runtime input some backends have no kernel or staging for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feature {
    /// Attention biased by relative positions (`attn.rel_pos`).
    RelPosAttn,
    /// Attention across channels rather than rows (`attn.channel`).
    ChannelAttn,
    /// Attention of each voxel over a box around it (`attn.voxel_window`).
    VoxelWindowAttn,
    /// A lane's rows pooled to one (`gather.segment_pool`).
    SegmentPool,
    /// Each token row's image mark (`inputs.image_marks()`).
    ImageMarks,
    /// Each patch row's place in its run's mosaic (`inputs.patch_places()`)
    /// and the patch rows by run (`within = "run"`).
    PatchPlaces,
}

impl Feature {
    /// Every feature: a backend serving all of them.
    pub const ALL: &'static [Feature] = &[
        Feature::RelPosAttn,
        Feature::ChannelAttn,
        Feature::VoxelWindowAttn,
        Feature::SegmentPool,
        Feature::ImageMarks,
        Feature::PatchPlaces,
    ];

    fn of_op(op: &Operation) -> Option<Feature> {
        match op {
            Operation::Attn(Attn::RelPos { .. }) => Some(Feature::RelPosAttn),
            Operation::Attn(Attn::Channel { .. }) => Some(Feature::ChannelAttn),
            Operation::Attn(Attn::VoxelWindow { .. }) => Some(Feature::VoxelWindowAttn),
            Operation::Gather(Gather::SegmentPool { .. }) => Some(Feature::SegmentPool),
            _ => None,
        }
    }

    /// The name a refusal states for an input feature.
    fn input_name(self) -> &'static str {
        match self {
            Feature::ImageMarks => "inputs.image_marks",
            Feature::PatchPlaces => "inputs.patch_places",
            Feature::RelPosAttn
            | Feature::ChannelAttn
            | Feature::VoxelWindowAttn
            | Feature::SegmentPool => {
                unreachable!("{self:?} is an op, named by its node")
            }
        }
    }

    fn of_input(def: &Def) -> Option<Feature> {
        match def {
            Def::Input(RuntimeInput::ImageMarks) => Some(Feature::ImageMarks),
            Def::Input(RuntimeInput::PatchPlaces | RuntimeInput::RunSegments) => {
                Some(Feature::PatchPlaces)
            }
            _ => None,
        }
    }
}

/// `trace` with every product that quantizes its activations, to e4m3 or, a
/// routed one, to NVFP4 under the release's static input scales, running on
/// its bf16 activations instead, for a backend with no fp8 or fp4 matrix path
/// (W4A16, as CUDA serves a routed one off its fp8 GEMMs, `select_a16`). Routes
/// weighed before such a product are weighed as its rows are summed
/// ([`weighed_late`]).
#[must_use]
pub fn a16(mut trace: Trace) -> Trace {
    for node in &mut trace.nodes {
        match &mut node.op {
            Operation::Linear(Linear::IndexedMatmul {
                quant,
                input_scales,
                ..
            }) => match quant {
                Some(ActQuant::E4m3 { .. }) if input_scales.is_none() => *quant = None,
                Some(ActQuant::Nvfp4) => (*quant, *input_scales) = (None, None),
                _ => {}
            },
            // (a product that rounds nothing names no factors of its weight:
            // they lie beside its codes)
            Operation::Linear(Linear::Matmul {
                quant: quant @ Some(ActQuant::E4m3 { .. }),
                input_scales: None,
                scales,
                ..
            }) => (*quant, *scales) = (None, None),
            _ => {}
        }
    }
    weighed_late(trace)
}

/// `trace` with each sum of routes its program weighed before their last
/// product, plus a shared row, as a weighted sum and then the shared row
/// added: a program weighs early for that product to quantize what it weighed,
/// and only a backend that quantizes it has a kernel for such a sum.
fn weighed_late(mut trace: Trace) -> Trace {
    for (at, early) in early_sums(&trace).into_iter().rev() {
        let Early {
            weigh,
            cast,
            rows,
            weights,
            routed,
            shared,
            y,
        } = early;
        let Operation::Elemwise(Elemwise::Cast { x, .. }) = &mut trace.nodes[cast].op else {
            unreachable!("an early sum's rows are cast");
        };
        *x = rows;
        let guard = trace.nodes[at].guard.clone();
        let ty = trace.values[y.0 as usize].ty.clone();
        let Ty::Tensor { shape, .. } = &ty else {
            unreachable!("a sum is a tensor");
        };
        let wide = Ty::Tensor {
            shape: shape.clone(),
            dtype: Dtype::F32,
        };
        // The weighed rows' value is no longer made: the first new one's.
        let mut outs = Vec::new();
        trace.nodes[weigh].op.outputs(&mut outs);
        let mut made = |ty: &Ty| {
            let def = Def::Op(0);
            let ty = ty.clone();
            match outs.pop() {
                Some(id) => {
                    trace.values[id.0 as usize].ty = ty;
                    id
                }
                None => {
                    trace.values.push(ValueDecl { def, ty });
                    ValueId(u32::try_from(trace.values.len() - 1).expect("a value's id"))
                }
            }
        };
        let (sum, wide_shared, wide_sum) = (made(&ty), made(&wide), made(&wide));
        let both = made(&wide);
        let ops: [Operation; 5] = [
            Linear::WeightedSum {
                routed,
                weights: Some(weights),
                shared: None,
                y: sum,
            }
            .into(),
            Elemwise::Cast {
                x: shared,
                y: wide_shared,
            }
            .into(),
            Elemwise::Cast {
                x: sum,
                y: wide_sum,
            }
            .into(),
            Elemwise::Binary {
                x: wide_sum,
                y: wide_shared,
                op: BinaryOp::Add,
                z: both,
            }
            .into(),
            Elemwise::Cast { x: both, y }.into(),
        ];
        let nodes = ops.map(|op| Node {
            op,
            guard: guard.clone(),
        });
        trace.nodes.splice(at..=at, nodes);
        trace.nodes.remove(weigh);
    }
    let mut outs = Vec::new();
    for (at, node) in (0u32..).zip(&trace.nodes) {
        outs.clear();
        node.op.outputs(&mut outs);
        for out in &outs {
            trace.values[out.0 as usize].def = Def::Op(at);
        }
    }
    trace
}

/// A sum of routes weighed before their last product: the nodes that weigh
/// and round what it multiplies, the rows and weights the first multiplies,
/// and the sum's own operands.
struct Early {
    weigh: usize,
    cast: usize,
    rows: ValueId,
    weights: ValueId,
    routed: ValueId,
    shared: ValueId,
    y: ValueId,
}

/// The early sums of `trace`, by the node that sums, in order: those whose
/// weighed rows only their product reads.
fn early_sums(trace: &Trace) -> Vec<(usize, Early)> {
    let mut read = vec![0u32; trace.values.len()];
    let mut ids = Vec::new();
    for node in &trace.nodes {
        node.op.inputs(&mut ids);
    }
    for id in ids {
        read[id.0 as usize] += 1;
    }
    let made = |id: ValueId| match trace.values[id.0 as usize].def {
        Def::Op(at) if read[id.0 as usize] == 1 => {
            Some((at as usize, &trace.nodes[at as usize].op))
        }
        _ => None,
    };
    let early = |op: &Operation| {
        let Operation::Linear(Linear::WeightedSum {
            routed,
            weights: None,
            shared: Some(shared),
            y,
        }) = op
        else {
            return None;
        };
        let (_, Operation::Linear(Linear::IndexedMatmul { x, quant: None, .. })) = made(*routed)?
        else {
            return None;
        };
        let (cast, Operation::Elemwise(Elemwise::Cast { x, .. })) = made(*x)? else {
            return None;
        };
        let (
            weigh,
            Operation::Elemwise(Elemwise::Binary {
                x: rows,
                y: weights,
                op: BinaryOp::Mul,
                ..
            }),
        ) = made(*x)?
        else {
            return None;
        };
        Some(Early {
            weigh,
            cast,
            rows: *rows,
            weights: *weights,
            routed: *routed,
            shared: *shared,
            y: *y,
        })
    };
    (trace.nodes.iter().enumerate())
        .filter_map(|(at, node)| Some((at, early(&node.op)?)))
        .collect()
}

/// [`a16`]'s `trace`, with a line to `say` for each form of weight whose
/// products no longer round their activations as the release states: a load
/// leaves nothing of a release out unsaid.
#[must_use]
pub fn leaving_out(trace: Trace, mut say: impl FnMut(&str)) -> Trace {
    let rounding = |trace: &Trace| {
        let mut products: BTreeMap<String, usize> = BTreeMap::new();
        for node in &trace.nodes {
            let (Operation::Linear(Linear::Matmul {
                w, quant: Some(_), ..
            })
            | Operation::Linear(Linear::IndexedMatmul {
                bank: w,
                quant: Some(_),
                ..
            })) = &node.op
            else {
                continue;
            };
            let Def::Weight(at) = trace.values[w.0 as usize].def else {
                continue;
            };
            let param = &trace.params[at as usize];
            let form = param.format.unwrap_or(param.dtype);
            *products
                .entry(format!("{form:?}").to_lowercase())
                .or_default() += 1;
        }
        products
    };
    let stated = rounding(&trace);
    let trace = a16(trace);
    let still = rounding(&trace);
    for (form, stated) in stated {
        let products = stated - still.get(&form).copied().unwrap_or(0);
        if products == 0 {
            continue;
        }
        let (s, they) = if products == 1 {
            (
                "",
                "states a rounding of its activations, left out here: it reads",
            )
        } else {
            (
                "s",
                "state a rounding of their activations, left out here: they read",
            )
        };
        say(&format!(
            "{products} product{s} over {form} weights {they} bf16 activations, and the \
             answers differ from the release's"
        ));
    }
    trace
}

/// Refuses `trace` where it asks for a feature outside `serves`, by the first op's name, else
/// the first input's.
///
/// # Errors
/// [`KernelError::Unsupported`], naming the op or input.
pub fn admit(trace: &Trace, serves: &[Feature]) -> Result<(), KernelError> {
    if let Some(node) = trace
        .nodes
        .iter()
        .find(|node| Feature::of_op(&node.op).is_some_and(|f| !serves.contains(&f)))
    {
        return Err(KernelError::Unsupported { op: node.op.name() });
    }
    let input = trace
        .values
        .iter()
        .filter_map(|decl| Feature::of_input(&decl.def))
        .find(|f| !serves.contains(f));
    if let Some(feature) = input {
        return Err(KernelError::Unsupported {
            op: feature.input_name(),
        });
    }
    Ok(())
}

/// Refuses `trace` where a load on `platform` refuses it before it reads a
/// weight, as far as a host with no device tells: every kernel on Metal,
/// Cerebras, Vulkan and WebGPU; elsewhere what the load states of f16 and of
/// products over FP8 codes, as a missing kernel shows only as that engine
/// names its fires on its device.
///
/// `stored` says what the file holds the trace's weights at, which a trace
/// holding one widened no longer does.
///
/// # Errors
/// What the engine lacks, by name, and, where weights stored in codes are why,
/// the import that stores them in ones it reads.
pub fn admit_on(platform: Platform, trace: Trace, stored: &Stored<'_>) -> Result<(), String> {
    let kept = trace.clone();
    refuses(platform, trace, stored)
        .map_err(|why| why + &cure(platform, kept, stored).unwrap_or_default())
}

/// The import of a release whose codes `platform` refuses in `trace` that
/// stores them in codes it serves; `None` where none does.
fn cure(platform: Platform, trace: Trace, stored: &Stored<'_>) -> Option<String> {
    // Every quantized weight is decoded, whichever of them is refused.
    let held = |param: &poem_ir::Param| (stored.at)(&param.name).unwrap_or(param.dtype);
    // (a bank's scales are a weight of their own, and go with it)
    let leads = poem_ir::residency::leads(&trace);
    let coded: Vec<usize> = (0..trace.params.len())
        .filter(|&at| leads[at] == at && in_codes(held(&trace.params[at])))
        .collect();
    let columns = |at: &usize| match (held(&trace.params[*at]), &trace.params[*at].shape[..]) {
        // (blocks of 32 codes, 16 bytes each)
        (Dtype::Mxfp4, [_, _, blocks, 16]) => blocks * 32,
        (_, shape) => shape.last().copied().unwrap_or(0),
    };
    let columns: Vec<u64> = coded.iter().map(columns).collect();
    if coded.is_empty() {
        return None;
    }
    // Each target beside the columns one of its groups codes.
    let targets = [(Dtype::U8g64, 64), (Dtype::U4g64, 64), (Dtype::U4g32, 32)];
    let (target, _) = targets.into_iter().find(|(target, group)| {
        if !columns.iter().all(|k| k.is_multiple_of(*group)) || !(stored.imports_at)(*target) {
            return false;
        }
        let names: BTreeSet<&str> =
            (coded.iter().map(|&at| trace.params[at].name.as_str())).collect();
        let at = |name: &str| match names.contains(name) {
            true => Some(*target),
            false => (stored.at)(name),
        };
        let recoded = held_at(&trace, &coded, *target);
        let stored = Stored {
            at: &at,
            imports_at: stored.imports_at,
        };
        refuses(platform, recoded, &stored).is_ok()
    })?;
    Some(imported_at(target, true, "a format it reads"))
}

/// The import that quantizes a release's weights to `target`, which is `what`:
/// those it stores quantized too, where it `recodes`.
fn imported_at(target: Dtype, recodes: bool, what: &str) -> String {
    let (how, flag) = match recodes {
        true => (
            "with its quantized weights decoded and quantized",
            " --recode",
        ),
        false => ("with its weights quantized", ""),
    };
    format!(
        ". Import the release again {how} to {what}: `ztensor import RELEASE --arch MODEL.poem \
         --precision {}{flag}`",
        format!("{target:?}").to_lowercase()
    )
}

/// The import of a release that makes it one whose weights fit, where those of
/// `trace` leave a device no room; `None` where none is known to. `at` tells
/// the format a weight is stored at, and `fits` the bytes of the device the
/// weights of a trace take, so many more beside them, where those fit. They are
/// said with it: an estimate, for whoever is to import for hours.
///
/// Of a release stored in codes, its other weights are quantized first, the
/// codes left as they are, then those too, to u8g64 and no lower. One stored
/// plain is quantized to u8g64, else u4g64. Only the products of a repeated
/// layer are weighed as quantized: an import lays those at its target, and its
/// family may keep others in bf16.
#[must_use]
pub fn roomier(
    trace: &Trace,
    at: &dyn Fn(&str) -> Option<Dtype>,
    fits: &dyn Fn(&Trace, u64) -> Option<u64>,
) -> Option<String> {
    let coded = |param: &poem_ir::Param| in_codes(at(&param.name).unwrap_or(param.dtype));
    let products: Vec<usize> = (products(trace).into_iter())
        .filter(|&p| trace.params[p].dtype == Dtype::Bf16)
        .collect();
    let holds_codes = trace.params.iter().any(coded);
    let tries: &[(Dtype, bool)] = match holds_codes {
        true => &[(Dtype::U8g64, false), (Dtype::U8g64, true)],
        false => &[(Dtype::U8g64, false), (Dtype::U4g64, false)],
    };
    tries.iter().find_map(|&(target, recodes)| {
        let made: Vec<usize> = (products.iter().copied())
            .filter(|&p| recodes || !coded(&trace.params[p]))
            .collect();
        let shape = |p: usize| &trace.params[p].shape;
        let whole = |p: usize| shape(p).last().is_some_and(|k| k.is_multiple_of(64));
        if made.is_empty() || !made.iter().all(|&p| whole(p)) {
            return None;
        }
        // (a bf16 scale and a bf16 bias a group of 64)
        let beside = |p: usize| shape(p).iter().product::<u64>() / 64 * 4;
        let beside = made.iter().map(|&p| beside(p)).sum();
        let takes = fits(&held_at(trace, &made, target), beside)?.div_ceil(1 << 20);
        let takes = match takes {
            0..10_240 => format!("{takes} MiB"),
            _ => format!("{} GiB", takes.div_ceil(1 << 10)),
        };
        let import = imported_at(target, recodes, "one that fits");
        Some(format!(
            "{import}, whose weights would take about {takes} of the device"
        ))
    })
}

/// The weights of a repeated layer that products alone read, each a leading
/// plane; none of a tower's, whose products run over an image's patches and
/// which an import keeps as it computes.
fn products(trace: &Trace) -> Vec<usize> {
    let mut read = vec![(false, false); trace.params.len()];
    let mut ins = Vec::new();
    for node in &trace.nodes {
        let weight = match &node.op {
            Operation::Linear(Linear::Matmul { act, .. }) if in_a_tower(trace, *act) => None,
            Operation::Linear(Linear::Matmul {
                w, logits: false, ..
            }) => Some(*w),
            Operation::Linear(Linear::IndexedMatmul { bank, .. }) => Some(*bank),
            _ => None,
        };
        ins.clear();
        node.op.inputs(&mut ins);
        for v in &ins {
            if let Def::Weight(p) = trace.values[v.0 as usize].def {
                let (product, other) = &mut read[p as usize];
                *(if weight == Some(*v) { product } else { other }) = true;
            }
        }
    }
    let leads = poem_ir::residency::leads(trace);
    let repeated = |name: &str| name.split('.').any(|part| part.parse::<u32>().is_ok());
    (0..trace.params.len())
        .filter(|&p| read[p] == (true, false) && leads[p] == p)
        .filter(|&p| repeated(&trace.params[p].name))
        .collect()
}

/// Whether `rows` are an image's, a tower's to read.
fn in_a_tower(trace: &Trace, rows: ValueId) -> bool {
    use poem_ir::Dim;
    matches!(
        &trace.values[rows.0 as usize].ty,
        Ty::Tensor { shape, .. }
            if matches!(shape.first(), Some(Dim::Patches | Dim::Images | Dim::ImagesPlus(_)))
    )
}

/// `trace`, its params `made` held at `target`.
fn held_at(trace: &Trace, made: &[usize], target: Dtype) -> Trace {
    let mut held = trace.clone();
    for &at in made {
        held.params[at].dtype = target;
    }
    for decl in &mut held.values {
        if let (Def::Weight(at), Ty::Tensor { dtype, .. }) = (&decl.def, &mut decl.ty)
            && made.contains(&(*at as usize))
        {
            *dtype = target;
        }
    }
    held
}

/// Whether a weight stored at `dtype` is codes under scales, not values.
#[must_use]
pub fn in_codes(dtype: Dtype) -> bool {
    dtype == Dtype::E4m3 || dtype.elem().is_none()
}

/// [`admit_on`], without the import that cures it.
fn refuses(platform: Platform, trace: Trace, stored: &Stored<'_>) -> Result<(), String> {
    use engine::load::{
        f16_reads_f16, refuse_f16_compute, refuse_packed_kv, refuse_plain_fp8_products,
        refuse_unserved_products,
    };
    let said = |why| match why {
        engine::Error::Load(why) => why,
        why => why.to_string(),
    };
    match platform {
        Platform::Metal => {
            refuse_packed_kv(platform.backend(), &trace).map_err(said)?;
            let trace = a16(trace);
            metal::admit(&trace)?;
            hashed(platform, &trace, stored)
        }
        Platform::Cuda => {
            refuse_plain_fp8_products("cuda", &trace).map_err(said)?;
            refuse_unserved_products("cuda", &trace, f16_reads_f16).map_err(said)
        }
        Platform::Cerebras => {
            refuse_f16_compute(platform.backend(), &trace).map_err(said)?;
            cerebras::admit(&trace).map_err(|why| why.to_string())
        }
        Platform::Vulkan | Platform::Wgpu => {
            refuse_f16_compute(platform.backend(), &trace).map_err(said)?;
            refuse_packed_kv(platform.backend(), &trace).map_err(said)?;
            let trace = a16(trace);
            slang::admit(&trace)?;
            streams(platform, &trace, stored)?;
            hashed(platform, &trace, stored)
        }
        Platform::Xla => {
            refuse_f16_compute(platform.backend(), &trace).map_err(said)?;
            refuse_packed_kv(platform.backend(), &trace).map_err(said)
        }
    }
}

/// What a file holds a trace's weights at.
pub struct Stored<'a> {
    /// The format the weight of this name is stored at, where it is told.
    pub at: &'a dyn Fn(&str) -> Option<Dtype>,
    /// Whether an import of the release at this target, its quantized weights
    /// decoded and quantized again, lays every expert out there.
    pub imports_at: &'a dyn Fn(Dtype) -> bool,
}

/// Refuses `trace` where `platform`, whose weight cache streams every bank of
/// experts out of its file as it lies, would hold one widened: the banks, and
/// the format each is stored at.
///
/// # Errors
/// Such a bank.
fn streams(platform: Platform, trace: &Trace, stored: &Stored<'_>) -> Result<(), String> {
    let mut held: std::collections::BTreeMap<String, Vec<&str>> = Default::default();
    for at in poem_ir::residency::streamed(trace) {
        let param = &trace.params[at];
        let Some(format) = (stored.at)(&param.name)
            .filter(|format| platform.reads_stored(*format, param.shape.len()).is_none())
        else {
            continue;
        };
        let word = format!("{format:?}").to_lowercase();
        held.entry(word).or_default().push(&param.name);
    }
    if held.is_empty() {
        return Ok(());
    }
    let each: Vec<String> = (held.into_iter())
        .map(|(word, names)| format!("{} in {word} ({})", names.len(), across_layers(&names)))
        .collect();
    Err(format!(
        "{platform:?} reads a mixture's experts out of the file as they are stored, and has no \
         kernel for these banks: {}",
        each.join(", ")
    ))
}

/// Refuses `trace` where a table of hashed ids, which a load holds a few rows of
/// and reads the rest out of the file, is stored in codes `platform`'s row
/// gather does not read: widened, it would be held whole.
fn hashed(platform: Platform, trace: &Trace, stored: &Stored<'_>) -> Result<(), String> {
    let classes = poem_ir::residency::residency(trace);
    for (param, class) in trace.params.iter().zip(classes) {
        let hashed = matches!(class, Residency::Rows(rows) if rows.hashed);
        let Some(held) = (stored.at)(&param.name).filter(|_| hashed) else {
            continue;
        };
        let read = platform.reads_stored(held, param.shape.len());
        if !read.is_some_and(|read| platform.gathers_stored(read)) {
            let held = format!("{held:?}").to_lowercase();
            return Err(format!(
                "{platform:?} reads the rows of `{}` out of the file as they are stored, and \
                 has no kernel for them in {held}",
                param.name
            ));
        }
    }
    Ok(())
}

/// The weights `names`, each once, a layer's number as `*`.
fn across_layers(names: &[&str]) -> String {
    let layers = |name: &&str| {
        let parts = name.split('.').map(|part| match part.parse::<u32>() {
            Ok(_) => "*",
            Err(_) => part,
        });
        parts.collect::<Vec<_>>().join(".")
    };
    let which: BTreeSet<String> = names.iter().map(layers).collect();
    which.into_iter().collect::<Vec<_>>().join(", ")
}

/// What the nodes of `lacking` lack of an engine's kernels, by the readings
/// that reach them; `None` where no request reaches one.
#[must_use]
pub fn unserved(trace: &Trace, lacking: &[(usize, KernelError)]) -> Option<String> {
    let mut lacks: Vec<(&Guard, String)> = Vec::new();
    for (at, why) in lacking {
        let lack = (&trace.nodes[*at].guard, why.to_string());
        if !lacks.contains(&lack) {
            lacks.push(lack);
        }
    }
    if lacks.is_empty() {
        return None;
    }
    let requests = trace.facts.requests();
    let of = |requests: &mut dyn Iterator<Item = Request>| -> BTreeSet<&str> {
        let words: BTreeSet<u64> = requests.map(|r| trace.facts.word(&r)).collect();
        (lacks.iter())
            .filter(|(guard, _)| words.iter().any(|&word| guard.holds(word)))
            .map(|(_, why)| why.as_str())
            .collect()
    };
    let list = |lacks: BTreeSet<&str>| lacks.into_iter().collect::<Vec<_>>().join(", ");
    let all = of(&mut requests.iter().cloned());
    if all.is_empty() {
        return None;
    }
    // A switch some of whose values reach none of them tells the readings
    // apart; one all of whose values do says nothing.
    let mut named = Vec::new();
    for switch in &trace.facts.switches {
        let lacking: Vec<(&String, BTreeSet<&str>)> = (switch.values.iter())
            .map(|value| {
                let mut chosen = (requests.iter()).map(|r| r.clone().switched(&switch.name, value));
                (value, of(&mut chosen))
            })
            .filter(|(_, lacks)| !lacks.is_empty())
            .collect();
        if lacking.len() < switch.values.len() {
            named.extend(
                (lacking.into_iter())
                    .map(|(value, lacks)| format!("{} `{value}`: {}", switch.name, list(lacks))),
            );
        }
    }
    Some(if named.is_empty() {
        list(all)
    } else {
        named.join("; ")
    })
}
