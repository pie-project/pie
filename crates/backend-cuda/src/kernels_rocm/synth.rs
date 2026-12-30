//! Generated row kernels, HIP's: a fused region (poem-loop's [`Region`]),
//! scheduled ([`poem_loop::schedule`]) and printed as HIP C++ ([`print`],
//! a [`Body`]), compiled with the row skeleton (`elemwise/skeleton.hip`)
//! into a unit of its own and fired over the region's planes. The same
//! contract, API and bodies as kernels-cuda's; the skeleton's reductions
//! are a wavefront's.
//!
//! - **What the skeleton takes** ([`supports`]): a region of pure math that
//!   the row core schedules (`poem_loop::schedule`), over one or more
//!   parameters and to one or more results, every result a bf16 row and
//!   every parameter a bf16 or f32 row (its own, one every row reads, or
//!   one picked by id) or one element a row (bf16, f32 or i32), the row
//!   whole vectors of 8 and at most [`MAX_WIDTH`] wide, each head it
//!   reduces over a power-of-two run of a row's threads.
//! - **Identity.** One generated unit a body, `synth/<hash>.hip`: the
//!   skeleton's header and the body's source. One kernel a shape of it: the
//!   vectors a thread holds (from the width) and the plane counts. The disk
//!   cache keys the unit's text, the headers and the instantiation, as it
//!   does a carried unit's, so a warm start compiles nothing.
//! - **Loading.** [`synth`] names the kernel; [`Synthesized::load`] compiles
//!   and loads it, and a fire of one not loaded on its device is refused: a
//!   module load mid-fire waits on whatever the device runs, an
//!   expert-parallel peer's barrier included, so every generated kernel is
//!   loaded with the model, before a body is armed or captured.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use dtype::Dtype;

pub use crate::kernels_cuda::elemwise::skeleton::{MAX_WIDTH, Plane, lanes};
pub use poem_loop::Region;
use poem_loop::{Op, Shape};

/// Maximum Tier 2 `SpecScalar` values carried in `struct Body`.
const MAX_SPECS: usize = 16;

/// A region's body printed in the row skeleton's hook form ([`print`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Body {
    /// The struct's C++ source (Tier 1 `ShapeStem`, invariant to `specs`).
    pub source: String,
    /// FNV-1a over `source`: the body's part of a generated kernel's key.
    pub hash: u64,
    /// Tier 1 compile-time structural stem (`ShapeStem`, Axiom 3.2).
    pub stem: poem_loop::ShapeStem,
    /// Tier 2 launch-time specialization scalars (`SpecScalar`, Axiom 3.2).
    pub specs: Vec<poem_loop::SpecScalar>,
    /// The passes the body makes over the row.
    pub passes: u32,
    /// The floats it tables what a column alone computes in.
    pub table: u32,
    /// Whether it shares its row (a gather within the row).
    pub shares: bool,
    /// The parameters (by bit) it loads where it first wants them
    /// ([`print::late`]), not up front.
    pub late: u32,
    /// The body packed rows run where it is not this one: a pair-packed
    /// turn ([`print::packing`]), which many rows' wavefronts of no turned
    /// pair skip and a decode's few would wait on.
    pub packed: Option<Box<Body>>,
}

impl Body {
    /// `region` scheduled and printed (hoisting Tier 2 `SpecScalar`s into
    /// `struct Body`), or why the row core or the printer does not take it.
    pub fn of(region: &Region) -> Result<Body, Refusal> {
        let (stem_region, stem, specs) = region.hoist_spec_scalars();
        let kernel = poem_loop::schedule(&stem_region)
            .map_err(|why| refusal(format!("the row core does not schedule the region: {why}")))?;
        let spec_count = specs.len();
        let printed = |packing: Option<&print::Packing>| {
            let source = print::body_with_specs(&kernel, packing, spec_count).map_err(
                |print::Unprinted(dtype)| {
                    refusal(format!(
                        "a value rounds to {dtype:?}, which no hook rounds to"
                    ))
                },
            )?;
            Ok::<Body, Refusal>(Body {
                hash: poem_loop::fnv1a64(source.as_bytes()),
                source,
                stem: stem.clone(),
                specs: specs.clone(),
                passes: kernel.passes(),
                table: kernel.table,
                shares: kernel.shares,
                late: print::late(&kernel),
                packed: None,
            })
        };
        let packed = print::packing(&kernel, stem_region.width)
            .map(|packing| printed(Some(&packing)).map(Box::new))
            .transpose()?;
        Ok(Body {
            packed,
            ..printed(None)?
        })
    }
}

pub use crate::kernels_cuda::elemwise::skeleton::Schedule;
use crate::kernels_cuda::elemwise::skeleton::{self, Shared, Stored};
use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{ArgValue, Ctx, Kernel, Root, refuse};

pub mod print;

const OP: &str = "fused.region";

/// The struct every generated body defines (`Body`'s contract), in the
/// namespace its unit puts it in.
const BODY: &str = "::pie::synth::Body";

/// A generated body holds no fields; C++ gives the empty struct one byte.
const NO_FIELDS: u8 = 0;

/// How a region's parameter is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum In {
    /// Each row its own.
    Rows(Dtype),
    /// One row every row reads (a norm's weight; a head's, repeated across
    /// the row's heads, where it is one head wide).
    Shared(Dtype),
    /// [`In::Shared`] of no whole vectors of 8 (a weight of 4 or 12 read
    /// over and over): only the Universal Loop Floor repeats it.
    Tiled(Dtype),
    /// Each row a row of a table, picked by id ([`Plane::gathered`]): an
    /// embedding's rows, a lane's modulation.
    Gathered(Dtype),
    /// One element every row reads (a layer's scale): a scalar parameter.
    One(Dtype),
    /// One element a row, its own (a position): a scalar parameter.
    Each(Dtype),
}

impl In {
    const fn dtype(self) -> Dtype {
        match self {
            In::Rows(d)
            | In::Shared(d)
            | In::Tiled(d)
            | In::Gathered(d)
            | In::One(d)
            | In::Each(d) => d,
        }
    }

    /// One row of `n` elements every row reads.
    pub(crate) fn shared(dtype: Dtype, n: u32) -> In {
        if n.is_multiple_of(skeleton::VEC_WIDTH) {
            In::Shared(dtype)
        } else {
            In::Tiled(dtype)
        }
    }

    const fn scalar(self) -> bool {
        matches!(self, In::One(_) | In::Each(_))
    }

    /// How the skeleton reads it.
    fn stored(self) -> Option<Stored> {
        match (self.scalar(), self.dtype()) {
            (_, Dtype::Bf16) => Some(Stored::Bf16),
            (_, Dtype::F32) => Some(Stored::F32),
            (true, Dtype::I32) => Some(Stored::I32),
            _ => None,
        }
    }
}

/// How a region's result is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Out {
    /// Each row its own.
    Rows(Dtype),
}

impl Out {
    const fn dtype(self) -> Dtype {
        match self {
            Out::Rows(d) => d,
        }
    }

    fn stored(self) -> Option<Stored> {
        match self.dtype() {
            Dtype::Bf16 => Some(Stored::Bf16),
            Dtype::F32 => Some(Stored::F32),
            _ => None,
        }
    }
}

/// Whether a scheduled body is purely pointwise and eligible for the
/// Universal Loop Floor at arbitrary widths.
fn is_pointwise(body: &Body) -> bool {
    body.passes == 1 && !body.shares && body.table == 0 && !body.source.contains("reduce_")
}

/// [`skeleton::per`] of rows whose parameters are stored as `ins`, or why the
/// vectors of 8 hold not all of them.
fn per(width: u32, ins: &[In]) -> Result<u32, Error> {
    if let Some(k) = ins.iter().position(|form| matches!(form, In::Tiled(_))) {
        return Err(refuse(
            OP,
            format!("parameter {k} repeats within a vector of 8"),
        ));
    }
    skeleton::per(OP, width)
}

/// Why the skeleton does not take a region: the condition it breaks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal(String);

impl core::fmt::Display for Refusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refusal {}

fn refusal(why: impl Into<String>) -> Refusal {
    Refusal(why.into())
}

/// Whether the row skeleton takes `region`, its parameters stored as `ins`
/// and its results as `outs`; the condition it breaks where it does not.
pub fn supports(region: &Region, ins: &[In], outs: &[Out]) -> Result<(), Refusal> {
    if ins.len() != region.params.len() || outs.len() != region.results.len() {
        return Err(refusal(format!(
            "the region has {} parameter(s) and {} result(s), and {} and {} planes were given",
            region.params.len(),
            region.results.len(),
            ins.len(),
            outs.len()
        )));
    }
    if ins.is_empty() || outs.is_empty() {
        return Err(refusal(
            "a region of no parameter or no result: the skeleton reads and writes planes",
        ));
    }
    if ins.len() > MAX_PARAMS {
        return Err(refusal(format!(
            "a region of {} parameters, past the {MAX_PARAMS} one kernel reads",
            ins.len()
        )));
    }
    if outs.len() > MAX_PARAMS {
        return Err(refusal(format!(
            "a region of {} results, past the {MAX_PARAMS} one kernel writes",
            outs.len()
        )));
    }
    for (k, form) in ins.iter().enumerate() {
        if form.stored().is_none() {
            return Err(refusal(format!(
                "parameter {k} is stored {:?}, and the skeleton's rows are bf16 or f32 (a scalar's \
                 also i32)",
                form.dtype()
            )));
        }
        let scalar = region.params[k] == Shape::Scalar;
        if form.scalar() != scalar {
            return Err(refusal(format!(
                "parameter {k} is stored as {form:?}, and the region's is {}",
                if scalar { "a scalar" } else { "a row" }
            )));
        }
    }
    for (k, out) in outs.iter().enumerate() {
        if out.stored().is_none() {
            return Err(refusal(format!(
                "result {k} is stored {:?}, and the skeleton's results are bf16 or f32",
                out.dtype()
            )));
        }
    }
    if let Err(why) = region.types() {
        return Err(refusal(format!("the region is not one row: {why}")));
    }
    let body = Body::of(region)?;
    if let Err(why) = per(region.width, ins) {
        if is_pointwise(&body) && region.width > 0 {
            return Ok(());
        }
        return Err(refusal(why.to_string()));
    }
    heads(region)
}

/// Whether each head `region` reduces over is a power-of-two run of the
/// threads a row of its width takes (`reduce_sum_heads`): its vectors of 8
/// divide the row's lanes.
fn heads(region: &Region) -> Result<(), Refusal> {
    let lanes = skeleton::lanes(region.width);
    for (at, op) in region.ops.iter().enumerate() {
        let Op::ReduceHeads(_, _, head) = *op else {
            continue;
        };
        let seg = head / 8;
        if !seg.is_power_of_two() || !lanes.is_multiple_of(seg) {
            return Err(refusal(format!(
                "op {at} reduces heads {head} wide, which the {lanes} threads of a {}-wide row \
                 do not split evenly",
                region.width
            )));
        }
    }
    Ok(())
}

/// A generated kernel: `body` in the row skeleton over `ins` parameters and
/// `outs` results, rows `width` wide, packed in blocks and (where a row is
/// narrower than a block, or a later pass reads a parameter of its own)
/// spread a row a block, each fire taking the one its rows want
/// ([`Schedule::of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Synthesized {
    kernel: &'static Kernel,
    spread: Option<&'static Kernel>,
    /// Set during `load()` if the packed tile spilled to HIP private scratch
    /// while the narrower `spread` tile (`per == 1`) compiled spill-free.
    force_spread: bool,
    ins: usize,
    outs: usize,
    width: u32,
    /// The parameters (by bit) the skeleton reads one element of.
    ones: u32,
    /// How the skeleton reads each parameter.
    stored: [Stored; MAX_PARAMS],
    /// How the skeleton writes each result.
    out_stored: [Stored; MAX_PARAMS],
    /// The shared memory its body takes beside the skeleton.
    shared: Shared,
    /// Whether this kernel fires the Universal Loop Floor.
    universal: bool,
    /// Whether in-place aliasing is forbidden.
    read_only: bool,
    /// Number of Tier 2 `SpecScalar` values carried in `struct Body`.
    spec_count: usize,
    /// Canonical 32-bit wire bits of Tier 2 `SpecScalar` values passed at launch.
    spec_bits: [u32; MAX_SPECS],
}

/// The most parameters (or results) one generated kernel reads/writes.
const MAX_PARAMS: usize = 32;

/// The kernel for `region` (one [`supports`] takes) over parameters stored
/// as `ins` and `outs` bf16 results: its body printed ([`Body::of`]), then
/// [`synth_body`]. Nothing compiles here; [`Synthesized::load`] does.
pub fn synth(region: &Region, ins: &[In], outs: usize) -> Result<Synthesized, Error> {
    let out_forms = vec![Out::Rows(Dtype::Bf16); outs];
    synth_typed(region, ins, &out_forms)
}

/// The kernel for `region` over parameters stored as `ins` and results stored
/// as `outs` (`Dtype::Bf16` or `Dtype::F32`).
pub fn synth_typed(region: &Region, ins: &[In], outs: &[Out]) -> Result<Synthesized, Error> {
    synth_typed_aliased(region, ins, outs, false)
}

/// [`synth_typed`] with explicit control over in-place input/output aliasing.
pub fn synth_typed_aliased(
    region: &Region,
    ins: &[In],
    outs: &[Out],
    allow_alias: bool,
) -> Result<Synthesized, Error> {
    let body = Body::of(region).map_err(|why| refuse(OP, why.to_string()))?;
    synth_body_typed(&body, ins, outs, region.width, allow_alias)
}

/// The kernel for `body` (a body in the row skeleton's hook form) over
/// parameters stored as `ins` and `outs` bf16 results, rows `width` wide: the
/// same one for every call with the same body and shape. Nothing compiles
/// here; [`Synthesized::load`] does.
pub fn synth_body(body: &Body, ins: &[In], outs: usize, width: u32) -> Result<Synthesized, Error> {
    let out_forms = vec![Out::Rows(Dtype::Bf16); outs];
    synth_body_typed(body, ins, &out_forms, width, false)
}

/// [`synth_body`] with typed output planes (`Bf16`/`F32`) and optional in-place
/// aliasing.
pub fn synth_body_typed(
    body: &Body,
    ins: &[In],
    outs: &[Out],
    width: u32,
    allow_alias: bool,
) -> Result<Synthesized, Error> {
    if ins.is_empty() || outs.is_empty() {
        return Err(refuse(OP, "a region of no parameter or no result"));
    }
    if ins.len() > MAX_PARAMS || outs.len() > MAX_PARAMS {
        return Err(refuse(OP, "a region of more than 32 parameters or results"));
    }
    let ones = (0u32..)
        .zip(ins)
        .filter(|(_, form)| form.scalar())
        .fold(0u32, |mask, (k, _)| mask | 1 << k);
    let mut stored = [Stored::Bf16; MAX_PARAMS];
    for (k, form) in ins.iter().enumerate() {
        stored[k] = form.stored().ok_or_else(|| {
            refuse(
                OP,
                format!(
                    "parameter {k} is stored {:?}, which the skeleton does not read",
                    form.dtype()
                ),
            )
        })?;
    }
    let mut out_stored = [Stored::Bf16; MAX_PARAMS];
    for (k, form) in outs.iter().enumerate() {
        out_stored[k] = form.stored().ok_or_else(|| {
            refuse(
                OP,
                format!(
                    "result {k} is stored {:?}, which the skeleton does not write",
                    form.dtype()
                ),
            )
        })?;
    }
    let read_only = !allow_alias;
    let spec_count = body.specs.len();
    if spec_count > MAX_SPECS {
        return Err(refuse(
            OP,
            format!("region requires {spec_count} SpecScalars (max {MAX_SPECS})"),
        ));
    }
    let mut spec_bits = [0u32; MAX_SPECS];
    for (i, s) in body.specs.iter().enumerate() {
        spec_bits[i] = s.to_bits();
    }
    let root = unit(body)?;
    let per = match per(width, ins) {
        Ok(per) => per,
        Err(why) => {
            if is_pointwise(body) && width > 0 {
                let kernel = crate::kernels_cuda::jit::generated(
                    root,
                    &skeleton::universal_entrypoint(
                        BODY,
                        &stored[..ins.len()],
                        &out_stored[..outs.len()],
                        ones,
                        read_only,
                    ),
                );
                return Ok(Synthesized {
                    kernel,
                    spread: None,
                    force_spread: false,
                    ins: ins.len(),
                    outs: outs.len(),
                    width,
                    ones,
                    stored,
                    out_stored,
                    shared: Shared::default(),
                    universal: true,
                    read_only,
                    spec_count,
                    spec_bits,
                });
            }
            return Err(why);
        }
    };
    // Packed rows run the packed body where there is one.
    let packed_root = body
        .packed
        .as_deref()
        .map(unit)
        .transpose()?
        .unwrap_or(root);
    let streamed = |per| {
        if allow_alias || fits(&stored[..ins.len()], ones, &out_stored[..outs.len()], per) {
            0
        } else {
            (0u32..)
                .zip(ins)
                .filter(|(_, form)| !form.scalar())
                .fold(0u32, |mask, (k, _)| mask | 1 << k)
        }
    };
    let stream = streamed(per);
    let late = if allow_alias {
        0
    } else {
        body.late & !ones & !stream
    };
    let laid = |schedule| {
        let per = (width / skeleton::VEC_WIDTH).div_ceil(skeleton::laned(width, schedule));
        let stream = streamed(per);
        crate::kernels_cuda::jit::generated(
            if schedule == Schedule::Packed {
                packed_root
            } else {
                root
            },
            &skeleton::entrypoint(
                BODY,
                width,
                per,
                &stored[..ins.len()],
                &out_stored[..outs.len()],
                (
                    ones,
                    if schedule == Schedule::Packed {
                        late
                    } else {
                        0
                    },
                    stream,
                ),
                read_only,
                schedule,
            ),
        )
    };
    let spread = (skeleton::block(width, Schedule::Spread)
        != skeleton::block(width, Schedule::Packed)
        || late != 0
        || body.packed.is_some())
    .then(|| laid(Schedule::Spread));
    Ok(Synthesized {
        kernel: laid(Schedule::Packed),
        spread,
        force_spread: false,
        ins: ins.len(),
        outs: outs.len(),
        width,
        ones,
        stored,
        out_stored,
        shared: Shared {
            table: body.table,
            shares: body.shares,
        },
        universal: false,
        read_only,
        spec_count,
        spec_bits,
    })
}

/// The vectors of 8 a thread holds of every plane at most: past them a row
/// no longer stays in its registers (five planes at the widest row, more
/// as the row narrows), and the skeleton streams its row parameters.
const RESIDENT: u32 = 5 * skeleton::MAX_PER;

/// Whether the planes of a kernel (its row parameters as stored, an f32 row
/// two planes' worth, and its results), `per` vectors of 8 a thread each,
/// stay in a thread's registers.
fn fits(stored: &[Stored], ones: u32, out_stored: &[Stored], per: u32) -> bool {
    let in_planes: u32 = (0u32..)
        .zip(stored)
        .filter(|(k, _)| (ones >> k) & 1 == 0)
        .map(|(_, form)| if *form == Stored::F32 { 2 } else { 1 })
        .sum();
    let out_planes: u32 = out_stored
        .iter()
        .map(|form| if *form == Stored::F32 { 2 } else { 1 })
        .sum();
    (in_planes + out_planes).saturating_mul(per) <= RESIDENT
}

/// The generated unit of `body`: one a body hash, for the life of the
/// process.
fn unit(body: &Body) -> Result<Root, Error> {
    static UNITS: OnceLock<Mutex<HashMap<u64, Root>>> = OnceLock::new();
    let text = format!(
        "// A generated row kernel: region body {:016x}.\n\
         #include \"elemwise/skeleton.hip\"\n\n\
         namespace pie::synth {{\n\n{}\n}}\n",
        body.hash, body.source
    );
    let mut units = UNITS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .expect("generated unit table lock poisoned");
    if let Some(root) = units.get(&body.hash) {
        return if root.text == text {
            Ok(*root)
        } else {
            Err(refuse(
                OP,
                format!(
                    "two bodies of different source share the hash {:016x}",
                    body.hash
                ),
            ))
        };
    }
    let file: &'static str = Box::leak(format!("synth/{:016x}.hip", body.hash).into_boxed_str());
    let root = Root::generated(file, Box::leak(text.into_boxed_str()));
    units.insert(body.hash, root);
    Ok(root)
}

impl Synthesized {
    #[must_use]
    pub const fn kernel(self) -> &'static Kernel {
        self.kernel
    }

    /// Compiles the kernel (or reads it from the disk cache) and loads it on
    /// the current device: what a fire of it needs done first. If the packed
    /// tile spills to HIP scratch while a narrower `spread` tile loads
    /// spill-free, switches all launches to `spread`.
    pub fn load(&mut self) -> Result<(), Error> {
        if let Some(spread) = self.spread {
            spread.load()?;
        }
        if let Err(err) = self.kernel.load() {
            if self.spread.is_some() && err.to_string().contains("scratch") {
                self.force_spread = true;
                return Ok(());
            }
            return Err(err);
        }
        Ok(())
    }

    /// Fires the kernel over `rows` rows, the stage window's live ones
    /// (`ctx.stage()`) where one is armed: `ins[k]` is the region's
    /// parameter `k` and `outs[k]` its result `k`, each a 16-byte aligned
    /// plane of the dtype the kernel was made for (a scalar parameter's,
    /// [`In::One`] or [`In::Each`], its element, any alignment), no result
    /// over a parameter. Refused unless [`Synthesized::load`] loaded it on
    /// this device.
    pub fn fire(self, ctx: &Ctx, ins: &[Plane], outs: &[Plane], rows: u32) -> Result<(), Error> {
        self.fire_parts(ctx, ins, outs, rows, 1)
    }

    /// [`Synthesized::fire`] over `rows` rows of planes each `parts` of the
    /// kernel's rows wide (a row of heads, the kernel's row one head): a
    /// row's planes cut into `parts` rows of the kernel's, a scalar
    /// parameter's element (a position) read by every part of its row.
    pub fn fire_parts(
        self,
        ctx: &Ctx,
        ins: &[Plane],
        outs: &[Plane],
        rows: u32,
        parts: u32,
    ) -> Result<(), Error> {
        let schedule = Schedule::of(
            self.width,
            rows.saturating_mul(parts),
            ctx.multiprocessors("synth.fire")?,
        );
        self.fire_laid(ctx, ins, outs, (rows, parts), schedule)
    }

    /// [`Synthesized::fire_parts`] under `schedule` (packed where the
    /// kernel has no spread form): what a bench sets each against.
    pub fn fire_laid(
        self,
        ctx: &Ctx,
        ins: &[Plane],
        outs: &[Plane],
        (rows, parts): (u32, u32),
        schedule: Schedule,
    ) -> Result<(), Error> {
        let (kernel, schedule) = match (schedule, self.spread, self.force_spread) {
            (_, Some(spread), true) | (Schedule::Spread, Some(spread), false) => {
                (spread, Schedule::Spread)
            }
            _ => (self.kernel, Schedule::Packed),
        };
        if ins.len() != self.ins || outs.len() != self.outs {
            return Err(refuse(
                OP,
                format!(
                    "the kernel takes {} parameter and {} result planes and the fire passes \
                     {} and {}",
                    self.ins,
                    self.outs,
                    ins.len(),
                    outs.len()
                ),
            ));
        }
        if self.read_only
            && outs
                .iter()
                .any(|out| ins.iter().any(|input| input.base() == out.base()))
        {
            return Err(refuse(
                OP,
                "a result lands over a parameter, and a generated kernel reads its parameters \
                 read-only",
            ));
        }
        if !kernel.is_loaded() {
            return Err(refuse(
                OP,
                format!(
                    "`{}` is not loaded on this device: a generated kernel is loaded with its \
                     model, never by a fire",
                    kernel.file
                ),
            ));
        }
        let body_arg = if self.spec_count == 0 {
            ArgValue::of(&NO_FIELDS)
        } else {
            ArgValue::of_slice(&self.spec_bits[..self.spec_count])
        };
        if self.universal {
            return skeleton::fire_universal(
                ctx,
                OP,
                kernel,
                body_arg,
                ins,
                outs,
                (rows, parts),
                self.width,
            );
        }
        skeleton::fire(
            ctx,
            OP,
            kernel,
            body_arg,
            (ins, &self.stored[..self.ins]),
            (outs, &self.out_stored[..self.outs]),
            (rows, parts),
            self.width,
            self.ones,
            self.shared,
            schedule,
        )
    }
}
