//! The host side every kernels-slang entry speaks: a kernel is a `Fire` (a
//! unit, an instantiation's entrypoint, its geometry) and its arguments in
//! binding order, buffers first, then the scalars its `PIE_PARAMS` block
//! declares. An engine implements `Encode` over its own device.

use dtype::Dtype;

use crate::kernels_slang::error::Error;
use crate::kernels_slang::tensor::Comm;

pub const ABSENT: u32 = u32::MAX;

/// The architecture tier an instantiation is built at: a build variant of
/// one entry name, never part of the name.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Tier {
    #[default]
    Baseline,
    /// Subgroup operations.
    Subgroup,
    /// Half-precision arithmetic.
    Fp16,
    /// Cooperative matrices.
    Coopmat,
    /// Cooperative matrices of bf16 values.
    Bf16Matrix,
}

impl Tier {
    pub const ALL: [Self; 5] = [
        Self::Baseline,
        Self::Subgroup,
        Self::Fp16,
        Self::Coopmat,
        Self::Bf16Matrix,
    ];

    /// Whether it multiplies by cooperative matrices, of bf16 or of halves.
    #[must_use]
    pub const fn multiplies(self) -> bool {
        matches!(self, Self::Coopmat | Self::Bf16Matrix)
    }

    /// The tier as `PIE_TIER` spells it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Subgroup => "subgroup",
            Self::Fp16 => "fp16",
            Self::Coopmat => "coopmat",
            Self::Bf16Matrix => "bf16matrix",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ArgValue {
    /// A plane's handle, and its element where it is a tensor of one: none
    /// of a pool's segment, whose rows are of any, or of no plane.
    Buffer(u32, Option<Dtype>),
    BufferMut(u32, Option<Dtype>),
    I32(i32),
    U32(u32),
    F32(f32),
    /// That many zero u32 scalars: a fired table's rows past those a fire
    /// fills (`gather.rs_copy_runs`'s runs), laid without one argument each.
    Zeros(u32),
}

impl ArgValue {
    #[must_use]
    pub const fn kind(self) -> &'static str {
        match self {
            Self::Buffer(..) => "a buffer",
            Self::BufferMut(..) => "a writable buffer",
            Self::I32(_) => "an i32",
            Self::U32(_) => "a u32",
            Self::F32(_) => "an f32",
            Self::Zeros(_) => "zero scalars",
        }
    }
}

/// The element a kernel's module reads a storage binding as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Element {
    /// It reads none there, or moves words of any (`[Words]`).
    Any,
    /// Words, a bf16 pair, codes or bytes among them.
    Uint,
    /// Whole numbers.
    Int,
    /// f32 values.
    Float,
}

impl Element {
    /// Whether a plane of `dtype` is one the binding reads. Words say
    /// nothing of what lies in them, so of these only f32 is told apart.
    fn holds(self, dtype: Dtype) -> bool {
        match self {
            Self::Any => true,
            Self::Uint => dtype != Dtype::F32,
            Self::Int => !matches!(dtype, Dtype::F32 | Dtype::Bf16 | Dtype::F16),
            Self::Float => dtype == Dtype::F32,
        }
    }

    const fn plain(self) -> &'static str {
        match self {
            Self::Any => "anything",
            Self::Uint => "packed words",
            Self::Int => "i32",
            Self::Float => "f32",
        }
    }
}

/// Refuses `fire` where one of `args` is a plane of an element its kernel
/// reads as another (`elements`, its bindings'): it would land what no value
/// of the plane is, and say nothing.
pub fn reads(
    fire: Fire,
    elements: &[(&'static str, Element)],
    args: &[ArgValue],
) -> Result<(), Error> {
    let planes = args.iter().filter_map(|arg| match *arg {
        ArgValue::Buffer(_, dtype) | ArgValue::BufferMut(_, dtype) => Some(dtype),
        _ => None,
    });
    for (dtype, &(name, element)) in planes.zip(elements) {
        if let Some(dtype) = dtype.filter(|&dtype| !element.holds(dtype)) {
            return Err(refuse(
                fire.entrypoint,
                format!(
                    "`{name}` is bound {dtype:?} values, and the kernel reads {} there",
                    element.plain()
                ),
            ));
        }
    }
    Ok(())
}

pub trait Arg: Copy {
    fn arg(self) -> ArgValue;
}

impl Arg for i32 {
    fn arg(self) -> ArgValue {
        ArgValue::I32(self)
    }
}

impl Arg for u32 {
    fn arg(self) -> ArgValue {
        ArgValue::U32(self)
    }
}

impl Arg for f32 {
    fn arg(self) -> ArgValue {
        ArgValue::F32(self)
    }
}

/// The language an engine runs kernels-slang's modules in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// backend-vulkan.
    Spirv,
    /// backend-wgpu.
    Wgsl,
}

pub trait Encode {
    /// Dispatches `fire`: `fire.groups` workgroups of `fire.group`
    /// invocations each, as `vkCmdDispatch` and `dispatch_workgroups` take
    /// them. `groups` is a count of workgroups, never tiles times threads: a
    /// kernel that picks its tile from `SV_GroupID` fires a group a tile,
    /// and one that reads `SV_DispatchThreadID` states its invocations
    /// through [`Fire::threads`].
    fn fire(&self, fire: Fire, args: &[ArgValue]) -> Result<(), Error>;

    fn absent(&self) -> Result<ArgValue, Error>;

    /// The target this engine's modules are built for: a WGSL kernel lands
    /// bf16 a word at a time, so its host refuses what a word would tear.
    fn target(&self) -> Target;

    /// Whether what is fired builds what a load's fires bind and runs
    /// nothing.
    fn binds_only(&self) -> bool {
        false
    }

    /// The communicator this device's collectives run over; a device in
    /// no group has none.
    fn comm(&self, op: &'static str) -> Result<Comm, Error> {
        Err(Error::Unsupported { op })
    }

    /// Every rank's writes so far made visible to every rank.
    fn rendezvous(&self, _op: &'static str) -> Result<(), Error> {
        Ok(())
    }

    /// Whether the fire's row counts are constants of its commands: a host
    /// that keeps recordings of fires whose rows vary within one body reads
    /// them from per-fire data where this is false. True for a sink that
    /// keeps nothing.
    fn fixed_rows(&self) -> bool {
        true
    }

    /// Whether two arguments of one fire may bind overlapping views of a
    /// buffer: false where the host's API refuses them (a browser's
    /// WebGPU), where a kernel reading one value at two arguments takes
    /// its form that reads it through one binding.
    fn binds_overlap(&self) -> bool {
        true
    }

    /// The sink's naming side, where it names kernels and fires none: a
    /// host that picks its kernel by the rows of a fire then states every
    /// kernel its widths allow ([`Naming::either`]) and fires nothing.
    fn naming(&self) -> Option<&dyn Naming> {
        None
    }
}

/// A sink that takes the kernels a load can fire, before any fire states
/// its rows.
pub trait Naming {
    /// One dispatch a host makes with whichever of `alternatives` its rows
    /// pick, `planes` the arguments they all take first: each is held to the
    /// elements it reads there, as a fire's are ([`reads`]).
    fn either(&self, alternatives: &[Fire], planes: &[ArgValue]) -> Result<(), Error>;

    /// Opens the ways a host goes by a fire's rows, each a run of
    /// dispatches: what is named until [`Naming::or`] or [`Naming::join`]
    /// is the first way.
    fn fork(&self);

    /// Ends one way and opens the next.
    fn or(&self);

    /// Ends the last way: a fire makes the dispatches of one of them, so
    /// the host counts as the longest and names the kernels of all.
    fn join(&self);

    /// The most rows a fire of the load may bring: a host whose dispatches
    /// grow with a fire's rows counts at these, not at the naming fire's.
    fn most_rows(&self) -> u32;
}

/// Every kernel `pick` answers over `breaks`, the row counts its answer
/// changes at: each once, in the order first met.
pub fn every(
    breaks: &[u32],
    pick: impl Fn(u32) -> Result<Fire, Error>,
) -> Result<Vec<Fire>, Error> {
    let mut all: Vec<Fire> = Vec::with_capacity(breaks.len());
    for &rows in breaks {
        distinct(&mut all, pick(rows)?);
    }
    Ok(all)
}

/// `fire` joins `all` unless its kernel is already there: a kernel is its
/// entry at its tier, whatever grid it launches.
pub(crate) fn distinct(all: &mut Vec<Fire>, fire: Fire) {
    if !all
        .iter()
        .any(|held| held.entrypoint == fire.entrypoint && held.tier == fire.tier)
    {
        all.push(fire);
    }
}

/// The row counts a product's kernel is asked at to name every one a load of
/// at most `capacity` rows runs: 1, and both sides of each of `turns`, the
/// counts the chooser says its answer may change at.
pub(crate) fn asked(turns: &[u32], capacity: u32) -> Vec<u32> {
    let sides = turns
        .iter()
        .flat_map(|&turn| [turn.saturating_sub(1), turn]);
    let mut rows: Vec<u32> = sides
        .filter(|&rows| rows > 1 && rows <= capacity)
        .chain([1])
        .collect();
    rows.sort_unstable();
    rows.dedup();
    rows
}

pub type Ctx<'a> = dyn Encode + 'a;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fire {
    pub file: &'static str,

    pub entrypoint: &'static str,

    pub tier: Tier,

    pub groups: [u32; 3],

    pub group: [u32; 3],
}

impl Fire {
    #[must_use]
    pub const fn at(file: &'static str, entrypoint: &'static str) -> Self {
        Self {
            file,
            entrypoint,
            tier: Tier::Baseline,
            groups: [1, 1, 1],
            group: [1, 1, 1],
        }
    }

    #[must_use]
    pub const fn tier(mut self, tier: Tier) -> Self {
        self.tier = tier;
        self
    }

    #[must_use]
    pub const fn groups(mut self, groups: [u32; 3]) -> Self {
        self.groups = groups;
        self
    }

    #[must_use]
    pub const fn group(mut self, group: [u32; 3]) -> Self {
        self.group = group;
        self
    }

    #[must_use]
    pub const fn threads(mut self, lanes: [u32; 3], group: [u32; 3]) -> Self {
        self.group = group;
        let mut i = 0;
        while i < 3 {
            let extent = if group[i] == 0 { 1 } else { group[i] };
            self.groups[i] = lanes[i].div_ceil(extent);
            i += 1;
        }
        self
    }

    #[must_use]
    pub fn apply<G: Geometry>(self, g: G) -> Self {
        g.apply_to(self)
    }
}

pub trait Geometry {
    #[must_use]
    fn apply_to(self, fire: Fire) -> Fire;
}

impl Geometry for [u32; 3] {
    fn apply_to(self, fire: Fire) -> Fire {
        fire.threads(self, fire.group)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub lanes: [u32; 3],

    pub group: [u32; 3],
}

impl Grid {
    #[must_use]
    pub const fn of(lanes: [u32; 3], group: [u32; 3]) -> Self {
        Self { lanes, group }
    }
}

/// The workgroup width a flat grid is laid at ([`flat_grid`]).
pub const FLAT_GROUP: u32 = 256;

/// Lanes a flat grid's x axis carries before it spills into y:
/// `PIE_FLAT_SPAN` in `prim/flat.slang`, 32768 workgroups of
/// [`FLAT_GROUP`], under the 65535 a dimension may launch.
pub const FLAT_SPAN: u32 = 32_768 * FLAT_GROUP;

/// The grid that walks `lanes` lanes of a flat kernel, groups of
/// [`FLAT_GROUP`]: along x where its groups fit one dimension (65535, the
/// most wgpu and many Vulkan drivers launch), else rows of [`FLAT_SPAN`]
/// over y, the kernel reading its lane as `PIE_FLAT_LANE`.
#[must_use]
pub fn flat_grid(lanes: u32) -> Grid {
    if lanes <= 65_535 * FLAT_GROUP {
        Grid::of([lanes, 1, 1], [FLAT_GROUP, 1, 1])
    } else {
        Grid::of(
            [FLAT_SPAN, lanes.div_ceil(FLAT_SPAN), 1],
            [FLAT_GROUP, 1, 1],
        )
    }
}

impl Geometry for Grid {
    fn apply_to(self, fire: Fire) -> Fire {
        fire.threads(self.lanes, self.group)
    }
}

pub fn elementwise(op: &'static str, width: u32, rows: u32) -> Result<[u32; 3], Error> {
    nonzero(op, "width", width)?;
    nonzero(op, "rows", rows)?;
    let n = u64::from(width) * u64::from(rows);
    let n = u32::try_from(n).map_err(|_| {
        refuse(
            op,
            format!("the grid will not launch: {width} x {rows} lanes"),
        )
    })?;
    Ok([n, 1, 1])
}

pub fn elementwise_rows(op: &'static str, width: u32, rows: u32) -> Result<[u32; 3], Error> {
    nonzero(op, "width", width)?;
    nonzero(op, "rows", rows)?;
    Ok([width, rows, 1])
}

pub fn head_grid(
    op: &'static str,
    head_dim: u32,
    heads: u32,
    depth: u32,
) -> Result<[u32; 3], Error> {
    Ok([
        nonzero(op, "the head width", head_dim)?,
        nonzero(op, "heads", heads)?,
        nonzero(op, "tokens", depth)?,
    ])
}

#[must_use]
pub const fn head_group(grid: [u32; 3]) -> [u32; 3] {
    [grid[0], 1, 1]
}

pub(crate) fn refuse(op: &'static str, detail: impl Into<String>) -> Error {
    Error::Backend {
        op,
        detail: detail.into(),
    }
}

pub(crate) fn nonzero(op: &'static str, axis: &'static str, v: u32) -> Result<u32, Error> {
    if v == 0 {
        return Err(refuse(op, format!("`{axis}` is zero")));
    }
    Ok(v)
}

/// The instantiation named `name`, as the census spells it.
pub(crate) fn instantiated(op: &'static str, name: String) -> Result<&'static str, Error> {
    crate::kernels_slang::CENSUS
        .iter()
        .find(|(_, n, _, _)| *n == name)
        .map(|(_, n, _, _)| *n)
        .ok_or_else(|| refuse(op, format!("no kernel is instantiated as `{name}`")))
}

pub(crate) fn stated(op: &'static str, v: u32) -> Result<i32, Error> {
    i32::try_from(v).map_err(|_| refuse(op, format!("{v} does not fit the shader's int")))
}

macro_rules! dtype_dispatch {
    ($op:expr, $dtype:expr, { $($stamped:ident => $arm:expr),+ $(,)? }) => {
        match $dtype {
            $(::dtype::Dtype::$stamped => $arm,)+
            other => {
                return Err(crate::kernels_slang::error::Error::DtypeUnsupported {
                    op: $op,
                    dtype: other,
                });
            }
        }
    };
}

pub(crate) use dtype_dispatch;
