use crate::kernels_metal::error::Error;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ArgValue {
    Buffer(u32),
    BufferMut(u32),
    I32(i32),
    U32(u32),
    F32(f32),
    Usize(u64),
    /// A small table of f32s the shader reads as a `constant float*`
    /// (copied in with `setBytes`, so at most 4 KiB).
    F32s(&'static [f32]),
}

impl ArgValue {
    #[must_use]
    pub const fn kind(self) -> &'static str {
        match self {
            Self::Buffer(_) => "a buffer",
            Self::BufferMut(_) => "a writable buffer",
            Self::I32(_) => "an i32",
            Self::U32(_) => "a u32",
            Self::F32(_) => "an f32",
            Self::Usize(_) => "a usize",
            Self::F32s(_) => "an f32 table",
        }
    }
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

impl Arg for u64 {
    fn arg(self) -> ArgValue {
        ArgValue::Usize(self)
    }
}

pub trait Encode {
    fn fire(&self, fire: Fire, args: &[ArgValue]) -> Result<(), Error>;

    fn absent(&self) -> Result<ArgValue, Error>;

    /// Has the GPU raise the hand-off event to `stamp` once everything fired
    /// so far has run, so another engine waiting on it may start. Only a live
    /// encode can hand work off; a tape or an indirect command buffer cannot.
    fn signal(&self, stamp: u64) -> Result<(), Error> {
        let _ = stamp;
        Err(Error::Unsupported {
            op: "handoff.signal",
        })
    }

    /// Has the GPU hold everything fired after this until the hand-off event
    /// reaches `stamp`.
    fn wait(&self, stamp: u64) -> Result<(), Error> {
        let _ = stamp;
        Err(Error::Unsupported { op: "handoff.wait" })
    }

    /// Runs `then` once the frame this encodes into is committed; a frame
    /// dropped uncommitted never runs it.
    fn on_commit(&self, then: Box<dyn FnOnce() + Send>) -> Result<(), Error> {
        drop(then);
        Err(Error::Unsupported {
            op: "handoff.on_commit",
        })
    }

    /// Splits the frame at the tensor-parallel exchange `seq` of the group the
    /// engine attached: the GPU signals once everything fired so far ran, and
    /// what is fired after runs once every peer's slot of the exchange is
    /// written. Only a live engine encode with a group can.
    fn exchange(&self, seq: u64) -> Result<(), Error> {
        let _ = seq;
        Err(Error::Unsupported {
            op: "collective.exchange",
        })
    }

    /// Whether the buffer open now ends faulted, asked from any thread.
    /// Only a live encode can.
    fn watch_open(&self) -> Result<Box<dyn Fn() -> bool + Send>, Error> {
        Err(Error::Unsupported {
            op: "collective.watch_open",
        })
    }

    /// Whether one more [`Encode::commit_ahead`] would wait on the queue for
    /// a buffer to finish.
    fn queue_full(&self) -> bool {
        false
    }

    /// Whether [`Encode::fire`] waits for the GPU to run each dispatch
    /// before it returns (the kernel profile times each one so): a kernel
    /// that spins on a word only the encoding thread stores must find it
    /// stored before it is fired, or the fire never returns to store it.
    fn waits_each_fire(&self) -> bool {
        false
    }

    /// Commits work encoded so far without waiting for it, going on in a
    /// fresh buffer. Only a live encode can.
    fn commit_ahead(&self) -> Result<(), Error> {
        Err(Error::Unsupported {
            op: "collective.commit_ahead",
        })
    }

    /// A ticket for a held fill's host writes: released once they are done
    /// ([`crate::device::ctx::HostRelease::release`]). Nothing waits on it
    /// until [`Encode::await_host_fills`]. Only a live encode can.
    fn host_fill_ticket(&self) -> Result<crate::device::ctx::HostRelease, Error> {
        Err(Error::Unsupported {
            op: "collective.host_fill_ticket",
        })
    }

    /// Holds the work encoded after this until every ticket issued so far
    /// is released: a kernel reading weight cache slots through plain
    /// pointers sees the host's writes past it. Nothing to wait on where no
    /// ticket is outstanding.
    fn await_host_fills(&self) -> Result<(), Error> {
        Ok(())
    }

    /// Commits work encoded so far and waits for GPU completion so unified-memory
    /// host/SHM collectives see coherent bytes before continuing in a fresh command
    /// buffer.
    fn sync_for_host(&self) -> Result<(), Error> {
        Err(Error::Unsupported {
            op: "collective.sync_for_host",
        })
    }

    /// [`Encode::sync_for_host`] where a fence kernel fired last publishes
    /// `value` to the host word at `word`: waits for the word.
    fn sync_for_host_until(&self, word: std::ptr::NonNull<u32>, value: u32) -> Result<(), Error> {
        let _ = (word, value);
        self.sync_for_host()
    }
}

pub type Ctx<'a> = dyn Encode + 'a;

/// Typed Metal `[[function_constant(n)]]` specialization value carried on [`Fire`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FunctionConst {
    Bool(bool),
    U32(u32),
    I32(i32),
    /// IEEE-754 `f32` bit pattern (`f32::to_bits`).
    F32Bits(u32),
    U64(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fire {
    pub file: &'static str,

    pub entrypoint: &'static str,

    pub stamp: &'static str,

    pub lanes: [u32; 3],

    pub group: [u32; 3],

    /// Where an encoder that launches a grid a buffer holds finds this fire's
    /// threadgroup counts (three u32, of `group` threads each), written by an
    /// earlier fire of the frame; one that cannot launches `lanes`, which the
    /// kernel takes as well.
    pub indirect: Option<Indirect>,

    /// The kv planes' page strides in bytes, keys then values, as function
    /// constants 0 and 1 (`kernels/prim/kv_page.h`): fixed for a loaded
    /// model, so the pipeline is specialized once and the kernel folds them.
    pub page_strides: Option<[u64; 2]>,

    /// General `[[function_constant(index)]]` specialization pairs from `.poem`
    /// `configure(call, dev)` (`LaunchPass::constants`), applied onto
    /// `MTLFunctionConstantValues` during pipeline build.
    pub function_constants: &'static [(u32, FunctionConst)],

    /// The bytes of the kernel's `[[threadgroup(0)]]` block, set at
    /// dispatch (0: the kernel declares none): a kernel whose threadgroup
    /// arrays are sized by what it runs, not by a constant.
    pub threadgroup_bytes: u32,
}

/// Three u32 threadgroup counts at `offset` bytes into the buffer `buf` binds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Indirect {
    pub buf: u32,
    pub offset: u32,
}

impl Fire {
    #[must_use]
    pub const fn at(file: &'static str, entrypoint: &'static str) -> Self {
        Self {
            file,
            entrypoint,
            stamp: "",
            lanes: [0, 0, 0],
            group: [0, 0, 0],
            indirect: None,
            page_strides: None,
            function_constants: &[],
            threadgroup_bytes: 0,
        }
    }

    /// Sets general `[[function_constant(n)]]` values for pipeline specialization.
    #[must_use]
    pub const fn function_constants(mut self, constants: &'static [(u32, FunctionConst)]) -> Self {
        self.function_constants = constants;
        self
    }

    /// Sets the kernel's `[[threadgroup(0)]]` block to `bytes` at dispatch
    /// ([`Fire::threadgroup_bytes`]).
    #[must_use]
    pub const fn threadgroup_bytes(mut self, bytes: u32) -> Self {
        self.threadgroup_bytes = bytes;
        self
    }

    /// Specializes the pipeline on the kv planes' page strides
    /// ([`Fire::page_strides`]).
    #[must_use]
    pub const fn page_strides(mut self, strides: [u64; 2]) -> Self {
        self.page_strides = Some(strides);
        self
    }

    /// Launches the threadgroup counts `buf` holds at `offset` where the
    /// encoder can ([`Fire::indirect`]).
    #[must_use]
    pub const fn indirect(mut self, buf: u32, offset: u32) -> Self {
        self.indirect = Some(Indirect { buf, offset });
        self
    }

    #[must_use]
    pub const fn stamp(mut self, stamp: &'static str) -> Self {
        self.stamp = stamp;
        self
    }

    #[must_use]
    pub const fn lanes(mut self, lanes: [u32; 3]) -> Self {
        self.lanes = lanes;
        self
    }

    #[must_use]
    pub const fn group(mut self, group: [u32; 3]) -> Self {
        self.group = group;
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
        fire.lanes(self)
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

    /// The threadgroups the grid launches.
    #[must_use]
    pub fn groups(&self) -> u64 {
        (0..3)
            .map(|at| u64::from(self.lanes[at].div_ceil(self.group[at].max(1))))
            .product()
    }
}

impl Geometry for Grid {
    fn apply_to(self, fire: Fire) -> Fire {
        fire.lanes(self.lanes).group(self.group)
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

/// A refusal of the shape or storage itself: no fire of it has a kernel.
pub(crate) fn unstamped(op: &'static str, detail: impl Into<String>) -> Error {
    Error::Unstamped {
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

pub(crate) fn stated(op: &'static str, v: u32) -> Result<i32, Error> {
    i32::try_from(v).map_err(|_| refuse(op, format!("{v} does not fit the shader's int")))
}

macro_rules! dtype_dispatch {
    ($op:expr, $dtype:expr, { $($stamped:ident => $arm:expr),+ $(,)? }) => {
        match $dtype {
            $(::dtype::Dtype::$stamped => $arm,)+
            other => {
                return Err(crate::kernels_metal::error::Error::DtypeUnsupported {
                    op: $op,
                    dtype: other,
                });
            }
        }
    };
}

pub(crate) use dtype_dispatch;
