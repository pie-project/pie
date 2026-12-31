//! A one-kernel test bench: host arrays in, one lowering entry emitted as
//! its own module, run on the device, host arrays out.
//!
//! Every handle is its own root. A handle a kernel reads before writing is a
//! parameter; every handle it writes is a result, copied back over the host
//! array. Kernel tests compare those against a host reference.
//!
//! The device is opened once per process, under an exclusive `flock` on
//! `$TMPDIR/pie-xla-device.lock`: libtpu admits one process at a time, and
//! test binaries run concurrently.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::sync::{Mutex, OnceLock};

use crate::emit::{Cx, Emit, Env};
use crate::handle::Tensor;
use crate::lower::stablehlo::elem_of;
use crate::lower::stablehlo::hlo::{Func, Ty, Val, bf16_bits};
use dtype::Dtype;

use crate::pjrt::{Arg, Client, ElementType};

/// Says that this test ran nothing, and `why`: past the test harness's
/// capture, which would hide it behind the pass.
pub fn skipped(why: &str) {
    use std::io::Write as _;
    let thread = std::thread::current();
    let test = thread.name().unwrap_or("a device test");
    let _ = writeln!(std::io::stderr(), "SKIPPED {test}: no PJRT plugin: {why}");
}

/// The process's device client, or `None` (tests skip) when no plugin loads.
pub fn client() -> Option<&'static Mutex<Client>> {
    static CLIENT: OnceLock<Result<Mutex<Client>, String>> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            let lock = lock_device();
            // A chip another process holds is waited for (`PIE_XLA_OPEN_WAIT`)
            // and a wait that runs out fails the test: only a host with no
            // plugin at all skips, so a busy chip never reads as a pass.
            let client = match crate::device::open_client(None) {
                Ok(client) => client,
                Err(e) => {
                    let why = e.to_string();
                    assert!(
                        !(why.contains("lockfile") || why.contains("already in use")),
                        "the TPU stayed held by another process: {why}"
                    );
                    return Err(why);
                }
            };
            // The lock is held for the life of the process.
            std::mem::forget(lock);
            Ok(Mutex::new(client))
        })
        .as_ref()
        .map_err(|why| skipped(why))
        .ok()
}

/// Takes the process-wide device lock (see the module doc); held while the
/// returned guard lives. Reentrant within a process: a test that holds it
/// and then opens a `Device` with `PIE_XLA_LOCK=1` takes it again instead of
/// waiting on itself (`flock` on a second open file would).
pub fn lock_device() -> DeviceLock {
    let mut held = HELD.lock().expect("held lock poisoned");
    if held.0 == 0 {
        let path = std::env::temp_dir().join("pie-xla-device.lock");
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .expect("the device lock file opens");
        // SAFETY: flock on an fd we own.
        #[allow(unsafe_code)]
        let rc = unsafe { libc::flock(std::os::fd::AsRawFd::as_raw_fd(&file), libc::LOCK_EX) };
        assert_eq!(rc, 0, "flock {}", path.display());
        held.1 = Some(file);
    }
    held.0 += 1;
    DeviceLock(())
}

static HELD: Mutex<(usize, Option<std::fs::File>)> = Mutex::new((0, None));

/// A hold on the device lock; the file lock goes when the last one drops.
#[derive(Debug)]
pub struct DeviceLock(());

impl Drop for DeviceLock {
    fn drop(&mut self) {
        let mut held = HELD.lock().expect("held lock poisoned");
        held.0 -= 1;
        if held.0 == 0 {
            held.1 = None;
        }
    }
}

/// The PJRT type a plain dtype lands as.
pub fn element_type(dtype: Dtype) -> ElementType {
    match dtype {
        Dtype::F32 => ElementType::F32,
        Dtype::F16 => ElementType::F16,
        Dtype::Bf16 => ElementType::Bf16,
        Dtype::E4m3 => ElementType::F8E4m3fn,
        Dtype::E5m2 => ElementType::F8E5m2,
        Dtype::E8m0 => ElementType::F8E8m0fnu,
        Dtype::I64 => ElementType::S64,
        Dtype::I32 => ElementType::S32,
        Dtype::I16 => ElementType::S16,
        Dtype::I8 => ElementType::S8,
        Dtype::U64 => ElementType::U64,
        Dtype::U32 => ElementType::U32,
        Dtype::U16 => ElementType::U16,
        Dtype::U8 | Dtype::Bool => ElementType::U8,
        other => panic!("{other:?} is packed and lands through its bank's planes"),
    }
}

struct Array {
    dtype: Dtype,
    rows: u32,
    width: u32,
    bytes: Vec<u8>,
}

#[derive(Default)]
pub struct Bench {
    arrays: Vec<Array>,
    /// The module text of the last `run`, for a failing test to print.
    pub last_module: String,
    /// The kernel decisions a `run` lowers under (the registry's v6e
    /// defaults when unset).
    tuning: Option<crate::lower::stablehlo::tuning::Tuning>,
}

impl Bench {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Runs lower under `tuning` instead of the defaults.
    #[must_use]
    pub fn with_tuning(mut self, tuning: crate::lower::stablehlo::tuning::Tuning) -> Self {
        self.tuning = Some(tuning);
        self
    }

    /// A handle over raw little-endian bytes.
    pub fn raw(&mut self, dtype: Dtype, rows: u32, width: u32, bytes: Vec<u8>) -> Tensor {
        let ty = element_type(dtype);
        assert_eq!(
            bytes.len(),
            ty.bytes(rows as usize * width as usize),
            "{rows}x{width} {dtype:?}"
        );
        self.arrays.push(Array {
            dtype,
            rows,
            width,
            bytes,
        });
        Tensor::new(self.arrays.len() as u32 - 1, rows, width, dtype)
    }

    pub fn bf16(&mut self, rows: u32, width: u32, xs: &[f32]) -> Tensor {
        let bytes = xs
            .iter()
            .flat_map(|&x| bf16_bits(x).to_le_bytes())
            .collect();
        self.raw(Dtype::Bf16, rows, width, bytes)
    }

    pub fn f32(&mut self, rows: u32, width: u32, xs: &[f32]) -> Tensor {
        let bytes = xs.iter().flat_map(|&x| x.to_le_bytes()).collect();
        self.raw(Dtype::F32, rows, width, bytes)
    }

    pub fn i32(&mut self, rows: u32, width: u32, xs: &[i32]) -> Tensor {
        let bytes = xs.iter().flat_map(|&x| x.to_le_bytes()).collect();
        self.raw(Dtype::I32, rows, width, bytes)
    }

    pub fn i64(&mut self, rows: u32, width: u32, xs: &[i64]) -> Tensor {
        let bytes = xs.iter().flat_map(|&x| x.to_le_bytes()).collect();
        self.raw(Dtype::I64, rows, width, bytes)
    }

    pub fn u8(&mut self, rows: u32, width: u32, xs: &[u8]) -> Tensor {
        self.raw(Dtype::U8, rows, width, xs.to_vec())
    }

    pub fn u32(&mut self, rows: u32, width: u32, xs: &[u32]) -> Tensor {
        let bytes = xs.iter().flat_map(|&x| x.to_le_bytes()).collect();
        self.raw(Dtype::U32, rows, width, bytes)
    }

    /// Zeroed `[rows, width]` of `dtype`, for an output.
    pub fn zeros(&mut self, dtype: Dtype, rows: u32, width: u32) -> Tensor {
        let n = element_type(dtype).bytes(rows as usize * width as usize);
        self.raw(dtype, rows, width, vec![0; n])
    }

    #[must_use]
    pub fn bytes(&self, t: Tensor) -> &[u8] {
        &self.arrays[t.buf as usize].bytes
    }

    /// `t` read back as f32, whatever float (or int) type it holds.
    #[must_use]
    pub fn read_f32(&self, t: Tensor) -> Vec<f32> {
        let a = &self.arrays[t.buf as usize];
        match a.dtype {
            Dtype::F32 => a
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            Dtype::Bf16 => a
                .bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
                .collect(),
            Dtype::I32 => self.read_i32(t).into_iter().map(|x| x as f32).collect(),
            other => panic!("read_f32 of {other:?}"),
        }
    }

    #[must_use]
    pub fn read_i32(&self, t: Tensor) -> Vec<i32> {
        let a = &self.arrays[t.buf as usize];
        assert_eq!(a.dtype, Dtype::I32);
        a.bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect()
    }

    /// Emits `body` as one module, runs it, and lands every handle it wrote.
    /// `Ok(false)` when no device is present (the test should return).
    pub fn run(
        &mut self,
        body: impl FnOnce(&crate::emit::Ctx<'_>) -> Result<(), crate::lower::stablehlo::Error>,
    ) -> Result<bool, String> {
        if client().is_none() {
            return Ok(false);
        }
        let tracer = Tracer {
            tuning: self
                .tuning
                .unwrap_or(crate::lower::stablehlo::tuning::Tuning::DEFAULT),
            func: RefCell::new(Func::new("main")),
            env: RefCell::new(Roots {
                shapes: self
                    .arrays
                    .iter()
                    .map(|a| (a.dtype, a.rows, a.width))
                    .collect(),
                ..Roots::default()
            }),
        };
        body(&tracer).map_err(|e| e.to_string())?;
        let Tracer { func, env, .. } = tracer;
        let func = func.into_inner();
        let env = env.into_inner();
        let written: Vec<u32> = env.written.iter().copied().collect();
        let results: Vec<Val> = written.iter().map(|b| env.current[b]).collect();
        let text = func.module("bench", &results);
        self.last_module = text.clone();
        self.run_module(&text, &env.params, &written)
    }

    /// Runs the module `text`, its parameters the arrays `params` in order
    /// and its results landing in the arrays `written`: a program traced
    /// elsewhere (a shell's) run on arrays of the test's. `false` with no
    /// device to run on.
    pub fn run_module(
        &mut self,
        text: &str,
        params: &[u32],
        written: &[u32],
    ) -> Result<bool, String> {
        let Some(client) = client() else {
            return Ok(false);
        };
        let client = client.lock().map_err(|e| e.to_string())?;
        let dev = client.device(0).ok_or("the client addresses no device")?;
        let exe = client
            .compile(text)
            .map_err(|e| format!("{e}\n--- module ---\n{text}"))?;
        // (a parameter the module reads of the host's memory lies there)
        let pinned = client
            .memory(dev, "pinned_host")
            .map_err(|e| e.to_string())?;
        let main = text.split("@main(").nth(1).unwrap_or_default();
        let main = main.split(") ->").next().unwrap_or_default();
        let mut hosted = (main.split("tensor<").skip(1))
            .map(|param| param.contains("mhlo.memory_kind = \"pinned_host\""));
        let mut uploads = Vec::with_capacity(params.len());
        for &b in params {
            let a = &self.arrays[b as usize];
            let memory = pinned.filter(|_| hosted.next().unwrap_or(false));
            uploads.push(
                client
                    .upload_to(
                        dev,
                        memory,
                        &a.bytes,
                        element_type(a.dtype),
                        &[i64::from(a.rows), i64::from(a.width)],
                    )
                    .map_err(|e| e.to_string())?,
            );
        }
        let args = uploads.iter().map(Arg::Keep).collect();
        let (outs, done) = exe.execute(dev, args).map_err(|e| e.to_string())?;
        done.wait().map_err(|e| e.to_string())?;
        for (b, out) in written.iter().zip(outs) {
            self.arrays[*b as usize].bytes = out.download().map_err(|e| e.to_string())?;
        }
        Ok(true)
    }
}

#[derive(Default)]
struct Roots {
    shapes: Vec<(Dtype, u32, u32)>,
    current: HashMap<u32, Val>,
    params: Vec<u32>,
    written: BTreeSet<u32>,
}

impl Env for Roots {
    fn read(&mut self, f: &mut Func, t: Tensor) -> Result<Val, crate::lower::stablehlo::Error> {
        if let Some(&v) = self.current.get(&t.buf) {
            return Ok(v);
        }
        let (dtype, rows, width) = self.shapes[t.buf as usize];
        let elem = elem_of("bench.read", dtype)?;
        let v = f.param(Ty::new(elem, &[i64::from(rows), i64::from(width)]), None);
        self.params.push(t.buf);
        self.current.insert(t.buf, v);
        Ok(v)
    }

    fn write(
        &mut self,
        f: &mut Func,
        t: Tensor,
        v: Val,
    ) -> Result<(), crate::lower::stablehlo::Error> {
        let (dtype, rows, width) = self.shapes[t.buf as usize];
        let want = Ty::new(
            elem_of("bench.write", dtype)?,
            &[i64::from(rows), i64::from(width)],
        );
        if f.ty(v) != &want {
            return Err(crate::lower::stablehlo::Error::Backend {
                op: "bench.write",
                detail: format!("wrote {} over a {want} handle", f.ty(v)),
            });
        }
        self.current.insert(t.buf, v);
        self.written.insert(t.buf);
        Ok(())
    }
}

struct Tracer {
    tuning: crate::lower::stablehlo::tuning::Tuning,
    func: RefCell<Func>,
    env: RefCell<Roots>,
}

impl Emit for Tracer {
    fn emit(
        &self,
        body: &mut dyn FnMut(&mut Cx<'_>) -> Result<(), crate::lower::stablehlo::Error>,
    ) -> Result<(), crate::lower::stablehlo::Error> {
        let mut func = self.func.borrow_mut();
        let mut env = self.env.borrow_mut();
        let mut cx = Cx::new(&mut func, &mut *env).with_tuning(self.tuning);
        body(&mut cx)
    }
}

/// Host bf16 rounding, for building references that round where the device
/// stores.
#[must_use]
pub fn round_bf16(x: f32) -> f32 {
    f32::from_bits(u32::from(bf16_bits(x)) << 16)
}

/// Asserts `got` is within `atol + rtol·|want|` of `want` everywhere.
#[track_caller]
pub fn assert_close(got: &[f32], want: &[f32], atol: f32, rtol: f32) {
    assert_eq!(got.len(), want.len(), "lengths differ");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let err = (g - w).abs();
        let bound = atol + rtol * w.abs();
        if err.is_nan() || err > bound {
            panic!(
                "element {i}: got {g}, want {w} (err {err} > {bound}); first 8 got {:?} want {:?}",
                &got[..got.len().min(8)],
                &want[..want.len().min(8)]
            );
        }
    }
}
