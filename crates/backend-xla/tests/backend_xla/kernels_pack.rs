//! The weight storage contract (`backend_xla::lower::stablehlo::pack`): banks landed the way
//! the engine lands them (`backend_xla::pack`), codes one per element in a
//! native narrow type, read by the routed kernels.
//! The device types come from `backend_xla::trace::storage`, as the engine's
//! tracer makes them.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};

use backend_xla::bench::{assert_close, client, round_bf16};
use backend_xla::device::element_type;
use backend_xla::emit::{Cx, Emit, Env};
use backend_xla::handle::{Bank, Tensor};
use backend_xla::lower::stablehlo::hlo::{Func, Val, bf16_bits};
use backend_xla::lower::stablehlo::linear::moe;
use backend_xla::lower::stablehlo::tuning::Tuning;
use backend_xla::pack;
use backend_xla::pjrt::Arg;
use backend_xla::trace::storage;
use dtype::Dtype;

fn hash(i: usize, seed: u32) -> u32 {
    (i as u32)
        .wrapping_mul(2_654_435_761)
        .wrapping_add(seed.wrapping_mul(40503))
        .rotate_left(13)
        .wrapping_mul(0x9E37_79B1)
}

fn data(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| round_bf16(((hash(i, seed) >> 8) % 2000) as f32 / 1000.0 - 1.0))
        .collect()
}

fn bf16s(xs: &[f32]) -> Vec<u8> {
    xs.iter()
        .flat_map(|&x| bf16_bits(x).to_le_bytes())
        .collect()
}

/// Host arrays in their landed form, run through one module.
#[derive(Default)]
struct Native {
    planes: Vec<(Dtype, u32, u32, Vec<u8>)>,
    tuning: Tuning,
    /// The last module run.
    module: String,
}

impl Native {
    fn add(&mut self, dtype: Dtype, rows: u32, width: u32, host: Vec<u8>) -> Tensor {
        self.planes.push((dtype, rows, width, host));
        Tensor::new(self.planes.len() as u32 - 1, rows, width, dtype)
    }

    fn bf16(&mut self, rows: u32, width: u32, xs: &[f32]) -> Tensor {
        self.add(Dtype::Bf16, rows, width, bf16s(xs))
    }

    fn read(&self, t: Tensor) -> Vec<f32> {
        self.planes[t.buf as usize]
            .3
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect()
    }

    fn run(
        &mut self,
        body: impl FnOnce(
            &backend_xla::emit::Ctx<'_>,
        ) -> Result<(), backend_xla::lower::stablehlo::Error>,
    ) -> bool {
        let Some(client) = client() else {
            return false;
        };
        let tracer = Tracer {
            tuning: self.tuning,
            func: RefCell::new(Func::new("main")),
            env: RefCell::new(Roots {
                shapes: self.planes.iter().map(|p| (p.0, p.1, p.2)).collect(),
                ..Roots::default()
            }),
        };
        body(&tracer).unwrap_or_else(|e| panic!("{e}"));
        let Tracer { func, env, .. } = tracer;
        let (func, env) = (func.into_inner(), env.into_inner());
        let written: Vec<u32> = env.written.iter().copied().collect();
        let results: Vec<Val> = written.iter().map(|b| env.current[b]).collect();
        let text = func.module("pack", &results);
        self.module = text.clone();
        let client = client.lock().unwrap();
        let dev = client.device(0).expect("a device");
        let exe = client
            .compile(&text)
            .unwrap_or_else(|e| panic!("{e}\n{text}"));
        let uploads: Vec<_> = env
            .params
            .iter()
            .map(|&b| {
                let (d, r, w, ref host) = self.planes[b as usize];
                let ty = storage(d, r, w).unwrap();
                client
                    .upload(dev, host, element_type(ty.elem), &ty.dims)
                    .unwrap()
            })
            .collect();
        let (outs, done) = exe
            .execute(dev, uploads.iter().map(Arg::Keep).collect())
            .unwrap();
        done.wait().unwrap();
        for (b, out) in written.iter().zip(outs) {
            self.planes[*b as usize].3 = out.download().unwrap();
        }
        true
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
    fn read(
        &mut self,
        f: &mut Func,
        t: Tensor,
    ) -> Result<Val, backend_xla::lower::stablehlo::Error> {
        let v = if let Some(&v) = self.current.get(&t.buf) {
            v
        } else {
            let (d, r, w) = self.shapes[t.buf as usize];
            let v = f.param(storage(d, r, w).expect("a storage form"), None);
            self.params.push(t.buf);
            self.current.insert(t.buf, v);
            v
        };
        // A handle may view its root as another same-width element (the
        // engine's tracer bitcasts, e.g. e8m0 scales read as u8).
        match storage(t.dtype, t.rows, t.width) {
            Some(ty) if ty.elem != f.elem(v) && ty.elem.bits() == f.elem(v).bits() => {
                Ok(f.bitcast(v, ty.elem)?)
            }
            _ => Ok(v),
        }
    }

    fn write(
        &mut self,
        _f: &mut Func,
        t: Tensor,
        v: Val,
    ) -> Result<(), backend_xla::lower::stablehlo::Error> {
        self.current.insert(t.buf, v);
        self.written.insert(t.buf);
        Ok(())
    }
}

struct Tracer {
    tuning: Tuning,
    func: RefCell<Func>,
    env: RefCell<Roots>,
}

impl Emit for Tracer {
    fn emit(
        &self,
        body: &mut dyn FnMut(&mut Cx<'_>) -> Result<(), backend_xla::lower::stablehlo::Error>,
    ) -> Result<(), backend_xla::lower::stablehlo::Error> {
        let mut func = self.func.borrow_mut();
        let mut env = self.env.borrow_mut();
        let mut cx = Cx::new(&mut func, &mut *env).with_tuning(self.tuning);
        body(&mut cx)
    }
}

// ---------------------------------------------------------------- banks

const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// A host mxfp4 bank of `rows` weight rows of `k`: its f32 weights and the
/// checkpoint's planes, packed low bits first.
struct HostBank {
    w: Vec<f32>,
    codes: Vec<u8>,
    exps: Vec<u8>,
}

fn mxfp4(rows: usize, k: usize, seed: u32) -> HostBank {
    let q: Vec<u8> = (0..rows * k).map(|i| (hash(i, seed) % 16) as u8).collect();
    let exps: Vec<u8> = (0..rows * k / 32)
        .map(|i| 122 + (hash(i, seed + 1) % 5) as u8)
        .collect();
    let w = (0..rows * k)
        .map(|i| E2M1[usize::from(q[i])] * 2f32.powi(i32::from(exps[i / 32]) - 127))
        .collect();
    let codes = q.chunks(2).map(|c| c[0] | c[1] << 4).collect();
    HostBank { w, codes, exps }
}

impl HostBank {
    /// Lands the bank as the engine does, a row for each of `experts`.
    fn land(&self, nat: &mut Native, experts: u32) -> Bank {
        let k = (self.w.len() / experts as usize) as u32;
        let codes = pack::land(Dtype::Mxfp4, &self.codes).unwrap();
        Bank {
            codes: nat.add(Dtype::Mxfp4, experts, k / 2, codes),
            scales: nat.add(Dtype::E8m0, experts, k / 32, self.exps.clone()),
            biases: None,
            group: 32,
            bits: 4,
        }
    }
}

fn check(got: &[f32], want: &[f32]) {
    let scale = want.iter().fold(0f32, |a, v| a.max(v.abs())).max(1.0);
    assert_close(got, want, 0.01 * scale, 1e-2);
}

/// `y[p] = W[routes[p]] · x_row(p) (+ bias)`; unrouted rows keep `prev`.
#[allow(clippy::too_many_arguments)]
fn select_ref(
    w: &[f32],
    e: usize,
    n: usize,
    k: usize,
    x: &[f32],
    routes: &[i32],
    top_k: usize,
    bias: Option<&[f32]>,
    prev: f32,
) -> Vec<f32> {
    let mut y = vec![prev; routes.len() * n];
    for (p, &r) in routes.iter().enumerate() {
        if r < 0 || r as usize >= e {
            continue;
        }
        let r = r as usize;
        for c in 0..n {
            let mut acc: f32 = (0..k)
                .map(|j| w[(r * n + c) * k + j] * x[(p / top_k) * k + j])
                .sum();
            if let Some(b) = bias {
                acc += b[r * n + c];
            }
            y[p * n + c] = round_bf16(acc);
        }
    }
    y
}

/// mxfp4 codes as landed (`f4E2M1FN`, their exponent bytes beside them) run
/// the grouped-matmul kernel under the default profile, the codes converted
/// and scaled in VMEM: an `E·N`-minor bank in whole lane blocks and in
/// per-expert element windows (N not whole lane tiles, as gpt-oss's down
/// bank); more than one token, and a crowded expert (one token, a decode,
/// slices its experts out); unrouted pairs; with and without a bias.
#[test]
fn mxfp4_codes_run_the_grouped_matmul_kernel() {
    for (e, n, k) in [(4usize, 256usize, 160usize), (4, 192, 160)] {
        let bank = mxfp4(e * n, k, 60 + n as u32);
        let bias = data(e * n, 61);
        for (t, tk, crowded) in [(1usize, 4usize, false), (9, 3, false), (20, 4, true)] {
            let x = data(t * k, 62 + t as u32);
            let mut routes: Vec<i32> = (0..t * tk)
                .map(|i| (hash(i, 63 + t as u32) % e as u32) as i32)
                .collect();
            if crowded {
                for (i, r) in routes.iter_mut().enumerate() {
                    if i % 5 != 0 {
                        *r = 2;
                    }
                }
            }
            routes[1] = -1;
            let mut nat = Native::default();
            let xt = nat.bf16(t as u32, k as u32, &x);
            let rt = nat.add(
                Dtype::I32,
                t as u32,
                tk as u32,
                routes.iter().flat_map(|r| r.to_le_bytes()).collect(),
            );
            let bt = nat.bf16(e as u32, n as u32, &bias);
            let landed = bank.land(&mut nat, e as u32);
            let plain = nat.bf16((t * tk) as u32, n as u32, &vec![7.0; t * tk * n]);
            let biased = nat.bf16((t * tk) as u32, n as u32, &vec![7.0; t * tk * n]);
            let ran = nat.run(|ctx| {
                for (bias, y) in [(None, plain), (Some(bt), biased)] {
                    backend_xla::lower::lower(ctx, |l| {
                        let (x_v, r_v, y_v) = (l.read(xt)?, l.read(rt)?, l.read(y)?);
                        let bias_v = l.read_opt(bias)?;
                        let bank_v = l.bank(landed)?;
                        let tuning = l.tuning();
                        let (v, _) = moe::matmul_select_tiled(
                            l.f(),
                            x_v,
                            bank_v,
                            bias_v,
                            r_v,
                            y_v,
                            tuning,
                            None,
                        )?;
                        l.land(y, v)
                    })?;
                }
                Ok(())
            });
            if !ran {
                return;
            }
            // (One token's pairs are each sliced out of the bank instead.)
            assert!(
                t == 1 || nat.module.contains("tpu_custom_call"),
                "the kernel ran for {e}x{n}x{k}"
            );
            for (y, b) in [(plain, None), (biased, Some(&bias[..]))] {
                let want = select_ref(&bank.w, e, n, k, &x, &routes, tk, b, 7.0);
                check(&nat.read(y), &want);
            }
        }
    }
}
