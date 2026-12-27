//! The recurrent (SSM) family against sequential host references.

use backend_xla::bench::{Bench, assert_close, round_bf16};
use backend_xla::handle::{RaggedTensor, RecurrentPool, Tensor};
use dtype::Dtype;

const DROP: i32 = i32::MAX;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn bf16s(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| round_bf16(self.next() * scale)).collect()
    }
    fn f32s(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n)
            .map(|_| lo + (self.next() * 0.5 + 0.5) * (hi - lo))
            .collect()
    }
}

fn silu(z: f32) -> f32 {
    z / (1.0 + (-z).exp())
}

/// The ssm kernels lowered the way backend-xla's dispatch lowers them: the
/// operands read in the kernel's order, the results landed in `y` and the
/// pool. The tests drive them through these, with handles and a pool.
#[allow(clippy::too_many_arguments)]
mod ssm {
    use backend_xla::emit::Ctx;
    use backend_xla::handle::{RaggedTensor, RecurrentPool, Tensor};
    use backend_xla::lower::stablehlo::Error;
    use backend_xla::lower::{Lower, lower};

    pub fn short_conv(
        ctx: &Ctx<'_>,
        x: Tensor,
        w: Tensor,
        p: &RecurrentPool,
        k: u32,
        y: Tensor,
    ) -> Result<(), Error> {
        short_conv_taps(ctx, x, w, None, p, k, true, y)
    }

    /// The short conv, each row's own taps (`own`) added to the weight's.
    pub fn short_conv_taps(
        ctx: &Ctx<'_>,
        x: Tensor,
        w: Tensor,
        own: Option<Tensor>,
        p: &RecurrentPool,
        k: u32,
        adds_input: bool,
        y: Tensor,
    ) -> Result<(), Error> {
        lower(ctx, |l| {
            let (x, w, bank, slots) = (l.read(x)?, l.read(w)?, l.read(p.conv_state)?, l.slots(p)?);
            let own = own.map(|o| l.read(o)).transpose()?;
            let (yv, next) = backend_xla::lower::stablehlo::ssm::short_conv(
                l.f(),
                x,
                w,
                own,
                bank,
                slots,
                k,
                adds_input,
                y.landing(),
            )?;
            l.land(y, yv)?;
            l.land(p.new_conv_state, next)
        })
    }

    /// [`short_conv_taps`] over a query CSR.
    pub fn short_conv_taps_chunked(
        ctx: &Ctx<'_>,
        x: RaggedTensor,
        w: Tensor,
        own: Option<Tensor>,
        p: &RecurrentPool,
        k: u32,
        adds_input: bool,
        y: Tensor,
    ) -> Result<(), Error> {
        lower(ctx, |l| {
            let data = l.read(x.data)?;
            let w = l.read(w)?;
            let own = own.map(|o| l.read(o)).transpose()?;
            let bank = l.read(p.conv_state)?;
            let indptr = l.read(x.indptr)?;
            let slots = l.slots(p)?;
            let (yv, next) = backend_xla::lower::stablehlo::ssm::short_conv_chunked(
                l.f(),
                backend_xla::lower::stablehlo::tensor::RaggedTensor { data, indptr },
                w,
                own,
                bank,
                slots,
                k,
                adds_input,
                y.landing(),
            )?;
            l.land(y, yv)?;
            l.land(p.new_conv_state, next)
        })
    }

    pub fn causal_conv1d(
        ctx: &Ctx<'_>,
        x: Tensor,
        w: Tensor,
        p: &RecurrentPool,
        k: u32,
        dil: u32,
        y: Tensor,
    ) -> Result<(), Error> {
        lower(ctx, |l| {
            let (x, w, bank, slots) = (l.read(x)?, l.read(w)?, l.read(p.conv_state)?, l.slots(p)?);
            let (yv, next) = backend_xla::lower::stablehlo::ssm::causal_conv1d(
                l.f(),
                x,
                w,
                None,
                bank,
                slots,
                k,
                dil,
                y.landing(),
            )?;
            l.land(y, yv)?;
            l.land(p.new_conv_state, next)
        })
    }

    pub fn causal_conv1d_chunked(
        ctx: &Ctx<'_>,
        x: RaggedTensor,
        w: Tensor,
        p: &RecurrentPool,
        k: u32,
        dil: u32,
        y: Tensor,
    ) -> Result<(), Error> {
        lower(ctx, |l| {
            let data = l.read(x.data)?;
            let w = l.read(w)?;
            let bank = l.read(p.conv_state)?;
            let indptr = l.read(x.indptr)?;
            let slots = l.slots(p)?;
            let (yv, next) = backend_xla::lower::stablehlo::ssm::causal_conv1d_chunked(
                l.f(),
                backend_xla::lower::stablehlo::tensor::RaggedTensor { data, indptr },
                w,
                None,
                bank,
                slots,
                k,
                dil,
                y.landing(),
            )?;
            l.land(y, yv)?;
            l.land(p.new_conv_state, next)
        })
    }

    pub fn gated_delta(
        ctx: &Ctx<'_>,
        qkv: Tensor,
        _z: Tensor,
        gates: Tensor,
        p: &RecurrentPool,
        hk: u32,
        hv: u32,
        dk: u32,
        dv: u32,
        y: Tensor,
    ) -> Result<(), Error> {
        lower(ctx, |l| {
            let (qkv, gates, slab, slots) =
                (l.read(qkv)?, l.read(gates)?, l.read(p.state)?, l.slots(p)?);
            let tuning = l.tuning();
            let (yv, next) = backend_xla::lower::stablehlo::ssm::gated_delta(
                l.f(),
                qkv,
                gates,
                slab,
                slots,
                hk,
                hv,
                dk,
                dv,
                1,
                y.landing(),
                tuning,
            )?;
            l.land(y, yv)?;
            l.land(p.state, next)
        })
    }

    /// Mamba-2's per-head banks and group norm, as handles.
    #[derive(Clone, Copy)]
    pub struct Mamba2 {
        pub a_log: Tensor,
        pub dt_bias: Tensor,
        pub d: Tensor,
        pub norm: Tensor,
        pub eps: f32,
        pub heads: u32,
        pub groups: u32,
        pub state_dim: u32,
    }

    fn banks(
        l: &mut Lower<'_, '_>,
        m: &Mamba2,
    ) -> Result<backend_xla::lower::stablehlo::ssm::Mamba2, Error> {
        Ok(backend_xla::lower::stablehlo::ssm::Mamba2 {
            a_log: l.read(m.a_log)?,
            dt_bias: l.read(m.dt_bias)?,
            d: l.read(m.d)?,
            norm: l.read(m.norm)?,
            eps: m.eps,
            heads: m.heads,
            groups: m.groups,
            state_dim: m.state_dim,
        })
    }

    pub fn mamba2(
        ctx: &Ctx<'_>,
        xbc: Tensor,
        dt: Tensor,
        z: Tensor,
        m: &Mamba2,
        p: &RecurrentPool,
        y: Tensor,
    ) -> Result<(), Error> {
        lower(ctx, |l| {
            let (xbc, dt, z) = (l.read(xbc)?, l.read(dt)?, l.read(z)?);
            let mb = banks(l, m)?;
            let slab = l.read(p.state)?;
            let slots = l.slots(p)?;
            let tuning = l.tuning();
            let (yv, next) = backend_xla::lower::stablehlo::ssm::mamba2(
                l.f(),
                xbc,
                dt,
                z,
                mb,
                slab,
                slots,
                y.landing(),
                tuning,
            )?;
            l.land(y, yv)?;
            l.land(p.state, next)
        })
    }
}

fn pool(state: Tensor, slots: Tensor) -> RecurrentPool {
    RecurrentPool {
        state,
        slots,
        conv_state: state,
        new_conv_state: state,
        map: backend_xla::lower::stablehlo::tensor::PageMap::IDENTITY,
        per: 1,
    }
}

// ------------------------------------------------------------------- conv

/// One lane's conv over `xs` (`n` rows of `c`), from the kept rows `past`
/// (`hist * c`); returns y and the kept rows after `keep` rows.
#[allow(clippy::too_many_arguments)]
fn conv_ref(
    xs: &[f32],
    c: usize,
    w: &[f32],
    k: usize,
    dil: usize,
    past: &[f32],
    keep: usize,
    residual: bool,
) -> (Vec<f32>, Vec<f32>) {
    let n = xs.len() / c;
    let hist = (k - 1) * dil + 1;
    let at = |src: isize, ch: usize| -> f32 {
        if src < 0 {
            past[(hist as isize + src) as usize * c + ch]
        } else {
            xs[src as usize * c + ch]
        }
    };
    let mut y = vec![0.0; n * c];
    for t in 0..n {
        for ch in 0..c {
            let mut acc = 0.0;
            for tap in 0..k {
                let src = t as isize - ((k - 1 - tap) * dil) as isize;
                acc += at(src, ch) * w[ch * k + tap];
            }
            let x = xs[t * c + ch];
            y[t * c + ch] = if residual { acc + x } else { silu(acc) };
        }
    }
    let mut next = vec![0.0; hist * c];
    for s in 0..hist {
        let src = keep as isize - hist as isize + s as isize;
        for ch in 0..c {
            next[s * c + ch] = at(src, ch);
        }
    }
    (y, next)
}

#[test]
fn the_decode_conv_and_short_conv_shift_their_windows() {
    let (rows, c, k, dil, slots) = (4u32, 40usize, 4usize, 1usize, 5usize);
    let hist = (k - 1) * dil + 1;
    let mut rng = Rng(7);
    let xs = rng.bf16s(rows as usize * c, 1.0);
    let ws = rng.bf16s(c * k, 0.5);
    let bank0 = rng.f32s(slots * hist * c, -1.0, 1.0);
    let slot_of = [3, 0, DROP, 1];

    for residual in [false, true] {
        let mut b = Bench::new();
        let x = b.bf16(rows, c as u32, &xs);
        let w = b.bf16(c as u32, k as u32, &ws);
        let bank = b.f32(slots as u32, (hist * c) as u32, &bank0);
        let sl = b.i32(rows, 1, &slot_of);
        let y = b.zeros(Dtype::Bf16, rows, c as u32);
        let p = pool(bank, sl);
        let ran = b
            .run(|ctx| {
                if residual {
                    ssm::short_conv(ctx, x, w, &p, k as u32, y)
                } else {
                    ssm::causal_conv1d(ctx, x, w, &p, k as u32, dil as u32, y)
                }
            })
            .unwrap();
        if !ran {
            return;
        }
        let mut want_bank = bank0.clone();
        let mut want_y = vec![0.0; rows as usize * c];
        for r in 0..rows as usize {
            let s = slot_of[r];
            let slot = if s == DROP { 0 } else { s as usize };
            let past = &bank0[slot * hist * c..(slot + 1) * hist * c];
            let (yr, next) = conv_ref(&xs[r * c..(r + 1) * c], c, &ws, k, dil, past, 1, residual);
            if s != DROP {
                want_bank[slot * hist * c..(slot + 1) * hist * c].copy_from_slice(&next);
                want_y[r * c..(r + 1) * c].copy_from_slice(&yr);
            }
        }
        let got_y = b.read_f32(y);
        for r in [0usize, 1, 3] {
            assert_close(
                &got_y[r * c..(r + 1) * c],
                &want_y[r * c..(r + 1) * c],
                2e-2,
                1e-2,
            );
        }
        assert_close(&b.read_f32(bank), &want_bank, 0.0, 0.0);
    }
}

/// At Qwen3.5's conv width (rows of 6144 channels) a lane walked one decode
/// fire at a time reads what its prefill read. (A TPU scatter into a
/// one-row operand of rows this wide lands out-of-range updates on the row
/// instead of dropping them, so the window's patch cannot route its unused
/// rows out of range.)
#[test]
fn a_wide_conv_decodes_what_its_prefill_reads() {
    let (c, k, dil, n, rows) = (6144usize, 4usize, 1usize, 5usize, 8usize);
    let hist = (k - 1) * dil + 1;
    let mut rng = Rng(7);
    let xs = rng.bf16s(rows * c, 2.0);
    let ws = rng.bf16s(c * k, 0.5);
    let bank0 = vec![0.0f32; 2 * hist * c];
    let (want, next) = conv_ref(&xs[..n * c], c, &ws, k, dil, &bank0[..hist * c], n, false);

    let mut b = Bench::new();
    let x = b.bf16(rows as u32, c as u32, &xs);
    let ip = b.i32(2, 1, &[0, n as i32]);
    let w = b.bf16(c as u32, k as u32, &ws);
    let bank = b.f32(2, (hist * c) as u32, &bank0);
    let mut slot_of_row = vec![DROP; rows];
    slot_of_row[..n].fill(1);
    let sl = b.i32(rows as u32, 1, &slot_of_row);
    let y = b.zeros(Dtype::Bf16, rows as u32, c as u32);
    let p = pool(bank, sl);
    let rt = RaggedTensor {
        data: x,
        indptr: ip,
    };
    if !b
        .run(|ctx| ssm::causal_conv1d_chunked(ctx, rt, w, &p, k as u32, dil as u32, y))
        .unwrap()
    {
        return;
    }
    let prefill = b.read_f32(y);
    assert_close(&prefill[..n * c], &want, 2e-2, 1e-2);

    let mut b = Bench::new();
    let w = b.bf16(c as u32, k as u32, &ws);
    let bank = b.f32(2, (hist * c) as u32, &bank0);
    let mut decoded = Vec::with_capacity(n * c);
    for r in 0..n {
        let x = b.bf16(1, c as u32, &xs[r * c..(r + 1) * c]);
        let sl = b.i32(1, 1, &[1]);
        let y = b.zeros(Dtype::Bf16, 1, c as u32);
        let p = pool(bank, sl);
        b.run(|ctx| ssm::causal_conv1d(ctx, x, w, &p, k as u32, dil as u32, y))
            .unwrap();
        decoded.extend(b.read_f32(y));
    }
    assert_close(&decoded, &prefill[..n * c], 0.0, 0.0);
    assert_close(&b.read_f32(bank)[hist * c..], &next, 0.0, 0.0);
}

/// Each row's own taps (Inkling 2's dynamic conv), a run of `k` for each of
/// `groups` equal runs of channels, add to the weight's: the host's short
/// conv (backend-cpu's `ssm.causal_conv1d` with `coeff`), plain and with
/// its input added, a lane a row and over a prompt's lanes.
#[test]
fn a_conv_s_own_taps_add_to_its_weight_s() {
    let (c, k, groups, slots) = (48usize, 4usize, 6usize, 3usize);
    let hist = k;
    let mut rng = Rng(23);
    let ws = rng.bf16s(c * k, 0.5);
    let bank0 = rng.f32s(slots * hist * c, -1.0, 1.0);
    // One lane's rows from its kept rows `past`, each row its own taps.
    let host = |xs: &[f32], own: &[f32], past: &[f32], residual: bool| -> (Vec<f32>, Vec<f32>) {
        let n = xs.len() / c;
        let at = |src: isize, ch: usize| {
            if src < 0 {
                past[(hist as isize + src) as usize * c + ch]
            } else {
                xs[src as usize * c + ch]
            }
        };
        let mut y = vec![0.0; n * c];
        for t in 0..n {
            for ch in 0..c {
                let g = ch / (c / groups);
                let mut acc = 0.0;
                for tap in 0..k {
                    let src = t as isize - (k - 1 - tap) as isize;
                    acc += at(src, ch) * (ws[ch * k + tap] + own[(t * groups + g) * k + tap]);
                }
                y[t * c + ch] = if residual { acc + xs[t * c + ch] } else { acc };
            }
        }
        let next = (0..hist * c)
            .map(|i| at(n as isize - hist as isize + (i / c) as isize, i % c))
            .collect();
        (y, next)
    };

    for residual in [false, true] {
        // A decode: a lane a row.
        let rows = 3usize;
        let xs = rng.bf16s(rows * c, 1.0);
        let own = rng.f32s(rows * groups * k, -0.5, 0.5);
        let slot_of = [2, 0, 1];
        let mut b = Bench::new();
        let x = b.bf16(rows as u32, c as u32, &xs);
        let w = b.bf16(c as u32, k as u32, &ws);
        let o = b.f32(rows as u32, (groups * k) as u32, &own);
        let bank = b.f32(slots as u32, (hist * c) as u32, &bank0);
        let sl = b.i32(rows as u32, 1, &slot_of);
        let y = b.zeros(Dtype::Bf16, rows as u32, c as u32);
        let p = pool(bank, sl);
        if !b
            .run(|ctx| ssm::short_conv_taps(ctx, x, w, Some(o), &p, k as u32, residual, y))
            .unwrap()
        {
            return;
        }
        let mut want_y = Vec::new();
        let mut want_bank = bank0.clone();
        for r in 0..rows {
            let s = slot_of[r] as usize;
            let past = &bank0[s * hist * c..(s + 1) * hist * c];
            let row_own = &own[r * groups * k..(r + 1) * groups * k];
            let (yr, next) = host(&xs[r * c..(r + 1) * c], row_own, past, residual);
            want_y.extend(yr);
            want_bank[s * hist * c..(s + 1) * hist * c].copy_from_slice(&next);
        }
        assert_close(&b.read_f32(y), &want_y, 2e-2, 1e-2);
        assert_close(&b.read_f32(bank), &want_bank, 0.0, 0.0);

        // A prompt's lanes: 5 rows then 2, each lane at its own slot.
        let lens = [5usize, 2];
        let rows: usize = lens.iter().sum();
        let xs = rng.bf16s(rows * c, 1.0);
        let own = rng.f32s(rows * groups * k, -0.5, 0.5);
        let lane_slot = [1usize, 2];
        let mut slot_of = Vec::new();
        for (lane, n) in lens.iter().enumerate() {
            slot_of.extend(std::iter::repeat_n(lane_slot[lane] as i32, *n));
        }
        let mut b = Bench::new();
        let x = b.bf16(rows as u32, c as u32, &xs);
        let ip = b.i32(3, 1, &[0, lens[0] as i32, rows as i32]);
        let w = b.bf16(c as u32, k as u32, &ws);
        let o = b.f32(rows as u32, (groups * k) as u32, &own);
        let bank = b.f32(slots as u32, (hist * c) as u32, &bank0);
        let sl = b.i32(rows as u32, 1, &slot_of);
        let y = b.zeros(Dtype::Bf16, rows as u32, c as u32);
        let p = pool(bank, sl);
        let rt = RaggedTensor {
            data: x,
            indptr: ip,
        };
        b.run(|ctx| ssm::short_conv_taps_chunked(ctx, rt, w, Some(o), &p, k as u32, residual, y))
            .unwrap();
        let mut want_y = Vec::new();
        let mut want_bank = bank0.clone();
        let mut at = 0;
        for (lane, n) in lens.iter().enumerate() {
            let s = lane_slot[lane];
            let past = &bank0[s * hist * c..(s + 1) * hist * c];
            let lane_own = &own[at * groups * k..(at + n) * groups * k];
            let (yl, next) = host(&xs[at * c..(at + n) * c], lane_own, past, residual);
            want_y.extend(yl);
            want_bank[s * hist * c..(s + 1) * hist * c].copy_from_slice(&next);
            at += n;
        }
        assert_close(&b.read_f32(y), &want_y, 2e-2, 1e-2);
        assert_close(&b.read_f32(bank), &want_bank, 0.0, 0.0);
    }
}

// ------------------------------------------------------------ delta rules

/// One token of the delta rule over a head's state `s` (`dk × dv`, a key
/// channel's row of values: the kernels' `[H, dk, dv]`, as a model's
/// `delta_state` declares it): decay by `a` (per key channel), then the
/// delta update; returns `Sᵀ q`.
fn delta_token(s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], a: &[f32], beta: f32) -> Vec<f32> {
    let (dk, dv) = (k.len(), v.len());
    let at = |i: usize, c: usize| i * dv + c;
    let mut y = vec![0.0; dv];
    for c in 0..dv {
        let mut mem = 0.0;
        for i in 0..dk {
            s[at(i, c)] *= a[i];
            mem += s[at(i, c)] * k[i];
        }
        let delta = (v[c] - mem) * beta;
        let mut acc = 0.0;
        for i in 0..dk {
            s[at(i, c)] += k[i] * delta;
            acc += s[at(i, c)] * q[i];
        }
        y[c] = acc;
    }
    y
}

/// `delta_token` over magnitudes: the bound on each value's size that its
/// products' roundings act on, `S`, `q`, `k`, `v` taken absolute (decays
/// and `beta` are not negative), so the delta's is `beta (|v| + sum |S||k|)`.
/// A delta rule's token step: `delta_token` or its magnitudes.
type Step = fn(&mut [f32], &[f32], &[f32], &[f32], &[f32], f32) -> Vec<f32>;

fn delta_token_mag(
    s: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    a: &[f32],
    beta: f32,
) -> Vec<f32> {
    let (dk, dv) = (k.len(), v.len());
    let at = |i: usize, c: usize| i * dv + c;
    let mut y = vec![0.0; dv];
    for c in 0..dv {
        let mut mem = 0.0;
        for i in 0..dk {
            s[at(i, c)] *= a[i];
            mem += s[at(i, c)] * k[i].abs();
        }
        let delta = (v[c].abs() + mem) * beta;
        let mut acc = 0.0;
        for i in 0..dk {
            s[at(i, c)] += k[i].abs() * delta;
            acc += s[at(i, c)] * q[i].abs();
        }
        y[c] = acc;
    }
    y
}

/// bf16's unit roundoff: a value rounded to bf16 is within `U_BF16` of
/// itself, relatively (8 significant bits).
const U_BF16: f32 = 1.0 / 256.0;

/// A kernel whose products round each operand to bf16 once (single-pass
/// MXU products, `dot_general_at(.., false)`), checked against the f32
/// reference: each element within `2 U_BF16 M` (`M` the magnitude its
/// products sum, `delta_token_mag`) and the reference's own f32 rounding;
/// and the whole output's RMS error within 4 standard deviations of what
/// independent roundings of `terms` products an element give, `U_BF16
/// RMS(M) / sqrt(terms)`, so an error every element shares (a bias, a
/// decay applied wrong) does not hide under the worst case.
struct Bf16Check {
    what: &'static str,
    terms: usize,
    /// The single-pass products an element's value passes through in turn
    /// (1 for a step; 2 for a chunked form, its scores then their product
    /// with the values or the state), each rounding once.
    stages: usize,
    errs: Vec<f32>,
    mags: Vec<f32>,
}

impl Bf16Check {
    fn new(what: &'static str, terms: usize) -> Bf16Check {
        Bf16Check {
            what,
            terms,
            stages: 1,
            errs: Vec::new(),
            mags: Vec::new(),
        }
    }

    fn add(&mut self, got: &[f32], want: &[f32], mag: &[f32]) {
        assert_eq!(got.len(), want.len(), "{}: lengths differ", self.what);
        for (i, ((&g, &w), &m)) in got.iter().zip(want).zip(mag).enumerate() {
            let err = (g - w).abs();
            let bound = 2.0 * U_BF16 * self.stages as f32 * m + 4.0 * f32::EPSILON * m.max(w.abs());
            assert!(
                err <= bound,
                "{} element {i}: got {g}, want {w} (err {err} > {bound}, magnitude {m})",
                self.what
            );
            self.errs.push(err);
            self.mags.push(m);
        }
    }

    fn finish(self) {
        let n = self.errs.len().max(1) as f32;
        let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / n).sqrt();
        let (err, mag) = (rms(&self.errs), rms(&self.mags));
        let expected =
            U_BF16 * mag * (self.stages as f32).sqrt() / (self.terms.max(1) as f32).sqrt();
        assert!(
            err <= 4.0 * expected,
            "{}: RMS error {err:e} past 4 sigma of independent bf16 roundings {expected:e}",
            self.what
        );
    }
}

fn l2(x: &[f32], eps: f32, scale: f32) -> Vec<f32> {
    let s: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (s + eps).sqrt() * scale;
    x.iter().map(|v| v * inv).collect()
}

struct Gdn {
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
}

impl Gdn {
    fn width(&self) -> usize {
        2 * self.hk * self.dk + self.hv * self.dv
    }
    fn stride(&self) -> usize {
        self.hv * self.dv * self.dk
    }
    /// Row `t`'s tokens through the state of its slot.
    fn token(&self, qkv: &[f32], gates: &[f32], t: usize, state: &mut [f32]) -> Vec<f32> {
        self.token_by(qkv, gates, t, state, delta_token)
    }

    /// The magnitudes `token`'s products sum, over a magnitude state.
    fn token_mag(&self, qkv: &[f32], gates: &[f32], t: usize, mag: &mut [f32]) -> Vec<f32> {
        self.token_by(qkv, gates, t, mag, delta_token_mag)
    }

    fn token_by(
        &self,
        qkv: &[f32],
        gates: &[f32],
        t: usize,
        state: &mut [f32],
        step: Step,
    ) -> Vec<f32> {
        let (hk, hv, dk, dv) = (self.hk, self.hv, self.dk, self.dv);
        let row = &qkv[t * self.width()..(t + 1) * self.width()];
        let mut y = Vec::with_capacity(hv * dv);
        for h in 0..hv {
            let kh = h / (hv / hk);
            let q = l2(&row[kh * dk..(kh + 1) * dk], 1e-6, 1.0 / (dk as f32).sqrt());
            let k = l2(&row[hk * dk + kh * dk..hk * dk + (kh + 1) * dk], 1e-6, 1.0);
            let v = &row[2 * hk * dk + h * dv..2 * hk * dk + (h + 1) * dv];
            let a = vec![gates[t * 2 * hv + h].exp(); dk];
            let beta = gates[t * 2 * hv + hv + h];
            let s = &mut state[h * dv * dk..(h + 1) * dv * dk];
            y.extend(step(s, &q, &k, v, &a, beta));
        }
        y
    }
}

fn gdn_inputs(rng: &mut Rng, g: &Gdn, rows: usize) -> (Vec<f32>, Vec<f32>) {
    let qkv = rng.bf16s(rows * g.width(), 1.0);
    let mut gates = Vec::with_capacity(rows * 2 * g.hv);
    for _ in 0..rows {
        gates.extend(rng.f32s(g.hv, -1.5, -0.01));
        gates.extend(rng.f32s(g.hv, 0.05, 0.95));
    }
    (qkv, gates)
}

#[test]
fn the_gated_delta_step_folds_one_token_per_lane() {
    let g = Gdn {
        hk: 2,
        hv: 4,
        dk: 16,
        dv: 12,
    };
    let (rows, slots) = (4usize, 5usize);
    let mut rng = Rng(21);
    let (qkv, gates) = gdn_inputs(&mut rng, &g, rows);
    let bank0 = rng.f32s(slots * g.stride(), -0.5, 0.5);
    let slot_of = [2i32, DROP, 0, 4];
    let mut b = Bench::new();
    let x = b.bf16(rows as u32, g.width() as u32, &qkv);
    let z = b.zeros(Dtype::Bf16, rows as u32, (g.hv * g.dv) as u32);
    let gt = b.f32(rows as u32, (2 * g.hv) as u32, &gates);
    let bank = b.f32(slots as u32, g.stride() as u32, &bank0);
    let sl = b.i32(rows as u32, 1, &slot_of);
    let y = b.zeros(Dtype::F32, rows as u32, (g.hv * g.dv) as u32);
    let p = pool(bank, sl);
    if !b
        .run(|ctx| {
            ssm::gated_delta(
                ctx,
                x,
                z,
                gt,
                &p,
                g.hk as u32,
                g.hv as u32,
                g.dk as u32,
                g.dv as u32,
                y,
            )
        })
        .unwrap()
    {
        return;
    }
    let mut want = bank0.clone();
    let mut mag: Vec<f32> = bank0.iter().map(|v| v.abs()).collect();
    let got = b.read_f32(y);
    let w = g.hv * g.dv;
    let mut ys = Bf16Check::new("the step's rows", g.dk);
    for t in 0..rows {
        if slot_of[t] == DROP {
            continue;
        }
        let s = slot_of[t] as usize;
        let at = s * g.stride()..(s + 1) * g.stride();
        let yr = g.token(&qkv, &gates, t, &mut want[at.clone()]);
        let ym = g.token_mag(&qkv, &gates, t, &mut mag[at]);
        ys.add(&got[t * w..(t + 1) * w], &yr, &ym);
    }
    ys.finish();
    let mut bs = Bf16Check::new("the bank", g.dk);
    bs.add(&b.read_f32(bank), &want, &mag);
    bs.finish();
}

/// A gated delta product (three updates a row) over an f32 state: a decode
/// step, a prompt's lanes in one chunk and past one, and lanes replaying
/// buffered rows and landing the state of a prefix, each the host's answer.
#[test]
fn a_gated_delta_product_folds_each_of_a_row_s_updates() {
    use backend_xla::lower::stablehlo::{lanes::Committed, ssm, tensor};
    const N: usize = 3;
    let (hk, hv, dk, dv) = (2usize, 4usize, 16usize, 12usize);
    let width = hk * dk * (1 + N) + hv * N * dv;
    let (stride, out, gated) = (hv * dk * dv, hv * dv, hv * (1 + N));
    let token = |state: &mut [f32], x: &[f32], g: &[f32]| -> Vec<f32> {
        let mut y = Vec::with_capacity(out);
        for h in 0..hv {
            let at = h / (hv / hk);
            let q = l2(&x[at * dk..(at + 1) * dk], 1e-6, 1.0 / (dk as f32).sqrt());
            let s = &mut state[h * dk * dv..(h + 1) * dk * dv];
            let mut read = Vec::new();
            for i in 0..N {
                let k = hk * dk + (at * N + i) * dk;
                let v = hk * dk * (1 + N) + (h * N + i) * dv;
                let decay = if i == 0 { g[h].exp() } else { 1.0 };
                let (k, v) = (l2(&x[k..k + dk], 1e-6, 1.0), &x[v..v + dv]);
                read = delta_token(s, &q, &k, v, &vec![decay; dk], g[hv + h * N + i]);
            }
            y.extend(read);
        }
        y
    };
    // Each lane's rows, how many of them replay, and how many its state takes
    // (`None`: a decode step's lane, or a prompt's).
    type Lanes = Vec<(usize, Option<(usize, usize)>)>;
    let cases: [(bool, Lanes); 4] = [
        (true, vec![(1, None); 3]),
        (false, vec![(5, None), (3, None)]),
        (false, vec![(50, None), (20, None)]),
        (
            false,
            vec![(9, Some((2, 4))), (6, Some((0, 6))), (40, Some((5, 0)))],
        ),
    ];
    let mut rng = Rng(77);
    // A slot as wide as the state, and one a pool lays wider.
    let padded = |pad| cases.clone().map(|(step, lanes)| (pad, step, lanes));
    for (pad, step, lanes) in padded(0).into_iter().chain(padded(64)) {
        let slot = stride + pad;
        let rows: usize = lanes.iter().map(|l| l.0).sum();
        let committed = lanes[0].1.is_some();
        let qkv = rng.bf16s(rows * width, 1.0);
        let gates: Vec<f32> = (0..rows)
            .flat_map(|_| [rng.f32s(hv, -0.5, -0.01), rng.f32s(hv * N, 0.05, 0.95)].concat())
            .collect();
        let slots = 4usize;
        let slot_of = [2usize, 0, 3];
        let bank0 = rng.f32s(slots * slot, -0.5, 0.5);
        let mut b = Bench::new();
        let x = b.bf16(rows as u32, width as u32, &qkv);
        let g = b.f32(rows as u32, gated as u32, &gates);
        let bank = b.f32(slots as u32, slot as u32, &bank0);
        let y = b.zeros(Dtype::F32, rows as u32, out as u32);
        // A row's slot, or, over a rollback seat, a lane's; the lanes' own rows.
        let per_row = |v: &dyn Fn(usize) -> i32| -> Vec<i32> {
            (0..lanes.len())
                .flat_map(|l| vec![v(l); if committed { 1 } else { lanes[l].0 }])
                .collect()
        };
        let named = per_row(&|l| slot_of[l] as i32);
        let sl = b.i32(named.len() as u32, 1, &named);
        let mut indptr = vec![0i32];
        for (n, seat) in &lanes {
            indptr.push(indptr[indptr.len() - 1] + (n - seat.map_or(0, |s| s.0)) as i32);
        }
        let ip = b.i32(indptr.len() as u32, 1, &indptr);
        let of = |f: fn((usize, usize)) -> usize| -> Vec<i32> {
            lanes.iter().map(|l| l.1.map_or(0, f) as i32).collect()
        };
        let replay = b.i32(lanes.len() as u32, 1, &of(|s| s.0));
        let commit = b.i32(lanes.len() as u32, 1, &of(|s| s.1));
        let (d, n) = ([hk as u32, hv as u32, dk as u32, dv as u32], N as u32);
        if !b
            .run(|ctx| {
                backend_xla::lower::lower(ctx, |l| {
                    let (x, g, slab, slots) = (l.read(x)?, l.read(g)?, l.read(bank)?, l.read(sl)?);
                    let indptr = l.read(ip)?;
                    let (replay, commit) = (l.read(replay)?, l.read(commit)?);
                    let (tuning, to) = (l.tuning(), y.landing());
                    let [hk, hv, dk, dv] = d;
                    let (yv, next) = if step {
                        ssm::gated_delta(l.f(), x, g, slab, slots, hk, hv, dk, dv, n, to, tuning)?
                    } else if committed {
                        let seat = Committed {
                            replay,
                            commit,
                            slots,
                            lane0: 0,
                        };
                        ssm::gated_delta_committed(
                            l.f(),
                            x,
                            indptr,
                            seat,
                            g,
                            slab,
                            hk,
                            hv,
                            dk,
                            dv,
                            n,
                            to,
                            tuning,
                        )?
                    } else {
                        let x = tensor::RaggedTensor { data: x, indptr };
                        ssm::gated_delta_chunked(
                            l.f(),
                            x,
                            g,
                            slab,
                            slots,
                            hk,
                            hv,
                            dk,
                            dv,
                            n,
                            to,
                            tuning,
                        )?
                    };
                    l.land(y, yv)?;
                    l.land(bank, next)
                })
            })
            .unwrap()
        {
            return;
        }
        let (mut want, mut bank_want) = (Vec::new(), bank0.clone());
        let mut row = 0;
        for (lane, (n, seat)) in lanes.iter().enumerate() {
            let at = slot_of[lane] * slot..slot_of[lane] * slot + stride;
            let mut state = bank0[at.clone()].to_vec();
            let taken = seat.map_or(*n, |s| s.1);
            for i in 0..*n {
                want.extend(token(
                    &mut state,
                    &qkv[row * width..(row + 1) * width],
                    &gates[row * gated..(row + 1) * gated],
                ));
                if i + 1 == taken {
                    bank_want[at.clone()].copy_from_slice(&state);
                }
                row += 1;
            }
        }
        assert_close(&b.read_f32(y), &want, 1e-2, 1e-2);
        let bank = b.read_f32(bank);
        for (got, want) in bank.chunks(slot).zip(bank_want.chunks(slot)) {
            assert_close(&got[..stride], &want[..stride], 1e-2, 1e-2);
        }
    }
}

// ------------------------------------------------------------------ Mamba-2

struct M2 {
    heads: usize,
    groups: usize,
    p: usize,
    n: usize,
}

/// One fire's Mamba-2 operands, host side.
struct M2In {
    xbc: Vec<f32>,
    dt: Vec<f32>,
    z: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    d: Vec<f32>,
    norm: Vec<f32>,
}

const M2_EPS: f32 = 1e-5;

impl M2 {
    fn inner(&self) -> usize {
        self.heads * self.p
    }
    fn width(&self) -> usize {
        self.inner() + 2 * self.groups * self.n
    }
    fn stride(&self) -> usize {
        self.heads * self.p * self.n
    }
    fn inputs(&self, rng: &mut Rng, rows: usize) -> M2In {
        M2In {
            xbc: rng.bf16s(rows * self.width(), 1.0),
            dt: (0..rows * self.heads)
                .map(|_| round_bf16(-3.0 + 2.0 * (rng.next() + 1.0)))
                .collect(),
            z: rng.bf16s(rows * self.inner(), 2.0),
            a_log: rng.f32s(self.heads, -1.0, 1.0),
            dt_bias: rng.f32s(self.heads, -0.5, 0.5),
            d: rng.f32s(self.heads, 0.5, 1.5),
            norm: (0..self.inner())
                .map(|_| round_bf16(1.0 + 0.5 * rng.next()))
                .collect(),
        }
    }
    /// Row `t` through `state` (`[heads, n, p]`, the kernels' `[H, dk, dv]`
    /// with `n` the key side): `(C S + D x) * silu(z)`, rounded to bf16,
    /// then the group norm.
    fn token(&self, i: &M2In, t: usize, state: &mut [f32]) -> Vec<f32> {
        let (h, g, p, n) = (self.heads, self.groups, self.p, self.n);
        let inner = self.inner();
        let row = &i.xbc[t * self.width()..(t + 1) * self.width()];
        let mut y = vec![0.0f32; inner];
        for hd in 0..h {
            let grp = hd / (h / g);
            let b = &row[inner + grp * n..inner + (grp + 1) * n];
            let c = &row[inner + (g + grp) * n..inner + (g + grp + 1) * n];
            let raw = i.dt[t * h + hd] + i.dt_bias[hd];
            let step = if raw > 20.0 { raw } else { raw.exp().ln_1p() };
            let decay = (-i.a_log[hd].exp() * step).exp();
            for pp in 0..p {
                let x = row[hd * p + pp];
                let at = |k: usize| (hd * n + k) * p + pp;
                let mut acc = 0.0;
                for k in 0..n {
                    state[at(k)] = state[at(k)] * decay + step * x * b[k];
                    acc += state[at(k)] * c[k];
                }
                let o = hd * p + pp;
                y[o] = round_bf16((acc + i.d[hd] * x) * silu(i.z[t * inner + o]));
            }
        }
        let gw = inner / g;
        for grp in 0..g {
            let run = &mut y[grp * gw..(grp + 1) * gw];
            let ms: f32 = run.iter().map(|v| v * v).sum::<f32>() / gw as f32;
            let inv = 1.0 / (ms + M2_EPS).sqrt();
            for (e, v) in run.iter_mut().enumerate() {
                *v *= inv * i.norm[grp * gw + e];
            }
        }
        y
    }

    fn banks(&self, b: &mut Bench, i: &M2In) -> ssm::Mamba2 {
        ssm::Mamba2 {
            a_log: b.f32(self.heads as u32, 1, &i.a_log),
            dt_bias: b.f32(self.heads as u32, 1, &i.dt_bias),
            d: b.f32(self.heads as u32, 1, &i.d),
            norm: b.bf16(1, self.inner() as u32, &i.norm),
            eps: M2_EPS,
            heads: self.heads as u32,
            groups: self.groups as u32,
            state_dim: self.n as u32,
        }
    }
}

#[test]
fn the_mamba2_step_folds_one_token_per_lane() {
    let m = M2 {
        heads: 4,
        groups: 2,
        p: 8,
        n: 16,
    };
    let (rows, slots) = (4usize, 5usize);
    let mut rng = Rng(41);
    let i = m.inputs(&mut rng, rows);
    let bank0 = rng.f32s(slots * m.stride(), -0.5, 0.5);
    let slot_of = [2i32, DROP, 0, 4];
    let mut b = Bench::new();
    let x = b.bf16(rows as u32, m.width() as u32, &i.xbc);
    let dt = b.bf16(rows as u32, m.heads as u32, &i.dt);
    let z = b.bf16(rows as u32, m.inner() as u32, &i.z);
    let mb = m.banks(&mut b, &i);
    let bank = b.f32(slots as u32, m.stride() as u32, &bank0);
    let sl = b.i32(rows as u32, 1, &slot_of);
    let y = b.zeros(Dtype::Bf16, rows as u32, m.inner() as u32);
    let p = pool(bank, sl);
    if !b.run(|ctx| ssm::mamba2(ctx, x, dt, z, &mb, &p, y)).unwrap() {
        return;
    }
    let mut want = bank0.clone();
    let got = b.read_f32(y);
    let w = m.inner();
    for t in 0..rows {
        if slot_of[t] == DROP {
            continue;
        }
        let s = slot_of[t] as usize;
        let yr = m.token(&i, t, &mut want[s * m.stride()..(s + 1) * m.stride()]);
        assert_close(&got[t * w..(t + 1) * w], &yr, 2e-2, 2e-2);
    }
    assert_close(&b.read_f32(bank), &want, 1e-5, 1e-4);
}
