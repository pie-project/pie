//! The recurrent (SSM) family against sequential host references.

use backend_xla::bench::{Bench, assert_close, round_bf16};
use backend_xla::handle::Committed;
use backend_xla::handle::{RaggedTensor, RecurrentPool, Tensor};
use backend_xla::lower::stablehlo::tensor::PageMap;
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
    use backend_xla::handle::Committed;
    use backend_xla::handle::{RaggedTensor, RecurrentPool, Tensor};
    use backend_xla::lower::stablehlo::Error;
    use backend_xla::lower::stablehlo::tensor::Operand;
    use backend_xla::lower::{Lower, lower};

    pub use backend_xla::lower::stablehlo::ssm::dyn_conv;

    fn seat(
        l: &mut Lower<'_, '_>,
        s: &Committed,
    ) -> Result<backend_xla::lower::stablehlo::lanes::Committed<Operand>, Error> {
        Ok(backend_xla::lower::stablehlo::lanes::Committed {
            replay: l.read(s.replay)?,
            commit: l.read(s.commit)?,
            slots: l.read(s.slots)?,
            lane0: s.lane0,
        })
    }

    pub fn short_conv(
        ctx: &Ctx<'_>,
        x: Tensor,
        w: Tensor,
        p: &RecurrentPool,
        k: u32,
        y: Tensor,
    ) -> Result<(), Error> {
        lower(ctx, |l| {
            let (x, w, bank, slots) = (l.read(x)?, l.read(w)?, l.read(p.conv_state)?, l.slots(p)?);
            let (yv, next) = backend_xla::lower::stablehlo::ssm::short_conv(
                l.f(),
                x,
                w,
                bank,
                slots,
                k,
                y.landing(),
            )?;
            l.land(y, yv)?;
            l.land(p.new_conv_state, next)
        })
    }

    pub fn short_conv_chunked(
        ctx: &Ctx<'_>,
        x: RaggedTensor,
        w: Tensor,
        p: &RecurrentPool,
        k: u32,
        y: Tensor,
    ) -> Result<(), Error> {
        lower(ctx, |l| {
            let data = l.read(x.data)?;
            let w = l.read(w)?;
            let bank = l.read(p.conv_state)?;
            let indptr = l.read(x.indptr)?;
            let slots = l.slots(p)?;
            let (yv, next) = backend_xla::lower::stablehlo::ssm::short_conv_chunked(
                l.f(),
                backend_xla::lower::stablehlo::tensor::RaggedTensor { data, indptr },
                w,
                bank,
                slots,
                k,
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

    pub fn causal_conv1d_committed(
        ctx: &Ctx<'_>,
        x: Tensor,
        indptr: Tensor,
        committed: &Committed,
        w: Tensor,
        p: &RecurrentPool,
        k: u32,
        dil: u32,
        y: Tensor,
    ) -> Result<(), Error> {
        lower(ctx, |l| {
            let x = l.read(x)?;
            let w = l.read(w)?;
            let bank = l.read(p.conv_state)?;
            let indptr = l.read(indptr)?;
            let s = seat(l, committed)?;
            let (yv, next) = backend_xla::lower::stablehlo::ssm::causal_conv1d_committed(
                l.f(),
                x,
                indptr,
                s,
                w,
                None,
                bank,
                k,
                dil,
                y.landing(),
            )?;
            l.land(y, yv)?;
            l.land(p.new_conv_state, next)
        })
    }

    pub fn gdn_prep(
        ctx: &Ctx<'_>,
        ba: Tensor,
        dt: Tensor,
        al: Tensor,
        g: Tensor,
    ) -> Result<(), Error> {
        lower(ctx, |l| {
            let (ba, dt, al) = (l.read(ba)?, l.read(dt)?, l.read(al)?);
            let v = backend_xla::lower::stablehlo::ssm::gdn_prep(l.f(), ba, dt, al, g.landing())?;
            l.land(g, v)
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
                y.landing(),
                tuning,
            )?;
            l.land(y, yv)?;
            l.land(p.state, next)
        })
    }

    pub fn gated_delta_chunked(
        ctx: &Ctx<'_>,
        qkv: RaggedTensor,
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
            let data = l.read(qkv.data)?;
            let gates = l.read(gates)?;
            let slab = l.read(p.state)?;
            let indptr = l.read(qkv.indptr)?;
            let slots = l.slots(p)?;
            let tuning = l.tuning();
            let (yv, next) = backend_xla::lower::stablehlo::ssm::gated_delta_chunked(
                l.f(),
                backend_xla::lower::stablehlo::tensor::RaggedTensor { data, indptr },
                gates,
                slab,
                slots,
                hk,
                hv,
                dk,
                dv,
                y.landing(),
                tuning,
            )?;
            l.land(y, yv)?;
            l.land(p.state, next)
        })
    }

    pub fn gated_delta_committed(
        ctx: &Ctx<'_>,
        qkv: Tensor,
        indptr: Tensor,
        committed: &Committed,
        gates: Tensor,
        p: &RecurrentPool,
        hk: u32,
        hv: u32,
        dk: u32,
        dv: u32,
        y: Tensor,
    ) -> Result<(), Error> {
        lower(ctx, |l| {
            let qkv = l.read(qkv)?;
            let gates = l.read(gates)?;
            let slab = l.read(p.state)?;
            let indptr = l.read(indptr)?;
            let s = seat(l, committed)?;
            let tuning = l.tuning();
            let (yv, next) = backend_xla::lower::stablehlo::ssm::gated_delta_committed(
                l.f(),
                qkv,
                indptr,
                s,
                gates,
                slab,
                hk,
                hv,
                dk,
                dv,
                y.landing(),
                tuning,
            )?;
            l.land(y, yv)?;
            l.land(p.state, next)
        })
    }

    pub fn kda_step(
        ctx: &Ctx<'_>,
        mixed: Tensor,
        f: Tensor,
        b: Tensor,
        dt: Tensor,
        al: Tensor,
        p: &RecurrentPool,
        heads: u32,
        d: u32,
        eps: f32,
        floor: f32,
        y: Tensor,
    ) -> Result<(), Error> {
        lower(ctx, |l| {
            let mixed = l.read(mixed)?;
            let fv = l.read(f)?;
            let bv = l.read(b)?;
            let dt = l.read(dt)?;
            let al = l.read(al)?;
            let slab = l.read(p.state)?;
            let slots = l.slots(p)?;
            let tuning = l.tuning();
            let (yv, next) = backend_xla::lower::stablehlo::ssm::kda_step(
                l.f(),
                mixed,
                fv,
                bv,
                dt,
                al,
                slab,
                slots,
                heads,
                d,
                eps,
                floor,
                y.landing(),
                tuning,
            )?;
            l.land(y, yv)?;
            l.land(p.state, next)
        })
    }

    pub fn kda_chunked(
        ctx: &Ctx<'_>,
        mixed: RaggedTensor,
        f: Tensor,
        b: Tensor,
        dt: Tensor,
        al: Tensor,
        p: &RecurrentPool,
        heads: u32,
        d: u32,
        eps: f32,
        floor: f32,
        y: Tensor,
    ) -> Result<(), Error> {
        lower(ctx, |l| {
            let data = l.read(mixed.data)?;
            let fv = l.read(f)?;
            let bv = l.read(b)?;
            let dt = l.read(dt)?;
            let al = l.read(al)?;
            let slab = l.read(p.state)?;
            let indptr = l.read(mixed.indptr)?;
            let slots = l.slots(p)?;
            let tuning = l.tuning();
            let (yv, next) = backend_xla::lower::stablehlo::ssm::kda_chunked(
                l.f(),
                backend_xla::lower::stablehlo::tensor::RaggedTensor { data, indptr },
                fv,
                bv,
                dt,
                al,
                slab,
                slots,
                heads,
                d,
                eps,
                floor,
                y.landing(),
                tuning,
            )?;
            l.land(y, yv)?;
            l.land(p.state, next)
        })
    }

    pub fn kda_committed(
        ctx: &Ctx<'_>,
        mixed: Tensor,
        indptr: Tensor,
        committed: &Committed,
        f: Tensor,
        b: Tensor,
        dt: Tensor,
        al: Tensor,
        p: &RecurrentPool,
        heads: u32,
        d: u32,
        eps: f32,
        floor: f32,
        y: Tensor,
    ) -> Result<(), Error> {
        lower(ctx, |l| {
            let mixed = l.read(mixed)?;
            let fv = l.read(f)?;
            let bv = l.read(b)?;
            let dt = l.read(dt)?;
            let al = l.read(al)?;
            let slab = l.read(p.state)?;
            let indptr = l.read(indptr)?;
            let s = seat(l, committed)?;
            let tuning = l.tuning();
            let (yv, next) = backend_xla::lower::stablehlo::ssm::kda_committed(
                l.f(),
                mixed,
                indptr,
                s,
                fv,
                bv,
                dt,
                al,
                slab,
                heads,
                d,
                eps,
                floor,
                y.landing(),
                tuning,
            )?;
            l.land(y, yv)?;
            l.land(p.state, next)
        })
    }

    pub fn causal_conv1d_chunked_biased(
        ctx: &Ctx<'_>,
        x: RaggedTensor,
        w: Tensor,
        bias: Tensor,
        p: &RecurrentPool,
        k: u32,
        y: Tensor,
    ) -> Result<(), Error> {
        lower(ctx, |l| {
            let data = l.read(x.data)?;
            let w = l.read(w)?;
            let bias = l.read(bias)?;
            let bank = l.read(p.conv_state)?;
            let indptr = l.read(x.indptr)?;
            let slots = l.slots(p)?;
            let (yv, next) = backend_xla::lower::stablehlo::ssm::causal_conv1d_chunked(
                l.f(),
                backend_xla::lower::stablehlo::tensor::RaggedTensor { data, indptr },
                w,
                Some(bias),
                bank,
                slots,
                k,
                1,
                y.landing(),
            )?;
            l.land(y, yv)?;
            l.land(p.new_conv_state, next)
        })
    }

    pub fn causal_conv1d_biased(
        ctx: &Ctx<'_>,
        x: Tensor,
        w: Tensor,
        bias: Tensor,
        p: &RecurrentPool,
        k: u32,
        y: Tensor,
    ) -> Result<(), Error> {
        lower(ctx, |l| {
            let (x, w, bias, bank, slots) = (
                l.read(x)?,
                l.read(w)?,
                l.read(bias)?,
                l.read(p.conv_state)?,
                l.slots(p)?,
            );
            let (yv, next) = backend_xla::lower::stablehlo::ssm::causal_conv1d(
                l.f(),
                x,
                w,
                Some(bias),
                bank,
                slots,
                k,
                1,
                y.landing(),
            )?;
            l.land(y, yv)?;
            l.land(p.new_conv_state, next)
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

    pub fn mamba2_chunked(
        ctx: &Ctx<'_>,
        xbc: RaggedTensor,
        dt: Tensor,
        z: Tensor,
        m: &Mamba2,
        p: &RecurrentPool,
        y: Tensor,
    ) -> Result<(), Error> {
        lower(ctx, |l| {
            let data = l.read(xbc.data)?;
            let (dt, z) = (l.read(dt)?, l.read(z)?);
            let mb = banks(l, m)?;
            let slab = l.read(p.state)?;
            let indptr = l.read(xbc.indptr)?;
            let slots = l.slots(p)?;
            let tuning = l.tuning();
            let (yv, next) = backend_xla::lower::stablehlo::ssm::mamba2_chunked(
                l.f(),
                backend_xla::lower::stablehlo::tensor::RaggedTensor { data, indptr },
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

    pub fn mamba2_committed(
        ctx: &Ctx<'_>,
        xbc: Tensor,
        indptr: Tensor,
        committed: &Committed,
        dt: Tensor,
        z: Tensor,
        m: &Mamba2,
        p: &RecurrentPool,
        y: Tensor,
    ) -> Result<(), Error> {
        lower(ctx, |l| {
            let xbc = l.read(xbc)?;
            let (dt, z) = (l.read(dt)?, l.read(z)?);
            let mb = banks(l, m)?;
            let slab = l.read(p.state)?;
            let indptr = l.read(indptr)?;
            let s = seat(l, committed)?;
            let tuning = l.tuning();
            let (yv, next) = backend_xla::lower::stablehlo::ssm::mamba2_committed(
                l.f(),
                xbc,
                indptr,
                s,
                dt,
                z,
                mb,
                slab,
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

#[test]
fn the_chunked_conv_walks_each_lane_from_its_window() {
    // Lanes of 5, 0, 7 and 2 rows, then two padded rows.
    let (c, k, dil, slots) = (24usize, 3usize, 2usize, 6usize);
    let hist = (k - 1) * dil + 1;
    let indptr = [0i32, 5, 5, 12, 14, 14];
    let rows = 16usize;
    let lane_slot = [4i32, 0, 2, 5, 1];
    let mut slot_of_row = vec![DROP; rows];
    for l in 0..5 {
        for t in indptr[l]..indptr[l + 1] {
            slot_of_row[t as usize] = lane_slot[l];
        }
    }
    let mut rng = Rng(11);
    let xs = rng.bf16s(rows * c, 1.0);
    let ws = rng.bf16s(c * k, 0.5);
    let bank0 = rng.f32s(slots * hist * c, -1.0, 1.0);

    for residual in [false, true] {
        let dil = if residual { 1 } else { dil };
        let hist = (k - 1) * dil + 1;
        let bank0 = &bank0[..slots * hist * c];
        let mut b = Bench::new();
        let x = b.bf16(rows as u32, c as u32, &xs);
        let ip = b.i32(indptr.len() as u32, 1, &indptr);
        let w = b.bf16(c as u32, k as u32, &ws);
        let bank = b.f32(slots as u32, (hist * c) as u32, bank0);
        let sl = b.i32(rows as u32, 1, &slot_of_row);
        let y = b.zeros(Dtype::Bf16, rows as u32, c as u32);
        let p = pool(bank, sl);
        let rt = RaggedTensor {
            data: x,
            indptr: ip,
        };
        let ran = b
            .run(|ctx| {
                if residual {
                    ssm::short_conv_chunked(ctx, rt, w, &p, k as u32, y)
                } else {
                    ssm::causal_conv1d_chunked(ctx, rt, w, &p, k as u32, dil as u32, y)
                }
            })
            .unwrap();
        if !ran {
            return;
        }
        let mut want_bank = bank0.to_vec();
        let got_y = b.read_f32(y);
        for l in 0..5 {
            let (lo, hi) = (indptr[l] as usize, indptr[l + 1] as usize);
            if hi == lo {
                continue;
            }
            let s = lane_slot[l] as usize;
            let past = &bank0[s * hist * c..(s + 1) * hist * c];
            let (yr, next) = conv_ref(&xs[lo * c..hi * c], c, &ws, k, dil, past, hi - lo, residual);
            want_bank[s * hist * c..(s + 1) * hist * c].copy_from_slice(&next);
            assert_close(&got_y[lo * c..hi * c], &yr, 2e-2, 1e-2);
        }
        assert_close(&b.read_f32(bank), &want_bank, 0.0, 0.0);
    }
}

/// A prompt's fire (lanes few beside its rows) convolves its rows in one
/// pass and takes each lane's first rows again from its kept rows: lanes of
/// 100, 2 and 130 rows, then padded rows, over a bf16 bank.
#[test]
fn a_tall_fires_conv_walks_each_lane_from_its_window() {
    let (c, k, dil, slots) = (24usize, 4usize, 1usize, 5usize);
    let hist = (k - 1) * dil + 1;
    let indptr = [0i32, 100, 102, 232];
    let rows = 256usize;
    let lane_slot = [3i32, 1, 4];
    let mut slot_of_row = vec![DROP; rows];
    for l in 0..3 {
        for t in indptr[l]..indptr[l + 1] {
            slot_of_row[t as usize] = lane_slot[l];
        }
    }
    let mut rng = Rng(17);
    let xs = rng.bf16s(rows * c, 1.0);
    let ws = rng.bf16s(c * k, 0.5);
    let bank0: Vec<f32> = rng
        .f32s(slots * hist * c, -1.0, 1.0)
        .into_iter()
        .map(round_bf16)
        .collect();
    let mut b = Bench::new();
    let x = b.bf16(rows as u32, c as u32, &xs);
    let ip = b.i32(indptr.len() as u32, 1, &indptr);
    let w = b.bf16(c as u32, k as u32, &ws);
    let bank = b.bf16(slots as u32, (hist * c) as u32, &bank0);
    let sl = b.i32(rows as u32, 1, &slot_of_row);
    let y = b.zeros(Dtype::Bf16, rows as u32, c as u32);
    let p = pool(bank, sl);
    let rt = RaggedTensor {
        data: x,
        indptr: ip,
    };
    let ran = b
        .run(|ctx| ssm::causal_conv1d_chunked(ctx, rt, w, &p, k as u32, dil as u32, y))
        .unwrap();
    if !ran {
        return;
    }
    let mut want_bank = bank0.clone();
    let got_y = b.read_f32(y);
    for l in 0..3 {
        let (lo, hi) = (indptr[l] as usize, indptr[l + 1] as usize);
        let s = lane_slot[l] as usize;
        let past = &bank0[s * hist * c..(s + 1) * hist * c];
        let (yr, next) = conv_ref(&xs[lo * c..hi * c], c, &ws, k, dil, past, hi - lo, false);
        want_bank[s * hist * c..(s + 1) * hist * c].copy_from_slice(&next);
        assert_close(&got_y[lo * c..hi * c], &yr, 2e-2, 1e-2);
    }
    assert_close(&b.read_f32(bank), &want_bank, 0.0, 0.0);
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

/// A seat window: lanes `lane0..lane0+2` of the seat tables, with replayed
/// rows ahead of their own.
#[test]
fn the_committed_conv_lands_the_window_after_the_commit() {
    let (c, k, dil, slots) = (16usize, 4usize, 1usize, 4usize);
    let hist = (k - 1) * dil + 1;
    let indptr = [0i32, 3, 4, 4];
    let lane0 = 1u32;
    let replay = [9i32, 2, 1, 3];
    let commit = [9i32, 4, 0, 2];
    let seat_slots = [9i32, 3, 1, -1];
    // Extended spans: 5, 2, 3 → 10 rows, plus 2 padded.
    let rows = 12usize;
    let mut rng = Rng(5);
    let xs = rng.bf16s(rows * c, 1.0);
    let ws = rng.bf16s(c * k, 0.5);
    let bank0 = rng.f32s(slots * hist * c, -1.0, 1.0);
    let mut b = Bench::new();
    let x = b.bf16(rows as u32, c as u32, &xs);
    let ip = b.i32(4, 1, &indptr);
    let rp = b.i32(4, 1, &replay);
    let cm = b.i32(4, 1, &commit);
    let ss = b.i32(4, 1, &seat_slots);
    let w = b.bf16(c as u32, k as u32, &ws);
    let bank = b.f32(slots as u32, (hist * c) as u32, &bank0);
    let sl = b.i32(rows as u32, 1, &vec![0; rows]);
    let y = b.zeros(Dtype::Bf16, rows as u32, c as u32);
    let p = pool(bank, sl);
    let seat = Committed {
        replay: rp,
        commit: cm,
        slots: ss,
        lane0,
    };
    if !b
        .run(|ctx| ssm::causal_conv1d_committed(ctx, x, ip, &seat, w, &p, k as u32, dil as u32, y))
        .unwrap()
    {
        return;
    }
    let mut want_bank = bank0.clone();
    let got_y = b.read_f32(y);
    let mut begin = 0usize;
    for r in 0..3 {
        let g = lane0 as usize + r;
        let span = (indptr[r + 1] - indptr[r] + replay[g]) as usize;
        let slot = seat_slots[g];
        if slot >= 0 {
            let s = slot as usize;
            let past = &bank0[s * hist * c..(s + 1) * hist * c];
            let keep = (commit[g] as usize).min(span);
            let (yr, next) = conv_ref(
                &xs[begin * c..(begin + span) * c],
                c,
                &ws,
                k,
                dil,
                past,
                keep,
                false,
            );
            assert_close(&got_y[begin * c..(begin + span) * c], &yr, 2e-2, 1e-2);
            if keep > 0 {
                want_bank[s * hist * c..(s + 1) * hist * c].copy_from_slice(&next);
            }
        }
        begin += span;
    }
    assert_close(&b.read_f32(bank), &want_bank, 0.0, 0.0);
}

#[test]
fn the_gdn_prep_derives_decay_and_beta() {
    let (rows, vh) = (5usize, 12usize);
    let mut rng = Rng(3);
    let ba: Vec<f32> = rng.bf16s(rows * 2 * vh, 4.0);
    let mut dtb = rng.bf16s(vh, 1.0);
    dtb[0] = 24.0; // past the softplus cut
    let alog = rng.f32s(vh, -1.0, 1.0);
    let mut b = Bench::new();
    let bat = b.bf16(rows as u32, (2 * vh) as u32, &ba);
    let dt = b.bf16(1, vh as u32, &dtb);
    let al = b.f32(1, vh as u32, &alog);
    let g = b.zeros(Dtype::F32, rows as u32, (2 * vh) as u32);
    if !b.run(|ctx| ssm::gdn_prep(ctx, bat, dt, al, g)).unwrap() {
        return;
    }
    let mut want = vec![0.0; rows * 2 * vh];
    for t in 0..rows {
        for h in 0..vh {
            let bv = ba[t * 2 * vh + h];
            let av = ba[t * 2 * vh + vh + h];
            let z = av + dtb[h];
            let sp = if z <= 20.0 { (1.0 + z.exp()).ln() } else { z };
            want[t * 2 * vh + h] = -alog[h].exp() * sp;
            want[t * 2 * vh + vh + h] = 1.0 / (1.0 + (-bv).exp());
        }
    }
    assert_close(&b.read_f32(g), &want, 1e-5, 1e-5);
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

    /// A form whose products round `stages` times in turn.
    fn chained(mut self, stages: usize) -> Bf16Check {
        self.stages = stages;
        self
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

/// A decode over a bank of wide slots (a slot's state is blocks of rows)
/// steps its lanes in rounds, the rounds past the first in a loop: each lane
/// still folds its token into its own slot.
#[test]
fn the_gated_delta_decode_in_rounds_folds_one_token_per_lane() {
    let g = Gdn {
        hk: 1,
        hv: 64,
        dk: 128,
        dv: 128,
    };
    // A 4 MiB round holds 4 of these 1M-element states: 8 lanes are 2 rounds.
    let (rows, slots, width) = (8usize, 9usize, 16384usize);
    let per = g.stride() / width;
    let mut rng = Rng(23);
    let (qkv, gates) = gdn_inputs(&mut rng, &g, rows);
    let bank0 = rng.f32s(slots * g.stride(), -0.5, 0.5);
    let slot_of = [7i32, 2, 3, 0, 4, 8, 1, 5];
    let mut b = Bench::new();
    let x = b.bf16(rows as u32, g.width() as u32, &qkv);
    let z = b.zeros(Dtype::Bf16, rows as u32, (g.hv * g.dv) as u32);
    let gt = b.f32(rows as u32, (2 * g.hv) as u32, &gates);
    let bank = b.f32((slots * per) as u32, width as u32, &bank0);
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
    let mut ys = Bf16Check::new("the rows", g.dk);
    let got = b.read_f32(y);
    let w = g.hv * g.dv;
    for t in 0..rows {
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

#[test]
fn many_lanes_of_a_tall_state_slot_take_and_land_their_own_blocks() {
    let g = Gdn {
        hk: 1,
        hv: 1,
        dk: 128,
        dv: 128,
    };
    // One round holds every lane of these 16K-element states; laid 32 wide,
    // a slot is 512 rows: past the lanes sliced one by one, the lanes take
    // and land their blocks in a loop.
    let (rows, slots, width) = (20usize, 21usize, 32usize);
    let per = g.stride() / width;
    let mut rng = Rng(23);
    let (qkv, gates) = gdn_inputs(&mut rng, &g, rows);
    let bank0 = rng.f32s(slots * g.stride(), -0.5, 0.5);
    let slot_of: Vec<i32> = (0..20).map(|i| (i * 13 + 5) % 21).collect();
    let mut b = Bench::new();
    let x = b.bf16(rows as u32, g.width() as u32, &qkv);
    let z = b.zeros(Dtype::Bf16, rows as u32, (g.hv * g.dv) as u32);
    let gt = b.f32(rows as u32, (2 * g.hv) as u32, &gates);
    let bank = b.f32((slots * per) as u32, width as u32, &bank0);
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
    let mut ys = Bf16Check::new("the rows", g.dk);
    let got = b.read_f32(y);
    let w = g.hv * g.dv;
    for t in 0..rows {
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

#[test]
fn the_gated_delta_decode_pads_a_partial_round_and_folds_each_lane() {
    let g = Gdn {
        hk: 1,
        hv: 64,
        dk: 128,
        dv: 128,
    };
    // A 4 MiB round holds 4 of these 1M-element states: 7 lanes are a round
    // and a partial one, padded to a whole round and walked in the loop (a
    // buffered fire's carried rows beside its lanes leave such a remainder).
    let (rows, slots, width) = (7usize, 9usize, 16384usize);
    let per = g.stride() / width;
    let mut rng = Rng(23);
    let (qkv, gates) = gdn_inputs(&mut rng, &g, rows);
    let bank0 = rng.f32s(slots * g.stride(), -0.5, 0.5);
    let slot_of = [7i32, 2, 3, 0, 4, 8, 1];
    let mut b = Bench::new();
    let x = b.bf16(rows as u32, g.width() as u32, &qkv);
    let z = b.zeros(Dtype::Bf16, rows as u32, (g.hv * g.dv) as u32);
    let gt = b.f32(rows as u32, (2 * g.hv) as u32, &gates);
    let bank = b.f32((slots * per) as u32, width as u32, &bank0);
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
    let mut ys = Bf16Check::new("the rows", g.dk);
    let got = b.read_f32(y);
    let w = g.hv * g.dv;
    for t in 0..rows {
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

/// `bank` (`slots` blocks of `block` elements) laid with slot `s` at block
/// `map(s)` of a bank of `blocks` blocks, a loud garbage value elsewhere.
fn lay_bank(bank: &[f32], block: usize, slots: usize, map: PageMap, blocks: usize) -> Vec<f32> {
    let mut out = vec![64.0f32; blocks * block];
    for s in 0..slots {
        let at = map.page(s as i64) as usize * block;
        out[at..at + block].copy_from_slice(&bank[s * block..(s + 1) * block]);
    }
    out
}

/// A laid bank read back as its `slots` blocks, and whether every block no
/// slot lies in still holds its garbage.
fn unlay_bank(laid: &[f32], block: usize, slots: usize, map: PageMap) -> (Vec<f32>, bool) {
    let mut out = vec![0.0f32; slots * block];
    let mut held = vec![false; laid.len() / block];
    for s in 0..slots {
        let at = map.page(s as i64) as usize;
        held[at] = true;
        out[s * block..(s + 1) * block].copy_from_slice(&laid[at * block..(at + 1) * block]);
    }
    let clean = held.iter().enumerate().all(|(at, &h)| {
        h || laid[at * block..(at + 1) * block]
            .iter()
            .all(|&x| x == 64.0)
    });
    (out, clean)
}

const SLOT_MAP: PageMap = PageMap {
    stride: 3,
    offset: 2,
};

/// A gated-delta decode of `rows` lanes over a bank of `per` rows a slot,
/// laid by `map`: `y`, the bank read back as its slots, and whether no
/// write landed outside a slot.
fn gdn_decode_mapped(map: PageMap, rows: usize, per: usize) -> Option<(Vec<f32>, Vec<f32>, bool)> {
    let g = Gdn {
        hk: 2,
        hv: 4,
        dk: 16,
        dv: 12,
    };
    let slots = rows + 3;
    let mut rng = Rng(41);
    let (qkv, gates) = gdn_inputs(&mut rng, &g, rows);
    let bank0 = rng.f32s(slots * g.stride(), -0.5, 0.5);
    // Every lane its own slot, backwards. (No dropped lane: a slot-blocked
    // bank's sliced lanes land a `DROP` lane at a clamped row, slot 0 of an
    // identity bank, which the engine never asks; the chunked test pads.)
    let slot_of: Vec<i32> = (0..rows).map(|r| (slots - 1 - r) as i32).collect();
    let blocks = map.page(slots as i64 - 1) as usize + 1;
    let laid = lay_bank(&bank0, g.stride(), slots, map, blocks);
    let width = g.stride() / per;
    let mut b = Bench::new();
    let x = b.bf16(rows as u32, g.width() as u32, &qkv);
    let z = b.zeros(Dtype::Bf16, rows as u32, (g.hv * g.dv) as u32);
    let gt = b.f32(rows as u32, (2 * g.hv) as u32, &gates);
    let bank = b.f32((blocks * per) as u32, width as u32, &laid);
    let sl = b.i32(rows as u32, 1, &slot_of);
    let y = b.zeros(Dtype::F32, rows as u32, (g.hv * g.dv) as u32);
    let p = RecurrentPool {
        map,
        ..pool(bank, sl)
    };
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
        return None;
    }
    let (got, clean) = unlay_bank(&b.read_f32(bank), g.stride(), slots, map);
    Some((b.read_f32(y), got, clean))
}

/// A state bank laid by a slot map (slot `s` at block `3s + 2`, garbage
/// between) steps every lane as the identity bank does, bit for bit: one
/// row a slot and blocks of rows, a fire short enough to slice its lanes
/// and one wide enough to gather them.
#[test]
fn a_mapped_state_bank_steps_what_the_identity_bank_steps() {
    for (rows, per) in [(5usize, 1usize), (20, 1), (5, 4), (20, 4)] {
        let Some(want) = gdn_decode_mapped(PageMap::IDENTITY, rows, per) else {
            return;
        };
        let got = gdn_decode_mapped(SLOT_MAP, rows, per).expect("the device ran once");
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&got.0),
            bits(&want.0),
            "{rows} lanes, {per} rows a slot: y"
        );
        assert_eq!(
            bits(&got.1),
            bits(&want.1),
            "{rows} lanes, {per} rows a slot: bank"
        );
        assert!(
            got.2,
            "{rows} lanes, {per} rows a slot: a write left its slot"
        );
    }
}

/// A chunked walk over a mapped bank: lanes' slots by the map, a padded
/// lane reading the sink as `-(s) - 1` (mapped, never written).
#[test]
fn a_mapped_state_bank_walks_chunked_lanes_and_a_padded_one() {
    let g = Gdn {
        hk: 1,
        hv: 2,
        dk: 32,
        dv: 24,
    };
    let indptr = vec![0i32, 70, 75, 76, 79];
    let rows = 79usize;
    // Three lanes, then a padded lane reading the sink slot 5.
    let lane_slot = [3i32, 0, 1, -6];
    let slots = 6usize;
    let run = |map: PageMap| -> Option<(Vec<f32>, Vec<f32>, bool)> {
        let mut slot_of_row = vec![DROP; rows];
        for l in 0..lane_slot.len() {
            for t in indptr[l]..indptr[l + 1] {
                slot_of_row[t as usize] = lane_slot[l];
            }
        }
        let mut rng = Rng(43);
        let (qkv, gates) = gdn_inputs(&mut rng, &g, rows);
        let bank0 = rng.f32s(slots * g.stride(), -0.5, 0.5);
        let blocks = map.page(slots as i64 - 1) as usize + 1;
        let laid = lay_bank(&bank0, g.stride(), slots, map, blocks);
        let mut b = Bench::new();
        let x = b.bf16(rows as u32, g.width() as u32, &qkv);
        let ip = b.i32(indptr.len() as u32, 1, &indptr);
        let z = b.zeros(Dtype::Bf16, rows as u32, (g.hv * g.dv) as u32);
        let gt = b.f32(rows as u32, (2 * g.hv) as u32, &gates);
        let bank = b.f32(blocks as u32, g.stride() as u32, &laid);
        let sl = b.i32(rows as u32, 1, &slot_of_row);
        let y = b.zeros(Dtype::F32, rows as u32, (g.hv * g.dv) as u32);
        let p = RecurrentPool {
            map,
            ..pool(bank, sl)
        };
        let rt = RaggedTensor {
            data: x,
            indptr: ip,
        };
        if !b
            .run(|ctx| {
                ssm::gated_delta_chunked(
                    ctx,
                    rt,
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
            return None;
        }
        let (got, clean) = unlay_bank(&b.read_f32(bank), g.stride(), slots, map);
        Some((b.read_f32(y), got, clean))
    };
    let Some(want) = run(PageMap::IDENTITY) else {
        return;
    };
    let got = run(SLOT_MAP).expect("the device ran once");
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let live = indptr[3] as usize * g.hv * g.dv;
    assert_eq!(bits(&got.0[..live]), bits(&want.0[..live]), "y");
    assert_eq!(bits(&got.1), bits(&want.1), "bank");
    assert!(got.2, "a write left its slot");
}

#[test]
fn the_chunked_gated_delta_matches_the_token_walk() {
    let g = Gdn {
        hk: 1,
        hv: 2,
        dk: 32,
        dv: 24,
    };
    // Lanes of 70 (two chunks), 0, 5, 1 and 130 rows, then 3 padded rows
    // (64-row chunks); then lanes of 300 and 141 rows (128-row chunks).
    for (indptr, rows, lane_slot) in [
        (
            vec![0i32, 70, 70, 75, 76, 206],
            209usize,
            vec![3i32, 0, 1, 4, 2],
        ),
        (vec![0i32, 300, 441], 443, vec![5, 1]),
    ] {
        let lanes = indptr.len() - 1;
        let slots = 6usize;
        let mut slot_of_row = vec![DROP; rows];
        for l in 0..lanes {
            for t in indptr[l]..indptr[l + 1] {
                slot_of_row[t as usize] = lane_slot[l];
            }
        }
        let mut rng = Rng(33);
        let (qkv, gates) = gdn_inputs(&mut rng, &g, rows);
        let bank0 = rng.f32s(slots * g.stride(), -0.5, 0.5);
        let mut b = Bench::new();
        let x = b.bf16(rows as u32, g.width() as u32, &qkv);
        let ip = b.i32(indptr.len() as u32, 1, &indptr);
        let z = b.zeros(Dtype::Bf16, rows as u32, (g.hv * g.dv) as u32);
        let gt = b.f32(rows as u32, (2 * g.hv) as u32, &gates);
        let bank = b.f32(slots as u32, g.stride() as u32, &bank0);
        let sl = b.i32(rows as u32, 1, &slot_of_row);
        let y = b.zeros(Dtype::F32, rows as u32, (g.hv * g.dv) as u32);
        let p = pool(bank, sl);
        let rt = RaggedTensor {
            data: x,
            indptr: ip,
        };
        if !b
            .run(|ctx| {
                ssm::gated_delta_chunked(
                    ctx,
                    rt,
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
        let mut ys = Bf16Check::new("the rows", g.dk).chained(2);
        let got = b.read_f32(y);
        let w = g.hv * g.dv;
        for l in 0..lanes {
            let s = lane_slot[l] as usize;
            for t in indptr[l] as usize..indptr[l + 1] as usize {
                let at = s * g.stride()..(s + 1) * g.stride();
                let yr = g.token(&qkv, &gates, t, &mut want[at.clone()]);
                let ym = g.token_mag(&qkv, &gates, t, &mut mag[at]);
                ys.add(&got[t * w..(t + 1) * w], &yr, &ym);
            }
        }
        ys.finish();
        let mut bs = Bf16Check::new("the bank", g.dk).chained(2);
        bs.add(&b.read_f32(bank), &want, &mag);
        bs.finish();
    }
}

#[test]
fn the_committed_gated_delta_lands_the_state_after_the_commit() {
    let g = Gdn {
        hk: 2,
        hv: 2,
        dk: 16,
        dv: 16,
    };
    let indptr = [0i32, 3, 4, 4, 70];
    let lane0 = 1u32;
    let replay = [0i32, 2, 1, 3, 0];
    let commit = [0i32, 4, 0, 2, 67];
    let seat_slots = [0i32, 3, 1, -1, 0];
    // Extended spans: 5, 2, 3, 66 → 76 rows, plus 4 padded.
    let rows = 80usize;
    let slots = 4usize;
    let mut rng = Rng(9);
    let (qkv, gates) = gdn_inputs(&mut rng, &g, rows);
    let bank0 = rng.f32s(slots * g.stride(), -0.5, 0.5);
    let mut b = Bench::new();
    let x = b.bf16(rows as u32, g.width() as u32, &qkv);
    let ip = b.i32(5, 1, &indptr);
    let rp = b.i32(5, 1, &replay);
    let cm = b.i32(5, 1, &commit);
    let ss = b.i32(5, 1, &seat_slots);
    let gt = b.f32(rows as u32, (2 * g.hv) as u32, &gates);
    let bank = b.f32(slots as u32, g.stride() as u32, &bank0);
    let sl = b.i32(rows as u32, 1, &vec![0; rows]);
    let y = b.zeros(Dtype::F32, rows as u32, (g.hv * g.dv) as u32);
    let p = pool(bank, sl);
    let seat = Committed {
        replay: rp,
        commit: cm,
        slots: ss,
        lane0,
    };
    if !b
        .run(|ctx| {
            ssm::gated_delta_committed(
                ctx,
                x,
                ip,
                &seat,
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
    let mut want_bank = bank0.clone();
    let mut mag_bank: Vec<f32> = bank0.iter().map(|v| v.abs()).collect();
    let mut ys = Bf16Check::new("the rows", g.dk).chained(2);
    let got = b.read_f32(y);
    let w = g.hv * g.dv;
    let mut begin = 0usize;
    for r in 0..4 {
        let gl = lane0 as usize + r;
        let span = (indptr[r + 1] - indptr[r] + replay[gl]) as usize;
        let slot = seat_slots[gl];
        if slot >= 0 {
            let s = slot as usize;
            let mut st = bank0[s * g.stride()..(s + 1) * g.stride()].to_vec();
            let mut sm: Vec<f32> = st.iter().map(|v| v.abs()).collect();
            let keep = (commit[gl].max(0) as usize).min(span);
            for t in 0..span {
                let yr = g.token(&qkv, &gates, begin + t, &mut st);
                let ym = g.token_mag(&qkv, &gates, begin + t, &mut sm);
                let at = (begin + t) * w;
                ys.add(&got[at..at + w], &yr, &ym);
                if t + 1 == keep {
                    want_bank[s * g.stride()..(s + 1) * g.stride()].copy_from_slice(&st);
                    mag_bank[s * g.stride()..(s + 1) * g.stride()].copy_from_slice(&sm);
                }
            }
        }
        begin += span;
    }
    ys.finish();
    let mut bs = Bf16Check::new("the bank", g.dk).chained(2);
    bs.add(&b.read_f32(bank), &want_bank, &mag_bank);
    bs.finish();
}

// -------------------------------------------------------------------- KDA

struct Kda {
    heads: usize,
    d: usize,
    eps: f32,
    floor: f32,
}

impl Kda {
    fn stride(&self) -> usize {
        self.heads * self.d * self.d
    }
    #[allow(clippy::too_many_arguments)]
    fn token(
        &self,
        mixed: &[f32],
        f: &[f32],
        bproj: &[f32],
        dt: &[f32],
        alog: &[f32],
        t: usize,
        state: &mut [f32],
    ) -> Vec<f32> {
        self.token_by(mixed, f, bproj, dt, alog, t, state, delta_token)
    }

    /// The magnitudes `token`'s products sum, over a magnitude state.
    #[allow(clippy::too_many_arguments)]
    fn token_mag(
        &self,
        mixed: &[f32],
        f: &[f32],
        bproj: &[f32],
        dt: &[f32],
        alog: &[f32],
        t: usize,
        mag: &mut [f32],
    ) -> Vec<f32> {
        self.token_by(mixed, f, bproj, dt, alog, t, mag, delta_token_mag)
    }

    #[allow(clippy::too_many_arguments)]
    fn token_by(
        &self,
        mixed: &[f32],
        f: &[f32],
        bproj: &[f32],
        dt: &[f32],
        alog: &[f32],
        t: usize,
        state: &mut [f32],
        step: Step,
    ) -> Vec<f32> {
        let (h, d) = (self.heads, self.d);
        let wide = h * d;
        let row = &mixed[t * 3 * wide..(t + 1) * 3 * wide];
        let mut y = Vec::with_capacity(wide);
        for hh in 0..h {
            let q = l2(
                &row[hh * d..(hh + 1) * d],
                self.eps,
                1.0 / (d as f32).sqrt(),
            );
            let k = l2(&row[wide + hh * d..wide + (hh + 1) * d], self.eps, 1.0);
            let v = &row[2 * wide + hh * d..2 * wide + (hh + 1) * d];
            let alpha = alog[hh].exp();
            let a: Vec<f32> = (0..d)
                .map(|i| {
                    let z = f[t * wide + hh * d + i] + dt[hh * d + i];
                    if self.floor != 0.0 {
                        (self.floor / (1.0 + (-alpha * z).exp())).exp()
                    } else {
                        let sp = if z > 20.0 { z } else { (1.0 + z.exp()).ln() };
                        (-alpha * sp).exp()
                    }
                })
                .collect();
            let beta = 1.0 / (1.0 + (-bproj[t * h + hh]).exp());
            let s = &mut state[hh * d * d..(hh + 1) * d * d];
            y.extend(step(s, &q, &k, v, &a, beta));
        }
        y
    }
}

#[test]
fn kda_walks_per_channel_decay_in_step_chunked_and_committed_forms() {
    for floor in [-4.0f32, 0.0] {
        let kd = Kda {
            heads: 2,
            d: 16,
            eps: 1e-6,
            floor,
        };
        let wide = kd.heads * kd.d;
        // Lanes of 21 (two chunks), 0 and 3 rows, then one padded row.
        let indptr = [0i32, 21, 21, 24];
        let rows = 25usize;
        let lane_slot = [2i32, 0, 1];
        let slots = 3usize;
        let mut slot_of_row = vec![DROP; rows];
        for l in 0..3 {
            for t in indptr[l]..indptr[l + 1] {
                slot_of_row[t as usize] = lane_slot[l];
            }
        }
        let mut rng = Rng(77);
        let mixed = rng.bf16s(rows * 3 * wide, 1.0);
        let fp = rng.bf16s(rows * wide, 2.0);
        let bp = rng.bf16s(rows * kd.heads, 2.0);
        let dt = rng.f32s(wide, -0.5, 0.5);
        let alog = rng.f32s(kd.heads, -1.0, 0.5);
        let bank0 = rng.f32s(slots * kd.stride(), -0.5, 0.5);

        // Chunked.
        let mut b = Bench::new();
        let m = b.bf16(rows as u32, (3 * wide) as u32, &mixed);
        let ip = b.i32(4, 1, &indptr);
        let ft = b.bf16(rows as u32, wide as u32, &fp);
        let bt = b.bf16(rows as u32, kd.heads as u32, &bp);
        let dtt = b.f32(1, wide as u32, &dt);
        let alt = b.f32(1, kd.heads as u32, &alog);
        let bank = b.f32(slots as u32, kd.stride() as u32, &bank0);
        let sl = b.i32(rows as u32, 1, &slot_of_row);
        let y = b.zeros(Dtype::F32, rows as u32, wide as u32);
        let p = pool(bank, sl);
        let rt = RaggedTensor {
            data: m,
            indptr: ip,
        };
        if !b
            .run(|ctx| {
                ssm::kda_chunked(
                    ctx,
                    rt,
                    ft,
                    bt,
                    dtt,
                    alt,
                    &p,
                    kd.heads as u32,
                    kd.d as u32,
                    kd.eps,
                    kd.floor,
                    y,
                )
            })
            .unwrap()
        {
            return;
        }
        let mut want = bank0.clone();
        let mut mag: Vec<f32> = bank0.iter().map(|v| v.abs()).collect();
        let mut ys = Bf16Check::new("the rows", kd.d).chained(2);
        let got = b.read_f32(y);
        for l in 0..3 {
            let s = lane_slot[l] as usize;
            for t in indptr[l] as usize..indptr[l + 1] as usize {
                let at = s * kd.stride()..(s + 1) * kd.stride();
                let yr = kd.token(&mixed, &fp, &bp, &dt, &alog, t, &mut want[at.clone()]);
                let ym = kd.token_mag(&mixed, &fp, &bp, &dt, &alog, t, &mut mag[at]);
                ys.add(&got[t * wide..(t + 1) * wide], &yr, &ym);
            }
        }
        ys.finish();
        let mut bs = Bf16Check::new("the bank", kd.d).chained(2);
        bs.add(&b.read_f32(bank), &want, &mag);
        bs.finish();

        // Step: rows 0..4 as four lanes, one dropped.
        let step_slots = [1i32, DROP, 0, 2];
        let mut b = Bench::new();
        let m = b.bf16(4, (3 * wide) as u32, &mixed[..4 * 3 * wide]);
        let ft = b.bf16(4, wide as u32, &fp[..4 * wide]);
        let bt = b.bf16(4, kd.heads as u32, &bp[..4 * kd.heads]);
        let dtt = b.f32(1, wide as u32, &dt);
        let alt = b.f32(1, kd.heads as u32, &alog);
        let bank = b.f32(slots as u32, kd.stride() as u32, &bank0);
        let sl = b.i32(4, 1, &step_slots);
        let y = b.zeros(Dtype::F32, 4, wide as u32);
        let p = pool(bank, sl);
        b.run(|ctx| {
            ssm::kda_step(
                ctx,
                m,
                ft,
                bt,
                dtt,
                alt,
                &p,
                kd.heads as u32,
                kd.d as u32,
                kd.eps,
                kd.floor,
                y,
            )
        })
        .unwrap();
        let mut want = bank0.clone();
        let mut mag: Vec<f32> = bank0.iter().map(|v| v.abs()).collect();
        let mut ys = Bf16Check::new("the rows", kd.d);
        let got = b.read_f32(y);
        for t in 0..4 {
            if step_slots[t] == DROP {
                continue;
            }
            let s = step_slots[t] as usize;
            let at = s * kd.stride()..(s + 1) * kd.stride();
            let yr = kd.token(&mixed, &fp, &bp, &dt, &alog, t, &mut want[at.clone()]);
            let ym = kd.token_mag(&mixed, &fp, &bp, &dt, &alog, t, &mut mag[at]);
            ys.add(&got[t * wide..(t + 1) * wide], &yr, &ym);
        }
        ys.finish();
        let mut bs = Bf16Check::new("the bank", kd.d);
        bs.add(&b.read_f32(bank), &want, &mag);
        bs.finish();

        // Committed: lane 0 replays 2 and commits 9 of its 23; lane 1 commits none.
        let cindptr = [0i32, 21, 22];
        let replay = [2i32, 0];
        let commit = [9i32, 0];
        let seat_slots = [2i32, 1];
        let mut b = Bench::new();
        let m = b.bf16(rows as u32, (3 * wide) as u32, &mixed);
        let ip = b.i32(3, 1, &cindptr);
        let rp = b.i32(2, 1, &replay);
        let cm = b.i32(2, 1, &commit);
        let ss = b.i32(2, 1, &seat_slots);
        let ft = b.bf16(rows as u32, wide as u32, &fp);
        let bt = b.bf16(rows as u32, kd.heads as u32, &bp);
        let dtt = b.f32(1, wide as u32, &dt);
        let alt = b.f32(1, kd.heads as u32, &alog);
        let bank = b.f32(slots as u32, kd.stride() as u32, &bank0);
        let sl = b.i32(rows as u32, 1, &vec![0; rows]);
        let y = b.zeros(Dtype::F32, rows as u32, wide as u32);
        let p = pool(bank, sl);
        let seat = Committed {
            replay: rp,
            commit: cm,
            slots: ss,
            lane0: 0,
        };
        b.run(|ctx| {
            ssm::kda_committed(
                ctx,
                m,
                ip,
                &seat,
                ft,
                bt,
                dtt,
                alt,
                &p,
                kd.heads as u32,
                kd.d as u32,
                kd.eps,
                kd.floor,
                y,
            )
        })
        .unwrap();
        let mut want_bank = bank0.clone();
        let mut mag_bank: Vec<f32> = bank0.iter().map(|v| v.abs()).collect();
        let mut ys = Bf16Check::new("the rows", kd.d).chained(2);
        let got = b.read_f32(y);
        let mut begin = 0usize;
        for r in 0..2 {
            let span = (cindptr[r + 1] - cindptr[r] + replay[r]) as usize;
            let s = seat_slots[r] as usize;
            let mut st = bank0[s * kd.stride()..(s + 1) * kd.stride()].to_vec();
            let mut sm: Vec<f32> = st.iter().map(|v| v.abs()).collect();
            let keep = (commit[r] as usize).min(span);
            for t in 0..span {
                let yr = kd.token(&mixed, &fp, &bp, &dt, &alog, begin + t, &mut st);
                let ym = kd.token_mag(&mixed, &fp, &bp, &dt, &alog, begin + t, &mut sm);
                let at = (begin + t) * wide;
                ys.add(&got[at..at + wide], &yr, &ym);
                if t + 1 == keep {
                    want_bank[s * kd.stride()..(s + 1) * kd.stride()].copy_from_slice(&st);
                    mag_bank[s * kd.stride()..(s + 1) * kd.stride()].copy_from_slice(&sm);
                }
            }
            begin += span;
        }
        ys.finish();
        let mut bs = Bf16Check::new("the bank", kd.d).chained(2);
        bs.add(&b.read_f32(bank), &want_bank, &mag_bank);
        bs.finish();
    }
}

#[test]
fn the_block_dyn_conv_moves_its_taps_per_row() {
    // Lanes of 5, 0 and 4 rows, one padded row; 12 channels in groups of 4.
    let indptr = [0i32, 5, 5, 9];
    let (rows, c, taps, group) = (10usize, 12usize, 3usize, 4usize);
    let groups = c / group;
    let mut rng = Rng(41);
    let xs = rng.bf16s(rows * c, 1.0);
    let co = rng.bf16s(rows * 2 * taps * groups, 0.5);
    let ba = rng.bf16s(2 * taps * c, 0.5);
    for side in [0usize, 1] {
        let mut b = Bench::new();
        let x = b.bf16(rows as u32, c as u32, &xs);
        let ip = b.i32(4, 1, &indptr);
        let ct = b.bf16(rows as u32, (2 * taps * groups) as u32, &co);
        let bt = b.bf16((2 * taps) as u32, c as u32, &ba);
        let y = b.zeros(Dtype::Bf16, rows as u32, c as u32);
        if !b
            .run(|ctx| {
                backend_xla::lower::lower(ctx, |l| {
                    let x_v = (RaggedTensor {
                        data: x,
                        indptr: ip,
                    })
                    .try_map(|t| l.read(t))?;
                    let coeff_v = l.read(ct)?;
                    let base_v = l.read(bt)?;
                    let o_y = y;
                    let v = ssm::dyn_conv::block_dyn_conv(
                        l.f(),
                        x_v,
                        coeff_v,
                        base_v,
                        side as u32,
                        taps as u32,
                        group as u32,
                        o_y.landing(),
                    )?;
                    l.land(o_y, v)
                })
            })
            .unwrap()
        {
            return;
        }
        let got = b.read_f32(y);
        for l in 0..3 {
            let (lo, hi) = (indptr[l] as usize, indptr[l + 1] as usize);
            for t in 0..hi - lo {
                let row = lo + t;
                for ch in 0..c {
                    let mut acc = 0.0f32;
                    for k in 0..taps.min(t + 1) {
                        let at = side * taps + k;
                        let coef = ba[at * c + ch]
                            + co[row * 2 * taps * groups + at * groups + ch / group];
                        acc += coef * xs[(lo + t - k) * c + ch];
                    }
                    let g = got[row * c + ch];
                    assert!(
                        (g - acc).abs() <= 2e-2 + 1e-2 * acc.abs(),
                        "row {row} ch {ch}: {g} vs {acc}"
                    );
                }
            }
        }
    }
}

// ------------------------------------------------------- slot-blocked banks
//
// A state bank may hold each slot as a block of `stride / width` rows (whole
// tiles on a TPU) instead of one `stride`-wide row; the element order inside
// a slot is the same.

#[test]
fn a_slot_blocked_bank_steps_a_wide_decode_fire_in_rounds() {
    // 1 MiB of state per slot: the decode step moves 32 lanes per round, so
    // 40 lanes take two. Padded lanes: one routed out of range, two on the
    // sink slot (one per round).
    let g = Gdn {
        hk: 4,
        hv: 8,
        dk: 128,
        dv: 256,
    };
    let (rows, slots) = (40usize, 45usize);
    let sink = (slots - 1) as i32;
    let mut slot_of: Vec<i32> = (0..rows as i32).map(|l| (l * 7 + 3) % sink).collect();
    slot_of[5] = sink;
    slot_of[33] = DROP;
    slot_of[38] = sink;
    let real = |t: usize| slot_of[t] != DROP && slot_of[t] != sink;
    let mut rng = Rng(91);
    let (qkv, gates) = gdn_inputs(&mut rng, &g, rows);
    let bank0 = rng.f32s(slots * g.stride(), -0.5, 0.5);
    let per = g.stride() / g.dk;
    let mut b = Bench::new();
    let x = b.bf16(rows as u32, g.width() as u32, &qkv);
    let z = b.zeros(Dtype::Bf16, rows as u32, (g.hv * g.dv) as u32);
    let gt = b.f32(rows as u32, (2 * g.hv) as u32, &gates);
    let bank = b.f32((slots * per) as u32, g.dk as u32, &bank0);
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
    let mut ys = Bf16Check::new("the rows", g.dk);
    let got = b.read_f32(y);
    let w = g.hv * g.dv;
    for t in (0..rows).filter(|&t| real(t)) {
        let s = slot_of[t] as usize;
        let at = s * g.stride()..(s + 1) * g.stride();
        let yr = g.token(&qkv, &gates, t, &mut want[at.clone()]);
        let ym = g.token_mag(&qkv, &gates, t, &mut mag[at]);
        ys.add(&got[t * w..(t + 1) * w], &yr, &ym);
    }
    ys.finish();
    // Every slot but the sink is the reference's; the sink holds garbage.
    let n = (slots - 1) * g.stride();
    let mut bs = Bf16Check::new("the bank", g.dk);
    bs.add(&b.read_f32(bank)[..n], &want[..n], &mag[..n]);
    bs.finish();
}

#[test]
fn slot_blocked_banks_serve_the_chunked_rule_kda_and_the_conv() {
    // The chunked gated delta: lanes of 70, 0 and 5 rows, one padded row.
    let g = Gdn {
        hk: 1,
        hv: 2,
        dk: 32,
        dv: 24,
    };
    let indptr = [0i32, 70, 70, 75];
    let lane_slot = [3i32, 0, 1];
    let (rows, slots) = (76usize, 5usize);
    let mut slot_of_row = vec![DROP; rows];
    for l in 0..3 {
        for t in indptr[l]..indptr[l + 1] {
            slot_of_row[t as usize] = lane_slot[l];
        }
    }
    let mut rng = Rng(45);
    let (qkv, gates) = gdn_inputs(&mut rng, &g, rows);
    let bank0 = rng.f32s(slots * g.stride(), -0.5, 0.5);
    let per = g.stride() / g.dk;
    let mut b = Bench::new();
    let x = b.bf16(rows as u32, g.width() as u32, &qkv);
    let ip = b.i32(4, 1, &indptr);
    let z = b.zeros(Dtype::Bf16, rows as u32, (g.hv * g.dv) as u32);
    let gt = b.f32(rows as u32, (2 * g.hv) as u32, &gates);
    let bank = b.f32((slots * per) as u32, g.dk as u32, &bank0);
    let sl = b.i32(rows as u32, 1, &slot_of_row);
    let y = b.zeros(Dtype::F32, rows as u32, (g.hv * g.dv) as u32);
    let p = pool(bank, sl);
    let rt = RaggedTensor {
        data: x,
        indptr: ip,
    };
    if !b
        .run(|ctx| {
            ssm::gated_delta_chunked(
                ctx,
                rt,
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
    let mut ys = Bf16Check::new("the rows", g.dk).chained(2);
    let got = b.read_f32(y);
    let w = g.hv * g.dv;
    for l in 0..3 {
        let s = lane_slot[l] as usize;
        for t in indptr[l] as usize..indptr[l + 1] as usize {
            let at = s * g.stride()..(s + 1) * g.stride();
            let yr = g.token(&qkv, &gates, t, &mut want[at.clone()]);
            let ym = g.token_mag(&qkv, &gates, t, &mut mag[at]);
            ys.add(&got[t * w..(t + 1) * w], &yr, &ym);
        }
    }
    ys.finish();
    let mut bs = Bf16Check::new("the bank", g.dk).chained(2);
    bs.add(&b.read_f32(bank), &want, &mag);
    bs.finish();

    // One KDA step per lane, the last lane dropped.
    let kd = Kda {
        heads: 3,
        d: 16,
        eps: 1e-6,
        floor: -4.0,
    };
    let wide = kd.heads * kd.d;
    let (rows, slots) = (4usize, 5usize);
    let slot_of = [4i32, 0, 2, DROP];
    let mixed = rng.bf16s(rows * 3 * wide, 1.0);
    let fp = rng.bf16s(rows * wide, 2.0);
    let bp = rng.bf16s(rows * kd.heads, 2.0);
    let dt = rng.f32s(wide, -0.5, 0.5);
    let alog = rng.f32s(kd.heads, -1.0, 0.5);
    let bank0 = rng.f32s(slots * kd.stride(), -0.5, 0.5);
    let per = kd.stride() / kd.d;
    let mut b = Bench::new();
    let m = b.bf16(rows as u32, (3 * wide) as u32, &mixed);
    let ft = b.bf16(rows as u32, wide as u32, &fp);
    let bt = b.bf16(rows as u32, kd.heads as u32, &bp);
    let dtt = b.f32(1, wide as u32, &dt);
    let alt = b.f32(1, kd.heads as u32, &alog);
    let bank = b.f32((slots * per) as u32, kd.d as u32, &bank0);
    let sl = b.i32(rows as u32, 1, &slot_of);
    let y = b.zeros(Dtype::F32, rows as u32, wide as u32);
    let p = pool(bank, sl);
    b.run(|ctx| {
        ssm::kda_step(
            ctx,
            m,
            ft,
            bt,
            dtt,
            alt,
            &p,
            kd.heads as u32,
            kd.d as u32,
            kd.eps,
            kd.floor,
            y,
        )
    })
    .unwrap();
    let mut want = bank0.clone();
    let mut mag: Vec<f32> = bank0.iter().map(|v| v.abs()).collect();
    let mut ys = Bf16Check::new("the rows", kd.d).chained(2);
    let got = b.read_f32(y);
    for t in 0..rows {
        if slot_of[t] == DROP {
            continue;
        }
        let s = slot_of[t] as usize;
        let at = s * kd.stride()..(s + 1) * kd.stride();
        let yr = kd.token(&mixed, &fp, &bp, &dt, &alog, t, &mut want[at.clone()]);
        let ym = kd.token_mag(&mixed, &fp, &bp, &dt, &alog, t, &mut mag[at]);
        ys.add(&got[t * wide..(t + 1) * wide], &yr, &ym);
    }
    ys.finish();
    let mut bs = Bf16Check::new("the bank", kd.d).chained(2);
    bs.add(&b.read_f32(bank), &want, &mag);
    bs.finish();

    // The decode conv over a bank of `hist` rows of channels per slot.
    let (rows, c, k, slots) = (4u32, 40usize, 4usize, 5usize);
    let xs = rng.bf16s(rows as usize * c, 1.0);
    let ws = rng.bf16s(c * k, 0.5);
    let bank0 = rng.f32s(slots * k * c, -1.0, 1.0);
    let slot_of = [3, 0, DROP, 4];
    let mut b = Bench::new();
    let x = b.bf16(rows, c as u32, &xs);
    let w = b.bf16(c as u32, k as u32, &ws);
    let bank = b.f32((slots * k) as u32, c as u32, &bank0);
    let sl = b.i32(rows, 1, &slot_of);
    let y = b.zeros(Dtype::Bf16, rows, c as u32);
    let p = pool(bank, sl);
    b.run(|ctx| ssm::causal_conv1d(ctx, x, w, &p, k as u32, 1, y))
        .unwrap();
    let mut want_bank = bank0.clone();
    let got_y = b.read_f32(y);
    for r in 0..rows as usize {
        if slot_of[r] == DROP {
            continue;
        }
        let s = slot_of[r] as usize;
        let past = &bank0[s * k * c..(s + 1) * k * c];
        let (yr, next) = conv_ref(&xs[r * c..(r + 1) * c], c, &ws, k, 1, past, 1, false);
        want_bank[s * k * c..(s + 1) * k * c].copy_from_slice(&next);
        assert_close(&got_y[r * c..(r + 1) * c], &yr, 2e-2, 1e-2);
    }
    assert_close(&b.read_f32(bank), &want_bank, 0.0, 0.0);
}

#[test]
fn the_conv_bias_lands_ahead_of_the_activation() {
    let (rows, c, k) = (3usize, 8usize, 4usize);
    let mut rng = Rng(5);
    let xs = rng.bf16s(rows * c, 1.0);
    let ws = rng.bf16s(c * k, 0.5);
    let bs = rng.bf16s(c, 0.5);
    let bank0 = rng.f32s(rows * k * c, -1.0, 1.0);
    let bank0: Vec<f32> = bank0.into_iter().map(round_bf16).collect();
    let slot_of = [1i32, 0, 2];
    let mut b = Bench::new();
    let x = b.bf16(rows as u32, c as u32, &xs);
    let w = b.bf16(c as u32, k as u32, &ws);
    let bias = b.bf16(1, c as u32, &bs);
    let bank = b.bf16((rows * k) as u32, c as u32, &bank0);
    let sl = b.i32(rows as u32, 1, &slot_of);
    let y = b.zeros(Dtype::Bf16, rows as u32, c as u32);
    let p = pool(bank, sl);
    if !b
        .run(|ctx| ssm::causal_conv1d_biased(ctx, x, w, bias, &p, k as u32, y))
        .unwrap()
    {
        return;
    }
    let got = b.read_f32(y);
    for r in 0..rows {
        let s = slot_of[r] as usize;
        let past = &bank0[s * k * c..(s + 1) * k * c];
        for ch in 0..c {
            // The window: the last k − 1 kept rows, then this row.
            let mut acc = bs[ch];
            for tap in 0..k {
                let v = if tap + 1 == k {
                    xs[r * c + ch]
                } else {
                    past[(tap + 1) * c + ch]
                };
                acc += v * ws[ch * k + tap];
            }
            assert_close(&got[r * c + ch..r * c + ch + 1], &[silu(acc)], 2e-2, 1e-2);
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
    /// `token` and, beside it, the magnitudes its products sum over a
    /// magnitude state (`delta_token_mag`'s rule: the state's `|S| decay +
    /// step |x| |b|`, a row's `sum |S| |c| + |D x|` gated by `|silu z|`,
    /// then scaled by the group norm the reference applies, and the bf16
    /// round the row takes, `U_BF16 |y|`).
    fn token_and_mag(
        &self,
        i: &M2In,
        t: usize,
        state: &mut [f32],
        mag: &mut [f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let (h, g, p, n) = (self.heads, self.groups, self.p, self.n);
        let inner = self.inner();
        let row = &i.xbc[t * self.width()..(t + 1) * self.width()];
        let mut y = vec![0.0f32; inner];
        let mut ym = vec![0.0f32; inner];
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
                let (mut acc, mut acc_m) = (0.0, 0.0);
                for k in 0..n {
                    state[at(k)] = state[at(k)] * decay + step * x * b[k];
                    mag[at(k)] = mag[at(k)] * decay + step * x.abs() * b[k].abs();
                    acc += state[at(k)] * c[k];
                    acc_m += mag[at(k)] * c[k].abs();
                }
                let o = hd * p + pp;
                let gate = silu(i.z[t * inner + o]);
                let pre = (acc + i.d[hd] * x) * gate;
                y[o] = round_bf16(pre);
                ym[o] = (acc_m + (i.d[hd] * x).abs()) * gate.abs() + U_BF16 * pre.abs();
            }
        }
        let gw = inner / g;
        for grp in 0..g {
            let run = &mut y[grp * gw..(grp + 1) * gw];
            let ms: f32 = run.iter().map(|v| v * v).sum::<f32>() / gw as f32;
            let inv = 1.0 / (ms + M2_EPS).sqrt();
            for e in 0..gw {
                let scale = inv * i.norm[grp * gw + e];
                run[e] *= scale;
                ym[grp * gw + e] *= scale.abs();
            }
        }
        (y, ym)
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

#[test]
fn the_chunked_mamba2_matches_the_token_walk() {
    // Small heads over lanes of 70, 0, 5, 1 and 130 rows and 3 padded rows;
    // then Nemotron's 64-wide heads over a 128-wide state, lanes of 300 and
    // 141 rows.
    for (m, indptr, rows, lane_slot) in [
        (
            M2 {
                heads: 4,
                groups: 2,
                p: 8,
                n: 16,
            },
            vec![0i32, 70, 70, 75, 76, 206],
            209usize,
            vec![3i32, 0, 1, 4, 2],
        ),
        (
            M2 {
                heads: 2,
                groups: 1,
                p: 64,
                n: 128,
            },
            vec![0i32, 300, 441],
            443,
            vec![5, 1],
        ),
        // Nemotron-3 Nano's whole mixer: 64 heads over 8 groups of B and C.
        (
            M2 {
                heads: 64,
                groups: 8,
                p: 64,
                n: 128,
            },
            vec![0i32, 37],
            40,
            vec![1],
        ),
    ] {
        let lanes = indptr.len() - 1;
        let slots = 6usize;
        let mut slot_of_row = vec![DROP; rows];
        for l in 0..lanes {
            for t in indptr[l]..indptr[l + 1] {
                slot_of_row[t as usize] = lane_slot[l];
            }
        }
        let mut rng = Rng(43);
        let i = m.inputs(&mut rng, rows);
        let bank0 = rng.f32s(slots * m.stride(), -0.5, 0.5);
        let mut b = Bench::new();
        let x = b.bf16(rows as u32, m.width() as u32, &i.xbc);
        let ip = b.i32(indptr.len() as u32, 1, &indptr);
        let dt = b.bf16(rows as u32, m.heads as u32, &i.dt);
        let z = b.bf16(rows as u32, m.inner() as u32, &i.z);
        let mb = m.banks(&mut b, &i);
        let bank = b.f32(slots as u32, m.stride() as u32, &bank0);
        let sl = b.i32(rows as u32, 1, &slot_of_row);
        let y = b.zeros(Dtype::Bf16, rows as u32, m.inner() as u32);
        let p = pool(bank, sl);
        let rt = RaggedTensor {
            data: x,
            indptr: ip,
        };
        if !b
            .run(|ctx| ssm::mamba2_chunked(ctx, rt, dt, z, &mb, &p, y))
            .unwrap()
        {
            return;
        }
        let mut want = bank0.clone();
        let mut mag: Vec<f32> = bank0.iter().map(|v| v.abs()).collect();
        let got = b.read_f32(y);
        let w = m.inner();
        let mut ys = Bf16Check::new("the rows", m.n).chained(2);
        for l in 0..lanes {
            let s = lane_slot[l] as usize;
            for t in indptr[l] as usize..indptr[l + 1] as usize {
                let at = s * m.stride()..(s + 1) * m.stride();
                let (yr, ym) = m.token_and_mag(&i, t, &mut want[at.clone()], &mut mag[at]);
                ys.add(&got[t * w..(t + 1) * w], &yr, &ym);
            }
        }
        ys.finish();
        let mut bs = Bf16Check::new("the bank", m.n).chained(2);
        bs.add(&b.read_f32(bank), &want, &mag);
        bs.finish();
    }
}

#[test]
fn the_committed_mamba2_lands_the_state_after_the_commit() {
    let m = M2 {
        heads: 4,
        groups: 2,
        p: 8,
        n: 16,
    };
    let indptr = [0i32, 3, 4, 4, 70];
    let lane0 = 1u32;
    let replay = [0i32, 2, 1, 3, 0];
    let commit = [0i32, 4, 0, 2, 67];
    let seat_slots = [0i32, 3, 1, -1, 0];
    // Extended spans: 5, 2, 3, 66 → 76 rows, plus 4 padded.
    let rows = 80usize;
    let slots = 4usize;
    let mut rng = Rng(47);
    let i = m.inputs(&mut rng, rows);
    let bank0 = rng.f32s(slots * m.stride(), -0.5, 0.5);
    let mut b = Bench::new();
    let x = b.bf16(rows as u32, m.width() as u32, &i.xbc);
    let ip = b.i32(5, 1, &indptr);
    let rp = b.i32(5, 1, &replay);
    let cm = b.i32(5, 1, &commit);
    let ss = b.i32(5, 1, &seat_slots);
    let dt = b.bf16(rows as u32, m.heads as u32, &i.dt);
    let z = b.bf16(rows as u32, m.inner() as u32, &i.z);
    let mb = m.banks(&mut b, &i);
    let bank = b.f32(slots as u32, m.stride() as u32, &bank0);
    let sl = b.i32(rows as u32, 1, &vec![0; rows]);
    let y = b.zeros(Dtype::Bf16, rows as u32, m.inner() as u32);
    let p = pool(bank, sl);
    let seat = Committed {
        replay: rp,
        commit: cm,
        slots: ss,
        lane0,
    };
    if !b
        .run(|ctx| ssm::mamba2_committed(ctx, x, ip, &seat, dt, z, &mb, &p, y))
        .unwrap()
    {
        return;
    }
    let mut want_bank = bank0.clone();
    let mut mag_bank: Vec<f32> = bank0.iter().map(|v| v.abs()).collect();
    let mut ys = Bf16Check::new("the rows", m.n).chained(2);
    let got = b.read_f32(y);
    let w = m.inner();
    let mut begin = 0usize;
    for r in 0..4 {
        let gl = lane0 as usize + r;
        let span = (indptr[r + 1] - indptr[r] + replay[gl]) as usize;
        let slot = seat_slots[gl];
        if slot >= 0 {
            let s = slot as usize;
            let mut st = bank0[s * m.stride()..(s + 1) * m.stride()].to_vec();
            let mut sm: Vec<f32> = st.iter().map(|v| v.abs()).collect();
            let keep = (commit[gl].max(0) as usize).min(span);
            for t in 0..span {
                let (yr, ym) = m.token_and_mag(&i, begin + t, &mut st, &mut sm);
                let at = (begin + t) * w;
                ys.add(&got[at..at + w], &yr, &ym);
                if t + 1 == keep {
                    want_bank[s * m.stride()..(s + 1) * m.stride()].copy_from_slice(&st);
                    mag_bank[s * m.stride()..(s + 1) * m.stride()].copy_from_slice(&sm);
                }
            }
        }
        begin += span;
    }
    ys.finish();
    let mut bs = Bf16Check::new("the bank", m.n).chained(2);
    bs.add(&b.read_f32(bank), &want_bank, &mag_bank);
    bs.finish();
}

/// The chunked rule over 128-wide heads and a slot-blocked bf16 bank takes
/// the fused Mosaic chunk kernel on a TPU (`ssm::chunk`): its rows and landed
/// states against the XLA form's (the token walk is reported beside them),
/// over 64-row chunks of grouped heads, 128-row chunks of one head each and
/// 32-row chunks of 48 heads.
#[test]
fn the_fused_chunk_kernel_matches_the_xla_form() {
    // Lanes of 70 (two chunks), 0, 5, 1 and 130 rows, then 3 padded rows;
    // then one lane of 300 rows (three 128-row chunks) and 20 padded rows;
    // then Qwen3.6-27B's 48 value heads over two lanes of 150 and 140 rows
    // (32-row chunks, four heads to a row of the blocks' inverses).
    for (g, indptr, rows, lane_slot, seed) in [
        (
            Gdn {
                hk: 2,
                hv: 4,
                dk: 128,
                dv: 128,
            },
            vec![0i32, 70, 70, 75, 76, 206],
            209usize,
            vec![3i32, 0, 1, 4, 2],
            35u64,
        ),
        (
            Gdn {
                hk: 16,
                hv: 16,
                dk: 128,
                dv: 128,
            },
            vec![0i32, 300],
            320usize,
            vec![1i32],
            36u64,
        ),
        (
            Gdn {
                hk: 16,
                hv: 48,
                dk: 128,
                dv: 128,
            },
            vec![0i32, 150, 290],
            300usize,
            vec![2i32, 1],
            37u64,
        ),
    ] {
        fused_against_xla(&g, &indptr, rows, &lane_slot, seed, 0);
    }
}

fn fused_against_xla(
    g: &Gdn,
    indptr: &[i32],
    rows: usize,
    lane_slot: &[i32],
    seed: u64,
    row_blocks: i64,
) {
    let lanes = indptr.len() - 1;
    let slots = lane_slot.iter().max().map_or(1, |&m| m as usize + 2);
    let mut slot_of_row = vec![DROP; rows];
    for l in 0..lanes {
        for t in indptr[l]..indptr[l + 1] {
            slot_of_row[t as usize] = lane_slot[l];
        }
    }
    let mut rng = Rng(seed);
    let (qkv, gates) = gdn_inputs(&mut rng, g, rows);
    let bank0: Vec<f32> = rng
        .f32s(slots * g.stride(), -0.5, 0.5)
        .into_iter()
        .map(round_bf16)
        .collect();
    let run = |kernel: bool| -> Option<(Vec<f32>, Vec<f32>)> {
        backend_xla::lower::stablehlo::ssm::fused_chunks(Some(kernel));
        let d = backend_xla::lower::stablehlo::tuning::Tuning::DEFAULT;
        let mut b = Bench::new().with_tuning(backend_xla::lower::stablehlo::tuning::Tuning {
            ssm: backend_xla::lower::stablehlo::tuning::SsmChunks {
                row_blocks,
                ..d.ssm
            },
            ..d
        });
        let x = b.bf16(rows as u32, g.width() as u32, &qkv);
        let ip = b.i32(indptr.len() as u32, 1, indptr);
        let z = b.zeros(Dtype::Bf16, rows as u32, (g.hv * g.dv) as u32);
        let gt = b.f32(rows as u32, (2 * g.hv) as u32, &gates);
        let bank = b.bf16((slots * g.hv * g.dk) as u32, g.dv as u32, &bank0);
        let sl = b.i32(rows as u32, 1, &slot_of_row);
        let y = b.zeros(Dtype::F32, rows as u32, (g.hv * g.dv) as u32);
        let p = pool(bank, sl);
        let rt = RaggedTensor {
            data: x,
            indptr: ip,
        };
        let ran = b
            .run(|ctx| {
                ssm::gated_delta_chunked(
                    ctx,
                    rt,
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
            .unwrap();
        ran.then(|| (b.read_f32(y), b.read_f32(bank)))
    };
    let Some((y_xla, bank_xla)) = run(false) else {
        return;
    };
    let (y_k, bank_k) = run(true).unwrap();
    backend_xla::lower::stablehlo::ssm::fused_chunks(None);
    let w = g.hv * g.dv;
    let mut want = bank0.clone();
    let (mut worst_x, mut worst_k) = (0f32, 0f32);
    for l in 0..lanes {
        let s = lane_slot[l] as usize;
        for t in indptr[l] as usize..indptr[l + 1] as usize {
            let yr = g.token(
                &qkv,
                &gates,
                t,
                &mut want[s * g.stride()..(s + 1) * g.stride()],
            );
            for ((a, b), r) in y_xla[t * w..(t + 1) * w]
                .iter()
                .zip(&y_k[t * w..(t + 1) * w])
                .zip(&yr)
            {
                worst_x = worst_x.max((a - r).abs());
                worst_k = worst_k.max((b - r).abs());
            }
        }
    }
    eprintln!(
        "{} heads, {rows} rows: against the token walk, xla form worst |err| {worst_x:.3e}, fused kernel {worst_k:.3e}",
        g.hv
    );
    let y_err = y_xla
        .iter()
        .zip(&y_k)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let bank_err = bank_xla
        .iter()
        .zip(&bank_k)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    eprintln!("fused kernel against the xla form: y max |err| {y_err:.3e}, bank {bank_err:.3e}");
    assert_close(&y_k, &y_xla, 2e-3, 1e-2);
    assert_close(&bank_k, &bank_xla, 4e-3, 1e-2);
}

#[test]
fn the_decode_step_kernel_matches_the_xla_form() {
    // One to 40 lanes (five steps of eight), padding lanes on the sink as the
    // engine routes them; Qwen3.5-0.8B's heads, then Qwen3.6-27B's; the
    // heads' products on the VPU and through the MXU (`kernel.ssm.step_mxu`).
    let gdn = |hv| Gdn {
        hk: 16,
        hv,
        dk: 128,
        dv: 128,
    };
    for mxu in [0, 1] {
        for (hv, rows, seed) in [
            (16, 1usize, 51u64),
            (16, 2, 52),
            (16, 4, 53),
            (16, 8, 54),
            (16, 40, 55),
            (48, 16, 56),
        ] {
            step_against_xla(&gdn(hv), rows, seed, mxu);
        }
    }
}

fn step_against_xla(g: &Gdn, rows: usize, seed: u64, mxu: i64) {
    let slots = rows + 5;
    let sink = (slots - 1) as i32;
    let mut slot_of: Vec<i32> = (0..rows as i32).map(|l| (l * 7 + 3) % sink).collect();
    if rows > 8 {
        slot_of[5] = sink;
        slot_of[rows - 2] = sink;
    }
    let mut rng = Rng(seed);
    let (qkv, gates) = gdn_inputs(&mut rng, g, rows);
    let bank0: Vec<f32> = rng
        .f32s(slots * g.stride(), -0.5, 0.5)
        .into_iter()
        .map(round_bf16)
        .collect();
    let run = |kernel: bool| -> Option<(Vec<f32>, Vec<f32>)> {
        backend_xla::lower::stablehlo::ssm::step_kernel(Some(kernel));
        let mut tuning = backend_xla::lower::stablehlo::tuning::Tuning::DEFAULT;
        tuning.ssm.step_mxu = mxu;
        let mut b = Bench::new().with_tuning(tuning);
        let x = b.bf16(rows as u32, g.width() as u32, &qkv);
        let z = b.zeros(Dtype::Bf16, rows as u32, (g.hv * g.dv) as u32);
        let gt = b.f32(rows as u32, (2 * g.hv) as u32, &gates);
        let bank = b.bf16((slots * g.hv * g.dk) as u32, g.dv as u32, &bank0);
        let sl = b.i32(rows as u32, 1, &slot_of);
        let y = b.zeros(Dtype::F32, rows as u32, (g.hv * g.dv) as u32);
        let p = pool(bank, sl);
        let ran = b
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
            .unwrap();
        ran.then(|| (b.read_f32(y), b.read_f32(bank)))
    };
    let Some((y_xla, bank_xla)) = run(false) else {
        return;
    };
    let (y_k, bank_k) = run(true).unwrap();
    backend_xla::lower::stablehlo::ssm::step_kernel(None);
    let worst = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    };
    let w = g.hv * g.dv;
    let real: Vec<usize> = (0..rows).filter(|&t| slot_of[t] != sink).collect();
    let y_of = |y: &[f32]| -> Vec<f32> {
        real.iter()
            .flat_map(|&t| y[t * w..(t + 1) * w].to_vec())
            .collect()
    };
    let (yk, yx) = (y_of(&y_k), y_of(&y_xla));
    // Every slot but the sink; the sink holds garbage.
    let n = (slots - 1) * g.stride();
    eprintln!(
        "{} heads, {rows} lanes, mxu from {mxu}: step kernel against the xla form: y max |err| {:.3e}, bank {:.3e}",
        g.hv,
        worst(&yk, &yx),
        worst(&bank_k[..n], &bank_xla[..n])
    );
    assert_close(&yk, &yx, 2e-3, 1e-2);
    assert_close(&bank_k[..n], &bank_xla[..n], 4e-3, 1e-2);
}

/// A GDN fire over a bf16 bank of one slot per lane (`hv · dk` rows of
/// `dv`), the bank laid by `map`, through the step kernel (`step`, a decode)
/// or the fused chunk kernel (a ragged fire): `y` and the bank read back as
/// its slots, and whether no write left them.
fn mapped_kernel_fire(
    g: &Gdn,
    indptr: Option<&[i32]>,
    slot_of_row: &[i32],
    slots: usize,
    map: PageMap,
    seed: u64,
) -> Option<(Vec<f32>, Vec<f32>, bool)> {
    let rows = slot_of_row.len();
    let mut rng = Rng(seed);
    let (qkv, gates) = gdn_inputs(&mut rng, g, rows);
    let bank0: Vec<f32> = rng
        .f32s(slots * g.stride(), -0.5, 0.5)
        .into_iter()
        .map(round_bf16)
        .collect();
    let blocks = map.page(slots as i64 - 1) as usize + 2;
    let laid = lay_bank(&bank0, g.stride(), slots, map, blocks);
    let mut b = Bench::new();
    let x = b.bf16(rows as u32, g.width() as u32, &qkv);
    let z = b.zeros(Dtype::Bf16, rows as u32, (g.hv * g.dv) as u32);
    let gt = b.f32(rows as u32, (2 * g.hv) as u32, &gates);
    let bank = b.bf16((blocks * g.hv * g.dk) as u32, g.dv as u32, &laid);
    let sl = b.i32(rows as u32, 1, slot_of_row);
    let y = b.zeros(Dtype::F32, rows as u32, (g.hv * g.dv) as u32);
    let p = RecurrentPool {
        map,
        ..pool(bank, sl)
    };
    let ip = indptr.map(|ip| b.i32(ip.len() as u32, 1, ip));
    let (hk, hv, dk, dv) = (g.hk as u32, g.hv as u32, g.dk as u32, g.dv as u32);
    let ran = b
        .run(|ctx| match ip {
            Some(ip) => {
                let rt = RaggedTensor {
                    data: x,
                    indptr: ip,
                };
                ssm::gated_delta_chunked(ctx, rt, z, gt, &p, hk, hv, dk, dv, y)
            }
            None => ssm::gated_delta(ctx, x, z, gt, &p, hk, hv, dk, dv, y),
        })
        .unwrap();
    if !ran {
        return None;
    }
    let (got, clean) = unlay_bank(&b.read_f32(bank), g.stride(), slots, map);
    Some((b.read_f32(y), got, clean))
}

fn on_tpu() -> bool {
    backend_xla::bench::client().is_some_and(|c| {
        let c = c.lock().expect("the client");
        c.device(0)
            .and_then(|d| c.device_kind(d).ok())
            .is_some_and(|k| k.to_ascii_lowercase().contains("tpu"))
    })
}

/// TPU ONLY (skipped elsewhere; unverified off a TPU): the GDN decode step
/// kernel and the fused chunk kernel read and land each lane's slot through
/// `RecurrentPool::map` (the slot table mapped before the kernel), bit for
/// bit as on the identity bank, a lane on the sink among them.
#[test]
fn the_gdn_kernels_step_a_mapped_bank_tpu_only() {
    if !on_tpu() {
        eprintln!("skipped: the GDN Mosaic kernels run on a TPU");
        return;
    }
    let g = Gdn {
        hk: 16,
        hv: 16,
        dk: 128,
        dv: 128,
    };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    // decode: 12 lanes, one on the sink (the bank's last slot)
    backend_xla::lower::stablehlo::ssm::step_kernel(Some(true));
    let slots = 14usize;
    let slot_of: Vec<i32> = (0..12)
        .map(|l| {
            if l == 5 {
                slots as i32 - 1
            } else {
                (l * 5 + 2) % 13
            }
        })
        .collect();
    let want = mapped_kernel_fire(&g, None, &slot_of, slots, PageMap::IDENTITY, 61).unwrap();
    let got = mapped_kernel_fire(&g, None, &slot_of, slots, SLOT_MAP, 61).unwrap();
    backend_xla::lower::stablehlo::ssm::step_kernel(None);
    assert_eq!(bits(&got.0), bits(&want.0), "step: y");
    assert_eq!(bits(&got.1), bits(&want.1), "step: bank");
    assert!(got.2, "step: a write left its slot");
    // chunks: lanes of 300 and 141 rows
    backend_xla::lower::stablehlo::ssm::fused_chunks(Some(true));
    let indptr = [0i32, 300, 441];
    let mut slot_of_row = vec![DROP; 448];
    slot_of_row[..300].fill(3);
    slot_of_row[300..441].fill(1);
    let want =
        mapped_kernel_fire(&g, Some(&indptr), &slot_of_row, 5, PageMap::IDENTITY, 62).unwrap();
    let got = mapped_kernel_fire(&g, Some(&indptr), &slot_of_row, 5, SLOT_MAP, 62).unwrap();
    backend_xla::lower::stablehlo::ssm::fused_chunks(None);
    let live = 441 * g.hv * g.dv;
    assert_eq!(bits(&got.0[..live]), bits(&want.0[..live]), "chunks: y");
    assert_eq!(bits(&got.1), bits(&want.1), "chunks: bank");
    assert!(got.2, "chunks: a write left its slot");
}

/// A fire of whole 64-row blocks through the row-block kernel, its lanes
/// meeting inside blocks (and three in one), against the XLA form: 48 value
/// heads, the padding rows past the last lane, and 16.
#[test]
fn the_row_block_kernel_matches_the_xla_form() {
    let g = Gdn {
        hk: 16,
        hv: 48,
        dk: 128,
        dv: 128,
    };
    fused_against_xla(&g, &[0, 150, 290, 555], 640, &[2, 1, 3], 37, 64);
    fused_against_xla(
        &g,
        &[0, 20, 40, 300, 301, 600],
        640,
        &[2, 1, 3, 4, 5],
        38,
        64,
    );
    let g = Gdn {
        hk: 16,
        hv: 16,
        dk: 128,
        dv: 128,
    };
    fused_against_xla(&g, &[0, 555, 1110], 1152, &[1, 2], 39, 64);
}

/// Nemotron-3 Nano's Mamba conv: 6144 channels, 4 taps, a bias, a prompt
/// of 37 rows from a lane's kept window, as one chunked fire.
#[test]
fn a_biased_wide_conv_prompt_matches_the_direct_conv() {
    let (c, k, slots) = (6144usize, 4usize, 3usize);
    let hist = k;
    let rows = 40usize;
    let indptr = [0i32, 37];
    let mut slot_of_row = vec![DROP; rows];
    slot_of_row[..37].fill(1);
    let mut rng = Rng(17);
    let xs = rng.bf16s(rows * c, 1.0);
    let ws = rng.bf16s(c * k, 0.5);
    let bias = rng.bf16s(c, 0.5);
    let bank0 = rng.f32s(slots * hist * c, -1.0, 1.0);
    let mut b = Bench::new();
    let x = b.bf16(rows as u32, c as u32, &xs);
    let ip = b.i32(indptr.len() as u32, 1, &indptr);
    let w = b.bf16(c as u32, k as u32, &ws);
    let bt = b.bf16(1, c as u32, &bias);
    let bank = b.f32(slots as u32, (hist * c) as u32, &bank0);
    let sl = b.i32(rows as u32, 1, &slot_of_row);
    let y = b.zeros(Dtype::Bf16, rows as u32, c as u32);
    let p = pool(bank, sl);
    let rt = RaggedTensor {
        data: x,
        indptr: ip,
    };
    if !b
        .run(|ctx| ssm::causal_conv1d_chunked_biased(ctx, rt, w, bt, &p, k as u32, y))
        .unwrap()
    {
        return;
    }
    // the direct conv, its bias added before the SiLU
    let past = &bank0[hist * c..2 * hist * c];
    let mut want = vec![0.0f32; 37 * c];
    for t in 0..37 {
        for ch in 0..c {
            let mut acc = bias[ch];
            for tap in 0..k {
                let src = t as isize - (k - 1 - tap) as isize;
                let v = if src < 0 {
                    past[(hist as isize + src) as usize * c + ch]
                } else {
                    xs[src as usize * c + ch]
                };
                acc += v * ws[ch * k + tap];
            }
            want[t * c + ch] = silu(acc);
        }
    }
    let got = b.read_f32(y);
    assert_close(&got[..37 * c], &want, 2e-2, 1e-2);
}
