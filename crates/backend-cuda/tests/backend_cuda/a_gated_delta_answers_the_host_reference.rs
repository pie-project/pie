//! The gated delta rule's every form on the device against an f32 host
//! reference stepping the same rows: a decode of a row a fire (its state
//! carried in f32 from fire to fire), a prompt scanned row by row and chunk
//! by chunk, its snapshots, and the buffered regimes (the rows past a commit
//! landed, a step that folds part of the rows its lane carries, a beam
//! group's fold).

use super::a_gated_delta_product_answers_the_host_reference::{
    Lcg, Pages, bf16_bits, bf16_value, f32_bytes, f32s, i32_bytes, i32_tensor, l2normed, read_f32,
    tensor, upload,
};
use backend_cuda::device::Buffer;
use backend_cuda::device::ctx::Context;
use backend_cuda::kernels_cuda::ssm::{self, Carry, GdnGated};
use backend_cuda::kernels_cuda::{Error, RaggedTensor, RecurrentPool, Segments, Snapshots, Tensor};
use backend_cuda::sizing;
use poem_ir::Dtype;

const K_HEADS: usize = 2;
const V_HEADS: usize = 4;

/// A head's key and value widths.
#[derive(Clone, Copy)]
struct Dims {
    k: usize,
    v: usize,
}

impl Dims {
    fn qkv(self) -> usize {
        2 * K_HEADS * self.k + V_HEADS * self.v
    }
    fn state(self) -> usize {
        V_HEADS * self.k * self.v
    }
    fn out(self) -> usize {
        V_HEADS * self.v
    }
    fn stated(self) -> [u32; 4] {
        [K_HEADS, V_HEADS, self.k, self.v].map(|n| u32::try_from(n).unwrap())
    }
}

/// The gate prep's banks: a head's `dt_bias` (bf16) and `a_log`.
struct Banks {
    dt_bias: Vec<f32>,
    a_log: Vec<f32>,
}

/// A row's `q k v` and its `[b | a]`, both bf16.
struct Row {
    qkv: Vec<f32>,
    ba: Vec<f32>,
}

pub(super) fn halves(rng: &mut Lcg, n: usize) -> Vec<f32> {
    (0..n).map(|_| bf16_value(bf16_bits(rng.next()))).collect()
}

pub(super) fn bf16_bytes(xs: &[f32]) -> Vec<u8> {
    xs.iter()
        .flat_map(|&x| bf16_bits(x).to_le_bytes())
        .collect()
}

impl Row {
    fn draw(rng: &mut Lcg, d: Dims) -> Row {
        Row {
            qkv: halves(rng, d.qkv()),
            ba: halves(rng, 2 * V_HEADS),
        }
    }

    /// The row's `[log g | beta]`, as the gate prep forms them.
    fn gates(&self, banks: &Banks) -> Vec<f32> {
        let decay = (0..V_HEADS).map(|h| {
            let z = self.ba[V_HEADS + h] + banks.dt_bias[h];
            -banks.a_log[h].exp() * z.exp().ln_1p()
        });
        let beta = (0..V_HEADS).map(|h| ((-self.ba[h]).exp() + 1.0).recip());
        decay.chain(beta).collect()
    }

    fn keys(&self, d: Dims) -> &[f32] {
        &self.qkv[K_HEADS * d.k..2 * K_HEADS * d.k]
    }
}

/// One row through a lane's state: its output and corrected values.
fn host(state: &mut [f32], row: &Row, banks: &Banks, d: Dims) -> (Vec<f32>, Vec<f32>) {
    #[allow(clippy::cast_precision_loss)]
    let q_scale = (d.k as f32).sqrt().recip();
    let gates = row.gates(banks);
    let (mut out, mut us) = (vec![0f32; d.out()], vec![0f32; d.out()]);
    for h in 0..V_HEADS {
        let hk = h / (V_HEADS / K_HEADS);
        let s = &mut state[h * d.k * d.v..(h + 1) * d.k * d.v];
        let g = gates[h].exp();
        s.iter_mut().for_each(|x| *x *= g);
        let q = l2normed(&row.qkv[hk * d.k..(hk + 1) * d.k], q_scale);
        let k = l2normed(&row.keys(d)[hk * d.k..(hk + 1) * d.k], 1.0);
        for c in 0..d.v {
            let read: f32 = (0..d.k).map(|r| s[r * d.v + c] * k[r]).sum();
            let v = row.qkv[2 * K_HEADS * d.k + h * d.v + c];
            let u = gates[V_HEADS + h] * (v - read);
            us[h * d.v + c] = u;
            (0..d.k).for_each(|r| s[r * d.v + c] += k[r] * u);
            out[h * d.v + c] = (0..d.k).map(|r| s[r * d.v + c] * q[r]).sum();
        }
    }
    (out, us)
}

fn close(what: &str, got: &[f32], want: &[f32], within: f32) {
    assert_eq!(got.len(), want.len());
    for (at, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= within * (1.0 + w.abs()),
            "{what} {at}: {g} where the host answers {w}"
        );
    }
}

/// A device beside its host: the slots' states and the banks.
struct Bench {
    device: Context,
    d: Dims,
    banks: Banks,
    states: Vec<f32>,
    state: Buffer,
    dt_bias: Buffer,
    a_log: Buffer,
    held: Vec<Buffer>,
}

/// Rows laid for a launch.
struct Laid {
    qkv: Buffer,
    ba: Buffer,
    gates: Buffer,
    y: Buffer,
    rows: usize,
}

const SLOTS: usize = 4;

/// What a scan of few 128-wide rows may be off by: ROCm walks them by chunks,
/// whose products are bf16.
const WITHIN: f32 = if cfg!(feature = "rocm") { 2e-2 } else { 1e-4 };

/// Launches over scratch laid as a size-only walk of the launch asks, held
/// past the launch's landing.
pub(super) fn fire(launch: impl Fn() -> Result<(), Error>) -> Option<Buffer> {
    let scratch = sizing::laid(|| {
        let _ = launch();
    });
    launch().expect("the kernel launches");
    scratch.expect("the scratch is laid")
}

impl Bench {
    fn new(rng: &mut Lcg, d: Dims) -> Bench {
        let device = Context::bind(0, None).expect("the device binds");
        let banks = Banks {
            dt_bias: halves(rng, V_HEADS),
            a_log: (0..V_HEADS).map(|_| 0.5 * rng.next()).collect(),
        };
        let states: Vec<f32> = (0..SLOTS * d.state()).map(|_| 0.1 * rng.next()).collect();
        Bench {
            state: upload(&f32_bytes(&states)),
            dt_bias: upload(&bf16_bytes(&banks.dt_bias)),
            a_log: upload(&f32_bytes(&banks.a_log)),
            held: Vec::new(),
            device,
            d,
            banks,
            states,
        }
    }

    fn lay(&self, rows: &[&Row]) -> Laid {
        let over = |f: &dyn Fn(&Row) -> Vec<f32>| -> Vec<f32> {
            rows.iter().flat_map(|row| f(row)).collect()
        };
        Laid {
            qkv: upload(&bf16_bytes(&over(&|r| r.qkv.clone()))),
            ba: upload(&bf16_bytes(&over(&|r| r.ba.clone()))),
            gates: upload(&f32_bytes(&over(&|r| r.gates(&self.banks)))),
            y: Buffer::zeroed(4 * rows.len() * self.d.out()).expect("an output"),
            rows: rows.len(),
        }
    }

    fn pool(&mut self, slots: &[i32]) -> RecurrentPool {
        RecurrentPool {
            slab: tensor(&self.state, SLOTS, self.d.state(), Dtype::F32),
            slot_ids: i32_tensor(slots, &mut self.held),
            slot_stride_elems: i64::try_from(self.d.state()).unwrap(),
            conv_slab: Tensor::ABSENT,
            conv_stride: 0,
            write_state: true,
            write_state_mask: Tensor::ABSENT,
            commit_len: Tensor::ABSENT,
            begin_at: Tensor::ABSENT,
            snapshots: Snapshots::NONE,
            segments: Segments::ONE,
        }
    }

    fn slot(&mut self, slot: usize) -> &mut [f32] {
        let n = self.d.state();
        &mut self.states[slot * n..(slot + 1) * n]
    }

    /// `row` through slot `slot`'s host state.
    fn host(&mut self, slot: usize, row: &Row) -> Vec<f32> {
        let n = self.d.state();
        host(
            &mut self.states[slot * n..(slot + 1) * n],
            row,
            &self.banks,
            self.d,
        )
        .0
    }

    fn y(&self, laid: &Laid) -> Tensor {
        tensor(&laid.y, laid.rows, self.d.out(), Dtype::F32)
    }

    fn check(&self, what: &str, laid: &Laid, want: &[f32], within: f32) {
        self.device.synchronize().expect("the stream drains");
        close(what, &read_f32(&laid.y, want.len()), want, within);
        let got = read_f32(&self.state, self.states.len());
        close(&format!("{what}'s state"), &got, &self.states, within);
    }

    /// Each lane's rows of one prompt, each lane snapshotting its state
    /// after its first `snap` rows, where any.
    fn prompt(&mut self, rng: &mut Lcg, lens: [usize; 2], snap: Option<usize>, within: f32) {
        let d = self.d;
        let rows: Vec<Row> = (0..lens[0] + lens[1]).map(|_| Row::draw(rng, d)).collect();
        let laid = self.lay(&rows.iter().collect::<Vec<_>>());
        let mut pool = self.pool(&[1, 0]);
        if let Some(at) = snap {
            pool.snapshots = Snapshots {
                indptr: i32_tensor(&[0, 1, 2], &mut self.held),
                rows: i32_tensor(&[i32::try_from(at).unwrap(); 2], &mut self.held),
                slots: i32_tensor(&[2, 3], &mut self.held),
                count: 2,
            };
        }
        let ends = [0, lens[0], rows.len()].map(|n| i32::try_from(n).unwrap());
        let indptr = i32_tensor(&ends, &mut self.held);
        let [kh, vh, kd, vd] = d.stated();
        let _scratch = fire(|| {
            ssm::gated_delta_chunked(
                self.device.ctx(),
                RaggedTensor {
                    data: tensor(&laid.qkv, laid.rows, d.qkv(), Dtype::Bf16),
                    indptr,
                },
                tensor(&laid.gates, laid.rows, 2 * V_HEADS, Dtype::F32),
                &pool,
                kh,
                vh,
                kd,
                vd,
                &mut self.y(&laid),
            )
        });
        let mut want = Vec::new();
        let mut rows = rows.iter();
        for (slot, len) in [1usize, 0].into_iter().zip(lens) {
            for t in 0..len {
                want.extend(self.host(slot, rows.next().unwrap()));
                if snap == Some(t + 1) {
                    let state = self.slot(slot).to_vec();
                    self.slot(3 - slot).copy_from_slice(&state);
                }
            }
        }
        self.check("a prompt", &laid, &want, within);
    }

    /// One lane's two prompts, `alike` rows the same and the next changed: no
    /// row reads a later one, so theirs land the same bytes. An odd count
    /// leaves the last of them beside the changed row.
    fn prompt_reads_no_later_row(&mut self, rng: &mut Lcg, alike: usize) {
        let d = self.d;
        let len = alike + 1;
        let rows: Vec<Row> = (0..=len).map(|_| Row::draw(rng, d)).collect();
        let mut pool = self.pool(&[0]);
        pool.write_state = false;
        let indptr = i32_tensor(&[0, i32::try_from(len).unwrap()], &mut self.held);
        let [kh, vh, kd, vd] = d.stated();
        let [first, second] = [alike, len].map(|next| {
            let laid = self.lay(
                &rows[..alike]
                    .iter()
                    .chain([&rows[next]])
                    .collect::<Vec<_>>(),
            );
            let _scratch = fire(|| {
                ssm::gated_delta_chunked(
                    self.device.ctx(),
                    RaggedTensor {
                        data: tensor(&laid.qkv, laid.rows, d.qkv(), Dtype::Bf16),
                        indptr,
                    },
                    tensor(&laid.gates, laid.rows, 2 * V_HEADS, Dtype::F32),
                    &pool,
                    kh,
                    vh,
                    kd,
                    vd,
                    &mut self.y(&laid),
                )
            });
            self.device.synchronize().expect("the stream drains");
            read_f32(&laid.y, len * d.out())
        });
        let bits = |y: &[f32], row: usize| -> Vec<u32> {
            let at = row * d.out()..(row + 1) * d.out();
            y[at].iter().map(|x| x.to_bits()).collect()
        };
        let moved: Vec<usize> = (0..len)
            .filter(|&row| bits(&first, row) != bits(&second, row))
            .collect();
        assert_eq!(moved, [alike], "the rows that read row {alike}");
    }

    /// `fires` fires of a row a lane.
    fn decode(&mut self, rng: &mut Lcg, fires: usize) {
        let d = self.d;
        let slots = [2, 0, 1];
        for _ in 0..fires {
            let rows: Vec<Row> = slots.iter().map(|_| Row::draw(rng, d)).collect();
            let laid = self.lay(&rows.iter().collect::<Vec<_>>());
            let pool = self.pool(&slots);
            let [kh, vh, kd, vd] = d.stated();
            let _scratch = fire(|| {
                ssm::gated_delta(
                    self.device.ctx(),
                    tensor(&laid.qkv, laid.rows, d.qkv(), Dtype::Bf16),
                    tensor(&laid.gates, laid.rows, 2 * V_HEADS, Dtype::F32),
                    &pool,
                    kh,
                    vh,
                    kd,
                    vd,
                    &mut self.y(&laid),
                )
            });
            let want: Vec<f32> = (slots.iter().zip(&rows))
                .flat_map(|(&slot, row)| self.host(usize::try_from(slot).unwrap(), row))
                .collect();
            self.check("a step", &laid, &want, 1e-4);
        }
    }
}

#[test]
fn a_gated_delta_answers_the_host_reference() {
    if !crate::common::require_device() {
        return;
    }
    let mut rng = Lcg(0x9e37_79b9_7f4a_7c15);
    // The widest heads' kernels, then the narrower heads'; ROCm's tiles are
    // sixteen values wide, and CUDA's plain kernels take what is not.
    let narrow = if cfg!(feature = "rocm") { 32 } else { 24 };
    for (d, snap, within) in [
        (Dims { k: 128, v: 128 }, Some(9), WITHIN),
        (Dims { k: 64, v: narrow }, None, 1e-4),
    ] {
        let mut bench = Bench::new(&mut rng, d);
        bench.decode(&mut rng, 64);
        bench.prompt(&mut rng, [20, 11], snap, within);
    }
    // The chunk-parallel scans, whose products are bf16: a CUDA device
    // untuned splits its walk, one tuned scans it, landing snapshots.
    let mut bench = Bench::new(&mut rng, Dims { k: 128, v: 128 });
    bench.prompt(&mut rng, [200, 70], None, 2e-2);
    for alike in (33..=129).step_by(2) {
        bench.prompt_reads_no_later_row(&mut rng, alike);
    }
    #[cfg(feature = "cuda")]
    let lands = {
        use backend_cuda::kernels_cuda::tuning::Tuning;
        let chip = backend_cuda::chip::profile("[kernel]\nssm.gdn_fused_scan = true\n");
        bench.device.set_tuning(Tuning::of(&chip));
        ssm::gdn_lands_snapshots(bench.device.ctx(), 128)
    };
    #[cfg(not(feature = "cuda"))]
    let lands = true;
    bench.prompt(&mut rng, [200, 70], lands.then_some(64), 2e-2);
    for alike in (33..=129).step_by(2) {
        bench.prompt_reads_no_later_row(&mut rng, alike);
    }
}

/// A lane whose prompt commits part of its rows, then steps folding one of
/// the rows it left, then a beam group's fold of the last.
#[test]
fn a_buffered_gated_delta_answers_the_host_reference() {
    if !crate::common::require_device() {
        return;
    }
    let mut rng = Lcg(0x5eed_f00d_d00d_b17e);
    let d = Dims { k: 128, v: 128 };
    let mut b = Bench::new(&mut rng, d);
    let planes = [2 * 2 * V_HEADS, 2 * K_HEADS * d.k, 4 * d.out()];
    let mut pages = Pages::of(1, planes);
    let [kh, vh, kd, vd] = d.stated();

    // Four rows, two committed: the last two land their keys and corrected
    // values at tokens 2 and 3; the fire's gather lands their `[b | a]`.
    let rows: Vec<Row> = (0..4).map(|_| Row::draw(&mut rng, d)).collect();
    let laid = b.lay(&rows.iter().collect::<Vec<_>>());
    let mut pool = b.pool(&[1]);
    pool.commit_len = i32_tensor(&[2], &mut b.held);
    let mut tail = pool;
    (tail.commit_len, tail.begin_at) = (Tensor::ABSENT, pool.commit_len);
    tail.write_state = false;
    let indptr = i32_tensor(&[0, 4], &mut b.held);
    let qkv = |laid: &Laid| tensor(&laid.qkv, laid.rows, d.qkv(), Dtype::Bf16);
    let gates = |laid: &Laid| tensor(&laid.gates, laid.rows, 2 * V_HEADS, Dtype::F32);
    let dt_bias = tensor(&b.dt_bias, V_HEADS, 1, Dtype::Bf16);
    let a_log = tensor(&b.a_log, V_HEADS, 1, Dtype::F32);
    let _scratch = fire(|| {
        ssm::gated_delta_chunked_with_tail(
            b.device.ctx(),
            RaggedTensor {
                data: qkv(&laid),
                indptr,
            },
            gates(&laid),
            &pool,
            Some(&tail),
            kh,
            vh,
            kd,
            vd,
            &mut b.y(&laid),
        )
    });
    let mut carry = pages.carry(&[(0, (0, 0))], &mut b.held);
    carry.commit_len = pool.commit_len.ptr;
    ssm::gated_delta_tail(
        b.device.ctx(),
        qkv(&laid),
        gates(&laid),
        dt_bias,
        a_log,
        &pool,
        indptr,
        false,
        kh,
        vh,
        kd,
        vd,
        &carry,
    )
    .expect("the tail lands");
    let mut want: Vec<f32> = rows[..2].iter().flat_map(|row| b.host(1, row)).collect();
    let mut walk = b.slot(1).to_vec();
    let mut landed = Vec::new();
    for row in &rows[2..] {
        let (out, u) = host(&mut walk, row, &b.banks, d);
        want.extend(out);
        landed.push(u);
    }
    b.check("the committing prompt", &laid, &want, WITHIN);
    for (tok, (row, u)) in (2..).zip(rows[2..].iter().zip(&landed)) {
        close("a landed row", &f32s(&pages.read(0, 2, tok)), u, WITHIN);
        assert_eq!(pages.read(0, 1, tok), bf16_bytes(row.keys(d)));
        pages.write(0, 0, tok, &bf16_bytes(&row.ba));
    }

    // A step carrying both: it folds the first, its own row lands at 4.
    let step = Row::draw(&mut rng, d);
    let laid = b.lay(&[&step]);
    let mut pool = b.pool(&[1]);
    pool.commit_len = i32_tensor(&[1], &mut b.held);
    let mut carry: Carry = pages.carry(&[(4, (2, 2))], &mut b.held);
    carry.commit_len = pool.commit_len.ptr;
    pool.commit_len = Tensor::ABSENT;
    ssm::gated_delta_carried(
        b.device.ctx(),
        qkv(&laid),
        gates(&laid),
        &pool,
        kh,
        vh,
        kd,
        vd,
        &mut b.y(&laid),
        GdnGated {
            ba: tensor(&laid.ba, 1, 2 * V_HEADS, Dtype::Bf16),
            dt_bias,
            a_log,
        },
        &carry,
    )
    .expect("the carried step launches");
    b.host(1, &rows[2]);
    let mut walk = b.slot(1).to_vec();
    host(&mut walk, &rows[3], &b.banks, d);
    let (out, u) = host(&mut walk, &step, &b.banks, d);
    b.check("the carried step", &laid, &out, WITHIN);
    close(
        "the step's landed row",
        &f32s(&pages.read(0, 2, 4)),
        &u,
        WITHIN,
    );
    assert_eq!(pages.read(0, 0, 4), bf16_bytes(&step.ba));

    // The group's fold of the other (token 3).
    let pool = b.pool(&[1]);
    let carry = pages.carry(&[(0, (3, 1))], &mut b.held);
    let folds = upload(&i32_bytes(&[0, 0, 1, 0, 0, 0]));
    ssm::gated_delta_fold(
        b.device.ctx(),
        &pool,
        kh,
        vh,
        kd,
        vd,
        dt_bias,
        a_log,
        &carry,
        tensor(&folds, 2, 3, Dtype::U32),
        2,
    )
    .expect("the group fold launches");
    b.host(1, &rows[3]);
    b.check("the group's fold", &laid, &out, WITHIN);
}
