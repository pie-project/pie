//! The gated delta product (three updates a row) on the device against a
//! host reference: a decode step (a lane a row) and a prompt (each lane's
//! rows in order), over f32 state rows named out of order. Then its
//! buffered regimes, as a speculative serve and a beam walk them: a prompt
//! committing part of its rows (its state stored at the commit, a snapshot
//! landed before it, the rows past it landing their keys and corrected
//! values in the lane's buffer), a decode step folding part of the rows its
//! lane carries, an extended run replaying them ahead of its own, and a
//! beam group's fold of its buffered rows.

use backend_cuda::device::Buffer;
use backend_cuda::kernels_cuda::ssm::Carry;
use backend_cuda::kernels_cuda::{RecurrentPool, Segments, Snapshots, Tensor};
use poem_ir::Dtype;

const K_HEADS: usize = 2;
const V_HEADS: usize = 4;
const K_DIM: usize = 64;
const V_DIM: usize = 48;
const N: usize = 3;
const QKV: usize = K_HEADS * K_DIM * (1 + N) + V_HEADS * N * V_DIM;
const GATES: usize = V_HEADS * (1 + N);
const STATE: usize = V_HEADS * K_DIM * V_DIM;
const DIMS: (u32, u32, u32, u32, u32) = (
    K_HEADS as u32,
    V_HEADS as u32,
    K_DIM as u32,
    V_DIM as u32,
    N as u32,
);
/// A buffered row's planes: its gates (f32), keys (the rows' element, `n` a
/// key head) and corrected values (f32, `n` a value head).
const KEYS: usize = K_HEADS * N * K_DIM;
const US: usize = V_HEADS * N * V_DIM;
fn plane_bytes(rows: Dtype) -> [usize; 3] {
    [4 * GATES, rows.bits() as usize / 8 * KEYS, 4 * US]
}
/// The rows an rs page holds.
const PAGE_TOKENS: usize = 16;

/// A deterministic stream in `[-1, 1)`.
pub(super) struct Lcg(pub(super) u64);

impl Lcg {
    pub(super) fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_precision_loss)]
        let unit = (self.0 >> 40) as f32 / (1u64 << 24) as f32;
        2.0 * unit - 1.0
    }
}

pub(super) fn bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

pub(super) fn bf16_value(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

pub(super) fn l2normed(x: &[f32], scale: f32) -> Vec<f32> {
    let inv = (x.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt().recip() * scale;
    x.iter().map(|v| v * inv).collect()
}

/// One row through a lane's state, `[v_heads, k_dim, v_dim]`: its output.
fn host_row(state: &mut [f32], qkv: &[f32], gates: &[f32]) -> Vec<f32> {
    host_step(state, qkv, gates).0
}

/// One row through a lane's state: its output and its corrected values
/// (`[v_heads, n, v_dim]`).
fn host_step(state: &mut [f32], qkv: &[f32], gates: &[f32]) -> (Vec<f32>, Vec<f32>) {
    #[allow(clippy::cast_precision_loss)]
    let q_scale = (K_DIM as f32).sqrt().recip();
    let k_at = K_HEADS * K_DIM;
    let v_at = k_at + K_HEADS * N * K_DIM;
    let mut out = vec![0f32; V_HEADS * V_DIM];
    let mut u = vec![0f32; V_HEADS * N * V_DIM];
    for h in 0..V_HEADS {
        let hk = h / (V_HEADS / K_HEADS);
        let s = &mut state[h * K_DIM * V_DIM..(h + 1) * K_DIM * V_DIM];
        let decay = gates[h].exp();
        s.iter_mut().for_each(|x| *x *= decay);
        for j in 0..N {
            let k0 = k_at + (hk * N + j) * K_DIM;
            let k = l2normed(&qkv[k0..k0 + K_DIM], 1.0);
            let v0 = v_at + (h * N + j) * V_DIM;
            let beta = gates[V_HEADS + h * N + j];
            for c in 0..V_DIM {
                let kv: f32 = (0..K_DIM).map(|r| s[r * V_DIM + c] * k[r]).sum();
                let delta = beta * (qkv[v0 + c] - kv);
                u[(h * N + j) * V_DIM + c] = delta;
                for r in 0..K_DIM {
                    s[r * V_DIM + c] += k[r] * delta;
                }
            }
        }
        let q = l2normed(&qkv[hk * K_DIM..(hk + 1) * K_DIM], q_scale);
        for c in 0..V_DIM {
            out[h * V_DIM + c] = (0..K_DIM).map(|r| s[r * V_DIM + c] * q[r]).sum();
        }
    }
    (out, u)
}

pub(super) fn upload(bytes: &[u8]) -> Buffer {
    let mut buffer = Buffer::zeroed(bytes.len().max(16)).expect("a device buffer");
    buffer.write(0, bytes).expect("the bytes land");
    buffer
}

pub(super) fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub(super) fn i32_bytes(xs: &[i32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub(super) fn read_f32(buffer: &Buffer, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; 4 * n];
    buffer.read(0, &mut bytes).expect("the buffer reads");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

/// bf16 values as rows of `rows` hold them.
fn held(bits: &[u16], rows: Dtype) -> Vec<u8> {
    match rows {
        Dtype::F32 => bits
            .iter()
            .flat_map(|&b| bf16_value(b).to_le_bytes())
            .collect(),
        _ => bits.iter().flat_map(|b| b.to_le_bytes()).collect(),
    }
}

fn close(what: &str, got: &[f32], want: &[f32]) {
    for (at, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-4 + 1e-4 * w.abs(),
            "{what} {at}: {g} where the host answers {w}"
        );
    }
}

/// Runs lanes of `lens` rows (none: a decode step, a lane a row) over the
/// slots `slots` of a three-slot pool and checks outputs and states.
fn check(lens: Option<&[usize]>, slots: &[i32], seed: u64, held_in: Dtype) {
    let device = backend_cuda::device::ctx::Context::bind(0, None).expect("the device binds");
    let mut rng = Lcg(seed);
    let lane_rows: Vec<usize> = lens.map_or_else(|| vec![1; slots.len()], <[usize]>::to_vec);
    let rows: usize = lane_rows.iter().sum();
    let qkv_bits: Vec<u16> = (0..rows * QKV).map(|_| bf16_bits(rng.next())).collect();
    let qkv: Vec<f32> = qkv_bits.iter().map(|&b| bf16_value(b)).collect();
    let gates: Vec<f32> = (0..rows * GATES)
        .map(|at| {
            let x = rng.next();
            if at % GATES < V_HEADS {
                -0.05 - 0.2 * x.abs()
            } else {
                0.5 + 0.5 * x
            }
        })
        .collect();
    let mut states: Vec<f32> = (0..3 * STATE).map(|_| 0.1 * rng.next()).collect();

    let qkv_buf = upload(&held(&qkv_bits, held_in));
    let gates_buf = upload(&f32_bytes(&gates));
    let state_buf = upload(&f32_bytes(&states));
    let ids_buf = upload(&i32_bytes(slots));
    let y_buf = Buffer::zeroed(4 * rows * V_HEADS * V_DIM).expect("an output");
    let mut indptr = vec![0i32];
    for &len in &lane_rows {
        indptr.push(indptr.last().copied().unwrap_or(0) + i32::try_from(len).unwrap());
    }
    let indptr_buf = upload(&i32_bytes(&indptr));

    let t = |buf: &Buffer, rows: usize, width: usize, dtype| {
        Tensor::new(
            buf.ptr(),
            u32::try_from(rows).unwrap(),
            u32::try_from(width).unwrap(),
            dtype,
        )
    };
    let pool = RecurrentPool {
        slab: t(&state_buf, 3, STATE, Dtype::F32),
        slot_ids: t(&ids_buf, slots.len(), 1, Dtype::I32),
        slot_stride_elems: i64::try_from(STATE).unwrap(),
        conv_slab: Tensor::ABSENT,
        conv_stride: 0,
        write_state: true,
        write_state_mask: Tensor::ABSENT,
        commit_len: Tensor::ABSENT,
        begin_at: Tensor::ABSENT,
        snapshots: Snapshots::NONE,
        segments: Segments::ONE,
    };
    let mut y = t(&y_buf, rows, V_HEADS * V_DIM, Dtype::F32);
    backend_cuda::kernels_cuda::ssm::gated_delta_product(
        device.ctx(),
        t(&qkv_buf, rows, QKV, held_in),
        t(&gates_buf, rows, GATES, Dtype::F32),
        &pool,
        lens.map(|_| t(&indptr_buf, slots.len() + 1, 1, Dtype::I32)),
        DIMS,
        &mut y,
        &Carry::NONE,
        false,
    )
    .expect("the product launches");
    device.synchronize().expect("the stream drains");

    let mut want = Vec::with_capacity(rows * V_HEADS * V_DIM);
    let mut row = 0;
    for (lane, &len) in lane_rows.iter().enumerate() {
        let slot = usize::try_from(slots[lane]).unwrap();
        let state = &mut states[slot * STATE..(slot + 1) * STATE];
        for _ in 0..len {
            want.extend(host_row(
                state,
                &qkv[row * QKV..(row + 1) * QKV],
                &gates[row * GATES..(row + 1) * GATES],
            ));
            row += 1;
        }
    }
    close("output", &read_f32(&y_buf, want.len()), &want);
    close("state", &read_f32(&state_buf, states.len()), &states);
}

#[test]
fn a_gated_delta_product_answers_the_host_reference() {
    if !crate::common::require_device() {
        return;
    }
    for rows in [Dtype::Bf16, Dtype::F32] {
        check(None, &[2, 0, 1], 0x9e37_79b9_7f4a_7c15, rows);
        check(Some(&[3, 2]), &[1, 0], 0x0bad_cafe_1234_5678, rows);
    }
}

/// A row's operands: its `q k v` (bf16 bits and their values) and gates.
struct Row {
    bits: Vec<u16>,
    qkv: Vec<f32>,
    gates: Vec<f32>,
}

impl Row {
    fn draw(rng: &mut Lcg) -> Row {
        let bits: Vec<u16> = (0..QKV).map(|_| bf16_bits(rng.next())).collect();
        let qkv = bits.iter().map(|&b| bf16_value(b)).collect();
        let gates = (0..GATES)
            .map(|at| {
                let x = rng.next();
                if at < V_HEADS {
                    -0.05 - 0.2 * x.abs()
                } else {
                    0.5 + 0.5 * x
                }
            })
            .collect();
        Row { bits, qkv, gates }
    }
}

/// A run of rows laid for a launch.
struct Laid {
    qkv: Buffer,
    gates: Buffer,
    y: Buffer,
    rows: usize,
}

fn lay(rows: &[&Row], held_in: Dtype) -> Laid {
    let bits: Vec<u8> = rows
        .iter()
        .flat_map(|row| held(&row.bits, held_in))
        .collect();
    let gates: Vec<f32> = rows.iter().flat_map(|row| row.gates.clone()).collect();
    Laid {
        qkv: upload(&bits),
        gates: upload(&f32_bytes(&gates)),
        y: Buffer::zeroed(4 * rows.len() * V_HEADS * V_DIM).expect("an output"),
        rows: rows.len(),
    }
}

pub(super) fn tensor(buf: &Buffer, rows: usize, width: usize, dtype: Dtype) -> Tensor {
    Tensor::new(
        buf.ptr(),
        u32::try_from(rows).unwrap(),
        u32::try_from(width).unwrap(),
        dtype,
    )
}

/// The rs buffer: a page a lane, each plane `PAGE_TOKENS` rows of `planes`
/// bytes.
pub(super) struct Pages {
    buf: Buffer,
    pages: Buffer,
    planes: [usize; 3],
}

impl Pages {
    fn page_bytes(planes: [usize; 3]) -> usize {
        planes.iter().map(|b| b * PAGE_TOKENS).sum()
    }

    pub(super) fn of(lanes: usize, planes: [usize; 3]) -> Pages {
        let buf = Buffer::zeroed(lanes * Self::page_bytes(planes)).expect("the rs pages");
        let slots: Vec<u8> = (0..lanes)
            .flat_map(|l| (buf.ptr() + (l * Self::page_bytes(planes)) as u64).to_le_bytes())
            .collect();
        let pages = upload(&slots);
        Pages { buf, pages, planes }
    }

    /// Where plane `p`'s row `tok` of lane `lane` lies in the buffer.
    fn at(&self, lane: usize, p: usize, tok: usize) -> usize {
        lane * Self::page_bytes(self.planes)
            + self.planes[..p]
                .iter()
                .map(|b| b * PAGE_TOKENS)
                .sum::<usize>()
            + tok * self.planes[p]
    }

    pub(super) fn read(&self, lane: usize, p: usize, tok: usize) -> Vec<u8> {
        let mut bytes = vec![0u8; self.planes[p]];
        self.buf
            .read(self.at(lane, p, tok) as u64, &mut bytes)
            .expect("the page reads");
        bytes
    }

    pub(super) fn write(&mut self, lane: usize, p: usize, tok: usize, bytes: &[u8]) {
        let at = self.at(lane, p, tok) as u64;
        self.buf.write(at, bytes).expect("the page lands");
    }

    /// A carry over the lanes `(at, replay span)` name, each lane's page
    /// its own. The tables are kept alive by `held`.
    pub(super) fn carry(&self, lanes: &[(u32, (u32, u32))], held: &mut Vec<Buffer>) -> Carry {
        let mut table = Vec::new();
        let mut spans = Vec::new();
        for (l, &(at, (start, count))) in lanes.iter().enumerate() {
            let off = u32::try_from(spans.len()).unwrap();
            spans.extend([start, count]);
            for word in [at, count, off, u32::try_from(l).unwrap(), 0] {
                table.extend(word.to_le_bytes());
            }
        }
        let table = upload(&table);
        let spans = upload(
            &spans
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let mut carry = Carry {
            lanes: table.ptr(),
            pages: self.pages.ptr(),
            replay_spans: spans.ptr(),
            page_tokens: PAGE_TOKENS as u32,
            ..Carry::NONE
        };
        let mut off = 0u64;
        for (p, &bytes) in self.planes.iter().enumerate() {
            carry.plane_off[p] = off;
            carry.plane_stride[p] = bytes as u64;
            off += (bytes * PAGE_TOKENS) as u64;
        }
        held.extend([table, spans]);
        carry
    }

    /// Lands `row`'s gates as the fire's gather would.
    fn land_gates(&mut self, lane: usize, tok: usize, row: &Row) {
        self.write(lane, 0, tok, &f32_bytes(&row.gates));
    }
}

fn pool_of(state: &Buffer, slots: usize, ids: &Buffer, lanes: usize) -> RecurrentPool {
    RecurrentPool {
        slab: tensor(state, slots, STATE, Dtype::F32),
        slot_ids: tensor(ids, lanes, 1, Dtype::I32),
        slot_stride_elems: i64::try_from(STATE).unwrap(),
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

pub(super) fn i32_tensor(xs: &[i32], held: &mut Vec<Buffer>) -> Tensor {
    let buf = upload(&i32_bytes(xs));
    let t = tensor(&buf, xs.len(), 1, Dtype::I32);
    held.push(buf);
    t
}

fn slot_of(states: &mut [f32], slot: usize) -> &mut [f32] {
    &mut states[slot * STATE..(slot + 1) * STATE]
}

fn raw_keys(row: &Row, held_in: Dtype) -> Vec<u8> {
    let at = K_HEADS * K_DIM;
    held(&row.bits[at..at + KEYS], held_in)
}

pub(super) fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

/// A speculative walk of one lane beside another, then a beam group's
/// fold, every regime against the host stepping the same rows.
#[test]
fn a_buffered_gated_delta_product_answers_the_host_reference() {
    if !crate::common::require_device() {
        return;
    }
    for rows in [Dtype::Bf16, Dtype::F32] {
        buffered(rows);
    }
}

fn buffered(rows: Dtype) {
    let device = backend_cuda::device::ctx::Context::bind(0, None).expect("the device binds");
    let ctx = device.ctx();
    let mut rng = Lcg(0x5eed_f00d_d00d_b17e);
    // Slots 0 and 1 the lanes' states, 2 and 3 their snapshots.
    let mut states: Vec<f32> = (0..4 * STATE).map(|_| 0.1 * rng.next()).collect();
    let state_buf = upload(&f32_bytes(&states));
    let mut pages = Pages::of(2, plane_bytes(rows));
    let mut held = Vec::new();
    let ids = upload(&i32_bytes(&[1, 0]));

    // A prompt: lane 0 of 4 rows commits 2 (its last two land in its
    // buffer, at tokens 2 and 3), lane 1 of 3 commits all; each snapshots
    // its state after a row before its commit.
    let prompt: Vec<Vec<Row>> = [4, 3]
        .iter()
        .map(|&len| (0..len).map(|_| Row::draw(&mut rng)).collect())
        .collect();
    let laid = lay(&prompt.iter().flatten().collect::<Vec<_>>(), rows);
    let mut pool = pool_of(&state_buf, 4, &ids, 2);
    pool.commit_len = i32_tensor(&[2, 3], &mut held);
    pool.snapshots = Snapshots {
        indptr: i32_tensor(&[0, 1, 2], &mut held),
        rows: i32_tensor(&[1, 2], &mut held),
        slots: i32_tensor(&[2, 3], &mut held),
        count: 2,
    };
    let carry = pages.carry(&[(0, (0, 0)), (0, (0, 0))], &mut held);
    let indptr = i32_tensor(&[0, 4, 7], &mut held);
    backend_cuda::kernels_cuda::ssm::gated_delta_product(
        ctx,
        tensor(&laid.qkv, laid.rows, QKV, rows),
        tensor(&laid.gates, laid.rows, GATES, Dtype::F32),
        &pool,
        Some(indptr),
        DIMS,
        &mut tensor(&laid.y, laid.rows, V_HEADS * V_DIM, Dtype::F32),
        &carry,
        false,
    )
    .expect("the committing prompt launches");
    device.synchronize().expect("the stream drains");
    let mut want = Vec::new();
    let mut lane0 = slot_of(&mut states, 1).to_vec();
    let mut lane1 = slot_of(&mut states, 0).to_vec();
    let mut landed_u = Vec::new();
    for (t, row) in prompt[0].iter().enumerate() {
        let (out, u) = host_step(&mut lane0, &row.qkv, &row.gates);
        want.extend(out);
        if t == 0 {
            slot_of(&mut states, 2).copy_from_slice(&lane0);
        }
        if t == 1 {
            slot_of(&mut states, 1).copy_from_slice(&lane0);
        }
        if t >= 2 {
            landed_u.push(u);
        }
    }
    for (t, row) in prompt[1].iter().enumerate() {
        want.extend(host_row(&mut lane1, &row.qkv, &row.gates));
        if t == 1 {
            slot_of(&mut states, 3).copy_from_slice(&lane1);
        }
    }
    slot_of(&mut states, 0).copy_from_slice(&lane1);
    close("prompt output", &read_f32(&laid.y, want.len()), &want);
    close("prompt state", &read_f32(&state_buf, states.len()), &states);
    for (k, u) in landed_u.iter().enumerate() {
        let tok = 2 + k;
        close("landed u", &f32s(&pages.read(0, 2, tok)), u);
        assert_eq!(
            pages.read(0, 1, tok),
            raw_keys(&prompt[0][tok], rows),
            "row {tok}'s keys land raw"
        );
        // The fire's gather lands the gates.
        pages.land_gates(0, tok, &prompt[0][tok]);
    }

    // A decode step of lane 0 carrying its two buffered rows: it folds the
    // first (commit 1 of its run of 3), and its own row lands at token 4.
    let step = Row::draw(&mut rng);
    let laid = lay(&[&step], rows);
    let mut pool = pool_of(&state_buf, 4, &ids, 1);
    pool.commit_len = i32_tensor(&[1], &mut held);
    let carry = pages.carry(&[(4, (2, 2))], &mut held);
    backend_cuda::kernels_cuda::ssm::gated_delta_product(
        ctx,
        tensor(&laid.qkv, 1, QKV, rows),
        tensor(&laid.gates, 1, GATES, Dtype::F32),
        &pool,
        None,
        DIMS,
        &mut tensor(&laid.y, 1, V_HEADS * V_DIM, Dtype::F32),
        &carry,
        false,
    )
    .expect("the carried decode launches");
    device.synchronize().expect("the stream drains");
    let mut walk = slot_of(&mut states, 1).to_vec();
    host_row(&mut walk, &prompt[0][2].qkv, &prompt[0][2].gates);
    slot_of(&mut states, 1).copy_from_slice(&walk);
    host_row(&mut walk, &prompt[0][3].qkv, &prompt[0][3].gates);
    let (out, u) = host_step(&mut walk, &step.qkv, &step.gates);
    close("carried output", &read_f32(&laid.y, out.len()), &out);
    close(
        "carried state",
        &read_f32(&state_buf, states.len()),
        &states,
    );
    close("decode's landed u", &f32s(&pages.read(0, 2, 4)), &u);
    close(
        "decode's landed gates",
        &f32s(&pages.read(0, 0, 4)),
        &step.gates,
    );
    assert_eq!(
        pages.read(0, 1, 4),
        raw_keys(&step, rows),
        "the decode's keys land raw"
    );

    // An extended run of lane 0: its carried rows (tokens 3 and 4) ahead of
    // two own rows; it commits 3 of the 4, its last own row landing at
    // token 6.
    let own: Vec<Row> = (0..2).map(|_| Row::draw(&mut rng)).collect();
    let run = [&prompt[0][3], &step, &own[0], &own[1]];
    let laid = lay(&run, rows);
    let mut pool = pool_of(&state_buf, 4, &ids, 1);
    pool.commit_len = i32_tensor(&[3], &mut held);
    let carry = pages.carry(&[(5, (3, 2))], &mut held);
    let csr = i32_tensor(&[0, 4], &mut held);
    backend_cuda::kernels_cuda::ssm::gated_delta_product(
        ctx,
        tensor(&laid.qkv, 4, QKV, rows),
        tensor(&laid.gates, 4, GATES, Dtype::F32),
        &pool,
        Some(csr),
        DIMS,
        &mut tensor(&laid.y, 4, V_HEADS * V_DIM, Dtype::F32),
        &carry,
        true,
    )
    .expect("the extended run launches");
    device.synchronize().expect("the stream drains");
    let mut walk = slot_of(&mut states, 1).to_vec();
    let mut want = Vec::new();
    let mut last_u = Vec::new();
    for (t, row) in run.iter().enumerate() {
        let (out, u) = host_step(&mut walk, &row.qkv, &row.gates);
        want.extend(out);
        if t == 2 {
            slot_of(&mut states, 1).copy_from_slice(&walk);
        }
        last_u = u;
    }
    close("extended output", &read_f32(&laid.y, want.len()), &want);
    close(
        "extended state",
        &read_f32(&state_buf, states.len()),
        &states,
    );
    close(
        "extended run's landed u",
        &f32s(&pages.read(0, 2, 6)),
        &last_u,
    );
    assert_eq!(
        pages.read(0, 1, 6),
        raw_keys(&own[1], rows),
        "the run's keys land raw"
    );
    pages.land_gates(0, 6, &own[1]);

    // A beam group's fold of the row left buffered (token 6), through its
    // representative lane 0.
    let pool = pool_of(&state_buf, 4, &ids, 1);
    let carry = pages.carry(&[(0, (6, 1))], &mut held);
    let folds: Vec<u8> = [0u32, 0, 1, 0, 0, 0]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let folds = upload(&folds);
    backend_cuda::kernels_cuda::ssm::gated_delta_product_fold(
        ctx,
        &pool,
        DIMS,
        rows,
        &carry,
        tensor(&folds, 2, 3, Dtype::U32),
        2,
    )
    .expect("the group fold launches");
    device.synchronize().expect("the stream drains");
    let mut walk = slot_of(&mut states, 1).to_vec();
    host_row(&mut walk, &own[1].qkv, &own[1].gates);
    slot_of(&mut states, 1).copy_from_slice(&walk);
    close("folded state", &read_f32(&state_buf, states.len()), &states);
}
