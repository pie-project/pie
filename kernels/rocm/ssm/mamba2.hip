// Mamba-2: the step, the carried step, the tail rows, the fold and the scan.

#include "ssm/common.hip"
#include "include/window.h"

namespace pie::attn {

// ------------------------------------------------------------- Mamba-2 --

// Mamba-2: a head's state S[p][n] (P head dims, a multiple of 16, by a
// 128-wide state) in f32
// at the row's head h (`StateRows::atom`), its operands off one convolved `xbc` row
// (`x`, then each group's `B`, then its `C`), its decay exp(−exp(A_log)·dt)
// one scalar a step. A token stores S = S·decay + dt·x·Bᵀ and lands
// (S·C + D·x)·silu(z), the group norm after it. A block of four wavefronts
// holds the state in registers: a half-wavefront a state row, lane c its
// columns 4c..4c+3, P / 8 rows a lane.
constexpr int M2_N = 128;

__device__ __forceinline__ float m2_dt(float raw, float bias) {
    const float x = raw + bias;
    return x > 20.f ? x : log1pf(__expf(x));
}

// The state row of the lane's q-th run, and the run's index among the head's.
template <int P>
__device__ __forceinline__ int m2_row(int q) {
    return static_cast<int>(threadIdx.x / kWave) * (P / 4) + 2 * q + (lane() >> 5);
}
template <int P>
__device__ __forceinline__ int m2_run(int q) { return m2_row<P>(q) * (M2_N / 4) + (lane() & 31); }

// One token through the lane's runs: `at` its xbc row, `zr` and `yr` its z
// and output rows.
template <int P, class T>
__device__ __forceinline__ void m2_token(f32x4 (&s)[P / 8], const T* at, const T* zr, T* yr, float step,
                                         float decay, float skip, int h, int inner, int g, int G) {
    const int c = 4 * (lane() & 31);
    const T* bp = at + inner + g * M2_N + c;
    const T* cp = at + inner + (G + g) * M2_N + c;
    const f32x4 b = {to_f32(bp[0]), to_f32(bp[1]), to_f32(bp[2]), to_f32(bp[3])};
    const f32x4 cc = {to_f32(cp[0]), to_f32(cp[1]), to_f32(cp[2]), to_f32(cp[3])};
    float x[P / 8];
#pragma unroll
    for (int q = 0; q < P / 8; ++q) x[q] = to_f32(at[h * P + m2_row<P>(q)]);
#pragma unroll
    for (int q = 0; q < P / 8; ++q) {
        s[q] = s[q] * decay + (step * x[q]) * b;
        float acc = s[q].x * cc.x + s[q].y * cc.y + s[q].z * cc.z + s[q].w * cc.w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, kWave);
        if ((lane() & 31) == 0) {
            const int o = h * P + m2_row<P>(q);
            yr[o] = from_f32<T>((acc + skip * x[q]) * silu(to_f32(zr[o])));
        }
    }
}

// Decode: grid (rows, H), a block a (row, head).
template <int P, class T>
__device__ __forceinline__ void ssm_mamba2_step_rows(
    Live live, const T* __restrict__ xbc, const T* __restrict__ dt,
    const T* __restrict__ z, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const float* __restrict__ D, StateRows rows, T* __restrict__ y, int H, int G,
    bool write_state, const u8* __restrict__ mask) {
    const int r = blockIdx.x, h = blockIdx.y;
    if (live.past(r)) return;
    const long long row = r;
    const i32* rid = rows.row(r);
    if (rid[0] < 0) return;
    const int inner = H * P;
    f32x4* st = reinterpret_cast<f32x4*>(rows.atom<float>(rid, h, static_cast<long long>(P) * M2_N));
    f32x4 s[P / 8];
#pragma unroll
    for (int q = 0; q < P / 8; ++q) s[q] = st[m2_run<P>(q)];
    const float step = m2_dt(to_f32(dt[row * H + h]), dt_bias[h]);
    m2_token<P>(s, xbc + row * (inner + 2 * G * M2_N), z + row * inner, y + row * inner, step,
             __expf(-__expf(a_log[h]) * step), D[h], h, inner, h / (H / G), G);
    if (!folds(write_state, mask, r)) return;
#pragma unroll
    for (int q = 0; q < P / 8; ++q) st[m2_run<P>(q)] = s[q];
}

template <int P, class T>
__global__ __launch_bounds__(256) void ssm_mamba2_step(
    const T* __restrict__ xbc, const T* __restrict__ dt, const T* __restrict__ z,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* __restrict__ D,
    StateRows rows, T* __restrict__ y, int H, int G, bool write_state, const u8* __restrict__ mask, FireWindow win) {
    windowed<&ssm_mamba2_step_rows<P, T>>(
        win, by_rows(xbc, H * P + 2 * G * M2_N), by_rows(dt, H), by_rows(z, H * P), a_log,
        dt_bias, D, rows, by_rows(y, H * P), H, G, write_state, by_lanes(mask));
}

// `ssm_mamba2_step` over a lane's buffered rows then its own, the buffered
// rows read as a linear attention over the committed state (a row keeps its
// step size and its convolved x | B: planes 0 and 1):
//   y_t = A_{0,t} C_t S + sum_s A_{s,t} dt_s (B_s . C_t) x_s + D x_t,
// A_{s,t} = prod_{s<i<=t} a_i, so a buffered row is one dot B_s . C_t (every
// half-wave forms it over its 128 columns, no barrier) and its x_s, weighed
// by the decays after it as the rows are walked from the last. A fold
// applies S <- a S + (dt x) B^T a committed row, then the own row's where it
// commits that too; the state is stored once. The own row's step size lands
// in its buffer (its x | B lands with the conv's output).
template <int P, class T>
__device__ __forceinline__ void ssm_mamba2_step_carried_rows(
    Live live, const T* __restrict__ xbc, const T* __restrict__ dt,
    const T* __restrict__ z, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const float* __restrict__ D, StateRows rows, T* __restrict__ y, int H, int G,
    bool write_state, const u8* __restrict__ mask, Carry carry) {
    const int r = blockIdx.x, h = blockIdx.y;
    if (live.past(r)) return;
    const long long row = r;
    const CarryLane cl = carry.lane(r);
    if (threadIdx.x == 0) {
        if (T* dst = carry.own_row<T>(cl, 0, 0)) dst[h] = dt[row * H + h];
    }
    const i32* rid = rows.row(r);
    if (rid[0] < 0) return;
    const int inner = H * P;
    const int width = inner + 2 * G * M2_N;
    const int g = h / (H / G);
    f32x4* st = reinterpret_cast<f32x4*>(rows.atom<float>(rid, h, static_cast<long long>(P) * M2_N));
    f32x4 s[P / 8];
#pragma unroll
    for (int q = 0; q < P / 8; ++q) s[q] = st[m2_run<P>(q)];
    const int cc = 4 * (lane() & 31);
    auto half = [](float v) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, kWave);
        return v;
    };
    auto four = [](const T* p) { return f32x4{to_f32(p[0]), to_f32(p[1]), to_f32(p[2]), to_f32(p[3])}; };
    const T* at = xbc + row * width;
    const f32x4 bo = four(at + inner + g * M2_N + cc), co = four(at + inner + (G + g) * M2_N + cc);
    float xo[P / 8];
#pragma unroll
    for (int q = 0; q < P / 8; ++q) xo[q] = to_f32(at[h * P + m2_row<P>(q)]);
    const float a = __expf(a_log[h]), bias = dt_bias[h];
    const float step = m2_dt(to_f32(dt[row * H + h]), bias);
    const float la_n = -a * step;
    const float bc_n = half(bo[0] * co[0] + bo[1] * co[1] + bo[2] * co[2] + bo[3] * co[3]);
    const int n = carry.carried(cl);
    float ya[P / 8];
#pragma unroll
    for (int q = 0; q < P / 8; ++q) ya[q] = 0.f;
    float after = la_n;
    for (int j = n - 1; j >= 0; --j) {
        u64 slot;
        u32 pos;
        carry.carried_at(cl, j, slot, pos);
        const T* xb = carry.plane_at<const T>(slot, pos, 1);
        const f32x4 bj = four(xb + inner + g * M2_N + cc);
        const float dot = half(bj[0] * co[0] + bj[1] * co[1] + bj[2] * co[2] + bj[3] * co[3]);
        const float sj = m2_dt(to_f32(carry.plane_at<const T>(slot, pos, 0)[h]), bias);
        const float w = __expf(after) * sj * dot;
#pragma unroll
        for (int q = 0; q < P / 8; ++q) ya[q] += w * to_f32(xb[h * P + m2_row<P>(q)]);
        after += -a * sj;
    }
    const float g0 = __expf(after);
#pragma unroll
    for (int q = 0; q < P / 8; ++q) {
        const float acc = half(s[q][0] * co[0] + s[q][1] * co[1] + s[q][2] * co[2] + s[q][3] * co[3]);
        if ((lane() & 31) == 0) {
            const long long o = row * inner + h * P + m2_row<P>(q);
            const float yo = g0 * acc + ya[q] + step * bc_n * xo[q] + D[h] * xo[q];
            y[o] = from_f32<T>(yo * silu(to_f32(z[o])));
        }
    }
    const int commit = carry.commit(r, n + 1);
    if (!folds(write_state, mask, r) || commit <= 0) return;
    const int folded = min(commit, n);
    for (int j = 0; j < folded; ++j) {
        u64 slot;
        u32 pos;
        carry.carried_at(cl, j, slot, pos);
        const T* xb = carry.plane_at<const T>(slot, pos, 1);
        const f32x4 bj = four(xb + inner + g * M2_N + cc);
        const float sj = m2_dt(to_f32(carry.plane_at<const T>(slot, pos, 0)[h]), bias);
        const float decay = __expf(-a * sj);
#pragma unroll
        for (int q = 0; q < P / 8; ++q) s[q] = s[q] * decay + (sj * to_f32(xb[h * P + m2_row<P>(q)])) * bj;
    }
    if (commit == n + 1) {
        const float decay = __expf(la_n);
#pragma unroll
        for (int q = 0; q < P / 8; ++q) s[q] = s[q] * decay + (step * xo[q]) * bo;
    }
#pragma unroll
    for (int q = 0; q < P / 8; ++q) st[m2_run<P>(q)] = s[q];
}

template <int P, class T>
__global__ __launch_bounds__(256) void ssm_mamba2_step_carried(
    const T* __restrict__ xbc, const T* __restrict__ dt, const T* __restrict__ z,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* __restrict__ D,
    StateRows rows, T* __restrict__ y, int H, int G, bool write_state, const u8* __restrict__ mask, Carry carry,
    FireWindow win) {
    windowed<&ssm_mamba2_step_carried_rows<P, T>>(
        win, by_rows(xbc, H * P + 2 * G * M2_N), by_rows(dt, H), by_rows(z, H * P), a_log,
        dt_bias, D, rows, by_rows(y, H * P), H, G, write_state, by_lanes(mask), carry);
}

// The rows a chunked Mamba-2 fire's lanes land past their commit, made
// ready for a later decode's linear attention: each row's convolved x | B
// (the first `xb` channels of its xbc row) into plane 1 of the lane's
// buffer (its step size, plane 0, the fire lands). A block a lane; the rows
// read where the fire lays them: the lane's extended rows (`ext`: row
// `RsLane::ext + j`) or its own
// (`qo_indptr`).
template <class T>
__device__ __forceinline__ void ssm_mamba2_tail(
    Live live, const T* __restrict__ xbc, const u32* __restrict__ qo_indptr, bool ext, int width,
    int xb, bool write_state, const u8* __restrict__ mask, int lanes_stated, Carry carry) {
    const int lanes = static_cast<int>(live.lanes(lanes_stated));
    const int r = blockIdx.x;
    if (r >= lanes) return;
    const CarryLane cl = carry.lane(r);
    if (cl.at == CARRY_NONE) return;
    const int n = carry.carried(cl);
    const int own = static_cast<int>(qo_indptr[r + 1] - qo_indptr[r]);
    const int run = n + own;
    const int start = folds(write_state, mask, r) ? carry.commit(r, run) : 0;
    for (int e = max(start - n, 0); e < own; ++e) {
        const long long at = ext ? static_cast<long long>(cl.ext) + n + e : qo_indptr[r] + e;
        const T* src = xbc + at * width;
        T* dst = carry.own_row<T>(cl, e, 1);
        if (dst == nullptr) continue;
        for (int i = threadIdx.x; i < xb; i += blockDim.x) dst[i] = src[i];
    }
}

template <class T>
__global__ void ssm_mamba2_tail_rows(const T* __restrict__ xbc, const u32* __restrict__ qo_indptr, bool ext,
                                     int width, int xb, bool write_state, const u8* __restrict__ mask,
                                     int lanes_stated, Carry carry, FireWindow win) {
    windowed<&ssm_mamba2_tail<T>>(
        win, by_rows(xbc, ext ? 0 : width), qo_indptr, ext, width, xb, write_state, by_lanes(mask),
        lanes_stated, carry);
}

// A beam group's fold of its Mamba-2 state (its rows below the common ancestor): its fold
// rows (step sizes and convolved x | B from the kept planes 0 and 1) folded in
// order, S <- a S + (dt x) B^T, and the state stored once. Grid H, a block folding each group in turn,
// block 256.
template <int P, class T>
__global__ __launch_bounds__(256) void ssm_mamba2_fold(StateRows rows, const float* __restrict__ a_log,
                                                       const float* __restrict__ dt_bias, int H, int G, Carry carry,
                                                       const GroupFold* __restrict__ folds, int groups) {
    const int h = blockIdx.x;
    // The groups that fold lead the table; the first that folds none ends it.
    for (int g = 0; g < groups; ++g) {
        const GroupFold f = folds[g];
        const int n = static_cast<int>(f.rows);
        if (n <= 0) break;
        const int rl = static_cast<int>(f.lane);
        const i32* rid = rows.row(rl);
        if (rid[0] < 0) continue;
        const CarryLane cl = carry.lane(rl);
        const int inner = H * P;
        const int gg = h / (H / G);
        f32x4* st = reinterpret_cast<f32x4*>(rows.atom<float>(rid, h, static_cast<long long>(P) * M2_N));
        f32x4 s[P / 8];
    #pragma unroll
        for (int q = 0; q < P / 8; ++q) s[q] = st[m2_run<P>(q)];
        const float a = __expf(a_log[h]), bias = dt_bias[h];
        const int cc = 4 * (lane() & 31);
        for (int j = 0; j < n; ++j) {
            u64 slot;
            u32 pos;
            carry.fold_at(cl, f.fold_off, j, slot, pos);
            const T* xb = carry.plane_at<const T>(slot, pos, 1);
            const T* bp = xb + inner + gg * M2_N + cc;
            const f32x4 bj = {to_f32(bp[0]), to_f32(bp[1]), to_f32(bp[2]), to_f32(bp[3])};
            const float sj = m2_dt(to_f32(carry.plane_at<const T>(slot, pos, 0)[h]), bias);
            const float decay = __expf(-a * sj);
    #pragma unroll
            for (int q = 0; q < P / 8; ++q) s[q] = s[q] * decay + (sj * to_f32(xb[h * P + m2_row<P>(q)])) * bj;
        }
    #pragma unroll
        for (int q = 0; q < P / 8; ++q) st[m2_run<P>(q)] = s[q];
    }
}

// Prefill, token by token: grid (lanes, H), the head's state in registers
// across the walk.
template <int P, class T>
__device__ __forceinline__ void ssm_mamba2_scan_rows(
    Live live, const T* __restrict__ xbc, const T* __restrict__ dt,
    const T* __restrict__ z, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const float* __restrict__ D, StateRows rows, const u32* __restrict__ indptr,
    const int* __restrict__ commit_len, const int* __restrict__ begin_at, bool write_state,
    const u8* __restrict__ mask, const int* __restrict__ snap, const int* __restrict__ snap_rows,
    const i32* __restrict__ snap_slots, T* __restrict__ y, int H, int G) {
    const int r = blockIdx.x, h = blockIdx.y;
    if (live.past_lane(r)) return;
    const Span sp = span_of(indptr, r, commit_len, begin_at);
    if (sp.n <= 0) return;
    const i32* rid = rows.row(r);
    if (rid[0] < 0) return;
    const long long head = static_cast<long long>(P) * M2_N;
    f32x4* st = reinterpret_cast<f32x4*>(rows.atom<float>(rid, h, head));
    f32x4 s[P / 8];
#pragma unroll
    for (int q = 0; q < P / 8; ++q) s[q] = st[m2_run<P>(q)];
    const int inner = H * P, g = h / (H / G);
    const long long width = inner + 2 * G * M2_N;
    const float neg_a = -__expf(a_log[h]), bias = dt_bias[h], skip = D[h];
    const bool fold = folds(write_state, mask, r);
    Snaps sn = snaps_of(snap, r);
    for (int t = 0; t < sp.n; ++t) {
        const long long row = sp.t0 + t;
        const float step = m2_dt(to_f32(dt[row * H + h]), bias);
        m2_token<P>(s, xbc + row * width, z + row * inner, y + row * inner, step, __expf(neg_a * step), skip, h, inner,
                 g, G);
        if (sn.e0 < sn.e1 && snap_rows[sn.e0] == t + 1) {
            f32x4* at = reinterpret_cast<f32x4*>(
                rows.atom<float>(snap_slots + static_cast<long long>(sn.e0) * rows.pieces, h, head));
            if (fold)
#pragma unroll
                for (int q = 0; q < P / 8; ++q) at[m2_run<P>(q)] = s[q];
            ++sn.e0;
        }
    }
    if (!fold) return;
#pragma unroll
    for (int q = 0; q < P / 8; ++q) st[m2_run<P>(q)] = s[q];
}

template <int P, class T>
__global__ __launch_bounds__(256) void ssm_mamba2_scan(
    const T* __restrict__ xbc, const T* __restrict__ dt, const T* __restrict__ z,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* __restrict__ D,
    StateRows rows, const u32* __restrict__ indptr, const int* __restrict__ commit_len, const int* __restrict__ begin_at, bool write_state,
    const u8* __restrict__ mask, const int* __restrict__ snap, const int* __restrict__ snap_rows,
    const i32* __restrict__ snap_slots, T* __restrict__ y, int H, int G, FireWindow win) {
    windowed<&ssm_mamba2_scan_rows<P, T>>(
        win, by_rows(xbc, H * P + 2 * G * M2_N), by_rows(dt, H), by_rows(z, H * P), a_log,
        dt_bias, D, rows, indptr, by_lanes(commit_len), by_lanes(begin_at), write_state,
        by_lanes(mask), by_lanes(snap), snap_rows, snap_slots, by_rows(y, H * P), H, G);
}

}  // namespace pie::attn
