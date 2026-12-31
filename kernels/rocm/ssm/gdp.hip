#include "ssm/common.hip"
#include "include/window.h"

// The gated delta product: `ssm/gdn.hip`'s recurrence with `n` updates a row
// (`n` keys a key head, `n` values and betas a value head, each head's run
// together): a head's state decays once, folds its updates in order, and is
// read after the last by the row's q. `kernels/cuda/ssm/gdn_recurrent.cu`'s
// `gdn_product` steps the same arithmetic.

namespace pie::attn {

constexpr int GDP_BV = 64;   // value columns a block, one a thread
constexpr int GDP_BK = 128;  // keys a column holds in registers, at most
constexpr int GDP_N = 8;     // updates a row, at most

// `x`'s K_d channels l2-normed and scaled into `dst`, by the block.
template <class T>
__device__ __forceinline__ void gdp_norm(const T* __restrict__ x, float* __restrict__ dst, int K_d, float scale,
                                         float* __restrict__ part) {
    float sum = 0.f;
    for (int i = threadIdx.x; i < K_d; i += GDP_BV) {
        const float v = to_f32(x[i]);
        sum += v * v;
    }
    const float inv = rsqrtf(block_sum(sum, part) + 1e-6f) * scale;
    for (int i = threadIdx.x; i < K_d; i += GDP_BV) dst[i] = to_f32(x[i]) * inv;
}

// A buffered row folded by what it keeps (planes 0, 1 and 2: its gates, raw
// keys, corrected values u): S ← g·S + Σ_j k̂_j u_jᵀ.
template <class T>
__device__ __forceinline__ void gdp_replay(float (&s)[GDP_BK], bool live, const float* __restrict__ g,
                                           const T* __restrict__ keys, const float* __restrict__ u,
                                           float* __restrict__ sk, float* __restrict__ part, int h, int h_k, int K_d,
                                           int V_d, int n, int j0) {
    for (int j = 0; j < n; ++j) gdp_norm(keys + (static_cast<long long>(h_k) * n + j) * K_d, sk + j * K_d, K_d, 1.f, part);
    lds_barrier();
    if (live) {
        const float decay = __expf(g[h]);
#pragma unroll
        for (int k = 0; k < GDP_BK; ++k) s[k] *= decay;
        for (int j = 0; j < n; ++j) {
            const float* kj = sk + j * K_d;
            const float uj = u[(static_cast<long long>(h) * n + j) * V_d + j0];
#pragma unroll
            for (int k = 0; k < GDP_BK; ++k)
                if (k < K_d) s[k] += kj[k] * uj;
        }
    }
    lds_barrier();
}

__device__ __forceinline__ void gdp_load(const float* __restrict__ at, float (&s)[GDP_BK], bool live, int K_d, int V_d) {
#pragma unroll
    for (int k = 0; k < GDP_BK; ++k) s[k] = live && k < K_d ? at[static_cast<long long>(k) * V_d] : 0.f;
}
__device__ __forceinline__ void gdp_store(float* __restrict__ at, const float (&s)[GDP_BK], int K_d, int V_d) {
#pragma unroll
    for (int k = 0; k < GDP_BK; ++k)
        if (k < K_d) at[static_cast<long long>(k) * V_d] = s[k];
}

// Grid (⌈V_d / 64⌉, lanes, V_h), block 64: a thread a value column of a
// (lane, head), its state held whole. A decode step (no `indptr`, a lane a
// row) folds the rows its lane carries, then steps its own; a prompt or an
// extended run (`ext`: the lane's carried rows replayed ahead of its own)
// steps each lane's rows in order. The state stores after the lane's commit
// (its whole run where none), where the lane folds; a snapshot lands the
// state after its row. A decode step's own row, and each own row past the
// commit (every one, where the lane folds none), lands in the lane's buffer:
// its raw keys and corrected values, and a decode step's its gates.
template <typename Out, class Q>
__device__ __forceinline__ void ssm_gdp_step_rows(
    Live live, const Q* __restrict__ qkv, const float* __restrict__ gates, StateRows rows,
    const u32* __restrict__ indptr, Out* __restrict__ out, int K_h, int V_h, int K_d, int V_d,
    int n, int conv_dim, float q_scale, bool write_state, const u8* __restrict__ mask,
    const int* __restrict__ commit_len, const int* __restrict__ snap,
    const int* __restrict__ snap_rows, const i32* __restrict__ snap_slots, Carry carry, bool ext) {
    __shared__ float sq[GDP_BK], sk[GDP_N * GDP_BK];
    __shared__ float part[GDP_BV / kWave];
    const int r = blockIdx.y, h = blockIdx.z;
    const int j0 = blockIdx.x * GDP_BV + threadIdx.x;
    const bool inside = j0 < V_d;
    const bool decode = indptr == nullptr;
    int t0 = r, T = 1;
    if (decode ? live.past(r) : live.past_lane(r)) return;
    if (!decode) {
        t0 = static_cast<int>(indptr[r]);
        T = static_cast<int>(indptr[r + 1]) - t0;
    }
    if (T <= 0) return;
    const i32* rid = rows.row(r);
    if (rid[0] < 0) return;
    const bool fold = folds(write_state, mask, r);
    const int G = V_h / K_h, h_k = h / G;
    const long long head = static_cast<long long>(K_d) * V_d;
    float* state = rows.atom<float>(rid, h, head) + j0;
    const CarryLane cl = carry.lane(r);
    const bool buffers = cl.at != CARRY_NONE;
    // The rows the lane carries: folded ahead of a decode step's own row, or
    // the head of an extended run.
    const int carried = carry.lanes != nullptr ? carry.carried(cl) : 0;
    const int lead = decode ? carried : 0;
    const int skip = decode || ext ? carried : 0;
    const int run = lead + T;
    const int commit = commit_len != nullptr ? max(0, min(commit_len[r], run)) : run;
    Snaps sn = decode ? Snaps{0, 0} : snaps_of(snap, r);

    float s[GDP_BK];
    gdp_load(state, s, inside, K_d, V_d);
    for (int j = 0; j < lead; ++j) {
        gdp_replay(s, inside, carry.carried_row<float>(cl, j, 0), carry.carried_row<Q>(cl, j, 1),
                   carry.carried_row<float>(cl, j, 2), sk, part, h, h_k, K_d, V_d, n, j0);
        if (inside && fold && j + 1 == commit) gdp_store(state, s, K_d, V_d);
    }
    const int k_at = K_h * K_d, v_at = k_at + K_h * n * K_d, gw = V_h * (1 + n);
    for (int t = 0; t < T; ++t) {
        const int at = lead + t;
        const long long row = static_cast<long long>(t0) + t;
        const Q* x = qkv + row * conv_dim;
        const Q* keys = x + k_at + static_cast<long long>(h_k) * n * K_d;
        gdp_norm(x + static_cast<long long>(h_k) * K_d, sq, K_d, q_scale, part);
        for (int j = 0; j < n; ++j) gdp_norm(keys + j * K_d, sk + j * K_d, K_d, 1.f, part);
        lds_barrier();
        const float* g = gates + row * gw;
        // Whether, and where, the row lands in the lane's buffer.
        const int e = at - skip;
        const bool lands = buffers && e >= 0 && (decode || !fold || at >= commit);
        if (inside) {
            float* du = lands ? carry.own_row<float>(cl, e, 2) + static_cast<long long>(h) * n * V_d + j0 : nullptr;
            const float decay = __expf(g[h]);
#pragma unroll
            for (int k = 0; k < GDP_BK; ++k) s[k] *= decay;
            for (int j = 0; j < n; ++j) {
                const float* kj = sk + j * K_d;
                float kv = 0.f;
#pragma unroll
                for (int k = 0; k < GDP_BK; ++k)
                    if (k < K_d) kv += s[k] * kj[k];
                const float v = to_f32(x[v_at + (static_cast<long long>(h) * n + j) * V_d + j0]);
                const float u = g[V_h + h * n + j] * (v - kv);
#pragma unroll
                for (int k = 0; k < GDP_BK; ++k)
                    if (k < K_d) s[k] += kj[k] * u;
                if (du != nullptr) du[static_cast<long long>(j) * V_d] = u;
            }
            float o = 0.f;
#pragma unroll
            for (int k = 0; k < GDP_BK; ++k)
                if (k < K_d) o += s[k] * sq[k];
            out[(row * V_h + h) * V_d + j0] = from_f32<Out>(o);
        }
        // The key head's first value head and tile land its raw keys; a
        // decode step's value head its gates.
        if (lands && blockIdx.x == 0) {
            if (h % G == 0) {
                Q* dk = carry.own_row<Q>(cl, e, 1) + static_cast<long long>(h_k) * n * K_d;
                for (int i = threadIdx.x; i < n * K_d; i += GDP_BV) dk[i] = keys[i];
            }
            if (decode) {
                float* dg = carry.own_row<float>(cl, e, 0);
                if (threadIdx.x == 0) dg[h] = g[h];
                for (int j = threadIdx.x; j < n; j += GDP_BV) dg[V_h + h * n + j] = g[V_h + h * n + j];
            }
        }
        if (sn.e0 < sn.e1 && snap_rows[sn.e0] == at + 1) {
            if (inside && fold && at < commit)
                gdp_store(rows.atom<float>(snap_slots + static_cast<long long>(sn.e0) * rows.pieces, h, head) + j0, s,
                          K_d, V_d);
            ++sn.e0;
        }
        if (inside && fold && at + 1 == commit) gdp_store(state, s, K_d, V_d);
        lds_barrier();
    }
}

template <typename Out, class Q>
__global__ __launch_bounds__(GDP_BV) void ssm_gdp_step(
    const Q* __restrict__ qkv, const float* __restrict__ gates, StateRows rows, const u32* __restrict__ indptr,
    Out* __restrict__ out, int K_h, int V_h, int K_d, int V_d, int n, int conv_dim, float q_scale, bool write_state,
    const u8* __restrict__ mask, const int* __restrict__ commit_len, const int* __restrict__ snap,
    const int* __restrict__ snap_rows, const i32* __restrict__ snap_slots, Carry carry, bool ext,
    FireWindow win) {
    windowed<&ssm_gdp_step_rows<Out, Q>>(
        win, by_rows(qkv, conv_dim), by_rows(gates, V_h * (1 + n)), rows, indptr,
        by_rows(out, V_h * V_d), K_h, V_h, K_d, V_d, n, conv_dim, q_scale, write_state,
        by_lanes(mask), by_lanes(commit_len), by_lanes(snap), snap_rows, snap_slots, carry, ext);
}

// A beam group's fold: its fold rows (planes 0, 1 and 2 through the
// representative lane's pages) folded in order, the state stored once. Grid
// (⌈V_d / 64⌉, V_h), block 64; a block folds each group in turn (the folding
// ones lead the table; the first of no rows ends it).
template <class T>
__global__ __launch_bounds__(GDP_BV) void ssm_gdp_fold(StateRows rows, int K_h, int V_h, int K_d, int V_d, int n,
                                                       Carry carry, const GroupFold* __restrict__ folds, int groups) {
    __shared__ float sk[GDP_N * GDP_BK];
    __shared__ float part[GDP_BV / kWave];
    const int h = blockIdx.y, h_k = h / (V_h / K_h);
    const int j0 = blockIdx.x * GDP_BV + threadIdx.x;
    const bool live = j0 < V_d;
    for (int gi = 0; gi < groups; ++gi) {
        const GroupFold f = folds[gi];
        const int m = static_cast<int>(f.rows);
        if (m <= 0) break;
        const int rl = static_cast<int>(f.lane);
        const i32* rid = rows.row(rl);
        if (rid[0] < 0) continue;
        const CarryLane cl = carry.lane(rl);
        float* state = rows.atom<float>(rid, h, static_cast<long long>(K_d) * V_d) + j0;
        float s[GDP_BK];
        gdp_load(state, s, live, K_d, V_d);
        for (int j = 0; j < m; ++j) {
            u64 slot;
            u32 pos;
            carry.fold_at(cl, f.fold_off, j, slot, pos);
            gdp_replay(s, live, carry.plane_at<const float>(slot, pos, 0), carry.plane_at<const T>(slot, pos, 1),
                       carry.plane_at<const float>(slot, pos, 2), sk, part, h, h_k, K_d, V_d, n, j0);
        }
        if (live) gdp_store(state, s, K_d, V_d);
    }
}

}  // namespace pie::attn
