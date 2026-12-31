#include "ssm/state.cuh"
#include "prim/state_rows.cuh"
#include "window.cuh"

namespace pie::ssm {

__device__ __forceinline__ void gdn_chunked_rows(
    Live live, const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    const float* __restrict__ v, const float* __restrict__ g_log, const float* __restrict__ beta,
    StateRows rows, const u32* __restrict__ qo_indptr, float* __restrict__ out, int V_h, int K_d,
    int V_d) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;

    if (live.past_lane(r)) return;

    const int t0 = static_cast<int>(qo_indptr[r]);
    const int T  = static_cast<int>(qo_indptr[r + 1]) - t0;
    if (T <= 0) return;

    const i32* rid = rows.row(r);
    if (rid[0] < 0) return;
    float* state = rows.atom<float>(rid, h, (long long)K_d * V_d);

    extern __shared__ float smem[];
    float* sq = smem;
    float* sk = smem + K_d;

    for (int t = 0; t < T; ++t) {
        const long long bh = (long long)(t0 + t) * V_h + h;
        const float* q_h = q_norm + bh * K_d;
        const float* k_h = k_norm + bh * K_d;
        const float* v_h = v      + bh * V_d;
        const float  g_h = __expf(g_log[bh]);
        const float  beta_h = beta[bh];

        float* out_bh = out + ((long long)(t0 + t) * V_h + h) * V_d;

        for (int i = threadIdx.x; i < K_d; i += blockDim.x) {
            sq[i] = q_h[i];
            sk[i] = k_h[i];
        }
        __syncthreads();

        for (int v_idx = threadIdx.x; v_idx < V_d; v_idx += blockDim.x) {
            float kv_mem = 0.f;
            for (int k_idx = 0; k_idx < K_d; ++k_idx) {
                const long long off = (long long)k_idx * V_d + v_idx;
                const float s = state[off] * g_h;
                state[off] = s;
                kv_mem += s * sk[k_idx];
            }

            const float v_t   = v_h[v_idx];
            const float delta = (v_t - kv_mem) * beta_h;

            float out_v = 0.f;
            for (int k_idx = 0; k_idx < K_d; ++k_idx) {
                const long long off = (long long)k_idx * V_d + v_idx;
                const float s = state[off] + sk[k_idx] * delta;
                state[off] = s;
                out_v += s * sq[k_idx];
            }
            out_bh[v_idx] = out_v;
        }

        __syncthreads();
    }
}

__global__ void gdn_chunked(
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ v,
    const float* __restrict__ g_log,
    const float* __restrict__ beta,
    StateRows rows,
    const u32* __restrict__ qo_indptr,
    float*       __restrict__ out,
    int V_h, int K_d, int V_d,
    FireWindow win) {
    windowed<&gdn_chunked_rows>(
        win, q_norm, k_norm, v, g_log, beta, rows, qo_indptr, by_rows(out, V_h * V_d), V_h, K_d, V_d);
}

__device__ __forceinline__ void gdn_chunked_warp_tiled_impl(
    Live live,
    const float* __restrict__ q_norm_kh,
    const float* __restrict__ k_norm_kh,
    const float* __restrict__ v,
    const float* __restrict__ g_log,
    const float* __restrict__ beta,
    StateRows rows,
    const u32* __restrict__ qo_indptr,
    float*       __restrict__ out,
    int K_h, int V_h, int K_d, int V_d,
    bool write_state,
    const int* __restrict__ commit_len,
    const u8* __restrict__ write_state_mask,
    const int* __restrict__ begin_at)
{
    constexpr int WARPS = 4;
    constexpr int MAX_K_PER_LANE = 8;
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int v_tile = blockIdx.z * WARPS;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v_idx = v_tile + warp;
    if (warp >= WARPS || v_idx >= V_d) return;

    if (live.past_lane(r)) return;

    const int repeat = V_h / K_h;
    const int qk_h = h / repeat;
    int t0 = static_cast<int>(qo_indptr[r]);
    int T  = static_cast<int>(qo_indptr[r + 1]) - t0;
    // A segment cut at an interior fold boundary starts at its origin, and a
    // replay folds only its accepted prefix, as the FLA scan's.
    if (begin_at != nullptr) {
        int b = begin_at[r];
        if (b > T) b = T;
        if (b > 0) { t0 += b; T -= b; }
    }
    if (commit_len != nullptr) {
        const int c = commit_len[r];
        if (c < T) T = c;
    }
    if (T <= 0) return;

    const i32* rid = rows.row(r);
    if (rid[0] < 0) return;
    float* state = rows.atom<float>(rid, h, (long long)K_d * V_d);

    float s_vals[MAX_K_PER_LANE];
    int k_vals[MAX_K_PER_LANE];
    int n_k = 0;
    for (int k_idx = lane; k_idx < K_d && n_k < MAX_K_PER_LANE; k_idx += 32) {
        k_vals[n_k] = k_idx;
        s_vals[n_k] = state[(long long)k_idx * V_d + v_idx];
        ++n_k;
    }

    for (int t = 0; t < T; ++t) {
        const long long qk_bh = ((long long)(t0 + t) * K_h + qk_h);
        const long long vh = (long long)(t0 + t) * V_h + h;
        const float* q_h = q_norm_kh + qk_bh * K_d;
        const float* k_h = k_norm_kh + qk_bh * K_d;
        const float* v_h = v + vh * V_d;
        const float g_h = __expf(g_log[vh]);
        const float beta_h = beta[vh];

        float kv_part = 0.f;
        #pragma unroll
        for (int i = 0; i < MAX_K_PER_LANE; ++i) {
            if (i < n_k) {
                const int k_idx = k_vals[i];
                const float s = s_vals[i] * g_h;
                s_vals[i] = s;
                kv_part += s * k_h[k_idx];
            }
        }
        const float kv_mem = warp_sum(kv_part);
        const float delta = (v_h[v_idx] - kv_mem) * beta_h;

        float out_part = 0.f;
        #pragma unroll
        for (int i = 0; i < MAX_K_PER_LANE; ++i) {
            if (i < n_k) {
                const int k_idx = k_vals[i];
                const float s = s_vals[i] + k_h[k_idx] * delta;
                s_vals[i] = s;
                out_part += s * q_h[k_idx];
            }
        }
        const float out_v = warp_sum(out_part);
        if (lane == 0) {
            const long long out_vh = (long long)(t0 + t) * V_h + h;
            out[out_vh * (long long)V_d + v_idx] = out_v;
        }
    }

    if (write_state && row_persists(write_state_mask, r)) {
        #pragma unroll
        for (int i = 0; i < MAX_K_PER_LANE; ++i) {
            if (i < n_k) {
                state[(long long)k_vals[i] * V_d + v_idx] = s_vals[i];
            }
        }
    }
}

__global__ void gdn_chunked_warp_tiled(
    const float* __restrict__ q_norm_kh,
    const float* __restrict__ k_norm_kh,
    const float* __restrict__ v,
    const float* __restrict__ g_log,
    const float* __restrict__ beta,
    StateRows rows,
    const u32* __restrict__ qo_indptr,
    float*       __restrict__ out,
    int K_h, int V_h, int K_d, int V_d,
    bool write_state,
    const int* __restrict__ commit_len,
    const u8* __restrict__ write_state_mask,
    const int* __restrict__ begin_at,
    FireWindow win)
{
    windowed<&gdn_chunked_warp_tiled_impl>(
        win, q_norm_kh, k_norm_kh, v, g_log, beta, rows, qo_indptr, by_rows(out, V_h * V_d), K_h,
        V_h, K_d, V_d, write_state, by_lanes(commit_len), by_lanes(write_state_mask),
        by_lanes(begin_at));
}

// Each request's rows in order, a warp 32 value columns of a head with its
// state held whole in registers. `EVAL_TAIL` walks on past the lane's commit
// (where the state stores), so the rows after it read the state as carried.
constexpr int GDN_SCAN_BV = 32;
constexpr int GDN_SCAN_BK = 128;

template <bool EVAL_TAIL>
__device__ __forceinline__ void gdn_chunked_fla_impl(
    Live live,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ v,
    const float* __restrict__ g_log,
    const float* __restrict__ beta,
    StateRows rows,
    const u32* __restrict__ qo_indptr,
    float*       __restrict__ out,
    int K_h, int V_h, int K_d, int V_d,
    bool write_state,
    const int* __restrict__ commit_len,
    const u8* __restrict__ write_state_mask,
    const int* __restrict__ begin_at,
    const int* __restrict__ snap,
    const int* __restrict__ snap_rows,
    const int* __restrict__ snap_slots)
{
    constexpr int BV = GDN_SCAN_BV;
    constexpr int BK_MAX = GDN_SCAN_BK;
    const int gqa_repeat = V_h / K_h;

    const int vt = blockIdx.x;
    const int r  = blockIdx.y;
    const int h  = blockIdx.z;
    const int h_k = h / gqa_repeat;
    const int v_idx = vt * BV + threadIdx.x;
    if (v_idx >= V_d) return;

    if (live.past_lane(r)) return;

    int t0 = static_cast<int>(qo_indptr[r]);
    int T_full = static_cast<int>(qo_indptr[r + 1]) - t0;

    if (begin_at != nullptr) {
        int b = begin_at[r];
        if (b > T_full) b = T_full;
        if (b > 0) { t0 += b; T_full -= b; }
    }
    int commit_at = T_full;
    if (commit_len != nullptr) {
        const int c = commit_len[r];
        if (c < commit_at) commit_at = c;
        if (commit_at < 0) commit_at = 0;
    }
    const int T = EVAL_TAIL ? T_full : commit_at;
    if (T <= 0) return;

    const i32* rid = rows.row(r);
    if (rid[0] < 0) return;
    float* state = rows.atom<float>(rid, h, (long long)K_d * V_d);

    extern __shared__ float smem[];
    float* sq = smem;
    float* sk = smem + BK_MAX;

    float f_state[BK_MAX];
    #pragma unroll
    for (int k = 0; k < BK_MAX; ++k) {
        f_state[k] = (k < K_d) ? state[(long long)k * V_d + v_idx] : 0.f;
    }
    Snaps sn = snaps_of(snap, r);
    for (int t = 0; t < T; ++t) {
        const long long bh = (long long)(t0 + t) * V_h + h;
        const float g_h = __expf(g_log[bh]);
        const float beta_h = beta[bh];

        const long long bh_qk = (long long)(t0 + t) * K_h + h_k;
        const float* q_h_t = q_norm + bh_qk * K_d;
        const float* k_h_t = k_norm + bh_qk * K_d;
        for (int i = threadIdx.x; i < K_d; i += blockDim.x) {
            sq[i] = q_h_t[i];
            sk[i] = k_h_t[i];
        }
        __syncwarp();

        // Match `gdn_step_carried`'s exact 16-lane strided accumulation
        // (`i0 = 0..15`, `m = 0..7`, `k = i0 + 16*m`) and reduction trees:
        // `gdn_rows_sum` (stride 1, 2, 4, 8 on `i0`) for `xk`/`xq`, and
        // `0.5f * warp_sum` (stride 8, 4, 2, 1 on `i0`) for `kq`, plus
        // `gdn_fold_row`'s `g * s + k * delta` update, so a verify of several
        // rows answers as consecutive `gdn_step_carried` steps do.
        float xk_b[16];
        float xq_b[16];
        float kq_b[16];
        #pragma unroll
        for (int i0 = 0; i0 < 16; ++i0) {
            float a = 0.f, b = 0.f, c = 0.f;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int k = i0 + 16 * m;
                if (k < K_d) {
                    a += f_state[k] * sk[k];
                    b += f_state[k] * sq[k];
                    c += sk[k] * sq[k];
                }
            }
            xk_b[i0] = a;
            xq_b[i0] = b;
            kq_b[i0] = c;
        }
        #pragma unroll
        for (int s = 1; s < 16; s <<= 1) {
            #pragma unroll
            for (int i = 0; i < 16; i += 2 * s) {
                xk_b[i] += xk_b[i + s];
                xq_b[i] += xq_b[i + s];
            }
        }
        #pragma unroll
        for (int s = 8; s >= 1; s >>= 1) {
            #pragma unroll
            for (int i = 0; i < s; ++i) {
                kq_b[i] += kq_b[i + s];
            }
        }
        const float xk = xk_b[0];
        const float xq = xq_b[0];
        const float kq = kq_b[0];
        const float kv_mem = g_h * xk;
        const float v_t = v[bh * V_d + v_idx];
        const float delta = beta_h * (v_t - kv_mem);
        const float out_v = g_h * xq + kq * delta;

        #pragma unroll
        for (int k = 0; k < BK_MAX; ++k) {
            if (k >= K_d) break;
            f_state[k] = g_h * f_state[k] + sk[k] * delta;
        }
        out[((long long)(t0 + t) * V_h + h) * V_d + v_idx] = out_v;
        if (t < commit_at && sn.e0 < sn.e1 && snap_rows[sn.e0] == t + 1) {
            if (write_state && row_persists(write_state_mask, r)) {
                float* sat = rows.atom<float>(
                    snap_slots + (long long)sn.e0 * rows.pieces, h, (long long)K_d * V_d);
                #pragma unroll
                for (int k = 0; k < BK_MAX; ++k) {
                    if (k >= K_d) break;
                    sat[(long long)k * V_d + v_idx] = f_state[k];
                }
            }
            ++sn.e0;
        }
        // `EVAL_TAIL` walks on past the commit, where the state stores.
        if constexpr (EVAL_TAIL) {
            if (t + 1 == commit_at && write_state && row_persists(write_state_mask, r)) {
                #pragma unroll
                for (int k = 0; k < BK_MAX; ++k) {
                    if (k >= K_d) break;
                    state[(long long)k * V_d + v_idx] = f_state[k];
                }
            }
        }
        __syncwarp();
    }
    if constexpr (!EVAL_TAIL) {
        if (!write_state || !row_persists(write_state_mask, r)) return;
        #pragma unroll
        for (int k = 0; k < BK_MAX; ++k) {
            if (k >= K_d) break;
            state[(long long)k * V_d + v_idx] = f_state[k];
        }
    }
}

template <bool EVAL_TAIL>
__global__ void gdn_chunked_fla(
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ v,
    const float* __restrict__ g_log,
    const float* __restrict__ beta,
    StateRows rows,
    const u32* __restrict__ qo_indptr,
    float*       __restrict__ out,
    int K_h, int V_h, int K_d, int V_d,
    bool write_state,
    const int* __restrict__ commit_len,
    const u8* __restrict__ write_state_mask,
    const int* __restrict__ begin_at,
    const int* __restrict__ snap,
    const int* __restrict__ snap_rows,
    const int* __restrict__ snap_slots,
    FireWindow win)
{
    windowed<&gdn_chunked_fla_impl<EVAL_TAIL>>(
        win, q_norm, k_norm, v, g_log, beta, rows, qo_indptr, by_rows(out, V_h * V_d), K_h, V_h,
        K_d, V_d, write_state, by_lanes(commit_len), by_lanes(write_state_mask), by_lanes(begin_at),
        by_lanes(snap), snap_rows, snap_slots);
}

}

extern "C" __global__ void pie_gdn_chunked_warp_tiled(
    const unsigned char* __restrict__ scratch,
    int off_q, int off_k, int off_v, int off_g, int off_b,
    ::pie::StateRows rows,
    const ::pie::u32* __restrict__ qo_indptr,
    float* __restrict__ out,
    int off_wide_out,
    int K_h, int V_h, int K_d, int V_d,
    int write_state,
    ::pie::FireWindow win)
{
    const float* q_norm = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_q));
    const float* k_norm = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_k));
    const float* v = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_v));
    const float* g_log = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_g));
    const float* beta = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_b));
    float* dst = off_wide_out >= 0
        ? reinterpret_cast<float*>(const_cast<unsigned char*>(scratch) + static_cast<long long>(off_wide_out))
        : out;
    ::pie::windowed<&::pie::ssm::gdn_chunked_warp_tiled_impl>(
        win, q_norm, k_norm, v, g_log, beta, rows, qo_indptr, ::pie::by_rows(dst, V_h * V_d), K_h,
        V_h, K_d, V_d, write_state != 0, nullptr, nullptr, nullptr);
}

extern "C" __global__ void pie_gdn_chunked_fla(
    const unsigned char* __restrict__ scratch,
    int off_q, int off_k, int off_v, int off_g, int off_b,
    ::pie::StateRows rows,
    const ::pie::u32* __restrict__ qo_indptr,
    float* __restrict__ out,
    int off_wide_out,
    int K_h, int V_h, int K_d, int V_d,
    int write_state,
    ::pie::FireWindow win)
{
    const float* q_norm = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_q));
    const float* k_norm = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_k));
    const float* v = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_v));
    const float* g_log = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_g));
    const float* beta = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_b));
    float* dst = off_wide_out >= 0
        ? reinterpret_cast<float*>(const_cast<unsigned char*>(scratch) + static_cast<long long>(off_wide_out))
        : out;
    ::pie::windowed<&::pie::ssm::gdn_chunked_fla_impl<false>>(
        win, q_norm, k_norm, v, g_log, beta, rows, qo_indptr, ::pie::by_rows(dst, V_h * V_d), K_h,
        V_h, K_d, V_d, write_state != 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
}
