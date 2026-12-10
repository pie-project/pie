#include "ssm/state.cuh"
#include "prim/state_rows.cuh"

namespace pie::ssm {

template <typename StateT, bool KLast>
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
    const u32* __restrict__ win)
{
    const int r = blockIdx.x;
    const int h = blockIdx.y;

    if (win != nullptr && r >= static_cast<int>(win[2])) return;
    const int rl = win != nullptr ? r + static_cast<int>(win[3]) : r;

    const int row0 = win != nullptr ? static_cast<int>(win[1]) : 0;
    const int t0 = static_cast<int>(qo_indptr[r]);
    const int T  = static_cast<int>(qo_indptr[r + 1]) - t0;
    if (T <= 0) return;

    const i32* rid = rows.row(rl);
    if (rid[0] < 0) return;
    StateT* state = rows.atom<StateT>(rid, h, (long long)K_d * V_d);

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

        float* out_bh = out + ((long long)(t0 + t + row0) * V_h + h) * V_d;

        for (int i = threadIdx.x; i < K_d; i += blockDim.x) {
            sq[i] = q_h[i];
            sk[i] = k_h[i];
        }
        __syncthreads();

        for (int v_idx = threadIdx.x; v_idx < V_d; v_idx += blockDim.x) {
            float kv_mem = 0.f;
            for (int k_idx = 0; k_idx < K_d; ++k_idx) {
                const long long off =
                    state_offset<KLast>(k_idx, v_idx, K_d, V_d);
                const float s = state_load(state + off) * g_h;
                state_store(state + off, s);
                kv_mem += s * sk[k_idx];
            }

            const float v_t   = v_h[v_idx];
            const float delta = (v_t - kv_mem) * beta_h;

            float out_v = 0.f;
            for (int k_idx = 0; k_idx < K_d; ++k_idx) {
                const long long off =
                    state_offset<KLast>(k_idx, v_idx, K_d, V_d);
                const float s = state_load(state + off) + sk[k_idx] * delta;
                state_store(state + off, s);
                out_v += s * sq[k_idx];
            }
            out_bh[v_idx] = out_v;
        }

        __syncthreads();
    }
}

template <typename StateT, bool KLast>
__device__ __forceinline__ void gdn_chunked_warp_tiled_impl(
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
    const u32* __restrict__ win)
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

    if (win != nullptr && r >= static_cast<int>(win[2])) return;
    const int rl = win != nullptr ? r + static_cast<int>(win[3]) : r;
    const int row0 = win != nullptr ? static_cast<int>(win[1]) : 0;

    const int repeat = V_h / K_h;
    const int qk_h = h / repeat;
    int t0 = static_cast<int>(qo_indptr[r]);
    int T  = static_cast<int>(qo_indptr[r + 1]) - t0;
    // A segment cut at an interior fold boundary starts at its origin, and a
    // replay folds only its accepted prefix, as the FLA scan's.
    if (begin_at != nullptr) {
        int b = begin_at[rl];
        if (b > T) b = T;
        if (b > 0) { t0 += b; T -= b; }
    }
    if (commit_len != nullptr) {
        const int c = commit_len[rl];
        if (c < T) T = c;
    }
    if (T <= 0) return;

    const i32* rid = rows.row(rl);
    if (rid[0] < 0) return;
    StateT* state = rows.atom<StateT>(rid, h, (long long)K_d * V_d);

    float s_vals[MAX_K_PER_LANE];
    int k_vals[MAX_K_PER_LANE];
    int n_k = 0;
    for (int k_idx = lane; k_idx < K_d && n_k < MAX_K_PER_LANE; k_idx += 32) {
        k_vals[n_k] = k_idx;
        s_vals[n_k] = state_load(
            state + state_offset<KLast>(k_idx, v_idx, K_d, V_d));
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

            const long long out_vh = (long long)(t0 + t + row0) * V_h + h;
            out[out_vh * (long long)V_d + v_idx] = out_v;
        }
    }

    if (write_state && row_persists(write_state_mask, rl)) {
        #pragma unroll
        for (int i = 0; i < MAX_K_PER_LANE; ++i) {
            if (i < n_k) {
                state_store(
                    state + state_offset<KLast>(
                        k_vals[i], v_idx, K_d, V_d),
                    s_vals[i]);
            }
        }
    }
}

template <typename StateT, bool KLast>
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
    const u32* __restrict__ win)
{
    gdn_chunked_warp_tiled_impl<StateT, KLast>(
        q_norm_kh, k_norm_kh, v, g_log, beta, rows, qo_indptr, out,
        K_h, V_h, K_d, V_d, write_state, commit_len, write_state_mask, begin_at, win);
}

template <typename StateT, int BV, int BK_MAX, bool FP32_STATE = false, bool EVAL_TAIL = false>
__device__ __forceinline__ void gdn_chunked_fla_impl(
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
    bool fused_decay,
    const int* __restrict__ snap,
    const int* __restrict__ snap_rows,
    const int* __restrict__ snap_slots,
    const u32* __restrict__ win)
{

    const int gqa_repeat = V_h / K_h;

    const int vt = blockIdx.x;
    const int r  = blockIdx.y;
    const int h  = blockIdx.z;
    const int h_k = h / gqa_repeat;
    const int v_idx = vt * BV + threadIdx.x;
    if (v_idx >= V_d) return;

    if (win != nullptr && r >= static_cast<int>(win[2])) return;
    const int rl = win != nullptr ? r + static_cast<int>(win[3]) : r;
    const int row0 = win != nullptr ? static_cast<int>(win[1]) : 0;

    int t0 = static_cast<int>(qo_indptr[r]);
    int T_full = static_cast<int>(qo_indptr[r + 1]) - t0;

    if (begin_at != nullptr) {
        int b = begin_at[rl];
        if (b > T_full) b = T_full;
        if (b > 0) { t0 += b; T_full -= b; }
    }
    int commit_at = T_full;
    if (commit_len != nullptr) {
        const int c = commit_len[rl];
        if (c < commit_at) commit_at = c;
        if (commit_at < 0) commit_at = 0;
    }
    const int T = EVAL_TAIL ? T_full : commit_at;
    if (T <= 0) return;

    const i32* rid = rows.row(rl);
    if (rid[0] < 0) return;
    StateT* state = rows.atom<StateT>(rid, h, (long long)K_d * V_d);

    extern __shared__ float smem[];
    float* sq = smem;
    float* sk = smem + BK_MAX;

    if constexpr (FP32_STATE) {
        float f_state[BK_MAX];
        #pragma unroll
        for (int k = 0; k < BK_MAX; ++k) {
            f_state[k] = (k < K_d) ? state_load(state + (long long)k * V_d + v_idx) : 0.f;
        }
        Snaps sn = snaps_of(snap, rl);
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
            if constexpr (BV <= 32) { __syncwarp(); } else { __syncthreads(); }

            // Match `gdn_step_carried`'s exact 16-lane strided accumulation
            // (`i0 = 0..15`, `m = 0..7`, `k = i0 + 16*m`) and reduction trees:
            // `gdn_rows_sum` (stride 1, 2, 4, 8 on `i0`) for `xk`/`xq`, and
            // `0.5f * warp_sum` (stride 8, 4, 2, 1 on `i0`) for `kq`, plus
            // `gdn_fold_row`'s `g * s + k * delta` update and per-step
            // `state_round<StateT>` between tokens so `T > 1` verify matches
            // consecutive `w=1` `gdn_step_carried` steps bit-for-bit.
            float xk = 0.f;
            float xq = 0.f;
            float kq = 0.f;
            if constexpr (BK_MAX <= 128) {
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
                xk = xk_b[0];
                xq = xq_b[0];
                kq = kq_b[0];
            } else {
                #pragma unroll
                for (int k = 0; k < BK_MAX; ++k) {
                    if (k >= K_d) break;
                    xk += f_state[k] * sk[k];
                    xq += f_state[k] * sq[k];
                    kq += sk[k] * sq[k];
                }
            }
            const float kv_mem = g_h * xk;
            const float v_t = v[bh * V_d + v_idx];
            const float delta = beta_h * (v_t - kv_mem);
            const float out_v = g_h * xq + kq * delta;

            // When `EVAL_TAIL` is active, committed tokens (`t < commit_at`) fold
            // into `state` at `t + 1 == commit_at` and leave `f_state` in FP32 so
            // the first speculative token (`t == commit_at`) sees the exact FP32
            // carried state (`S_{commit_at-1}_bf16 + delta_{commit_at-1}_fp32`)
            // that `gdn_step_carried` (`replay >= 1`) computes. For subsequent
            // speculative tokens (`t >= commit_at` with `t + 1 < T`), rounding
            // `f_state` before the state update matches consecutive `w=1` steps
            // where each step starts from BF16-committed state + 1 FP32 carry.
            const bool round_before_update = EVAL_TAIL && (t >= commit_at) && (t + 1 < T);
            #pragma unroll
            for (int k = 0; k < BK_MAX; ++k) {
                if (k >= K_d) break;
                const float s_base = round_before_update ? state_round<StateT>(f_state[k]) : f_state[k];
                f_state[k] = g_h * s_base + sk[k] * delta;
            }
            out[((long long)(t0 + t + row0) * V_h + h) * V_d + v_idx] = out_v;
            if (t < commit_at && sn.e0 < sn.e1 && snap_rows[sn.e0] == t + 1) {
                if (write_state && row_persists(write_state_mask, rl)) {
                    StateT* sat = rows.atom<StateT>(
                        snap_slots + (long long)sn.e0 * rows.pieces, h, (long long)K_d * V_d);
                    #pragma unroll
                    for (int k = 0; k < BK_MAX; ++k) {
                        if (k >= K_d) break;
                        state_store(sat + (long long)k * V_d + v_idx, f_state[k]);
                    }
                }
                ++sn.e0;
            }
            if constexpr (EVAL_TAIL) {
                if (t + 1 == commit_at && write_state && row_persists(write_state_mask, rl)) {
                    #pragma unroll
                    for (int k = 0; k < BK_MAX; ++k) {
                        if (k >= K_d) break;
                        state_store(state + (long long)k * V_d + v_idx, f_state[k]);
                    }
                }
                if (t + 1 < commit_at) {
                    #pragma unroll
                    for (int k = 0; k < BK_MAX; ++k) {
                        if (k >= K_d) break;
                        f_state[k] = state_round<StateT>(f_state[k]);
                    }
                }
            } else if (t + 1 < T) {
                #pragma unroll
                for (int k = 0; k < BK_MAX; ++k) {
                    if (k >= K_d) break;
                    f_state[k] = state_round<StateT>(f_state[k]);
                }
            }
            if constexpr (BV <= 32) { __syncwarp(); } else { __syncthreads(); }
        }
        if constexpr (!EVAL_TAIL) {
            if (!write_state || !row_persists(write_state_mask, rl)) return;
            #pragma unroll
            for (int k = 0; k < BK_MAX; ++k) {
                if (k >= K_d) break;
                state_store(state + (long long)k * V_d + v_idx, f_state[k]);
            }
        }
        return;
    }

    __nv_bfloat162 bh_state[BK_MAX / 2];
    #pragma unroll
    for (int j = 0; j < BK_MAX / 2; ++j) {
        const int k0 = 2 * j;
        if (k0 >= K_d) break;
        const int k1 = k0 + 1;
        const float s0 = state_load(state + (long long)k0 * V_d + v_idx);
        const float s1 = (k1 < K_d)
            ? state_load(state + (long long)k1 * V_d + v_idx)
            : 0.f;
        bh_state[j] = __floats2bfloat162_rn(s0, s1);
    }

    const bool single_round = fused_decay;
    Snaps sn = snaps_of(snap, rl);

    for (int t = 0; t < T; ++t) {
        const long long bh = (long long)(t0 + t) * V_h + h;
        const float  g_h = __expf(g_log[bh]);
        const float  beta_h = beta[bh];

        const long long bh_qk = (long long)(t0 + t) * K_h + h_k;
        const float* q_h_t = q_norm + bh_qk * K_d;
        const float* k_h_t = k_norm + bh_qk * K_d;
        for (int i = threadIdx.x; i < K_d; i += blockDim.x) {
            sq[i] = q_h_t[i];
            sk[i] = k_h_t[i];
        }
        __syncthreads();

        float kv_mem = 0.f;
        #pragma unroll
        for (int j = 0; j < BK_MAX / 2; ++j) {
            const int k0 = 2 * j;
            if (k0 >= K_d) break;
            const int k1 = k0 + 1;
            float2 s = __bfloat1622float2(bh_state[j]);
            s.x *= g_h;
            if (k1 < K_d) s.y *= g_h;
            if (!single_round) bh_state[j] = __floats2bfloat162_rn(s.x, s.y);
            kv_mem += s.x * sk[k0];
            if (k1 < K_d) kv_mem += s.y * sk[k1];
        }
        const float v_t   = v[bh * V_d + v_idx];
        const float delta = (v_t - kv_mem) * beta_h;

        float out_v = 0.f;
        #pragma unroll
        for (int j = 0; j < BK_MAX / 2; ++j) {
            const int k0 = 2 * j;
            if (k0 >= K_d) break;
            const int k1 = k0 + 1;
            float2 s = __bfloat1622float2(bh_state[j]);
            float sx, sy;
            if (single_round) {
                sx = s.x * g_h + sk[k0] * delta;
                sy = (k1 < K_d) ? (s.y * g_h + sk[k1] * delta) : s.y;
            } else {

                sx = s.x + sk[k0] * delta;
                sy = (k1 < K_d) ? (s.y + sk[k1] * delta) : s.y;
            }
            bh_state[j] = __floats2bfloat162_rn(sx, sy);
            out_v += sx * sq[k0];
            if (k1 < K_d) out_v += sy * sq[k1];
        }

        out[((long long)(t0 + t + row0) * V_h + h) * V_d + v_idx] = out_v;
        // A snapshot lands the state the walk carries, as a pass cut there
        // stores it.
        if (sn.e0 < sn.e1 && snap_rows[sn.e0] == t + 1) {
            if (write_state && row_persists(write_state_mask, rl)) {
                StateT* sat = rows.atom<StateT>(
                    snap_slots + (long long)sn.e0 * rows.pieces, h, (long long)K_d * V_d);
                #pragma unroll
                for (int j = 0; j < BK_MAX / 2; ++j) {
                    const int k0 = 2 * j;
                    if (k0 >= K_d) break;
                    const int k1 = k0 + 1;
                    const float2 sv = __bfloat1622float2(bh_state[j]);
                    state_store(sat + (long long)k0 * V_d + v_idx, sv.x);
                    if (k1 < K_d) state_store(sat + (long long)k1 * V_d + v_idx, sv.y);
                }
            }
            ++sn.e0;
        }
        __syncthreads();
    }

    if (!write_state || !row_persists(write_state_mask, rl)) return;
    #pragma unroll
    for (int j = 0; j < BK_MAX / 2; ++j) {
        const int k0 = 2 * j;
        if (k0 >= K_d) break;
        const int k1 = k0 + 1;
        const float2 s = __bfloat1622float2(bh_state[j]);
        state_store(state + (long long)k0 * V_d + v_idx, s.x);
        if (k1 < K_d) state_store(state + (long long)k1 * V_d + v_idx, s.y);
    }
}

template <typename StateT, int BV, int BK_MAX, bool FP32_STATE = false, bool EVAL_TAIL = false>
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
    bool fused_decay,
    const int* __restrict__ snap,
    const int* __restrict__ snap_rows,
    const int* __restrict__ snap_slots,
    const u32* __restrict__ win)
{
    gdn_chunked_fla_impl<StateT, BV, BK_MAX, FP32_STATE, EVAL_TAIL>(
        q_norm, k_norm, v, g_log, beta, rows, qo_indptr, out,
        K_h, V_h, K_d, V_d, write_state, commit_len, write_state_mask, begin_at,
        fused_decay, snap, snap_rows, snap_slots, win);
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
    const ::pie::u32* __restrict__ win)
{
    const float* q_norm = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_q));
    const float* k_norm = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_k));
    const float* v = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_v));
    const float* g_log = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_g));
    const float* beta = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_b));
    float* dst = off_wide_out >= 0
        ? reinterpret_cast<float*>(const_cast<unsigned char*>(scratch) + static_cast<long long>(off_wide_out))
        : out;
    ::pie::ssm::gdn_chunked_warp_tiled_impl<::pie::ssm::state_bf16, false>(
        q_norm, k_norm, v, g_log, beta, rows, qo_indptr, dst,
        K_h, V_h, K_d, V_d, write_state != 0, nullptr, nullptr, nullptr, win);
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
    int fused_decay,
    const ::pie::u32* __restrict__ win)
{
    const float* q_norm = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_q));
    const float* k_norm = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_k));
    const float* v = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_v));
    const float* g_log = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_g));
    const float* beta = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_b));
    float* dst = off_wide_out >= 0
        ? reinterpret_cast<float*>(const_cast<unsigned char*>(scratch) + static_cast<long long>(off_wide_out))
        : out;
    ::pie::ssm::gdn_chunked_fla_impl<::pie::ssm::state_bf16, 128, 128>(
        q_norm, k_norm, v, g_log, beta, rows, qo_indptr, dst,
        K_h, V_h, K_d, V_d, write_state != 0, nullptr, nullptr, nullptr,
        fused_decay != 0, nullptr, nullptr, nullptr, win);
}
