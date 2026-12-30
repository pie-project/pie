#include "prim/device.cuh"
#include "elemwise/hc.cuh"
#include "elemwise/row.cuh"
#include "linear/act_quant.cuh"
#include "window.cuh"

namespace pie::elemwise {

template <class T, int BLOCK = 256>
__device__ __forceinline__ void hc_gates_rows(Live live, const float* __restrict__ mixes,
                                              const float* __restrict__ scale,
                                              const float* __restrict__ base,
                                              const T* __restrict__ residual,
                                              float* __restrict__ post_mix,
                                              float* __restrict__ comb_mix,
                                              T* __restrict__ layer_input, int M, int H,
                                              float hc_eps, float hc_post_alpha, int sinkhorn_iters,
                                              bool combined)
{
    const int n = blockIdx.x;

    if (live.past<int>(n)) return;

    const int tid = threadIdx.x;

    // Without a combine (the independent form) the row is the pre and post
    // logits alone, the post gate carries the eps the pre gate does, and the
    // combine is the identity.
    const int mix_hc = combined ? M * 2 + M * M : M * 2;
    const float* row = mixes + static_cast<long long>(n) * mix_hc;

    __shared__ float pre[MAX_HC_MULT];
    __shared__ float post[MAX_HC_MULT];
    __shared__ float comb[MAX_HC_MULT * MAX_HC_MULT];

    if (tid < M) {
        const float logit = row[tid] * scale[0] + base[tid];
        pre[tid] = 1.f / (1.f + expf(-logit)) + hc_eps;
    }
    if (tid < M) {
        const float logit = row[M + tid] * scale[1] + base[M + tid];
        post[tid] = 1.f / (1.f + expf(-logit)) * hc_post_alpha + (combined ? 0.f : hc_eps);
        post_mix[static_cast<long long>(n) * M + tid] = post[tid];
    }
    __syncthreads();

    if (!combined) {
        if (tid < M * M) {
            comb_mix[static_cast<long long>(n) * M * M + tid] =
                (tid / M == tid % M) ? 1.f : 0.f;
        }
        const T* res_n = residual + static_cast<long long>(n) * M * H;
        T* out = layer_input + static_cast<long long>(n) * H;
        for (int h = tid; h < H; h += blockDim.x) {
            float acc = 0.f;
            for (int i = 0; i < M; ++i) {
                acc += pre[i] * Elem<T>::to_f32(res_n[i * H + h]);
            }
            out[h] = Elem<T>::from_f32(acc);
        }
        return;
    }

    if (tid < M * M) {
        const float logit = row[2 * M + tid] * scale[2] + base[2 * M + tid];
        comb[tid] = logit;
    }
    __syncthreads();

    if (tid < M) {
        float max_v = -flt_max();
        for (int j = 0; j < M; ++j)
            max_v = fmaxf(max_v, comb[tid * M + j]);
        float sum = 0.f;
        for (int j = 0; j < M; ++j) {
            comb[tid * M + j] = expf(comb[tid * M + j] - max_v);
            sum += comb[tid * M + j];
        }
        for (int j = 0; j < M; ++j)
            comb[tid * M + j] = comb[tid * M + j] / sum + hc_eps;
    }
    __syncthreads();

    if (tid < M) {
        float col_sum = 0.f;
        for (int i = 0; i < M; ++i) col_sum += comb[i * M + tid];
        col_sum += hc_eps;
        for (int i = 0; i < M; ++i)
            comb[i * M + tid] = comb[i * M + tid] / col_sum;
    }
    __syncthreads();

    for (int iter = 0; iter < sinkhorn_iters - 1; ++iter) {
        if (tid < M) {
            float row_sum = 0.f;
            for (int j = 0; j < M; ++j) row_sum += comb[tid * M + j];
            row_sum += hc_eps;
            for (int j = 0; j < M; ++j)
                comb[tid * M + j] = comb[tid * M + j] / row_sum;
        }
        __syncthreads();

        if (tid < M) {
            float col_sum = 0.f;
            for (int i = 0; i < M; ++i) col_sum += comb[i * M + tid];
            col_sum += hc_eps;
            for (int i = 0; i < M; ++i)
                comb[i * M + tid] = comb[i * M + tid] / col_sum;
        }
        __syncthreads();
    }

    if (tid < M * M) {
        comb_mix[static_cast<long long>(n) * M * M + tid] = comb[tid];
    }
    __syncthreads();

    const T* res_n = residual + static_cast<long long>(n) * M * H;
    T* out = layer_input + static_cast<long long>(n) * H;

    for (int h = tid; h < H; h += blockDim.x) {
        float acc = 0.f;
        for (int i = 0; i < M; ++i) {
            acc += pre[i] * Elem<T>::to_f32(res_n[i * H + h]);
        }
        out[h] = Elem<T>::from_f32(acc);
    }
}

template <class T, int BLOCK = 256>
__global__ void hc_gates(const float* __restrict__ mixes, const float* __restrict__ scale,
                         const float* __restrict__ base, const T* __restrict__ residual,
                         float* __restrict__ post_mix, float* __restrict__ comb_mix,
                         T* __restrict__ layer_input, int M, int H, float hc_eps,
                         float hc_post_alpha, int sinkhorn_iters, bool combined, FireWindow win)
{
    windowed<&hc_gates_rows<T, BLOCK>>(win, by_rows(mixes, combined ? M * (M + 2) : 2 * M), scale,
                                       base,
                                       by_rows(residual, M * H),
                                       by_rows(post_mix, M), by_rows(comb_mix, M * M),
                                       by_rows(layer_input, H), M, H, hc_eps, hc_post_alpha,
                                       sinkhorn_iters, combined);
}

// The pre-mixed row eight columns a thread, 16 bytes at a time: runs
// `[v, v1)` stepping `BLOCK`, each the `pre`-weighted sum of the `M` streams.
template <class T, int BLOCK>
__device__ __forceinline__ void hc_premix8(const uint4* __restrict__ r4, uint4* __restrict__ o4,
                                           const float* pre, int M, int runs, int v, int v1) {
    for (; v < v1; v += BLOCK) {
        float acc[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = 0.f;
        for (int k = 0; k < M; ++k) {
            const uint4 rw = r4[k * runs + v];
            const T* r8 = reinterpret_cast<const T*>(&rw);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] += pre[k] * Elem<T>::to_f32(r8[e]);
        }
        uint4 ow;
        T* o8 = reinterpret_cast<T*>(&ow);
#pragma unroll
        for (int e = 0; e < 8; ++e) o8[e] = Elem<T>::from_f32(acc[e]);
        o4[v] = ow;
    }
}

// `hc_gates`' combined form with the Sinkhorn walk in one warp (an entry a
// lane, `M * M <= 32`, sums by shuffles in the shared walk's order) and the
// row's `H` over `gridDim.y` blocks; block `y == 0` lands the post and
// combine mixes.
template <class T, int BLOCK = 256>
__device__ __forceinline__ void hc_gates_warp_rows(Live live, const float* __restrict__ mixes,
                                                   const float* __restrict__ scale,
                                                   const float* __restrict__ base,
                                                   const T* __restrict__ residual,
                                                   float* __restrict__ post_mix,
                                                   float* __restrict__ comb_mix,
                                                   T* __restrict__ layer_input, int M, int H,
                                                   float hc_eps, float hc_post_alpha,
                                                   int sinkhorn_iters)
{
    const int n = blockIdx.x;
    if (live.past<int>(n)) return;
    const int tid = threadIdx.x;
    const int mix_hc = M * 2 + M * M;
    const float* row = mixes + static_cast<long long>(n) * mix_hc;
    const bool lands = blockIdx.y == 0;

    __shared__ float pre[MAX_HC_MULT];
    if (tid < 32) {
        if (tid < M) {
            const float logit = row[tid] * scale[0] + base[tid];
            pre[tid] = 1.f / (1.f + expf(-logit)) + hc_eps;
            const float pl = row[M + tid] * scale[1] + base[M + tid];
            if (lands)
                post_mix[static_cast<long long>(n) * M + tid] =
                    1.f / (1.f + expf(-pl)) * hc_post_alpha;
        }
        // The combine: lane `i * M + j` holds entry (i, j).
        const int MM = M * M;
        float c = tid < MM ? row[2 * M + tid] * scale[2] + base[2 * M + tid] : 0.f;
        c = hc_sinkhorn(c, tid, M, hc_eps, sinkhorn_iters);
        if (lands && tid < MM)
            comb_mix[static_cast<long long>(n) * MM + tid] = c;
    }
    __syncthreads();

    const T* res_n = residual + static_cast<long long>(n) * M * H;
    T* out = layer_input + static_cast<long long>(n) * H;
    const int per = (H + gridDim.y - 1) / gridDim.y;
    const int h0 = blockIdx.y * per;
    const int h1 = min(h0 + per, H);
    for (int h = h0 + tid; h < h1; h += BLOCK) {
        float acc = 0.f;
        for (int k = 0; k < M; ++k) acc += pre[k] * Elem<T>::to_f32(res_n[k * H + h]);
        out[h] = Elem<T>::from_f32(acc);
    }
}

template <class T, int BLOCK = 256>
__global__ void __launch_bounds__(BLOCK) hc_gates_warp(const float* __restrict__ mixes, const float* __restrict__ scale,
                              const float* __restrict__ base, const T* __restrict__ residual,
                              float* __restrict__ post_mix, float* __restrict__ comb_mix,
                              T* __restrict__ layer_input, int M, int H, float hc_eps,
                              float hc_post_alpha, int sinkhorn_iters, FireWindow win)
{
    windowed<&hc_gates_warp_rows<T, BLOCK>>(win, by_rows(mixes, M * (M + 2)), scale, base,
                                            by_rows(residual, M * H),
                                            by_rows(post_mix, M), by_rows(comb_mix, M * M),
                                            by_rows(layer_input, H), M, H, hc_eps, hc_post_alpha,
                                            sinkhorn_iters);
}

// `hc_gates_warp` with its halves on blocks of their own: blocks
// `y < gridDim.y - 1` land the pre-mix eight columns a thread, the last
// walks the Sinkhorn. Every value is `hc_gates_warp`'s.
template <class T, int BLOCK = 256>
__device__ __forceinline__ void hc_gates_split_rows(Live live, const float* __restrict__ mixes,
                                                    const float* __restrict__ scale,
                                                    const float* __restrict__ base,
                                                    const T* __restrict__ residual,
                                                    float* __restrict__ post_mix,
                                                    float* __restrict__ comb_mix,
                                                    T* __restrict__ layer_input, int M, int H,
                                                    float hc_eps, float hc_post_alpha,
                                                    int sinkhorn_iters)
{
    const int n = blockIdx.x;
    if (live.past<int>(n)) return;
    const int tid = threadIdx.x;
    const int mix_hc = M * 2 + M * M;
    const float* row = mixes + static_cast<long long>(n) * mix_hc;

    if (blockIdx.y == gridDim.y - 1) {
        if (tid >= 32) return;
        if (tid < M) {
            const float pl = row[M + tid] * scale[1] + base[M + tid];
            post_mix[static_cast<long long>(n) * M + tid] =
                1.f / (1.f + expf(-pl)) * hc_post_alpha;
        }
        const int MM = M * M;
        float c = tid < MM ? row[2 * M + tid] * scale[2] + base[2 * M + tid] : 0.f;
        c = hc_sinkhorn(c, tid, M, hc_eps, sinkhorn_iters);
        if (tid < MM) comb_mix[static_cast<long long>(n) * MM + tid] = c;
        return;
    }

    __shared__ float pre[MAX_HC_MULT];
    if (tid < M) {
        const float logit = row[tid] * scale[0] + base[tid];
        pre[tid] = 1.f / (1.f + expf(-logit)) + hc_eps;
    }
    __syncthreads();
    const T* res_n = residual + static_cast<long long>(n) * M * H;
    T* out = layer_input + static_cast<long long>(n) * H;
    const int runs = H / 8;
    const int spread = gridDim.y - 1;
    const int per = (runs + spread - 1) / spread;
    const int v0 = blockIdx.y * per;
    const int v1 = min(v0 + per, runs);
    const uint4* r4 = reinterpret_cast<const uint4*>(res_n);
    uint4* o4 = reinterpret_cast<uint4*>(out);
    hc_premix8<T, BLOCK>(r4, o4, pre, M, runs, v0 + tid, v1);
}

template <class T, int BLOCK = 256>
__global__ void __launch_bounds__(BLOCK) hc_gates_split(const float* __restrict__ mixes, const float* __restrict__ scale,
                               const float* __restrict__ base, const T* __restrict__ residual,
                               float* __restrict__ post_mix, float* __restrict__ comb_mix,
                               T* __restrict__ layer_input, int M, int H, float hc_eps,
                               float hc_post_alpha, int sinkhorn_iters, FireWindow win)
{
    windowed<&hc_gates_split_rows<T, BLOCK>>(win, by_rows(mixes, M * (M + 2)), scale, base,
                                             by_rows(residual, M * H),
                                             by_rows(post_mix, M), by_rows(comb_mix, M * M),
                                             by_rows(layer_input, H), M, H, hc_eps, hc_post_alpha,
                                             sinkhorn_iters);
}

// The combined gates and the RMS norm over the pre-mixed row in one launch:
// blocks `y == 1` walk the Sinkhorn as `hc_gates_split` does; blocks
// `y == 0` pre-mix the row (`PER` columns a thread, rounded as the gates
// land it) and norm it as `rmsnorm` does. Every value is the pair's.
template <class T, int PER, bool PARTIAL, int THREADS = 256, bool EMIT = false>
__global__ void __launch_bounds__(THREADS) hc_gates_norm(
    const float* __restrict__ mixes,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    const T* __restrict__ residual,
    float* __restrict__ post_mix,
    float* __restrict__ comb_mix,
    const T* __restrict__ weight,
    T* __restrict__ y,
    int M,
    float hc_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    float norm_eps,
    int slices,
    int fan_in,
    float mix_eps,
    u8* __restrict__ codes,
    u8* __restrict__ atoms,
    const u32* __restrict__ win)
{
    // A programmatic dependent (`kernel.pdl`) touches nothing until its
    // producer is done; its own dependents may launch from here.
    pdl_wait();
    pdl_launch();
    constexpr int BLOCK = 256;
    constexpr int H = PER * BLOCK;
    static_assert(H % THREADS == 0, "whole columns a thread");
    const int n = blockIdx.x;
    if (win != nullptr && n >= static_cast<int>(win[0])) return;
    const int plane_row = win != nullptr ? n + static_cast<int>(win[1]) : n;
    const int tid = threadIdx.x;
    const int mix_hc = M * 2 + M * M;
    // Every load the fold does not feed is issued before it: at a decode they
    // come cold from memory.
    constexpr int COLS = H / THREADS;
    const int MM = M * M;
    float gate_s = 0.f, gate_b = 0.f, comb_s = 0.f, comb_b = 0.f;
    float wv[COLS];
    // The first four streams' columns are held; any past them are read late.
    constexpr int HELD = 4;
    float rv[COLS][HELD];
    if (blockIdx.y == 1) {
        if (tid < M) {
            gate_s = scale[1];
            gate_b = base[M + tid];
        }
        if (tid < MM) {
            comb_s = scale[2];
            comb_b = base[2 * M + tid];
        }
    } else {
        if (tid < M) {
            gate_s = scale[0];
            gate_b = base[tid];
        }
        const T* res_n = residual + static_cast<long long>(plane_row) * M * H;
#pragma unroll
        for (int p = 0; p < COLS; ++p) {
            const int h = tid + p * THREADS;
            wv[p] = Elem<T>::to_f32(weight[h]);
#pragma unroll
            for (int k = 0; k < HELD; ++k)
                rv[p][k] = k < M ? Elem<T>::to_f32(res_n[k * H + h]) : 0.f;
        }
    }
    // Under `PARTIAL` the row's mixes are the projection's slices
    // (`mixes[slice][row][mix_hc + 1]`, the dots then the sum of squares),
    // summed as `hc_prenorm_project_fold` sums them: a warp a mix, its lanes
    // over the slices, the dots scaled by the norm.
    __shared__ float folded[2 * MAX_HC_MULT + MAX_HC_MULT * MAX_HC_MULT + 1];
    const float* row = mixes + static_cast<long long>(plane_row) * mix_hc;
    if constexpr (PARTIAL) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int w = mix_hc + 1;
        // A warp a slice group (slices `g`, `g + 32`, ...), its lanes the run's
        // adjacent values; the groups' sums then fold in a column warp's order.
        if (THREADS == 1024 && w <= 32) {
            __shared__ float red[32][33];
            float sum = 0.f;
            if (lane < w)
                for (int s = warp; s < slices; s += 32)
                    sum += mixes[(static_cast<long long>(s) * gridDim.x + n) * w + lane];
            red[warp][lane] = sum;
            __syncthreads();
            if (warp < w) {
                float v = red[lane][warp];
                v = ::pie::warp_sum(v);
                if (lane == 0) folded[warp] = v;
            }
        } else {
            for (int c = warp; c <= mix_hc; c += THREADS / 32) {
                float sum = 0.f;
                for (int s = lane; s < slices; s += 32)
                    sum += mixes[(static_cast<long long>(s) * gridDim.x + n) * w + c];
                sum = ::pie::warp_sum(sum);
                if (lane == 0) folded[c] = sum;
            }
        }
        __syncthreads();
        const float sq = folded[mix_hc];
        __syncthreads();
        if (tid < mix_hc) folded[tid] = folded[tid] * rsqrtf(sq / static_cast<float>(fan_in) + mix_eps);
        __syncthreads();
        row = folded;
    }

    if (blockIdx.y == 1) {
        if (tid >= 32) return;
        if (tid < M) {
            const float pl = row[M + tid] * gate_s + gate_b;
            post_mix[static_cast<long long>(plane_row) * M + tid] =
                1.f / (1.f + expf(-pl)) * hc_post_alpha;
        }
        float c = tid < MM ? row[2 * M + tid] * comb_s + comb_b : 0.f;
        c = hc_sinkhorn(c, tid, M, hc_eps, sinkhorn_iters);
        if (tid < MM) comb_mix[static_cast<long long>(plane_row) * MM + tid] = c;
        return;
    }

    __shared__ float pre[MAX_HC_MULT];
    __shared__ float buf[BLOCK / 32 + 1];
    __shared__ float xsm[H];
    if (tid < M) {
        const float logit = row[tid] * gate_s + gate_b;
        pre[tid] = 1.f / (1.f + expf(-logit)) + hc_eps;
    }
    __syncthreads();
    // The pre-mixed row `THREADS` columns at a time, each sum in the gates'
    // order rounded to the element, into shared memory.
    const T* res_n = residual + static_cast<long long>(plane_row) * M * H;
#pragma unroll
    for (int p = 0; p < COLS; ++p) {
        const int h = tid + p * THREADS;
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < HELD; ++k)
            if (k < M) acc += pre[k] * rv[p][k];
        for (int k = HELD; k < M; ++k) acc += pre[k] * Elem<T>::to_f32(res_n[k * H + h]);
        xsm[h] = Elem<T>::to_f32(Elem<T>::from_f32(acc));
    }
    __syncthreads();
    // The squares as `rmsnorm`'s 256 threads take them (thread `t` its
    // columns `t`, `t + 256`, ...), folded as its block folds them.
    if (tid < BLOCK) {
        float local = 0.f;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const float v = xsm[tid + p * BLOCK];
            local += v * v;
        }
        local = ::pie::warp_sum(local);
        if ((tid & 31) == 0) buf[tid >> 5] = local;
    }
    __syncthreads();
    if (tid < 32) {
        float v = tid < BLOCK / 32 ? buf[tid] : 0.f;
        v = ::pie::warp_sum(v);
        if (tid == 0) buf[BLOCK / 32] = v;
    }
    __syncthreads();
    const float inv_rms = rsqrtf(buf[BLOCK / 32] / static_cast<float>(H) + norm_eps);
    T* yr = y + static_cast<long long>(plane_row) * H;
#pragma unroll
    for (int p = 0; p < COLS; ++p) {
        const int h = tid + p * THREADS;
        yr[h] = Elem<T>::from_f32(xsm[h] * inv_rms * wv[p]);
    }
    // Under `EMIT` the normed row also lands as the e4m3 1x128 operand a
    // GEMM's quantize would make of it (codes row-major, ue8m0 atoms): a
    // warp 256 columns, a lane eight, a block's 16 lanes adjacent.
    if constexpr (EMIT) {
        static_assert(sizeof(T) == 2 && H % 256 == 0, "whole 128-wide blocks");
        const int lane = tid & 31;
        for (int chunk = tid >> 5; chunk < H / 256; chunk += THREADS / 32) {
            const int h0 = chunk * 256 + lane * 8;
            float x8[8];
#pragma unroll
            for (int e = 0; e < 8; ++e)
                x8[e] = xsm[h0 + e] * inv_rms * Elem<T>::to_f32(weight[h0 + e]);
            ::pie::linear::E4m3Block<128> q;
            q.hold(x8);
            q.store(codes, atoms, plane_row, h0 / 128, H, 0, lane);
        }
    }
}

template <class T>
__device__ __forceinline__ void hc_fold_rows(Live live, const T* __restrict__ x, const T* residual,
                                             const float* __restrict__ post_mix,
                                             const float* __restrict__ comb_mix, T* out, int N,
                                             int M, int H)
{
    if (M > MAX_HC_MULT) return;
    const long long idx =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N) * H) return;

    const int h = static_cast<int>(idx % H);
    const int n = static_cast<int>(idx / H);

    if (live.past<int>(n)) return;

    const float* comb_n = comb_mix + static_cast<long long>(n) * M * M;
    const float* post_n = post_mix + static_cast<long long>(n) * M;
    const float x_h = Elem<T>::to_f32(x[static_cast<long long>(n) * H + h]);
    const T* res_n = residual + static_cast<long long>(n) * M * H;

    float r[MAX_HC_MULT];
    for (int i = 0; i < M; ++i) {
        r[i] = Elem<T>::to_f32(res_n[static_cast<long long>(i) * H + h]);
    }

    T* out_n = out + static_cast<long long>(n) * M * H;

    for (int j = 0; j < M; ++j) {
        float acc = post_n[j] * x_h;
        for (int i = 0; i < M; ++i) {
            acc += comb_n[i * M + j] * r[i];
        }
        out_n[static_cast<long long>(j) * H + h] = Elem<T>::from_f32(acc);
    }
}

template <class T>
__global__ void hc_fold(const T* __restrict__ x, const T* residual,
                        const float* __restrict__ post_mix, const float* __restrict__ comb_mix,
                        T* out, int N, int M, int H, FireWindow win)
{
    windowed<&hc_fold_rows<T>>(win, by_rows(x, H),
                               by_rows(residual, M * H),
                               by_rows(post_mix, M), by_rows(comb_mix, M * M),
                               by_rows(out, M * H), N, M, H);
}

// One 16-byte run of `hc_fold_vec8`: every load (the streams, the post and
// combine gates) ahead of the first store, `MM` streams unrolled.
template <class T, int MM>
__device__ __forceinline__ void hc_fold_run(
    const T* x8,
    const uint4* res_n,
    const float* post_n,
    const float* comb_n,
    uint4* out_n,
    unsigned runs,
    int v,
    int M = MM)
{
    float r[MM][8];
    float p[MM];
    float c[MM][MM];
#pragma unroll
    for (int i = 0; i < MM; ++i) {
        if (i < M) {
            const uint4 rw = res_n[static_cast<long long>(i) * runs + v];
            const T* r8 = reinterpret_cast<const T*>(&rw);
#pragma unroll
            for (int e = 0; e < 8; ++e) r[i][e] = Elem<T>::to_f32(r8[e]);
            p[i] = post_n[i];
        }
#pragma unroll
        for (int j = 0; j < MM; ++j) c[i][j] = (i < M && j < M) ? comb_n[i * M + j] : 0.f;
    }
    float xf[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) xf[e] = Elem<T>::to_f32(x8[e]);
#pragma unroll
    for (int j = 0; j < MM; ++j) {
        if (j >= M) break;
        uint4 ow;
        T* o8 = reinterpret_cast<T*>(&ow);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float acc = p[j] * xf[e];
#pragma unroll
            for (int i = 0; i < MM; ++i) {
                if (i < M) acc += c[i][j] * r[i][e];
            }
            o8[e] = Elem<T>::from_f32(acc);
        }
        out_n[static_cast<long long>(j) * runs + v] = ow;
    }
}

// `hc_fold` eight columns a thread, 16 bytes at a time: the same sums in
// the same order, the row's gate matrices read once a thread.
template <class T>
__device__ __forceinline__ void hc_fold_vec8_rows(Live live, const T* __restrict__ x,
                                                  const T* residual,
                                                  const float* __restrict__ post_mix,
                                                  const float* __restrict__ comb_mix, T* out, int N,
                                                  int M, int H)
{
    // A programmatic dependent (`kernel.pdl`) touches nothing until its
    // producer is done; its own dependents may launch from here.
    pdl_wait();
    pdl_launch();
    static_assert(sizeof(T) == 2, "eight elements are one 16-byte run");
    if (M > MAX_HC_MULT) return;
    // 32-bit index arithmetic: the host keeps `N * H / 8` under 2^31.
    const unsigned runs = static_cast<unsigned>(H) / 8u;
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<unsigned>(N) * runs) return;
    const int v = static_cast<int>(idx % runs);
    const int n = static_cast<int>(idx / runs);
    if (live.past<int>(n)) return;

    const float* comb_n = comb_mix + static_cast<long long>(n) * M * M;
    const float* post_n = post_mix + static_cast<long long>(n) * M;
    const uint4 xw = reinterpret_cast<const uint4*>(x + static_cast<long long>(n) * H)[v];
    const T* x8 = reinterpret_cast<const T*>(&xw);
    const uint4* res_n = reinterpret_cast<const uint4*>(residual + static_cast<long long>(n) * M * H);
    uint4* out_n = reinterpret_cast<uint4*>(out + static_cast<long long>(n) * M * H);

    if (M == 4) {
        hc_fold_run<T, 4>(x8, res_n, post_n, comb_n, out_n, runs, v);
    } else {
        hc_fold_run<T, MAX_HC_MULT>(x8, res_n, post_n, comb_n, out_n, runs, v, M);
    }
}

template <class T>
__global__ void __launch_bounds__(256) hc_fold_vec8(const T* __restrict__ x, const T* residual,
                             const float* __restrict__ post_mix, const float* __restrict__ comb_mix,
                             T* out, int N, int M, int H, FireWindow win)
{
    windowed<&hc_fold_vec8_rows<T>>(win, by_rows(x, H),
                                    by_rows(residual, M * H),
                                    by_rows(post_mix, M), by_rows(comb_mix, M * M),
                                    by_rows(out, M * H), N, M, H);
}

template <class T, int BLOCK = 256>
__device__ __forceinline__ void hc_head_postprocess_rows(Live live, const float* __restrict__ mixes,
                                                         const float* __restrict__ scale,
                                                         const float* __restrict__ base,
                                                         const T* __restrict__ residual,
                                                         T* __restrict__ out, int M, int H,
                                                         float hc_eps)
{
    const int block_row = blockIdx.x;

    if (live.past<int>(block_row)) return;
    const int tid = threadIdx.x;

    __shared__ float gates[MAX_HC_MULT];

    if (tid < M) {
        const float logit = mixes[static_cast<long long>(block_row) * M + tid] * scale[0] + base[tid];
        gates[tid] = 1.f / (1.f + expf(-logit)) + hc_eps;
    }
    __syncthreads();

    const T* res_n = residual + static_cast<long long>(block_row) * M * H;
    T* out_n = out + static_cast<long long>(block_row) * H;

    for (int h = tid; h < H; h += blockDim.x) {
        float acc = 0.f;
        for (int i = 0; i < M; ++i) {
            acc += gates[i] * Elem<T>::to_f32(res_n[i * H + h]);
        }
        out_n[h] = Elem<T>::from_f32(acc);
    }
}

template <class T, int BLOCK = 256>
__global__ void hc_head_postprocess(const float* __restrict__ mixes,
                                    const float* __restrict__ scale, const float* __restrict__ base,
                                    const T* __restrict__ residual, T* __restrict__ out, int M,
                                    int H, float hc_eps, FireWindow win)
{
    windowed<&hc_head_postprocess_rows<T, BLOCK>>(win, by_rows(mixes, M), scale, base,
                                                  by_rows(residual, M * H),
                                                  by_rows(out, H), M, H, hc_eps);
}

template <class T>
__device__ __forceinline__ void hc_expand_rows(Live live, const T* __restrict__ input,
                                               T* __restrict__ output, int N, int M, int H)
{
    const long long idx =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N) * H) return;
    const int n = static_cast<int>(idx / H);
    const int h = static_cast<int>(idx % H);

    if (live.past<int>(n)) return;

    const T val = input[static_cast<long long>(n) * H + h];
    for (int m = 0; m < M; ++m) {
        output[static_cast<long long>(n) * M * H + m * H + h] = val;
    }
}

template <class T>
__global__ void hc_expand(const T* __restrict__ input, T* __restrict__ output, int N, int M, int H,
                          FireWindow win)
{
    windowed<&hc_expand_rows<T>>(win, by_rows(input, H),
                                 by_rows(output, M * H), N, M, H);
}

// `hc_fold_vec8` a block a row for a prefill (four streams): the same sums
// in the same order, the next run's loads in flight while one stores.
template <class T>
__device__ __forceinline__ void hc_fold_rows4_rows(Live live, const T* __restrict__ x,
                                                   const T* residual,
                                                   const float* __restrict__ post_mix,
                                                   const float* __restrict__ comb_mix, T* out,
                                                   int N, int H)
{
    static_assert(sizeof(T) == 2, "eight elements are one 16-byte run");
    constexpr int M = 4;
    const int n = static_cast<int>(blockIdx.x);
    if (n >= N) return;
    if (live.past<int>(n)) return;
    const unsigned runs = static_cast<unsigned>(H) / 8u;
    const float4 pw = *reinterpret_cast<const float4*>(post_mix + static_cast<long long>(n) * M);
    const float p[M] = {pw.x, pw.y, pw.z, pw.w};
    float c[M][M];
#pragma unroll
    for (int i = 0; i < M; ++i) {
        const float4 cw = *reinterpret_cast<const float4*>(comb_mix + static_cast<long long>(n) * M * M + i * M);
        c[i][0] = cw.x;
        c[i][1] = cw.y;
        c[i][2] = cw.z;
        c[i][3] = cw.w;
    }
    const uint4* x_n = reinterpret_cast<const uint4*>(x + static_cast<long long>(n) * H);
    const uint4* res_n = reinterpret_cast<const uint4*>(residual + static_cast<long long>(n) * M * H);
    uint4* out_n = reinterpret_cast<uint4*>(out + static_cast<long long>(n) * M * H);
    for (unsigned v = threadIdx.x; v < runs; v += 128) {
        const uint4 xw = x_n[v];
        uint4 rw[M];
#pragma unroll
        for (int i = 0; i < M; ++i) rw[i] = res_n[static_cast<long long>(i) * runs + v];
        const T* x8 = reinterpret_cast<const T*>(&xw);
        float r[M][8];
#pragma unroll
        for (int i = 0; i < M; ++i) {
            const T* r8 = reinterpret_cast<const T*>(&rw[i]);
#pragma unroll
            for (int e = 0; e < 8; ++e) r[i][e] = Elem<T>::to_f32(r8[e]);
        }
#pragma unroll
        for (int j = 0; j < M; ++j) {
            uint4 ow;
            T* o8 = reinterpret_cast<T*>(&ow);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float acc = p[j] * Elem<T>::to_f32(x8[e]);
#pragma unroll
                for (int i = 0; i < M; ++i) acc += c[i][j] * r[i][e];
                o8[e] = Elem<T>::from_f32(acc);
            }
            out_n[static_cast<long long>(j) * runs + v] = ow;
        }
    }
}

template <class T>
__global__ void __launch_bounds__(128) hc_fold_rows4(const T* __restrict__ x, const T* residual,
                              const float* __restrict__ post_mix,
                              const float* __restrict__ comb_mix, T* out, int N, int H,
                              FireWindow win)
{
    windowed<&hc_fold_rows4_rows<T>>(win, by_rows(x, H), by_rows(residual, 4 * H),
                                     by_rows(post_mix, 4), by_rows(comb_mix, 16),
                                     by_rows(out, 4 * H), N, H);
}

}
