#include "ssm/copy.cuh"
#include "prim/state_rows.cuh"
#include "ssm/carry.cuh"
#include "window.cuh"

namespace pie::ssm {

__device__ __forceinline__ void gdn_step_impl(
    Live live,
    const float* __restrict__ q_norm_kh,
    const float* __restrict__ k_norm_kh,
    const float* __restrict__ v,
    const float* __restrict__ g_log,
    const float* __restrict__ beta,
    StateRows rows,
    float*       __restrict__ out,
    int K_h, int V_h, int K_d, int V_d,
    bool write_state,
    const u8* __restrict__ write_state_mask)
{
    const int r = blockIdx.x;

    if (live.past(r)) return;

    const int h = blockIdx.y;
    const int repeat = V_h / K_h;
    const int h_k = h / repeat;
    const i32* rid = rows.row(r);
    if (rid[0] < 0) return;
    const bool fold = folds(write_state, write_state_mask, r);

    const long long qh = ((long long)r * K_h + h_k) * K_d;
    const long long vh = (long long)r * V_h + h;
    const float* q_h = q_norm_kh + qh;
    const float* k_h = k_norm_kh + qh;
    const float* v_h = v + vh * V_d;
    const float  g_h = __expf(g_log[vh]);
    const float  beta_h = beta[vh];

    float* state = rows.atom<float>(rid, h, (long long)K_d * V_d);
    float* out_bh = out + ((long long)r * V_h + h) * V_d;

    extern __shared__ float smem[];
    float* sq = smem;
    float* sk = smem + K_d;

    for (int i = threadIdx.x; i < K_d; i += blockDim.x) {
        sq[i] = q_h[i];
        sk[i] = k_h[i];
    }
    __syncthreads();

    for (int v_idx = threadIdx.x; v_idx < V_d; v_idx += blockDim.x) {
        float* col = state + v_idx;
        float kv_mem = 0.f;
        for (int k_idx = 0; k_idx < K_d; ++k_idx) kv_mem += col[(long long)k_idx * V_d] * g_h * sk[k_idx];

        const float delta = (v_h[v_idx] - kv_mem) * beta_h;

        float out_v = 0.f;
        for (int k_idx = 0; k_idx < K_d; ++k_idx) {
            const float s = g_h * col[(long long)k_idx * V_d] + sk[k_idx] * delta;
            if (fold) col[(long long)k_idx * V_d] = s;
            out_v += s * sq[k_idx];
        }
        out_bh[v_idx] = out_v;
    }
}

__global__ void gdn_step(
    const float* __restrict__ q_norm_kh,
    const float* __restrict__ k_norm_kh,
    const float* __restrict__ v,
    const float* __restrict__ g_log,
    const float* __restrict__ beta,
    StateRows rows,
    float*       __restrict__ out,
    int K_h, int V_h, int K_d, int V_d,
    bool write_state,
    const u8* __restrict__ write_state_mask,
    FireWindow win)
{
    windowed<&gdn_step_impl>(
        win, q_norm_kh, k_norm_kh, v, g_log, beta, rows, by_rows(out, V_h * V_d), K_h, V_h, K_d,
        V_d, write_state, by_lanes(write_state_mask));
}

// One decode step of the gated delta rule, streamed: a warp owns a 16-wide
// value tile of one head and keeps its `K_d x 16` state tile in registers
// (lane `l` holds columns `(l & 1) * 8` of key rows `l / 2 + 16 m`), so the
// norms, column sums and update stay in the warp. Persistent warps prefetch
// the next tile's operands into their other shared stage. The host keeps the
// planes 16-byte aligned and the key width a multiple of 16 up to 128.
// A stage: the state tile (f32), the q and k rows, the value slice, two gates.
constexpr int GDN_STAGE_QK = 8192;
constexpr int GDN_STAGE_V = GDN_STAGE_QK + 512;
constexpr int GDN_STAGE_G = GDN_STAGE_V + 32;
constexpr int GDN_STREAM_STAGE = GDN_STAGE_G + 32;

// A lane's eight columns of a state row, loaded and stored whole.
__device__ __forceinline__ void gdn_load8(const void* __restrict__ p, float (&s)[8])
{
    const float4 a = reinterpret_cast<const float4*>(p)[0];
    const float4 b = reinterpret_cast<const float4*>(p)[1];
    s[0] = a.x; s[1] = a.y; s[2] = a.z; s[3] = a.w;
    s[4] = b.x; s[5] = b.y; s[6] = b.z; s[7] = b.w;
}

__device__ __forceinline__ void gdn_store8(float* __restrict__ p, const float (&s)[8])
{
    reinterpret_cast<float4*>(p)[0] = make_float4(s[0], s[1], s[2], s[3]);
    reinterpret_cast<float4*>(p)[1] = make_float4(s[4], s[5], s[6], s[7]);
}

// The fold of one row into a warp's tile: `S <- g S + k u^T`.
__device__ __forceinline__ void gdn_fold_row(float (&s)[8][8], float g, const float (&ki)[8],
                                             const float (&uu)[8])
{
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) s[m][u] = g * s[m][u] + ki[m] * uu[u];
    }
}

template <int W>
__device__ __forceinline__ void gdn_step_fused_rows(
    Live live, const bf16* __restrict__ qkv_post, const float* __restrict__ gates, StateRows rows,
    float* __restrict__ out, int K_h, int V_h, int K_d, int V_d, int conv_dim, float q_scale,
    bool write_state, const u8* __restrict__ write_state_mask, int tiles) {
    // A programmatic dependent (`kernel.pdl`) touches nothing until its
    // producer (`conv1d`) is done; its own dependents (`rmsnorm_gated`) may
    // launch from here.
    pdl_wait();
    pdl_launch();
    constexpr int MR = 8;
    constexpr int VEC = 8;
    extern __shared__ __align__(16) unsigned char gdn_ring[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    unsigned char* ring = gdn_ring + warp * 2 * GDN_STREAM_STAGE;
    const int i0 = lane >> 1;
    const int vts = V_d / 16;
    const int group = V_h / K_h;
    const int K_dim = K_h * K_d;

    struct Tile {
        bool live;
        bool fold;
        int r;
        int h;
        int j0;
        float* cell;
    };
    auto plan = [&](int tile) {
        Tile tl;
        tl.live = false;
        if (tile >= tiles) return tl;
        const int vt = tile % vts;
        const int rest = tile / vts;
        tl.h = rest % V_h;
        const int r = rest / V_h;
        if (live.past(r)) return tl;
        tl.r = r;
        const i32* rid = rows.row(r);
        if (rid[0] < 0) return tl;
        tl.live = true;
        tl.fold = folds(write_state, write_state_mask, r);
        tl.j0 = vt * 16 + (lane & 1) * VEC;
        tl.cell = rows.atom<float>(rid, tl.h, (long long)K_d * V_d) + tl.j0;
        return tl;
    };
    auto issue = [&](const Tile& tl, int stage) {
        if (!tl.live) return;
        unsigned char* st = ring + stage * GDN_STREAM_STAGE;
        #pragma unroll
        for (int m = 0; m < MR; ++m) {
            if (16 * m < K_d) {
                const float* row = tl.cell + (long long)(i0 + 16 * m) * V_d;
                gdn_cp16(st + (m * 32 + lane) * 32, row, true);
                gdn_cp16(st + (m * 32 + lane) * 32 + 16, row + 4, true);
            }
        }
        const bf16* row = qkv_post + (long long)tl.r * conv_dim;
        const int h_k = tl.h / group;
        const int c = lane & 15;
        if (c * 8 < K_d) {
            const bf16* src = row + (lane < 16 ? 0 : K_dim) + (long long)h_k * K_d + c * 8;
            gdn_cp16(st + GDN_STAGE_QK + (lane >> 4) * 256 + c * 16, src, true);
        }
        if (lane < 2) {
            gdn_cp16(st + GDN_STAGE_V + lane * 16, row + 2 * K_dim + (long long)tl.h * V_d + tl.j0, true);
            gdn_cp4(st + GDN_STAGE_G + lane * 4, gates + (long long)tl.r * 2 * V_h + lane * V_h + tl.h, true);
        }
    };

    const int stride = gridDim.x * W;
    int t = blockIdx.x * W + warp;
    Tile cur = plan(t);
    issue(cur, 0);
    gdn_cp_commit();
    for (int it = 0; t < tiles; t += stride, ++it) {
        const Tile nxt = plan(t + stride);
        issue(nxt, (it + 1) & 1);
        gdn_cp_commit();
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncwarp();
        if (cur.live) {
            const unsigned char* st = ring + (it & 1) * GDN_STREAM_STAGE;
            float s[MR][VEC];
            #pragma unroll
            for (int m = 0; m < MR; ++m) {
                if (16 * m < K_d) {
                    gdn_load8(st + (m * 32 + lane) * 32, s[m]);
                } else {
                    #pragma unroll
                    for (int u = 0; u < VEC; ++u) s[m][u] = 0.f;
                }
            }
            const bf16* sq = reinterpret_cast<const bf16*>(st + GDN_STAGE_QK);
            const bf16* sk = reinterpret_cast<const bf16*>(st + GDN_STAGE_QK + 256);
            float qi[MR];
            float ki[MR];
            float qs = 0.f;
            float ks = 0.f;
            #pragma unroll
            for (int m = 0; m < MR; ++m) {
                const int i = i0 + 16 * m;
                qi[m] = 16 * m < K_d ? Elem<bf16>::to_f32(sq[i]) : 0.f;
                ki[m] = 16 * m < K_d ? Elem<bf16>::to_f32(sk[i]) : 0.f;
                qs += qi[m] * qi[m];
                ks += ki[m] * ki[m];
            }
            float vv[VEC];
            {
                const uint4 vraw = *reinterpret_cast<const uint4*>(st + GDN_STAGE_V + (lane & 1) * 16);
                const unsigned* w32 = reinterpret_cast<const unsigned*>(&vraw);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float2 f = gdn_unpack(w32[u]);
                    vv[2 * u] = f.x;
                    vv[2 * u + 1] = f.y;
                }
            }
            const float* sgate = reinterpret_cast<const float*>(st + GDN_STAGE_G);
            const float g = __expf(sgate[0]);
            const float beta = sgate[1];

            // Both lanes of a row pair hold the row, so the warp sums it twice.
            const float nq = rsqrtf(0.5f * warp_sum(qs) + 1e-6f) * q_scale;
            const float nk = rsqrtf(0.5f * warp_sum(ks) + 1e-6f);
            #pragma unroll
            for (int m = 0; m < MR; ++m) {
                qi[m] *= nq;
                ki[m] *= nk;
            }

            float x[VEC];
            #pragma unroll
            for (int u = 0; u < VEC; ++u) x[u] = 0.f;
            #pragma unroll
            for (int m = 0; m < MR; ++m) {
                #pragma unroll
                for (int u = 0; u < VEC; ++u) x[u] += s[m][u] * g * ki[m];
            }
            gdn_rows_sum(x);

            float o[VEC];
            #pragma unroll
            for (int u = 0; u < VEC; ++u) {
                x[u] = (vv[u] - x[u]) * beta;
                o[u] = 0.f;
            }
            gdn_fold_row(s, g, ki, x);
            #pragma unroll
            for (int m = 0; m < MR; ++m) {
                #pragma unroll
                for (int u = 0; u < VEC; ++u) o[u] += s[m][u] * qi[m];
            }
            if (cur.fold) {
                #pragma unroll
                for (int m = 0; m < MR; ++m) {
                    if (16 * m >= K_d) break;
                    gdn_store8(cur.cell + (long long)(i0 + 16 * m) * V_d, s[m]);
                }
            }
            gdn_rows_sum(o);
            if (lane < 2) {
                float4* dst = reinterpret_cast<float4*>(
                    out + ((long long)cur.r * V_h + cur.h) * V_d + cur.j0);
                dst[0] = make_float4(o[0], o[1], o[2], o[3]);
                dst[1] = make_float4(o[4], o[5], o[6], o[7]);
            }
        }
        __syncwarp();
        cur = nxt;
    }
    gdn_cp_wait_all();
}

template <int W>
__global__ void __launch_bounds__(W * 32) gdn_step_fused(
    const bf16* __restrict__ qkv_post,
    const float* __restrict__ gates,
    StateRows rows,
    float* __restrict__ out,
    int K_h, int V_h, int K_d, int V_d, int conv_dim,
    float q_scale,
    bool write_state,
    const u8* __restrict__ write_state_mask,
    int tiles,
    FireWindow win) {
    windowed<&gdn_step_fused_rows<W>>(
        win, by_rows(qkv_post, conv_dim), by_rows(gates, 2 * V_h), rows, by_rows(out, V_h * V_d),
        K_h, V_h, K_d, V_d, conv_dim, q_scale, write_state, by_lanes(write_state_mask), tiles);
}

// The gated delta rule over a lane's buffered rows as a linear attention
// (`Carry`). A row's step is `S_s = g_s S_{s-1} + k_s u_s^T`, with its
// corrected value `u_s = beta_s (v_s - g_s S_{s-1}^T k_s)`; from the
// committed state `S`, after buffered rows `1..m`,
//   S_t = G_{0,t} S + sum_s G_{s,t} k_s u_s^T,   G_{s,t} = prod_{s<i<=t} g_i,
// so a row's output and its own `u` read the state once and each buffered
// row as two dots: `S_t^T q = G_{0,t} S^T q + sum_s G_{s,t} (k_s . q) u_s`.
// A buffered row keeps its keys and its `u` (planes 1 and 2 of the lane's rs
// buffer pages; its `[b | a]`, plane 0, gives its gate), written once, when
// it is a fire's own row; a fold applies `S <- g S + k u^T` a committed row.
// The decays are formed in f32 from per-row log-gates, never as a ratio.

// A warp's tile keys from a key row (lane `l` its rows `l / 2 + 16 m`),
// normalized as the fused step normalizes them, times `scale`.
template <class T>
__device__ __forceinline__ float gdn_keys(const T* __restrict__ row, int i0, int K_d,
                                          float scale, float (&ki)[8])
{
    float ks = 0.f;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        ki[m] = 16 * m < K_d ? Elem<T>::to_f32(row[i0 + 16 * m]) : 0.f;
        ks += ki[m] * ki[m];
    }
    const float nk = rsqrtf(0.5f * warp_sum(ks) + 1e-6f) * scale;
    #pragma unroll
    for (int m = 0; m < 8; ++m) ki[m] *= nk;
    return nk;
}

// One lane's buffered row's dots against the own row's raw q and k (bf16,
// `K_d` each, in shared memory): its keys' norm folded in, and the own
// rows' scales `nq`, `nk`.
__device__ __forceinline__ void gdn_row_dots(const bf16* __restrict__ krow,
                                             const bf16* __restrict__ sq,
                                             const bf16* __restrict__ sk, int K_d, float nq,
                                             float nk, float& dq, float& dk)
{
    float kk = 0.f;
    float q = 0.f;
    float k = 0.f;
    // Every load of the row in flight at once: the key width is at most 128.
    #pragma unroll
    for (int i = 0; i < 128; i += 8) {
        if (i >= K_d) break;
        const uint4 kr = *reinterpret_cast<const uint4*>(krow + i);
        const uint4 qr = *reinterpret_cast<const uint4*>(sq + i);
        const uint4 sr = *reinterpret_cast<const uint4*>(sk + i);
        const unsigned* kw = reinterpret_cast<const unsigned*>(&kr);
        const unsigned* qw = reinterpret_cast<const unsigned*>(&qr);
        const unsigned* sw = reinterpret_cast<const unsigned*>(&sr);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float2 a = gdn_unpack(kw[u]);
            const float2 b = gdn_unpack(qw[u]);
            const float2 c = gdn_unpack(sw[u]);
            kk += a.x * a.x + a.y * a.y;
            q += a.x * b.x + a.y * b.y;
            k += a.x * c.x + a.y * c.y;
        }
    }
    const float nj = rsqrtf(kk + 1e-6f);
    dq = q * nj * nq;
    dk = k * nj * nk;
}

// A buffered row's log-gate from its `[b | a]`, as `gdn_prep_ba_gates`
// forms it.
template <class T>
__device__ __forceinline__ float gdn_log_gate(const T* __restrict__ ba, int h, int V_h,
                                              const T* __restrict__ dt_bias,
                                              const float* __restrict__ a_log)
{
    const float z = Elem<T>::to_f32(ba[V_h + h]) + Elem<T>::to_f32(dt_bias[h]);
    const float sp = (z > 20.f) ? z : log1pf(__expf(z));
    return -__expf(a_log[h]) * sp;
}

// `gdn_step_fused` over a lane's buffered rows then its own: the warp loads
// its state tile once, folds the rows the lane commits among its carried
// ones (`commit`), reads the rest as a linear attention for its own row's
// `u` and output, folds the own row where the lane commits it too, and
// stores the tile once if it folded any. The own row's `[b | a]` and `u`
// land in its buffer (its keys land with the conv's output). `SPLIT`: the form a splitting
// fire launches (`Carry::split`, below); any other fire's form carries none
// of the split's code, which its registers would pay for.
template <int W, bool SPLIT>
__device__ __forceinline__ void gdn_step_carried_rows(
    Live live, const bf16* __restrict__ qkv_post, const float* __restrict__ gates,
    const bf16* __restrict__ ba, const bf16* __restrict__ dt_bias, const float* __restrict__ a_log,
    StateRows rows, float* __restrict__ out, int K_h, int V_h, int K_d, int V_d, int conv_dim,
    float q_scale, bool write_state, const u8* __restrict__ write_state_mask, int tiles, Carry carry) {
    pdl_wait();
    pdl_launch();
    constexpr int MR = 8;
    constexpr int VEC = 8;
    extern __shared__ __align__(16) unsigned char gdn_ring[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    unsigned char* ring = gdn_ring + warp * 2 * GDN_STREAM_STAGE;
    const int i0 = lane >> 1;
    const int vts = V_d / 16;
    const int group = V_h / K_h;
    const int K_dim = K_h * K_d;
    // A tile's buffered rows go in chunks of CH. The block's warps hold one
    // (lane, head)'s value tiles, so they stage a chunk's rows once, a
    // block's stage: each row's keys (the head's), corrected values (the
    // head's columns) and `a` gate word. The last chunk is prefetched with
    // the tile's state, the stage double-buffered as the state's is.
    constexpr int CH = 16;
    constexpr int KROW = 128 * 2;
    constexpr int UROW = 128 * 4;
    constexpr int BSTAGE = CH * (KROW + UROW + 4);
    unsigned char* bring = gdn_ring + W * 2 * GDN_STREAM_STAGE;

    struct Tile {
        bool live;
        bool fold;
        int r;
        int h;
        int j0;
        float* cell;
        // The lane's buffered rows, its commit length, its place in the
        // extended run, the state's decay to the own row, and (a lane a row)
        // the page slot of each row of its last chunk: resolved a tile ahead,
        // with the state's prefetch.
        int n;
        int commit;
        u64 slot;
        u32 tok;
        // The block stage its last chunk lies in.
        int buf;
        // Where the own row lands in the lane's buffer (its page slot and
        // row there), resolved with the rest a tile ahead; `own` false where
        // it lands none.
        bool own;
        u64 own_slot;
        u32 own_tok;
    };
    auto plan = [&](int tile) {
        Tile tl;
        tl.live = false;
        tl.n = 0;
        tl.commit = 0;
        tl.slot = 0;
        tl.tok = 0;
        tl.buf = 0;
        tl.own = false;
        tl.own_slot = 0;
        tl.own_tok = 0;
        if (tile >= tiles) return tl;
        const int vt = tile % vts;
        const int rest = tile / vts;
        tl.h = rest % V_h;
        const int r = rest / V_h;
        if (live.past(r)) return tl;
        tl.r = r;
        const i32* rid = rows.row(tl.r);
        if (rid[0] < 0) return tl;
        tl.live = true;
        tl.fold = folds(write_state, write_state_mask, tl.r);
        tl.j0 = vt * 16 + (lane & 1) * VEC;
        tl.cell = rows.atom<float>(rid, tl.h, (long long)K_d * V_d) + tl.j0;
        const CarryLane cl = carry.lane(tl.r);
        tl.n = carry.carried(cl);
        tl.commit = carry.commit(tl.r, tl.n + 1);
        tl.own = carry.lanes != nullptr && cl.at != CARRY_NONE;
        if (tl.own) carry.locate(cl, cl.at, tl.own_slot, tl.own_tok);
        const int j = CH * ((tl.n + CH - 1) / CH - 1) + lane;
        if (tl.n > 0 && lane < CH && j < tl.n) carry.carried_at(cl, j, tl.slot, tl.tok);
        return tl;
    };
    auto issue = [&](const Tile& tl, int stage) {
        if (!tl.live) return;
        unsigned char* st = ring + stage * GDN_STREAM_STAGE;
        #pragma unroll
        for (int m = 0; m < MR; ++m) {
            if (16 * m < K_d) {
                const float* row = tl.cell + (long long)(i0 + 16 * m) * V_d;
                gdn_cp16(st + (m * 32 + lane) * 32, row, true);
                gdn_cp16(st + (m * 32 + lane) * 32 + 16, row + 4, true);
            }
        }
        const bf16* row = qkv_post + (long long)tl.r * conv_dim;
        const int h_k = tl.h / group;
        const int c = lane & 15;
        if (c * 8 < K_d) {
            const bf16* src = row + (lane < 16 ? 0 : K_dim) + (long long)h_k * K_d + c * 8;
            gdn_cp16(st + GDN_STAGE_QK + (lane >> 4) * 256 + c * 16, src, true);
        }
        if (lane < 2) {
            gdn_cp16(st + GDN_STAGE_V + lane * 16, row + 2 * K_dim + (long long)tl.h * V_d + tl.j0, true);
            gdn_cp4(st + GDN_STAGE_G + lane * 4, gates + (long long)tl.r * 2 * V_h + lane * V_h + tl.h, true);
        }
    };
    // The last chunk of a tile's lane's buffered rows into block stage
    // `buf`, a warp's rows of it (row e by warp e mod W), each row's slot
    // from the lane that resolved it.
    auto issue_last = [&](const Tile& tl, int buf) {
        if (tl.live && tl.n > 0) {
            unsigned char* bs = bring + buf * BSTAGE;
            const int rows = tl.n - CH * ((tl.n + CH - 1) / CH - 1);
            for (int e = warp; e < CH; e += W) {
                const unsigned lo = __shfl_sync(0xffffffffu, static_cast<unsigned>(tl.slot), e);
                const unsigned hi = __shfl_sync(0xffffffffu, static_cast<unsigned>(tl.slot >> 32), e);
                const u32 tb = __shfl_sync(0xffffffffu, tl.tok, e);
                if (e >= rows) continue;
                const u64 sb = (static_cast<u64>(hi) << 32) | lo;
                const int h_k = tl.h / group;
                if (lane * 8 < K_d) {
                    gdn_cp16(bs + e * KROW + lane * 16,
                             carry.plane_at<const bf16>(sb, tb, 1) + (long long)h_k * K_d + lane * 8, true);
                }
                if (lane * 4 < V_d) {
                    gdn_cp16(bs + CH * KROW + e * UROW + lane * 16,
                             carry.plane_at<const float>(sb, tb, 2) + (long long)tl.h * V_d + lane * 4, true);
                }
                if (lane == 0) {
                    gdn_cp4(bs + CH * (KROW + UROW) + e * 4,
                            carry.plane_at<const unsigned char>(sb, tb, 0) + ((2 * (V_h + tl.h)) & ~3), true);
                }
            }
        }
    };
    // A chunk of a tile's lane's rows from `base` into block stage `buf`,
    // a warp's rows each, each row's slot resolved by the warp.
    auto issue_rows = [&](const Tile& tl, const CarryLane& cl, int base, int buf) {
        unsigned char* bs = bring + buf * BSTAGE;
        const int rows = min(CH, tl.n - base);
        const int h_k = tl.h / group;
        for (int e = warp; e < rows; e += W) {
            u64 sb;
            u32 tb;
            carry.carried_at(cl, base + e, sb, tb);
            if (lane * 8 < K_d) {
                gdn_cp16(bs + e * KROW + lane * 16,
                         carry.plane_at<const bf16>(sb, tb, 1) + (long long)h_k * K_d + lane * 8, true);
            }
            if (lane * 4 < V_d) {
                gdn_cp16(bs + CH * KROW + e * UROW + lane * 16,
                         carry.plane_at<const float>(sb, tb, 2) + (long long)tl.h * V_d + lane * 4, true);
            }
            if (lane == 0) {
                gdn_cp4(bs + CH * (KROW + UROW) + e * 4,
                        carry.plane_at<const unsigned char>(sb, tb, 0) + ((2 * (V_h + tl.h)) & ~3), true);
            }
        }
    };
    auto unpack8 = [&](const uint4& raw, float (&f8)[8]) {
        const unsigned* w32 = reinterpret_cast<const unsigned*>(&raw);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float2 f = gdn_unpack(w32[u]);
            f8[2 * u] = f.x;
            f8[2 * u + 1] = f.y;
        }
    };

    // A lane's carried rows split across blocks. A unit is a block's W
    // tiles of one (lane, head); where the grid holds more blocks than there
    // are units, the device sits under-occupied, and a unit whose rows run
    // longer than a chunk splits its chunks over `parts` blocks: block `u`
    // (part 0) keeps the latest chunks, the own row and everything after;
    // each other part streams an earlier range of chunks. Every part sums
    // its range relative to the range's end, publishes `a`, `o` and the
    // range's log-gate total, and counts itself in; the last to arrive
    // decays and adds them all and finishes the tile. No block waits on
    // another. A unit of one chunk, or a grid with no spare block (every
    // fire but a splitting one, `Carry::split` null), runs whole.
    const int units = tiles / W;
    const bool can_split = SPLIT && carry.split != nullptr && units > 0 && static_cast<int>(gridDim.x) > units;
    const int parts_max = can_split ? static_cast<int>(gridDim.x) / units : 1;
    u32* split_count = can_split ? reinterpret_cast<u32*>(carry.split) : nullptr;
    float* split_part = can_split ? reinterpret_cast<float*>(carry.split + 4ull * gridDim.x) : nullptr;
    auto parts_of = [&](int n) { return max(1, min(parts_max, (n + CH - 1) / CH)); };
    // Chunk `j * chunks / parts`: where part boundaries fall.
    auto bound = [&](int chunks, int parts, int j) { return chunks * j / parts; };
    // This block's unit and part: block `u < units` is unit `u`'s part 0;
    // a block past them a later part of unit `(b - units) mod units`.
    int unit = static_cast<int>(blockIdx.x);
    int kpart = 0;
    if (unit >= units) {
        if (!can_split) return;
        const int q = unit - units;
        unit = q % units;
        kpart = q / units + 1;
        if (kpart >= parts_max) return;
    }
    // A part's slot of partial sums: `a`, `o` (V_d each) and its range's
    // log-gate total.
    const int slot_floats = 2 * V_d + 4;

    const int stride = gridDim.x * W;
    int t = (kpart == 0 ? static_cast<int>(blockIdx.x) : unit) * W + warp;
    Tile cur = plan(t);
    issue(cur, 0);
    issue_last(cur, 0);
    gdn_cp_commit();
    for (int it = 0; t < tiles; t += stride, ++it) {
        // Every warp is done with the stages the next prefetches overwrite.
        __syncthreads();
        Tile nxt = plan(t + stride);
        issue(nxt, (it + 1) & 1);
        // A tile of more than a chunk streams its earlier chunks through the
        // other block stage, and prefetches the next tile's last chunk once
        // they are through; else the next tile's comes now.
        const bool streams = cur.n > CH;
        nxt.buf = cur.buf ^ 1;
        if (!streams) issue_last(nxt, nxt.buf);
        gdn_cp_commit();
        // The tile's buffered rows, in chunks of CH: the last chunk came
        // with the state into the block's stage; an earlier chunk is read
        // into the same stage, a warp's rows each.
        int cbuf = cur.buf;
        __shared__ float2 t_dots[CH];
        auto shfl64 = [&](u64 v, int from) {
            const unsigned lo = __shfl_sync(0xffffffffu, static_cast<unsigned>(v), from);
            const unsigned hi = __shfl_sync(0xffffffffu, static_cast<unsigned>(v >> 32), from);
            return (static_cast<u64>(hi) << 32) | lo;
        };
        auto resolve = [&](const CarryLane& cl, int n, int j, u64& slot, u32& tok) {
            slot = 0;
            tok = 0;
            if (j < n) carry.carried_at(cl, j, slot, tok);
        };
        const CarryLane cl = carry.lane(cur.live ? cur.r : 0);
        const int n = cur.n;
        const int chunks = (n + CH - 1) / CH;
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        if (cur.live) {
            const unsigned char* st = ring + (it & 1) * GDN_STREAM_STAGE;
            float s[MR][VEC];
            #pragma unroll
            for (int m = 0; m < MR; ++m) {
                if (16 * m < K_d) {
                    gdn_load8(st + (m * 32 + lane) * 32, s[m]);
                } else {
                    #pragma unroll
                    for (int u = 0; u < VEC; ++u) s[m][u] = 0.f;
                }
            }
            const int h_k = cur.h / group;
            const int commit = cur.commit;
            const bool fold = cur.fold && commit > 0;
            // The own row: q (scaled), k, v, its log-gate and beta.
            const bf16* sq = reinterpret_cast<const bf16*>(st + GDN_STAGE_QK);
            const bf16* sk = reinterpret_cast<const bf16*>(st + GDN_STAGE_QK + 256);
            float qi[MR];
            float ki[MR];
            const float nq = gdn_keys(sq, i0, K_d, q_scale, qi);
            const float nk = gdn_keys(sk, i0, K_d, 1.f, ki);
            float vv[VEC];
            unpack8(*reinterpret_cast<const uint4*>(st + GDN_STAGE_V + (lane & 1) * 16), vv);
            const float* sgate = reinterpret_cast<const float*>(st + GDN_STAGE_G);
            const float glog_n = sgate[0];
            const float beta = sgate[1];
            // The buffered rows read as a linear attention from the committed
            // state.
            float a[VEC];
            float o[VEC];
            #pragma unroll
            for (int u = 0; u < VEC; ++u) {
                a[u] = 0.f;
                o[u] = 0.f;
            }
            // Each row's attention weights against the own row: its keys'
            // dots with the normalized q and k (the warp's key rows, summed
            // over the warp, the rows of a chunk together) and its decay to
            // the own row (the log-gates after it, a suffix scan, and the own
            // row's), formed here, where the own row's q, k and gates are.
            float after = glog_n;
            const float dtb = Elem<bf16>::to_f32(dt_bias[cur.h]);
            const float ea = __expf(a_log[cur.h]);
            // Split: part 0 keeps the latest chunks, from `lo0`; a later part
            // streams its range alone, its decay relative to its range's end.
            const int parts = can_split ? parts_of(n) : 1;
            const bool idle = kpart >= parts;
            const int lo0 = kpart == 0 ? (parts > 1 ? bound(chunks, parts, parts - 1) : 0)
                                       : bound(chunks, parts, max(0, parts - 1 - kpart));
            const int hi0 = kpart == 0 ? chunks : bound(chunks, parts, max(0, parts - kpart));
            // Split, every part's decay is relative to its range's end; the
            // part that comes in last adds the own row's.
            if (parts > 1) after = 0.f;
            if (kpart > 0) {
                if (!idle) {
                    // Its first chunk, in place of the last the prefetch staged.
                    issue_rows(cur, cl, CH * (hi0 - 1), cbuf);
                    gdn_cp_commit();
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                }
                __syncthreads();
            }
            // The log-gates of the range's first chunk (lane e its row e):
            // where the range starts at row 0, the fold rows lie in it.
            float glog0 = 0.f;
            for (int c = idle ? -1 : hi0 - 1; c >= lo0; --c) {
                const int base = CH * c;
                // The chunk before this one streams into the other stage.
                if (c > lo0) {
                    issue_rows(cur, cl, CH * (c - 1), cbuf ^ 1);
                    gdn_cp_commit();
                }
                const unsigned char* bs = bring + cbuf * BSTAGE;
                const int rows = min(CH, n - base);
                const bf16* kst = reinterpret_cast<const bf16*>(bs);
                const float* ust = reinterpret_cast<const float*>(bs + CH * KROW);
                const unsigned* ast = reinterpret_cast<const unsigned*>(bs + CH * (KROW + UROW));
                // A warp a row (row e by warp e mod W) sums the row's keys
                // against the own row's raw q and k, four elements a lane,
                // into the block's table once; every warp reads it.
                {
                    float oq[4] = {0.f, 0.f, 0.f, 0.f};
                    float ok[4] = {0.f, 0.f, 0.f, 0.f};
                    if (4 * lane < K_d) {
                        const uint2 qr = *reinterpret_cast<const uint2*>(sq + 4 * lane);
                        const uint2 kr = *reinterpret_cast<const uint2*>(sk + 4 * lane);
                        const float2 q0 = gdn_unpack(qr.x), q1 = gdn_unpack(qr.y);
                        const float2 k0 = gdn_unpack(kr.x), k1 = gdn_unpack(kr.y);
                        oq[0] = q0.x; oq[1] = q0.y; oq[2] = q1.x; oq[3] = q1.y;
                        ok[0] = k0.x; ok[1] = k0.y; ok[2] = k1.x; ok[3] = k1.y;
                    }
                    constexpr int OWN = (CH + W - 1) / W;
                    float sums[OWN][3];
                    #pragma unroll
                    for (int i = 0; i < OWN; ++i) {
                        const int r_ = warp + W * i;
                        sums[i][0] = 0.f;
                        sums[i][1] = 0.f;
                        sums[i][2] = 0.f;
                        if (r_ < rows && 4 * lane < K_d) {
                            const uint2 kr = *reinterpret_cast<const uint2*>(kst + r_ * (KROW / 2) + 4 * lane);
                            const float2 k0 = gdn_unpack(kr.x), k1 = gdn_unpack(kr.y);
                            const float kv[4] = {k0.x, k0.y, k1.x, k1.y};
                            #pragma unroll
                            for (int x = 0; x < 4; ++x) {
                                sums[i][0] += kv[x] * oq[x];
                                sums[i][1] += kv[x] * ok[x];
                                sums[i][2] += kv[x] * kv[x];
                            }
                        }
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        #pragma unroll
                        for (int i = 0; i < OWN; ++i) {
                            #pragma unroll
                            for (int v = 0; v < 3; ++v) sums[i][v] += __shfl_xor_sync(0xffffffffu, sums[i][v], off);
                        }
                    }
                    if (lane == 0) {
                        #pragma unroll
                        for (int i = 0; i < OWN; ++i) {
                            const int r_ = warp + W * i;
                            if (r_ < rows) {
                                const float nj = rsqrtf(sums[i][2] + 1e-6f);
                                t_dots[r_] = make_float2(sums[i][0] * nj * nq, sums[i][1] * nj * nk);
                            }
                        }
                    }
                }
                __syncthreads();
                float glog = 0.f;
                float dq = 0.f;
                float dk = 0.f;
                if (lane < rows) {
                    const unsigned word = ast[lane];
                    const unsigned half = ((V_h + cur.h) & 1) ? (word >> 16) : (word & 0xffffu);
                    const float av = __uint_as_float(half << 16);
                    const float z = av + dtb;
                    const float sp = (z > 20.f) ? z : log1pf(__expf(z));
                    glog = -ea * sp;
                    const float2 dd = t_dots[lane];
                    dq = dd.x;
                    dk = dd.y;
                }
                glog0 = glog;
                float later = glog;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const float down = __shfl_down_sync(0xffffffffu, later, off);
                    if (lane + off < 32) later += down;
                }
                const float total = __shfl_sync(0xffffffffu, later, 0);
                float ca = 0.f;
                float co = 0.f;
                if (lane < rows) {
                    const float w = __expf(after + later - glog);
                    ca = w * dk;
                    co = w * dq;
                }
                after += total;
                #pragma unroll 4
                for (int e = 0; e < rows; ++e) {
                    const float cae = __shfl_sync(0xffffffffu, ca, e);
                    const float coe = __shfl_sync(0xffffffffu, co, e);
                    const float4* ue = reinterpret_cast<const float4*>(ust + e * (UROW / 4) + cur.j0);
                    const float4 u0 = ue[0];
                    const float4 u1 = ue[1];
                    const float uu[VEC] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
                    #pragma unroll
                    for (int u = 0; u < VEC; ++u) {
                        a[u] += cae * uu[u];
                        o[u] += coe * uu[u];
                    }
                }
                if (c > lo0) {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                    __syncthreads();
                    cbuf ^= 1;
                }
            }
            // Split: each part lands its partial sums and its range's
            // log-gate total and counts itself in; the one that comes in last
            // (no block waits on another) adds every part's sums, each decayed
            // from its range's end to the own row (the log-gates of the rows
            // after it, the own row's among them), and finishes the tile.
            bool finish = !idle;
            if (parts > 1) {
                __shared__ int s_last;
                if (!idle) {
                    float* pa = split_part + (long long)(kpart * units + unit) * slot_floats;
                    if (lane < 2) {
                        #pragma unroll
                        for (int u = 0; u < VEC; ++u) {
                            pa[cur.j0 + u] = a[u];
                            pa[V_d + cur.j0 + u] = o[u];
                        }
                    }
                    if (threadIdx.x == 0) pa[2 * V_d] = after;
                    __threadfence();
                }
                __syncthreads();
                if (threadIdx.x == 0) {
                    s_last = 0;
                    if (!idle) {
                        const u32 before = atomicAdd(split_count + unit, 1u);
                        if (before == static_cast<u32>(parts - 1)) {
                            split_count[unit] = 0u;
                            __threadfence();
                            s_last = 1;
                        }
                    }
                }
                __syncthreads();
                finish = s_last != 0;
                if (finish) {
                    float off = glog_n;
                    #pragma unroll
                    for (int u = 0; u < VEC; ++u) {
                        a[u] = 0.f;
                        o[u] = 0.f;
                    }
                    for (int k = 0; k < parts; ++k) {
                        const float* pk = split_part + (long long)(k * units + unit) * slot_floats;
                        const float decay = __expf(off);
                        #pragma unroll
                        for (int u = 0; u < VEC; ++u) {
                            a[u] += decay * __ldcg(pk + cur.j0 + u);
                            o[u] += decay * __ldcg(pk + V_d + cur.j0 + u);
                        }
                        off += __ldcg(pk + 2 * V_d);
                    }
                    after = off;
                }
            }
            if (finish) {
            const float g0 = __expf(after);
            // The state's part: S^T k and S^T q over the tile, decayed to the
            // own row.
            float xq[VEC];
            float xk[VEC];
            #pragma unroll
            for (int u = 0; u < VEC; ++u) {
                xq[u] = 0.f;
                xk[u] = 0.f;
            }
            #pragma unroll
            for (int m = 0; m < MR; ++m) {
                #pragma unroll
                for (int u = 0; u < VEC; ++u) {
                    xq[u] += s[m][u] * qi[m];
                    xk[u] += s[m][u] * ki[m];
                }
            }
            gdn_rows_sum(xq);
            gdn_rows_sum(xk);
            #pragma unroll
            for (int u = 0; u < VEC; ++u) {
                a[u] += g0 * xk[u];
                o[u] += g0 * xq[u];
            }
            // The carried rows the lane commits fold into the state: those of
            // the first chunk from the stage that still holds it (where this
            // block's range starts at row 0), their gates as the attention
            // formed them; any past it through the lane's pages.
            const int folded = fold ? min(commit, n) : 0;
            const int staged = !idle && lo0 == 0 ? min(folded, CH) : 0;
            {
                const unsigned char* bs = bring + cbuf * BSTAGE;
                const bf16* kst = reinterpret_cast<const bf16*>(bs);
                const float* ust = reinterpret_cast<const float*>(bs + CH * KROW);
                for (int e = 0; e < staged; ++e) {
                    const float g = __expf(__shfl_sync(0xffffffffu, glog0, e));
                    float kj[MR];
                    gdn_keys(kst + e * (KROW / 2), i0, K_d, 1.f, kj);
                    float uu[VEC];
                    gdn_load8(ust + e * (UROW / 4) + cur.j0, uu);
                    gdn_fold_row(s, g, kj, uu);
                }
            }
            for (int base = staged; base < folded; base += 32) {
                u64 slot;
                u32 tok;
                resolve(cl, folded, base + lane, slot, tok);
                const float glog = slot != 0
                    ? gdn_log_gate(carry.plane_at<const bf16>(slot, tok, 0), cur.h, V_h, dt_bias, a_log)
                    : 0.f;
                const int rows = min(32, folded - base);
                for (int e = 0; e < rows; ++e) {
                    const u64 se = shfl64(slot, e);
                    const u32 te = __shfl_sync(0xffffffffu, tok, e);
                    const float g = __expf(__shfl_sync(0xffffffffu, glog, e));
                    float kj[MR];
                    gdn_keys(carry.plane_at<const bf16>(se, te, 1) + (long long)h_k * K_d, i0, K_d, 1.f, kj);
                    float uu[VEC];
                    gdn_load8(carry.plane_at<const float>(se, te, 2) + (long long)cur.h * V_d + cur.j0, uu);
                    gdn_fold_row(s, g, kj, uu);
                }
            }
            float kq = 0.f;
            #pragma unroll
            for (int m = 0; m < MR; ++m) kq += ki[m] * qi[m];
            kq = 0.5f * warp_sum(kq);
            float un[VEC];
            #pragma unroll
            for (int u = 0; u < VEC; ++u) {
                un[u] = beta * (vv[u] - a[u]);
                o[u] += kq * un[u];
            }
            if (lane < 2) {
                if (cur.own) {
                    float* dst = carry.plane_at<float>(cur.own_slot, cur.own_tok, 2);
                    float4* d4 = reinterpret_cast<float4*>(dst + (long long)cur.h * V_d + cur.j0);
                    d4[0] = make_float4(un[0], un[1], un[2], un[3]);
                    d4[1] = make_float4(un[4], un[5], un[6], un[7]);
                }
            }
            if (fold) {
                if (commit == n + 1) gdn_fold_row(s, __expf(glog_n), ki, un);
                #pragma unroll
                for (int m = 0; m < MR; ++m) {
                    if (16 * m >= K_d) break;
                    gdn_store8(cur.cell + (long long)(i0 + 16 * m) * V_d, s[m]);
                }
            }
            if (lane < 2) {
                float4* dst = reinterpret_cast<float4*>(
                    out + ((long long)cur.r * V_h + cur.h) * V_d + cur.j0);
                dst[0] = make_float4(o[0], o[1], o[2], o[3]);
                dst[1] = make_float4(o[4], o[5], o[6], o[7]);
            }
            // The head's first tile lands the own row's `[b | a]` pair.
            if ((cur.j0 & ~15) == 0 && lane < 2) {
                if (cur.own) {
                    bf16* dst = carry.plane_at<bf16>(cur.own_slot, cur.own_tok, 0);
                    const int at = lane * V_h + cur.h;
                    dst[at] = ba[(long long)cur.r * 2 * V_h + at];
                }
            }
            }
        }
        // The next tile's last chunk, into the stage the streamed chunks
        // left free.
        if (streams) {
            nxt.buf = cbuf ^ 1;
            issue_last(nxt, nxt.buf);
            gdn_cp_commit();
        }
        __syncwarp();
        cur = nxt;
    }
    gdn_cp_wait_all();
}

template <int W, bool SPLIT>
__global__ void __launch_bounds__(W * 32) gdn_step_carried(
    const bf16* __restrict__ qkv_post,
    const float* __restrict__ gates,
    const bf16* __restrict__ ba,
    const bf16* __restrict__ dt_bias,
    const float* __restrict__ a_log,
    StateRows rows,
    float* __restrict__ out,
    int K_h, int V_h, int K_d, int V_d, int conv_dim,
    float q_scale,
    bool write_state,
    const u8* __restrict__ write_state_mask,
    int tiles,
    Carry carry,
    FireWindow win) {
    windowed<&gdn_step_carried_rows<W, SPLIT>>(
        win, by_rows(qkv_post, conv_dim), by_rows(gates, 2 * V_h), by_rows(ba, 2 * V_h), dt_bias,
        a_log, rows, by_rows(out, V_h * V_d), K_h, V_h, K_d, V_d, conv_dim, q_scale, write_state,
        by_lanes(write_state_mask), tiles, carry);
}

// A lane's eight columns of a row's values, widened.
template <class T>
__device__ __forceinline__ void gdn_values8(const T* __restrict__ p, float (&v)[8])
{
    if constexpr (sizeof(T) == 2) {
        const uint4 raw = *reinterpret_cast<const uint4*>(p);
        const T* e = reinterpret_cast<const T*>(&raw);
        #pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = Elem<T>::to_f32(e[u]);
    } else {
        gdn_load8(p, v);
    }
}

// `gdn_step_carried` over rows of any element, which its packed stages do not
// hold: a warp's tile folds the lane's carried rows in order by their stored
// keys and corrected values, then steps its own row. The state is stored as
// it stands at the lane's commit length; the own row's `[b | a]` and
// corrected value land in its buffer. Grid (value tiles / W, rows).
template <int W, class T>
__device__ __forceinline__ void gdn_step_carried_plain_rows(
    Live live,
    const T* __restrict__ qkv_post,
    const float* __restrict__ gates,
    const T* __restrict__ ba,
    const T* __restrict__ dt_bias,
    const float* __restrict__ a_log,
    StateRows rows,
    float* __restrict__ out,
    int K_h, int V_h, int K_d, int V_d, int conv_dim,
    float q_scale,
    bool write_state,
    const u8* __restrict__ write_state_mask,
    Carry carry)
{
    constexpr int MR = 8;
    constexpr int VEC = 8;
    const int lane = threadIdx.x & 31;
    const int i0 = lane >> 1;
    const int vts = V_d / 16;
    const int group = V_h / K_h;
    const int K_dim = K_h * K_d;
    const int r = blockIdx.y;
    if (live.past(r)) return;
    const int tile = blockIdx.x * W + (threadIdx.x >> 5);
    if (tile >= V_h * vts) return;
    const int vt = tile % vts;
    const int h = tile / vts;
    const int h_k = h / group;
    const int j0 = vt * 16 + (lane & 1) * VEC;
    const long long at = r;
    const i32* rid = rows.row(r);
    if (rid[0] < 0) return;
    const CarryLane cl = carry.lane(r);
    const int n = carry.carried(cl);
    const int commit = folds(write_state, write_state_mask, r) ? carry.commit(r, n + 1) : 0;
    float* cell = rows.atom<float>(rid, h, (long long)K_d * V_d) + j0;
    float s[MR][VEC];
    #pragma unroll
    for (int m = 0; m < MR; ++m) {
        if (16 * m < K_d) {
            gdn_load8(cell + (long long)(i0 + 16 * m) * V_d, s[m]);
        } else {
            #pragma unroll
            for (int u = 0; u < VEC; ++u) s[m][u] = 0.f;
        }
    }
    auto store = [&]() {
        #pragma unroll
        for (int m = 0; m < MR; ++m) {
            if (16 * m < K_d) gdn_store8(cell + (long long)(i0 + 16 * m) * V_d, s[m]);
        }
    };
    float ki[MR];
    float uu[VEC];
    for (int j = 0; j < n; ++j) {
        gdn_keys(carry.carried_row<T>(cl, j, 1) + (long long)h_k * K_d, i0, K_d, 1.f, ki);
        gdn_load8(carry.carried_row<float>(cl, j, 2) + (long long)h * V_d + j0, uu);
        gdn_fold_row(s, __expf(gdn_log_gate(carry.carried_row<T>(cl, j, 0), h, V_h, dt_bias, a_log)), ki, uu);
        if (j + 1 == commit) store();
    }

    const T* row = qkv_post + at * conv_dim;
    const float* gr = gates + at * 2 * V_h;
    const float g = __expf(gr[h]);
    const float beta = gr[V_h + h];
    float qi[MR];
    float vv[VEC];
    float xk[VEC];
    float o[VEC];
    gdn_keys(row + (long long)h_k * K_d, i0, K_d, q_scale, qi);
    gdn_keys(row + K_dim + (long long)h_k * K_d, i0, K_d, 1.f, ki);
    gdn_values8(row + 2 * K_dim + (long long)h * V_d + j0, vv);
    #pragma unroll
    for (int u = 0; u < VEC; ++u) xk[u] = o[u] = 0.f;
    #pragma unroll
    for (int m = 0; m < MR; ++m) {
        #pragma unroll
        for (int u = 0; u < VEC; ++u) xk[u] += s[m][u] * ki[m];
    }
    gdn_rows_sum(xk);
    #pragma unroll
    for (int u = 0; u < VEC; ++u) uu[u] = beta * (vv[u] - g * xk[u]);
    gdn_fold_row(s, g, ki, uu);
    #pragma unroll
    for (int m = 0; m < MR; ++m) {
        #pragma unroll
        for (int u = 0; u < VEC; ++u) o[u] += s[m][u] * qi[m];
    }
    gdn_rows_sum(o);
    if (commit == n + 1) store();
    if (lane < 2) {
        gdn_store8(out + (at * V_h + h) * V_d + j0, o);
        if (float* dst = carry.own_row<float>(cl, 0, 2)) gdn_store8(dst + (long long)h * V_d + j0, uu);
        // The head's first tile lands the own row's `[b | a]` pair.
        if (vt == 0) {
            if (T* dst = carry.own_row<T>(cl, 0, 0)) {
                dst[lane * V_h + h] = ba[at * 2 * V_h + lane * V_h + h];
            }
        }
    }
}

template <int W, class T>
__global__ void __launch_bounds__(W * 32) gdn_step_carried_plain(
    const T* __restrict__ qkv_post,
    const float* __restrict__ gates,
    const T* __restrict__ ba,
    const T* __restrict__ dt_bias,
    const float* __restrict__ a_log,
    StateRows rows,
    float* __restrict__ out,
    int K_h, int V_h, int K_d, int V_d, int conv_dim,
    float q_scale,
    bool write_state,
    const u8* __restrict__ write_state_mask,
    Carry carry,
    FireWindow win)
{
    windowed<&gdn_step_carried_plain_rows<W, T>>(
        win, by_rows(qkv_post, conv_dim), by_rows(gates, 2 * V_h), by_rows(ba, 2 * V_h), dt_bias,
        a_log, rows, by_rows(out, V_h * V_d), K_h, V_h, K_d, V_d, conv_dim, q_scale, write_state,
        by_lanes(write_state_mask), carry);
}

// The buffered rows a chunked fire's lanes land past their commit, made
// ready for a later decode's linear attention: each row's corrected value
// `u` (plane 2) and its keys (plane 1), from the state as the fire left it
// (folded through the lane's commit, or as it stood where the lane folds
// nothing), stepping the lane's rows past the commit in order (a carried
// one by its stored `u`, an own one forming its `u`). The state stays as it
// was. A warp a 16-column tile of a (lane, head), the own rows' `q k v`
// rows (`qkv_post`) and gates read where the fire lays them: the lane's
// extended rows (`ext`: row `RsLane::ext + j`) or its own rows
// (`qo_indptr`, the window's row offset `win[1]`).
template <int W, class T>
__device__ __forceinline__ void gdn_tail_corrected_rows(
    Live live, const T* __restrict__ qkv_post, const float* __restrict__ gates,
    const T* __restrict__ dt_bias, const float* __restrict__ a_log, StateRows rows,
    const u32* __restrict__ qo_indptr, bool ext, int K_h, int V_h, int K_d, int V_d, int conv_dim,
    bool write_state, const u8* __restrict__ write_state_mask, int lanes_stated, Carry carry) {
    pdl_wait();
    pdl_launch();
    constexpr int MR = 8;
    constexpr int VEC = 8;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int i0 = lane >> 1;
    const int vts = V_d / 16;
    const int group = V_h / K_h;
    const int K_dim = K_h * K_d;
    const int lanes = static_cast<int>(live.lanes(lanes_stated));
    const int r = blockIdx.y;
    if (r >= lanes) return;
    const int tile = blockIdx.x * W + warp;
    if (tile >= V_h * vts) return;
    const int vt = tile % vts;
    const int h = tile / vts;
    const int h_k = h / group;
    const int j0 = vt * 16 + (lane & 1) * VEC;
    const CarryLane cl = carry.lane(r);
    if (cl.at == CARRY_NONE) return;
    const i32* rid = rows.row(r);
    if (rid[0] < 0) return;
    const int n = carry.carried(cl);
    const int own = static_cast<int>(qo_indptr[r + 1] - qo_indptr[r]);
    const int run = n + own;
    const int start = folds(write_state, write_state_mask, r) ? carry.commit(r, run) : 0;
    if (start >= run) return;
    const float* cell = rows.atom<float>(rid, h, (long long)K_d * V_d) + j0;
    float s[MR][VEC];
    #pragma unroll
    for (int m = 0; m < MR; ++m) {
        if (16 * m < K_d) {
            gdn_load8(cell + (long long)(i0 + 16 * m) * V_d, s[m]);
        } else {
            #pragma unroll
            for (int u = 0; u < VEC; ++u) s[m][u] = 0.f;
        }
    }
    for (int j = start; j < run; ++j) {
        float ki[MR];
        float uu[VEC];
        float g;
        if (j < n) {
            gdn_keys(carry.carried_row<T>(cl, j, 1) + (long long)h_k * K_d, i0, K_d, 1.f, ki);
            gdn_load8(carry.carried_row<float>(cl, j, 2) + (long long)h * V_d + j0, uu);
            g = __expf(gdn_log_gate(carry.carried_row<T>(cl, j, 0), h, V_h, dt_bias, a_log));
        } else {
            const int e = j - n;
            const long long at = ext ? static_cast<long long>(cl.ext) + j
                                     : qo_indptr[r] + e;
            const T* row = qkv_post + at * conv_dim;
            const T* krow = row + K_dim + (long long)h_k * K_d;
            gdn_keys(krow, i0, K_d, 1.f, ki);
            // The key head's first tile lands the row's keys.
            if (vt == 0 && h % group == 0 && (lane & 1) == 0) {
                if (T* dst = carry.own_row<T>(cl, e, 1)) {
                    #pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        if (16 * m < K_d) dst[(long long)h_k * K_d + i0 + 16 * m] = krow[i0 + 16 * m];
                    }
                }
            }
            const float* gr = gates + at * 2 * V_h;
            const float glog = gr[h];
            const float beta = gr[V_h + h];
            g = __expf(glog);
            float vv[VEC];
            gdn_values8(row + 2 * K_dim + (long long)h * V_d + j0, vv);
            float xk[VEC];
            #pragma unroll
            for (int u = 0; u < VEC; ++u) xk[u] = 0.f;
            #pragma unroll
            for (int m = 0; m < MR; ++m) {
                #pragma unroll
                for (int u = 0; u < VEC; ++u) xk[u] += s[m][u] * ki[m];
            }
            gdn_rows_sum(xk);
            #pragma unroll
            for (int u = 0; u < VEC; ++u) uu[u] = beta * (vv[u] - g * xk[u]);
            if (lane < 2) {
                if (float* dst = carry.own_row<float>(cl, e, 2)) {
                    float4* d4 = reinterpret_cast<float4*>(dst + (long long)h * V_d + j0);
                    d4[0] = make_float4(uu[0], uu[1], uu[2], uu[3]);
                    d4[1] = make_float4(uu[4], uu[5], uu[6], uu[7]);
                }
            }
        }
        gdn_fold_row(s, g, ki, uu);
    }
}

template <int W, class T>
__global__ void __launch_bounds__(W * 32) gdn_tail_corrected(
    const T* __restrict__ qkv_post,
    const float* __restrict__ gates,
    const T* __restrict__ dt_bias,
    const float* __restrict__ a_log,
    StateRows rows,
    const u32* __restrict__ qo_indptr,
    bool ext,
    int K_h, int V_h, int K_d, int V_d, int conv_dim,
    bool write_state,
    const u8* __restrict__ write_state_mask,
    int lanes_stated,
    Carry carry,
    FireWindow win) {
    windowed<&gdn_tail_corrected_rows<W, T>>(
        win, by_rows(qkv_post, ext ? 0 : conv_dim), by_rows(gates, ext ? 0 : 2 * V_h), dt_bias,
        a_log, rows, qo_indptr, ext, K_h, V_h, K_d, V_d, conv_dim, write_state,
        by_lanes(write_state_mask), lanes_stated, carry);
}

// A beam group's fold of its gated-delta state: its
// fold rows (gates from `[b | a]`, keys and `u`: planes 0, 1 and 2, through
// the representative lane's pages) folded in order as a decode step folds a
// token, `S <- g S + k^ u^T`, and the state stored
// once. A block a head, folding the groups in turn (the folding ones lead the
// table; the first of no rows ends it), a warp a value tile (sixteen columns,
// `gdn_step_fused`'s layout).
template <class T>
__global__ void __launch_bounds__(256) gdn_fold(
    StateRows rows,
    const T* __restrict__ dt_bias,
    const float* __restrict__ a_log,
    int K_h, int V_h, int K_d, int V_d,
    Carry carry,
    const GroupFold* __restrict__ folds,
    int groups)
{
    pdl_wait();
    pdl_launch();
    constexpr int MR = 8;
    constexpr int VEC = 8;
    const int h = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int i0 = lane >> 1;
    const int vts = V_d / 16;
    const int h_k = h / (V_h / K_h);
    for (int g = 0; g < groups; ++g) {
        const GroupFold f = folds[g];
        const int n = static_cast<int>(f.rows);
        if (n <= 0) break;
        const int rl = static_cast<int>(f.lane);
        const i32* rid = rows.row(rl);
        if (rid[0] < 0) continue;
        const CarryLane cl = carry.lane(rl);
        for (int vt = warp; vt < vts; vt += warps) {
            const int j0 = vt * 16 + (lane & 1) * VEC;
            float* cell = rows.atom<float>(rid, h, (long long)K_d * V_d) + j0;
            float s[MR][VEC];
            #pragma unroll
            for (int m = 0; m < MR; ++m) {
                if (16 * m < K_d) {
                    gdn_load8(cell + (long long)(i0 + 16 * m) * V_d, s[m]);
                } else {
                    #pragma unroll
                    for (int u = 0; u < VEC; ++u) s[m][u] = 0.f;
                }
            }
            for (int j = 0; j < n; ++j) {
                u64 slot;
                u32 tok;
                carry.fold_at(cl, f.fold_off, j, slot, tok);
                float ki[MR];
                gdn_keys(carry.plane_at<const T>(slot, tok, 1) + (long long)h_k * K_d, i0, K_d, 1.f, ki);
                const float gj = __expf(gdn_log_gate(carry.plane_at<const T>(slot, tok, 0), h, V_h, dt_bias, a_log));
                float uu[VEC];
                gdn_load8(carry.plane_at<const float>(slot, tok, 2) + (long long)h * V_d + j0, uu);
                gdn_fold_row(s, gj, ki, uu);
            }
            #pragma unroll
            for (int m = 0; m < MR; ++m) {
                if (16 * m >= K_d) break;
                gdn_store8(cell + (long long)(i0 + 16 * m) * V_d, s[m]);
            }
        }
    }
}

// `x`'s `K_d` channels L2-normed (FLA's `use_qk_l2norm_in_kernel`) and
// scaled into `dst`, by one warp.
template <class T>
__device__ __forceinline__ void gdp_norm(
    const T* __restrict__ x, float* __restrict__ dst, int K_d, float scale)
{
    float sum = 0.f;
    for (int i = threadIdx.x; i < K_d; i += 32) {
        const float v = Elem<T>::to_f32(x[i]);
        sum += v * v;
    }
    const float inv = rsqrtf(warp_sum(sum) + 1e-6f) * scale;
    for (int i = threadIdx.x; i < K_d; i += 32) dst[i] = Elem<T>::to_f32(x[i]) * inv;
}

// One row of the gated delta product through a warp's state columns `s`
// (`BK` keys of one value column a lane): its decay, then its `n` updates in
// order, each key `sk + j K_d` (normed) and `delta = beta (v - s^T k)` its
// corrected value `u`, which `u_out` (where given) keeps, `n` a lane.
template <int BK, class T>
__device__ __forceinline__ void gdp_step(float (&s)[BK], float decay, const float* __restrict__ sk,
                                         int K_d, int n, const T* __restrict__ v, long long v_step,
                                         const float* __restrict__ beta, float* __restrict__ u_out)
{
    #pragma unroll
    for (int k = 0; k < BK; ++k) s[k] *= decay;
    for (int j = 0; j < n; ++j) {
        const float* kj = sk + j * K_d;
        float kv = 0.f;
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            if (k < K_d) kv += s[k] * kj[k];
        }
        const float delta = beta[j] * (Elem<T>::to_f32(v[j * v_step]) - kv);
        if (u_out != nullptr) u_out[j] = delta;
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            if (k < K_d) s[k] += kj[k] * delta;
        }
    }
}

// A buffered row of the gated delta product folded into a warp's state
// columns by what it keeps (`Carry` planes 0, 1 and 2: its gates, its `n`
// keys a key head, raw, and its `n` corrected values a value head): `S <- g
// S + sum_j k_j u_j^T`, as its own step folded it. The keys are normed into
// `sk` by the warp.
template <int BK, class T>
__device__ __forceinline__ void gdp_replay(float (&s)[BK], bool live, const float* __restrict__ g,
                                           const T* __restrict__ keys, const float* __restrict__ u,
                                           float* __restrict__ sk, int h, int h_k, int K_d, int V_d,
                                           int n, int v_idx)
{
    for (int j = 0; j < n; ++j) {
        gdp_norm(keys + ((long long)h_k * n + j) * K_d, sk + j * K_d, K_d, 1.f);
    }
    __syncwarp();
    if (live) {
        const float decay = __expf(g[h]);
        #pragma unroll
        for (int k = 0; k < BK; ++k) s[k] *= decay;
        for (int j = 0; j < n; ++j) {
            const float* kj = sk + j * K_d;
            const float uj = u[((long long)h * n + j) * V_d + v_idx];
            #pragma unroll
            for (int k = 0; k < BK; ++k) {
                if (k < K_d) s[k] += kj[k] * uj;
            }
        }
    }
    __syncwarp();
}

template <int BK>
__device__ __forceinline__ void gdp_store(float* __restrict__ at, const float (&s)[BK], int K_d,
                                          int V_d, int v_idx)
{
    #pragma unroll
    for (int k = 0; k < BK; ++k) {
        if (k < K_d) at[(long long)k * V_d + v_idx] = s[k];
    }
}

// The gated delta product: each row decays a head's state once, then folds
// its `n` updates in order (`k` and `v` hold `n` heads' worth a head, `beta`
// `n` a head, each head's run together), and reads the state after the last
// by its `q`. A warp owns 32 value columns of a (lane, head), the column's
// state held whole. `K_d` is at most `BK`.
//
// A decode step (no `qo_indptr`, a lane a row) first folds the rows its lane
// carries (`Carry`: their gates, keys and corrected values from its buffer),
// then steps its own; a prompt or an extended run (`qo_indptr`: the lane's
// carried rows replayed ahead of its own, `ext`) steps each lane's rows in
// order. The state stores after the lane's commit (`commit_len`, the whole
// run where none), where the lane folds; a snapshot lands the state after
// its row (prompt rows, before the commit). A decode step's own row, and
// each own row of a prompt or run past the commit (every one, where the
// lane folds none), lands in the lane's buffer: its keys (raw, `n` a key
// head) and corrected values, and a decode step's its gates.
template <typename OutT, int BK, class Q>
__device__ __forceinline__ void gdn_product_rows(
    Live live, const Q* __restrict__ qkv, const float* __restrict__ gates, StateRows rows,
    const u32* __restrict__ qo_indptr, OutT* __restrict__ out, int K_h, int V_h, int K_d, int V_d,
    int n, int conv_dim, float q_scale, bool write_state, const u8* __restrict__ write_state_mask,
    const int* __restrict__ commit_len, const int* __restrict__ snap,
    const int* __restrict__ snap_rows, const int* __restrict__ snap_slots, Carry carry, bool ext) {
    const int r = blockIdx.y;
    const int h = blockIdx.z;
    const int v_idx = blockIdx.x * 32 + threadIdx.x;
    const bool inside = v_idx < V_d;
    const bool decode = qo_indptr == nullptr;
    int t0 = r;
    int T = 1;
    if (decode) {
        if (live.past(r)) return;
    } else {
        if (live.past_lane(r)) return;
        t0 = static_cast<int>(qo_indptr[r]);
        T = static_cast<int>(qo_indptr[r + 1]) - t0;
    }
    if (T <= 0) return;
    const i32* rid = rows.row(r);
    if (rid[0] < 0) return;
    const bool fold = folds(write_state, write_state_mask, r);
    const int h_k = h / (V_h / K_h);
    float* state = rows.atom<float>(rid, h, (long long)K_d * V_d);
    const CarryLane cl = carry.lane(r);
    const bool buffers = carry.lanes != nullptr && cl.at != CARRY_NONE;
    // The rows the lane carries: folded from its buffer ahead of a decode
    // step's own row, or the head of an extended run.
    const int carried = carry.lanes != nullptr ? carry.carried(cl) : 0;
    const int lead = decode ? carried : 0;
    const int skip = decode || ext ? carried : 0;
    const int run = lead + T;
    int commit = run;
    if (commit_len != nullptr) {
        commit = commit_len[r];
        if (commit > run) commit = run;
        if (commit < 0) commit = 0;
    }
    Snaps sn = decode ? Snaps{0, 0} : snaps_of(snap, r);

    extern __shared__ float smem[];
    float* sq = smem;
    float* sk = smem + K_d;

    float s[BK];
    #pragma unroll
    for (int k = 0; k < BK; ++k) {
        s[k] = (inside && k < K_d) ? state[(long long)k * V_d + v_idx] : 0.f;
    }
    for (int j = 0; j < lead; ++j) {
        gdp_replay<BK>(s, inside, carry.carried_row<float>(cl, j, 0), carry.carried_row<Q>(cl, j, 1),
                       carry.carried_row<float>(cl, j, 2), sk, h, h_k, K_d, V_d, n, v_idx);
        if (inside && fold && j + 1 == commit) gdp_store<BK>(state, s, K_d, V_d, v_idx);
    }
    const int k_at = K_h * K_d;
    const int v_at = k_at + K_h * n * K_d;
    const int gw = V_h * (1 + n);
    constexpr int NMAX = 8;
    for (int t = 0; t < T; ++t) {
        const int at = lead + t;
        const long long row = t0 + t;
        const Q* x = qkv + row * conv_dim;
        gdp_norm(x + (long long)h_k * K_d, sq, K_d, q_scale);
        for (int j = 0; j < n; ++j) {
            gdp_norm(x + k_at + ((long long)h_k * n + j) * K_d, sk + j * K_d, K_d, 1.f);
        }
        __syncwarp();
        const float* g = gates + row * gw;
        // Where the row lands in the lane's buffer: a decode step's own row,
        // or an own row past the commit (every one, where the lane folds
        // none).
        const int e = at - skip;
        const bool lands = buffers && e >= 0 && (decode || !fold || at >= commit);
        float u[NMAX];
        if (inside) {
            gdp_step<BK>(s, __expf(g[h]), sk, K_d, n, x + v_at + (long long)h * n * V_d + v_idx, V_d,
                         g + V_h + h * n, lands ? u : nullptr);
            float o = 0.f;
            #pragma unroll
            for (int k = 0; k < BK; ++k) {
                if (k < K_d) o += s[k] * sq[k];
            }
            out[(row * V_h + h) * V_d + v_idx] = Elem<OutT>::from_f32(o);
        }
        if (lands) {
            if (inside) {
                float* du = carry.own_row<float>(cl, e, 2) + (long long)h * n * V_d + v_idx;
                for (int j = 0; j < n; ++j) du[(long long)j * V_d] = u[j];
            }
            // The key head's first value head and tile land its raw keys;
            // a decode step's value head its gates.
            if (blockIdx.x == 0) {
                if (h % (V_h / K_h) == 0) {
                    Q* dk = carry.own_row<Q>(cl, e, 1) + (long long)h_k * n * K_d;
                    const Q* sk_raw = x + k_at + (long long)h_k * n * K_d;
                    for (int i = threadIdx.x; i < n * K_d; i += 32) dk[i] = sk_raw[i];
                }
                if (decode) {
                    float* dg = carry.own_row<float>(cl, e, 0);
                    if (threadIdx.x == 0) dg[h] = g[h];
                    for (int j = threadIdx.x; j < n; j += 32) dg[V_h + h * n + j] = g[V_h + h * n + j];
                }
            }
        }
        if (inside && at < commit && sn.e0 < sn.e1 && snap_rows[sn.e0] == at + 1) {
            if (fold) {
                gdp_store<BK>(rows.atom<float>(snap_slots + (long long)sn.e0 * rows.pieces, h,
                                                        (long long)K_d * V_d),
                                      s, K_d, V_d, v_idx);
            }
        }
        if (sn.e0 < sn.e1 && snap_rows[sn.e0] == at + 1) ++sn.e0;
        if (inside && fold && at + 1 == commit) gdp_store<BK>(state, s, K_d, V_d, v_idx);
        __syncwarp();
    }
}

template <typename OutT, int BK, class Q>
__global__ void __launch_bounds__(32) gdn_product(
    const Q* __restrict__ qkv,
    const float* __restrict__ gates,
    StateRows rows,
    const u32* __restrict__ qo_indptr,
    OutT* __restrict__ out,
    int K_h, int V_h, int K_d, int V_d, int n, int conv_dim,
    float q_scale,
    bool write_state,
    const u8* __restrict__ write_state_mask,
    const int* __restrict__ commit_len,
    const int* __restrict__ snap,
    const int* __restrict__ snap_rows,
    const int* __restrict__ snap_slots,
    Carry carry,
    bool ext,
    FireWindow win) {
    windowed<&gdn_product_rows<OutT, BK, Q>>(
        win, by_rows(qkv, conv_dim), by_rows(gates, V_h * (1 + n)), rows, qo_indptr,
        by_rows(out, V_h * V_d), K_h, V_h, K_d, V_d, n, conv_dim, q_scale, write_state,
        by_lanes(write_state_mask), by_lanes(commit_len), by_lanes(snap), snap_rows, snap_slots,
        carry, ext);
}

// A beam group's fold of its gated-delta-product state: its fold rows
// (gates, keys and corrected values: planes 0, 1 and 2, through the
// representative lane's pages) folded in order as a decode step folds them,
// the state stored once. A warp a (head, 32 value columns), folding the
// groups in turn (the folding ones lead the table; the first of no rows
// ends it).
template <int BK, class T>
__global__ void __launch_bounds__(32) gdp_fold(
    StateRows rows,
    int K_h, int V_h, int K_d, int V_d, int n,
    Carry carry,
    const GroupFold* __restrict__ folds,
    int groups)
{
    const int h = blockIdx.y;
    const int v_idx = blockIdx.x * 32 + threadIdx.x;
    const bool live = v_idx < V_d;
    const int h_k = h / (V_h / K_h);
    extern __shared__ float smem[];
    for (int gi = 0; gi < groups; ++gi) {
        const GroupFold f = folds[gi];
        const int m = static_cast<int>(f.rows);
        if (m <= 0) break;
        const int rl = static_cast<int>(f.lane);
        const i32* rid = rows.row(rl);
        if (rid[0] < 0) continue;
        const CarryLane cl = carry.lane(rl);
        float* state = rows.atom<float>(rid, h, (long long)K_d * V_d);
        float s[BK];
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            s[k] = (live && k < K_d) ? state[(long long)k * V_d + v_idx] : 0.f;
        }
        for (int j = 0; j < m; ++j) {
            u64 slot;
            u32 tok;
            carry.fold_at(cl, f.fold_off, j, slot, tok);
            gdp_replay<BK>(s, live, carry.plane_at<const float>(slot, tok, 0),
                           carry.plane_at<const T>(slot, tok, 1), carry.plane_at<const float>(slot, tok, 2),
                           smem, h, h_k, K_d, V_d, n, v_idx);
        }
        if (live) gdp_store<BK>(state, s, K_d, V_d, v_idx);
        __syncwarp();
    }
}

}

extern "C" __global__ void pie_gdn_step(
    const unsigned char* __restrict__ scratch,
    int off_q, int off_k, int off_v, int off_g, int off_b,
    ::pie::StateRows rows,
    float* __restrict__ out,
    int K_h, int V_h, int K_d, int V_d,
    int write_state,
    ::pie::FireWindow win)
{
    const float* q_norm = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_q));
    const float* k_norm = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_k));
    const float* v = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_v));
    const float* g_log = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_g));
    const float* beta = reinterpret_cast<const float*>(scratch + static_cast<long long>(off_b));
    ::pie::windowed<&::pie::ssm::gdn_step_impl>(
        win, q_norm, k_norm, v, g_log, beta, rows, ::pie::by_rows(out, V_h * V_d), K_h, V_h, K_d,
        V_d, write_state != 0, nullptr);
}
