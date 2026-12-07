#include <cstdint>
#include "pie_layout.cuh"
#include <cuda_bf16.h>
#include <math_constants.h>

// Paged prefill attention on Hopper's wgmma (`kernel.sdpa.prefill_sm90`), for
// 256-wide heads: a CTA takes 128 packed query rows (a token's `group` heads
// beside each other, as FA2 packs them) of one kv head, two warpgroups of 64
// rows each. Q and a two-deep ring of 64-key K and V tiles sit in shared
// memory, 128-byte swizzled; the scores are m64n64k16 out of shared memory,
// the probabilities stay in registers as the A operand of m64n256k16 over the
// value tile read transposed.

namespace pie::attn::sm90 {

constexpr int kD = 256;
constexpr int kM = 128;
constexpr int kBK = 64;
constexpr int kThreads = 256;
constexpr int kQAtom = kM * 128;
constexpr int kKAtom = kBK * 128;
constexpr int kQBytes = 4 * kQAtom;
constexpr int kKBytes = 4 * kKAtom;

/// The dynamic shared memory the kernel takes: the 1024-byte alignment, Q,
/// two K and two V tiles, two tiles' key offsets, the tile pick.
constexpr int kSmem = 1024 + kQBytes + 4 * kKBytes + 2 * kBK * 8 + 16;

__device__ __forceinline__ unsigned long long desc_k(const void* smem) {
    const unsigned at = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    unsigned long long d = (at & 0x3FFFFu) >> 4;
    d |= 1ull << 16;
    d |= static_cast<unsigned long long>(1024 >> 4) << 32;
    d |= 1ull << 62;
    return d;
}

__device__ __forceinline__ unsigned long long desc_mn(const void* smem, unsigned lbo, unsigned sbo) {
    const unsigned at = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    unsigned long long d = (at & 0x3FFFFu) >> 4;
    d |= static_cast<unsigned long long>((lbo >> 4) & 0x3FFFu) << 16;
    d |= static_cast<unsigned long long>((sbo >> 4) & 0x3FFFu) << 32;
    d |= 1ull << 62;
    return d;
}

__device__ __forceinline__ void mma_s(float (&d)[32], unsigned long long a, unsigned long long b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(a), "l"(b));
}

// m64n256k16, A (P, bf16) from registers, B (V) MN-major out of shared memory.
__device__ __forceinline__ void mma_o(float (&d)[128], const unsigned (&a)[4], unsigned long long b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, {%128,%129,%130,%131}, %132, 1, 1, 1, 1;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}


__device__ __forceinline__ void cp16(void* dst, const void* src, bool live) {
    const unsigned at = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(at), "l"(src), "r"(live ? 16 : 0));
}

/// The byte offset of row `r`'s 16-byte chunk `c` (of 32) in a tile whose
/// 64-value atoms are `atom` bytes apart.
__device__ __forceinline__ int at_of(int r, int c, int atom) {
    return (c >> 3) * atom + r * 128 + (((c & 7) ^ (r & 7)) << 4);
}

__device__ __forceinline__ unsigned pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&v);
}

/// Grid: x a tile slot (`tiles` of them, at least every lane's
/// ceil(qo_len * group / 128) summed), y the kv head; 256 threads.
/// The window's lanes (every lane without one) of the metadata; q, out
/// [token][qo head][256]; K, V pages NHD [page][cell][kv head][256], pages
/// `stride_page` elements apart (0: packed); lse (may be null) [token][qo head], log2.
__global__ __launch_bounds__(kThreads, 1) void prefill_sm90_hd256(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_data,
    const __nv_bfloat16* __restrict__ v_data,
    const ::pie::PieSeqKvMeta* __restrict__ meta,
    const ::pie::PieWindow* __restrict__ win,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse,
    int group, int num_qo_heads, long long stride_page, float sm_scale, int causal, int has_mask,
    int masked_lanes_only)
{
    extern __shared__ __align__(16) unsigned char sm_raw[];
    unsigned char* smem = reinterpret_cast<unsigned char*>(
        (reinterpret_cast<unsigned long long>(sm_raw) + 1023) & ~1023ull);
    unsigned char* sQ = smem;
    unsigned char* sK = sQ + kQBytes;
    unsigned char* sV = sK + 2 * kKBytes;
    long long* s_off = reinterpret_cast<long long*>(sV + 2 * kKBytes);
    int* s_pick = reinterpret_cast<int*>(s_off + 2 * kBK);

    const std::uint32_t* __restrict__ qo_indptr = reinterpret_cast<const std::uint32_t*>(meta->qo_indptr);
    const std::uint32_t* __restrict__ kv_page_indices = reinterpret_cast<const std::uint32_t*>(meta->kv_page_indices);
    const std::uint32_t* __restrict__ kv_page_indptr = reinterpret_cast<const std::uint32_t*>(meta->kv_page_indptr);
    const std::uint32_t* __restrict__ kv_last_page_lens = reinterpret_cast<const std::uint32_t*>(meta->kv_last_page_lens);
    const int lane_lo = win != nullptr ? static_cast<int>(win->lane_offset) : 0;
    const int lanes = win != nullptr ? static_cast<int>(win->lanes) : static_cast<int>(meta->num_seqs);
    const int page_size = meta->page_size > 0u ? static_cast<int>(meta->page_size) : 16;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wg = warp >> 2;
    const int wi = warp & 3;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int kvh = blockIdx.y;
    const int num_kv_heads = gridDim.y;
    const long long stride_n = static_cast<long long>(num_kv_heads) * kD;
    if (stride_page <= 0) stride_page = static_cast<long long>(page_size) * stride_n;
    if (sm_scale <= 0.f) sm_scale = 0.0625f;

    // The tile: slots counted from the last lane's last tile back, so the
    // heaviest causal tiles go first and the light ones fill the last wave.
    // The first warp scans the lanes' tile counts 32 at a time.
    if (tid < 32) {
        int total = 0;
        for (int b0 = 0; b0 < lanes; b0 += 32) {
            const int r = b0 + tid;
            const int len = r < lanes ? static_cast<int>(qo_indptr[lane_lo + r + 1] - qo_indptr[lane_lo + r]) : 0;
            int n = (len * group + kM - 1) / kM;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) n += __shfl_xor_sync(0xffffffffu, n, d);
            total += n;
        }
        const int t = total - 1 - static_cast<int>(blockIdx.x);
        int lane_r = -1, tile = 0, at = 0;
        if (t >= 0) {
            for (int b0 = 0; b0 < lanes && lane_r < 0; b0 += 32) {
                const int r = b0 + tid;
                const int len = r < lanes ? static_cast<int>(qo_indptr[lane_lo + r + 1] - qo_indptr[lane_lo + r]) : 0;
                const int n = (len * group + kM - 1) / kM;
                int inc = n;
#pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    const int v = __shfl_up_sync(0xffffffffu, inc, d);
                    if (tid >= d) inc += v;
                }
                const int lo = at + inc - n;
                const unsigned hit = __ballot_sync(0xffffffffu, n > 0 && t >= lo && t < lo + n);
                if (hit != 0u) {
                    const int src = __ffs(hit) - 1;
                    lane_r = b0 + src;
                    tile = t - __shfl_sync(0xffffffffu, lo, src);
                }
                at += __shfl_sync(0xffffffffu, inc, 31);
            }
        }
        if (tid == 0) {
            s_pick[0] = lane_r;
            s_pick[1] = tile;
        }
    }
    __syncthreads();
    if (s_pick[0] < 0) return;
    const int r = lane_lo + s_pick[0];
    const int tile = s_pick[1];

    const int qo_lo = static_cast<int>(qo_indptr[r]);
    const int qo_len = static_cast<int>(qo_indptr[r + 1]) - qo_lo;
    const int pages_first = static_cast<int>(kv_page_indptr[r]);
    const int num_pages = static_cast<int>(kv_page_indptr[r + 1]) - pages_first;
    const int kv_len = num_pages > 0 ? (num_pages - 1) * page_size + static_cast<int>(kv_last_page_lens[r]) : 0;
    const int shift = kv_len - qo_len;
    const int row_lo = tile * kM;
    const int tok_hi = min(qo_len - 1, (row_lo + kM - 1) / group);
    const int tok_lo = row_lo / group;
    // A step with a mask plane (FA2's custom arm, as it reads it): a
    // request's rows are causal unless its origin word says they read both
    // ways, and keys from its committed boundary on read the plane's bits.
    int origin = 0x7fffffff;
    const unsigned char* bits = nullptr;
    if (has_mask != 0) {
        bool wide = true;
        int o = 0;
        if (meta->mask_origin != 0) {
            const std::uint32_t word = reinterpret_cast<const std::uint32_t*>(meta->mask_origin)[r];
            o = static_cast<int>(word & 0x7fffffffu);
            wide = (word >> 31) != 0;
        }
        const long long at = meta->mask_indptr != 0 ? reinterpret_cast<const long long*>(meta->mask_indptr)[r] : -1;
        if (at >= 0) {
            origin = o;
            bits = reinterpret_cast<const unsigned char*>(meta->mask_bits) + at;
        }
        causal = wide ? 0 : 1;
        // Beside FA3's arm (`native/fa3_prefill.cu`), which takes the plain
        // lanes (causal rows, no bit of a plane at a key they have): this
        // kernel the rest.
        if (masked_lanes_only != 0 && !wide && (at < 0 || o >= kv_len)) return;
    } else if (masked_lanes_only != 0) {
        return;
    }
    const int j_end = causal ? min(kv_len, shift + tok_hi + 1) : kv_len;
    // Keys below this need no mask for any of the tile's rows.
    const int j_free = min(origin, causal ? max(0, min(kv_len, shift + tok_lo + 1)) : kv_len);
    const long long width = static_cast<long long>(kv_len) - origin;

    // Q: 128 packed rows of 256 values.
    for (int i = tid; i < kM * (kD / 8); i += kThreads) {
        const int row = i >> 5;
        const int ch = i & 31;
        const int pr = row_lo + row;
        const int tok = pr / group;
        const bool live = tok < qo_len;
        const long long head = static_cast<long long>(kvh) * group + (pr - tok * group);
        const __nv_bfloat16* src = q + ((static_cast<long long>(qo_lo) + (live ? tok : 0)) * num_qo_heads + head) * kD + ch * 8;
        cp16(sQ + at_of(row, ch, kQAtom), live ? src : q, live);
    }

    // A tile's key offsets, the first 64 threads one key each.
    auto offs = [&](int j0, int stage) {
        if (tid < kBK) {
            const int j = j0 + tid;
            long long o = -1;
            if (j < j_end) {
                const long long page = kv_page_indices[pages_first + j / page_size];
                o = page * stride_page + static_cast<long long>(j % page_size) * stride_n + static_cast<long long>(kvh) * kD;
            }
            s_off[stage * kBK + tid] = o;
        }
    };
    auto issue = [&](int stage) {
        unsigned char* dk = sK + stage * kKBytes;
        unsigned char* dv = sV + stage * kKBytes;
        const long long* so = s_off + stage * kBK;
#pragma unroll
        for (int u = 0; u < kBK * (kD / 8) / kThreads; ++u) {
            const int i = tid + u * kThreads;
            const int row = i >> 5;
            const int ch = i & 31;
            const long long o = so[row];
            const bool live = o >= 0;
            const long long at = live ? o + ch * 8 : 0;
            cp16(dk + at_of(row, ch, kKAtom), k_data + at, live);
            cp16(dv + at_of(row, ch, kKAtom), v_data + at, live);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    float oacc[128];
#pragma unroll
    for (int i = 0; i < 128; ++i) oacc[i] = 0.f;
    float m_run[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l_run[2] = {0.f, 0.f};
    const float scale = sm_scale * 1.4426950408889634f;

    // This thread's two rows' absolute positions (past the last key when dead).
    const int row0 = wg * 64 + wi * 16 + g;
    int abs_row[2];
    int tok_row[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int tok = (row_lo + row0 + 8 * h) / group;
        tok_row[h] = min(tok, qo_len - 1);
        abs_row[h] = causal ? shift + tok : kv_len - 1;
    }

    const int tiles = (j_end + kBK - 1) / kBK;
    offs(0, 0);
    __syncthreads();
    if (tiles > 0) issue(0);
    else asm volatile("cp.async.commit_group;\n" ::);

    for (int i = 0; i < tiles; ++i) {
        const int st = i & 1;
        const int j0 = i * kBK;
        if (i + 1 < tiles) offs(j0 + kBK, st ^ 1);
        // Every warpgroup is done with tile i - 1's stage, and the offsets
        // are out.
        __syncthreads();
        if (i + 1 < tiles) {
            issue(st ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();

        const unsigned char* kt = sK + st * kKBytes;
        const unsigned char* vt = sV + st * kKBytes;
        float s[32];
#pragma unroll
        for (int e = 0; e < 32; ++e) s[e] = 0.f;
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
        for (int a = 0; a < 4; ++a) {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                mma_s(s, desc_k(sQ + a * kQAtom + wg * 64 * 128 + kk * 32),
                      desc_k(kt + a * kKAtom + kk * 32));
            }
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");

        // s[4 j + e]: row g (e < 2) or g + 8, key j0 + 8 j + 2 c + (e & 1).
        const bool masked = j0 + kBK > j_free;
        float mloc[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = j0 + 8 * j + 2 * c + (e & 1);
                float v = s[4 * j + e] * scale;
                if (masked && key > abs_row[e >> 1]) v = -CUDART_INF_F;
                s[4 * j + e] = v;
                mloc[e >> 1] = fmaxf(mloc[e >> 1], v);
            }
        }
        if (bits != nullptr && j0 + kBK > origin) {
            // The plane's keys: a request with a stated mask, past its boundary.
            mloc[0] = -CUDART_INF_F;
            mloc[1] = -CUDART_INF_F;
            for (int j = 0; j < 8; ++j) {
                for (int e = 0; e < 4; ++e) {
                    const int key = j0 + 8 * j + 2 * c + (e & 1);
                    if (key >= origin && key < kv_len) {
                        const long long bit = static_cast<long long>(tok_row[e >> 1]) * width + (key - origin);
                        if (((bits[bit >> 3] >> (bit & 7)) & 1) == 0) s[4 * j + e] = -CUDART_INF_F;
                    }
                    mloc[e >> 1] = fmaxf(mloc[e >> 1], s[4 * j + e]);
                }
            }
        }
        float corr[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            mloc[h] = fmaxf(mloc[h], __shfl_xor_sync(0xffffffffu, mloc[h], 1));
            mloc[h] = fmaxf(mloc[h], __shfl_xor_sync(0xffffffffu, mloc[h], 2));
            const float m_new = fmaxf(m_run[h], mloc[h]);
            const bool empty = m_new == -CUDART_INF_F;
            corr[h] = empty ? 1.f : (m_run[h] == -CUDART_INF_F ? 0.f : exp2f(m_run[h] - m_new));
            m_run[h] = m_new;
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#pragma unroll
                for (int e = 2 * h; e < 2 * h + 2; ++e) {
                    const float p = empty ? 0.f : exp2f(s[4 * j + e] - m_new);
                    s[4 * j + e] = p;
                    sum += p;
                }
            }
            l_run[h] = l_run[h] * corr[h] + sum;
        }
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            oacc[4 * j + 0] *= corr[0];
            oacc[4 * j + 1] *= corr[0];
            oacc[4 * j + 2] *= corr[1];
            oacc[4 * j + 3] *= corr[1];
        }

        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const unsigned pa[4] = {
                pack_bf16(s[8 * kk + 0], s[8 * kk + 1]),
                pack_bf16(s[8 * kk + 2], s[8 * kk + 3]),
                pack_bf16(s[8 * kk + 4], s[8 * kk + 5]),
                pack_bf16(s[8 * kk + 6], s[8 * kk + 7]),
            };
            mma_o(oacc, pa, desc_mn(vt + kk * 16 * 128, kKAtom, 8 * 128));
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");

#pragma unroll
    for (int h = 0; h < 2; ++h) {
        l_run[h] += __shfl_xor_sync(0xffffffffu, l_run[h], 1);
        l_run[h] += __shfl_xor_sync(0xffffffffu, l_run[h], 2);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int pr = row_lo + row0 + 8 * h;
        const int tok = pr / group;
        if (tok >= qo_len) continue;
        const long long orow = (static_cast<long long>(qo_lo) + tok) * num_qo_heads +
                               static_cast<long long>(kvh) * group + (pr - tok * group);
        const float inv = l_run[h] > 0.f ? 1.f / l_run[h] : 0.f;
        __nv_bfloat16* o = out + orow * kD;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            *reinterpret_cast<unsigned*>(o + 8 * j + 2 * c) =
                pack_bf16(oacc[4 * j + 2 * h] * inv, oacc[4 * j + 2 * h + 1] * inv);
        }
        if (lse != nullptr && c == 0) {
            lse[orow] = l_run[h] > 0.f ? m_run[h] + log2f(l_run[h]) : -CUDART_INF_F;
        }
    }
}

}
