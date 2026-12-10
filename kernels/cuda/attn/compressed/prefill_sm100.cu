#include "attn/compressed/sparse_sm100.cuh"

// DeepSeek-V4's attention at prefill widths on tcgen05, a block a row: the
// row's window of keys and its compressed-pool entries (every visible one,
// or those its index selected) in one softmax, the sinks over the result,
// the sinked output written once. The shape is FlashMLA's sparse prefill at
// 64 heads (`sm100/prefill/sparse/fwd/head64`), in this codebase's
// primitives:
//
//   - Q (64 heads by 512) sits in TMEM, heads a lane: lanes 0-63 hold the
//     first 256 of each head, lanes 64-127 the last, 128 columns in all. It
//     comes through the ring as a tile does (TMA, heads for keys), and the
//     MMA warp copies it in (tcgen05.cp) behind the row before's products.
//   - A tile is 64 keys whole (64 KB) in shared memory, three of them a
//     ring, laid out so a K step reads 64 keys' first-half dims as rows
//     0-63 and their second-half dims as rows 64-127 of one 128-row operand:
//     atom g (dims 64 g ..) and atom g + 4 sit side by side.
//   - S = Q K^T is the weight-stationary MMA at M = 64, N = 128, A from
//     TMEM: lanes 0-63 land Q's first halves against the keys' first halves,
//     lanes 64-127 the second against the second. The two partial scores of
//     a head meet in shared memory, each thread of the pair keeping 32 keys.
//   - O += P V is the same MMA at N = 256 from shared memory, V the tile K
//     already brought (no second gather): lanes 0-63 land a head's dims
//     [0, 128) and [256, 384), lanes 64-127 [128, 256) and [384, 512).
//
// Warps 0-3 run the softmax (thread t: head t % 64, keys or dims half
// t / 64) and store O; warp 11 lists a tile's keys; warp 4 waits for the
// ring and arms it; warps 4 and 6-10 issue its gathers; warp 5 owns TMEM and
// issues every copy and MMA. A row's stream is its Q, its window (padded to
// whole gathers), then its entries; a key past it lands as zeros and is
// masked. A layer with no pool reads its window alone (a ratio no position
// closes).

namespace pie::attn::compressed::sm100 {

constexpr int kWindow = 128;

constexpr u32 kPool = 1u << 30;

__host__ __device__ constexpr u32 smem_bytes() { return kOffBar + 512u + 1024u; }

__device__ __forceinline__ int owned(const u32* indptr, int req, int page) {
    return max(static_cast<int>(indptr[req + 1]) - static_cast<int>(indptr[req]), 0) * page;
}

// A key's 64 dims of one atom (`a`) in format F: its bytes, loaded before
// any is widened (MXFP8 rows: 64 codes under two ue8m0 scales; NVFP4 rows:
// 32 bytes of e2m1 pairs under four e4m3 scales; V4's rows: 64 codes under
// one ue8m0 scale, or at the last atom the rotated dims' 128 bytes of bf16,
// read as they are when the atom is stored).
// A packed plane's page stride in format F, `ps` rows a page.
template <int F>
__device__ __forceinline__ long long packed_stride(int ps) {
    return static_cast<long long>(ps) * (kv_rows::Rows<F>::kData + kv_rows::Rows<F>::kScale);
}

struct AtomBytes {
    uint4 d[4];
    std::uint32_t sc;
};

// (The pass reads its planes page after page, cell by cell: its launcher
// takes packed pools alone.)
template <int F>
__device__ __forceinline__ void load_atom(const std::uint8_t* plane, u32 cell, int ps, int a, AtomBytes& b) {
    const kv_rows::DsRow r = kv_rows::rows_at<F>(const_cast<std::uint8_t*>(plane), cell / ps,
                                           static_cast<int>(cell % ps), ps, packed_stride<F>(ps));
    if constexpr (F == kv_rows::kMx8) {
#pragma unroll
        for (int i = 0; i < 4; ++i) b.d[i] = reinterpret_cast<const uint4*>(r.data + a * 64)[i];
        b.sc = *reinterpret_cast<const std::uint16_t*>(r.scales + a * 2);
    } else if constexpr (F == kv_rows::kV4) {
        if (a * 64 < kv_rows::kDsNope) {
#pragma unroll
            for (int i = 0; i < 4; ++i) b.d[i] = reinterpret_cast<const uint4*>(r.data + a * 64)[i];
            b.sc = r.scales[a];
        }
    } else {
#pragma unroll
        for (int i = 0; i < 2; ++i) b.d[i] = reinterpret_cast<const uint4*>(r.data + a * 32)[i];
        b.sc = *reinterpret_cast<const std::uint32_t*>(r.scales + a * 4);
    }
}

// Eight e2m1 codes (two a byte, the lower dim low) under an e4m3 scale, as
// bf16: on sm_100a's e2m1 conversion, each pair widened to f16, multiplied
// by the scale in f16 (exact: at most five significant bits, inside f16's
// range) and narrowed to bf16 through f32 (exact again). What the f32
// product rounds to, in a third of the instructions.
__device__ __forceinline__ uint4 nv4_widen8_fast(std::uint32_t nib, std::uint32_t scale2) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
    uint4 out;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        ".reg .b32 h0, h1, h2, h3;\n\t"
        ".reg .b16 l, h;\n\t"
        ".reg .f32 fl, fh;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 h0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 h1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 h2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 h3, b3;\n\t"
        "mul.rn.f16x2 h0, h0, %5;\n\t"
        "mul.rn.f16x2 h1, h1, %5;\n\t"
        "mul.rn.f16x2 h2, h2, %5;\n\t"
        "mul.rn.f16x2 h3, h3, %5;\n\t"
        "mov.b32 {l, h}, h0;\n\t cvt.f32.f16 fl, l;\n\t cvt.f32.f16 fh, h;\n\t cvt.rn.bf16x2.f32 %0, fh, fl;\n\t"
        "mov.b32 {l, h}, h1;\n\t cvt.f32.f16 fl, l;\n\t cvt.f32.f16 fh, h;\n\t cvt.rn.bf16x2.f32 %1, fh, fl;\n\t"
        "mov.b32 {l, h}, h2;\n\t cvt.f32.f16 fl, l;\n\t cvt.f32.f16 fh, h;\n\t cvt.rn.bf16x2.f32 %2, fh, fl;\n\t"
        "mov.b32 {l, h}, h3;\n\t cvt.f32.f16 fl, l;\n\t cvt.f32.f16 fh, h;\n\t cvt.rn.bf16x2.f32 %3, fh, fl;\n\t"
        "}"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "r"(nib), "r"(scale2));
    return out;
#else
    const std::uint32_t s = scale2 & 0xffffu;
    const __half hs = *reinterpret_cast<const __half*>(&s);
    return kv_rows::nv4_widen8(nib, __float2bfloat162_rn(__half2float(hs)));
#endif
}

// An e4m3 scale byte as f16, twice (an f16x2).
__device__ __forceinline__ std::uint32_t e4m3_f16x2(std::uint32_t byte) {
    std::uint32_t h2;
    const std::uint16_t pair = static_cast<std::uint16_t>(byte | (byte << 8));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    return h2;
}

// The loaded atom widened to eight 16-byte pieces of bf16.
template <int F>
__device__ __forceinline__ void widen_atom(const AtomBytes& b, uint4 (&v)[8]) {
    if constexpr (F == kv_rows::kV4) {
        const float s = kv_rows::ue8m0(static_cast<std::uint8_t>(b.sc));
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint4& d = b.d[c / 2];
            const uint2 codes = (c & 1) ? make_uint2(d.z, d.w) : make_uint2(d.x, d.y);
            v[c] = kv_rows::mx8_widen8(codes, s);
        }
    } else if constexpr (F == kv_rows::kMx8) {
        const float s0 = kv_rows::ue8m0(static_cast<std::uint8_t>(b.sc));
        const float s1 = kv_rows::ue8m0(static_cast<std::uint8_t>(b.sc >> 8));
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint4& d = b.d[c / 2];
            const uint2 codes = (c & 1) ? make_uint2(d.z, d.w) : make_uint2(d.x, d.y);
            v[c] = kv_rows::mx8_widen8(codes, c < 4 ? s0 : s1);
        }
    } else {
        std::uint32_t s2[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) s2[i] = e4m3_f16x2((b.sc >> (8 * i)) & 0xffu);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint4& d = b.d[c / 4];
            const int w = c % 4;
            const std::uint32_t nib = w == 0 ? d.x : w == 1 ? d.y : w == 2 ? d.z : d.w;
            v[c] = nv4_widen8_fast(nib, s2[c / 2]);
        }
    }
}

// A tile's 64 keys by 8 atoms widened into its swizzled bf16 rows (16-byte
// pieces swizzled by the row, as the TMA lands them): unit u (key u / 8,
// atom u % 8) is lane t's for u = t, t + 192, t + 384, so a key's eight
// atoms are eight neighbouring lanes' and its row is read whole between
// them; every unit's bytes are in flight before any is widened.
// V4's rotated dims (its last atom), bf16 as the row holds them.
__device__ __forceinline__ void rope_atom(const std::uint8_t* plane, u32 cell, int ps, uint4 (&v)[8]) {
    const kv_rows::DsRow r = kv_rows::rows_at<kv_rows::kV4>(const_cast<std::uint8_t*>(plane), cell / ps,
                                                   static_cast<int>(cell % ps), ps, packed_stride<kv_rows::kV4>(ps));
#pragma unroll
    for (int c = 0; c < 8; ++c) v[c] = reinterpret_cast<const uint4*>(r.data + kv_rows::kDsNope)[c];
}

template <int WF, int PF>
__device__ __forceinline__ void widen_tile(unsigned char* tile, const u32* l, const Params& p, int t) {
    constexpr int kStride = kIssuers * 32;
    constexpr int kUnits = (kBK * 8 + kStride - 1) / kStride;
    AtomBytes b[kUnits];
    u32 e[kUnits];
#pragma unroll
    for (int k = 0; k < kUnits; ++k) {
        const int u = t + k * kStride;
        e[k] = u < kBK * 8 ? l[u % kBK] : kSlotMask;
        const u32 cell = e[k] & kSlotMask;
        if (cell == kSlotMask) continue;
        if ((e[k] & kPool) != 0) {
            load_atom<PF>(p.ent_raw, cell, p.ent_page, u / kBK, b[k]);
        } else {
            load_atom<WF>(p.win_raw, cell, p.win_page, u / kBK, b[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < kUnits; ++k) {
        const int u = t + k * kStride;
        if (u >= kBK * 8) break;
        const int key = u % kBK;
        uint4 v[8];
        if ((e[k] & kSlotMask) == kSlotMask) {
#pragma unroll
            for (int c = 0; c < 8; ++c) v[c] = make_uint4(0u, 0u, 0u, 0u);
        } else if (WF == kv_rows::kV4 && (u / kBK) * 64 >= kv_rows::kDsNope) {
            // (V4's rows are both planes'.)
            const bool pool = (e[k] & kPool) != 0;
            rope_atom(pool ? p.ent_raw : p.win_raw, e[k] & kSlotMask, pool ? p.ent_page : p.win_page, v);
        } else if ((e[k] & kPool) != 0) {
            widen_atom<PF>(b[k], v);
        } else {
            widen_atom<WF>(b[k], v);
        }
        unsigned char* row = tile + atom_at(u / kBK) + key * 128;
#pragma unroll
        for (int c = 0; c < 8; ++c) *reinterpret_cast<uint4*>(row + ((c ^ (key & 7)) << 4)) = v[c];
    }
}

// With kWF and kPF (`prim/kv_rows.cuh`; 0 is bf16) the window's and the
// entries' planes are DeepSeek's quantized rows (V4.1's MXFP8 window over
// NVFP4 entries): the issuers load a key's bytes and widen them into the
// tile's swizzled bf16 rows themselves, in place of the TMA gathers.
template <bool kSelected, int kWF = 0, int kPF = 0>
__device__ __forceinline__ void sparse_body(
    const tc5::TmaMap& map_win, const tc5::TmaMap& map_ent,
    const tc5::TmaMap& map_win_run, const tc5::TmaMap& map_ent_run,
    const tc5::TmaMap& map_q, const Params& p) {
    using namespace tc5;
    const int live = p.live != nullptr ? static_cast<int>(p.live[0]) : p.rows;
    const int base = p.live != nullptr ? static_cast<int>(p.live[1]) : 0;

    extern __shared__ unsigned char smem_raw[];
    const u32 raw = smem_addr(smem_raw);
    unsigned char* smem = smem_raw + (((raw + 1023u) & ~1023u) - raw);
    const u32 sbase = smem_addr(smem);
    float* xbuf = reinterpret_cast<float*>(smem + kOffX);
    u32* lists = reinterpret_cast<u32*>(smem + kOffList);
    u64* full = reinterpret_cast<u64*>(smem + kOffBar);
    u64* empty = full + kSlots;
    u64* s_full = empty + kSlots;
    u64* s_free = s_full + 2;
    u64* p_full = s_free + 2;
    u64* pv_done = p_full + 2;
    u64* list_full = pv_done + 2;
    u64* list_free = list_full + kLists;
    u32* tmem_slot = reinterpret_cast<u32*>(list_free + kLists);
    int* shared_ints = reinterpret_cast<int*>(tmem_slot + 1);  // [end of the selection]
    float* row_max = reinterpret_cast<float*>(shared_ints + 4);  // [128]

    const u32 warp = threadIdx.x / 32;
    const u32 lane = threadIdx.x % 32;

    if (threadIdx.x == 0) {
        for (int s = 0; s < kSlots; ++s) {
            bar_init(&full[s], 1);
            bar_init(&empty[s], 1);
        }
        for (int s = 0; s < 2; ++s) {
            bar_init(&s_full[s], 1);
            bar_init(&s_free[s], 128);
            bar_init(&p_full[s], 128);
            bar_init(&pv_done[s], 1);
        }
        for (int s = 0; s < kLists; ++s) {
            bar_init(&list_full[s], 1);
            // The softmax read its marks; the issuers sent its gathers.
            bar_init(&list_free[s], 129);
        }
        bar_init_fence();
    }
    if (warp == 5) {
        tmem_alloc(tmem_slot, kCols);
        tmem_relinquish();
    }
    tc_fence_before();
    __syncthreads();
    tc_fence_after();
    const u32 tmem = *tmem_slot;

    // The block walks rows blockIdx.x, + gridDim.x, ...: a row's request,
    // position, what of the pool it sees, and its stream of keys. Every
    // lane of a warp asks (the selection's end is found a warp at a time).
    struct Row {
        int row, pos, vis, entries, nw, nwp, total, nt;
        const int* sel;
        const u32* win_pages;
        const u32* ent_pages;
    };
    auto row_at = [&](int r) {
        Row w;
        w.row = base + r;
        const int req = p.requests[w.row];
        w.pos = p.positions[w.row];
        w.vis = min((w.pos + 1) / p.ratio,
                    owned(p.ent_indptr, req, p.ent_page) / (p.ent_compact ? 1 : p.ratio));
        w.sel = kSelected ? p.selection + static_cast<long long>(w.row) * p.top_k : nullptr;
        w.win_pages = p.win_indices + p.win_indptr[req];
        w.ent_pages = p.ent_indices + p.ent_indptr[req];
        w.entries = w.vis;
        if (kSelected) {
            // Where the selection ends: 512 ids a round, their loads all in
            // flight at once.
            w.entries = p.top_k;
            for (int n0 = 0; n0 < p.top_k && w.entries == p.top_k; n0 += 16 * 32) {
                int v[16];
#pragma unroll
                for (int u = 0; u < 16; ++u) {
                    const int n = n0 + u * 32 + static_cast<int>(lane);
                    v[u] = n < p.top_k ? __ldg(w.sel + n) : 0;
                }
#pragma unroll
                for (int u = 0; u < 16; ++u) {
                    const unsigned ended = __ballot_sync(0xffffffffu, v[u] < 0);
                    if (ended != 0u && w.entries == p.top_k) w.entries = n0 + u * 32 + __ffs(ended) - 1;
                }
            }
        }
        const int floor = p.floors != nullptr ? p.floors[w.row] : 0;
        w.nw = max(min(w.pos - floor, kWindow - 1) + 1, 0);
        w.nwp = (w.nw + 3) & ~3;
        w.total = w.nwp + w.entries;
        w.nt = (w.total + kBK - 1) / kBK;
        return w;
    };

    if (warp == 11) {
        // The lister: tile J's keys into list J % kLists, ahead of the ring.
        int J = 0;
        for (int r = static_cast<int>(blockIdx.x); r < live; r += static_cast<int>(gridDim.x)) {
        const Row w = row_at(r);
        const int pos = w.pos, nw = w.nw, nwp = w.nwp, total = w.total, vis = w.vis;
        const int* sel = w.sel;
        const u32* win_pages = w.win_pages;
        const u32* ent_pages = w.ent_pages;
        for (int j = 0; j < w.nt; ++j, ++J) {
            // The tile's keys: their rows, planes and whether they count;
            // a lane's two keys' loads in flight together, ids then pages.
            int id[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int k = j * kBK + u * 32 + static_cast<int>(lane);
                id[u] = k - nwp;
                if (kSelected && k >= nwp && k < total) id[u] = __ldg(sel + (k - nwp));
            }
            u32 e[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int k = j * kBK + u * 32 + static_cast<int>(lane);
                if (k < nwp) {
                    e[u] = k < nw ? static_cast<u32>(row_in(win_pages, pos - nw + 1 + k,
                                                         p.win_page)) |
                                     kValid
                               : kSlotMask;
                } else if (k < total) {
                    e[u] = static_cast<u32>(row_in(ent_pages, p.ent_compact ? id[u] : (id[u] + 1) * p.ratio - 1,
                                                   p.ent_page)) |
                           kPool | (id[u] < vis ? kValid : 0u);
                } else {
                    e[u] = kSlotMask | kPool;
                }
            }
            // The list it lands in is free once its tile is through.
            if (J >= kLists) bar_wait(&list_free[J % kLists], ((J / kLists) - 1) & 1);
            u32* l = lists + (J % kLists) * kBK;
            l[lane] = e[0];
            l[32 + lane] = e[1];
            __syncwarp();
            if (lane == 0) bar_arrive(&list_full[J % kLists]);
        }
        }
    } else if (warp == 4 || warp >= 6) {
        const bool lead = warp == 4;
        const int share = lead ? 0 : static_cast<int>(warp) - 5;
        int J = 0, R = 0;
        for (int r = static_cast<int>(blockIdx.x); r < live; r += static_cast<int>(gridDim.x)) {
        const Row w = row_at(r);
        {
            // The row's Q takes a slot of the ring first, laid out as a
            // tile's keys are (heads for keys); the MMA warp copies it into
            // TMEM and frees the slot.
            const int slot = R % kSlots;
            if (lead) {
                bar_wait(&empty[slot], ((R / kSlots) & 1) ^ 1);
                if (lane == 0) {
                    bar_arrive_expect_tx(&full[slot], kTile);
                    unsigned char* dst = smem + kOffRing + slot * kTile;
#pragma unroll
                    for (int a = 0; a < kD / 64; ++a) {
                        tma_load_3d(dst + atom_at(a), &full[slot], &map_q, a * 64, 0, w.row);
                    }
                }
            }
            ++R;
        }
        for (int j = 0; j < w.nt; ++j, ++J, ++R) {
            const int slot = R % kSlots;
            const u32* l = lists + (J % kLists) * kBK;
            bar_wait(&list_full[J % kLists], (J / kLists) & 1);
            if (lead) {
                bar_wait(&empty[slot], ((R / kSlots) & 1) ^ 1);
                if (lane == 0 && kWF == 0) bar_arrive_expect_tx(&full[slot], kTile);
            }
            issue_sync();
            // 16 groups of four keys by 8 atoms, dealt round the three warps;
            // a run of 16 rows (window positions, or a page's entries one
            // stride apart) lands as one box from its first group.
            unsigned char* dst = smem + kOffRing + slot * kTile;
            if constexpr (kWF != 0) {
                widen_tile<kWF, kPF>(dst, l, p, share * 32 + static_cast<int>(lane));
            } else
            for (int op = static_cast<int>(lane) * kIssuers + share; op < 16 * 8; op += 32 * kIssuers) {
                const int g = op % 16;
                const int a = op / 16;
                const u32* e = l + 4 * g;
                const bool pool = (e[0] & kPool) != 0;
                const u32* run = l + 16 * (g / 4);
                const int stride = pool && !p.ent_compact ? p.ratio : 1;
                const u32 first = run[0] & kSlotMask;
                bool whole = (!pool || p.ent_runs) && first != kSlotMask;
#pragma unroll
                for (int i = 1; i < 16; ++i) {
                    whole = whole && (run[i] & (kSlotMask | kPool)) ==
                                         ((first + static_cast<u32>(i * stride)) | (run[0] & kPool));
                }
                unsigned char* at = dst + atom_at(a) + g * 4 * 128;
                if (whole) {
                    if (g % 4 == 0) {
                        if (pool) {
                            tma_load_3d(at, &full[slot], &map_ent_run, a * 64, p.ent_compact ? 0 : p.ratio - 1,
                                        static_cast<int>(first) / stride);
                        } else {
                            tma_load_2d(at, &full[slot], &map_win_run, a * 64,
                                        static_cast<int>(first));
                        }
                    }
                } else {
                    int r[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const u32 sl = e[i] & kSlotMask;
                        r[i] = sl == kSlotMask ? kAbsentRow : static_cast<int>(sl);
                    }
                    gather4(at, &full[slot], pool ? &map_ent : &map_win, a * 64, r[0], r[1], r[2],
                            r[3]);
                }
            }
            if constexpr (kWF != 0) fence_async_shared();
            issue_sync();
            if (lead && lane == 0) {
                // The widened tile is the issuers' stores, every one landed.
                if constexpr (kWF != 0) bar_arrive(&full[slot]);
                bar_arrive(&list_free[J % kLists]);
            }
        }
        }
    } else if (warp == 5) {
        const u32 idesc_s = idesc_dense(kF16Bf16, kF16Bf16, 64, 128);
        const u32 idesc_o = idesc_dense(kF16Bf16, kF16Bf16, 64, 256) | (1u << 16);
        // O += P V of tile i (the row's first is `first`), then the tile's
        // slot and P's buffer are free.
        // The first product of a row overwrites O: the softmax warps hand
        // over its P only once they have read the row before's O out.
        auto pv = [&](int i, int slot, int first) {
            tile_pv(lane, tmem, sbase + kOffRing + slot * kTile, sbase + kOffP + (i & 1) * kPBytes, idesc_o,
                    i > first, &p_full[i & 1], (i >> 1) & 1, &empty[slot], &pv_done[i & 1]);
        };
        int J = 0, R = 0;
        for (int r = static_cast<int>(blockIdx.x); r < live; r += static_cast<int>(gridDim.x)) {
            const Row w = row_at(r);
            {
                // The row's Q into TMEM, behind the row before's last S
                // products (tcgen05 work of one thread runs in order).
                const int slot = R % kSlots;
                bar_wait(&full[slot], (R / kSlots) & 1);
                tc_fence_after();
                if (lane == 0) {
                    const u32 q = sbase + kOffRing + slot * kTile;
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            tc_cp_128x256b(tmem + kColQ + b * 32 + s * 8,
                                           sdesc_sw128(q + b * 2 * kAtom) + 2 * s);
                        }
                    }
                    tc_commit(&empty[slot]);
                }
                __syncwarp();
                ++R;
            }
            const int first = J;
            int prev = 0;
            for (int j = 0; j < w.nt; ++j, ++J, ++R) {
                const int slot = R % kSlots;
                if (J >= 2) bar_wait(&s_free[J & 1], ((J - 2) >> 1) & 1);
                bar_wait(&full[slot], (R / kSlots) & 1);
                tc_fence_after();
                if (lane == 0) {
                    const u32 tile = sbase + kOffRing + slot * kTile;
#pragma unroll
                    for (int s = 0; s < 16; ++s) {
                        mma_ws_ts(tmem + kColS + (J & 1) * 64, tmem + kColQ + s * 8,
                                  sdesc_sw128(tile + (s / 4) * 2 * kAtom) + 2 * (s % 4), idesc_s,
                                  s > 0);
                    }
                    tc_commit(&s_full[J & 1]);
                }
                __syncwarp();
                if (j > 0) pv(J - 1, prev, first);
                prev = slot;
            }
            pv(J - 1, prev, first);
        }
    } else if (warp < 4) {
        // Thread t: head t % 64; its TMEM lane holds the head's first or
        // second half of Q and of O, and it keeps keys [32 half, + 32) of each
        // tile's scores.
        const int t = static_cast<int>(threadIdx.x);
        const int head = t % 64;
        const int half = t / 64;
        const u32 lane_base = (warp * 32) << 16;
        // The turn's frequency of pair `lane` (at most 32 pairs), worked once:
        // a tail pair reads it from its lane.
        const float lane_freq =
            static_cast<int>(lane) < p.turn.dim / 2 ? kv_rows::turn_freq(static_cast<int>(lane), p.turn) : 0.f;
        // The head's sink, read once.
        const float sink =
            p.sinks_f32 ? static_cast<const float*>(p.sinks)[head]
                        : __uint_as_float(static_cast<u32>(static_cast<const u16*>(p.sinks)[head]) << 16);
        int J = 0;
        for (int r = static_cast<int>(blockIdx.x); r < live; r += static_cast<int>(gridDim.x)) {
        const Row w = row_at(r);
        const int row = w.row;
        float m_used = neg_inf();
        float l = 0.f;
        for (int j = 0; j < w.nt; ++j, ++J) {
            const int slot = J % kSlots;
            const u32 sb = J & 1;
            bar_wait(&s_full[sb], (J >> 1) & 1);
            tc_fence_after();
            // This thread's 32 keys' partial scores and the partner's 32,
            // each read straight into registers indexed at compile time.
            const int mine0 = half * 32;
            const int theirs0 = (1 - half) * 32;
            u32 vm[32], vt[32];
            tmem_ld32(tmem + lane_base + kColS + sb * 64 + mine0, vm);
            tmem_ld32(tmem + lane_base + kColS + sb * 64 + theirs0, vt);
            tmem_wait_ld();
            tc_fence_before();
            bar_arrive(&s_free[sb]);
            tile_softmax(vm, vt, warp, t, lane_base, tmem, xbuf, row_max, lists + (J % kLists) * kBK,
                         &list_full[J % kLists], (J / kLists) & 1, &list_free[J % kLists], p.scale_log2, J,
                         j > 0, pv_done, sbase + kOffP + sb * kPBytes, p_full, m_used, l);
        }
        bar_wait(&pv_done[(J - 1) & 1], ((J - 1) >> 1) & 1);
        tc_fence_after();
        // The head's sum over both halves of its keys, its sink, and O.
        pair_sync(warp);
        row_max[t] = l;
        pair_sync(warp);
        const float l_all = l + row_max[t ^ 64];
        float scale = 0.f;
        if (l_all > 0.f) {
            constexpr float kLn2 = 0.69314718055994530942f;
            const float lse = (m_used + __log2f(l_all)) * kLn2;
            scale = 1.f / (l_all * (1.f + __expf(sink - lse)));
        }
        u16* dst = p.o + static_cast<long long>(row) * p.o_stride + static_cast<long long>(head) * kD;
        // The turn's angle for pair `lane` at this row's position, once a row
        // (the tail's chunks read it by shuffle).
        const int tail0 = kD - p.turn.dim;
        float turn_c = 1.f, turn_s = 0.f;
        if (p.turn.dim > 0) __sincosf(-static_cast<float>(w.pos) * lane_freq, &turn_s, &turn_c);
        // Two 32-column loads in flight a wait, half the waits.
#pragma unroll 1
        for (u32 c2 = 0; c2 < 256; c2 += 64) {
            u32 vv[2][32];
            tmem_ld32(tmem + lane_base + kColO + c2, vv[0]);
            tmem_ld32(tmem + lane_base + kColO + c2 + 32, vv[1]);
            tmem_wait_ld();
#pragma unroll
            for (int h2 = 0; h2 < 2; ++h2) {
            const u32 c = c2 + 32 * h2;
            const u32 (&v)[32] = vv[h2];
            // Columns [128 v', + 128) are dims [256 v' + 128 half, + 128).
            const int d0 = static_cast<int>(c / 128) * 256 + half * 128 + static_cast<int>(c % 128);
            u32 out[16];
            if (p.turn.dim > 0 && d0 >= tail0) {
                // A chunk of the tail (whole chunks, alike across the warp):
                // pair `first + i`'s angle from its lane.
                const int first = (d0 - tail0) / 2;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float a = __uint_as_float(v[2 * i]) * scale;
                    const float b = __uint_as_float(v[2 * i + 1]) * scale;
                    const float cs = __shfl_sync(0xffffffffu, turn_c, first + i);
                    const float sn = __shfl_sync(0xffffffffu, turn_s, first + i);
                    out[i] = pack_bf16x2(a * cs - b * sn, b * cs + a * sn);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    out[i] = pack_bf16x2(__uint_as_float(v[2 * i]) * scale, __uint_as_float(v[2 * i + 1]) * scale);
                }
            }
            // A thread's 64 bytes as two whole 32-byte sectors.
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                asm volatile(
                    "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" ::"l"(dst + d0 + 16 * i),
                    "r"(out[8 * i]), "r"(out[8 * i + 1]), "r"(out[8 * i + 2]), "r"(out[8 * i + 3]),
                    "r"(out[8 * i + 4]), "r"(out[8 * i + 5]), "r"(out[8 * i + 6]), "r"(out[8 * i + 7])
                    : "memory");
            }
            }
        }
        }
    }
    tc_fence_before();
    __syncthreads();
    if (warp == 5) {
        tc_fence_after();
        tmem_dealloc(tmem, kCols);
    }
}

template <bool kSelected, int kWF = 0, int kPF = 0>
__global__ __launch_bounds__(384, 1) void sparse(
    const __grid_constant__ tc5::TmaMap map_win, const __grid_constant__ tc5::TmaMap map_ent,
    const __grid_constant__ tc5::TmaMap map_win_run, const __grid_constant__ tc5::TmaMap map_ent_run,
    const __grid_constant__ tc5::TmaMap map_q, const Params p) {
    sparse_body<kSelected, kWF, kPF>(map_win, map_ent, map_win_run, map_ent_run, map_q, p);
}

template <bool kSelected, int kWF = 0, int kPF = 0>
__global__ __launch_bounds__(384, 1) void pie_compressed_sparse(
    const __grid_constant__ tc5::TmaMap map_win,
    const __grid_constant__ tc5::TmaMap map_ent,
    const __grid_constant__ tc5::TmaMap map_win_run,
    const __grid_constant__ tc5::TmaMap map_ent_run,
    const __grid_constant__ tc5::TmaMap map_q,
    u16* __restrict__ o,
    const u16* __restrict__ q,
    const int* __restrict__ positions,
    const int* __restrict__ requests,
    const int* __restrict__ floors,
    const u32* __restrict__ win_indptr,
    const u32* __restrict__ win_indices,
    const u32* __restrict__ ent_indptr,
    const u32* __restrict__ ent_indices,
    const int* __restrict__ selection,
    const void* __restrict__ sinks,
    const u32* __restrict__ live,
    const std::uint8_t* __restrict__ win_raw,
    const std::uint8_t* __restrict__ ent_raw,
    int sinks_f32,
    int ent_runs,
    int win_page,
    int ent_page,
    int ent_compact,
    int top_k,
    int ratio,
    int rows,
    int q_stride,
    int o_stride,
    float scale_log2,
    int turn_dim,
    float turn_theta,
    float turn_factor,
    float turn_low,
    float turn_high) {
    Params p{};
    p.o = o;
    p.q = q;
    p.positions = positions;
    p.requests = requests;
    p.floors = floors;
    p.win_indptr = win_indptr;
    p.win_indices = win_indices;
    p.ent_indptr = ent_indptr;
    p.ent_indices = ent_indices;
    p.selection = selection;
    p.sinks = sinks;
    p.live = live;
    p.win_raw = win_raw;
    p.ent_raw = ent_raw;
    p.sinks_f32 = sinks_f32;
    p.ent_runs = ent_runs;
    p.win_page = win_page;
    p.ent_page = ent_page;
    p.ent_compact = ent_compact;
    p.top_k = top_k;
    p.ratio = ratio;
    p.rows = rows;
    p.q_stride = q_stride;
    p.o_stride = o_stride;
    p.scale_log2 = scale_log2;
    p.turn.dim = turn_dim;
    p.turn.theta = turn_theta;
    p.turn.factor = turn_factor;
    p.turn.low = turn_low;
    p.turn.high = turn_high;
    sparse_body<kSelected, kWF, kPF>(map_win, map_ent, map_win_run, map_ent_run, map_q, p);
}

// DeepSeek's quantized rows (`prim/kv_rows.cuh`, format F) widened for the
// pass above, a page at a time: page i of `out` is page indices[i] of the
// quantized plane, and out_indices[i] = i, so the pass reads the staged
// plane through the same page_indptr. A warp a row, a lane two 8-dim runs.
template <int F>
__global__ __launch_bounds__(256) void stage_pages(
    const std::uint8_t* __restrict__ fp8,
    bf16* __restrict__ out,
    const u32* __restrict__ indices,
    u32* __restrict__ out_indices,
    int n,
    int page,
    long long page_stride)
{
    const int i = static_cast<int>(blockIdx.x);
    if (i >= n) return;
    if (threadIdx.x == 0) out_indices[i] = static_cast<u32>(i);
    const long long src = indices[i];
    const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
    for (int r = warp; r < page; r += 8) {
        const kv_rows::DsRow row = kv_rows::rows_at<F>(const_cast<std::uint8_t*>(fp8), src, r, page, page_stride);
        bf16* dst = out + (static_cast<long long>(i) * page + r) * kD;
#pragma unroll
        for (int c = lane; c < kD / 8; c += 32) {
            *reinterpret_cast<uint4*>(dst + c * 8) = kv_rows::rows_load8<F>(row.data, row.scales, c * 8);
        }
    }
}

}
