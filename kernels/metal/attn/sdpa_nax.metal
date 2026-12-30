#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#include "../prim/kv_page.h"
#include "../prim/nax_frag.h"

// O += P V for one 32-key step: P's two 16-key fragments, V's 32 rows from
// `at[f]` (fragment f's first key's cell), `stride` elements a key. With
// `TAIL`, the rows before `first` and past `last` read as zero.
template <int TD, bool TAIL>
__attribute__((always_inline)) inline void
nax_pv(thread nax_frag<float> (&of)[TD], const thread nax_frag<bfloat> &p0,
       const thread nax_frag<bfloat> &p1, const device bfloat *const thread (&at)[2],
       ulong stride, short2 sc, int base, int first, int last) {
#pragma unroll
  for (short d = 0; d < TD; d += 2) {
    // A threadgroup of one simdgroup, so this barrier waits on nothing: it
    // splits the output's accumulators into two halves the compiler
    // schedules apart.
    if (d == TD / 2)
      threadgroup_barrier(mem_flags::mem_none);
#pragma unroll
    for (short f = 0; f < 2; ++f) {
      nax_frag<bfloat> v0, v1;
#pragma unroll
      for (short i = 0; i < 2; ++i) {
        const ulong cell = ulong(sc.y + 8 * i) * stride + d * 16 + sc.x;
        vec<bfloat, 4> a = *reinterpret_cast<const device vec<bfloat, 4> *>(at[f] + cell);
        vec<bfloat, 4> b = *reinterpret_cast<const device vec<bfloat, 4> *>(at[f] + cell + 16);
        const int key = base + 16 * f + sc.y + 8 * i;
        if (TAIL && (key < first || key > last)) {
          a = 0;
          b = 0;
        }
#pragma unroll
        for (short j = 0; j < 4; ++j) {
          v0[i * 4 + j] = a[j];
          v1[i * 4 + j] = b[j];
        }
      }
      nax_mma<false>(of[d], of[d + 1], f == 0 ? p0 : p1, v0, v1);
    }
  }
}

// Prompt attention over a bf16 pool of P-token pages (16 or 32) on the Metal 4
// tensor ops with every operand in registers: each simdgroup owns 16 query rows
// of one head and walks its keys 32 at a time (two 16-key fragments, one page
// of 32 or two of 16), so probabilities and the output never pass through
// threadgroup memory. A threadgroup's simdgroups share their rows (and so
// every loop bound), several heads of one key/value head reading the same
// cells. With `SPLIT` 2 (256-wide heads, whose whole output would not stay in
// registers) a head's two simdgroups each own half its width: each multiplies
// its half of the queries and keys, the two trade partial scores through
// threadgroup memory and sum them in one order, so both take the same
// softmax, and each lands its half of the output; with `SPLIT` 4 (512-wide
// heads) four simdgroups a quarter each, alike. The arguments are
// `attn/q8_mpp.metal`'s (`attn::q8::attention`): rows of several requests, each
// row's position, mask word and window, answered as that kernel answers them.
template <int D, int P, bool LSE, int SPLIT>
[[kernel, max_total_threads_per_threadgroup(128)]] void
sdpa_nax(const device bfloat *q [[buffer(0)]], const device bfloat *keys [[buffer(1)]],
         const device bfloat *values [[buffer(2)]], device bfloat *out [[buffer(3)]],
         constant int &gqa [[buffer(4)]], const device int *positions [[buffer(5)]],
         const device int *owners [[buffer(6)]], const device uint *pages [[buffer(7)]],
         const device uint *ptr [[buffer(8)]], constant int &page_size [[buffer(9)]],
         constant int &kv_heads [[buffer(10)]], constant float &scale [[buffer(11)]],
         const device uchar *mask [[buffer(12)]], constant uint &mask_stride [[buffer(13)]],
         const device uint *enabled [[buffer(14)]], constant int &window [[buffer(15)]],
         const device bfloat *sinks [[buffer(16)]], constant int &rows [[buffer(17)]],
         device float *lse [[buffer(18)]], const constant ulong &k_page_stride [[buffer(19)]],
         const constant ulong &v_page_stride [[buffer(20)]],
         const constant ulong &k_offset [[buffer(21)]],
         const constant ulong &v_offset [[buffer(22)]],
         uint2 tile [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
         ushort lane [[thread_index_in_simdgroup]],
         ushort sg [[simdgroup_index_in_threadgroup]],
         ushort sgs [[simdgroups_per_threadgroup]]) {
  static_assert(P == 16 || P == 32, "a 32-key step is one page of 32 or two of 16");
  static_assert(SPLIT == 1 || SPLIT == 2 || SPLIT == 4, "a head is one simdgroup, two or four");
  // This simdgroup's share of the head's width: TD fragments from column `share`.
  constexpr int TD = D / 16 / SPLIT;
  static_assert(TD % 2 == 0, "the output's fragments pair");
  // The partial scores a pair trades, double-buffered so one barrier a step
  // keeps a quick simdgroup's next write off its peer's read.
  threadgroup float traded[SPLIT > 1 ? 2 * 4 * 16 * 32 : 1];
  int parity = 0;
  const int share = SPLIT > 1 ? int(sg % SPLIT) * (D / SPLIT) : 0;
  const int per_group = sgs / SPLIT;
  const device bfloat *kplane = pie_kv_plane(keys, k_offset);
  const device bfloat *vplane = pie_kv_plane(values, v_offset);
  const int head = int(tile.x) * per_group + sg / SPLIT, heads = int(grid.x) * per_group,
            kv = head / gqa;
  const int row0 = int(tile.y) * 16;
  if (row0 >= rows)
    return;
  const short2 sc = nax_coord(lane);
  const ulong kstride = ulong(kv_heads) * D;
  const float log2_scale = scale * M_LOG2E_F;

  // This lane's two rows.
  int row[2], own[2];
  uint word[2];
#pragma unroll
  for (short i = 0; i < 2; ++i) {
    row[i] = row0 + sc.y + 8 * i;
    const bool live = row[i] < rows;
    own[i] = live ? owners[row[i]] : -1;
    word[i] = live ? enabled[row[i]] : 0;
  }
  // The rows' queries, read again each step from the cache (held in
  // registers across the walk they crowd out the output's).
  const device bfloat *qrow[2];
#pragma unroll
  for (short i = 0; i < 2; ++i)
    qrow[i] = q + (ulong(min(row[i], rows - 1)) * heads + head) * D + share + sc.x;

  const int extent = pie_window_extent(window);
  int sub = 0;
  while (sub < 16 && row0 + sub < rows) {
    const int req = owners[row0 + sub];
    int end = sub + 1;
    while (end < 16 && row0 + end < rows && owners[row0 + end] == req)
      ++end;
    const int held = int(ptr[req + 1] - ptr[req]) * P - 1;
    // Each lane's two rows: the keys they read, from and to.
    int start[2] = {0, 0}, stop[2] = {0, 0};
    int last = 0, first = 0x7fffffff, least = 0x7fffffff, latest = 0;
    bool plain = true;
    for (int r = sub; r < end; ++r) {
      const int p = positions[row0 + r];
      const uint w = enabled[row0 + r];
      const int to = window < 0 ? pie_window_last(window, p, held) : (w & 3u) == 2 ? held : p;
      const int from = extent > 0 ? max(0, p - extent + 1) : 0;
      last = max(last, to);
      first = min(first, from);
      latest = max(latest, from);
      least = min(least, to);
      plain = plain && (w & 3u) == 0;
      if ((r & 7) == sc.y) {
        start[r >> 3] = from;
        stop[r >> 3] = to;
      }
    }
    if (window < 0)
      last = pie_last_admitted(mask, mask_stride, enabled, row0 + sub, row0 + end, last);
    // Every row of the simdgroup in this run, none masked: a step wholly at or
    // below the least row's last key and at or past the latest window start keeps
    // every score (a sliding layer's steps inside every row's window).
    plain = plain && sub == 0 && end == 16;
    bool mine[2];
#pragma unroll
    for (short i = 0; i < 2; ++i)
      mine[i] = sc.y + 8 * i >= sub && sc.y + 8 * i < end && row[i] < rows && own[i] == req;
    // Each run sums from zero and lands its own rows, so a row's
    // answer is its own run's alone.
    nax_frag<float> of[TD];
#pragma unroll
    for (short d = 0; d < TD; ++d)
      of[d] = 0;
    float maxima[2] = {-1e30f, -1e30f}, totals[2] = {0, 0};
    const uint page0 = ptr[req];
    // One 32-key step from `base`. A plain step (`GENERIC` false) keeps every
    // score and reads only written cells; a generic one drops what its rows do
    // not admit and reads the cells past `last` as zero. Apart, the plain
    // steps compile without the checks, which cost them a third of their rate.
    auto step = [&](auto generic, int base) __attribute__((always_inline)) {
      constexpr bool GENERIC = decltype(generic)::value;
      // Each 16-key fragment's first key: a fragment wholly past `last` reads the
      // first one's cells (its scores are dropped, its values zeroed).
      const device bfloat *k_at[2], *v_at[2];
#pragma unroll
      for (short f = 0; f < 2; ++f) {
        const int key = (f == 0 || base + 16 <= last) ? base + 16 * f : base;
        const uint physical = pages[page0 + key / P];
        const ulong in_page = ulong(key % P) * kstride + ulong(kv) * D + share;
        k_at[f] = pie_page(kplane, physical, k_page_stride / sizeof(bfloat), sizeof(bfloat)) + in_page;
        v_at[f] = pie_page(vplane, physical, v_page_stride / sizeof(bfloat), sizeof(bfloat)) + in_page;
      }
      nax_frag<float> s0 = 0, s1 = 0;
#pragma unroll
      for (short d = 0; d < TD; ++d) {
        nax_frag<bfloat> k0, k1, qf;
#pragma unroll
        for (short i = 0; i < 2; ++i) {
          const vec<bfloat, 4> qv =
              *reinterpret_cast<const device vec<bfloat, 4> *>(qrow[i] + d * 16);
          const ulong cell = ulong(sc.y + 8 * i) * kstride + d * 16 + sc.x;
          const vec<bfloat, 4> a = *reinterpret_cast<const device vec<bfloat, 4> *>(
              k_at[0] + cell);
          const vec<bfloat, 4> b = *reinterpret_cast<const device vec<bfloat, 4> *>(
              k_at[1] + cell);
#pragma unroll
          for (short j = 0; j < 4; ++j) {
            qf[i * 4 + j] = qv[j];
            k0[i * 4 + j] = a[j];
            k1[i * 4 + j] = b[j];
          }
        }
        nax_mma<true>(s0, s1, qf, k0, k1);
      }
      if constexpr (SPLIT > 1) {
        // Four quads a lane, lane-major: a quad's 32 lanes are one contiguous run.
        threadgroup float4 *slot =
            reinterpret_cast<threadgroup float4 *>(traded) + ((parity * 4 + sg) * 4) * 32 + lane;
        slot[0] = float4(s0[0], s0[1], s0[2], s0[3]);
        slot[32] = float4(s0[4], s0[5], s0[6], s0[7]);
        slot[64] = float4(s1[0], s1[1], s1[2], s1[3]);
        slot[96] = float4(s1[4], s1[5], s1[6], s1[7]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const threadgroup float4 *a = reinterpret_cast<const threadgroup float4 *>(traded) +
                                      ((parity * 4 + (sg & ~(SPLIT - 1))) * 4) * 32 + lane;
        float4 q[4];
#pragma unroll
        for (short i = 0; i < 4; ++i) {
          q[i] = a[i * 32];
#pragma unroll
          for (short w = 1; w < SPLIT; ++w)
            q[i] += a[(w * 4 + i) * 32];
        }
#pragma unroll
        for (short j = 0; j < 4; ++j) {
          s0[j] = q[0][j];
          s0[4 + j] = q[1][j];
          s1[j] = q[2][j];
          s1[4 + j] = q[3][j];
        }
        parity ^= 1;
      }
#pragma unroll
      for (short i = 0; i < 8; ++i) {
        s0[i] *= log2_scale;
        s1[i] *= log2_scale;
      }
      // A step wholly inside every row's keys of a plain run keeps every
      // score; any other drops what its rows do not admit.
      if (GENERIC) {
#pragma unroll
        for (short i = 0; i < 2; ++i)
#pragma unroll
          for (short f = 0; f < 2; ++f)
#pragma unroll
            for (short j = 0; j < 4; ++j) {
              const int kpos = base + 16 * f + sc.x + j;
              bool keep = mine[i] && kpos <= stop[i] && kpos >= start[i];
              if (keep && (word[i] & 3u))
                keep = pie_mask_admits(mask, mask_stride, word[i] >> 2, uint(row[i]), uint(kpos));
              if (!keep) {
                if (f == 0)
                  s0[i * 4 + j] = -1e30f;
                else
                  s1[i * 4 + j] = -1e30f;
              }
            }
      }
      nax_frag<bfloat> p0, p1;
      float factor[2];
#pragma unroll
      for (short i = 0; i < 2; ++i) {
        float step = max(max(max(s0[i * 4], s0[i * 4 + 1]), max(s0[i * 4 + 2], s0[i * 4 + 3])),
                         max(max(s1[i * 4], s1[i * 4 + 1]), max(s1[i * 4 + 2], s1[i * 4 + 3])));
        step = max(step, simd_shuffle_xor(step, ushort(1)));
        step = max(step, simd_shuffle_xor(step, ushort(8)));
        const float newmax = max(maxima[i], step);
        // A dropped score is -1e30, which the exponent takes to zero against any
        // kept maximum; a row that has kept nothing yet subtracts 0 instead.
        const float shift = newmax > -1e29f ? newmax : 0.0f;
        float sum = 0;
#pragma unroll
        for (short j = 0; j < 4; ++j) {
          const float e0 = fast::exp2(s0[i * 4 + j] - shift);
          const float e1 = fast::exp2(s1[i * 4 + j] - shift);
          p0[i * 4 + j] = bfloat(e0);
          p1[i * 4 + j] = bfloat(e1);
          sum += e0 + e1;
        }
        sum += simd_shuffle_xor(sum, ushort(1));
        sum += simd_shuffle_xor(sum, ushort(8));
        factor[i] = fast::exp2(maxima[i] - shift);
        maxima[i] = newmax;
        totals[i] = totals[i] * factor[i] + sum;
      }
#pragma unroll
      for (short d = 0; d < TD; ++d)
#pragma unroll
        for (short i = 0; i < 2; ++i)
#pragma unroll
          for (short j = 0; j < 4; ++j)
            of[d][i * 4 + j] *= factor[i];
      // V cells past `last` were never written, and none before `first` is read:
      // a NaN there times a zero probability is not zero, so a generic step
      // reads those rows as zero. (One stored between the first row's window
      // start and a later row's still reaches the later row.)
      nax_pv<TD, GENERIC>(of, p0, p1, v_at, kstride, sc, base, first, last);
    };
    // The unmasked steps, [from, to) where the run is plain, walked in a loop of their own.
    int from = ((latest + 31) / 32) * 32, to = ((least + 1) / 32) * 32;
    if (!plain || to <= from)
      from = to = 0;
    int base = (first / 32) * 32;
    while (base <= last) {
      if (base == from && from < to)
        for (; base < to; base += 32)
          step(false_type{}, base);
      else {
        step(true_type{}, base);
        base += 32;
      }
    }
#pragma unroll
    for (short i = 0; i < 2; ++i) {
      if (!mine[i])
        continue;
      const float inverse = totals[i] > 0 ? 1.0f / totals[i] : 0;
      device bfloat *to = out + (ulong(row[i]) * heads + head) * D + share + sc.x;
#pragma unroll
      for (short d = 0; d < TD; ++d) {
        vec<bfloat, 4> v;
#pragma unroll
        for (short j = 0; j < 4; ++j)
          v[j] = bfloat(of[d][i * 4 + j] * inverse);
        *reinterpret_cast<device vec<bfloat, 4> *>(to + d * 16) = v;
      }
      // The log-sum-exp in base 2 of the row's scaled scores, as `q8_mpp` publishes it.
      if constexpr (LSE)
        if (sc.x == 0 && share == 0)
          lse[ulong(row[i]) * heads + head] =
              totals[i] > 0 ? maxima[i] + log2(totals[i]) : -INFINITY;
    }
    sub = end;
  }
}

#define SDPA_NAX(DIM, PAGE, LSE, SPLIT, NAME)                                                      \
  template [[host_name(NAME)]] [[kernel]] void sdpa_nax<DIM, PAGE, LSE, SPLIT>(                    \
      const device bfloat *, const device bfloat *, const device bfloat *, device bfloat *,        \
      constant int &, const device int *, const device int *, const device uint *,                 \
      const device uint *, constant int &, constant int &, constant float &,                       \
      const device uchar *, constant uint &, const device uint *, constant int &,                  \
      const device bfloat *, constant int &, device float *, PIE_KV_LAYOUT_TYPES uint2, uint2,      \
      ushort, ushort, ushort);
SDPA_NAX(128, 16, false, 1, "sdpa_nax_d128_p16")
SDPA_NAX(128, 32, false, 1, "sdpa_nax_d128_p32")
SDPA_NAX(64, 16, false, 1, "sdpa_nax_d64_p16")
SDPA_NAX(64, 32, false, 1, "sdpa_nax_d64_p32")
SDPA_NAX(64, 16, true, 1, "sdpa_nax_lse_d64_p16")
SDPA_NAX(64, 32, true, 1, "sdpa_nax_lse_d64_p32")
SDPA_NAX(256, 16, false, 2, "sdpa_nax_d256_p16")
SDPA_NAX(256, 32, false, 2, "sdpa_nax_d256_p32")
SDPA_NAX(512, 16, false, 4, "sdpa_nax_d512_p16")
SDPA_NAX(512, 32, false, 4, "sdpa_nax_d512_p32")
