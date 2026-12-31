#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#include "../prim/nax_frag.h"
#include "ragged_span.h"

// A segment's keys, and its rows' first: what one run of rows attends.
struct NaxSpan {
  int segment;
  int begin;
  int end;
  int q_begin;
};

// The spans of `attn.ragged`: a segment table over the rows, one over the keys.
struct NaxCsr {
  const device int *q_indptr;
  const device int *kv_indptr;
  int segments;
  NaxSpan at(int row) const {
    const int s = segment_of(q_indptr, segments, row);
    return s < 0 ? NaxSpan{-1, 0, 0, 0} : NaxSpan{s, kv_indptr[s], kv_indptr[s + 1], q_indptr[s]};
  }
};

// Those of `attn.voxel`: the clip's block the row's voxel lies in.
struct NaxClips {
  const device int *grid;
  int clips;
  int seg_frames;
  int base;
  NaxSpan at(int row) const {
    SpatialClip g;
    const int l = clip_of(grid, clips, row + base, g);
    if (l < 0)
      return NaxSpan{-1, 0, 0, 0};
    g.off -= base;
    NaxSpan s{l, 0, 0, g.off};
    segment_of(g, row - g.off, seg_frames, s.begin, s.end);
    return s;
  }
};

// Four columns from `at + column`, zero past the share's `W`.
template <typename T, int W>
__attribute__((always_inline)) inline vec<T, 4> nax_cell(const device T *at, int column) {
  if (W % 16 != 0 && column >= W)
    return 0;
  return *reinterpret_cast<const device vec<T, 4> *>(at + column);
}

// Attention over keys laid one after another, on the Metal 4 tensor ops with
// every operand in registers (`prim/nax_frag.h`): a simdgroup owns 16 rows of
// one head and walks each run's keys 32 at a time. With `SPLIT` past 1 as many
// simdgroups share a head's width: each multiplies its share of the queries
// and keys, they sum their partial scores through threadgroup memory in one
// order, so all take the same softmax, and each lands its share of the output.
// A head's width is any multiple of four a share: a fragment's columns past it
// read as zero. The rows are `T` (bf16 or f16); scores and sums are float.
template <typename T, int D, int SPLIT, int MASK, typename Spans>
__attribute__((always_inline)) inline void
nax_attend(const device T *q, const device T *k, const device T *v, device T *o,
           int heads, int kv_heads, int head, int rows, float scale, const thread Spans &spans,
           const device float *bias, int max_len, const device uchar *bits,
           const device int *mask_indptr, threadgroup float4 *traded, int tile, ushort lane,
           ushort sg) {
  static_assert(D % SPLIT == 0 && D / SPLIT % 4 == 0, "a share is whole vectors of four");
  constexpr int W = D / SPLIT;
  constexpr int SCORED = (W + 15) / 16;     // the share's fragments
  constexpr int LANDED = (W + 31) / 32 * 2; // the output's, which pair
  constexpr float NONE = -1e30f;
  const int row0 = tile * 16;
  if (row0 >= rows)
    return;
  const short2 sc = nax_coord(lane);
  const int kv = head / (heads / kv_heads);
  const int share = int(sg % SPLIT) * W;
  const ulong stride = ulong(kv_heads) * D;
  const float log2_scale = scale * M_LOG2E_F;

  const device T *q_row[2];
  int row[2];
#pragma unroll
  for (short i = 0; i < 2; ++i) {
    row[i] = row0 + sc.y + 8 * i;
    q_row[i] = q + (ulong(min(row[i], rows - 1)) * heads + head) * D + share;
  }
  int parity = 0;

  const int held = min(16, rows - row0);
  int sub = 0;
  while (sub < held) {
    const NaxSpan span = spans.at(row0 + sub);
    int until = sub + 1;
    for (; until < held; ++until) {
      const NaxSpan next = spans.at(row0 + until);
      if (next.segment != span.segment || next.begin != span.begin || next.end != span.end)
        break;
    }
    bool mine[2];
#pragma unroll
    for (short i = 0; i < 2; ++i) {
      mine[i] = sc.y + 8 * i >= sub && sc.y + 8 * i < until;
    }
    // Each run sums from zero and lands its own rows, so a row's
    // answer is its own run's alone.
    nax_frag<float> of[LANDED];
#pragma unroll
    for (short d = 0; d < LANDED; ++d)
      of[d] = 0;
    float maxima[2] = {NONE, NONE}, totals[2] = {0, 0};
    const bool plain = MASK == kMaskNone && sub == 0 && until == 16;

    // One 32-key step from `base`: a generic one drops the scores its rows do
    // not admit and reads the cells past the span as zero.
    auto step = [&](auto generic, int base) __attribute__((always_inline)) {
      constexpr bool GENERIC = decltype(generic)::value;
      const device T *k_at = k + ulong(base) * stride + ulong(kv) * D + share;
      const device T *v_at = v + ulong(base) * stride + ulong(kv) * D + share;
      // Whether this lane's keys of each fragment lie in the span.
      bool lies[2][2];
#pragma unroll
      for (short f = 0; f < 2; ++f)
#pragma unroll
        for (short i = 0; i < 2; ++i)
          lies[f][i] = !GENERIC || base + 16 * f + sc.y + 8 * i < span.end;
      // The scores and what they weigh by are named, never an array a loop
      // indexes: such an array leaves the registers, and the step takes over
      // twice its time (M5 Max).
      nax_frag<float> s0 = 0, s1 = 0;
#pragma unroll
      for (short d = 0; d < SCORED; ++d) {
        const int column = d * 16 + sc.x;
        nax_frag<T> qf, k0, k1;
#pragma unroll
        for (short i = 0; i < 2; ++i) {
          const vec<T, 4> qv = nax_cell<T, W>(q_row[i], column);
          vec<T, 4> kv_[2];
#pragma unroll
          for (short f = 0; f < 2; ++f)
            kv_[f] = lies[f][i]
                         ? nax_cell<T, W>(k_at + ulong(16 * f + sc.y + 8 * i) * stride, column)
                         : vec<T, 4>(0);
#pragma unroll
          for (short j = 0; j < 4; ++j) {
            qf[i * 4 + j] = qv[j];
            k0[i * 4 + j] = kv_[0][j];
            k1[i * 4 + j] = kv_[1][j];
          }
        }
        nax_mma<true>(s0, s1, qf, k0, k1);
      }
      if constexpr (SPLIT > 1) {
        // Four quads a lane, two turns deep, so one barrier a step keeps a quick
        // simdgroup's next write off its peer's read.
        threadgroup float4 *slot = traded + (parity * 4 + sg) * 128 + lane;
        slot[0] = s0.lo;
        slot[32] = s0.hi;
        slot[64] = s1.lo;
        slot[96] = s1.hi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const threadgroup float4 *all = traded + (parity * 4 + sg - sg % SPLIT) * 128 + lane;
        s0 = nax_frag<float>(all[0], all[32]);
        s1 = nax_frag<float>(all[64], all[96]);
#pragma unroll
        for (short w = 1; w < SPLIT; ++w) {
          s0 += nax_frag<float>(all[w * 128], all[w * 128 + 32]);
          s1 += nax_frag<float>(all[w * 128 + 64], all[w * 128 + 96]);
        }
        parity ^= 1;
      }
      s0 *= log2_scale;
      s1 *= log2_scale;
      if constexpr (GENERIC) {
#pragma unroll
        for (short f = 0; f < 2; ++f)
#pragma unroll
          for (short i = 0; i < 2; ++i)
#pragma unroll
            for (short j = 0; j < 4; ++j) {
              const int key = base + 16 * f + sc.x + j;
              thread nax_frag<float> &s = f == 0 ? s0 : s1;
              bool keep = mine[i] && key < span.end;
              if (MASK == kMaskCustom && keep)
                keep = custom_keeps(bits, mask_indptr, span.segment, row[i] - span.q_begin,
                                    key - span.begin, span.end - span.begin);
              if (biased(MASK) && keep) {
                const int reach = 2 * max_len - 1;
                const int at =
                    clamp(key - span.begin - (row[i] - span.q_begin) + max_len - 1, 0, reach - 1);
                float b = bias[ulong(head) * reach + at];
                if (MASK == kMaskGated)
                  b *= gate_of(bits, row[i], heads, head);
                s[i * 4 + j] += b * M_LOG2E_F;
              }
              if (!keep)
                s[i * 4 + j] = NONE;
            }
      }
      nax_frag<half> p0, p1;
      float factor[2];
#pragma unroll
      for (short i = 0; i < 2; ++i) {
        const float4 a = i == 0 ? s0.lo : s0.hi, b = i == 0 ? s1.lo : s1.hi;
        const float4 m = max(a, b);
        float most = max(max(m.x, m.y), max(m.z, m.w));
        most = max(most, simd_shuffle_xor(most, ushort(1)));
        most = max(most, simd_shuffle_xor(most, ushort(8)));
        const float widened = max(maxima[i], most);
        // A row that has kept nothing yet subtracts 0: a dropped score's
        // exponent is zero either way.
        const float shift = widened > -1e29f ? widened : 0.0f;
        const float4 ea = fast::exp2(a - shift), eb = fast::exp2(b - shift);
        const float4 e = ea + eb;
        float sum = e.x + e.y + e.z + e.w;
        sum += simd_shuffle_xor(sum, ushort(1));
        sum += simd_shuffle_xor(sum, ushort(8));
#pragma unroll
        for (short j = 0; j < 4; ++j) {
          p0[i * 4 + j] = half(ea[j]);
          p1[i * 4 + j] = half(eb[j]);
        }
        factor[i] = fast::exp2(maxima[i] - shift);
        maxima[i] = widened;
        totals[i] = totals[i] * factor[i] + sum;
      }
#pragma unroll
      for (short d = 0; d < LANDED; ++d) {
        of[d].lo *= factor[0];
        of[d].hi *= factor[1];
      }
#pragma unroll
      for (short d = 0; d < LANDED; d += 2) {
        // Waits on nothing: it splits the output's accumulators into two halves
        // the compiler schedules apart (`attn/sdpa_nax.metal`). A simdgroup's,
        // as its group's others may walk fewer steps.
        if (d == (LANDED + 2) / 4 * 2)
          simdgroup_barrier(mem_flags::mem_none);
#pragma unroll
        for (short f = 0; f < 2; ++f) {
          nax_frag<T> v0, v1;
#pragma unroll
          for (short i = 0; i < 2; ++i) {
            const device T *at = v_at + ulong(16 * f + sc.y + 8 * i) * stride;
            const vec<T, 4> a =
                lies[f][i] ? nax_cell<T, W>(at, d * 16 + sc.x) : vec<T, 4>(0);
            const vec<T, 4> b =
                lies[f][i] ? nax_cell<T, W>(at, d * 16 + 16 + sc.x) : vec<T, 4>(0);
#pragma unroll
            for (short j = 0; j < 4; ++j) {
              v0[i * 4 + j] = a[j];
              v1[i * 4 + j] = b[j];
            }
          }
          nax_mma<false>(of[d], of[d + 1], f == 0 ? p0 : p1, v0, v1);
        }
      }
    };
    int base = span.begin;
    if (plain)
      for (; base + 32 <= span.end; base += 32)
        step(false_type{}, base);
    for (; base < span.end; base += 32)
      step(true_type{}, base);
#pragma unroll
    for (short i = 0; i < 2; ++i) {
      // (a row of no segment is another lane's, whose memory this may be)
      if (!mine[i] || span.segment < 0)
        continue;
      const float inverse = totals[i] > 0 ? 1.0f / totals[i] : 0;
      device T *to = o + (ulong(row[i]) * heads + head) * D + share;
#pragma unroll
      for (short d = 0; d < SCORED; ++d) {
        const int column = d * 16 + sc.x;
        if (column < W)
          *reinterpret_cast<device vec<T, 4> *>(to + column) =
              vec<T, 4>((i == 0 ? of[d].lo : of[d].hi) * inverse);
      }
    }
    sub = until;
  }
}

template <typename T, int D, int SPLIT, int MASK>
[[kernel, max_total_threads_per_threadgroup(128)]] void ragged_nax(
    const device T *q [[buffer(0)]], const device T *k [[buffer(1)]],
    const device T *v [[buffer(2)]], device T *o [[buffer(3)]],
    const device int *q_indptr [[buffer(4)]], const device int *kv_indptr [[buffer(5)]],
    const constant int &segments [[buffer(6)]], const constant int &kv_heads [[buffer(7)]],
    const constant float &sm_scale [[buffer(8)]], const device float *bias [[buffer(9)]],
    const constant int &max_len [[buffer(10)]], const constant int &rows [[buffer(11)]],
    const device uchar *bits [[buffer(12)]], const device int *mask_indptr [[buffer(13)]],
    uint2 tile [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort sgs [[simdgroups_per_threadgroup]]) {
  threadgroup float4 traded[SPLIT > 1 ? 2 * 4 * 128 : 1];
  const NaxCsr spans{q_indptr, kv_indptr, segments};
  // Whole heads a simdgroup: the group's take one head's rows side by side, so
  // each key they walk is read from memory once for all of them. A head shared
  // by `SPLIT` simdgroups keeps to one tile, as its shares meet at a barrier a step.
  const int per_group = SPLIT > 1 ? sgs / SPLIT : 1;
  const int across = SPLIT > 1 ? 1 : sgs;
  nax_attend<T, D, SPLIT, MASK>(q, k, v, o, int(grid.x) * per_group, kv_heads,
                             int(tile.x) * per_group + (SPLIT > 1 ? sg / SPLIT : 0), rows,
                             sm_scale, spans, bias, max_len, bits, mask_indptr, traded,
                             int(tile.y) * across + (SPLIT > 1 ? 0 : sg), lane, sg);
}

template <typename T, int D, int SPLIT>
[[kernel, max_total_threads_per_threadgroup(128)]] void voxel_nax(
    const device T *q [[buffer(0)]], const device T *k [[buffer(1)]],
    const device T *v [[buffer(2)]], device T *y [[buffer(3)]],
    const device int *grid [[buffer(4)]], const constant uint &rows [[buffer(5)]],
    const constant uint &clips [[buffer(6)]], const constant int &seg_frames [[buffer(7)]],
    const constant float &sm_scale [[buffer(8)]], const constant int &base [[buffer(9)]],
    uint tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float4 traded[SPLIT > 1 ? 2 * 4 * 128 : 1];
  const NaxClips spans{grid, int(clips), seg_frames, base};
  nax_attend<T, D, SPLIT, kMaskNone>(q, k, v, y, 1, 1, 0, int(rows), sm_scale, spans, nullptr, 0,
                                  nullptr, nullptr, traded, int(tile), lane, sg);
}

#define PIE_RAGGED_NAX_POINT(name, T, d, split, mask)                                              \
  template [[host_name(name)]] [[kernel]] void ragged_nax<T, d, split, mask>(                      \
      const device T *, const device T *, const device T *, device T *,                            \
      const device int *, const device int *, const constant int &, const constant int &,          \
      const constant float &, const device float *, const constant int &, const constant int &,    \
      const device uchar *, const device int *, uint2, uint2, ushort, ushort, ushort);

#define PIE_VOXEL_NAX_POINT(name, T, d, split)                                                     \
  template [[host_name(name)]] [[kernel]] void voxel_nax<T, d, split>(                             \
      const device T *, const device T *, const device T *, device T *,                            \
      const device int *, const constant uint &, const constant uint &, const constant int &,      \
      const constant float &, const constant int &, uint, ushort, ushort);
