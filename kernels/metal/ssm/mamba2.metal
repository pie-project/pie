#include <metal_stdlib>
using namespace metal;

#include "../prim/state_map.h"

#ifndef PIE_RS_SNAPSHOTS
#define PIE_RS_SNAPSHOTS 4
#endif

// Mamba-2: a head's state `[head_dim = P][state_dim = 128]` in f32, its
// rows read off one convolved `xbc` row (`x`, then the groups' `B`, then
// their `C`), its decay `exp(-exp(A_log) dt)` one scalar a step. A
// threadgroup a (lane, head), four threads a state row, each 32 of its
// columns in registers. Lands `(C S + D x) * silu(z)`; the group norm runs
// after. CUDA's `mamba2_step`, step for step.
//
// A buffering fire (`mamba2_committed`) walks a lane's extended rows, those
// it carries ahead of its own, and stores the state as it stands after the
// rows it commits alone; each own row's convolved `x | B` lands in its
// buffer plane, by which a beam group's fold (`mamba2_group_fold`) reads it.
constant constexpr int M2_N = 128;
constant constexpr int M2_PER = M2_N / 4;


// The rows `begin..end` of `xbc` and `dt`, those from `own` on the lane's
// own: `z`, `y` and `xb` hold them from their row 0. The state is stored
// after row `keep - 1`.
template <typename T, int P>
METAL_FUNC void mamba2_walk(
    const device T* xbc, const device T* dt, const device T* z,
    const device float* a_log, const device float* dt_bias, const device float* skip_d,
    device float* rstate, device T* y, int heads, int groups, int h,
    int begin, int end, int own, int keep, device T* xb,
    const device ulong* map, const device uint* ids, const device int* snap,
    threadgroup float* sb, threadgroup float* sc, uint tid) {
  const int p = int(tid) / 4;
  const int q = int(tid) % 4;
  const int inner = heads * P;
  const size_t width = size_t(inner + 2 * groups * M2_N);
  const int g = h / (heads / groups);
  const size_t head = size_t(P) * size_t(M2_N);
  const size_t cell = size_t(p) * M2_N + size_t(q) * M2_PER;
  device float* state = pie_state_atom(rstate, map, ids, uint(h), ulong(head)) + cell;
  float s[M2_PER];
  for (int i = 0; i < M2_PER; ++i) s[i] = state[i];
  const float neg_a = -metal::exp(a_log[h]);
  const float bias = dt_bias[h];
  const float skip = skip_d[h];
  int snapped = 0;
  int snap_at = snap != nullptr && snap[0] > 0 ? begin + snap[0] : -1;

  for (int t = begin; t < end; ++t) {
    const size_t row = size_t(t) * width;
    for (int i = int(tid); i < M2_N; i += 4 * P) {
      sb[i] = float(xbc[row + size_t(inner + g * M2_N + i)]);
      sc[i] = float(xbc[row + size_t(inner + (groups + g) * M2_N + i)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float raw = float(dt[size_t(t) * size_t(heads) + size_t(h)]) + bias;
    const float step = raw > 20.0f ? raw : metal::log(1.0f + metal::exp(raw));
    const float decay = metal::exp(neg_a * step);
    const float xp = float(xbc[row + size_t(h * P + p)]);
    const float dx = step * xp;
    float acc = 0.0f;
    for (int i = 0; i < M2_PER; ++i) {
      const int n = q * M2_PER + i;
      s[i] = s[i] * decay + dx * sb[n];
      acc += s[i] * sc[n];
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    if (q == 0 && t >= own) {
      const size_t o = size_t(t - own) * size_t(inner) + size_t(h * P + p);
      const float zv = float(z[o]);
      y[o] = T((acc + skip * xp) * (zv / (1.0f + metal::exp(-zv))));
    }
    if (xb != nullptr && t >= own) {
      device T* landed = xb + size_t(t - own) * size_t(inner + groups * M2_N);
      if (q == 0) {
        landed[h * P + p] = xbc[row + size_t(h * P + p)];
      }
      for (int i = int(tid); h % (heads / groups) == 0 && i < M2_N; i += 4 * P) {
        landed[inner + g * M2_N + i] = xbc[row + size_t(inner + g * M2_N + i)];
      }
    }
    if (t + 1 == keep) {
      for (int i = 0; i < M2_PER; ++i) state[i] = s[i];
    }
    // The state as of a snapshot row lands in a slot of its own.
    if (t + 1 == snap_at) {
      device float* landed =
          pie_state_atom(rstate, map, snap + PIE_RS_SNAPSHOTS + snapped * int(pie_state_pieces(map)),
                         uint(h), ulong(head)) +
          cell;
      for (int i = 0; i < M2_PER; ++i) landed[i] = s[i];
      ++snapped;
      snap_at = snapped < PIE_RS_SNAPSHOTS && snap[snapped] > 0 ? begin + snap[snapped] : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// One step a row, its slot the row's.
template <typename T, int P>
[[kernel]] void mamba2_step(
    const device T* xbc            [[buffer(0)]],
    const device T* dt             [[buffer(1)]],
    const device T* z              [[buffer(2)]],
    const device float* a_log      [[buffer(3)]],
    const device float* dt_bias    [[buffer(4)]],
    const device float* skip_d     [[buffer(5)]],
    device float* rstate           [[buffer(6)]],
    const device uint* slots       [[buffer(7)]],
    device T* y                    [[buffer(8)]],
    const constant int& heads      [[buffer(9)]],
    const constant int& groups     [[buffer(10)]],
    const device ulong* map        [[buffer(11)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]]) {
  threadgroup float sb[M2_N];
  threadgroup float sc[M2_N];
  const int r = int(tg.z);
  mamba2_walk<T, P>(xbc, dt, z, a_log, dt_bias, skip_d, rstate, y, heads, groups, int(tg.y),
                 r, r + 1, 0, r + 1, nullptr, map, slots + size_t(r) * pie_state_pieces(map), nullptr, sb, sc,
                 lpos.x);
}

// A prompt's walk a request, its rows `indptr[r]..indptr[r + 1]`, its slot
// its first row's; the state as of each snapshot row lands in that row's slot.
template <typename T, int P>
[[kernel]] void mamba2_chunked(
    const device T* xbc            [[buffer(0)]],
    const device int* indptr       [[buffer(1)]],
    const device T* dt             [[buffer(2)]],
    const device T* z              [[buffer(3)]],
    const device float* a_log      [[buffer(4)]],
    const device float* dt_bias    [[buffer(5)]],
    const device float* skip_d     [[buffer(6)]],
    device float* rstate           [[buffer(7)]],
    const device uint* slots       [[buffer(8)]],
    device T* y                    [[buffer(9)]],
    const constant int& heads      [[buffer(10)]],
    const constant int& groups     [[buffer(11)]],
    const device int* snaps        [[buffer(12)]],
    const constant int& snap_lane0 [[buffer(13)]],
    const device ulong* map        [[buffer(14)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]]) {
  threadgroup float sb[M2_N];
  threadgroup float sc[M2_N];
  const int r = int(tg.z);
  const int begin = indptr[r];
  const int end = indptr[r + 1];
  if (end <= begin) {
    return;
  }
  const device int* snap =
      snap_lane0 >= 0
          ? snaps + size_t(snap_lane0 + r) * pie_state_snap_row(map) * PIE_RS_SNAPSHOTS
          : nullptr;
  mamba2_walk<T, P>(xbc, dt, z, a_log, dt_bias, skip_d, rstate, y, heads, groups, int(tg.y),
                 begin, end, 0, end, nullptr, map, slots + size_t(begin) * pie_state_pieces(map), snap, sb, sc,
                 lpos.x);
}

// A buffering fire's walk a lane over its extended rows.
template <typename T, int P>
[[kernel]] void mamba2_committed(
    const device T* xbc            [[buffer(0)]],
    const device int* indptr       [[buffer(1)]],
    const device int* replay       [[buffer(2)]],
    const device int* commit       [[buffer(3)]],
    const device int* slots        [[buffer(4)]],
    const constant int& lane0      [[buffer(5)]],
    const device T* dt             [[buffer(6)]],
    const device T* z              [[buffer(7)]],
    const device float* a_log      [[buffer(8)]],
    const device float* dt_bias    [[buffer(9)]],
    const device float* skip_d     [[buffer(10)]],
    device float* rstate           [[buffer(11)]],
    device T* y                    [[buffer(12)]],
    device T* xb                   [[buffer(13)]],
    const constant int& heads      [[buffer(14)]],
    const constant int& groups     [[buffer(15)]],
    const device int* snaps        [[buffer(16)]],
    const constant int& snap_lane0 [[buffer(17)]],
    const device ulong* map        [[buffer(18)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]]) {
  threadgroup float sb[M2_N];
  threadgroup float sc[M2_N];
  const int r = int(tg.z);
  int begin = indptr[r];
  for (int j = 0; j < r; ++j) {
    begin += replay[lane0 + j];
  }
  const int own = begin + replay[lane0 + r];
  const int end = own + indptr[r + 1] - indptr[r];
  const device int* ids = slots + size_t(lane0 + r) * pie_state_pieces(map);
  if (end <= begin || ids[0] < 0) {
    return;
  }
  const int keep = commit[lane0 + r] > 0 ? min(begin + commit[lane0 + r], end) : -1;
  const device int* snap =
      snap_lane0 >= 0
          ? snaps + size_t(snap_lane0 + r) * pie_state_snap_row(map) * PIE_RS_SNAPSHOTS
          : nullptr;
  const size_t at = size_t(indptr[r]);
  const size_t inner = size_t(heads) * P;
  mamba2_walk<T, P>(xbc, dt, z + at * inner, a_log, dt_bias, skip_d, rstate, y + at * inner,
                 heads, groups, int(tg.y), begin, end, own, keep,
                 xb + at * (inner + size_t(groups) * M2_N), map,
                 reinterpret_cast<const device uint*>(ids), snap, sb, sc, lpos.x);
}

// A beam group's fold before the layer's step: the group's state takes the
// `n` rows every live beam shares, from its first lane's buffered `x | B` and
// `dt`. That lane's page table row starts `n` rows past them, so row `t` is
// its extended row `t - n`. `folds` holds `[lane, n]` a group: the folding
// groups lead it and the first entry of no rows ends it.
template <typename T, int P>
[[kernel]] void mamba2_group_fold(
    const device int* folds          [[buffer(0)]],
    const constant int& lane0        [[buffer(1)]],
    const constant int& lanes        [[buffer(2)]],
    const device int* slots          [[buffer(3)]],
    const device float* a_log        [[buffer(4)]],
    const device float* dt_bias      [[buffer(5)]],
    device float* rstate             [[buffer(6)]],
    const constant int& heads        [[buffer(7)]],
    const constant int& groups       [[buffer(8)]],
    device uchar* xb_slab            [[buffer(9)]],
    const device int* page_table     [[buffer(10)]],
    const constant uint& page_tokens [[buffer(11)]],
    const constant uint& page_bytes  [[buffer(12)]],
    const constant uint& xb_row_bytes [[buffer(13)]],
    device uchar* dt_slab            [[buffer(14)]],
    const constant uint& dt_row_bytes [[buffer(15)]],
    const device ulong* map          [[buffer(16)]],
    const constant uint& page_ints   [[buffer(17)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]]) {
  const int p = int(lpos.x) / 4;
  const int q = int(lpos.x) % 4;
  const int h = int(tg.y);
  const int b0 = heads * P + (h / (heads / groups)) * M2_N + q * M2_PER;
  const float neg_a = -metal::exp(a_log[h]);
  for (int f = 0; folds[2 * f + 1] > 0; ++f) {
    const int at_lane = folds[2 * f];
    const int rows = folds[2 * f + 1];
    const device int* ids = slots + size_t(at_lane) * pie_state_pieces(map);
    if (at_lane < lane0 || at_lane >= lane0 + lanes || ids[0] < 0) {
      continue;
    }
    const device int* pages = page_table + size_t(at_lane) * page_ints;
    device float* state = pie_state_atom(rstate, map, ids, uint(h), ulong(P) * M2_N) +
                          size_t(p) * M2_N + size_t(q) * M2_PER;
    float s[M2_PER];
    for (int i = 0; i < M2_PER; ++i) s[i] = state[i];
    for (int t = 0; t < rows; ++t) {
      const uint at = uint(pages[0] + t - rows);
      const uint page = uint(pages[1 + at / page_tokens]);
      const device T* xb = reinterpret_cast<const device T*>(
          pie_page(xb_slab, page, page_bytes, 1) + size_t(at % page_tokens) * xb_row_bytes);
      const device T* dt = reinterpret_cast<const device T*>(
          pie_page(dt_slab, page, page_bytes, 1) + size_t(at % page_tokens) * dt_row_bytes);
      const float raw = float(dt[h]) + dt_bias[h];
      const float step = raw > 20.0f ? raw : metal::log(1.0f + metal::exp(raw));
      const float decay = metal::exp(neg_a * step);
      const float dx = step * float(xb[h * P + p]);
      for (int i = 0; i < M2_PER; ++i) s[i] = s[i] * decay + dx * float(xb[b0 + i]);
    }
    for (int i = 0; i < M2_PER; ++i) state[i] = s[i];
  }
}

#define instantiate_mamba2(name, P) \
  template [[host_name("mamba2_committed_" #name)]] [[kernel]] void mamba2_committed<bfloat, P>( \
      const device bfloat*, const device int*, const device int*, const device int*, \
      const device int*, const constant int&, const device bfloat*, const device bfloat*, \
      const device float*, const device float*, const device float*, device float*, \
      device bfloat*, device bfloat*, const constant int&, const constant int&, \
      const device int*, const constant int&, const device ulong*, uint3, uint3); \
  template [[host_name("mamba2_group_fold_" #name)]] [[kernel]] void mamba2_group_fold<bfloat, P>( \
      const device int*, const constant int&, const constant int&, const device int*, \
      const device float*, const device float*, device float*, const constant int&, \
      const constant int&, device uchar*, const device int*, const constant uint&, \
      const constant uint&, const constant uint&, device uchar*, const constant uint&, \
      const device ulong*, const constant uint&, uint3, uint3); \
  template [[host_name("mamba2_step_" #name)]] [[kernel]] void mamba2_step<bfloat, P>( \
      const device bfloat*, const device bfloat*, const device bfloat*, const device float*, \
      const device float*, const device float*, device float*, const device uint*, \
      device bfloat*, const constant int&, const constant int&, const device ulong*, uint3, \
      uint3); \
  template [[host_name("mamba2_chunked_" #name)]] [[kernel]] void mamba2_chunked<bfloat, P>( \
      const device bfloat*, const device int*, const device bfloat*, const device bfloat*, \
      const device float*, const device float*, const device float*, device float*, \
      const device uint*, device bfloat*, const constant int&, const constant int&, \
      const device int*, const constant int&, const device ulong*, uint3, uint3)

// The head widths served.
instantiate_mamba2(p64_bfloat16, 64);
instantiate_mamba2(p80_bfloat16, 80);
