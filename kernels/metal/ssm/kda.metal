#include <metal_stdlib>
using namespace metal;

#include "../prim/state_map.h"

template <typename T, int WIDTH, int DMAX>
[[kernel]] void kda_step(
    const device T* mixed          [[buffer(0)]],
    const device T* f              [[buffer(1)]],
    const device T* b              [[buffer(2)]],
    const device float* dt_bias    [[buffer(3)]],
    const device float* a_log      [[buffer(4)]],
    device float* rstate           [[buffer(5)]],
    const device uint* slots       [[buffer(6)]],
    device float* y                [[buffer(7)]],
    const constant int& heads      [[buffer(8)]],
    const constant int& head_dim   [[buffer(9)]],
    const constant float& norm_eps [[buffer(10)]],
    const constant float& gate_floor [[buffer(11)]],
    const device ulong* map        [[buffer(12)]],
    uint3 pos [[thread_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]]) {
  threadgroup float sq[DMAX];
  threadgroup float sk[DMAX];
  threadgroup float sg[DMAX];
  threadgroup float2 fold[WIDTH];

  const int tid = int(lpos.x);
  const int h = int(pos.y);
  const int n = int(pos.z);
  const int d = head_dim;
  const int plane = heads * head_dim;

  const size_t wide = size_t(plane);
  const size_t row = size_t(n) * 3 * wide;
  const size_t head = size_t(h) * size_t(d);

  float2 sums = float2(0.0f, 0.0f);

  for (int i = tid; i < d; i += WIDTH) {
    const float qv = float(mixed[row + head + size_t(i)]);
    const float kv = float(mixed[row + wide + head + size_t(i)]);
    sums += float2(qv * qv, kv * kv);
  }
  fold[tid] = sums;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int off = WIDTH / 2; off > 0; off >>= 1) {
    if (tid < off) {
      fold[tid] += fold[tid + off];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float qinv = metal::rsqrt(fold[0].x + norm_eps);
  const float kinv = metal::rsqrt(fold[0].y + norm_eps);

  const float alpha = metal::exp(a_log[h]);

  const float qscale = metal::rsqrt(float(d));
  for (int i = tid; i < d; i += WIDTH) {
    const size_t at = head + size_t(i);
    sq[i] = float(mixed[row + at]) * qinv * qscale;
    sk[i] = float(mixed[row + wide + at]) * kinv;
    const float z = float(f[size_t(n) * wide + at]) + dt_bias[at];
    if (gate_floor != 0.0f) {

      sg[i] = metal::exp(gate_floor / (1.0f + metal::exp(-alpha * z)));
    } else {
      const float sp = (z > 20.0f) ? z : metal::log(1.0f + metal::exp(z));
      sg[i] = metal::exp(-alpha * sp);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float beta =
      1.0f / (1.0f + metal::exp(-float(b[size_t(n) * size_t(heads) + size_t(h)])));
  device float* state =
      pie_state_atom(rstate, map, slots + size_t(n) * pie_state_pieces(map), uint(h),
                              ulong(d) * ulong(d));
  const size_t out = size_t(n) * wide + head;
  const size_t vbase = row + 2 * wide + head;

  for (int vi = tid; vi < d; vi += WIDTH) {
    device float* cell = state + size_t(vi) * size_t(d);
    float mem = 0.0f;
    for (int i = 0; i < d; ++i) {
      const float s = cell[i] * sg[i];
      cell[i] = s;
      mem += s * sk[i];
    }
    const float delta = (float(mixed[vbase + size_t(vi)]) - mem) * beta;
    float acc = 0.0f;
    for (int i = 0; i < d; ++i) {
      const float s = cell[i] + sk[i] * delta;
      cell[i] = s;
      acc += s * sq[i];
    }
    y[out + size_t(vi)] = acc;
  }
}

template <typename T, int WIDTH, int DMAX>
[[kernel]] void kda_chunked(
    const device T* mixed          [[buffer(0)]],
    const device int* indptr       [[buffer(1)]],
    const device T* f              [[buffer(2)]],
    const device T* b              [[buffer(3)]],
    const device float* dt_bias    [[buffer(4)]],
    const device float* a_log      [[buffer(5)]],
    device float* rstate           [[buffer(6)]],
    const device uint* slots       [[buffer(7)]],
    device float* y                [[buffer(8)]],
    const constant int& heads      [[buffer(9)]],
    const constant int& head_dim   [[buffer(10)]],
    const constant float& norm_eps [[buffer(11)]],
    const constant float& gate_floor [[buffer(12)]],
    const device ulong* map        [[buffer(13)]],
    uint3 pos [[thread_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]]) {
  threadgroup float sq[DMAX];
  threadgroup float sk[DMAX];
  threadgroup float sg[DMAX];
  threadgroup float2 fold[WIDTH];

  const int tid = int(lpos.x);
  const int h = int(pos.y);
  const int r = int(pos.z);
  const int begin = indptr[r];
  const int end = indptr[r + 1];

  if (end <= begin) {
    return;
  }
  const int d = head_dim;
  const int plane = heads * head_dim;

  const size_t wide = size_t(plane);
  const size_t head = size_t(h) * size_t(d);
  const float alpha = metal::exp(a_log[h]);

  const float qscale = metal::rsqrt(float(d));
  device float* state =
      pie_state_atom(rstate, map, slots + size_t(begin) * pie_state_pieces(map), uint(h),
                              ulong(d) * ulong(d));

  for (int t = begin; t < end; ++t) {
    const size_t row = size_t(t) * 3 * wide;

    float2 sums = float2(0.0f, 0.0f);

    for (int i = tid; i < d; i += WIDTH) {
      const float qv = float(mixed[row + head + size_t(i)]);
      const float kv = float(mixed[row + wide + head + size_t(i)]);
      sums += float2(qv * qv, kv * kv);
    }
    fold[tid] = sums;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int off = WIDTH / 2; off > 0; off >>= 1) {
      if (tid < off) {
        fold[tid] += fold[tid + off];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float qinv = metal::rsqrt(fold[0].x + norm_eps);
    const float kinv = metal::rsqrt(fold[0].y + norm_eps);

    for (int i = tid; i < d; i += WIDTH) {
      const size_t at = head + size_t(i);
      sq[i] = float(mixed[row + at]) * qinv * qscale;
      sk[i] = float(mixed[row + wide + at]) * kinv;
      const float z = float(f[size_t(t) * wide + at]) + dt_bias[at];
      if (gate_floor != 0.0f) {

        sg[i] = metal::exp(gate_floor / (1.0f + metal::exp(-alpha * z)));
      } else {
        const float sp = (z > 20.0f) ? z : metal::log(1.0f + metal::exp(z));
        sg[i] = metal::exp(-alpha * sp);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta = 1.0f /
        (1.0f + metal::exp(-float(b[size_t(t) * size_t(heads) + size_t(h)])));
    const size_t out = size_t(t) * wide + head;
    const size_t vbase = row + 2 * wide + head;

    for (int vi = tid; vi < d; vi += WIDTH) {
      device float* cell = state + size_t(vi) * size_t(d);
      float mem = 0.0f;
      for (int i = 0; i < d; ++i) {
        const float s = cell[i] * sg[i];
        cell[i] = s;
        mem += s * sk[i];
      }
      const float delta = (float(mixed[vbase + size_t(vi)]) - mem) * beta;
      float acc = 0.0f;
      for (int i = 0; i < d; ++i) {
        const float s = cell[i] + sk[i] * delta;
        cell[i] = s;
        acc += s * sq[i];
      }
      y[out + size_t(vi)] = acc;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <typename T, int WIDTH, int DMAX>
[[kernel]] void kda_committed(
    const device T* mixed          [[buffer(0)]],
    const device int* indptr       [[buffer(1)]],
    const device int* replay       [[buffer(2)]],
    const device int* commit       [[buffer(3)]],
    const device int* slots        [[buffer(4)]],
    const constant int& lane0      [[buffer(5)]],
    const device T* f              [[buffer(6)]],
    const device T* b              [[buffer(7)]],
    const device float* dt_bias    [[buffer(8)]],
    const device float* a_log      [[buffer(9)]],
    device float* rstate           [[buffer(10)]],
    device float* work             [[buffer(11)]],
    device float* y                [[buffer(12)]],
    const constant int& heads      [[buffer(13)]],
    const constant int& head_dim   [[buffer(14)]],
    const constant float& norm_eps [[buffer(15)]],
    const constant float& gate_floor [[buffer(16)]],
    const device ulong* map        [[buffer(17)]],
    device T* keys                 [[buffer(18)]],
    device float* u                [[buffer(19)]],
    uint3 pos [[thread_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]]) {
  threadgroup float sq[DMAX];
  threadgroup float sk[DMAX];
  threadgroup float sg[DMAX];
  threadgroup float2 fold[WIDTH];

  const int tid = int(lpos.x);
  const int h = int(pos.y);
  const int r = int(pos.z);
  int begin = indptr[r];
  for (int j = 0; j < r; ++j) {
    begin += replay[lane0 + j];
  }
  const int span = (indptr[r + 1] - indptr[r]) + replay[lane0 + r];
  if (span <= 0) {
    return;
  }
  const device int* ids = slots + size_t(lane0 + r) * pie_state_pieces(map);
  if (ids[0] < 0) {
    return;
  }
  int keep = commit[lane0 + r];
  if (keep > span) {
    keep = span;
  }

  const int d = head_dim;
  const int plane = heads * head_dim;
  const size_t wide = size_t(plane);
  const size_t head = size_t(h) * size_t(d);
  const float alpha = metal::exp(a_log[h]);
  const float qscale = metal::rsqrt(float(d));
  const size_t cells = size_t(d) * size_t(d);
  device float* bank = pie_state_atom(rstate, map, ids, uint(h), ulong(cells));
  device float* state = work + (size_t(r) * size_t(heads) + size_t(h)) * cells;

  for (int vi = tid; vi < d; vi += WIDTH) {
    for (int i = 0; i < d; ++i) {
      state[size_t(vi) * size_t(d) + size_t(i)] = bank[size_t(vi) * size_t(d) + size_t(i)];
    }
  }

  for (int t = 0; t < span; ++t) {
    const size_t tok = size_t(begin + t);
    const size_t row = tok * 3 * wide;

    float2 sums = float2(0.0f, 0.0f);
    for (int i = tid; i < d; i += WIDTH) {
      const float qv = float(mixed[row + head + size_t(i)]);
      const float kv = float(mixed[row + wide + head + size_t(i)]);
      sums += float2(qv * qv, kv * kv);
    }
    fold[tid] = sums;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int off = WIDTH / 2; off > 0; off >>= 1) {
      if (tid < off) {
        fold[tid] += fold[tid + off];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float qinv = metal::rsqrt(fold[0].x + norm_eps);
    const float kinv = metal::rsqrt(fold[0].y + norm_eps);

    for (int i = tid; i < d; i += WIDTH) {
      const size_t at = head + size_t(i);
      sq[i] = float(mixed[row + at]) * qinv * qscale;
      sk[i] = float(mixed[row + wide + at]) * kinv;
      const float z = float(f[tok * wide + at]) + dt_bias[at];
      if (gate_floor != 0.0f) {
        sg[i] = metal::exp(gate_floor / (1.0f + metal::exp(-alpha * z)));
      } else {
        const float sp = (z > 20.0f) ? z : metal::log(1.0f + metal::exp(z));
        sg[i] = metal::exp(-alpha * sp);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta =
        1.0f / (1.0f + metal::exp(-float(b[tok * size_t(heads) + size_t(h)])));
    const size_t out = tok * wide + head;
    const size_t vbase = row + 2 * wide + head;

    for (int vi = tid; vi < d; vi += WIDTH) {
      device float* cell = state + size_t(vi) * size_t(d);
      float mem = 0.0f;
      for (int i = 0; i < d; ++i) {
        const float s = cell[i] * sg[i];
        cell[i] = s;
        mem += s * sk[i];
      }
      const float delta = (float(mixed[vbase + size_t(vi)]) - mem) * beta;
      // An own row's keys and corrected value land by the fire's rows.
      if (t >= replay[lane0 + r]) {
        const size_t own = size_t(indptr[r] + t - replay[lane0 + r]) * wide + head + size_t(vi);
        keys[own] = mixed[row + wide + head + size_t(vi)];
        u[own] = delta;
      }
      float acc = 0.0f;
      for (int i = 0; i < d; ++i) {
        const float s = cell[i] + sk[i] * delta;
        cell[i] = s;
        acc += s * sq[i];
      }
      y[out + size_t(vi)] = acc;
      if (t + 1 == keep) {
        device float* durable = bank + size_t(vi) * size_t(d);
        for (int i = 0; i < d; ++i) {
          durable[i] = cell[i];
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// A beam group's fold before the layer's step: the group's state takes the
// `n` rows every live beam shares, from its first lane's buffered forget
// rows, keys and `u`: `S <- S diag(alpha) + u k^T`, each key normed as the
// scan norms it, no value recomputed. That lane's page table row starts `n`
// rows past them, so row `t` is its extended row `t - n`. `folds` holds
// `[lane, n]` a group: the folding groups lead it and the first entry of no
// rows ends it.
template <typename T, int WIDTH, int DMAX>
[[kernel]] void kda_group_fold(
    const device int* folds          [[buffer(0)]],
    const constant int& lane0        [[buffer(1)]],
    const constant int& lanes        [[buffer(2)]],
    const device int* slots          [[buffer(3)]],
    const device float* dt_bias      [[buffer(4)]],
    const device float* a_log        [[buffer(5)]],
    device float* rstate             [[buffer(6)]],
    const constant int& heads        [[buffer(7)]],
    const constant int& head_dim     [[buffer(8)]],
    const constant float& norm_eps   [[buffer(9)]],
    const constant float& gate_floor [[buffer(10)]],
    device uchar* f_slab             [[buffer(11)]],
    const device int* page_table     [[buffer(12)]],
    const constant uint& page_tokens [[buffer(13)]],
    const constant uint& page_bytes  [[buffer(14)]],
    const constant uint& f_row_bytes [[buffer(15)]],
    device uchar* key_slab           [[buffer(16)]],
    const constant uint& key_row_bytes [[buffer(17)]],
    device uchar* u_slab             [[buffer(18)]],
    const constant uint& u_row_bytes [[buffer(19)]],
    const device ulong* map          [[buffer(20)]],
    const constant uint& page_ints   [[buffer(21)]],
    uint3 pos [[thread_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sk[DMAX];
  threadgroup float sg[DMAX];
  threadgroup float parts[WIDTH];
  const int tid = int(lpos.x);
  const int h = int(pos.y);
  const int d = head_dim;
  const size_t head = size_t(h) * size_t(d);
  const float alpha = metal::exp(a_log[h]);
  for (int g = 0; folds[2 * g + 1] > 0; ++g) {
    const int at_lane = folds[2 * g];
    const int rows = folds[2 * g + 1];
    const device int* ids = slots + size_t(at_lane) * pie_state_pieces(map);
    if (at_lane < lane0 || at_lane >= lane0 + lanes || ids[0] < 0) {
      continue;
    }
    const device int* pages = page_table + size_t(at_lane) * page_ints;
    device float* state =
        pie_state_atom(rstate, map, ids, uint(h), ulong(d) * ulong(d));
    for (int t = 0; t < rows; ++t) {
      const uint at = uint(pages[0] + t - rows);
      const uint page = uint(pages[1 + at / page_tokens]);
      const size_t in_page = size_t(at % page_tokens);
      const device T* f = reinterpret_cast<const device T*>(
          pie_page(f_slab, page, page_bytes, 1) + in_page * f_row_bytes);
      const device T* key = reinterpret_cast<const device T*>(
          pie_page(key_slab, page, page_bytes, 1) + in_page * key_row_bytes);
      const device float* u = reinterpret_cast<const device float*>(
          pie_page(u_slab, page, page_bytes, 1) + in_page * u_row_bytes);
      float sum = 0.0f;
      for (int i = tid; i < d; i += WIDTH) {
        const float k = float(key[head + size_t(i)]);
        const float z = float(f[head + size_t(i)]) + dt_bias[head + size_t(i)];
        sk[i] = k;
        sum += k * k;
        if (gate_floor != 0.0f) {
          sg[i] = metal::exp(gate_floor / (1.0f + metal::exp(-alpha * z)));
        } else {
          sg[i] = metal::exp(-alpha * ((z > 20.0f) ? z : metal::log(1.0f + metal::exp(z))));
        }
      }
      sum = simd_sum(sum);
      if (simd_lane == 0) {
        parts[simd_group] = sum;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      sum = 0.0f;
      for (int i = 0; i < WIDTH / 32; ++i) {
        sum += parts[i];
      }
      const float kinv = metal::rsqrt(sum + norm_eps);
      for (int vi = tid; vi < d; vi += WIDTH) {
        device float* cell = state + size_t(vi) * size_t(d);
        const float value = u[head + size_t(vi)] * kinv;
        for (int i = 0; i < d; ++i) {
          cell[i] = cell[i] * sg[i] + sk[i] * value;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template [[host_name("kda_group_fold_bfloat16")]]
[[kernel]] void kda_group_fold<bfloat, 128, 256>(
    const device int*, const constant int&, const constant int&, const device int*,
    const device float*, const device float*, device float*, const constant int&,
    const constant int&, const constant float&, const constant float&, device uchar*,
    const device int*, const constant uint&, const constant uint&, const constant uint&,
    device uchar*, const constant uint&, device uchar*, const constant uint&,
    const device ulong*, const constant uint&, uint3, uint3, uint, uint);

#define instantiate_kda_committed(name, itype, width, dmax)              \
  template [[host_name("kda_committed_" #name)]]                         \
  [[kernel]] void kda_committed<itype, width, dmax>(                     \
      const device itype*, const device int*, const device int*,         \
      const device int*, const device int*, const constant int&,         \
      const device itype*, const device itype*,                          \
      const device float*, const device float*, device float*,           \
      device float*, device float*,                                      \
      const constant int&, const constant int&, const constant float&,   \
      const constant float&, const device ulong*, device itype*,         \
      device float*, uint3, uint3);

#define instantiate_kda_step(name, itype, width, dmax)                   \
  template [[host_name("kda_step_" #name)]]                              \
  [[kernel]] void kda_step<itype, width, dmax>(                          \
      const device itype*, const device itype*, const device itype*,     \
      const device float*, const device float*, device float*,           \
      const device uint*, device float*,                                 \
      const constant int&, const constant int&, const constant float&,   \
      const constant float&, const device ulong*, uint3, uint3);

#define instantiate_kda_chunked(name, itype, width, dmax)                \
  template [[host_name("kda_chunked_" #name)]]                           \
  [[kernel]] void kda_chunked<itype, width, dmax>(                       \
      const device itype*, const device int*, const device itype*,       \
      const device itype*, const device float*, const device float*,     \
      device float*, const device uint*, device float*,                  \
      const constant int&, const constant int&, const constant float&,   \
      const constant float&, const device ulong*, uint3, uint3);

instantiate_kda_step(bfloat16, bfloat, 128, 256)

instantiate_kda_chunked(bfloat16, bfloat, 128, 256)

instantiate_kda_committed(bfloat16, bfloat, 128, 256)
