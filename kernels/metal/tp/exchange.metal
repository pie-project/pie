// Tensor-parallel exchange kernels over a group's shared slots
// (backend-metal `tp`): every rank's slots lie `[rank][slot]` in one buffer
// bound from the exchange's parity. Sums run in rank order and accumulate in
// f32, so every rank lands the same bits.
// `coherent(system)` and the system scope are behind Metal's internals
// pragma (as in MLX's `fence.metal`): the host-read fence below needs both.
#pragma METAL internals : enable
#include <metal_stdlib>
using namespace metal;

// One rank's operand into its slot: `dst[i] = src[i]` for `n` elements.
template <typename T>
[[kernel]] void tp_copy(
    const device T* src [[buffer(0)]],
    device T* dst       [[buffer(1)]],
    const constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
  if (i < n) {
    dst[i] = src[i];
  }
}

// The sum over every rank's slot, from `offset` within each: `out[i] =
// sum_r slots[r * stride + offset + i]`, in rank order.
template <typename T>
[[kernel]] void tp_sum(
    const device T* slots [[buffer(0)]],
    device T* out         [[buffer(1)]],
    const constant uint& n      [[buffer(2)]],
    const constant uint& world  [[buffer(3)]],
    const constant uint& stride [[buffer(4)]],
    const constant uint& offset [[buffer(5)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= n) {
    return;
  }
  float acc = 0.0f;
  for (uint r = 0; r < world; ++r) {
    acc += float(slots[size_t(r) * stride + offset + i]);
  }
  out[i] = T(acc);
}

// A chunk of every rank's operand into its place, rank after rank: rank r's
// operand of `total` elements lies at `r * total`, and this chunk of `n` of
// its elements at `offset` within it: `out[r * total + offset + i] =
// slots[r * stride + i]`.
template <typename T>
[[kernel]] void tp_gather(
    const device T* slots [[buffer(0)]],
    device T* out         [[buffer(1)]],
    const constant uint& n      [[buffer(2)]],
    const constant uint& world  [[buffer(3)]],
    const constant uint& stride [[buffer(4)]],
    const constant uint& total  [[buffer(5)]],
    const constant uint& offset [[buffer(6)]],
    uint2 tid [[thread_position_in_grid]]) {
  const uint i = tid.x;
  const uint r = tid.y;
  if (i < n && r < world) {
    out[size_t(r) * total + offset + i] = slots[size_t(r) * stride + i];
  }
}

// A chunk of `rows` rows of every rank's `width`-wide operand side by side
// in each row of `out`: row `row0 + r` of `out` is every rank's row, in rank
// order (a column-split value gathered whole): `out[(row0 + r) * world *
// width + w * width + c] = slots[w * stride + r * width + c]`.
template <typename T>
[[kernel]] void tp_gather_rows(
    const device T* slots [[buffer(0)]],
    device T* out         [[buffer(1)]],
    const constant uint& width  [[buffer(2)]],
    const constant uint& world  [[buffer(3)]],
    const constant uint& stride [[buffer(4)]],
    const constant uint& row0   [[buffer(5)]],
    uint3 tid [[thread_position_in_grid]]) {
  const uint c = tid.x;
  const uint r = tid.y;
  const uint w = tid.z;
  if (c < width && w < world) {
    out[(size_t(row0) + r) * world * width + size_t(w) * width + c] =
        slots[size_t(w) * stride + size_t(r) * width + c];
  }
}

#define instantiate_tp(name, itype)                                   \
  template [[host_name("tp_copy_" #name)]] [[kernel]] void tp_copy<itype>( \
      const device itype*, device itype*, const constant uint&, uint);     \
  template [[host_name("tp_sum_" #name)]] [[kernel]] void tp_sum<itype>(   \
      const device itype*, device itype*, const constant uint&,            \
      const constant uint&, const constant uint&, const constant uint&,    \
      uint);                                                               \
  template [[host_name("tp_gather_" #name)]] [[kernel]] void tp_gather<itype>( \
      const device itype*, device itype*, const constant uint&,            \
      const constant uint&, const constant uint&, const constant uint&,    \
      const constant uint&, uint2);                                        \
  template [[host_name("tp_gather_rows_" #name)]] [[kernel]] void tp_gather_rows<itype>( \
      const device itype*, device itype*, const constant uint&,            \
      const constant uint&, const constant uint&, const constant uint&,    \
      uint3);

instantiate_tp(bfloat16, bfloat)
instantiate_tp(float16, half)
instantiate_tp(float32, float)

// Token ids move bit for bit (no float's flush of a small integer's bits).
template [[host_name("tp_copy_uint32")]] [[kernel]] void tp_copy<uint>(
    const device uint*, device uint*, const constant uint&, uint);
template [[host_name("tp_gather_uint32")]] [[kernel]] void tp_gather<uint>(
    const device uint*, device uint*, const constant uint&,
    const constant uint&, const constant uint&, const constant uint&,
    const constant uint&, uint2);

// A host read's handoff without the command buffer's completion (backend-metal
// `Run::host_read`): `host_coherent` rewrites the words the host is about to
// read through a system-coherent pointer, and `host_fence`, ordered after it
// by reading the same words, publishes `value` to a word the host spins on.
// A buffer's completion was seen reported ~700 ms after the GPU ran its last
// command in a fifth of a pipeline stage's fires.
#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
#endif
constexpr constant thread_scope host_scope = static_cast<thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__);

[[kernel]] void host_coherent(
    volatile coherent(system) device uint* x [[buffer(0)]],
    const constant uint& n [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
  if (i < n) {
    x[i] = x[i];
  }
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, host_scope);
}

[[kernel]] void host_fence(
    const device uint* after [[buffer(0)]],
    volatile coherent(system) device uint* word [[buffer(1)]],
    const constant uint& value [[buffer(2)]]) {
  (void)after;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, host_scope);
  word[0] = value;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, host_scope);
}

// `n` words of `src` staged in `dst` for the host, stored through a
// system-coherent pointer: `host_coherent` over a copy, in one launch.
[[kernel]] void host_stage(
    const device uint* src [[buffer(0)]],
    volatile coherent(system) device uint* dst [[buffer(1)]],
    const constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
  if (i < n) {
    dst[i] = src[i];
  }
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, host_scope);
}

// The GPU's half of a host-bridged collective's landing (MLX fast synch's
// wait): one thread spins until the host stores `value` (or later, wrapping)
// to `landed`, a running kernel seeing the host's store through the
// system-coherent pointer in under a microsecond. The buffer is never ended
// for the host: the work after this runs the moment the host's half lands.
// `after` orders it behind the publish its host half answers.
//
// A host half that never lands (its process killed, a lost exchange) must
// not hold the GPU forever: a spinning kernel keeps the process from exiting
// and its memory wired until the machine restarts. Past `AWAIT_SPINS` turns
// (~30 s at ~250 ns a turn on M5 Max) the await gives up and marks
// `landed[1]`, which fails the fire on the host; every await after it then
// gives up at once, so a dead host frees the GPU in one wait, not one per
// await still queued.
constant uint AWAIT_SPINS = 1u << 27;

[[kernel]] void host_await(
    const device uint* after [[buffer(0)]],
    volatile coherent(system) device uint* landed [[buffer(1)]],
    const constant uint& value [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
  (void)after;
  if (i != 0) {
    return;
  }
  uint spins = 0;
  while (int(landed[0] - value) < 0 && landed[1] == 0) {
    if (++spins == AWAIT_SPINS) {
      landed[1] = max(value, 1u);
      break;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, host_scope);
  }
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, host_scope);
}

// A ring-filled read's await on its fill (backend-metal `hold_fill_on`): the
// host seats the atoms `ids` name once the GPU publishes them, and lands
// `landed[2]` (the fills' own word: the host lands them in encode order, apart
// from the collectives' `landed[0]`). An id names atom `(id - first) / per`
// (a routed select's expert: `first` 0, `per` 1; a table's row: its band's
// first row, its rows a block), read as `pieces` table entries. Where the
// address table already names a slot for every piece of every atom the ids
// name, the read touches nothing the fill changes, and the await runs on
// without it; the host still seats them (an atom seated is only marked
// read). A table entry no slot holds names `vacant` (the ring's zero slot);
// an id past `[first, first + bound)` reads no piece (a rank's band drops
// it). Every evicting fill lands before the GPU passes its await, so no
// entry read here changes under it. Gives up as `host_await` does, on the
// same `landed[1]`.
[[kernel]] void host_await_seated(
    const device uint* after [[buffer(0)]],
    volatile coherent(system) device uint* landed [[buffer(1)]],
    const constant uint& value [[buffer(2)]],
    const device int* ids [[buffer(3)]],
    const constant uint& n [[buffer(4)]],
    volatile coherent(system) const device ulong* table [[buffer(5)]],
    const constant uint& pieces [[buffer(6)]],
    const constant uint& bound [[buffer(7)]],
    const constant ulong& vacant [[buffer(8)]],
    const constant int& first [[buffer(9)]],
    const constant uint& per [[buffer(10)]],
    uint i [[thread_position_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
  (void)after;
  threadgroup atomic_uint missing;
  if (i == 0) {
    atomic_store_explicit(&missing, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = i; k < n * pieces; k += threads) {
    const long id = long(ids[k / pieces]) - long(first);
    if (id >= 0 && ulong(id) < ulong(bound) &&
        table[(uint(id) / per) * pieces + k % pieces] == vacant) {
      atomic_store_explicit(&missing, 1u, memory_order_relaxed);
    }
  }
  // Each lane orders its coherent address reads before the fast path can finish.
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, host_scope);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (i != 0 || atomic_load_explicit(&missing, memory_order_relaxed) == 0) {
    return;
  }
  uint spins = 0;
  while (int(landed[2] - value) < 0 && landed[1] == 0) {
    if (++spins == AWAIT_SPINS) {
      landed[1] = max(value, 1u);
      break;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, host_scope);
  }
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, host_scope);
}

// `n` words the host wrote to `src` into `dst`, read through a
// system-coherent pointer: no line an earlier exchange left in a GPU cache is
// read in place of the host's bytes. `landed` orders it behind the await.
[[kernel]] void host_take(
    volatile coherent(system) const device uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    const constant uint& n [[buffer(2)]],
    const device uint* landed [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
  (void)landed;
  if (i < n) {
    dst[i] = src[i];
  }
}

// `host_await` and `host_take` in one launch, `dst` the result's own place:
// each threadgroup's first thread waits on the landing as `host_await` does
// (giving up on the same `landed[1]`), and its threadgroup then takes its
// words of `src` through the system-coherent pointer. No threadgroup reads
// a word before the host's store of it lands.
[[kernel]] void host_await_take(
    const device uint* after [[buffer(0)]],
    volatile coherent(system) device uint* landed [[buffer(1)]],
    const constant uint& value [[buffer(2)]],
    volatile coherent(system) const device uint* src [[buffer(3)]],
    device uint* dst [[buffer(4)]],
    const constant uint& n [[buffer(5)]],
    uint i [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
  (void)after;
  if (lid == 0) {
    uint spins = 0;
    while (int(landed[0] - value) < 0 && landed[1] == 0) {
      if (++spins == AWAIT_SPINS) {
        landed[1] = max(value, 1u);
        break;
      }
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, host_scope);
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, host_scope);
  }
  threadgroup_barrier(mem_flags::mem_device);
  if (i < n) {
    dst[i] = src[i];
  }
}
