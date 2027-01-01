// What the corrections of `lora.metal` and `lora_mpp.metal` share: where an
// adapter's planes lie, and the correction of rows no one adapter is of.

// One GPU address per adapter id: where that adapter's plane of a bank lies
// (an `Adapter` slot or zero plane).
template <typename T>
struct PlaneAt {
  const device T* at;
};

// The ranks by the rows a threadgroup corrects at once, at most.
constant constexpr uint kLoraWaist = 4096;

// `y + B (A x)` of the one row `row`, by the adapter it is routed to.
template <typename T>
static inline void lora_row(
    const device T* x,
    const device PlaneAt<T>* table_a,
    const device PlaneAt<T>* table_b,
    const device int* routes,
    const device T* y_in,
    device T* y_out,
    float scaling,
    uint in_width,
    uint out_width,
    uint rank,
    uint row,
    uint lid,
    uint simd_lid,
    uint simd_gid,
    uint threads,
    threadgroup float* waist) {
  const int adapter = routes[row];
  const device T* yin = y_in + size_t(row) * size_t(out_width);
  device T* out = y_out + size_t(row) * size_t(out_width);
  if (adapter < 0) {
    if (y_out != y_in) {
      for (uint n = lid; n < out_width; n += threads) {
        out[n] = yin[n];
      }
    }
    return;
  }

  const device T* down = table_a[adapter].at;
  const device T* up = table_b[adapter].at;
  const device T* a = x + size_t(row) * size_t(in_width);

  const uint n_simd = max((threads + 31u) / 32u, 1u);
  for (uint i = simd_gid; i < rank; i += n_simd) {
    const device T* w = down + size_t(i) * size_t(in_width);
    float acc = 0.0f;
    for (uint c = simd_lid; c < in_width; c += 32u) {
      acc += float(w[c]) * float(a[c]);
    }
    acc = simd_sum(acc);
    if (simd_lid == 0) waist[i] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint n = lid; n < out_width; n += threads) {
    const device T* brow = up + size_t(n) * size_t(rank);
    float acc = 0.0f;
    for (uint i = 0; i < rank; ++i) {
      acc += float(brow[i]) * waist[i];
    }
    out[n] = static_cast<T>(float(yin[n]) + scaling * acc);
  }
}

// The one adapter the `held` rows from `first` are routed to, or -1.
static inline int lora_alike(const device int* routes, uint first, uint held) {
  const int adapter = routes[first];
  bool alike = adapter >= 0;
  for (uint row = 1; row < held; ++row) {
    alike = alike && routes[first + row] == adapter;
  }
  return alike ? adapter : -1;
}
