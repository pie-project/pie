#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;

// PTQ1_0 ternary decode-in-dot (Dtype::Ptq1_0, spelled `g128_t3_f16_n`).
//
// A block is 28 bytes for 128 weights (1.75 bpw): `qs[24]` (5 base-3 trits per
// byte) + `qh[2]` (4 trits per byte) + a trailing fp16 scale `d`. A weight is
// `value = (trit - 1) * d`, trit in {0,1,2} -> {-1,0,+1}. The scale is INLINE
// per block; there is NO separate scales plane. row_bytes = ceil(K/128) * 28,
// a whole number of 4-byte words (a block is 7 of them), so every block of a
// row starts word-aligned.
//
// This mirrors the host oracle `checkpoint::codec::ptq1_0::decode_block` byte
// for byte, which is itself bit-exact against the fork's own
// `dequantize_row_ptq1_0` (PrismML-Eng llama.cpp, branch `prism`). The subtle
// part is the *staging*: for a 24-byte `qs` the fork walks chunks {16,8} (the
// 32-chunk never fits), emitting elements in NATURAL order 0..127; the `qh`
// tail carries elements 120..127. So element `e` of a block is
//   e <  80: trit e/16       of qs byte e%16
//   e < 120: trit (e-80)/8   of qs byte 16 + (e-80)%8
//   else   : trit (e-120)/2  of qh byte (e-120)%2
// and trit `n` of a byte is `(((byte * 3^n) & 0xff) * 3) >> 8`, i.e. the byte
// multiplied by 3 n+1 times, keeping the low 8 bits between steps and reading
// the carry out of bit 8.
//
// Two bytes are walked at once in the 16-bit halves of one word (`ptq1_0_pair`):
// a byte times 3 stays under 2^10, so the halves never carry into each other.

#define PTQ1_0_BLOCK 128
#define PTQ1_0_BLOCK_BYTES 28

// Bytes 0 and 2 of `w` in the low and high 16-bit halves.
inline uint ptq1_0_even(uint w) { return w & 0x00FF00FFu; }
// Bytes 1 and 3 of `w` in the low and high 16-bit halves.
inline uint ptq1_0_odd(uint w) { return (w >> 8) & 0x00FF00FFu; }

// One trit step over a pair of bytes held in 16-bit halves: the next trit of
// the low byte in `lo`, of the high byte in `hi`, and the pair advanced.
inline uint ptq1_0_step(uint pair, thread float &lo, thread float &hi) {
  const uint p = pair + (pair << 1);
  lo = float((p >> 8) & 3u);
  hi = float(p >> 24);
  return p & 0x00FF00FFu;
}

// --------------------------------------------------------------------------
// Matrix-vector decode-in-dot.
//
// A threadgroup is 2 simdgroups of 4 output rows each (8 rows a threadgroup).
// A simdgroup walks a row's blocks 8 at a time: lane `slot * 4 + q` takes
// block `slot` (of the 8) and, inside it, quarter `q`:
//   qs word q            -> elements 16n + 4q + c   (n < 5, c < 4)   20 weights
//   qs bytes 16+2q, +1   -> elements 80 + 8n + 2q + c (n < 5, c < 2) 10 weights
//   qh byte q (q < 2)    -> elements 120 + 2n + q   (n < 4)           4 weights
// so the 32 lanes read 8 consecutive blocks (224 contiguous bytes) of a row a
// step. A weight is `(t - 1) * d`; the dot is formed as `d * (sum t*x - sum x)`
// so the `-1` costs one sum of the activation per block, shared by the rows.
//
// `NV` activation vectors share each decoded block: threadgroup x is the
// vector group `[tid.x * NV, tid.x * NV + NV)`, clipped to `m`.
// --------------------------------------------------------------------------

// The activations one lane meets in one block of one vector.
struct ptq1_0_xs {
  float a[5][4];
  float b[5][2];
  float c[4];
  float sum;
};

template <typename Ti>
inline void ptq1_0_load_x(const device Ti *xb, int q, thread ptq1_0_xs &xs) {
  float sum = 0.0f;
#pragma unroll
  for (int n = 0; n < 5; n++) {
#pragma unroll
    for (int c = 0; c < 4; c++) {
      xs.a[n][c] = float(xb[16 * n + 4 * q + c]);
      sum += xs.a[n][c];
    }
#pragma unroll
    for (int c = 0; c < 2; c++) {
      xs.b[n][c] = float(xb[80 + 8 * n + 2 * q + c]);
      sum += xs.b[n][c];
    }
  }
#pragma unroll
  for (int n = 0; n < 4; n++) {
    xs.c[n] = q < 2 ? float(xb[120 + 2 * n + q]) : 0.0f;
    sum += xs.c[n];
  }
  xs.sum = sum;
}

// The trits one lane decodes from one block, as floats (in the order of
// `ptq1_0_xs`), and the block's scale.
struct ptq1_0_ts {
  float a[5][4];
  float b[5][2];
  float c[4];
  float d;
};

inline void ptq1_0_decode_quarter(const device uint8_t *blk, int q, thread ptq1_0_ts &ts) {
  const uint w0 = *reinterpret_cast<const device uint *>(blk + 4 * q);
  const uint w1 = uint(*reinterpret_cast<const device ushort *>(blk + 16 + 2 * q));
  const uint w2 = *reinterpret_cast<const device uint *>(blk + 24);
  ts.d = float(as_type<half>(ushort(w2 >> 16)));
  uint even = ptq1_0_even(w0), odd = ptq1_0_odd(w0);
  uint pair = (w1 & 0xFFu) | ((w1 & 0xFF00u) << 8);
#pragma unroll
  for (int n = 0; n < 5; n++) {
    even = ptq1_0_step(even, ts.a[n][0], ts.a[n][2]);
    odd = ptq1_0_step(odd, ts.a[n][1], ts.a[n][3]);
    pair = ptq1_0_step(pair, ts.b[n][0], ts.b[n][1]);
  }
  // A lane past the two qh bytes decodes garbage here; its activations are 0.
  uint tail = (w2 >> (8 * (q & 1))) & 0xFFu;
#pragma unroll
  for (int n = 0; n < 4; n++) {
    tail += tail << 1;
    ts.c[n] = float(tail >> 8);
    tail &= 0xFFu;
  }
}

inline float ptq1_0_dot(thread const ptq1_0_ts &ts, thread const ptq1_0_xs &xs) {
  float acc = 0.0f;
#pragma unroll
  for (int n = 0; n < 5; n++) {
#pragma unroll
    for (int c = 0; c < 4; c++)
      acc = fma(ts.a[n][c], xs.a[n][c], acc);
#pragma unroll
    for (int c = 0; c < 2; c++)
      acc = fma(ts.b[n][c], xs.b[n][c], acc);
  }
#pragma unroll
  for (int n = 0; n < 4; n++)
    acc = fma(ts.c[n], xs.c[n], acc);
  return ts.d * (acc - xs.sum);
}

// One vector: the trits through their floors. A byte `b`'s trit `n` is
// `F(n+1) - 3 F(n)`, `F(m) = floor(b 3^m / 256)` (the multiply-by-3 walk above
// read as fixed point, `F(0) = 0`), so a byte's five weights against
// activations `x_0..x_4` sum to `sum_m F(m) y_m` with `y_m = x_{m-1} - 3 x_m`
// (`y_5 = x_4`): each weight one multiply, one floor and one fma, the
// activations' `y` formed once a block and shared by the rows. `b 3^m / 256`
// is exact in f32 (at most 255 * 243), so the floor is the integer walk's.
// The trits' `-1` is the block's activation sum, as above.
constant float PTQ1_0_POW3[6] = {
    1.0f / 256.0f, 3.0f / 256.0f, 9.0f / 256.0f, 27.0f / 256.0f, 81.0f / 256.0f, 243.0f / 256.0f};

// One lane's `y` in one block: qs word bytes `a[c]`, qs tail bytes `b[c]`,
// the qh byte `c` (4 trits; zero for a lane past the two qh bytes).
struct ptq1_0_ys {
  float a[4][5];
  float b[2][5];
  float c[4];
  float sum;
};

template <typename Ti>
inline void ptq1_0_load_y(const device Ti *xb, int q, thread ptq1_0_ys &ys) {
  float sum = 0.0f;
  float4 v4[5];
#pragma unroll
  for (int n = 0; n < 5; n++) {
    v4[n] = float4(*reinterpret_cast<const device vec<Ti, 4> *>(xb + 16 * n + 4 * q));
    sum += v4[n].x + v4[n].y + v4[n].z + v4[n].w;
  }
#pragma unroll
  for (int c = 0; c < 4; c++) {
#pragma unroll
    for (int m = 1; m < 5; m++)
      ys.a[c][m - 1] = fma(-3.0f, v4[m][c], v4[m - 1][c]);
    ys.a[c][4] = v4[4][c];
  }
  float2 v2[5];
#pragma unroll
  for (int n = 0; n < 5; n++) {
    v2[n] = float2(*reinterpret_cast<const device vec<Ti, 2> *>(xb + 80 + 8 * n + 2 * q));
    sum += v2[n].x + v2[n].y;
  }
#pragma unroll
  for (int c = 0; c < 2; c++) {
#pragma unroll
    for (int m = 1; m < 5; m++)
      ys.b[c][m - 1] = fma(-3.0f, v2[m][c], v2[m - 1][c]);
    ys.b[c][4] = v2[4][c];
  }
  float v[4];
#pragma unroll
  for (int n = 0; n < 4; n++) {
    v[n] = q < 2 ? float(xb[120 + 2 * n + q]) : 0.0f;
    sum += v[n];
  }
#pragma unroll
  for (int m = 1; m < 4; m++)
    ys.c[m - 1] = fma(-3.0f, v[m], v[m - 1]);
  ys.c[3] = v[3];
  ys.sum = sum;
}

inline float ptq1_0_floors(float b, thread const float *y, int trits, float acc) {
#pragma unroll
  for (int m = 1; m <= 5; m++)
    if (m <= trits)
      acc = fma(floor(b * PTQ1_0_POW3[m]), y[m - 1], acc);
  return acc;
}

// One lane's quarter of one block of one row against its `y`.
inline float ptq1_0_row(const device uint8_t *blk, int q, thread const ptq1_0_ys &ys) {
  const uint w0 = *reinterpret_cast<const device uint *>(blk + 4 * q);
  const ushort w1 = *reinterpret_cast<const device ushort *>(blk + 16 + 2 * q);
  const uint w2 = *reinterpret_cast<const device uint *>(blk + 24);
  const float d = float(as_type<half>(ushort(w2 >> 16)));
  const float4 b0 = float4(as_type<uchar4>(w0));
  const float2 b1 = float2(as_type<uchar2>(w1));
  // A lane past the two qh bytes reads a scale byte here; its `y` are 0.
  const float bt = float((w2 >> (8 * (q & 1))) & 0xFFu);
  float acc = 0.0f;
  acc = ptq1_0_floors(b0.x, ys.a[0], 5, acc);
  acc = ptq1_0_floors(b0.y, ys.a[1], 5, acc);
  acc = ptq1_0_floors(b0.z, ys.a[2], 5, acc);
  acc = ptq1_0_floors(b0.w, ys.a[3], 5, acc);
  acc = ptq1_0_floors(b1.x, ys.b[0], 5, acc);
  acc = ptq1_0_floors(b1.y, ys.b[1], 5, acc);
  acc = ptq1_0_floors(bt, ys.c, 4, acc);
  return d * (acc - ys.sum);
}

template <typename Ti, typename To, int NV>
METAL_FUNC void ptq1_0_qmv_impl(
    const device uint8_t *w,
    const device Ti *x,
    device To *y,
    const int in_vec_size,
    const int out_vec_size,
    const int vecs,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  constexpr int ROWS = 4;
  const int num_blocks = in_vec_size / PTQ1_0_BLOCK;
  const long row_bytes = long(num_blocks) * PTQ1_0_BLOCK_BYTES;
  const int out_row = int(tid.y) * (2 * ROWS) + int(simd_gid) * ROWS;
  const int q = int(simd_lid & 3);
  const int slot = int(simd_lid >> 2);
  const int v0 = int(tid.x) * NV;
  const int held = min(NV, vecs - v0);
  if (out_row >= out_vec_size || held <= 0) {
    return;
  }

  const device uint8_t *rows[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; r++) {
    rows[r] = w + long(min(out_row + r, out_vec_size - 1)) * row_bytes;
  }

  float result[ROWS][NV];
#pragma unroll
  for (int r = 0; r < ROWS; r++)
#pragma unroll
    for (int v = 0; v < NV; v++)
      result[r][v] = 0.0f;

  for (int bk = slot; bk < num_blocks; bk += 8) {
    if (NV == 1) {
      ptq1_0_ys ys;
      ptq1_0_load_y<Ti>(x + long(v0) * in_vec_size + bk * PTQ1_0_BLOCK, q, ys);
#pragma unroll
      for (int r = 0; r < ROWS; r++) {
        result[r][0] += ptq1_0_row(rows[r] + bk * PTQ1_0_BLOCK_BYTES, q, ys);
      }
    } else {
#pragma unroll
      for (int r = 0; r < ROWS; r++) {
        ptq1_0_ts ts;
        ptq1_0_decode_quarter(rows[r] + bk * PTQ1_0_BLOCK_BYTES, q, ts);
#pragma unroll
        for (int v = 0; v < NV; v++) {
          if (v < held) {
            ptq1_0_xs xs;
            ptq1_0_load_x<Ti>(x + long(v0 + v) * in_vec_size + bk * PTQ1_0_BLOCK, q, xs);
            result[r][v] += ptq1_0_dot(ts, xs);
          }
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < ROWS; r++) {
#pragma unroll
    for (int v = 0; v < NV; v++) {
      const float s = simd_sum(result[r][v]);
      if (simd_lid == 0 && v < held && out_row + r < out_vec_size) {
        y[long(v0 + v) * out_vec_size + out_row + r] = static_cast<To>(s);
      }
    }
  }
}

// One vector a threadgroup column (`vecs` is the grid's x extent).
template <typename Ti, typename To>
[[kernel]] void ptq1_0_qmv(
    const device uint8_t *w          [[buffer(0)]],
    const device Ti *x               [[buffer(1)]],
    device To *y                     [[buffer(2)]],
    const constant int &in_vec_size  [[buffer(3)]],
    const constant int &out_vec_size [[buffer(4)]],
    uint3 tid       [[threadgroup_position_in_grid]],
    uint3 tgs       [[threadgroups_per_grid]],
    uint simd_gid   [[simdgroup_index_in_threadgroup]],
    uint simd_lid   [[thread_index_in_simdgroup]]) {
  ptq1_0_qmv_impl<Ti, To, 1>(
      w, x, y, in_vec_size, out_vec_size, int(tgs.x), tid, simd_gid, simd_lid);
}

// `NV` vectors a threadgroup column, `vecs` of them in all.
template <typename Ti, typename To, int NV>
[[kernel]] void ptq1_0_qmv_vecs(
    const device uint8_t *w          [[buffer(0)]],
    const device Ti *x               [[buffer(1)]],
    device To *y                     [[buffer(2)]],
    const constant int &in_vec_size  [[buffer(3)]],
    const constant int &out_vec_size [[buffer(4)]],
    const constant int &vecs         [[buffer(5)]],
    uint3 tid       [[threadgroup_position_in_grid]],
    uint simd_gid   [[simdgroup_index_in_threadgroup]],
    uint simd_lid   [[thread_index_in_simdgroup]]) {
  ptq1_0_qmv_impl<Ti, To, NV>(
      w, x, y, in_vec_size, out_vec_size, vecs, tid, simd_gid, simd_lid);
}

#define instantiate_ptq1_0_qmv(name, itype, otype)                         \
  template [[host_name("ptq1_0_qmv_" #name)]]                              \
  [[kernel]] void ptq1_0_qmv<itype, otype>(                                \
      const device uint8_t*, const device itype*, device otype*,           \
      const constant int&, const constant int&, uint3, uint3, uint, uint);

#define instantiate_ptq1_0_qmv_vecs(nv)                                    \
  template [[host_name("ptq1_0_qmv_bfloat16_v" #nv)]]                      \
  [[kernel]] void ptq1_0_qmv_vecs<bfloat, bfloat, nv>(                     \
      const device uint8_t*, const device bfloat*, device bfloat*,         \
      const constant int&, const constant int&, const constant int&,       \
      uint3, uint, uint);

// Production path: bf16 activation in, bf16 out (pie's qwen_3 d27b decode).
instantiate_ptq1_0_qmv(bfloat16, bfloat, bfloat)
// Bit-exact read-back path: bf16 activation in, f32 out (the M1b oracle test).
instantiate_ptq1_0_qmv(bfloat16_f32, bfloat, float)
// A few vectors sharing each decoded block (a batch of decode rows).
instantiate_ptq1_0_qmv_vecs(2)
instantiate_ptq1_0_qmv_vecs(4)
instantiate_ptq1_0_qmv_vecs(8)
