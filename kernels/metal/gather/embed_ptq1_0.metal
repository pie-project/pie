#include <metal_stdlib>
using namespace metal;

// Rows of a PTQ1_0 table (`g128_t3_f16_n`, laid as `linear/qmv_ptq1_0.metal`
// says) gathered by token id, each weight `(trit - 1) * d` decoded as it
// lands. A token outside the vocabulary lands row 0, as `embed` has it.
[[kernel]] void embed_ptq1_0_bfloat16(
    const device int* ids       [[buffer(0)]],
    const device uchar* table   [[buffer(1)]],
    device bfloat* y            [[buffer(2)]],
    const constant int& hidden  [[buffer(3)]],
    const constant int& vocab   [[buffer(4)]],
    uint2 tid [[thread_position_in_grid]]) {
  const int c = int(tid.x);
  if (c >= hidden) return;
  const int raw = ids[tid.y];
  const int row = raw >= 0 && raw < vocab ? raw : 0;
  const device uchar* block =
      table + (size_t(row) * size_t(hidden / 128) + size_t(c / 128)) * 28;
  const int e = c % 128;
  const int2 at = e < 80    ? int2(e % 16, e / 16)
                  : e < 120 ? int2(16 + (e - 80) % 8, (e - 80) / 8)
                            : int2(24 + (e - 120) % 2, (e - 120) / 2);
  constexpr uint pow3[5] = {1, 3, 9, 27, 81};
  const uint q = (uint(block[at.x]) * pow3[at.y]) & 0xFFu;
  const float trit = float(int((q * 3u) >> 8) - 1);
  const float d = float(as_type<half>(ushort(block[26] | (ushort(block[27]) << 8))));
  y[size_t(tid.y) * size_t(hidden) + size_t(c)] = bfloat(trit * d);
}
