#include "prim/params.slang"
#include "prim/slot16.slang"

// y = x * w^T where the activation or the result is f32, an invocation an
// output: the f32 projections (a router, a small head) whose rows are too few
// to tile. The activation is f32 or bf16 (`PIE_X_BF16`), the weight bf16 or
// f32 (`PIE_W_F32`), the result f32 or bf16 (`PIE_Y_BF16`), a bf16 value a
// 16-bit slot. WGSL has no 16-bit storage: it reads a bf16 activation or
// weight from words, and a bf16 result, which would tear a word between
// invocations, is SPIR-V's alone. An affine-quantized weight (`PIE_W_AFFINE`,
// `prim/affine.slang`'s codes, scales and biases) is read a group at a time.

#if !defined(PIE_X_BF16)
[[vk::binding(0)]] StructuredBuffer<float> x;
#define PIE_XL(i) (x[i])
#elif defined(PIE_WGSL)
[[vk::binding(0)]] StructuredBuffer<uint> x;
#define PIE_XL(i) bf16_to_f32((x[(i) >> 1u] >> (((i) & 1u) * 16u)) & 0xFFFFu)
#else
PIE_SLOTS_RO(0, x);
#define PIE_XL(i) slot_at(x, i)
#endif
#if defined(PIE_W_AFFINE)
#include "prim/affine.slang"
[[vk::binding(1)]] StructuredBuffer<uint> w;
[[vk::binding(2)]] StructuredBuffer<uint> scales;
[[vk::binding(3)]] StructuredBuffer<uint> biases;
#define PIE_Y_AT 4
#elif defined(PIE_W_F32)
[[vk::binding(1)]] StructuredBuffer<float> w;
#define PIE_WL(i) (w[i])
#elif defined(PIE_WGSL)
[[vk::binding(1)]] StructuredBuffer<uint> w;
#define PIE_WL(i) bf16_to_f32((w[(i) >> 1u] >> (((i) & 1u) * 16u)) & 0xFFFFu)
#else
PIE_SLOTS_RO(1, w);
#define PIE_WL(i) slot_at(w, i)
#endif
#if !defined(PIE_Y_AT)
#define PIE_Y_AT 2
#endif
#if defined(PIE_Y_BF16)
PIE_SLOTS_RW(2, y);
#define PIE_YS(i, f) slot_put(y, i, f)
#else
[[vk::binding(PIE_Y_AT)]] RWStructuredBuffer<float> y;
#define PIE_YS(i, f) y[i] = (f)
#endif

struct Params {
    int m;
    int n;
    int k;
    // The first element of the window's rows in `x` and `y`, each bound whole.
    uint x0;
    uint y0;
};
PIE_PARAMS_FIRED(PIE_Y_AT + 1, Params, params);

[numthreads(64, 4, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= uint(params.n) || row >= uint(PIE_FIRE(m))) return;
    uint k = uint(params.k);
    float acc = 0.0;
#if defined(PIE_W_AFFINE)
    for (uint first = 0u; first < k; first += uint(PIE_GROUP)) {
        uint group = affine_scale_of(col, k, first);
        float dot = 0.0;
        float sum = 0.0;
        for (uint i = first; i < first + uint(PIE_GROUP); i++) {
            float v = PIE_XL(PIE_FIRE(x0) + row * k + i);
            dot += v * affine_code(w[affine_word_of(col, k, i)], affine_code_of(i));
            sum += v;
        }
        acc += bf16_at(scales, group) * dot + bf16_at(biases, group) * sum;
    }
#else
    for (uint kk = 0u; kk < k; kk++) acc += PIE_XL(PIE_FIRE(x0) + row * k + kk) * PIE_WL(col * k + kk);
#endif
    PIE_YS(PIE_FIRE(y0) + row * uint(params.n) + col, acc);
}

// pie:instantiate linear_gemm_lane_f32_bf16_f32
// pie:instantiate linear_gemm_lane_f32_f32_f32 PIE_W_F32=1
// pie:instantiate linear_gemm_lane_bf16_bf16_f32 PIE_X_BF16=1
// pie:instantiate linear_gemm_lane_bf16_f32_f32 PIE_X_BF16=1 PIE_W_F32=1
// pie:instantiate linear_gemm_lane_f32_bf16_bf16 PIE_Y_BF16=1 PIE_TARGET=spirv
// pie:instantiate linear_gemm_lane_f32_f32_bf16 PIE_W_F32=1 PIE_Y_BF16=1 PIE_TARGET=spirv
// pie:instantiate linear_gemm_lane_f32_affine_f32_gs_32_b_2 PIE_W_AFFINE=1 PIE_GROUP=32 PIE_BITS=2
// pie:instantiate linear_gemm_lane_f32_affine_f32_gs_32_b_4 PIE_W_AFFINE=1 PIE_GROUP=32 PIE_BITS=4
// pie:instantiate linear_gemm_lane_f32_affine_f32_gs_32_b_8 PIE_W_AFFINE=1 PIE_GROUP=32 PIE_BITS=8
// pie:instantiate linear_gemm_lane_f32_affine_f32_gs_64_b_2 PIE_W_AFFINE=1 PIE_GROUP=64 PIE_BITS=2
// pie:instantiate linear_gemm_lane_f32_affine_f32_gs_64_b_4 PIE_W_AFFINE=1 PIE_GROUP=64 PIE_BITS=4
// pie:instantiate linear_gemm_lane_f32_affine_f32_gs_64_b_8 PIE_W_AFFINE=1 PIE_GROUP=64 PIE_BITS=8
// pie:instantiate linear_gemm_lane_f32_affine_f32_gs_128_b_2 PIE_W_AFFINE=1 PIE_GROUP=128 PIE_BITS=2
// pie:instantiate linear_gemm_lane_f32_affine_f32_gs_128_b_4 PIE_W_AFFINE=1 PIE_GROUP=128 PIE_BITS=4
// pie:instantiate linear_gemm_lane_f32_affine_f32_gs_128_b_8 PIE_W_AFFINE=1 PIE_GROUP=128 PIE_BITS=8
// pie:instantiate linear_gemm_lane_bf16_affine_f32_gs_32_b_2 PIE_X_BF16=1 PIE_W_AFFINE=1 PIE_GROUP=32 PIE_BITS=2
// pie:instantiate linear_gemm_lane_bf16_affine_f32_gs_32_b_4 PIE_X_BF16=1 PIE_W_AFFINE=1 PIE_GROUP=32 PIE_BITS=4
// pie:instantiate linear_gemm_lane_bf16_affine_f32_gs_32_b_8 PIE_X_BF16=1 PIE_W_AFFINE=1 PIE_GROUP=32 PIE_BITS=8
// pie:instantiate linear_gemm_lane_bf16_affine_f32_gs_64_b_2 PIE_X_BF16=1 PIE_W_AFFINE=1 PIE_GROUP=64 PIE_BITS=2
// pie:instantiate linear_gemm_lane_bf16_affine_f32_gs_64_b_4 PIE_X_BF16=1 PIE_W_AFFINE=1 PIE_GROUP=64 PIE_BITS=4
// pie:instantiate linear_gemm_lane_bf16_affine_f32_gs_64_b_8 PIE_X_BF16=1 PIE_W_AFFINE=1 PIE_GROUP=64 PIE_BITS=8
// pie:instantiate linear_gemm_lane_bf16_affine_f32_gs_128_b_2 PIE_X_BF16=1 PIE_W_AFFINE=1 PIE_GROUP=128 PIE_BITS=2
// pie:instantiate linear_gemm_lane_bf16_affine_f32_gs_128_b_4 PIE_X_BF16=1 PIE_W_AFFINE=1 PIE_GROUP=128 PIE_BITS=4
// pie:instantiate linear_gemm_lane_bf16_affine_f32_gs_128_b_8 PIE_X_BF16=1 PIE_W_AFFINE=1 PIE_GROUP=128 PIE_BITS=8
