#pragma once

// OCP e4m3fn codes made in software: gfx942's converters are fnuz, and
// gfx90a has none.

#include "prim/device.hip"

namespace pie {

// The OCP e4m3fn code nearest `q`, ties to even, saturated to ±448 (as
// CUDA's `__nv_fp8_e4m3` rounds a value, `satfinite`); zero is 0x00 whatever
// its sign. gfx942's own conversion is fnuz, so the code is made here.
__device__ __forceinline__ u8 e4m3fn_code(float q) {
    const float a = fminf(fabsf(q), 448.f);
    u32 bits;
    if (a < 0.015625f) {
        bits = static_cast<u32>(rintf(a * 512.f));
    } else {
        const int e = static_cast<int>((__float_as_uint(a) >> 23) & 0xFFu) - 127;
        // a / 2^(e-3), an exact product: 8 .. 16
        const u32 mant = static_cast<u32>(rintf(a * __uint_as_float(static_cast<u32>(127 + 3 - e) << 23)));
        bits = mant == 16u ? static_cast<u32>(e + 8) << 3 : (static_cast<u32>(e + 7) << 3) | (mant - 8u);
    }
    return static_cast<u8>(bits != 0u && q < 0.f ? bits | 0x80u : bits);
}

// Half an e4m3fn code's value as bf16's bits (exact: bf16 holds e4m3).
__device__ __forceinline__ u32 e4m3fn_half_bf16(u32 code) {
    const u32 exponent = (code >> 3) & 15u, mantissa = code & 7u;
    const float magnitude = exponent == 0u ? static_cast<float>(mantissa) * 0x1p-10f
                                           : __uint_as_float(((exponent + 119u) << 23) | (mantissa << 20));
    return (__float_as_uint(magnitude) >> 16) | ((code & 0x80u) << 8);
}

}  // namespace pie
