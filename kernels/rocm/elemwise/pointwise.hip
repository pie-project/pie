#pragma once

// Flat pointwise ops over the `n` elements of a `width`-wide plane, a
// grid-stride sweep (the grid capped at the device's x axis), f32
// arithmetic, one rounding on the store. `I` indexes the sweep: unsigned
// 32-bit while the plane holds at most 2^31 - 1 elements (one thread's
// next index then stays under 2^32), 64-bit past it.

#include "prim/device.hip"

namespace pie::elemwise {

// Where flat element `i` of a `width`-wide launch lands on the plane, or -1
// when its row is past the window. No division: the window compares and
// shifts in whole rows of elements.
__device__ __forceinline__ long long flat_at(const u32* __restrict__ win, long long i, int width) {
    if (win == nullptr) return i;
    if (i >= static_cast<long long>(win[0]) * width) return -1;
    return i + static_cast<long long>(win[1]) * width;
}

constexpr int kBinAdd = 0;
constexpr int kBinMul = 1;
constexpr int kBinDiv = 2;
constexpr int kBinMod = 3;

// o = x + y, x · y, x / y or x mod y (floored), the planes the same shape.
template <class T, int OP, class I>
__global__ void binary(const T* __restrict__ x, const T* __restrict__ y, T* __restrict__ o, I n,
                       i32 width, const u32* __restrict__ win) {
    sweep(n, [&](I i) {
        const long long at = flat_at(win, i, width);
        if (at < 0) return false;
        const float a = to_f32(x[at]);
        const float b = to_f32(y[at]);
        float r;
        if (OP == kBinAdd) r = a + b;
        else if (OP == kBinMul) r = a * b;
        else if (OP == kBinDiv) r = a / b;
        else r = a - b * floorf(a / b);
        o[at] = from_f32<T>(r);
        return true;
    });
}

constexpr int kActSilu = 0;
constexpr int kActTanh = 1;
constexpr int kActSqrt = 2;
constexpr int kActGelu = 3;

template <class T, int ACT, class I>
__global__ void activation(const T* __restrict__ x, T* __restrict__ o, I n, i32 width,
                           const u32* __restrict__ win) {
    sweep(n, [&](I i) {
        const long long at = flat_at(win, i, width);
        if (at < 0) return false;
        const float v = to_f32(x[at]);
        o[at] = from_f32<T>(ACT == kActSilu   ? v / (1.f + __expf(-v))
                            : ACT == kActTanh ? tanhf(v)
                            : ACT == kActSqrt ? sqrtf(v)
                                              : 0.5f * v * (1.f + erff(v * 0.7071067811865475f)));
        return true;
    });
}

// o[at] = value, over `n` elements in `width`-wide rows.
template <class T, class I>
__global__ void fill(T* __restrict__ o, float value, I n, i32 width,
                     const u32* __restrict__ win, u32 fan) {
    const T v = from_f32<T>(value);
    sweep(n, [&](I i) {
        const long long at = flat_at(win, i, width * static_cast<i32>(fan));
        if (at < 0) return false;
        o[at] = v;
        return true;
    });
}

// o[at] = column index `i % width` in `0..width`.
template <class T, class I>
__global__ void iota(T* __restrict__ o, I n, i32 width,
                     const u32* __restrict__ win, u32 fan) {
    sweep(n, [&](I i) {
        const long long at = flat_at(win, i, width * static_cast<i32>(fan));
        if (at < 0) return false;
        const u32 c = static_cast<u32>(i % static_cast<I>(width));
        o[at] = from_f32<T>(static_cast<float>(c));
        return true;
    });
}

// ---------------------------------------------------------------------------
// Layer-0 Universal Elemwise Primitive Floor (Binary, Unary, Select, Peer,
// Reduce) matching CUDA's `floor/mod.rs` across all 6 dtypes:
//   0 = f32, 1 = bf16, 2 = f16, 3 = i32, 4 = u32, 5 = i64
// ---------------------------------------------------------------------------

__device__ __forceinline__ float floor_load_as_f32(const void* ptr, u32 dt, long long idx) {
    switch (dt) {
        case 0u: return static_cast<const float*>(ptr)[idx];
        case 1u: return to_f32(static_cast<const bf16*>(ptr)[idx]);
        case 2u: return to_f32(static_cast<const f16*>(ptr)[idx]);
        case 3u: return static_cast<float>(static_cast<const i32*>(ptr)[idx]);
        case 4u: return static_cast<float>(static_cast<const u32*>(ptr)[idx]);
        case 5u: return static_cast<float>(static_cast<const i64*>(ptr)[idx]);
        default: return 0.f;
    }
}

__device__ __forceinline__ void floor_store_from_f32(void* ptr, u32 dt, long long idx, float v) {
    switch (dt) {
        case 0u: static_cast<float*>(ptr)[idx] = v; break;
        case 1u: static_cast<bf16*>(ptr)[idx] = from_f32<bf16>(v); break;
        case 2u: static_cast<f16*>(ptr)[idx] = from_f32<f16>(v); break;
        case 3u: static_cast<i32*>(ptr)[idx] = static_cast<i32>(v); break;
        case 4u: static_cast<u32*>(ptr)[idx] = static_cast<u32>(v); break;
        case 5u: static_cast<i64*>(ptr)[idx] = static_cast<i64>(v); break;
        default: break;
    }
}

// Parameter `k`'s row for the launch's row `r` under `window`: the
// window's (`plane`) for a plane laid at its base (`follows` bit `k`), row 0
// for one row every row reads, else `r`. A recorded body lays a token-rowed
// value at its plane's base; a one-row arm's plane is no broadcast.
// The result's row for the launch's row `r` under `window`: the window's
// when it is laid at its plane's base (`follows` bit 31), else `r` (a
// scratch the launch lands from its first row).
__device__ __forceinline__ long long floor_result_row(const Window& window, u32 follows, u32 r, u32 fan) {
    return ((follows >> 31) & 1u) ? window.plane(r, static_cast<int>(fan)) : static_cast<long long>(r);
}

__device__ __forceinline__ long long floor_param_row(
    const Window& window, u32 follows, u32 k, u32 r, u32 fan, u32 is_weight, u32 rows
) {
    if ((follows >> k) & 1u) return window.plane(r, static_cast<int>(fan));
    return (is_weight != 0u || rows == 1u) ? 0LL : static_cast<long long>(r);
}

__device__ __forceinline__ u32 floor_bcast_col(u32 c, u32 out_cols, u32 is_weight, u32 in_cols) {
    if (in_cols == 1u) return 0u;
    if (in_cols == out_cols) return c;
    if (is_weight != 0u) return c % in_cols;
    return c / (out_cols / in_cols);
}

__global__ void floor_binary_op(
    const void* __restrict__ x,
    const void* __restrict__ y,
    void* __restrict__ z,
    u32 x_dt,
    u32 y_dt,
    u32 z_dt,
    u32 x_rows,
    u32 x_cols,
    u32 x_is_w,
    u32 y_rows,
    u32 y_cols,
    u32 y_is_w,
    u32 z_rows,
    u32 z_cols,
    u32 op_code,
    const u32* __restrict__ win,
    u32 follows,
    u32 fan
) {
    const long long total = static_cast<long long>(z_rows) * z_cols;
    const Window window{win};
    sweep(static_cast<u64>(total), [&](u64 tid) {
        const u32 r = static_cast<u32>(tid / z_cols);
        if (!window.live(r, static_cast<int>(fan))) return false;
        const u32 c = static_cast<u32>(tid % z_cols);
        const long long pr = floor_result_row(window, follows, r, fan);
        const long long xr = floor_param_row(window, follows, 0u, r, fan, x_is_w, x_rows);
        const u32 xc = floor_bcast_col(c, z_cols, x_is_w, x_cols);
        const long long yr = floor_param_row(window, follows, 1u, r, fan, y_is_w, y_rows);
        const u32 yc = floor_bcast_col(c, z_cols, y_is_w, y_cols);
        const float a = floor_load_as_f32(x, x_dt, xr * x_cols + xc);
        const float b = floor_load_as_f32(y, y_dt, yr * y_cols + yc);
        float out = 0.f;
        switch (op_code) {
            case 0u: out = a + b; break;
            case 1u: out = a - b; break;
            case 2u: out = a * b; break;
            case 3u: out = a / b; break;
            case 4u: out = a - b * floorf(a / b); break;
            case 5u: out = fmaxf(a, b); break;
            case 6u: out = fminf(a, b); break;
            case 7u: out = powf(a, b); break;
            case 8u: out = (a > b) ? 1.f : 0.f; break;
            case 9u: out = (a >= b) ? 1.f : 0.f; break;
            case 10u: out = (a == b) ? 1.f : 0.f; break;
            case 11u: out = (a != b) ? 1.f : 0.f; break;
            case 12u: out = (a < b) ? 1.f : 0.f; break;
            case 13u: out = (a <= b) ? 1.f : 0.f; break;
            default: break;
        }
        floor_store_from_f32(z, z_dt, pr * z_cols + c, out);
        return true;
    });
}

__global__ void floor_cast_op(
    const void* __restrict__ x,
    void* __restrict__ y,
    u32 x_dt,
    u32 y_dt,
    u32 rows,
    u32 cols,
    const u32* __restrict__ win,
    u32 follows,
    u32 fan
) {
    const long long total = static_cast<long long>(rows) * cols;
    const Window window{win};
    sweep(static_cast<u64>(total), [&](u64 tid) {
        const u32 r = static_cast<u32>(tid / cols);
        if (!window.live(r, static_cast<int>(fan))) return false;
        const u32 c = static_cast<u32>(tid % cols);
        const long long at = floor_result_row(window, follows, r, fan) * cols + c;
        const float v = floor_load_as_f32(
            x, x_dt, floor_param_row(window, follows, 0u, r, fan, 0u, 0u) * cols + c);
        floor_store_from_f32(y, y_dt, at, v);
        return true;
    });
}

__global__ void floor_unary_op(
    const void* __restrict__ x,
    void* __restrict__ y,
    u32 x_dt,
    u32 y_dt,
    u32 rows,
    u32 cols,
    u32 op_code,
    const u32* __restrict__ win,
    u32 follows,
    u32 fan
) {
    const long long total = static_cast<long long>(rows) * cols;
    const Window window{win};
    sweep(static_cast<u64>(total), [&](u64 tid) {
        const u32 r = static_cast<u32>(tid / cols);
        if (!window.live(r, static_cast<int>(fan))) return false;
        const u32 c = static_cast<u32>(tid % cols);
        const long long at = floor_result_row(window, follows, r, fan) * cols + c;
        const float a = floor_load_as_f32(
            x, x_dt, floor_param_row(window, follows, 0u, r, fan, 0u, 0u) * cols + c);
        float out = a;
        switch (op_code) {
            case 0u: out = expf(a); break;
            case 1u: out = logf(a); break;
            case 2u: out = 1.f / a; break;
            case 3u: out = sinf(a); break;
            case 4u: out = cosf(a); break;
            case 5u: out = sqrtf(a); break;
            case 6u: out = rsqrtf(a); break;
            case 7u: out = tanhf(a); break;
            case 8u: out = erff(a); break;
            case 9u: out = floorf(a); break;
            case 10u: out = -a; break;
            case 11u: out = fabsf(a); break;
            case 12u: out = (a > 0.f) ? 1.f : ((a < 0.f) ? -1.f : 0.f); break;
            case 13u: out = 1.f / (1.f + expf(-a)); break;
            case 14u: out = a / (1.f + expf(-a)); break;
            case 15u: out = 0.5f * a * (1.f + erff(a * 0.7071067811865475f)); break;
            case 16u: out = 0.5f * a * (1.f + tanhf(0.7978845608028654f * (a + 0.044715f * a * a * a))); break;
            case 17u: out = atanf(a); break;
            default: break;
        }
        floor_store_from_f32(y, y_dt, at, out);
        return true;
    });
}

__global__ void floor_select_op(
    const void* __restrict__ cond,
    const void* __restrict__ a,
    const void* __restrict__ b,
    void* __restrict__ y,
    u32 c_dt,
    u32 a_dt,
    u32 b_dt,
    u32 y_dt,
    u32 c_rows,
    u32 c_cols,
    u32 c_is_w,
    u32 a_rows,
    u32 a_cols,
    u32 a_is_w,
    u32 b_rows,
    u32 b_cols,
    u32 b_is_w,
    u32 y_rows,
    u32 y_cols,
    const u32* __restrict__ win,
    u32 follows,
    u32 fan
) {
    const long long total = static_cast<long long>(y_rows) * y_cols;
    const Window window{win};
    sweep(static_cast<u64>(total), [&](u64 tid) {
        const u32 r = static_cast<u32>(tid / y_cols);
        if (!window.live(r, static_cast<int>(fan))) return false;
        const u32 c = static_cast<u32>(tid % y_cols);
        const long long pr = floor_result_row(window, follows, r, fan);
        const long long cr = floor_param_row(window, follows, 0u, r, fan, c_is_w, c_rows);
        const long long ar = floor_param_row(window, follows, 1u, r, fan, a_is_w, a_rows);
        const long long br = floor_param_row(window, follows, 2u, r, fan, b_is_w, b_rows);
        const float cv = floor_load_as_f32(cond, c_dt, cr * c_cols + floor_bcast_col(c, y_cols, c_is_w, c_cols));
        const float av = floor_load_as_f32(a, a_dt, ar * a_cols + floor_bcast_col(c, y_cols, a_is_w, a_cols));
        const float bv = floor_load_as_f32(b, b_dt, br * b_cols + floor_bcast_col(c, y_cols, b_is_w, b_cols));
        floor_store_from_f32(y, y_dt, pr * y_cols + c, (cv != 0.f) ? av : bv);
        return true;
    });
}

__global__ void floor_peer_op(
    const void* __restrict__ x,
    const void* __restrict__ at,
    void* __restrict__ y,
    u32 x_dt,
    u32 at_dt,
    u32 y_dt,
    u32 rows,
    u32 x_cols,
    u32 y_cols,
    const u32* __restrict__ win,
    u32 follows,
    u32 fan
) {
    const long long total = static_cast<long long>(rows) * y_cols;
    const Window window{win};
    sweep(static_cast<u64>(total), [&](u64 tid) {
        const u32 r = static_cast<u32>(tid / y_cols);
        if (!window.live(r, static_cast<int>(fan))) return false;
        const u32 c = static_cast<u32>(tid % y_cols);
        const long long pr = floor_result_row(window, follows, r, fan);
        const long long dst_idx = pr * y_cols + c;
        u32 idx = static_cast<u32>(floor_load_as_f32(
            at, at_dt, floor_param_row(window, follows, 1u, r, fan, 0u, 0u) * y_cols + c));
        if (idx >= x_cols) idx = 0u;
        const float v = floor_load_as_f32(
            x, x_dt, floor_param_row(window, follows, 0u, r, fan, 0u, 0u) * x_cols + idx);
        floor_store_from_f32(y, y_dt, dst_idx, v);
        return true;
    });
}

// axis_kind: 0 = Row ([R, W] -> [R, 1]), 1 = Head(param) ([R, W] -> [R, W/param]),
//            2 = Stride(param) ([R, M*param] -> [R, param])
// op_code:   0 = Sum, 1 = Max, 2 = Min
__global__ void floor_reduce_op(
    const void* __restrict__ x,
    void* __restrict__ y,
    u32 x_dt,
    u32 y_dt,
    u32 rows,
    u32 x_cols,
    u32 y_cols,
    u32 axis_kind,
    u32 axis_param,
    u32 op_code,
    const u32* __restrict__ win,
    u32 follows,
    u32 fan
) {
    const long long total = static_cast<long long>(rows) * y_cols;
    const Window window{win};
    sweep(static_cast<u64>(total), [&](u64 tid) {
        const u32 r = static_cast<u32>(tid / y_cols);
        if (!window.live(r, static_cast<int>(fan))) return false;
        const u32 oc = static_cast<u32>(tid % y_cols);
        const long long pr = floor_result_row(window, follows, r, fan);
        const long long row_base = floor_param_row(window, follows, 0u, r, fan, 0u, 0u) * x_cols;
        const float inf = __int_as_float(0x7f800000);
        float acc = (op_code == 0u) ? 0.f : ((op_code == 1u) ? -inf : inf);
        if (axis_kind == 0u) {
            for (u32 c = 0u; c < x_cols; ++c) {
                const float v = floor_load_as_f32(x, x_dt, row_base + c);
                if (op_code == 0u) acc += v;
                else if (op_code == 1u) acc = fmaxf(acc, v);
                else acc = fminf(acc, v);
            }
        } else if (axis_kind == 1u) {
            const u32 start = oc * axis_param;
            for (u32 k = 0u; k < axis_param; ++k) {
                const float v = floor_load_as_f32(x, x_dt, row_base + start + k);
                if (op_code == 0u) acc += v;
                else if (op_code == 1u) acc = fmaxf(acc, v);
                else acc = fminf(acc, v);
            }
        } else {
            const u32 count = x_cols / axis_param;
            for (u32 m = 0u; m < count; ++m) {
                const float v = floor_load_as_f32(x, x_dt, row_base + m * axis_param + oc);
                if (op_code == 0u) acc += v;
                else if (op_code == 1u) acc = fmaxf(acc, v);
                else acc = fminf(acc, v);
            }
        }
        floor_store_from_f32(y, y_dt, pr * y_cols + oc, acc);
        return true;
    });
}

}  // namespace pie::elemwise
