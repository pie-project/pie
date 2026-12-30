// The sigmoid gates: `x *= sigmoid(gate)` elementwise over a rectangle (with
// a 16-byte-a-lane form), and per head with a scale.

#include "prim/device.cuh"
#include "window.cuh"

namespace pie::elemwise {

template <class T>
__device__ __forceinline__ void gate_sigmoid_mul_rows(Live live, T* __restrict__ x,
                                                      const T* __restrict__ gate, i64 n, i32 width,
                                                      i32 fan)
{
    const i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;

    if (live.past<i64>(i, static_cast<i64>(fan) * width)) return;

    const float xv = Elem<T>::to_f32(x[i]);
    const float gv = Elem<T>::to_f32(gate[i]);
    const float s = 1.f / (1.f + __expf(-gv));
    x[i] = Elem<T>::from_f32(xv * s);
}

template <class T>
__global__ void gate_sigmoid_mul(T* __restrict__ x, const T* __restrict__ gate, i64 n, i32 width,
                                 i32 fan, FireWindow win)
{
    windowed<&gate_sigmoid_mul_rows<T>>(win,
                                        by_rows(x, fan * width),
                                        by_rows(gate, fan * width),
                                        n, width, fan);
}

// `gate_sigmoid_mul` 16 bytes a lane: `n8` counts eight-element runs.
__device__ __forceinline__ void gate_sigmoid_mul_vec8_rows(Live live, bf16* __restrict__ x,
                                                           const bf16* __restrict__ gate, i64 n8,
                                                           i32 width, i32 fan)
{
    const i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const i64 at = i * 8;
    if (live.past<i64>(at, static_cast<i64>(fan) * width)) return;

    uint4 xv = *reinterpret_cast<const uint4*>(x + at);
    const uint4 gv = *reinterpret_cast<const uint4*>(gate + at);
    bf16x2* xh = reinterpret_cast<bf16x2*>(&xv);
    const bf16x2* gh = reinterpret_cast<const bf16x2*>(&gv);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 a = bf16x2_to_f32(xh[j]);
        const float2 g = bf16x2_to_f32(gh[j]);
        xh[j] = f32_to_bf16x2(a.x * (1.f / (1.f + __expf(-g.x))), a.y * (1.f / (1.f + __expf(-g.y))));
    }
    *reinterpret_cast<uint4*>(x + at) = xv;
}

__global__ void gate_sigmoid_mul_vec8(bf16* __restrict__ x, const bf16* __restrict__ gate, i64 n8,
                                      i32 width, i32 fan, FireWindow win)
{
    windowed<&gate_sigmoid_mul_vec8_rows>(win,
                                          by_rows(x, fan * width),
                                          by_rows(gate, fan * width),
                                          n8, width, fan);
}

template <class T>
__device__ __forceinline__ void gate_sigmoid_mul_heads_rows(
    Live live, T* __restrict__ x, const T* __restrict__ gate, i32 heads, i32 head_dim, float scale)
{
    const i32 n = blockIdx.x;
    if (live.past<i32>(n)) return;

    const i32 width = heads * head_dim;
    T* xr = x + static_cast<long long>(n) * width;
    const T* gr = gate + static_cast<long long>(n) * heads;
    for (i32 idx = threadIdx.x; idx < width; idx += blockDim.x) {
        const float g = Elem<T>::to_f32(gr[idx / head_dim]);
        const float s = scale / (1.f + __expf(-g));
        xr[idx] = Elem<T>::from_f32(Elem<T>::to_f32(xr[idx]) * s);
    }
}

template <class T>
__global__ void gate_sigmoid_mul_heads(T* __restrict__ x, const T* __restrict__ gate, i32 heads,
                                       i32 head_dim, float scale, FireWindow win)
{
    windowed<&gate_sigmoid_mul_heads_rows<T>>(win, by_rows(x, heads * head_dim),
                                              by_rows(gate, heads), heads, head_dim, scale);
}

}  // namespace pie::elemwise
