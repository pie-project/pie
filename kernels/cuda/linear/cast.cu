#include "linear/codec.cuh"
#include "linear/quant.cuh"
#include "window.cuh"

namespace pie::linear {

template <class T>
struct Cast {
    static __device__ __forceinline__ float to_f32(T v) { return Elem<T>::to_f32(v); }
    static __device__ __forceinline__ T from_f32(float v) { return Elem<T>::from_f32(v); }
};

template <>
struct Cast<f32> {
    static __device__ __forceinline__ float to_f32(f32 v) { return v; }
    static __device__ __forceinline__ f32 from_f32(float v) { return v; }
};

template <class T>
__device__ __forceinline__ void cast_f32_to_rows(Live live, const float* __restrict__ src,
                                                 T* __restrict__ dst, usize n, int width) {
    const usize i = static_cast<usize>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || live.past<usize>(i, width)) return;
    dst[i] = Cast<T>::from_f32(src[i]);
}

// `width` the elements a stated row takes.
template <class T>
__global__ void cast_f32_to(const float* __restrict__ src, T* __restrict__ dst, usize n, int width,
                            FireWindow win) {
    windowed<&cast_f32_to_rows<T>>(win, by_rows(src, width), by_rows(dst, width), n, width);
}

}
