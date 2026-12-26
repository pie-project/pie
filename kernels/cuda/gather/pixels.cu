#include "prim/device.cuh"

namespace pie::gather {

// Patch rows of raw RGB bytes (patch x patch pixels, HWC) to the tower's
// rows: (v / 255 - mean[c]) / std[c], columns channel-major (order 0) or
// pixel-major (order 1), the frame repeated width / (3 patch^2) times.
template <class T>
__global__ void pixels(
    const u8* __restrict__ x,
    T* __restrict__ y,
    int patch,
    int width,
    int order,
    float mean0,
    float mean1,
    float mean2,
    float std0,
    float std1,
    float std2)
{
    const long long n = blockIdx.x;
    const int pixels = patch * patch;
    const int in_width = 3 * pixels;
    const int temporal = width / in_width;
    const u8* src = x + n * in_width;
    T* dst = y + n * width;

    for (int c_out = threadIdx.x; c_out < width; c_out += blockDim.x) {
        int ch, at;
        if (order == 0) {
            ch = c_out / (temporal * pixels);
            at = (c_out % pixels) * 3 + ch;
        } else {
            const int k = c_out % in_width;
            ch = k % 3;
            at = k;
        }
        const float mean = ch == 0 ? mean0 : (ch == 1 ? mean1 : mean2);
        const float sd = ch == 0 ? std0 : (ch == 1 ? std1 : std2);
        const float v = static_cast<float>(src[at]) / 255.f;
        dst[c_out] = Elem<T>::from_f32((v - mean) / sd);
    }
}

__device__ __forceinline__ void grid_axis_taps(
    int index, int size, int side, int kind, int* taps, float* w)
{
    const float src = kind >= 2
        ? (static_cast<float>(index) + 0.5f) * static_cast<float>(side) /
              static_cast<float>(size) - 0.5f
        : static_cast<float>(index) * static_cast<float>(side - 1) /
              static_cast<float>(max(size - 1, 1));
    const float fl = floorf(src);
    for (int t = 0; t < 2; ++t) {
        const int raw = static_cast<int>(fl) + t;
        taps[t] = min(max(raw, 0), side - 1);
        w[t] = fmaxf(1.f - fabsf(src - fl - static_cast<float>(t)), 0.f);
        if (kind == 2 && (raw < 0 || raw > side - 1)) w[t] = 0.f;
    }
}

// Position-table taps for each patch: corners (kind 0), bilinear over its
// image's grid stretched onto a side x side table, axes (kind 1), one unit
// tap on the column into the first `side` rows and one on the row into the
// next `side`, or centres, bilinear at each patch's centre with a tap off
// the table weighing nothing (kind 2) or reading its edge (kind 3).
__global__ void grid_taps(
    const i32* __restrict__ positions,
    const i32* __restrict__ grids,
    const i32* __restrict__ segments,
    i32* __restrict__ ids,
    float* __restrict__ weights,
    int kind,
    int side,
    int images,
    int patches)
{
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= patches) return;

    // (the segments count the fire's patches, the first the row 0 bound)
    int lo = 0, hi = images;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (segments[mid] - segments[0] <= n) lo = mid; else hi = mid;
    }
    const int row = positions[n * 3 + 1];
    const int col = positions[n * 3 + 2];
    if (kind == 1) {
        ids[n * 2] = min(col, side - 1);
        ids[n * 2 + 1] = side + min(row, side - 1);
        weights[n * 2] = 1.f;
        weights[n * 2 + 1] = 1.f;
        return;
    }
    const int gh = grids[lo * 3 + 1];
    const int gw = grids[lo * 3 + 2];
    int h_taps[2], w_taps[2];
    float h_w[2], w_w[2];
    grid_axis_taps(row, gh, side, kind, h_taps, h_w);
    grid_axis_taps(col, gw, side, kind, w_taps, w_w);
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            ids[n * 4 + a * 2 + b] = h_taps[a] * side + w_taps[b];
            weights[n * 4 + a * 2 + b] = h_w[a] * w_w[b];
        }
    }
}

}
