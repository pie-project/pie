#include "linear/contract.cuh"
#include "prim/device.cuh"
#include <cuda_bf16.h>

namespace pie::linear {

// `gemv_skeleton`'s dot over a grouped plane at one row: weight row `row` is
// group `row / group_n`'s, against that group's K-wide slice of the row.
template <int kWarps>
__global__ void gemv_bf16_grouped_kernel(
    const bf16* __restrict__ weight,
    const bf16* __restrict__ act,
    bf16* __restrict__ out,
    int N, int K, int group_n)
{
    const int row = blockIdx.x * kWarps + threadIdx.y;
    if (row >= N) return;
    const float acc = gemv_bf16_row<4>(weight, act + (long long)(row / group_n) * K, row, K);
    if (threadIdx.x == 0) out[row] = f32_to_bf16(acc);
}

}
