/*
 * Pie ROCm/HIP Direct XGMI/IPC P2P All-Reduce Kernel (`kernels/rocm/collective/all_reduce_k3.hip`).
 */

#include "include/pie_layout.h"
#include "prim/device.hip"

extern "C" __global__ void pie_p2p_all_reduce_bf16(
    const pie::bf16* __restrict__ self_buf,
    const pie::bf16* __restrict__ peer0,
    const pie::bf16* __restrict__ peer1,
    const pie::bf16* __restrict__ peer2,
    pie::bf16* __restrict__ out,
    const pie::PieWindow* __restrict__ win,
    uint32_t live_rows_fallback,
    uint32_t width,
    uint32_t world_size
) {
    const uint32_t live_rows = (win != nullptr) ? win->live_rows : live_rows_fallback;
    const uint32_t row_offset = (win != nullptr) ? win->row_offset : 0u;
    const uint32_t row = blockIdx.x;
    if (row >= live_rows) return;
    const size_t base = static_cast<size_t>(row + row_offset) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        float acc = pie::to_f32(self_buf[base + c]);
        if (world_size > 1u && peer0 != nullptr) acc += pie::to_f32(peer0[base + c]);
        if (world_size > 2u && peer1 != nullptr) acc += pie::to_f32(peer1[base + c]);
        if (world_size > 3u && peer2 != nullptr) acc += pie::to_f32(peer2[base + c]);
        out[base + c] = pie::from_f32<pie::bf16>(acc);
    }
}
