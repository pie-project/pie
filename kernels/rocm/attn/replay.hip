#pragma once

#include "prim/device.hip"
#include "include/window.h"
#include "prim/state_rows.hip"

// Bounded replay's floors (DeepSeek-V4.1's Causal Encoder-Decoder): a
// lane's least position whose window keys its decoder layers hold. A block
// a lane. With `mark` the lane's rows are a prompt's encoder-only ones: its
// state takes the position past its last row. Without, every row reads the
// floor its lane's state holds (0 for a sequence that never skipped rows,
// its state zeroed where it began).
namespace pie::attn {

__device__ __forceinline__ void replay_floor_rows(
    Live live, const int* __restrict__ positions, StateRows rows, const u32* __restrict__ qo_indptr,
    int* __restrict__ floors, int mark, bool write_state, const u8* __restrict__ write_state_mask) {
    const int r = blockIdx.x;
    if (live.past_lane(r)) return;
    const int t0 = static_cast<int>(qo_indptr[r]);
    const int n = static_cast<int>(qo_indptr[r + 1]) - static_cast<int>(qo_indptr[r]);
    if (n <= 0) return;
    // The floor is one i32: the row is its first piece.
    const i32* rid = rows.row(r);
    int* state = rid[0] >= 0 ? rows.piece<int>(rid, 0) : nullptr;
    const int floor = mark ? positions[t0 + n - 1] + 1 : (state != nullptr ? state[0] : 0);
    for (int t = static_cast<int>(threadIdx.x); t < n; t += static_cast<int>(blockDim.x)) {
        floors[t0 + t] = floor;
    }
    if (mark && state != nullptr && write_state &&
        (write_state_mask == nullptr || write_state_mask[r] != 0) && threadIdx.x == 0) {
        state[0] = floor;
    }
}

__global__ void replay_floor(
        const int* __restrict__ positions, StateRows rows, const u32* __restrict__ qo_indptr,
        int* __restrict__ floors, int mark, bool write_state,
        const u8* __restrict__ write_state_mask, FireWindow win) {
    windowed<&replay_floor_rows>(
        win, by_rows(positions, 1), rows, qo_indptr, by_rows(floors, 1), mark, write_state,
        by_lanes(write_state_mask, 1));
}

// Each row's lane's last key position: its kv extent (the lane's pages,
// the last one `last_page_lens` deep) less one; -1 for a row of no lane.
__global__ void kv_ends(
    const int* __restrict__ request_of_token,
    const u32* __restrict__ page_indptr,
    const u32* __restrict__ last_page_lens,
    int page_size,
    int* __restrict__ ends,
    int rows)
{
    const int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= rows) return;
    const int req = request_of_token[t];
    if (req < 0) {
        ends[t] = -1;
        return;
    }
    const int pages = static_cast<int>(page_indptr[req + 1]) - static_cast<int>(page_indptr[req]);
    ends[t] = pages > 0 ? (pages - 1) * page_size + static_cast<int>(last_page_lens[req]) - 1 : -1;
}

}  // namespace pie::attn
