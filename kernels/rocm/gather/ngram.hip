#pragma once

// Hashed n-gram ids (per-layer n-gram embeddings): each order's window of
// the token and its predecessors hashes to `heads_per_ngram` rows, id =
// (⊕ window[p]·mults[p]) mod primes[head] + offsets[head]. A predecessor past
// an eos sees eos; those before the fire come from the slot's state (the
// last `ngram − 1` ids, stored + 1 so 0 reads as none).

#include "prim/device.hip"
#include "prim/state_rows.hip"
#include "ssm/carry.hip"
#include "include/window.h"

namespace pie::attn {

constexpr int kPleMaxNgram = 4;
constexpr int kPleMaxHeads = 32;

// Mirrors `attn::ple::PleHash` field for field; passed by value.
struct PleHash {
    u64 mults[kPleMaxNgram];
    u64 primes[kPleMaxHeads];
    u64 offsets[kPleMaxHeads];
    int ngram;
    int heads;
    int heads_per_ngram;
    int eos;
};

// Hash `window` (window[0] the token, window[p] its p-th predecessor) into
// the token's row of `heads` ids.
__device__ __forceinline__ void ple_hash_row(const PleHash& h, const int* window, int* __restrict__ out) {
    for (int order = 2; order <= h.ngram; ++order) {
        u64 mixed = static_cast<u64>(window[0]) * h.mults[0];
        for (int p = 1; p < order; ++p) mixed ^= static_cast<u64>(window[p]) * h.mults[p];
        const int base = (order - 2) * h.heads_per_ngram;
        for (int k = 0; k < h.heads_per_ngram; ++k) {
            const int head = base + k;
            out[head] = static_cast<int>(mixed % h.primes[head] + h.offsets[head]);
        }
    }
}

// Every predecessor past the first eos reads eos, and the ids are mapped
// through `map` (Engram's tokenizer compression) after the masking, so the
// state and the eos barrier stay in the tokenizer's id space.
__device__ __forceinline__ void ple_prepare(const PleHash& h, const i64* __restrict__ map, int* window) {
    bool crossed = false;
    for (int p = 1; p < h.ngram; ++p) {
        if (crossed) window[p] = h.eos;
        if (window[p] == h.eos) crossed = true;
    }
    if (map != nullptr)
        for (int p = 0; p < h.ngram; ++p) window[p] = static_cast<int>(map[window[p]]);
}

// A predecessor from the state, cell 0 the oldest.
__device__ __forceinline__ int ple_cell(const PleHash& h, int cell) { return cell == 0 ? h.eos : cell - 1; }

__device__ __forceinline__ void ple_ngram_ids_update_rows(
    Live live, const int* __restrict__ ids, StateRows rows,
    int* __restrict__ ngram_ids, int n_rows, const PleHash h,
    const i64* __restrict__ map) {
    const int per_block = static_cast<int>(blockDim.x) / h.heads;
    const int local = static_cast<int>(threadIdx.x) / h.heads, head = static_cast<int>(threadIdx.x) % h.heads;
    const int r = static_cast<int>(blockIdx.x) * per_block + local;
    // The id window is uncuttable: the row is its first piece. A row a lane.
    const int slot = local < per_block && r < n_rows && !live.past(r) ? rows.first(r) : -1;
    int* state = slot >= 0 ? rows.piece<int>(rows.row(r), 0) : nullptr;
    const int span = h.ngram - 1;
    int token = 0;
    if (slot >= 0) {
        int window[kPleMaxNgram];
        token = ids[r];
        window[0] = token;
        for (int p = 1; p <= span; ++p) window[p] = ple_cell(h, state[span - p]);
        ple_prepare(h, map, window);
        // The head's order (heads are (ngram − 1)·heads_per_ngram, the
        // launcher checks), and its hash of the window's first `order` ids.
        const int order = 2 + head / h.heads_per_ngram;
        u64 mixed = static_cast<u64>(window[0]) * h.mults[0];
        for (int p = 1; p < order; ++p) mixed ^= static_cast<u64>(window[p]) * h.mults[p];
        ngram_ids[static_cast<long long>(r) * h.heads + head] = static_cast<int>(mixed % h.primes[head] + h.offsets[head]);
    }
    // Every head of the row has read the state before it moves.
    __syncthreads();
    if (slot >= 0 && head == 0) {
        for (int p = 0; p < span - 1; ++p) state[p] = state[p + 1];
        state[span - 1] = token + 1;
    }
}

// A thread per (token, head), each token from its own slot (decode: a
// request is one row): a block holds whole rows, `blockDim.x / heads` of
// them, so each row's state moves once its heads have all read it.
__global__ void ple_ngram_ids_update(const int* __restrict__ ids, StateRows rows,
                                     int* __restrict__ ngram_ids, int n_rows, PleHash h,
                                     const i64* __restrict__ map, FireWindow win) {
    windowed<&ple_ngram_ids_update_rows>(win, by_rows(ids, 1), rows, by_rows(ngram_ids, h.heads), n_rows,
                                         whole(h), map);
}

__device__ __forceinline__ void ple_ngram_ids_chunked_rows(
    Live live, const int* __restrict__ ids, StateRows rows,
    const u32* __restrict__ qo_indptr, int* __restrict__ ngram_ids,
    bool write_state, const u8* __restrict__ write_state_mask,
    const int* __restrict__ commit_len, const int* __restrict__ begin_at,
    const PleHash h, const i64* __restrict__ map, const int* __restrict__ snap,
    const int* __restrict__ snap_rows, const int* __restrict__ snap_slots) {
    if (blockIdx.x >= live.lanes(gridDim.x)) return;
    const int r = static_cast<int>(blockIdx.x);

    int t0 = static_cast<int>(qo_indptr[r]);
    int n = static_cast<int>(qo_indptr[r + 1] - qo_indptr[r]);
    if (begin_at != nullptr) {
        const int b = min(begin_at[r], n);
        if (b > 0) {
            t0 += b;
            n -= b;
        }
    }
    if (commit_len != nullptr) n = min(n, commit_len[r]);
    if (n <= 0) return;
    const i32* rid = rows.row(r);
    if (rid[0] < 0) return;
    int* state = rows.piece<int>(rid, 0);
    const int span = h.ngram - 1;

    for (int t = threadIdx.x; t < n; t += blockDim.x) {
        int window[kPleMaxNgram];
        window[0] = ids[t0 + t];
        for (int p = 1; p <= span; ++p) window[p] = t - p >= 0 ? ids[t0 + t - p] : ple_cell(h, state[span - (p - t)]);
        ple_prepare(h, map, window);
        ple_hash_row(h, window, ngram_ids + static_cast<long long>(t0 + t) * h.heads);
    }

    // Every thread has read the state it needs before it is overwritten.
    __syncthreads();
    if (threadIdx.x == 0 && write_state && (write_state_mask == nullptr || write_state_mask[r] != 0)) {
        // Each snapshot's window (the state after that many rows) before the
        // lane's own overwrites the cells it reads.
        for (int e = snap != nullptr ? snap[r] : 0, end = snap != nullptr ? snap[r + 1] : 0;
             e < end && snap_rows[e] < n; ++e) {
            int* at = rows.piece<int>(snap_slots + static_cast<long long>(e) * rows.pieces, 0);
            for (int p = 0; p < span; ++p) {
                const int src = snap_rows[e] - span + p;
                at[p] = src >= 0 ? ids[t0 + src] + 1 : state[p + snap_rows[e]];
            }
        }
        int next[kPleMaxNgram];
        for (int p = 0; p < span; ++p) {
            const int src = n - span + p;
            next[p] = src >= 0 ? ids[t0 + src] + 1 : state[p + n];
        }
        for (int p = 0; p < span; ++p) state[p] = next[p];
    }
}

// One block per request over its (begin-offset, commit-capped) span of rows,
// a thread per token; then one thread folds the span's last ids into the
// state when the request commits it.
__global__ void ple_ngram_ids_chunked(const int* __restrict__ ids, StateRows rows,
                                      const u32* __restrict__ qo_indptr, int* __restrict__ ngram_ids,
                                      bool write_state, const u8* __restrict__ write_state_mask,
                                      const int* __restrict__ commit_len, const int* __restrict__ begin_at,
                                      PleHash h, const i64* __restrict__ map, const int* __restrict__ snap,
                                      const int* __restrict__ snap_rows, const int* __restrict__ snap_slots,
                                      FireWindow win) {
    windowed<&ple_ngram_ids_chunked_rows>(
        win, by_rows(ids, 1), rows, qo_indptr, by_rows(ngram_ids, h.heads), write_state,
        by_lanes(write_state_mask), by_lanes(commit_len), by_lanes(begin_at), whole(h), map,
        by_lanes(snap), snap_rows, snap_slots);
}

// The ids of a fire whose lanes buffer their rows, a block a lane: its run is
// the rows it carries past its state (`Carry`, plane 0, an id a row) then its
// own, and a window reaching below the run reads the state's cells. Each own
// row is hashed from its window and its id lands in the lane's buffer; the
// state is then stored as it stands after `commit` rows of the run, where the
// lane folds. `qo_indptr` null: a row a lane.
__device__ __forceinline__ void ple_ngram_ids_carried_rows(
    Live live,
    const int* __restrict__ ids,
    StateRows rows,
    const u32* __restrict__ qo_indptr,
    int* __restrict__ ngram_ids,
    int lanes,
    bool write_state,
    const u8* __restrict__ write_state_mask,
    Carry carry,
    const PleHash h,
    const i64* __restrict__ map)
{
    const int r = blockIdx.x;
    if (blockIdx.x >= (qo_indptr != nullptr ? live.lanes(lanes) : live.rows(lanes))) return;
    const int t0 = qo_indptr != nullptr ? static_cast<int>(qo_indptr[r]) : r;
    const int own = qo_indptr != nullptr ? static_cast<int>(qo_indptr[r + 1] - qo_indptr[r]) : 1;
    if (own <= 0) return;

    const CarryLane lane = carry.lane(r);
    for (int t = threadIdx.x; t < own; t += blockDim.x) {
        if (int* dst = carry.own_row<int>(lane, t, 0)) *dst = ids[t0 + t];
    }
    const i32* rid = rows.row(r);
    if (rid[0] < 0) return;
    int* state = rows.piece<int>(rid, 0);
    const int span = h.ngram - 1;
    const int n = carry.carried(lane);
    // Row `t` of the run as the state stores an id: one past it, 0 none.
    auto stored = [&](int t) -> int {
        if (t < 0) return state[span + t];
        return (t < n ? *carry.carried_row<int>(lane, t, 0) : ids[t0 + t - n]) + 1;
    };
    for (int t = threadIdx.x; t < own; t += blockDim.x) {
        int window[kPleMaxNgram];
        window[0] = ids[t0 + t];
        for (int p = 1; p <= span; ++p) {
            const int cell = stored(n + t - p);
            window[p] = cell == 0 ? h.eos : cell - 1;
        }
        ple_prepare(h, map, window);
        ple_hash_row(h, window, ngram_ids + static_cast<long long>(t0 + t) * h.heads);
    }

    // Every thread has read the state it needs before it is overwritten.
    __syncthreads();
    const int commit = carry.commit(r, n + own);
    if (threadIdx.x != 0 || commit <= 0 || !write_state) return;
    if (write_state_mask != nullptr && write_state_mask[r] == 0) return;
    // Ascending, each cell reads one above it or a row.
    for (int s = 0; s < span; ++s) state[s] = stored(commit - span + s);
}

__global__ void ple_ngram_ids_carried(
    const int* __restrict__ ids,
    StateRows rows,
    const u32* __restrict__ qo_indptr,
    int* __restrict__ ngram_ids,
    int lanes,
    bool write_state,
    const u8* __restrict__ write_state_mask,
    Carry carry,
    PleHash h,
    const i64* __restrict__ map,
    FireWindow win)
{
    windowed<&ple_ngram_ids_carried_rows>(win, by_rows(ids, 1), rows, qo_indptr,
                                          by_rows(ngram_ids, h.heads), lanes, write_state,
                                          by_lanes(write_state_mask), carry, whole(h), map);
}

// The beam groups' folds of the window ahead of the step ([`GroupFold`]): the
// state as it stands after a group's fold rows, read through its
// representative lane's pages. One thread, the groups in turn; the folding
// ones lead the table, and the first of no rows ends it.
__global__ void ple_ngram_ids_fold(
    StateRows rows, int span, Carry carry, const GroupFold* __restrict__ folds, int groups)
{
    for (int g = 0; g < groups; ++g) {
        const GroupFold f = folds[g];
        const int n = static_cast<int>(f.rows);
        if (n <= 0) break;
        const int rl = static_cast<int>(f.lane);
        const i32* rid = rows.row(rl);
        if (rid[0] < 0) continue;
        const CarryLane lane = carry.lane(rl);
        int* state = rows.piece<int>(rid, 0);
        // In place, ascending: cell s takes run position n - span + s, an old
        // cell only above it (n >= 1).
        for (int s = 0; s < span; ++s) {
            const int t = n - span + s;
            if (t < 0) {
                state[s] = state[span + t];
                continue;
            }
            u64 slot;
            u32 row;
            carry.fold_at(lane, f.fold_off, t, slot, row);
            state[s] = *carry.plane_at<const int>(slot, row, 0) + 1;
        }
    }
}

__device__ __forceinline__ u64 pie_u64(u32 lo, u32 hi) {
    return (static_cast<u64>(hi) << 32) | static_cast<u64>(lo);
}

}  // namespace pie::attn

extern "C" __global__ void pie_ngram_ids_update(
    const int* __restrict__ ids,
    ::pie::StateRows rows,
    int* __restrict__ ngram_ids,
    int n_rows,
    const ::pie::i64* __restrict__ map,
    ::pie::FireWindow win,
    int ngram, int heads, int heads_per_ngram, int eos,
    ::pie::u32 m0_lo, ::pie::u32 m0_hi, ::pie::u32 m1_lo, ::pie::u32 m1_hi,
    ::pie::u32 m2_lo, ::pie::u32 m2_hi, ::pie::u32 m3_lo, ::pie::u32 m3_hi,
    ::pie::u32 p0_lo, ::pie::u32 p0_hi, ::pie::u32 p1_lo, ::pie::u32 p1_hi,
    ::pie::u32 p2_lo, ::pie::u32 p2_hi, ::pie::u32 p3_lo, ::pie::u32 p3_hi,
    ::pie::u32 p4_lo, ::pie::u32 p4_hi, ::pie::u32 p5_lo, ::pie::u32 p5_hi,
    ::pie::u32 p6_lo, ::pie::u32 p6_hi, ::pie::u32 p7_lo, ::pie::u32 p7_hi,
    ::pie::u32 p8_lo, ::pie::u32 p8_hi, ::pie::u32 p9_lo, ::pie::u32 p9_hi,
    ::pie::u32 p10_lo, ::pie::u32 p10_hi, ::pie::u32 p11_lo, ::pie::u32 p11_hi,
    ::pie::u32 p12_lo, ::pie::u32 p12_hi, ::pie::u32 p13_lo, ::pie::u32 p13_hi,
    ::pie::u32 p14_lo, ::pie::u32 p14_hi, ::pie::u32 p15_lo, ::pie::u32 p15_hi,
    ::pie::u32 p16_lo, ::pie::u32 p16_hi, ::pie::u32 p17_lo, ::pie::u32 p17_hi,
    ::pie::u32 p18_lo, ::pie::u32 p18_hi, ::pie::u32 p19_lo, ::pie::u32 p19_hi,
    ::pie::u32 p20_lo, ::pie::u32 p20_hi, ::pie::u32 p21_lo, ::pie::u32 p21_hi,
    ::pie::u32 p22_lo, ::pie::u32 p22_hi, ::pie::u32 p23_lo, ::pie::u32 p23_hi,
    ::pie::u32 p24_lo, ::pie::u32 p24_hi, ::pie::u32 p25_lo, ::pie::u32 p25_hi,
    ::pie::u32 p26_lo, ::pie::u32 p26_hi, ::pie::u32 p27_lo, ::pie::u32 p27_hi,
    ::pie::u32 p28_lo, ::pie::u32 p28_hi, ::pie::u32 p29_lo, ::pie::u32 p29_hi,
    ::pie::u32 p30_lo, ::pie::u32 p30_hi, ::pie::u32 p31_lo, ::pie::u32 p31_hi,
    ::pie::u32 o0_lo, ::pie::u32 o0_hi, ::pie::u32 o1_lo, ::pie::u32 o1_hi,
    ::pie::u32 o2_lo, ::pie::u32 o2_hi, ::pie::u32 o3_lo, ::pie::u32 o3_hi,
    ::pie::u32 o4_lo, ::pie::u32 o4_hi, ::pie::u32 o5_lo, ::pie::u32 o5_hi,
    ::pie::u32 o6_lo, ::pie::u32 o6_hi, ::pie::u32 o7_lo, ::pie::u32 o7_hi,
    ::pie::u32 o8_lo, ::pie::u32 o8_hi, ::pie::u32 o9_lo, ::pie::u32 o9_hi,
    ::pie::u32 o10_lo, ::pie::u32 o10_hi, ::pie::u32 o11_lo, ::pie::u32 o11_hi,
    ::pie::u32 o12_lo, ::pie::u32 o12_hi, ::pie::u32 o13_lo, ::pie::u32 o13_hi,
    ::pie::u32 o14_lo, ::pie::u32 o14_hi, ::pie::u32 o15_lo, ::pie::u32 o15_hi,
    ::pie::u32 o16_lo, ::pie::u32 o16_hi, ::pie::u32 o17_lo, ::pie::u32 o17_hi,
    ::pie::u32 o18_lo, ::pie::u32 o18_hi, ::pie::u32 o19_lo, ::pie::u32 o19_hi,
    ::pie::u32 o20_lo, ::pie::u32 o20_hi, ::pie::u32 o21_lo, ::pie::u32 o21_hi,
    ::pie::u32 o22_lo, ::pie::u32 o22_hi, ::pie::u32 o23_lo, ::pie::u32 o23_hi,
    ::pie::u32 o24_lo, ::pie::u32 o24_hi, ::pie::u32 o25_lo, ::pie::u32 o25_hi,
    ::pie::u32 o26_lo, ::pie::u32 o26_hi, ::pie::u32 o27_lo, ::pie::u32 o27_hi,
    ::pie::u32 o28_lo, ::pie::u32 o28_hi, ::pie::u32 o29_lo, ::pie::u32 o29_hi,
    ::pie::u32 o30_lo, ::pie::u32 o30_hi, ::pie::u32 o31_lo, ::pie::u32 o31_hi) {
    using ::pie::attn::pie_u64;
    ::pie::attn::PleHash h;
    h.mults[0] = pie_u64(m0_lo, m0_hi); h.mults[1] = pie_u64(m1_lo, m1_hi);
    h.mults[2] = pie_u64(m2_lo, m2_hi); h.mults[3] = pie_u64(m3_lo, m3_hi);
    h.primes[0] = pie_u64(p0_lo, p0_hi); h.primes[1] = pie_u64(p1_lo, p1_hi);
    h.primes[2] = pie_u64(p2_lo, p2_hi); h.primes[3] = pie_u64(p3_lo, p3_hi);
    h.primes[4] = pie_u64(p4_lo, p4_hi); h.primes[5] = pie_u64(p5_lo, p5_hi);
    h.primes[6] = pie_u64(p6_lo, p6_hi); h.primes[7] = pie_u64(p7_lo, p7_hi);
    h.primes[8] = pie_u64(p8_lo, p8_hi); h.primes[9] = pie_u64(p9_lo, p9_hi);
    h.primes[10] = pie_u64(p10_lo, p10_hi); h.primes[11] = pie_u64(p11_lo, p11_hi);
    h.primes[12] = pie_u64(p12_lo, p12_hi); h.primes[13] = pie_u64(p13_lo, p13_hi);
    h.primes[14] = pie_u64(p14_lo, p14_hi); h.primes[15] = pie_u64(p15_lo, p15_hi);
    h.primes[16] = pie_u64(p16_lo, p16_hi); h.primes[17] = pie_u64(p17_lo, p17_hi);
    h.primes[18] = pie_u64(p18_lo, p18_hi); h.primes[19] = pie_u64(p19_lo, p19_hi);
    h.primes[20] = pie_u64(p20_lo, p20_hi); h.primes[21] = pie_u64(p21_lo, p21_hi);
    h.primes[22] = pie_u64(p22_lo, p22_hi); h.primes[23] = pie_u64(p23_lo, p23_hi);
    h.primes[24] = pie_u64(p24_lo, p24_hi); h.primes[25] = pie_u64(p25_lo, p25_hi);
    h.primes[26] = pie_u64(p26_lo, p26_hi); h.primes[27] = pie_u64(p27_lo, p27_hi);
    h.primes[28] = pie_u64(p28_lo, p28_hi); h.primes[29] = pie_u64(p29_lo, p29_hi);
    h.primes[30] = pie_u64(p30_lo, p30_hi); h.primes[31] = pie_u64(p31_lo, p31_hi);
    h.offsets[0] = pie_u64(o0_lo, o0_hi); h.offsets[1] = pie_u64(o1_lo, o1_hi);
    h.offsets[2] = pie_u64(o2_lo, o2_hi); h.offsets[3] = pie_u64(o3_lo, o3_hi);
    h.offsets[4] = pie_u64(o4_lo, o4_hi); h.offsets[5] = pie_u64(o5_lo, o5_hi);
    h.offsets[6] = pie_u64(o6_lo, o6_hi); h.offsets[7] = pie_u64(o7_lo, o7_hi);
    h.offsets[8] = pie_u64(o8_lo, o8_hi); h.offsets[9] = pie_u64(o9_lo, o9_hi);
    h.offsets[10] = pie_u64(o10_lo, o10_hi); h.offsets[11] = pie_u64(o11_lo, o11_hi);
    h.offsets[12] = pie_u64(o12_lo, o12_hi); h.offsets[13] = pie_u64(o13_lo, o13_hi);
    h.offsets[14] = pie_u64(o14_lo, o14_hi); h.offsets[15] = pie_u64(o15_lo, o15_hi);
    h.offsets[16] = pie_u64(o16_lo, o16_hi); h.offsets[17] = pie_u64(o17_lo, o17_hi);
    h.offsets[18] = pie_u64(o18_lo, o18_hi); h.offsets[19] = pie_u64(o19_lo, o19_hi);
    h.offsets[20] = pie_u64(o20_lo, o20_hi); h.offsets[21] = pie_u64(o21_lo, o21_hi);
    h.offsets[22] = pie_u64(o22_lo, o22_hi); h.offsets[23] = pie_u64(o23_lo, o23_hi);
    h.offsets[24] = pie_u64(o24_lo, o24_hi); h.offsets[25] = pie_u64(o25_lo, o25_hi);
    h.offsets[26] = pie_u64(o26_lo, o26_hi); h.offsets[27] = pie_u64(o27_lo, o27_hi);
    h.offsets[28] = pie_u64(o28_lo, o28_hi); h.offsets[29] = pie_u64(o29_lo, o29_hi);
    h.offsets[30] = pie_u64(o30_lo, o30_hi); h.offsets[31] = pie_u64(o31_lo, o31_hi);
    h.ngram = ngram;
    h.heads = heads;
    h.heads_per_ngram = heads_per_ngram;
    h.eos = eos;
    ::pie::windowed<&::pie::attn::ple_ngram_ids_update_rows>(
        win, ::pie::by_rows(ids, 1), rows, ::pie::by_rows(ngram_ids, heads), n_rows, ::pie::whole(h), map);
}

extern "C" __global__ void pie_ngram_ids_chunked(
    const int* __restrict__ ids,
    ::pie::StateRows rows,
    const ::pie::u32* __restrict__ qo_indptr,
    int* __restrict__ ngram_ids,
    int write_state,
    ::pie::u32 ws_mask_lo, ::pie::u32 ws_mask_hi,
    ::pie::u32 commit_lo, ::pie::u32 commit_hi,
    ::pie::u32 begin_lo, ::pie::u32 begin_hi,
    const ::pie::i64* __restrict__ map,
    ::pie::FireWindow win,
    int ngram, int heads, int heads_per_ngram, int eos,
    ::pie::u32 m0_lo, ::pie::u32 m0_hi, ::pie::u32 m1_lo, ::pie::u32 m1_hi,
    ::pie::u32 m2_lo, ::pie::u32 m2_hi, ::pie::u32 m3_lo, ::pie::u32 m3_hi,
    ::pie::u32 p0_lo, ::pie::u32 p0_hi, ::pie::u32 p1_lo, ::pie::u32 p1_hi,
    ::pie::u32 p2_lo, ::pie::u32 p2_hi, ::pie::u32 p3_lo, ::pie::u32 p3_hi,
    ::pie::u32 p4_lo, ::pie::u32 p4_hi, ::pie::u32 p5_lo, ::pie::u32 p5_hi,
    ::pie::u32 p6_lo, ::pie::u32 p6_hi, ::pie::u32 p7_lo, ::pie::u32 p7_hi,
    ::pie::u32 p8_lo, ::pie::u32 p8_hi, ::pie::u32 p9_lo, ::pie::u32 p9_hi,
    ::pie::u32 p10_lo, ::pie::u32 p10_hi, ::pie::u32 p11_lo, ::pie::u32 p11_hi,
    ::pie::u32 p12_lo, ::pie::u32 p12_hi, ::pie::u32 p13_lo, ::pie::u32 p13_hi,
    ::pie::u32 p14_lo, ::pie::u32 p14_hi, ::pie::u32 p15_lo, ::pie::u32 p15_hi,
    ::pie::u32 p16_lo, ::pie::u32 p16_hi, ::pie::u32 p17_lo, ::pie::u32 p17_hi,
    ::pie::u32 p18_lo, ::pie::u32 p18_hi, ::pie::u32 p19_lo, ::pie::u32 p19_hi,
    ::pie::u32 p20_lo, ::pie::u32 p20_hi, ::pie::u32 p21_lo, ::pie::u32 p21_hi,
    ::pie::u32 p22_lo, ::pie::u32 p22_hi, ::pie::u32 p23_lo, ::pie::u32 p23_hi,
    ::pie::u32 p24_lo, ::pie::u32 p24_hi, ::pie::u32 p25_lo, ::pie::u32 p25_hi,
    ::pie::u32 p26_lo, ::pie::u32 p26_hi, ::pie::u32 p27_lo, ::pie::u32 p27_hi,
    ::pie::u32 p28_lo, ::pie::u32 p28_hi, ::pie::u32 p29_lo, ::pie::u32 p29_hi,
    ::pie::u32 p30_lo, ::pie::u32 p30_hi, ::pie::u32 p31_lo, ::pie::u32 p31_hi,
    ::pie::u32 o0_lo, ::pie::u32 o0_hi, ::pie::u32 o1_lo, ::pie::u32 o1_hi,
    ::pie::u32 o2_lo, ::pie::u32 o2_hi, ::pie::u32 o3_lo, ::pie::u32 o3_hi,
    ::pie::u32 o4_lo, ::pie::u32 o4_hi, ::pie::u32 o5_lo, ::pie::u32 o5_hi,
    ::pie::u32 o6_lo, ::pie::u32 o6_hi, ::pie::u32 o7_lo, ::pie::u32 o7_hi,
    ::pie::u32 o8_lo, ::pie::u32 o8_hi, ::pie::u32 o9_lo, ::pie::u32 o9_hi,
    ::pie::u32 o10_lo, ::pie::u32 o10_hi, ::pie::u32 o11_lo, ::pie::u32 o11_hi,
    ::pie::u32 o12_lo, ::pie::u32 o12_hi, ::pie::u32 o13_lo, ::pie::u32 o13_hi,
    ::pie::u32 o14_lo, ::pie::u32 o14_hi, ::pie::u32 o15_lo, ::pie::u32 o15_hi,
    ::pie::u32 o16_lo, ::pie::u32 o16_hi, ::pie::u32 o17_lo, ::pie::u32 o17_hi,
    ::pie::u32 o18_lo, ::pie::u32 o18_hi, ::pie::u32 o19_lo, ::pie::u32 o19_hi,
    ::pie::u32 o20_lo, ::pie::u32 o20_hi, ::pie::u32 o21_lo, ::pie::u32 o21_hi,
    ::pie::u32 o22_lo, ::pie::u32 o22_hi, ::pie::u32 o23_lo, ::pie::u32 o23_hi,
    ::pie::u32 o24_lo, ::pie::u32 o24_hi, ::pie::u32 o25_lo, ::pie::u32 o25_hi,
    ::pie::u32 o26_lo, ::pie::u32 o26_hi, ::pie::u32 o27_lo, ::pie::u32 o27_hi,
    ::pie::u32 o28_lo, ::pie::u32 o28_hi, ::pie::u32 o29_lo, ::pie::u32 o29_hi,
    ::pie::u32 o30_lo, ::pie::u32 o30_hi, ::pie::u32 o31_lo, ::pie::u32 o31_hi) {
    using ::pie::attn::pie_u64;
    ::pie::attn::PleHash h;
    h.mults[0] = pie_u64(m0_lo, m0_hi); h.mults[1] = pie_u64(m1_lo, m1_hi);
    h.mults[2] = pie_u64(m2_lo, m2_hi); h.mults[3] = pie_u64(m3_lo, m3_hi);
    h.primes[0] = pie_u64(p0_lo, p0_hi); h.primes[1] = pie_u64(p1_lo, p1_hi);
    h.primes[2] = pie_u64(p2_lo, p2_hi); h.primes[3] = pie_u64(p3_lo, p3_hi);
    h.primes[4] = pie_u64(p4_lo, p4_hi); h.primes[5] = pie_u64(p5_lo, p5_hi);
    h.primes[6] = pie_u64(p6_lo, p6_hi); h.primes[7] = pie_u64(p7_lo, p7_hi);
    h.primes[8] = pie_u64(p8_lo, p8_hi); h.primes[9] = pie_u64(p9_lo, p9_hi);
    h.primes[10] = pie_u64(p10_lo, p10_hi); h.primes[11] = pie_u64(p11_lo, p11_hi);
    h.primes[12] = pie_u64(p12_lo, p12_hi); h.primes[13] = pie_u64(p13_lo, p13_hi);
    h.primes[14] = pie_u64(p14_lo, p14_hi); h.primes[15] = pie_u64(p15_lo, p15_hi);
    h.primes[16] = pie_u64(p16_lo, p16_hi); h.primes[17] = pie_u64(p17_lo, p17_hi);
    h.primes[18] = pie_u64(p18_lo, p18_hi); h.primes[19] = pie_u64(p19_lo, p19_hi);
    h.primes[20] = pie_u64(p20_lo, p20_hi); h.primes[21] = pie_u64(p21_lo, p21_hi);
    h.primes[22] = pie_u64(p22_lo, p22_hi); h.primes[23] = pie_u64(p23_lo, p23_hi);
    h.primes[24] = pie_u64(p24_lo, p24_hi); h.primes[25] = pie_u64(p25_lo, p25_hi);
    h.primes[26] = pie_u64(p26_lo, p26_hi); h.primes[27] = pie_u64(p27_lo, p27_hi);
    h.primes[28] = pie_u64(p28_lo, p28_hi); h.primes[29] = pie_u64(p29_lo, p29_hi);
    h.primes[30] = pie_u64(p30_lo, p30_hi); h.primes[31] = pie_u64(p31_lo, p31_hi);
    h.offsets[0] = pie_u64(o0_lo, o0_hi); h.offsets[1] = pie_u64(o1_lo, o1_hi);
    h.offsets[2] = pie_u64(o2_lo, o2_hi); h.offsets[3] = pie_u64(o3_lo, o3_hi);
    h.offsets[4] = pie_u64(o4_lo, o4_hi); h.offsets[5] = pie_u64(o5_lo, o5_hi);
    h.offsets[6] = pie_u64(o6_lo, o6_hi); h.offsets[7] = pie_u64(o7_lo, o7_hi);
    h.offsets[8] = pie_u64(o8_lo, o8_hi); h.offsets[9] = pie_u64(o9_lo, o9_hi);
    h.offsets[10] = pie_u64(o10_lo, o10_hi); h.offsets[11] = pie_u64(o11_lo, o11_hi);
    h.offsets[12] = pie_u64(o12_lo, o12_hi); h.offsets[13] = pie_u64(o13_lo, o13_hi);
    h.offsets[14] = pie_u64(o14_lo, o14_hi); h.offsets[15] = pie_u64(o15_lo, o15_hi);
    h.offsets[16] = pie_u64(o16_lo, o16_hi); h.offsets[17] = pie_u64(o17_lo, o17_hi);
    h.offsets[18] = pie_u64(o18_lo, o18_hi); h.offsets[19] = pie_u64(o19_lo, o19_hi);
    h.offsets[20] = pie_u64(o20_lo, o20_hi); h.offsets[21] = pie_u64(o21_lo, o21_hi);
    h.offsets[22] = pie_u64(o22_lo, o22_hi); h.offsets[23] = pie_u64(o23_lo, o23_hi);
    h.offsets[24] = pie_u64(o24_lo, o24_hi); h.offsets[25] = pie_u64(o25_lo, o25_hi);
    h.offsets[26] = pie_u64(o26_lo, o26_hi); h.offsets[27] = pie_u64(o27_lo, o27_hi);
    h.offsets[28] = pie_u64(o28_lo, o28_hi); h.offsets[29] = pie_u64(o29_lo, o29_hi);
    h.offsets[30] = pie_u64(o30_lo, o30_hi); h.offsets[31] = pie_u64(o31_lo, o31_hi);
    h.ngram = ngram;
    h.heads = heads;
    h.heads_per_ngram = heads_per_ngram;
    h.eos = eos;
    const ::pie::u8* ws_mask = reinterpret_cast<const ::pie::u8*>(pie_u64(ws_mask_lo, ws_mask_hi));
    const int* commit = reinterpret_cast<const int*>(pie_u64(commit_lo, commit_hi));
    const int* begin = reinterpret_cast<const int*>(pie_u64(begin_lo, begin_hi));
    const int* none = nullptr;
    ::pie::windowed<&::pie::attn::ple_ngram_ids_chunked_rows>(
        win, ::pie::by_rows(ids, 1), rows, qo_indptr, ::pie::by_rows(ngram_ids, heads), write_state != 0,
        ::pie::by_lanes(ws_mask), ::pie::by_lanes(commit), ::pie::by_lanes(begin), ::pie::whole(h), map,
        none, none, none);
}
