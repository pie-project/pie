#include "prim/device.cuh"
#include "prim/state_rows.cuh"
#include "ssm/carry.cuh"

namespace pie::gather {

constexpr int PLE_MAX_NGRAM = 4;
constexpr int PLE_MAX_HEADS = 32;

struct PleHash {
    unsigned long long mults[PLE_MAX_NGRAM];
    unsigned long long primes[PLE_MAX_HEADS];
    unsigned long long offsets[PLE_MAX_HEADS];
    int ngram;
    int heads;
    int heads_per_ngram;
    int eos;
};

__device__ __forceinline__ void ple_hash_row(
    const PleHash& h, const int* window, int* out)
{
    for (int order = 2; order <= h.ngram; ++order) {
        unsigned long long mixed = (unsigned long long)window[0] * h.mults[0];
        for (int p = 1; p < order; ++p) {
            mixed ^= (unsigned long long)window[p] * h.mults[p];
        }
        const int base = (order - 2) * h.heads_per_ngram;
        for (int k = 0; k < h.heads_per_ngram; ++k) {
            const int head = base + k;
            const unsigned long long id = mixed % h.primes[head] + h.offsets[head];
            out[head] = (int)id;
        }
    }
}

__device__ __forceinline__ void ple_mask_window(
    const PleHash& h, int* window)
{
    bool crossed = false;
    for (int p = 1; p < h.ngram; ++p) {
        if (crossed) window[p] = h.eos;
        if (window[p] == h.eos) crossed = true;
    }
}

// Engram hashes tokenizer-compressed ids: the window holds raw ids (so the
// state and the eos barrier stay in the tokenizer's id space) and is mapped
// after masking, so the pre-start padding maps like every other id.
__device__ __forceinline__ void ple_map_window(
    const PleHash& h, const long long* __restrict__ map, int* window)
{
    if (map == nullptr) return;
    for (int p = 0; p < h.ngram; ++p) window[p] = (int)map[window[p]];
}

__device__ __forceinline__ void ngram_ids_update_rows(
    Live live,
    const int* __restrict__ ids,
    StateRows rows,
    int* __restrict__ ngram_ids,
    int n_rows,
    const PleHash h,
    const long long* __restrict__ map)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rows || live.past<int>(r)) return;

    // A row a lane.
    const i32* rid = rows.row(r);
    if (rid[0] < 0) return;
    int* state = rows.piece<int>(rid, 0);

    const int span = h.ngram - 1;
    int window[PLE_MAX_NGRAM];
    window[0] = ids[r];
    for (int p = 1; p <= span; ++p) {
        const int cell = state[span - p];
        window[p] = cell == 0 ? h.eos : cell - 1;
    }
    ple_mask_window(h, window);
    ple_map_window(h, map, window);

    int out[PLE_MAX_HEADS];
    ple_hash_row(h, window, out);
    for (int k = 0; k < h.heads; ++k) {
        ngram_ids[(long long)r * h.heads + k] = out[k];
    }

    for (int p = 0; p < span - 1; ++p) state[p] = state[p + 1];
    state[span - 1] = ids[r] + 1;
}

__global__ void ngram_ids_update(
    const int* __restrict__ ids,
    StateRows rows,
    int* __restrict__ ngram_ids,
    int n_rows,
    PleHash h,
    const long long* __restrict__ map,
    FireWindow win)
{
    windowed<&ngram_ids_update_rows>(win, by_rows(ids, 1), rows, by_rows(ngram_ids, h.heads), n_rows,
                                     whole(h), map);
}

__device__ __forceinline__ void ngram_ids_chunked_rows(
    Live live,
    const int* __restrict__ ids,
    StateRows rows,
    const u32* __restrict__ qo_indptr,
    int* __restrict__ ngram_ids,
    bool write_state,
    const u8* __restrict__ write_state_mask,
    const int* commit_len,
    const int* begin_at,
    const PleHash h,
    const long long* __restrict__ map)
{
    const int r = blockIdx.x;
    if (blockIdx.x >= live.lanes(gridDim.x)) return;

    int t0 = (int)qo_indptr[r];
    int Nr = (int)qo_indptr[r + 1] - (int)qo_indptr[r];

    if (begin_at != nullptr) {
        int b = begin_at[r];
        if (b > Nr) b = Nr;
        if (b > 0) { t0 += b; Nr -= b; }
    }
    if (commit_len != nullptr) {
        const int c = commit_len[r];
        if (c < Nr) Nr = c;
    }
    if (Nr <= 0) return;
    const i32* rid = rows.row(r);
    if (rid[0] < 0) return;
    int* state = rows.piece<int>(rid, 0);

    const int span = h.ngram - 1;
    const int tid = threadIdx.x;

    for (int t = tid; t < Nr; t += blockDim.x) {
        int window[PLE_MAX_NGRAM];
        window[0] = ids[t0 + t];
        for (int p = 1; p <= span; ++p) {
            if (t - p >= 0) {
                window[p] = ids[t0 + t - p];
            } else {
                const int cell = state[span - (p - t)];
                window[p] = cell == 0 ? h.eos : cell - 1;
            }
        }
        ple_mask_window(h, window);
        ple_map_window(h, map, window);
        int out[PLE_MAX_HEADS];
        ple_hash_row(h, window, out);
        for (int k = 0; k < h.heads; ++k) {
            ngram_ids[(long long)(t0 + t) * h.heads + k] = out[k];
        }
    }

    __syncthreads();

    if (write_state &&
        (write_state_mask == nullptr || write_state_mask[r] != 0) &&
        tid == 0) {

        int next[PLE_MAX_NGRAM];
        for (int p = 0; p < span; ++p) {
            const int src_t = Nr - span + p;
            next[p] = src_t >= 0 ? ids[t0 + src_t] + 1 : state[p + Nr];
        }
        for (int p = 0; p < span; ++p) state[p] = next[p];
    }
}

__global__ void ngram_ids_chunked(
    const int* __restrict__ ids,
    StateRows rows,
    const u32* __restrict__ qo_indptr,
    int* __restrict__ ngram_ids,
    bool write_state,
    const u8* __restrict__ write_state_mask,
    const int* commit_len,
    const int* begin_at,
    PleHash h,
    const long long* __restrict__ map,
    FireWindow win)
{
    windowed<&ngram_ids_chunked_rows>(win, by_rows(ids, 1), rows, qo_indptr,
                                      by_rows(ngram_ids, h.heads), write_state,
                                      by_lanes(write_state_mask), by_lanes(commit_len),
                                      by_lanes(begin_at), whole(h), map);
}

// The ids of a fire whose lanes buffer their rows, a block a lane: its run is
// the rows it carries past its state (`Carry`, plane 0, an id a row) then its
// own, and a window reaching below the run reads the state's cells. Each own
// row is hashed from its window and its id lands in the lane's buffer; the
// state is then stored as it stands after `commit` rows of the run, where the
// lane folds. `qo_indptr` null: a row a lane.
__device__ __forceinline__ void ngram_ids_carried_rows(
    Live live,
    const int* __restrict__ ids,
    StateRows rows,
    const u32* __restrict__ qo_indptr,
    int* __restrict__ ngram_ids,
    int lanes,
    bool write_state,
    const u8* __restrict__ write_state_mask,
    ssm::Carry carry,
    PleHash h,
    const long long* __restrict__ map)
{
    const int r = blockIdx.x;
    const u32 live_lanes = qo_indptr != nullptr ? live.lanes(lanes) : live.rows(lanes);
    if (blockIdx.x >= live_lanes) return;
    const int t0 = qo_indptr != nullptr ? static_cast<int>(qo_indptr[r]) : r;
    const int own = qo_indptr != nullptr ? static_cast<int>(qo_indptr[r + 1] - qo_indptr[r]) : 1;
    if (own <= 0) return;

    const ssm::CarryLane lane = carry.lane(r);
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
        int window[PLE_MAX_NGRAM];
        window[0] = ids[t0 + t];
        for (int p = 1; p <= span; ++p) {
            const int cell = stored(n + t - p);
            window[p] = cell == 0 ? h.eos : cell - 1;
        }
        ple_mask_window(h, window);
        ple_map_window(h, map, window);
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

__global__ void ngram_ids_carried(
    const int* __restrict__ ids,
    StateRows rows,
    const u32* __restrict__ qo_indptr,
    int* __restrict__ ngram_ids,
    int lanes,
    bool write_state,
    const u8* __restrict__ write_state_mask,
    ssm::Carry carry,
    PleHash h,
    const long long* __restrict__ map,
    FireWindow win)
{
    windowed<&ngram_ids_carried_rows>(win, by_rows(ids, 1), rows, qo_indptr,
                                      by_rows(ngram_ids, h.heads), lanes, write_state,
                                      by_lanes(write_state_mask), carry, whole(h), map);
}

// The beam groups' folds of the window ahead of the step ([`GroupFold`]): the
// state as it stands after a group's fold rows, read through its
// representative lane's pages. One thread, the groups in turn; the folding
// ones lead the table, and the first of no rows ends it.
__global__ void ngram_ids_fold(
    StateRows rows, int span, ssm::Carry carry, const ssm::GroupFold* __restrict__ folds, int groups)
{
    for (int g = 0; g < groups; ++g) {
        const ssm::GroupFold f = folds[g];
        const int n = static_cast<int>(f.rows);
        if (n <= 0) break;
        const int rl = static_cast<int>(f.lane);
        const i32* rid = rows.row(rl);
        if (rid[0] < 0) continue;
        const ssm::CarryLane lane = carry.lane(rl);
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

__device__ __forceinline__ unsigned long long pie_u64(unsigned int lo, unsigned int hi) {
    return (static_cast<unsigned long long>(hi) << 32) | static_cast<unsigned long long>(lo);
}

}

extern "C" __global__ void pie_ngram_ids_update(
    const int* __restrict__ ids,
    ::pie::StateRows rows,
    int* __restrict__ ngram_ids,
    int n_rows,
    const long long* __restrict__ map,
    ::pie::FireWindow win,
    int ngram, int heads, int heads_per_ngram, int eos,
    unsigned int m0_lo, unsigned int m0_hi, unsigned int m1_lo, unsigned int m1_hi,
    unsigned int m2_lo, unsigned int m2_hi, unsigned int m3_lo, unsigned int m3_hi,
    unsigned int p0_lo, unsigned int p0_hi, unsigned int p1_lo, unsigned int p1_hi,
    unsigned int p2_lo, unsigned int p2_hi, unsigned int p3_lo, unsigned int p3_hi,
    unsigned int p4_lo, unsigned int p4_hi, unsigned int p5_lo, unsigned int p5_hi,
    unsigned int p6_lo, unsigned int p6_hi, unsigned int p7_lo, unsigned int p7_hi,
    unsigned int p8_lo, unsigned int p8_hi, unsigned int p9_lo, unsigned int p9_hi,
    unsigned int p10_lo, unsigned int p10_hi, unsigned int p11_lo, unsigned int p11_hi,
    unsigned int p12_lo, unsigned int p12_hi, unsigned int p13_lo, unsigned int p13_hi,
    unsigned int p14_lo, unsigned int p14_hi, unsigned int p15_lo, unsigned int p15_hi,
    unsigned int p16_lo, unsigned int p16_hi, unsigned int p17_lo, unsigned int p17_hi,
    unsigned int p18_lo, unsigned int p18_hi, unsigned int p19_lo, unsigned int p19_hi,
    unsigned int p20_lo, unsigned int p20_hi, unsigned int p21_lo, unsigned int p21_hi,
    unsigned int p22_lo, unsigned int p22_hi, unsigned int p23_lo, unsigned int p23_hi,
    unsigned int p24_lo, unsigned int p24_hi, unsigned int p25_lo, unsigned int p25_hi,
    unsigned int p26_lo, unsigned int p26_hi, unsigned int p27_lo, unsigned int p27_hi,
    unsigned int p28_lo, unsigned int p28_hi, unsigned int p29_lo, unsigned int p29_hi,
    unsigned int p30_lo, unsigned int p30_hi, unsigned int p31_lo, unsigned int p31_hi,
    unsigned int o0_lo, unsigned int o0_hi, unsigned int o1_lo, unsigned int o1_hi,
    unsigned int o2_lo, unsigned int o2_hi, unsigned int o3_lo, unsigned int o3_hi,
    unsigned int o4_lo, unsigned int o4_hi, unsigned int o5_lo, unsigned int o5_hi,
    unsigned int o6_lo, unsigned int o6_hi, unsigned int o7_lo, unsigned int o7_hi,
    unsigned int o8_lo, unsigned int o8_hi, unsigned int o9_lo, unsigned int o9_hi,
    unsigned int o10_lo, unsigned int o10_hi, unsigned int o11_lo, unsigned int o11_hi,
    unsigned int o12_lo, unsigned int o12_hi, unsigned int o13_lo, unsigned int o13_hi,
    unsigned int o14_lo, unsigned int o14_hi, unsigned int o15_lo, unsigned int o15_hi,
    unsigned int o16_lo, unsigned int o16_hi, unsigned int o17_lo, unsigned int o17_hi,
    unsigned int o18_lo, unsigned int o18_hi, unsigned int o19_lo, unsigned int o19_hi,
    unsigned int o20_lo, unsigned int o20_hi, unsigned int o21_lo, unsigned int o21_hi,
    unsigned int o22_lo, unsigned int o22_hi, unsigned int o23_lo, unsigned int o23_hi,
    unsigned int o24_lo, unsigned int o24_hi, unsigned int o25_lo, unsigned int o25_hi,
    unsigned int o26_lo, unsigned int o26_hi, unsigned int o27_lo, unsigned int o27_hi,
    unsigned int o28_lo, unsigned int o28_hi, unsigned int o29_lo, unsigned int o29_hi,
    unsigned int o30_lo, unsigned int o30_hi, unsigned int o31_lo, unsigned int o31_hi)
{
    using ::pie::gather::pie_u64;
    ::pie::gather::PleHash h;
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
    ::pie::windowed<&::pie::gather::ngram_ids_update_rows>(
        win, ::pie::by_rows(ids, 1), rows, ::pie::by_rows(ngram_ids, heads), n_rows, ::pie::whole(h), map);
}

extern "C" __global__ void pie_ngram_ids_chunked(
    const int* __restrict__ ids,
    ::pie::StateRows rows,
    const ::pie::u32* __restrict__ qo_indptr,
    int* __restrict__ ngram_ids,
    int write_state,
    unsigned int ws_mask_lo, unsigned int ws_mask_hi,
    unsigned int commit_lo, unsigned int commit_hi,
    unsigned int begin_lo, unsigned int begin_hi,
    const long long* __restrict__ map,
    ::pie::FireWindow win,
    int ngram, int heads, int heads_per_ngram, int eos,
    unsigned int m0_lo, unsigned int m0_hi, unsigned int m1_lo, unsigned int m1_hi,
    unsigned int m2_lo, unsigned int m2_hi, unsigned int m3_lo, unsigned int m3_hi,
    unsigned int p0_lo, unsigned int p0_hi, unsigned int p1_lo, unsigned int p1_hi,
    unsigned int p2_lo, unsigned int p2_hi, unsigned int p3_lo, unsigned int p3_hi,
    unsigned int p4_lo, unsigned int p4_hi, unsigned int p5_lo, unsigned int p5_hi,
    unsigned int p6_lo, unsigned int p6_hi, unsigned int p7_lo, unsigned int p7_hi,
    unsigned int p8_lo, unsigned int p8_hi, unsigned int p9_lo, unsigned int p9_hi,
    unsigned int p10_lo, unsigned int p10_hi, unsigned int p11_lo, unsigned int p11_hi,
    unsigned int p12_lo, unsigned int p12_hi, unsigned int p13_lo, unsigned int p13_hi,
    unsigned int p14_lo, unsigned int p14_hi, unsigned int p15_lo, unsigned int p15_hi,
    unsigned int p16_lo, unsigned int p16_hi, unsigned int p17_lo, unsigned int p17_hi,
    unsigned int p18_lo, unsigned int p18_hi, unsigned int p19_lo, unsigned int p19_hi,
    unsigned int p20_lo, unsigned int p20_hi, unsigned int p21_lo, unsigned int p21_hi,
    unsigned int p22_lo, unsigned int p22_hi, unsigned int p23_lo, unsigned int p23_hi,
    unsigned int p24_lo, unsigned int p24_hi, unsigned int p25_lo, unsigned int p25_hi,
    unsigned int p26_lo, unsigned int p26_hi, unsigned int p27_lo, unsigned int p27_hi,
    unsigned int p28_lo, unsigned int p28_hi, unsigned int p29_lo, unsigned int p29_hi,
    unsigned int p30_lo, unsigned int p30_hi, unsigned int p31_lo, unsigned int p31_hi,
    unsigned int o0_lo, unsigned int o0_hi, unsigned int o1_lo, unsigned int o1_hi,
    unsigned int o2_lo, unsigned int o2_hi, unsigned int o3_lo, unsigned int o3_hi,
    unsigned int o4_lo, unsigned int o4_hi, unsigned int o5_lo, unsigned int o5_hi,
    unsigned int o6_lo, unsigned int o6_hi, unsigned int o7_lo, unsigned int o7_hi,
    unsigned int o8_lo, unsigned int o8_hi, unsigned int o9_lo, unsigned int o9_hi,
    unsigned int o10_lo, unsigned int o10_hi, unsigned int o11_lo, unsigned int o11_hi,
    unsigned int o12_lo, unsigned int o12_hi, unsigned int o13_lo, unsigned int o13_hi,
    unsigned int o14_lo, unsigned int o14_hi, unsigned int o15_lo, unsigned int o15_hi,
    unsigned int o16_lo, unsigned int o16_hi, unsigned int o17_lo, unsigned int o17_hi,
    unsigned int o18_lo, unsigned int o18_hi, unsigned int o19_lo, unsigned int o19_hi,
    unsigned int o20_lo, unsigned int o20_hi, unsigned int o21_lo, unsigned int o21_hi,
    unsigned int o22_lo, unsigned int o22_hi, unsigned int o23_lo, unsigned int o23_hi,
    unsigned int o24_lo, unsigned int o24_hi, unsigned int o25_lo, unsigned int o25_hi,
    unsigned int o26_lo, unsigned int o26_hi, unsigned int o27_lo, unsigned int o27_hi,
    unsigned int o28_lo, unsigned int o28_hi, unsigned int o29_lo, unsigned int o29_hi,
    unsigned int o30_lo, unsigned int o30_hi, unsigned int o31_lo, unsigned int o31_hi)
{
    using ::pie::gather::pie_u64;
    const ::pie::u8* write_state_mask = reinterpret_cast<const ::pie::u8*>(pie_u64(ws_mask_lo, ws_mask_hi));
    const int* commit_len = reinterpret_cast<const int*>(pie_u64(commit_lo, commit_hi));
    const int* begin_at = reinterpret_cast<const int*>(pie_u64(begin_lo, begin_hi));
    ::pie::gather::PleHash h;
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
    ::pie::windowed<&::pie::gather::ngram_ids_chunked_rows>(
        win, ::pie::by_rows(ids, 1), rows, qo_indptr, ::pie::by_rows(ngram_ids, heads), write_state != 0,
        ::pie::by_lanes(write_state_mask), ::pie::by_lanes(commit_len), ::pie::by_lanes(begin_at),
        ::pie::whole(h), map);
}
