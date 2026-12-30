#pragma once

// The row skeleton, HIP's: kernels-cuda's `elemwise/skeleton.cuh` over a
// wavefront of kWave lanes (64 on CDNA). A body kernels-ir's schedule prints
// in the skeleton's hooks (`kernels_rocm::synth::print`) computes a row held
// whole in registers; the skeleton loads its planes, reduces over the row or
// its heads, shares the row through LDS and lands each result where its
// store says.

#include "prim/device.hip"
#include "prim/store.hip"
#include "include/window.h"

namespace pie::elemwise {

// A plane a row skeleton reads or writes: its first element, how far apart
// its rows sit, in elements (0 for one row every row shares, as a norm's
// weight), the ids its rows are picked by (each row `r` reads the plane's
// row `ids[r]`, an embedding's; null for row `r`'s own), the elements
// it repeats every (a head's weight read by every head; 0 for a plane as
// wide as the row), and the rows an id picks among: one past them (or
// below 0) picks row 0, as the gather kernels pick it.
struct Plane {
    const void* base;
    long long row_stride;
    const int* ids;
    int period;
    int bound;
};

// What a row skeleton fires over: its body's IN parameters and OUT results,
// every row `width` wide, `rows` rows; each of the planes' rows cut into
// `parts` of the skeleton's (a row of heads, each head its own row), and
// `table` floats of shared memory the body tables what a column alone
// computes in; then where each result lands. `kernels_rocm::elemwise::skeleton`
// mirrors it.
template <int IN, int OUT>
struct Planes {
    Plane in[IN];
    Plane out[OUT];
    int width;
    int rows;
    int parts;
    int table;
    Store store[OUT];
};

// How parameter `k` is stored, two bits of DT each: a bf16 plane, an f32
// one, or (a scalar's) an i32 element.
constexpr int kBf16 = 0;
constexpr int kF32 = 1;
constexpr int kI32 = 2;

// A skeleton's planes with what cuts them at the window's first row. Each is
// cut where a row's start in it is worked out (`plane_row`, `paged`), not all
// of them up front: that took a fifteenth of a launch.
template <int IN, int OUT>
struct CutPlanes {
    Planes<IN, OUT> of;
    Cut at;
};
template <int IN, int OUT>
struct SkeletonPlanes {
    Planes<IN, OUT> of;
    __device__ __forceinline__ CutPlanes<IN, OUT> cut(const Cut& at) const { return {of, at}; }
};

// Where a row starts in a plane: `first` elements into `base`.
struct RowStart {
    const void* base;
    long long first;
};

// Where the skeleton's row, part `part` of the planes' row `of`, starts in
// `plane`, `bytes` an element: a row its own (`whole`), or one element. The
// ids move with the window where a plane's rows are picked by them, else the
// plane; one row every row shares stays.
__device__ __forceinline__ RowStart plane_row(const Cut& at, const Plane& plane, int of, int part,
                                              int width, bool whole, int bytes) {
    if (plane.row_stride == 0) return {plane.base, 0};
    if (plane.ids != nullptr) {
        const int id = at(by_rows(plane.ids, 1))[of];
        const long long src = id >= 0 && id < plane.bound ? id : 0;
        return {plane.base, src * plane.row_stride + (whole ? static_cast<long long>(part) * width : 0)};
    }
    return {at(by_rows(static_cast<const unsigned char*>(plane.base), plane.row_stride * bytes)),
            of * plane.row_stride + (whole ? static_cast<long long>(part) * width : 0)};
}

// A paged result's store: each row's page and slot, the window's first on.
__device__ __forceinline__ Store paged(const Cut& at, Store store) {
    store.page = at(by_rows(store.page, 1));
    store.slot = at(by_rows(store.slot, 1));
    store.valid = at(by_rows(store.valid, 1));
    return store;
}

__host__ __device__ constexpr int element_bytes(int dtype) { return dtype == kF32 || dtype == kI32 ? 4 : 2; }

// The sums a skeleton combines over the row in one pass of its barriers
// (`reduce_sums`).
constexpr int kBatch = 8;

// The vector of 8 each thread's slot holds: the slot's own (`lane + p *
// LANES`), or where a body lays its vectors out (`Body::vector`, a
// pair-packed turn's turned vectors on the first threads).
struct InOrder {
    __device__ __forceinline__ static unsigned vector(unsigned s) { return s; }
};

template <class B, class = void>
struct OrderOf {
    using type = InOrder;
};
template <class B>
struct OrderOf<B, decltype(static_cast<void>(B::vector(0u)))> {
    using type = B;
};

// The lanes of a wavefront ordered among themselves: what a row of a
// wavefront's lanes or fewer shares its row across. A wavefront runs in
// lockstep; the fences keep the LDS writes before it visible after it.
__device__ __forceinline__ void wave_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

// One row of planes held whole in registers: LANES threads a row (BLOCK /
// LANES rows a block), each holding VECS vectors of 8 elements of each
// parameter and each result. A body names an element by its index `e` in
// [0, N), column (lane + (e / 8) * LANES) * 8 + e % 8 (or where `ORDER` lays
// the slot), and asks the skeleton for everything else: its parameters'
// values, where its results go, and the row's sums. Every index a body
// passes is a constant once its loops unroll, so the arrays live in
// registers. An element past the row (`!valid(e)`) reads garbage and is
// never stored; a body keeps it out of its reductions. A parameter whose bit
// `ONES` sets is one element a row (a layer's scale, every row the same, or
// a row's position), read once and named `one(k)`. A parameter whose bit
// `LATE` sets is a row the body first reads in a later pass: its vectors are
// issued where the body asks (`load<k>()`). One whose bit `STREAM` sets is
// fetched a vector at a time where each pass reaches it (`fetch<m>(p)`),
// never held across passes. A row past the fire's (`!live`) computes on
// garbage beside its block's live rows, through every barrier they meet,
// and stores nothing. `READ_ONLY` (no result lands over a parameter) is
// kernels-cuda's read-only path; AMD reads every plane through the one
// vector cache, so it changes nothing here.
template <int BLOCK, int LANES, int VECS, int IN, int OUT, unsigned ONES, unsigned long long DT,
          bool READ_ONLY, unsigned LATE = 0u, class ORDER = InOrder, unsigned STREAM = 0u,
          unsigned long long OUT_DT = 0ull>
struct RowSkeleton {
    static_assert((LANES & (LANES - 1)) == 0 && LANES <= BLOCK && (LANES <= kWave || LANES % kWave == 0),
                  "a row is a power-of-two run of a block's threads");
    static_assert(BLOCK % kWave == 0, "a block is whole wavefronts");
    static constexpr int PER = VECS;
    static constexpr int THREADS = BLOCK;
    static constexpr int N = VECS * 8;
    // The f32 a row shares (`share`): a row of its lanes' elements.
    static constexpr int SHARED = LANES * N;
    // The wavefronts of a block: the partials a reduction past a wavefront
    // gathers.
    static constexpr int kWaves = BLOCK / kWave;

    int width;
    int lane;
    int group;
    int vectors;
    bool live;
    float* buf;
    float* row;
    float* tab;
    // Each result's store, the plane element its row starts at, and whether
    // its row lands at all (a paged row past its page, or not live, does
    // not).
    Store store[OUT];
    void* dst[OUT];
    long long dst_row[OUT];
    bool lands[OUT];
    // A late or streamed parameter's first vector, issued by `load<k>()`.
    const uint4* src[IN];
    // The vectors each parameter repeats every (a head's weight); else 0.
    int period[IN];
    __host__ __device__ static constexpr int dtype(int k) { return static_cast<int>((DT >> (2 * k)) & 3ull); }
    __host__ __device__ static constexpr int out_dtype(int k) { return static_cast<int>((OUT_DT >> (2 * k)) & 3ull); }
    __host__ __device__ static constexpr bool any_in_f32() {
        for (int k = 0; k < IN; ++k) {
            if (dtype(k) == kF32) return true;
        }
        return false;
    }
    __host__ __device__ static constexpr bool any_out_f32() {
        for (int k = 0; k < OUT; ++k) {
            if (out_dtype(k) == kF32) return true;
        }
        return false;
    }
    static constexpr bool kAnyInF32 = any_in_f32();
    static constexpr bool kAnyOutF32 = any_out_f32();

    // The vector of 8 each of this thread's slots holds (`ORDER`).
    unsigned at[VECS];
    uint4 in[IN][VECS];
    // An f32 plane's vector of 8 is two words; its last four elements here.
    uint4 hi[kAnyInF32 ? IN : 1][kAnyInF32 ? VECS : 1];
    uint4 out[OUT][VECS];
    uint4 out_hi[kAnyOutF32 ? OUT : 1][kAnyOutF32 ? VECS : 1];
    float ones[IN];

    // Every parameter's vectors are issued up front, before any body math,
    // but those `LATE` or `STREAM` sets.
    __device__ __forceinline__ RowSkeleton(const CutPlanes<IN, OUT>& cut, int of, int part,
                                           bool live, float* buf, float* shared)
        : width(cut.of.width),
          lane(static_cast<int>(threadIdx.x) % LANES),
          group(static_cast<int>(threadIdx.x) / LANES),
          vectors(cut.of.width / 8),
          live(live),
          buf(buf),
          row(shared + cut.of.table + (static_cast<int>(threadIdx.x) / LANES) * SHARED),
          tab(shared) {
        const Planes<IN, OUT>& planes = cut.of;
#pragma unroll
        for (int p = 0; p < VECS; ++p) at[p] = ORDER::vector(static_cast<unsigned>(lane + p * LANES));
#pragma unroll
        for (int k = 0; k < OUT; ++k) {
            store[k] = planes.store[k];
            if (store[k].to == 0) store[k].to = planes.width;
            lands[k] = true;
            // the window's first column lands at the plane row's start, or
            // the paged cache row this row's page and slot name
            RowStart start;
            if (store[k].page != nullptr) {
                const Store to = paged(cut.at, store[k]);
                const long long cell = live ? store_row(to, of, planes.out[k].row_stride) : -1;
                lands[k] = cell >= 0;
                start = {planes.out[k].base, (lands[k] ? cell : 0) + static_cast<long long>(part) * width};
            } else {
                start = plane_row(cut.at, planes.out[k], of, part, width, true,
                                  element_bytes(out_dtype(k)));
            }
            dst[k] = const_cast<void*>(start.base);
            dst_row[k] = start.first;
        }
        if (!live) return;
#pragma unroll
        for (int k = 0; k < IN; ++k) {
            const Plane& plane = planes.in[k];
            const RowStart start = plane_row(cut.at, plane, of, part, width,
                                             !((ONES >> k) & 1u), element_bytes(dtype(k)));
            const long long first = start.first;
            if ((ONES >> k) & 1u) {
                if (dtype(k) == kI32) {
                    ones[k] = static_cast<float>(static_cast<const int*>(start.base)[first]);
                } else if (dtype(k) == kF32) {
                    ones[k] = static_cast<const float*>(start.base)[first];
                } else {
                    ones[k] = to_f32(static_cast<const bf16*>(start.base)[first]);
                }
                continue;
            }
            src[k] = dtype(k) == kF32
                         ? reinterpret_cast<const uint4*>(static_cast<const float*>(start.base) + first)
                         : reinterpret_cast<const uint4*>(static_cast<const bf16*>(start.base) + first);
            // the vectors it repeats every (whole ones); else 0
            period[k] = plane.period / 8;
            if (!(((LATE | STREAM) >> k) & 1u)) issue(k);
        }
    }

    // Parameter `k`'s vector `p` from `src[k]`.
    __device__ __forceinline__ void issue_one(int k, int p) {
        const int slot = lane + p * LANES;
        if (slot >= vectors) return;
        const int i = static_cast<int>(at[p]);
        const int v = period[k] > 0 ? i % period[k] : i;
        if constexpr (kAnyInF32) {
            if (dtype(k) == kF32) {
                in[k][p] = src[k][2 * v];
                hi[k][p] = src[k][2 * v + 1];
                return;
            }
        }
        in[k][p] = src[k][v];
    }

    // Parameter `k`'s vectors from `src[k]`.
    __device__ __forceinline__ void issue(int k) {
#pragma unroll
        for (int p = 0; p < VECS; ++p) issue_one(k, p);
    }

    // The streamed parameters of `M` (a pass's reads) at vector `p`, where
    // the pass reaches it: a row too many planes wide for the registers
    // holds one vector of each at a time, read again by each pass.
    template <unsigned M>
    __device__ __forceinline__ void fetch(int p) {
        if constexpr ((M & STREAM) != 0u) {
            if (!live) return;
#pragma unroll
            for (int k = 0; k < IN; ++k)
                if (((M & STREAM) >> k) & 1u) issue_one(k, p);
        }
    }

    // A late parameter's vectors, issued where the body first wants them
    // near (the pass before the one that reads them); a parameter this
    // skeleton loaded up front is already held.
    template <int K>
    __device__ __forceinline__ void load() {
        if constexpr (((LATE >> K) & 1u) != 0u) {
            if (live) issue(K);
        }
    }

    __device__ __forceinline__ bool valid(int e) const { return lane + (e / 8) * LANES < vectors; }

    __device__ __forceinline__ unsigned col(int e) const {
        return at[e / 8] * 8u + static_cast<unsigned>(e % 8);
    }

    __device__ __forceinline__ float one(int k) const { return ones[k]; }

    // Whether slot `q` of this thread is one of the first `k` of its row: a
    // pair-packed turn's turned vectors.
    __device__ __forceinline__ bool turned(int q, unsigned k) const {
        return static_cast<unsigned>(lane + q * LANES) < k;
    }

    __device__ __forceinline__ float ld(int k, int e) const {
        if constexpr (kAnyInF32) {
            if (dtype(k) == kF32) {
                const uint4& word = e % 8 < 4 ? in[k][e / 8] : hi[k][e / 8];
                return reinterpret_cast<const float*>(&word)[e % 4];
            }
        }
        return to_f32(reinterpret_cast<const bf16*>(&in[k][e / 8])[e % 8]);
    }

    // `v` as result `k` holds it: rounded to the plane's bf16, which is
    // what a later read of the result sees, read back from the stored bits.
    __device__ __forceinline__ float st(int k, int e, float v) {
        if constexpr (kAnyOutF32) {
            if (out_dtype(k) == kF32) {
                uint4& word = e % 8 < 4 ? out[k][e / 8] : out_hi[k][e / 8];
                reinterpret_cast<float*>(&word)[e % 4] = v;
                return v;
            }
        }
        const bf16 stored = from_f32<bf16>(v);
        reinterpret_cast<bf16*>(&out[k][e / 8])[e % 8] = stored;
        return __uint_as_float(static_cast<u32>(__builtin_bit_cast(u16, stored)) << 16);
    }

    // `v` rounded to bf16 and back: a value the program a body came from
    // stores between two ops, read on as it stored it.
    __device__ __forceinline__ float round_bf16(float v) const { return to_f32(from_f32<bf16>(v)); }

    // An angle's sine and cosine, f32 to within an ulp or two over every
    // angle a position reaches (ocml's `sinf` and `cosf`). kernels-cuda
    // turns through `__sincosf`; AMD's hardware sine takes revolutions and
    // only a few hundred of them, short of a long prompt's angles, so HIP's
    // skeleton turns through the precise pair instead.
    __device__ __forceinline__ float sin(float v) const { return ::sinf(v); }
    __device__ __forceinline__ float cos(float v) const { return ::cosf(v); }

    // Partials combined over runs of S threads, in place, the total to each
    // of them: a butterfly over a wavefront's lanes, and past a wavefront
    // the wavefronts' totals in the butterfly's order too (wavefront `i` and
    // `i ^ off`), each thread folding its run's from LDS in the same order,
    // so every thread of a run holds the same bits.
    template <int S, bool MAX, int K>
    __device__ __forceinline__ void reduce_runs(float (&a)[K]) {
        static_assert((S & (S - 1)) == 0 && S <= BLOCK, "a run is a power of two of a block's threads");
        auto join = [](float x, float y) { return MAX ? fmaxf(x, y) : x + y; };
        constexpr int kLanes = S < kWave ? S : kWave;
#pragma unroll
        for (int p = 0; p < K; ++p)
#pragma unroll
            for (int off = kLanes / 2; off > 0; off >>= 1) a[p] = join(a[p], __shfl_xor(a[p], off, kWave));
        if constexpr (S > kWave) {
            constexpr int kSpan = S / kWave;
            const int wave = static_cast<int>(threadIdx.x) / kWave;
            if (static_cast<int>(threadIdx.x) % kWave == 0) {
#pragma unroll
                for (int p = 0; p < K; ++p) buf[p * kWaves + wave] = a[p];
            }
            __syncthreads();
            const int first = wave / kSpan * kSpan;
#pragma unroll
            for (int p = 0; p < K; ++p) {
                float t[kSpan];
#pragma unroll
                for (int w = 0; w < kSpan; ++w) t[w] = buf[p * kWaves + first + w];
#pragma unroll
                for (int off = kSpan / 2; off > 0; off >>= 1)
#pragma unroll
                    for (int i = 0; i < off; ++i) t[i] = join(t[i], t[i + off]);
                a[p] = t[0];
            }
            __syncthreads();
        }
    }

    // `K` sums over the row at once, in place, a batch of up to kBatch
    // through one pass of the block's barriers: a blend's candidates' square
    // sums and dots.
    template <int K>
    __device__ __forceinline__ void reduce_sums(float (&a)[K]) {
#pragma unroll
        for (int at0 = 0; at0 < K; at0 += kBatch) {
            constexpr int kMost = K < kBatch ? K : kBatch;
            float batch[kMost];
#pragma unroll
            for (int j = 0; j < kMost; ++j) batch[j] = at0 + j < K ? a[at0 + j] : 0.f;
            reduce_runs<LANES, false>(batch);
#pragma unroll
            for (int j = 0; j < kMost; ++j)
                if (at0 + j < K) a[at0 + j] = batch[j];
        }
    }

    __device__ __forceinline__ float reduce_sum(float local) {
        float a[1] = {local};
        reduce_runs<LANES, false>(a);
        return a[0];
    }

    __device__ __forceinline__ float reduce_max(float local) {
        float a[1] = {local};
        reduce_runs<LANES, true>(a);
        return a[0];
    }

    // Each vector's partial combined over its head of S vectors, in place:
    // a head's lanes sit side by side (S divides LANES).
    template <int S, bool MAX>
    __device__ __forceinline__ void reduce_heads(float (&a)[VECS]) {
        static_assert((S & (S - 1)) == 0 && S <= LANES && LANES % S == 0,
                      "a head is a power-of-two run of a row's lanes");
        reduce_runs<S, MAX>(a);
    }

    template <int S>
    __device__ __forceinline__ void reduce_sum_heads(float (&a)[VECS]) {
        reduce_heads<S, false>(a);
    }

    template <int S>
    __device__ __forceinline__ void reduce_max_heads(float (&a)[VECS]) {
        reduce_heads<S, true>(a);
    }

    // A gather within the row: each element shared at its column, the row
    // complete for every thread (`sync`), then any column read back.
    __device__ __forceinline__ void share(int e, float v) { row[col(e)] = v; }

    // A row within a wavefront shares its row with that wavefront's lanes
    // alone.
    __device__ __forceinline__ void sync() {
        if constexpr (LANES <= kWave) {
            wave_sync();
        } else {
            __syncthreads();
        }
    }

    // The block's table complete for every thread.
    __device__ __forceinline__ void sync_block() { __syncthreads(); }

    // The block's table complete for every thread by the first read of it,
    // which follows a row's share (`sync()`): that share meets the whole
    // block where a row is more than a wavefront's lanes; a wavefront's row
    // meets its wavefront alone, so the table takes a barrier of its own.
    __device__ __forceinline__ void sync_table() {
        if constexpr (LANES <= kWave) __syncthreads();
    }

    __device__ __forceinline__ float peer(unsigned c) const { return row[c < SHARED ? c : 0u]; }

    // What a column alone computes, tabled once a block: the body writes
    // entry `c` of its table (each thread its own entries, `f.sync_block()`
    // after) and every row reads it back.
    __device__ __forceinline__ float* table() const { return tab; }

    __device__ __forceinline__ unsigned thread() const { return threadIdx.x; }

    // Result `K`'s row to memory: a body flushes a result once its last
    // element is written, so the store overlaps whatever follows.
    template <int K>
    __device__ __forceinline__ void flush() {
        if (!live || !lands[K]) return;
#pragma unroll
        for (int p = 0; p < VECS; ++p) {
            const int slot = lane + p * LANES;
            // the column the window lands the vector at: a head's of every
            // stride
            const long long landed = slot < vectors ? store_at(store[K], at[p] * 8ll, store[K].to) : -1;
            if (landed >= 0) {
                if constexpr (out_dtype(K) == kF32) {
                    float* base = static_cast<float*>(dst[K]) + dst_row[K] + landed;
                    *reinterpret_cast<uint4*>(base) = out[K][p];
                    *reinterpret_cast<uint4*>(base + 4) = out_hi[K][p];
                } else {
                    store8(dst[K], dst_row[K] + landed, out[K][p], store[K]);
                }
            }
        }
    }
};

// A row skeleton of LANES threads a row: `body(f)` computes the row in hooks
// over `f`, its own fields (a norm's eps) passed by value. The rows past a
// staged window's live count are left as they are. A body that tables its
// columns' values is fired with `planes.table` floats of dynamic shared
// memory, and one that shares its row BLOCK * VECS * 8 floats more.
template <class Body, int BLOCK, int LANES, int VECS, int IN, int OUT, unsigned ONES,
          unsigned long long DT, bool READ_ONLY, unsigned LATE,
          unsigned STREAM, unsigned long long OUT_DT>
__device__ __forceinline__ void row_skeleton_rows(Live live, const CutPlanes<IN, OUT> cut,
    const Body body)
{
    const Planes<IN, OUT>& planes = cut.of;
    constexpr int ROWS = BLOCK / LANES;
    // The window's rows are the planes' rows; the skeleton's are their parts.
    const int live_rows = static_cast<int>(live.rows(planes.rows, planes.parts));
    const int first = static_cast<int>(blockIdx.x) * ROWS;
    if (first >= live_rows) return;
    const int row = first + static_cast<int>(threadIdx.x) / LANES;
    // the planes' row and the part of it
    int of = row;
    int part = 0;
    if (planes.parts > 1) {
        of = row / planes.parts;
        part = row - of * planes.parts;
    }

    __shared__ float buf[(VECS > kBatch ? VECS : kBatch) * (BLOCK / kWave) + 1];
    extern __shared__ float shared[];
    RowSkeleton<BLOCK, LANES, VECS, IN, OUT, ONES, DT, READ_ONLY, LATE,
                typename OrderOf<Body>::type, STREAM, OUT_DT>
        f(cut, of, part, row < live_rows, buf, shared);
    body(f);
}

template <class Body, int BLOCK, int LANES, int VECS, int IN, int OUT, unsigned ONES = 0u,
          unsigned long long DT = 0ull, bool READ_ONLY = false, unsigned LATE = 0u,
          unsigned STREAM = 0u, unsigned long long OUT_DT = 0ull>
__global__ void __launch_bounds__(BLOCK) row_skeleton(
    const Planes<IN, OUT> planes,
    const Body body,
    FireWindow win)
{
    windowed<&row_skeleton_rows<Body, BLOCK, LANES, VECS, IN, OUT, ONES, DT, READ_ONLY, LATE,
                                STREAM, OUT_DT>>(
        win, SkeletonPlanes<IN, OUT>{planes}, whole(body));
}

// Universal Loop Floor skeleton for pointwise regions of arbitrary width
// (width > MAX_WIDTH or width % 8 != 0 scalar tails), supporting bf16/f32
// inputs and outputs and safe in-place aliasing.
template <int BLOCK, int IN, int OUT, unsigned ONES, unsigned long long DT, bool READ_ONLY,
          unsigned long long OUT_DT = 0ull>
struct LoopSkeleton {
    static constexpr int PER = 1;
    static constexpr int THREADS = BLOCK;
    static constexpr int N = 1;

    int width;
    int col_idx;
    Store store[OUT];
    void* dst[OUT];
    long long dst_row[OUT];
    bool lands[OUT];
    float in_val[IN];
    float out_val[OUT];
    bf16 out_bf16[OUT];

    __host__ __device__ static constexpr int dtype(int k) { return static_cast<int>((DT >> (2 * k)) & 3ull); }
    __host__ __device__ static constexpr int out_dtype(int k) { return static_cast<int>((OUT_DT >> (2 * k)) & 3ull); }

    __device__ __forceinline__ LoopSkeleton(const CutPlanes<IN, OUT>& cut, int of, int part, int col)
        : width(cut.of.width), col_idx(col) {
        const Planes<IN, OUT>& planes = cut.of;
#pragma unroll
        for (int k = 0; k < OUT; ++k) {
            store[k] = planes.store[k];
            if (store[k].to == 0) store[k].to = planes.width;
            lands[k] = true;
            // the window's first column lands at the plane row's start, or
            // the paged cache row this row's page and slot name
            RowStart start;
            if (store[k].page != nullptr) {
                const Store to = paged(cut.at, store[k]);
                const long long cell = store_row(to, of, planes.out[k].row_stride);
                lands[k] = cell >= 0;
                start = {planes.out[k].base, (lands[k] ? cell : 0) + static_cast<long long>(part) * width};
            } else {
                start = plane_row(cut.at, planes.out[k], of, part, width, true,
                                  element_bytes(out_dtype(k)));
            }
            dst[k] = const_cast<void*>(start.base);
            dst_row[k] = start.first;
        }
#pragma unroll
        for (int k = 0; k < IN; ++k) {
            const Plane& plane = planes.in[k];
            const bool is_one = ((ONES >> k) & 1u) != 0u;
            const RowStart start = plane_row(cut.at, plane, of, part, width, !is_one,
                                             element_bytes(dtype(k)));
            const long long base_idx = start.first;
            const long long elem_idx = is_one
                ? base_idx
                : base_idx + (plane.period > 0 ? (col % plane.period) : col);
            if (dtype(k) == kI32) {
                in_val[k] = static_cast<float>(static_cast<const int*>(start.base)[elem_idx]);
            } else if (dtype(k) == kF32) {
                in_val[k] = static_cast<const float*>(start.base)[elem_idx];
            } else {
                in_val[k] = to_f32(static_cast<const bf16*>(start.base)[elem_idx]);
            }
        }
    }

    template <unsigned M>
    __device__ __forceinline__ void fetch(int) {}

    template <int K>
    __device__ __forceinline__ void load() {}

    __device__ __forceinline__ bool valid(int) const { return true; }
    __device__ __forceinline__ unsigned col(int) const { return static_cast<unsigned>(col_idx); }
    __device__ __forceinline__ float one(int k) const { return in_val[k]; }
    __device__ __forceinline__ float ld(int k, int) const { return in_val[k]; }

    __device__ __forceinline__ float st(int k, int, float v) {
        if (out_dtype(k) == kF32) {
            out_val[k] = v;
            return v;
        }
        const bf16 b = from_f32<bf16>(v);
        out_bf16[k] = b;
        return to_f32(b);
    }

    __device__ __forceinline__ float round_bf16(float v) const { return to_f32(from_f32<bf16>(v)); }
    __device__ __forceinline__ float sin(float v) const { return ::sinf(v); }
    __device__ __forceinline__ float cos(float v) const { return ::cosf(v); }

    template <int K>
    __device__ __forceinline__ void flush() {
        if (!lands[K]) return;
        const long long landed = store_at(store[K], col_idx, store[K].to);
        if (landed >= 0) {
            if constexpr (out_dtype(K) == kF32) {
                static_cast<float*>(dst[K])[dst_row[K] + landed] = out_val[K];
            } else {
                store1(dst[K], dst_row[K] + landed, out_bf16[K], store[K]);
            }
        }
    }
};

template <class Body, int BLOCK, int IN, int OUT, unsigned ONES,
          unsigned long long DT, bool READ_ONLY,
          unsigned long long OUT_DT>
__device__ __forceinline__ void universal_row_skeleton_rows(Live live, const CutPlanes<IN, OUT> cut,
    const Body body)
{
    const Planes<IN, OUT>& planes = cut.of;
    const long long live_rows = live.rows(planes.rows, planes.parts);
    const long long width = planes.width;
    const long long total = live_rows * width;
    const long long stride = static_cast<long long>(gridDim.x) * BLOCK;
    for (long long idx = static_cast<long long>(blockIdx.x) * BLOCK + threadIdx.x;
         idx < total; idx += stride) {
        const int row = static_cast<int>(idx / width);
        const int col = static_cast<int>(idx - static_cast<long long>(row) * width);
        int of = row;
        int part = 0;
        if (planes.parts > 1) {
            of = row / planes.parts;
            part = row - of * planes.parts;
        }
            LoopSkeleton<BLOCK, IN, OUT, ONES, DT, READ_ONLY, OUT_DT> f(cut, of, part, col);
        body(f);
    }
}

template <class Body, int BLOCK, int IN, int OUT, unsigned ONES = 0u,
          unsigned long long DT = 0ull, bool READ_ONLY = false,
          unsigned long long OUT_DT = 0ull>
__global__ void __launch_bounds__(BLOCK) universal_row_skeleton(
    const Planes<IN, OUT> planes,
    const Body body,
    FireWindow win)
{
    windowed<&universal_row_skeleton_rows<Body, BLOCK, IN, OUT, ONES, DT, READ_ONLY, OUT_DT>>(
        win, SkeletonPlanes<IN, OUT>{planes}, whole(body));
}

}  // namespace pie::elemwise
