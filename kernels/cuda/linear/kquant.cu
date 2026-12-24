#include "prim/device.cuh"

namespace pie::linear {

constexpr int kSuperBlock = 256;

constexpr int kQ2KBytes = 84;

constexpr int kQ3KBytes = 110;

constexpr int kQ4KBytes = 144;

constexpr int kQ5KBytes = 176;

constexpr int kQ6KBytes = 210;

__device__ __forceinline__ float gguf_f16(const u8* at) {
    const u32 bits = static_cast<u32>(at[0]) | (static_cast<u32>(at[1]) << 8);
    return f16_to_f32(f16{static_cast<u16>(bits)});
}

__device__ __forceinline__ void q4k_scale_min(
    int sub, const u8* __restrict__ s, int& scale, int& min_) {
    if (sub < 4) {
        scale = s[sub] & 63;
        min_ = s[sub + 4] & 63;
    } else {
        scale = (s[sub + 4] & 0x0F) | ((s[sub - 4] >> 6) << 4);
        min_ = (s[sub + 4] >> 4) | ((s[sub] >> 6) << 4);
    }
}

__device__ __forceinline__ int q3k_scale(int sub, const u8* __restrict__ s) {
    const int group = sub >> 2;
    const int j = sub & 3;
    const u8 src = s[(((group & 1) != 0) ? 4 : 0) + j];
    const u32 low = (group < 2) ? static_cast<u32>(src & 0x0F)
                                : static_cast<u32>(src >> 4);
    const u32 top = (static_cast<u32>(s[8 + j]) >> (2 * group)) & 3u;
    return static_cast<int>(low | (top << 4));
}

template <class T, int kRowsT>
__global__ void matmul_q2k(
    const T* __restrict__ act,
    const u8* __restrict__ w,
    T* __restrict__ out,
    int n,
    int k,
    const u32* __restrict__ win) {
    constexpr int kRows = kRowsT;
    const int token = blockIdx.x;
    if (win != nullptr && token >= static_cast<int>(win[0])) return;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row0 = (blockIdx.y * (blockDim.x >> 5) + warp_in_block) * kRows;
    if (row0 >= n) return;

    const int blocks_per_row = k / kSuperBlock;
    const long long row_bytes =
        static_cast<long long>(blocks_per_row) * kQ2KBytes;
    const T* x = act + static_cast<long long>(token) * k;

    int row_of[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) row_of[r] = min(row0 + r, n - 1);

    float acc[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) acc[r] = 0.f;

    for (int g = lane_id; g < blocks_per_row; g += 32) {
        const T* xg = x + static_cast<long long>(g) * kSuperBlock;

        const u8* blk[kRows];
        float d[kRows];
        float dmin[kRows];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            blk[r] = w + static_cast<long long>(row_of[r]) * row_bytes
                     + static_cast<long long>(g) * kQ2KBytes;
            d[r] = gguf_f16(blk[r] + 80);
            dmin[r] = gguf_f16(blk[r] + 82);
        }

        for (int b = 0; b < 16; ++b) {
            const int shift = 2 * ((b >> 1) & 3);
            const int at = 16 + (b >> 3) * 32 + (b & 1) * 16;

            float part[kRows];
#pragma unroll
            for (int r = 0; r < kRows; ++r) part[r] = 0.f;
            float xsum = 0.f;

            for (int l = 0; l < 16; ++l) {
                const float xv = Elem<T>::to_f32(xg[b * 16 + l]);
                xsum += xv;
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    const float q = static_cast<float>(
                        (blk[r][at + l] >> shift) & 3);
                    part[r] = fmaf(q, xv, part[r]);
                }
            }
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const u8 packed = blk[r][b];
                const float sc = static_cast<float>(packed & 0x0F);
                const float m = static_cast<float>(packed >> 4);
                acc[r] = fmaf(d[r] * sc, part[r], acc[r]);
                acc[r] = fmaf(-(dmin[r] * m), xsum, acc[r]);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int r = 0; r < kRows; ++r)
            acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], off);
    }
    if (lane_id == 0) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const int row = row0 + r;
            if (row < n)
                out[static_cast<long long>(token) * n + row] =
                    Elem<T>::from_f32(acc[r]);
        }
    }
}

template <class T, int kRowsT>
__global__ void matmul_q3k(
    const T* __restrict__ act,
    const u8* __restrict__ w,
    T* __restrict__ out,
    int n,
    int k,
    const u32* __restrict__ win) {
    constexpr int kRows = kRowsT;
    const int token = blockIdx.x;
    if (win != nullptr && token >= static_cast<int>(win[0])) return;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row0 = (blockIdx.y * (blockDim.x >> 5) + warp_in_block) * kRows;
    if (row0 >= n) return;

    const int blocks_per_row = k / kSuperBlock;
    const long long row_bytes =
        static_cast<long long>(blocks_per_row) * kQ3KBytes;
    const T* x = act + static_cast<long long>(token) * k;

    int row_of[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) row_of[r] = min(row0 + r, n - 1);

    float acc[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) acc[r] = 0.f;

    for (int g = lane_id; g < blocks_per_row; g += 32) {
        const T* xg = x + static_cast<long long>(g) * kSuperBlock;

        const u8* blk[kRows];
        float d[kRows];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            blk[r] = w + static_cast<long long>(row_of[r]) * row_bytes
                     + static_cast<long long>(g) * kQ3KBytes;
            d[r] = gguf_f16(blk[r] + 108);
        }

        for (int b = 0; b < 16; ++b) {
            const int step = (b >> 1) & 3;
            const int shift = 2 * step;
            const u32 selector = 1u << ((b >> 3) * 4 + step);
            const int at = 32 + (b >> 3) * 32 + (b & 1) * 16;
            const int mask_at = (b & 1) * 16;

            float part[kRows];
#pragma unroll
            for (int r = 0; r < kRows; ++r) part[r] = 0.f;

            for (int l = 0; l < 16; ++l) {
                const float xv = Elem<T>::to_f32(xg[b * 16 + l]);
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    const int code = (blk[r][at + l] >> shift) & 3;
                    const u32 keep =
                        static_cast<u32>(blk[r][mask_at + l]) & selector;
                    const int borrow = (keep != 0u) ? 0 : 4;
                    part[r] = fmaf(
                        static_cast<float>(code - borrow), xv, part[r]);
                }
            }
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const float sc =
                    static_cast<float>(q3k_scale(b, blk[r] + 96) - 32);
                acc[r] = fmaf(d[r] * sc, part[r], acc[r]);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int r = 0; r < kRows; ++r)
            acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], off);
    }
    if (lane_id == 0) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const int row = row0 + r;
            if (row < n)
                out[static_cast<long long>(token) * n + row] =
                    Elem<T>::from_f32(acc[r]);
        }
    }
}

template <class T, int kRowsT>
__global__ void matmul_q4k(
    const T* __restrict__ act,
    const u8* __restrict__ w,
    T* __restrict__ out,
    int n,
    int k,
    const u32* __restrict__ win) {
    constexpr int kRows = kRowsT;
    const int token = blockIdx.x;

    if (win != nullptr && token >= static_cast<int>(win[0])) return;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row0 = (blockIdx.y * (blockDim.x >> 5) + warp_in_block) * kRows;
    if (row0 >= n) return;

    const int blocks_per_row = k / kSuperBlock;
    const long long row_bytes =
        static_cast<long long>(blocks_per_row) * kQ4KBytes;
    const T* x = act + static_cast<long long>(token) * k;

    int row_of[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) row_of[r] = min(row0 + r, n - 1);

    float acc[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) acc[r] = 0.f;

    for (int g = lane_id; g < blocks_per_row; g += 32) {
        const T* xg = x + static_cast<long long>(g) * kSuperBlock;

        const u8* blk[kRows];
        float d[kRows];
        float dmin[kRows];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            blk[r] = w + static_cast<long long>(row_of[r]) * row_bytes
                     + static_cast<long long>(g) * kQ4KBytes;
            d[r] = gguf_f16(blk[r]);
            dmin[r] = gguf_f16(blk[r] + 2);
        }

        for (int b = 0; b < 8; ++b) {
            const int pair = b >> 1;
            const bool high = (b & 1) != 0;

            float part[kRows];
#pragma unroll
            for (int r = 0; r < kRows; ++r) part[r] = 0.f;
            float xsum = 0.f;

            for (int i = 0; i < 32; ++i) {
                const float xv = Elem<T>::to_f32(xg[b * 32 + i]);
                xsum += xv;
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    const u8 byte = blk[r][16 + pair * 32 + i];
                    const float q = static_cast<float>(
                        high ? (byte >> 4) : (byte & 0x0F));
                    part[r] = fmaf(q, xv, part[r]);
                }
            }
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                int scale;
                int min_;
                q4k_scale_min(b, blk[r] + 4, scale, min_);
                acc[r] = fmaf(d[r] * static_cast<float>(scale), part[r], acc[r]);
                acc[r] = fmaf(
                    -(dmin[r] * static_cast<float>(min_)), xsum, acc[r]);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int r = 0; r < kRows; ++r)
            acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], off);
    }
    if (lane_id == 0) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const int row = row0 + r;
            if (row < n)
                out[static_cast<long long>(token) * n + row] =
                    Elem<T>::from_f32(acc[r]);
        }
    }
}

template <class T, int kRowsT>
__global__ void matmul_q5k(
    const T* __restrict__ act,
    const u8* __restrict__ w,
    T* __restrict__ out,
    int n,
    int k,
    const u32* __restrict__ win) {
    constexpr int kRows = kRowsT;
    const int token = blockIdx.x;
    if (win != nullptr && token >= static_cast<int>(win[0])) return;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row0 = (blockIdx.y * (blockDim.x >> 5) + warp_in_block) * kRows;
    if (row0 >= n) return;

    const int blocks_per_row = k / kSuperBlock;
    const long long row_bytes =
        static_cast<long long>(blocks_per_row) * kQ5KBytes;
    const T* x = act + static_cast<long long>(token) * k;

    int row_of[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) row_of[r] = min(row0 + r, n - 1);

    float acc[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) acc[r] = 0.f;

    for (int g = lane_id; g < blocks_per_row; g += 32) {
        const T* xg = x + static_cast<long long>(g) * kSuperBlock;

        const u8* blk[kRows];
        float d[kRows];
        float dmin[kRows];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            blk[r] = w + static_cast<long long>(row_of[r]) * row_bytes
                     + static_cast<long long>(g) * kQ5KBytes;
            d[r] = gguf_f16(blk[r]);
            dmin[r] = gguf_f16(blk[r] + 2);
        }

        for (int b = 0; b < 8; ++b) {
            const int pair = b >> 1;
            const bool high = (b & 1) != 0;

            float part[kRows];
#pragma unroll
            for (int r = 0; r < kRows; ++r) part[r] = 0.f;
            float xsum = 0.f;

            for (int i = 0; i < 32; ++i) {
                const float xv = Elem<T>::to_f32(xg[b * 32 + i]);
                xsum += xv;
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    const u8 byte = blk[r][48 + pair * 32 + i];
                    const u32 low = high ? static_cast<u32>(byte >> 4)
                                         : static_cast<u32>(byte & 0x0F);
                    const u32 fifth =
                        (static_cast<u32>(blk[r][16 + i]) >> b) & 1u;
                    const float q = static_cast<float>(low | (fifth << 4));
                    part[r] = fmaf(q, xv, part[r]);
                }
            }
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                int scale;
                int min_;
                q4k_scale_min(b, blk[r] + 4, scale, min_);
                acc[r] = fmaf(d[r] * static_cast<float>(scale), part[r], acc[r]);
                acc[r] = fmaf(
                    -(dmin[r] * static_cast<float>(min_)), xsum, acc[r]);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int r = 0; r < kRows; ++r)
            acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], off);
    }
    if (lane_id == 0) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const int row = row0 + r;
            if (row < n)
                out[static_cast<long long>(token) * n + row] =
                    Elem<T>::from_f32(acc[r]);
        }
    }
}

template <class T, int kRowsT>
__global__ void matmul_q6k(
    const T* __restrict__ act,
    const u8* __restrict__ w,
    T* __restrict__ out,
    int n,
    int k,
    const u32* __restrict__ win) {
    constexpr int kRows = kRowsT;
    const int token = blockIdx.x;
    if (win != nullptr && token >= static_cast<int>(win[0])) return;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row0 = (blockIdx.y * (blockDim.x >> 5) + warp_in_block) * kRows;
    if (row0 >= n) return;

    const int blocks_per_row = k / kSuperBlock;
    const long long row_bytes =
        static_cast<long long>(blocks_per_row) * kQ6KBytes;
    const T* x = act + static_cast<long long>(token) * k;

    int row_of[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) row_of[r] = min(row0 + r, n - 1);

    float acc[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) acc[r] = 0.f;

    for (int g = lane_id; g < blocks_per_row; g += 32) {
        const T* xg = x + static_cast<long long>(g) * kSuperBlock;

        const u8* blk[kRows];
        float d[kRows];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            blk[r] = w + static_cast<long long>(row_of[r]) * row_bytes
                     + static_cast<long long>(g) * kQ6KBytes;
            d[r] = gguf_f16(blk[r] + 208);
        }

        for (int half = 0; half < 2; ++half) {
            for (int quarter = 0; quarter < 4; ++quarter) {

                for (int sub = 0; sub < 2; ++sub) {
                    float part[kRows];
#pragma unroll
                    for (int r = 0; r < kRows; ++r) part[r] = 0.f;

                    for (int t = 0; t < 16; ++t) {
                        const int i = sub * 16 + t;
                        const float xv = Elem<T>::to_f32(
                            xg[half * 128 + quarter * 32 + i]);
#pragma unroll
                        for (int r = 0; r < kRows; ++r) {
                            const u8* ql = blk[r] + half * 64;
                            const u8* qh = blk[r] + 128 + half * 32;
                            const u8 byte = ql[i + 32 * (quarter & 1)];
                            const u32 low = (quarter < 2)
                                ? static_cast<u32>(byte & 0x0F)
                                : static_cast<u32>(byte >> 4);
                            const u32 top =
                                (static_cast<u32>(qh[i]) >> (2 * quarter)) & 3u;
                            const float q = static_cast<float>(
                                static_cast<int>(low | (top << 4)) - 32);
                            part[r] = fmaf(q, xv, part[r]);
                        }
                    }
#pragma unroll
                    for (int r = 0; r < kRows; ++r) {
                        const float sc = static_cast<float>(static_cast<i8>(
                            blk[r][192 + half * 8 + sub + 2 * quarter]));
                        acc[r] = fmaf(d[r] * sc, part[r], acc[r]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int r = 0; r < kRows; ++r)
            acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], off);
    }
    if (lane_id == 0) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const int row = row0 + r;
            if (row < n)
                out[static_cast<long long>(token) * n + row] =
                    Elem<T>::from_f32(acc[r]);
        }
    }
}


constexpr int kPtq1Block = 128;

constexpr int kPtq1Bytes = 28;

// Trit `n` of a PTQ1_0 byte: `((byte * 3^n) mod 256) * 3 >> 8`, 0, 1 or 2.
template <int kN>
__device__ __forceinline__ float ptq1_trit(u32 byte) {
    constexpr u32 kPow = kN == 0 ? 1u : kN == 1 ? 3u : kN == 2 ? 9u : kN == 3 ? 27u : 81u;
    const u32 q = (byte * kPow) & 0xFFu;
    return static_cast<float>(static_cast<int>((q * 3u) >> 8) - 1);
}

// The trits of a `kC`-byte chunk at `qs` beside the activations `x` it
// weighs: byte `m`'s trit `n` weighs element `n * kC + m`.
template <class T, int kRows, int kC, int kTrits>
__device__ __forceinline__ void ptq1_chunk(
    const T* __restrict__ x, const u8* const (&qs)[kRows], float (&part)[kRows]) {
#pragma unroll
    for (int m = 0; m < kC; ++m) {
        u32 byte[kRows];
#pragma unroll
        for (int r = 0; r < kRows; ++r) byte[r] = qs[r][m];
#pragma unroll
        for (int n = 0; n < kTrits; ++n) {
            const float xv = Elem<T>::to_f32(x[n * kC + m]);
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                float t;
                switch (n) {
                    case 0: t = ptq1_trit<0>(byte[r]); break;
                    case 1: t = ptq1_trit<1>(byte[r]); break;
                    case 2: t = ptq1_trit<2>(byte[r]); break;
                    case 3: t = ptq1_trit<3>(byte[r]); break;
                    default: t = ptq1_trit<4>(byte[r]); break;
                }
                part[r] = fmaf(t, xv, part[r]);
            }
        }
    }
}

// A PTQ1_0 (`g128_t3_f16_n`) bank's product, decoded in the dot: each
// 28-byte block is `qs[24]` (a 16-byte chunk of five trits a byte for
// elements 0..79, then an 8-byte one for 80..119), `qh[2]` (four trits a
// byte for 120..127) and its fp16 scale `d`; a weight is `(trit - 1) * d`.
template <class T, int kRowsT>
__global__ void matmul_ptq1_0(
    const T* __restrict__ act,
    const u8* __restrict__ w,
    T* __restrict__ out,
    int n,
    int k,
    const u32* __restrict__ win) {
    constexpr int kRows = kRowsT;
    const int token = blockIdx.x;
    if (win != nullptr && token >= static_cast<int>(win[0])) return;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int row0 = (blockIdx.y * (blockDim.x >> 5) + warp_in_block) * kRows;
    if (row0 >= n) return;

    const int blocks_per_row = k / kPtq1Block;
    const long long row_bytes =
        static_cast<long long>(blocks_per_row) * kPtq1Bytes;
    const T* x = act + static_cast<long long>(token) * k;

    int row_of[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) row_of[r] = min(row0 + r, n - 1);

    float acc[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) acc[r] = 0.f;

    for (int g = lane_id; g < blocks_per_row; g += 32) {
        const T* xg = x + static_cast<long long>(g) * kPtq1Block;
        const u8* blk[kRows];
        const u8* mid[kRows];
        const u8* tail[kRows];
        float part[kRows];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            blk[r] = w + static_cast<long long>(row_of[r]) * row_bytes
                     + static_cast<long long>(g) * kPtq1Bytes;
            mid[r] = blk[r] + 16;
            tail[r] = blk[r] + 24;
            part[r] = 0.f;
        }
        ptq1_chunk<T, kRows, 16, 5>(xg, blk, part);
        ptq1_chunk<T, kRows, 8, 5>(xg + 80, mid, part);
        ptq1_chunk<T, kRows, 2, 4>(xg + 120, tail, part);
#pragma unroll
        for (int r = 0; r < kRows; ++r) acc[r] = fmaf(gguf_f16(blk[r] + 26), part[r], acc[r]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int r = 0; r < kRows; ++r)
            acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], off);
    }
    if (lane_id == 0) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const int row = row0 + r;
            if (row < n)
                out[static_cast<long long>(token) * n + row] =
                    Elem<T>::from_f32(acc[r]);
        }
    }
}

// A PTQ1_0 bank decoded whole to two bf16 tiles stacked by row, a
// 128-thread block a ternary block: rows `[0, n)` each weight's leading bf16
// (`hi`), rows `[n, 2n)` the rest of its fp16 scale (`lo`, exact: an fp16
// keeps three bits a bf16 drops), so a product over both, summed in f32,
// weighs each element `trit * d` as the decode-in-dot does.
__global__ void decode_ptq1_0(const u8* __restrict__ w, bf16* __restrict__ out) {
    const long long b = blockIdx.x;
    const int e = threadIdx.x;
    const u8* blk = w + b * kPtq1Bytes;
    int byte_at, slot;
    if (e < 80) {
        byte_at = e % 16;
        slot = e / 16;
    } else if (e < 120) {
        byte_at = 16 + (e - 80) % 8;
        slot = (e - 80) / 8;
    } else {
        byte_at = 24 + (e - 120) % 2;
        slot = (e - 120) / 2;
    }
    const u32 pow3[5] = {1u, 3u, 9u, 27u, 81u};
    const u32 q = (static_cast<u32>(blk[byte_at]) * pow3[slot]) & 0xFFu;
    const float trit = static_cast<float>(static_cast<int>((q * 3u) >> 8) - 1);
    const float weight = trit * gguf_f16(blk + 26);
    const bf16 hi = Elem<bf16>::from_f32(weight);
    const long long at = b * kPtq1Block + e;
    const long long half = static_cast<long long>(gridDim.x) * kPtq1Block;
    out[at] = hi;
    out[half + at] = Elem<bf16>::from_f32(weight - Elem<bf16>::to_f32(hi));
}

// A prompt row's product off the stacked tiles' f32 one (`o`, `2n` wide):
// its `hi` and `lo` halves summed, landing bf16.
__global__ void fold_ptq1_0(const float* __restrict__ o, bf16* __restrict__ y, int n,
                            const u32* __restrict__ win) {
    const int row = blockIdx.x;
    if (win != nullptr && row >= static_cast<int>(win[0])) return;
    const float* at = o + static_cast<long long>(row) * 2 * n;
    bf16* out = y + static_cast<long long>(row) * n;
    for (int c = threadIdx.x; c < n; c += blockDim.x) out[c] = Elem<bf16>::from_f32(at[c] + at[n + c]);
}

}
