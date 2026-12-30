#include "prim/affine.slang"
#include "prim/bf16.slang"
#include "prim/flat.slang"
#include "prim/params.slang"
#include "prim/slot16.slang"

// y = dequant(w) x over a few activation rows, the decode-batch shape, from
// an affine bank. A workgroup is four 32-lane strips; a strip lands two
// output columns for `PIE_VROWS` activation rows, its lanes walking the
// contraction in chunks of `PIE_CHUNK_WORDS` code words and folding through
// workgroup memory. More rows a workgroup re-read the bank fewer times and
// hold more registers. SPIR-V lands a value a 16-bit slot; WGSL lands the
// strip's two columns as one word, and takes `PIE_HALVES` at an odd width,
// whose rows start or end mid-word: the landing read flat, a word of it (two
// values, of one row or of two) an invocation, so no two write one word; a
// value outside the window's rows is kept as it was.

#define PIE_LANES 32u
#define PIE_SLICES 4u
#define PIE_ROWS_PER_SLICE 2u
#if !defined(PIE_VROWS)
#define PIE_VROWS 4u
#endif
// A lane holds its rows' activations for one chunk, `PIE_VROWS` x
// `PIE_CHUNK_CODES` floats, and never more than 128 of them: past that the
// Adreno 840's compiler lands wrong values (eight rows of 32 codes read back
// half zeros), so eight rows walk 16-code chunks.
#if PIE_VROWS == 8
#define PIE_CHUNK_WORDS (uint(PIE_BITS) / 2u)
#elif PIE_BITS == 2
#define PIE_CHUNK_WORDS 2u
#else
#define PIE_CHUNK_WORDS 4u
#endif
#define PIE_CHUNK_CODES (PIE_CHUNK_WORDS * (32u / uint(PIE_BITS)))

[[vk::binding(0)]] StructuredBuffer<uint> w;
[[vk::binding(1)]] StructuredBuffer<uint> scales;
[[vk::binding(2)]] StructuredBuffer<uint> biases;
[[vk::binding(3)]] StructuredBuffer<uint> x2;
#if defined(PIE_WGSL)
[[vk::binding(4)]] RWStructuredBuffer<uint> y;
#else
PIE_SLOTS_RW(4, y);
#endif

struct Params {
    int in_vec_size;
    int out_vec_size;
    int vecs;
#if defined(PIE_HALVES)
    // The window's first row in the bound rows of `x2` and `y`, both whole.
    uint row0;
#endif
};
PIE_PARAMS_FIRED(5, Params, params);

#if defined(PIE_HALVES)

// Value `at` of the landing, read flat from its bound row 0.
uint dot_half(uint at) {
    uint k = uint(params.in_vec_size);
    uint row = at / uint(params.out_vec_size);
    uint col = at - row * uint(params.out_vec_size);
    float acc = 0.0;
    for (uint first = 0u; first < k; first += uint(PIE_GROUP)) {
        uint group = affine_scale_of(col, k, first);
        float dot = 0.0;
        float sum = 0.0;
        for (uint i = first; i < first + uint(PIE_GROUP); i++) {
            float v = bf16_at(x2, row * k + i);
            dot += v * affine_code(w[affine_word_of(col, k, i)], affine_code_of(i));
            sum += v;
        }
        acc += bf16_at(scales, group) * dot + bf16_at(biases, group) * sum;
    }
    return f32_to_bf16(acc);
}

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint first = PIE_FIRE(row0) * uint(params.out_vec_size);
    uint end = first + uint(PIE_FIRE(vecs)) * uint(params.out_vec_size);
    uint word = first / 2u + PIE_FLAT_LANE(gid);
    uint lo = 2u * word;
    if (lo >= end) {
        return;
    }
    uint held = y[word];
    uint low = lo >= first ? dot_half(lo) : held & 0xffffu;
    uint high = lo + 1u < end ? dot_half(lo + 1u) : held >> 16u;
    y[word] = low | (high << 16u);
}

#else

groupshared float partials[PIE_SLICES * PIE_ROWS_PER_SLICE * PIE_VROWS * PIE_LANES];

[numthreads(32, 4, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint lid = local.x;
    uint ly = local.y;
    uint out0 = group.x * (PIE_SLICES * PIE_ROWS_PER_SLICE) + ly * PIE_ROWS_PER_SLICE;
    uint k = uint(params.in_vec_size);
    uint n = uint(params.out_vec_size);

    uint vec0 = group.y * PIE_VROWS;
    uint m = min(uint(PIE_FIRE(vecs)) - min(uint(PIE_FIRE(vecs)), vec0), PIE_VROWS);
    uint cpw = PIE_CODES_PER_WORD;
    uint wpr = k * uint(PIE_BITS) / 32u;
    uint gpr = k / uint(PIE_GROUP);
    uint chunks = wpr / PIE_CHUNK_WORDS;
    uint xw = k / 2u;

    float acc[PIE_ROWS_PER_SLICE][PIE_VROWS];
    [ForceUnroll] for (uint r = 0u; r < PIE_ROWS_PER_SLICE; r++)
        [ForceUnroll] for (uint v = 0u; v < PIE_VROWS; v++) acc[r][v] = 0.0;

    for (uint c = lid; c < chunks; c += PIE_LANES) {
        uint kb = c * PIE_CHUNK_CODES;
        uint g = kb / uint(PIE_GROUP);

        float xs[PIE_VROWS][PIE_CHUNK_CODES];
        float xsum[PIE_VROWS];
        [ForceUnroll] for (uint v = 0u; v < PIE_VROWS; v++) {
            xsum[v] = 0.0;
            if (v < m) {
                [ForceUnroll] for (uint p = 0u; p < PIE_CHUNK_CODES / 2u; p++) {
                    uint pair = x2[(vec0 + v) * xw + kb / 2u + p];
                    xs[v][2u * p] = asfloat(pair << 16u);
                    xs[v][2u * p + 1u] = asfloat(pair & 0xffff0000u);
                    xsum[v] += xs[v][2u * p] + xs[v][2u * p + 1u];
                }
            }
        }
        [ForceUnroll] for (uint r = 0u; r < PIE_ROWS_PER_SLICE; r++) {
            uint row = out0 + r;
            if (row >= n) continue;
            float sc = bf16_at(scales, row * gpr + g);
            float bi = bf16_at(biases, row * gpr + g);
            uint wat = row * wpr + c * PIE_CHUNK_WORDS;
            float dots[PIE_VROWS];
            [ForceUnroll] for (uint v = 0u; v < PIE_VROWS; v++) dots[v] = 0.0;
            [ForceUnroll] for (uint wi = 0u; wi < PIE_CHUNK_WORDS; wi++) {
                uint word = w[wat + wi];
                [ForceUnroll] for (uint q = 0u; q < cpw; q++) {
                    float code = affine_code(word, q);
                    [ForceUnroll] for (uint v = 0u; v < PIE_VROWS; v++) {
                        dots[v] += code * xs[v][wi * cpw + q];
                    }
                }
            }
            [ForceUnroll] for (uint v = 0u; v < PIE_VROWS; v++) {
                acc[r][v] += sc * dots[v] + bi * xsum[v];
            }
        }
    }
    [ForceUnroll] for (uint r = 0u; r < PIE_ROWS_PER_SLICE; r++)
        [ForceUnroll] for (uint v = 0u; v < PIE_VROWS; v++)
            partials[((ly * PIE_ROWS_PER_SLICE + r) * PIE_VROWS + v) * PIE_LANES + lid] = acc[r][v];
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll] for (uint step = PIE_LANES / 2u; step > 0u; step >>= 1u) {
        if (lid < step) {
            [ForceUnroll] for (uint r = 0u; r < PIE_ROWS_PER_SLICE; r++)
                [ForceUnroll] for (uint v = 0u; v < PIE_VROWS; v++) {
                    uint at = ((ly * PIE_ROWS_PER_SLICE + r) * PIE_VROWS + v) * PIE_LANES;
                    partials[at + lid] += partials[at + lid + step];
                }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid == 0u) {
#if defined(PIE_WGSL)
        if (out0 < n) {
            [ForceUnroll] for (uint v = 0u; v < PIE_VROWS; v++) {
                if (v < m) {
                    uint at = ly * PIE_ROWS_PER_SLICE * PIE_VROWS + v;
                    y[((vec0 + v) * n + out0) >> 1] = pack_bf16(
                        partials[at * PIE_LANES], partials[(at + PIE_VROWS) * PIE_LANES]);
                }
            }
        }
#else
        [ForceUnroll] for (uint r = 0u; r < PIE_ROWS_PER_SLICE; r++) {
            uint row = out0 + r;
            if (row >= n) continue;
            [ForceUnroll] for (uint v = 0u; v < PIE_VROWS; v++) {
                if (v < m) {
                    slot_put(y, (vec0 + v) * n + row,
                             partials[((ly * PIE_ROWS_PER_SLICE + r) * PIE_VROWS + v) * PIE_LANES]);
                }
            }
        }
#endif
    }
}

#endif

// pie:instantiate linear_qmv_bf16_gs_32_b_2 PIE_GROUP=32 PIE_BITS=2
// pie:instantiate linear_qmv_bf16_gs_32_b_4 PIE_GROUP=32 PIE_BITS=4
// pie:instantiate linear_qmv_bf16_gs_32_b_8 PIE_GROUP=32 PIE_BITS=8
// pie:instantiate linear_qmv_bf16_gs_64_b_2 PIE_GROUP=64 PIE_BITS=2
// pie:instantiate linear_qmv_bf16_gs_64_b_4 PIE_GROUP=64 PIE_BITS=4
// pie:instantiate linear_qmv_bf16_gs_64_b_8 PIE_GROUP=64 PIE_BITS=8
// pie:instantiate linear_qmv_bf16_gs_128_b_2 PIE_GROUP=128 PIE_BITS=2
// pie:instantiate linear_qmv_bf16_gs_128_b_4 PIE_GROUP=128 PIE_BITS=4
// pie:instantiate linear_qmv_bf16_gs_128_b_8 PIE_GROUP=128 PIE_BITS=8
// The same at 1, 2 and 8 activation rows a workgroup.
// pie:instantiate linear_qmv_bf16_gs_32_b_2_v1 PIE_GROUP=32 PIE_BITS=2 PIE_VROWS=1u
// pie:instantiate linear_qmv_bf16_gs_32_b_2_v2 PIE_GROUP=32 PIE_BITS=2 PIE_VROWS=2u
// pie:instantiate linear_qmv_bf16_gs_32_b_2_v8 PIE_GROUP=32 PIE_BITS=2 PIE_VROWS=8u
// pie:instantiate linear_qmv_bf16_gs_32_b_4_v1 PIE_GROUP=32 PIE_BITS=4 PIE_VROWS=1u
// pie:instantiate linear_qmv_bf16_gs_32_b_4_v2 PIE_GROUP=32 PIE_BITS=4 PIE_VROWS=2u
// pie:instantiate linear_qmv_bf16_gs_32_b_4_v8 PIE_GROUP=32 PIE_BITS=4 PIE_VROWS=8u
// pie:instantiate linear_qmv_bf16_gs_32_b_8_v1 PIE_GROUP=32 PIE_BITS=8 PIE_VROWS=1u
// pie:instantiate linear_qmv_bf16_gs_32_b_8_v2 PIE_GROUP=32 PIE_BITS=8 PIE_VROWS=2u
// pie:instantiate linear_qmv_bf16_gs_32_b_8_v8 PIE_GROUP=32 PIE_BITS=8 PIE_VROWS=8u
// pie:instantiate linear_qmv_bf16_gs_64_b_2_v1 PIE_GROUP=64 PIE_BITS=2 PIE_VROWS=1u
// pie:instantiate linear_qmv_bf16_gs_64_b_2_v2 PIE_GROUP=64 PIE_BITS=2 PIE_VROWS=2u
// pie:instantiate linear_qmv_bf16_gs_64_b_2_v8 PIE_GROUP=64 PIE_BITS=2 PIE_VROWS=8u
// pie:instantiate linear_qmv_bf16_gs_64_b_4_v1 PIE_GROUP=64 PIE_BITS=4 PIE_VROWS=1u
// pie:instantiate linear_qmv_bf16_gs_64_b_4_v2 PIE_GROUP=64 PIE_BITS=4 PIE_VROWS=2u
// pie:instantiate linear_qmv_bf16_gs_64_b_4_v8 PIE_GROUP=64 PIE_BITS=4 PIE_VROWS=8u
// pie:instantiate linear_qmv_bf16_gs_64_b_8_v1 PIE_GROUP=64 PIE_BITS=8 PIE_VROWS=1u
// pie:instantiate linear_qmv_bf16_gs_64_b_8_v2 PIE_GROUP=64 PIE_BITS=8 PIE_VROWS=2u
// pie:instantiate linear_qmv_bf16_gs_64_b_8_v8 PIE_GROUP=64 PIE_BITS=8 PIE_VROWS=8u
// pie:instantiate linear_qmv_bf16_gs_128_b_2_v1 PIE_GROUP=128 PIE_BITS=2 PIE_VROWS=1u
// pie:instantiate linear_qmv_bf16_gs_128_b_2_v2 PIE_GROUP=128 PIE_BITS=2 PIE_VROWS=2u
// pie:instantiate linear_qmv_bf16_gs_128_b_2_v8 PIE_GROUP=128 PIE_BITS=2 PIE_VROWS=8u
// pie:instantiate linear_qmv_bf16_gs_128_b_4_v1 PIE_GROUP=128 PIE_BITS=4 PIE_VROWS=1u
// pie:instantiate linear_qmv_bf16_gs_128_b_4_v2 PIE_GROUP=128 PIE_BITS=4 PIE_VROWS=2u
// pie:instantiate linear_qmv_bf16_gs_128_b_4_v8 PIE_GROUP=128 PIE_BITS=4 PIE_VROWS=8u
// pie:instantiate linear_qmv_bf16_gs_128_b_8_v1 PIE_GROUP=128 PIE_BITS=8 PIE_VROWS=1u
// pie:instantiate linear_qmv_bf16_gs_128_b_8_v2 PIE_GROUP=128 PIE_BITS=8 PIE_VROWS=2u
// pie:instantiate linear_qmv_bf16_gs_128_b_8_v8 PIE_GROUP=128 PIE_BITS=8 PIE_VROWS=8u
// An odd width on WGSL, a word of the landing an invocation.
// pie:instantiate linear_qmv_halves_bf16_gs_32_b_2 PIE_GROUP=32 PIE_BITS=2 PIE_HALVES=1 PIE_TARGET=wgsl
// pie:instantiate linear_qmv_halves_bf16_gs_32_b_4 PIE_GROUP=32 PIE_BITS=4 PIE_HALVES=1 PIE_TARGET=wgsl
// pie:instantiate linear_qmv_halves_bf16_gs_32_b_8 PIE_GROUP=32 PIE_BITS=8 PIE_HALVES=1 PIE_TARGET=wgsl
// pie:instantiate linear_qmv_halves_bf16_gs_64_b_2 PIE_GROUP=64 PIE_BITS=2 PIE_HALVES=1 PIE_TARGET=wgsl
// pie:instantiate linear_qmv_halves_bf16_gs_64_b_4 PIE_GROUP=64 PIE_BITS=4 PIE_HALVES=1 PIE_TARGET=wgsl
// pie:instantiate linear_qmv_halves_bf16_gs_64_b_8 PIE_GROUP=64 PIE_BITS=8 PIE_HALVES=1 PIE_TARGET=wgsl
// pie:instantiate linear_qmv_halves_bf16_gs_128_b_2 PIE_GROUP=128 PIE_BITS=2 PIE_HALVES=1 PIE_TARGET=wgsl
// pie:instantiate linear_qmv_halves_bf16_gs_128_b_4 PIE_GROUP=128 PIE_BITS=4 PIE_HALVES=1 PIE_TARGET=wgsl
// pie:instantiate linear_qmv_halves_bf16_gs_128_b_8 PIE_GROUP=128 PIE_BITS=8 PIE_HALVES=1 PIE_TARGET=wgsl
