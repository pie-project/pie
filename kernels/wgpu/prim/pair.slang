#pragma once

#include "prim/bf16.slang"

// Elements two at a time: element `i` and, when `both`, element `i + 1`. A
// bf16 buffer holds the pair in one word, so `i` is even; an f32 buffer holds
// two floats. A run may be odd long, its last pair half there: the missing
// half reads as zero and is never written (a bf16 word keeps its high half).
// `PIE_ACT_F32` picks the f32 form; a kernel declares its activations
// `PIE_ACT` and walks them a pair a lane.

#ifdef PIE_ACT_F32
#define PIE_ACT float

float2 pair_at(StructuredBuffer<float> buf, uint i, bool both) {
    return float2(buf[i], both ? buf[i + 1u] : 0.0);
}

float2 pair_at(RWStructuredBuffer<float> buf, uint i, bool both) {
    return float2(buf[i], both ? buf[i + 1u] : 0.0);
}

void pair_put(RWStructuredBuffer<float> buf, uint i, bool both, float2 v) {
    buf[i] = v.x;
    if (both) {
        buf[i + 1u] = v.y;
    }
}
#else
#define PIE_ACT uint

float2 pair_at(StructuredBuffer<uint> buf, uint i, bool both) {
    uint word = buf[i >> 1];
    return float2(bf16_to_f32(word & 0xffffu), both ? bf16_to_f32(word >> 16) : 0.0);
}

float2 pair_at(RWStructuredBuffer<uint> buf, uint i, bool both) {
    uint word = buf[i >> 1];
    return float2(bf16_to_f32(word & 0xffffu), both ? bf16_to_f32(word >> 16) : 0.0);
}

void pair_put(RWStructuredBuffer<uint> buf, uint i, bool both, float2 v) {
    if (both) {
        buf[i >> 1] = pack_bf16(v.x, v.y);
    } else {
        buf[i >> 1] = (buf[i >> 1] & 0xffff0000u) | f32_to_bf16(v.x);
    }
}
#endif

// The two values a lane lands of a window's `n`, which starts at element
// `first` of the plane it lands in: `i` and `i + 1` from the window's first,
// each where the window has it (`lo`, `hi`). They share a word where the
// plane is bf16, so no two lanes write one; a window that starts inside a
// word has its first value alone in lane 0. `n / 2 + 1` lanes hold them all.
struct Duo {
    int i;
    bool lo;
    bool hi;
};

Duo duo_of(uint lane, uint first, uint n) {
    Duo d;
    d.i = int(2u * lane) - int(first & 1u);
    d.lo = d.i >= 0 && uint(d.i) < n;
    d.hi = uint(d.i + 1) < n;
    return d;
}

// The two in a plane its window starts at element `first` of; zero where the
// window has none.
float2 duo_in(StructuredBuffer<uint> buf, uint first, Duo d) {
    int at = int(first) + d.i;
    uint lo = d.lo ? buf[at >> 1] : 0u;
    uint hi = (at & 1) == 0 && d.lo ? lo : (d.hi ? buf[(at + 1) >> 1] : 0u);
    return float2(
        d.lo ? bf16_to_f32((at & 1) == 0 ? (lo & 0xffffu) : (lo >> 16)) : 0.0,
        d.hi ? bf16_to_f32((at & 1) == 0 ? (hi >> 16) : (hi & 0xffffu)) : 0.0);
}

float2 duo_in(RWStructuredBuffer<uint> buf, uint first, Duo d) {
    int at = int(first) + d.i;
    uint lo = d.lo ? buf[at >> 1] : 0u;
    uint hi = (at & 1) == 0 && d.lo ? lo : (d.hi ? buf[(at + 1) >> 1] : 0u);
    return float2(
        d.lo ? bf16_to_f32((at & 1) == 0 ? (lo & 0xffffu) : (lo >> 16)) : 0.0,
        d.hi ? bf16_to_f32((at & 1) == 0 ? (hi >> 16) : (hi & 0xffffu)) : 0.0);
}

float2 duo_in(StructuredBuffer<float> buf, uint first, Duo d) {
    return float2(
        d.lo ? buf[first + uint(d.i)] : 0.0,
        d.hi ? buf[first + uint(d.i + 1)] : 0.0);
}

int2 duo_in(StructuredBuffer<int> buf, uint first, Duo d) {
    return int2(
        d.lo ? buf[first + uint(d.i)] : 0,
        d.hi ? buf[first + uint(d.i + 1)] : 0);
}

float2 duo_in(RWStructuredBuffer<float> buf, uint first, Duo d) {
    return float2(
        d.lo ? buf[first + uint(d.i)] : 0.0,
        d.hi ? buf[first + uint(d.i + 1)] : 0.0);
}

// The two landed. A word a window shares with its neighbour's keeps the
// neighbour's half: the two windows' fires are ordered, as the later one's
// writes lie over the earlier one's.
void duo_put(RWStructuredBuffer<uint> buf, uint first, Duo d, float2 v) {
    uint word = uint(int(first) + d.i) >> 1;
    if (d.lo && d.hi) {
        buf[word] = pack_bf16(v.x, v.y);
    } else if (d.lo) {
        buf[word] = (buf[word] & 0xffff0000u) | f32_to_bf16(v.x);
    } else {
        buf[word] = (buf[word] & 0xffffu) | (f32_to_bf16(v.y) << 16);
    }
}

void duo_put(RWStructuredBuffer<float> buf, uint first, Duo d, float2 v) {
    if (d.lo) {
        buf[first + uint(d.i)] = v.x;
    }
    if (d.hi) {
        buf[first + uint(d.i + 1)] = v.y;
    }
}

void duo_put(RWStructuredBuffer<int> buf, uint first, Duo d, int2 v) {
    if (d.lo) {
        buf[first + uint(d.i)] = v.x;
    }
    if (d.hi) {
        buf[first + uint(d.i + 1)] = v.y;
    }
}

// Element `i` alone.
#ifdef PIE_ACT_F32
float act_at(StructuredBuffer<float> buf, uint i) {
    return buf[i];
}
#else
float act_at(StructuredBuffer<uint> buf, uint i) {
    return bf16_at(buf, i);
}
#endif

// `v` as the activation holds it: a stated scalar rounds like a stored one.
float act_round(float v) {
#ifdef PIE_ACT_F32
    return v;
#else
    return bf16_to_f32(f32_to_bf16(v));
#endif
}
