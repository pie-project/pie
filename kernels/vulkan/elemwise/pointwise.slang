#include "prim/pair.slang"
#include "prim/params.slang"

// Elementwise kernels with no algorithm of their own, a pair of elements a
// lane (`prim/pair.slang`): sums, a bias, scalars, activations, snake, the f32 to
// bf16 cast, clamps and the sigmoid gate. `PIE_<KERNEL>` picks the kernel.
// A kernel's planes are bound whole: `<plane>_at` is the element of one its
// window starts at, which need start no word. Lanes past `PIE_FLAT_SPAN` ride
// the y axis.

#define PIE_FLAT_SPAN 8388608u
#define PIE_FLAT_LANE(gid) ((gid).x + (gid).y * PIE_FLAT_SPAN)

// `a / b`, exact where `b` divides `a` in whole numbers: a device's quotient
// may stand a few ulps off, and one just under a whole number floors to the
// one before it (Python's `//`).
float quotient(float a, float b) {
    float q = a / b;
    float whole = round(q);
    return whole * b == a ? whole : q;
}

// The floored remainder (Python's `%`): `a / b` rounded over a whole number
// is a step off, which the remainder's range tells.
float floored_mod(float a, float b) {
    float r = a - b * floor(a / b);
    if (r != 0.0 && (r < 0.0) != (b < 0.0)) {
        r += b;
    }
    return abs(r) >= abs(b) ? r - b : r;
}

#if defined(PIE_ADD)

// `PIE_OP` 0 adds, 1 multiplies, 2 divides, 3 takes the floored modulo (Python's `%`).

#ifndef PIE_OP
#define PIE_OP 0
#endif

float2 combine(float2 a, float2 b) {
#if PIE_OP == 0
    return a + b;
#elif PIE_OP == 1
    return a * b;
#elif PIE_OP == 2
    return float2(quotient(a.x, b.x), quotient(a.y, b.y));
#else
    return float2(floored_mod(a.x, b.x), floored_mod(a.y, b.y));
#endif
}

[[vk::binding(0)]] StructuredBuffer<PIE_ACT> x;
[[vk::binding(1)]] StructuredBuffer<PIE_ACT> y;
[[vk::binding(2)]] RWStructuredBuffer<PIE_ACT> z;

struct Params {
    uint n;
    // `y` is `x` (`x op x`): its binding is a stand-in, since WebGPU refuses
    // two writable bindings over one range and a WGSL kernel's are all so.
    uint same;
    uint x_at;
    uint y_at;
    uint z_at;
};
PIE_PARAMS_FIRED(3, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(z_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    float2 a = duo_in(x, PIE_FIRE(x_at), d);
    float2 b = params.same != 0u ? a : duo_in(y, PIE_FIRE(y_at), d);
    duo_put(z, PIE_FIRE(z_at), d, combine(a, b));
}

#elif defined(PIE_RESIDUAL_ADD)

// `y += x` over a whole tensor, a pair of elements a lane.

[[vk::binding(0)]] StructuredBuffer<PIE_ACT> x;
[[vk::binding(1)]] RWStructuredBuffer<PIE_ACT> y;

struct Params {
    uint n;
    uint x_at;
    uint y_at;
};
PIE_PARAMS_FIRED(2, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(y_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    duo_put(y, PIE_FIRE(y_at), d, duo_in(y, PIE_FIRE(y_at), d) + duo_in(x, PIE_FIRE(x_at), d));
}

#elif defined(PIE_ADD_BIAS)

// `out[r, c] += bias[c]`, a pair of values a lane, each with its own
// column's bias. The bias rides the row's element, or is bf16 under f32 rows
// (`PIE_BIAS_BF16`) or f32 under bf16 ones (`PIE_BIAS_F32`): the sum is
// rounded once.

[[vk::binding(0)]] RWStructuredBuffer<PIE_ACT> out_;
#ifdef PIE_BIAS_BF16
[[vk::binding(1)]] StructuredBuffer<uint> bias;
#define PIE_BIAS_AT(c_) bf16_at(bias, c_)
#elif defined(PIE_BIAS_F32)
[[vk::binding(1)]] StructuredBuffer<float> bias;
#define PIE_BIAS_AT(c_) bias[c_]
#else
[[vk::binding(1)]] StructuredBuffer<PIE_ACT> bias;
#define PIE_BIAS_AT(c_) act_at(bias, c_)
#endif

struct Params {
    uint n;
    uint width;
    uint out_at;
};
PIE_PARAMS_FIRED(2, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(out_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    float2 b = float2(
        d.lo ? PIE_BIAS_AT(uint(d.i) % params.width) : 0.0,
        d.hi ? PIE_BIAS_AT(uint(d.i + 1) % params.width) : 0.0);
    duo_put(out_, PIE_FIRE(out_at), d, duo_in(out_, PIE_FIRE(out_at), d) + b);
}

#elif defined(PIE_SCALE)

// `x *= s` in place over a whole tensor, a pair of elements a lane. The
// scalar is stated, rounded as the activation would hold it, or with
// `PIE_READ` read from a one-element tensor of the activation's element.

[[vk::binding(0)]] RWStructuredBuffer<PIE_ACT> x;
#ifdef PIE_READ
[[vk::binding(1)]] StructuredBuffer<PIE_ACT> s;

struct Params {
    uint n;
    uint x_at;
    uint s_at;
};
PIE_PARAMS_FIRED(2, Params, params);

float scalar() {
    return act_at(s, PIE_FIRE(s_at));
}
#else
struct Params {
    float s;
    uint n;
    uint x_at;
};
PIE_PARAMS_FIRED(1, Params, params);

float scalar() {
    return act_round(params.s);
}
#endif

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(x_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    duo_put(x, PIE_FIRE(x_at), d, duo_in(x, PIE_FIRE(x_at), d) * scalar());
}

#elif defined(PIE_SILU_SCALED)

// `x = silu(x * s)` in place over a whole tensor, a pair of elements a lane.

[[vk::binding(0)]] RWStructuredBuffer<PIE_ACT> x;

struct Params {
    float s;
    uint n;
    uint x_at;
};
PIE_PARAMS_FIRED(1, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(x_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    float2 v = duo_in(x, PIE_FIRE(x_at), d) * params.s;
    duo_put(x, PIE_FIRE(x_at), d, v / (1.0 + exp(-v)));
}

#elif defined(PIE_STATED_SCALAR)

// `y = x * s` (`fused.mul_scalar`), or with `PIE_SILU` `y = silu(x * s)`
// (`fused.silu_scaled`), out of place by a stated f32 `s`: what the
// frontend's fill, broadcast multiply and [silu] compute, each in f32 and
// rounded to the activation's element as that op's output is.

[[vk::binding(0)]] StructuredBuffer<PIE_ACT> x;
[[vk::binding(1)]] RWStructuredBuffer<PIE_ACT> y;

struct Params {
    float s;
    uint n;
    uint x_at;
    uint y_at;
};
PIE_PARAMS_FIRED(2, Params, params);

#ifdef PIE_SILU
// `v * sigmoid(v)`, the sigmoid on `|v|` so no exponential overflows: the
// unary kernel's silu.
float silu1(float v) {
    float e = 1.0 / (1.0 + exp(-abs(v)));
    return v * (v < 0.0 ? 1.0 - e : e);
}
#endif

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(y_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    float2 v = duo_in(x, PIE_FIRE(x_at), d) * params.s;
#ifdef PIE_SILU
    v = float2(silu1(act_round(v.x)), silu1(act_round(v.y)));
#endif
    duo_put(y, PIE_FIRE(y_at), d, v);
}

#elif defined(PIE_TANH)

// `x = tanh(x)` in place over a whole tensor, a pair of elements a lane.

[[vk::binding(0)]] RWStructuredBuffer<PIE_ACT> x;

struct Params {
    uint n;
    uint x_at;
};
PIE_PARAMS_FIRED(1, Params, params);

// `1 - 2 / (e^2|v| + 1)` with the sign put back: the exponential may
// overflow to infinity and the quotient still lands on 1.
float2 stable_tanh(float2 v) {
    float2 t = 1.0 - 2.0 / (exp(2.0 * abs(v)) + 1.0);
    return float2(v.x < 0.0 ? -t.x : t.x, v.y < 0.0 ? -t.y : t.y);
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(x_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    duo_put(x, PIE_FIRE(x_at), d, stable_tanh(duo_in(x, PIE_FIRE(x_at), d)));
}

#elif defined(PIE_SQRT)


[[vk::binding(0)]] RWStructuredBuffer<PIE_ACT> x;

struct Params {
    uint n;
    uint x_at;
};
PIE_PARAMS_FIRED(1, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(x_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    duo_put(x, PIE_FIRE(x_at), d, sqrt(duo_in(x, PIE_FIRE(x_at), d)));
}

#elif defined(PIE_GELU)

// `x = gelu(x)` in place over a whole tensor, a pair of elements a lane:
// exact through erf, or with `PIE_TANH_APPROX` tanh's approximation.

[[vk::binding(0)]] RWStructuredBuffer<PIE_ACT> x;

struct Params {
    uint n;
    uint x_at;
};
PIE_PARAMS_FIRED(1, Params, params);

// erf to 1.5e-7 (Abramowitz & Stegun 7.1.26).
float2 erf2(float2 v) {
    float2 t = 1.0 / (1.0 + 0.3275911 * abs(v));
    float2 y = 1.0 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-v * v);
    return float2(v.x < 0.0 ? -y.x : y.x, v.y < 0.0 ? -y.y : y.y);
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(x_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    float2 v = duo_in(x, PIE_FIRE(x_at), d);
#ifdef PIE_TANH_APPROX
    duo_put(x, PIE_FIRE(x_at), d, 0.5 * v * (1.0 + tanh(0.7978845608028654 * (v + 0.044715 * v * v * v))));
#else
    duo_put(x, PIE_FIRE(x_at), d, 0.5 * v * (1.0 + erf2(v * 0.70710678118654752)));
#endif
}

#elif defined(PIE_SNAKE)

// SnakeBeta in place, `x + sin²(x·e^alpha) / (e^beta + 1e-9)`, a pair of
// elements a lane; `alpha` and `beta` are f32 logs, one a channel.

[[vk::binding(0)]] RWStructuredBuffer<PIE_ACT> x;
[[vk::binding(1)]] StructuredBuffer<float> alpha;
[[vk::binding(2)]] StructuredBuffer<float> beta;

struct Params {
    uint n;
    uint width;
    uint x_at;
};
PIE_PARAMS_FIRED(3, Params, params);

float snake(float v, uint c) {
    float s = sin(v * exp(alpha[c]));
    return v + s * s / (exp(beta[c]) + 1e-9);
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(x_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    float2 v = duo_in(x, PIE_FIRE(x_at), d);
    duo_put(x, PIE_FIRE(x_at), d, float2(d.lo ? snake(v.x, uint(d.i) % params.width) : 0.0, d.hi ? snake(v.y, uint(d.i + 1) % params.width) : 0.0));
}

#elif defined(PIE_CAST)

// f32 values rounded into bf16 ones, a pair a lane.

[[vk::binding(0)]] StructuredBuffer<float> x;
[[vk::binding(1)]] RWStructuredBuffer<uint> o;

struct Params {
    uint n;
    uint x_at;
    uint o_at;
};
PIE_PARAMS_FIRED(2, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(o_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    duo_put(o, PIE_FIRE(o_at), d, duo_in(x, PIE_FIRE(x_at), d));
}

#elif defined(PIE_CLAMP)

// `x = min(max(x, lo), hi)` in place over a whole tensor, a pair of elements
// a lane. The bounds are stated, rounded as the activation would hold them,
// or with `PIE_LEARNED` read from one-element tensors of its element.

[[vk::binding(0)]] RWStructuredBuffer<PIE_ACT> x;
#ifdef PIE_LEARNED
[[vk::binding(1)]] StructuredBuffer<PIE_ACT> lo_t;
[[vk::binding(2)]] StructuredBuffer<PIE_ACT> hi_t;

struct Params {
    uint n;
    uint x_at;
};
PIE_PARAMS_FIRED(3, Params, params);

float2 bounds() {
    return float2(act_at(lo_t, 0u), act_at(hi_t, 0u));
}
#else
struct Params {
    float lo;
    float hi;
    uint n;
    uint x_at;
};
PIE_PARAMS_FIRED(1, Params, params);

float2 bounds() {
    return float2(act_round(params.lo), act_round(params.hi));
}
#endif

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(x_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    float2 b = bounds();
    duo_put(x, PIE_FIRE(x_at), d, min(max(duo_in(x, PIE_FIRE(x_at), d), b.x), b.y));
}

#elif defined(PIE_SIGMOID_MUL)

// `x *= sigmoid(gate)` in place, the gate a tensor of `x`'s own shape, a
// pair of elements a lane.

[[vk::binding(0)]] RWStructuredBuffer<PIE_ACT> x;
[[vk::binding(1)]] StructuredBuffer<PIE_ACT> gate;

struct Params {
    uint n;
    uint x_at;
    uint gate_at;
};
PIE_PARAMS_FIRED(2, Params, params);

float2 sigmoid(float2 g) {
    float2 e = 1.0 / (1.0 + exp(-abs(g)));
    return float2(g.x < 0.0 ? 1.0 - e.x : e.x, g.y < 0.0 ? 1.0 - e.y : e.y);
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(x_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    duo_put(x, PIE_FIRE(x_at), d, duo_in(x, PIE_FIRE(x_at), d) * sigmoid(duo_in(gate, PIE_FIRE(gate_at), d)));
}

#elif defined(PIE_BINARY_BROADCAST)

// General 2D broadcast binary op across all 14 `BinaryOp`s and mixed f32/bf16
// dtypes, a flat pair of output elements a lane.
// `op`: 0=add, 1=sub, 2=mul, 3=div, 4=mod, 5=max, 6=min, 7=pow,
//       8=gt, 9=ge, 10=eq, 11=ne, 12=lt, 13=le.
// `flags`: bit 0 = x_is_weight, bit 1 = y_is_weight, bit 2 = same (y aliases x).
// `PIE_I32`: whole numbers, as an f32 holds none past 2^24: ops 0, 1, 2, 5, 6.

#ifdef PIE_I32
#define PIE_NUM int
#else
#define PIE_NUM float
#endif

#ifdef PIE_I32
[[vk::binding(0)]] StructuredBuffer<int> x;
int read_x(uint idx) { return x[idx]; }
#elif defined(PIE_X_F32)
[[vk::binding(0)]] StructuredBuffer<float> x;
float read_x(uint idx) { return x[idx]; }
#else
[[vk::binding(0)]] StructuredBuffer<uint> x;
float read_x(uint idx) { return bf16_at(x, idx); }
#endif

#ifdef PIE_I32
[[vk::binding(1)]] StructuredBuffer<int> y;
int read_y(uint idx) { return y[idx]; }
#elif defined(PIE_Y_F32)
[[vk::binding(1)]] StructuredBuffer<float> y;
float read_y(uint idx) { return y[idx]; }
#else
[[vk::binding(1)]] StructuredBuffer<uint> y;
float read_y(uint idx) { return bf16_at(y, idx); }
#endif

#ifdef PIE_I32
[[vk::binding(2)]] RWStructuredBuffer<int> z;
#elif defined(PIE_Z_F32)
[[vk::binding(2)]] RWStructuredBuffer<float> z;
#else
[[vk::binding(2)]] RWStructuredBuffer<uint> z;
#endif

struct Params {
    uint n;
    uint out_w;
    uint x_rows;
    uint x_w;
    uint y_rows;
    uint y_w;
    uint op;
    uint flags;
    uint x_at;
    uint y_at;
    uint z_at;
};
PIE_PARAMS_FIRED(3, Params, params);

uint bcast_idx(uint row, uint col, uint out_w, uint in_rows, uint in_w, bool is_weight) {
    uint r = (in_rows == 1u) ? 0u : row;
    uint c = 0u;
    if (in_w == 1u) {
        c = 0u;
    } else if (in_w == out_w) {
        c = col;
    } else if (is_weight) {
        c = col % in_w;
    } else {
        c = col / (out_w / in_w);
    }
    return r * in_w + c;
}

#ifdef PIE_I32
int apply_binary(uint op, int a, int b) {
    switch (op) {
        case 0u: return a + b;
        case 1u: return a - b;
        case 2u: return a * b;
        case 5u: return max(a, b);
        default: return min(a, b);
    }
}
#else
float apply_binary(uint op, float a, float b) {
    switch (op) {
        case 0u: return a + b;
        case 1u: return a - b;
        case 2u: return a * b;
        case 3u: return quotient(a, b);
        case 4u: return floored_mod(a, b);
        case 5u: return max(a, b);
        case 6u: return min(a, b);
        case 7u: {
            if (a < 0.0) {
                float fb = floor(b);
                if (fb == b) {
                    float p = pow(abs(a), b);
                    int bi = int(fb);
                    return (bi & 1) != 0 ? -p : p;
                }
            }
            return pow(a, b);
        }
        case 8u: return a > b ? 1.0 : 0.0;
        case 9u: return a >= b ? 1.0 : 0.0;
        case 10u: return a == b ? 1.0 : 0.0;
        case 11u: return a != b ? 1.0 : 0.0;
        case 12u: return a < b ? 1.0 : 0.0;
        default: return a <= b ? 1.0 : 0.0;
    }
}
#endif

PIE_NUM eval_at(uint idx) {
    uint row = idx / params.out_w;
    uint col = idx % params.out_w;
    bool xw = (params.flags & 1u) != 0u;
    bool yw = (params.flags & 2u) != 0u;
    bool same = (params.flags & 4u) != 0u;
    // An operand's rows are a row count of the fire's (or a weight's 1):
    // fire data, so a body recorded at one length replays another.
    PIE_NUM a = read_x(PIE_FIRE(x_at) + bcast_idx(row, col, params.out_w, PIE_FIRE(x_rows), params.x_w, xw));
    PIE_NUM b = same ? a : read_y(PIE_FIRE(y_at) + bcast_idx(row, col, params.out_w, PIE_FIRE(y_rows), params.y_w, yw));
    return apply_binary(params.op, a, b);
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(z_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    PIE_NUM v0 = d.lo ? eval_at(uint(d.i)) : PIE_NUM(0);
    PIE_NUM v1 = d.hi ? eval_at(uint(d.i + 1)) : PIE_NUM(0);
    duo_put(z, PIE_FIRE(z_at), d, vector<PIE_NUM, 2>(v0, v1));
}

#elif defined(PIE_UNARY_OP)

// Complete 18-op unary kernel (out-of-place, or in-place when `in_place != 0`
// so WebGPU never binds the same buffer twice):
// 0=exp, 1=log, 2=recip, 3=sin, 4=cos, 5=sqrt, 6=rsqrt, 7=tanh, 8=erf,
// 9=floor, 10=neg, 11=abs, 12=sign, 13=sigmoid, 14=silu, 15=gelu, 16=gelu_tanh,
// 17=atan.

[[vk::binding(0)]] StructuredBuffer<PIE_ACT> x;
[[vk::binding(1)]] RWStructuredBuffer<PIE_ACT> y;

struct Params {
    uint n;
    uint op;
    uint in_place;
    uint x_at;
    uint y_at;
};
PIE_PARAMS_FIRED(2, Params, params);

float stable_tanh1(float v) {
    float t = 1.0 - 2.0 / (exp(2.0 * abs(v)) + 1.0);
    return v < 0.0 ? -t : t;
}

float stable_sigmoid1(float g) {
    float e = 1.0 / (1.0 + exp(-abs(g)));
    return g < 0.0 ? 1.0 - e : e;
}

float erf1(float v) {
    float a = abs(v);
    float t = 1.0 / (1.0 + 0.3275911 * a);
    float r = 1.0 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
    return v < 0.0 ? -r : r;
}

// (its own, as the driver's `atan` may be thousands of ulps off: Cephes'
// `atanf`, within a few)
float atan1(float v) {
    float a = abs(v);
    float base = 0.0;
    float x = a;
    if (a > 2.414213562373095) {
        base = 1.5707963267948966;
        x = -1.0 / a;
    } else if (a > 0.4142135623730950) {
        base = 0.7853981633974483;
        x = (a - 1.0) / (a + 1.0);
    }
    float z = x * x;
    float r = base + ((((8.05374449538e-2 * z - 1.38776856032e-1) * z + 1.99777106478e-1) * z - 3.33329491539e-1) * z * x + x);
    return v < 0.0 ? -r : r;
}

float apply_unary(uint op, float v) {
    switch (op) {
        case 0u: return exp(v);
        case 1u: return log(v);
        case 2u: return 1.0 / v;
        case 3u: return sin(v);
        case 4u: return cos(v);
        case 5u: return sqrt(v);
        case 6u: return 1.0 / sqrt(v);
        case 7u: return stable_tanh1(v);
        case 8u: return erf1(v);
        case 9u: return floor(v);
        case 10u: return -v;
        case 11u: return abs(v);
        case 12u: return v > 0.0 ? 1.0 : (v < 0.0 ? -1.0 : 0.0);
        case 13u: return stable_sigmoid1(v);
        case 14u: return v * stable_sigmoid1(v);
        case 15u: return 0.5 * v * (1.0 + erf1(v * 0.70710678118654752));
        case 17u: return atan1(v);
        default: return 0.5 * v * (1.0 + stable_tanh1(0.7978845608028654 * (v + 0.044715 * v * v * v)));
    }
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(y_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    float2 v = params.in_place != 0u ? duo_in(y, PIE_FIRE(y_at), d) : duo_in(x, PIE_FIRE(x_at), d);
    float r0 = d.lo ? apply_unary(params.op, v.x) : 0.0;
    float r1 = d.hi ? apply_unary(params.op, v.y) : 0.0;
    duo_put(y, PIE_FIRE(y_at), d, float2(r0, r1));
}

#elif defined(PIE_SELECT)

// 2D broadcast select: `out = (cond != 0.0) ? a : b`, a flat pair per lane.
// `flags`: bit 0 = a_eq_cond, bit 1 = b_eq_cond, bit 2 = b_eq_a, bits 3 and 4
// = a's and b's values are f32 ones, else bf16, whatever the landing's.

#ifdef PIE_COND_F32
[[vk::binding(0)]] StructuredBuffer<float> cond;
float read_cond(uint idx) { return cond[idx]; }
#else
[[vk::binding(0)]] StructuredBuffer<uint> cond;
float read_cond(uint idx) { return bf16_at(cond, idx); }
#endif

[Words] [[vk::binding(1)]] StructuredBuffer<uint> a_buf;
[Words] [[vk::binding(2)]] StructuredBuffer<uint> b_buf;
[[vk::binding(3)]] RWStructuredBuffer<PIE_ACT> out_;

struct Params {
    uint n;
    uint out_w;
    uint c_rows;
    uint c_w;
    uint a_rows;
    uint a_w;
    uint b_rows;
    uint b_w;
    uint flags;
    uint c_at;
    uint a_at;
    uint b_at;
    uint out_at;
};
PIE_PARAMS_FIRED(4, Params, params);

uint sel_idx(uint row, uint col, uint out_w, uint in_rows, uint in_w) {
    uint r = (in_rows == 1u) ? 0u : row;
    uint c = (in_w == 1u) ? 0u : ((in_w == out_w) ? col : (col / (out_w / in_w)));
    return r * in_w + c;
}

float a_at(uint i) {
    return (params.flags & 8u) != 0u ? asfloat(a_buf[i]) : bf16_at(a_buf, i);
}

float b_at(uint i) {
    return (params.flags & 16u) != 0u ? asfloat(b_buf[i]) : bf16_at(b_buf, i);
}

float select_at(uint idx) {
    uint row = idx / params.out_w;
    uint col = idx % params.out_w;
    float cv = read_cond(PIE_FIRE(c_at) + sel_idx(row, col, params.out_w, PIE_FIRE(c_rows), params.c_w));
    if (cv != 0.0) {
        uint ai = PIE_FIRE(a_at) + sel_idx(row, col, params.out_w, PIE_FIRE(a_rows), params.a_w);
        return (params.flags & 1u) != 0u ? read_cond(ai) : a_at(ai);
    }
    uint bi = PIE_FIRE(b_at) + sel_idx(row, col, params.out_w, PIE_FIRE(b_rows), params.b_w);
    if ((params.flags & 2u) != 0u) {
        return read_cond(bi);
    }
    if ((params.flags & 4u) != 0u) {
        return a_at(bi);
    }
    return b_at(bi);
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(out_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    float v0 = d.lo ? select_at(uint(d.i)) : 0.0;
    float v1 = d.hi ? select_at(uint(d.i + 1)) : 0.0;
    duo_put(out_, PIE_FIRE(out_at), d, float2(v0, v1));
}

#elif defined(PIE_REDUCE)

// Axis reduction (`0=Sum, 1=Max, 2=Min`) across `0=Row`, `1=Head(d)`, `2=Stride(s)` -> f32.
// One workgroup per output element, grid folded by `grid_x` so any output count launches.

[[vk::binding(0)]] StructuredBuffer<PIE_ACT> x;
[[vk::binding(1)]] RWStructuredBuffer<float> out_;

struct Params {
    uint out_n;
    uint out_w;
    uint in_w;
    uint op;
    uint axis_kind;
    uint axis_param;
    uint grid_x;
    uint x_at;
    uint out_at;
};
PIE_PARAMS_FIRED(2, Params, params);

groupshared float red_smem[PIE_GROUP_X];

float red_combine(uint op, float a, float b) {
    if (op == 0u) { return a + b; }
    if (op == 1u) { return max(a, b); }
    return min(a, b);
}

uint red_x_idx(uint row, uint col, uint k) {
    if (params.axis_kind == 0u) {
        return row * params.in_w + k;
    }
    if (params.axis_kind == 1u) {
        return row * params.in_w + col * params.axis_param + k;
    }
    return row * params.in_w + k * params.axis_param + col;
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint out_idx = gid.y * params.grid_x + gid.x;
    if (out_idx >= PIE_FIRE(out_n)) {
        return;
    }
    uint row = out_idx / params.out_w;
    uint col = out_idx % params.out_w;
    uint reduce_len = params.in_w;
    if (params.axis_kind == 1u) {
        reduce_len = params.axis_param;
    } else if (params.axis_kind == 2u) {
        reduce_len = params.in_w / params.axis_param;
    }
    uint tid = gtid.x;
    float acc = 0.0;
    if (tid < reduce_len) {
        acc = act_at(x, PIE_FIRE(x_at) + red_x_idx(row, col, tid));
        for (uint k = tid + PIE_GROUP_X; k < reduce_len; k += PIE_GROUP_X) {
            acc = red_combine(params.op, acc, act_at(x, PIE_FIRE(x_at) + red_x_idx(row, col, k)));
        }
    }
    red_smem[tid] = acc;
    GroupMemoryBarrierWithGroupSync();
    uint active = min(PIE_GROUP_X, reduce_len);
    for (uint s = PIE_GROUP_X >> 1; s > 0u; s >>= 1) {
        if (tid < s && (tid + s) < active) {
            red_smem[tid] = red_combine(params.op, red_smem[tid], red_smem[tid + s]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u) {
        out_[PIE_FIRE(out_at) + out_idx] = (reduce_len > 0u) ? red_smem[0] : 0.0;
    }
}

#elif defined(PIE_FILL)

// Constant scalar fill over a whole tensor, a flat pair per lane.

[[vk::binding(0)]] RWStructuredBuffer<PIE_ACT> out_;

struct Params {
    float value;
    uint n;
    uint out_at;
};
PIE_PARAMS_FIRED(1, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(out_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    float v = act_round(params.value);
    duo_put(out_, PIE_FIRE(out_at), d, float2(v, v));
}

#elif defined(PIE_IOTA)

// Column index `0..width` as f32 across `[rows, width]`, a flat pair per lane.

[[vk::binding(0)]] RWStructuredBuffer<float> out_;

struct Params {
    uint n;
    uint width;
    uint out_at;
};
PIE_PARAMS_FIRED(1, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(out_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    duo_put(out_, PIE_FIRE(out_at), d, float2(uint(d.i) % params.width, uint(d.i + 1) % params.width));
}

#elif defined(PIE_PEER)

// Clamped in-row gather: `out[r, c] = x[r, clamp(uint(at[r, c]), 0, x_w - 1)]`.

[[vk::binding(0)]] StructuredBuffer<PIE_ACT> x;
[[vk::binding(1)]] StructuredBuffer<float> at_;
[[vk::binding(2)]] RWStructuredBuffer<PIE_ACT> out_;

struct Params {
    uint n;
    uint x_w;
    uint out_w;
    uint x_at;
    uint at_at;
    uint out_at;
};
PIE_PARAMS_FIRED(3, Params, params);

float peer_at(uint idx) {
    uint row = idx / params.out_w;
    float raw = at_[PIE_FIRE(at_at) + idx];
    uint col = (raw <= 0.0) ? 0u : min(uint(raw), params.x_w - 1u);
    return act_at(x, PIE_FIRE(x_at) + row * params.x_w + col);
}

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(out_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    float v0 = d.lo ? peer_at(uint(d.i)) : 0.0;
    float v1 = d.hi ? peer_at(uint(d.i + 1)) : 0.0;
    duo_put(out_, PIE_FIRE(out_at), d, float2(v0, v1));
}

#elif defined(PIE_CAST_BF16_F32)

// bf16 values widened to f32, a pair per lane.

[[vk::binding(0)]] StructuredBuffer<uint> x;
[[vk::binding(1)]] RWStructuredBuffer<float> o;

struct Params {
    uint n;
    uint x_at;
    uint o_at;
};
PIE_PARAMS_FIRED(2, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(o_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    duo_put(o, PIE_FIRE(o_at), d, duo_in(x, PIE_FIRE(x_at), d));
}

#elif defined(PIE_CAST_I32_F32)

// i32 values converted to f32, a pair per lane.

[[vk::binding(0)]] StructuredBuffer<int> x;
[[vk::binding(1)]] RWStructuredBuffer<float> o;

struct Params {
    uint n;
    uint x_at;
    uint o_at;
};
PIE_PARAMS_FIRED(2, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(o_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    duo_put(o, PIE_FIRE(o_at), d, float2(duo_in(x, PIE_FIRE(x_at), d)));
}

#elif defined(PIE_CAST_F32_I32)

// f32 values truncated to i32, a pair per lane.

[[vk::binding(0)]] StructuredBuffer<float> x;
[[vk::binding(1)]] RWStructuredBuffer<int> o;

struct Params {
    uint n;
    uint x_at;
    uint o_at;
};
PIE_PARAMS_FIRED(2, Params, params);

[shader("compute")]
[numthreads(PIE_GROUP_X, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    Duo d = duo_of(PIE_FLAT_LANE(gid), PIE_FIRE(o_at), PIE_FIRE(n));
    if (!d.lo && !d.hi) {
        return;
    }
    duo_put(o, PIE_FIRE(o_at), d, int2(duo_in(x, PIE_FIRE(x_at), d)));
}

#else
#error "elemwise/pointwise.slang: no kernel selected"
#endif

// pie:instantiate elemwise_pointwise_add_bf16 PIE_ADD=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_add_f32 PIE_ADD=1 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_mul_bf16 PIE_ADD=1 PIE_OP=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_mul_f32 PIE_ADD=1 PIE_OP=1 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_div_bf16 PIE_ADD=1 PIE_OP=2 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_div_f32 PIE_ADD=1 PIE_OP=2 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_mod_bf16 PIE_ADD=1 PIE_OP=3 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_mod_f32 PIE_ADD=1 PIE_OP=3 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_residual_add_bf16 PIE_RESIDUAL_ADD=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_residual_add_f32 PIE_RESIDUAL_ADD=1 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_add_bias_bf16 PIE_ADD_BIAS=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_add_bias_bf16_f32 PIE_ADD_BIAS=1 PIE_GROUP_X=256 PIE_BIAS_F32=1
// pie:instantiate elemwise_pointwise_add_bias_f32 PIE_ADD_BIAS=1 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_add_bias_f32_bf16 PIE_ADD_BIAS=1 PIE_GROUP_X=256 PIE_ACT_F32=1 PIE_BIAS_BF16=1
// pie:instantiate elemwise_pointwise_scale_bf16 PIE_SCALE=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_scale_f32 PIE_SCALE=1 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_scale_read_bf16 PIE_SCALE=1 PIE_GROUP_X=256 PIE_READ=1
// pie:instantiate elemwise_pointwise_silu_scaled_bf16 PIE_SILU_SCALED=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_silu_scaled_f32 PIE_SILU_SCALED=1 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_mul_scalar_stated_bf16 PIE_STATED_SCALAR=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_mul_scalar_stated_f32 PIE_STATED_SCALAR=1 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_silu_scaled_stated_bf16 PIE_STATED_SCALAR=1 PIE_SILU=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_silu_scaled_stated_f32 PIE_STATED_SCALAR=1 PIE_SILU=1 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_tanh_bf16 PIE_TANH=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_tanh_f32 PIE_TANH=1 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_sqrt_bf16 PIE_SQRT=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_sqrt_f32 PIE_SQRT=1 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_gelu_bf16 PIE_GELU=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_gelu_f32 PIE_GELU=1 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_gelu_tanh_bf16 PIE_GELU=1 PIE_TANH_APPROX=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_gelu_tanh_f32 PIE_GELU=1 PIE_TANH_APPROX=1 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_snake_bf16 PIE_SNAKE=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_snake_f32 PIE_SNAKE=1 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_cast_f32_to_bf16 PIE_CAST=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_cast_bf16_to_f32 PIE_CAST_BF16_F32=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_cast_i32_to_f32 PIE_CAST_I32_F32=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_cast_f32_to_i32 PIE_CAST_F32_I32=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_clamp_bf16 PIE_CLAMP=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_clamp_learned_bf16 PIE_CLAMP=1 PIE_GROUP_X=256 PIE_LEARNED=1
// pie:instantiate elemwise_pointwise_sigmoid_mul_bf16 PIE_SIGMOID_MUL=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_binary_broadcast_f32_f32_f32 PIE_BINARY_BROADCAST=1 PIE_GROUP_X=256 PIE_X_F32=1 PIE_Y_F32=1 PIE_Z_F32=1
// pie:instantiate elemwise_pointwise_binary_broadcast_bf16_bf16_bf16 PIE_BINARY_BROADCAST=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_binary_broadcast_f32_bf16_f32 PIE_BINARY_BROADCAST=1 PIE_GROUP_X=256 PIE_X_F32=1 PIE_Z_F32=1
// pie:instantiate elemwise_pointwise_binary_broadcast_bf16_f32_f32 PIE_BINARY_BROADCAST=1 PIE_GROUP_X=256 PIE_Y_F32=1 PIE_Z_F32=1
// pie:instantiate elemwise_pointwise_binary_broadcast_bf16_bf16_f32 PIE_BINARY_BROADCAST=1 PIE_GROUP_X=256 PIE_Z_F32=1
// pie:instantiate elemwise_pointwise_binary_broadcast_f32_f32_bf16 PIE_BINARY_BROADCAST=1 PIE_GROUP_X=256 PIE_X_F32=1 PIE_Y_F32=1
// pie:instantiate elemwise_pointwise_binary_broadcast_f32_bf16_bf16 PIE_BINARY_BROADCAST=1 PIE_GROUP_X=256 PIE_X_F32=1
// pie:instantiate elemwise_pointwise_binary_broadcast_bf16_f32_bf16 PIE_BINARY_BROADCAST=1 PIE_GROUP_X=256 PIE_Y_F32=1
// pie:instantiate elemwise_pointwise_binary_broadcast_i32_i32_i32 PIE_BINARY_BROADCAST=1 PIE_GROUP_X=256 PIE_I32=1
// pie:instantiate elemwise_pointwise_unary_op_f32 PIE_UNARY_OP=1 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_unary_op_bf16 PIE_UNARY_OP=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_select_f32_f32 PIE_SELECT=1 PIE_GROUP_X=256 PIE_COND_F32=1 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_select_f32_bf16 PIE_SELECT=1 PIE_GROUP_X=256 PIE_COND_F32=1
// pie:instantiate elemwise_pointwise_select_bf16_f32 PIE_SELECT=1 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_select_bf16_bf16 PIE_SELECT=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_reduce_f32 PIE_REDUCE=1 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_reduce_bf16 PIE_REDUCE=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_fill_f32 PIE_FILL=1 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_fill_bf16 PIE_FILL=1 PIE_GROUP_X=256
// pie:instantiate elemwise_pointwise_iota_f32 PIE_IOTA=1 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_peer_f32 PIE_PEER=1 PIE_GROUP_X=256 PIE_ACT_F32=1
// pie:instantiate elemwise_pointwise_peer_bf16 PIE_PEER=1 PIE_GROUP_X=256
