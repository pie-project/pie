#include "prim/pair.slang"
#include "prim/params.slang"

// T5's bucketed relative bias (`elemwise.relative_bucket_bias`): each head's
// row, in f32, over the distances `-(max_len - 1) ..= max_len - 1`, a
// distance a lane and a head a grid row, each reading its bucket's row of the
// embedding (`PIE_ACT`, `[num_buckets, heads]`).

[[vk::binding(0)]] StructuredBuffer<PIE_ACT> embedding;
[[vk::binding(1)]] RWStructuredBuffer<float> o;

struct Params {
    int heads;
    int max_len;
    int num_buckets;
    int bidirectional;
    // ln(max_distance / a direction's exact buckets)
    float log_ratio;
};
PIE_PARAMS(2, Params, params);

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    int span = 2 * params.max_len - 1;
    int c = int(gid.x);
    if (c >= span) {
        return;
    }
    int d = c - (params.max_len - 1);
    int buckets = params.bidirectional != 0 ? params.num_buckets / 2 : params.num_buckets;
    int first = params.bidirectional != 0 && d > 0 ? buckets : 0;
    int n = params.bidirectional != 0 ? abs(d) : max(-d, 0);
    int exact = buckets / 2;
    int bucket = n;
    if (n >= exact) {
        float at = log(float(n) / float(exact)) / params.log_ratio * float(buckets - exact);
        // A power of two's log is a whole bucket, which a GPU's rounds under.
        bucket = min(exact + int(at + 1.0e-5), buckets - 1);
    }
    uint head = gid.y;
    o[head * uint(span) + gid.x] =
        act_at(embedding, uint(first + bucket) * uint(params.heads) + head);
}

// pie:instantiate elemwise_bucket_bias_bf16
// pie:instantiate elemwise_bucket_bias_f32 PIE_ACT_F32=1
