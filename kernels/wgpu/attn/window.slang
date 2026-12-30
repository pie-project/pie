#include "prim/bf16.slang"
#include "prim/clip.slang"
#include "prim/params.slang"

// Attention of each voxel over the box of cells around it, a head of `PIE_H`
// channels: along an axis of n cells, cell i reads w = min(window, n) of them
// from clamp(i - window / 2, 0, n - w) on.
//
// A workgroup is a head of `THREADS` rows one after another, a thread a row.
// Rows of one line of a clip (one frame, one height) read the same lines of
// keys, a few cells apart: the group lays each line's cells its rows reach in
// its own memory once, and each thread walks its own window of them. Rows of
// several lines are taken a line at a time. A thread's keys are walked in
// their rows' order whatever group it is in. A row no clip holds is another
// lane's: unwritten.

#define THREADS 32
#define WORDS (PIE_H / 2)
// The cells of a line its rows reach: windows of at most `PIE_W`.
#define REACH (THREADS + PIE_W - 1)

[[vk::binding(0)]] StructuredBuffer<uint> q;
[[vk::binding(1)]] StructuredBuffer<uint> k;
[[vk::binding(2)]] StructuredBuffer<uint> v;
[[vk::binding(3)]] RWStructuredBuffer<uint> o;
[[vk::binding(4)]] StructuredBuffer<int> grid;

struct Params {
    uint channels;
    uint clips;
    int window_t;
    int window_h;
    int window_w;
    float sm_scale;
    uint rows;
    uint row_span;
    // The first row this fire makes.
    uint first;
    // The rectangles' row 0 in `grid`'s fire-wide rows.
    int base;
};
PIE_PARAMS_FIRED(5, Params, params);

groupshared uint window_k[REACH * WORDS];
groupshared uint window_v[REACH * WORDS];
groupshared int window_line[THREADS];
groupshared int window_from[THREADS];
// Of the line being read: the first key row of its box, the lines and frames
// of the box, the rows between two, the first cell and the cells to lay.
groupshared int window_at;
groupshared int window_lines;
groupshared int window_frames;
groupshared int window_width;
groupshared int window_plane;
groupshared int window_first;
groupshared int window_cells;
// The first thread of the line being read, `THREADS` past the last.
groupshared int window_next;

float2 pair_of(uint word) {
    return float2(bf16_to_f32(word & 0xffffu), bf16_to_f32(word >> 16));
}

int box_from(int i, int n, int window) {
    return clamp(i - window / 2, 0, n - min(window, n));
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    int tid = int(local.x);
    uint run = clip_row(group, PIE_FIRE(row_span));
    uint row = PIE_FIRE(first) + run * THREADS + local.x;
    uint head = group.x * PIE_H;

    // Where the row lies, and its window's first cell: a line is told from
    // another by its first row.
    Clip g;
    g.t = 0;
    g.h = 0;
    g.w = 0;
    g.off = 0;
    Voxel at;
    at.t = 0;
    at.h = 0;
    at.w = 0;
    int clip = -1;
    if (row < PIE_FIRE(rows)) {
        clip = clip_of(grid, int(PIE_FIRE(clips)), int(row) + PIE_FIRE(base), g);
        if (clip >= 0) {
            g.off -= PIE_FIRE(base);
            at = unravel(g, int(row) - g.off);
        }
    }
    bool held = clip >= 0;
    int line = held ? int(row) - at.w : -1;
    int from = held ? box_from(at.w, g.w, params.window_w) : 0;
    int width = held ? min(params.window_w, g.w) : 0;
    window_line[tid] = line;
    window_from[tid] = from;

    float query[PIE_H];
    float acc[PIE_H];
    for (uint i = 0; i < PIE_H; i += 2) {
        float2 pair = float2(0.0);
        if (held) {
            pair = pair_of(q[(row * params.channels + head + i) >> 1]);
        }
        query[i] = pair.x;
        query[i + 1] = pair.y;
        acc[i] = 0.0;
        acc[i + 1] = 0.0;
    }
    float most = -3.0e38;
    float sum = 0.0;
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0) {
        int next = 0;
        while (next < THREADS && window_line[next] < 0) {
            next++;
        }
        window_next = next;
    }
    GroupMemoryBarrierWithGroupSync();
    for (int turn = 0; turn < THREADS; turn++) {
        int lead = workgroupUniformLoad(window_next);
        if (lead >= THREADS) {
            break;
        }
        // Every thread has read whose turn it is before the lead writes the next one's.
        GroupMemoryBarrierWithGroupSync();
        if (tid == lead) {
            int last = lead;
            while (last + 1 < THREADS && window_line[last + 1] == line) {
                last++;
            }
            int t = box_from(at.t, g.t, params.window_t);
            int h = box_from(at.h, g.h, params.window_h);
            window_at = ravel(g, t, h, 0);
            window_frames = min(params.window_t, g.t);
            window_lines = min(params.window_h, g.h);
            window_width = g.w;
            window_plane = clip_plane(g);
            window_first = from;
            window_cells = window_from[last] + width - from;
            int next = last + 1;
            while (next < THREADS && window_line[next] < 0) {
                next++;
            }
            window_next = next;
        }
        GroupMemoryBarrierWithGroupSync();
        int frames = workgroupUniformLoad(window_frames);
        int lines = workgroupUniformLoad(window_lines);
        int cells = workgroupUniformLoad(window_cells);
        int first = window_first;
        int corner = window_at + first;
        int by_line = window_width;
        int by_frame = window_plane;
        bool mine = held && line == window_line[lead];

        for (int box = 0; box < frames * lines; box++) {
            int key = corner + box / lines * by_frame + box % lines * by_line;
            uint words = params.channels >> 1;
            for (int n = tid; n < cells * WORDS; n += THREADS) {
                uint word = uint(key + n / WORDS) * words + (head >> 1) + uint(n % WORDS);
                window_k[n] = k[word];
                window_v[n] = v[word];
            }
            GroupMemoryBarrierWithGroupSync();
            if (mine) {
                for (int n = 0; n < width; n++) {
                    int cell = (from - first + n) * WORDS;
                    float dot = 0.0;
                    for (int i = 0; i < WORDS; i++) {
                        float2 pair = pair_of(window_k[cell + i]);
                        dot += query[2 * i] * pair.x + query[2 * i + 1] * pair.y;
                    }
                    float score = dot * params.sm_scale;
                    float widened = max(most, score);
                    float rescale = exp(most - widened);
                    float weight = exp(score - widened);
                    for (int i = 0; i < WORDS; i++) {
                        float2 pair = pair_of(window_v[cell + i]);
                        acc[2 * i] = acc[2 * i] * rescale + weight * pair.x;
                        acc[2 * i + 1] = acc[2 * i + 1] * rescale + weight * pair.y;
                    }
                    sum = sum * rescale + weight;
                    most = widened;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (held) {
        uint word = (row * params.channels + head) >> 1;
        for (uint i = 0; i < WORDS; i++) {
            o[word + i] = pack_bf16(acc[2 * i] / sum, acc[2 * i + 1] / sum);
        }
    }
}

// pie:instantiate attn_window_bf16_h_8 PIE_H=8 PIE_W=11
// pie:instantiate attn_window_bf16_h_32 PIE_H=32 PIE_W=11
// pie:instantiate attn_window_bf16_h_64 PIE_H=64 PIE_W=11
