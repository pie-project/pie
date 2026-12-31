#pragma once

// The chunk pool as a kernel reads it (SPEC 10, 11): one address space of
// up to four segments, each its own buffer (Vulkan and WebGPU bind no buffer
// past their binding limit, so a pool is cut into segments no larger), a
// chunk never straddling two. A kernel names a pool element by its virtual
// index, `segment * seg + local`: `base + slot * stride + offset` with the
// slot's chunk anywhere in the pool.
//
// The segments sit at four consecutive bindings after the kernel's own
// buffers (a segment the pool does not have is bound to the engine's dummy);
// one binding a segment, chosen by comparisons, since WGSL has no arrays of
// buffers. Offsets and strides come from the host in u32 words; a kernel
// reading bf16 halves scales them by 2.
//
//   PIE_POOL_SEGMENTS(StructuredBuffer, uint16_t, 9)
//   ... Params with `uint seg_words; uint k_origin; ...`, PIE_PARAMS ...
//   PIE_POOL_READ(uint16_t, 2u * params.seg_words)
//   PIE_POOL_VIEW_RO(k_pages, uint16_t, 2u * params.k_origin)
//
// after which `k_pages[i]` reads virtual element `k_origin + i`.

// `PIE_POOL_SEG_COUNT=1` (a WGSL form the build adds for an adapter that
// binds a stage too few storage buffers for four): the pool is one segment
// at `binding_`, the others name it, and the host lays the pool whole in it:
// a virtual index is its own, and nothing below compares it.
#ifndef PIE_POOL_SEG_COUNT
#define PIE_POOL_SEG_COUNT 4
#endif
#if PIE_POOL_SEG_COUNT == 1
#define PIE_POOL_SEGMENTS(access_, type_, binding_) \
    [[vk::binding(binding_)]] access_<type_> pie_seg0;
#define pie_seg1 pie_seg0
#define pie_seg2 pie_seg0
#define pie_seg3 pie_seg0
#else
#define PIE_POOL_SEGMENTS(access_, type_, binding_) \
    [[vk::binding(binding_)]] access_<type_> pie_seg0; \
    [[vk::binding(binding_ + 1)]] access_<type_> pie_seg1; \
    [[vk::binding(binding_ + 2)]] access_<type_> pie_seg2; \
    [[vk::binding(binding_ + 3)]] access_<type_> pie_seg3;
#endif

// A segment's word read and written: an includer whose segments are atomic
// states its own.
#ifndef PIE_POOL_LOAD
#define PIE_POOL_LOAD(word_) word_
#define PIE_POOL_STORE(word_, x_) word_ = x_
#endif

#if PIE_POOL_SEG_COUNT == 1
#define PIE_POOL_READ(type_, seg_) \
    type_ pie_pool_get(uint v) { return PIE_POOL_LOAD(pie_seg0[v]); } \
    void pie_pool_at(uint v, out uint seg, out uint local) { \
        seg = 0u; \
        local = v; \
    } \
    void pie_pool_find(uint v, out uint seg, out uint local) { \
        seg = 0u; \
        local = v; \
    } \
    struct pie_pool_chain_ro { \
        __subscript(uint i)->type_ { \
            get { return pie_pool_get(i); } \
        } \
    }; \
    static pie_pool_chain_ro pie_pool_chain;
#else
#define PIE_POOL_READ(type_, seg_) \
    type_ pie_pool_get(uint v) { \
        uint s = (seg_); \
        if (v < s) { return PIE_POOL_LOAD(pie_seg0[v]); } \
        v -= s; \
        if (v < s) { return PIE_POOL_LOAD(pie_seg1[v]); } \
        v -= s; \
        if (v < s) { return PIE_POOL_LOAD(pie_seg2[v]); } \
        return PIE_POOL_LOAD(pie_seg3[v - s]); \
    } \
    /* The segment virtual element `v` lies in, and its index there: what */ \
    /* `pie_pool_get` reads, found once for a span inside one segment. */ \
    void pie_pool_at(uint v, out uint seg, out uint local) { \
        uint s = (seg_); \
        seg = 0u; \
        if (PIE_POOL_CHAINED) { \
            local = v; \
            return; \
        } \
        if (v >= s) { \
            v -= s; \
            seg = 1u; \
            if (v >= s) { \
                v -= s; \
                seg = 2u; \
                if (v >= s) { \
                    v -= s; \
                    seg = 3u; \
                } \
            } \
        } \
        local = v; \
    } \
    /* `pie_pool_at` on every target, WGSL too: for `PIE_POOL_BRANCH`. */ \
    void pie_pool_find(uint v, out uint seg, out uint local) { \
        uint s = (seg_); \
        seg = 0u; \
        if (v >= s) { \
            v -= s; \
            seg = 1u; \
            if (v >= s) { \
                v -= s; \
                seg = 2u; \
                if (v >= s) { \
                    v -= s; \
                    seg = 3u; \
                } \
            } \
        } \
        local = v; \
    } \
    struct pie_pool_chain_ro { \
        __subscript(uint i)->type_ { \
            get { return pie_pool_get(i); } \
        } \
    }; \
    static pie_pool_chain_ro pie_pool_chain;
#endif

// `body_(buffer)` with the segment `seg_` names as `buffer`: a span that
// lies in one segment (a page never straddles a chunk, nor a chunk two
// segments) reads it with no comparison chain an element. WGSL reads the
// four bindings slower through a branch than through the chain an element,
// so there `pie_pool_at` keeps the virtual index and the body reads the
// chain (`PIE_POOL_ON_RW` for a body that writes too).
#if defined(PIE_WGSL)
#define PIE_POOL_CHAINED true
#define PIE_POOL_ON(seg_, body_) { body_(pie_pool_chain) }
#define PIE_POOL_ON_RW(seg_, body_) { body_(pie_pool_chain_rw) }
#else
#define PIE_POOL_CHAINED false
#define PIE_POOL_ON(seg_, body_) \
    if ((seg_) == 0u) { body_(pie_seg0) } \
    else if ((seg_) == 1u) { body_(pie_seg1) } \
    else if ((seg_) == 2u) { body_(pie_seg2) } \
    else { body_(pie_seg3) }
#define PIE_POOL_ON_RW(seg_, body_) PIE_POOL_ON(seg_, body_)
#endif

// `PIE_POOL_ON` by a branch on every target, its segment from
// `pie_pool_find`: a decode row, a few elements a lane, reads faster so on
// WGSL too (the comparisons once a row, not an element).
#if PIE_POOL_SEG_COUNT == 1
#define PIE_POOL_BRANCH(seg_, body_) { body_(pie_seg0) }
#else
#define PIE_POOL_BRANCH(seg_, body_) \
    if ((seg_) == 0u) { body_(pie_seg0) } \
    else if ((seg_) == 1u) { body_(pie_seg1) } \
    else if ((seg_) == 2u) { body_(pie_seg2) } \
    else { body_(pie_seg3) }
#endif

#if PIE_POOL_SEG_COUNT == 1
#define PIE_POOL_SET(type_, seg_) \
    void pie_pool_set(uint v, type_ x) { PIE_POOL_STORE(pie_seg0[v], x); }
#else
#define PIE_POOL_SET(type_, seg_) \
    void pie_pool_set(uint v, type_ x) { \
        uint s = (seg_); \
        if (v < s) { PIE_POOL_STORE(pie_seg0[v], x); return; } \
        v -= s; \
        if (v < s) { PIE_POOL_STORE(pie_seg1[v], x); return; } \
        v -= s; \
        if (v < s) { PIE_POOL_STORE(pie_seg2[v], x); return; } \
        PIE_POOL_STORE(pie_seg3[v - s], x); \
    }
#endif

#define PIE_POOL_WRITE(type_, seg_) \
    PIE_POOL_SET(type_, seg_) \
    struct pie_pool_chain_rw_t { \
        __subscript(uint i)->type_ { \
            get { return pie_pool_get(i); } \
            set { pie_pool_set(i, newValue); } \
        } \
    }; \
    static pie_pool_chain_rw_t pie_pool_chain_rw;

// A record cut into pieces (SPEC 4: a fixed row larger than a slot is cut on
// its atom axis into equal pieces, each in a slot of its own at one common
// offset). A state kernel's `slots` table holds `params.pieces` units a lane
// or a row, the record's slots in order; this row's piece `p` lies in slot
// `params.piece_first + p`, `params.piece_atoms` atoms a piece. Needs
// `slots` and `params` (`pieces`, `piece_first`, `piece_atoms`,
// `slot_stride`) declared before.
#define PIE_STATE_PIECES \
    uint pie_piece_unit(uint at, uint atom) { \
        return uint(slots[at * params.pieces + params.piece_first + atom / params.piece_atoms]); \
    } \
    /* Atom `atom` (each `elems` long, atoms outermost) of entry `at`'s record. */ \
    uint pie_state_atom(uint at, uint atom, uint elems) { \
        return pie_piece_unit(at, atom) * params.slot_stride + (atom % params.piece_atoms) * elems; \
    } \
    /* Whether entry `at` names no record (a negative unit). */ \
    bool pie_state_none(uint at) { \
        return int(slots[at * params.pieces]) < 0; \
    }

// Snapshots (CONTRACT-BC 16): a lane folding its rows lands the state as
// of up to `PIE_RS_SNAPSHOTS` rows inside it in records of their own.
// `pie_snaps` holds, a lane (from `PIE_FIRE(snap_lane0)`; -1: no snapshots this
// fire), `PIE_RS_SNAPSHOTS` rows into the lane (ascending, a row `<= 0`
// ends them), then each snapshot's record as `params.pieces` units, as a
// `slots` entry holds a record. Needs `pie_snaps` and `params` (`pieces`,
// `piece_first`, `piece_atoms`, `slot_stride`, `snap_lane0`) declared
// before.
#define PIE_RS_SNAPSHOTS 4u
#define PIE_STATE_SNAPSHOTS \
    /* The snapshot lane of request `r`, or -1 where this fire lands none. */ \
    int pie_snap_lane(uint r) { \
        return PIE_FIRE(snap_lane0) >= 0 ? PIE_FIRE(snap_lane0) + int(r) : -1; \
    } \
    uint pie_snap_entry(uint lane) { \
        return lane * PIE_RS_SNAPSHOTS * (1u + params.pieces); \
    } \
    /* Snapshot `n`'s row into lane `lane`, `<= 0` past its last. */ \
    int pie_snap_row(int lane, uint n) { \
        if (lane < 0 || n >= PIE_RS_SNAPSHOTS) { \
            return 0; \
        } \
        return pie_snaps[pie_snap_entry(uint(lane)) + n]; \
    } \
    /* The unit of snapshot `n`'s record that holds atom `atom`. */ \
    uint pie_snap_unit(uint lane, uint n, uint atom) { \
        return uint(pie_snaps[pie_snap_entry(lane) + PIE_RS_SNAPSHOTS + n * params.pieces \
            + params.piece_first + atom / params.piece_atoms]); \
    } \
    /* Atom `atom` (each `elems` long) of snapshot `n`'s record. */ \
    uint pie_snap_atom(uint lane, uint n, uint atom, uint elems) { \
        return pie_snap_unit(lane, n, atom) * params.slot_stride + (atom % params.piece_atoms) * elems; \
    }

// A read-only window on the pool from `origin_` on.
#define PIE_POOL_VIEW_RO(name_, type_, origin_) \
    struct name_##_pool_view { \
        __subscript(uint i)->type_ { \
            get { return pie_pool_get((origin_) + i); } \
        } \
    }; \
    static name_##_pool_view name_;

// A read-write window on the pool from `origin_` on.
#define PIE_POOL_VIEW(name_, type_, origin_) \
    struct name_##_pool_view { \
        __subscript(uint i)->type_ { \
            get { return pie_pool_get((origin_) + i); } \
            set { pie_pool_set((origin_) + i, newValue); } \
        } \
    }; \
    static name_##_pool_view name_;
