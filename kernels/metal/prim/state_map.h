#ifndef PIE_STATE_MAP_H
#define PIE_STATE_MAP_H
#include <metal_stdlib>
using namespace metal;
#include "kv_page.h"

// How a fixed state bank is addressed: through a segment table and a chunk id
// per piece of each lane's record, never as `slot * stride` into one slab.
//
// `map` is a small device table of ulongs, in elements of the bank it rides
// with (the bound bank pointer, in the pool's first buffer, is the origin of
// the first segment; a segment past it lies in a buffer of its own, from the
// bank's place there, `pie_state_bank`):
//
//   [0] slot_stride   elements from one slot of a chunk to the next
//   [1] chunk_slots   slots one chunk holds
//   [2] chunk_stride  elements from one chunk of a segment to the next
//   [3] seg_chunks    chunks one segment holds
//   [4] piece_atoms   atoms one piece of a record holds (a head of GDN, KDA
//                     or Mamba-2, a channel of a conv, a frame of a frame
//                     cache); a piece never cuts an atom
//   [5] pieces        pieces one record is cut into
//   [6] [7] [8]       chunk_slots, seg_chunks and piece_atoms as divisor
//                     words (`kernels_metal::tensor::divisor_word`): every
//                     division a lookup takes is a multiply-high and two
//                     shifts, not a runtime integer division
//   [9 + s]           segment s's first element in its buffer
//
// A record's ids are `pieces` consecutive ids, one a piece: a lane's row of
// the slot table is `slots + lane * pieces`, a snapshot's
// `snap + PIE_RS_SNAPSHOTS + n * pieces`.
//
// The degenerate table, `{stride, 1, stride, ~0u, ~0u, 1, ..., 0}` (one segment,
// a chunk a slot, one piece a record), puts slot `id` at `id * stride` with
// its atoms in order: the slab every kernel read before, bit for bit.

#define PIE_STATE_MAP_HEAD 9

// `n / d` from `d`'s divisor word (exact for every `n`).
inline uint pie_div(uint n, ulong word) {
  const uint t = mulhi(n, uint(word));
  return (t + ((n - t) >> (uint(word >> 32) & 0xffu))) >> (uint(word >> 40) & 0xffu);
}

inline uint pie_state_pieces(const device ulong* map) {
  return uint(map[5]);
}

inline uint pie_state_piece_atoms(const device ulong* map) {
  return uint(map[4]);
}

// A record bank's place in the buffer that holds segment `seg`: `bank`
// itself (bound in the pool's first buffer) for the first, else the same
// place in that segment's buffer, reached from the buffer's own GPU address
// (`kv_page.h`'s `pie_part_address`). A pool past one buffer's length lays
// a segment a buffer; never the bank plus the buffers' distance, which on
// Apple10 (M5 Max) runs at a fraction of the rate (`kv_page.h`). A pool of
// one buffer compiles to `bank`, bit for bit.
template <typename P>
inline P pie_state_bank(P bank, uint seg) {
  if (!pie_pool_split || seg == 0u) {
    return bank;
  }
  return reinterpret_cast<P>(pie_part_address(seg) +
                             (reinterpret_cast<ulong>(bank) - pie_fc_part_base));
}

// Where slot `id` lies: its segment and its first element in that
// segment's buffer, from the bank's place there.
struct pie_state_place {
  uint seg;
  ulong at;
};

inline pie_state_place pie_state_find(const device ulong* map, uint id) {
  const uint chunk = pie_div(id, map[6]);
  const uint seg = pie_div(chunk, map[7]);
  return pie_state_place{seg, map[PIE_STATE_MAP_HEAD + seg] +
                                  ulong(chunk - seg * uint(map[3])) * map[2] +
                                  ulong(id - chunk * uint(map[1])) * map[0]};
}

// The first element of the slot `id` names, in `bank`.
template <typename P>
inline P pie_state_slot(P bank, const device ulong* map, uint id) {
  const pie_state_place place = pie_state_find(map, id);
  return pie_state_bank(bank, place.seg) + place.at;
}

// The first element of atom `atom` (each `atom_elems` long, atoms outermost
// in a piece) of the record whose piece ids start at `ids`, in `bank`.
template <typename P, typename I>
inline P pie_state_atom(P bank, const device ulong* map, const device I* ids, uint atom,
                        ulong atom_elems) {
  const uint piece = pie_div(atom, map[8]);
  return pie_state_slot(bank, map, uint(ids[piece])) +
         ulong(atom - piece * pie_state_piece_atoms(map)) * atom_elems;
}

// Where atom `atom` of a record whose atom axis is innermost (a conv's
// `[history][channels]`) sits: the piece's place, the piece's row pitch in
// atoms and the atom's column in it. A piece of a record with `atoms` atoms
// in all is `[rows][min(piece_atoms, atoms)]`; `pie_state_at` finds the
// piece in a bank.
struct pie_state_column {
  pie_state_place place;
  uint pitch;
  uint col;
};

template <typename I>
inline pie_state_column pie_state_inner(const device ulong* map, const device I* ids, uint atom,
                                        uint atoms) {
  const uint per = pie_state_piece_atoms(map);
  const uint piece = pie_div(atom, map[8]);
  return pie_state_column{pie_state_find(map, uint(ids[piece])), min(per, atoms),
                          atom - piece * per};
}

// The first element of `column`'s piece in `bank`.
template <typename P>
inline P pie_state_at(P bank, pie_state_column column) {
  return pie_state_bank(bank, column.place.seg) + column.place.at;
}

// A lane's row of a snapshot table: `PIE_RS_SNAPSHOTS` rows into the lane,
// then that many records' piece ids.
inline uint pie_state_snap_row(const device ulong* map) {
  return 1 + pie_state_pieces(map);
}
#endif
