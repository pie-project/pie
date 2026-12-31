#ifndef PIE_KV_PAGE_H
#define PIE_KV_PAGE_H
#include <metal_stdlib>
using namespace metal;

// An attention's window word: `extent` where its rows are causal (0: no
// window), else `-1 - (extent | (ahead + 1) << 16)`, the high half 0 where a
// row reads every key its lane holds past its own.
inline int pie_window_extent(int word) { return word < 0 ? ((-1 - word) & 0xffff) : word; }

// The last key the row at `pos` reads, of a lane whose last is `held`, where
// the row reads past its own.
inline int pie_window_last(int word, int pos, int held) {
  const int ahead = word < 0 ? ((-1 - word) >> 16) : 0;
  return ahead > 0 ? min(held, pos + ahead - 1) : held;
}

// Where a paged kv plane keeps token `off` of page `page`:
//
//   plane + page * page_stride + off * row                   (bytes)
//
// `page_stride` is the pool's, per plane: a plane that is its own buffer of
// `page_size`-row pages has `page_stride = page_size * row`; a page that
// holds every layer's rows (layer-major) has a wider stride, and the pool
// binds each layer's plane at its offset into page 0, so `plane` already
// points at that layer's rows. The offsets stay in the arguments (always 0,
// `kernels_metal::tensor::PLANE_AT_BINDING`). Every paged kernel takes the
// four as its last arguments, in this order.
// The page strides as function constants where the pipeline was specialized
// on them (`Fire::page_strides`): fixed for a loaded model, so a kernel
// folds them; else the arguments' runtime values.
constant ulong pie_fc_k_page [[function_constant(0)]];
constant ulong pie_fc_v_page [[function_constant(1)]];
constant bool pie_fc_pages = is_function_constant_defined(pie_fc_k_page) &&
                             is_function_constant_defined(pie_fc_v_page);

// A pool past one buffer's length spans as many buffers as it takes
// (`backend-metal`'s `store::pool`): a page id then names its buffer in the
// bits over `pie_fc_part_shift` (the bits that count the buffers, under the
// sign bit, so every id stays a non-negative `int` in the page tables) and
// its page in that buffer under them. A kernel reaches a page through the
// buffer that holds it: a page in the first through the plane it binds
// there, a page in buffer `b` through `b`'s own GPU address, at the plane's
// place in it (the plane's address less the first buffer's,
// `pie_fc_part_base`). Never the plane plus the buffers' distance: on
// Apple10 (M5 Max) an access the compiler bases on a pointer into one
// buffer but whose address lies in another runs at a fraction of the rate
// (a sliding attention over pages in the second buffer took 2.6 times as
// long as through that buffer's own address).
//
// The addresses of buffers 1 to 3 are function constants
// (`pie_fc_part_1` .. `pie_fc_part_3`), picked by compares the compiler
// folds. Only a pool of more than four buffers reads an address from
// memory: entry `b` of the table at device address `pie_fc_part_table`, a
// buffer of its own outside the pool, 0 (and the read compiled away) for
// four or fewer. A read from memory anywhere on a page's way costs every
// page, taken or not: with that read on the way to buffers past the second,
// Gemma4's d256 prompt attention over a pool of two buffers ran 15% slower
// than over one, even with every page in the first (M5 Max); with constants
// alone it runs as fast. Function constants, fixed for a load, so a pool of
// one buffer compiles to `plane + page * stride`, bit for bit.
constant bool pie_fc_pool_split [[function_constant(2)]];
constant uint pie_fc_part_shift [[function_constant(3)]];
constant ulong pie_fc_part_table [[function_constant(4)]];
constant ulong pie_fc_part_base [[function_constant(5)]];
constant ulong pie_fc_part_1 [[function_constant(9)]];
constant ulong pie_fc_part_2 [[function_constant(10)]];
constant ulong pie_fc_part_3 [[function_constant(11)]];
constant bool pie_pool_split =
    is_function_constant_defined(pie_fc_pool_split) && pie_fc_pool_split;

// A page id names a slot (`backend-metal`'s `store::pool::PageIds`): under
// its buffer, its slot in the buffer where every paged shape's slots tile a
// chunk, else its chunk in the buffer over `pie_fc_slot_shift` bits and its
// index in that chunk under them, a chunk being `pie_fc_chunk_bytes`. Load
// constants: a pool whose slots tile its chunks compiles to `page * stride`.
constant bool pie_fc_slot_split [[function_constant(6)]];
constant uint pie_fc_slot_shift [[function_constant(7)]];
constant ulong pie_fc_chunk_bytes [[function_constant(8)]];
constant bool pie_slot_split =
    is_function_constant_defined(pie_fc_slot_split) && pie_fc_slot_split;

// Where page `page` starts in its buffer's plane, in units of `unit` bytes
// (an element's, or 1 for bytes): `stride` units a page (a slot).
inline ulong pie_page_in_part(uint page, ulong stride, ulong unit) {
  if (!pie_pool_split && !pie_slot_split) {
    return ulong(page) * stride;
  }
  const uint local = pie_pool_split ? page & ((1u << pie_fc_part_shift) - 1u) : page;
  return pie_slot_split
             ? ulong(local >> pie_fc_slot_shift) * (pie_fc_chunk_bytes / unit) +
                   ulong(local & ((1u << pie_fc_slot_shift) - 1u)) * stride
             : ulong(local) * stride;
}

// The GPU address of buffer `part` (past the first) of a split pool.
inline ulong pie_part_address(uint part) {
  if (pie_fc_part_table == 0ul || part < 4u) {
    return part == 1u ? pie_fc_part_1 : part == 2u ? pie_fc_part_2 : pie_fc_part_3;
  }
  return reinterpret_cast<const device ulong*>(pie_fc_part_table)[part];
}

// The plane `plane` (bound in the first buffer) where page `page`'s buffer
// holds it: `plane` itself for the first buffer, else the same place in the
// page's buffer, reached from that buffer's own address.
template <typename P>
inline P pie_page_plane(P plane, uint page) {
  if (!pie_pool_split) {
    return plane;
  }
  // The first buffer's test masks the part's bits rather than comparing the
  // shifted part with 0: on M5 the shifted form costs d256 sdpa ~13% at a
  // part shift of 30 (a two-buffer pool), in pages of the first buffer too.
  if ((page & ~((1u << pie_fc_part_shift) - 1u)) == 0u) {
    return plane;
  }
  const uint part = page >> pie_fc_part_shift;
  return reinterpret_cast<P>(pie_part_address(part) +
                             (reinterpret_cast<ulong>(plane) - pie_fc_part_base));
}

// Where page `page` starts: `plane` a plane bound in the first buffer,
// `stride` units of `unit` bytes a page, through the buffer that holds it.
template <typename P>
inline P pie_page(P plane, uint page, ulong stride, ulong unit) {
  return pie_page_plane(plane, page) + pie_page_in_part(page, stride, unit);
}

// A place `at` units into page `page` as one word, for a kernel that stages
// places in threadgroup memory: its offset from `plane` where the pool is
// one buffer (as ever), else its address, which `pie_page_word_at` turns
// back into a pointer based in the buffer that holds it.
template <typename P>
inline ulong pie_page_word(P plane, uint page, ulong stride, ulong unit, ulong at) {
  if (!pie_pool_split) {
    return pie_page_in_part(page, stride, unit) + at;
  }
  return reinterpret_cast<ulong>(pie_page(plane, page, stride, unit) + at);
}

template <typename P>
inline P pie_page_word_at(P plane, ulong word) {
  if (!pie_pool_split) {
    return plane + word;
  }
  return reinterpret_cast<P>(word);
}

struct pie_kv_layout {
  ulong k_page;
  ulong v_page;
  ulong k_offset;
  ulong v_offset;
};

#define PIE_KV_LAYOUT_TYPES                                                    \
  const constant ulong&, const constant ulong&, const constant ulong&,         \
      const constant ulong&,

#define PIE_KV_LAYOUT_ARGS pie_kv_layout{k_page_stride, v_page_stride, k_offset, v_offset}

// A plane's rows: the pool binds each plane at its offset into a page
// (`setBuffer:offset:`), so a kernel reads it from 0 and the `offset`
// argument is always 0. Applying a runtime offset in every paged kernel cost
// paged decode attention ~2% of a gemma-4-e4b decode token (M1 Max).
template <typename T>
inline const device T* pie_kv_plane(const device T* plane, ulong offset) {
  (void)offset;
  return plane;
}

template <typename T>
inline device T* pie_kv_plane(device T* plane, ulong offset) {
  (void)offset;
  return plane;
}

// Whether a masked row admits key `kp`. A row's mask speaks of the slots from
// its lane's committed boundary `origin` on: every key below it is committed
// and read under the model's own bounds alone, and the plane's column `c` is
// key `origin + c`, bit `c % 8` of the row's byte `c / 8` (a row `stride`
// columns, a whole number of words). A row's mask word packs its enable flag
// (bits 0-1: 1 masked, 2 wide) and `origin` (bits 2-31).
inline bool pie_mask_admits(const device uchar* plane, uint stride, uint origin, uint row,
                            uint kp) {
  if (kp < origin) return true;
  const uint column = kp - origin;
  return column < stride &&
         ((plane[ulong(row) * ulong(stride >> 3) + (column >> 3)] >> (column & 7)) & 1) != 0;
}

// The last key any of the rows `[from, to)` admits, none past `held`, their
// lane's last cell: a page's cells past those written, which every row's mask
// drops, hold anything, and a kernel that scales a dropped key's value by zero
// must not read them.
inline int pie_last_admitted(const device uchar* plane, uint stride, const device uint* words,
                             int from, int to, int held) {
  for (; held > 0; --held)
    for (int row = from; row < to; ++row)
      if ((words[row] & 3u) == 0 ||
          pie_mask_admits(plane, stride, words[row] >> 2, uint(row), uint(held)))
        return held;
  return held;
}
#endif
