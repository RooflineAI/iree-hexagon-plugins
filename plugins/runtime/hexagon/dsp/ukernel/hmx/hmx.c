// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/dsp/ukernel/hmx/api.h"

#include <assert.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hmx_hexagon_protos.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Instruction operands for a full 32x32x32 FP16 HMX tile. These match the
// immediates emitted by hexKL's micro HMX primitive
//   activation Rt: spatial mask plus full input-channel range
//   weight Rt:     dW distance to the last 128 B weight vector
//   convert Rs:    bias set 0, no feedback, clear+swap accumulator
#define HMX_ACT_RT 0x7FFFu
#define HMX_WEI_RT 1920u
#define HMX_CVT_RS 0u
#define HMX_TILE IREE_HEXAGON_HMX_TILE
#define HMX_TILE_BYTES IREE_HEXAGON_HMX_TILE_BYTES
#define HMX_TILE_VECTORS 16u
#define HMX_VECTOR_BYTES 128u

// Lets the optimizer rely on a documented precondition, and checks it in
// builds with assertions. The kernels never check their arguments at runtime
// (the compiler verifies each call against hexagon/CodeGen/IR/
// HmxKernelContracts.h), so a violated precondition is undefined behavior
// with or without this.
#define assert_assume(condition)                                               \
  do {                                                                         \
    assert(condition);                                                         \
    __builtin_assume(condition);                                               \
  } while (0)

// The valid extent of one tile on one axis: 1 to 32 elements.
#define HMX_ASSUME_TILE_EXTENT(extent)                                         \
  do {                                                                         \
    assert_assume((extent) >= 1u);                                             \
    assert_assume((extent) <= HMX_TILE);                                       \
  } while (0)

#define HMX_ASSUME_ALIGNED(pointer, alignment)                                 \
  assert_assume((uintptr_t)(pointer) % (alignment) == 0u)

// A packed grid with `actual_rows` x `actual_cols` valid elements in
// `row_tiles` x `col_tiles` tiles, as checkHmx{Pack,Unpack}KernelCall
// requires.
#define HMX_ASSUME_GRID(batch_count, actual_rows, actual_cols, row_tiles,      \
                        col_tiles)                                             \
  do {                                                                         \
    assert_assume((batch_count) >= 1u);                                        \
    assert_assume((row_tiles) >= 1u);                                          \
    assert_assume((col_tiles) >= 1u);                                          \
    assert_assume((uint64_t)(actual_rows) <=                                   \
                  (uint64_t)(row_tiles) * HMX_TILE);                           \
    assert_assume((uint64_t)(actual_cols) <=                                   \
                  (uint64_t)(col_tiles) * HMX_TILE);                           \
  } while (0)

// The shared preconditions of the unpack kernels (checkHmxUnpackKernelCall).
#define HMX_ASSUME_UNPACK(source, batch_count, source_batch_stride,            \
                          dest_stride, actual_rows, actual_cols, row_tiles,    \
                          col_tiles, mode)                                     \
  do {                                                                         \
    HMX_ASSUME_ALIGNED(source, HMX_TILE_BYTES);                                \
    HMX_ASSUME_GRID(batch_count, actual_rows, actual_cols, row_tiles,          \
                    col_tiles);                                                \
    assert_assume((mode) == IREE_HEXAGON_HMX_UNPACK_ACCUMULATE ||              \
                  (mode) == IREE_HEXAGON_HMX_UNPACK_OVERWRITE);                \
    assert_assume((actual_rows) <= 1u || (dest_stride) >= (actual_cols));      \
    assert_assume((batch_count) == 1u ||                                       \
                  (source_batch_stride) % IREE_HEXAGON_HMX_TILE_ELEMENTS ==    \
                      0u);                                                     \
  } while (0)

// Bias set 0 stores a binary16 scale and a post-scale addend per column.
void iree_hexagon_hmx_acc_setup_read_f16(uint8_t *config, uint32_t bias_bits) {
  HMX_ASSUME_ALIGNED(config, HMX_TILE_BYTES);
  // The aligned 256-byte table has 32 four-byte channel records per vector.
  HVX_Vector *table = (HVX_Vector *)config;
  uint32_t scale_bias = 0x3c00u | (bias_bits << 16);
  table[0] = Q6_V_vsplat_R(scale_bias);
  table[1] = Q6_V_vzero();
  Q6_bias_mxmem2_A(config);
}

void iree_hexagon_hmx_acc_clear_f16(void) { Q6_mxclracc_hf(); }

// Number of valid rows/cols (0..32) of tile `tile` given the actual logical
// extent `actual` of that axis. Tiles beyond `actual` are pure padding.
static inline uint32_t iree_hexagon_hmx_tile_extent(uint32_t actual,
                                                    uint32_t tile) {
  uint32_t base = tile * HMX_TILE;
  if (base >= actual) {
    return 0u;
  }
  uint32_t rem = actual - base;
  return rem < HMX_TILE ? rem : HMX_TILE;
}

//===----------------------------------------------------------------------===//
// Vector access to rows at any address.
//
// Row-major operands (pack sources, unpack destinations) may start anywhere:
// a batch slice of a ragged matrix is not aligned to anything but its element.
// These helpers touch only the one or two aligned 128-byte blocks that hold
// the row, and only change its bytes.
//===----------------------------------------------------------------------===//

// Predicate of lanes [0, n), n in [0, 128]. vsetq takes n modulo 128 and
// vsetq2 maps 0 to all lanes, so each covers one end of the range.
static inline HVX_VectorPred iree_hexagon_hmx_lanes_below(uint32_t n) {
  assert_assume(n <= HMX_VECTOR_BYTES);
  return n == 0u ? Q6_Q_vsetq_R(0) : Q6_Q_vsetq2_R(n);
}

// Returns a vector whose lanes [0, bytes) hold the `bytes` (1 to 128) at `p`.
// The other lanes are unspecified. Loads the aligned blocks of the first and
// the last byte, which are the same block for a short row, so this never reads
// outside the blocks that hold the row and needs no branch.
static inline HVX_Vector iree_hexagon_hmx_load_row(const uint8_t *p,
                                                   uint32_t bytes) {
  assert_assume(bytes >= 1u);
  assert_assume(bytes <= HMX_VECTOR_BYTES);
  const uintptr_t block = ~(uintptr_t)(HMX_VECTOR_BYTES - 1u);
  uintptr_t first = (uintptr_t)p, last = first + bytes - 1u;
  return Q6_V_valign_VVR(*(const HVX_Vector *)(last & block),
                         *(const HVX_Vector *)(first & block), first);
}

// Stores lanes [0, bytes) of `value` to the `bytes` (1 to 128) at `p`, without
// a branch. Writes the aligned blocks of the first and the last byte. If they
// are the same block, both stores write the same lanes of it.
static inline void iree_hexagon_hmx_store_row(uint8_t *p, HVX_Vector value,
                                              uint32_t bytes) {
  assert_assume(bytes >= 1u);
  assert_assume(bytes <= HMX_VECTOR_BYTES);
  const uintptr_t block = ~(uintptr_t)(HMX_VECTOR_BYTES - 1u);
  uintptr_t first = (uintptr_t)p, last = first + bytes - 1u;
  uint32_t begin = (uint32_t)(first & ~block), end = begin + bytes;
  bool crosses = end > HMX_VECTOR_BYTES;
  HVX_Vector rotated = Q6_V_vlalign_VVR(value, value, first);
  // vsetq2 takes its count modulo 128, where 0 is all lanes.
  Q6_vmem_QRIV(Q6_Q_and_QQn(Q6_Q_vsetq2_R(crosses ? HMX_VECTOR_BYTES : end),
                            Q6_Q_vsetq_R(begin)),
               (HVX_Vector *)(first & block), rotated);
  Q6_vmem_QRIV(
      Q6_Q_and_QQn(Q6_Q_vsetq2_R(end), Q6_Q_vsetq_R(crosses ? 0u : begin)),
      (HVX_Vector *)(last & block), rotated);
}

//===----------------------------------------------------------------------===//
// Register transforms of a row pair.
//
// A packed tile holds one vector per row pair, the two rows interleaved. For
// one column tile that is a single vshuff or vdeal of the joined 64-byte rows.
// Two adjacent column tiles share whole 128-byte row vectors:
//
//   row 0: a0 a1 .. a31 | b0 b1 .. b31      left:  a0 c0 a1 c1 .. a31 c31
//   row 1: c0 c1 .. c31 | d0 d1 .. d31      right: b0 d0 b1 d1 .. b31 d31
//
// The transforms see registers only. The loops that apply them state which
// vectors they read before they write.
//===----------------------------------------------------------------------===//

// Packs two row vectors into the left (low) and right (high) tile's vector.
// Shuffling all block sizes from 2 to 64 bytes interleaves the two vectors.
static inline HVX_VectorPair
iree_hexagon_hmx_interleave_row_pair(HVX_Vector row0, HVX_Vector row1) {
  return Q6_W_vshuff_VVR(row1, row0, -2);
}

// The inverse: the left and right tile's vectors to row 0 (low) and 1 (high).
static inline HVX_VectorPair
iree_hexagon_hmx_deinterleave_row_pair(HVX_Vector left, HVX_Vector right) {
  return Q6_W_vdeal_VVR(right, left, -2);
}

// Exchanges the high half of `first` with the low half of `second`, which is
// its own inverse. Turns two row vectors into the joined rows of the left and
// right tile, not interleaved, as the transposed tile kernel takes them.
static inline HVX_VectorPair
iree_hexagon_hmx_exchange_halves(HVX_Vector first, HVX_Vector second) {
  return Q6_W_vshuff_VVR(second, first, -64);
}

// Transposes one tile of joined rows: v[p] holds physical rows 2p and 2p + 1 of
// 32 elements, dest[p] gets logical rows 2p and 2p + 1, interleaved.
//
// With bits from high to low, a source element is at vector c4 c3 c2 c1 and
// lane c0 i4 i3 i2 i1 i0, for physical row c and element i of it. A vdeal of
// two vectors by -4 moves the bit that tells them apart to the top of the lane,
// shifts lane bits 5 to 2 down and moves bit 1 out to the vectors. Doing that
// for c1, c2, c3 and c4 leaves vector i4 i3 i2 i1 and lane c4 c3 c2 c1 c0 i0.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_transpose_joined_rows(HVX_Vector *dest,
                                       HVX_Vector v[HMX_TILE_VECTORS]) {
#pragma clang loop unroll(full)
  for (uint32_t d = 1; d < HMX_TILE_VECTORS; d *= 2u) {
#pragma clang loop unroll(full)
    for (uint32_t p = 0; p < HMX_TILE_VECTORS; ++p) {
      if (p & d)
        continue;
      HVX_VectorPair pair = Q6_W_vdeal_VVR(v[p + d], v[p], -4);
      v[p] = Q6_V_lo_W(pair);
      v[p + d] = Q6_V_hi_W(pair);
    }
  }
#pragma clang loop unroll(full)
  for (uint32_t p = 0; p < HMX_TILE_VECTORS; ++p)
    dest[p] = v[p];
}

// Transposes a tile of joined rows in memory. Reads all of `source` before it
// writes, so `dest` can be any tile, `source` too.
static __attribute__((noinline)) void
iree_hexagon_hmx_transpose_tile(HVX_Vector *dest, const HVX_Vector *source) {
  HVX_Vector v[HMX_TILE_VECTORS];
#pragma clang loop unroll(full)
  for (uint32_t p = 0; p < HMX_TILE_VECTORS; ++p)
    v[p] = source[p];
  iree_hexagon_hmx_transpose_joined_rows(dest, v);
}

// Transposes 32 physical rows of 32 elements, each aligned to its 64 bytes.
// Joins them in registers: storing them first, as for other rows, would make
// the transpose wait for the stores.
static __attribute__((noinline)) void
iree_hexagon_hmx_transpose_half_rows(HVX_Vector *dest, const uint8_t *row,
                                     uint32_t stride_bytes) {
  const uintptr_t block = ~(uintptr_t)(HMX_VECTOR_BYTES - 1u);
  const HVX_VectorPred low =
      iree_hexagon_hmx_lanes_below(HMX_VECTOR_BYTES / 2u);
  HVX_Vector v[HMX_TILE_VECTORS];
#pragma clang loop unroll(full)
  for (uint32_t p = 0; p < HMX_TILE_VECTORS; ++p) {
    uintptr_t row0 = (uintptr_t)row, row1 = row0 + stride_bytes;
    HVX_Vector block0 = *(const HVX_Vector *)(row0 & block);
    HVX_Vector block1 = *(const HVX_Vector *)(row1 & block);
    // Rotate the first row to the low half and the second to the high half.
    v[p] = Q6_V_vmux_QVV(
        low, Q6_V_vror_VR(block0, (uint32_t)row0),
        Q6_V_vror_VR(block1, (uint32_t)row1 + HMX_VECTOR_BYTES / 2u));
    row += 2u * stride_bytes;
  }
  iree_hexagon_hmx_transpose_joined_rows(dest, v);
}

// The transforms above, as a constant argument of the loops that apply them.
typedef enum { HMX_INTERLEAVE, HMX_DEINTERLEAVE, HMX_EXCHANGE } hmx_pair_op_t;

static inline __attribute__((always_inline)) HVX_VectorPair
iree_hexagon_hmx_pair_op(HVX_Vector first, HVX_Vector second,
                         hmx_pair_op_t op) {
  switch (op) {
  case HMX_INTERLEAVE:
    return iree_hexagon_hmx_interleave_row_pair(first, second);
  case HMX_DEINTERLEAVE:
    return iree_hexagon_hmx_deinterleave_row_pair(first, second);
  case HMX_EXCHANGE:
    return iree_hexagon_hmx_exchange_halves(first, second);
  }
}

// How the rows of a source are placed, as a constant argument.
typedef enum {
  HMX_ROWS_ANY,   // 1 to 128 bytes at any address
  HMX_ROWS_WHOLE, // 128 bytes, aligned
  HMX_ROWS_HALF,  // 64 bytes, aligned to 64, for callers that use 64 lanes only
} hmx_rows_t;

// The `bytes` at `p`, then zeros, except for HMX_ROWS_HALF.
static inline __attribute__((always_inline)) HVX_Vector
iree_hexagon_hmx_load_padded_row(const uint8_t *p, uint32_t bytes,
                                 hmx_rows_t kind) {
  if (kind == HMX_ROWS_WHOLE)
    return *(const HVX_Vector *)p;
  if (kind == HMX_ROWS_HALF)
    return Q6_V_vror_VR(
        *(const HVX_Vector *)((uintptr_t)p &
                              ~(uintptr_t)(HMX_VECTOR_BYTES - 1u)),
        (uint32_t)(uintptr_t)p);
  return Q6_V_vmux_QVV(iree_hexagon_hmx_lanes_below(bytes),
                       iree_hexagon_hmx_load_row(p, bytes), Q6_V_vzero());
}

// Applies `op` to `pairs` (at least 2) pairs of vectors. Pair i is loaded from
// load0 and load1 + i * load_step, and its results are stored to store0 and
// store1 + i * store_step, in order. A pair can be stored over itself, but not
// over one that is not loaded yet: three pairs are in flight, one loading, one
// in the transform and one storing. Hexagon clang 19 does not overlap them
// itself, and the plain loop takes twice as long. `kind` and `store_second` are
// constants. Without `store_second`, the second result is dropped.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_run_row_pairs(const uint8_t *load0, const uint8_t *load1,
                               uint32_t load_step, uint8_t *store0,
                               uint8_t *store1, uint32_t store_step,
                               uint32_t pairs, hmx_pair_op_t op,
                               uint32_t load_bytes, hmx_rows_t kind,
                               bool store_second) {
  assert_assume(pairs >= 2u);
  HVX_VectorPair done = iree_hexagon_hmx_pair_op(
      iree_hexagon_hmx_load_padded_row(load0, load_bytes, kind),
      iree_hexagon_hmx_load_padded_row(load1, load_bytes, kind), op);
  load0 += load_step;
  load1 += load_step;
  HVX_Vector first = iree_hexagon_hmx_load_padded_row(load0, load_bytes, kind);
  HVX_Vector second = iree_hexagon_hmx_load_padded_row(load1, load_bytes, kind);
  for (uint32_t pair = 2; pair < pairs; ++pair) {
    load0 += load_step;
    load1 += load_step;
    HVX_VectorPair next = iree_hexagon_hmx_pair_op(first, second, op);
    first = iree_hexagon_hmx_load_padded_row(load0, load_bytes, kind);
    *(HVX_Vector *)store0 = Q6_V_lo_W(done);
    second = iree_hexagon_hmx_load_padded_row(load1, load_bytes, kind);
    if (store_second)
      *(HVX_Vector *)store1 = Q6_V_hi_W(done);
    done = next;
    store0 += store_step;
    if (store_second)
      store1 += store_step;
  }
  *(HVX_Vector *)store0 = Q6_V_lo_W(done);
  if (store_second)
    *(HVX_Vector *)store1 = Q6_V_hi_W(done);
  done = iree_hexagon_hmx_pair_op(first, second, op);
  *(HVX_Vector *)(store0 + store_step) = Q6_V_lo_W(done);
  if (store_second)
    *(HVX_Vector *)(store1 + store_step) = Q6_V_hi_W(done);
}

//===----------------------------------------------------------------------===//
// Pack.
//===----------------------------------------------------------------------===//

static void iree_hexagon_hmx_zero_tile(HVX_Vector *packed) {
  for (uint32_t q = 0; q < HMX_TILE_VECTORS; ++q) {
    packed[q] = Q6_V_vzero();
  }
}

// Packs `rows` (1 to 32) rows of `bytes` (1 to 128) at `row` into the tile at
// `left` and, if `pair`, the one at `right`, which holds the bytes from 64 on.
// Lanes and rows outside are zero, because HMX has no masking.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_pack_columns(HVX_Vector *left, HVX_Vector *right,
                              const uint8_t *row, uint32_t stride_bytes,
                              uint32_t rows, uint32_t bytes, hmx_pair_op_t op,
                              bool pair, hmx_rows_t kind) {
  HMX_ASSUME_TILE_EXTENT(rows);
  const HVX_Vector zero = Q6_V_vzero();
  uint32_t p = 0;
  if (rows >= 4u) {
    p = rows / 2u;
    iree_hexagon_hmx_run_row_pairs(row, row + stride_bytes, 2u * stride_bytes,
                                   (uint8_t *)left, (uint8_t *)right,
                                   HMX_VECTOR_BYTES, p, op, bytes, kind, pair);
    row += 2u * p * stride_bytes;
  }
  for (; p < (rows + 1u) / 2u; ++p, row += 2u * stride_bytes) {
    HVX_VectorPair tiles = iree_hexagon_hmx_pair_op(
        iree_hexagon_hmx_load_padded_row(row, bytes, kind),
        2u * p + 1u < rows
            ? iree_hexagon_hmx_load_padded_row(row + stride_bytes, bytes, kind)
            : zero,
        op);
    left[p] = Q6_V_lo_W(tiles);
    if (pair)
      right[p] = Q6_V_hi_W(tiles);
  }
  for (; p < HMX_TILE_VECTORS; ++p) {
    left[p] = zero;
    if (pair)
      right[p] = zero;
  }
}

// Packs compact rows of 32 elements, which are one aligned vector per pair,
// into `vectors` vectors, zero-filling those after the last row. `source` can
// be `dest`.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_pack_full_rows(HVX_Vector *dest, const HVX_Vector *source,
                                uint32_t rows, uint32_t vectors,
                                bool interleave) {
  uint32_t pairs = rows / 2u;
  if (interleave || dest != source) {
    for (uint32_t p = 0; p < pairs; ++p)
      dest[p] = interleave ? Q6_Vh_vshuff_Vh(source[p]) : source[p];
  }
  uint32_t p = pairs;
  // An odd last row fills the low half of its vector.
  if (rows & 1u) {
    HVX_Vector last =
        Q6_V_vmux_QVV(iree_hexagon_hmx_lanes_below(HMX_VECTOR_BYTES / 2u),
                      source[p], Q6_V_vzero());
    dest[p++] = interleave ? Q6_Vh_vshuff_Vh(last) : last;
  }
  for (; p < vectors; ++p)
    dest[p] = Q6_V_vzero();
}

// Packs the `rows` (0 to 32) rows of `cols` elements at `source` into `tiles`
// tiles, `step` vectors apart, two at a time. The rows are the logical ones for
// HMX_INTERLEAVE. For HMX_EXCHANGE they are those of a transposed source.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_pack_strip(HVX_Vector *tile, size_t step, uint32_t tiles,
                            const uint8_t *source, uint32_t stride_bytes,
                            uint32_t rows, uint32_t cols, hmx_pair_op_t op) {
  const bool transposed = op == HMX_EXCHANGE;
  const bool aligned =
      (((uintptr_t)source | stride_bytes) % HMX_VECTOR_BYTES) == 0u;
  uint32_t left = rows ? cols * (uint32_t)sizeof(_Float16) : 0u;
  while (tiles) {
    HVX_Vector *next = tile + step;
    if (left > HMX_VECTOR_BYTES / 2u) {
      uint32_t bytes = left < HMX_VECTOR_BYTES ? left : HMX_VECTOR_BYTES;
      if (aligned && bytes == HMX_VECTOR_BYTES)
        iree_hexagon_hmx_pack_columns(tile, next, source, stride_bytes, rows,
                                      HMX_VECTOR_BYTES, op, true,
                                      HMX_ROWS_WHOLE);
      else
        iree_hexagon_hmx_pack_columns(tile, next, source, stride_bytes, rows,
                                      bytes, op, true, HMX_ROWS_ANY);
      if (transposed) {
        iree_hexagon_hmx_transpose_tile(tile, tile);
        iree_hexagon_hmx_transpose_tile(next, next);
      }
      source += HMX_VECTOR_BYTES;
      left -= bytes;
      tile = next + step;
      tiles -= 2u;
      continue;
    }
    if (left == HMX_VECTOR_BYTES / 2u && stride_bytes == left &&
        (uintptr_t)source % HMX_VECTOR_BYTES == 0u) {
      const HVX_Vector *pairs = (const HVX_Vector *)source;
      if (transposed && rows == HMX_TILE) {
        iree_hexagon_hmx_transpose_tile(tile, pairs);
      } else {
        iree_hexagon_hmx_pack_full_rows(tile, pairs, rows, HMX_TILE_VECTORS,
                                        !transposed);
        if (transposed)
          iree_hexagon_hmx_transpose_tile(tile, tile);
      }
    } else if (left) {
      const bool half =
          left == HMX_VECTOR_BYTES / 2u &&
          ((uintptr_t)source | stride_bytes) % (HMX_VECTOR_BYTES / 2u) == 0u;
      if (half && transposed && rows == HMX_TILE) {
        iree_hexagon_hmx_transpose_half_rows(tile, source, stride_bytes);
      } else {
        if (half && !transposed)
          iree_hexagon_hmx_pack_columns(tile, NULL, source, stride_bytes, rows,
                                        HMX_VECTOR_BYTES / 2u, op, false,
                                        HMX_ROWS_HALF);
        else
          iree_hexagon_hmx_pack_columns(tile, NULL, source, stride_bytes, rows,
                                        left, op, false, HMX_ROWS_ANY);
        if (transposed)
          iree_hexagon_hmx_transpose_tile(tile, tile);
      }
    } else {
      iree_hexagon_hmx_zero_tile(tile);
    }
    left = 0u;
    tile = next;
    --tiles;
  }
}

static __attribute__((noinline)) void
iree_hexagon_hmx_pack_grid(_Float16 *dest, const _Float16 *source,
                           uint32_t source_stride, uint32_t actual_rows,
                           uint32_t actual_cols, uint32_t row_tiles,
                           uint32_t col_tiles) {
  const uint32_t stride_bytes = source_stride * (uint32_t)sizeof(_Float16);
  HVX_Vector *tiles = (HVX_Vector *)dest;
  const uint8_t *rows = (const uint8_t *)source;
  for (uint32_t r = 0; r < row_tiles; ++r) {
    iree_hexagon_hmx_pack_strip(tiles, HMX_TILE_VECTORS, col_tiles, rows,
                                stride_bytes,
                                iree_hexagon_hmx_tile_extent(actual_rows, r),
                                actual_cols, HMX_INTERLEAVE);
    tiles += col_tiles * HMX_TILE_VECTORS;
    rows += (size_t)HMX_TILE * stride_bytes;
  }
}

// The physical rows are the logical columns, so a strip is a column of tiles.
static __attribute__((noinline)) void iree_hexagon_hmx_pack_transposed_grid(
    _Float16 *dest, const _Float16 *source, uint32_t source_stride,
    uint32_t actual_rows, uint32_t actual_cols, uint32_t row_tiles,
    uint32_t col_tiles) {
  const uint32_t stride_bytes = source_stride * (uint32_t)sizeof(_Float16);
  HVX_Vector *tiles = (HVX_Vector *)dest;
  const uint8_t *rows = (const uint8_t *)source;
  for (uint32_t c = 0; c < col_tiles; ++c) {
    iree_hexagon_hmx_pack_strip(tiles, (size_t)col_tiles * HMX_TILE_VECTORS,
                                row_tiles, rows, stride_bytes,
                                iree_hexagon_hmx_tile_extent(actual_cols, c),
                                actual_rows, HMX_EXCHANGE);
    tiles += HMX_TILE_VECTORS;
    rows += (size_t)HMX_TILE * stride_bytes;
  }
}

// A single transposed tile that can overlap its source in any way. Joins the
// rows in a scratch tile, so the source is read before `dest` is written.
static __attribute__((noinline)) void
iree_hexagon_hmx_pack_overlapping_transposed_tile(_Float16 *dest,
                                                  const _Float16 *source,
                                                  uint32_t source_stride,
                                                  uint32_t actual_rows,
                                                  uint32_t actual_cols) {
  HVX_Vector joined[HMX_TILE_VECTORS];
  iree_hexagon_hmx_pack_columns(joined, NULL, (const uint8_t *)source,
                                source_stride * (uint32_t)sizeof(_Float16),
                                actual_cols,
                                actual_rows * (uint32_t)sizeof(_Float16),
                                HMX_EXCHANGE, false, HMX_ROWS_ANY);
  iree_hexagon_hmx_transpose_tile((HVX_Vector *)dest, joined);
}

// Expands compact rows in a grid one tile wide, where row pair p belongs in
// vector p of the grid whatever the number of tiles. Zero-fills the rows from
// `rows` to `padded_rows`. A compact pair of 32 f16 rows is one aligned
// vector. Reading and replacing that vector is sufficient whenever the matrix
// has 32 columns.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_expand_compact_rows(_Float16 *buffer, uint32_t rows,
                                     uint32_t cols, uint32_t padded_rows,
                                     bool interleave) {
  HMX_ASSUME_ALIGNED(buffer, HMX_TILE_BYTES);
  HMX_ASSUME_TILE_EXTENT(cols);
  assert_assume(rows >= 1u);
  assert_assume(rows <= padded_rows);
  assert_assume(padded_rows % HMX_TILE == 0u);
  const uint32_t vectors = padded_rows / 2u;
  HVX_Vector *tile = (HVX_Vector *)buffer;
  // With 32 columns a compact row is exactly 64 bytes, so row pair p already
  // occupies vector p in both layouts, whatever the number of rows. The full
  // tile gets its own loop with a constant trip count.
  if (cols == HMX_TILE) {
    if (rows == HMX_TILE && vectors == HMX_TILE_VECTORS)
      iree_hexagon_hmx_pack_full_rows(tile, tile, HMX_TILE, HMX_TILE_VECTORS,
                                      interleave);
    else
      iree_hexagon_hmx_pack_full_rows(tile, tile, rows, vectors, interleave);
    return;
  }

  // Compact pairs occupy at most 128 bytes and start at or before their
  // packed slot. Consume pairs backwards so stores cannot clobber unread
  // input. A partial last row pair has no second row.
  const hmx_pair_op_t op = interleave ? HMX_INTERLEAVE : HMX_EXCHANGE;
  const uint32_t row_bytes = cols * (uint32_t)sizeof(_Float16);
  const HVX_Vector zero = Q6_V_vzero();
  const HVX_VectorPred valid = iree_hexagon_hmx_lanes_below(row_bytes);
  uint32_t p = vectors;
  while (p > (rows + 1u) / 2u)
    tile[--p] = zero;
  const uint8_t *source = (const uint8_t *)buffer + 2u * p * row_bytes;
  if (rows & 1u) {
    source -= 2u * row_bytes;
    HVX_Vector last = Q6_V_vmux_QVV(
        valid, iree_hexagon_hmx_load_row(source, row_bytes), zero);
    tile[--p] = Q6_V_lo_W(iree_hexagon_hmx_pair_op(last, zero, op));
  }
  while (p > 0u) {
    source -= 2u * row_bytes;
    HVX_Vector data = iree_hexagon_hmx_load_row(source, 2u * row_bytes);
    HVX_Vector first = Q6_V_vmux_QVV(valid, data, zero);
    HVX_Vector second =
        Q6_V_vmux_QVV(valid, Q6_V_vror_VR(data, row_bytes), zero);
    tile[--p] = Q6_V_lo_W(iree_hexagon_hmx_pair_op(first, second, op));
  }
}

static void iree_hexagon_hmx_pack_tile_in_place(_Float16 *buffer, uint32_t rows,
                                                uint32_t cols,
                                                bool transposed) {
  if (transposed) {
    iree_hexagon_hmx_expand_compact_rows(buffer, cols, rows, HMX_TILE, false);
    iree_hexagon_hmx_transpose_tile((HVX_Vector *)buffer, (HVX_Vector *)buffer);
  } else {
    iree_hexagon_hmx_expand_compact_rows(buffer, rows, cols, HMX_TILE, true);
  }
}

void iree_hexagon_hmx_pack_f16(_Float16 *dest, const _Float16 *source,
                               uint32_t batch_count, uint32_t dest_batch_stride,
                               uint32_t source_batch_stride,
                               uint32_t source_stride, uint32_t actual_rows,
                               uint32_t actual_cols, uint32_t row_tiles,
                               uint32_t col_tiles, uint32_t flags) {
  HMX_ASSUME_ALIGNED(dest, HMX_TILE_BYTES);
  HMX_ASSUME_GRID(batch_count, actual_rows, actual_cols, row_tiles, col_tiles);
  assert(!(flags & ~IREE_HEXAGON_HMX_PACK_VALID_FLAGS));
  assert_assume(batch_count == 1u ||
                dest_batch_stride % IREE_HEXAGON_HMX_TILE_ELEMENTS == 0u);
  if ((flags & IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED) && batch_count == 1u &&
      row_tiles * col_tiles == 1u && actual_rows && actual_cols) {
    const _Float16 *source_end =
        source + (size_t)(actual_cols - 1u) * source_stride + actual_rows;
    if ((uintptr_t)source <
            (uintptr_t)(dest + IREE_HEXAGON_HMX_TILE_ELEMENTS) &&
        (uintptr_t)dest < (uintptr_t)source_end) {
      iree_hexagon_hmx_pack_overlapping_transposed_tile(
          dest, source, source_stride, actual_rows, actual_cols);
      return;
    }
  }
  for (uint32_t batch = 0; batch < batch_count; ++batch) {
    if (flags & IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED)
      iree_hexagon_hmx_pack_transposed_grid(dest, source, source_stride,
                                            actual_rows, actual_cols, row_tiles,
                                            col_tiles);
    else
      iree_hexagon_hmx_pack_grid(dest, source, source_stride, actual_rows,
                                 actual_cols, row_tiles, col_tiles);
    dest += dest_batch_stride;
    source += source_batch_stride;
  }
}

//===----------------------------------------------------------------------===//
// Unpack.
//===----------------------------------------------------------------------===//

// What it takes to write two rows of the destination, loaded but not computed.
typedef struct {
  HVX_Vector left;  // vector p of the tile, or for f16 of the left tile
  HVX_Vector right; // vector p of the right tile, f16 only
  HVX_Vector old0;  // the rows to add to, in accumulate mode only
  HVX_Vector old1;
} hmx_unpack_step_t;

static inline __attribute__((always_inline)) hmx_unpack_step_t
iree_hexagon_hmx_load_unpack_step(const uint8_t *dest, uint32_t stride_bytes,
                                  const HVX_Vector *left,
                                  const HVX_Vector *right, uint32_t bytes,
                                  bool accumulate, bool whole) {
  hmx_unpack_step_t step = {.left = *left, .right = *right};
  if (accumulate && whole) {
    step.old0 = *(const HVX_Vector *)dest;
    step.old1 = *(const HVX_Vector *)(dest + stride_bytes);
  } else if (accumulate) {
    step.old0 = iree_hexagon_hmx_load_row(dest, bytes);
    step.old1 = iree_hexagon_hmx_load_row(dest + stride_bytes, bytes);
  }
  return step;
}

// For f16 a row vector covers both tiles. For f32 it covers one, and the
// conversion separates the rows.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_store_unpack_step(uint8_t *dest, uint32_t stride_bytes,
                                   hmx_unpack_step_t step, uint32_t bytes,
                                   bool f32, bool accumulate, bool whole,
                                   bool both_rows) {
  HVX_VectorPair rows =
      f32 ? Q6_Wsf_vcvt_Vhf(step.left)
          : iree_hexagon_hmx_deinterleave_row_pair(step.left, step.right);
  HVX_Vector row0 = Q6_V_lo_W(rows), row1 = Q6_V_hi_W(rows);
  if (accumulate && f32) {
    row0 = Q6_Vsf_vadd_VsfVsf(step.old0, row0);
    row1 = Q6_Vsf_vadd_VsfVsf(step.old1, row1);
  } else if (accumulate) {
    row0 = Q6_Vhf_vadd_VhfVhf(step.old0, row0);
    row1 = Q6_Vhf_vadd_VhfVhf(step.old1, row1);
  }
  if (whole) {
    *(HVX_Vector *)dest = row0;
    if (both_rows)
      *(HVX_Vector *)(dest + stride_bytes) = row1;
  } else {
    iree_hexagon_hmx_store_row(dest, row0, bytes);
    if (both_rows)
      iree_hexagon_hmx_store_row(dest + stride_bytes, row1, bytes);
  }
}

// Unpacks `rows` (1 to 32) rows of `bytes` (1 to 128) to `dest` from one tile,
// or two for f16. `whole`: the rows are complete aligned vectors.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_unpack_columns(uint8_t *dest, uint32_t stride_bytes,
                                const HVX_Vector *left, const HVX_Vector *right,
                                uint32_t rows, uint32_t bytes, bool f32,
                                bool accumulate, bool whole) {
  HMX_ASSUME_TILE_EXTENT(rows);
  const uint32_t pairs = rows / 2u;
  if (pairs) {
    // Load each pair before the previous one is stored. In accumulate mode this
    // keeps loads away from the stores to the same block, which narrow rows
    // share. Only carry loaded vectors to the next iteration: Hexagon clang 19
    // converts a carried result of Q6_Wsf_vcvt_Vhf from qf32 twice.
    hmx_unpack_step_t next = iree_hexagon_hmx_load_unpack_step(
        dest, stride_bytes, left, right, bytes, accumulate, whole);
    for (uint32_t p = 1; p < pairs; ++p) {
      hmx_unpack_step_t current = next;
      next = iree_hexagon_hmx_load_unpack_step(
          dest + 2u * stride_bytes, stride_bytes, left + p, right + p, bytes,
          accumulate, whole);
      iree_hexagon_hmx_store_unpack_step(dest, stride_bytes, current, bytes,
                                         f32, accumulate, whole, true);
      dest += 2u * stride_bytes;
    }
    iree_hexagon_hmx_store_unpack_step(dest, stride_bytes, next, bytes, f32,
                                       accumulate, whole, true);
    dest += 2u * stride_bytes;
  }
  if (rows & 1u) {
    // A stride of 0 loads the last row twice instead of one that is not there.
    hmx_unpack_step_t last = iree_hexagon_hmx_load_unpack_step(
        dest, 0u, left + pairs, right + pairs, bytes, accumulate, whole);
    iree_hexagon_hmx_store_unpack_step(dest, 0u, last, bytes, f32, accumulate,
                                       whole, false);
  }
}

// Unpacks `rows` rows of one f16 tile column to compact rows of 32 elements,
// where each pair is one aligned vector. `dest` can be `source`.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_unpack_full_rows(HVX_Vector *dest, const HVX_Vector *source,
                                  uint32_t rows, bool accumulate) {
  const uint32_t pairs = rows / 2u;
  for (uint32_t p = 0; p < pairs; ++p) {
    HVX_Vector pair = Q6_Vh_vdeal_Vh(source[p]);
    dest[p] = accumulate ? Q6_Vhf_vadd_VhfVhf(dest[p], pair) : pair;
  }
  // An odd last row is the low half of its vector. Leave the rest untouched.
  if (rows & 1u) {
    HVX_Vector last = Q6_Vh_vdeal_Vh(source[pairs]);
    if (accumulate)
      last = Q6_Vhf_vadd_VhfVhf(dest[pairs], last);
    Q6_vmem_QRIV(iree_hexagon_hmx_lanes_below(HMX_VECTOR_BYTES / 2u),
                 dest + pairs, last);
  }
}

// One batch of an unpack. Skips padding tiles, so the destination stays exactly
// its logical size.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_unpack_grid_mode(uint8_t *dest, const HVX_Vector *source,
                                  uint32_t stride_bytes, uint32_t actual_rows,
                                  uint32_t row_bytes, uint32_t col_tiles,
                                  bool f32, bool accumulate) {
  const bool aligned =
      (((uintptr_t)dest | stride_bytes) % HMX_VECTOR_BYTES) == 0u;
  while (actual_rows) {
    const uint32_t rows = actual_rows < HMX_TILE ? actual_rows : HMX_TILE;
    if (!f32 && row_bytes == HMX_VECTOR_BYTES / 2u &&
        stride_bytes == row_bytes && (uintptr_t)dest % HMX_VECTOR_BYTES == 0u) {
      iree_hexagon_hmx_unpack_full_rows((HVX_Vector *)dest, source, rows,
                                        accumulate);
    } else {
      const HVX_Vector *tile = source;
      for (uint32_t begin = 0; begin < row_bytes; begin += HMX_VECTOR_BYTES) {
        const uint32_t left = row_bytes - begin;
        // The last f16 tile of an odd number has no right neighbor. Its rows
        // end in the left half, so any vector will do.
        const HVX_Vector *right = !f32 && left > HMX_VECTOR_BYTES / 2u
                                      ? tile + HMX_TILE_VECTORS
                                      : tile;
        if (aligned && left >= HMX_VECTOR_BYTES)
          iree_hexagon_hmx_unpack_columns(dest + begin, stride_bytes, tile,
                                          right, rows, HMX_VECTOR_BYTES, f32,
                                          accumulate, true);
        else
          iree_hexagon_hmx_unpack_columns(
              dest + begin, stride_bytes, tile, right, rows,
              left < HMX_VECTOR_BYTES ? left : HMX_VECTOR_BYTES, f32,
              accumulate, false);
        tile += f32 ? HMX_TILE_VECTORS : 2u * HMX_TILE_VECTORS;
      }
    }
    actual_rows -= rows;
    dest += (size_t)HMX_TILE * stride_bytes;
    source += col_tiles * HMX_TILE_VECTORS;
  }
}

static void
iree_hexagon_hmx_unpack_grid_f32(float *dest, const _Float16 *source,
                                 uint32_t dest_stride, uint32_t actual_rows,
                                 uint32_t actual_cols, uint32_t col_tiles,
                                 uint32_t mode) {
  const uint32_t stride_bytes = dest_stride * (uint32_t)sizeof(float);
  const uint32_t row_bytes = actual_cols * (uint32_t)sizeof(float);
  if (mode == IREE_HEXAGON_HMX_UNPACK_ACCUMULATE)
    iree_hexagon_hmx_unpack_grid_mode(
        (uint8_t *)dest, (const HVX_Vector *)source, stride_bytes, actual_rows,
        row_bytes, col_tiles, true, true);
  else
    iree_hexagon_hmx_unpack_grid_mode(
        (uint8_t *)dest, (const HVX_Vector *)source, stride_bytes, actual_rows,
        row_bytes, col_tiles, true, false);
}

static void
iree_hexagon_hmx_unpack_grid_f16(_Float16 *dest, const _Float16 *source,
                                 uint32_t dest_stride, uint32_t actual_rows,
                                 uint32_t actual_cols, uint32_t col_tiles,
                                 uint32_t mode) {
  const uint32_t stride_bytes = dest_stride * (uint32_t)sizeof(_Float16);
  const uint32_t row_bytes = actual_cols * (uint32_t)sizeof(_Float16);
  if (mode == IREE_HEXAGON_HMX_UNPACK_ACCUMULATE)
    iree_hexagon_hmx_unpack_grid_mode(
        (uint8_t *)dest, (const HVX_Vector *)source, stride_bytes, actual_rows,
        row_bytes, col_tiles, false, true);
  else
    iree_hexagon_hmx_unpack_grid_mode(
        (uint8_t *)dest, (const HVX_Vector *)source, stride_bytes, actual_rows,
        row_bytes, col_tiles, false, false);
}

void iree_hexagon_hmx_unpack_f16_to_f32(
    float *dest, const _Float16 *source, uint32_t batch_count,
    uint32_t dest_batch_stride, uint32_t source_batch_stride,
    uint32_t dest_stride, uint32_t actual_rows, uint32_t actual_cols,
    uint32_t row_tiles, uint32_t col_tiles, uint32_t mode) {
  HMX_ASSUME_UNPACK(source, batch_count, source_batch_stride, dest_stride,
                    actual_rows, actual_cols, row_tiles, col_tiles, mode);
  for (uint32_t batch = 0; batch < batch_count; ++batch) {
    iree_hexagon_hmx_unpack_grid_f32(
        dest + (size_t)batch * dest_batch_stride,
        source + (size_t)batch * source_batch_stride, dest_stride, actual_rows,
        actual_cols, col_tiles, mode);
  }
}

// Unpacks a grid one tile wide, of any height, to compact rows.
static void iree_hexagon_hmx_unpack_tile_in_place(_Float16 *buffer,
                                                  uint32_t rows,
                                                  uint32_t cols) {
  HMX_ASSUME_ALIGNED(buffer, HMX_TILE_BYTES);
  assert_assume(rows >= 1u);
  HMX_ASSUME_TILE_EXTENT(cols);
  HVX_Vector *tile = (HVX_Vector *)buffer;
  // With 32 columns a compact row is exactly 64 bytes, so row pair p already
  // occupies vector p in both layouts, whatever the number of rows. The full
  // tile gets its own loop with a constant trip count.
  if (cols == HMX_TILE) {
    if (rows == HMX_TILE)
      iree_hexagon_hmx_unpack_full_rows(tile, tile, HMX_TILE, false);
    else
      iree_hexagon_hmx_unpack_full_rows(tile, tile, rows, false);
    return;
  }

  // Contract the two 64-byte halves to adjacent compact rows. Forward
  // traversal keeps the destination at or behind the current source pair.
  uint32_t row_bytes = cols * sizeof(_Float16);
  HVX_VectorPred first_row = iree_hexagon_hmx_lanes_below(row_bytes);
  for (uint32_t row = 0; row < rows; row += 2) {
    HVX_Vector pair = Q6_Vh_vdeal_Vh(tile[row / 2]);
    HVX_Vector second = Q6_V_vror_VR(pair, HMX_VECTOR_BYTES / 2u - row_bytes);
    HVX_Vector compact = Q6_V_vmux_QVV(first_row, pair, second);
    uint8_t *dest = (uint8_t *)buffer + row * row_bytes;
    iree_hexagon_hmx_store_row(dest, compact,
                               row + 1 < rows ? 2u * row_bytes : row_bytes);
  }
}

void iree_hexagon_hmx_unpack_f16_to_f16(
    _Float16 *dest, const _Float16 *source, uint32_t batch_count,
    uint32_t dest_batch_stride, uint32_t source_batch_stride,
    uint32_t dest_stride, uint32_t actual_rows, uint32_t actual_cols,
    uint32_t row_tiles, uint32_t col_tiles, uint32_t mode) {
  HMX_ASSUME_UNPACK(source, batch_count, source_batch_stride, dest_stride,
                    actual_rows, actual_cols, row_tiles, col_tiles, mode);
  for (uint32_t batch = 0; batch < batch_count; ++batch) {
    iree_hexagon_hmx_unpack_grid_f16(
        dest + (size_t)batch * dest_batch_stride,
        source + (size_t)batch * source_batch_stride, dest_stride, actual_rows,
        actual_cols, col_tiles, mode);
  }
}

//===----------------------------------------------------------------------===//
// In-place grids at least two tiles wide.
//
// Padded rows are `width` 64-byte fragments long, one per tile. A packed tile
// needs fragment k of rows 2p and 2p+1 in its vector p. Two passes get it
// there, and both move whole vectors:
//
// 1. Within each row pair, which is `width` vectors, join the two fragments of
//    every tile in one vector. Each step reads the vectors it overwrites.
// 2. Permute the vectors of each panel, the rows of one tile. A permutation has
//    cycles, so no linear order is safe. Follow each cycle with one vector held
//    in a register. All panels repeat the same cycles.
//
// Two tiles take both passes in one. This makes every tile contiguous, in the
// order of the physical rows. For a transposed source, the tile kernel then
// moves whole tiles as it transposes them. Unpack runs the inverse passes in
// the opposite order.
//===----------------------------------------------------------------------===//

// Where pass 1 leaves tile `k` in its row pair. With an even width, rows start
// at a vector: the vectors of both rows at k / 2 hold tiles k and k + 1, and
// keep one each. With an odd width, the second row starts in the middle of a
// vector, which shifts its fragments by one.
static inline uint32_t iree_hexagon_hmx_joined_slot(uint32_t k,
                                                    uint32_t width) {
  return k / 2u + (((k ^ width) & 1u) ? width / 2u : 0u);
}

// Pass 1 or its inverse for an even width. Every step replaces the two vectors
// it reads. Go down the columns, which is the longer loop.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_even_row_pairs(HVX_Vector *v, uint32_t pairs, uint32_t width,
                                hmx_pair_op_t op) {
  for (uint32_t q = 0; q < width / 2u; ++q) {
    uint8_t *first = (uint8_t *)(v + q);
    uint8_t *second = (uint8_t *)(v + q + width / 2u);
    iree_hexagon_hmx_run_row_pairs(first, second, width * HMX_VECTOR_BYTES,
                                   first, second, width * HMX_VECTOR_BYTES,
                                   pairs, op, HMX_VECTOR_BYTES, HMX_ROWS_WHOLE,
                                   true);
  }
}

// Pass 1 for an odd width, where the middle vector of a row pair holds the end
// of its first row and the start of its second.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_join_odd_row_pairs(HVX_Vector *v, uint32_t pairs,
                                    uint32_t width, hmx_pair_op_t op) {
  const uint32_t half = width / 2u;
  HVX_VectorPred low = iree_hexagon_hmx_lanes_below(64);
  assert_assume(half >= 1u);
  for (uint32_t pair = 0; pair < pairs; ++pair, v += width) {
    HVX_Vector middle = v[half], previous = middle;
    for (uint32_t q = 0; q < half; ++q) {
      HVX_Vector next = v[half + 1u + q];
      HVX_VectorPair tiles = iree_hexagon_hmx_pair_op(
          v[q], Q6_V_valign_VVR(next, previous, 64), op);
      v[half + q] = Q6_V_lo_W(tiles);
      v[q] = Q6_V_hi_W(tiles);
      previous = next;
    }
    HVX_Vector last = Q6_V_vmux_QVV(low, middle, previous);
    v[2u * half] = op == HMX_INTERLEAVE ? Q6_Vh_vshuff_Vh(last) : last;
  }
}

// The inverse of the interleaving pass 1. Goes backwards within a row pair, so
// that the last tile's vector frees the last slot first.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_split_odd_row_pairs(HVX_Vector *v, uint32_t pairs,
                                     uint32_t width) {
  const uint32_t half = width / 2u;
  HVX_VectorPred low = iree_hexagon_hmx_lanes_below(64);
  assert_assume(half >= 1u);
  for (uint32_t pair = 0; pair < pairs; ++pair, v += width) {
    HVX_Vector last = Q6_Vh_vdeal_Vh(v[2u * half]), following = last;
    for (uint32_t q = half; q-- > 0;) {
      HVX_VectorPair rows =
          iree_hexagon_hmx_deinterleave_row_pair(v[half + q], v[q]);
      HVX_Vector second = Q6_V_vror_VR(Q6_V_hi_W(rows), 64);
      v[q] = Q6_V_lo_W(rows);
      v[half + 1u + q] = Q6_V_vmux_QVV(low, second, following);
      following = second;
    }
    v[half] = Q6_V_vmux_QVV(low, last, following);
  }
}

// Pass 1, or its inverse for HMX_DEINTERLEAVE. A constant width removes the
// inner loops of the narrow grids.
static __attribute__((noinline)) void
iree_hexagon_hmx_transform_row_pairs(HVX_Vector *v, uint32_t pairs,
                                     uint32_t width, hmx_pair_op_t op) {
#define HMX_FOR_EACH_OP(CALL)                                                  \
  switch (op) {                                                                \
  case HMX_INTERLEAVE:                                                         \
    CALL(HMX_INTERLEAVE);                                                      \
    break;                                                                     \
  case HMX_DEINTERLEAVE:                                                       \
    CALL(HMX_DEINTERLEAVE);                                                    \
    break;                                                                     \
  case HMX_EXCHANGE:                                                           \
    CALL(HMX_EXCHANGE);                                                        \
    break;                                                                     \
  }
#define HMX_EVEN(OP) iree_hexagon_hmx_even_row_pairs(v, pairs, width, OP)
#define HMX_ODD(OP)                                                            \
  do {                                                                         \
    if (OP == HMX_DEINTERLEAVE) {                                              \
      if (width == 3u)                                                         \
        iree_hexagon_hmx_split_odd_row_pairs(v, pairs, 3u);                    \
      else                                                                     \
        iree_hexagon_hmx_split_odd_row_pairs(v, pairs, width);                 \
    } else {                                                                   \
      if (width == 3u)                                                         \
        iree_hexagon_hmx_join_odd_row_pairs(v, pairs, 3u, OP);                 \
      else                                                                     \
        iree_hexagon_hmx_join_odd_row_pairs(v, pairs, width, OP);              \
    }                                                                          \
  } while (0)
  if (width % 2u == 0u) {
    HMX_FOR_EACH_OP(HMX_EVEN)
  } else {
    HMX_FOR_EACH_OP(HMX_ODD)
  }
#undef HMX_ODD
#undef HMX_EVEN
#undef HMX_FOR_EACH_OP
}

// Pass 2 as one chain of moves. One vector is held in a register: a move stores
// it to `to`, then holds the vector at `from` instead. Within a cycle, `from`
// is the slot just filled. At its end, it is the start of the next cycle. The
// chain starts with vector 0 held, and visits every vector of the panel once,
// those already in place too.
//
// Moving each vector once matters beyond the count. A load from a vector that
// was stored within the last few packets waits for that store to complete.
//
// In chain order, vector p of tile k goes to where pass 1 has it, which is
// unpack. In reverse order, with `to` and `from` exchanged, the chain is pack.
typedef struct {
  uint16_t to;
  uint16_t from;
} hmx_move_t;

#define HMX_MAX_PANEL_MOVES                                                    \
  (IREE_HEXAGON_HMX_MAX_IN_PLACE_TILES * HMX_TILE_VECTORS)

// Writes the chain for a panel of `width` tiles, width * HMX_TILE_VECTORS
// moves.
static __attribute__((noinline)) void
iree_hexagon_hmx_panel_moves(hmx_move_t *moves, uint32_t width) {
  assert_assume(width >= 2u);
  assert_assume(width <= IREE_HEXAGON_HMX_MAX_IN_PLACE_TILES);
  // One byte per vector, searched eight at a time.
  union {
    HVX_Vector vectors[HMX_MAX_PANEL_MOVES / HMX_VECTOR_BYTES];
    uint64_t words[HMX_MAX_PANEL_MOVES / 8u];
    uint8_t bytes[HMX_MAX_PANEL_MOVES];
  } visited;
  for (uint32_t i = 0; i * HMX_VECTOR_BYTES < width * HMX_TILE_VECTORS; ++i)
    visited.vectors[i] = Q6_V_vzero();
  hmx_move_t *move = moves;
  for (uint32_t word = 0; word < width * HMX_TILE_VECTORS / 8u; ++word) {
    uint64_t left;
    while ((left = ~visited.words[word] & 0x0101010101010101ull) != 0u) {
      uint32_t start = word * 8u + (uint32_t)__builtin_ctzll(left) / 8u;
      if (move != moves)
        move[-1].from = (uint16_t)start;
      uint32_t i = start;
      do {
        visited.bytes[i] = 1u;
        uint32_t k = i / HMX_TILE_VECTORS, p = i % HMX_TILE_VECTORS;
        i = iree_hexagon_hmx_joined_slot(k, width) + p * width;
        move->to = move->from = (uint16_t)i;
        ++move;
      } while (i != start);
    }
  }
  move[-1].from = 0u;
}

// What iree_hexagon_hmx_panel_moves writes for 3 and 4 tiles. Computing a chain
// takes several times as long as moving one panel with it.
// clang-format off
static const hmx_move_t kPanelMoves[] __attribute__((aligned(8))) = {
    // 3 tiles
    {1, 1}, {4, 4}, {13, 13}, {40, 40}, {26, 26}, {30, 30}, {42, 42}, {32, 32}, {2, 2}, {7, 7}, {22, 22}, {18, 18}, {6, 6}, {19, 19}, {9, 9}, {28, 28}, {36, 36}, {14, 14}, {43, 43}, {35, 35}, {11, 11}, {34, 34}, {8, 8}, {25, 25}, {27, 27}, {33, 33}, {5, 5}, {16, 16}, {0, 3}, {10, 10}, {31, 31}, {45, 45}, {41, 41}, {29, 29}, {39, 39}, {23, 23}, {21, 21}, {15, 15}, {46, 46}, {44, 44}, {38, 38}, {20, 20}, {12, 12}, {37, 37}, {17, 17}, {3, 24}, {24, 47}, {47, 0},
    // 4 tiles
    {0, 1}, {4, 4}, {16, 16}, {2, 2}, {8, 8}, {32, 32}, {1, 3}, {12, 12}, {48, 48}, {3, 5}, {20, 20}, {18, 18}, {10, 10}, {40, 40}, {33, 33}, {5, 6}, {24, 24}, {34, 34}, {9, 9}, {36, 36}, {17, 17}, {6, 7}, {28, 28}, {50, 50}, {11, 11}, {44, 44}, {49, 49}, {7, 13}, {52, 52}, {19, 19}, {14, 14}, {56, 56}, {35, 35}, {13, 15}, {60, 60}, {51, 51}, {15, 21}, {22, 22}, {26, 26}, {42, 42}, {41, 41}, {37, 37}, {21, 23}, {30, 30}, {58, 58}, {43, 43}, {45, 45}, {53, 53}, {23, 25}, {38, 38}, {25, 27}, {46, 46}, {57, 57}, {39, 39}, {29, 29}, {54, 54}, {27, 31}, {62, 62}, {59, 59}, {47, 47}, {61, 61}, {55, 55}, {31, 63}, {63, 0},
};
// clang-format on

// Runs the chain on every panel.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_move_panels(HVX_Vector *v, uint32_t panels, uint32_t width,
                             const hmx_move_t *moves, bool inverse) {
  // Form the addresses of a group before its moves, which otherwise wait for
  // each index load in turn.
  enum { GROUP = 8 };
  const uint32_t count = width * HMX_TILE_VECTORS;
  assert_assume(count >= GROUP);
  for (uint32_t panel = 0; panel < panels; ++panel, v += count) {
    HVX_Vector held = v[0];
    for (uint32_t n = 0; n < count; n += GROUP) {
      const hmx_move_t *group = moves + (inverse ? n : count - GROUP - n);
      HVX_Vector *to[GROUP], *from[GROUP];
#pragma clang loop unroll(full)
      for (uint32_t k = 0; k < GROUP; ++k) {
        hmx_move_t move = group[inverse ? k : GROUP - 1u - k];
        to[k] = v + (inverse ? move.to : move.from);
        from[k] = v + (inverse ? move.from : move.to);
      }
#pragma clang loop unroll(full)
      for (uint32_t k = 0; k < GROUP; ++k) {
        HVX_Vector next = *from[k];
        *to[k] = held;
        held = next;
      }
    }
    v[0] = held; // closes the cycle of vector 0 in reverse
  }
}

// Wider panels. Out of line, to keep the chain off the stack of the others.
static __attribute__((noinline)) void
iree_hexagon_hmx_permute_wide_panels(HVX_Vector *v, uint32_t panels,
                                     uint32_t width, bool inverse) {
  hmx_move_t moves[HMX_MAX_PANEL_MOVES];
  iree_hexagon_hmx_panel_moves(moves, width);
  if (inverse)
    iree_hexagon_hmx_move_panels(v, panels, width, moves, true);
  else
    iree_hexagon_hmx_move_panels(v, panels, width, moves, false);
}

// Pass 2, or its inverse.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_permute_panels(HVX_Vector *v, uint32_t panels, uint32_t width,
                                bool inverse) {
  if (width <= 4u) {
    iree_hexagon_hmx_move_panels(
        v, panels, width, kPanelMoves + (width == 3u ? 0u : 48u), inverse);
  } else {
    iree_hexagon_hmx_permute_wide_panels(v, panels, width, inverse);
  }
}

// Both passes at once for a panel two tiles wide, or their inverse for
// HMX_DEINTERLEAVE. Packing takes rows 2p and 2p + 1, one vector each, to
// vector p of the left and of the right tile. Those two vectors still hold rows
// of other pairs, which must be loaded first. These orders of the pairs keep at
// most six vectors in registers, the minimum over all orders. Arrays indexed by
// the pair would be shorter, but the compiler puts them on the stack.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_transform_two_tiles(HVX_Vector *v, hmx_pair_op_t op) {
#define HMX_LOAD(p)                                                            \
  const HVX_Vector first##p = v[HMX_FROM0(p)], second##p = v[HMX_FROM1(p)]
#define HMX_STORE(p)                                                           \
  do {                                                                         \
    HVX_VectorPair result = iree_hexagon_hmx_pair_op(first##p, second##p, op); \
    v[HMX_TO0(p)] = Q6_V_lo_W(result);                                         \
    v[HMX_TO1(p)] = Q6_V_hi_W(result);                                         \
  } while (0)
  // clang-format off
  if (op != HMX_DEINTERLEAVE) {
#define HMX_FROM0(p) (2u * (p))
#define HMX_FROM1(p) (2u * (p) + 1u)
#define HMX_TO0(p) (p)
#define HMX_TO1(p) ((p) + HMX_TILE_VECTORS)
    HMX_LOAD(0); HMX_LOAD(8); HMX_STORE(0);
    HMX_LOAD(1); HMX_STORE(1);
    HMX_LOAD(4); HMX_LOAD(12); HMX_STORE(8);
    HMX_LOAD(9); HMX_STORE(9);
    HMX_LOAD(2); HMX_STORE(2);
    HMX_LOAD(3); HMX_STORE(3);
    HMX_LOAD(10); HMX_STORE(4);
    HMX_LOAD(5); HMX_STORE(5);
    HMX_LOAD(13); HMX_STORE(10);
    HMX_LOAD(11); HMX_STORE(11);
    HMX_LOAD(6); HMX_STORE(6);
    HMX_LOAD(14); HMX_STORE(12);
    HMX_STORE(13);
    HMX_LOAD(7); HMX_STORE(7);
    HMX_LOAD(15); HMX_STORE(14);
    HMX_STORE(15);
#undef HMX_FROM0
#undef HMX_FROM1
#undef HMX_TO0
#undef HMX_TO1
  } else {
#define HMX_FROM0(p) (p)
#define HMX_FROM1(p) ((p) + HMX_TILE_VECTORS)
#define HMX_TO0(p) (2u * (p))
#define HMX_TO1(p) (2u * (p) + 1u)
    HMX_LOAD(0); HMX_LOAD(1); HMX_STORE(0);
    HMX_LOAD(8); HMX_STORE(8);
    HMX_LOAD(2); HMX_LOAD(3); HMX_STORE(1);
    HMX_LOAD(9); HMX_STORE(9);
    HMX_LOAD(4); HMX_STORE(4);
    HMX_LOAD(5); HMX_STORE(2);
    HMX_LOAD(10); HMX_STORE(10);
    HMX_LOAD(11); HMX_STORE(5);
    HMX_LOAD(12); HMX_STORE(12);
    HMX_LOAD(13); HMX_STORE(13);
    HMX_LOAD(6); HMX_STORE(6);
    HMX_LOAD(7); HMX_STORE(3);
    HMX_STORE(11);
    HMX_LOAD(14); HMX_STORE(14);
    HMX_LOAD(15); HMX_STORE(7);
    HMX_STORE(15);
#undef HMX_FROM0
#undef HMX_FROM1
#undef HMX_TO0
#undef HMX_TO1
  }
  // clang-format on
#undef HMX_STORE
#undef HMX_LOAD
}

// Takes padded rows to contiguous tiles in the order of the physical rows, for
// HMX_INTERLEAVE or HMX_EXCHANGE, or back for HMX_DEINTERLEAVE.
static void iree_hexagon_hmx_transform_grid(HVX_Vector *v, uint32_t panels,
                                            uint32_t width, hmx_pair_op_t op) {
  if (width == 2u) {
    for (uint32_t panel = 0; panel < panels;
         ++panel, v += 2u * HMX_TILE_VECTORS) {
      if (op == HMX_INTERLEAVE)
        iree_hexagon_hmx_transform_two_tiles(v, HMX_INTERLEAVE);
      else if (op == HMX_DEINTERLEAVE)
        iree_hexagon_hmx_transform_two_tiles(v, HMX_DEINTERLEAVE);
      else
        iree_hexagon_hmx_transform_two_tiles(v, HMX_EXCHANGE);
    }
    return;
  }
  if (op == HMX_DEINTERLEAVE)
    iree_hexagon_hmx_permute_panels(v, panels, width, true);
  iree_hexagon_hmx_transform_row_pairs(v, panels * HMX_TILE_VECTORS, width, op);
  if (op != HMX_DEINTERLEAVE)
    iree_hexagon_hmx_permute_panels(v, panels, width, false);
}

// A tile-sized copy between aligned buffers. The library memcpy can take a
// scalar path, which is slow on VTCM.
static inline void iree_hexagon_hmx_copy_tile(HVX_Vector *dest,
                                              const HVX_Vector *source) {
#pragma clang loop unroll(full)
  for (uint32_t p = 0; p < HMX_TILE_VECTORS; ++p)
    dest[p] = source[p];
}

// Transposes every tile of a padded grid whose tiles are contiguous but in
// physical order, [col_tiles][row_tiles], and stores it at its logical
// [row_tiles][col_tiles] position. The tile kernel reads its source before it
// writes, so each tile can go straight to the place of the one transposed
// before it. Only the first tile of a cycle needs a copy.
static __attribute__((noinline)) void
iree_hexagon_hmx_transpose_tiles_in_place(HVX_Vector *v, uint32_t row_tiles,
                                          uint32_t col_tiles) {
  if (row_tiles == 1u || col_tiles == 1u) {
    // Both orders are the same.
    for (uint32_t i = 0; i < row_tiles * col_tiles; ++i, v += HMX_TILE_VECTORS)
      iree_hexagon_hmx_transpose_tile(v, v);
    return;
  }
  HVX_Vector saved[HMX_TILE_VECTORS];
  bool done[IREE_HEXAGON_HMX_MAX_IN_PLACE_TILES] = {false};
  for (uint32_t start = 0; start < row_tiles * col_tiles; ++start) {
    if (done[start])
      continue;
    uint32_t to = start;
    while (true) {
      done[to] = true;
      uint32_t from = to % col_tiles * row_tiles + to / col_tiles;
      const HVX_Vector *source = v + from * HMX_TILE_VECTORS;
      if (to == start && from != start)
        iree_hexagon_hmx_copy_tile(saved, v + start * HMX_TILE_VECTORS);
      if (from == start && to != start)
        source = saved;
      iree_hexagon_hmx_transpose_tile(v + to * HMX_TILE_VECTORS, source);
      if (from == start)
        break;
      to = from;
    }
  }
}

// Moves the compact rows of a grid at least two tiles wide to the padded
// stride, zero-filling the padding. Rows move to higher addresses, so going
// backwards by row, and by vector within a row, never overwrites unread input.
// The last vector of a row covers all of its padding, which is narrower than
// one tile. The first one is read before any store of its row, because with an
// odd number of tiles it overlaps the second.
static void iree_hexagon_hmx_expand_grid_rows(_Float16 *buffer, uint32_t rows,
                                              uint32_t cols, uint32_t stride,
                                              uint32_t padded_rows) {
  uint32_t row_bytes = cols * sizeof(_Float16);
  uint32_t stride_bytes = stride * sizeof(_Float16);
  uint32_t last = stride_bytes - HMX_VECTOR_BYTES;
  assert_assume(stride_bytes >= HMX_VECTOR_BYTES);
  assert_assume(row_bytes > last);
  HVX_Vector zero = Q6_V_vzero();

  uint8_t *padding = (uint8_t *)buffer + rows * stride_bytes;
  uint8_t *end = (uint8_t *)buffer + padded_rows * stride_bytes;
  if ((uintptr_t)padding % HMX_VECTOR_BYTES != 0u) {
    iree_hexagon_hmx_store_row(padding, zero, HMX_VECTOR_BYTES / 2u);
    padding += HMX_VECTOR_BYTES / 2u;
  }
  for (; padding != end; padding += HMX_VECTOR_BYTES)
    *(HVX_Vector *)padding = zero;
  if (row_bytes == stride_bytes)
    return;

  HVX_VectorPred valid = iree_hexagon_hmx_lanes_below(row_bytes - last);
  for (uint32_t row = rows; row-- > 0;) {
    const uint8_t *from = (const uint8_t *)buffer + row * row_bytes;
    uint8_t *to = (uint8_t *)buffer + row * stride_bytes;
    HVX_Vector first = *(const HVX_UVector *)from;
    HVX_Vector tail = *(const HVX_UVector *)(from + last);
    *(HVX_UVector *)(to + last) = Q6_V_vmux_QVV(valid, tail, zero);
    if (last == 0u)
      continue;
    for (uint32_t offset = last; offset > HMX_VECTOR_BYTES;) {
      offset -= HMX_VECTOR_BYTES;
      *(HVX_UVector *)(to + offset) = *(const HVX_UVector *)(from + offset);
    }
    *(HVX_UVector *)to = first;
  }
}

// The inverse move, without the padding. Rows move to lower addresses, so the
// forward order is safe. The last vector ends with its row and is read first,
// because it overlaps the one before. A row shorter than a vector spills into
// padding or the next compact row, which is written later.
static void iree_hexagon_hmx_compact_grid_rows(_Float16 *buffer, uint32_t rows,
                                               uint32_t cols, uint32_t stride) {
  uint32_t row_bytes = cols * sizeof(_Float16);
  uint32_t stride_bytes = stride * sizeof(_Float16);
  assert_assume(stride_bytes >= HMX_VECTOR_BYTES);
  if (row_bytes == stride_bytes)
    return;
  uint32_t last =
      row_bytes > HMX_VECTOR_BYTES ? row_bytes - HMX_VECTOR_BYTES : 0u;
  for (uint32_t row = 1; row < rows; ++row) {
    const uint8_t *from = (const uint8_t *)buffer + row * stride_bytes;
    uint8_t *to = (uint8_t *)buffer + row * row_bytes;
    HVX_Vector tail = *(const HVX_UVector *)(from + last);
    for (uint32_t offset = 0; offset < last; offset += HMX_VECTOR_BYTES)
      *(HVX_UVector *)(to + offset) = *(const HVX_UVector *)(from + offset);
    *(HVX_UVector *)(to + last) = tail;
  }
}

void iree_hexagon_hmx_pack_grid_in_place_f16(_Float16 *buffer, uint32_t rows,
                                             uint32_t cols, uint32_t flags) {
  assert(rows && cols &&
         rows <= HMX_TILE * IREE_HEXAGON_HMX_MAX_IN_PLACE_TILES &&
         cols <= HMX_TILE * IREE_HEXAGON_HMX_MAX_IN_PLACE_TILES);
  assert(!(flags & ~IREE_HEXAGON_HMX_PACK_VALID_FLAGS));
  bool transposed = flags & IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED;
  if (rows <= HMX_TILE && cols <= HMX_TILE) {
    iree_hexagon_hmx_pack_tile_in_place(buffer, rows, cols, transposed);
    return;
  }
  uint32_t row_tiles = (rows + HMX_TILE - 1) / HMX_TILE;
  uint32_t col_tiles = (cols + HMX_TILE - 1) / HMX_TILE;
  assert(row_tiles * col_tiles <= IREE_HEXAGON_HMX_MAX_IN_PLACE_TILES);
  // The input has `physical_rows` compact rows, `physical_tiles` tiles wide.
  uint32_t physical_rows = transposed ? cols : rows;
  uint32_t physical_cols = transposed ? rows : cols;
  uint32_t physical_tiles = transposed ? row_tiles : col_tiles;
  uint32_t padded_rows = (transposed ? col_tiles : row_tiles) * HMX_TILE;
  HVX_Vector *grid = (HVX_Vector *)buffer;
  if (physical_tiles == 1u) {
    iree_hexagon_hmx_expand_compact_rows(buffer, physical_rows, physical_cols,
                                         padded_rows, !transposed);
    if (transposed)
      iree_hexagon_hmx_transpose_tiles_in_place(grid, row_tiles, col_tiles);
    return;
  }
  iree_hexagon_hmx_expand_grid_rows(buffer, physical_rows, physical_cols,
                                    physical_tiles * HMX_TILE, padded_rows);
  iree_hexagon_hmx_transform_grid(grid, padded_rows / HMX_TILE, physical_tiles,
                                  transposed ? HMX_EXCHANGE : HMX_INTERLEAVE);
  if (transposed)
    iree_hexagon_hmx_transpose_tiles_in_place(grid, row_tiles, col_tiles);
}

void iree_hexagon_hmx_unpack_grid_in_place_f16(_Float16 *buffer, uint32_t rows,
                                               uint32_t cols) {
  assert(rows && cols &&
         rows <= HMX_TILE * IREE_HEXAGON_HMX_MAX_IN_PLACE_TILES &&
         cols <= HMX_TILE * IREE_HEXAGON_HMX_MAX_IN_PLACE_TILES);
  uint32_t row_tiles = (rows + HMX_TILE - 1) / HMX_TILE;
  uint32_t col_tiles = (cols + HMX_TILE - 1) / HMX_TILE;
  assert(row_tiles * col_tiles <= IREE_HEXAGON_HMX_MAX_IN_PLACE_TILES);
  if (col_tiles == 1u) {
    iree_hexagon_hmx_unpack_tile_in_place(buffer, rows, cols);
    return;
  }
  HVX_Vector *grid = (HVX_Vector *)buffer;
  iree_hexagon_hmx_transform_grid(grid, row_tiles, col_tiles, HMX_DEINTERLEAVE);
  iree_hexagon_hmx_compact_grid_rows(buffer, rows, cols, col_tiles * HMX_TILE);
}

void iree_hexagon_hmx_mma_f16(const _Float16 *activation,
                              const _Float16 *weight) {
  HMX_ASSUME_ALIGNED(activation, HMX_TILE_BYTES);
  HMX_ASSUME_ALIGNED(weight, HMX_TILE_BYTES);
  // Unlike the bias and read-out intrinsics, the activation and weight loads
  // declare their address operand as a 32-bit integer, so the pointers are
  // converted here; the conversion is free on the 32-bit DSP.
  //
  // The activation load consumes the packed activation tile. Rt=0x7FFF selects
  // the full 32-spatial by 32-input-channel region used by one HMX FP16 tile.
  Q6_activation_hf_mxmem_RR((uint32_t)(uintptr_t)activation, HMX_ACT_RT);

  // The weight load must immediately follow the activation load to issue one
  // multiply-accumulate. Rt=1920 is the full-tile dW encoding: the byte
  // distance to the last 128 B vector in the packed 32x32 FP16 weight tile.
  Q6_weight_hf_mxmem_RR((uint32_t)(uintptr_t)weight, HMX_WEI_RT);
}

void iree_hexagon_hmx_acc_read_f16(_Float16 *output) {
  HMX_ASSUME_ALIGNED(output, HMX_TILE_BYTES);
  // Rs=0 selects bias set 0 with no feedback and requests the standard
  // clear+swap behavior after converting the HMX accumulator to FP16 memory.
  Q6_mxmem_AR_after_hf(output, HMX_CVT_RS);
}

//===----------------------------------------------------------------------===//
// int8 path: i8 x i8 -> i32. See abi.h for the tile layouts.
//===----------------------------------------------------------------------===//

// Weight Rt: distance to the last 128 B vector of a 1 KB weight tile.
#define HMX_WEI_S8_RT 896u
#define HMX_S8_GROUP 4u
#define HMX_CONFIG_BYTES 256u
#define HMX_READOUT_PLANES 4u
#define HMX_READOUT_PLANE_BYTES 2048u
#define HMX_READOUT_PLANE_VECTORS 16u

// One step of a transpose of 32 x 32 words, on the vectors `p` and `q`. It
// moves one bit of the vector index to the top of the lane index and the lowest
// lane bit to the vector index, as in iree_hexagon_hmx_transpose_joined_rows.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_transpose_step(HVX_Vector *p, HVX_Vector *q) {
  HVX_VectorPair pair = Q6_W_vdeal_VVR(*q, *p, -4);
  *p = Q6_V_lo_W(pair);
  *q = Q6_V_hi_W(pair);
}

// Where the vectors of one packed grid go.
typedef struct {
  uint8_t *base;
  // Log2 of the row groups per tile, as Hexagon has no divide instruction.
  uint32_t tile_shift;
  uint32_t groups; // Row groups of all tile rows.
  uint32_t col_tiles;
  HVX_Vector flip; // XORed into every vector.
} hmx_s8_grid_t;

// The vector of row group `group` in tile column `col`.
static inline __attribute__((always_inline)) HVX_Vector *
iree_hexagon_hmx_s8_grid_vector(const hmx_s8_grid_t *grid, uint32_t group,
                                uint32_t col) {
  uint32_t row = group >> grid->tile_shift;
  uint32_t vector = group & ((1u << grid->tile_shift) - 1u);
  return (HVX_Vector *)grid->base +
         ((row * grid->col_tiles + col) << grid->tile_shift) + vector;
}

// Loads `bytes` (0 to 128) at `p`, then zeros. Reads nothing for 0 bytes.
static inline __attribute__((always_inline)) HVX_Vector
iree_hexagon_hmx_load_s8_row(const int8_t *p, uint32_t bytes) {
  if (bytes == HMX_VECTOR_BYTES)
    return *(const HVX_UVector *)p;
  if (bytes == 0u)
    return Q6_V_vzero();
  return iree_hexagon_hmx_load_padded_row((const uint8_t *)p, bytes,
                                          HMX_ROWS_ANY);
}

static inline uint32_t
iree_hexagon_hmx_remaining(uint32_t extent, uint32_t start, uint32_t most) {
  uint32_t left = extent > start ? extent - start : 0u;
  return left < most ? left : most;
}

// Packs `groups` row groups of up to four tiles, which start at `dest`. With
// `whole`, the source has all their rows and 128 columns.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_pack_s8_row_tiles(HVX_Vector *dest, uint32_t tile_vectors,
                                   uint32_t tiles, const int8_t *source,
                                   uint32_t stride, uint32_t rows,
                                   uint32_t bytes, HVX_Vector flip,
                                   bool whole) {
  for (uint32_t group = 0; group < tile_vectors; ++group) {
    HVX_Vector r[HMX_S8_GROUP];
#pragma clang loop unroll(full)
    for (uint32_t s = 0; s < HMX_S8_GROUP; ++s) {
      // Do not form addresses of rows and columns that are not there.
      const uint32_t row = group * HMX_S8_GROUP + s;
      bool valid = whole || (row < rows && bytes != 0u);
      r[s] = valid ? iree_hexagon_hmx_load_s8_row(source + (size_t)row * stride,
                                                  whole ? 128u : bytes)
                   : Q6_V_vzero();
    }
    HVX_VectorPair even = Q6_W_vshuff_VVR(r[2], r[0], -1);
    HVX_VectorPair odd = Q6_W_vshuff_VVR(r[3], r[1], -1);
    HVX_VectorPair low = Q6_W_vshuff_VVR(Q6_V_lo_W(odd), Q6_V_lo_W(even), -1);
    HVX_VectorPair high = Q6_W_vshuff_VVR(Q6_V_hi_W(odd), Q6_V_hi_W(even), -1);
    dest[group] = Q6_V_vxor_VV(Q6_V_lo_W(low), flip);
    if (tiles > 1u)
      dest[tile_vectors + group] = Q6_V_vxor_VV(Q6_V_hi_W(low), flip);
    if (tiles > 2u)
      dest[2u * tile_vectors + group] = Q6_V_vxor_VV(Q6_V_lo_W(high), flip);
    if (tiles > 3u)
      dest[3u * tile_vectors + group] = Q6_V_vxor_VV(Q6_V_hi_W(high), flip);
  }
}

// Packs [rows][cols]: interleaves four rows, 128 columns (four tiles) at a
// time.
static void iree_hexagon_hmx_pack_s8_rows(const hmx_s8_grid_t *grid,
                                          const int8_t *source, uint32_t stride,
                                          uint32_t rows, uint32_t cols) {
  const uint32_t tile_vectors = 1u << grid->tile_shift;
  const uint32_t tile_rows = tile_vectors * HMX_S8_GROUP;
  for (uint32_t group = 0; group < grid->groups; group += tile_vectors) {
    const uint32_t row = group * HMX_S8_GROUP;
    const uint32_t valid_rows =
        iree_hexagon_hmx_remaining(rows, row, tile_rows);
    for (uint32_t tile = 0; tile < grid->col_tiles; tile += 4u) {
      const uint32_t col = tile * HMX_TILE;
      const uint32_t bytes =
          iree_hexagon_hmx_remaining(cols, col, HMX_VECTOR_BYTES);
      const uint32_t tiles =
          iree_hexagon_hmx_remaining(grid->col_tiles, tile, 4u);
      HVX_Vector *dest = iree_hexagon_hmx_s8_grid_vector(grid, group, tile);
      const bool any = valid_rows != 0u && bytes != 0u;
      const int8_t *from = any ? source + (size_t)row * stride + col : source;
      if (valid_rows == tile_rows && bytes == HMX_VECTOR_BYTES && tiles == 4u)
        iree_hexagon_hmx_pack_s8_row_tiles(dest, tile_vectors, 4u, from, stride,
                                           tile_rows, bytes, grid->flip,
                                           /*whole=*/true);
      else
        iree_hexagon_hmx_pack_s8_row_tiles(dest, tile_vectors, tiles, from,
                                           stride, valid_rows, bytes,
                                           grid->flip, /*whole=*/false);
    }
  }
}

// Transposes 32 stored rows of 128 bytes as words, and writes the vectors 8i to
// 8i + 7 of the result to dest[i]. With `whole`, all the rows are there and
// have 128 bytes.
//
// All 32 vectors do not fit into the registers: the first pass does three of
// the five steps on eight vectors at a time, the second the other two on four.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_pack_s8_words(HVX_Vector *const dest[4], const int8_t *source,
                               uint32_t stride, uint32_t rows, uint32_t bytes,
                               HVX_Vector flip, bool whole) {
  HVX_Vector half[HMX_TILE];
  for (uint32_t first = 0; first < HMX_TILE; first += 8u) {
    HVX_Vector v[8];
#pragma clang loop unroll(full)
    for (uint32_t i = 0; i < 8u; ++i) {
      bool valid = whole || (first + i < rows && bytes != 0u);
      v[i] = valid ? iree_hexagon_hmx_load_s8_row(source + (size_t)(first + i) *
                                                               stride,
                                                  whole ? 128u : bytes)
                   : Q6_V_vzero();
    }
#pragma clang loop unroll(full)
    for (uint32_t i = 0; i < 8u; i += 2u)
      iree_hexagon_hmx_transpose_step(&v[i], &v[i + 1u]);
#pragma clang loop unroll(full)
    for (uint32_t i = 0; i < 8u; i += 4u) {
      iree_hexagon_hmx_transpose_step(&v[i], &v[i + 2u]);
      iree_hexagon_hmx_transpose_step(&v[i + 1u], &v[i + 3u]);
    }
#pragma clang loop unroll(full)
    for (uint32_t i = 0; i < 4u; ++i)
      iree_hexagon_hmx_transpose_step(&v[i], &v[i + 4u]);
#pragma clang loop unroll(full)
    for (uint32_t i = 0; i < 8u; ++i)
      half[first + i] = v[i];
  }
  for (uint32_t i = 0; i < 8u; ++i) {
    HVX_Vector a = half[i], b = half[i + 8u];
    HVX_Vector c = half[i + 16u], d = half[i + 24u];
    iree_hexagon_hmx_transpose_step(&a, &b);
    iree_hexagon_hmx_transpose_step(&c, &d);
    iree_hexagon_hmx_transpose_step(&a, &c);
    iree_hexagon_hmx_transpose_step(&b, &d);
    dest[0][i] = Q6_V_vxor_VV(a, flip);
    dest[1][i] = Q6_V_vxor_VV(b, flip);
    dest[2][i] = Q6_V_vxor_VV(c, flip);
    dest[3][i] = Q6_V_vxor_VV(d, flip);
  }
}

// Packs a source stored [cols][rows]. Four neighbours in a stored row are one
// word of the packed tile, so a tile column is a transpose of words: 32 stored
// rows by 128 rows of the matrix at a time.
static void iree_hexagon_hmx_pack_s8_transposed(const hmx_s8_grid_t *grid,
                                                const int8_t *source,
                                                uint32_t stride, uint32_t rows,
                                                uint32_t cols) {
  HVX_Vector unused[8]; // Takes the vectors past the end of the grid.
  for (uint32_t tile = 0; tile < grid->col_tiles; ++tile) {
    const uint32_t col = tile * HMX_TILE;
    const uint32_t valid_cols = iree_hexagon_hmx_remaining(cols, col, HMX_TILE);
    for (uint32_t group = 0; group < grid->groups; group += HMX_TILE) {
      const uint32_t row = group * HMX_S8_GROUP;
      const uint32_t bytes =
          iree_hexagon_hmx_remaining(rows, row, HMX_VECTOR_BYTES);
      HVX_Vector *dest[4];
      for (uint32_t i = 0; i < 4u; ++i)
        dest[i] =
            group + 8u * i < grid->groups
                ? iree_hexagon_hmx_s8_grid_vector(grid, group + 8u * i, tile)
                : unused;
      const bool any = valid_cols != 0u && bytes != 0u;
      const int8_t *from = any ? source + (size_t)col * stride + row : source;
      if (valid_cols == HMX_TILE && bytes == HMX_VECTOR_BYTES)
        iree_hexagon_hmx_pack_s8_words(dest, from, stride, HMX_TILE, bytes,
                                       grid->flip, /*whole=*/true);
      else
        iree_hexagon_hmx_pack_s8_words(dest, from, stride, valid_cols, bytes,
                                       grid->flip, /*whole=*/false);
    }
  }
}

// Writes the read configurations of the weights in tile column `col` to `dest`,
// one for each of the four 8-bit read-outs of iree_hexagon_hmx_acc_read_s32.
//
// A configuration holds a binary16 scale per column, which selects the 8 bits
// that are read, and an int32 per column that is added to the accumulator
// first. The activations are stored as x + 128, so that is -128 * sum(weights).
static void iree_hexagon_hmx_write_s8_configs(HVX_Vector *dest,
                                              const hmx_s8_grid_t *grid,
                                              uint32_t col) {
  // Bits 0-7, 8-15, 16-23 and 23-30. The last one overlaps by a bit: the scale
  // for bits 24-31 is a subnormal, which reads wrong values from about 1.6e7.
  static const uint16_t scales[HMX_READOUT_PLANES] = {0x6000u, 0x4000u, 0x2000u,
                                                      0x0400u};
  const HVX_Vector ones = Q6_Vb_vsplat_R(1);
  HVX_Vector sum = Q6_V_vzero();
  for (uint32_t group = 0; group < grid->groups; group += 8u) {
    const HVX_Vector *tile = iree_hexagon_hmx_s8_grid_vector(grid, group, col);
#pragma clang loop unroll(full)
    for (uint32_t i = 0; i < 8u; ++i)
      sum = Q6_Vw_vrmpyacc_VwVubVb(sum, ones, tile[i]);
  }
  HVX_Vector bias = Q6_Vw_vsub_VwVw(Q6_V_vzero(), Q6_Vw_vasl_VwR(sum, 7));
  for (uint32_t plane = 0; plane < HMX_READOUT_PLANES; ++plane) {
    dest[2u * plane] = Q6_V_vsplat_R(scales[plane]);
    dest[2u * plane + 1u] = bias;
  }
}

void iree_hexagon_hmx_pack_s8(int8_t *dest, const int8_t *source,
                              uint32_t batch_count, uint32_t dest_batch_stride,
                              uint32_t source_batch_stride,
                              uint32_t source_stride, uint32_t actual_rows,
                              uint32_t actual_cols, uint32_t row_tiles,
                              uint32_t col_tiles, uint32_t flags) {
  assert_assume((flags & ~IREE_HEXAGON_HMX_PACK_S8_VALID_FLAGS) == 0u);
  const bool weight = flags & IREE_HEXAGON_HMX_PACK_S8_WEIGHT;
  assert_assume(batch_count >= 1u && col_tiles >= 1u);
  assert_assume(row_tiles >= (weight ? 2u : 1u));
  const uint32_t data_tiles = weight ? row_tiles - 1u : row_tiles;
  const uint32_t tile_bytes = weight
                                  ? IREE_HEXAGON_HMX_S8_WEIGHT_TILE_BYTES
                                  : IREE_HEXAGON_HMX_S8_ACTIVATION_TILE_BYTES;
  HMX_ASSUME_ALIGNED(dest, tile_bytes);
  hmx_s8_grid_t grid;
  grid.tile_shift = weight ? 3u : 4u;
  assert_assume(tile_bytes == HMX_VECTOR_BYTES << grid.tile_shift);
  grid.groups = data_tiles << grid.tile_shift;
  grid.col_tiles = col_tiles;
  grid.flip = weight ? Q6_V_vzero() : Q6_Vb_vsplat_R(0x80);
  for (uint32_t batch = 0; batch < batch_count; ++batch) {
    grid.base = (uint8_t *)dest + (size_t)batch * dest_batch_stride;
    const int8_t *matrix = source + (size_t)batch * source_batch_stride;
    if (flags & IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED)
      iree_hexagon_hmx_pack_s8_transposed(&grid, matrix, source_stride,
                                          actual_rows, actual_cols);
    else
      iree_hexagon_hmx_pack_s8_rows(&grid, matrix, source_stride, actual_rows,
                                    actual_cols);
    if (weight)
      for (uint32_t col = 0; col < col_tiles; ++col)
        iree_hexagon_hmx_write_s8_configs(
            iree_hexagon_hmx_s8_grid_vector(&grid, grid.groups, col), &grid,
            col);
  }
}

void iree_hexagon_hmx_acc_clear_s8(void) { Q6_mxclracc(); }

// Not inlined, like the f16 one: both loads must end up in one packet, which
// Hexagon clang 19 does not manage once they are inlined into a loop.
__attribute__((noinline)) void iree_hexagon_hmx_mma_s8(const int8_t *activation,
                                                       const int8_t *weight) {
  Q6_activation_ub_mxmem_RR((uint32_t)(uintptr_t)activation, HMX_ACT_RT);
  Q6_weight_b_mxmem_RR((uint32_t)(uintptr_t)weight, HMX_WEI_S8_RT);
}

void iree_hexagon_hmx_acc_read_s32(int32_t *output, const int8_t *config) {
  HMX_ASSUME_ALIGNED(output, HMX_TILE_BYTES);
  HMX_ASSUME_ALIGNED(config, IREE_HEXAGON_HMX_S8_WEIGHT_TILE_BYTES);
  uint8_t *plane = (uint8_t *)output;
  uint8_t *table = (uint8_t *)(uintptr_t)config;
  Q6_bias_mxmem2_A(table);
  Q6_mxmem_AR_after_retain_ub(plane, HMX_CVT_RS);
  Q6_bias_mxmem2_A(table + HMX_CONFIG_BYTES);
  Q6_mxmem_AR_after_retain_ub(plane + HMX_READOUT_PLANE_BYTES, HMX_CVT_RS);
  Q6_bias_mxmem2_A(table + 2u * HMX_CONFIG_BYTES);
  Q6_mxmem_AR_after_retain_ub(plane + 2u * HMX_READOUT_PLANE_BYTES, HMX_CVT_RS);
  Q6_bias_mxmem2_A(table + 3u * HMX_CONFIG_BYTES);
  Q6_mxmem_AR_after_ub(plane + 3u * HMX_READOUT_PLANE_BYTES, HMX_CVT_RS);
}

// Unpacks one read-out tile to `rows` (1 to 64) rows of `bytes` (4 to 128).
static void iree_hexagon_hmx_unpack_s32_tile(uint8_t *dest,
                                             uint32_t stride_bytes,
                                             const HVX_Vector *planes,
                                             uint32_t rows, uint32_t bytes,
                                             bool accumulate) {
  const HVX_VectorPred top_byte = Q6_Q_vand_VR(Q6_V_vsplat_R(0xff000000), -1);
  const bool whole =
      bytes == HMX_VECTOR_BYTES &&
      (((uintptr_t)dest | stride_bytes) & (HMX_VECTOR_BYTES - 1u)) == 0u;
  for (uint32_t row = 0; row < rows; row += HMX_S8_GROUP) {
    // Plane i holds byte i of the words of four rows. Transpose the 4 x 4 bytes
    // of each lane, which gives one vector of words per row.
    HVX_VectorPair low =
        Q6_Wb_vshuffoe_VbVb(planes[HMX_READOUT_PLANE_VECTORS], planes[0]);
    HVX_VectorPair high =
        Q6_Wb_vshuffoe_VbVb(planes[3u * HMX_READOUT_PLANE_VECTORS],
                            planes[2u * HMX_READOUT_PLANE_VECTORS]);
    HVX_VectorPair even = Q6_Wh_vshuffoe_VhVh(Q6_V_lo_W(high), Q6_V_lo_W(low));
    HVX_VectorPair odd = Q6_Wh_vshuffoe_VhVh(Q6_V_hi_W(high), Q6_V_hi_W(low));
    const HVX_Vector words[HMX_S8_GROUP] = {Q6_V_lo_W(even), Q6_V_lo_W(odd),
                                            Q6_V_hi_W(even), Q6_V_hi_W(odd)};
    ++planes;
    const uint32_t valid =
        rows - row < HMX_S8_GROUP ? rows - row : HMX_S8_GROUP;
    for (uint32_t s = 0; s < valid; ++s) {
      // The top byte holds bits 23-30. Shifting it right arithmetically gives
      // bits 24-31, as bit 31 equals bit 30.
      HVX_Vector value =
          Q6_V_vmux_QVV(top_byte, Q6_Vw_vasr_VwR(words[s], 1), words[s]);
      if (whole) {
        HVX_Vector *out = (HVX_Vector *)dest;
        *out = accumulate ? Q6_Vw_vadd_VwVw(*out, value) : value;
      } else {
        if (accumulate)
          value =
              Q6_Vw_vadd_VwVw(iree_hexagon_hmx_load_row(dest, bytes), value);
        iree_hexagon_hmx_store_row(dest, value, bytes);
      }
      dest += stride_bytes;
    }
  }
}

void iree_hexagon_hmx_unpack_s32_to_s32(
    int32_t *dest, const int32_t *source, uint32_t batch_count,
    uint32_t dest_batch_stride, uint32_t source_batch_stride,
    uint32_t dest_stride, uint32_t actual_rows, uint32_t actual_cols,
    uint32_t row_tiles, uint32_t col_tiles, uint32_t mode) {
  HMX_ASSUME_ALIGNED(source, HMX_TILE_BYTES);
  assert_assume(mode == IREE_HEXAGON_HMX_UNPACK_ACCUMULATE ||
                mode == IREE_HEXAGON_HMX_UNPACK_OVERWRITE);
  assert_assume(actual_rows <= 1u || dest_stride >= actual_cols);
  const bool accumulate = mode == IREE_HEXAGON_HMX_UNPACK_ACCUMULATE;
  for (uint32_t batch = 0; batch < batch_count; ++batch) {
    for (uint32_t r = 0; r < row_tiles; ++r) {
      const uint32_t row = r * IREE_HEXAGON_HMX_S8_ACTIVATION_ROWS;
      const uint32_t rows = iree_hexagon_hmx_remaining(
          actual_rows, row, IREE_HEXAGON_HMX_S8_ACTIVATION_ROWS);
      for (uint32_t c = 0; c < col_tiles; ++c) {
        const uint32_t cols = iree_hexagon_hmx_tile_extent(actual_cols, c);
        if (rows == 0u || cols == 0u)
          continue;
        const int32_t *tile = source + (size_t)batch * source_batch_stride +
                              (size_t)(r * col_tiles + c) *
                                  IREE_HEXAGON_HMX_S32_READOUT_TILE_ELEMENTS;
        int32_t *out = dest + (size_t)batch * dest_batch_stride +
                       (size_t)row * dest_stride + c * HMX_TILE;
        iree_hexagon_hmx_unpack_s32_tile(
            (uint8_t *)out, dest_stride * (uint32_t)sizeof(int32_t),
            (const HVX_Vector *)tile, rows, cols * (uint32_t)sizeof(int32_t),
            accumulate);
      }
    }
  }
}
