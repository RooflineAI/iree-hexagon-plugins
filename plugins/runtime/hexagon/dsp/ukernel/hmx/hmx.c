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

typedef uint8_t hmx_half_vector_t __attribute__((vector_size(64), aligned(64)));
typedef union {
  HVX_Vector vector;
  hmx_half_vector_t halves[2];
} hmx_vector_halves_t;

// Whether every row of a full tile at `origin`, `stride` elements of
// `element_bytes` apart, starts `alignment`-aligned: then the tile takes the
// plain vector fast path, otherwise the byte-range path below.
static inline bool iree_hexagon_hmx_rows_aligned(const void *origin,
                                                 uint32_t stride,
                                                 uint32_t element_bytes,
                                                 uint32_t alignment) {
  return ((uintptr_t)origin % alignment) == 0u &&
         ((stride * element_bytes) % alignment) == 0u;
}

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
// Byte-range vector access at any address.
//
// Row-major operands (pack sources, unpack destinations) may start anywhere:
// a batch slice of a ragged matrix is not aligned to anything but its element.
// These helpers move bytes [begin, end) of the 128-byte window at `p` and touch
// only the (at most two) aligned 128-byte blocks that hold those bytes, so they
// never read or write memory outside the operand. An aligned window costs one
// load or store, as a plain vector access does; an unaligned one costs one
// more load or masked store and a byte rotation.
//===----------------------------------------------------------------------===//

// Predicate of lanes [0, n), n in [0, 128]. vsetq takes n modulo 128 and
// vsetq2 maps 0 to all lanes, so each covers one end of the range.
static inline HVX_VectorPred iree_hexagon_hmx_lanes_below(uint32_t n) {
  assert_assume(n <= HMX_VECTOR_BYTES);
  return n == 0u ? Q6_Q_vsetq_R(0) : Q6_Q_vsetq2_R(n);
}

// Predicate of lanes [begin, end), 0 <= begin <= end <= 128.
static inline HVX_VectorPred iree_hexagon_hmx_lanes(uint32_t begin,
                                                    uint32_t end) {
  assert_assume(begin <= end);
  assert_assume(end <= HMX_VECTOR_BYTES);
  return Q6_Q_and_QQn(iree_hexagon_hmx_lanes_below(end),
                      iree_hexagon_hmx_lanes_below(begin));
}

// Returns a vector whose lanes [begin, end) hold p[begin, end),
// 0 <= begin < end <= 128. The other lanes are unspecified.
static inline HVX_Vector
iree_hexagon_hmx_load_bytes(const uint8_t *p, uint32_t begin, uint32_t end) {
  assert_assume(begin < end);
  assert_assume(end <= HMX_VECTOR_BYTES);
  uintptr_t address = (uintptr_t)p;
  uint32_t offset = (uint32_t)(address & (HMX_VECTOR_BYTES - 1u));
  const HVX_Vector *block = (const HVX_Vector *)(address - offset);
  if (offset == 0u) {
    return block[0];
  }
  // Window lanes [0, split) are in block 0, lanes [split, 128) in block 1.
  uint32_t split = HMX_VECTOR_BYTES - offset;
  HVX_Vector lo = begin < split ? block[0] : block[1];
  HVX_Vector hi = end > split ? block[1] : lo;
  return Q6_V_valign_VVR(hi, lo, offset);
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

// Stores lanes [begin, end) of `value` to p[begin, end),
// 0 <= begin < end <= 128.
static inline void iree_hexagon_hmx_store_bytes(uint8_t *p, HVX_Vector value,
                                                uint32_t begin, uint32_t end) {
  assert_assume(begin < end);
  assert_assume(end <= HMX_VECTOR_BYTES);
  uintptr_t address = (uintptr_t)p;
  uint32_t offset = (uint32_t)(address & (HMX_VECTOR_BYTES - 1u));
  HVX_Vector *block = (HVX_Vector *)(address - offset);
  if (offset == 0u) {
    if (begin == 0u && end == HMX_VECTOR_BYTES) {
      block[0] = value;
    } else {
      Q6_vmem_QRIV(iree_hexagon_hmx_lanes(begin, end), block, value);
    }
    return;
  }
  // Rotate window lane i to block lane offset + i (modulo 128).
  HVX_Vector rotated = Q6_V_vlalign_VVR(value, value, offset);
  uint32_t first = offset + begin, last = offset + end;
  if (first < HMX_VECTOR_BYTES) {
    Q6_vmem_QRIV(iree_hexagon_hmx_lanes(
                     first, last < HMX_VECTOR_BYTES ? last : HMX_VECTOR_BYTES),
                 block, rotated);
  }
  if (last > HMX_VECTOR_BYTES) {
    uint32_t from = first > HMX_VECTOR_BYTES ? first - HMX_VECTOR_BYTES : 0u;
    Q6_vmem_QRIV(iree_hexagon_hmx_lanes(from, last - HMX_VECTOR_BYTES),
                 block + 1, rotated);
  }
}

// Lanes [0, 64) of `first` and lanes [0, 64) of `second` as one vector.
static inline HVX_Vector iree_hexagon_hmx_join_halves(HVX_Vector first,
                                                      HVX_Vector second) {
  return Q6_V_vmux_QVV(iree_hexagon_hmx_lanes_below(HMX_VECTOR_BYTES / 2u),
                       first, Q6_V_vror_VR(second, HMX_VECTOR_BYTES / 2u));
}

// Two full 32-element f16 rows, each starting 64-byte aligned, as one vector:
// `row0` in lanes [0, 64), `row1` in lanes [64, 128). A 64-byte-aligned row
// lies in one aligned 128-byte block, so each row is one aligned load and a
// rotation, and nothing outside the two rows is read.
static inline HVX_Vector iree_hexagon_hmx_load_aligned_row_pair_f16(
    const _Float16 *row0, const _Float16 *row1, HVX_VectorPred low_half) {
  uintptr_t a0 = (uintptr_t)row0, a1 = (uintptr_t)row1;
  HVX_Vector b0 =
      *(const HVX_Vector *)(a0 & ~(uintptr_t)(HMX_VECTOR_BYTES - 1u));
  HVX_Vector b1 =
      *(const HVX_Vector *)(a1 & ~(uintptr_t)(HMX_VECTOR_BYTES - 1u));
  // valign by (offset) puts the row at lane 0; by (offset + 64) at lane 64.
  HVX_Vector first = Q6_V_valign_VVR(b0, b0, (uint32_t)a0);
  HVX_Vector second =
      Q6_V_valign_VVR(b1, b1, (uint32_t)a1 + HMX_VECTOR_BYTES / 2u);
  return Q6_V_vmux_QVV(low_half, first, second);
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
// These helpers see registers only. Which addresses are read and written, and
// in which order when the two overlap, is up to the caller.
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

// The `bytes` at `p`, then zeros. `whole`: a complete aligned vector.
static inline __attribute__((always_inline)) HVX_Vector
iree_hexagon_hmx_load_padded_row(const uint8_t *p, uint32_t bytes, bool whole) {
  if (whole)
    return *(const HVX_Vector *)p;
  return Q6_V_vmux_QVV(iree_hexagon_hmx_lanes_below(bytes),
                       iree_hexagon_hmx_load_row(p, bytes), Q6_V_vzero());
}

// Applies `op` to `pairs` (at least 2) pairs of vectors. Pair i is loaded from
// load0 and load1 + i * load_step, and its results are stored to store0 and
// store1 + i * store_step, in order. A pair can be stored over itself, but not
// over one that is not loaded yet: three pairs are in flight, one loading, one
// in the transform and one storing. Hexagon clang 19 does not overlap them
// itself, and the plain loop takes twice as long. The constants
// `whole` (see iree_hexagon_hmx_load_padded_row) and `store_second` (false
// drops the second result) select the variant.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_run_row_pairs(const uint8_t *load0, const uint8_t *load1,
                               uint32_t load_step, uint8_t *store0,
                               uint8_t *store1, uint32_t store_step,
                               uint32_t pairs, hmx_pair_op_t op,
                               uint32_t load_bytes, bool whole,
                               bool store_second) {
  assert_assume(pairs >= 2u);
  HVX_VectorPair done = iree_hexagon_hmx_pair_op(
      iree_hexagon_hmx_load_padded_row(load0, load_bytes, whole),
      iree_hexagon_hmx_load_padded_row(load1, load_bytes, whole), op);
  load0 += load_step;
  load1 += load_step;
  HVX_Vector first = iree_hexagon_hmx_load_padded_row(load0, load_bytes, whole);
  HVX_Vector second =
      iree_hexagon_hmx_load_padded_row(load1, load_bytes, whole);
  for (uint32_t pair = 2; pair < pairs; ++pair) {
    load0 += load_step;
    load1 += load_step;
    HVX_VectorPair next = iree_hexagon_hmx_pair_op(first, second, op);
    first = iree_hexagon_hmx_load_padded_row(load0, load_bytes, whole);
    *(HVX_Vector *)store0 = Q6_V_lo_W(done);
    second = iree_hexagon_hmx_load_padded_row(load1, load_bytes, whole);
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
// Lanes and rows outside are zero, because HMX has no masking. `whole`: the
// rows are complete aligned vectors.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_pack_columns(HVX_Vector *left, HVX_Vector *right,
                              const uint8_t *row, uint32_t stride_bytes,
                              uint32_t rows, uint32_t bytes, bool pair,
                              bool whole) {
  HMX_ASSUME_TILE_EXTENT(rows);
  const HVX_Vector zero = Q6_V_vzero();
  uint32_t p = 0;
  if (rows >= 4u) {
    p = rows / 2u;
    iree_hexagon_hmx_run_row_pairs(row, row + stride_bytes, 2u * stride_bytes,
                                   (uint8_t *)left, (uint8_t *)right,
                                   HMX_VECTOR_BYTES, p, HMX_INTERLEAVE, bytes,
                                   whole, pair);
    row += 2u * p * stride_bytes;
  }
  for (; p < (rows + 1u) / 2u; ++p, row += 2u * stride_bytes) {
    HVX_VectorPair tiles = iree_hexagon_hmx_interleave_row_pair(
        iree_hexagon_hmx_load_padded_row(row, bytes, whole),
        2u * p + 1u < rows
            ? iree_hexagon_hmx_load_padded_row(row + stride_bytes, bytes, whole)
            : zero);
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

// Packs one row of `col_tiles` tiles from `rows` (0 to 32) valid rows of `cols`
// elements, two column tiles at a time.
static __attribute__((noinline)) void
iree_hexagon_hmx_pack_tile_row(HVX_Vector *tile, const uint8_t *source,
                               uint32_t stride_bytes, uint32_t rows,
                               uint32_t cols, uint32_t col_tiles) {
  const bool aligned =
      (((uintptr_t)source | stride_bytes) % HMX_VECTOR_BYTES) == 0u;
  uint32_t left = rows ? cols * (uint32_t)sizeof(_Float16) : 0u;
  while (col_tiles) {
    HVX_Vector *next = tile + HMX_TILE_VECTORS;
    if (left > HMX_VECTOR_BYTES / 2u) {
      uint32_t bytes = left < HMX_VECTOR_BYTES ? left : HMX_VECTOR_BYTES;
      if (aligned && bytes == HMX_VECTOR_BYTES)
        iree_hexagon_hmx_pack_columns(tile, next, source, stride_bytes, rows,
                                      HMX_VECTOR_BYTES, true, true);
      else
        iree_hexagon_hmx_pack_columns(tile, next, source, stride_bytes, rows,
                                      bytes, true, false);
      source += HMX_VECTOR_BYTES;
      left -= bytes;
      tile = next + HMX_TILE_VECTORS;
      col_tiles -= 2u;
      continue;
    }
    if (left == HMX_VECTOR_BYTES / 2u && stride_bytes == left &&
        (uintptr_t)source % HMX_VECTOR_BYTES == 0u) {
      iree_hexagon_hmx_pack_full_rows(tile, (const HVX_Vector *)source, rows,
                                      HMX_TILE_VECTORS, true);
      left = 0u;
    } else if (left) {
      iree_hexagon_hmx_pack_columns(tile, next, source, stride_bytes, rows,
                                    left, false, false);
      left = 0u;
    } else {
      iree_hexagon_hmx_zero_tile(tile);
    }
    tile = next;
    --col_tiles;
  }
}

// One stage of the 32x32 transpose ladder. For every vector pair (i, i+d) whose
// low index satisfies (i / d) % 2 == 0, Q6_W_vshuff_VVR(v[i+d], v[i], rt)
// shuffles the pair at |rt|/2-halfword block granularity; the low result
// replaces v[i] and the high result replaces v[i+d]. Each such op is a pure
// permutation of the tile's 10-bit linear index (it swaps one vector-select bit
// with one within-vector offset bit), so a fixed sequence of these stages
// realizes the transpose. Ported from the playground transposed HMX kernel
// (hmx_matmul_hexkl_dma_hoisted_transposed.c), bit-verified on the simulator.
//
// The pairs are disjoint, so each pair is shuffled in place. The stage is
// inlined, so `d` is a constant and the division folds away.
static inline void
iree_hexagon_hmx_vshuff_cross_stage(HVX_Vector v[HMX_TILE_VECTORS], uint32_t d,
                                    int32_t rt) {
#pragma clang loop unroll(full)
  for (uint32_t i = 0; i < HMX_TILE_VECTORS; ++i) {
    if ((i / d) % 2u == 0u) {
      HVX_VectorPair w = Q6_W_vshuff_VVR(v[i + d], v[i], rt);
      v[i] = Q6_V_lo_W(w);
      v[i + d] = Q6_V_hi_W(w);
    }
  }
}

// General loader of iree_hexagon_hmx_pack_transposed_tile: two other-rows per
// vector, any alignment, rows and lanes outside the valid region zeroed.
static __attribute__((noinline)) void iree_hexagon_hmx_load_transposed_general(
    HVX_Vector v[HMX_TILE_VECTORS], const _Float16 *source,
    uint32_t source_stride, uint32_t valid_interleave, uint32_t valid_other) {
  HMX_ASSUME_TILE_EXTENT(valid_interleave);
  HMX_ASSUME_TILE_EXTENT(valid_other);
  const uint32_t bytes = valid_interleave * sizeof(_Float16);
  const uint32_t half = HMX_VECTOR_BYTES / 2u;
  HVX_VectorPred valid = Q6_Q_or_QQ(iree_hexagon_hmx_lanes_below(bytes),
                                    iree_hexagon_hmx_lanes(half, half + bytes));
  HVX_Vector zero = Q6_V_vzero();
  uint32_t p = 0;
  for (; p < valid_other / 2u; ++p) {
    const _Float16 *row0 = source + (size_t)(2u * p) * source_stride;
    HVX_Vector first =
        iree_hexagon_hmx_load_bytes((const uint8_t *)row0, 0, bytes);
    HVX_Vector second = iree_hexagon_hmx_load_bytes(
        (const uint8_t *)(row0 + source_stride), 0, bytes);
    v[p] =
        Q6_V_vmux_QVV(valid, iree_hexagon_hmx_join_halves(first, second), zero);
  }
  if (valid_other & 1u) {
    const _Float16 *row0 = source + (size_t)(2u * p) * source_stride;
    HVX_Vector first =
        iree_hexagon_hmx_load_bytes((const uint8_t *)row0, 0, bytes);
    v[p++] = Q6_V_vmux_QVV(iree_hexagon_hmx_lanes_below(bytes), first, zero);
  }
  for (; p < HMX_TILE_VECTORS; ++p)
    v[p] = zero;
}

// A single transposed input tile can overlap its packed output. The entire
// tile must be read before the first destination store in that case. Keep
// its aligned scratch frame out of the disjoint path.
static __attribute__((noinline)) void
iree_hexagon_hmx_load_transposed_overlapping(HVX_Vector *packed,
                                             const _Float16 *source,
                                             uint32_t source_stride,
                                             uint32_t valid_interleave,
                                             uint32_t valid_other) {
  HMX_ASSUME_TILE_EXTENT(valid_interleave);
  HMX_ASSUME_TILE_EXTENT(valid_other);
  HVX_Vector saved[HMX_TILE_VECTORS];
  iree_hexagon_hmx_load_transposed_general(saved, source, source_stride,
                                           valid_interleave, valid_other);
  memcpy(packed, saved, sizeof(saved));
}

// Packs one tile of a TRANSPOSED row-major source. `source` (tile origin) is
// stored [other][interleave] with `source_stride` elements between
// other-rows, so the logical tile[i][o] lives at source[o * stride + i]. The
// tile is loaded two other-rows per vector (lanes index the interleave axis),
// with the rows and lanes outside the valid region zeroed, then a 5-stage
// vshuff ladder performs the 32x32 transpose AND the HMX row-pair interleave in
// one pass. The result is byte-identical to packing the zero-padded logical
// tile with iree_hexagon_hmx_pack_tile.
// `aligned`: every other-row of the tile starts 64-byte aligned.
static __attribute__((noinline)) void iree_hexagon_hmx_pack_transposed_tile(
    HVX_Vector *packed, const _Float16 *source, uint32_t source_stride,
    uint32_t valid_interleave, uint32_t valid_other, bool aligned) {
  HMX_ASSUME_TILE_EXTENT(valid_interleave);
  HMX_ASSUME_TILE_EXTENT(valid_other);
  HVX_Vector v[HMX_TILE_VECTORS];
  if (valid_interleave == HMX_TILE && valid_other == HMX_TILE &&
      source_stride == HMX_TILE && (uintptr_t)source % HMX_VECTOR_BYTES == 0) {
    memcpy(v, source, sizeof(v));
  } else if (aligned && valid_interleave == HMX_TILE &&
             valid_other == HMX_TILE) {
    // Fast path: a full tile whose other-rows are 64-byte aligned.
    HVX_VectorPred low_half =
        iree_hexagon_hmx_lanes_below(HMX_VECTOR_BYTES / 2u);
#pragma clang loop unroll(full)
    for (uint32_t p = 0; p < HMX_TILE_VECTORS; ++p) {
      const _Float16 *o0 = source + (size_t)(2u * p) * source_stride;
      v[p] = iree_hexagon_hmx_load_aligned_row_pair_f16(o0, o0 + source_stride,
                                                        low_half);
    }
  } else {
    // Use the output tile as scratch for the irregular loads. Keeping the
    // local tile's address private lets the compiler allocate its lanes to
    // registers throughout the constant-index shuffle network.
    const _Float16 *source_end =
        source + (size_t)(valid_other - 1u) * source_stride + valid_interleave;
    if ((uintptr_t)source < (uintptr_t)(packed + HMX_TILE_VECTORS) &&
        (uintptr_t)packed < (uintptr_t)source_end) {
      iree_hexagon_hmx_load_transposed_overlapping(
          packed, source, source_stride, valid_interleave, valid_other);
    } else {
      iree_hexagon_hmx_load_transposed_general(packed, source, source_stride,
                                               valid_interleave, valid_other);
    }
    memcpy(v, packed, sizeof(v));
  }

  iree_hexagon_hmx_vshuff_cross_stage(v, 1u, -4);
  iree_hexagon_hmx_vshuff_cross_stage(v, 8u, -8);
  iree_hexagon_hmx_vshuff_cross_stage(v, 4u, -8);
  iree_hexagon_hmx_vshuff_cross_stage(v, 2u, -8);
  iree_hexagon_hmx_vshuff_cross_stage(v, 1u, -4);

#pragma clang loop unroll(full)
  for (uint32_t q = 0; q < HMX_TILE_VECTORS; ++q) {
    packed[q] = v[q];
  }
}

static void iree_hexagon_hmx_pack_grid(_Float16 *dest, const _Float16 *source,
                                       uint32_t source_stride,
                                       uint32_t actual_rows,
                                       uint32_t actual_cols, uint32_t row_tiles,
                                       uint32_t col_tiles) {
  HVX_Vector *tiles = (HVX_Vector *)dest;
  for (uint32_t row_tile = 0; row_tile < row_tiles; ++row_tile) {
    iree_hexagon_hmx_pack_tile_row(
        tiles,
        (const uint8_t *)(source + (size_t)row_tile * HMX_TILE * source_stride),
        source_stride * (uint32_t)sizeof(_Float16),
        iree_hexagon_hmx_tile_extent(actual_rows, row_tile), actual_cols,
        col_tiles);
    tiles += col_tiles * HMX_TILE_VECTORS;
  }
}

static void iree_hexagon_hmx_pack_transposed_grid(
    _Float16 *dest, const _Float16 *source, uint32_t source_stride,
    uint32_t actual_rows, uint32_t actual_cols, uint32_t row_tiles,
    uint32_t col_tiles) {
  // Tile origins are 32 elements (64 bytes) or 32 rows apart, so all rows of
  // all tiles are 64-byte aligned exactly when the first one is.
  bool aligned = iree_hexagon_hmx_rows_aligned(
      source, source_stride, sizeof(_Float16), HMX_VECTOR_BYTES / 2u);
  HVX_Vector *tile = (HVX_Vector *)dest;
  for (uint32_t row_tile = 0; row_tile < row_tiles; ++row_tile) {
    uint32_t valid_rows = iree_hexagon_hmx_tile_extent(actual_rows, row_tile);
    for (uint32_t col_tile = 0; col_tile < col_tiles;
         ++col_tile, tile += HMX_TILE_VECTORS) {
      uint32_t valid_cols = iree_hexagon_hmx_tile_extent(actual_cols, col_tile);
      if (valid_rows == 0u || valid_cols == 0u) {
        iree_hexagon_hmx_zero_tile(tile);
        continue;
      }
      iree_hexagon_hmx_pack_transposed_tile(
          tile,
          source + (size_t)col_tile * HMX_TILE * source_stride +
              row_tile * HMX_TILE,
          source_stride, valid_rows, valid_cols, aligned);
    }
  }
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
  uint32_t row_bytes = cols * sizeof(_Float16);
  HVX_Vector zero = Q6_V_vzero();
  HVX_VectorPred valid = iree_hexagon_hmx_lanes_below(row_bytes);
  for (uint32_t p = vectors; p-- > 0;) {
    uint32_t row = 2u * p;
    if (row >= rows) {
      tile[p] = zero;
      continue;
    }
    bool paired = row + 1u < rows;
    const uint8_t *source = (const uint8_t *)buffer + row * row_bytes;
    HVX_Vector data = iree_hexagon_hmx_load_bytes(
        source, 0, paired ? 2u * row_bytes : row_bytes);
    HVX_Vector first = Q6_V_vmux_QVV(valid, data, zero);
    HVX_Vector second =
        paired ? Q6_V_vmux_QVV(valid, Q6_V_vror_VR(data, row_bytes), zero)
               : zero;
    HVX_Vector pair_rows = iree_hexagon_hmx_join_halves(first, second);
    tile[p] = interleave ? Q6_Vh_vshuff_Vh(pair_rows) : pair_rows;
  }
}

static void iree_hexagon_hmx_pack_tile_in_place(_Float16 *buffer, uint32_t rows,
                                                uint32_t cols,
                                                bool transposed) {
  if (transposed) {
    iree_hexagon_hmx_expand_compact_rows(buffer, cols, rows, HMX_TILE, false);
    iree_hexagon_hmx_pack_transposed_tile((HVX_Vector *)buffer, buffer,
                                          HMX_TILE, HMX_TILE, HMX_TILE, true);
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

// Writes the first `valid_cols` f16 elements of `row` (lanes [0, 64)) to
// `dest`, added to what is there in accumulate mode.
static inline void iree_hexagon_hmx_unpack_row_f16(_Float16 *dest,
                                                   HVX_Vector row,
                                                   uint32_t valid_cols,
                                                   uint32_t mode) {
  HMX_ASSUME_TILE_EXTENT(valid_cols);
  uint32_t bytes = valid_cols * (uint32_t)sizeof(_Float16);
  if (mode == IREE_HEXAGON_HMX_UNPACK_ACCUMULATE) {
    row = Q6_Vhf_vadd_VhfVhf(
        iree_hexagon_hmx_load_bytes((const uint8_t *)dest, 0u, bytes), row);
  }
  iree_hexagon_hmx_store_bytes((uint8_t *)dest, row, 0u, bytes);
}

// Writes the first `valid_cols` f32 elements of `row` (lanes [0, 128)) to
// `dest`, added to what is there in accumulate mode.
static inline void iree_hexagon_hmx_unpack_row_f32(float *dest, HVX_Vector row,
                                                   uint32_t valid_cols,
                                                   uint32_t mode) {
  HMX_ASSUME_TILE_EXTENT(valid_cols);
  uint32_t bytes = valid_cols * (uint32_t)sizeof(float);
  if (mode == IREE_HEXAGON_HMX_UNPACK_ACCUMULATE) {
    row = Q6_Vsf_vadd_VsfVsf(
        iree_hexagon_hmx_load_bytes((const uint8_t *)dest, 0u, bytes), row);
  }
  iree_hexagon_hmx_store_bytes((uint8_t *)dest, row, 0u, bytes);
}

// Unpacks one read-out tile (row-pair interleaved f16, the packer's layout)
// into the valid `valid_rows` x `valid_cols` region at `dest`. Q6_Vh_vdeal_Vh,
// the inverse of the packer's vshuffh, splits each vector into its two rows.
static __attribute__((noinline)) void iree_hexagon_hmx_unpack_tile_f16_general(
    _Float16 *dest, const HVX_Vector *src, uint32_t dest_stride,
    uint32_t valid_rows, uint32_t valid_cols, uint32_t mode) {
  HMX_ASSUME_TILE_EXTENT(valid_rows);
  HMX_ASSUME_TILE_EXTENT(valid_cols);
  for (uint32_t row_pair = 0; 2u * row_pair < valid_rows; ++row_pair) {
    HVX_Vector rows = Q6_Vh_vdeal_Vh(src[row_pair]);
    uint32_t row0 = 2u * row_pair;
    iree_hexagon_hmx_unpack_row_f16(dest + (size_t)row0 * dest_stride, rows,
                                    valid_cols, mode);
    if (row0 + 1u < valid_rows) {
      iree_hexagon_hmx_unpack_row_f16(dest + (size_t)(row0 + 1u) * dest_stride,
                                      Q6_V_vror_VR(rows, HMX_VECTOR_BYTES / 2u),
                                      valid_cols, mode);
    }
  }
}

static inline __attribute__((always_inline)) void
iree_hexagon_hmx_unpack_tile_f16(_Float16 *dest, const HVX_Vector *src,
                                 uint32_t dest_stride, uint32_t valid_rows,
                                 uint32_t valid_cols, uint32_t mode,
                                 bool aligned) {
  HMX_ASSUME_TILE_EXTENT(valid_rows);
  HMX_ASSUME_TILE_EXTENT(valid_cols);
  if (!aligned || valid_rows != HMX_TILE || valid_cols != HMX_TILE) {
    iree_hexagon_hmx_unpack_tile_f16_general(dest, src, dest_stride, valid_rows,
                                             valid_cols, mode);
    return;
  }
  // Fast path: a full tile whose destination rows are 64-byte aligned. Each
  // row pair is one vector operation on the two half-vector rows.
  if (mode == IREE_HEXAGON_HMX_UNPACK_ACCUMULATE) {
    HVX_VectorPred low_half =
        iree_hexagon_hmx_lanes_below(HMX_VECTOR_BYTES / 2u);
    for (uint32_t row_pair = 0; row_pair < HMX_TILE / 2u; ++row_pair) {
      hmx_vector_halves_t rows;
      rows.vector = Q6_Vh_vdeal_Vh(src[row_pair]);
      _Float16 *row0 = dest + (size_t)(2u * row_pair) * dest_stride;
      _Float16 *row1 = row0 + dest_stride;
      rows.vector = Q6_Vhf_vadd_VhfVhf(
          iree_hexagon_hmx_load_aligned_row_pair_f16(row0, row1, low_half),
          rows.vector);
      *(hmx_half_vector_t *)row0 = rows.halves[0];
      *(hmx_half_vector_t *)row1 = rows.halves[1];
    }
    return;
  }
  for (uint32_t row_pair = 0; row_pair < HMX_TILE / 2u; ++row_pair) {
    hmx_vector_halves_t rows;
    rows.vector = Q6_Vh_vdeal_Vh(src[row_pair]);
    _Float16 *row0 = dest + (size_t)(2u * row_pair) * dest_stride;
    *(hmx_half_vector_t *)row0 = rows.halves[0];
    *(hmx_half_vector_t *)(row0 + dest_stride) = rows.halves[1];
  }
}

// As iree_hexagon_hmx_unpack_tile_f16, widening each row pair to f32 first.
static __attribute__((noinline)) void iree_hexagon_hmx_unpack_tile_f32_general(
    float *dest, const HVX_Vector *src, uint32_t dest_stride,
    uint32_t valid_rows, uint32_t valid_cols, uint32_t mode) {
  HMX_ASSUME_TILE_EXTENT(valid_rows);
  HMX_ASSUME_TILE_EXTENT(valid_cols);
  for (uint32_t row_pair = 0; 2u * row_pair < valid_rows; ++row_pair) {
    HVX_VectorPair rows = Q6_Wsf_vcvt_Vhf(src[row_pair]);
    uint32_t row0 = 2u * row_pair;
    iree_hexagon_hmx_unpack_row_f32(dest + (size_t)row0 * dest_stride,
                                    Q6_V_lo_W(rows), valid_cols, mode);
    if (row0 + 1u < valid_rows) {
      iree_hexagon_hmx_unpack_row_f32(dest + (size_t)(row0 + 1u) * dest_stride,
                                      Q6_V_hi_W(rows), valid_cols, mode);
    }
  }
}

static inline __attribute__((always_inline)) void
iree_hexagon_hmx_unpack_tile_f32(float *dest, const HVX_Vector *src,
                                 uint32_t dest_stride, uint32_t valid_rows,
                                 uint32_t valid_cols, uint32_t mode,
                                 bool aligned) {
  HMX_ASSUME_TILE_EXTENT(valid_rows);
  HMX_ASSUME_TILE_EXTENT(valid_cols);
  if (!aligned || valid_rows != HMX_TILE || valid_cols != HMX_TILE) {
    iree_hexagon_hmx_unpack_tile_f32_general(dest, src, dest_stride, valid_rows,
                                             valid_cols, mode);
    return;
  }
  // Fast path: a full tile whose destination rows are vector aligned.
  if (mode == IREE_HEXAGON_HMX_UNPACK_ACCUMULATE) {
    for (uint32_t row_pair = 0; row_pair < HMX_TILE / 2u; ++row_pair) {
      HVX_VectorPair rows = Q6_Wsf_vcvt_Vhf(src[row_pair]);
      HVX_Vector *row0 =
          (HVX_Vector *)(dest + (size_t)(2u * row_pair) * dest_stride);
      HVX_Vector *row1 = (HVX_Vector *)((float *)row0 + dest_stride);
      *row0 = Q6_Vsf_vadd_VsfVsf(*row0, Q6_V_lo_W(rows));
      *row1 = Q6_Vsf_vadd_VsfVsf(*row1, Q6_V_hi_W(rows));
    }
    return;
  }
  for (uint32_t row_pair = 0; row_pair < HMX_TILE / 2u; ++row_pair) {
    HVX_VectorPair rows = Q6_Wsf_vcvt_Vhf(src[row_pair]);
    HVX_Vector *row0 =
        (HVX_Vector *)(dest + (size_t)(2u * row_pair) * dest_stride);
    *row0 = Q6_V_lo_W(rows);
    *(HVX_Vector *)((float *)row0 + dest_stride) = Q6_V_hi_W(rows);
  }
}

// One batch of an unpack: walks the row-major tile grid and the valid region
// of each tile; padding tiles are skipped, so the destination stays exactly
// its logical size.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_unpack_grid_mode(void *dest, const _Float16 *source,
                                  uint32_t dest_stride, uint32_t actual_rows,
                                  uint32_t actual_cols, uint32_t row_tiles,
                                  uint32_t col_tiles, uint32_t mode,
                                  uint32_t element_bytes) {
  bool aligned = iree_hexagon_hmx_rows_aligned(dest, dest_stride, element_bytes,
                                               HMX_TILE * element_bytes);
  for (uint32_t r = 0; r < row_tiles; ++r) {
    uint32_t rows = iree_hexagon_hmx_tile_extent(actual_rows, r);
    if (!rows)
      continue;
    for (uint32_t c = 0; c < col_tiles; ++c) {
      uint32_t cols = iree_hexagon_hmx_tile_extent(actual_cols, c);
      if (!cols)
        continue;
      const HVX_Vector *tile =
          (const HVX_Vector *)((const uint8_t *)source +
                               (size_t)(r * col_tiles + c) * HMX_TILE_BYTES);
      size_t offset = (size_t)(r * HMX_TILE) * dest_stride + c * HMX_TILE;
      if (element_bytes == sizeof(float)) {
        iree_hexagon_hmx_unpack_tile_f32((float *)dest + offset, tile,
                                         dest_stride, rows, cols, mode,
                                         aligned);
      } else {
        iree_hexagon_hmx_unpack_tile_f16((_Float16 *)dest + offset, tile,
                                         dest_stride, rows, cols, mode,
                                         aligned);
      }
    }
  }
}

static void
iree_hexagon_hmx_unpack_grid_f32(float *dest, const _Float16 *source,
                                 uint32_t dest_stride, uint32_t actual_rows,
                                 uint32_t actual_cols, uint32_t row_tiles,
                                 uint32_t col_tiles, uint32_t mode) {
  if (mode == IREE_HEXAGON_HMX_UNPACK_ACCUMULATE) {
    iree_hexagon_hmx_unpack_grid_mode(
        dest, source, dest_stride, actual_rows, actual_cols, row_tiles,
        col_tiles, IREE_HEXAGON_HMX_UNPACK_ACCUMULATE, sizeof(float));
  } else {
    iree_hexagon_hmx_unpack_grid_mode(
        dest, source, dest_stride, actual_rows, actual_cols, row_tiles,
        col_tiles, IREE_HEXAGON_HMX_UNPACK_OVERWRITE, sizeof(float));
  }
}

static void
iree_hexagon_hmx_unpack_grid_f16(_Float16 *dest, const _Float16 *source,
                                 uint32_t dest_stride, uint32_t actual_rows,
                                 uint32_t actual_cols, uint32_t row_tiles,
                                 uint32_t col_tiles, uint32_t mode) {
  if (mode == IREE_HEXAGON_HMX_UNPACK_ACCUMULATE) {
    iree_hexagon_hmx_unpack_grid_mode(
        dest, source, dest_stride, actual_rows, actual_cols, row_tiles,
        col_tiles, IREE_HEXAGON_HMX_UNPACK_ACCUMULATE, sizeof(_Float16));
  } else {
    iree_hexagon_hmx_unpack_grid_mode(
        dest, source, dest_stride, actual_rows, actual_cols, row_tiles,
        col_tiles, IREE_HEXAGON_HMX_UNPACK_OVERWRITE, sizeof(_Float16));
  }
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
        actual_cols, row_tiles, col_tiles, mode);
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
  // occupies vector p in both layouts, whatever the number of rows; vdeal
  // each full pair in place. An odd last row fills only the low half of its
  // vector, so store just those 64 bytes and leave the rest of the slot
  // untouched. The full tile gets its own loop with a constant trip count.
  if (cols == HMX_TILE) {
    if (rows == HMX_TILE) {
      for (uint32_t p = 0; p < HMX_TILE_VECTORS; ++p)
        tile[p] = Q6_Vh_vdeal_Vh(tile[p]);
      return;
    }
    uint32_t pairs = rows / 2u;
    for (uint32_t p = 0; p < pairs; ++p)
      tile[p] = Q6_Vh_vdeal_Vh(tile[p]);
    if (rows & 1u) {
      iree_hexagon_hmx_store_bytes((uint8_t *)&tile[pairs],
                                   Q6_Vh_vdeal_Vh(tile[pairs]), 0u,
                                   HMX_VECTOR_BYTES / 2u);
    }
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
    iree_hexagon_hmx_store_bytes(dest, compact, 0,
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
        actual_cols, row_tiles, col_tiles, mode);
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
// This makes every tile contiguous, in the order of the physical rows. For a
// transposed source, the tile kernel then moves whole tiles as it transposes
// them. Unpack runs the inverse passes in the opposite order.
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
                                   pairs, op, HMX_VECTOR_BYTES, true, true);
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

// Pass 2 for two tiles, as straight-line code. Pass 1 alternates the vectors of
// the left and the right tile, so the index map rotates five bits right.
// Besides the fixed indices 0 and 31, its cycles have length five and the six
// representatives listed here.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_permute_two_tiles(HVX_Vector *v, bool inverse) {
  static const uint8_t leaders[] = {1, 3, 5, 7, 11, 15};
#pragma clang loop unroll(full)
  for (uint32_t n = 0; n < sizeof(leaders); ++n) {
    uint32_t i = leaders[n];
    HVX_Vector held = v[i];
#pragma clang loop unroll(full)
    for (uint32_t step = 0; step < 5; ++step) {
      uint32_t next =
          inverse ? ((i << 1) & 31u) | (i >> 4) : (i >> 1) | ((i & 1) << 4);
      HVX_Vector data = v[next];
      v[next] = held;
      held = data;
      i = next;
    }
  }
}

// Pass 2, or its inverse.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_permute_panels(HVX_Vector *v, uint32_t panels, uint32_t width,
                                bool inverse) {
  if (width == 2u) {
    for (uint32_t panel = 0; panel < panels; ++panel)
      iree_hexagon_hmx_permute_two_tiles(v + panel * 2u * HMX_TILE_VECTORS,
                                         inverse);
  } else if (width <= 4u) {
    iree_hexagon_hmx_move_panels(
        v, panels, width, kPanelMoves + (width == 3u ? 0u : 48u), inverse);
  } else {
    iree_hexagon_hmx_permute_wide_panels(v, panels, width, inverse);
  }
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
      iree_hexagon_hmx_pack_transposed_tile(v, (const _Float16 *)v, HMX_TILE,
                                            HMX_TILE, HMX_TILE, true);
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
      iree_hexagon_hmx_pack_transposed_tile(v + to * HMX_TILE_VECTORS,
                                            (const _Float16 *)source, HMX_TILE,
                                            HMX_TILE, HMX_TILE, true);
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
    iree_hexagon_hmx_store_bytes(padding, zero, 0u, HMX_VECTOR_BYTES / 2u);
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
  iree_hexagon_hmx_transform_row_pairs(grid, padded_rows / 2u, physical_tiles,
                                       transposed ? HMX_EXCHANGE
                                                  : HMX_INTERLEAVE);
  iree_hexagon_hmx_permute_panels(grid, padded_rows / HMX_TILE, physical_tiles,
                                  false);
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
  iree_hexagon_hmx_permute_panels(grid, row_tiles, col_tiles, true);
  iree_hexagon_hmx_transform_row_pairs(grid, row_tiles * HMX_TILE_VECTORS,
                                       col_tiles, HMX_DEINTERLEAVE);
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
