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

// The `valid` f16 elements at `row` in lanes [0, 2 * valid), zeros in lanes
// [2 * valid, 64); all zeros when `valid` is 0. Lanes [64, 128) are
// unspecified.
static inline HVX_Vector iree_hexagon_hmx_load_row_f16(const _Float16 *row,
                                                       uint32_t valid) {
  assert_assume(valid <= HMX_TILE);
  if (valid == 0u) {
    return Q6_V_vzero();
  }
  uint32_t bytes = valid * (uint32_t)sizeof(_Float16);
  HVX_Vector loaded =
      iree_hexagon_hmx_load_bytes((const uint8_t *)row, 0u, bytes);
  if (valid == HMX_TILE) {
    // Lanes [64, 128) are unspecified; the callers use lanes [0, 64) only.
    return loaded;
  }
  return Q6_V_vmux_QVV(iree_hexagon_hmx_lanes_below(bytes), loaded,
                       Q6_V_vzero());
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

// A half-vector load can compile to vmemu, which reads 128 bytes. It may
// fetch 64 bytes from the next row. Use the bounded path for the final pair
// of each tile so even a tile ending at the allocation boundary is safe.
static inline HVX_Vector
iree_hexagon_hmx_pack_row_pair(const _Float16 *first, const _Float16 *second,
                               bool final_pair, HVX_VectorPred low_half) {
  if (final_pair)
    return iree_hexagon_hmx_load_aligned_row_pair_f16(first, second, low_half);
  // FIXME: Use native bounded half-row loads when available. vmemu can
  // fetch 64 bytes beyond these interior rows.
  hmx_vector_halves_t rows;
  rows.halves[0] = *(const hmx_half_vector_t *)first;
  rows.halves[1] = *(const hmx_half_vector_t *)second;
  return rows.vector;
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
static inline HVX_VectorPair
iree_hexagon_hmx_interleave_row_pair(HVX_Vector row0, HVX_Vector row1) {
  HVX_VectorPred lo = iree_hexagon_hmx_lanes_below(64);
  HVX_Vector left = Q6_V_vmux_QVV(lo, row0, Q6_V_vror_VR(row1, 64));
  HVX_Vector right = Q6_V_vmux_QVV(lo, Q6_V_vror_VR(row0, 64), row1);
  return Q6_W_vcombine_VV(Q6_Vh_vshuff_Vh(right), Q6_Vh_vshuff_Vh(left));
}

// The inverse: the left and right tile's vectors to row 0 (low) and 1 (high).
static inline HVX_VectorPair
iree_hexagon_hmx_deinterleave_row_pair(HVX_Vector left, HVX_Vector right) {
  HVX_VectorPred lo = iree_hexagon_hmx_lanes_below(64);
  left = Q6_Vh_vdeal_Vh(left);
  right = Q6_Vh_vdeal_Vh(right);
  return Q6_W_vcombine_VV(Q6_V_vmux_QVV(lo, Q6_V_vror_VR(left, 64), right),
                          Q6_V_vmux_QVV(lo, left, Q6_V_vror_VR(right, 64)));
}

//===----------------------------------------------------------------------===//
// Pack.
//===----------------------------------------------------------------------===//

// General path of iree_hexagon_hmx_pack_tile: any alignment, any valid region.
// Out of line, so that the fast path stays a tight loop.
static __attribute__((noinline)) void
iree_hexagon_hmx_pack_tile_general(HVX_Vector *packed, const _Float16 *source,
                                   uint32_t source_stride, uint32_t valid_rows,
                                   uint32_t valid_cols) {
  HMX_ASSUME_TILE_EXTENT(valid_rows);
  HMX_ASSUME_TILE_EXTENT(valid_cols);
  for (uint32_t row_pair = 0; row_pair < HMX_TILE / 2u; ++row_pair) {
    uint32_t row0 = 2u * row_pair, row1 = row0 + 1u;
    HVX_Vector first =
        iree_hexagon_hmx_load_row_f16(source + (size_t)row0 * source_stride,
                                      row0 < valid_rows ? valid_cols : 0u);
    HVX_Vector second =
        iree_hexagon_hmx_load_row_f16(source + (size_t)row1 * source_stride,
                                      row1 < valid_rows ? valid_cols : 0u);
    packed[row_pair] =
        Q6_Vh_vshuff_Vh(iree_hexagon_hmx_join_halves(first, second));
  }
}

// Packs one tile whose valid region is `valid_rows` x `valid_cols` (each
// 1..32) of a row-major source at `source` (tile origin) into `packed`: each
// row pair becomes one vector, the rows interleaved by vshuffh. Rows and
// columns outside the valid region are zero, because HMX has no masking.
// `aligned`: every row of the tile starts 64-byte aligned.
static inline void
iree_hexagon_hmx_pack_tile(HVX_Vector *packed, const _Float16 *source,
                           uint32_t source_stride, uint32_t valid_rows,
                           uint32_t valid_cols, bool aligned) {
  HMX_ASSUME_TILE_EXTENT(valid_rows);
  HMX_ASSUME_TILE_EXTENT(valid_cols);
  if (!aligned || valid_rows != HMX_TILE || valid_cols != HMX_TILE) {
    iree_hexagon_hmx_pack_tile_general(packed, source, source_stride,
                                       valid_rows, valid_cols);
    return;
  }
  // Fast path: a full tile whose rows are 64-byte (half-vector) aligned.
  HVX_VectorPred low_half = iree_hexagon_hmx_lanes_below(HMX_VECTOR_BYTES / 2u);
  for (uint32_t row_pair = 0; row_pair < HMX_TILE / 2u; ++row_pair) {
    const _Float16 *row0 = source + (size_t)(2u * row_pair) * source_stride;
    packed[row_pair] = Q6_Vh_vshuff_Vh(iree_hexagon_hmx_pack_row_pair(
        row0, row0 + source_stride, row_pair + 1 == HMX_TILE_VECTORS,
        low_half));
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

static void iree_hexagon_hmx_zero_tile(HVX_Vector *packed) {
  for (uint32_t q = 0; q < HMX_TILE_VECTORS; ++q) {
    packed[q] = Q6_V_vzero();
  }
}

// One batch of iree_hexagon_hmx_pack_f16, for constant `flags`.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_pack_grid_flags(_Float16 *dest, const _Float16 *source,
                                 uint32_t source_stride, uint32_t actual_rows,
                                 uint32_t actual_cols, uint32_t row_tiles,
                                 uint32_t col_tiles, uint32_t flags) {
  bool transposed = (flags & IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED) != 0u;
  uint8_t *packed_tiles = (uint8_t *)dest;
  // Tile origins are 32 elements (64 bytes) or 32 rows apart, so all rows of
  // all tiles are 64-byte aligned exactly when the first one is.
  bool aligned = iree_hexagon_hmx_rows_aligned(
      source, source_stride, sizeof(_Float16), HMX_VECTOR_BYTES / 2u);
  for (uint32_t row_tile = 0; row_tile < row_tiles; ++row_tile) {
    uint32_t valid_rows = iree_hexagon_hmx_tile_extent(actual_rows, row_tile);
    for (uint32_t col_tile = 0; col_tile < col_tiles; ++col_tile) {
      uint32_t valid_cols = iree_hexagon_hmx_tile_extent(actual_cols, col_tile);
      uint32_t tile_index = row_tile * col_tiles + col_tile;
      HVX_Vector *tile =
          (HVX_Vector *)(packed_tiles + (size_t)tile_index * HMX_TILE_BYTES);
      if (valid_rows == 0u || valid_cols == 0u) {
        iree_hexagon_hmx_zero_tile(tile);
        continue;
      }
      uint32_t base_row = row_tile * HMX_TILE, base_col = col_tile * HMX_TILE;
      if (transposed) {
        iree_hexagon_hmx_pack_transposed_tile(
            tile, source + (size_t)base_col * source_stride + base_row,
            source_stride, valid_rows, valid_cols, aligned);
      } else {
        iree_hexagon_hmx_pack_tile(
            tile, source + (size_t)base_row * source_stride + base_col,
            source_stride, valid_rows, valid_cols, aligned);
      }
    }
  }
}

// Instantiates the grid walk once per flag combination, so that `flags` is a
// constant in the tile loops.
static void iree_hexagon_hmx_pack_grid(_Float16 *dest, const _Float16 *source,
                                       uint32_t source_stride,
                                       uint32_t actual_rows,
                                       uint32_t actual_cols, uint32_t row_tiles,
                                       uint32_t col_tiles, uint32_t flags) {
  switch (flags) {
  case 0u:
    iree_hexagon_hmx_pack_grid_flags(dest, source, source_stride, actual_rows,
                                     actual_cols, row_tiles, col_tiles, 0u);
    return;
  case IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED:
    iree_hexagon_hmx_pack_grid_flags(dest, source, source_stride, actual_rows,
                                     actual_cols, row_tiles, col_tiles,
                                     IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED);
    return;
  }
  assert(false && "unsupported HMX pack flags");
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
  // occupies vector p in both layouts, whatever the number of rows. rows only
  // decides which vectors hold data: an odd last row fills the low half of
  // its vector, and the high half and all later vectors become zero padding.
  // The full tile gets its own loop with a constant trip count.
  if (cols == HMX_TILE) {
    if (rows == HMX_TILE && vectors == HMX_TILE_VECTORS) {
      if (!interleave)
        return;
      for (uint32_t p = 0; p < HMX_TILE_VECTORS; ++p)
        tile[p] = Q6_Vh_vshuff_Vh(tile[p]);
      return;
    }
    uint32_t pairs = rows / 2u;
    if (interleave) {
      for (uint32_t p = 0; p < pairs; ++p)
        tile[p] = Q6_Vh_vshuff_Vh(tile[p]);
    }
    uint32_t p = pairs;
    if (rows & 1u) {
      HVX_Vector last =
          Q6_V_vmux_QVV(iree_hexagon_hmx_lanes_below(HMX_VECTOR_BYTES / 2u),
                        tile[p], Q6_V_vzero());
      tile[p++] = interleave ? Q6_Vh_vshuff_Vh(last) : last;
    }
    for (; p < vectors; ++p)
      tile[p] = Q6_V_vzero();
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
  // `flags` is not assumed here; iree_hexagon_hmx_pack_grid's switch checks
  // it. With Hexagon clang 19, assuming it as well made the grid loops spill
  // registers and the pack 6-17% slower on device.
  assert_assume(batch_count == 1u ||
                dest_batch_stride % IREE_HEXAGON_HMX_TILE_ELEMENTS == 0u);
  for (uint32_t batch = 0; batch < batch_count; ++batch) {
    iree_hexagon_hmx_pack_grid(dest + (size_t)batch * dest_batch_stride,
                               source + (size_t)batch * source_batch_stride,
                               source_stride, actual_rows, actual_cols,
                               row_tiles, col_tiles, flags);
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

// A fragment is one aligned half of an HVX vector. Rotate its payload into
// the low lanes on load, then use a masked store to preserve its neighbour.
static inline HVX_Vector iree_hexagon_hmx_load_fragment(const HVX_Vector *v,
                                                        uint32_t i) {
  return Q6_V_vror_VR(v[i / 2], (i & 1u) * 64);
}
static inline void iree_hexagon_hmx_store_fragment(HVX_Vector *v, uint32_t i,
                                                   HVX_Vector data) {
  HVX_VectorPred low = iree_hexagon_hmx_lanes_below(64);
  if (i & 1u)
    Q6_vmem_QnRIV(low, v + i / 2, Q6_V_vror_VR(data, 64));
  else
    Q6_vmem_QRIV(low, v + i / 2, data);
}

_Static_assert(IREE_HEXAGON_HMX_MAX_IN_PLACE_TILES <= 64 &&
                   IREE_HEXAGON_HMX_TILE == 32,
               "Recheck the fragment-division precision and visited mask");

// Move 64-byte fragments between padded matrix order and contiguous tiles.
// For both source orientations, a fragment is a physical row of one tile.
// Rotate each cycle with one held fragment; the visited bits prevent a cycle
// from being applied twice. Direction changes the moves, not the index map.
// Keep the visited bitmap off the stack of the panel fast paths.
static __attribute__((noinline)) void
iree_hexagon_hmx_permute_grid(_Float16 *buffer, uint32_t row_tiles,
                              uint32_t col_tiles, bool transposed,
                              bool inverse) {
  uint32_t stride = transposed ? row_tiles : col_tiles;
  uint32_t visited[IREE_HEXAGON_HMX_MAX_IN_PLACE_TILES] = {0};
  HVX_Vector *base = (HVX_Vector *)buffer;
  uint32_t count = row_tiles * col_tiles * HMX_TILE;
  // floor(i/stride) = (i*ceil(2^18/stride)) >> 18: i < 2048 and
  // stride <= 64, so the rounding error is strictly smaller than 1/stride.
  // Compute one reciprocal per layout change instead of dividing per move.
  uint32_t reciprocal = ((1u << 18) + stride - 1) / stride;
  for (uint32_t start = 0; start < count; ++start) {
    if (visited[start / 32] & (1u << (start % 32)))
      continue;
    uint32_t i = start;
    HVX_Vector held = iree_hexagon_hmx_load_fragment(base, i);
    do {
      visited[i / 32] |= 1u << (i % 32);
      uint32_t row = (i * reciprocal) >> 18;
      uint32_t column = i - row * stride;
      uint32_t tile = transposed ? column * col_tiles + row / HMX_TILE
                                 : (row / HMX_TILE) * col_tiles + column;
      uint32_t next = tile * HMX_TILE + row % HMX_TILE;
      if (next == start) {
        iree_hexagon_hmx_store_fragment(base, inverse ? i : next, held);
        break;
      }
      HVX_Vector data = iree_hexagon_hmx_load_fragment(base, next);
      if (inverse) {
        iree_hexagon_hmx_store_fragment(base, i, data);
      } else {
        iree_hexagon_hmx_store_fragment(base, next, held);
        held = data;
      }
      i = next;
    } while (true);
  }
}

// A complete two-column panel has one vector per row. Shuffle each pair,
// then rotate alternating left/right vectors into two contiguous tiles.
// The index map rotates five bits right. Besides the fixed indices 0 and
// 31, its cycles have length five and the six representatives listed here.
static inline void iree_hexagon_hmx_permute_two_columns(HVX_Vector *v,
                                                        bool inverse) {
  static const uint8_t leaders[] = {1, 3, 5, 7, 11, 15};
  for (uint32_t n = 0; n < sizeof(leaders); ++n) {
    uint32_t i = leaders[n];
    HVX_Vector held = v[i];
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

static void iree_hexagon_hmx_pack_two_columns(HVX_Vector *v) {
  for (uint32_t p = 0; p < HMX_TILE_VECTORS; ++p) {
    HVX_VectorPair tiles =
        iree_hexagon_hmx_interleave_row_pair(v[2 * p], v[2 * p + 1]);
    v[2 * p] = Q6_V_lo_W(tiles);
    v[2 * p + 1] = Q6_V_hi_W(tiles);
  }
  iree_hexagon_hmx_permute_two_columns(v, false);
}

static void iree_hexagon_hmx_unpack_two_columns(HVX_Vector *v) {
  iree_hexagon_hmx_permute_two_columns(v, true);
  for (uint32_t p = 0; p < HMX_TILE_VECTORS; ++p) {
    HVX_VectorPair rows =
        iree_hexagon_hmx_deinterleave_row_pair(v[2 * p], v[2 * p + 1]);
    v[2 * p] = Q6_V_lo_W(rows);
    v[2 * p + 1] = Q6_V_hi_W(rows);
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
  if (physical_tiles == 1u) {
    if (!transposed) {
      iree_hexagon_hmx_expand_compact_rows(buffer, rows, cols, padded_rows,
                                           true);
      return;
    }
    iree_hexagon_hmx_expand_compact_rows(buffer, cols, rows, padded_rows,
                                         false);
    for (uint32_t i = 0; i < col_tiles; ++i) {
      _Float16 *tile = buffer + i * IREE_HEXAGON_HMX_TILE_ELEMENTS;
      iree_hexagon_hmx_pack_tile_in_place(tile, HMX_TILE, HMX_TILE, true);
    }
    return;
  }
  iree_hexagon_hmx_expand_grid_rows(buffer, physical_rows, physical_cols,
                                    physical_tiles * HMX_TILE, padded_rows);
  if (!transposed && col_tiles == 2) {
    for (uint32_t r = 0; r < row_tiles; ++r)
      iree_hexagon_hmx_pack_two_columns((HVX_Vector *)buffer + 32 * r);
    return;
  }
  iree_hexagon_hmx_permute_grid(buffer, row_tiles, col_tiles, transposed,
                                false);
  for (uint32_t i = 0; i < row_tiles * col_tiles; ++i) {
    _Float16 *tile = buffer + i * IREE_HEXAGON_HMX_TILE_ELEMENTS;
    iree_hexagon_hmx_pack_tile_in_place(tile, HMX_TILE, HMX_TILE, transposed);
  }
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
  if (col_tiles == 2) {
    for (uint32_t r = 0; r < row_tiles; ++r)
      iree_hexagon_hmx_unpack_two_columns((HVX_Vector *)buffer + 32 * r);
  } else {
    for (uint32_t i = 0; i < row_tiles * col_tiles; ++i) {
      _Float16 *tile = buffer + i * IREE_HEXAGON_HMX_TILE_ELEMENTS;
      iree_hexagon_hmx_unpack_tile_in_place(tile, HMX_TILE, HMX_TILE);
    }
    iree_hexagon_hmx_permute_grid(buffer, row_tiles, col_tiles, false, true);
  }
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
