// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/dsp/ukernel/hmx/api.h"

#include "hexagon/dsp/slow_paths.h"
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hmx_hexagon_protos.h>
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
#define HMX_BIAS_BYTES 256u
#define HMX_TILE 32u
#define HMX_TILE_BYTES 2048u
#define HMX_TILE_VECTORS 16u

typedef uint8_t hmx_half_vector_t __attribute__((vector_size(64), aligned(64)));
typedef union {
  HVX_Vector vector;
  hmx_half_vector_t halves[2];
} hmx_vector_halves_t;

void iree_hexagon_hmx_acc_setup_read_f16(uint8_t *config) {
  memset(config, 0, HMX_BIAS_BYTES);
  for (uint32_t c = 0; c < HMX_TILE; ++c) {
    config[c * 4u + 1u] = 0x3Cu;
  }

  // Program bias set 0 as a raw pass-through for FP16 accumulator read-out:
  // scale=1.0 and all additive terms zero. The later convert/read instruction
  // selects this state with Rs=0.
  iree_hexagon_hmx_acc_load_read_f16(config);
}

void iree_hexagon_hmx_acc_load_read_f16(const uint8_t *config) {
  Q6_bias_mxmem2_A((void *)config);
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

// The lanes of a vector of two 32-wide f16 rows, its halves, that hold one of
// a tile's first `valid_cols` columns, 1 to 32.
static inline HVX_VectorPred
iree_hexagon_hmx_valid_halves(uint32_t valid_cols) {
  uint32_t bytes = valid_cols * sizeof(_Float16);
  return Q6_Q_or_QQ(
      Q6_Q_vsetq2_R(bytes),
      Q6_Q_and_QQn(Q6_Q_vsetq2_R(64u + bytes), Q6_Q_vsetq2_R(64u)));
}

// Loads a vector of f16 at `p`, a multiple of 128 bytes if `aligned` is 1,
// of 64 if 0. The aligned load's address is rounded down, which leaves it
// unchanged, so that the compiler can't merge the two loads into the
// unaligned one. Anywhere if 2: the one or two aligned vectors that hold the
// row's `bytes`, rotated to it, so that no load reaches past them, as past
// the end of a filter of 16 output channels.
static inline __attribute__((always_inline)) HVX_Vector
iree_hexagon_hmx_load_row(const _Float16 *p, int aligned, uint32_t bytes) {
  if (aligned == 2) {
    uint32_t offset = (uintptr_t)p % sizeof(HVX_Vector);
    const HVX_Vector *first = (const HVX_Vector *)((uintptr_t)p - offset);
    const HVX_Vector *last =
        offset + bytes > sizeof(HVX_Vector) ? first + 1 : first;
    return Q6_V_valign_VVR(*last, *first, offset);
  }
  return aligned ? *(const HVX_Vector *)((uintptr_t)p & ~(uintptr_t)127u)
                 : *(const HVX_UVector *)p;
}

// Packs a 32-row tile row of two adjacent column tiles, `low` and `high`, or
// of `low` alone when `high` is null, from `rows` `stride` elements apart, a
// vector a row: the two tiles' 64 columns, those past `valid_cols` (of them)
// zero, as an attention's 52 queries lie in rows of 64. One shuffle of a row
// pair interleaves both tiles' row pairs, as HMX takes them; the rows past
// `valid_rows` are zero, as a convolution's output row of 25 pixels takes a
// tile of 32. A row's vector may read past the columns: they lie within the
// rows' stride. Unrolled, so that row pairs overlap each other's latencies,
// and inlined, so that a full tile's constant extents fold its checks away.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_pack_tiles(HVX_Vector *restrict low, HVX_Vector *restrict high,
                            const _Float16 *restrict rows, uint32_t stride,
                            uint32_t valid_rows, uint32_t valid_cols,
                            int aligned) {
  uint32_t bytes = valid_cols * sizeof(_Float16);
  HVX_VectorPred columns = Q6_Q_vsetq2_R(bytes);
  int masked = valid_cols < (high ? 2u : 1u) * HMX_TILE;
  uint32_t pair = 0;
#pragma unroll 8
  for (; pair < valid_rows / 2u; ++pair) {
    const _Float16 *row0 = rows + 2u * pair * stride;
    HVX_Vector v0 = iree_hexagon_hmx_load_row(row0, aligned, bytes);
    HVX_Vector v1 = iree_hexagon_hmx_load_row(row0 + stride, aligned, bytes);
    if (masked) {
      v0 = Q6_V_vmux_QVV(columns, v0, Q6_V_vzero());
      v1 = Q6_V_vmux_QVV(columns, v1, Q6_V_vzero());
    }
    HVX_VectorPair packed = Q6_W_vshuff_VVR(v1, v0, -2);
    low[pair] = Q6_V_lo_W(packed);
    if (high) {
      high[pair] = Q6_V_hi_W(packed);
    }
  }
  if (valid_rows % 2u) {
    HVX_Vector v0 =
        iree_hexagon_hmx_load_row(rows + 2u * pair * stride, aligned, bytes);
    if (masked) {
      v0 = Q6_V_vmux_QVV(columns, v0, Q6_V_vzero());
    }
    HVX_VectorPair packed = Q6_W_vshuff_VVR(Q6_V_vzero(), v0, -2);
    low[pair] = Q6_V_lo_W(packed);
    if (high) {
      high[pair] = Q6_V_hi_W(packed);
    }
    ++pair;
  }
  for (; pair < HMX_TILE / 2u; ++pair) {
    low[pair] = Q6_V_vzero();
    if (high) {
      high[pair] = Q6_V_vzero();
    }
  }
}

// Packs a grid of rows a multiple of 128 bytes apart and aligned, if
// `aligned`, or of 64, a pair of column tiles at a time. Inlined once for
// each, so that the loads are fixed.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_pack_grid(uint8_t *packed_tiles, const _Float16 *source,
                           uint32_t source_stride, uint32_t actual_rows,
                           uint32_t actual_cols, uint32_t row_tiles,
                           uint32_t col_tiles, int aligned) {
  for (uint32_t row_tile = 0; row_tile < row_tiles; ++row_tile) {
    uint32_t valid_rows = iree_hexagon_hmx_tile_extent(actual_rows, row_tile);
    for (uint32_t col_tile = 0; col_tile < col_tiles; col_tile += 2u) {
      HVX_Vector *low =
          (HVX_Vector *)(packed_tiles +
                         (row_tile * col_tiles + col_tile) * HMX_TILE_BYTES);
      uint32_t base_col = col_tile * HMX_TILE;
      uint32_t valid_cols =
          actual_cols > base_col ? actual_cols - base_col : 0u;
      valid_cols = valid_cols < 2u * HMX_TILE ? valid_cols : 2u * HMX_TILE;
      // Padding reads nothing.
      uint32_t rows_read = valid_cols ? valid_rows : 0u;
      const _Float16 *rows =
          source + (size_t)row_tile * HMX_TILE * source_stride + base_col;
      if (col_tile + 1u == col_tiles) {
        valid_cols = valid_cols < HMX_TILE ? valid_cols : HMX_TILE;
        iree_hexagon_hmx_pack_tiles(low, NULL, rows, source_stride, rows_read,
                                    valid_cols, aligned);
      } else if (rows_read == HMX_TILE && valid_cols == 2u * HMX_TILE) {
        iree_hexagon_hmx_pack_tiles(low, low + HMX_TILE_VECTORS, rows,
                                    source_stride, HMX_TILE, 2u * HMX_TILE,
                                    aligned);
      } else {
        iree_hexagon_hmx_pack_tiles(low, low + HMX_TILE_VECTORS, rows,
                                    source_stride, rows_read, valid_cols,
                                    aligned);
      }
    }
  }
}

// The `index`th vector of a tile's rows of `row_bytes`, `step` rows apart, 1
// or 2: as loaded, or every other row of two loads dealt into one, as a
// stride-2 convolution's image reads every other pixel.
static inline __attribute__((always_inline)) HVX_Vector
iree_hexagon_hmx_dense_rows(const HVX_UVector *source, uint32_t index,
                            uint32_t row_bytes, uint32_t step) {
  if (step == 1u) {
    return source[index];
  }
  return Q6_V_lo_W(Q6_W_vdeal_VVR(source[2u * index + 1u], source[2u * index],
                                  -(int32_t)row_bytes));
}

// Packs a full tile of 32 dense rows of `channels`, 8 or 16 (16 or 32 bytes),
// `step` rows apart, 1 or 2, a vector holding 8 or 4 of them: two vectors'
// rows dealt into the even and the odd ones, those shuffled into row pairs
// (each 4 * `channels` bytes of interleaved values), and each pair rotated to
// the start of its vector of the tile, the channels past the rows' zero. The
// rows read are the tile's alone, and with `step` 2 the row past each.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_pack_dense_tile(HVX_Vector *restrict tile,
                                 const _Float16 *restrict rows,
                                 uint32_t channels, uint32_t step) {
  const uint32_t row_bytes = channels * sizeof(_Float16);
  const uint32_t pair_bytes = 2u * row_bytes;
  const uint32_t pairs = sizeof(HVX_Vector) / pair_bytes;
  const HVX_VectorPred pair = Q6_Q_vsetq_R(pair_bytes);
  const HVX_UVector *source = (const HVX_UVector *)rows;
  const uint32_t loads = HMX_TILE * row_bytes / sizeof(HVX_Vector);
#pragma unroll
  for (uint32_t load = 0; load < loads; load += 2u) {
    HVX_VectorPair dealt = Q6_W_vdeal_VVR(
        iree_hexagon_hmx_dense_rows(source, load + 1u, row_bytes, step),
        iree_hexagon_hmx_dense_rows(source, load, row_bytes, step),
        -(int32_t)row_bytes);
    HVX_VectorPair shuffled =
        Q6_W_vshuff_VVR(Q6_V_hi_W(dealt), Q6_V_lo_W(dealt), -2);
    HVX_Vector halves[2] = {Q6_V_lo_W(shuffled), Q6_V_hi_W(shuffled)};
#pragma unroll
    for (uint32_t h = 0; h < 2u; ++h) {
#pragma unroll
      for (uint32_t p = 0; p < pairs; ++p) {
        *tile++ = Q6_V_vmux_QVV(
            pair, Q6_V_vror_VR(halves[h], p * pair_bytes), Q6_V_vzero());
      }
    }
  }
}

// Pack a (possibly ragged) row-major matrix of `actual_rows` x `actual_cols`
// into a `row_tiles` x `col_tiles` grid of HMX tiles. The grid is sized to the
// padded upper bound; tiles beyond the valid region are zero-filled so the
// staged source can stay exactly the logical size. Rows aligned to half a
// vector go a vector a row (iree_hexagon_hmx_pack_grid); dense rows of 8 or
// 16 channels, a convolution's image, or every other one of them, as a
// stride-2 convolution reads it, several a vector
// (iree_hexagon_hmx_pack_dense_tile); others, as a filter's rows of 16
// output channels, a tile at a time, each row rotated out of its aligned
// vectors.
void iree_hexagon_hmx_pack_f16(_Float16 *dest, const _Float16 *source,
                               uint32_t source_stride, uint32_t actual_rows,
                               uint32_t actual_cols, uint32_t row_tiles,
                               uint32_t col_tiles) {
  uint8_t *packed_tiles = (uint8_t *)dest;
  if (col_tiles == 1u && (actual_cols == 8u || actual_cols == 16u) &&
      (source_stride == actual_cols || source_stride == 2u * actual_cols)) {
    for (uint32_t row_tile = 0; row_tile < row_tiles; ++row_tile) {
      uint32_t valid_rows = iree_hexagon_hmx_tile_extent(actual_rows, row_tile);
      HVX_Vector *tile =
          (HVX_Vector *)(packed_tiles + row_tile * HMX_TILE_BYTES);
      const _Float16 *rows =
          source + (size_t)row_tile * HMX_TILE * source_stride;
      // Constant channels and steps, so that the tile's loops unroll.
      if (valid_rows < HMX_TILE) {
        iree_hexagon_hmx_pack_tiles(tile, NULL, rows, source_stride,
                                    valid_rows, actual_cols, 2);
      } else if (actual_cols == 16u && source_stride == 16u) {
        iree_hexagon_hmx_pack_dense_tile(tile, rows, 16u, 1u);
      } else if (actual_cols == 16u) {
        iree_hexagon_hmx_pack_dense_tile(tile, rows, 16u, 2u);
      } else if (source_stride == 8u) {
        iree_hexagon_hmx_pack_dense_tile(tile, rows, 8u, 1u);
      } else {
        iree_hexagon_hmx_pack_dense_tile(tile, rows, 8u, 2u);
      }
    }
    return;
  }
  if (iree_hexagon_hmx_rows_aligned((uintptr_t)source, source_stride,
                                    IREE_HEXAGON_HMX_PACK_ALIGNMENT)) {
    if (source_stride % (2u * HMX_TILE) == 0u &&
        (uintptr_t)source % sizeof(HVX_Vector) == 0u) {
      iree_hexagon_hmx_pack_grid(packed_tiles, source, source_stride,
                                 actual_rows, actual_cols, row_tiles, col_tiles,
                                 1);
    } else {
      iree_hexagon_hmx_pack_grid(packed_tiles, source, source_stride,
                                 actual_rows, actual_cols, row_tiles, col_tiles,
                                 0);
    }
    return;
  }
  for (uint32_t row_tile = 0; row_tile < row_tiles; ++row_tile) {
    uint32_t valid_rows = iree_hexagon_hmx_tile_extent(actual_rows, row_tile);
    for (uint32_t col_tile = 0; col_tile < col_tiles; ++col_tile) {
      uint32_t valid_cols = iree_hexagon_hmx_tile_extent(actual_cols, col_tile);
      HVX_Vector *tile =
          (HVX_Vector *)(packed_tiles +
                         (row_tile * col_tiles + col_tile) * HMX_TILE_BYTES);
      iree_hexagon_hmx_pack_tiles(
          tile, NULL,
          source + (size_t)row_tile * HMX_TILE * source_stride +
              col_tile * HMX_TILE,
          source_stride, valid_cols ? valid_rows : 0u, valid_cols, 2);
    }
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
// The pairs are disjoint, so the stage runs in place; unrolled, with the loads
// and stores around it, the tile stays in vector registers instead of the
// stack.
static inline void
iree_hexagon_hmx_vshuff_cross_stage(HVX_Vector v[HMX_TILE_VECTORS], uint32_t d,
                                    int32_t rt) {
#pragma unroll
  for (uint32_t i = 0; i < HMX_TILE_VECTORS; ++i) {
    if ((i / d) % 2u == 0u) {
      HVX_VectorPair w = Q6_W_vshuff_VVR(v[i + d], v[i], rt);
      v[i] = Q6_V_lo_W(w);
      v[i + d] = Q6_V_hi_W(w);
    }
  }
}

// Fast path: pack one HMX tile from a TRANSPOSED row-major source.
// `source` is stored [other][interleave] row-major with stride `source_stride`
// (elements) between other-rows, so the value logically at tile[i][o] (i =
// interleave axis, e.g. k for the weight; o = other axis, e.g. n) lives at
// source[(base_o + o) * source_stride + base_i + i]. The result is
// byte-identical to packing the non-transposed tile[i][o] with the row-pair
// vshuffh packer, i.e. dst[(i/2)*64 + 2*o + (i&1)] = tile[i][o]. The tile
// window is loaded two other-rows per vector (the 32 lanes index the interleave
// axis), then a 5-stage vshuff ladder performs the 32x32 transpose AND the HMX
// row-pair interleave in one pass. Requires vector-aligned rows (see the gate
// in the driver); other-rows past `valid_other` and interleave lanes past
// `valid_interleave`, within the rows' stride, are zero. Inlined, so that a
// full tile's constant extents fold the checks away.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_pack_transposed_tile(uint8_t *dest, const _Float16 *source,
                                      uint32_t source_stride,
                                      uint32_t base_interleave,
                                      uint32_t base_other,
                                      uint32_t valid_interleave,
                                      uint32_t valid_other) {
  const hmx_half_vector_t zero = {0};
  HVX_VectorPred columns = iree_hexagon_hmx_valid_halves(valid_interleave);
  HVX_Vector v[HMX_TILE_VECTORS];
#pragma unroll
  for (uint32_t p = 0; p < HMX_TILE_VECTORS; ++p) {
    const _Float16 *o0 = source +
                         (size_t)(base_other + 2u * p) * source_stride +
                         base_interleave;
    const _Float16 *o1 = o0 + source_stride;
    hmx_vector_halves_t combined;
    combined.halves[0] =
        2u * p < valid_other ? *(const hmx_half_vector_t *)o0 : zero;
    combined.halves[1] =
        2u * p + 1u < valid_other ? *(const hmx_half_vector_t *)o1 : zero;
    v[p] = valid_interleave < HMX_TILE
               ? Q6_V_vmux_QVV(columns, combined.vector, Q6_V_vzero())
               : combined.vector;
  }

  iree_hexagon_hmx_vshuff_cross_stage(v, 1u, -4);
  iree_hexagon_hmx_vshuff_cross_stage(v, 8u, -8);
  iree_hexagon_hmx_vshuff_cross_stage(v, 4u, -8);
  iree_hexagon_hmx_vshuff_cross_stage(v, 2u, -8);
  iree_hexagon_hmx_vshuff_cross_stage(v, 1u, -4);

  HVX_Vector *packed = (HVX_Vector *)dest;
#pragma unroll
  for (uint32_t q = 0; q < HMX_TILE_VECTORS; ++q) {
    packed[q] = v[q];
  }
}

// Gathers the valid transposed sub-region of a tile of unaligned rows into a
// zeroed interleave-major scratch (scratch[i][o] = source[base_o+o][base_i+i]),
// which is exactly the standard operand tile layout, then shuffles it. Kept out
// of line, so that only its callers carry the scratch's frame.
static __attribute__((noinline)) void iree_hexagon_hmx_gather_transposed_tile(
    uint8_t *dest, const _Float16 *source, uint32_t source_stride,
    uint32_t base_i, uint32_t base_o, uint32_t valid_i, uint32_t valid_o) {
  _Float16 scratch[HMX_TILE * HMX_TILE] __attribute__((aligned(128)));
  memset(scratch, 0, sizeof(scratch));
  for (uint32_t o = 0; o < valid_o; ++o) {
    const _Float16 *src_row =
        source + (size_t)(base_o + o) * source_stride + base_i;
    for (uint32_t i = 0; i < valid_i; ++i) {
      scratch[i * HMX_TILE + o] = src_row[i];
    }
  }
  HVX_Vector *packed = (HVX_Vector *)dest;
  for (uint32_t row_pair = 0; row_pair < HMX_TILE / 2u; ++row_pair) {
    hmx_vector_halves_t combined;
    combined.halves[0] =
        *(const hmx_half_vector_t *)(scratch + (2u * row_pair) * HMX_TILE);
    combined.halves[1] =
        *(const hmx_half_vector_t *)(scratch + (2u * row_pair + 1u) * HMX_TILE);
    packed[row_pair] = Q6_Vh_vshuff_Vh(combined.vector);
  }
}

// The 32 x 32 halves of a tile [i / 2][o][i % 2] into [o / 2][i][o % 2], in
// registers: four rounds of shuffling words between vectors 8 apart, then a
// halfword shuffle in each vector.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_transpose_tile(HVX_Vector v[HMX_TILE_VECTORS]) {
#pragma unroll
  for (int round = 0; round < 4; ++round) {
    HVX_Vector w[HMX_TILE_VECTORS];
#pragma unroll
    for (uint32_t i = 0; i < HMX_TILE_VECTORS / 2u; ++i) {
      HVX_VectorPair pair = Q6_W_vshuff_VVR(v[i + 8u], v[i], -4);
      w[2u * i] = Q6_V_lo_W(pair);
      w[2u * i + 1u] = Q6_V_hi_W(pair);
    }
#pragma unroll
    for (uint32_t i = 0; i < HMX_TILE_VECTORS; ++i) {
      v[i] = w[i];
    }
  }
#pragma unroll
  for (uint32_t i = 0; i < HMX_TILE_VECTORS; ++i) {
    v[i] = Q6_Vh_vshuff_Vh(v[i]);
  }
}

// The tiles of interleave tiles i and i + 1 (dest1 NULL: i alone) and one
// tile of other-rows, from rows whose vector holds both: each pair of
// other-rows shuffled into the tiles' row pair, as the plain pack does, then
// each tile transposed in registers. Interleave lanes past `valid_interleave`
// (of 64) and other-rows past `valid_other` are zero. Its loads are whole
// aligned vectors; the half-vector ladder's (by halves through memory) took
// about 2.5 times as long a tile on a OnePlus 13 (gr00t_layers.c, tf).
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_pack_transposed_rows(uint8_t *dest0, uint8_t *dest1,
                                      const _Float16 *rows, uint32_t stride,
                                      uint32_t valid_interleave,
                                      uint32_t valid_other) {
  HVX_VectorPred columns =
      Q6_Q_vsetq2_R(valid_interleave * (uint32_t)sizeof(_Float16));
  int masked = valid_interleave < 2u * HMX_TILE;
  HVX_Vector low[HMX_TILE_VECTORS], high[HMX_TILE_VECTORS];
#pragma unroll
  for (uint32_t p = 0; p < HMX_TILE_VECTORS; ++p) {
    HVX_Vector v0 = Q6_V_vzero(), v1 = Q6_V_vzero();
    if (2u * p < valid_other) {
      v0 = *(const HVX_Vector *)(rows + (size_t)2u * p * stride);
    }
    if (2u * p + 1u < valid_other) {
      v1 = *(const HVX_Vector *)(rows + (size_t)(2u * p + 1u) * stride);
    }
    if (masked) {
      v0 = Q6_V_vmux_QVV(columns, v0, Q6_V_vzero());
      v1 = Q6_V_vmux_QVV(columns, v1, Q6_V_vzero());
    }
    HVX_VectorPair packed = Q6_W_vshuff_VVR(v1, v0, -2);
    low[p] = Q6_V_lo_W(packed);
    high[p] = Q6_V_hi_W(packed);
  }
  iree_hexagon_hmx_transpose_tile(low);
  HVX_Vector *out = (HVX_Vector *)dest0;
#pragma unroll
  for (uint32_t q = 0; q < HMX_TILE_VECTORS; ++q) {
    out[q] = low[q];
  }
  if (dest1) {
    iree_hexagon_hmx_transpose_tile(high);
    out = (HVX_Vector *)dest1;
#pragma unroll
    for (uint32_t q = 0; q < HMX_TILE_VECTORS; ++q) {
      out[q] = high[q];
    }
  }
}

// Both interleave tiles of rows exactly a vector apart, every tile of
// other-rows: each pair of rows shuffled into both tiles' row pair, both
// tiles transposed in registers, then stored. Interleave lanes past
// `valid_interleave` (of 64) and other-rows past `valid_other` are zero. C's
// pack_t_fast (gr00t_layers.c): the path after it, with the rows' stride a
// runtime value, the loop over other-tiles outside and the tiles stored one
// at a time, spilled twice the vectors and added 20 us a pair to C's
// attention against pack_t_fast's (tq against tq+tf there); this, 4.
static void iree_hexagon_hmx_pack_transposed_vector_rows(
    uint8_t *dest0, uint8_t *dest1, const _Float16 *rows,
    uint32_t valid_interleave, uint32_t valid_other, uint32_t other_tiles) {
  const HVX_VectorPred columns =
      Q6_Q_vsetq2_R(valid_interleave * (uint32_t)sizeof(_Float16));
  for (uint32_t o_tile = 0; o_tile < other_tiles; ++o_tile) {
    HVX_Vector low[HMX_TILE_VECTORS], high[HMX_TILE_VECTORS];
#pragma unroll
    for (uint32_t p = 0; p < HMX_TILE_VECTORS; ++p) {
      const uint32_t r = o_tile * HMX_TILE + 2u * p;
      const HVX_Vector *src =
          (const HVX_Vector *)(rows + (size_t)r * 2u * HMX_TILE);
      HVX_Vector v0 = r < valid_other
                          ? Q6_V_vmux_QVV(columns, src[0], Q6_V_vzero())
                          : Q6_V_vzero();
      HVX_Vector v1 = r + 1u < valid_other
                          ? Q6_V_vmux_QVV(columns, src[1], Q6_V_vzero())
                          : Q6_V_vzero();
      HVX_VectorPair packed = Q6_W_vshuff_VVR(v1, v0, -2);
      low[p] = Q6_V_lo_W(packed);
      high[p] = Q6_V_hi_W(packed);
    }
    iree_hexagon_hmx_transpose_tile(low);
    iree_hexagon_hmx_transpose_tile(high);
    HVX_Vector *out0 = (HVX_Vector *)(dest0 + o_tile * HMX_TILE_BYTES);
    HVX_Vector *out1 = (HVX_Vector *)(dest1 + o_tile * HMX_TILE_BYTES);
#pragma unroll
    for (uint32_t q = 0; q < HMX_TILE_VECTORS; ++q) {
      out0[q] = low[q];
      out1[q] = high[q];
    }
  }
}

// Pack a (possibly ragged) TRANSPOSED row-major matrix into an
// `interleave_tiles` x `other_tiles` grid of HMX tiles. `source` is stored
// [actual_other][actual_interleave] (e.g. a weight B^T laid out [n][k]); the
// produced grid is byte-identical to packing the non-transposed
// [actual_interleave][actual_other] matrix, so the mm loop reads it exactly
// like a standard operand pack. Rows a vector apart, aligned, go two
// interleave tiles a load, transposed in registers. Otherwise it mirrors
// iree_hexagon_hmx_pack_f16: tiles of rows aligned to half a vector take the
// vshuff-ladder fast path, their padding zero; others
// gather the valid transposed sub-region into a zeroed 32x32 scratch (already
// interleave-major) and reuse the standard row-pair vshuffh, and fully-padding
// tiles are zeroed.
void iree_hexagon_hmx_pack_transposed_f16(
    _Float16 *dest, const _Float16 *source, uint32_t source_stride,
    uint32_t actual_interleave, uint32_t actual_other,
    uint32_t interleave_tiles, uint32_t other_tiles) {
  uint8_t *packed_tiles = (uint8_t *)dest;
  // Rows exactly a vector apart, the first aligned, hold both interleave
  // tiles: C's pack_t_fast. (No columns would mask none: vsetq2 of 0 sets
  // every lane.)
  if (source_stride == 2u * HMX_TILE && interleave_tiles == 2u &&
      actual_interleave != 0u &&
      (uintptr_t)source % sizeof(HVX_Vector) == 0u) {
    uint32_t valid_i =
        actual_interleave < 2u * HMX_TILE ? actual_interleave : 2u * HMX_TILE;
    iree_hexagon_hmx_pack_transposed_vector_rows(
        packed_tiles, packed_tiles + other_tiles * HMX_TILE_BYTES, source,
        valid_i, actual_other, other_tiles);
    return;
  }
  // Other rows a whole number of vectors apart, the first aligned: two
  // interleave tiles a load, transposed in registers. A row's vector may
  // read past its columns, within the stride.
  if (iree_hexagon_hmx_rows_aligned((uintptr_t)source, source_stride,
                                    sizeof(HVX_Vector)) &&
      source_stride % (2u * HMX_TILE) == 0u) {
    for (uint32_t i_tile = 0; i_tile < interleave_tiles; i_tile += 2u) {
      int pair = i_tile + 1u < interleave_tiles;
      uint32_t base_i = i_tile * HMX_TILE;
      uint32_t valid_i =
          actual_interleave > base_i ? actual_interleave - base_i : 0u;
      uint32_t span = pair ? 2u * HMX_TILE : HMX_TILE;
      valid_i = valid_i < span ? valid_i : span;
      for (uint32_t o_tile = 0; o_tile < other_tiles; ++o_tile) {
        uint32_t valid_o = iree_hexagon_hmx_tile_extent(actual_other, o_tile);
        uint8_t *tile0 =
            packed_tiles + (i_tile * other_tiles + o_tile) * HMX_TILE_BYTES;
        uint8_t *tile1 = pair ? tile0 + other_tiles * HMX_TILE_BYTES : NULL;
        if (valid_i == 0u || valid_o == 0u) {
          // Padding reads nothing: its rows may lie past the source.
          memset(tile0, 0, HMX_TILE_BYTES);
          if (tile1) {
            memset(tile1, 0, HMX_TILE_BYTES);
          }
          continue;
        }
        iree_hexagon_hmx_pack_transposed_rows(
            tile0, tile1,
            source + (size_t)o_tile * HMX_TILE * source_stride + base_i,
            source_stride, valid_i, valid_o);
      }
    }
    return;
  }
  uint32_t scalar_tiles = 0u;
  for (uint32_t i_tile = 0; i_tile < interleave_tiles; ++i_tile) {
    uint32_t valid_i = iree_hexagon_hmx_tile_extent(actual_interleave, i_tile);
    for (uint32_t o_tile = 0; o_tile < other_tiles; ++o_tile) {
      uint32_t valid_o = iree_hexagon_hmx_tile_extent(actual_other, o_tile);
      uint8_t *tile =
          packed_tiles + (i_tile * other_tiles + o_tile) * HMX_TILE_BYTES;
      if (valid_i == 0u || valid_o == 0u) {
        memset(tile, 0, HMX_TILE_BYTES);
        continue;
      }
      uint32_t base_i = i_tile * HMX_TILE;
      uint32_t base_o = o_tile * HMX_TILE;
      // Fast path: a tile whose transposed source rows are vector-aligned.
      if (iree_hexagon_hmx_rows_aligned((uintptr_t)source, source_stride,
                                        IREE_HEXAGON_HMX_PACK_ALIGNMENT)) {
        if (valid_i >= HMX_TILE && valid_o >= HMX_TILE) {
          iree_hexagon_hmx_pack_transposed_tile(
              tile, source, source_stride, base_i, base_o, HMX_TILE, HMX_TILE);
        } else {
          iree_hexagon_hmx_pack_transposed_tile(
              tile, source, source_stride, base_i, base_o, valid_i, valid_o);
        }
        continue;
      }
      // Unaligned rows, element by element.
      ++scalar_tiles;
      iree_hexagon_hmx_gather_transposed_tile(tile, source, source_stride,
                                              base_i, base_o, valid_i, valid_o);
    }
  }
  if (scalar_tiles) {
    hexagon_runtime_counter_add(IREE_HEXAGON_HMX_SCALAR_TILES, scalar_tiles);
  }
}

// A gather's region may not cross a 4 MB boundary of VTCM. Measured on a
// OnePlus 13 (v79), whose 8 MB the system reports as one page: a gather
// across its 4 MB mark faults, across 256 KB, 1, 2 or 6 MB it doesn't.
#define HMX_GATHER_REGION_BYTES (4u << 20)

void iree_hexagon_hmx_pack_strided_f16(_Float16 *dest, const _Float16 *source,
                                       uint32_t row_stride, uint32_t col_stride,
                                       uint32_t actual_rows,
                                       uint32_t actual_cols, uint32_t row_tiles,
                                       uint32_t col_tiles) {
  // A full tile goes a vector a row pair, each gathered from the tile's span:
  // lane 2c + p of pair i is row 2i + p of column c. The low vector of the
  // offsets gives the even lanes, the high one the odd.
  int32_t column_offsets[HMX_TILE] __attribute__((aligned(128)));
  for (uint32_t c = 0; c < HMX_TILE; ++c) {
    column_offsets[c] = (int32_t)(c * col_stride * sizeof(_Float16));
  }
  HVX_Vector column = *(const HVX_Vector *)column_offsets;
  HVX_VectorPair first_pair = Q6_W_vcombine_VV(
      Q6_Vw_vadd_VwVw(column,
                      Q6_V_vsplat_R((int32_t)(row_stride * sizeof(_Float16)))),
      column);
  HVX_Vector pair_step =
      Q6_V_vsplat_R((int32_t)(2u * row_stride * sizeof(_Float16)));
  uint32_t span =
      ((HMX_TILE - 1u) * (row_stride + col_stride) + 1u) * sizeof(_Float16);

  uint8_t *packed_tiles = (uint8_t *)dest;
  const HVX_Vector *last_gathered = NULL;
  for (uint32_t row_tile = 0; row_tile < row_tiles; ++row_tile) {
    uint32_t valid_rows = iree_hexagon_hmx_tile_extent(actual_rows, row_tile);
    for (uint32_t col_tile = 0; col_tile < col_tiles; ++col_tile) {
      uint32_t valid_cols = iree_hexagon_hmx_tile_extent(actual_cols, col_tile);
      uint8_t *tile =
          packed_tiles + (row_tile * col_tiles + col_tile) * HMX_TILE_BYTES;
      const _Float16 *base = source + (size_t)row_tile * HMX_TILE * row_stride +
                             (size_t)col_tile * HMX_TILE * col_stride;
      uintptr_t first = (uintptr_t)base, last = first + span - 1u;
      if (valid_rows < HMX_TILE || valid_cols < HMX_TILE ||
          (first ^ last) >= HMX_GATHER_REGION_BYTES) {
        // A ragged tile, or one across a 4 MB boundary, element by element,
        // its padding zero.
        _Float16 *out = (_Float16 *)tile;
        memset(tile, 0, HMX_TILE_BYTES);
        for (uint32_t r = 0; r < valid_rows; ++r) {
          for (uint32_t c = 0; c < valid_cols; ++c) {
            out[(r / 2u) * 2u * HMX_TILE + 2u * c + r % 2u] =
                base[(size_t)r * row_stride + (size_t)c * col_stride];
          }
        }
        continue;
      }
      HVX_VectorPair offsets = first_pair;
      HVX_Vector *packed = (HVX_Vector *)tile;
      for (uint32_t row_pair = 0; row_pair < HMX_TILE / 2u; ++row_pair) {
        Q6_vgather_ARMWw(&packed[row_pair], (uint32_t)(uintptr_t)base,
                         span - 1u, offsets);
        offsets =
            Q6_W_vcombine_VV(Q6_Vw_vadd_VwVw(Q6_V_hi_W(offsets), pair_step),
                             Q6_Vw_vadd_VwVw(Q6_V_lo_W(offsets), pair_step));
      }
      last_gathered = &packed[HMX_TILE / 2u - 1u];
    }
  }
  // A load from the last gathered vector waits for the gathers to land; the
  // last tile may have gone element by element.
  if (last_gathered) {
    volatile HVX_Vector last = *last_gathered;
    (void)last;
  }
}

// Adds `values`, exact f32 in qf32, into a destination row, or with `add`
// false stores them; with fewer than 32 `valid_cols`, stores only those
// columns' bytes, the rest of the row's stride untouched. A row that isn't
// vector-aligned, as a convolution's 16 f32 channels every 64 bytes, is
// rotated to its offset and stored masked into the one or two aligned vectors
// it spans.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_add_row(float *row, HVX_Vector values, HVX_VectorPred columns,
                         uint32_t valid_cols, int add, int aligned) {
  if (aligned) {
    HVX_Vector *vector = (HVX_Vector *)row;
    HVX_Vector sum = Q6_Vsf_equals_Vqf32(
        add ? Q6_Vqf32_vadd_Vqf32Vsf(values, *vector) : values);
    if (valid_cols < HMX_TILE) {
      Q6_vmem_QRIV(columns, vector, sum);
    } else {
      *vector = sum;
    }
    return;
  }
  uint32_t offset = (uintptr_t)row % sizeof(HVX_Vector);
  uint32_t end = offset + valid_cols * sizeof(float);
  HVX_Vector *first = (HVX_Vector *)((uintptr_t)row - offset);
  HVX_Vector sum = Q6_Vsf_equals_Vqf32(values);
  if (add) {
    // The row's values, from the aligned vectors that hold its bytes only.
    HVX_Vector old =
        Q6_V_valign_VVR(end > sizeof(HVX_Vector) ? first[1] : first[0],
                        first[0], offset);
    sum = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(values, old));
  }
  HVX_Vector rotated = Q6_V_vlalign_VVR(sum, sum, offset);
  Q6_vmem_QRIV(Q6_Q_and_QQn(Q6_Q_vsetq2_R(end < sizeof(HVX_Vector)
                                              ? end
                                              : sizeof(HVX_Vector)),
                            Q6_Q_vsetq_R(offset)),
               first, rotated);
  if (end > sizeof(HVX_Vector)) {
    Q6_vmem_QRIV(Q6_Q_vsetq_R(end - sizeof(HVX_Vector)), first + 1, rotated);
  }
}

// Adds a tile's rows, widened to f32, into destination rows, vector-aligned
// ones (stride a multiple of 32) if `aligned`, up to `valid_rows`, or with
// `add` false stores them. A row pair widens as one
// multiply by 1 into qf32, exact, which the add takes without a conversion.
// Unrolled, so that row pairs overlap each other's latencies, and inlined, so
// that a full tile's constant extents fold the masked stores and the odd row
// away.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_unpack_rows(float *restrict dest,
                             const HVX_Vector *restrict src,
                             uint32_t dest_stride, uint32_t valid_rows,
                             uint32_t valid_cols, int add, int aligned) {
  HVX_VectorPred columns = Q6_Q_vsetq2_R(valid_cols * sizeof(float));
  const HVX_Vector ones = Q6_V_vsplat_R(0x3C003C00);
  uint32_t pair = 0;
#pragma unroll 8
  for (; pair < valid_rows / 2u; ++pair) {
    HVX_VectorPair rows = Q6_Wqf32_vmpy_VhfVhf(src[pair], ones);
    float *row0 = dest + 2u * pair * dest_stride;
    iree_hexagon_hmx_add_row(row0, Q6_V_lo_W(rows), columns, valid_cols, add,
                             aligned);
    iree_hexagon_hmx_add_row(row0 + dest_stride, Q6_V_hi_W(rows), columns,
                             valid_cols, add, aligned);
  }
  if (valid_rows % 2u) {
    HVX_VectorPair rows = Q6_Wqf32_vmpy_VhfVhf(src[pair], ones);
    iree_hexagon_hmx_add_row(dest + 2u * pair * dest_stride, Q6_V_lo_W(rows),
                             columns, valid_cols, add, aligned);
  }
}

// Adds a full tile's 32 dense rows of `channels`, 8 or 16 (32 or 64 bytes of
// f32), into `dest`, vector-aligned, or with `add` false stores them: the 4 or
// 2 rows a vector holds merge in qf32, each rotated to its offset, and the
// vector converts and stores once, where a row at a time took a conversion, a
// rotation and a masked store each.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_unpack_dense_tile(float *restrict dest,
                                   const HVX_Vector *restrict src,
                                   uint32_t channels, int add) {
  const uint32_t row_bytes = channels * sizeof(float);
  const uint32_t rows = sizeof(HVX_Vector) / row_bytes;
  const HVX_Vector ones = Q6_V_vsplat_R(0x3C003C00);
  HVX_Vector *out = (HVX_Vector *)dest;
#pragma unroll
  for (uint32_t v = 0; v < HMX_TILE / rows; ++v) {
    HVX_Vector merged = Q6_V_vzero();
#pragma unroll
    for (uint32_t r = 0; r < rows; r += 2u) {
      HVX_VectorPair pair = Q6_Wqf32_vmpy_VhfVhf(src[(v * rows + r) / 2u], ones);
      HVX_Vector halves[2] = {Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pair)),
                              Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pair))};
#pragma unroll
      for (uint32_t h = 0; h < 2u; ++h) {
        uint32_t offset = (r + h) * row_bytes;
        merged = offset == 0u
                     ? halves[h]
                     : Q6_V_vmux_QVV(
                           Q6_Q_vsetq_R(offset), merged,
                           Q6_V_vror_VR(halves[h], sizeof(HVX_Vector) - offset));
      }
    }
    out[v] =
        add ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(merged, out[v])) : merged;
  }
}

// Unpack a `row_tiles` x `col_tiles` grid of HMX accumulator-read tiles into a
// (possibly ragged) row-major f32 destination of `actual_rows` x `actual_cols`,
// added to it or with `add` false stored. Only the valid region of each
// boundary tile is written, so the destination stays exactly the logical size
// (padding tiles are skipped). Dense rows of 8 or 16 columns, a convolution's
// output row, go a vector at a time (iree_hexagon_hmx_unpack_dense_tile).
// Inlined once for each.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_unpack_f32_grid(float *dest, const _Float16 *source,
                                 uint32_t dest_stride, uint32_t actual_rows,
                                 uint32_t actual_cols, uint32_t row_tiles,
                                 uint32_t col_tiles, int add) {
  const uint8_t *src_tiles = (const uint8_t *)source;
  if (col_tiles == 1u && (actual_cols == 8u || actual_cols == 16u) &&
      dest_stride == actual_cols &&
      (uintptr_t)dest % sizeof(HVX_Vector) == 0u) {
    for (uint32_t row_tile = 0; row_tile < row_tiles; ++row_tile) {
      uint32_t valid_rows = iree_hexagon_hmx_tile_extent(actual_rows, row_tile);
      const HVX_Vector *src =
          (const HVX_Vector *)(src_tiles + row_tile * HMX_TILE_BYTES);
      float *dtile = dest + row_tile * HMX_TILE * dest_stride;
      // Constant channels, so that the tile's loops unroll.
      if (valid_rows == HMX_TILE && actual_cols == 16u) {
        iree_hexagon_hmx_unpack_dense_tile(dtile, src, 16u, add);
      } else if (valid_rows == HMX_TILE) {
        iree_hexagon_hmx_unpack_dense_tile(dtile, src, 8u, add);
      } else if (valid_rows) {
        iree_hexagon_hmx_unpack_rows(dtile, src, dest_stride, valid_rows,
                                     actual_cols, add, 0);
      }
    }
    return;
  }
  int aligned = iree_hexagon_hmx_rows_aligned(
      (uintptr_t)dest, dest_stride, sizeof(HVX_Vector));
  for (uint32_t row_tile = 0; row_tile < row_tiles; ++row_tile) {
    uint32_t valid_rows = iree_hexagon_hmx_tile_extent(actual_rows, row_tile);
    if (valid_rows == 0u) {
      continue;
    }
    for (uint32_t col_tile = 0; col_tile < col_tiles; ++col_tile) {
      uint32_t valid_cols = iree_hexagon_hmx_tile_extent(actual_cols, col_tile);
      if (valid_cols == 0u) {
        continue;
      }
      const HVX_Vector *src =
          (const HVX_Vector *)(src_tiles + (row_tile * col_tiles + col_tile) *
                                               HMX_TILE_BYTES);
      float *dtile =
          dest + (row_tile * HMX_TILE) * dest_stride + col_tile * HMX_TILE;
      if (!aligned) {
        iree_hexagon_hmx_unpack_rows(dtile, src, dest_stride, valid_rows,
                                     valid_cols, add, 0);
      } else if (valid_rows == HMX_TILE && valid_cols == HMX_TILE) {
        iree_hexagon_hmx_unpack_rows(dtile, src, dest_stride, HMX_TILE,
                                     HMX_TILE, add, 1);
      } else {
        iree_hexagon_hmx_unpack_rows(dtile, src, dest_stride, valid_rows,
                                     valid_cols, add, 1);
      }
    }
  }
}

void iree_hexagon_hmx_unpack_acc_f16_to_f32(float *dest, const _Float16 *source,
                                            uint32_t dest_stride,
                                            uint32_t actual_rows,
                                            uint32_t actual_cols,
                                            uint32_t row_tiles,
                                            uint32_t col_tiles) {
  // Preserve linalg.matmul DPS semantics: the compiler keeps the f32 init tile
  // in `dest`, while HMX computes the product from a cleared hardware
  // accumulator. Add the converted read-out into that tile.
  iree_hexagon_hmx_unpack_f32_grid(dest, source, dest_stride, actual_rows,
                                   actual_cols, row_tiles, col_tiles, 1);
}

void iree_hexagon_hmx_unpack_store_f16_to_f32(
    float *dest, const _Float16 *source, uint32_t dest_stride,
    uint32_t actual_rows, uint32_t actual_cols, uint32_t row_tiles,
    uint32_t col_tiles) {
  iree_hexagon_hmx_unpack_f32_grid(dest, source, dest_stride, actual_rows,
                                   actual_cols, row_tiles, col_tiles, 0);
}

// De-interleave one HMX accumulator-read tile (row-pair interleaved f16, the
// same layout the packer produces) into its valid `valid_rows` x `valid_cols`
// sub-region of the (possibly strided) row-major f16 destination. Unlike the
// f32 variant this does NOT widen: `Q6_Vh_vdeal_Vh` is the inverse of the
// packer's `Q6_Vh_vshuff_Vh`, splitting the interleaved vector into its two
// 32-wide f16 rows (the two 64-byte halves). The valid region is added to the
// destination to preserve linalg.matmul destination-passing semantics.
// Boundary/ragged tile of iree_hexagon_hmx_unpack_acc_tile_f16: de-interleave
// into a scratch, then add only the valid region. Kept out of line, so that its
// 2 KiB scratch is only on the stack while a ragged tile is unpacked.
static __attribute__((noinline)) void
iree_hexagon_hmx_unpack_acc_ragged_tile_f16(_Float16 *dest,
                                            const HVX_Vector *src,
                                            uint32_t dest_stride,
                                            uint32_t valid_rows,
                                            uint32_t valid_cols) {
  _Float16 scratch[HMX_TILE * HMX_TILE] __attribute__((aligned(128)));
  for (uint32_t row_pair = 0; row_pair < HMX_TILE / 2u; ++row_pair) {
    hmx_vector_halves_t rows;
    rows.vector = Q6_Vh_vdeal_Vh(src[row_pair]);
    *(hmx_half_vector_t *)(scratch + (2u * row_pair) * HMX_TILE) =
        rows.halves[0];
    *(hmx_half_vector_t *)(scratch + (2u * row_pair + 1u) * HMX_TILE) =
        rows.halves[1];
  }
  for (uint32_t r = 0; r < valid_rows; ++r) {
    _Float16 *drow = dest + r * dest_stride;
    const _Float16 *srow = scratch + r * HMX_TILE;
    for (uint32_t c = 0; c < valid_cols; ++c) {
      drow[c] += srow[c];
    }
  }
}

static void iree_hexagon_hmx_unpack_acc_tile_f16(_Float16 *dest,
                                                 const HVX_Vector *src,
                                                 uint32_t dest_stride,
                                                 uint32_t valid_rows,
                                                 uint32_t valid_cols) {
  // Fast path: a full tile whose destination rows are 64-byte (half-vector)
  // aligned (a 32-wide f16 row is 64 bytes).
  if (valid_rows >= HMX_TILE && valid_cols >= HMX_TILE &&
      (dest_stride % HMX_TILE) == 0u) {
    for (uint32_t row_pair = 0; row_pair < HMX_TILE / 2u; ++row_pair) {
      hmx_vector_halves_t rows;
      rows.vector = Q6_Vh_vdeal_Vh(src[row_pair]);
      _Float16 *row0 = dest + (2u * row_pair) * dest_stride;
      _Float16 *row1 = dest + (2u * row_pair + 1u) * dest_stride;
      hmx_vector_halves_t dest_rows;
      dest_rows.halves[0] = *(const hmx_half_vector_t *)row0;
      dest_rows.halves[1] = *(const hmx_half_vector_t *)row1;
      rows.vector = Q6_Vhf_vadd_VhfVhf(dest_rows.vector, rows.vector);
      *(hmx_half_vector_t *)row0 = rows.halves[0];
      *(hmx_half_vector_t *)row1 = rows.halves[1];
    }
    return;
  }
  iree_hexagon_hmx_unpack_acc_ragged_tile_f16(dest, src, dest_stride,
                                              valid_rows, valid_cols);
}

// Unpack a `row_tiles` x `col_tiles` grid of HMX accumulator-read tiles into a
// (possibly ragged) row-major f16 destination of `actual_rows` x `actual_cols`,
// without widening to f32. Mirrors iree_hexagon_hmx_unpack_acc_f16_to_f32 but
// for an f16 output matmul; only the valid region of each boundary tile is
// added to the destination.
void iree_hexagon_hmx_unpack_acc_f16_to_f16(
    _Float16 *dest, const _Float16 *source, uint32_t dest_stride,
    uint32_t actual_rows, uint32_t actual_cols, uint32_t row_tiles,
    uint32_t col_tiles) {
  const uint8_t *src_tiles = (const uint8_t *)source;
  for (uint32_t row_tile = 0; row_tile < row_tiles; ++row_tile) {
    uint32_t valid_rows = iree_hexagon_hmx_tile_extent(actual_rows, row_tile);
    if (valid_rows == 0u) {
      continue;
    }
    for (uint32_t col_tile = 0; col_tile < col_tiles; ++col_tile) {
      uint32_t valid_cols = iree_hexagon_hmx_tile_extent(actual_cols, col_tile);
      if (valid_cols == 0u) {
        continue;
      }
      const HVX_Vector *src =
          (const HVX_Vector *)(src_tiles + (row_tile * col_tiles + col_tile) *
                                               HMX_TILE_BYTES);
      _Float16 *dtile =
          dest + (row_tile * HMX_TILE) * dest_stride + col_tile * HMX_TILE;
      iree_hexagon_hmx_unpack_acc_tile_f16(dtile, src, dest_stride, valid_rows,
                                           valid_cols);
    }
  }
}

void iree_hexagon_hmx_mma_f16(const _Float16 *activation,
                              const _Float16 *weight) {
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
  // Rs=0 selects bias set 0 with no feedback and requests the standard
  // clear+swap behavior after converting the HMX accumulator to FP16 memory.
  Q6_mxmem_AR_after_hf(output, HMX_CVT_RS);
}

void iree_hexagon_hmx_matmul_pairs_grid_f16(
    _Float16 *out, const _Float16 *const *lhs, const _Float16 *const *rhs,
    uint32_t pairs, uint32_t m_tiles, uint32_t n_tiles, uint32_t k_tiles,
    uint32_t lhs_row_stride, uint32_t rhs_row_stride, uint32_t out_row_stride,
    uint32_t rhs_column_stride) {
  // One call for the whole grid: the per-tile sequence of
  // iree_hexagon_hmx_acc_clear_f16, every pair's k_tiles
  // iree_hexagon_hmx_mma_f16 and iree_hexagon_hmx_acc_read_f16, without a call
  // per 32x32x32 multiply.
  const uint32_t tile = HMX_TILE_BYTES / sizeof(_Float16);
  for (uint32_t m = 0; m < m_tiles; ++m) {
    for (uint32_t n = 0; n < n_tiles; ++n) {
      Q6_mxclracc_hf();
      for (uint32_t p = 0; p < pairs; ++p) {
        const _Float16 *activation = lhs[p] + m * lhs_row_stride;
        const _Float16 *weight = rhs[p] + n * rhs_column_stride;
        for (uint32_t k = 0; k < k_tiles; ++k) {
          Q6_activation_hf_mxmem_RR(
              (uint32_t)(uintptr_t)(activation + k * tile), HMX_ACT_RT);
          Q6_weight_hf_mxmem_RR(
              (uint32_t)(uintptr_t)(weight + k * rhs_row_stride), HMX_WEI_RT);
        }
      }
      Q6_mxmem_AR_after_hf(out + m * out_row_stride + n * tile, HMX_CVT_RS);
    }
  }
}

void iree_hexagon_hmx_matmul_grid_f16(_Float16 *out, const _Float16 *lhs,
                                      const _Float16 *rhs, uint32_t m_tiles,
                                      uint32_t n_tiles, uint32_t k_tiles,
                                      uint32_t lhs_row_stride,
                                      uint32_t rhs_row_stride,
                                      uint32_t out_row_stride,
                                      uint32_t rhs_column_stride) {
  iree_hexagon_hmx_matmul_pairs_grid_f16(
      out, &lhs, &rhs, 1u, m_tiles, n_tiles, k_tiles, lhs_row_stride,
      rhs_row_stride, out_row_stride, rhs_column_stride);
}

// A 16-bit activation block is 2 KB; a load's Rt names the bytes it may read,
// and a window that crosses a 4 MB page of VTCM faults though only the block
// is read.
#define HMX_FIXED_ACT_RT 2047u

void iree_hexagon_hmx_matmul_grid_a16(uint16_t *out, const uint16_t *lhs,
                                      const uint8_t *rhs, const uint8_t *states,
                                      uint32_t m_tiles, uint32_t n_tiles,
                                      uint32_t k_tiles, uint32_t lhs_row_stride,
                                      uint32_t out_row_stride,
                                      uint32_t rhs_column_stride,
                                      uint32_t rhs_depth_stride,
                                      uint32_t nibbles, uint8_t *saved) {
  // A pair is about five cycles: its loads stay in a loop of their own, the
  // weights' type chosen once, and an activation load and its weight load in
  // one basic block (the SDK compiler's scheduler asserts otherwise).
  const uint32_t tile = HMX_TILE_BYTES / sizeof(uint16_t);
  const uint32_t bytes = nibbles ? 512u : 1024u;
  // Two columns' tiles of a depth side by side: one deep load of both. The
  // first read-out clears the primary accumulator and swaps the secondary
  // in, which the second reads out with its column's state.
  const uint32_t paired = rhs_column_stride == bytes ? n_tiles & ~1u : 0u;
  Q6_mxmem2_bias_A(saved);
  for (uint32_t m = 0; m < m_tiles; ++m) {
    const uint16_t *activation = lhs + m * lhs_row_stride;
    uint16_t *row = out + m * out_row_stride;
    for (uint32_t n = 0; n < paired; n += 2u) {
      const uint8_t *column = rhs + n * bytes;
      Q6_bias_mxmem2_A((void *)(states + n * 256u));
      Q6_mxclracc();
      if (nibbles) {
        for (uint32_t k = 0; k < k_tiles; ++k) {
          Q6_activation_ub_mxmem_RR(
              (uint32_t)(uintptr_t)(activation + k * tile), HMX_FIXED_ACT_RT);
          Q6_weight_n_mxmem_RR_deep(
              (uint32_t)(uintptr_t)(column + k * rhs_depth_stride), 1023);
        }
      } else {
        for (uint32_t k = 0; k < k_tiles; ++k) {
          Q6_activation_ub_mxmem_RR(
              (uint32_t)(uintptr_t)(activation + k * tile), HMX_FIXED_ACT_RT);
          Q6_weight_b_mxmem_RR_deep(
              (uint32_t)(uintptr_t)(column + k * rhs_depth_stride), 2047);
        }
      }
      Q6_mxmem_AR_after_sat_uh_2x1(row + n * tile, 0);
      Q6_bias_mxmem2_A((void *)(states + (n + 1u) * 256u));
      Q6_mxmem_AR_after_sat_uh_2x1(row + (n + 1u) * tile, 0);
    }
    for (uint32_t n = paired; n < n_tiles; ++n) {
      const uint8_t *column = rhs + n * rhs_column_stride;
      Q6_bias_mxmem2_A((void *)(states + n * 256u));
      Q6_mxclracc();
      if (nibbles) {
        for (uint32_t k = 0; k < k_tiles; ++k) {
          Q6_activation_ub_mxmem_RR(
              (uint32_t)(uintptr_t)(activation + k * tile), HMX_FIXED_ACT_RT);
          Q6_weight_n_mxmem_RR(
              (uint32_t)(uintptr_t)(column + k * rhs_depth_stride), 511);
        }
      } else {
        for (uint32_t k = 0; k < k_tiles; ++k) {
          Q6_activation_ub_mxmem_RR(
              (uint32_t)(uintptr_t)(activation + k * tile), HMX_FIXED_ACT_RT);
          Q6_weight_b_mxmem_RR(
              (uint32_t)(uintptr_t)(column + k * rhs_depth_stride), 1023);
        }
      }
      Q6_mxmem_AR_after_sat_uh_2x1(row + n * tile, 0);
    }
  }
  Q6_bias_mxmem2_A(saved);
}
