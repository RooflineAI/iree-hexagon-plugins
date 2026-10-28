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

// The lanes of a vector of two 32-wide f16 rows, its halves, that hold one of
// a tile's first `valid_cols` columns, 1 to 32.
static inline HVX_VectorPred
iree_hexagon_hmx_valid_halves(uint32_t valid_cols) {
  uint32_t bytes = valid_cols * sizeof(_Float16);
  return Q6_Q_or_QQ(
      Q6_Q_vsetq2_R(bytes),
      Q6_Q_and_QQn(Q6_Q_vsetq2_R(64u + bytes), Q6_Q_vsetq2_R(64u)));
}

// Packs a tile of vector-aligned rows (stride a multiple of the 32-element
// vector), the rows past `valid_rows` zero, as a convolution's output row of
// 25 pixels takes a tile of 32, and the columns past `valid_cols` too: they
// lie within the rows' stride, as an attention's 52 queries in rows of 64.
// Inlined, so that a full tile's constant 32 columns fold the mask away.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_pack_aligned_rows(HVX_Vector *packed, const _Float16 *source,
                                   uint32_t source_stride, uint32_t base_row,
                                   uint32_t base_col, uint32_t valid_rows,
                                   uint32_t valid_cols) {
  const hmx_half_vector_t zero = {0};
  HVX_VectorPred columns = iree_hexagon_hmx_valid_halves(valid_cols);
  for (uint32_t row_pair = 0; row_pair < HMX_TILE / 2u; ++row_pair) {
    uint32_t row = 2u * row_pair;
    const _Float16 *row0 = source + (base_row + row) * source_stride + base_col;
    const _Float16 *row1 = row0 + source_stride;
    hmx_vector_halves_t combined;
    combined.halves[0] =
        row < valid_rows ? *(const hmx_half_vector_t *)row0 : zero;
    combined.halves[1] =
        row + 1u < valid_rows ? *(const hmx_half_vector_t *)row1 : zero;
    if (valid_cols < HMX_TILE) {
      combined.vector = Q6_V_vmux_QVV(columns, combined.vector, Q6_V_vzero());
    }
    packed[row_pair] = Q6_Vh_vshuff_Vh(combined.vector);
  }
}

// Rearrange one row-major f16 tile at (base_row, base_col) into the HMX
// tile-major layout. `valid_rows`/`valid_cols` (<=32) bound the region present
// in the source; the remainder of the 32x32 tile is zero-filled so the HMX
// unit (which has no masking) sees zeros in the padding. Returns whether it
// gathered the tile element by element, its slow path, which the caller
// counts: a call here would grow the scratch's frame.
static int iree_hexagon_hmx_pack_rm_tile_to_hmx_layout(
    uint8_t *dest, const _Float16 *source, uint32_t source_stride,
    uint32_t base_row, uint32_t base_col, uint32_t valid_rows,
    uint32_t valid_cols) {
  HVX_Vector *packed = (HVX_Vector *)dest;
  // Fast path: vector-aligned rows. Others (e.g. K not a multiple of 32) fall
  // back to the scalar-gather path below.
  if (iree_hexagon_hmx_rows_aligned((uintptr_t)source, source_stride,
                                    IREE_HEXAGON_HMX_PACK_ALIGNMENT)) {
    if (valid_cols >= HMX_TILE) {
      iree_hexagon_hmx_pack_aligned_rows(packed, source, source_stride,
                                         base_row, base_col, valid_rows,
                                         HMX_TILE);
    } else {
      iree_hexagon_hmx_pack_aligned_rows(packed, source, source_stride,
                                         base_row, base_col, valid_rows,
                                         valid_cols);
    }
    return 0;
  }
  // Boundary/ragged tile: gather the valid sub-region into a zeroed 32x32
  // scratch (scalar, alignment-agnostic), then shuffle the padded scratch.
  _Float16 scratch[HMX_TILE * HMX_TILE] __attribute__((aligned(128)));
  memset(scratch, 0, sizeof(scratch));
  for (uint32_t r = 0; r < valid_rows; ++r) {
    const _Float16 *src_row =
        source + (base_row + r) * source_stride + base_col;
    for (uint32_t c = 0; c < valid_cols; ++c) {
      scratch[r * HMX_TILE + c] = src_row[c];
    }
  }
  for (uint32_t row_pair = 0; row_pair < HMX_TILE / 2u; ++row_pair) {
    hmx_vector_halves_t combined;
    combined.halves[0] =
        *(const hmx_half_vector_t *)(scratch + (2u * row_pair) * HMX_TILE);
    combined.halves[1] =
        *(const hmx_half_vector_t *)(scratch + (2u * row_pair + 1u) * HMX_TILE);
    packed[row_pair] = Q6_Vh_vshuff_Vh(combined.vector);
  }
  return 1;
}

// Pack a (possibly ragged) row-major matrix of `actual_rows` x `actual_cols`
// into a `row_tiles` x `col_tiles` grid of HMX tiles. The grid is sized to the
// padded upper bound; tiles beyond the valid region are zero-filled so the
// staged source can stay exactly the logical size.
void iree_hexagon_hmx_pack_f16(_Float16 *dest, const _Float16 *source,
                               uint32_t source_stride, uint32_t actual_rows,
                               uint32_t actual_cols, uint32_t row_tiles,
                               uint32_t col_tiles) {
  uint8_t *packed_tiles = (uint8_t *)dest;
  uint32_t scalar_tiles = 0u;
  for (uint32_t row_tile = 0; row_tile < row_tiles; ++row_tile) {
    uint32_t valid_rows = iree_hexagon_hmx_tile_extent(actual_rows, row_tile);
    for (uint32_t col_tile = 0; col_tile < col_tiles; ++col_tile) {
      uint32_t valid_cols = iree_hexagon_hmx_tile_extent(actual_cols, col_tile);
      uint8_t *tile =
          packed_tiles + (row_tile * col_tiles + col_tile) * HMX_TILE_BYTES;
      if (valid_rows == 0u || valid_cols == 0u) {
        memset(tile, 0, HMX_TILE_BYTES);
        continue;
      }
      scalar_tiles += iree_hexagon_hmx_pack_rm_tile_to_hmx_layout(
          tile, source, source_stride, row_tile * HMX_TILE, col_tile * HMX_TILE,
          valid_rows, valid_cols);
    }
  }
  if (scalar_tiles) {
    hexagon_runtime_counter_add(IREE_HEXAGON_HMX_SCALAR_TILES, scalar_tiles);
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

// Pack a (possibly ragged) TRANSPOSED row-major matrix into an
// `interleave_tiles` x `other_tiles` grid of HMX tiles. `source` is stored
// [actual_other][actual_interleave] (e.g. a weight B^T laid out [n][k]); the
// produced grid is byte-identical to packing the non-transposed
// [actual_interleave][actual_other] matrix, so the mm loop reads it exactly
// like a standard operand pack. Mirrors iree_hexagon_hmx_pack_f16: tiles of
// aligned rows take the vshuff-ladder fast path, their padding zero; others
// gather the valid transposed sub-region into a zeroed 32x32 scratch (already
// interleave-major) and reuse the standard row-pair vshuffh, and fully-padding
// tiles are zeroed.
void iree_hexagon_hmx_pack_transposed_f16(
    _Float16 *dest, const _Float16 *source, uint32_t source_stride,
    uint32_t actual_interleave, uint32_t actual_other,
    uint32_t interleave_tiles, uint32_t other_tiles) {
  uint8_t *packed_tiles = (uint8_t *)dest;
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
      // Unaligned rows: gather the valid transposed sub-region into a
      // zeroed interleave-major scratch (scratch[i][o] =
      // source[base_o+o][base_i+i]), which is exactly the standard operand tile
      // layout, then shuffle it.
      ++scalar_tiles;
      _Float16 scratch[HMX_TILE * HMX_TILE] __attribute__((aligned(128)));
      memset(scratch, 0, sizeof(scratch));
      for (uint32_t o = 0; o < valid_o; ++o) {
        const _Float16 *src_row =
            source + (size_t)(base_o + o) * source_stride + base_i;
        for (uint32_t i = 0; i < valid_i; ++i) {
          scratch[i * HMX_TILE + o] = src_row[i];
        }
      }
      HVX_Vector *packed = (HVX_Vector *)tile;
      for (uint32_t row_pair = 0; row_pair < HMX_TILE / 2u; ++row_pair) {
        hmx_vector_halves_t combined;
        combined.halves[0] =
            *(const hmx_half_vector_t *)(scratch + (2u * row_pair) * HMX_TILE);
        combined.halves[1] =
            *(const hmx_half_vector_t *)(scratch +
                                         (2u * row_pair + 1u) * HMX_TILE);
        packed[row_pair] = Q6_Vh_vshuff_Vh(combined.vector);
      }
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

// Adds f32 `values` into a vector-aligned destination row; with fewer than 32
// `valid_cols`, stores only those columns' bytes, the rest of the row's stride
// untouched.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_add_row(HVX_Vector *row, HVX_Vector values,
                         HVX_VectorPred columns, uint32_t valid_cols) {
  HVX_Vector sum = Q6_Vsf_vadd_VsfVsf(*row, values);
  if (valid_cols < HMX_TILE) {
    Q6_vmem_QRIV(columns, row, sum);
  } else {
    *row = sum;
  }
}

// Adds a tile's rows, converted to f32, into vector-aligned destination rows
// (stride a multiple of 32), up to `valid_rows`. Inlined, so that a full
// tile's constant 32 columns fold the masked stores away.
static inline __attribute__((always_inline)) void
iree_hexagon_hmx_unpack_aligned_rows(float *dest, const HVX_Vector *src,
                                     uint32_t dest_stride, uint32_t valid_rows,
                                     uint32_t valid_cols) {
  HVX_VectorPred columns = Q6_Q_vsetq2_R(valid_cols * sizeof(float));
  for (uint32_t row = 0; row < valid_rows; row += 2u) {
    HVX_VectorPair rows_f32 = Q6_Wsf_vcvt_Vhf(src[row / 2u]);
    float *row0 = dest + row * dest_stride;
    iree_hexagon_hmx_add_row((HVX_Vector *)row0, Q6_V_lo_W(rows_f32), columns,
                             valid_cols);
    if (row + 1u < valid_rows) {
      iree_hexagon_hmx_add_row((HVX_Vector *)(row0 + dest_stride),
                               Q6_V_hi_W(rows_f32), columns, valid_cols);
    }
  }
}

// Convert one HMX accumulator-read tile to f32 and add its valid `valid_rows` x
// `valid_cols` sub-region into the (possibly strided) row-major destination.
// Returns whether it added the tile element by element, its slow path, which
// the caller counts: a call here would grow the scratch's frame.
static int iree_hexagon_hmx_unpack_acc_tile(float *dest, const HVX_Vector *src,
                                            uint32_t dest_stride,
                                            uint32_t valid_rows,
                                            uint32_t valid_cols) {
  // Fast path: vector-aligned destination rows.
  if (iree_hexagon_hmx_rows_aligned((uintptr_t)dest, dest_stride,
                                    IREE_HEXAGON_HMX_UNPACK_F32_ALIGNMENT)) {
    if (valid_cols >= HMX_TILE) {
      iree_hexagon_hmx_unpack_aligned_rows(dest, src, dest_stride, valid_rows,
                                           HMX_TILE);
    } else {
      iree_hexagon_hmx_unpack_aligned_rows(dest, src, dest_stride, valid_rows,
                                           valid_cols);
    }
    return 0;
  }
  // Unaligned rows: convert to a scratch, then add only the valid region.
  float scratch[HMX_TILE * HMX_TILE] __attribute__((aligned(128)));
  for (uint32_t row_pair = 0; row_pair < HMX_TILE / 2u; ++row_pair) {
    HVX_VectorPair rows_f32 = Q6_Wsf_vcvt_Vhf(src[row_pair]);
    *(HVX_Vector *)(scratch + (2u * row_pair) * HMX_TILE) = Q6_V_lo_W(rows_f32);
    *(HVX_Vector *)(scratch + (2u * row_pair + 1u) * HMX_TILE) =
        Q6_V_hi_W(rows_f32);
  }
  for (uint32_t r = 0; r < valid_rows; ++r) {
    float *drow = dest + r * dest_stride;
    const float *srow = scratch + r * HMX_TILE;
    for (uint32_t c = 0; c < valid_cols; ++c) {
      drow[c] += srow[c];
    }
  }
  return 1;
}

// Unpack a `row_tiles` x `col_tiles` grid of HMX accumulator-read tiles into a
// (possibly ragged) row-major f32 destination of `actual_rows` x `actual_cols`.
// Only the valid region of each boundary tile is written, so the destination
// stays exactly the logical size (padding tiles are skipped).
void iree_hexagon_hmx_unpack_acc_f16_to_f32(float *dest, const _Float16 *source,
                                            uint32_t dest_stride,
                                            uint32_t actual_rows,
                                            uint32_t actual_cols,
                                            uint32_t row_tiles,
                                            uint32_t col_tiles) {
  // Preserve linalg.matmul DPS semantics: the compiler keeps the f32 init tile
  // in `dest`, while HMX computes the product from a cleared hardware
  // accumulator. Add the converted read-out into that tile.
  const uint8_t *src_tiles = (const uint8_t *)source;
  uint32_t scalar_tiles = 0u;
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
      scalar_tiles += iree_hexagon_hmx_unpack_acc_tile(dtile, src, dest_stride,
                                                       valid_rows, valid_cols);
    }
  }
  if (scalar_tiles) {
    hexagon_runtime_counter_add(IREE_HEXAGON_HMX_SCALAR_TILES, scalar_tiles);
  }
}

// De-interleave one HMX accumulator-read tile (row-pair interleaved f16, the
// same layout the packer produces) into its valid `valid_rows` x `valid_cols`
// sub-region of the (possibly strided) row-major f16 destination. Unlike the
// f32 variant this does NOT widen: `Q6_Vh_vdeal_Vh` is the inverse of the
// packer's `Q6_Vh_vshuff_Vh`, splitting the interleaved vector into its two
// 32-wide f16 rows (the two 64-byte halves). The valid region is added to the
// destination to preserve linalg.matmul destination-passing semantics.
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
  // Boundary/ragged tile: de-interleave into a scratch, then copy only the
  // valid region.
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
    uint32_t lhs_row_stride, uint32_t rhs_row_stride, uint32_t out_row_stride) {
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
        const _Float16 *weight = rhs[p] + n * tile;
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
                                      uint32_t out_row_stride) {
  iree_hexagon_hmx_matmul_pairs_grid_f16(out, &lhs, &rhs, 1u, m_tiles, n_tiles,
                                         k_tiles, lhs_row_stride,
                                         rhs_row_stride, out_row_stride);
}
