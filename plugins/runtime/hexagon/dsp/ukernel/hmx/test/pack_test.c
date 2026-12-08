// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "test_support.h"

#include "hexagon/dsp/ukernel/hmx/api.h"

#include <stdint.h>
#include <string.h>

static _Float16 input_value(uint32_t row, uint32_t col) {
  int32_t value = (int32_t)((row * 7u + col * 3u) % 23u) - 11;
  return (_Float16)value / (_Float16)4.0f;
}

static int run_pack_case(hmx_test_resource_t *resource, const char *case_name,
                         uint32_t rows, uint32_t cols, uint32_t stride,
                         uint32_t row_tiles, uint32_t col_tiles,
                         uint32_t offset, uint32_t scalar_tiles) {
  hmx_test_arena_reset(resource);
  // Whole tiles of rows, those past `rows` junk the pack must not read.
  uint32_t source_rows = row_tiles * 32u > rows ? row_tiles * 32u : rows;
  size_t source_count = (size_t)source_rows * stride + offset;
  size_t packed_size = (size_t)row_tiles * col_tiles * HMX_TEST_TILE_BYTES;
  size_t checked_size = packed_size + HMX_TEST_CANARY_BYTES;
  _Float16 *buffer =
      hmx_test_alloc(resource, source_count * sizeof(*buffer), 2048u);
  _Float16 *actual = hmx_test_alloc(resource, checked_size, 2048u);
  _Float16 *expected = hmx_test_alloc(resource, checked_size, 2048u);
  if (!buffer || !actual || !expected) {
    hmx_test_report_message("%s: VTCM arena exhausted\n", case_name);
    return 1;
  }

  memset(buffer, 0x5a, source_count * sizeof(*buffer));
  memset(actual, 0xa5, checked_size);
  memset(expected, 0xa5, checked_size);
  _Float16 *source = buffer + offset;
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t col = 0; col < cols; ++col) {
      source[row * stride + col] = input_value(row, col);
    }
  }
  hmx_test_pack_reference(expected, source, stride, rows, cols, row_tiles,
                          col_tiles);
  iree_hexagon_hmx_pack_f16(actual, source, stride, rows, cols, row_tiles,
                            col_tiles);
  return hmx_test_compare_bytes(case_name, actual, expected, checked_size) +
         hmx_test_compare_scalar_tiles(case_name, scalar_tiles);
}

static int run_transposed_pack_case(hmx_test_resource_t *resource,
                                    const char *case_name, uint32_t interleave,
                                    uint32_t other, uint32_t stride,
                                    uint32_t interleave_tiles,
                                    uint32_t other_tiles,
                                    uint32_t scalar_tiles) {
  hmx_test_arena_reset(resource);
  // Whole tiles of rows, those past `other` junk the pack must not read.
  size_t source_count = (size_t)other_tiles * 32u * stride;
  size_t packed_size =
      (size_t)interleave_tiles * other_tiles * HMX_TEST_TILE_BYTES;
  size_t checked_size = packed_size + HMX_TEST_CANARY_BYTES;
  _Float16 *source =
      hmx_test_alloc(resource, source_count * sizeof(*source), 2048u);
  _Float16 *actual = hmx_test_alloc(resource, checked_size, 2048u);
  _Float16 *expected = hmx_test_alloc(resource, checked_size, 2048u);
  if (!source || !actual || !expected) {
    hmx_test_report_message("%s: VTCM arena exhausted\n", case_name);
    return 1;
  }

  memset(source, 0x5a, source_count * sizeof(*source));
  memset(actual, 0xa5, checked_size);
  memset(expected, 0xa5, checked_size);
  for (uint32_t row = 0; row < other; ++row) {
    for (uint32_t col = 0; col < interleave; ++col) {
      source[row * stride + col] = input_value(col, row);
    }
  }
  hmx_test_pack_transposed_reference(expected, source, stride, interleave,
                                     other, interleave_tiles, other_tiles);
  iree_hexagon_hmx_pack_transposed_f16(actual, source, stride, interleave,
                                       other, interleave_tiles, other_tiles);
  return hmx_test_compare_bytes(case_name, actual, expected, checked_size) +
         hmx_test_compare_scalar_tiles(case_name, scalar_tiles);
}

// Each element of a strided source, as a convolution's weight at one tap of its
// window, against the reference's pack of a dense copy.
// A boundary of VTCM that no gather may cross on the OnePlus 13 (hmx.c).
#define GATHER_BOUNDARY (4u << 20)

// With `straddle`, the source starts 2 KB before a 4 MB boundary of VTCM, so
// that its first tile's gather would cross it: the phone faults without the
// guard, the simulator doesn't.
static int run_strided_pack_case(hmx_test_resource_t *resource,
                                 const char *case_name, uint32_t rows,
                                 uint32_t cols, uint32_t row_stride,
                                 uint32_t col_stride, uint32_t row_tiles,
                                 uint32_t col_tiles, int straddle) {
  hmx_test_arena_reset(resource);
  size_t source_count =
      (size_t)(rows - 1u) * row_stride + (size_t)(cols - 1u) * col_stride + 1u;
  size_t packed_size = (size_t)row_tiles * col_tiles * HMX_TEST_TILE_BYTES;
  size_t checked_size = packed_size + HMX_TEST_CANARY_BYTES;
  size_t source_size = source_count * sizeof(_Float16);
  _Float16 *source = NULL;
  if (straddle) {
    uintptr_t region = (uintptr_t)hmx_test_alloc(
        resource, GATHER_BOUNDARY + source_size, 2048u);
    if (region) {
      source = (_Float16 *)(((region + 2048u + GATHER_BOUNDARY - 1u) &
                             ~(uintptr_t)(GATHER_BOUNDARY - 1u)) -
                            2048u);
    }
  } else {
    source = hmx_test_alloc(resource, source_size, 2048u);
  }
  _Float16 *dense =
      hmx_test_alloc(resource, (size_t)rows * cols * sizeof(*dense), 2048u);
  _Float16 *actual = hmx_test_alloc(resource, checked_size, 2048u);
  _Float16 *expected = hmx_test_alloc(resource, checked_size, 2048u);
  if (!source || !dense || !actual || !expected) {
    hmx_test_report_message("%s: VTCM arena exhausted\n", case_name);
    return 1;
  }

  memset(source, 0x5a, source_count * sizeof(*source));
  memset(actual, 0xa5, checked_size);
  memset(expected, 0xa5, checked_size);
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t col = 0; col < cols; ++col) {
      _Float16 value = input_value(row, col);
      source[(size_t)row * row_stride + (size_t)col * col_stride] = value;
      dense[row * cols + col] = value;
    }
  }
  hmx_test_pack_reference(expected, dense, cols, rows, cols, row_tiles,
                          col_tiles);
  iree_hexagon_hmx_pack_strided_f16(actual, source, row_stride, col_stride,
                                    rows, cols, row_tiles, col_tiles);
  return hmx_test_compare_bytes(case_name, actual, expected, checked_size);
}

int main(int argc, char **argv) {
  (void)argc;
  (void)argv;
  hmx_test_report_begin("hmx_pack_sim_test");

  hmx_test_resource_t resource;
  int rc = hmx_test_resource_acquire(&resource, HMX_TEST_VTCM_BYTES);
  if (rc != 0) {
    hmx_test_report_message("resource acquisition failed: rc=%d\n", rc);
    return hmx_test_report_end(1);
  }

  int failures = 0;
  failures += run_pack_case(&resource, "pack_full_32x32", 32u, 32u, 32u, 1u, 1u,
                            0u, 0u);
  failures += run_pack_case(&resource, "pack_ragged_35x37", 35u, 37u, 41u, 3u,
                            3u, 0u, 0u);
  // Whole rows of 32 columns, fewer than a tile's, as a convolution's output
  // row of 25 pixels: the rest of the tile is zero.
  failures += run_pack_case(&resource, "pack_rows_25x64", 25u, 64u, 64u, 1u, 2u,
                            0u, 0u);
  failures += run_transposed_pack_case(&resource, "pack_transposed_full_32x32",
                                       32u, 32u, 32u, 1u, 1u, 0u);
  failures += run_transposed_pack_case(
      &resource, "pack_transposed_ragged_35x37", 35u, 37u, 39u, 3u, 3u, 4u);
  // Ragged tiles of rows whose stride is whole tiles, as an attention's 52
  // queries in rows of 64: what lies past the columns is not packed.
  failures += run_pack_case(&resource, "pack_aligned_ragged_52x52", 52u, 52u,
                            64u, 2u, 2u, 0u, 0u);
  // Rows half a vector out of line, whose tiles go a pair at a time but the
  // last, alone.
  failures += run_pack_case(&resource, "pack_half_aligned_odd_tiles_40x96", 40u,
                            96u, 96u, 2u, 3u, 0u, 0u);
  // Aligned rows past the columns of the third tile, the fourth tile and the
  // third row of tiles all padding: those are zero.
  failures += run_pack_case(&resource, "pack_aligned_padding_40x80", 40u, 80u,
                            128u, 3u, 4u, 0u, 0u);
  // A convolution's filter [C][2][2][8] at its second tap: rows 32 apart
  // that start 8 elements past an aligned address.
  failures += run_pack_case(&resource, "pack_tap_view_32x8", 32u, 8u, 32u, 1u,
                            1u, 8u, 0u);
  // A conv's filter of 16 output channels, 3 taps of 32 input channels: rows
  // 32 bytes apart, every fourth one across a vector's end, and the last one
  // the source's end. Then the same 8 elements past an aligned address.
  failures += run_pack_case(&resource, "pack_rows_16_apart_96x16", 96u, 16u,
                            16u, 3u, 1u, 0u, 0u);
  failures += run_pack_case(&resource, "pack_rows_16_apart_offset_96x16", 96u,
                            16u, 16u, 3u, 1u, 8u, 0u);
  // 8 output channels, rows 16 bytes apart, and a ragged last tile of rows.
  failures += run_pack_case(&resource, "pack_rows_8_apart_45x8", 45u, 8u, 8u,
                            2u, 1u, 4u, 0u);
  // A convolution's image of 16 channels, dense rows 32 bytes apart from a
  // pixel past an aligned address: two full tiles a vector of 4 rows at a
  // time, a ragged third, and a fourth all padding.
  failures += run_pack_case(&resource, "pack_dense_16_ragged_70x16", 70u, 16u,
                            16u, 4u, 1u, 16u, 0u);
  // A stride-2 convolution's image: every other dense pixel of 16 or 8
  // channels, from a pixel's offset, with a ragged last tile.
  failures += run_pack_case(&resource, "pack_stride_2_16_ragged_70x16", 70u,
                            16u, 32u, 3u, 1u, 16u, 0u);
  failures += run_pack_case(&resource, "pack_stride_2_8_ragged_45x8", 45u, 8u,
                            16u, 2u, 1u, 8u, 0u);
  failures += run_transposed_pack_case(&resource,
                                       "pack_transposed_aligned_ragged_52x52",
                                       52u, 52u, 64u, 2u, 2u, 0u);
  // An odd number of rows: a vector's second row is past them.
  failures += run_transposed_pack_case(&resource,
                                       "pack_transposed_aligned_ragged_37x51",
                                       37u, 51u, 64u, 2u, 2u, 0u);
  // GR00T's head-split attention: Q (48 dims of 51 queries) and the image's
  // V (48 dims of 81 keys), in rows of 64; then an odd count of interleave
  // tiles, the last one alone, and a third of padding, in rows of 128.
  failures += run_transposed_pack_case(&resource,
                                       "pack_transposed_head_rows_48x51",
                                       48u, 51u, 64u, 2u, 2u, 0u);
  failures += run_transposed_pack_case(&resource,
                                       "pack_transposed_head_rows_48x81",
                                       48u, 81u, 64u, 2u, 3u, 0u);
  // Rows exactly a vector apart, both interleave tiles at once: a head
  // narrower than a tile, its second tile padding, and a third tile of rows
  // that is padding.
  failures += run_transposed_pack_case(&resource,
                                       "pack_transposed_vector_rows_20x40",
                                       20u, 40u, 64u, 2u, 2u, 0u);
  failures += run_transposed_pack_case(&resource,
                                       "pack_transposed_vector_rows_48x33",
                                       48u, 33u, 64u, 2u, 3u, 0u);
  failures += run_transposed_pack_case(&resource,
                                       "pack_transposed_odd_tiles_80x45",
                                       80u, 45u, 128u, 3u, 2u, 0u);
  failures += run_transposed_pack_case(&resource,
                                       "pack_transposed_padding_40x33",
                                       40u, 33u, 64u, 3u, 2u, 0u);
  // A 3x3 window's weight [F][C][3][3] at one tap: C's stride is 9.
  failures += run_strided_pack_case(&resource, "pack_strided_full_64x64", 64u,
                                    64u, 9u, 576u, 2u, 2u, 0);
  failures += run_strided_pack_case(&resource, "pack_strided_ragged_35x37", 35u,
                                    37u, 9u, 315u, 3u, 3u, 0);

  rc = hmx_test_resource_release(&resource);
  if (rc != 0) {
    hmx_test_report_message("resource release failed: rc=%d\n", rc);
    ++failures;
  }
  // All of VTCM, for a source across its 4 MB mark.
  rc = hmx_test_resource_acquire(&resource, 8u << 20);
  if (rc != 0) {
    hmx_test_report_message("resource acquisition failed: rc=%d\n", rc);
    return hmx_test_report_end(failures + 1);
  }
  failures += run_strided_pack_case(&resource, "pack_strided_across_4mb_64x64",
                                    64u, 64u, 9u, 576u, 2u, 2u, 1);
  rc = hmx_test_resource_release(&resource);
  if (rc != 0) {
    hmx_test_report_message("resource release failed: rc=%d\n", rc);
    ++failures;
  }
  return hmx_test_report_end(failures);
}
