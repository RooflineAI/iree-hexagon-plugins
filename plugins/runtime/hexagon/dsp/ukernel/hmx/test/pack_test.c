// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "test_support.h"

#include "hexagon/dsp/ukernel/hmx/api.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static _Float16 input_value(uint32_t row, uint32_t col) {
  int32_t value = (int32_t)((row * 7u + col * 3u) % 23u) - 11;
  return (_Float16)value / (_Float16)4.0f;
}

static int run_pack_case(hmx_test_resource_t *resource, const char *case_name,
                         uint32_t rows, uint32_t cols, uint32_t stride,
                         uint32_t row_tiles, uint32_t col_tiles) {
  hmx_test_arena_reset(resource);
  size_t source_count = (size_t)rows * stride;
  size_t packed_size = (size_t)row_tiles * col_tiles * HMX_TEST_TILE_BYTES;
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
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t col = 0; col < cols; ++col) {
      source[row * stride + col] = input_value(row, col);
    }
  }
  hmx_test_pack_reference(expected, source, stride, rows, cols, row_tiles,
                          col_tiles);
  iree_hexagon_hmx_pack_f16(actual, source, /*batch_count=*/1u, 0u, 0u, stride,
                            rows, cols, row_tiles, col_tiles,
                            /*flags=*/0u);
  return hmx_test_compare_bytes(case_name, actual, expected, checked_size);
}

static int run_transposed_pack_case(hmx_test_resource_t *resource,
                                    const char *case_name, uint32_t interleave,
                                    uint32_t other, uint32_t stride,
                                    uint32_t interleave_tiles,
                                    uint32_t other_tiles) {
  hmx_test_arena_reset(resource);
  size_t source_count = (size_t)other * stride;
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
  iree_hexagon_hmx_pack_f16(actual, source, /*batch_count=*/1u, 0u, 0u, stride,
                            interleave, other, interleave_tiles, other_tiles,
                            IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED);
  return hmx_test_compare_bytes(case_name, actual, expected, checked_size);
}

// Packs `batch_count` matrices through iree_hexagon_hmx_pack_f16. Batch b
// starts `source_offset + b * source_batch_stride` elements into a
// 2048-aligned buffer, so a nonzero offset or an odd batch stride places
// sources at addresses aligned only to their element. The destination batch
// stride leaves `gap_tiles` tiles between grids, which, like the trailing
// canary, must keep their fill pattern. The source must be left unchanged.
static int run_batch_pack_case(hmx_test_resource_t *resource,
                               const char *case_name, uint32_t batch_count,
                               uint32_t source_offset,
                               uint32_t source_batch_stride, uint32_t rows,
                               uint32_t cols, uint32_t stride,
                               uint32_t row_tiles, uint32_t col_tiles,
                               uint32_t gap_tiles, uint32_t flags) {
  hmx_test_arena_reset(resource);
  uint32_t source_rows =
      (flags & IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED) ? cols : rows;
  // Add one f16 canary after the source. After packing, we check that both
  // the source and the canary still match their original bytes. For an empty
  // source, the canary also keeps its allocation distinct from the destination.
  size_t source_count = source_offset +
                        (size_t)(batch_count - 1u) * source_batch_stride +
                        (size_t)source_rows * stride + 1u;
  uint32_t grid_elements = row_tiles * col_tiles * HMX_TEST_TILE_ELEMENTS;
  uint32_t dest_batch_stride =
      grid_elements + gap_tiles * HMX_TEST_TILE_ELEMENTS;
  size_t dest_size = (size_t)batch_count * dest_batch_stride * sizeof(_Float16);
  size_t checked_size = dest_size + HMX_TEST_CANARY_BYTES;
  _Float16 *buffer =
      hmx_test_alloc(resource, source_count * sizeof(*buffer), 2048u);
  _Float16 *actual = hmx_test_alloc(resource, checked_size, 2048u);
  _Float16 *expected = hmx_test_alloc(resource, checked_size, 2048u);
  _Float16 *original = malloc(source_count * sizeof(*original));
  if (!buffer || !actual || !expected || !original) {
    hmx_test_report_message("%s: out of memory\n", case_name);
    free(original);
    return 1;
  }

  memset(buffer, 0x5a, source_count * sizeof(*buffer));
  memset(actual, 0xa5, checked_size);
  memset(expected, 0xa5, checked_size);
  for (uint32_t batch = 0; batch < batch_count; ++batch) {
    _Float16 *source = buffer + source_offset + batch * source_batch_stride;
    for (uint32_t row = 0; row < rows; ++row) {
      for (uint32_t col = 0; col < cols; ++col) {
        _Float16 value = input_value(row + 3u * batch, col + batch);
        if (flags & IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED) {
          source[col * stride + row] = value;
        } else {
          source[row * stride + col] = value;
        }
      }
    }
    hmx_test_pack_reference_flags(expected + (size_t)batch * dest_batch_stride,
                                  source, stride, rows, cols, row_tiles,
                                  col_tiles, flags);
  }
  memcpy(original, buffer, source_count * sizeof(*buffer));
  iree_hexagon_hmx_pack_f16(actual, buffer + source_offset, batch_count,
                            dest_batch_stride, source_batch_stride, stride,
                            rows, cols, row_tiles, col_tiles, flags);
  int failures =
      hmx_test_compare_bytes(case_name, actual, expected, checked_size);
  failures += hmx_test_compare_bytes(case_name, buffer, original,
                                     source_count * sizeof(*buffer));
  free(original);
  return failures;
}

// The single-tile transposed path loads its source before writing its
// destination, including when part of one physical row aliases the output.
static int run_transposed_overlap_cases(hmx_test_resource_t *resource) {
  hmx_test_arena_reset(resource);
  size_t bytes = 3u * HMX_TEST_TILE_BYTES + HMX_TEST_CANARY_BYTES;
  uint8_t *actual = hmx_test_alloc(resource, bytes, HMX_TEST_TILE_BYTES);
  uint8_t *expected = hmx_test_alloc(resource, bytes, HMX_TEST_TILE_BYTES);
  if (!actual || !expected)
    return 1;
  _Float16 *dest = (_Float16 *)(actual + HMX_TEST_TILE_BYTES);
  _Float16 *reference = (_Float16 *)(expected + HMX_TEST_TILE_BYTES);
  const int offsets[] = {-801, -32, 0, 32, 801};
  for (uint32_t width = 31; width <= 32; ++width) {
    for (unsigned i = 0; i < sizeof(offsets) / sizeof(offsets[0]); ++i) {
      _Float16 *source = dest + offsets[i];
      memset(actual, 0x5a, bytes);
      for (uint32_t j = 0; j < width * width; ++j)
        source[j] = input_value(j / width, j % width);
      memcpy(expected, actual, bytes);
      hmx_test_pack_transposed_reference(reference, source, width, width, width,
                                         1, 1);
      iree_hexagon_hmx_pack_f16(dest, source, 1, 0, 0, width, width, width, 1,
                                1, IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED);
      if (hmx_test_compare_bytes("single transposed tile overlap", actual,
                                 expected, bytes)) {
        hmx_test_report_message("width %u, source offset %d\n", width,
                                offsets[i]);
        return 1;
      }
    }
  }
  // An empty source cannot overlap anything. The tile is all padding.
  for (uint32_t empty_rows = 0; empty_rows <= 1; ++empty_rows) {
    memset(actual, 0x5a, bytes);
    memset(expected, 0x5a, bytes);
    memset(reference, 0, HMX_TEST_TILE_BYTES);
    iree_hexagon_hmx_pack_f16(dest, dest + 32, 1, 0, 0, 32, empty_rows ? 0 : 32,
                              empty_rows ? 32 : 0, 1, 1,
                              IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED);
    if (hmx_test_compare_bytes("empty transposed tile", actual, expected,
                               bytes))
      return 1;
  }
  return 0;
}

// Compare each stage with an independent scalar layout. The padding bytes
// and both guards are included so that unpack must preserve every byte
// outside the compact result.
static int run_in_place_cases(hmx_test_resource_t *resource) {
  hmx_test_arena_reset(resource);
  const size_t slot_bytes = HMX_TEST_TILE_BYTES;
  const size_t guarded_bytes = 3 * slot_bytes + HMX_TEST_CANARY_BYTES;
  uint8_t *actual = hmx_test_alloc(resource, guarded_bytes, slot_bytes);
  uint8_t *expected = hmx_test_alloc(resource, guarded_bytes, slot_bytes);
  _Float16 *logical = hmx_test_alloc(resource, slot_bytes, slot_bytes);
  if (!actual || !expected || !logical)
    return 1;
  _Float16 *slot = (_Float16 *)(actual + slot_bytes);
  _Float16 *reference = (_Float16 *)(expected + slot_bytes);
  for (uint32_t i = 0; i < HMX_TEST_TILE_ELEMENTS; ++i) {
    // Preserve arbitrary f16 bit patterns, including signed zeros and NaNs.
    static const uint16_t special[] = {0,      0x8000, 0x7c00, 0xfc00,
                                       0x7c01, 0xfe10, 0x0001, 0x83ff};
    uint16_t bits = i < sizeof(special) / sizeof(special[0])
                        ? special[i]
                        : (uint16_t)(i * 40503u);
    memcpy(logical + i, &bits, sizeof(bits));
  }
  for (uint32_t rows = 1; rows <= HMX_TEST_TILE; ++rows) {
    for (uint32_t cols = 1; cols <= HMX_TEST_TILE; ++cols) {
      size_t logical_bytes = rows * cols * sizeof(*logical);
      memset(actual, 0x5a, guarded_bytes);
      memset(expected, 0x5a, guarded_bytes);
      memcpy(slot, logical, logical_bytes);
      hmx_test_pack_reference(reference, logical, cols, rows, cols, 1, 1);
      iree_hexagon_hmx_pack_grid_in_place_f16(slot, rows, cols, 0);
      if (hmx_test_compare_bytes("in-place pack", actual, expected,
                                 guarded_bytes)) {
        hmx_test_report_message("shape %ux%u\n", rows, cols);
        return 1;
      }
      memcpy(reference, logical, logical_bytes);
      iree_hexagon_hmx_unpack_grid_in_place_f16(slot, rows, cols);
      if (hmx_test_compare_bytes("in-place unpack", actual, expected,
                                 guarded_bytes)) {
        hmx_test_report_message("shape %ux%u\n", rows, cols);
        return 1;
      }

      // A transposed physical matrix has cols rows of rows elements.
      memcpy(slot, logical, logical_bytes);
      hmx_test_pack_transposed_reference(reference, logical, rows, rows, cols,
                                         1, 1);
      iree_hexagon_hmx_pack_grid_in_place_f16(
          slot, rows, cols, IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED);
      if (hmx_test_compare_bytes("in-place transposed pack", actual, expected,
                                 guarded_bytes)) {
        hmx_test_report_message("shape %ux%u\n", rows, cols);
        return 1;
      }
    }
  }
  return 0;
}

// Use a separate scalar oracle for every packed value, including padding.
// Check the logical prefix after unpack and keep canaries outside the slot.
static int run_grid_case(hmx_test_resource_t *resource, uint32_t rows,
                         uint32_t cols, uint32_t flags) {
  hmx_test_arena_reset(resource);
  uint32_t rt = (rows + 31) / 32, ct = (cols + 31) / 32;
  size_t bytes = rt * ct * HMX_TEST_TILE_BYTES;
  size_t guard = HMX_TEST_TILE_BYTES;
  uint8_t *raw = hmx_test_alloc(resource, bytes + 2 * guard, guard);
  _Float16 *source = malloc(rows * cols * sizeof(*source));
  uint8_t *expected = malloc(bytes + 2 * guard);
  int failures = 1;
  if (!raw || !source || !expected)
    goto done;
  memset(raw, 0x5a, bytes + 2 * guard);
  memset(expected, 0x5a, bytes + 2 * guard);
  _Float16 *slot = (_Float16 *)(raw + guard);
  uint32_t seed = 0x54324839u;
  for (uint32_t i = 0; i < rows * cols; ++i) {
    seed = 1664525u * seed + 1013904223u;
    uint16_t bits = seed >> 16;
    memcpy(source + i, &bits, sizeof(bits));
  }
  memcpy(slot, source, rows * cols * sizeof(*source));
  hmx_test_pack_reference_flags((_Float16 *)(expected + guard), source,
                                flags ? rows : cols, rows, cols, rt, ct, flags);
  iree_hexagon_hmx_pack_grid_in_place_f16(slot, rows, cols, flags);
  failures = hmx_test_compare_bytes("in-place grid pack", raw, expected,
                                    bytes + 2 * guard);
  // Unpack the scalar layout, so that a pack error cannot hide an unpack one.
  memcpy(slot, expected + guard, bytes);
  iree_hexagon_hmx_unpack_grid_in_place_f16(slot, rows, cols);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t c = 0; c < cols; ++c)
      memcpy(expected + guard + (r * cols + c) * sizeof(*source),
             source + (flags ? c * rows + r : r * cols + c), sizeof(*source));
  failures += hmx_test_compare_bytes("in-place grid unpack", raw, expected,
                                     guard + rows * cols * sizeof(*source));
  failures +=
      hmx_test_compare_bytes("in-place grid end guard", raw + guard + bytes,
                             expected + guard + bytes, guard);
done:
  free(expected);
  free(source);
  return failures;
}

int main(int argc, char **argv) {
  (void)argc;
  (void)argv;
  hmx_test_report_begin("hmx_pack_sim_test");

  hmx_test_resource_t resource;
  int rc = hmx_test_resource_acquire(&resource, HMX_TEST_VTCM_BYTES +
                                                    2 * HMX_TEST_TILE_BYTES);
  if (rc != 0) {
    hmx_test_report_message("resource acquisition failed: rc=%d\n", rc);
    return hmx_test_report_end(1);
  }

  int failures = run_in_place_cases(&resource);
  // Even and odd tile counts on each axis, with and without padding: they
  // permute differently in place.
  const uint32_t grid_shapes[][2] = {
      {32, 64},   {64, 32},   {64, 64},   {65, 97},  {31, 65}, {33, 31},
      {3, 127},   {257, 31},  {256, 256}, {1, 2047}, {32, 96}, {96, 96},
      {32, 128},  {128, 128}, {35, 37},   {65, 64},  {64, 65}, {97, 160},
      {160, 161}, {224, 288}, {2048, 32}, {33, 1024}};
  for (uint32_t i = 0; i < sizeof(grid_shapes) / sizeof(grid_shapes[0]); ++i)
    for (uint32_t flags = 0; flags <= IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED;
         ++flags)
      failures +=
          run_grid_case(&resource, grid_shapes[i][0], grid_shapes[i][1], flags);
  failures += run_transposed_overlap_cases(&resource);
  failures +=
      run_pack_case(&resource, "pack_full_32x32", 32u, 32u, 32u, 1u, 1u);
  failures +=
      run_pack_case(&resource, "pack_ragged_35x37", 35u, 37u, 41u, 3u, 3u);
  failures += run_transposed_pack_case(&resource, "pack_transposed_full_32x32",
                                       32u, 32u, 32u, 1u, 1u);
  failures += run_transposed_pack_case(
      &resource, "pack_transposed_ragged_35x37", 35u, 37u, 39u, 3u, 3u);

  const uint32_t kTransposed = IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED;
  // No valid rows or columns: every tile is padding.
  for (uint32_t flags = 0; flags <= kTransposed; ++flags) {
    failures += run_batch_pack_case(&resource, "pack_no_rows", 1u, 0u, 0u, 0u,
                                    40u, 64u, 2u, 2u, 0u, flags);
    failures += run_batch_pack_case(&resource, "pack_no_cols", 1u, 0u, 0u, 40u,
                                    0u, 64u, 2u, 2u, 0u, flags);
  }
  // Unaligned single sources: 2-, 6- and 34-byte offsets, full and ragged.
  failures += run_batch_pack_case(&resource, "pack_unaligned_2B_64x64", 1u, 1u,
                                  0u, 64u, 64u, 64u, 2u, 2u, 0u, 0u);
  failures += run_batch_pack_case(&resource, "pack_unaligned_6B_64x64", 1u, 3u,
                                  0u, 64u, 64u, 64u, 2u, 2u, 0u, 0u);
  failures += run_batch_pack_case(&resource, "pack_unaligned_34B_ragged_35x37",
                                  1u, 17u, 0u, 35u, 37u, 41u, 2u, 2u, 0u, 0u);
  // A ragged stride (33) with full tiles: formerly the scalar path.
  failures += run_batch_pack_case(&resource, "pack_ragged_stride_64x64_s33", 1u,
                                  0u, 0u, 64u, 33u, 33u, 2u, 2u, 0u, 0u);
  failures +=
      run_batch_pack_case(&resource, "pack_transposed_unaligned_6B", 1u, 3u, 0u,
                          64u, 64u, 67u, 2u, 2u, 0u, kTransposed);
  // Ragged batches sharing one buffer: batch stride 33*33+1 elements leaves
  // every batch but the first unaligned, as in ROO-2548.
  failures +=
      run_batch_pack_case(&resource, "pack_batch3_ragged_33x33", 3u, 0u,
                          33u * 33u + 1u, 33u, 33u, 33u, 2u, 2u, 1u, 0u);
  failures +=
      run_batch_pack_case(&resource, "pack_batch3_transposed", 3u, 1u,
                          65u * 33u, 33u, 65u, 33u, 2u, 3u, 0u, kTransposed);

  // Adjacent column tiles, alone and followed by an odd full tile or a tail,
  // with compact and padded rows. The second batch of each case starts one
  // element past the first one's alignment. Extents of zero leave a grid of
  // padding tiles.
  const struct {
    const char *name;
    uint32_t rows, cols, stride, row_tiles, col_tiles;
  } grids[] = {
      {"pack_pair_32x64", 32u, 64u, 64u, 1u, 2u},
      {"pack_pair_odd_tile_32x96", 32u, 96u, 96u, 1u, 3u},
      {"pack_pair_odd_tile_32x96_s128", 32u, 96u, 128u, 1u, 3u},
      {"pack_pair_tail_32x65", 32u, 65u, 65u, 1u, 3u},
      {"pack_pair_tail_32x65_s128", 32u, 65u, 128u, 1u, 3u},
      {"pack_pair_rows_33x64", 33u, 64u, 64u, 2u, 2u},
      {"pack_pair_rows_47x70", 47u, 70u, 71u, 2u, 3u},
      {"pack_pairs_32x128", 32u, 128u, 128u, 1u, 4u},
      {"pack_no_rows", 0u, 32u, 64u, 1u, 2u},
      {"pack_no_cols", 32u, 0u, 64u, 2u, 1u},
  };
  for (uint32_t i = 0; i < sizeof(grids) / sizeof(grids[0]); ++i) {
    for (uint32_t flags = 0; flags <= kTransposed; ++flags) {
      uint32_t source_rows = flags ? grids[i].cols : grids[i].rows;
      uint32_t stride = grids[i].stride;
      for (uint32_t offset = 0; offset <= 32u; offset += 32u)
        failures += run_batch_pack_case(
            &resource, grids[i].name, 2u, offset, source_rows * stride + 1u,
            grids[i].rows, grids[i].cols, stride, grids[i].row_tiles,
            grids[i].col_tiles, 1u, flags);
    }
  }

  rc = hmx_test_resource_release(&resource);
  if (rc != 0) {
    hmx_test_report_message("resource release failed: rc=%d\n", rc);
    ++failures;
  }
  return hmx_test_report_end(failures);
}
