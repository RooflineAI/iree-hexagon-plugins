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
// canary, must keep their fill pattern.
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
  size_t source_count = source_offset +
                        (size_t)(batch_count - 1u) * source_batch_stride +
                        (size_t)source_rows * stride;
  uint32_t grid_elements = row_tiles * col_tiles * HMX_TEST_TILE_ELEMENTS;
  uint32_t dest_batch_stride =
      grid_elements + gap_tiles * HMX_TEST_TILE_ELEMENTS;
  size_t dest_size = (size_t)batch_count * dest_batch_stride * sizeof(_Float16);
  size_t checked_size = dest_size + HMX_TEST_CANARY_BYTES;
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
  iree_hexagon_hmx_pack_f16(actual, buffer + source_offset, batch_count,
                            dest_batch_stride, source_batch_stride, stride,
                            rows, cols, row_tiles, col_tiles, flags);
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
  failures +=
      run_pack_case(&resource, "pack_full_32x32", 32u, 32u, 32u, 1u, 1u);
  failures +=
      run_pack_case(&resource, "pack_ragged_35x37", 35u, 37u, 41u, 3u, 3u);
  failures += run_transposed_pack_case(&resource, "pack_transposed_full_32x32",
                                       32u, 32u, 32u, 1u, 1u);
  failures += run_transposed_pack_case(
      &resource, "pack_transposed_ragged_35x37", 35u, 37u, 39u, 3u, 3u);

  const uint32_t kTransposed = IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED;
  const uint32_t kColumnMajor = IREE_HEXAGON_HMX_PACK_GRID_COLUMN_MAJOR;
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
  // N-major (column-major) grids, plain and transposed source.
  failures += run_batch_pack_case(&resource, "pack_column_major_96x64", 1u, 0u,
                                  0u, 96u, 64u, 64u, 3u, 2u, 0u, kColumnMajor);
  failures +=
      run_batch_pack_case(&resource, "pack_column_major_ragged_45x70", 1u, 5u,
                          0u, 45u, 70u, 71u, 2u, 3u, 0u, kColumnMajor);
  failures += run_batch_pack_case(
      &resource, "pack_transposed_column_major_64x96", 1u, 0u, 0u, 64u, 96u,
      64u, 2u, 3u, 0u, kTransposed | kColumnMajor);
  // Ragged batches sharing one buffer: batch stride 33*33+1 elements leaves
  // every batch but the first unaligned, as in ROO-2548.
  failures +=
      run_batch_pack_case(&resource, "pack_batch3_ragged_33x33", 3u, 0u,
                          33u * 33u + 1u, 33u, 33u, 33u, 2u, 2u, 1u, 0u);
  failures += run_batch_pack_case(
      &resource, "pack_batch3_transposed_column_major", 3u, 1u, 65u * 33u, 33u,
      65u, 33u, 2u, 3u, 0u, kTransposed | kColumnMajor);

  rc = hmx_test_resource_release(&resource);
  if (rc != 0) {
    hmx_test_report_message("resource release failed: rc=%d\n", rc);
    ++failures;
  }
  return hmx_test_report_end(failures);
}
