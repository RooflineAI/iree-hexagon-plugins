// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "test_support.h"

#include "hexagon/dsp/ukernel/hmx/api.h"

#include <stdint.h>
#include <string.h>

static _Float16 tile_value(uint32_t row, uint32_t col) {
  int32_t value = (int32_t)((row * 5u + col * 9u) % 17u) - 8;
  return (_Float16)value / (_Float16)2.0f;
}

static void initialize_packed_source(_Float16 *packed, _Float16 *logical,
                                     uint32_t rows, uint32_t cols,
                                     uint32_t stride, uint32_t row_tiles,
                                     uint32_t col_tiles) {
  memset(logical, 0, (size_t)rows * stride * sizeof(*logical));
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t col = 0; col < cols; ++col) {
      logical[row * stride + col] = tile_value(row, col);
    }
  }
  hmx_test_pack_reference(packed, logical, stride, rows, cols, row_tiles,
                          col_tiles);
}

static int run_unpack_f16_case(hmx_test_resource_t *resource,
                               const char *case_name, uint32_t rows,
                               uint32_t cols, uint32_t stride,
                               uint32_t row_tiles, uint32_t col_tiles) {
  hmx_test_arena_reset(resource);
  size_t packed_size = (size_t)row_tiles * col_tiles * HMX_TEST_TILE_BYTES;
  size_t checked_packed_size = packed_size + HMX_TEST_CANARY_BYTES;
  size_t destination_count = (size_t)rows * stride + 32u;
  _Float16 *packed = hmx_test_alloc(resource, checked_packed_size, 2048u);
  _Float16 *packed_expected =
      hmx_test_alloc(resource, checked_packed_size, 2048u);
  _Float16 *logical =
      hmx_test_alloc(resource, (size_t)rows * stride * sizeof(*logical), 2048u);
  _Float16 *actual =
      hmx_test_alloc(resource, destination_count * sizeof(*actual), 2048u);
  _Float16 *expected =
      hmx_test_alloc(resource, destination_count * sizeof(*expected), 2048u);
  if (!packed || !packed_expected || !logical || !actual || !expected) {
    hmx_test_report_message("%s: VTCM arena exhausted\n", case_name);
    return 1;
  }

  memset(packed, 0xa5, checked_packed_size);
  initialize_packed_source(packed, logical, rows, cols, stride, row_tiles,
                           col_tiles);
  memcpy(packed_expected, packed, checked_packed_size);
  // A nonzero initializer verifies destination-passing accumulation. Padding
  // columns and the trailing canary must retain the initializer unchanged.
  for (size_t i = 0; i < destination_count; ++i) {
    actual[i] = (_Float16)4.0f;
    expected[i] = (_Float16)4.0f;
  }
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t col = 0; col < cols; ++col) {
      expected[row * stride + col] += logical[row * stride + col];
    }
  }

  iree_hexagon_hmx_unpack_f16_to_f16(actual, packed, /*batch_count=*/1u, 0u, 0u,
                                     stride, rows, cols, row_tiles, col_tiles,
                                     IREE_HEXAGON_HMX_UNPACK_ACCUMULATE);
  int failures =
      hmx_test_compare_f16(case_name, actual, expected, destination_count);
  failures += hmx_test_compare_bytes(case_name, packed, packed_expected,
                                     checked_packed_size);
  return failures;
}

static int run_unpack_f32_case(hmx_test_resource_t *resource,
                               const char *case_name, uint32_t rows,
                               uint32_t cols, uint32_t stride,
                               uint32_t row_tiles, uint32_t col_tiles) {
  hmx_test_arena_reset(resource);
  size_t packed_size = (size_t)row_tiles * col_tiles * HMX_TEST_TILE_BYTES;
  size_t checked_packed_size = packed_size + HMX_TEST_CANARY_BYTES;
  size_t destination_count = (size_t)rows * stride + 32u;
  _Float16 *packed = hmx_test_alloc(resource, checked_packed_size, 2048u);
  _Float16 *packed_expected =
      hmx_test_alloc(resource, checked_packed_size, 2048u);
  _Float16 *logical =
      hmx_test_alloc(resource, (size_t)rows * stride * sizeof(*logical), 2048u);
  float *actual =
      hmx_test_alloc(resource, destination_count * sizeof(*actual), 2048u);
  float *expected =
      hmx_test_alloc(resource, destination_count * sizeof(*expected), 2048u);
  if (!packed || !packed_expected || !logical || !actual || !expected) {
    hmx_test_report_message("%s: VTCM arena exhausted\n", case_name);
    return 1;
  }

  memset(packed, 0xa5, checked_packed_size);
  initialize_packed_source(packed, logical, rows, cols, stride, row_tiles,
                           col_tiles);
  memcpy(packed_expected, packed, checked_packed_size);
  for (size_t i = 0; i < destination_count; ++i) {
    actual[i] = 16.0f;
    expected[i] = 16.0f;
  }
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t col = 0; col < cols; ++col) {
      expected[row * stride + col] += (float)logical[row * stride + col];
    }
  }

  iree_hexagon_hmx_unpack_f16_to_f32(actual, packed, /*batch_count=*/1u, 0u, 0u,
                                     stride, rows, cols, row_tiles, col_tiles,
                                     IREE_HEXAGON_HMX_UNPACK_ACCUMULATE);
  int failures =
      hmx_test_compare_f32(case_name, actual, expected, destination_count);
  failures += hmx_test_compare_bytes(case_name, packed, packed_expected,
                                     checked_packed_size);
  return failures;
}

// Unpacks `batch_count` read-out grids through the batch kernels into
// destinations at `dest_offset + b * dest_batch_stride` elements of a
// 2048-aligned buffer, in `mode`. The buffer is filled with `init` first.
// Accumulate expects init + read-out in the valid region, overwrite expects
// the read-out alone; everything else (padding columns, gaps between batches,
// the trailing canary) must keep `init`. Compared bit for bit, so a NaN
// initializer is checked too.
#define DEFINE_BATCH_UNPACK_CASE(SUFFIX, DEST_T, KERNEL)                       \
  static int run_batch_unpack_##SUFFIX##_case(                                 \
      hmx_test_resource_t *resource, const char *case_name,                    \
      uint32_t batch_count, uint32_t dest_offset, uint32_t dest_batch_stride,  \
      uint32_t rows, uint32_t cols, uint32_t stride, uint32_t row_tiles,       \
      uint32_t col_tiles, uint32_t mode, DEST_T init) {                        \
    hmx_test_arena_reset(resource);                                            \
    uint32_t grid_elements = row_tiles * col_tiles * HMX_TEST_TILE_ELEMENTS;   \
    size_t packed_size =                                                       \
        (size_t)batch_count * grid_elements * sizeof(_Float16);                \
    size_t checked_packed_size = packed_size + HMX_TEST_CANARY_BYTES;          \
    size_t dest_count = dest_offset +                                          \
                        (size_t)(batch_count - 1u) * dest_batch_stride +       \
                        (size_t)rows * stride + 64u;                           \
    _Float16 *packed = hmx_test_alloc(resource, checked_packed_size, 2048u);   \
    _Float16 *packed_expected =                                                \
        hmx_test_alloc(resource, checked_packed_size, 2048u);                  \
    _Float16 *logical = hmx_test_alloc(                                        \
        resource, (size_t)rows * stride * sizeof(_Float16), 2048u);            \
    DEST_T *actual =                                                           \
        hmx_test_alloc(resource, dest_count * sizeof(DEST_T), 2048u);          \
    DEST_T *expected =                                                         \
        hmx_test_alloc(resource, dest_count * sizeof(DEST_T), 2048u);          \
    if (!packed || !packed_expected || !logical || !actual || !expected) {     \
      hmx_test_report_message("%s: VTCM arena exhausted\n", case_name);        \
      return 1;                                                                \
    }                                                                          \
    memset(packed, 0xa5, checked_packed_size);                                 \
    for (size_t i = 0; i < dest_count; ++i) {                                  \
      actual[i] = init;                                                        \
      expected[i] = init;                                                      \
    }                                                                          \
    for (uint32_t batch = 0; batch < batch_count; ++batch) {                   \
      memset(logical, 0, (size_t)rows *stride * sizeof(_Float16));             \
      for (uint32_t row = 0; row < rows; ++row) {                              \
        for (uint32_t col = 0; col < cols; ++col) {                            \
          logical[row * stride + col] =                                        \
              tile_value(row + batch, col + 2u * batch);                       \
        }                                                                      \
      }                                                                        \
      hmx_test_pack_reference(packed + (size_t)batch * grid_elements, logical, \
                              stride, rows, cols, row_tiles, col_tiles);       \
      DEST_T *e = expected + dest_offset + (size_t)batch * dest_batch_stride;  \
      for (uint32_t row = 0; row < rows; ++row) {                              \
        for (uint32_t col = 0; col < cols; ++col) {                            \
          DEST_T value = (DEST_T)logical[row * stride + col];                  \
          e[row * stride + col] =                                              \
              mode == IREE_HEXAGON_HMX_UNPACK_ACCUMULATE                       \
                  ? (DEST_T)(e[row * stride + col] + value)                    \
                  : value;                                                     \
        }                                                                      \
      }                                                                        \
    }                                                                          \
    memcpy(packed_expected, packed, checked_packed_size);                      \
    KERNEL(actual + dest_offset, packed, batch_count, dest_batch_stride,       \
           grid_elements, stride, rows, cols, row_tiles, col_tiles, mode);     \
    int failures = hmx_test_compare_bytes(case_name, actual, expected,         \
                                          dest_count * sizeof(DEST_T));        \
    failures += hmx_test_compare_bytes(case_name, packed, packed_expected,     \
                                       checked_packed_size);                   \
    return failures;                                                           \
  }

DEFINE_BATCH_UNPACK_CASE(f16, _Float16, iree_hexagon_hmx_unpack_f16_to_f16)
DEFINE_BATCH_UNPACK_CASE(f32, float, iree_hexagon_hmx_unpack_f16_to_f32)

int main(int argc, char **argv) {
  (void)argc;
  (void)argv;
  hmx_test_report_begin("hmx_unpack_sim_test");

  hmx_test_resource_t resource;
  int rc = hmx_test_resource_acquire(&resource, HMX_TEST_VTCM_BYTES);
  if (rc != 0) {
    hmx_test_report_message("resource acquisition failed: rc=%d\n", rc);
    return hmx_test_report_end(1);
  }

  int failures = 0;
  failures += run_unpack_f16_case(&resource, "unpack_f16_add_full_32x32", 32u,
                                  32u, 32u, 1u, 1u);
  failures += run_unpack_f16_case(&resource, "unpack_f16_add_ragged_35x37", 35u,
                                  37u, 41u, 3u, 3u);
  failures += run_unpack_f32_case(&resource, "unpack_f32_full_32x32", 32u, 32u,
                                  32u, 1u, 1u);
  failures += run_unpack_f32_case(&resource, "unpack_f32_ragged_35x37", 35u,
                                  37u, 41u, 3u, 3u);

  const uint32_t kAcc = IREE_HEXAGON_HMX_UNPACK_ACCUMULATE;
  const uint32_t kOver = IREE_HEXAGON_HMX_UNPACK_OVERWRITE;
  // A NaN initializer: overwrite must not read the destination, and every
  // element it must not write stays NaN (compared bit for bit for f16).
  const _Float16 kNanF16 = (_Float16)__builtin_nanf("");
  const float kNanF32 = __builtin_nanf("");
  // Each mode, aligned destination.
  failures +=
      run_batch_unpack_f16_case(&resource, "unpack_f16_overwrite_64x64", 1u, 0u,
                                0u, 64u, 64u, 64u, 2u, 2u, kOver, kNanF16);
  failures +=
      run_batch_unpack_f32_case(&resource, "unpack_f32_overwrite_64x64", 1u, 0u,
                                0u, 64u, 64u, 64u, 2u, 2u, kOver, kNanF32);
  failures += run_batch_unpack_f16_case(
      &resource, "unpack_f16_accumulate_64x64", 1u, 0u, 0u, 64u, 64u, 64u, 2u,
      2u, kAcc, (_Float16)1.5f);
  // Unaligned destinations: 2-, 6- and 34-byte (f16), 4- and 12-byte (f32).
  failures += run_batch_unpack_f16_case(
      &resource, "unpack_f16_accumulate_unaligned_2B", 1u, 1u, 0u, 64u, 64u,
      64u, 2u, 2u, kAcc, (_Float16)1.5f);
  failures += run_batch_unpack_f16_case(
      &resource, "unpack_f16_overwrite_unaligned_6B_ragged", 1u, 3u, 0u, 35u,
      37u, 41u, 2u, 2u, kOver, kNanF16);
  failures += run_batch_unpack_f16_case(
      &resource, "unpack_f16_accumulate_unaligned_34B_s33", 1u, 17u, 0u, 64u,
      33u, 33u, 2u, 2u, kAcc, (_Float16)-2.0f);
  failures +=
      run_batch_unpack_f32_case(&resource, "unpack_f32_accumulate_unaligned_4B",
                                1u, 1u, 0u, 64u, 64u, 64u, 2u, 2u, kAcc, 16.0f);
  failures += run_batch_unpack_f32_case(
      &resource, "unpack_f32_overwrite_unaligned_12B_ragged", 1u, 3u, 0u, 35u,
      37u, 41u, 2u, 2u, kOver, kNanF32);
  // Ragged batches sharing one buffer (batch stride 33*33+1): every batch but
  // the first is unaligned, as in ROO-2548.
  failures += run_batch_unpack_f32_case(
      &resource, "unpack_f32_batch3_accumulate_33x33", 3u, 0u, 33u * 33u + 1u,
      33u, 33u, 33u, 2u, 2u, kAcc, 16.0f);
  failures += run_batch_unpack_f32_case(
      &resource, "unpack_f32_batch3_overwrite_33x33", 3u, 0u, 33u * 33u + 1u,
      33u, 33u, 33u, 2u, 2u, kOver, kNanF32);
  failures += run_batch_unpack_f16_case(
      &resource, "unpack_f16_batch3_overwrite_33x65", 3u, 1u, 33u * 65u + 3u,
      33u, 65u, 65u, 2u, 3u, kOver, kNanF16);
  failures += run_batch_unpack_f16_case(
      &resource, "unpack_f16_batch3_accumulate_33x65", 3u, 1u, 33u * 65u + 3u,
      33u, 65u, 65u, 2u, 3u, kAcc, (_Float16)0.25f);

  // Adjacent column tiles, alone and followed by an odd full tile or a tail,
  // with compact and padded rows, in both element types and modes. The second
  // batch of each case starts one element past the first one's alignment.
  // Extents of zero leave a grid of padding tiles, which unpack skips.
  const struct {
    const char *name;
    uint32_t rows, cols, stride, row_tiles, col_tiles;
  } grids[] = {
      {"unpack_pair_32x64", 32u, 64u, 64u, 1u, 2u},
      {"unpack_pair_odd_tile_32x96", 32u, 96u, 96u, 1u, 3u},
      {"unpack_pair_odd_tile_32x96_s128", 32u, 96u, 128u, 1u, 3u},
      {"unpack_pair_tail_32x65", 32u, 65u, 65u, 1u, 3u},
      {"unpack_pair_tail_32x65_s128", 32u, 65u, 128u, 1u, 3u},
      {"unpack_pair_rows_33x64", 33u, 64u, 64u, 2u, 2u},
      {"unpack_pair_rows_47x70", 47u, 70u, 71u, 2u, 3u},
      {"unpack_no_rows", 0u, 32u, 64u, 1u, 2u},
      {"unpack_no_cols", 32u, 0u, 64u, 2u, 1u},
  };
  for (uint32_t i = 0; i < sizeof(grids) / sizeof(grids[0]); ++i) {
    uint32_t batch_stride = grids[i].rows * grids[i].stride + 1u;
    for (uint32_t offset = 0; offset <= 32u; offset += 32u) {
      for (uint32_t mode = kAcc; mode <= kOver; ++mode) {
        failures += run_batch_unpack_f16_case(
            &resource, grids[i].name, 2u, offset, batch_stride, grids[i].rows,
            grids[i].cols, grids[i].stride, grids[i].row_tiles,
            grids[i].col_tiles, mode, mode == kOver ? kNanF16 : (_Float16)1.5f);
        failures += run_batch_unpack_f32_case(
            &resource, grids[i].name, 2u, offset, batch_stride, grids[i].rows,
            grids[i].cols, grids[i].stride, grids[i].row_tiles,
            grids[i].col_tiles, mode, mode == kOver ? kNanF32 : 16.0f);
      }
    }
  }

  rc = hmx_test_resource_release(&resource);
  if (rc != 0) {
    hmx_test_report_message("resource release failed: rc=%d\n", rc);
    ++failures;
  }
  return hmx_test_report_end(failures);
}
