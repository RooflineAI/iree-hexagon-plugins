// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Tests of the int8 kernels: the pack against a scalar reference, and the whole
// path (pack, multiply, read, unpack) against a scalar matmul.

#include "test_support.h"

#include "hexagon/dsp/ukernel/hmx/api.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define VTCM_BYTES (4u * 1024u * 1024u)
#define TRANSPOSED IREE_HEXAGON_HMX_PACK_SOURCE_TRANSPOSED
#define WEIGHT IREE_HEXAGON_HMX_PACK_S8_WEIGHT
#define ACT_TILE IREE_HEXAGON_HMX_S8_ACTIVATION_TILE_BYTES
#define WEI_TILE IREE_HEXAGON_HMX_S8_WEIGHT_TILE_BYTES
#define OUT_ELEMENTS IREE_HEXAGON_HMX_S32_READOUT_TILE_ELEMENTS

static uint32_t seed = 4242u;
static uint32_t next_random(void) {
  seed = seed * 1103515245u + 12345u;
  return (seed >> 16) & 0x7fffu;
}

// How the values of a matrix are chosen.
typedef enum { RANDOM, ALL_MAX, ALL_MIN } fill_t;

static int8_t next_value(fill_t fill) {
  if (fill != RANDOM)
    return fill == ALL_MAX ? 127 : -128;
  return (int8_t)((int32_t)(next_random() % 256u) - 128);
}

static uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

// One matrix element of a source that is stored transposed or not.
static int8_t source_at(const int8_t *source, uint32_t stride, uint32_t row,
                        uint32_t col, bool transposed) {
  return transposed ? source[col * stride + row] : source[row * stride + col];
}

// Packs `rows` x `cols` with one spare tile row and column, and checks every
// byte of the grid, the padding and the bytes after it.
static int run_pack(hmx_test_resource_t *resource, const char *name,
                    uint32_t rows, uint32_t cols, uint32_t offset,
                    uint32_t flags) {
  hmx_test_arena_reset(resource);
  const bool weight = flags & WEIGHT, transposed = flags & TRANSPOSED;
  const uint32_t tile_rows = weight ? 32u : 64u;
  const uint32_t tile_bytes = weight ? WEI_TILE : ACT_TILE;
  const uint32_t data_tiles = ceil_div(rows, tile_rows) + 1u;
  const uint32_t row_tiles = data_tiles + (weight ? 1u : 0u);
  const uint32_t col_tiles = ceil_div(cols, 32u) + 1u;
  const uint32_t stride = (transposed ? rows : cols) + 3u;
  const uint32_t source_bytes = (transposed ? cols : rows) * stride;
  const uint32_t grid_bytes = row_tiles * col_tiles * tile_bytes;

  int8_t *base = hmx_test_alloc(resource, source_bytes + offset, 128u);
  uint8_t *grid = hmx_test_alloc(resource, grid_bytes + 128u, 2048u);
  uint8_t *expected = hmx_test_alloc(resource, grid_bytes + 128u, 2048u);
  if (!base || !grid || !expected) {
    hmx_test_report_message("%s: VTCM exhausted\n", name);
    return 1;
  }
  int8_t *source = base + offset;
  for (uint32_t i = 0; i < source_bytes; ++i)
    source[i] = next_value(RANDOM);
  memset(grid, 0xa5, grid_bytes + 128u);
  memset(expected, 0xa5, grid_bytes + 128u);

  memset(expected, weight ? 0 : 0x80, row_tiles * col_tiles * tile_bytes);
  for (uint32_t col = 0; col < cols; ++col) {
    int32_t sum = 0;
    for (uint32_t row = 0; row < rows; ++row) {
      int8_t value = source_at(source, stride, row, col, transposed);
      sum += value;
      uint32_t tile = row / tile_rows * col_tiles + col / 32u;
      uint32_t r = row % tile_rows;
      expected[tile * tile_bytes + r / 4u * 128u + col % 32u * 4u + r % 4u] =
          (uint8_t)value ^ (weight ? 0u : 0x80u);
    }
    if (weight) {
      uint32_t *config =
          (uint32_t *)(expected +
                       (data_tiles * col_tiles + col / 32u) * tile_bytes);
      for (uint32_t plane = 0; plane < 4u; ++plane)
        config[64u * plane + 32u + col % 32u] = (uint32_t)(-128 * sum);
    }
  }
  if (weight) {
    static const uint32_t scales[4] = {0x6000u, 0x4000u, 0x2000u, 0x0400u};
    for (uint32_t tile = 0; tile < col_tiles; ++tile) {
      uint32_t *config =
          (uint32_t *)(expected + (data_tiles * col_tiles + tile) * tile_bytes);
      for (uint32_t i = 0; i < 128u; ++i)
        config[64u * (i / 32u) + i % 32u] = scales[i / 32u];
    }
  }
  iree_hexagon_hmx_pack_s8((int8_t *)grid, source, 1u, 0u, 0u, stride, rows,
                           cols, row_tiles, col_tiles, flags);
  return hmx_test_compare_bytes(name, grid, expected, grid_bytes + 128u);
}

typedef struct {
  const char *name;
  uint32_t batch, m, n, k;
  bool lhs_transposed, rhs_transposed, accumulate;
  fill_t lhs_fill, rhs_fill;
} matmul_case_t;

// C[b] = (accumulate ? C[b] : 0) + A[b] * B[b], as the compiler issues it.
static int run_matmul(hmx_test_resource_t *resource, const matmul_case_t *c) {
  hmx_test_arena_reset(resource);
  const uint32_t m_tiles = ceil_div(c->m, 64u), n_tiles = ceil_div(c->n, 32u);
  const uint32_t k_tiles = ceil_div(c->k, 32u);
  const uint32_t a_grid = m_tiles * k_tiles * ACT_TILE;
  // Whole 2048-byte blocks, so that every batch's grid is aligned.
  const uint32_t b_grid =
      ceil_div((k_tiles + 1u) * n_tiles * WEI_TILE, 2048u) * 2048u;
  const uint32_t dest_stride = c->n + 5u;
  const uint32_t dest_size = c->m * dest_stride;

  int8_t *a = malloc(c->batch * c->m * c->k);
  int8_t *b = malloc(c->batch * c->n * c->k);
  int32_t *expected = malloc(c->batch * dest_size * sizeof(int32_t));
  int8_t *packed_a = hmx_test_alloc(resource, c->batch * a_grid, 2048u);
  int8_t *packed_b = hmx_test_alloc(resource, c->batch * b_grid, 2048u);
  int32_t *readout = hmx_test_alloc(
      resource, c->batch * m_tiles * n_tiles * OUT_ELEMENTS * 4u, 2048u);
  int32_t *dest =
      hmx_test_alloc(resource, c->batch * dest_size * sizeof(int32_t), 128u);
  int failures = 0;
  if (!a || !b || !expected || !packed_a || !packed_b || !readout || !dest) {
    hmx_test_report_message("%s: out of memory\n", c->name);
    failures = 1;
  } else {
    for (uint32_t i = 0; i < c->batch * c->m * c->k; ++i)
      a[i] = next_value(c->lhs_fill);
    for (uint32_t i = 0; i < c->batch * c->n * c->k; ++i)
      b[i] = next_value(c->rhs_fill);
    for (uint32_t i = 0; i < c->batch * dest_size; ++i)
      dest[i] = expected[i] = (int32_t)(next_random() * 7919u) - 100000000;

    const uint32_t a_stride = c->lhs_transposed ? c->m : c->k;
    const uint32_t b_stride = c->rhs_transposed ? c->k : c->n;
    for (uint32_t t = 0; t < c->batch; ++t)
      for (uint32_t m = 0; m < c->m; ++m)
        for (uint32_t n = 0; n < c->n; ++n) {
          int32_t sum = 0;
          for (uint32_t k = 0; k < c->k; ++k)
            sum += (int32_t)source_at(a + t * c->m * c->k, a_stride, m, k,
                                      c->lhs_transposed) *
                   source_at(b + t * c->n * c->k, b_stride, k, n,
                             c->rhs_transposed);
          int32_t *out = expected + t * dest_size + m * dest_stride + n;
          *out = c->accumulate ? *out + sum : sum;
        }

    iree_hexagon_hmx_pack_s8(packed_a, a, c->batch, a_grid, c->m * c->k,
                             a_stride, c->m, c->k, m_tiles, k_tiles,
                             c->lhs_transposed ? TRANSPOSED : 0u);
    iree_hexagon_hmx_pack_s8(packed_b, b, c->batch, b_grid, c->n * c->k,
                             b_stride, c->k, c->n, k_tiles + 1u, n_tiles,
                             WEIGHT | (c->rhs_transposed ? TRANSPOSED : 0u));
    for (uint32_t t = 0; t < c->batch; ++t)
      for (uint32_t m = 0; m < m_tiles; ++m)
        for (uint32_t n = 0; n < n_tiles; ++n) {
          const int8_t *lhs = packed_a + t * a_grid + m * k_tiles * ACT_TILE;
          const int8_t *rhs = packed_b + t * b_grid + n * WEI_TILE;
          iree_hexagon_hmx_acc_clear_s8();
          for (uint32_t k = 0; k < k_tiles; ++k)
            iree_hexagon_hmx_mma_s8(lhs + k * ACT_TILE,
                                    rhs + k * n_tiles * WEI_TILE);
          iree_hexagon_hmx_acc_read_s32(
              readout + ((t * m_tiles + m) * n_tiles + n) * OUT_ELEMENTS,
              rhs + k_tiles * n_tiles * WEI_TILE);
        }
    iree_hexagon_hmx_unpack_s32_to_s32(
        dest, readout, c->batch, dest_size, m_tiles * n_tiles * OUT_ELEMENTS,
        dest_stride, c->m, c->n, m_tiles, n_tiles,
        c->accumulate ? IREE_HEXAGON_HMX_UNPACK_ACCUMULATE
                      : IREE_HEXAGON_HMX_UNPACK_OVERWRITE);
    // Covers the elements between rows too, which must not change.
    failures = hmx_test_compare_bytes(c->name, dest, expected,
                                      c->batch * dest_size * sizeof(int32_t));
  }
  free(a);
  free(b);
  free(expected);
  return failures;
}

int main(int argc, char **argv) {
  (void)argc;
  (void)argv;
  hmx_test_report_begin("hmx_int8_sim_test");
  hmx_test_resource_t resource;
  int rc = hmx_test_resource_acquire(&resource, VTCM_BYTES);
  if (rc != 0) {
    hmx_test_report_message("resource acquisition failed: rc=%d\n", rc);
    return hmx_test_report_end(1);
  }

  int failures = 0;
  static const uint32_t shapes[][3] = {// rows, cols, source offset
                                       {1, 1, 0},     {64, 32, 0},
                                       {5, 33, 1},    {63, 127, 77},
                                       {65, 129, 13}, {130, 200, 64}};
  for (uint32_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); ++i) {
    const uint32_t *s = shapes[i];
    failures += run_pack(&resource, "pack_act", s[0], s[1], s[2], 0u);
    failures += run_pack(&resource, "pack_act_transposed", s[0], s[1], s[2],
                         TRANSPOSED);
    failures += run_pack(&resource, "pack_weight", s[0], s[1], s[2], WEIGHT);
    failures += run_pack(&resource, "pack_weight_transposed", s[0], s[1], s[2],
                         WEIGHT | TRANSPOSED);
  }

  static const matmul_case_t cases[] = {
      {"one_tile", 1, 64, 32, 32, false, true, false, RANDOM, RANDOM},
      {"one_element", 1, 1, 1, 1, false, true, false, RANDOM, RANDOM},
      {"skinny_m", 1, 1, 96, 256, false, true, false, RANDOM, RANDOM},
      {"ragged", 1, 65, 33, 129, false, true, false, RANDOM, RANDOM},
      {"ragged_accumulate", 1, 67, 35, 31, false, true, true, RANDOM, RANDOM},
      {"rhs_not_transposed", 1, 66, 34, 100, false, false, false, RANDOM,
       RANDOM},
      {"lhs_transposed", 1, 70, 40, 50, true, true, false, RANDOM, RANDOM},
      {"batch", 3, 10, 40, 70, false, true, true, RANDOM, RANDOM},
      {"extremes_same_sign", 1, 2, 3, 12288, false, true, false, ALL_MAX,
       ALL_MAX},
      {"extremes_max_min", 1, 2, 3, 12288, false, true, false, ALL_MAX,
       ALL_MIN},
      {"extremes_min_min", 1, 2, 3, 12288, false, true, false, ALL_MIN,
       ALL_MIN},
      // The largest K the compiler lowers to HMX. These reach the largest
      // accumulators before the bias, 255 * 127 * K and -255 * 128 * K, just
      // below 2^30.
      {"max_k_max_max", 1, 2, 3, 32768, false, true, false, ALL_MAX, ALL_MAX},
      {"max_k_max_min", 1, 2, 3, 32768, false, true, false, ALL_MAX, ALL_MIN},
      {"max_k_min_min", 1, 2, 3, 32768, false, true, false, ALL_MIN, ALL_MIN},
      {"max_k_random", 1, 3, 2, 32768, false, true, false, RANDOM, RANDOM},
      {"deep_k_random", 1, 3, 2, 12288, false, true, false, RANDOM, RANDOM},
  };
  for (uint32_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
    failures += run_matmul(&resource, &cases[i]);

  rc = hmx_test_resource_release(&resource);
  if (rc != 0) {
    hmx_test_report_message("resource release failed: rc=%d\n", rc);
    ++failures;
  }
  return hmx_test_report_end(failures);
}
