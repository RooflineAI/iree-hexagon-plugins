// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "test_support.h"

#include "hexagon/dsp/ukernel/hmx/api.h"

#include <stdint.h>
#include <string.h>

static _Float16 activation_value(uint32_t row, uint32_t col) {
  int32_t value = (int32_t)((row * 3u + col * 5u) % 9u) - 4;
  return (_Float16)value / (_Float16)2.0f;
}

// Use exactly representable f16 values and a sparse, non-identity weight. The
// off-diagonal term detects operand-order, tile-layout, and lane-mixing bugs
// that an identity-only matmul could hide.
static void initialize_matrices(_Float16 *activation, _Float16 *weight) {
  for (uint32_t row = 0; row < HMX_TEST_TILE; ++row) {
    for (uint32_t col = 0; col < HMX_TEST_TILE; ++col) {
      activation[row * HMX_TEST_TILE + col] = activation_value(row, col);
      weight[row * HMX_TEST_TILE + col] =
          row == col ? (_Float16)1.0f
                     : (col == (row + 1u) % HMX_TEST_TILE ? (_Float16)0.5f
                                                          : (_Float16)0.0f);
    }
  }
}

// The setup microkernel must initialize exactly the 256-byte bias block. The
// surrounding 0xa5 bytes act as a canary for an oversized write.
static void initialize_expected_config(uint8_t *expected, size_t size) {
  memset(expected, 0xa5, size);
  memset(expected, 0, 256u);
  for (uint32_t col = 0; col < HMX_TEST_TILE; ++col) {
    expected[col * 4u + 1u] = 0x3c;
  }
}

// End-to-end baseline: a clear accumulator followed by one MMA and one read
// must exactly match the independent scalar 32x32x32 matmul. Comparing the
// trailing canary also checks that acc_read writes exactly one packed tile.
static int run_single_mma(const _Float16 *packed_activation,
                          const _Float16 *packed_weight, _Float16 *output,
                          const _Float16 *expected) {
  memset(output, 0xa5, HMX_TEST_TILE_BYTES + HMX_TEST_CANARY_BYTES);
  iree_hexagon_hmx_acc_clear_f16();
  iree_hexagon_hmx_mma_f16(packed_activation, packed_weight);
  iree_hexagon_hmx_acc_read_f16(output);
  return hmx_test_compare_bytes("mma_single", output, expected,
                                HMX_TEST_TILE_BYTES + HMX_TEST_CANARY_BYTES);
}

// Accumulator persistence: two MMAs without an intervening clear must produce
// twice the scalar product, rather than overwriting the first MMA result.
static int run_accumulating_mma(const _Float16 *packed_activation,
                                const _Float16 *packed_weight, _Float16 *output,
                                const _Float16 *expected) {
  memset(output, 0xa5, HMX_TEST_TILE_BYTES + HMX_TEST_CANARY_BYTES);
  iree_hexagon_hmx_acc_clear_f16();
  iree_hexagon_hmx_mma_f16(packed_activation, packed_weight);
  iree_hexagon_hmx_mma_f16(packed_activation, packed_weight);
  iree_hexagon_hmx_acc_read_f16(output);
  return hmx_test_compare_bytes("mma_accumulates", output, expected,
                                HMX_TEST_TILE_BYTES + HMX_TEST_CANARY_BYTES);
}

// Accumulator isolation: clearing after a nonzero MMA must remove all prior
// state, so a subsequent read returns an all-zero packed tile.
static int run_clear_case(const _Float16 *packed_activation,
                          const _Float16 *packed_weight, _Float16 *output,
                          const _Float16 *expected) {
  memset(output, 0xa5, HMX_TEST_TILE_BYTES + HMX_TEST_CANARY_BYTES);
  iree_hexagon_hmx_acc_clear_f16();
  iree_hexagon_hmx_mma_f16(packed_activation, packed_weight);
  iree_hexagon_hmx_acc_clear_f16();
  iree_hexagon_hmx_acc_read_f16(output);
  return hmx_test_compare_bytes("acc_clear_removes_prior_state", output,
                                expected,
                                HMX_TEST_TILE_BYTES + HMX_TEST_CANARY_BYTES);
}

// A sum of two products on a 2x2 grid of output tiles, two tiles deep: each
// output tile must hold both pairs' products over all of K, read out once.
// The pairs differ, so a kernel that repeats one pair fails.
static int run_pairs_grid(hmx_test_resource_t *resource) {
  enum { kPairs = 2, kM = 2, kN = 2, kK = 2 };
  const uint32_t rows = kM * HMX_TEST_TILE, cols = kN * HMX_TEST_TILE,
                 depth = kK * HMX_TEST_TILE;
  _Float16 *lhs_logical =
      hmx_test_alloc(resource, (size_t)rows * depth * sizeof(_Float16), 2048u);
  _Float16 *rhs_logical =
      hmx_test_alloc(resource, (size_t)depth * cols * sizeof(_Float16), 2048u);
  _Float16 *sum =
      hmx_test_alloc(resource, (size_t)rows * cols * sizeof(_Float16), 2048u);
  size_t checked_size = kM * kN * HMX_TEST_TILE_BYTES + HMX_TEST_CANARY_BYTES;
  _Float16 *output = hmx_test_alloc(resource, checked_size, 2048u);
  _Float16 *expected = hmx_test_alloc(resource, checked_size, 2048u);
  float *reference =
      hmx_test_alloc(resource, (size_t)rows * cols * sizeof(float), 2048u);
  const _Float16 *lhs[kPairs], *rhs[kPairs];
  for (uint32_t p = 0; p < kPairs; ++p) {
    _Float16 *lhs_packed =
        hmx_test_alloc(resource, kM * kK * HMX_TEST_TILE_BYTES, 2048u);
    _Float16 *rhs_packed =
        hmx_test_alloc(resource, kK * kN * HMX_TEST_TILE_BYTES, 2048u);
    if (!lhs_logical || !rhs_logical || !sum || !output || !expected ||
        !reference || !lhs_packed || !rhs_packed) {
      hmx_test_report_message("pairs_grid: VTCM exhausted\n");
      return 1;
    }
    for (uint32_t row = 0; row < rows; ++row) {
      for (uint32_t k = 0; k < depth; ++k) {
        lhs_logical[row * depth + k] = activation_value(row + p, k);
      }
    }
    for (uint32_t k = 0; k < depth; ++k) {
      for (uint32_t col = 0; col < cols; ++col) {
        rhs_logical[k * cols + col] =
            col == (k + p) % cols
                ? (_Float16)1.0f
                : (col == (k * 3u + 1u) % cols ? (_Float16)0.5f
                                               : (_Float16)0.0f);
      }
    }
    for (uint32_t row = 0; row < rows; ++row) {
      for (uint32_t col = 0; col < cols; ++col) {
        float term = p == 0u ? 0.0f : reference[row * cols + col];
        for (uint32_t k = 0; k < depth; ++k) {
          term += (float)lhs_logical[row * depth + k] *
                  (float)rhs_logical[k * cols + col];
        }
        reference[row * cols + col] = term;
      }
    }
    hmx_test_pack_reference(lhs_packed, lhs_logical, depth, rows, depth, kM,
                            kK);
    hmx_test_pack_reference(rhs_packed, rhs_logical, cols, depth, cols, kK, kN);
    lhs[p] = lhs_packed;
    rhs[p] = rhs_packed;
  }
  // Each sum is of at most four multiples of a quarter: exact in f16.
  for (uint32_t i = 0; i < rows * cols; ++i) {
    sum[i] = (_Float16)reference[i];
  }
  memset(output, 0xa5, checked_size);
  memset(expected, 0xa5, checked_size);
  hmx_test_pack_reference(expected, sum, cols, rows, cols, kM, kN);
  iree_hexagon_hmx_matmul_pairs_grid_f16(
      output, lhs, rhs, kPairs, kM, kN, kK, kK * HMX_TEST_TILE_ELEMENTS,
      kN * HMX_TEST_TILE_ELEMENTS, kN * HMX_TEST_TILE_ELEMENTS,
      HMX_TEST_TILE_ELEMENTS);
  return hmx_test_compare_bytes("matmul_pairs_grid", output, expected,
                                checked_size);
}

int main(int argc, char **argv) {
  (void)argc;
  (void)argv;
  hmx_test_report_begin("hmx_accumulator_sim_test");

  hmx_test_resource_t resource;
  int rc = hmx_test_resource_acquire(&resource, HMX_TEST_VTCM_BYTES);
  if (rc != 0) {
    hmx_test_report_message("resource acquisition failed: rc=%d\n", rc);
    return hmx_test_report_end(1);
  }

  uint8_t *config = hmx_test_alloc(&resource, 2048u, 2048u);
  uint8_t *expected_config = hmx_test_alloc(&resource, 2048u, 2048u);
  _Float16 *activation = hmx_test_alloc(&resource, HMX_TEST_TILE_BYTES, 2048u);
  _Float16 *weight = hmx_test_alloc(&resource, HMX_TEST_TILE_BYTES, 2048u);
  _Float16 *packed_activation =
      hmx_test_alloc(&resource, HMX_TEST_TILE_BYTES, 2048u);
  _Float16 *packed_weight =
      hmx_test_alloc(&resource, HMX_TEST_TILE_BYTES, 2048u);
  _Float16 *output = hmx_test_alloc(
      &resource, HMX_TEST_TILE_BYTES + HMX_TEST_CANARY_BYTES, 2048u);
  _Float16 *logical_expected =
      hmx_test_alloc(&resource, HMX_TEST_TILE_BYTES, 2048u);
  _Float16 *expected = hmx_test_alloc(
      &resource, HMX_TEST_TILE_BYTES + HMX_TEST_CANARY_BYTES, 2048u);

  int failures = 0;
  if (!config || !expected_config || !activation || !weight ||
      !packed_activation || !packed_weight || !output || !logical_expected ||
      !expected) {
    hmx_test_report_message("VTCM exhausted\n");
    failures = 1;
  } else {
    memset(config, 0xa5, 2048u);
    initialize_expected_config(expected_config, 2048u);
    initialize_matrices(activation, weight);
    hmx_test_pack_reference(packed_activation, activation, HMX_TEST_TILE,
                            HMX_TEST_TILE, HMX_TEST_TILE, 1u, 1u);
    hmx_test_pack_reference(packed_weight, weight, HMX_TEST_TILE, HMX_TEST_TILE,
                            HMX_TEST_TILE, 1u, 1u);

    // Bias setup is tested independently from MMA state. Checking all 2048
    // bytes verifies both its contents and the untouched config canary.
    iree_hexagon_hmx_acc_setup_read_f16(config);
    failures += hmx_test_compare_bytes("acc_setup_read_f16_config", config,
                                       expected_config, 2048u);

    memset(expected, 0xa5, HMX_TEST_TILE_BYTES + HMX_TEST_CANARY_BYTES);
    hmx_test_matmul_reference(logical_expected, activation, weight, 1u);
    hmx_test_pack_reference(expected, logical_expected, HMX_TEST_TILE,
                            HMX_TEST_TILE, HMX_TEST_TILE, 1u, 1u);
    failures +=
        run_single_mma(packed_activation, packed_weight, output, expected);

    memset(expected, 0xa5, HMX_TEST_TILE_BYTES + HMX_TEST_CANARY_BYTES);
    hmx_test_matmul_reference(logical_expected, activation, weight, 2u);
    hmx_test_pack_reference(expected, logical_expected, HMX_TEST_TILE,
                            HMX_TEST_TILE, HMX_TEST_TILE, 1u, 1u);
    failures += run_accumulating_mma(packed_activation, packed_weight, output,
                                     expected);

    memset(logical_expected, 0, HMX_TEST_TILE_BYTES);
    memset(expected, 0xa5, HMX_TEST_TILE_BYTES + HMX_TEST_CANARY_BYTES);
    hmx_test_pack_reference(expected, logical_expected, HMX_TEST_TILE,
                            HMX_TEST_TILE, HMX_TEST_TILE, 1u, 1u);
    failures +=
        run_clear_case(packed_activation, packed_weight, output, expected);

    failures += run_pairs_grid(&resource);
  }

  rc = hmx_test_resource_release(&resource);
  if (rc != 0) {
    hmx_test_report_message("resource release failed: rc=%d\n", rc);
    ++failures;
  }
  return hmx_test_report_end(failures);
}
