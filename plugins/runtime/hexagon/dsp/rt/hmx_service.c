// Copyright 2026 RooflineAI GmbH
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/dsp/rt/worker_team.h"
#include "hexagon/dsp/ukernel/hmx/api.h"

#include <stdbool.h>
#include <string.h>

// Initialization is HVX-capable work on the worker; only programming HMX's
// bias state goes to the master. Every kernel uses this same identity scale,
// so once the master has loaded it, a later workgroup's products, posted
// after it saw that, read out through it.
static bool read_config_loaded;

static void load_read_config(void *config) {
  iree_hexagon_hmx_acc_load_read_f16(config);
  __atomic_store_n(&read_config_loaded, true, __ATOMIC_RELEASE);
}

void hexagon_runtime_hmx_forget_read_config(void) {
  __atomic_store_n(&read_config_loaded, false, __ATOMIC_RELEASE);
}

void hexagon_runtime_hmx_setup_read_f16(uint8_t *config) {
  if (__atomic_load_n(&read_config_loaded, __ATOMIC_ACQUIRE))
    return;
  memset(config, 0, 256);
  for (uint32_t c = 0; c < 32; ++c)
    config[c * 4 + 1] = 0x3c;
  hexagon_runtime_hmx_await(
      hexagon_runtime_hmx_post_config(load_read_config, config));
}

typedef struct {
  _Float16 *out;
  const _Float16 *const *lhs;
  const _Float16 *const *rhs;
  uint32_t pairs, m, n, k, lhs_stride, rhs_stride, out_stride, rhs_columns;
} grid_t;

static void multiply(void *argument) {
  const grid_t *grid = argument;
  iree_hexagon_hmx_matmul_pairs_grid_f16(
      grid->out, grid->lhs, grid->rhs, grid->pairs, grid->m, grid->n, grid->k,
      grid->lhs_stride, grid->rhs_stride, grid->out_stride, grid->rhs_columns);
}

void hexagon_runtime_hmx_matmul_pairs_grid_f16(
    _Float16 *out, const _Float16 *const *lhs, const _Float16 *const *rhs,
    uint32_t pairs, uint32_t m, uint32_t n, uint32_t k, uint32_t lhs_stride,
    uint32_t rhs_stride, uint32_t out_stride, uint32_t rhs_columns) {
  grid_t grid = {out, lhs,        rhs,        pairs,      m,          n,
                 k,   lhs_stride, rhs_stride, out_stride, rhs_columns};
  hexagon_runtime_hmx_await(hexagon_runtime_hmx_post(multiply, &grid));
}

typedef struct {
  _Float16 *out;
  const _Float16 *lhs, *rhs;
  uint32_t m, n, k, lhs_stride, rhs_stride, out_stride, rhs_columns;
} single_grid_t;
_Static_assert(sizeof(single_grid_t) <= HEXAGON_RT_HMX_ARGUMENT_BYTES,
               "grid descriptor must fit in the worker request");

static void multiply_single(void *argument) {
  const single_grid_t *grid = argument;
  iree_hexagon_hmx_matmul_grid_f16(
      grid->out, grid->lhs, grid->rhs, grid->m, grid->n, grid->k,
      grid->lhs_stride, grid->rhs_stride, grid->out_stride, grid->rhs_columns);
}

void *hexagon_runtime_hmx_matmul_grid_f16_start(
    _Float16 *out, const _Float16 *lhs, const _Float16 *rhs, uint32_t m,
    uint32_t n, uint32_t k, uint32_t lhs_stride, uint32_t rhs_stride,
    uint32_t out_stride, uint32_t rhs_columns) {
  single_grid_t grid = {out, lhs,        rhs,        m,          n,
                        k,   lhs_stride, rhs_stride, out_stride, rhs_columns};
  return hexagon_runtime_hmx_post_copy(multiply_single, &grid, sizeof(grid));
}

void hexagon_runtime_hmx_matmul_grid_f16(
    _Float16 *out, const _Float16 *lhs, const _Float16 *rhs, uint32_t m,
    uint32_t n, uint32_t k, uint32_t lhs_stride, uint32_t rhs_stride,
    uint32_t out_stride, uint32_t rhs_columns) {
  hexagon_runtime_hmx_await(hexagon_runtime_hmx_matmul_grid_f16_start(
      out, lhs, rhs, m, n, k, lhs_stride, rhs_stride, out_stride, rhs_columns));
}

typedef struct {
  uint16_t *out;
  const uint16_t *lhs;
  const uint8_t *rhs;
  const uint8_t *states;
  uint8_t *saved;
  uint32_t m, n, k, lhs_stride, out_stride, rhs_columns, rhs_depth, nibbles;
} fixed_grid_t;
_Static_assert(sizeof(fixed_grid_t) <= HEXAGON_RT_HMX_ARGUMENT_BYTES,
               "grid descriptor must fit in the worker request");

static void multiply_fixed(void *argument) {
  const fixed_grid_t *grid = argument;
  iree_hexagon_hmx_matmul_grid_a16(
      grid->out, grid->lhs, grid->rhs, grid->states, grid->m, grid->n, grid->k,
      grid->lhs_stride, grid->out_stride, grid->rhs_columns, grid->rhs_depth,
      grid->nibbles, grid->saved);
}

void *hexagon_runtime_hmx_matmul_grid_a16_start(
    uint16_t *out, const uint16_t *lhs, const uint8_t *rhs,
    const uint8_t *states, uint32_t m, uint32_t n, uint32_t k,
    uint32_t lhs_stride, uint32_t out_stride, uint32_t rhs_columns,
    uint32_t rhs_depth, uint32_t nibbles, uint8_t *saved) {
  fixed_grid_t grid = {out,         lhs,       rhs,    states,     saved,
                       m,           n,         k,      lhs_stride, out_stride,
                       rhs_columns, rhs_depth, nibbles};
  return hexagon_runtime_hmx_post_copy(multiply_fixed, &grid, sizeof(grid));
}

void hexagon_runtime_hmx_matmul_grid_a16(
    uint16_t *out, const uint16_t *lhs, const uint8_t *rhs,
    const uint8_t *states, uint32_t m, uint32_t n, uint32_t k,
    uint32_t lhs_stride, uint32_t out_stride, uint32_t rhs_columns,
    uint32_t rhs_depth, uint32_t nibbles, uint8_t *saved) {
  hexagon_runtime_hmx_await(hexagon_runtime_hmx_matmul_grid_a16_start(
      out, lhs, rhs, states, m, n, k, lhs_stride, out_stride, rhs_columns,
      rhs_depth, nibbles, saved));
}
