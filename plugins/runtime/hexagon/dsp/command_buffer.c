// Copyright 2025 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "AEEStdErr.h"
#include "HAP_farf.h"
#include "HAP_mem.h"
#include "HAP_perf.h"
#include "hexagon/arm_dsp/bindings.h"
#include "hexagon/arm_dsp/cmd_buf.h"
#include "hexagon/arm_dsp/profiler.h"
#include "hexagon/dsp/align.h"
#include "hexagon/dsp/device.h"
#include "hexagon/dsp/executable.h"
#include "hexagon/dsp/pmu/hexagon_pmu.h"
#include "hexagon/dsp/power_mode.h"
#include "hexagon/dsp/residency.h"
#include "hexagon/dsp/rt/executable_library.h"
#include "hexagon/dsp/rt/profiler.h"
#include "hexagon/dsp/slow_paths.h"
#include "hexagon/dsp/rt/vtcm_partition.h"
#include "hexagon_dsp.h"
#include "qurt.h"

// UserDMA runtime imports: address space 0 is DDR, a status of 0 success.
extern uint32_t hexagon_runtime_dma_start(void *src, int src_space, void *dst,
                                          int dst_space, uint32_t length,
                                          bool bypass_src, bool bypass_dst,
                                          int *status);
extern void hexagon_runtime_dma_wait(uint32_t token);

/// Bytes from which the master copies by DMA, DDR to DDR through the cache,
/// which keeps it coherent with what dispatches wrote and will read. The
/// master holds no HVX context beside the team's, and its memcpy moves 1.9
/// GB/s, cold: the 0.5 MB of keys pi0.5's action expert concatenates took
/// 425 us a layer and step, and take 8 by DMA (61 GB/s).
#define HEXA_CMD_BUF_DMA_COPY_BYTES 4096u
/// The most bytes of a transfer, whose descriptor counts them in 24 bits.
#define HEXA_CMD_BUF_DMA_MAX_BYTES (8u << 20)

/// memcpy of ranges that don't overlap, by DMA from
/// HEXA_CMD_BUF_DMA_COPY_BYTES on.
static void hexa_cmd_buf_copy_bytes(uint8_t *dest, const uint8_t *src,
                                    uint64_t length) {
  while (length >= HEXA_CMD_BUF_DMA_COPY_BYTES) {
    uint32_t bytes = length < HEXA_CMD_BUF_DMA_MAX_BYTES
                         ? (uint32_t)length
                         : HEXA_CMD_BUF_DMA_MAX_BYTES;
    int status = 0;
    uint32_t token = hexagon_runtime_dma_start((void *)src, 0, dest, 0, bytes,
                                               false, false, &status);
    if (status != 0) {
      // No transfer started: memcpy moves the rest.
      break;
    }
    hexagon_runtime_dma_wait(token);
    dest += bytes;
    src += bytes;
    length -= bytes;
  }
  memcpy(dest, src, length);
}

/// data about a command buffer
typedef struct hexagon_dsp_command_buffer_s {
  /// handle of owning RPC session
  remote_handle64 rpc_handle;
  uint8_t *cmd_buf_data; ///< contains hexagon_rt_arm_dsp_cmd_buf
  size_t cmd_buf_size;
  /// deduplicated direct buffer references (fd != -1) used by any command,
  /// needed for cache maintenance at command buffer level
  hexagon_rt_arm_dsp_binding_t *direct_bufs;
  uint32_t num_direct_bufs;
  /// deduplicated direct references to constants that dispatches only read:
  /// mapped for each execution, but given no cache maintenance
  hexagon_rt_arm_dsp_binding_t *const_bufs;
  uint32_t num_const_bufs;
  /// the allocations of constants the dispatches read, in command order and
  /// each once a dispatch, and the index of the command reading each: what an
  /// execution that pages its constants acquires
  int *const_reads;
  uint32_t *const_read_cmds;
  uint32_t num_const_reads;
  /// true once this command buffer is known to exceed the residency budget
  /// so subsequent executions skip the non-paged attempt (avoiding futile
  /// HAP_mmap2/munmap2 thrashing and preserving the Belady cache across calls)
  bool pages_constants;
  /// Cooperative PM-QoS yield state across RPC slices so a single execution
  /// never outlives FastRPC's 100 ms RPC_PM_QOS window.
  bool resume_active;
  uint32_t resume_next_idx;
  uint32_t resume_num_entries;
  const uint8_t *resume_next_data;
  int resume_next_size;
  void *resume_mappings;
  uint32_t resume_num_mappings;
} hexagon_dsp_command_buffer_t;

#define HEXAGON_DSP_YIELD_STATUS 0x7FFF0001
// 70 ms in 19.2 MHz QTimer ticks (comfortably under FastRPC's 100 ms PM-QoS window).
#define HEXAGON_DSP_PM_QOS_SLICE_TICKS (70ULL * 19200ULL)

/**
 * Macro to read type T from a buffer with serialized data (pointer P, size S).
 * Provides pointer to deserialized value as V.
 * Returns with error from calling function if size is too small.
 */
#define PEEK_SERIALIZED(P, S, T, V)                                            \
  if (S < sizeof(T)) {                                                         \
    return AEE_EINCOMPLETEITEM;                                                \
  }                                                                            \
  const T *V = (const T *)P;

/**
 * Macro to read type T from a buffer with serialized data (pointer P, size S).
 * Provides pointer to deserialized value as V.
 * Advances pointer P, reduces size S.
 * Returns with error from calling function if size is too small.
 */
#define READ_SERIALIZED(P, S, T, V)                                            \
  PEEK_SERIALIZED(P, S, T, V)                                                  \
  P += sizeof(T);                                                              \
  S -= sizeof(T);

/**
 * Macro to read type T from a buffer with serialized data (pointer P, size S).
 * Provides pointer to deserialized value as V (mutable).
 * Advances pointer P, reduces size S.
 * Returns with error from calling function if size is too small.
 */
#define READ_SERIALIZED_MUT(P, S, T, V)                                        \
  if (S < sizeof(T)) {                                                         \
    return AEE_EINCOMPLETEITEM;                                                \
  }                                                                            \
  T *V = (T *)P;                                                               \
  P += sizeof(T);                                                              \
  S -= sizeof(T);

/**
 * @brief Record a direct buffer reference (fd != -1) in bufs, merging it with
 *        overlapping or adjacent ranges of the same fd. On bufs == NULL: only
 *        counts (upper bound).
 * @param[in] ref buffer reference to record, ignored if indirect (fd == -1)
 * @param[in,out] bufs array to append to, NULL to only count
 * @param[in,out] num_bufs number of entries in bufs (or counted so far)
 */
static void hexa_cmd_buf_add_direct_buf(const hexagon_rt_arm_dsp_buf_ref_t *ref,
                                        hexagon_rt_arm_dsp_binding_t *bufs,
                                        uint32_t *num_bufs) {
  if (ref->fd == -1) {
    return; // indirect, covered by binding table
  }
  if (bufs) {
    // merge with all overlapping or adjacent ranges of the same fd
    uint64_t begin = ref->offset;
    uint64_t end = ref->offset + ref->length;
    uint32_t idx = 0;
    while (idx < *num_bufs) {
      uint64_t idx_begin = bufs[idx].offset;
      uint64_t idx_end = bufs[idx].offset + bufs[idx].length;
      if (bufs[idx].fd != ref->fd || idx_begin > end || begin > idx_end) {
        ++idx;
        continue;
      }
      // absorb entry into the new range and remove
      // re-check idx as it now holds a different entry
      begin = idx_begin < begin ? idx_begin : begin;
      end = idx_end > end ? idx_end : end;
      // remove, by moving the last entry in its place
      // no-op if only one entry
      --*num_bufs;
      bufs[idx] = bufs[*num_bufs];
    }
    bufs[*num_bufs].fd = ref->fd;
    bufs[*num_bufs].offset = begin;
    bufs[*num_bufs].length = end - begin;
    bufs[*num_bufs].alloc_size = ref->alloc_size;
  }
  ++*num_bufs;
}

/**
 * @brief Walk command buffer and collect its direct buffer references: those
 *        to constants that their dispatch only reads, or all others.
 * @param[in] cmd_buf_data pointer to serialized command buffer data
 * @param[in] cmd_buf_size size of serialized command buffer data
 * @param[in] read_only_constants which references to collect
 * @param[out] bufs array to store merged direct buffer references in,
 *                  NULL to only count (without merging)
 * @param[out] num_bufs number of entries (to be) stored in bufs
 * @param[out] reads the allocations of constants each dispatch reads, once a
 *                   dispatch, NULL to only count
 * @param[out] read_cmds the index of the command of each of reads
 * @param[out] num_reads number of entries (to be) stored in reads, NULL to
 *                       collect no reads
 * @retval AEE_SUCCESS for success
 */
static int hexa_cmd_buf_collect_direct_bufs(
    const uint8_t *cmd_buf_data, int cmd_buf_size, bool read_only_constants,
    hexagon_rt_arm_dsp_binding_t *bufs, uint32_t *num_bufs, int *reads,
    uint32_t *read_cmds, uint32_t *num_reads) {
  *num_bufs = 0;
  if (num_reads) {
    *num_reads = 0;
  }
  READ_SERIALIZED(cmd_buf_data, cmd_buf_size, hexagon_rt_arm_dsp_cmd_buf_t,
                  cmd_buf)
  for (uint32_t idx_entry = 0; idx_entry < cmd_buf->num_entries; ++idx_entry) {
    PEEK_SERIALIZED(cmd_buf_data, cmd_buf_size, hexagon_rt_arm_dsp_cmd_base_t,
                    cmd_base)
    switch ((hexagon_rt_arm_dsp_cmd_type_enum_t)cmd_base->cmd_type) {

    case HEXAGON_RT_ARM_DSP_CMD_DISPATCH: {
      READ_SERIALIZED(cmd_buf_data, cmd_buf_size,
                      hexagon_rt_arm_dsp_cmd_dispatch_t, cmd_dispatch)
      for (uint16_t c = 0; c < cmd_dispatch->constant_count; ++c) {
        READ_SERIALIZED(cmd_buf_data, cmd_buf_size, hexagon_rt_arm_dsp_con_t,
                        con)
        (void)con;
      }
      // An immutable buffer the dispatch only reads is a constant.
      const hexagon_executable_dispatch_attrs_t *attrs =
          cmd_dispatch->function_handle ? hexagon_dsp_function_get_attrs(
                                              (const hexagon_dsp_function_t *)
                                                  cmd_dispatch->function_handle)
                                        : NULL;
      uint64_t read_only = attrs ? attrs->read_only_bindings : 0;
      // The allocations of the dispatch's constants, each read once (a
      // dispatch binds at most 64, which the read-only mask covers).
      int const_fds[64];
      uint32_t num_const_fds = 0;
      for (uint32_t b = 0; b < cmd_dispatch->num_bindings; ++b) {
        READ_SERIALIZED(cmd_buf_data, cmd_buf_size,
                        hexagon_rt_arm_dsp_buf_ref_t, buf_ref)
        bool constant =
            (buf_ref->flags & HEXAGON_RT_ARM_DSP_BUF_REF_FLAG_IMMUTABLE) != 0 &&
            b < 64 && ((read_only >> b) & 1) != 0;
        if (constant == read_only_constants) {
          hexa_cmd_buf_add_direct_buf(buf_ref, bufs, num_bufs);
        }
        if (constant && num_reads && buf_ref->fd != -1) {
          uint32_t idx = 0;
          while (idx < num_const_fds && const_fds[idx] != buf_ref->fd) {
            ++idx;
          }
          if (idx == num_const_fds) {
            const_fds[num_const_fds++] = buf_ref->fd;
            if (reads) {
              reads[*num_reads] = buf_ref->fd;
              read_cmds[*num_reads] = idx_entry;
            }
            ++*num_reads;
          }
        }
      }
      break;
    }

    case HEXAGON_RT_ARM_DSP_CMD_BARRIER: {
      READ_SERIALIZED(cmd_buf_data, cmd_buf_size,
                      hexagon_rt_arm_dsp_cmd_barrier_t, cmd_barrier)
      (void)cmd_barrier;
      break;
    }

    case HEXAGON_RT_ARM_DSP_CMD_COPY: {
      READ_SERIALIZED(cmd_buf_data, cmd_buf_size, hexagon_rt_arm_dsp_cmd_copy_t,
                      cmd_copy)
      if (!read_only_constants) {
        hexa_cmd_buf_add_direct_buf(&cmd_copy->src, bufs, num_bufs);
        hexa_cmd_buf_add_direct_buf(&cmd_copy->trgt, bufs, num_bufs);
      }
      break;
    }

    case HEXAGON_RT_ARM_DSP_CMD_FILL: {
      READ_SERIALIZED(cmd_buf_data, cmd_buf_size, hexagon_rt_arm_dsp_cmd_fill_t,
                      cmd_fill)
      if (!read_only_constants) {
        hexa_cmd_buf_add_direct_buf(&cmd_fill->trgt, bufs, num_bufs);
      }
      break;
    }

    default:
      FARF(
          RUNTIME_HIGH,
          "HEXAGON-RUNTIME-ERROR: unknown/invalid command in command buffer\n");
      return AEE_EBADITEM;
    }
  }
  return AEE_SUCCESS;
}

/**
 * @brief Report buffers that do not fit into the residency budget even with
 *        nothing else in use.
 * @return AEE_ENOMEMORY - AEE_EWOULDBLOCK must not reach the host, which
 *         would retry the execution forever
 */
static int hexa_cmd_buf_residency_exceeded(const char *what) {
  FARF(ERROR,
       "HEXAGON-RUNTIME-ERROR: the buffers of a %s do not fit into the DSP "
       "residency budget",
       what);
  return AEE_ENOMEMORY;
}

/**
 * @brief Allocate and fill the merged direct buffer references of a command
 *        buffer: those to constants that dispatches only read, or all others.
 *        The first pass counts (upper bound), the second fills and
 *        deduplicates. With out_num_reads, also the constants each dispatch
 *        reads, as hexa_cmd_buf_collect_direct_bufs.
 * @param[out] out_bufs allocated array, NULL when there are none
 * @param[out] out_num_bufs number of entries in out_bufs
 * @retval AEE_SUCCESS for success
 */
static int hexa_cmd_buf_collect(const uint8_t *cmd_buf_data, int cmd_buf_size,
                                bool read_only_constants,
                                hexagon_rt_arm_dsp_binding_t **out_bufs,
                                uint32_t *out_num_bufs, int **out_reads,
                                uint32_t **out_read_cmds,
                                uint32_t *out_num_reads) {
  uint32_t max_bufs = 0;
  int err = hexa_cmd_buf_collect_direct_bufs(
      cmd_buf_data, cmd_buf_size, read_only_constants, NULL, &max_bufs, NULL,
      NULL, out_num_reads);
  if (err != AEE_SUCCESS || max_bufs == 0) {
    return err;
  }
  err = HAP_malloc(max_bufs * sizeof(hexagon_rt_arm_dsp_binding_t),
                   (void **)out_bufs);
  if (err == AEE_SUCCESS && !*out_bufs) {
    err = AEE_ENOMEMORY;
  }
  if (err == AEE_SUCCESS && out_num_reads && *out_num_reads > 0) {
    err = HAP_malloc(*out_num_reads * sizeof(int), (void **)out_reads);
    if (err == AEE_SUCCESS) {
      err = HAP_malloc(*out_num_reads * sizeof(uint32_t),
                       (void **)out_read_cmds);
    }
    if (err == AEE_SUCCESS && (!*out_reads || !*out_read_cmds)) {
      err = AEE_ENOMEMORY;
    }
  }
  if (err != AEE_SUCCESS) {
    return err;
  }
  return hexa_cmd_buf_collect_direct_bufs(
      cmd_buf_data, cmd_buf_size, read_only_constants, *out_bufs, out_num_bufs,
      out_reads ? *out_reads : NULL, out_read_cmds ? *out_read_cmds : NULL,
      out_num_reads);
}

/// An RPCmem file descriptor an execution uses: held for the whole execution
/// at dsp_vaddr, or, if paged, a constant each dispatch that reads it holds
/// while it runs.
typedef struct hexa_cmd_buf_mapping_s {
  int fd;
  uint8_t *dsp_vaddr;
  uint64_t alloc_size;
  bool paged;
} hexa_cmd_buf_mapping_t;

/// The buffers one execution of a command buffer uses: its binding table, and
/// every file descriptor it refers to, each acquired from the session's
/// residency cache once for the execution, but for paged constants. Only the
/// master changes it, before any dispatch runs.
typedef struct hexa_cmd_buf_bufs_s {
  const hexagon_rt_arm_dsp_binding_t *bind_tab;
  uint32_t bind_tab_num_ent;
  hexagon_dsp_residency_t *residency;
  hexa_cmd_buf_mapping_t *mappings;
  uint32_t num_mappings;
  /// the command buffer's constant reads, the order paged constants are
  /// acquired in
  const int *const_reads;
  const uint32_t *const_read_cmds;
  uint32_t num_const_reads;
} hexa_cmd_buf_bufs_t;

/// The mapping of a file descriptor the execution uses, or NULL.
static const hexa_cmd_buf_mapping_t *
hexa_cmd_buf_lookup(const hexa_cmd_buf_bufs_t *bufs, int fd) {
  for (uint32_t idx = 0; idx < bufs->num_mappings; ++idx) {
    if (bufs->mappings[idx].fd == fd) {
      return &bufs->mappings[idx];
    }
  }
  return NULL;
}

/// Acquire each file descriptor in entries that isn't acquired yet, for the
/// execution, or with page, leave it to each dispatch that reads it;
/// mappings must have room for all entries. The residency cache keeps them
/// mapped across executions.
/// @retval AEE_EWOULDBLOCK if an entry does not fit next to those held
static int hexa_cmd_buf_map_all(hexa_cmd_buf_bufs_t *bufs,
                                const hexagon_rt_arm_dsp_binding_t *entries,
                                uint32_t num_entries, bool page) {
  for (uint32_t idx = 0; idx < num_entries; ++idx) {
    int fd = entries[idx].fd;
    if (fd == -1 || hexa_cmd_buf_lookup(bufs, fd)) {
      continue;
    }
    hexa_cmd_buf_mapping_t *mapping = &bufs->mappings[bufs->num_mappings];
    *mapping = (hexa_cmd_buf_mapping_t){
        .fd = fd,
        .alloc_size = entries[idx].alloc_size,
        .paged = page,
    };
    if (!page) {
      int err = hexagon_dsp_residency_acquire(
          bufs->residency, fd, mapping->alloc_size, NULL, &mapping->dsp_vaddr);
      if (err != AEE_SUCCESS) {
        return err;
      }
    }
    ++bufs->num_mappings;
  }
  return AEE_SUCCESS;
}

/// Release every file descriptor acquired for the execution.
static void hexa_cmd_buf_unmap_all(hexa_cmd_buf_bufs_t *bufs) {
  for (uint32_t idx = 0; idx < bufs->num_mappings; ++idx) {
    if (!bufs->mappings[idx].paged) {
      hexagon_dsp_residency_release(bufs->residency, bufs->mappings[idx].fd);
    }
  }
  bufs->num_mappings = 0;
}

/**
 * @brief Flush and/or invalidate the buffers of the binding table and the
 *        given direct references in the data cache: range by range, or, from
 *        HEXAGON_DSP_WHOLE_CACHE_BYTES in all, the whole cache once.
 * @param[in] bufs the execution's buffers, which hold every fd in the binding
 *                 table and in entries
 * @param[in] entries buffers (fd, offset, length), entries with fd -1 are
 *                    skipped
 * @param[in] num_entries number of entries
 * @retval AEE_SUCCESS for success
 */
static int hexa_cmd_buf_clean(const hexa_cmd_buf_bufs_t *bufs,
                              const hexagon_rt_arm_dsp_binding_t *entries,
                              uint32_t num_entries, bool flush,
                              bool invalidate) {
  const hexagon_rt_arm_dsp_binding_t *lists[2] = {bufs->bind_tab, entries};
  uint32_t counts[2] = {bufs->bind_tab_num_ent, num_entries};
  uint64_t total = 0;
  for (int list = 0; list < 2; ++list) {
    for (uint32_t idx = 0; idx < counts[list]; ++idx) {
      if (lists[list][idx].fd != -1) {
        total += lists[list][idx].length;
      }
    }
  }
  if (total >= HEXAGON_DSP_WHOLE_CACHE_BYTES) {
    return hexagon_dsp_cache_clean(NULL, total, flush, invalidate);
  }
  for (int list = 0; list < 2; ++list) {
    for (uint32_t idx = 0; idx < counts[list]; ++idx) {
      const hexagon_rt_arm_dsp_binding_t *entry = &lists[list][idx];
      if (entry->fd == -1 || entry->length == 0) {
        continue;
      }
      const hexa_cmd_buf_mapping_t *mapping =
          hexa_cmd_buf_lookup(bufs, entry->fd);
      if (!mapping || mapping->paged) {
        return AEE_EBADITEM;
      }
      int err = hexagon_dsp_cache_clean(mapping->dsp_vaddr + entry->offset,
                                        entry->length, flush, invalidate);
      if (err != AEE_SUCCESS) {
        return err;
      }
    }
  }
  return AEE_SUCCESS;
}

/**
 * @brief Create a command buffer (called when ARM host side finalizes command
 * buffer)
 * @param[in] rpc_handle handle of DSP RPC session
 * @param[in] cmd_buf_data command buffer data of type
 *                         hexagon_rt_arm_dsp_cmd_buf_t
 * @param[in] cmd_buf_size size of command buffer data
 * @param[out] command_buffer_handle handle of the loaded executable
 * @retval AEE_SUCCESS for success
 */
int hexagon_dsp_command_buffer_create(remote_handle64 rpc_handle,
                                      const uint8 *cmd_buf_data,
                                      int cmd_buf_size,
                                      int64 *command_buffer_handle) {
  // allocate internal data structure used to mange command buffer
  hexagon_dsp_command_buffer_t *command_buffer = NULL;
  int err = HAP_malloc(sizeof(hexagon_dsp_command_buffer_t),
                       (void **)&command_buffer);
  if (err != AEE_SUCCESS) {
    return err;
  }
  if (!command_buffer) {
    return AEE_ENOMEMORY;
  }
  command_buffer->rpc_handle = rpc_handle;

  // Store local copy of command buffer data.
  // The buffer cmd_buf_data lives only (on DSP side) during the duration of
  // the PRC call. The data needs to be copied in order to retain it.
  command_buffer->cmd_buf_size = cmd_buf_size;
  command_buffer->cmd_buf_data = NULL;
  err = HAP_malloc(cmd_buf_size, (void **)&command_buffer->cmd_buf_data);
  if (err != AEE_SUCCESS) {
    free(command_buffer);
    return err;
  }
  if (!command_buffer->cmd_buf_data) {
    free(command_buffer);
    return AEE_ENOMEMORY;
  }
  memcpy(command_buffer->cmd_buf_data, cmd_buf_data, cmd_buf_size);

  // Collect direct buffer references once, so cache maintenance at execution
  // time does not need to walk the command buffer.
  command_buffer->direct_bufs = NULL;
  command_buffer->num_direct_bufs = 0;
  command_buffer->const_bufs = NULL;
  command_buffer->num_const_bufs = 0;
  command_buffer->const_reads = NULL;
  command_buffer->const_read_cmds = NULL;
  command_buffer->num_const_reads = 0;
  command_buffer->pages_constants = false;
  command_buffer->resume_active = false;
  command_buffer->resume_mappings = NULL;
  command_buffer->resume_num_mappings = 0;
  err = hexa_cmd_buf_collect(command_buffer->cmd_buf_data, cmd_buf_size,
                             /*read_only_constants=*/false,
                             &command_buffer->direct_bufs,
                             &command_buffer->num_direct_bufs, NULL, NULL,
                             NULL);
  if (err == AEE_SUCCESS) {
    err = hexa_cmd_buf_collect(
        command_buffer->cmd_buf_data, cmd_buf_size,
        /*read_only_constants=*/true, &command_buffer->const_bufs,
        &command_buffer->num_const_bufs, &command_buffer->const_reads,
        &command_buffer->const_read_cmds, &command_buffer->num_const_reads);
  }
  if (err != AEE_SUCCESS) {
    HAP_free(command_buffer->const_read_cmds);
    HAP_free(command_buffer->const_reads);
    HAP_free(command_buffer->const_bufs);
    HAP_free(command_buffer->direct_bufs);
    HAP_free(command_buffer->cmd_buf_data);
    HAP_free(command_buffer);
    return err;
  }

  // return pointer to internal data structure as handle
  *command_buffer_handle = (int64)command_buffer;
  return AEE_SUCCESS;
}

/**
 * @brief Destroy command buffer.
 * @param[in] rpc_handle handle of DSP RPC session
 * @param[in] command_buffer_handle handle of the command buffer
 * @retval AEE_SUCCESS for success, should always succeed
 */
int hexagon_dsp_command_buffer_destroy(remote_handle64 rpc_handle,
                                       int64 command_buffer_handle) {
  hexagon_dsp_command_buffer_t *command_buffer =
      (hexagon_dsp_command_buffer_t *)command_buffer_handle;
  if (command_buffer->resume_active && command_buffer->resume_mappings) {
    hexa_cmd_buf_bufs_t tmp_bufs = {
        .residency = hexagon_dsp_get_residency(command_buffer->rpc_handle),
        .mappings = (hexa_cmd_buf_mapping_t *)command_buffer->resume_mappings,
        .num_mappings = command_buffer->resume_num_mappings,
    };
    hexa_cmd_buf_unmap_all(&tmp_bufs);
    HAP_free(command_buffer->resume_mappings);
    command_buffer->resume_mappings = NULL;
    command_buffer->resume_active = false;
  }
  // free command buffer data
  HAP_free(command_buffer->const_read_cmds);
  HAP_free(command_buffer->const_reads);
  HAP_free(command_buffer->const_bufs);
  HAP_free(command_buffer->direct_bufs);
  HAP_free(command_buffer->cmd_buf_data);
  // free management data structure
  HAP_free(command_buffer);
  return AEE_SUCCESS;
}

/// resolved buffer reference
typedef struct hexa_cmd_buf_res_buf_s {
  int fd;
  /// NULL for a paged constant, which the dispatch acquires itself
  uint8_t *dsp_vaddr;
  uint64_t offset;
  uint64_t length;
  /// the mapping of fd in the execution
  const hexa_cmd_buf_mapping_t *mapping;
} hexa_cmd_buf_res_buf_t;

/**
 * @brief Resolve a buffer reference to an actual RPCmem file descriptor,
 *        offset and length, and the address the execution mapped it at.
 * @param[in] buf_ref buffer reference to resolve, might use "slot" to point to
 *                    buffer in binding table
 * @param[in] bufs the execution's binding table and mappings
 * @param[out] out_res_buf resolved buffer reference
 * @retval AEE_SUCCESS for success
 *
 * Dispatches and transfers in a command buffer use "buffer references" to
 * refer to the buffers to be used as inputs/outputs. A buffer reference can
 * be either "direct" or "indirect".
 * A direct buffer reference refers to a fixed buffer that is known already
 * at command buffer recording time and is the same for each execution of the
 * command buffer.
 * An indirect buffer reference refers to a buffer that will be supplied via a
 * "binding table" when the command buffer is executed. At command buffer
 * recording time, the indirect buffers references point to a "slot" of the
 * binding table (i.e. refer to an entry of it by index). A (potentially
 * different) binding table is passed to each execution of a command buffer.
 * Each entry refers to an actual buffer - or more precisely - to a part of an
 * actual buffer (using additional offset and length).
 * This function takes a buffer reference (direct or indirect) and the binding
 * table and converts it to a DSP vaddr of a buffer, the overall offset into it
 * and the length of the memory range to use.
 */
static int hexa_cmd_buf_resolve(const hexagon_rt_arm_dsp_buf_ref_t *buf_ref,
                                const hexa_cmd_buf_bufs_t *bufs,
                                hexa_cmd_buf_res_buf_t *out_res_buf) {
  // direct buffer reference -> use this buffer
  if (buf_ref->fd != -1) {
    out_res_buf->fd = buf_ref->fd;
    out_res_buf->offset = buf_ref->offset;
    out_res_buf->length = buf_ref->length;
  }
  // indirect buffer reference -> use entry from binding table
  else {
    if (buf_ref->slot >= bufs->bind_tab_num_ent) {
      return AEE_EBADITEM; // access behind end of binding table
    }
    const hexagon_rt_arm_dsp_binding_t *bind_entry =
        &bufs->bind_tab[buf_ref->slot];
    /* The structure of the binding table entry and the buffer ref in memory
     * is as follows:
     *
     * mmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmDDDDDDDDDDDDDDmmmmmm
     *                          ||<- offset ->||<- length ->|
     * |<- bind_entry->offset ->||<- bind_entry->length --------->|
     * |<- new offset computed here --------->|
     * ^
     * |
     * \--- bind_entry->buffer_dsp_vaddr
     *
     * m: memory provided by buffer in binding table entry
     * D: part of memory used by buffer reference of dispatch
     */
    out_res_buf->fd = bind_entry->fd;
    if (buf_ref->offset > bind_entry->length) {
      return AEE_EBADITEM; // offset to behind binding table entry's buffer
    }
    // indirect refs cannot be normalized on the host, so a whole-buffer length
    // (IREE_HAL_WHOLE_BUFFER) means the rest of the binding table entry
    uint64_t length = buf_ref->length == UINT64_MAX
                          ? bind_entry->length - buf_ref->offset
                          : buf_ref->length;
    if (length > bind_entry->length - buf_ref->offset) {
      return AEE_EBADITEM; // buffer ref extends to behind bind tabs's buffer
    }
    out_res_buf->offset = bind_entry->offset +
                          buf_ref->offset; // overall offset into bind tab's buf
    out_res_buf->length = length;
  }

  out_res_buf->mapping = hexa_cmd_buf_lookup(bufs, out_res_buf->fd);
  if (!out_res_buf->mapping) {
    return AEE_EBADITEM;
  }
  out_res_buf->dsp_vaddr = out_res_buf->mapping->dsp_vaddr;
  return AEE_SUCCESS;
}

/// Execution state of a dispatch task.
typedef enum hexa_cmd_buf_task_state_e {
  /// prepared and not executed yet, or still executing
  HEXA_CMD_BUF_TASK_RUNNING,
  /// all workgroups executed successfully
  HEXA_CMD_BUF_TASK_SUCCEEDED,
  /// a workgroup failed, the remaining workgroups were skipped
  HEXA_CMD_BUF_TASK_FAILED,
} hexa_cmd_buf_task_state_t;

/// The most paged constants one dispatch reads (its bindings).
#define HEXA_CMD_BUF_MAX_PAGED 64

/**
 * A dispatch, prepared by the master thread (the one walking the command
 * buffer) and executed either by the master or by a worker thread.
 */
typedef struct hexa_cmd_buf_task_s {
  /// dispatch state passed to the dispatch function - must be aligned at 16
  /// bytes, because dispatch function declarations assume that alignment
  HEXAGON_ALIGNAS(16)
  hexagon_executable_dispatch_state_t dispatch_state;
  /// VTCM partition the workgroup states point to, acquired by the master
  hexagon_rt_vtcm_partition_t vtcm_partition;
  hexagon_executable_dispatch_fn_t dispatch_func;
  const hexagon_executable_environment_t *environment;
  /// dispatch name for profiling and diagnostics, may be NULL
  const char *func_name;
  /// index of the dispatch's command in the command buffer, for profiling
  uint32_t command_index;
  /// paged constants the dispatch holds while it runs, released by
  /// hexa_cmd_buf_release_paged
  int paged_fds[HEXA_CMD_BUF_MAX_PAGED];
  uint32_t num_paged;
  hexagon_dsp_residency_t *residency;
  /// allocation holding the arrays the dispatch state points to (constants,
  /// binding pointers and lengths): the slot's dispatches share it, grown to
  /// the largest, and it is freed with the slots. An allocation per dispatch
  /// cost about 1 us each.
  uint8_t *dispatch_arrays;
  size_t dispatch_arrays_size;
  hexagon_rt_team_task_t team_task;
  size_t slice_bytes;
  size_t shared_bytes;
  size_t persistent_bytes;
  uint32_t ring_vtcm_offset;
  uint32_t ring_vtcm_bytes;
  bool pipelined_workgroups;
  bool serviced_hmx;
  hexagon_rt_prof_zones_t worker_zones[HEXAGON_RT_TEAM_WORKERS];
  /// each worker's timed call of a merged dispatch, when profiled
  hexagon_rt_prof_call_t worker_calls[HEXAGON_RT_TEAM_WORKERS];
  bool ordered_workgroups;
  uint32_t workgroups_left;
  uint32_t profile_started;
  hexagon_rt_prof_record_t *kernel_record;
  /// Final state, read and written only by the master.
  hexa_cmd_buf_task_state_t state;
  /// submitted to a worker and not finished yet, master only
  bool in_flight;
} hexa_cmd_buf_task_t;

/**
 * Scheduler state of one command buffer execution, only visible to the master,
 * except that done_notify is exposed to the workers for notification
 */
typedef struct hexa_cmd_buf_sched_s {
  /// max. number of dispatches executing at the same time (workers + master)
  uint32_t max_concurrent;
  /// task slots, one per execution slot (max_concurrent)
  hexa_cmd_buf_task_t *tasks;
  /// number of tasks in flight (submitted to workers and not finished yet)
  uint32_t num_in_flight;
  hexagon_rt_team_t *team;
  bool team_active;
  bool team_master_spin;
  /// Bookkeeping about VTCM usage:
  /// size of the global VTCM pool
  size_t vtcm_pool_size;
  /// sum of the sizes of all partitions currently acquired
  size_t vtcm_in_use;
  /// VTCM a released partition left for the next ones, not in vtcm_in_use
  hexagon_rt_vtcm_spare_t vtcm_spare;
  /// first error of a finished dispatch, AEE_SUCCESS if none failed
  int status;
} hexa_cmd_buf_sched_t;

/// Position in the execution's constant reads of the first by a command after
/// command_index, or of the next execution's first.
static uint32_t hexa_cmd_buf_reads_after(const hexa_cmd_buf_bufs_t *bufs,
                                         uint32_t command_index) {
  uint32_t low = 0;
  uint32_t high = bufs->num_const_reads;
  while (low < high) {
    uint32_t mid = low + (high - low) / 2;
    if (bufs->const_read_cmds[mid] <= command_index) {
      low = mid + 1;
    } else {
      high = mid;
    }
  }
  return low < bufs->num_const_reads ? low : 0;
}

// The next dispatch can only use its inputs after the barrier, but mapping
// an immutable buffer does not read it. While the master has no HMX or DMA
// service work, overlap one such mapping with the current HVX dispatch.
// Don't wrap to a hypothetical next execution or pin a speculative page:
// normal preparation owns the reference and handles mapping failures.
static void hexa_cmd_buf_prefetch_constant(const hexa_cmd_buf_bufs_t *bufs,
                                           const hexa_cmd_buf_task_t *task) {
  uint32_t first = hexa_cmd_buf_reads_after(bufs, task->command_index);
  if (!first)
    return;
  const hexa_cmd_buf_mapping_t *largest = NULL;
  uint32_t next_command = bufs->const_read_cmds[first];
  for (uint32_t i = first; i < bufs->num_const_reads; ++i) {
    if (bufs->const_read_cmds[i] != next_command)
      break;
    int fd = bufs->const_reads[i];
    uint32_t j = 0;
    while (j < task->num_paged && task->paged_fds[j] != fd)
      ++j;
    if (j != task->num_paged)
      continue;
    const hexa_cmd_buf_mapping_t *m = hexa_cmd_buf_lookup(bufs, fd);
    if (m && m->paged && (!largest || m->alloc_size > largest->alloc_size))
      largest = m;
  }
  if (!largest)
    return;
  hexagon_dsp_residency_future_t future = {
      .fds = bufs->const_reads,
      .count = bufs->num_const_reads,
      .next = first,
  };
  uint8_t *addr;
  if (hexagon_dsp_residency_acquire(bufs->residency, largest->fd,
                                    largest->alloc_size, &future,
                                    &addr) == AEE_SUCCESS)
    hexagon_dsp_residency_release(bufs->residency, largest->fd);
}

/**
 * @brief Prepare a dispatch command buffer entry for execution: resolve
 *        buffers and build the dispatch state in a free task slot. Does not
 *        acquire VTCM.
 * @param[out] task free task slot to prepare, with the command index of the
 *                  dispatch set, to be finished by hexa_cmd_buf_finish_dispatch
 *                  on success
 * @param[in,out] cmd_buf_data pointer to pointer to serialized dispatch command
 *                data, updated by amount of processed data
 * @param[in,out] cmd_buf_size pointer to size of serialized command buffer
 *                data, updated by amount of processed data
 * @param[in] bufs the execution's binding table and mappings
 * @param[in] prof_context profiler context, NULL when tracing is disabled
 * @param[out] out_vtcm_bytes VTCM the dispatch declared,
 *                            HEXAGON_RT_VTCM_PARTITION_ALL if unknown
 * @param[out] out_uses_hmx whether the dispatch (possibly) uses HMX
 * @param[out] out_threads maximum number of tasks the dispatch submits to the
 *                         thread pool, 1 if none, INT64_MAX if unknown
 * @retval AEE_SUCCESS for success
 */
static int hexa_cmd_buf_prepare_dispatch(
    hexa_cmd_buf_task_t *task, const uint8_t **cmd_buf_data, int *cmd_buf_size,
    const hexa_cmd_buf_bufs_t *bufs, hexagon_rt_prof_context_t *prof_context,
    size_t *out_vtcm_bytes, bool *out_uses_hmx, uint64_t *out_threads) {
  task->num_paged = 0;
  task->residency = bufs->residency;
  PEEK_SERIALIZED(*cmd_buf_data, *cmd_buf_size,
                  hexagon_rt_arm_dsp_cmd_dispatch_t, cmd_dispatch)
  const hexagon_dsp_function_t *function =
      (const hexagon_dsp_function_t *)cmd_dispatch->function_handle;
  uint32_t num_buf_refs = cmd_dispatch->num_bindings;

  // Check the whole entry is present, so reading it below cannot fail after
  // the arrays have been allocated.
  size_t entry_size =
      sizeof(hexagon_rt_arm_dsp_cmd_dispatch_t) +
      cmd_dispatch->constant_count * sizeof(hexagon_rt_arm_dsp_con_t) +
      num_buf_refs * sizeof(hexagon_rt_arm_dsp_buf_ref_t);
  if ((size_t)*cmd_buf_size < entry_size) {
    return AEE_EINCOMPLETEITEM;
  }
  *cmd_buf_data += sizeof(hexagon_rt_arm_dsp_cmd_dispatch_t);
  *cmd_buf_size -= sizeof(hexagon_rt_arm_dsp_cmd_dispatch_t);

  // Obtain dispatch function pointer.
  if (!function) {
    return AEE_EBADPARM;
  }
  hexagon_executable_dispatch_fn_t dispatch_func =
      hexagon_dsp_function_get_dispatch_func(function);
  const hexagon_executable_environment_t *environment =
      hexagon_dsp_function_get_environment(function);

  // Place the nested arrays of the dispatch state in the slot's buffer.
  // The dispatch state contains some pointers, which are arrays semantically.
  // The arrays share the buffer and the start addresses are computed based on
  // their size.
  size_t constants_offset = 0;
  size_t constants_size = cmd_dispatch->constant_count * sizeof(uint32_t);
  size_t binding_ptrs_offset =
      HEXAGON_ALIGN_SIZE_FOR_TYPE(constants_offset + constants_size, void *);
  size_t binding_ptrs_size = num_buf_refs * sizeof(void *);
  size_t binding_lengths_offset = HEXAGON_ALIGN_SIZE_FOR_TYPE(
      binding_ptrs_offset + binding_ptrs_size, size_t);
  size_t binding_lengths_size = num_buf_refs * sizeof(size_t);
  size_t arrays_size = binding_lengths_offset + binding_lengths_size;
  int err = AEE_SUCCESS;
  if (arrays_size > task->dispatch_arrays_size) {
    HAP_free(task->dispatch_arrays);
    task->dispatch_arrays = NULL;
    task->dispatch_arrays_size = 0;
    err = HAP_malloc(arrays_size, (void **)&task->dispatch_arrays);
    if (err != AEE_SUCCESS) {
      return err;
    }
    if (!task->dispatch_arrays) {
      return AEE_ENOMEMORY;
    }
    task->dispatch_arrays_size = arrays_size;
  }
  uint8_t *dispatch_arrays = task->dispatch_arrays;
  uint32_t *constants = (uint32_t *)(dispatch_arrays + constants_offset);
  void **binding_ptrs = (void **)(dispatch_arrays + binding_ptrs_offset);
  size_t *binding_lengths =
      (size_t *)(dispatch_arrays + binding_lengths_offset);

  // Build dispatch state.
  // It also carries the runtime state (profiler context), which some
  // dispatches access via the dispatch state argument. The VTCM partition is
  // passed in the workgroup state.
  task->vtcm_partition = (hexagon_rt_vtcm_partition_t){};
  task->dispatch_state = (hexagon_executable_dispatch_state_t){
      .workgroup_size_x = cmd_dispatch->workgroup_size_x,
      .workgroup_size_y = cmd_dispatch->workgroup_size_y,
      .workgroup_size_z = cmd_dispatch->workgroup_size_z,
      .workgroup_count_x = cmd_dispatch->workgroup_count_x,
      .workgroup_count_y = cmd_dispatch->workgroup_count_y,
      .workgroup_count_z = cmd_dispatch->workgroup_count_z,
      .constants = constants,
      .binding_ptrs = binding_ptrs,
      .binding_lengths = binding_lengths,
      .prof_context = prof_context,
  };
  task->dispatch_func = dispatch_func;
  task->environment = environment;
  task->func_name = NULL;

  // Obtain constants from serialized data
  for (uint16_t c = 0; c < cmd_dispatch->constant_count; ++c) {
    READ_SERIALIZED(*cmd_buf_data, *cmd_buf_size, hexagon_rt_arm_dsp_con_t, con)
    constants[c] = con->value;
  }

  // Resolve buffer references and fill buffer pointers and lengths in
  // dispatch state. The dispatch holds the paged constants it reads until
  // it is finished.
  hexagon_dsp_residency_future_t future = {
      .fds = bufs->const_reads,
      .count = bufs->num_const_reads,
      .next = hexa_cmd_buf_reads_after(bufs, task->command_index),
  };
  for (uint32_t idx_buf_ref = 0; idx_buf_ref < num_buf_refs; ++idx_buf_ref) {
    READ_SERIALIZED(*cmd_buf_data, *cmd_buf_size, hexagon_rt_arm_dsp_buf_ref_t,
                    buf_ref)
    hexa_cmd_buf_res_buf_t res_buf = {};
    err = hexa_cmd_buf_resolve(buf_ref, bufs, &res_buf);
    if (err != AEE_SUCCESS) {
      return err;
    }
    if (res_buf.mapping->paged) {
      if (task->num_paged == HEXA_CMD_BUF_MAX_PAGED) {
        return AEE_EBADPARM;
      }
      // AEE_EWOULDBLOCK: not beside the constants of dispatches in flight.
      err = hexagon_dsp_residency_acquire(bufs->residency, res_buf.fd,
                                          res_buf.mapping->alloc_size, &future,
                                          &res_buf.dsp_vaddr);
      if (err != AEE_SUCCESS) {
        return err;
      }
      task->paged_fds[task->num_paged++] = res_buf.fd;
    }
    binding_ptrs[idx_buf_ref] = (void *)(res_buf.dsp_vaddr + res_buf.offset);
    binding_lengths[idx_buf_ref] = res_buf.length;
  }

  task->func_name = hexagon_dsp_function_get_name(function);

  // The dispatch allocates VTCM only from its own partition, sized by the VTCM
  // the compiler declared for it. Without a declaration it gets all of VTCM.
  // Without valid resource information, the dispatch might use HMX and
  // any number of threads.
  const hexagon_executable_dispatch_attrs_t *attrs =
      hexagon_dsp_function_get_attrs(function);
  task->shared_bytes = 0;
  task->persistent_bytes = 0;
  task->ring_vtcm_offset = 0;
  task->ring_vtcm_bytes = 0;
  task->pipelined_workgroups = false;
  task->serviced_hmx = false;
  task->ordered_workgroups = false;
  *out_vtcm_bytes = HEXAGON_RT_VTCM_PARTITION_ALL;
  *out_uses_hmx = true;
  *out_threads = (uint64_t)INT64_MAX;
  if (attrs &&
      (attrs->hexagon_flags & HEXAGON_DISPATCH_FLAG_RESOURCES_VALID) != 0) {
    *out_uses_hmx =
        (attrs->hexagon_flags & HEXAGON_DISPATCH_FLAG_USES_HMX) != 0;
    *out_threads = attrs->threads;
    if (attrs->shared_vtcm_bytes > SIZE_MAX - 2047)
      return AEE_EBADPARM;
    task->shared_bytes =
        ((size_t)attrs->shared_vtcm_bytes + 2047) & ~(size_t)2047;
    task->ordered_workgroups =
        (attrs->hexagon_flags & HEXAGON_DISPATCH_FLAG_ORDERED_WORKGROUPS) != 0;
    task->pipelined_workgroups =
        (attrs->hexagon_flags & HEXAGON_DISPATCH_FLAG_PIPELINED_WORKGROUPS) !=
        0;
    task->serviced_hmx =
        (attrs->hexagon_flags & HEXAGON_DISPATCH_FLAG_SERVICED_HMX) != 0;
    if (attrs->persistent_vtcm_bytes > SIZE_MAX - 2047 ||
        attrs->persistent_vtcm_bytes > attrs->vtcm_bytes)
      return AEE_EBADPARM;
    task->persistent_bytes =
        (attrs->persistent_vtcm_bytes + 2047) & ~(size_t)2047;
    if (attrs->ring_vtcm_bytes) {
      if ((attrs->ring_vtcm_offset & 2047u) ||
          (attrs->ring_vtcm_bytes & 2047u) ||
          (size_t)attrs->ring_vtcm_offset > task->shared_bytes ||
          (size_t)attrs->ring_vtcm_bytes >
              task->shared_bytes - (size_t)attrs->ring_vtcm_offset)
        return AEE_EBADPARM;
      task->ring_vtcm_offset = attrs->ring_vtcm_offset;
      task->ring_vtcm_bytes = attrs->ring_vtcm_bytes;
    }
    if (task->pipelined_workgroups && (*out_uses_hmx || attrs->threads != 1))
      return AEE_EBADPARM;
    if (task->ordered_workgroups && attrs->threads != 1)
      return AEE_EBADPARM;
    if (attrs->vtcm_bytes != (uint64_t)INT64_MAX) {
      *out_vtcm_bytes = (size_t)attrs->vtcm_bytes;
    }
  }

  return AEE_SUCCESS;
}

/**
 * @brief Execute all workgroups of a prepared dispatch. Stops at the first
 *        workgroup that fails.
 * @param[in,out] task prepared task with acquired VTCM partition, which is
 *                     emptied before each workgroup
 * @return HEXA_CMD_BUF_TASK_SUCCEEDED or HEXA_CMD_BUF_TASK_FAILED
 *
 * Runs on the master or on a worker thread.
 */
static hexa_cmd_buf_task_state_t
hexa_cmd_buf_run_dispatch(hexa_cmd_buf_task_t *task) {
  const hexagon_executable_dispatch_state_t *dispatch_state =
      &task->dispatch_state;

  hexagon_rt_prof_record_t *prof_dispatch_record = profiler_measurement_start(
      task->dispatch_state.prof_context, KERNEL, task->func_name);
  if (prof_dispatch_record) {
    prof_dispatch_record->command_index = task->command_index;
  }
  hexagon_rt_prof_zones_t zones;
  profiler_zones_begin(task->dispatch_state.prof_context, task->command_index,
                       &zones);
  hexagon_rt_prof_call_t call;
  if (task->dispatch_state.prof_context) {
    profiler_call_begin(&call, task->dispatch_state.prof_context,
                        task->command_index);
    zones.call = &call;
  }

  // for now, run all workgroups sequentially
  for (uint16_t wg_id_z = 0; wg_id_z < dispatch_state->workgroup_count_z;
       ++wg_id_z) {
    for (uint32_t wg_id_y = 0; wg_id_y < dispatch_state->workgroup_count_y;
         ++wg_id_y) {
      for (uint32_t wg_id_x = 0; wg_id_x < dispatch_state->workgroup_count_x;
           ++wg_id_x) {

        // The dispatch declares the VTCM of one workgroup.
        // Each workgroup starts with an empty partition, but for the
        // dispatch's shared and persistent VTCM.
        hexagon_rt_vtcm_partition_reset(&task->vtcm_partition);

        // build workgroup state - must be aligned at 16 bytes, because dispatch
        // function declarations assumes that alignment
        HEXAGON_ALIGNAS(16)
        hexagon_executable_workgroup_state_t workgroup_state = {
            .workgroup_id_x = wg_id_x,
            .workgroup_id_y = wg_id_y,
            .workgroup_id_z = wg_id_z,
            .processor_id = 0,
            .vtcm_partition = &task->vtcm_partition,
        };

        // call dispatch function, non-zero return means failure
        int ret = task->dispatch_func(task->environment, dispatch_state,
                                      &workgroup_state);
        if (ret != 0) {
          FARF(ERROR,
               "HEXAGON-RUNTIME-ERROR: dispatch %s failed with %d in "
               "workgroup (%u, %u, %u)",
               task->func_name ? task->func_name : "(unnamed)", ret,
               (unsigned)wg_id_x, (unsigned)wg_id_y, (unsigned)wg_id_z);
          profiler_call_flush(zones.call);
          profiler_zones_end();
          profiler_measurement_finish_and_record(prof_dispatch_record);
          return HEXA_CMD_BUF_TASK_FAILED;
        }
      }
    }
  }

  profiler_call_flush(zones.call);
  profiler_zones_end();
  profiler_measurement_finish_and_record(prof_dispatch_record);
  return HEXA_CMD_BUF_TASK_SUCCEEDED;
}

/// Release the paged constants a prepared dispatch holds.
static void hexa_cmd_buf_release_paged(hexa_cmd_buf_task_t *task) {
  for (uint32_t idx = 0; idx < task->num_paged; ++idx) {
    hexagon_dsp_residency_release(task->residency, task->paged_fds[idx]);
  }
  task->num_paged = 0;
}

/**
 * @brief Release the resources of an executed dispatch and return its task
 *        slot. Master only, as it returns the VTCM partition to the pool.
 *        Records the first failing dispatch in sched->status.
 * @param[in,out] sched scheduler state
 * @param[in] task_idx index of the executed task, free again afterwards
 */
static void hexa_cmd_buf_finish_dispatch(hexa_cmd_buf_sched_t *sched,
                                         uint32_t task_idx) {
  hexa_cmd_buf_task_t *task = &sched->tasks[task_idx];
  if (task->state == HEXA_CMD_BUF_TASK_FAILED) {
    sched->status = AEE_EFAILED;
  }
  hexagon_rt_ring_drain(&task->team_task);
  sched->vtcm_in_use -= task->vtcm_partition.size;
  hexagon_rt_release_vtcm_partition(&sched->vtcm_spare, &task->vtcm_partition);
  hexa_cmd_buf_release_paged(task);
  task->in_flight = false;
}

// Ends a team dispatch's KERNEL record, on the thread that finished it last:
// every worker is done, so it records each worker's timed call too.
static void hexa_cmd_buf_finish_kernel_record(hexa_cmd_buf_task_t *task) {
  for (uint32_t w = 0; w < HEXAGON_RT_TEAM_WORKERS; ++w)
    profiler_call_flush(&task->worker_calls[w]);
  profiler_measurement_finish_and_record(task->kernel_record);
  // After the kernel's end: writing them out is no part of its time.
  for (uint32_t w = 0; w < HEXAGON_RT_TEAM_WORKERS; ++w)
    profiler_call_flush_events(&task->worker_calls[w]);
}

// One workgroup on a team worker. Its VTCM allocator state is private even
// while another worker calls the same function with the same bindings.
static int hexa_cmd_buf_run_workgroup(void *argument, uint32_t index,
                                      uint32_t worker,
                                      struct hexagon_rt_worker_s *self) {
  uint64_t run_began = hexagon_rt_timeline_now();
  hexa_cmd_buf_task_t *task = argument;
  HEXAGON_ALIGNAS(16)
  hexagon_executable_dispatch_state_t dispatch = task->dispatch_state;
  hexagon_rt_vtcm_partition_t partition = task->vtcm_partition;
  if (partition.base) {
    // When a weight ring is active, place worker slices right after the
    // base shared region (at ring_vtcm_offset) and the ring at the top of the
    // partition so non-pipelined shared-scratch calls can span across the
    // inactive resident region and idle worker slices behind a barrier.
    size_t workers_offset = task->ring_vtcm_bytes
                                ? (size_t)task->ring_vtcm_offset
                                : task->shared_bytes;
    partition.base += workers_offset + worker * task->slice_bytes;
  }
  partition.size = task->slice_bytes;
  partition.persistent_base = partition.base;
  partition.persistent_size = task->persistent_bytes;
  partition.input_base = NULL;
  partition.input_size = 0;
  partition.task = &task->team_task;
  partition.worker = self;
  hexagon_rt_vtcm_partition_reset(&partition);
  uint32_t x = index % dispatch.workgroup_count_x;
  index /= dispatch.workgroup_count_x;
  uint32_t y = index % dispatch.workgroup_count_y;
  uint32_t z = index / dispatch.workgroup_count_y;
  HEXAGON_ALIGNAS(16)
  hexagon_executable_workgroup_state_t workgroup = {.workgroup_id_x = x,
                                                    .workgroup_id_y = y,
                                                    .workgroup_id_z = z,
                                                    .processor_id = worker,
                                                    .vtcm_partition =
                                                        &partition};

  // One KERNEL record spanning the first to the last workgroup, regardless
  // of which workers execute them. Phase counters sum the workers' time.
  if (dispatch.prof_context) {
    uint32_t unstarted = 0;
    if (__atomic_compare_exchange_n(&task->profile_started, &unstarted, 1,
                                    false, __ATOMIC_ACQUIRE,
                                    __ATOMIC_RELAXED)) {
      task->kernel_record = profiler_measurement_start(dispatch.prof_context,
                                                       KERNEL, task->func_name);
      if (task->kernel_record)
        task->kernel_record->command_index = task->command_index;
      __atomic_store_n(&task->profile_started, 2, __ATOMIC_RELEASE);
    } else {
      while (__atomic_load_n(&task->profile_started, __ATOMIC_ACQUIRE) != 2)
        __asm__ __volatile__("pause(#16)");
    }
  }
  hexagon_rt_prof_zones_t zones;
  hexagon_rt_prof_zones_t *installed =
      task->pipelined_workgroups ? &task->worker_zones[worker] : &zones;
  profiler_zones_begin(dispatch.prof_context, task->command_index, installed);
  if (dispatch.prof_context)
    installed->call = &task->worker_calls[worker];
  bool counters = dispatch.prof_context && dispatch.prof_context->counter_rows;
  uint64_t entered = counters ? hexagon_runtime_zone_begin() : 0;
  uint64_t called = hexagon_rt_timeline_now();
  hexagon_rt_team_event(HEXAGON_RT_EVENT_PROLOGUE, x, run_began, called);
  int error = task->dispatch_func(task->environment, &dispatch, &workgroup);
  hexagon_rt_team_event(HEXAGON_RT_EVENT_ENTRY, x, called,
                        hexagon_rt_timeline_now());
  if (counters)
    hexagon_runtime_zone_end("worker_entry", entered);
  if (error)
    FARF(ERROR,
         "HEXAGON-RUNTIME-ERROR: dispatch %s failed with %d in workgroup "
         "(%u, %u, %u) on worker %u",
         task->func_name ? task->func_name : "(unnamed)", error, (unsigned)x,
         (unsigned)y, (unsigned)z, (unsigned)worker);
  if (!task->pipelined_workgroups)
    profiler_zones_end();
  if (!task->pipelined_workgroups && dispatch.prof_context &&
      __atomic_fetch_sub(&task->workgroups_left, 1, __ATOMIC_ACQ_REL) == 1)
    hexa_cmd_buf_finish_kernel_record(task);
  return error;
}

static int hexa_cmd_buf_ring_prepare(void *argument, uint32_t index) {
  hexa_cmd_buf_task_t *task = argument;
  HEXAGON_ALIGNAS(16)
  hexagon_executable_dispatch_state_t dispatch = task->dispatch_state;
  hexagon_rt_vtcm_partition_t partition = task->vtcm_partition;
  partition.base = NULL;
  partition.size = 0;
  partition.persistent_base = NULL;
  partition.persistent_size = 0;
  partition.input_base = NULL;
  partition.input_size = 0;
  partition.task = &task->team_task;
  partition.worker = NULL;
  uint32_t x = index % dispatch.workgroup_count_x;
  index /= dispatch.workgroup_count_x;
  uint32_t y = index % dispatch.workgroup_count_y;
  uint32_t z = index / dispatch.workgroup_count_y;
  HEXAGON_ALIGNAS(16)
  hexagon_executable_workgroup_state_t workgroup = {.workgroup_id_x = x,
                                                    .workgroup_id_y = y,
                                                    .workgroup_id_z = z,
                                                    .processor_id = 0,
                                                    .vtcm_partition =
                                                        &partition};
  return task->dispatch_func(task->environment, &dispatch, &workgroup);
}

static void hexa_cmd_buf_finish_worker(void *argument, uint32_t worker) {
  hexa_cmd_buf_task_t *task = argument;
  // Even a worker that claimed no items participates in finish. Install its
  // zones here too, and include outstanding output transfers in the kernel.
  profiler_zones_begin(task->dispatch_state.prof_context, task->command_index,
                       &task->worker_zones[worker]);
  hexagon_runtime_workgroup_dma_drain();
  profiler_zones_end();
  if (task->dispatch_state.prof_context &&
      __atomic_fetch_sub(&task->workgroups_left, 1, __ATOMIC_ACQ_REL) == 1)
    hexa_cmd_buf_finish_kernel_record(task);
}

// A master that waits this long for any dispatch reports the ones in flight,
// once: the host otherwise sees a hang only as its call timing out (QTimer
// ticks, 19.2 MHz).
#define HANG_REPORT_TICKS 19200000ull

static void hexa_cmd_buf_report_hang(const hexa_cmd_buf_sched_t *sched) {
  for (uint32_t i = 0; i < sched->max_concurrent; ++i) {
    const hexa_cmd_buf_task_t *task = &sched->tasks[i];
    if (!task->in_flight)
      continue;
    FARF(ERROR,
         "HEXAGON-RUNTIME-HANG: dispatch %s (command %u) still runs after 1 "
         "s: %u of %u workgroups claimed, %u workers not done",
         task->func_name ? task->func_name : "(unnamed)",
         (unsigned)task->command_index,
         (unsigned)__atomic_load_n(&task->team_task.next, __ATOMIC_RELAXED),
         (unsigned)task->team_task.workgroups,
         (unsigned)__atomic_load_n(&task->team_task.remaining,
                                   __ATOMIC_RELAXED));
  }
  hexagon_rt_team_report(sched->team);
}

// The master's timeline of a finished dispatch's HMX products as zones: from
// its first workgroup to its first product, the products' span, HMX busy in
// it, and from the last product to the master seeing the dispatch done.
static void hexa_cmd_buf_note_products(hexa_cmd_buf_task_t *task) {
  hexagon_rt_team_task_t *team_task = &task->team_task;
  if (!task->dispatch_state.prof_context || !team_task->last_product_end ||
      !team_task->started_at)
    return;
  hexagon_rt_prof_zones_t zones;
  profiler_zones_begin(task->dispatch_state.prof_context, task->command_index,
                       &zones);
  uint64_t now = hexagon_runtime_zone_begin();
  hexagon_runtime_counter_add("hmx_before_first",
                              team_task->first_product_at -
                                  team_task->started_at);
  hexagon_runtime_counter_add("hmx_span", team_task->last_product_end -
                                              team_task->first_product_at);
  hexagon_runtime_counter_add("hmx_busy", team_task->product_ticks);
  hexagon_runtime_counter_add("hmx_after_last",
                              now - team_task->last_product_end);
  profiler_zones_end();
}

static void hexa_cmd_buf_sched_wait_one(hexa_cmd_buf_sched_t *sched) {
  assert(sched->num_in_flight > 0);
  uint64_t started = HAP_perf_get_qtimer_count();
  bool reported = false;
  for (uint32_t polls = 1;; ++polls) {
    hexagon_rt_team_poll(sched->team);
    for (uint32_t i = 0; i < sched->max_concurrent; ++i) {
      hexa_cmd_buf_task_t *task = &sched->tasks[i];
      if (!task->in_flight || !hexagon_rt_team_complete(&task->team_task))
        continue;
      task->state = task->team_task.error ? HEXA_CMD_BUF_TASK_FAILED
                                          : HEXA_CMD_BUF_TASK_SUCCEEDED;
      --sched->num_in_flight;
      hexa_cmd_buf_note_products(task);
      hexa_cmd_buf_finish_dispatch(sched, i);
      return;
    }
    // The timer every few thousand polls, off the completion path.
    if (!reported && polls % 4096 == 0 &&
        HAP_perf_get_qtimer_count() - started > HANG_REPORT_TICKS) {
      hexa_cmd_buf_report_hang(sched);
      reported = true;
    }
    __asm__ __volatile__("pause(#16)");
  }
}

/// Wait until all dispatches running on workers have completed.
static void hexa_cmd_buf_sched_drain(hexa_cmd_buf_sched_t *sched) {
  while (sched->num_in_flight > 0) {
    hexa_cmd_buf_sched_wait_one(sched);
  }
}

/**
 * @brief Execute dispatch command buffer entry: prepare it, wait for a free
 *        execution slot and enough VTCM, then run it on the master (HMX or
 *        sequential execution) or submit it to a worker.
 * @param[in,out] sched scheduler state
 * @param[in,out] cmd_buf_data pointer to pointer to serialized dispatch command
 *                data, updated by amount of processed data
 * @param[in,out] cmd_buf_size pointer to size of serialized command buffer
 *                data, updated by amount of processed data
 * @param[in] bufs the execution's binding table and mappings
 * @param[in] command_index index of the dispatch's command in the command
 *                          buffer
 * @param[in] prof_context profiler context, NULL when tracing is
 * disabled
 * @retval AEE_SUCCESS for success
 */
static int hexa_cmd_buf_exec_dispatch(hexa_cmd_buf_sched_t *sched,
                                      const uint8_t **cmd_buf_data,
                                      int *cmd_buf_size,
                                      const hexa_cmd_buf_bufs_t *bufs,
                                      uint32_t command_index,
                                      hexagon_rt_prof_context_t *prof_context) {
  // measures preparation and waiting for resources, until the dispatch runs on
  // the master or is submitted to a worker; the execution itself is measured
  // by the KERNEL zone
  hexagon_rt_prof_record_t *prof_record =
      profiler_measurement_start(prof_context, SCHEDULE, NULL);

  // Wait for a free execution slot, which comes with a free task slot.
  // in single threaded execution, this is a no-op,
  // since the master slot is free if it executes this code here
  while (sched->num_in_flight >= sched->max_concurrent) {
    hexa_cmd_buf_sched_wait_one(sched);
  }
  // Pick the first task slot that is not in flight. There is one, since fewer
  // than max_concurrent tasks are in flight. Pick it only once: waiting for
  // VTCM below may free other slots, but this one is already being prepared.
  uint32_t task_idx = 0;
  while (sched->tasks[task_idx].in_flight) {
    ++task_idx;
  }
  assert(task_idx < sched->max_concurrent);
  hexa_cmd_buf_task_t *task = &sched->tasks[task_idx];
  size_t vtcm_bytes = 0;
  bool uses_hmx = true;
  uint64_t threads = (uint64_t)INT64_MAX;
  const uint8_t *entry_data = *cmd_buf_data;
  int entry_size = *cmd_buf_size;
  task->command_index = command_index;
  int err = hexa_cmd_buf_prepare_dispatch(task, cmd_buf_data, cmd_buf_size,
                                          bufs, prof_context, &vtcm_bytes,
                                          &uses_hmx, &threads);
  // Its paged constants don't fit beside those of the dispatches in flight:
  // wait for one and prepare again.
  while (err == AEE_EWOULDBLOCK && sched->num_in_flight > 0) {
    hexa_cmd_buf_release_paged(task);
    hexa_cmd_buf_sched_wait_one(sched);
    *cmd_buf_data = entry_data;
    *cmd_buf_size = entry_size;
    err = hexa_cmd_buf_prepare_dispatch(task, cmd_buf_data, cmd_buf_size, bufs,
                                        prof_context, &vtcm_bytes, &uses_hmx,
                                        &threads);
  }
  if (err == AEE_EWOULDBLOCK) {
    err = hexa_cmd_buf_residency_exceeded("dispatch");
  }
  if (err != AEE_SUCCESS) {
    hexa_cmd_buf_release_paged(task);
    profiler_measurement_finish_and_record(prof_record);
    return err;
  }
  const char *name = task->func_name ? task->func_name : "(unnamed)";

  uint64_t workgroups = (uint64_t)task->dispatch_state.workgroup_count_x *
                        task->dispatch_state.workgroup_count_y *
                        task->dispatch_state.workgroup_count_z;
  if (workgroups == 0) {
    hexa_cmd_buf_release_paged(task);
    profiler_measurement_finish_and_record(prof_record);
    return AEE_SUCCESS;
  }
  if (workgroups > UINT32_MAX) {
    hexa_cmd_buf_release_paged(task);
    profiler_measurement_finish_and_record(prof_record);
    return AEE_EBADPARM;
  }

  // A dispatch that does not even fit into the empty pool can never run.
  if (task->shared_bytes > sched->vtcm_pool_size ||
      (vtcm_bytes != HEXAGON_RT_VTCM_PARTITION_ALL &&
       vtcm_bytes > sched->vtcm_pool_size - task->shared_bytes)) {
    FARF(ERROR,
         "HEXAGON-DISPATCH-RESOURCES-VIOLATION name=%s declared=%llu "
         "vtcm_pool=%llu",
         name, (unsigned long long)vtcm_bytes,
         (unsigned long long)sched->vtcm_pool_size);
    hexa_cmd_buf_release_paged(task);
    profiler_measurement_finish_and_record(prof_record);
    return AEE_ENOMEMORY;
  }
  // Run a single workgroup inline while the team is parked. There is no
  // parallel work to expose, and servicing its synchronous HMX requests
  // through another thread only adds handoffs. Once the team is active,
  // keep submitting work to it to avoid parking and waking the HVX contexts
  // between dependent dispatches. Prepared DMA stages require a worker even
  // when the dispatch contains only one workgroup.
  bool use_team =
      !uses_hmx && threads == 1 &&
      (workgroups > 1 || task->pipelined_workgroups || sched->team_active);
  // Serviced HMX and weight-ring dispatches keep the master thread hot to
  // service sub-microsecond HMX/DMA requests; cap them to 5 HVX workers on
  // 6-HVX V79 so active hardware threads stay <= 6. Pure-HVX dispatches park
  // the master on a futex and use all 6 HVX workers for full DRAM bandwidth.
  bool needs_master = task->ring_vtcm_bytes > 0 ||
                      task->pipelined_workgroups || task->serviced_hmx;
  uint32_t workers = 1;
  task->slice_bytes = vtcm_bytes;
  if (use_team) {
    if (sched->num_in_flight > 0 && sched->team_master_spin != needs_master) {
      hexa_cmd_buf_sched_drain(sched);
    }
    uint32_t team_workers = hexagon_rt_team_workers(sched->team);
    uint32_t max_workers =
        (needs_master && team_workers > 5) ? 5 : team_workers;
    workers = workgroups < max_workers ? (uint32_t)workgroups : max_workers;
    if (vtcm_bytes == HEXAGON_RT_VTCM_PARTITION_ALL) {
      workers = 1;
      task->slice_bytes = sched->vtcm_pool_size - task->shared_bytes;
    } else if (vtcm_bytes) {
      task->slice_bytes = (vtcm_bytes + 2047) & ~(size_t)2047;
      size_t slices =
          (sched->vtcm_pool_size - task->shared_bytes) / task->slice_bytes;
      if (workers > slices)
        workers = (uint32_t)slices;
    }
    // When the worker team is capped below HEXAGON_RT_TEAM_WORKERS (e.g., 5
    // workers on 6-HVX V79), keep the full 6-slice VTCM reservation when it
    // fits so compiler-planned shared-scratch and ring offsets stay in bounds.
    uint32_t vtcm_slices = workers;
    if (workers == max_workers && max_workers < HEXAGON_RT_TEAM_WORKERS &&
        task->slice_bytes &&
        task->shared_bytes + task->slice_bytes * HEXAGON_RT_TEAM_WORKERS <=
            sched->vtcm_pool_size) {
      vtcm_slices = HEXAGON_RT_TEAM_WORKERS;
    }
    vtcm_bytes = task->shared_bytes + task->slice_bytes * vtcm_slices;
  } else {
    if (vtcm_bytes != HEXAGON_RT_VTCM_PARTITION_ALL)
      vtcm_bytes += task->shared_bytes;
    // Legacy HMX and internally threaded code needs the master/pool's HVX
    // contexts. No team worker may retain one while that code runs.
    hexa_cmd_buf_sched_drain(sched);
    if (sched->team_active) {
      hexagon_rt_team_end(sched->team);
      sched->team_active = false;
    }
  }
  // Persistent storage lies in a workgroup's partition: a dispatch declaring
  // less VTCM than it keeps would reach into its neighbour's.
  size_t room = use_team ? task->slice_bytes
                : vtcm_bytes == HEXAGON_RT_VTCM_PARTITION_ALL
                    ? sched->vtcm_pool_size - task->shared_bytes
                    : vtcm_bytes - task->shared_bytes;
  if (task->persistent_bytes > room) {
    FARF(ERROR,
         "HEXAGON-DISPATCH-RESOURCES-VIOLATION name=%s persistent=%llu "
         "partition=%llu",
         name, (unsigned long long)task->persistent_bytes,
         (unsigned long long)room);
    hexa_cmd_buf_release_paged(task);
    profiler_measurement_finish_and_record(prof_record);
    return AEE_EBADPARM;
  }

  // Wait until the partition can be carved out of the pool.
  while (!hexagon_rt_try_acquire_vtcm_partition(
      vtcm_bytes, task->func_name, &sched->vtcm_spare, &task->vtcm_partition)) {
    size_t vtcm_free = sched->vtcm_pool_size - sched->vtcm_in_use;
    if (vtcm_free >= task->vtcm_partition.size) {
      FARF(RUNTIME_HIGH,
           "HEXAGON-RUNTIME-WARNING: VTCM fragmented, no contiguous %llu "
           "bytes for %s although %llu bytes are free",
           (unsigned long long)task->vtcm_partition.size, name,
           (unsigned long long)vtcm_free);
    }
    if (sched->num_in_flight == 0) {
      // Nothing of this command buffer holds VTCM anymore, but it still does
      // not fit: someone else holds VTCM.
      FARF(ERROR,
           "HEXAGON-RUNTIME-ERROR: no contiguous %llu bytes of VTCM for %s "
           "although no dispatch is in flight",
           (unsigned long long)task->vtcm_partition.size, name);
      hexa_cmd_buf_release_paged(task);
      profiler_measurement_finish_and_record(prof_record);
      return AEE_ENOMEMORY;
    }
    // wait for another task to free up some VTCM
    hexa_cmd_buf_sched_wait_one(sched);
  }
  sched->vtcm_in_use += task->vtcm_partition.size;
  task->vtcm_partition.shared_base = task->vtcm_partition.base;
  task->vtcm_partition.shared_size =
      (use_team && task->ring_vtcm_bytes)
          ? (task->vtcm_partition.size - task->ring_vtcm_bytes)
          : task->shared_bytes;
  task->vtcm_partition.persistent_base =
      task->vtcm_partition.base ? task->vtcm_partition.base + task->shared_bytes
                                : NULL;
  task->vtcm_partition.persistent_size = task->persistent_bytes;
  task->vtcm_partition.front = task->shared_bytes;

  // Direct HMX and internally threaded code runs on the master with the
  // team parked. Serviced HMX calls can instead run from team workgroups.
  if (!use_team) {
    profiler_measurement_finish_and_record(prof_record);
    // Direct HMX code may load another read-out config than the service's.
    if (uses_hmx)
      hexagon_runtime_hmx_forget_read_config();
    task->state = hexa_cmd_buf_run_dispatch(task);
    hexa_cmd_buf_finish_dispatch(sched, task_idx);
    // finish_dispatch has moved the error code to the sched state
    return sched->status;
  }

  if (!sched->team_active) {
    hexagon_rt_team_begin(sched->team);
    sched->team_active = true;
  }
  task->workgroups_left =
      task->pipelined_workgroups ? workers : (uint32_t)workgroups;
  task->profile_started = 0;
  task->kernel_record = NULL;
  if (task->dispatch_state.prof_context) {
    for (uint32_t w = 0; w < HEXAGON_RT_TEAM_WORKERS; ++w) {
      profiler_call_begin(&task->worker_calls[w],
                          task->dispatch_state.prof_context,
                          task->command_index);
      profiler_call_set_worker(&task->worker_calls[w], w);
    }
  }
  // Do not zero the completion window here: a large aggregate assignment can
  // take an HVX context on the master. Submit initializes it with scalar
  // stores.
  task->team_task.run = hexa_cmd_buf_run_workgroup;
  task->team_task.prepare =
      task->pipelined_workgroups ? hexa_cmd_buf_run_workgroup : NULL;
  task->team_task.finish =
      task->pipelined_workgroups ? hexa_cmd_buf_finish_worker : NULL;
  task->team_task.ring_prepare =
      task->ring_vtcm_bytes ? hexa_cmd_buf_ring_prepare : NULL;
  task->team_task.ring.base =
      task->ring_vtcm_bytes && task->vtcm_partition.shared_base
          ? task->vtcm_partition.shared_base +
                (use_team
                     ? (task->vtcm_partition.size - task->ring_vtcm_bytes)
                     : (size_t)task->ring_vtcm_offset)
          : NULL;
  task->team_task.ring.cap = task->ring_vtcm_bytes;
  task->team_task.context = task;
  task->team_task.workgroups = (uint32_t)workgroups;
  task->team_task.workers = workers;
  task->team_task.ordered = task->ordered_workgroups;
  task->team_task.spin_master = needs_master && workers <= 5;
  sched->team_master_spin = needs_master;
  task->state = HEXA_CMD_BUF_TASK_RUNNING;
  task->in_flight = true;
  ++sched->num_in_flight;
  hexagon_rt_team_submit(sched->team, &task->team_task);
  if (!needs_master && task->num_paged && workers > 1)
    hexa_cmd_buf_prefetch_constant(bufs, task);
  profiler_measurement_finish_and_record(prof_record);
  return AEE_SUCCESS;
}

/**
 * @brief Execute barrier command buffer entry: wait until all dispatches in
 *        flight have completed.
 * @param[in,out] sched scheduler state
 * @param[in,out] cmd_buf_data pointer to pointer to serialized barrier command
 *                data, updated by amount of processed data
 * @param[in,out] cmd_buf_size pointer to size of serialized command buffer
 *                data, updated by amount of processed data
 * @retval AEE_SUCCESS for success
 */
static int hexa_cmd_buf_exec_barrier(hexa_cmd_buf_sched_t *sched,
                                     const uint8_t **cmd_buf_data,
                                     int *cmd_buf_size) {
  READ_SERIALIZED(*cmd_buf_data, *cmd_buf_size,
                  hexagon_rt_arm_dsp_cmd_barrier_t, cmd_barrier)
  (void)cmd_barrier;
  hexa_cmd_buf_sched_drain(sched);
  return AEE_SUCCESS;
}

/**
 * @brief Execute copy command buffer entry.
 * @param[in,out] cmd_buf_data pointer to pointer to serialized copy command
 *                data, updated by amount of processed data
 * @param[in,out] cmd_buf_size pointer to size of serialized command buffer
 *                data, updated by amount of processed data
 * @param[in] bufs the execution's binding table and mappings
 * @retval AEE_SUCCESS for success
 */
static int hexa_cmd_buf_exec_copy(const uint8_t **cmd_buf_data,
                                  int *cmd_buf_size,
                                  const hexa_cmd_buf_bufs_t *bufs) {
  READ_SERIALIZED(*cmd_buf_data, *cmd_buf_size, hexagon_rt_arm_dsp_cmd_copy_t,
                  cmd_copy)
  hexa_cmd_buf_res_buf_t src = {};
  int err = hexa_cmd_buf_resolve(&cmd_copy->src, bufs, &src);
  if (err != AEE_SUCCESS) {
    return err;
  }
  hexa_cmd_buf_res_buf_t dest = {};
  err = hexa_cmd_buf_resolve(&cmd_copy->trgt, bufs, &dest);
  if (err != AEE_SUCCESS) {
    return err;
  }

  // Copies hold their buffers for the execution; only constants page.
  if (!src.dsp_vaddr || !dest.dsp_vaddr) {
    return AEE_EBADITEM;
  }
  // copy data (cache maintenance is done for whole command buffer)
  hexa_cmd_buf_copy_bytes(dest.dsp_vaddr + dest.offset,
                          src.dsp_vaddr + src.offset,
                          dest.length < src.length ? dest.length : src.length);
  return AEE_SUCCESS;
}

/**
 * @brief Execute fill command buffer entry.
 * @param[in,out] cmd_buf_data pointer to pointer to serialized fill command
 *                data, updated by amount of processed data
 * @param[in,out] cmd_buf_size pointer to size of serialized command buffer
 *                data, updated by amount of processed data
 * @param[in] bufs the execution's binding table and mappings
 * @retval AEE_SUCCESS for success
 */
static int hexa_cmd_buf_exec_fill(const uint8_t **cmd_buf_data,
                                  int *cmd_buf_size,
                                  const hexa_cmd_buf_bufs_t *bufs) {
  READ_SERIALIZED(*cmd_buf_data, *cmd_buf_size, hexagon_rt_arm_dsp_cmd_fill_t,
                  cmd_fill)
  hexa_cmd_buf_res_buf_t dest = {};
  int err = hexa_cmd_buf_resolve(&cmd_fill->trgt, bufs, &dest);
  if (err != AEE_SUCCESS) {
    return err;
  }
  // Fills hold their buffer for the execution; only constants page.
  if (!dest.dsp_vaddr) {
    return AEE_EBADITEM;
  }

  // fill buffer with pattern (cache maintenance is done for whole command
  // buffer), eight bytes a store: a byte at a time took about 10 ns a byte.
  // A pattern of 1, 2 or 4 bytes, as IREE's, repeats within each word.
  // Stores fill the first bytes, a whole number of patterns; each copy then
  // doubles them: stores alone wrote 5.5 GB/s, each line read first (the
  // 0.8 MB a SigLIP layer pads its heads to took 144 us, three times).
  const uint8_t *pattern = cmd_fill->pattern;
  const uint8_t pattern_length = cmd_fill->pattern_length;
  if (pattern_length != 1 && pattern_length != 2 && pattern_length != 4) {
    return AEE_EBADITEM;
  }
  uint8_t *bytes = dest.dsp_vaddr + dest.offset;
  const uint64_t filled = cmd_fill->trgt.length;
  const uint64_t length = filled < HEXA_CMD_BUF_DMA_COPY_BYTES
                              ? filled
                              : HEXA_CMD_BUF_DMA_COPY_BYTES;
  uint64_t i = 0;
  for (; i < length && ((uintptr_t)(bytes + i) & 7) != 0; ++i) {
    bytes[i] = pattern[i % pattern_length];
  }
  uint64_t word = 0;
  for (int b = 0; b < 8; ++b) {
    word |= (uint64_t)pattern[(i + b) % pattern_length] << (8 * b);
  }
  for (; i + 8 <= length; i += 8) {
    *(uint64_t *)(bytes + i) = word;
  }
  for (; i < length; ++i) {
    bytes[i] = pattern[i % pattern_length];
  }
  for (uint64_t done = length; done < filled;) {
    uint64_t step = filled - done < done ? filled - done : done;
    hexa_cmd_buf_copy_bytes(bytes + done, bytes, step);
    done += step;
  }
  return AEE_SUCCESS;
}

/**
 * @brief Walk the command buffer and execute or schedule its commands.
 * @param[in,out] sched scheduler state
 * @param[in] cmd_buf_data pointer to serialized command buffer data
 * @param[in] cmd_buf_size size of serialized command buffer data
 * @param[in] bufs the execution's binding table and mappings
 * @param[in] prof_context profiler context if tracing enabled, NULL otherwise
 * @retval AEE_SUCCESS for success
 *
 * Dispatches may still be in flight when this function returns.
 * Stops once a dispatch has failed and returns its error.
 */
static int hexa_cmd_buf_walk_cmds(hexa_cmd_buf_sched_t *sched,
                                  const uint8_t **io_data, int *io_size,
                                  uint32_t *io_idx, uint32_t num_entries,
                                  const hexa_cmd_buf_bufs_t *bufs,
                                  hexagon_rt_prof_context_t *prof_context) {
  const uint8_t *cmd_buf_data = *io_data;
  int cmd_buf_size = *io_size;
  uint64_t slice_start = HAP_perf_get_qtimer_count();
  for (uint32_t idx_entry = *io_idx; idx_entry < num_entries; ++idx_entry) {
    // skip the rest of the command buffer once a dispatch has failed
    if (sched->status != AEE_SUCCESS) {
      return sched->status;
    }
    PEEK_SERIALIZED(cmd_buf_data, cmd_buf_size, hexagon_rt_arm_dsp_cmd_base_t,
                    cmd_base)
    switch ((hexagon_rt_arm_dsp_cmd_type_enum_t)cmd_base->cmd_type) {

    case HEXAGON_RT_ARM_DSP_CMD_DISPATCH: {
      // profiled by a SCHEDULE zone inside
      int err = hexa_cmd_buf_exec_dispatch(sched, &cmd_buf_data, &cmd_buf_size,
                                           bufs, idx_entry, prof_context);
      if (err != AEE_SUCCESS) {
        return err;
      }
      break;
    }

    case HEXAGON_RT_ARM_DSP_CMD_BARRIER: {
      hexagon_rt_prof_record_t *prof_record =
          profiler_measurement_start(prof_context, BARRIER, NULL);
      int err = hexa_cmd_buf_exec_barrier(sched, &cmd_buf_data, &cmd_buf_size);
      profiler_measurement_finish_and_record(prof_record);
      if (err != AEE_SUCCESS) {
        return err;
      }
      if (!prof_context && (idx_entry + 1) < num_entries &&
          (HAP_perf_get_qtimer_count() - slice_start) >=
              HEXAGON_DSP_PM_QOS_SLICE_TICKS) {
        *io_data = cmd_buf_data;
        *io_size = cmd_buf_size;
        *io_idx = idx_entry + 1;
        return HEXAGON_DSP_YIELD_STATUS;
      }
      break;
    }

    // Copies and fills use no VTCM and are independent of the dispatches in
    // flight (commands between barriers are), so the master runs them inline.
    case HEXAGON_RT_ARM_DSP_CMD_COPY: {
      hexagon_rt_prof_record_t *prof_record =
          profiler_measurement_start(prof_context, COPY, NULL);
      int err = hexa_cmd_buf_exec_copy(&cmd_buf_data, &cmd_buf_size, bufs);
      profiler_measurement_finish_and_record(prof_record);
      if (err != AEE_SUCCESS) {
        return err;
      }
      break;
    }

    case HEXAGON_RT_ARM_DSP_CMD_FILL: {
      hexagon_rt_prof_record_t *prof_record =
          profiler_measurement_start(prof_context, FILL, NULL);
      int err = hexa_cmd_buf_exec_fill(&cmd_buf_data, &cmd_buf_size, bufs);
      profiler_measurement_finish_and_record(prof_record);
      if (err != AEE_SUCCESS) {
        return err;
      }
      break;
    }

    default:
      FARF(
          RUNTIME_HIGH,
          "HEXAGON-RUNTIME-ERROR: unknown/invalid command in command buffer\n");
      return AEE_EBADITEM;
    }
  }

  return AEE_SUCCESS;
}

// The team, the VTCM pool and HMX's read-out config serve one execution at a
// time, which the host's calls may not keep to: refuse a second one.
static uint32_t executing;

static int hexa_cmd_buf_enter(void) {
  uint32_t idle = 0;
  if (!__atomic_compare_exchange_n(&executing, &idle, 1, false,
                                   __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
    FARF(ERROR, "HEXAGON-RUNTIME-ERROR: a command buffer executes while "
                "another one does");
    return AEE_EBADSTATE;
  }
  return AEE_SUCCESS;
}

/**
 * @brief Execute the commands of a command buffer (without cache maintenance).
 * @param[in] cmd_buf_data pointer to serialized command buffer data
 * @param[in] cmd_buf_size size of serialized command buffer data
 * @param[in] bufs the execution's binding table and mappings
 * @param[in] max_concurrent max. number of dispatches executing at the same
 *                           time, 1 for sequential execution on this thread
 * @param[in] prof_context profiler context if tracing enabled, NULL otherwise
 * @retval AEE_SUCCESS for success
 *
 * The calling thread (the master) walks the command buffer. Dispatches that
 * do not use HMX are submitted to the AsyncRuntime worker threads as soon as
 * an execution slot and their VTCM partition are available; HMX dispatches
 * run on the master, which holds the HMX lock.
 * All dispatches have completed when this function returns, also on error.
 */
static int hexa_cmd_buf_exec_cmds(const uint8_t **io_data, int *io_size,
                                  uint32_t *io_idx, uint32_t num_entries,
                                  const hexa_cmd_buf_bufs_t *bufs,
                                  uint32_t max_concurrent,
                                  hexagon_rt_team_t *team,
                                  hexagon_rt_prof_context_t *prof_context) {
  if (max_concurrent < 1) {
    max_concurrent = 1;
  }
  // HMX may have lost its state between calls.
  hexagon_runtime_hmx_forget_read_config();
  hexa_cmd_buf_sched_t sched = {
      .max_concurrent = max_concurrent,
      .team = team,
      .tasks = NULL,
      .num_in_flight = 0,
      // Also binds the VTCM pool and the HMX lock to this thread before any
      // worker exists.
      .vtcm_pool_size = hexagon_rt_vtcm_pool_size(),
      .vtcm_in_use = 0,
      .vtcm_spare = {.base = NULL, .size = 0},
      .status = AEE_SUCCESS,
  };

  // Allocate the task slots, one per dispatch that can execute at the same
  // time. HAP_malloc does not guarantee the alignment of the tasks,
  // over-allocate.
  const size_t task_align = HEXAGON_BIG_ALIGNOF(hexa_cmd_buf_task_t);
  uint8_t *tasks_allocation = NULL;
  int err =
      HAP_malloc(max_concurrent * sizeof(hexa_cmd_buf_task_t) + task_align,
                 (void **)&tasks_allocation);
  if (err != AEE_SUCCESS) {
    return err;
  }
  if (!tasks_allocation) {
    return AEE_ENOMEMORY;
  }
  // need to give it the aligned ptr, since the allocated ptr may not be
  // correctly aligned
  sched.tasks = (hexa_cmd_buf_task_t *)HEXAGON_ALIGN_SIZE_FOR_TYPE(
      (uintptr_t)tasks_allocation, hexa_cmd_buf_task_t);
  for (uint32_t idx = 0; idx < max_concurrent; ++idx) {
    memset(&sched.tasks[idx], 0, sizeof(sched.tasks[idx]));
  }

  err = hexa_cmd_buf_walk_cmds(&sched, io_data, io_size, io_idx, num_entries,
                               bufs, prof_context);

  // wait fial all outstanding tasks to complete
  hexa_cmd_buf_sched_drain(&sched);
  hexagon_rt_free_vtcm_spare(&sched.vtcm_spare);
  // report dispatches that failed after the last command was walked
  if (err == AEE_SUCCESS) {
    // dont override another error from walking the cmd buffer
    err = sched.status;
  }

  if (sched.team_active)
    hexagon_rt_team_end(sched.team);
  for (uint32_t idx = 0; idx < max_concurrent; ++idx) {
    HAP_free(sched.tasks[idx].dispatch_arrays);
  }
  HAP_free(tasks_allocation);
  return err;
}

/**
 * @brief Execute command buffer.
 * @param[in] command_buffer command buffer to execute
 * @param[in] bind_tab_data pointer to serialized binding table data
 * @param[in] bind_tab_size size of serialized binding table data
 * @param[in] prof_context profiler context if tracing enabled, NULL otherwise
 * @retval AEE_SUCCESS for success
 *
 * Cache maintenance is done once for the whole command buffer: all buffers
 * (binding table entries and direct buffer references) but read-only
 * constants are invalidated before the first command and flushed after the
 * last one. The commands in between
 * all run on the DSP and thus share the same view of the caches.
 *
 * Each file descriptor is acquired from the session's residency cache once for
 * the execution, not per command: mapping and unmapping around every dispatch
 * cost about 1.9 ms of a decode step with a few hundred dispatches. The cache
 * keeps the mappings across executions.
 *
 * An execution whose buffers do not fit the residency budget together, as a
 * model's weights larger than the DSP's address space, holds only the buffers
 * its commands write. Its constants are paged: a dispatch holds those it reads
 * while it runs, and for room, the cache unmaps the allocation the execution
 * reads again last. Since executions repeat, that maps the fewest bytes a
 * loop over more than fits can. Unmapping the least recently used maps far
 * more: an allocation holds one kind of weight of several layers, so a layer
 * reads several allocations, which get unmapped between their reads.
 */
static int
hexa_cmd_buf_exec_buf(hexagon_dsp_command_buffer_t *command_buffer,
                      const uint8_t *bind_tab_data, int bind_tab_size,
                      hexagon_rt_prof_context_t *prof_context) {
  READ_SERIALIZED(bind_tab_data, bind_tab_size,
                  hexagon_rt_arm_dsp_binding_tab_t, bind_tab_header);
  uint32_t bind_tab_num_ent = bind_tab_header->num_entries;
  if (bind_tab_size < bind_tab_num_ent * sizeof(hexagon_rt_arm_dsp_binding_t)) {
    return AEE_EINCOMPLETEITEM;
  }
  hexa_cmd_buf_bufs_t bufs = {
      .bind_tab = (const hexagon_rt_arm_dsp_binding_t *)bind_tab_data,
      .bind_tab_num_ent = bind_tab_num_ent,
      .residency = hexagon_dsp_get_residency(command_buffer->rpc_handle),
      .const_reads = command_buffer->const_reads,
      .const_read_cmds = command_buffer->const_read_cmds,
      .num_const_reads = command_buffer->num_const_reads,
  };
  const uint8_t *walk_data = NULL;
  int walk_size = 0;
  uint32_t walk_idx = 0;
  uint32_t walk_num_entries = 0;
  int err = AEE_SUCCESS;

  if (command_buffer->resume_active) {
    bufs.mappings = (hexa_cmd_buf_mapping_t *)command_buffer->resume_mappings;
    bufs.num_mappings = command_buffer->resume_num_mappings;
    walk_data = command_buffer->resume_next_data;
    walk_size = command_buffer->resume_next_size;
    walk_idx = command_buffer->resume_next_idx;
    walk_num_entries = command_buffer->resume_num_entries;
    command_buffer->resume_active = false;
    command_buffer->resume_mappings = NULL;
    command_buffer->resume_num_mappings = 0;
  } else {
    const uint8_t *hdr_data = command_buffer->cmd_buf_data;
    int hdr_size = (int)command_buffer->cmd_buf_size;
    READ_SERIALIZED(hdr_data, hdr_size, hexagon_rt_arm_dsp_cmd_buf_t, cmd_buf);
    walk_data = hdr_data;
    walk_size = hdr_size;
    walk_idx = 0;
    walk_num_entries = cmd_buf->num_entries;

    uint32_t max_mappings = bind_tab_num_ent + command_buffer->num_direct_bufs +
                            command_buffer->num_const_bufs;
    if (max_mappings > 0) {
      err = HAP_malloc(max_mappings * sizeof(hexa_cmd_buf_mapping_t),
                       (void **)&bufs.mappings);
      if (err != AEE_SUCCESS) {
        return err;
      }
      if (!bufs.mappings) {
        return AEE_ENOMEMORY;
      }
    }

    hexagon_rt_prof_record_t *prof_invalidate_record =
        profiler_measurement_start(prof_context, MEMORY_MANAGEMENT, NULL);
    bool start_paged =
        __atomic_load_n(&command_buffer->pages_constants, __ATOMIC_RELAXED);
    if (!start_paged && command_buffer->num_const_bufs > 0) {
      uint64_t budget = hexagon_dsp_residency_get_budget(bufs.residency);
      uint64_t const_bytes = 0;
      for (uint32_t idx = 0; idx < command_buffer->num_const_bufs; ++idx) {
        if (command_buffer->const_bufs[idx].fd != -1) {
          const_bytes += command_buffer->const_bufs[idx].alloc_size;
        }
      }
      if (budget > 0 && const_bytes > budget) {
        start_paged = true;
        __atomic_store_n(&command_buffer->pages_constants, true,
                         __ATOMIC_RELAXED);
      }
    }
    for (int attempt = start_paged ? 1 : 0; attempt < 2; ++attempt) {
      // The second attempt pages the constants: each dispatch that reads one
      // holds it.
      bool page = attempt == 1;
      hexa_cmd_buf_unmap_all(&bufs);
      err = hexa_cmd_buf_map_all(&bufs, bufs.bind_tab, bind_tab_num_ent, false);
      if (err == AEE_SUCCESS) {
        err = hexa_cmd_buf_map_all(&bufs, command_buffer->direct_bufs,
                                   command_buffer->num_direct_bufs, false);
      }
      if (err == AEE_SUCCESS) {
        err = hexa_cmd_buf_map_all(&bufs, command_buffer->const_bufs,
                                   command_buffer->num_const_bufs, page);
      }
      if (err != AEE_EWOULDBLOCK) {
        if (page && err == AEE_SUCCESS) {
          __atomic_store_n(&command_buffer->pages_constants, true,
                           __ATOMIC_RELAXED);
        }
        break;
      }
      __atomic_store_n(&command_buffer->pages_constants, true,
                       __ATOMIC_RELAXED);
    }
    if (err == AEE_EWOULDBLOCK) {
      err = hexa_cmd_buf_residency_exceeded("command buffer");
    }
    if (err == AEE_SUCCESS) {
      err = hexa_cmd_buf_clean(&bufs, command_buffer->direct_bufs,
                               command_buffer->num_direct_bufs, false, true);
    }
    profiler_measurement_finish_and_record(prof_invalidate_record);
    if (err != AEE_SUCCESS) {
      hexa_cmd_buf_unmap_all(&bufs);
      HAP_free(bufs.mappings);
      return err;
    }
  }

  err = hexa_cmd_buf_enter();
  if (err == AEE_SUCCESS) {
    err = hexa_cmd_buf_exec_cmds(
        &walk_data, &walk_size, &walk_idx, walk_num_entries, &bufs,
        hexagon_dsp_get_max_concurrent_dispatches(command_buffer->rpc_handle),
        hexagon_dsp_get_worker_team(command_buffer->rpc_handle), prof_context);
    __atomic_store_n(&executing, 0, __ATOMIC_RELEASE);
  }

  if (err == HEXAGON_DSP_YIELD_STATUS) {
    command_buffer->resume_active = true;
    command_buffer->resume_next_idx = walk_idx;
    command_buffer->resume_num_entries = walk_num_entries;
    command_buffer->resume_next_data = walk_data;
    command_buffer->resume_next_size = walk_size;
    command_buffer->resume_mappings = bufs.mappings;
    command_buffer->resume_num_mappings = bufs.num_mappings;
    return HEXAGON_DSP_YIELD_STATUS;
  }

  // flush cache of all buffers used by the command buffer, also on error to
  // publish whatever has been written so far
  hexagon_rt_prof_record_t *prof_flush_record =
      profiler_measurement_start(prof_context, MEMORY_MANAGEMENT, NULL);
  int err_flush =
      hexa_cmd_buf_clean(&bufs, command_buffer->direct_bufs,
                         command_buffer->num_direct_bufs, true, false);
  hexa_cmd_buf_unmap_all(&bufs);
  HAP_free(bufs.mappings);
  profiler_measurement_finish_and_record(prof_flush_record);

  return err != AEE_SUCCESS ? err : err_flush;
}

/**
 * @brief Execute a command buffer.
 * @param[in] rpc_handle handle of DSP RPC session
 * @param[in] command_buffer_handle handle of the command buffer
 * @param[in] binding_table_data serialized binding table used to resolve
 * buffer references
 * @param[in] binding_table_size size in bytes of serialized binding_table_data
 * (includes header and entries)
 * @retval AEE_SUCCESS for success
 */
int hexagon_dsp_command_buffer_execute(remote_handle64 rpc_handle,
                                       int64 command_buffer_handle,
                                       const uint8 *binding_table_data,
                                       int binding_table_size) {
  hexagon_dsp_command_buffer_t *command_buffer =
      (hexagon_dsp_command_buffer_t *)command_buffer_handle;
  int err = hexa_cmd_buf_exec_buf(command_buffer, binding_table_data,
                                  binding_table_size, NULL);
  return err;
}

/**
 * @brief Execute a command buffer while logging profiler information. The PMU
 * counters are not isolated when executing multiple command buffers at once and
 * will output garbage!
 * This rpc is duplicated in order to manage how NULL is controlled without
 * relying on the RPC mechanism (crashes when passing NULL).
 * Additionally, profiler buffer sizing is manually incremented during command
 * buffer creation, while the actual number of measurement zones is defined on
 * the DSP side. Any change to the profiler must be reflected on both sides!
 * @param[in] rpc_handle handle of DSP RPC session
 * @param[in] command_buffer_handle handle of the command buffer
 * @param[in] binding_table_data serialized binding table used to resolve
 * buffer references
 * @param[in] binding_table_size size in bytes of serialized binding_table_data
 * (includes header and entries)
 * @param[out] performance_log_data serialized performance log
 * @param[in] performance_log_size size in bytes of performance_log_data
 * (includes header and records)
 * @retval AEE_SUCCESS for success
 */
int hexagon_dsp_command_buffer_execute_profiler(remote_handle64 rpc_handle,
                                                int64 command_buffer_handle,
                                                const uint8 *binding_table_data,
                                                int binding_table_size,
                                                uint8 *performance_log_data,
                                                int performance_log_size) {
  hexagon_dsp_command_buffer_t *command_buffer =
      (hexagon_dsp_command_buffer_t *)command_buffer_handle;

  if (!performance_log_data) {
    FARF(
        RUNTIME_HIGH,
        "HEXAGON-RUNTIME-ERROR: Missing performance log, stopping execution\n");
    return AEE_EBADPARM;
  }

  const uint64_t log_size = (uint64_t)performance_log_size;
  READ_SERIALIZED_MUT(performance_log_data, performance_log_size,
                      hexagon_rt_prof_header_t, profiler_header)

  const uint64_t records_end =
      sizeof(hexagon_rt_prof_header_t) +
      (uint64_t)profiler_header->num_records * sizeof(hexagon_rt_prof_record_t);
  if (log_size < records_end) {
    return AEE_EINCOMPLETEITEM;
  }
  // The zone rows: 8-aligned uint64_t after the records.
  if (profiler_header->counter_count &&
      (profiler_header->counter_count > HEXAGON_PROFILER_MAX_COUNTERS ||
       profiler_header->counter_rows_offset < records_end ||
       profiler_header->counter_rows_offset % sizeof(uint64_t) ||
       log_size < profiler_header->counter_rows_offset +
                      (uint64_t)profiler_header->counter_row_count *
                          profiler_header->counter_count * sizeof(uint64_t))) {
    return AEE_EINCOMPLETEITEM;
  }
  hexagon_rt_prof_record_t *profiler_records =
      (hexagon_rt_prof_record_t *)performance_log_data;

#if defined(IREE_HAL_HEXAGON_ENABLE_PROFILER)
  // Setting the PMU unit, note that this assumes only one command buffer is
  // being executed at once!
  qurt_pmu_enable(0); // Reset PMU registers
  hexagon_pmu_configure(&profiler_header->pmu_event_ids);
  qurt_pmu_enable(1);
#endif

  hexagon_rt_prof_context_t prof_context;
  profiler_context_init(profiler_header, profiler_records, &prof_context);

  hexagon_rt_prof_record_t *prof_record =
      profiler_measurement_start(&prof_context, DSP_EXECUTION, NULL);

  int err = hexa_cmd_buf_exec_buf(command_buffer, binding_table_data,
                                  binding_table_size, &prof_context);

  profiler_measurement_finish_and_record(prof_record);

  profiler_context_deinit(&prof_context);

  return err;
}
