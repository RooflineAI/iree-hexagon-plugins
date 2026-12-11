// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/dsp/residency.h"

#include <stdlib.h>

#include "AEEStdErr.h"
#include "HAP_farf.h"
#include "HAP_mem.h"
#include "qurt.h"

/// a mapped allocation
typedef struct hexa_residency_entry_s {
  int fd;
  uint64_t size;
  uint8_t *vaddr;
  /// number of acquires not released yet
  uint32_t ref_count;
  /// value of the use counter at the last acquire, for LRU
  uint64_t last_use;
} hexa_residency_entry_t;

/// cache state, guarded by mutex
struct hexagon_dsp_residency_s {
  qurt_mutex_t mutex;
  /// set by the host when it opens a session
  uint64_t budget;
  /// sum of the sizes of all entries
  uint64_t mapped_bytes;
  /// sum of the sizes of all entries with ref_count > 0
  uint64_t in_use_bytes;
  /// incremented on each acquire
  uint64_t use_counter;
  hexa_residency_entry_t *entries;
  uint32_t num_entries;
  uint32_t capacity;
};

static hexa_residency_entry_t *
hexa_residency_find(hexagon_dsp_residency_t *residency, int fd) {
  for (uint32_t idx = 0; idx < residency->num_entries; ++idx) {
    if (residency->entries[idx].fd == fd) {
      return &residency->entries[idx];
    }
  }
  return NULL;
}

int hexagon_dsp_cache_clean(const void *addr, uint64_t size, bool flush,
                            bool invalidate) {
  qurt_mem_cache_op_t op;
  if (size >= HEXAGON_DSP_WHOLE_CACHE_BYTES) {
    op = invalidate ? QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL
                    : QURT_MEM_CACHE_FLUSH_ALL;
  } else if (flush) {
    op = invalidate ? QURT_MEM_CACHE_FLUSH_INVALIDATE : QURT_MEM_CACHE_FLUSH;
  } else {
    op = QURT_MEM_CACHE_INVALIDATE;
  }
  // according to doc, the only error is QURT_EVAL - invalid cache type
  return qurt_mem_cache_clean((qurt_addr_t)addr, size, op, QURT_MEM_DCACHE) ==
                 QURT_EOK
             ? AEE_SUCCESS
             : AEE_EFAILED;
}

/// Unmap an entry (ref_count must be 0) and remove it from the cache.
/// need to hold the mutex
static void hexa_residency_unmap_entry(hexagon_dsp_residency_t *residency,
                                       hexa_residency_entry_t *entry) {
  // Publish what was written, and leave no cache line at the addresses another
  // allocation may be mapped at next.
  hexagon_dsp_cache_clean(entry->vaddr, entry->size, true, true);
  int err = HAP_munmap2(entry->vaddr, entry->size);
  if (err != AEE_SUCCESS) {
    FARF(ERROR, "HEXAGON-RUNTIME-ERROR: HAP_munmap2 of fd %d failed: 0x%x",
         entry->fd, err);
  }
  residency->mapped_bytes -= entry->size;
  // remove, by moving the last entry in its place
  *entry = residency->entries[--residency->num_entries];
}

/// Acquires in future until fd's next one, UINT32_MAX if it has none, and 0
/// for every fd without a future.
static uint32_t
hexa_residency_next_use(const hexagon_dsp_residency_future_t *future, int fd) {
  if (!future) {
    return 0;
  }
  for (uint32_t step = 0; step < future->count; ++step) {
    uint32_t idx = future->next + step;
    if (future->fds[idx < future->count ? idx : idx - future->count] == fd) {
      return step;
    }
  }
  return UINT32_MAX;
}

/// Unmap the entry not in use that future acquires again last, of those the
/// least recently used.
/// @return false if there is none
/// need to hold the mutex
static bool
hexa_residency_evict_one(hexagon_dsp_residency_t *residency,
                         const hexagon_dsp_residency_future_t *future,
                         uint64_t preferred_size) {
  // Pass 0: evict an exact-size unused entry so HAP_mmap2 reuses its VA hole
  // 1-for-1 without fragmenting larger/smaller resident mappings (e.g. head).
  // Pass 1: fall back to general Belady over any unused entry.
  for (int pass = preferred_size ? 0 : 1; pass < 2; ++pass) {
    hexa_residency_entry_t *victim = NULL;
    uint32_t victim_next_use = 0;
    for (uint32_t idx = 0; idx < residency->num_entries; ++idx) {
      hexa_residency_entry_t *entry = &residency->entries[idx];
      if (entry->ref_count != 0) {
        continue;
      }
      if (pass == 0 && entry->size != preferred_size) {
        continue;
      }
      uint32_t next_use = hexa_residency_next_use(future, entry->fd);
      if (!victim || next_use > victim_next_use ||
          (next_use == victim_next_use && entry->last_use < victim->last_use)) {
        victim = entry;
        victim_next_use = next_use;
      }
    }
    if (victim) {
      hexa_residency_unmap_entry(residency, victim);
      return true;
    }
  }
  return false;
}

int hexagon_dsp_residency_create(hexagon_dsp_residency_t **out_residency) {
  hexagon_dsp_residency_t *residency =
      (hexagon_dsp_residency_t *)calloc(1, sizeof(*residency));
  if (!residency) {
    return AEE_ENOMEMORY;
  }
  qurt_mutex_init(&residency->mutex);
  *out_residency = residency;
  return AEE_SUCCESS;
}

void hexagon_dsp_residency_destroy(hexagon_dsp_residency_t *residency) {
  if (!residency) {
    return;
  }
  qurt_mutex_lock(&residency->mutex);
  while (hexa_residency_evict_one(residency, NULL, 0)) {
  }
  // Only entries in use are left: an acquire was never released. Leave them
  // mapped, unmapping could crash a command still using them.
  if (residency->in_use_bytes > 0) {
    FARF(ERROR,
         "HEXAGON-RUNTIME-ERROR: %u buffers (%llu bytes) still in use when "
         "destroying the residency cache",
         (unsigned)residency->num_entries,
         (unsigned long long)residency->in_use_bytes);
  }
  qurt_mutex_unlock(&residency->mutex);
  qurt_mutex_destroy(&residency->mutex);
  free(residency->entries);
  free(residency);
}

int hexagon_dsp_residency_set_budget(hexagon_dsp_residency_t *residency,
                                     uint64_t budget_bytes) {
  if (budget_bytes == 0) {
    return AEE_EBADPARM;
  }
  qurt_mutex_lock(&residency->mutex);
  residency->budget = budget_bytes;
  qurt_mutex_unlock(&residency->mutex);
  return AEE_SUCCESS;
}

uint64_t hexagon_dsp_residency_get_budget(hexagon_dsp_residency_t *residency) {
  qurt_mutex_lock(&residency->mutex);
  uint64_t budget = residency->budget;
  qurt_mutex_unlock(&residency->mutex);
  return budget;
}

/// hexagon_dsp_residency_acquire with the mutex held
static int
hexa_residency_acquire_locked(hexagon_dsp_residency_t *residency, int fd,
                              uint64_t alloc_size,
                              const hexagon_dsp_residency_future_t *future,
                              uint8_t **out_vaddr) {
  hexa_residency_entry_t *entry = hexa_residency_find(residency, fd);
  if (entry) {
    if (entry->ref_count++ == 0) {
      // re-use existing entry
      residency->in_use_bytes += entry->size;
    }
    entry->last_use = ++residency->use_counter;
    *out_vaddr = entry->vaddr;
    return AEE_SUCCESS;
  }
  if (alloc_size == 0) {
    return AEE_EBADPARM;
  }

  // Make room within the budget.
  while (residency->mapped_bytes + alloc_size > residency->budget) {
    if (!hexa_residency_evict_one(residency, future, alloc_size)) {
      // cant evict more: everything is in use
      if (residency->in_use_bytes > 0) {
        // might fit the budget if we could release more
        return AEE_EWOULDBLOCK;
      } else {
        // will never fit budget
        return AEE_ENOMEMORY;
      }
    }
  }

  // make room for another entry in the list if list is full
  if (residency->num_entries == residency->capacity) {
    uint32_t capacity = residency->capacity ? 2 * residency->capacity : 64;
    hexa_residency_entry_t *entries = (hexa_residency_entry_t *)realloc(
        residency->entries, capacity * sizeof(*entries));
    if (!entries) {
      return AEE_ENOMEMORY;
    }
    residency->entries = entries;
    residency->capacity = capacity;
  }

  // The budget is an estimate, the address space may still be exhausted (or
  // fragmented): unmap more and retry.
  void *vaddr = NULL;
  while (true) {
    vaddr =
        HAP_mmap2(NULL, alloc_size, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
    if (vaddr != (void *)-1 && vaddr != NULL) {
      // success
      break;
    }
    // try evicting more due to fragmentation
    if (!hexa_residency_evict_one(residency, future, alloc_size)) {
      FARF(ERROR,
           "HEXAGON-RUNTIME-ERROR: HAP_mmap2 of fd %d (%llu bytes) failed "
           "with %llu bytes mapped, %llu bytes in use",
           fd, (unsigned long long)alloc_size,
           (unsigned long long)residency->mapped_bytes,
           (unsigned long long)residency->in_use_bytes);
      return residency->in_use_bytes > 0 ? AEE_EWOULDBLOCK : AEE_ENOMEMORY;
    }
  }

  entry = &residency->entries[residency->num_entries++];
  *entry = (hexa_residency_entry_t){
      .fd = fd,
      .size = alloc_size,
      .vaddr = (uint8_t *)vaddr,
      .ref_count = 1,
      .last_use = ++residency->use_counter,
  };
  residency->mapped_bytes += alloc_size;
  residency->in_use_bytes += alloc_size;
  *out_vaddr = entry->vaddr;
  return AEE_SUCCESS;
}

int hexagon_dsp_residency_acquire(hexagon_dsp_residency_t *residency, int fd,
                                  uint64_t alloc_size,
                                  const hexagon_dsp_residency_future_t *future,
                                  uint8_t **out_vaddr) {
  qurt_mutex_lock(&residency->mutex);
  int err = hexa_residency_acquire_locked(residency, fd, alloc_size, future,
                                          out_vaddr);
  qurt_mutex_unlock(&residency->mutex);
  return err;
}

void hexagon_dsp_residency_release(hexagon_dsp_residency_t *residency, int fd) {
  qurt_mutex_lock(&residency->mutex);
  hexa_residency_entry_t *entry = hexa_residency_find(residency, fd);
  if (entry && entry->ref_count > 0 && --entry->ref_count == 0) {
    residency->in_use_bytes -= entry->size;
    // no unmap
  }
  // else entry->ref_count was decreased
  // or no-op on releasing an unknown buf
  qurt_mutex_unlock(&residency->mutex);
}

int hexagon_dsp_residency_invalidate_if_mapped(
    hexagon_dsp_residency_t *residency, int fd, uint64_t offset,
    uint64_t length, bool flush) {
  int err = AEE_SUCCESS;
  qurt_mutex_lock(&residency->mutex);
  hexa_residency_entry_t *entry = hexa_residency_find(residency, fd);
  if (entry && length > 0) {
    err = hexagon_dsp_cache_clean(entry->vaddr + offset, length, flush, true);
  }
  qurt_mutex_unlock(&residency->mutex);
  return err;
}

void hexagon_dsp_residency_forget(hexagon_dsp_residency_t *residency, int fd,
                                  bool *out_in_use) {
  *out_in_use = false;
  qurt_mutex_lock(&residency->mutex);
  hexa_residency_entry_t *entry = hexa_residency_find(residency, fd);
  if (entry && entry->ref_count > 0) {
    FARF(ERROR,
         "HEXAGON-RUNTIME-ERROR: host frees fd %d while %u commands use it", fd,
         (unsigned)entry->ref_count);
    *out_in_use = true;
  } else if (entry) {
    hexa_residency_unmap_entry(residency, entry);
  }
  qurt_mutex_unlock(&residency->mutex);
}
