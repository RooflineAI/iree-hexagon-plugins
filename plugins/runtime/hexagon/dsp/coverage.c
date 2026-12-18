// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Coverage builds only (--//plugins/runtime/hexagon:coverage).

#include "coverage.h"

#include <stddef.h>
#include <sys/types.h>

#include "HAP_farf.h"
#include "hexagon/arm_dsp/page_size.h"

// From the Hexagon tools' profiler/InstrProfilingAPI.h: writes the counters to
// the file named in -fprofile-instr-generate=<file>, appending if it exists,
// and resets them. Returns 0 on success.
int llvm_stop_profile(void);

void hexagon_dsp_coverage_write(void) {
  if (llvm_stop_profile() != 0) {
    FARF(ERROR, "writing the coverage profile failed");
  }
}

// The profile runtime calls the libc functions below, which the DSP's user
// process doesn't provide or doesn't allow, so loading the skel would fail on
// an undefined or forbidden symbol.

int getpagesize(void) { return HEXAGON_RT_ARM_DSP_PAGE_SIZE; }

// The DSP has no environment. The profile runtime only uses this to pass the
// profile file name on to child processes, which the DSP doesn't have.
int setenv(const char *name, const char *value, int overwrite) {
  (void)name;
  (void)value;
  (void)overwrite;
  return 0;
}

// The profile runtime maps memory only in its continuous and merge modes,
// which the profile file name doesn't request. Writing the profile itself
// uses stdio.
void *mmap(void *addr, size_t length, int prot, int flags, int fd,
           off_t offset) {
  (void)addr;
  (void)length;
  (void)prot;
  (void)flags;
  (void)fd;
  (void)offset;
  return (void *)-1; // MAP_FAILED
}

int munmap(void *addr, size_t length) {
  (void)addr;
  (void)length;
  return -1;
}
