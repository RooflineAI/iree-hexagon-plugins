// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "llm/media.h"

#include <inttypes.h>
#include <string.h>

iree_status_t iree_llm_media_expand(const int64_t *tokens,
                                    iree_host_size_t token_count,
                                    int64_t placeholder, iree_host_size_t count,
                                    iree_allocator_t allocator,
                                    int64_t **out_tokens,
                                    iree_host_size_t *out_count) {
  *out_tokens = NULL;
  *out_count = 0;
  iree_host_size_t position = 0, found = 0;
  for (iree_host_size_t i = 0; i < token_count; ++i) {
    if (tokens[i] == placeholder) {
      position = i;
      ++found;
    }
  }
  if (found != 1) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "the prompt holds the placeholder token %" PRId64
                            " %zu times, not once",
                            placeholder, found);
  }
  if (count == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "the media has no embeddings");
  }
  const iree_host_size_t expanded_count = token_count - 1 + count;
  int64_t *expanded = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      allocator, expanded_count, sizeof(int64_t), (void **)&expanded));
  memcpy(expanded, tokens, position * sizeof(int64_t));
  for (iree_host_size_t i = 0; i < count; ++i)
    expanded[position + i] = placeholder;
  memcpy(expanded + position + count, tokens + position + 1,
         (token_count - position - 1) * sizeof(int64_t));
  *out_tokens = expanded;
  *out_count = expanded_count;
  return iree_ok_status();
}
