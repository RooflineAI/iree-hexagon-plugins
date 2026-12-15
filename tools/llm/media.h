// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Media in a prompt (an image): the prompt holds one
// placeholder token where the media goes, which becomes as many copies as the
// encoder returned embeddings; prefill then puts the embeddings there.

#ifndef IREE_HEXAGON_PLUGINS_TOOLS_LLM_MEDIA_H_
#define IREE_HEXAGON_PLUGINS_TOOLS_LLM_MEDIA_H_

#include <stdint.h>

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

// expand |placeholder| token |count| times
// Copies |tokens| into |out_tokens|,
// Fails if |tokens| holds the placeholder not exactly once.
// The caller frees |out_tokens| with |allocator|.
iree_status_t iree_llm_media_expand(const int64_t *tokens,
                                    iree_host_size_t token_count,
                                    int64_t placeholder, iree_host_size_t count,
                                    iree_allocator_t allocator,
                                    int64_t **out_tokens,
                                    iree_host_size_t *out_count);

#ifdef __cplusplus
} // extern "C"
#endif // __cplusplus

#endif // IREE_HEXAGON_PLUGINS_TOOLS_LLM_MEDIA_H_
