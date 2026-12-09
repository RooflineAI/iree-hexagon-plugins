// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Chat templates: put each prompt of a conversation into the text the model
// was trained on, e.g. Qwen3's:
//   <|im_start|>system
//   Answer in one short sentence.<|im_end|>{turn}
//   <|im_start|>user
//   {prompt}<|im_end|>
//   <|im_start|>assistant
//
// The template is used verbatim, split at its markers: {prompt} marks where
// the prompt goes, and the text before an optional {turn} (e.g. the system
// prompt) goes in front of the first prompt only. Each further prompt gets the
// text after {turn}, which follows the last generated token, e.g. the
// end-of-turn token.

#ifndef IREE_HEXAGON_PLUGINS_TOOLS_LLM_CHAT_H_
#define IREE_HEXAGON_PLUGINS_TOOLS_LLM_CHAT_H_

#include <stdbool.h>

#include "iree/base/api.h"
#include "iree/io/file_contents.h"

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

// A chat template, split at its markers. The views point into |contents|, or
// into the text given to iree_llm_chat_template_parse.
typedef struct iree_llm_chat_template_t {
  // Set by iree_llm_chat_template_load_file; NULL otherwise.
  iree_io_file_contents_t *contents;
  // In front of the first prompt only: the text before {turn}.
  iree_string_view_t preamble;
  // Around every prompt: the text between {turn} and {prompt}, and after it.
  iree_string_view_t prefix;
  iree_string_view_t suffix;
} iree_llm_chat_template_t;

// Splits |text| at its markers into |out_chat_template|, which points into
// |text|. Fails if it does not hold {prompt} exactly once, after at most one
// {turn}.
iree_status_t
iree_llm_chat_template_parse(iree_string_view_t text,
                             iree_llm_chat_template_t *out_chat_template);

// Reads the template file |path| and parses it into |out_chat_template|,
// which the caller frees with iree_llm_chat_template_deinitialize.
iree_status_t
iree_llm_chat_template_load_file(iree_string_view_t path,
                                 iree_allocator_t host_allocator,
                                 iree_llm_chat_template_t *out_chat_template);

void iree_llm_chat_template_deinitialize(
    iree_llm_chat_template_t *chat_template);

// Puts |text| into |chat_template|, with the preamble in front if it is the
// first prompt, into a string that the caller frees with |host_allocator|.
iree_status_t
iree_llm_chat_template_apply(const iree_llm_chat_template_t *chat_template,
                             iree_string_view_t text, bool is_first_prompt,
                             iree_allocator_t host_allocator, char **out_data,
                             iree_host_size_t *out_size);

#ifdef __cplusplus
} // extern "C"
#endif // __cplusplus

#endif // IREE_HEXAGON_PLUGINS_TOOLS_LLM_CHAT_H_
