// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// The text flags: how prompts become tokens and generated tokens become text.
// They fill one struct, iree_llm_text_config_t, which every tool needs; the
// cli (llm/cli.h) loads it.
//
// Flags: --tokenizer, --chat_template, --add_special_tokens, --pad_token_id,
// --stop_token_id, --ignore_eos and --print_special_tokens.

#ifndef IREE_HEXAGON_PLUGINS_TOOLS_LLM_TEXT_FLAGS_H_
#define IREE_HEXAGON_PLUGINS_TOOLS_LLM_TEXT_FLAGS_H_

#include <stdbool.h>
#include <stdint.h>

#include "iree/base/api.h"
#include "iree/tokenizer/tokenizer.h"
#include "llm/chat.h"
#include "llm/hf_config.h"

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

typedef struct iree_llm_text_config_t {
  iree_tokenizer_t *tokenizer;
  // Without --chat_template, its contents are NULL.
  iree_llm_chat_template_t chat_template;
  // Whether the first prompt gets the tokenizer's special tokens (e.g. BOS).
  bool add_special_tokens;
  // Pads the prompt: --pad_token_id, else the tokenizer's pad token, else 0.
  int64_t pad_token;
  // End generation: --stop_token_id, else the eos_token_id of --hf_dir, else
  // the tokenizer's EOS token. None with --ignore_eos.
  iree_host_size_t stop_token_count;
  int64_t stop_tokens[IREE_LLM_HF_MAX_STOP_TOKENS];
  // Whether special tokens (BOS/EOS/...) are printed in the generated text.
  bool print_special_tokens;
} iree_llm_text_config_t;

// Fills |out_config| from the text flags. What they leave open comes from the
// HuggingFace files in |hf_dir| (empty for none): the tokenizer and the stop
// tokens. The caller frees it with iree_llm_text_config_deinitialize, also on
// failure.
iree_status_t
iree_llm_text_config_load_from_flags(iree_string_view_t hf_dir,
                                     iree_allocator_t host_allocator,
                                     iree_llm_text_config_t *out_config);

void iree_llm_text_config_deinitialize(iree_llm_text_config_t *config);

#ifdef __cplusplus
} // extern "C"
#endif // __cplusplus

#endif // IREE_HEXAGON_PLUGINS_TOOLS_LLM_TEXT_FLAGS_H_
