// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Reads a model's settings from its HuggingFace files in one directory (the
// files of an HF snapshot, without the weights):
//
//   tokenizer.json            the tokenizer
//   generation_config.json    eos_token_id: the stop tokens
//   config.json               image_token_id / image_token_index,
//                             audio_token_id / audio_token_index;
//                             eos_token_id if generation_config.json has none
//   processor_config.json     its "image_processor", if it has one, else
//   preprocessor_config.json  the image processor: resize, rescale,
//                             normalize, patches (llm/image.h)
//
// Every file is optional. Flags take precedence: callers load these files
// first and then apply the flags on top, and use the text config only for
// values that no flag sets.
//
// Some image processor settings are not in the JSON but are defaults of the
// HF processor class (e.g. bicubic resampling for Qwen2-VL). For the classes
// known here, a built-in table supplies them.

#ifndef IREE_HEXAGON_PLUGINS_TOOLS_LLM_HF_CONFIG_H_
#define IREE_HEXAGON_PLUGINS_TOOLS_LLM_HF_CONFIG_H_

#include <stdbool.h>
#include <stdint.h>

#include "iree/base/api.h"
#include "llm/image.h"

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

// At most this many stop tokens are read.
#define IREE_LLM_HF_MAX_STOP_TOKENS 16

// The text side, for every tool.
typedef struct iree_llm_hf_text_config_t {
  // |hf_dir|/tokenizer.json if it exists, else empty. NUL-terminated.
  char tokenizer_path[1024];
  // eos_token_id of generation_config.json, else of config.json; none if
  // neither has one.
  iree_host_size_t stop_token_count;
  int64_t stop_tokens[IREE_LLM_HF_MAX_STOP_TOKENS];
} iree_llm_hf_text_config_t;

// Reads the text side of |hf_dir| into |out_config|.
iree_status_t
iree_llm_hf_load_text_config(iree_string_view_t hf_dir,
                             iree_allocator_t allocator,
                             iree_llm_hf_text_config_t *out_config);

// Loads the image processor settings of |hf_dir| into |options|, overwriting
// the values already there. It records the source of each value for debugging.
// It first applies the built-in defaults of the processor class named by
// image_processor_type, then the keys of the JSON file.
//
// If the class is unknown, this fails unless |allow_unknown_processor| is
// set (e.g. because flags give the resize mode and the layout); then only the
// JSON keys are applied.
//
// Sets |out_image_token| to the image token ID from config.json, or -1 if it
// has none.
iree_status_t iree_llm_hf_load_image_options(iree_string_view_t hf_dir,
                                             bool allow_unknown_processor,
                                             iree_allocator_t allocator,
                                             iree_llm_image_options_t *options,
                                             int64_t *out_image_token);

// Sets |out_audio_token| to the audio token ID from config.json in |hf_dir|,
// or -1 if it has none.
iree_status_t iree_llm_hf_load_audio_token(iree_string_view_t hf_dir,
                                           iree_allocator_t allocator,
                                           int64_t *out_audio_token);

#ifdef __cplusplus
} // extern "C"
#endif // __cplusplus

#endif // IREE_HEXAGON_PLUGINS_TOOLS_LLM_HF_CONFIG_H_
