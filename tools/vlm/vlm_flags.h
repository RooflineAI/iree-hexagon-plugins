// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// The VLM flags: which prompts take an image, how an image is preprocessed,
// and how the model takes it. They fill one struct, iree_llm_image_config_t,
// for a tool that takes images.
//
// Flags:
//   --image                 an image file for the next prompt
//   --image_resize, ...     the preprocessing (image/image_flags.h), over the
//                           values of --hf_dir's image processor
//                           (llm/hf_config.h)
//   --image_token, --image_prompt, --image_token_count
//                           how the image goes into the prompt
//   --vision_function, --prefill_image_function
//                           the module's functions that take it
//   --pixel_values_output_prefix, --vision_output_prefix
//                           files to write the intermediate values to

#ifndef IREE_HEXAGON_PLUGINS_TOOLS_VLM_VLM_FLAGS_H_
#define IREE_HEXAGON_PLUGINS_TOOLS_VLM_VLM_FLAGS_H_

#include <stdint.h>
#include <stdio.h>

#include "image/image.h"
#include "iree/base/api.h"
#include "iree/tokenizer/tokenizer.h"
#include "llm/cli.h"

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

// An --image file and the prompt it is attached to.
typedef struct iree_llm_image_file_t {
  iree_host_size_t prompt_index;
  iree_string_view_t path;
} iree_llm_image_file_t;

typedef struct iree_llm_image_config_t {
  iree_allocator_t host_allocator;
  // The preprocessing: the built-in defaults, then the image processor of
  // --hf_dir, then the --image_* flags, each over the one before.
  iree_llm_image_options_t options;
  // The image token ID in --hf_dir's config.json; -1 if it has none.
  int64_t config_token;
  // The image placeholder token: --image_token, else config_token. Its source
  // is "flag" or "config.json". Set by iree_llm_image_config_resolve_token;
  // -1 and NULL before.
  int64_t token;
  const char *token_source;
  // The text an image becomes in the prompt: --image_prompt, with its escapes
  // resolved and {image_token} replaced by the image token's text. Set by
  // iree_llm_image_config_resolve_token; NULL before.
  char *text;
  // --image_token_count: if not 0, the number of embeddings the vision
  // function must return per image.
  iree_host_size_t token_count;
  // --vision_function and --prefill_image_function.
  iree_string_view_t vision_function;
  iree_string_view_t prefill_function;
  // --pixel_values_output_prefix and --vision_output_prefix; empty if not set.
  iree_string_view_t pixel_values_output_prefix;
  iree_string_view_t vision_output_prefix;
  // The --image files, in command line order.
  iree_host_size_t file_count;
  const iree_llm_image_file_t *files;
  // With --interactive: the image of prompt |interactive_index|, from an
  // "/image PATH" line. Owned; NULL if none.
  char *interactive_path;
  iree_host_size_t interactive_index;
} iree_llm_image_config_t;

// Fills |out_config| from the image flags and the HuggingFace files in
// |hf_dir| (empty for none). This is all that preprocessing needs. Turns with
// images also need iree_llm_image_config_resolve_token. The caller frees
// |out_config| with iree_llm_image_config_deinitialize, also on failure.
iree_status_t
iree_llm_image_config_load_from_flags(iree_string_view_t hf_dir,
                                      iree_allocator_t host_allocator,
                                      iree_llm_image_config_t *out_config);

// Sets the image token and the image text of |config| for |tokenizer|. Also
// checks that every --image is attached to a prompt: one after the last
// prompt is an error, except with --interactive, where it goes to the first
// prompt from stdin.
iree_status_t
iree_llm_image_config_resolve_token(iree_llm_image_config_t *config,
                                    const iree_tokenizer_t *tokenizer);

// Returns the path of the image attached to prompt |prompt_index|; empty if
// the prompt has none.
iree_string_view_t
iree_llm_image_config_file(const iree_llm_image_config_t *config,
                           iree_host_size_t prompt_index);

// Returns the --interactive command "/image PATH", which attaches PATH to the
// next prompt. |config| must outlive the conversation.
iree_llm_cli_command_t
iree_llm_image_config_command(iree_llm_image_config_t *config);

// Prints the effective preprocessing as flags, with where each value came
// from, e.g.
//   --image_resize=fit  # flag
//   --image_resample=bicubic  # Qwen2VLImageProcessor default
//   --image_size=896x896  # preprocessor_config.json: size
// Once the token is resolved, it also prints the image token and the image
// text.
void iree_llm_image_config_print(const iree_llm_image_config_t *config,
                                 FILE *file);

void iree_llm_image_config_deinitialize(iree_llm_image_config_t *config);

#ifdef __cplusplus
} // extern "C"
#endif // __cplusplus

#endif // IREE_HEXAGON_PLUGINS_TOOLS_VLM_VLM_FLAGS_H_
