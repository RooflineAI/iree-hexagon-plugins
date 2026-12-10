// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Chat templates: put each prompt of a conversation into the text the model
// was trained on.
//
// The template is used verbatim, split at its markers:
//
//   preamble{turn}separator{begin}prefix{media}{prompt}suffix
//
// {prompt} marks where the prompt goes. {media} is replaced by the prompt's
// media tokens, or dropped if it has none
// {turn} and {begin} are optional:
//
//   - preamble: text before {turn}, used only before the first prompt
//     (e.g. the system prompt).
//   - separator: text between {turn} and {begin}, used instead of the
//     preamble before every prompt after the first. It holds the template
//     text that follows the previous turn's end-of-turn token, which the
//     model does not generate (e.g. Qwen's newline after <|im_end|>).
//   - prefix and suffix: text before {prompt} (after {turn} or {begin}) and
//     after it, used around every prompt.
//
// So the first prompt becomes preamble + prefix + media + prompt + suffix,
// and each further prompt becomes separator + prefix + media + prompt +
// suffix.
//
// For example, Qwen3-VL's template without a system prompt:
//
//   {turn}
//   {begin}<|im_start|>user
//   {media}{prompt}<|im_end|>
//   <|im_start|>assistant
//
// A first prompt "Describe it." with an image becomes:
//
//   <|im_start|>user
//   <|vision_start|><|image_pad|><|vision_end|>Describe it.<|im_end|>
//   <|im_start|>assistant
//
// After the reply and its <|im_end|>, a second prompt "Why?" without an image
// becomes (\n is the separator's newline):
//
//   \n<|im_start|>user
//   Why?<|im_end|>
//   <|im_start|>assistant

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
  // In front of further prompts only: the text between {turn} and {begin}.
  iree_string_view_t separator;
  // Around every prompt: the text between {turn} (or {begin}) and {prompt},
  // and after it. One of them may hold {media}.
  iree_string_view_t prefix;
  iree_string_view_t suffix;
} iree_llm_chat_template_t;

// Splits |text| at its markers into |out_chat_template|, which points into
// |text|. Fails if:
//   - {prompt} is missing or appears more than once,
//   - {turn} or {begin} appears more than once or after {prompt},
//   - {begin} comes before {turn},
//   - {media} appears more than once or before {turn} or {begin}.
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
// first prompt and the separator otherwise, and |media_text| at {media}
// (empty for none), into a string that the caller frees with
// |host_allocator|. A zeroed template (no template) gives the prompt as it
// is. Fails if |media_text| is not empty and the template has no {media}.
iree_status_t
iree_llm_chat_template_apply(const iree_llm_chat_template_t *chat_template,
                             iree_string_view_t text, bool is_first_prompt,
                             iree_string_view_t media_text,
                             iree_allocator_t host_allocator, char **out_data,
                             iree_host_size_t *out_size);

#ifdef __cplusplus
} // extern "C"
#endif // __cplusplus

#endif // IREE_HEXAGON_PLUGINS_TOOLS_LLM_CHAT_H_
