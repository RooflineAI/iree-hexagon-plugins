// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// The audio flags: which prompts take an audio clip, how long a clip the
// model takes, and how the model takes it. They fill one struct,
// iree_llm_audio_config_t, for a tool that takes audio.
//
// Flags:
//   --audio                 a WAV clip for the next prompt
//   --audio_frames          the clip length the audio function takes
//   --audio_token, --audio_prompt, --audio_token_count
//                           how the clip goes into the prompt
//   --audio_function, --prefill_audio_function
//                           the module's functions that take it
//   --audio_features_output_prefix, --audio_output_prefix
//                           files to write the intermediate values to
//
// The log-mel features themselves (llm/audio.h) have no options: they are
// Qwen3-ASR's (the Whisper recipe).

#ifndef IREE_HEXAGON_PLUGINS_TOOLS_LLM_AUDIO_FLAGS_H_
#define IREE_HEXAGON_PLUGINS_TOOLS_LLM_AUDIO_FLAGS_H_

#include <stdint.h>
#include <stdio.h>

#include "iree/base/api.h"
#include "iree/tokenizer/tokenizer.h"
#include "llm/cli.h"

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

// An --audio file and the prompt it is attached to.
typedef struct iree_llm_audio_file_t {
  iree_host_size_t prompt_index;
  iree_string_view_t path;
} iree_llm_audio_file_t;

typedef struct iree_llm_audio_config_t {
  iree_allocator_t host_allocator;
  // --audio_frames: the clip length the audio function takes, in feature
  // frames (10 ms each). A clip is zero-padded or trimmed to it.
  iree_host_size_t frame_count;
  // The audio token ID in --hf_dir's config.json; -1 if it has none.
  int64_t config_token;
  // The audio placeholder token: --audio_token, else config_token. Its source
  // is "flag" or "config.json". Set by iree_llm_audio_config_resolve_token;
  // -1 and NULL before.
  int64_t token;
  const char *token_source;
  // The text a clip becomes in the prompt: --audio_prompt, with its escapes
  // resolved and {audio_token} replaced by the audio token's text. Set by
  // iree_llm_audio_config_resolve_token; NULL before.
  char *text;
  // --audio_token_count: if not 0, the number of embeddings the audio
  // function must return per clip.
  iree_host_size_t token_count;
  // --audio_function and --prefill_audio_function.
  iree_string_view_t audio_function;
  iree_string_view_t prefill_function;
  // --audio_features_output_prefix and --audio_output_prefix; empty if not
  // set.
  iree_string_view_t features_output_prefix;
  iree_string_view_t audio_output_prefix;
  // The --audio files, in command line order.
  iree_host_size_t file_count;
  const iree_llm_audio_file_t *files;
  // With --interactive: the clip of prompt |interactive_index|, from an
  // "/audio PATH" line. Owned; NULL if none.
  char *interactive_path;
  iree_host_size_t interactive_index;
} iree_llm_audio_config_t;

// Fills |out_config| from the audio flags and the HuggingFace files in
// |hf_dir| (empty for none). This is all that computing the features needs.
// Turns with audio also need iree_llm_audio_config_resolve_token. The caller
// frees |out_config| with iree_llm_audio_config_deinitialize, also on failure.
iree_status_t
iree_llm_audio_config_load_from_flags(iree_string_view_t hf_dir,
                                      iree_allocator_t host_allocator,
                                      iree_llm_audio_config_t *out_config);

// Sets the audio token and the audio text of |config| for |tokenizer|. Also
// checks that every --audio is attached to a prompt: one after the last
// prompt is an error, except with --interactive, where it goes to the first
// prompt from stdin.
iree_status_t
iree_llm_audio_config_resolve_token(iree_llm_audio_config_t *config,
                                    const iree_tokenizer_t *tokenizer);

// Returns the path of the clip attached to prompt |prompt_index|; empty if
// the prompt has none.
iree_string_view_t
iree_llm_audio_config_file(const iree_llm_audio_config_t *config,
                           iree_host_size_t prompt_index);

// Returns the --interactive command "/audio PATH", which attaches PATH to the
// next prompt. |config| must outlive the conversation.
iree_llm_cli_command_t
iree_llm_audio_config_command(iree_llm_audio_config_t *config);

// Prints the effective audio settings as flags, with where the audio token
// came from. Once the token is resolved, it also prints the audio text.
void iree_llm_audio_config_print(const iree_llm_audio_config_t *config,
                                 FILE *file);

void iree_llm_audio_config_deinitialize(iree_llm_audio_config_t *config);

#ifdef __cplusplus
} // extern "C"
#endif // __cplusplus

#endif // IREE_HEXAGON_PLUGINS_TOOLS_LLM_AUDIO_FLAGS_H_
