// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "llm/audio_flags.h"

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#include "iree/base/tooling/flags.h"
#include "llm/hf_config.h"
#include "llm/tokenizer.h"

//===----------------------------------------------------------------------===//
// --audio: the clips, attached to prompts
//===----------------------------------------------------------------------===//

// At most this many --audio flags.
#define IREE_LLM_AUDIO_MAX_FILES 64

typedef struct iree_llm_audio_files_t {
  iree_host_size_t count;
  iree_llm_audio_file_t values[IREE_LLM_AUDIO_MAX_FILES];
} iree_llm_audio_files_t;
static iree_llm_audio_files_t iree_llm_audio_files;

// Attaches the clip to the next prompt: the prompts so far are the ones
// before it on the command line.
static iree_status_t
iree_llm_audio_parse_file_flag(iree_string_view_t flag_name, void *storage,
                               iree_string_view_t value) {
  iree_llm_audio_files_t *files = (iree_llm_audio_files_t *)storage;
  const iree_host_size_t prompt_index = iree_llm_cli_prompt_count();
  if (files->count > 0 &&
      files->values[files->count - 1].prompt_index == prompt_index) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--audio='%.*s' follows another --audio for the "
                            "same prompt; a prompt takes one",
                            (int)value.size, value.data);
  }
  if (files->count == IREE_LLM_AUDIO_MAX_FILES) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "at most %d --audio flags",
                            IREE_LLM_AUDIO_MAX_FILES);
  }
  files->values[files->count++] = (iree_llm_audio_file_t){
      .prompt_index = prompt_index,
      .path = value,
  };
  return iree_ok_status();
}

static void iree_llm_audio_print_file_flag(iree_string_view_t flag_name,
                                           void *storage, FILE *file) {
  const iree_llm_audio_files_t *files = (const iree_llm_audio_files_t *)storage;
  for (iree_host_size_t i = 0; i < files->count; ++i) {
    const iree_string_view_t path = files->values[i].path;
    fprintf(file, "--%.*s=%.*s\n", (int)flag_name.size, flag_name.data,
            (int)path.size, path.data);
  }
  if (files->count == 0) {
    fprintf(file, "# --%.*s=...\n", (int)flag_name.size, flag_name.data);
  }
}

IREE_FLAG_CALLBACK(iree_llm_audio_parse_file_flag,
                   iree_llm_audio_print_file_flag, &iree_llm_audio_files, audio,
                   "WAV clip (mono, 16 kHz, 16-bit PCM or 32-bit float) for "
                   "the next --prompt or --prompt_file; at most one per "
                   "prompt. With --interactive, a line `/audio PATH` attaches "
                   "one to the next prompt from stdin.");

//===----------------------------------------------------------------------===//
// How the clip goes into the prompt and the model
//===----------------------------------------------------------------------===//

IREE_FLAG(int64_t, audio_frames, 0,
          "The clip length the audio function takes, in feature frames of "
          "10 ms (e.g. 400 for 4 s); every clip is zero-padded or trimmed to "
          "it. Required.");
IREE_FLAG(string, audio_function, "audio",
          "Name of the module's audio function: takes the log-mel features "
          "of one clip, [1, 128, --audio_frames] in f16, returns its "
          "embeddings first, then any further values the audio prefill "
          "function takes.");
IREE_FLAG(string, prefill_audio_function, "prefill_audio",
          "Name of the module's prefill function for a turn with a clip: "
          "takes prefill's arguments, then the audio function's results.");
IREE_FLAG(string, audio_token, "",
          "The audio placeholder token, as its vocabulary string (e.g. "
          "<|audio_pad|>), which --audio_prompt holds once and which is "
          "repeated once per audio embedding. Defaults to config.json's "
          "audio_token_id in --hf_dir.");
IREE_FLAG(string, audio_prompt, "{audio_token}",
          "Text a turn's clip becomes, with {audio_token} for the audio "
          "token, e.g. <|audio_start|>{audio_token}<|audio_end|>. Takes "
          "\\n, \\t and \\\\ escapes. It goes where the --chat_template has "
          "{media}; a prompt with a clip needs one.");
IREE_FLAG(int64_t, audio_token_count, 0,
          "If not 0, the number of embeddings the audio function must "
          "return per clip (a check).");
IREE_FLAG(string, audio_features_output_prefix, "",
          "If set, writes each clip's log-mel features to <prefix><i>.npy, "
          "<i> counting the clips from 0.");
IREE_FLAG(string, audio_output_prefix, "",
          "If set, writes the audio function's results for each clip to "
          "<prefix><i>_<j>.npy, <i> counting the clips and <j> the results "
          "from 0.");

//===----------------------------------------------------------------------===//
// The audio config
//===----------------------------------------------------------------------===//

iree_status_t
iree_llm_audio_config_load_from_flags(iree_string_view_t hf_dir,
                                      iree_allocator_t host_allocator,
                                      iree_llm_audio_config_t *out_config) {
  memset(out_config, 0, sizeof(*out_config));
  out_config->host_allocator = host_allocator;
  out_config->config_token = -1;
  out_config->token = -1;
  out_config->token_count = (iree_host_size_t)FLAG_audio_token_count;
  out_config->audio_function = iree_make_cstring_view(FLAG_audio_function);
  out_config->prefill_function =
      iree_make_cstring_view(FLAG_prefill_audio_function);
  out_config->features_output_prefix =
      iree_make_cstring_view(FLAG_audio_features_output_prefix);
  out_config->audio_output_prefix =
      iree_make_cstring_view(FLAG_audio_output_prefix);
  out_config->file_count = iree_llm_audio_files.count;
  out_config->files = iree_llm_audio_files.values;
  if (FLAG_audio_frames <= 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--audio_frames is required: the clip length, in "
                            "10 ms feature frames, the audio function takes");
  }
  out_config->frame_count = (iree_host_size_t)FLAG_audio_frames;
  if (!iree_string_view_is_empty(hf_dir)) {
    IREE_RETURN_IF_ERROR(iree_llm_hf_load_audio_token(
                             hf_dir, host_allocator, &out_config->config_token),
                         "--hf_dir=%.*s", (int)hf_dir.size, hf_dir.data);
  }
  return iree_ok_status();
}

// Resolves the \n, \t and \\ escapes of |value| into |builder|.
static iree_status_t iree_llm_audio_unescape(iree_string_view_t value,
                                             iree_string_builder_t *builder) {
  for (iree_host_size_t i = 0; i < value.size; ++i) {
    char c = value.data[i];
    if (c == '\\' && i + 1 < value.size) {
      const char next = value.data[i + 1];
      if (next == 'n' || next == 't' || next == '\\') {
        c = next == 'n' ? '\n' : next == 't' ? '\t' : '\\';
        ++i;
      }
    }
    IREE_RETURN_IF_ERROR(iree_string_builder_append_string(
        builder, iree_make_string_view(&c, 1)));
  }
  return iree_ok_status();
}

// Builds config->text from --audio_prompt and the audio token's |token_text|.
// For example, '<|audio_start|>{audio_token}<|audio_end|>' becomes
// "<|audio_start|><|audio_pad|><|audio_end|>". The chat template inserts this
// text at {media} for every prompt with a clip; the one audio token is
// expanded to one per embedding later, after the audio function ran.
static iree_status_t
iree_llm_audio_config_make_text(iree_llm_audio_config_t *config,
                                iree_string_view_t token_text) {
  iree_string_builder_t unescaped;
  iree_string_builder_initialize(config->host_allocator, &unescaped);
  iree_status_t status = iree_llm_audio_unescape(
      iree_make_cstring_view(FLAG_audio_prompt), &unescaped);
  iree_string_view_t text = iree_string_builder_view(&unescaped);
  const iree_string_view_t marker = IREE_SV("{audio_token}");
  iree_host_size_t position = IREE_STRING_VIEW_NPOS;
  iree_host_size_t occurrences = 0;
  for (iree_host_size_t i = 0; i + marker.size <= text.size; ++i) {
    if (memcmp(text.data + i, marker.data, marker.size) == 0) {
      if (occurrences++ == 0)
        position = i;
    }
  }
  if (iree_status_is_ok(status) && occurrences != 1) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "--audio_prompt='%s' must hold {audio_token} "
                              "exactly once",
                              FLAG_audio_prompt);
  }
  iree_string_builder_t result;
  iree_string_builder_initialize(config->host_allocator, &result);
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(
        &result, iree_string_view_substr(text, 0, position));
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(&result, token_text);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(
        &result, iree_string_view_substr(text, position + marker.size,
                                         IREE_HOST_SIZE_MAX));
  }
  if (iree_status_is_ok(status)) {
    config->text = iree_string_builder_take_storage(&result);
    if (!config->text) {
      // An empty builder has no storage yet.
      status = iree_allocator_malloc(config->host_allocator, 1,
                                     (void **)&config->text);
      if (iree_status_is_ok(status))
        config->text[0] = '\0';
    }
  }
  iree_string_builder_deinitialize(&result);
  iree_string_builder_deinitialize(&unescaped);
  return status;
}

// Fails if an --audio comes after the last prompt, which no prompt takes
// without --interactive.
static iree_status_t
iree_llm_audio_config_check_files(const iree_llm_audio_config_t *config) {
  if (iree_llm_cli_is_interactive())
    return iree_ok_status();
  const iree_host_size_t prompt_count = iree_llm_cli_prompt_count();
  for (iree_host_size_t i = 0; i < config->file_count; ++i) {
    const iree_llm_audio_file_t *file = &config->files[i];
    if (file->prompt_index >= prompt_count) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "--audio='%.*s' after the last prompt is "
                              "attached to no prompt; put it before the "
                              "prompt it is for",
                              (int)file->path.size, file->path.data);
    }
  }
  return iree_ok_status();
}

iree_status_t
iree_llm_audio_config_resolve_token(iree_llm_audio_config_t *config,
                                    const iree_tokenizer_t *tokenizer) {
  IREE_RETURN_IF_ERROR(iree_llm_audio_config_check_files(config));
  if (FLAG_audio_token[0] != '\0') {
    config->token = iree_llm_tokenizer_token_id(
        tokenizer, iree_make_cstring_view(FLAG_audio_token));
    if (config->token < 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "--audio_token='%s' is not a token of the "
                              "tokenizer",
                              FLAG_audio_token);
    }
    config->token_source = "flag";
  } else if (config->config_token >= 0) {
    config->token = config->config_token;
    config->token_source = "config.json";
  } else {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing --audio_token, or --hf_dir with a "
                            "config.json that has audio_token_id");
  }
  // The token's text, to put into the prompt.
  const iree_string_view_t token_text =
      iree_llm_tokenizer_token_text(tokenizer, config->token);
  if (iree_string_view_is_empty(token_text)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "audio token %" PRId64 " is not a token of the "
                            "tokenizer",
                            config->token);
  }
  return iree_llm_audio_config_make_text(config, token_text);
}

iree_string_view_t
iree_llm_audio_config_file(const iree_llm_audio_config_t *config,
                           iree_host_size_t prompt_index) {
  if (config->interactive_path && config->interactive_index == prompt_index)
    return iree_make_cstring_view(config->interactive_path);
  for (iree_host_size_t i = 0; i < config->file_count; ++i) {
    if (config->files[i].prompt_index == prompt_index)
      return config->files[i].path;
  }
  return iree_string_view_empty();
}

// "/audio PATH": attaches a copy of PATH to prompt |prompt_index|, instead of
// any clip it had.
static iree_status_t iree_llm_audio_config_attach(void *user_data,
                                                  iree_host_size_t prompt_index,
                                                  iree_string_view_t path) {
  iree_llm_audio_config_t *config = (iree_llm_audio_config_t *)user_data;
  char *copy = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(config->host_allocator,
                                             path.size + 1, (void **)&copy));
  memcpy(copy, path.data, path.size);
  copy[path.size] = '\0';
  iree_allocator_free(config->host_allocator, config->interactive_path);
  config->interactive_path = copy;
  config->interactive_index = prompt_index;
  return iree_ok_status();
}

iree_llm_cli_command_t
iree_llm_audio_config_command(iree_llm_audio_config_t *config) {
  return (iree_llm_cli_command_t){
      .name = "/audio",
      .fn = iree_llm_audio_config_attach,
      .user_data = config,
  };
}

void iree_llm_audio_config_print(const iree_llm_audio_config_t *config,
                                 FILE *file) {
  fprintf(file, "--audio_frames=%zu\n", config->frame_count);
  fprintf(file, "--audio_function=%.*s\n", (int)config->audio_function.size,
          config->audio_function.data);
  fprintf(file, "--prefill_audio_function=%.*s\n",
          (int)config->prefill_function.size, config->prefill_function.data);
  if (!config->text)
    return;
  fprintf(file, "--audio_token_id=%" PRId64 "  # %s\n", config->token,
          config->token_source);
  fprintf(file, "# audio text: ");
  for (const char *c = config->text; *c; ++c) {
    if (*c == '\n') {
      fputs("\\n", file);
    } else if (*c == '\t') {
      fputs("\\t", file);
    } else {
      fputc(*c, file);
    }
  }
  fputc('\n', file);
}

void iree_llm_audio_config_deinitialize(iree_llm_audio_config_t *config) {
  iree_allocator_free(config->host_allocator, config->text);
  iree_allocator_free(config->host_allocator, config->interactive_path);
  memset(config, 0, sizeof(*config));
}
