// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "vlm/vlm_flags.h"

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#include "image/image_flags.h"
#include "iree/base/tooling/flags.h"
#include "llm/hf_config.h"
#include "llm/tokenizer.h"

//===----------------------------------------------------------------------===//
// --image: the image files, attached to prompts
//===----------------------------------------------------------------------===//

// At most this many --image flags.
#define IREE_LLM_IMAGE_MAX_FILES 64

typedef struct iree_llm_image_files_t {
  iree_host_size_t count;
  iree_llm_image_file_t values[IREE_LLM_IMAGE_MAX_FILES];
} iree_llm_image_files_t;
static iree_llm_image_files_t iree_llm_image_files;

// Attaches the image to the next prompt: the prompts so far are the ones
// before it on the command line.
static iree_status_t
iree_llm_image_parse_file_flag(iree_string_view_t flag_name, void *storage,
                               iree_string_view_t value) {
  iree_llm_image_files_t *files = (iree_llm_image_files_t *)storage;
  const iree_host_size_t prompt_index = iree_llm_cli_prompt_count();
  if (files->count > 0 &&
      files->values[files->count - 1].prompt_index == prompt_index) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--image='%.*s' follows another --image for the "
                            "same prompt; a prompt takes one",
                            (int)value.size, value.data);
  }
  if (files->count == IREE_LLM_IMAGE_MAX_FILES) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "at most %d --image flags",
                            IREE_LLM_IMAGE_MAX_FILES);
  }
  files->values[files->count++] = (iree_llm_image_file_t){
      .prompt_index = prompt_index,
      .path = value,
  };
  return iree_ok_status();
}

static void iree_llm_image_print_file_flag(iree_string_view_t flag_name,
                                           void *storage, FILE *file) {
  const iree_llm_image_files_t *files = (const iree_llm_image_files_t *)storage;
  for (iree_host_size_t i = 0; i < files->count; ++i) {
    const iree_string_view_t path = files->values[i].path;
    fprintf(file, "--%.*s=%.*s\n", (int)flag_name.size, flag_name.data,
            (int)path.size, path.data);
  }
  if (files->count == 0) {
    fprintf(file, "# --%.*s=...\n", (int)flag_name.size, flag_name.data);
  }
}

IREE_FLAG_CALLBACK(iree_llm_image_parse_file_flag,
                   iree_llm_image_print_file_flag, &iree_llm_image_files, image,
                   "Image file (PNG, JPEG or BMP) for the next --prompt or "
                   "--prompt_file; at most one per prompt. With "
                   "--interactive, a line `/image PATH` attaches one to the "
                   "next prompt from stdin.");

//===----------------------------------------------------------------------===//
// How the image goes into the prompt and the model
//===----------------------------------------------------------------------===//

IREE_FLAG(string, vision_function, "vision",
          "Name of the module's vision function: takes the pixel values of "
          "one image, returns its embeddings first, then any further values "
          "the image prefill function takes.");
IREE_FLAG(string, prefill_image_function, "prefill_image",
          "Name of the module's prefill function for a turn with an image: "
          "takes prefill's arguments, then the vision function's results.");
IREE_FLAG(string, image_token, "",
          "The image placeholder token, as its vocabulary string (e.g. "
          "<|image_pad|>), which --image_prompt holds once and which is "
          "repeated once per image embedding. Defaults to config.json's "
          "image_token_id / image_token_index in --hf_dir.");
IREE_FLAG(string, image_prompt, "{image_token}",
          "Text a turn's image becomes, with {image_token} for the image "
          "token, e.g. <|vision_start|>{image_token}<|vision_end|>. Takes "
          "\\n, \\t and \\\\ escapes. It goes where the --chat_template has "
          "{media}; a prompt with an image needs one.");
IREE_FLAG(int64_t, image_token_count, 0,
          "If not 0, the number of embeddings the vision function must "
          "return per image (a check).");
IREE_FLAG(string, pixel_values_output_prefix, "",
          "If set, writes each image's pixel values to <prefix><i>.npy, "
          "<i> counting the images from 0.");
IREE_FLAG(string, vision_output_prefix, "",
          "If set, writes the vision function's results for each image to "
          "<prefix><i>_<j>.npy, <i> counting the images and <j> the results "
          "from 0.");

//===----------------------------------------------------------------------===//
// The image config
//===----------------------------------------------------------------------===//

iree_status_t
iree_llm_image_config_load_from_flags(iree_string_view_t hf_dir,
                                      iree_allocator_t host_allocator,
                                      iree_llm_image_config_t *out_config) {
  memset(out_config, 0, sizeof(*out_config));
  if (FLAG_image_token_count < 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--image_token_count=%" PRId64 " is negative",
                            FLAG_image_token_count);
  }
  out_config->host_allocator = host_allocator;
  out_config->config_token = -1;
  out_config->token = -1;
  out_config->token_count = (iree_host_size_t)FLAG_image_token_count;
  out_config->vision_function = iree_make_cstring_view(FLAG_vision_function);
  out_config->prefill_function =
      iree_make_cstring_view(FLAG_prefill_image_function);
  out_config->pixel_values_output_prefix =
      iree_make_cstring_view(FLAG_pixel_values_output_prefix);
  out_config->vision_output_prefix =
      iree_make_cstring_view(FLAG_vision_output_prefix);
  out_config->file_count = iree_llm_image_files.count;
  out_config->files = iree_llm_image_files.values;

  // The preprocessing, in layers: the built-in defaults, the image processor
  // of --hf_dir, the --image_* flags.
  iree_llm_image_options_initialize(&out_config->options);
  if (!iree_string_view_is_empty(hf_dir)) {
    // With the resize and the layout from flags, the class defaults of an
    // unknown processor are not needed.
    const bool allow_unknown_processor =
        iree_llm_image_option_flag_is_set(IREE_LLM_IMAGE_OPTION_RESIZE) &&
        iree_llm_image_option_flag_is_set(IREE_LLM_IMAGE_OPTION_LAYOUT);
    IREE_RETURN_IF_ERROR(iree_llm_hf_load_image_options(
                             hf_dir, allow_unknown_processor, host_allocator,
                             &out_config->options, &out_config->config_token),
                         "--hf_dir=%.*s", (int)hf_dir.size, hf_dir.data);
  }
  IREE_RETURN_IF_ERROR(iree_llm_image_apply_option_flags(&out_config->options));
  return iree_llm_image_options_validate(&out_config->options);
}

// Resolves the \n, \t and \\ escapes of |value| into |builder|.
static iree_status_t iree_llm_image_unescape(iree_string_view_t value,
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

// Builds config->text from --image_prompt and the image token's |token_text|.
// For example, '<|vision_start|>{image_token}<|vision_end|>' becomes
// "<|vision_start|><|image_pad|><|vision_end|>". The chat template inserts
// this text at {media} for every prompt with an image; the one image token is
// expanded to one per embedding later, after the vision function ran.
static iree_status_t
iree_llm_image_config_make_text(iree_llm_image_config_t *config,
                                iree_string_view_t token_text) {
  iree_string_builder_t unescaped;
  iree_string_builder_initialize(config->host_allocator, &unescaped);
  iree_status_t status = iree_llm_image_unescape(
      iree_make_cstring_view(FLAG_image_prompt), &unescaped);
  iree_string_view_t text = iree_string_builder_view(&unescaped);
  const iree_string_view_t marker = IREE_SV("{image_token}");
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
                              "--image_prompt='%s' must hold {image_token} "
                              "exactly once",
                              FLAG_image_prompt);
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

// Fails if an --image comes after the last prompt, which no prompt takes
// without --interactive.
static iree_status_t
iree_llm_image_config_check_files(const iree_llm_image_config_t *config) {
  if (iree_llm_cli_is_interactive())
    return iree_ok_status();
  const iree_host_size_t prompt_count = iree_llm_cli_prompt_count();
  for (iree_host_size_t i = 0; i < config->file_count; ++i) {
    const iree_llm_image_file_t *file = &config->files[i];
    if (file->prompt_index >= prompt_count) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "--image='%.*s' after the last prompt is "
                              "attached to no prompt; put it before the "
                              "prompt it is for",
                              (int)file->path.size, file->path.data);
    }
  }
  return iree_ok_status();
}

iree_status_t
iree_llm_image_config_resolve_token(iree_llm_image_config_t *config,
                                    const iree_tokenizer_t *tokenizer) {
  IREE_RETURN_IF_ERROR(iree_llm_image_config_check_files(config));
  if (FLAG_image_token[0] != '\0') {
    config->token = iree_llm_tokenizer_token_id(
        tokenizer, iree_make_cstring_view(FLAG_image_token));
    if (config->token < 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "--image_token='%s' is not a token of the "
                              "tokenizer",
                              FLAG_image_token);
    }
    config->token_source = "flag";
  } else if (config->config_token >= 0) {
    config->token = config->config_token;
    config->token_source = "config.json";
  } else {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing --image_token, or --hf_dir with a "
                            "config.json that has image_token_id");
  }
  // The token's text, to put into the prompt.
  const iree_string_view_t token_text =
      iree_llm_tokenizer_token_text(tokenizer, config->token);
  if (iree_string_view_is_empty(token_text)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "image token %" PRId64 " is not a token of the "
                            "tokenizer",
                            config->token);
  }
  return iree_llm_image_config_make_text(config, token_text);
}

iree_string_view_t
iree_llm_image_config_file(const iree_llm_image_config_t *config,
                           iree_host_size_t prompt_index) {
  if (config->interactive_path && config->interactive_index == prompt_index)
    return iree_make_cstring_view(config->interactive_path);
  for (iree_host_size_t i = 0; i < config->file_count; ++i) {
    if (config->files[i].prompt_index == prompt_index)
      return config->files[i].path;
  }
  return iree_string_view_empty();
}

// "/image PATH": attaches a copy of PATH to prompt |prompt_index|, instead of
// any image it had.
static iree_status_t iree_llm_image_config_attach(void *user_data,
                                                  iree_host_size_t prompt_index,
                                                  iree_string_view_t path) {
  iree_llm_image_config_t *config = (iree_llm_image_config_t *)user_data;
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
iree_llm_image_config_command(iree_llm_image_config_t *config) {
  return (iree_llm_cli_command_t){
      .name = "/image",
      .fn = iree_llm_image_config_attach,
      .user_data = config,
  };
}

void iree_llm_image_config_print(const iree_llm_image_config_t *config,
                                 FILE *file) {
  iree_llm_image_options_print(&config->options, file);
  if (!config->text)
    return;
  fprintf(file, "--image_token_id=%" PRId64 "  # %s\n", config->token,
          config->token_source);
  fprintf(file, "# image text: ");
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

void iree_llm_image_config_deinitialize(iree_llm_image_config_t *config) {
  iree_allocator_free(config->host_allocator, config->text);
  iree_allocator_free(config->host_allocator, config->interactive_path);
  memset(config, 0, sizeof(*config));
}
