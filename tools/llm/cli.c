// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "llm/cli.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

#include "iree/base/tooling/flags.h"
#include "iree/io/file_contents.h"
#include "iree/io/stdio_stream.h"
#include "iree/modules/hal/types.h"
#include "iree/tooling/context_util.h"
#include "iree/tooling/function_util.h"
#include "iree/tooling/numpy_io.h"
#include "llm/tokenizer.h"

//===----------------------------------------------------------------------===//
// Flags
//===----------------------------------------------------------------------===//

IREE_FLAG(string, hf_dir, "",
          "Directory with the model's HuggingFace files (tokenizer.json, "
          "generation_config.json, config.json, ...; see llm/hf_config.h). "
          "Sets what flags leave open: --tokenizer, --stop_token_id and, in "
          "tools that take images, the image preprocessing. Relative to the "
          "working directory, also in a --flagfile.");
IREE_FLAG(string, tokenizer, "",
          "Path to a HuggingFace tokenizer.json. Defaults to the one in "
          "--hf_dir.");
IREE_FLAG(bool, add_special_tokens, true,
          "Add the tokenizer's special tokens (e.g. BOS) to the first prompt, "
          "as HuggingFace's tokenizer(prompt) does by default. Further "
          "prompts never get them.");
IREE_FLAG(int32_t, max_seq_len, IREE_LLM_DEFAULT_MAX_SEQ_LEN,
          "Context length the module was exported for (KvCacheLM's "
          "max_seq_len): the padded prompt and every decode position must "
          "fit in it.");
IREE_FLAG(int32_t, block_seq_stride, IREE_LLM_DEFAULT_BLOCK_SEQ_STRIDE,
          "The prefill sequence length must be a multiple of this (KvCacheLM's "
          "block_seq_stride).");
IREE_FLAG(int32_t, min_prefill_blocks, IREE_LLM_DEFAULT_MIN_PREFILL_BLOCKS,
          "Minimum number of --block_seq_stride blocks prefill accepts.");
IREE_FLAG(int32_t, pad_token_id, -1,
          "Token ID used to pad the prompt. Padding is never attended to, so "
          "any valid ID works. Defaults to the tokenizer's pad token, else 0.");
IREE_FLAG_LIST(string, stop_token_id,
               "Token ID that ends generation; repeatable. Defaults to the "
               "eos_token_id of --hf_dir, else the tokenizer's EOS token, if "
               "it has one.");
IREE_FLAG(bool, ignore_eos, false,
          "Generate --max_new_tokens tokens regardless of stop tokens.");
IREE_FLAG(bool, print_special_tokens, false,
          "Print special tokens (BOS/EOS/...) in the generated text.");
IREE_FLAG(bool, print_token_ids, false,
          "Print prompt and generated token IDs to stderr.");
IREE_FLAG(bool, print_stats, true, "Print timing statistics to stderr.");
IREE_FLAG(string, prefill_function, IREE_LLM_DEFAULT_PREFILL_FUNCTION,
          "Name of the exported prefill function.");
IREE_FLAG(string, decode_function, IREE_LLM_DEFAULT_DECODE_FUNCTION,
          "Name of the exported decode function.");
IREE_FLAG(bool, interactive, false,
          "After the --prompt and --prompt_file prompts, read further prompts "
          "from stdin, until EOF or until the KV cache has no room for another "
          "prompt. They continue the sequence as further turns. The "
          "--max_new_tokens applies to all interactive prompts, the "
          "--prefill_logits_output only to the first one of them.");

// The prompts, from --prompt and --prompt_file in command line order, each
// with the flags before it: the --max_new_tokens setting, which also applies to
// the prompts after it, and its own --prefill_logits_output.

// Default of --max_new_tokens.
#define IREE_LLM_CLI_DEFAULT_MAX_NEW_TOKENS 64

typedef struct iree_llm_cli_prompt_t {
  // The text of a --prompt, or the path of a --prompt_file.
  iree_string_view_t value;
  bool is_file;
  // The --max_new_tokens before it.
  iree_host_size_t max_new_tokens;
  // The --prefill_logits_output right before it, if any; empty otherwise.
  iree_string_view_t prefill_logits_output;
  // What iree_llm_cli_attach attached to it (e.g. an image's path); empty if
  // nothing.
  iree_string_view_t attachment;
} iree_llm_cli_prompt_t;

typedef struct iree_llm_cli_prompts_t {
  // The settings for the next prompt.
  iree_host_size_t max_new_tokens;
  // The --prefill_logits_output for the next prompt only, if any.
  iree_string_view_t prefill_logits_output;
  // The attachment for the next prompt only, if any.
  iree_string_view_t attachment;
  // Whether a --max_new_tokens came after the last prompt, which no prompt
  // uses then; an error, as is a --prefill_logits_output there.
  bool max_new_tokens_unused;
  iree_host_size_t count;
  iree_host_size_t capacity;
  iree_llm_cli_prompt_t *values;
} iree_llm_cli_prompts_t;

static iree_llm_cli_prompts_t iree_llm_cli_prompts = {
    .max_new_tokens = IREE_LLM_CLI_DEFAULT_MAX_NEW_TOKENS,
};

static iree_status_t
iree_llm_cli_parse_max_new_tokens(iree_string_view_t flag_name, void *storage,
                                  iree_string_view_t value) {
  iree_llm_cli_prompts_t *prompts = (iree_llm_cli_prompts_t *)storage;
  int32_t max_new_tokens = 0;
  if (!iree_string_view_atoi_int32(value, &max_new_tokens) ||
      max_new_tokens < 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--max_new_tokens='%.*s' is not a non-negative "
                            "integer",
                            (int)value.size, value.data);
  }
  prompts->max_new_tokens = (iree_host_size_t)max_new_tokens;
  prompts->max_new_tokens_unused = true;
  return iree_ok_status();
}

static void iree_llm_cli_print_max_new_tokens(iree_string_view_t flag_name,
                                              void *storage, FILE *file) {
  const iree_llm_cli_prompts_t *prompts = (iree_llm_cli_prompts_t *)storage;
  fprintf(file, "--%.*s=%zu\n", (int)flag_name.size, flag_name.data,
          prompts->max_new_tokens);
}

IREE_FLAG_CALLBACK(iree_llm_cli_parse_max_new_tokens,
                   iree_llm_cli_print_max_new_tokens, &iree_llm_cli_prompts,
                   max_new_tokens,
                   "Maximum number of tokens to generate after each prompt "
                   "that follows on the command line, up to the next "
                   "--max_new_tokens (default 64).");

static iree_status_t iree_llm_cli_parse_prefill_logits_output(
    iree_string_view_t flag_name, void *storage, iree_string_view_t value) {
  iree_llm_cli_prompts_t *prompts = (iree_llm_cli_prompts_t *)storage;
  if (!iree_string_view_is_empty(prompts->prefill_logits_output)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--prefill_logits_output='%.*s' follows another "
                            "one for the same prompt",
                            (int)value.size, value.data);
  }
  prompts->prefill_logits_output = value;
  return iree_ok_status();
}

static void
iree_llm_cli_print_prefill_logits_output(iree_string_view_t flag_name,
                                         void *storage, FILE *file) {
  const iree_llm_cli_prompts_t *prompts = (iree_llm_cli_prompts_t *)storage;
  bool printed = false;
  for (iree_host_size_t i = 0; i < prompts->count; ++i) {
    const iree_string_view_t path = prompts->values[i].prefill_logits_output;
    if (iree_string_view_is_empty(path))
      continue;
    fprintf(file, "--%.*s=%.*s\n", (int)flag_name.size, flag_name.data,
            (int)path.size, path.data);
    printed = true;
  }
  // One after the last prompt, for the first --interactive prompt.
  if (!iree_string_view_is_empty(prompts->prefill_logits_output)) {
    fprintf(file, "--%.*s=%.*s\n", (int)flag_name.size, flag_name.data,
            (int)prompts->prefill_logits_output.size,
            prompts->prefill_logits_output.data);
    printed = true;
  }
  if (!printed) {
    fprintf(file, "# --%.*s=...\n", (int)flag_name.size, flag_name.data);
  }
}

IREE_FLAG_CALLBACK(iree_llm_cli_parse_prefill_logits_output,
                   iree_llm_cli_print_prefill_logits_output,
                   &iree_llm_cli_prompts, prefill_logits_output,
                   "File to write prefill's logits of the prompt that follows "
                   "on the command line to, as .npy: [1, P, vocab] for all P "
                   "padded positions, which for a further prompt start with "
                   "the token generated before it. Applies to that one "
                   "prompt only.");

// Appends a prompt with the current settings.
static iree_status_t iree_llm_cli_append_prompt(iree_llm_cli_prompts_t *prompts,
                                                iree_string_view_t value,
                                                bool is_file) {
  if (prompts->count == prompts->capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        iree_allocator_system(), /*minimum_capacity=*/4,
        sizeof(prompts->values[0]), &prompts->capacity,
        (void **)&prompts->values));
  }
  prompts->values[prompts->count++] = (iree_llm_cli_prompt_t){
      .value = value,
      .is_file = is_file,
      .max_new_tokens = prompts->max_new_tokens,
      .prefill_logits_output = prompts->prefill_logits_output,
      .attachment = prompts->attachment,
  };
  prompts->prefill_logits_output = iree_string_view_empty();
  prompts->attachment = iree_string_view_empty();
  prompts->max_new_tokens_unused = false;
  return iree_ok_status();
}

static iree_status_t iree_llm_cli_parse_prompt(iree_string_view_t flag_name,
                                               void *storage,
                                               iree_string_view_t value) {
  return iree_llm_cli_append_prompt((iree_llm_cli_prompts_t *)storage, value,
                                    /*is_file=*/false);
}

static iree_status_t
iree_llm_cli_parse_prompt_file(iree_string_view_t flag_name, void *storage,
                               iree_string_view_t value) {
  return iree_llm_cli_append_prompt((iree_llm_cli_prompts_t *)storage, value,
                                    /*is_file=*/true);
}

// Prints the --prompt or the --prompt_file flags, as |is_file| says, or a
// placeholder if there are none, as IREE's list flags do.
static void iree_llm_cli_print_prompts(iree_string_view_t flag_name,
                                       const iree_llm_cli_prompts_t *prompts,
                                       bool is_file, FILE *file) {
  bool printed = false;
  for (iree_host_size_t i = 0; i < prompts->count; ++i) {
    const iree_llm_cli_prompt_t *prompt = &prompts->values[i];
    if (prompt->is_file != is_file)
      continue;
    fprintf(file, "--%.*s=%.*s\n", (int)flag_name.size, flag_name.data,
            (int)prompt->value.size, prompt->value.data);
    printed = true;
  }
  if (!printed) {
    fprintf(file, "# --%.*s=...\n", (int)flag_name.size, flag_name.data);
  }
}

static void iree_llm_cli_print_prompt(iree_string_view_t flag_name,
                                      void *storage, FILE *file) {
  iree_llm_cli_print_prompts(flag_name, (iree_llm_cli_prompts_t *)storage,
                             /*is_file=*/false, file);
}

static void iree_llm_cli_print_prompt_file(iree_string_view_t flag_name,
                                           void *storage, FILE *file) {
  iree_llm_cli_print_prompts(flag_name, (iree_llm_cli_prompts_t *)storage,
                             /*is_file=*/true, file);
}

IREE_FLAG_CALLBACK(iree_llm_cli_parse_prompt, iree_llm_cli_print_prompt,
                   &iree_llm_cli_prompts, prompt,
                   "Prompt text, used as is, or put into the --chat_template. "
                   "Repeatable: each further prompt continues the sequence "
                   "after the tokens generated so far, as a further turn of a "
                   "conversation.");
IREE_FLAG_CALLBACK(iree_llm_cli_parse_prompt_file,
                   iree_llm_cli_print_prompt_file, &iree_llm_cli_prompts,
                   prompt_file,
                   "File to read a prompt from, instead of giving its text "
                   "with --prompt; both can be mixed, in any order.");

IREE_FLAG(string, chat_template, "",
          "File with a chat template that every prompt is put into, used "
          "verbatim: {prompt} marks where the prompt goes, and the text "
          "before an optional {turn} (e.g. the system prompt) goes in front "
          "of the first prompt only. Each further prompt gets the text after "
          "{turn}, which follows the last generated token, e.g. the "
          "end-of-turn token. Without it, prompts are used as is.");

//===----------------------------------------------------------------------===//
// Setup from flags
//===----------------------------------------------------------------------===//

// Returns the device of |cli| that its allocator belongs to: the one the
// tooling chose as the lead device (the first unless flags say otherwise).
static iree_hal_device_t *
iree_llm_cli_find_lead_device(const iree_llm_cli_t *cli) {
  if (!cli->device_list)
    return NULL;
  for (iree_host_size_t i = 0; i < cli->device_list->count; ++i) {
    iree_hal_device_t *device = iree_hal_device_list_at(cli->device_list, i);
    if (iree_hal_device_allocator(device) == cli->device_allocator)
      return device;
  }
  return iree_hal_device_list_at(cli->device_list, 0);
}

// Loads the --module= modules, creates a context for them on the --device=
// device(s) in |cli|, and the model on it. The last module is the model's.
static iree_status_t iree_llm_cli_create_model(iree_llm_cli_t *cli) {
  if (FLAG_block_seq_stride <= 0 || FLAG_min_prefill_blocks <= 0 ||
      FLAG_max_seq_len <= 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--block_seq_stride, --min_prefill_blocks and "
                            "--max_seq_len must be positive");
  }
  iree_llm_model_options_t options;
  iree_llm_model_options_initialize(&options);
  options.max_seq_len = (iree_host_size_t)FLAG_max_seq_len;
  options.block_seq_stride = (iree_host_size_t)FLAG_block_seq_stride;
  options.min_prefill_blocks = (iree_host_size_t)FLAG_min_prefill_blocks;
  options.prefill_function = iree_make_cstring_view(FLAG_prefill_function);
  options.decode_function = iree_make_cstring_view(FLAG_decode_function);

  iree_tooling_module_list_t module_list;
  iree_tooling_module_list_initialize(&module_list);
  IREE_RETURN_IF_ERROR(iree_tooling_load_modules_from_flags(
                           cli->instance, cli->host_allocator, &module_list),
                       "loading modules");
  iree_status_t status = iree_ok_status();
  if (module_list.count == 0) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "no module given; use --module=model.vmfb");
  }
  if (iree_status_is_ok(status)) {
    status = iree_status_annotate_f(
        iree_tooling_create_context_from_flags(
            cli->instance, module_list.count, module_list.values,
            /*default_device_uri=*/iree_string_view_empty(),
            cli->host_allocator, &cli->context, &cli->device_list,
            &cli->device_allocator, &cli->replay_recorder),
        "creating VM context");
  }
  if (iree_status_is_ok(status)) {
    cli->lead_device = iree_llm_cli_find_lead_device(cli);
    if (!cli->lead_device) {
      status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                "the module does not use a HAL device");
    }
  }
  if (iree_status_is_ok(status)) {
    cli->main_module = module_list.values[module_list.count - 1];
    iree_vm_module_retain(cli->main_module);
    status =
        iree_llm_model_create(cli->context, cli->lead_device, cli->main_module,
                              &options, cli->host_allocator, &cli->model);
  }
  iree_tooling_module_list_reset(&module_list);
  return status;
}

// Sets |cli|'s stop tokens from --stop_token_id, else the eos_token_id of
// --hf_dir, else the tokenizer's EOS token; none with --ignore_eos.
static iree_status_t iree_llm_cli_parse_stop_tokens(iree_llm_cli_t *cli) {
  int64_t *out_values = cli->stop_tokens;
  iree_host_size_t *out_count = &cli->stop_token_count;
  *out_count = 0;
  if (FLAG_ignore_eos)
    return iree_ok_status();
  const iree_flag_string_list_t list = FLAG_stop_token_id_list();
  if (list.count > IREE_LLM_HF_MAX_STOP_TOKENS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "at most %d --stop_token_id flags",
                            IREE_LLM_HF_MAX_STOP_TOKENS);
  }
  for (iree_host_size_t i = 0; i < list.count; ++i) {
    int64_t value = 0;
    if (!iree_string_view_atoi_int64(list.values[i], &value)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "--stop_token_id='%.*s' is not an integer",
                              (int)list.values[i].size, list.values[i].data);
    }
    out_values[(*out_count)++] = value;
  }
  if (*out_count == 0) {
    memcpy(out_values, cli->hf_text_config.stop_tokens,
           cli->hf_text_config.stop_token_count * sizeof(*out_values));
    *out_count = cli->hf_text_config.stop_token_count;
  }
  if (*out_count == 0) {
    int64_t eos = iree_llm_tokenizer_eos_token(cli->tokenizer);
    if (eos >= 0)
      out_values[(*out_count)++] = eos;
  }
  return iree_ok_status();
}

iree_status_t iree_llm_cli_attach(iree_string_view_t attachment) {
  if (!iree_string_view_is_empty(iree_llm_cli_prompts.attachment)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "'%.*s' follows another attachment for the same "
                            "prompt; a prompt takes one",
                            (int)attachment.size, attachment.data);
  }
  iree_llm_cli_prompts.attachment = attachment;
  return iree_ok_status();
}

iree_string_view_t iree_llm_cli_hf_dir(void) {
  return iree_make_cstring_view(FLAG_hf_dir);
}

iree_status_t iree_llm_cli_initialize(const char *tool_name,
                                      iree_allocator_t host_allocator,
                                      iree_llm_cli_t *out_cli) {
  memset(out_cli, 0, sizeof(*out_cli));
  out_cli->tool_name = tool_name;
  out_cli->host_allocator = host_allocator;
  if (FLAG_hf_dir[0] != '\0') {
    IREE_RETURN_IF_ERROR(
        iree_llm_hf_load_text_config(iree_make_cstring_view(FLAG_hf_dir),
                                     host_allocator, &out_cli->hf_text_config),
        "--hf_dir=%s", FLAG_hf_dir);
  }
  const char *tokenizer_path = FLAG_tokenizer[0] != '\0'
                                   ? FLAG_tokenizer
                                   : out_cli->hf_text_config.tokenizer_path;
  if (tokenizer_path[0] == '\0') {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing --tokenizer=tokenizer.json, or "
                            "--hf_dir with one");
  }
  IREE_RETURN_IF_ERROR(
      iree_llm_tokenizer_load_file(iree_make_cstring_view(tokenizer_path),
                                   host_allocator, &out_cli->tokenizer));
  IREE_RETURN_IF_ERROR(iree_llm_cli_parse_stop_tokens(out_cli));
  if (FLAG_chat_template[0] != '\0') {
    IREE_RETURN_IF_ERROR(iree_llm_chat_template_load_file(
                             iree_make_cstring_view(FLAG_chat_template),
                             host_allocator, &out_cli->chat_template),
                         "--chat_template");
  }
  IREE_RETURN_IF_ERROR(
      iree_tooling_create_instance(host_allocator, &out_cli->instance));
  return iree_llm_cli_create_model(out_cli);
}

void iree_llm_cli_deinitialize(iree_llm_cli_t *cli) {
  iree_llm_model_free(cli->model);
  iree_vm_module_release(cli->main_module);
  iree_vm_context_release(cli->context);
  if (cli->replay_recorder) {
    iree_status_ignore(iree_hal_replay_recorder_close(cli->replay_recorder));
    iree_hal_replay_recorder_release(cli->replay_recorder);
  }
  iree_hal_allocator_release(cli->device_allocator);
  iree_hal_device_list_free(cli->device_list);
  iree_vm_instance_release(cli->instance);
  if (cli->tokenizer)
    iree_tokenizer_free(cli->tokenizer);
  iree_llm_chat_template_deinitialize(&cli->chat_template);
  iree_allocator_free(iree_allocator_system(), iree_llm_cli_prompts.values);
  iree_llm_cli_prompts.values = NULL;
  iree_llm_cli_prompts.count = 0;
  iree_llm_cli_prompts.capacity = 0;
  iree_llm_cli_prompts.attachment = iree_string_view_empty();
  memset(cli, 0, sizeof(*cli));
}

iree_host_size_t iree_llm_cli_prompt_count(void) {
  return iree_llm_cli_prompts.count;
}

bool iree_llm_cli_is_interactive(void) { return FLAG_interactive; }

// Checks the prompts from --prompt and --prompt_file. With --interactive,
// there may be none, and the flags after the last one are for the prompts
// from stdin.
static iree_status_t iree_llm_cli_check_prompts(void) {
  if (FLAG_interactive)
    return iree_ok_status();
  if (iree_llm_cli_prompts.count == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "no prompt given; pass --prompt, --prompt_file "
                            "or --interactive");
  }
  if (iree_llm_cli_prompts.max_new_tokens_unused) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--max_new_tokens after the last prompt applies to "
                            "no prompt; put it before the prompts it is for");
  }
  if (!iree_string_view_is_empty(iree_llm_cli_prompts.attachment)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "'%.*s' after the last prompt is attached to no "
                            "prompt; put it before the prompt it is for",
                            (int)iree_llm_cli_prompts.attachment.size,
                            iree_llm_cli_prompts.attachment.data);
  }
  if (!iree_string_view_is_empty(iree_llm_cli_prompts.prefill_logits_output)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--prefill_logits_output after the last prompt "
                            "applies to no prompt; put it before the prompt "
                            "it is for");
  }
  return iree_ok_status();
}
iree_status_t iree_llm_cli_encode_prompt(const iree_llm_cli_t *cli,
                                         iree_string_view_t text,
                                         iree_host_size_t index,
                                         iree_string_view_t image_text,
                                         int64_t **out_tokens,
                                         iree_host_size_t *out_count) {
  *out_tokens = NULL;
  *out_count = 0;
  char *templated = NULL;
  iree_host_size_t templated_size = 0;
  iree_status_t status = iree_llm_chat_template_apply(
      &cli->chat_template, text, /*is_first_prompt=*/index == 0, image_text,
      cli->host_allocator, &templated, &templated_size);
  text = iree_make_string_view(templated, templated_size);
  if (iree_status_is_ok(status)) {
    status = iree_llm_tokenizer_encode(
        cli->tokenizer, text, FLAG_add_special_tokens && index == 0,
        cli->host_allocator, out_tokens, out_count);
  }
  iree_allocator_free(cli->host_allocator, templated);
  return status;
}

void iree_llm_cli_turn_deinitialize(iree_llm_cli_turn_t *turn,
                                    iree_allocator_t host_allocator) {
  iree_vm_list_release(turn->prefill_inputs);
  iree_allocator_free(host_allocator, turn->tokens);
  memset(turn, 0, sizeof(*turn));
}

iree_status_t iree_llm_cli_build_text_turn(const iree_llm_cli_t *cli,
                                           iree_string_view_t text,
                                           iree_host_size_t index,
                                           iree_llm_cli_turn_t *out_turn) {
  const iree_time_t start = iree_time_now();
  IREE_RETURN_IF_ERROR(iree_llm_cli_encode_prompt(
      cli, text, index, /*image_text=*/iree_string_view_empty(),
      &out_turn->tokens, &out_turn->token_count));
  out_turn->tokenize_duration = iree_time_now() - start;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Generation
//===----------------------------------------------------------------------===//

static void iree_llm_cli_print_ids(const char *label, const int64_t *tokens,
                                   iree_host_size_t count) {
  fprintf(stderr, "%s:", label);
  for (iree_host_size_t i = 0; i < count; ++i) {
    fprintf(stderr, "%s%" PRId64, i ? "," : " ", tokens[i]);
  }
  fputc('\n', stderr);
}

static iree_status_t iree_llm_cli_write_text(void *user_data,
                                             iree_string_view_t text) {
  fwrite(text.data, 1, text.size, stdout);
  // Streams the text as it is generated, also when stdout is a pipe.
  fflush(stdout);
  return iree_ok_status();
}

// Receives the generated tokens: records them and prints their text.
typedef struct iree_llm_cli_output_t {
  iree_llm_detokenizer_t detokenizer;
  int64_t *tokens;
  iree_host_size_t count;
  iree_host_size_t capacity;
} iree_llm_cli_output_t;

static iree_status_t iree_llm_cli_on_token(void *user_data, int64_t token,
                                           bool *out_stop) {
  iree_llm_cli_output_t *output = (iree_llm_cli_output_t *)user_data;
  if (output->count < output->capacity)
    output->tokens[output->count++] = token;
  iree_status_t status = iree_llm_detokenizer_feed(&output->detokenizer, token);
  fflush(stdout);
  return status;
}

// Copies |logits| from |device| to the host, as iree-run-module does with its
// outputs, and writes them to the .npy file |path|.
static iree_status_t iree_llm_cli_write_logits(
    iree_hal_device_t *device, iree_hal_buffer_view_t *logits,
    iree_string_view_t path, iree_allocator_t host_allocator) {
  iree_vm_list_t *list = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_list_create(iree_vm_make_undefined_type_def(), 1,
                                           host_allocator, &list));
  iree_vm_ref_t ref = iree_hal_buffer_view_retain_ref(logits);
  iree_status_t status = iree_vm_list_push_ref_move(list, &ref);
  if (iree_status_is_ok(status)) {
    const iree_hal_buffer_params_t host_params = {
        .usage = IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_MAPPING,
        .access = IREE_HAL_MEMORY_ACCESS_ALL,
        .type = IREE_HAL_MEMORY_TYPE_HOST_LOCAL |
                IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
        .queue_affinity = IREE_HAL_QUEUE_AFFINITY_ANY,
    };
    status = iree_status_annotate(
        iree_tooling_transfer_variants(
            list, device, iree_hal_device_allocator(device), host_params,
            /*wait_fence=*/NULL, /*signal_fence=*/NULL),
        IREE_SV("copying prefill's logits to the host"));
  }
  iree_io_stream_t *stream = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_status_annotate_f(
        iree_io_stdio_stream_open(IREE_IO_STDIO_STREAM_MODE_WRITE |
                                      IREE_IO_STDIO_STREAM_MODE_DISCARD,
                                  path, host_allocator, &stream),
        "opening '%.*s'", (int)path.size, path.data);
  }
  if (iree_status_is_ok(status)) {
    status = iree_status_annotate_f(
        iree_numpy_npy_save_ndarray(
            stream, IREE_NUMPY_NPY_SAVE_OPTION_DEFAULT,
            iree_vm_list_get_buffer_view_assign(list, 0), host_allocator),
        "writing prefill's logits to '%.*s'", (int)path.size, path.data);
  }
  iree_io_stream_release(stream);
  iree_vm_list_release(list);
  return status;
}

// Fits any label iree_llm_cli_format_prompt_label formats.
#define IREE_LLM_CLI_PROMPT_LABEL_CAPACITY 64

// Formats how messages name prompt |index| of |count| (0 if not known yet,
// with --interactive) into |buffer| and returns it: "prompt 2 of 3",
// "prompt 2", or "" if it is the only prompt.
static const char *iree_llm_cli_format_prompt_label(
    iree_host_size_t index, iree_host_size_t count,
    char buffer[IREE_LLM_CLI_PROMPT_LABEL_CAPACITY]) {
  if (count == 1) {
    buffer[0] = '\0';
  } else if (count == 0) {
    snprintf(buffer, IREE_LLM_CLI_PROMPT_LABEL_CAPACITY, "prompt %zu",
             index + 1);
  } else {
    snprintf(buffer, IREE_LLM_CLI_PROMPT_LABEL_CAPACITY, "prompt %zu of %zu",
             index + 1, count);
  }
  return buffer;
}

// Annotates a failed |status| with the prompt |label| names, from
// iree_llm_cli_format_prompt_label, if it names one.
static iree_status_t iree_llm_cli_annotate_prompt(iree_status_t status,
                                                  const char *label) {
  if (iree_status_is_ok(status) || label[0] == '\0')
    return status;
  return iree_status_annotate_f(status, "at %s", label);
}

// Prints the statistics of |turn|, the prompt |label| names, from
// iree_llm_cli_format_prompt_label.
static void iree_llm_cli_print_stats(const char *tool_name, const char *label,
                                     const iree_llm_cli_turn_t *turn,
                                     const iree_llm_generate_stats_t *stats) {
  const double encode_ms = turn->tokenize_duration / 1e6;
  const double prefill_ms = stats->prefill_duration / 1e6;
  const double decode_ms = stats->decode_duration / 1e6;
  const iree_host_size_t steps = stats->decode_steps;
  if (label[0] != '\0') {
    fprintf(stderr, "\n--- %s: %s ---\n", tool_name, label);
  } else {
    fprintf(stderr, "\n--- %s ---\n", tool_name);
  }
  if (stats->start_position > 0) {
    fprintf(stderr,
            "prompt:  %zu tokens (prefilled after the last generated token, "
            "at positions %zu-%zu, padded to %zu), tokenized in %.2f ms\n",
            stats->prompt_length, stats->start_position,
            stats->start_position + stats->prefill_length - 1,
            stats->padded_length, encode_ms);
  } else {
    fprintf(stderr,
            "prompt:  %zu tokens (padded to %zu), tokenized in %.2f ms\n",
            stats->prompt_length, stats->padded_length, encode_ms);
  }
  // Aligned with the values below, e.g. "vision:  12.34 ms".
  for (iree_host_size_t i = 0; i < turn->timing_count; ++i) {
    const int padding = 8 - (int)strlen(turn->timings[i].name);
    fprintf(stderr, "%s:%*s%.2f ms\n", turn->timings[i].name,
            padding > 1 ? padding : 1, "", turn->timings[i].duration / 1e6);
  }
  fprintf(stderr,
          "prefill: %.2f ms (%.1f tokens/s)\n"
          "decode:  %zu steps in %.2f ms (%.2f ms/token, %.2f tokens/s)\n"
          "generated %zu tokens, stopped: %s\n",
          prefill_ms,
          prefill_ms > 0 ? stats->prefill_length / (prefill_ms / 1e3) : 0.0,
          steps, decode_ms, steps ? decode_ms / steps : 0.0,
          decode_ms > 0 ? steps / (decode_ms / 1e3) : 0.0,
          stats->generated_count,
          iree_llm_stop_reason_string(stats->stop_reason));
}

// Generates from |prompt_flag|, prompt |index| of |count| (0 if not known yet),
// continuing the model's sequence.
//
// If |out_skipped| is not NULL, a prompt that has no tokens or does not fit in
// the KV cache is skipped instead of failing: a message says why on stderr,
// |*out_skipped| is set, and the sequence stays as it was.
static iree_status_t iree_llm_cli_generate_turn(
    iree_llm_cli_t *cli, iree_llm_cli_turn_builder_t builder,
    iree_llm_generate_params_t params, const iree_llm_cli_prompt_t *prompt_flag,
    iree_host_size_t index, iree_host_size_t count, bool *out_skipped) {
  if (out_skipped)
    *out_skipped = false;
  iree_allocator_t host_allocator = cli->host_allocator;
  iree_llm_model_t *model = cli->model;
  params.max_new_tokens = prompt_flag->max_new_tokens;
  const iree_string_view_t logits_output = prompt_flag->prefill_logits_output;
  char label[IREE_LLM_CLI_PROMPT_LABEL_CAPACITY];
  iree_llm_cli_format_prompt_label(index, count, label);

  iree_io_file_contents_t *contents = NULL;
  iree_string_view_t text = prompt_flag->value;
  if (prompt_flag->is_file) {
    IREE_RETURN_IF_ERROR(iree_llm_cli_annotate_prompt(
        iree_status_annotate_f(iree_io_file_contents_read(prompt_flag->value,
                                                          host_allocator,
                                                          &contents),
                               "reading '%.*s'", (int)prompt_flag->value.size,
                               prompt_flag->value.data),
        label));
    text = iree_make_string_view((const char *)contents->const_buffer.data,
                                 contents->const_buffer.data_length);
  }
  iree_llm_cli_turn_t turn;
  memset(&turn, 0, sizeof(turn));
  iree_status_t status = builder.fn(builder.user_data, cli, text, index,
                                    prompt_flag->attachment, &turn);
  iree_io_file_contents_free(contents);
  if (!iree_status_is_ok(status)) {
    iree_llm_cli_turn_deinitialize(&turn, host_allocator);
    return iree_llm_cli_annotate_prompt(status, label);
  }
  const iree_host_size_t prompt_length = turn.token_count;
  if (out_skipped && (prompt_length == 0 ||
                      !iree_llm_generate_prompt_fits(model, prompt_length))) {
    if (prompt_length == 0) {
      fprintf(stderr, "%s: the prompt has no tokens; skipped\n",
              cli->tool_name);
    } else {
      fprintf(stderr,
              "%s: the prompt's %zu tokens do not fit in the KV cache (%zu of "
              "--max_seq_len=%zu positions used); skipped\n",
              cli->tool_name, prompt_length, iree_llm_model_position(model),
              iree_llm_model_options(model)->max_seq_len);
    }
    iree_llm_cli_turn_deinitialize(&turn, host_allocator);
    *out_skipped = true;
    return iree_ok_status();
  }
  if (prompt_length == 0) {
    iree_llm_cli_turn_deinitialize(&turn, host_allocator);
    return iree_llm_cli_annotate_prompt(
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "the prompt has no tokens"),
        label);
  }
  if (FLAG_print_token_ids) {
    iree_llm_cli_print_ids("prompt token ids", turn.tokens, prompt_length);
  }

  iree_llm_cli_output_t output;
  memset(&output, 0, sizeof(output));
  output.capacity = params.max_new_tokens;
  status = iree_allocator_malloc_array(
      host_allocator, iree_max(output.capacity, 1), sizeof(*output.tokens),
      (void **)&output.tokens);
  if (iree_status_is_ok(status)) {
    const iree_llm_text_callback_t write_text = {iree_llm_cli_write_text, NULL};
    status = iree_llm_detokenizer_initialize(
        cli->tokenizer, /*skip_special_tokens=*/!FLAG_print_special_tokens,
        write_text, host_allocator, &output.detokenizer);
  }

  iree_llm_generate_stats_t stats;
  memset(&stats, 0, sizeof(stats));
  iree_hal_buffer_view_t *prefill_logits = NULL;
  if (iree_status_is_ok(status)) {
    const iree_llm_token_callback_t on_token = {iree_llm_cli_on_token, &output};
    params.prefill_function = turn.prefill_function;
    params.prefill_inputs = turn.prefill_inputs;
    status = iree_llm_generate(
        model, turn.tokens, prompt_length, &params, on_token, &stats,
        iree_string_view_is_empty(logits_output) ? NULL : &prefill_logits);
  }
  if (iree_status_is_ok(status)) {
    status = iree_llm_detokenizer_finish(&output.detokenizer);
    fputc('\n', stdout);
    fflush(stdout);
  }

  if (iree_status_is_ok(status) && FLAG_print_token_ids) {
    iree_llm_cli_print_ids("generated token ids", output.tokens, output.count);
  }
  if (iree_status_is_ok(status) && prefill_logits) {
    status = iree_llm_cli_write_logits(cli->lead_device, prefill_logits,
                                       logits_output, host_allocator);
  }
  if (iree_status_is_ok(status) && FLAG_print_stats) {
    iree_llm_cli_print_stats(cli->tool_name, label, &turn, &stats);
  }
  status = iree_llm_cli_annotate_prompt(status, label);

  iree_hal_buffer_view_release(prefill_logits);
  iree_llm_detokenizer_deinitialize(&output.detokenizer);
  iree_allocator_free(host_allocator, output.tokens);
  iree_llm_cli_turn_deinitialize(&turn, host_allocator);
  return status;
}

// Reads prompts from stdin, one per line, and generates from each in turn,
// continuing the sequence, until EOF or until the KV cache has no room for
// another prompt. The first is prompt |index|.
static iree_status_t iree_llm_cli_generate_interactive(
    iree_llm_cli_t *cli, iree_llm_cli_turn_builder_t builder,
    const iree_llm_generate_params_t *params, iree_host_size_t index) {
  iree_llm_model_t *model = cli->model;
  // The flags for interactive prompts.
  // prefill_logits_output is cleared after the first interactive prompt.
  iree_llm_cli_prompt_t prompt = {
      .is_file = false,
      .max_new_tokens = iree_llm_cli_prompts.max_new_tokens,
      .prefill_logits_output = iree_llm_cli_prompts.prefill_logits_output,
  };
  // The attachment for the next prompt: the one after the last flag prompt,
  // then from |builder.attach_command| lines, copied into |attachment_buffer|.
  iree_string_view_t attachment = iree_llm_cli_prompts.attachment;
  char *attachment_buffer = NULL;
  const iree_string_view_t attach_command =
      builder.attach_command ? iree_make_cstring_view(builder.attach_command)
                             : iree_string_view_empty();
  // getline's buffer, reused for each line.
  char *line = NULL;
  size_t line_capacity = 0;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status)) {
    // Even the shortest prompt, one token, does not fit any more.
    if (!iree_llm_generate_prompt_fits(model, 1)) {
      fprintf(stderr,
              "%s: the KV cache has no room for another prompt "
              "(%zu of --max_seq_len=%zu positions used)\n",
              cli->tool_name, iree_llm_model_position(model),
              iree_llm_model_options(model)->max_seq_len);
      break;
    }
    fputs("prompt> ", stdout);
    fflush(stdout);
    ssize_t length = getline(&line, &line_capacity, stdin);
    if (length < 0) {
      // Ends the line after `prompt> `.
      fputc('\n', stdout);
      fflush(stdout);
      if (ferror(stdin)) {
        status = iree_make_status(IREE_STATUS_UNAVAILABLE,
                                  "reading a prompt from stdin failed");
      }
      break;
    }
    while (length > 0 &&
           (line[length - 1] == '\n' || line[length - 1] == '\r')) {
      --length;
    }
    if (length == 0)
      continue;
    iree_string_view_t value =
        iree_make_string_view(line, (iree_host_size_t)length);
    iree_string_view_t command = iree_string_view_empty();
    iree_string_view_t argument = iree_string_view_empty();
    iree_string_view_split(value, ' ', &command, &argument);
    if (!iree_string_view_is_empty(attach_command) &&
        iree_string_view_equal(command, attach_command)) {
      argument = iree_string_view_trim(argument);
      if (iree_string_view_is_empty(argument)) {
        fprintf(stderr, "%s: usage: %s PATH\n", cli->tool_name,
                builder.attach_command);
        continue;
      }
      free(attachment_buffer);
      attachment_buffer = strndup(argument.data, argument.size);
      if (!attachment_buffer) {
        status =
            iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "copying '%.*s'",
                             (int)argument.size, argument.data);
        break;
      }
      attachment = iree_make_cstring_view(attachment_buffer);
      fprintf(stderr, "%s: '%s' is attached to the next prompt\n",
              cli->tool_name, attachment_buffer);
      continue;
    }
    prompt.value = value;
    prompt.attachment = attachment;
    bool skipped = false;
    status = iree_llm_cli_generate_turn(cli, builder, *params, &prompt, index,
                                        /*count=*/0, &skipped);
    if (iree_status_is_ok(status) && !skipped) {
      ++index;
      prompt.prefill_logits_output = iree_string_view_empty();
      attachment = iree_string_view_empty();
    }
  }
  free(attachment_buffer);
  free(line);
  return status;
}

iree_status_t iree_llm_cli_run(iree_llm_cli_t *cli,
                               iree_llm_cli_turn_builder_t builder) {
  IREE_RETURN_IF_ERROR(iree_llm_cli_check_prompts());
  // With --interactive, the number of prompts is not known up front.
  const iree_host_size_t count =
      FLAG_interactive ? 0 : iree_llm_cli_prompts.count;
  iree_llm_generate_params_t params = {
      .pad_token = FLAG_pad_token_id >= 0
                       ? FLAG_pad_token_id
                       : iree_llm_tokenizer_pad_token(cli->tokenizer),
  };
  params.stop_tokens = cli->stop_tokens;
  params.stop_token_count = cli->stop_token_count;

  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < iree_llm_cli_prompts.count && iree_status_is_ok(status); ++i) {
    status = iree_llm_cli_generate_turn(cli, builder, params,
                                        &iree_llm_cli_prompts.values[i], i,
                                        count, /*out_skipped=*/NULL);
  }
  if (iree_status_is_ok(status) && FLAG_interactive) {
    status = iree_llm_cli_generate_interactive(cli, builder, &params,
                                               iree_llm_cli_prompts.count);
  }
  return status;
}
