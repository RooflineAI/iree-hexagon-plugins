// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Runs a compiled causal LM in a greedy token generation loop.
//
// The command line frontend of the LLM inference engine in llm/engine.h, which
// documents the prefill/decode functions the module must export. The prompt is
// tokenized with a HuggingFace tokenizer.json (llm/tokenizer.h), and each
// generated token is detokenized and printed to stdout as it is produced.
// Further prompts continue the sequence, as further turns of a conversation:
// each is prefilled after the tokens so far, and generated from in turn.
//
// Flags that set how to generate, e.g. --max_new_tokens, apply to the prompts
// after them on the command line, so that each prompt can have its own; an
// output for a prompt, --prefill_logits_output, applies to the next one only.
//
// With --interactive, further prompts are read from stdin, one per line, after
// those on the command line, until EOF or until the KV cache has no room for
// another prompt. They get the flags after the last prompt on the command line.
//
// With --chat_template, every prompt is put into a chat template before it is
// tokenized (the system prompt, before {turn}, goes in front
// of the first prompt only; later prompts follow the end-of-turn token):
// Example for Qwen3:
//   <|im_start|>system
//   Answer in one short sentence.<|im_end|>{turn}
//   <|im_start|>user
//   {prompt}<|im_end|>
//   <|im_start|>assistant
//
// Example:
//   iree-run-llm --device=hexagon --module=model.vmfb \
//       --tokenizer=tokenizer.json \
//       --max_new_tokens=32 --prompt="The capital of France is" \
//       --max_new_tokens=16 --prompt=" The capital of Germany is"
//
// A module whose prefill takes more inputs than the prompt, e.g. a VLM's
// language model taking image features, gets them with --prefill_input, or
// from a vision function the module exports next to prefill and decode
// (llm/vlm.h). In one run, iree-run-llm then calls the vision function on
// --vision_input, passes its results to prefill on the device, and decodes:
//   iree-run-llm --device=hexagon --module=model.vmfb \
//       --vision_function=vision --vision_input=@image.npy \
//       --tokenizer=tokenizer.json --prompt_file=prompt.txt
// The prompt must already hold the image's tokens (e.g. Qwen3-VL's
// <|image_pad|> once per image embedding).

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

#include "iree/base/api.h"
#include "iree/base/tooling/flags.h"
#include "iree/hal/api.h"
#include "iree/hal/replay/recorder.h"
#include "iree/io/file_contents.h"
#include "iree/io/stdio_stream.h"
#include "iree/modules/hal/types.h"
#include "iree/tokenizer/tokenizer.h"
#include "iree/tooling/context_util.h"
#include "iree/tooling/function_io.h"
#include "iree/tooling/function_util.h"
#include "iree/tooling/numpy_io.h"
#include "iree/vm/api.h"
#include "llm/engine.h"
#include "llm/tokenizer.h"
#include "llm/vlm.h"

//===----------------------------------------------------------------------===//
// Flags
//===----------------------------------------------------------------------===//

IREE_FLAG(string, tokenizer, "", "Path to a HuggingFace tokenizer.json.");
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
               "tokenizer's EOS token, if it has one.");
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
IREE_FLAG(string, vision_function, "",
          "Name of an exported function of the model's module (e.g. vision) "
          "to run once before prefill, on the --vision_input values. Its "
          "results are passed to prefill after input_length, before any "
          "--prefill_input.");
IREE_FLAG_LIST(string, vision_input,
               "Input of --vision_function, as iree-run-module's --input "
               "(e.g. @image.npy); repeatable, in order.");
IREE_FLAG_LIST(string, vision_output,
               "Where to write a --vision_function result, as "
               "iree-run-module's --output (e.g. @vision_output0.npy); "
               "repeatable, one per result, in order. Only outputs them.");
IREE_FLAG_LIST(string, prefill_input,
               "Value prefill takes after input_length (and after the "
               "--vision_function results), as iree-run-module's --input "
               "(e.g. @image_embeds.npy); repeatable, in order.");

// The prompts, from --prompt and --prompt_file in command line order, each
// with the flags before it: the --max_new_tokens setting, which also applies to
// the prompts after it, and its own --prefill_logits_output.

// Default of --max_new_tokens.
#define IREE_RUN_LLM_DEFAULT_MAX_NEW_TOKENS 64

typedef struct iree_run_llm_prompt_t {
  // The text of a --prompt, or the path of a --prompt_file.
  iree_string_view_t value;
  bool is_file;
  // The --max_new_tokens before it.
  iree_host_size_t max_new_tokens;
  // The --prefill_logits_output right before it, if any; empty otherwise.
  iree_string_view_t prefill_logits_output;
} iree_run_llm_prompt_t;

typedef struct iree_run_llm_prompts_t {
  // The settings for the next prompt.
  iree_host_size_t max_new_tokens;
  // The --prefill_logits_output for the next prompt only, if any.
  iree_string_view_t prefill_logits_output;
  // Whether a --max_new_tokens came after the last prompt, which no prompt
  // uses then; an error, as is a --prefill_logits_output there.
  bool max_new_tokens_unused;
  iree_host_size_t count;
  iree_host_size_t capacity;
  iree_run_llm_prompt_t *values;
} iree_run_llm_prompts_t;

static iree_run_llm_prompts_t iree_run_llm_prompts = {
    .max_new_tokens = IREE_RUN_LLM_DEFAULT_MAX_NEW_TOKENS,
};

static iree_status_t
iree_run_llm_parse_max_new_tokens(iree_string_view_t flag_name, void *storage,
                                  iree_string_view_t value) {
  iree_run_llm_prompts_t *prompts = (iree_run_llm_prompts_t *)storage;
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

static void iree_run_llm_print_max_new_tokens(iree_string_view_t flag_name,
                                              void *storage, FILE *file) {
  const iree_run_llm_prompts_t *prompts = (iree_run_llm_prompts_t *)storage;
  fprintf(file, "--%.*s=%zu\n", (int)flag_name.size, flag_name.data,
          prompts->max_new_tokens);
}

IREE_FLAG_CALLBACK(iree_run_llm_parse_max_new_tokens,
                   iree_run_llm_print_max_new_tokens, &iree_run_llm_prompts,
                   max_new_tokens,
                   "Maximum number of tokens to generate after each prompt "
                   "that follows on the command line, up to the next "
                   "--max_new_tokens (default 64).");

static iree_status_t iree_run_llm_parse_prefill_logits_output(
    iree_string_view_t flag_name, void *storage, iree_string_view_t value) {
  iree_run_llm_prompts_t *prompts = (iree_run_llm_prompts_t *)storage;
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
iree_run_llm_print_prefill_logits_output(iree_string_view_t flag_name,
                                         void *storage, FILE *file) {
  const iree_run_llm_prompts_t *prompts = (iree_run_llm_prompts_t *)storage;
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

IREE_FLAG_CALLBACK(iree_run_llm_parse_prefill_logits_output,
                   iree_run_llm_print_prefill_logits_output,
                   &iree_run_llm_prompts, prefill_logits_output,
                   "File to write prefill's logits of the prompt that follows "
                   "on the command line to, as .npy: [1, P, vocab] for all P "
                   "padded positions, which for a further prompt start with "
                   "the token generated before it. Applies to that one "
                   "prompt only.");

// Appends a prompt with the current settings.
static iree_status_t iree_run_llm_append_prompt(iree_run_llm_prompts_t *prompts,
                                                iree_string_view_t value,
                                                bool is_file) {
  if (prompts->count == prompts->capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        iree_allocator_system(), /*minimum_capacity=*/4,
        sizeof(prompts->values[0]), &prompts->capacity,
        (void **)&prompts->values));
  }
  prompts->values[prompts->count++] = (iree_run_llm_prompt_t){
      .value = value,
      .is_file = is_file,
      .max_new_tokens = prompts->max_new_tokens,
      .prefill_logits_output = prompts->prefill_logits_output,
  };
  prompts->prefill_logits_output = iree_string_view_empty();
  prompts->max_new_tokens_unused = false;
  return iree_ok_status();
}

static iree_status_t iree_run_llm_parse_prompt(iree_string_view_t flag_name,
                                               void *storage,
                                               iree_string_view_t value) {
  return iree_run_llm_append_prompt((iree_run_llm_prompts_t *)storage, value,
                                    /*is_file=*/false);
}

static iree_status_t
iree_run_llm_parse_prompt_file(iree_string_view_t flag_name, void *storage,
                               iree_string_view_t value) {
  return iree_run_llm_append_prompt((iree_run_llm_prompts_t *)storage, value,
                                    /*is_file=*/true);
}

// Prints the --prompt or the --prompt_file flags, as |is_file| says, or a
// placeholder if there are none, as IREE's list flags do.
static void iree_run_llm_print_prompts(iree_string_view_t flag_name,
                                       const iree_run_llm_prompts_t *prompts,
                                       bool is_file, FILE *file) {
  bool printed = false;
  for (iree_host_size_t i = 0; i < prompts->count; ++i) {
    const iree_run_llm_prompt_t *prompt = &prompts->values[i];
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

static void iree_run_llm_print_prompt(iree_string_view_t flag_name,
                                      void *storage, FILE *file) {
  iree_run_llm_print_prompts(flag_name, (iree_run_llm_prompts_t *)storage,
                             /*is_file=*/false, file);
}

static void iree_run_llm_print_prompt_file(iree_string_view_t flag_name,
                                           void *storage, FILE *file) {
  iree_run_llm_print_prompts(flag_name, (iree_run_llm_prompts_t *)storage,
                             /*is_file=*/true, file);
}

IREE_FLAG_CALLBACK(iree_run_llm_parse_prompt, iree_run_llm_print_prompt,
                   &iree_run_llm_prompts, prompt,
                   "Prompt text, used as is, or put into the --chat_template. "
                   "Repeatable: each further prompt continues the sequence "
                   "after the tokens generated so far, as a further turn of a "
                   "conversation.");
IREE_FLAG_CALLBACK(iree_run_llm_parse_prompt_file,
                   iree_run_llm_print_prompt_file, &iree_run_llm_prompts,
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
// Chat template
//===----------------------------------------------------------------------===//

// The --chat_template, split at its markers. The views point into |contents|.
typedef struct iree_run_llm_chat_template_t {
  iree_io_file_contents_t *contents;
  // In front of the first prompt only: the text before {turn}.
  iree_string_view_t preamble;
  // Around every prompt: the text between {turn} and {prompt}, and after it.
  iree_string_view_t prefix;
  iree_string_view_t suffix;
} iree_run_llm_chat_template_t;

// Loaded in main; no contents without --chat_template.
static iree_run_llm_chat_template_t iree_run_llm_chat_template;

// Returns the position of the first |needle| in |value|, or
// IREE_STRING_VIEW_NPOS.
static iree_host_size_t iree_run_llm_find(iree_string_view_t value,
                                          iree_string_view_t needle) {
  for (iree_host_size_t i = 0; i < value.size; ++i) {
    if (iree_string_view_starts_with(iree_string_view_remove_prefix(value, i),
                                     needle))
      return i;
  }
  return IREE_STRING_VIEW_NPOS;
}

// Splits |text| at the first |marker| into the text before and after it.
// Returns false if there is none.
static bool iree_run_llm_split_at(iree_string_view_t text,
                                  iree_string_view_t marker,
                                  iree_string_view_t *out_before,
                                  iree_string_view_t *out_after) {
  const iree_host_size_t position = iree_run_llm_find(text, marker);
  if (position == IREE_STRING_VIEW_NPOS)
    return false;
  *out_before = iree_string_view_substr(text, 0, position);
  *out_after = iree_string_view_substr(text, position + marker.size,
                                       IREE_STRING_VIEW_NPOS);
  return true;
}

static iree_status_t
iree_run_llm_parse_chat_template(iree_string_view_t text,
                                 iree_run_llm_chat_template_t *chat_template) {
  const iree_string_view_t turn_marker = IREE_SV("{turn}");
  const iree_string_view_t prompt_marker = IREE_SV("{prompt}");
  iree_string_view_t turn = text;
  if (iree_run_llm_split_at(text, turn_marker, &chat_template->preamble,
                            &turn) &&
      iree_run_llm_find(turn, turn_marker) != IREE_STRING_VIEW_NPOS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "the chat template has more than one {turn}");
  }
  if (iree_run_llm_find(chat_template->preamble, prompt_marker) !=
          IREE_STRING_VIEW_NPOS ||
      !iree_run_llm_split_at(turn, prompt_marker, &chat_template->prefix,
                             &chat_template->suffix) ||
      iree_run_llm_find(chat_template->suffix, prompt_marker) !=
          IREE_STRING_VIEW_NPOS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "the chat template must hold {prompt} exactly "
                            "once, after any {turn}");
  }
  return iree_ok_status();
}

// Loads --chat_template, if given, into |out_chat_template|, which the caller
// frees with iree_run_llm_chat_template_deinitialize.
static iree_status_t iree_run_llm_load_chat_template(
    iree_allocator_t host_allocator,
    iree_run_llm_chat_template_t *out_chat_template) {
  memset(out_chat_template, 0, sizeof(*out_chat_template));
  if (FLAG_chat_template[0] == '\0')
    return iree_ok_status();
  IREE_RETURN_IF_ERROR(
      iree_io_file_contents_read(iree_make_cstring_view(FLAG_chat_template),
                                 host_allocator, &out_chat_template->contents),
      "reading --chat_template='%s'", FLAG_chat_template);
  const iree_string_view_t text = iree_make_string_view(
      (const char *)out_chat_template->contents->const_buffer.data,
      out_chat_template->contents->const_buffer.data_length);
  return iree_status_annotate_f(
      iree_run_llm_parse_chat_template(text, out_chat_template),
      "in --chat_template='%s'", FLAG_chat_template);
}

static void iree_run_llm_chat_template_deinitialize(
    iree_run_llm_chat_template_t *chat_template) {
  iree_io_file_contents_free(chat_template->contents);
  memset(chat_template, 0, sizeof(*chat_template));
}

// Puts |text| into the chat template, with the preamble in front if it is the
// first prompt, into a string that the caller frees with |host_allocator|.
static iree_status_t iree_run_llm_apply_chat_template(
    const iree_run_llm_chat_template_t *chat_template, iree_string_view_t text,
    bool is_first_prompt, iree_allocator_t host_allocator, char **out_data,
    iree_host_size_t *out_size) {
  *out_data = NULL;
  *out_size = 0;
  const iree_string_view_t parts[] = {
      is_first_prompt ? chat_template->preamble : iree_string_view_empty(),
      chat_template->prefix,
      text,
      chat_template->suffix,
  };
  iree_host_size_t size = 0;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(parts); ++i)
    size += parts[i].size;
  char *data = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, iree_max(size, 1), (void **)&data));
  iree_host_size_t offset = 0;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(parts); ++i) {
    if (parts[i].size == 0)
      continue;
    memcpy(data + offset, parts[i].data, parts[i].size);
    offset += parts[i].size;
  }
  *out_data = data;
  *out_size = size;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Setup from flags
//===----------------------------------------------------------------------===//

// What IREE's tooling creates from the --module= and --device= flags, and the
// model runs in. Outlives the model.
typedef struct iree_run_llm_runtime_t {
  iree_vm_context_t *context;
  // Runs --vision_function of the model's module; NULL without it.
  iree_llm_vision_t *vision;
  iree_hal_device_list_t *device_list;
  // The lead device's allocator, which identifies the lead device.
  iree_hal_allocator_t *device_allocator;
  // Set with --device_replay_output.
  iree_hal_replay_recorder_t *replay_recorder;
} iree_run_llm_runtime_t;

static void iree_run_llm_runtime_deinitialize(iree_run_llm_runtime_t *runtime) {
  iree_llm_vision_free(runtime->vision);
  iree_vm_context_release(runtime->context);
  if (runtime->replay_recorder) {
    iree_status_ignore(
        iree_hal_replay_recorder_close(runtime->replay_recorder));
    iree_hal_replay_recorder_release(runtime->replay_recorder);
  }
  iree_hal_allocator_release(runtime->device_allocator);
  iree_hal_device_list_free(runtime->device_list);
  memset(runtime, 0, sizeof(*runtime));
}

// Returns the device of |runtime| that its allocator belongs to: the one the
// tooling chose as the lead device (the first unless flags say otherwise).
static iree_hal_device_t *
iree_run_llm_lead_device(const iree_run_llm_runtime_t *runtime) {
  if (!runtime->device_list)
    return NULL;
  for (iree_host_size_t i = 0; i < runtime->device_list->count; ++i) {
    iree_hal_device_t *device =
        iree_hal_device_list_at(runtime->device_list, i);
    if (iree_hal_device_allocator(device) == runtime->device_allocator)
      return device;
  }
  return iree_hal_device_list_at(runtime->device_list, 0);
}

// Loads the --module= modules, creates a context for them on the --device=
// device(s) in |runtime|, and the model on it. The last module is the model's.
static iree_status_t iree_run_llm_create_model(iree_vm_instance_t *instance,
                                               iree_allocator_t host_allocator,
                                               iree_run_llm_runtime_t *runtime,
                                               iree_llm_model_t **out_model) {
  if (FLAG_block_seq_stride <= 0 || FLAG_min_prefill_blocks <= 0 ||
      FLAG_max_seq_len <= 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--block_seq_stride, --min_prefill_blocks and "
                            "--max_seq_len must be positive");
  }
  if (FLAG_vision_function[0] == '\0' &&
      (FLAG_vision_input_list().count > 0 ||
       FLAG_vision_output_list().count > 0)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "--vision_input and --vision_output need --vision_function");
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
                           instance, host_allocator, &module_list),
                       "loading modules");
  iree_status_t status = iree_ok_status();
  if (module_list.count == 0) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "no module given; use --module=model.vmfb");
  }
  if (iree_status_is_ok(status)) {
    status = iree_status_annotate_f(
        iree_tooling_create_context_from_flags(
            instance, module_list.count, module_list.values,
            /*default_device_uri=*/iree_string_view_empty(), host_allocator,
            &runtime->context, &runtime->device_list,
            &runtime->device_allocator, &runtime->replay_recorder),
        "creating VM context");
  }
  iree_hal_device_t *lead_device = NULL;
  if (iree_status_is_ok(status)) {
    lead_device = iree_run_llm_lead_device(runtime);
    if (!lead_device) {
      status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                "the module does not use a HAL device");
    }
  }
  iree_vm_module_t *main_module =
      module_list.count > 0 ? module_list.values[module_list.count - 1] : NULL;
  if (iree_status_is_ok(status) && FLAG_vision_function[0] != '\0') {
    status = iree_status_annotate_f(
        iree_llm_vision_create(runtime->context, lead_device, main_module,
                               iree_make_cstring_view(FLAG_vision_function),
                               host_allocator, &runtime->vision),
        "--vision_function=%s", FLAG_vision_function);
  }
  if (iree_status_is_ok(status)) {
    status = iree_llm_model_create(runtime->context, lead_device, main_module,
                                   &options, host_allocator, out_model);
  }
  iree_tooling_module_list_reset(&module_list);
  return status;
}

static iree_status_t
iree_run_llm_load_tokenizer(iree_allocator_t host_allocator,
                            iree_tokenizer_t **out_tokenizer) {
  if (FLAG_tokenizer[0] == '\0') {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing --tokenizer=tokenizer.json");
  }
  return iree_llm_tokenizer_load_file(iree_make_cstring_view(FLAG_tokenizer),
                                      host_allocator, out_tokenizer);
}

// Checks the prompts from --prompt and --prompt_file. With --interactive,
// there may be none, and the flags after the last one are for the prompts
// from stdin.
static iree_status_t iree_run_llm_check_prompts(void) {
  if (FLAG_interactive)
    return iree_ok_status();
  if (iree_run_llm_prompts.count == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "no prompt given; pass --prompt, --prompt_file "
                            "or --interactive");
  }
  if (iree_run_llm_prompts.max_new_tokens_unused) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--max_new_tokens after the last prompt applies to "
                            "no prompt; put it before the prompts it is for");
  }
  if (!iree_string_view_is_empty(iree_run_llm_prompts.prefill_logits_output)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--prefill_logits_output after the last prompt "
                            "applies to no prompt; put it before the prompt "
                            "it is for");
  }
  return iree_ok_status();
}

// Tokenizes |prompt|, number |index| from 0, put into the --chat_template if
// one is given; only the first gets the tokenizer's special tokens, with
// --add_special_tokens, and the template's preamble. The caller frees
// |out_tokens| with |host_allocator|; it may get no tokens.
static iree_status_t iree_run_llm_encode_prompt(
    const iree_tokenizer_t *tokenizer, const iree_run_llm_prompt_t *prompt,
    iree_host_size_t index, iree_allocator_t host_allocator,
    int64_t **out_tokens, iree_host_size_t *out_count) {
  *out_tokens = NULL;
  *out_count = 0;

  iree_io_file_contents_t *contents = NULL;
  iree_string_view_t text = prompt->value;
  if (prompt->is_file) {
    IREE_RETURN_IF_ERROR(
        iree_io_file_contents_read(prompt->value, host_allocator, &contents),
        "reading '%.*s'", (int)prompt->value.size, prompt->value.data);
    text = iree_make_string_view((const char *)contents->const_buffer.data,
                                 contents->const_buffer.data_length);
  }
  iree_status_t status = iree_ok_status();
  char *templated = NULL;
  // apply chat template if given
  if (iree_run_llm_chat_template.contents) {
    iree_host_size_t templated_size = 0;
    status = iree_run_llm_apply_chat_template(
        &iree_run_llm_chat_template, text, /*is_first_prompt=*/index == 0,
        host_allocator, &templated, &templated_size);
    text = iree_make_string_view(templated, templated_size);
  }
  if (iree_status_is_ok(status)) {
    status = iree_llm_tokenizer_encode(tokenizer, text,
                                       FLAG_add_special_tokens && index == 0,
                                       host_allocator, out_tokens, out_count);
  }
  iree_allocator_free(host_allocator, templated);
  iree_io_file_contents_free(contents);
  return status;
}

// At most this many --stop_token_id flags.
#define IREE_RUN_LLM_MAX_STOP_TOKENS 16

// Parses --stop_token_id, defaulting to the tokenizer's EOS token, into
// |out_values|; none with --ignore_eos.
static iree_status_t
iree_run_llm_parse_stop_tokens(const iree_tokenizer_t *tokenizer,
                               int64_t *out_values,
                               iree_host_size_t *out_count) {
  *out_count = 0;
  if (FLAG_ignore_eos)
    return iree_ok_status();
  const iree_flag_string_list_t list = FLAG_stop_token_id_list();
  if (list.count > IREE_RUN_LLM_MAX_STOP_TOKENS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "at most %d --stop_token_id flags",
                            IREE_RUN_LLM_MAX_STOP_TOKENS);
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
    int64_t eos = iree_llm_tokenizer_eos_token(tokenizer);
    if (eos >= 0)
      out_values[(*out_count)++] = eos;
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Prefill inputs
//===----------------------------------------------------------------------===//

// At most this many --prefill_input flags.
#define IREE_RUN_LLM_MAX_PREFILL_INPUTS 32

// Appends every value of |values| to |list|.
static iree_status_t iree_run_llm_append_all(iree_vm_list_t *values,
                                             iree_vm_list_t *list) {
  for (iree_host_size_t i = 0; i < iree_vm_list_size(values); ++i) {
    iree_vm_variant_t value = iree_vm_variant_empty();
    IREE_RETURN_IF_ERROR(iree_vm_list_get_variant_assign(values, i, &value));
    IREE_RETURN_IF_ERROR(iree_vm_list_push_variant_retain(list, &value));
  }
  return iree_ok_status();
}

// Copies the --vision_function |outputs| to the host and writes them to the
// --vision_output targets. A shallow clone is copied, so |outputs| keep their
// device buffers for prefill.
static iree_status_t
iree_run_llm_write_vision_outputs(iree_hal_device_t *device,
                                  iree_vm_list_t *outputs,
                                  iree_allocator_t host_allocator) {
  iree_vm_list_t *copy = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_list_clone(outputs, host_allocator, &copy));
  const iree_hal_buffer_params_t host_params = {
      .usage = IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_MAPPING,
      .access = IREE_HAL_MEMORY_ACCESS_ALL,
      .type =
          IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
      .queue_affinity = IREE_HAL_QUEUE_AFFINITY_ANY,
  };
  iree_status_t status = iree_status_annotate(
      iree_tooling_transfer_variants(copy, device,
                                     iree_hal_device_allocator(device),
                                     host_params, /*wait_fence=*/NULL,
                                     /*signal_fence=*/NULL),
      IREE_SV("copying the --vision_function results to the host"));
  if (iree_status_is_ok(status)) {
    status = iree_status_annotate(
        iree_tooling_write_variants(copy, FLAG_vision_output_list(),
                                    /*max_element_count=*/0,
                                    /*default_stream=*/NULL, host_allocator),
        IREE_SV("writing --vision_output"));
  }
  iree_vm_list_release(copy);
  return status;
}

// Runs --vision_function on the --vision_input values. Sets |out_results| to
// its results, as they are: on the device, for prefill to take. Writes them to
// the --vision_output targets, if any. Sets |out_duration| to the time the
// call took, without that.
static iree_status_t iree_run_llm_run_vision(iree_run_llm_runtime_t *runtime,
                                             iree_hal_device_t *device,
                                             iree_allocator_t host_allocator,
                                             iree_vm_list_t **out_results,
                                             iree_duration_t *out_duration) {
  *out_results = NULL;
  iree_string_view_t arguments_cconv = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(
      iree_llm_vision_arguments_cconv(runtime->vision, &arguments_cconv));

  iree_vm_list_t *inputs = NULL;
  IREE_RETURN_IF_ERROR(iree_tooling_parse_variants(
                           arguments_cconv, FLAG_vision_input_list(), device,
                           runtime->device_allocator, host_allocator, &inputs),
                       "parsing --vision_input");
  iree_vm_list_t *outputs = NULL;
  iree_status_t status = iree_status_annotate_f(
      iree_llm_vision_run(runtime->vision, inputs, &outputs, out_duration),
      "running --vision_function=%s", FLAG_vision_function);
  if (iree_status_is_ok(status) && FLAG_vision_output_list().count > 0)
    status = iree_run_llm_write_vision_outputs(device, outputs, host_allocator);
  if (iree_status_is_ok(status)) {
    *out_results = outputs;
  } else {
    iree_vm_list_release(outputs);
  }
  iree_vm_list_release(inputs);
  return status;
}

// Parses the --prefill_input values and appends them to |list|.
static iree_status_t iree_run_llm_append_prefill_inputs(
    iree_run_llm_runtime_t *runtime, iree_hal_device_t *device,
    iree_allocator_t host_allocator, iree_vm_list_t *list) {
  const iree_flag_string_list_t specs = FLAG_prefill_input_list();
  if (specs.count > IREE_RUN_LLM_MAX_PREFILL_INPUTS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "at most %d --prefill_input flags",
                            IREE_RUN_LLM_MAX_PREFILL_INPUTS);
  }
  // Every value is a reference type (a tensor), as --input parses it.
  char cconv_storage[IREE_RUN_LLM_MAX_PREFILL_INPUTS];
  memset(cconv_storage, 'r', specs.count);
  iree_vm_list_t *values = NULL;
  IREE_RETURN_IF_ERROR(iree_tooling_parse_variants(
                           iree_make_string_view(cconv_storage, specs.count),
                           specs, device, runtime->device_allocator,
                           host_allocator, &values),
                       "parsing --prefill_input");
  iree_status_t status = iree_run_llm_append_all(values, list);
  iree_vm_list_release(values);
  return status;
}

//===----------------------------------------------------------------------===//
// Generation
//===----------------------------------------------------------------------===//

static void iree_run_llm_print_ids(const char *label, const int64_t *tokens,
                                   iree_host_size_t count) {
  fprintf(stderr, "%s:", label);
  for (iree_host_size_t i = 0; i < count; ++i) {
    fprintf(stderr, "%s%" PRId64, i ? "," : " ", tokens[i]);
  }
  fputc('\n', stderr);
}

static iree_status_t iree_run_llm_write_text(void *user_data,
                                             iree_string_view_t text) {
  fwrite(text.data, 1, text.size, stdout);
  // Streams the text as it is generated, also when stdout is a pipe.
  fflush(stdout);
  return iree_ok_status();
}

// Receives the generated tokens: records them and prints their text.
typedef struct iree_run_llm_output_t {
  iree_llm_detokenizer_t detokenizer;
  int64_t *tokens;
  iree_host_size_t count;
  iree_host_size_t capacity;
} iree_run_llm_output_t;

static iree_status_t iree_run_llm_on_token(void *user_data, int64_t token,
                                           bool *out_stop) {
  iree_run_llm_output_t *output = (iree_run_llm_output_t *)user_data;
  if (output->count < output->capacity)
    output->tokens[output->count++] = token;
  iree_status_t status = iree_llm_detokenizer_feed(&output->detokenizer, token);
  fflush(stdout);
  return status;
}

// Copies |logits| from |device| to the host, as iree-run-module does with its
// outputs, and writes them to the .npy file |path|.
static iree_status_t iree_run_llm_write_logits(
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

// Fits any label iree_run_llm_format_prompt_label formats.
#define IREE_RUN_LLM_PROMPT_LABEL_CAPACITY 64

// Formats how messages name prompt |index| of |count| (0 if not known yet,
// with --interactive) into |buffer| and returns it: "prompt 2 of 3",
// "prompt 2", or "" if it is the only prompt.
static const char *iree_run_llm_format_prompt_label(
    iree_host_size_t index, iree_host_size_t count,
    char buffer[IREE_RUN_LLM_PROMPT_LABEL_CAPACITY]) {
  if (count == 1) {
    buffer[0] = '\0';
  } else if (count == 0) {
    snprintf(buffer, IREE_RUN_LLM_PROMPT_LABEL_CAPACITY, "prompt %zu",
             index + 1);
  } else {
    snprintf(buffer, IREE_RUN_LLM_PROMPT_LABEL_CAPACITY, "prompt %zu of %zu",
             index + 1, count);
  }
  return buffer;
}

// Annotates a failed |status| with the prompt |label| names, from
// iree_run_llm_format_prompt_label, if it names one.
static iree_status_t iree_run_llm_annotate_prompt(iree_status_t status,
                                                  const char *label) {
  if (iree_status_is_ok(status) || label[0] == '\0')
    return status;
  return iree_status_annotate_f(status, "at %s", label);
}

// Prints the statistics of the prompt |label| names, from
// iree_run_llm_format_prompt_label.
// |vision_ms| is negative without --vision_function.
static void iree_run_llm_print_stats(const char *label, double encode_ms,
                                     double vision_ms,
                                     const iree_llm_generate_stats_t *stats) {
  const double prefill_ms = stats->prefill_duration / 1e6;
  const double decode_ms = stats->decode_duration / 1e6;
  const iree_host_size_t steps = stats->decode_steps;
  if (label[0] != '\0') {
    fprintf(stderr, "\n--- iree-run-llm: %s ---\n", label);
  } else {
    fprintf(stderr, "\n--- iree-run-llm ---\n");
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
  if (vision_ms >= 0)
    fprintf(stderr, "vision:  %.2f ms\n", vision_ms);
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
// continuing the model's sequence. |device| is the model's lead device, which
// prefill's logits are on. |vision_ms| is the vision encoder's time to report
// in the stats, negative if none.
//
// If |out_skipped| is not NULL, a prompt that has no tokens or does not fit in
// the KV cache is skipped instead of failing: a message says why on stderr,
// |*out_skipped| is set, and the sequence stays as it was.
static iree_status_t iree_run_llm_generate_turn(
    iree_llm_model_t *model, iree_hal_device_t *device,
    const iree_tokenizer_t *tokenizer, iree_llm_generate_params_t params,
    const iree_run_llm_prompt_t *prompt_flag, iree_host_size_t index,
    iree_host_size_t count, double vision_ms, bool *out_skipped,
    iree_allocator_t host_allocator) {
  if (out_skipped)
    *out_skipped = false;
  params.max_new_tokens = prompt_flag->max_new_tokens;
  const iree_string_view_t logits_output = prompt_flag->prefill_logits_output;
  char label[IREE_RUN_LLM_PROMPT_LABEL_CAPACITY];
  iree_run_llm_format_prompt_label(index, count, label);

  const iree_time_t encode_start = iree_time_now();
  int64_t *prompt = NULL;
  iree_host_size_t prompt_length = 0;
  IREE_RETURN_IF_ERROR(iree_run_llm_annotate_prompt(
      iree_run_llm_encode_prompt(tokenizer, prompt_flag, index, host_allocator,
                                 &prompt, &prompt_length),
      label));
  const iree_time_t encode_end = iree_time_now();
  if (out_skipped && (prompt_length == 0 ||
                      !iree_llm_generate_prompt_fits(model, prompt_length))) {
    if (prompt_length == 0) {
      fprintf(stderr, "iree-run-llm: the prompt has no tokens; skipped\n");
    } else {
      fprintf(stderr,
              "iree-run-llm: the prompt's %zu tokens do not fit in the KV "
              "cache (%zu of --max_seq_len=%zu positions used); skipped\n",
              prompt_length, iree_llm_model_position(model),
              iree_llm_model_options(model)->max_seq_len);
    }
    iree_allocator_free(host_allocator, prompt);
    *out_skipped = true;
    return iree_ok_status();
  }
  if (prompt_length == 0) {
    iree_allocator_free(host_allocator, prompt);
    return iree_run_llm_annotate_prompt(
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "the prompt has no tokens"),
        label);
  }
  if (FLAG_print_token_ids) {
    iree_run_llm_print_ids("prompt token ids", prompt, prompt_length);
  }

  iree_run_llm_output_t output;
  memset(&output, 0, sizeof(output));
  output.capacity = params.max_new_tokens;
  iree_status_t status = iree_allocator_malloc_array(
      host_allocator, iree_max(output.capacity, 1), sizeof(*output.tokens),
      (void **)&output.tokens);
  if (iree_status_is_ok(status)) {
    const iree_llm_text_callback_t write_text = {iree_run_llm_write_text, NULL};
    status = iree_llm_detokenizer_initialize(
        tokenizer, /*skip_special_tokens=*/!FLAG_print_special_tokens,
        write_text, host_allocator, &output.detokenizer);
  }

  iree_llm_generate_stats_t stats;
  memset(&stats, 0, sizeof(stats));
  iree_hal_buffer_view_t *prefill_logits = NULL;
  if (iree_status_is_ok(status)) {
    const iree_llm_token_callback_t on_token = {iree_run_llm_on_token, &output};
    status = iree_llm_generate(
        model, prompt, prompt_length, &params, on_token, &stats,
        iree_string_view_is_empty(logits_output) ? NULL : &prefill_logits);
  }
  if (iree_status_is_ok(status)) {
    status = iree_llm_detokenizer_finish(&output.detokenizer);
    fputc('\n', stdout);
    fflush(stdout);
  }

  if (iree_status_is_ok(status) && FLAG_print_token_ids) {
    iree_run_llm_print_ids("generated token ids", output.tokens, output.count);
  }
  if (iree_status_is_ok(status) && prefill_logits) {
    status = iree_run_llm_write_logits(device, prefill_logits, logits_output,
                                       host_allocator);
  }
  if (iree_status_is_ok(status) && FLAG_print_stats) {
    iree_run_llm_print_stats(label, (encode_end - encode_start) / 1e6,
                             vision_ms, &stats);
  }
  status = iree_run_llm_annotate_prompt(status, label);

  iree_hal_buffer_view_release(prefill_logits);
  iree_llm_detokenizer_deinitialize(&output.detokenizer);
  iree_allocator_free(host_allocator, output.tokens);
  iree_allocator_free(host_allocator, prompt);
  return status;
}

// Reads prompts from stdin, one per line, and generates from each in turn,
// continuing the sequence, until EOF or until the KV cache has no room for
// another prompt. The first is prompt |index|.
static iree_status_t iree_run_llm_generate_interactive(
    iree_llm_model_t *model, iree_hal_device_t *device,
    const iree_tokenizer_t *tokenizer, const iree_llm_generate_params_t *params,
    iree_host_size_t index, iree_allocator_t host_allocator) {
  // The flags for interactive prompts.
  // prefill_logits_output is cleared after the first interactive prompt.
  iree_run_llm_prompt_t prompt = {
      .is_file = false,
      .max_new_tokens = iree_run_llm_prompts.max_new_tokens,
      .prefill_logits_output = iree_run_llm_prompts.prefill_logits_output,
  };
  // getline's buffer, reused for each line.
  char *line = NULL;
  size_t line_capacity = 0;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status)) {
    // Even the shortest prompt, one token, does not fit any more.
    if (!iree_llm_generate_prompt_fits(model, 1)) {
      fprintf(stderr,
              "iree-run-llm: the KV cache has no room for another prompt "
              "(%zu of --max_seq_len=%zu positions used)\n",
              iree_llm_model_position(model),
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
    prompt.value = iree_make_string_view(line, (iree_host_size_t)length);
    bool skipped = false;
    status = iree_run_llm_generate_turn(
        model, device, tokenizer, *params, &prompt, index, /*count=*/0,
        /*vision_ms=*/-1, &skipped, host_allocator);
    if (iree_status_is_ok(status) && !skipped) {
      ++index;
      prompt.prefill_logits_output = iree_string_view_empty();
    }
  }
  free(line);
  return status;
}

// Generates from each prompt in turn, as one sequence, then from those on
// stdin with --interactive.
static iree_status_t iree_run_llm_generate(iree_llm_model_t *model,
                                           iree_run_llm_runtime_t *runtime,
                                           iree_hal_device_t *device,
                                           const iree_tokenizer_t *tokenizer,
                                           iree_allocator_t host_allocator) {
  IREE_RETURN_IF_ERROR(iree_run_llm_check_prompts());
  // With --interactive, the number of prompts is not known up front.
  const iree_host_size_t count =
      FLAG_interactive ? 0 : iree_run_llm_prompts.count;
  // Every prefill takes the same prefill inputs, which only fit the first
  // prompt: e.g. a VLM's image features fill the image tokens of the prompt
  // they were computed for.
  if ((iree_run_llm_prompts.count > 1 || FLAG_interactive) &&
      (runtime->vision || FLAG_prefill_input_list().count > 0)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--vision_function and --prefill_input support "
                            "one prompt only, without --interactive");
  }
  iree_llm_generate_params_t params = {
      .pad_token = FLAG_pad_token_id >= 0
                       ? FLAG_pad_token_id
                       : iree_llm_tokenizer_pad_token(tokenizer),
  };
  int64_t stop_tokens[IREE_RUN_LLM_MAX_STOP_TOKENS];
  IREE_RETURN_IF_ERROR(iree_run_llm_parse_stop_tokens(
      tokenizer, stop_tokens, &params.stop_token_count));
  params.stop_tokens = stop_tokens;

  iree_status_t status = iree_ok_status();
  // What prefill takes after input_length: the --vision_function results
  // (image features), then the --prefill_input values; NULL if none. The
  // vision function runs here, once, before the timed generation.
  iree_vm_list_t *prefill_inputs = NULL;
  iree_duration_t vision_duration = -1;
  if (runtime->vision) {
    status = iree_run_llm_run_vision(runtime, device, host_allocator,
                                     &prefill_inputs, &vision_duration);
  }
  if (iree_status_is_ok(status) && FLAG_prefill_input_list().count > 0) {
    if (!prefill_inputs) {
      status = iree_vm_list_create(iree_vm_make_undefined_type_def(),
                                   FLAG_prefill_input_list().count,
                                   host_allocator, &prefill_inputs);
    }
    if (iree_status_is_ok(status)) {
      status = iree_run_llm_append_prefill_inputs(
          runtime, device, host_allocator, prefill_inputs);
    }
  }
  params.prefill_inputs = prefill_inputs;

  for (iree_host_size_t i = 0;
       i < iree_run_llm_prompts.count && iree_status_is_ok(status); ++i) {
    const double vision_ms =
        i == 0 && vision_duration >= 0 ? vision_duration / 1e6 : -1;
    status = iree_run_llm_generate_turn(
        model, device, tokenizer, params, &iree_run_llm_prompts.values[i], i,
        count, vision_ms, /*out_skipped=*/NULL, host_allocator);
  }
  if (iree_status_is_ok(status) && FLAG_interactive) {
    status = iree_run_llm_generate_interactive(
        model, device, tokenizer, &params, iree_run_llm_prompts.count,
        host_allocator);
  }
  iree_vm_list_release(prefill_inputs);
  return status;
}

//===----------------------------------------------------------------------===//
// Main
//===----------------------------------------------------------------------===//

int main(int argc, char **argv) {
  IREE_TRACE_APP_ENTER();
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_flags_set_usage(
      "iree-run-llm",
      "Runs a compiled causal LM, exported as `prefill` and `decode` with the\n"
      "KV cache in module state, in a greedy generation loop: tokenizes the\n"
      "prompt, prefills it, decodes token by token and prints the text.\n"
      "Each further --prompt continues the sequence, as a further turn of a\n"
      "conversation. --max_new_tokens applies to the prompts after it,\n"
      "--prefill_logits_output to the next prompt. --interactive reads\n"
      "further prompts from stdin, one per line. --chat_template puts every\n"
      "prompt into a chat template.\n"
      "\n"
      "Usage:\n"
      "  iree-run-llm --device=hexagon --module=model.vmfb \\\n"
      "      --tokenizer=tokenizer.json \\\n"
      "      --max_new_tokens=32 --prompt=\"Once upon a time\"\n"
      "\n"
      "--max_seq_len, --block_seq_stride and --min_prefill_blocks must match\n"
      "the shapes the module was exported with.\n"
      "\n"
      "A VLM takes its image features with --prefill_input, or runs its\n"
      "vision encoder on the device first with --vision_function:\n"
      "  iree-run-llm --device=hexagon --module=model.vmfb \\\n"
      "      --vision_function=vision \\\n"
      "      --vision_input=@image.npy --tokenizer=tokenizer.json \\\n"
      "      --prompt_file=prompt.txt\n");
  iree_flags_parse_checked(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc, &argv);

  iree_allocator_t host_allocator = iree_allocator_system();
  iree_tokenizer_t *tokenizer = NULL;
  iree_status_t status =
      iree_run_llm_load_tokenizer(host_allocator, &tokenizer);
  if (iree_status_is_ok(status)) {
    status = iree_run_llm_load_chat_template(host_allocator,
                                             &iree_run_llm_chat_template);
  }

  iree_vm_instance_t *instance = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_tooling_create_instance(host_allocator, &instance);
  }
  iree_run_llm_runtime_t runtime;
  memset(&runtime, 0, sizeof(runtime));
  iree_llm_model_t *model = NULL;
  if (iree_status_is_ok(status)) {
    status =
        iree_run_llm_create_model(instance, host_allocator, &runtime, &model);
  }
  if (iree_status_is_ok(status)) {
    status = iree_run_llm_generate(model, &runtime,
                                   iree_run_llm_lead_device(&runtime),
                                   tokenizer, host_allocator);
  }

  iree_llm_model_free(model);
  iree_run_llm_runtime_deinitialize(&runtime);
  iree_vm_instance_release(instance);
  if (tokenizer)
    iree_tokenizer_free(tokenizer);
  iree_run_llm_chat_template_deinitialize(&iree_run_llm_chat_template);
  iree_allocator_free(iree_allocator_system(), iree_run_llm_prompts.values);

  int exit_code = EXIT_SUCCESS;
  if (!iree_status_is_ok(status)) {
    fflush(stdout);
    iree_status_fprint(stderr, status);
    iree_status_free(status);
    exit_code = EXIT_FAILURE;
  }
  IREE_TRACE_ZONE_END(z0);
  IREE_TRACE_APP_EXIT(exit_code);
  return exit_code;
}
