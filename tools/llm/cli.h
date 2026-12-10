// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// The command line frontend shared by iree-run-llm and the tools built like
// it: the flags they have in common, the runtime they set up from them (IREE's
// --module= and --device= flags, the tokenizer, the chat template and the
// model of llm/engine.h), and the conversation they run, turn by turn.
//
// The prompts come from --prompt and --prompt_file, in command line order.
// Flags that set how to generate, e.g. --max_new_tokens, apply to the prompts
// after them on the command line, so that each prompt can have its own; an
// output for a prompt, --prefill_logits_output, applies to the next one only.
// Further prompts continue the sequence, as further turns of a conversation:
// each is prefilled after the tokens so far, and generated from in turn.
//
// With --interactive, further prompts are read from stdin, one per line, after
// those on the command line, until EOF or until the KV cache has no room for
// another prompt. They get the flags after the last prompt on the command line.
//
// How prompts are tokenized and the generated text is printed comes from the
// text flags (llm/text_flags.h), e.g. --tokenizer and --chat_template.
//
// What a tool adds is how it turns a prompt into what prefill runs on
// (iree_llm_cli_turn_builder_t): iree-run-llm tokenizes it, a VLM tool also
// runs its image through the vision encoder. Each modality's flags, e.g. the
// image flags (llm/image_flags.h), say which prompts take its media.

#ifndef IREE_HEXAGON_PLUGINS_TOOLS_LLM_CLI_H_
#define IREE_HEXAGON_PLUGINS_TOOLS_LLM_CLI_H_

#include <stdbool.h>
#include <stdint.h>

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/replay/recorder.h"
#include "iree/vm/api.h"
#include "llm/engine.h"
#include "llm/text_flags.h"

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

// What the flags set up, in the order it is created. Outlives the turns.
typedef struct iree_llm_cli_t {
  // Names the tool in messages, e.g. "iree-run-llm".
  const char *tool_name;
  iree_allocator_t host_allocator;
  // From the text flags: the tokenizer, the chat template, the stop tokens.
  iree_llm_text_config_t text;
  iree_vm_instance_t *instance;
  iree_vm_context_t *context;
  iree_hal_device_list_t *device_list;
  // The lead device's allocator, which identifies the lead device.
  iree_hal_allocator_t *device_allocator;
  // Set with --device_replay_output.
  iree_hal_replay_recorder_t *replay_recorder;
  // The device the model stages its inputs on; one of device_list's.
  iree_hal_device_t *lead_device;
  // The last --module=, the model's; retained.
  iree_vm_module_t *main_module;
  iree_llm_model_t *model;
} iree_llm_cli_t;

// Sets up |out_cli| from the flags: loads the text flags' tokenizer and chat
// template, the --module= modules on the --device= device(s), and the model
// on them. The caller frees it with iree_llm_cli_deinitialize, also on
// failure.
iree_status_t iree_llm_cli_initialize(const char *tool_name,
                                      iree_allocator_t host_allocator,
                                      iree_llm_cli_t *out_cli);

void iree_llm_cli_deinitialize(iree_llm_cli_t *cli);

// The --hf_dir flag; empty without it.
iree_string_view_t iree_llm_cli_hf_dir(void);

// The number of --prompt and --prompt_file prompts. While the flags are
// parsed, the number so far: the index of the next prompt, which a modality's
// flag callback (e.g. --image) attaches its media to.
iree_host_size_t iree_llm_cli_prompt_count(void);

// Whether --interactive reads further prompts from stdin.
bool iree_llm_cli_is_interactive(void);

// Tokenizes |text|, prompt |index| from 0, put into the --chat_template if one
// is given, with |media_text| at its {media} (empty for none). Only the first
// prompt gets the tokenizer's special tokens, with --add_special_tokens, and
// the template's preamble. The caller frees |out_tokens| with the cli's host
// allocator; it may get no tokens.
iree_status_t iree_llm_cli_encode_prompt(const iree_llm_cli_t *cli,
                                         iree_string_view_t text,
                                         iree_host_size_t index,
                                         iree_string_view_t media_text,
                                         int64_t **out_tokens,
                                         iree_host_size_t *out_count);

// At most this many timings per turn.
#define IREE_LLM_CLI_MAX_TURN_TIMINGS 4

// What a turn's prompt became: the tokens prefill runs on, with which prefill
// function and inputs, and how long it took to get them.
typedef struct iree_llm_cli_turn_t {
  // Allocated with the cli's host allocator.
  int64_t *tokens;
  iree_host_size_t token_count;
  // See iree_llm_generate_params_t; 0 and NULL for the text-only prefill.
  // |prefill_inputs| is a reference the turn holds.
  iree_host_size_t prefill_function;
  iree_vm_list_t *prefill_inputs;
  // The time it took to tokenize the prompt.
  iree_duration_t tokenize_duration;
  // Further steps the stats report, e.g. {"vision", ...}, in order.
  iree_host_size_t timing_count;
  struct {
    const char *name;
    iree_duration_t duration;
  } timings[IREE_LLM_CLI_MAX_TURN_TIMINGS];
} iree_llm_cli_turn_t;

// Frees what |turn| holds and clears it.
void iree_llm_cli_turn_deinitialize(iree_llm_cli_turn_t *turn,
                                    iree_allocator_t host_allocator);

// Makes |out_turn| a turn for the text-only prefill, from
// iree_llm_cli_encode_prompt of |text|, prompt |index|.
iree_status_t iree_llm_cli_build_text_turn(const iree_llm_cli_t *cli,
                                           iree_string_view_t text,
                                           iree_host_size_t index,
                                           iree_llm_cli_turn_t *out_turn);

// Builds |out_turn|, which is zeroed, from the text of prompt |index| from 0.
// The tool's modalities say what else the prompt takes, by its index. On
// failure, the cli frees what |out_turn| holds.
typedef iree_status_t (*iree_llm_cli_build_turn_fn_t)(
    void *user_data, iree_llm_cli_t *cli, iree_string_view_t text,
    iree_host_size_t index, iree_llm_cli_turn_t *out_turn);

// With --interactive, a line "<name> ARGUMENT" (e.g. "/image photo.png")
// calls |fn| with ARGUMENT and the index of the next prompt, instead of being
// a prompt. ARGUMENT is only valid during the call.
typedef iree_status_t (*iree_llm_cli_command_fn_t)(
    void *user_data, iree_host_size_t prompt_index,
    iree_string_view_t argument);
typedef struct iree_llm_cli_command_t {
  // E.g. "/image".
  const char *name;
  iree_llm_cli_command_fn_t fn;
  void *user_data;
} iree_llm_cli_command_t;

typedef struct iree_llm_cli_turn_builder_t {
  iree_llm_cli_build_turn_fn_t fn;
  void *user_data;
  // The --interactive commands, e.g. one per modality; none if empty.
  const iree_llm_cli_command_t *commands;
  iree_host_size_t command_count;
} iree_llm_cli_turn_builder_t;

// Runs the conversation: generates from each prompt in turn, as one sequence,
// then from those on stdin with --interactive, building each turn with
// |builder|. Streams the generated text to stdout, and the stats to stderr.
iree_status_t iree_llm_cli_run(iree_llm_cli_t *cli,
                               iree_llm_cli_turn_builder_t builder);

#ifdef __cplusplus
} // extern "C"
#endif // __cplusplus

#endif // IREE_HEXAGON_PLUGINS_TOOLS_LLM_CLI_H_
