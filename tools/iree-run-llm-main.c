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
// The flags it shares with other tools, the prompts and the conversation are
// in llm/cli.h.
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

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "iree/base/api.h"
#include "iree/base/tooling/flags.h"
#include "iree/hal/api.h"
#include "iree/tooling/function_io.h"
#include "iree/tooling/function_util.h"
#include "iree/vm/api.h"
#include "llm/cli.h"
#include "llm/vlm.h"

//===----------------------------------------------------------------------===//
// Flags
//===----------------------------------------------------------------------===//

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
static iree_status_t iree_run_llm_run_vision(iree_llm_cli_t *cli,
                                             iree_llm_vision_t *vision,
                                             iree_vm_list_t **out_results,
                                             iree_duration_t *out_duration) {
  *out_results = NULL;
  iree_hal_device_t *device = cli->lead_device;
  iree_allocator_t host_allocator = cli->host_allocator;
  iree_string_view_t arguments_cconv = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(
      iree_llm_vision_arguments_cconv(vision, &arguments_cconv));

  iree_vm_list_t *inputs = NULL;
  IREE_RETURN_IF_ERROR(iree_tooling_parse_variants(
                           arguments_cconv, FLAG_vision_input_list(), device,
                           cli->device_allocator, host_allocator, &inputs),
                       "parsing --vision_input");
  iree_vm_list_t *outputs = NULL;
  iree_status_t status = iree_status_annotate_f(
      iree_llm_vision_run(vision, inputs, &outputs, out_duration),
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
static iree_status_t iree_run_llm_append_prefill_inputs(iree_llm_cli_t *cli,
                                                        iree_vm_list_t *list) {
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
                           specs, cli->lead_device, cli->device_allocator,
                           cli->host_allocator, &values),
                       "parsing --prefill_input");
  iree_status_t status = iree_run_llm_append_all(values, list);
  iree_vm_list_release(values);
  return status;
}

// The values prefill takes after input_length, for the first prompt only: the
// --vision_function results (image features), then the --prefill_input
// values; NULL if none.
typedef struct iree_run_llm_prefill_inputs_t {
  iree_vm_list_t *values;
  // Time the vision function took; negative without one.
  iree_duration_t vision_duration;
} iree_run_llm_prefill_inputs_t;

// Runs --vision_function, once, before the timed generation, and parses the
// --prefill_input values into |out_inputs|.
static iree_status_t
iree_run_llm_make_prefill_inputs(iree_llm_cli_t *cli, iree_llm_vision_t *vision,
                                 iree_run_llm_prefill_inputs_t *out_inputs) {
  out_inputs->values = NULL;
  out_inputs->vision_duration = -1;
  // Every prefill takes the same prefill inputs, which only fit the first
  // prompt: e.g. a VLM's image features fill the image tokens of the prompt
  // they were computed for.
  if ((iree_llm_cli_prompt_count() > 1 || iree_llm_cli_is_interactive()) &&
      (vision || FLAG_prefill_input_list().count > 0)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--vision_function and --prefill_input support "
                            "one prompt only, without --interactive");
  }
  if (vision) {
    IREE_RETURN_IF_ERROR(iree_run_llm_run_vision(
        cli, vision, &out_inputs->values, &out_inputs->vision_duration));
  }
  if (FLAG_prefill_input_list().count > 0) {
    if (!out_inputs->values) {
      IREE_RETURN_IF_ERROR(iree_vm_list_create(
          iree_vm_make_undefined_type_def(), FLAG_prefill_input_list().count,
          cli->host_allocator, &out_inputs->values));
    }
    IREE_RETURN_IF_ERROR(
        iree_run_llm_append_prefill_inputs(cli, out_inputs->values));
  }
  return iree_ok_status();
}

// Tokenizes the prompt; the first one gets the prefill inputs.
static iree_status_t iree_run_llm_build_turn(void *user_data,
                                             const iree_llm_cli_t *cli,
                                             iree_string_view_t text,
                                             iree_host_size_t index,
                                             iree_llm_cli_turn_t *out_turn) {
  const iree_run_llm_prefill_inputs_t *inputs =
      (const iree_run_llm_prefill_inputs_t *)user_data;
  IREE_RETURN_IF_ERROR(
      iree_llm_cli_build_text_turn(cli, text, index, out_turn));
  if (index == 0 && inputs->values) {
    out_turn->prefill_inputs = inputs->values;
    iree_vm_list_retain(inputs->values);
  }
  if (index == 0 && inputs->vision_duration >= 0) {
    out_turn->timings[out_turn->timing_count].name = "vision";
    out_turn->timings[out_turn->timing_count++].duration =
        inputs->vision_duration;
  }
  return iree_ok_status();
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

  iree_llm_cli_t cli;
  iree_status_t status =
      iree_llm_cli_initialize("iree-run-llm", iree_allocator_system(), &cli);
  if (iree_status_is_ok(status) && FLAG_vision_function[0] == '\0' &&
      (FLAG_vision_input_list().count > 0 ||
       FLAG_vision_output_list().count > 0)) {
    status = iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "--vision_input and --vision_output need --vision_function");
  }
  iree_llm_vision_t *vision = NULL;
  if (iree_status_is_ok(status) && FLAG_vision_function[0] != '\0') {
    status = iree_status_annotate_f(
        iree_llm_vision_create(cli.context, cli.lead_device, cli.main_module,
                               iree_make_cstring_view(FLAG_vision_function),
                               cli.host_allocator, &vision),
        "--vision_function=%s", FLAG_vision_function);
  }
  iree_run_llm_prefill_inputs_t prefill_inputs = {.vision_duration = -1};
  if (iree_status_is_ok(status)) {
    status = iree_run_llm_make_prefill_inputs(&cli, vision, &prefill_inputs);
  }
  if (iree_status_is_ok(status)) {
    const iree_llm_cli_turn_builder_t builder = {iree_run_llm_build_turn,
                                                 &prefill_inputs};
    status = iree_llm_cli_run(&cli, builder);
  }

  iree_vm_list_release(prefill_inputs.values);
  iree_llm_vision_free(vision);
  iree_llm_cli_deinitialize(&cli);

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
