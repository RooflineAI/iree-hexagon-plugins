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
// in llm/cli.h. For VLMs, see iree-run-vlm.
//
// Example:
//   iree-run-llm --device=hexagon --module=model.vmfb \
//       --tokenizer=tokenizer.json \
//       --max_new_tokens=32 --prompt="The capital of France is" \
//       --max_new_tokens=16 --prompt=" The capital of Germany is"

#include <stdlib.h>

#include "iree/base/api.h"
#include "iree/base/tooling/flags.h"
#include "llm/cli.h"

// Tokenizes the prompt, for the text-only prefill.
static iree_status_t iree_run_llm_build_turn(void *user_data,
                                             iree_llm_cli_t *cli,
                                             iree_string_view_t text,
                                             iree_host_size_t index,
                                             iree_string_view_t attachment,
                                             iree_llm_cli_turn_t *out_turn) {
  (void)user_data;
  (void)attachment; // iree-run-llm attaches nothing.
  return iree_llm_cli_build_text_turn(cli, text, index, out_turn);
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
      "the shapes the module was exported with. --hf_dir takes the tokenizer\n"
      "and the stop tokens from a HuggingFace model directory.\n"
      "For VLMs, see iree-run-vlm.\n");
  iree_flags_parse_checked(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc, &argv);

  iree_llm_cli_t cli;
  iree_status_t status =
      iree_llm_cli_initialize("iree-run-llm", iree_allocator_system(), &cli);
  if (iree_status_is_ok(status)) {
    const iree_llm_cli_turn_builder_t builder = {
        .fn = iree_run_llm_build_turn,
    };
    status = iree_llm_cli_run(&cli, builder);
  }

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
