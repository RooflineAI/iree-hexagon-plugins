// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "llm/text_flags.h"

#include <string.h>

#include "iree/base/tooling/flags.h"
#include "llm/tokenizer.h"

IREE_FLAG(string, tokenizer, "",
          "Path to a HuggingFace tokenizer.json. Defaults to the one in "
          "--hf_dir.");
IREE_FLAG(bool, add_special_tokens, true,
          "Add the tokenizer's special tokens (e.g. BOS) to the first prompt, "
          "as HuggingFace's tokenizer(prompt) does by default. Further "
          "prompts never get them.");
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
IREE_FLAG(string, chat_template, "",
          "File with a chat template that every prompt is put into, used "
          "verbatim: {prompt} marks where the prompt goes, and the text "
          "before an optional {turn} (e.g. the system prompt) goes in front "
          "of the first prompt only. Each further prompt gets the text after "
          "{turn}, which follows the last generated token, e.g. the "
          "end-of-turn token. Without it, prompts are used as is.");

// Sets the stop tokens of |config| from --stop_token_id, else from
// |hf_config|, else to the tokenizer's EOS token. None with --ignore_eos.
static iree_status_t
iree_llm_text_config_set_stop_tokens(const iree_llm_hf_text_config_t *hf_config,
                                     iree_llm_text_config_t *config) {
  config->stop_token_count = 0;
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
    config->stop_tokens[config->stop_token_count++] = value;
  }
  if (config->stop_token_count == 0) {
    memcpy(config->stop_tokens, hf_config->stop_tokens,
           hf_config->stop_token_count * sizeof(config->stop_tokens[0]));
    config->stop_token_count = hf_config->stop_token_count;
  }
  if (config->stop_token_count == 0) {
    const int64_t eos = iree_llm_tokenizer_eos_token(config->tokenizer);
    if (eos >= 0)
      config->stop_tokens[config->stop_token_count++] = eos;
  }
  return iree_ok_status();
}

iree_status_t
iree_llm_text_config_load_from_flags(iree_string_view_t hf_dir,
                                     iree_allocator_t host_allocator,
                                     iree_llm_text_config_t *out_config) {
  memset(out_config, 0, sizeof(*out_config));
  out_config->add_special_tokens = FLAG_add_special_tokens;
  out_config->print_special_tokens = FLAG_print_special_tokens;
  iree_llm_hf_text_config_t hf_config;
  memset(&hf_config, 0, sizeof(hf_config));
  if (!iree_string_view_is_empty(hf_dir)) {
    IREE_RETURN_IF_ERROR(
        iree_llm_hf_load_text_config(hf_dir, host_allocator, &hf_config),
        "--hf_dir=%.*s", (int)hf_dir.size, hf_dir.data);
  }
  const char *tokenizer_path =
      FLAG_tokenizer[0] != '\0' ? FLAG_tokenizer : hf_config.tokenizer_path;
  if (tokenizer_path[0] == '\0') {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing --tokenizer=tokenizer.json, or "
                            "--hf_dir with one");
  }
  IREE_RETURN_IF_ERROR(
      iree_llm_tokenizer_load_file(iree_make_cstring_view(tokenizer_path),
                                   host_allocator, &out_config->tokenizer));
  out_config->pad_token =
      FLAG_pad_token_id >= 0
          ? FLAG_pad_token_id
          : iree_llm_tokenizer_pad_token(out_config->tokenizer);
  IREE_RETURN_IF_ERROR(
      iree_llm_text_config_set_stop_tokens(&hf_config, out_config));
  if (FLAG_chat_template[0] != '\0') {
    IREE_RETURN_IF_ERROR(iree_llm_chat_template_load_file(
                             iree_make_cstring_view(FLAG_chat_template),
                             host_allocator, &out_config->chat_template),
                         "--chat_template");
  }
  return iree_ok_status();
}

void iree_llm_text_config_deinitialize(iree_llm_text_config_t *config) {
  if (config->tokenizer)
    iree_tokenizer_free(config->tokenizer);
  iree_llm_chat_template_deinitialize(&config->chat_template);
  memset(config, 0, sizeof(*config));
}
