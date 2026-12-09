// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "llm/chat.h"

#include <string.h>

// Returns the position of the first |needle| in |value|, or
// IREE_STRING_VIEW_NPOS.
static iree_host_size_t iree_llm_chat_find(iree_string_view_t value,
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
static bool iree_llm_chat_split_at(iree_string_view_t text,
                                   iree_string_view_t marker,
                                   iree_string_view_t *out_before,
                                   iree_string_view_t *out_after) {
  const iree_host_size_t position = iree_llm_chat_find(text, marker);
  if (position == IREE_STRING_VIEW_NPOS)
    return false;
  *out_before = iree_string_view_substr(text, 0, position);
  *out_after = iree_string_view_substr(text, position + marker.size,
                                       IREE_STRING_VIEW_NPOS);
  return true;
}

iree_status_t
iree_llm_chat_template_parse(iree_string_view_t text,
                             iree_llm_chat_template_t *out_chat_template) {
  out_chat_template->preamble = iree_string_view_empty();
  const iree_string_view_t turn_marker = IREE_SV("{turn}");
  const iree_string_view_t prompt_marker = IREE_SV("{prompt}");
  iree_string_view_t turn = text;
  if (iree_llm_chat_split_at(text, turn_marker, &out_chat_template->preamble,
                             &turn) &&
      iree_llm_chat_find(turn, turn_marker) != IREE_STRING_VIEW_NPOS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "the chat template has more than one {turn}");
  }
  if (iree_llm_chat_find(out_chat_template->preamble, prompt_marker) !=
          IREE_STRING_VIEW_NPOS ||
      !iree_llm_chat_split_at(turn, prompt_marker, &out_chat_template->prefix,
                              &out_chat_template->suffix) ||
      iree_llm_chat_find(out_chat_template->suffix, prompt_marker) !=
          IREE_STRING_VIEW_NPOS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "the chat template must hold {prompt} exactly "
                            "once, after any {turn}");
  }
  return iree_ok_status();
}

iree_status_t
iree_llm_chat_template_load_file(iree_string_view_t path,
                                 iree_allocator_t host_allocator,
                                 iree_llm_chat_template_t *out_chat_template) {
  memset(out_chat_template, 0, sizeof(*out_chat_template));
  IREE_RETURN_IF_ERROR(iree_io_file_contents_read(path, host_allocator,
                                                  &out_chat_template->contents),
                       "reading '%.*s'", (int)path.size, path.data);
  const iree_string_view_t text = iree_make_string_view(
      (const char *)out_chat_template->contents->const_buffer.data,
      out_chat_template->contents->const_buffer.data_length);
  return iree_status_annotate_f(
      iree_llm_chat_template_parse(text, out_chat_template), "in '%.*s'",
      (int)path.size, path.data);
}

void iree_llm_chat_template_deinitialize(
    iree_llm_chat_template_t *chat_template) {
  iree_io_file_contents_free(chat_template->contents);
  memset(chat_template, 0, sizeof(*chat_template));
}

iree_status_t
iree_llm_chat_template_apply(const iree_llm_chat_template_t *chat_template,
                             iree_string_view_t text, bool is_first_prompt,
                             iree_allocator_t host_allocator, char **out_data,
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
