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

// Returns how often |needle| occurs in |value|.
static iree_host_size_t iree_llm_chat_count(iree_string_view_t value,
                                            iree_string_view_t needle) {
  iree_host_size_t count = 0;
  iree_host_size_t position = 0;
  while ((position = iree_llm_chat_find(value, needle)) !=
         IREE_STRING_VIEW_NPOS) {
    ++count;
    value = iree_string_view_remove_prefix(value, position + needle.size);
  }
  return count;
}

// Whether |value| holds |needle|.
static bool iree_llm_chat_contains(iree_string_view_t value,
                                   iree_string_view_t needle) {
  return iree_llm_chat_find(value, needle) != IREE_STRING_VIEW_NPOS;
}

#define IREE_LLM_CHAT_MEDIA_MARKER IREE_SV("{media}")

iree_status_t
iree_llm_chat_template_parse(iree_string_view_t text,
                             iree_llm_chat_template_t *out_chat_template) {
  out_chat_template->preamble = iree_string_view_empty();
  out_chat_template->separator = iree_string_view_empty();
  const iree_string_view_t turn_marker = IREE_SV("{turn}");
  const iree_string_view_t begin_marker = IREE_SV("{begin}");
  const iree_string_view_t prompt_marker = IREE_SV("{prompt}");
  if (iree_llm_chat_count(text, turn_marker) > 1 ||
      iree_llm_chat_count(text, begin_marker) > 1) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "the chat template has more than one {turn} or "
                            "{begin}");
  }
  iree_string_view_t turn = text;
  iree_llm_chat_split_at(text, turn_marker, &out_chat_template->preamble,
                         &turn);
  if (iree_llm_chat_contains(out_chat_template->preamble, begin_marker)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "the chat template has {begin} before {turn}");
  }
  iree_string_view_t body = turn;
  iree_llm_chat_split_at(turn, begin_marker, &out_chat_template->separator,
                         &body);
  if (iree_llm_chat_count(text, prompt_marker) != 1 ||
      !iree_llm_chat_split_at(body, prompt_marker, &out_chat_template->prefix,
                              &out_chat_template->suffix)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "the chat template must hold {prompt} exactly "
                            "once, after any {turn} and {begin}");
  }
  const iree_host_size_t media =
      iree_llm_chat_count(text, IREE_LLM_CHAT_MEDIA_MARKER);
  if (media > 1) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "the chat template has more than one {media}");
  }
  if (media != iree_llm_chat_count(out_chat_template->prefix,
                                   IREE_LLM_CHAT_MEDIA_MARKER) +
                   iree_llm_chat_count(out_chat_template->suffix,
                                       IREE_LLM_CHAT_MEDIA_MARKER)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "the chat template's {media} must be after {turn} "
                            "and {begin}");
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

// Appends |text| with its {media} marker, if any, replaced by |media_text|
// if |use_marker|, else dropped.
static iree_status_t iree_llm_chat_append(iree_string_builder_t *builder,
                                          iree_string_view_t text,
                                          bool use_marker,
                                          iree_string_view_t media_text) {
  iree_string_view_t before = text, after = iree_string_view_empty();
  const bool has_marker =
      iree_llm_chat_split_at(text, IREE_LLM_CHAT_MEDIA_MARKER, &before, &after);
  IREE_RETURN_IF_ERROR(iree_string_builder_append_string(builder, before));
  if (has_marker && use_marker) {
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_string(builder, media_text));
  }
  return iree_string_builder_append_string(builder, after);
}

iree_status_t
iree_llm_chat_template_apply(const iree_llm_chat_template_t *chat_template,
                             iree_string_view_t text, bool is_first_prompt,
                             iree_string_view_t media_text,
                             iree_allocator_t host_allocator, char **out_data,
                             iree_host_size_t *out_size) {
  *out_data = NULL;
  *out_size = 0;
  const bool has_media = !iree_string_view_is_empty(media_text);
  const bool in_template =
      iree_llm_chat_contains(chat_template->prefix,
                             IREE_LLM_CHAT_MEDIA_MARKER) ||
      iree_llm_chat_contains(chat_template->suffix, IREE_LLM_CHAT_MEDIA_MARKER);
  if (has_media && !in_template) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "the prompt has media, but the chat template has "
                            "no {media} to put it");
  }
  iree_string_builder_t builder;
  iree_string_builder_initialize(host_allocator, &builder);
  iree_status_t status = iree_string_builder_append_string(
      &builder,
      is_first_prompt ? chat_template->preamble : chat_template->separator);
  if (iree_status_is_ok(status)) {
    status = iree_llm_chat_append(&builder, chat_template->prefix, has_media,
                                  media_text);
  }
  if (iree_status_is_ok(status))
    status = iree_string_builder_append_string(&builder, text);
  if (iree_status_is_ok(status)) {
    status = iree_llm_chat_append(&builder, chat_template->suffix, has_media,
                                  media_text);
  }
  if (iree_status_is_ok(status)) {
    *out_size = iree_string_builder_size(&builder);
    // At least one byte, so that an empty result is not NULL.
    status = iree_string_builder_reserve(&builder, *out_size + 1);
  }
  if (iree_status_is_ok(status))
    *out_data = iree_string_builder_take_storage(&builder);
  iree_string_builder_deinitialize(&builder);
  return status;
}
