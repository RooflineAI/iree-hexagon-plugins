// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "llm/hf_config.h"

#include <stdio.h>
#include <string.h>

#include "hf_image_processors.h"
#include "iree/base/internal/json.h"
#include "iree/io/file_contents.h"

//===----------------------------------------------------------------------===//
// Files
//===----------------------------------------------------------------------===//

// Fits the paths of the files in an HF directory.
#define IREE_LLM_HF_PATH_CAPACITY 1024

// Formats |hf_dir|/|name| into |buffer|.
static iree_status_t iree_llm_hf_path(iree_string_view_t hf_dir,
                                      const char *name,
                                      char buffer[IREE_LLM_HF_PATH_CAPACITY]) {
  const int length = snprintf(buffer, IREE_LLM_HF_PATH_CAPACITY, "%.*s/%s",
                              (int)hf_dir.size, hf_dir.data, name);
  if (length < 0 || length >= IREE_LLM_HF_PATH_CAPACITY) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "the path of '%s' in '%.*s' is too long", name,
                            (int)hf_dir.size, hf_dir.data);
  }
  return iree_ok_status();
}

static bool iree_llm_hf_file_exists(const char *path) {
  FILE *file = fopen(path, "rb");
  if (!file)
    return false;
  fclose(file);
  return true;
}

// A JSON file of an HF directory; no contents if it does not exist.
typedef struct iree_llm_hf_file_t {
  const char *name;
  iree_io_file_contents_t *contents;
  iree_string_view_t json;
} iree_llm_hf_file_t;

static iree_status_t iree_llm_hf_file_read(iree_string_view_t hf_dir,
                                           const char *name,
                                           iree_allocator_t allocator,
                                           iree_llm_hf_file_t *out_file) {
  memset(out_file, 0, sizeof(*out_file));
  out_file->name = name;
  char path[IREE_LLM_HF_PATH_CAPACITY];
  IREE_RETURN_IF_ERROR(iree_llm_hf_path(hf_dir, name, path));
  if (!iree_llm_hf_file_exists(path))
    return iree_ok_status();
  IREE_RETURN_IF_ERROR(iree_io_file_contents_read(iree_make_cstring_view(path),
                                                  allocator,
                                                  &out_file->contents),
                       "reading '%s'", path);
  out_file->json = iree_string_view_trim(
      iree_make_string_view((const char *)out_file->contents->const_buffer.data,
                            out_file->contents->const_buffer.data_length));
  return iree_ok_status();
}

static void iree_llm_hf_file_deinitialize(iree_llm_hf_file_t *file) {
  iree_io_file_contents_free(file->contents);
  memset(file, 0, sizeof(*file));
}

// Looks up |key| of the JSON object |object|. Sets |out_value| to the key's
// raw JSON value text (pointing into |object|), or to empty if |object| is
// empty or has no such key. Sets |out_found| to whether the key exists and is
// not null; a null value is still returned in |out_value|, as "null".
static iree_status_t iree_llm_hf_lookup(iree_string_view_t object,
                                        const char *key,
                                        iree_string_view_t *out_value,
                                        bool *out_found) {
  *out_found = false;
  *out_value = iree_string_view_empty();
  if (iree_string_view_is_empty(object))
    return iree_ok_status();
  IREE_RETURN_IF_ERROR(iree_json_try_lookup_object_value(
      object, iree_make_cstring_view(key), out_value));
  *out_found = !iree_string_view_is_empty(*out_value) &&
               !iree_string_view_equal(*out_value, IREE_SV("null"));
  return iree_ok_status();
}

// Parses the JSON integer or array of integers |value| into |out_values|.
static iree_status_t iree_llm_hf_parse_ids(iree_string_view_t value,
                                           iree_host_size_t capacity,
                                           int64_t *out_values,
                                           iree_host_size_t *out_count) {
  *out_count = 0;
  if (!iree_string_view_starts_with(value, IREE_SV("["))) {
    IREE_RETURN_IF_ERROR(iree_json_parse_int64(value, &out_values[0]));
    *out_count = 1;
    return iree_ok_status();
  }
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(iree_json_array_length(value, &length));
  if (length > capacity) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE, "more than %zu IDs",
                            capacity);
  }
  for (iree_host_size_t i = 0; i < length; ++i) {
    iree_string_view_t element = iree_string_view_empty();
    IREE_RETURN_IF_ERROR(iree_json_array_get(value, i, &element));
    IREE_RETURN_IF_ERROR(iree_json_parse_int64(element, &out_values[i]));
  }
  *out_count = length;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Text
//===----------------------------------------------------------------------===//

iree_status_t
iree_llm_hf_load_text_config(iree_string_view_t hf_dir,
                             iree_allocator_t allocator,
                             iree_llm_hf_text_config_t *out_config) {
  memset(out_config, 0, sizeof(*out_config));
  // check for tokenizer.json
  char path[IREE_LLM_HF_PATH_CAPACITY];
  IREE_RETURN_IF_ERROR(iree_llm_hf_path(hf_dir, "tokenizer.json", path));
  if (iree_llm_hf_file_exists(path)) {
    snprintf(out_config->tokenizer_path, sizeof(out_config->tokenizer_path),
             "%s", path);
  }
  // read stop token ids
  const char *names[] = {"generation_config.json", "config.json"};
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(names) && iree_status_is_ok(status) &&
       out_config->stop_token_count == 0;
       ++i) {
    iree_llm_hf_file_t file;
    status = iree_llm_hf_file_read(hf_dir, names[i], allocator, &file);
    iree_string_view_t value = iree_string_view_empty();
    bool found = false;
    if (iree_status_is_ok(status)) {
      status = iree_llm_hf_lookup(file.json, "eos_token_id", &value, &found);
    }
    if (iree_status_is_ok(status) && found) {
      status = iree_status_annotate_f(
          iree_llm_hf_parse_ids(value, IREE_LLM_HF_MAX_STOP_TOKENS,
                                out_config->stop_tokens,
                                &out_config->stop_token_count),
          "%s: eos_token_id", names[i]);
    }
    iree_llm_hf_file_deinitialize(&file);
  }
  return status;
}

//===----------------------------------------------------------------------===//
// Image processor
//===----------------------------------------------------------------------===//

// Whether |processor| has a default for |option|: a class leaves out what its
// table entry leaves 0.
static bool
iree_llm_hf_processor_sets(const iree_llm_hf_image_processor_t *processor,
                           iree_llm_image_option_t option) {
  switch (option) {
  case IREE_LLM_IMAGE_OPTION_RESIZE:
  case IREE_LLM_IMAGE_OPTION_LAYOUT:
  case IREE_LLM_IMAGE_OPTION_RESAMPLE:
  case IREE_LLM_IMAGE_OPTION_RESCALE_FACTOR:
  case IREE_LLM_IMAGE_OPTION_MEAN:
  case IREE_LLM_IMAGE_OPTION_STD:
    return true;
  case IREE_LLM_IMAGE_OPTION_SIZE:
    return processor->width != 0;
  case IREE_LLM_IMAGE_OPTION_PATCH_SIZE:
  case IREE_LLM_IMAGE_OPTION_TEMPORAL_PATCH_SIZE:
  case IREE_LLM_IMAGE_OPTION_MERGE_SIZE:
    return processor->patch_size != 0;
  default:
    return false;
  }
}

static void
iree_llm_hf_apply_processor(const iree_llm_hf_image_processor_t *processor,
                            iree_llm_image_options_t *options) {
  const iree_llm_option_source_t source = {
      .kind = IREE_LLM_OPTION_SOURCE_PROCESSOR,
      .detail = processor->type,
  };
  for (int i = 0; i < IREE_LLM_IMAGE_OPTION_COUNT; ++i) {
    if (iree_llm_hf_processor_sets(processor, (iree_llm_image_option_t)i))
      options->sources[i] = source;
  }
  // Every class rescales by 1/255 and normalizes, unless its JSON says not.
  options->resize = processor->resize;
  options->layout = processor->layout;
  options->resample = processor->resample;
  options->rescale_factor = 1.0 / 255.0;
  options->normalize = true;
  memcpy(options->mean, processor->mean, sizeof(options->mean));
  memcpy(options->std, processor->std, sizeof(options->std));
  if (iree_llm_hf_processor_sets(processor, IREE_LLM_IMAGE_OPTION_SIZE)) {
    options->width = processor->width;
    options->height = processor->height;
  }
  if (iree_llm_hf_processor_sets(processor, IREE_LLM_IMAGE_OPTION_PATCH_SIZE)) {
    options->patch_size = processor->patch_size;
    options->temporal_patch_size = processor->temporal_patch_size;
    options->merge_size = processor->merge_size;
  }
}

// Reads the processor's JSON keys into |options|.
typedef struct iree_llm_hf_reader_t {
  iree_string_view_t json;
  const char *file;
  iree_llm_image_options_t *options;
} iree_llm_hf_reader_t;

static iree_llm_option_source_t
iree_llm_hf_source(const iree_llm_hf_reader_t *r, const char *key) {
  return (iree_llm_option_source_t){
      .kind = IREE_LLM_OPTION_SOURCE_JSON,
      .detail = r->file,
      .key = key,
  };
}

// Reads the unsigned integer |key| of |object| into |out_value|, if found.
static iree_status_t iree_llm_hf_read_size(iree_string_view_t object,
                                           const char *key,
                                           iree_host_size_t *out_value,
                                           bool *out_found) {
  iree_string_view_t value = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(iree_llm_hf_lookup(object, key, &value, out_found));
  if (!*out_found)
    return iree_ok_status();
  uint64_t parsed = 0;
  IREE_RETURN_IF_ERROR(iree_json_parse_uint64(value, &parsed), "%s", key);
  *out_value = (iree_host_size_t)parsed;
  return iree_ok_status();
}

// Reads the size key |key| into |option| at |field|.
static iree_status_t iree_llm_hf_read_size_option(
    const iree_llm_hf_reader_t *r, iree_string_view_t object, const char *key,
    iree_llm_image_option_t option, iree_host_size_t *field) {
  iree_host_size_t value = 0;
  bool found = false;
  IREE_RETURN_IF_ERROR(iree_llm_hf_read_size(object, key, &value, &found));
  if (found) {
    r->options->sources[option] = iree_llm_hf_source(r, key);
    *field = value;
  }
  return iree_ok_status();
}

// Reads the bool |key|; sets |out_value| to |default_value| if not found.
static iree_status_t iree_llm_hf_read_bool(iree_string_view_t object,
                                           const char *key, bool default_value,
                                           bool *out_value, bool *out_found) {
  iree_string_view_t value = iree_string_view_empty();
  *out_value = default_value;
  IREE_RETURN_IF_ERROR(iree_llm_hf_lookup(object, key, &value, out_found));
  if (*out_found) {
    IREE_RETURN_IF_ERROR(iree_json_parse_bool(value, out_value), "%s", key);
  }
  return iree_ok_status();
}

// Reads the array of three numbers |key| into |out_values|, if found.
static iree_status_t iree_llm_hf_read_floats3(iree_string_view_t object,
                                              const char *key,
                                              float out_values[3],
                                              bool *out_found) {
  iree_string_view_t value = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(iree_llm_hf_lookup(object, key, &value, out_found));
  if (!*out_found)
    return iree_ok_status();
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(iree_json_array_length(value, &length), "%s", key);
  if (length != 3) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "%s has %zu values, not 3", key, length);
  }
  for (iree_host_size_t i = 0; i < 3; ++i) {
    iree_string_view_t element = iree_string_view_empty();
    double parsed = 0;
    IREE_RETURN_IF_ERROR(iree_json_array_get(value, i, &element));
    IREE_RETURN_IF_ERROR(iree_json_parse_double(element, &parsed), "%s", key);
    out_values[i] = (float)parsed;
  }
  return iree_ok_status();
}

static iree_status_t iree_llm_hf_read_keys(const iree_llm_hf_reader_t *r) {
  iree_llm_image_options_t *options = r->options;
  bool found = false, flag = false;

  IREE_RETURN_IF_ERROR(
      iree_llm_hf_read_bool(r->json, "do_pan_and_scan", false, &flag, &found));
  if (flag) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "do_pan_and_scan is not supported: it needs "
                            "several vision calls per image");
  }

  IREE_RETURN_IF_ERROR(
      iree_llm_hf_read_bool(r->json, "do_resize", true, &flag, &found));
  if (found && !flag) {
    options->sources[IREE_LLM_IMAGE_OPTION_RESIZE] =
        iree_llm_hf_source(r, "do_resize");
    options->resize = IREE_LLM_IMAGE_RESIZE_NONE;
  }

  // size: {height, width}. Qwen2-VL's {shortest_edge, longest_edge}, the
  // bounds of smart_resize's pixel count, are not read: see the Qwen entry of
  // llm/hf_image_processors.h.
  iree_string_view_t size = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(iree_llm_hf_lookup(r->json, "size", &size, &found));
  if (found) {
    iree_host_size_t width = 0, height = 0;
    bool has_width = false, has_height = false;
    IREE_RETURN_IF_ERROR(
        iree_llm_hf_read_size(size, "width", &width, &has_width));
    IREE_RETURN_IF_ERROR(
        iree_llm_hf_read_size(size, "height", &height, &has_height));
    if (has_width && has_height) {
      options->sources[IREE_LLM_IMAGE_OPTION_SIZE] =
          iree_llm_hf_source(r, "size");
      options->width = width;
      options->height = height;
    }
  }

  // resample: PIL's Image.Resampling.
  iree_host_size_t resample = 0;
  IREE_RETURN_IF_ERROR(
      iree_llm_hf_read_size(r->json, "resample", &resample, &found));
  if (found) {
    if (resample != 2 && resample != 3) {
      return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                              "resample %zu is not supported; only 2 "
                              "(bilinear) and 3 (bicubic)",
                              resample);
    }
    options->sources[IREE_LLM_IMAGE_OPTION_RESAMPLE] =
        iree_llm_hf_source(r, "resample");
    options->resample = resample == 2 ? IREE_LLM_IMAGE_RESAMPLE_BILINEAR
                                      : IREE_LLM_IMAGE_RESAMPLE_BICUBIC;
  }

  IREE_RETURN_IF_ERROR(
      iree_llm_hf_read_bool(r->json, "do_rescale", true, &flag, &found));
  if (found && !flag) {
    options->sources[IREE_LLM_IMAGE_OPTION_RESCALE_FACTOR] =
        iree_llm_hf_source(r, "do_rescale");
    options->rescale_factor = 0;
  } else {
    iree_string_view_t value = iree_string_view_empty();
    IREE_RETURN_IF_ERROR(
        iree_llm_hf_lookup(r->json, "rescale_factor", &value, &found));
    double factor = 0;
    if (found) {
      IREE_RETURN_IF_ERROR(iree_json_parse_double(value, &factor),
                           "rescale_factor");
    }
    if (found) {
      options->sources[IREE_LLM_IMAGE_OPTION_RESCALE_FACTOR] =
          iree_llm_hf_source(r, "rescale_factor");
      options->rescale_factor = factor;
    }
  }

  IREE_RETURN_IF_ERROR(
      iree_llm_hf_read_bool(r->json, "do_normalize", true, &flag, &found));
  if (found && !flag) {
    options->sources[IREE_LLM_IMAGE_OPTION_MEAN] =
        iree_llm_hf_source(r, "do_normalize");
    options->normalize = false;
  } else {
    float values[3] = {0};
    IREE_RETURN_IF_ERROR(
        iree_llm_hf_read_floats3(r->json, "image_mean", values, &found));
    if (found) {
      options->sources[IREE_LLM_IMAGE_OPTION_MEAN] =
          iree_llm_hf_source(r, "image_mean");
      options->normalize = true;
      memcpy(options->mean, values, sizeof(values));
    }
    IREE_RETURN_IF_ERROR(
        iree_llm_hf_read_floats3(r->json, "image_std", values, &found));
    if (found) {
      options->sources[IREE_LLM_IMAGE_OPTION_STD] =
          iree_llm_hf_source(r, "image_std");
      memcpy(options->std, values, sizeof(values));
    }
  }

  IREE_RETURN_IF_ERROR(iree_llm_hf_read_size_option(
      r, r->json, "patch_size", IREE_LLM_IMAGE_OPTION_PATCH_SIZE,
      &options->patch_size));
  IREE_RETURN_IF_ERROR(
      iree_llm_hf_read_size_option(r, r->json, "temporal_patch_size",
                                   IREE_LLM_IMAGE_OPTION_TEMPORAL_PATCH_SIZE,
                                   &options->temporal_patch_size));
  IREE_RETURN_IF_ERROR(iree_llm_hf_read_size_option(
      r, r->json, "merge_size", IREE_LLM_IMAGE_OPTION_MERGE_SIZE,
      &options->merge_size));
  return iree_ok_status();
}

// Finds the class |type| names, without a "Fast" or "Pil" suffix; NULL if not
// known.
static const iree_llm_hf_image_processor_t *
iree_llm_hf_find_processor(iree_string_view_t type) {
  if (iree_string_view_ends_with(type, IREE_SV("Fast"))) {
    type = iree_string_view_remove_suffix(type, 4);
  } else if (iree_string_view_ends_with(type, IREE_SV("Pil"))) {
    type = iree_string_view_remove_suffix(type, 3);
  }
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(iree_llm_hf_image_processors);
       ++i) {
    if (iree_string_view_equal(
            type,
            iree_make_cstring_view(iree_llm_hf_image_processors[i].type))) {
      return &iree_llm_hf_image_processors[i];
    }
  }
  return NULL;
}

// Sets |out_token| to the first of |keys| that config.json in |hf_dir| has,
// or -1 if it has none of them.
static iree_status_t iree_llm_hf_read_config_token(iree_string_view_t hf_dir,
                                                   const char *const *keys,
                                                   iree_host_size_t key_count,
                                                   iree_allocator_t allocator,
                                                   int64_t *out_token) {
  *out_token = -1;
  iree_llm_hf_file_t file;
  IREE_RETURN_IF_ERROR(
      iree_llm_hf_file_read(hf_dir, "config.json", allocator, &file));
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < key_count && iree_status_is_ok(status) && *out_token < 0; ++i) {
    iree_string_view_t value = iree_string_view_empty();
    bool found = false;
    status = iree_llm_hf_lookup(file.json, keys[i], &value, &found);
    if (iree_status_is_ok(status) && found) {
      status = iree_status_annotate_f(iree_json_parse_int64(value, out_token),
                                      "config.json: %s", keys[i]);
    }
  }
  iree_llm_hf_file_deinitialize(&file);
  return status;
}

static iree_status_t iree_llm_hf_read_image_token(iree_string_view_t hf_dir,
                                                  iree_allocator_t allocator,
                                                  int64_t *out_image_token) {
  static const char *const keys[] = {"image_token_id", "image_token_index"};
  return iree_llm_hf_read_config_token(hf_dir, keys, IREE_ARRAYSIZE(keys),
                                       allocator, out_image_token);
}

iree_status_t iree_llm_hf_load_audio_token(iree_string_view_t hf_dir,
                                           iree_allocator_t allocator,
                                           int64_t *out_audio_token) {
  static const char *const keys[] = {"audio_token_id", "audio_token_index"};
  return iree_llm_hf_read_config_token(hf_dir, keys, IREE_ARRAYSIZE(keys),
                                       allocator, out_audio_token);
}

iree_status_t iree_llm_hf_load_image_options(iree_string_view_t hf_dir,
                                             bool allow_unknown_processor,
                                             iree_allocator_t allocator,
                                             iree_llm_image_options_t *options,
                                             int64_t *out_image_token) {
  IREE_RETURN_IF_ERROR(
      iree_llm_hf_read_image_token(hf_dir, allocator, out_image_token));

  // processor_config.json's "image_processor", else preprocessor_config.json.
  iree_llm_hf_file_t processor_file;
  IREE_RETURN_IF_ERROR(iree_llm_hf_file_read(hf_dir, "processor_config.json",
                                             allocator, &processor_file));
  iree_llm_hf_reader_t reader = {.options = options};
  bool found = false;
  iree_status_t status = iree_llm_hf_lookup(
      processor_file.json, "image_processor", &reader.json, &found);
  iree_llm_hf_file_t preprocessor_file;
  memset(&preprocessor_file, 0, sizeof(preprocessor_file));
  if (iree_status_is_ok(status) && found) {
    reader.file = "processor_config.json[\"image_processor\"]";
  } else if (iree_status_is_ok(status)) {
    status = iree_llm_hf_file_read(hf_dir, "preprocessor_config.json",
                                   allocator, &preprocessor_file);
    reader.json = preprocessor_file.json;
    reader.file = "preprocessor_config.json";
  }

  if (iree_status_is_ok(status) && !iree_string_view_is_empty(reader.json)) {
    iree_string_view_t type = iree_string_view_empty();
    status =
        iree_llm_hf_lookup(reader.json, "image_processor_type", &type, &found);
    const iree_llm_hf_image_processor_t *processor =
        found ? iree_llm_hf_find_processor(type) : NULL;
    if (iree_status_is_ok(status) && !processor && !allow_unknown_processor) {
      char known[256] = {0};
      for (iree_host_size_t i = 0;
           i < IREE_ARRAYSIZE(iree_llm_hf_image_processors); ++i) {
        strncat(known, i ? ", " : "", sizeof(known) - strlen(known) - 1);
        strncat(known, iree_llm_hf_image_processors[i].type,
                sizeof(known) - strlen(known) - 1);
      }
      status = iree_make_status(
          IREE_STATUS_UNIMPLEMENTED,
          "%s: image_processor_type '%.*s' is not known (known: %s); set "
          "--image_resize, --image_layout and the other --image_* flags "
          "instead",
          reader.file, (int)type.size, type.data, known);
    }
    if (iree_status_is_ok(status) && processor)
      iree_llm_hf_apply_processor(processor, options);
    if (iree_status_is_ok(status)) {
      status = iree_status_annotate_f(iree_llm_hf_read_keys(&reader), "in %s",
                                      reader.file);
    }
  }
  iree_llm_hf_file_deinitialize(&preprocessor_file);
  iree_llm_hf_file_deinitialize(&processor_file);
  return iree_status_annotate_f(status, "reading the image processor of '%.*s'",
                                (int)hf_dir.size, hf_dir.data);
}
