// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "image/image_flags.h"

#include <math.h>
#include <string.h>

#include "iree/base/tooling/flags.h"

// Limits of the preprocessing options, far above any model's, so that typos
// fail early and every size computed from them fits in an int (as the resize
// takes them) and its byte count in an iree_host_size_t.
#define IREE_LLM_IMAGE_MAX_SIDE 16384
#define IREE_LLM_IMAGE_MAX_TEMPORAL_PATCH_SIZE 64

//===----------------------------------------------------------------------===//
// --image_*: the preprocessing options
//===----------------------------------------------------------------------===//

// One --image_* flag for each option of iree_llm_image_options_t.
typedef struct iree_llm_image_option_flag_t {
  const char *name;
  const char *description;
} iree_llm_image_option_flag_t;

static const iree_llm_image_option_flag_t
    iree_llm_image_option_flags[IREE_LLM_IMAGE_OPTION_COUNT] = {
        [IREE_LLM_IMAGE_OPTION_RESIZE] =
            {"image_resize", "How the image is resized: none, stretch (to "
                             "--image_size), or fit "
                             "(into --image_size, keeping the aspect ratio)."},
        [IREE_LLM_IMAGE_OPTION_SIZE] =
            {"image_size", "WxH (or N for NxN): the stretch and fit target and "
                           "the --image_pad canvas."},
        [IREE_LLM_IMAGE_OPTION_RESAMPLE] =
            {"image_resample",
             "Resize filter, as Pillow's: bilinear or bicubic."},
        [IREE_LLM_IMAGE_OPTION_PAD] =
            {"image_pad", "Pads the resized image to --image_size, centered."},
        [IREE_LLM_IMAGE_OPTION_PAD_COLOR] =
            {"image_pad_color", "R,G,B of the --image_pad border."},
        [IREE_LLM_IMAGE_OPTION_RESCALE_FACTOR] =
            {"image_rescale_factor",
             "Factor the 8-bit values are multiplied with, e.g. "
             "0.00392156862745098 (1/255); 0 skips it."},
        [IREE_LLM_IMAGE_OPTION_MEAN] =
            {"image_mean", "R,G,B mean to normalize with, (v - mean) / std; "
                           "empty skips normalization."},
        [IREE_LLM_IMAGE_OPTION_STD] =
            {"image_std", "R,G,B standard deviation to normalize with."},
        [IREE_LLM_IMAGE_OPTION_LAYOUT] =
            {"image_layout", "Layout of the pixel values: nchw ([1, 3, H, W]) "
                             "or patches (Qwen's flattened patches)."},
        [IREE_LLM_IMAGE_OPTION_PATCH_SIZE] = {"image_patch_size",
                                              "patches: the side of a patch."},
        [IREE_LLM_IMAGE_OPTION_TEMPORAL_PATCH_SIZE] =
            {"image_temporal_patch_size",
             "patches: frames per patch; an image is repeated."},
        [IREE_LLM_IMAGE_OPTION_MERGE_SIZE] =
            {"image_merge_size", "patches: the side of a block of patches "
                                 "merged into one embedding."},
        [IREE_LLM_IMAGE_OPTION_DTYPE] =
            {"image_dtype",
             "Element type the vision function takes: f32, f16 or bf16."},
};

static const char *iree_llm_image_resize_names[] = {"none", "stretch", "fit"};
static const char *iree_llm_image_resample_names[] = {"bilinear", "bicubic"};
static const char *iree_llm_image_layout_names[] = {"nchw", "patches"};
static const char *iree_llm_image_dtype_names[] = {"f32", "f16", "bf16"};

// Sets |out_index| to the position of |value| in |names|.
static iree_status_t iree_llm_image_parse_enum(iree_string_view_t value,
                                               const char *const *names,
                                               iree_host_size_t count,
                                               int *out_index) {
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (iree_string_view_equal(value, iree_make_cstring_view(names[i]))) {
      *out_index = (int)i;
      return iree_ok_status();
    }
  }
  char expected[128] = {0};
  for (iree_host_size_t i = 0; i < count; ++i) {
    strncat(expected, i ? ", " : "", sizeof(expected) - strlen(expected) - 1);
    strncat(expected, names[i], sizeof(expected) - strlen(expected) - 1);
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "'%.*s' is not one of %s", (int)value.size,
                          value.data, expected);
}

static iree_status_t iree_llm_image_parse_size(iree_string_view_t value,
                                               iree_host_size_t *out_value) {
  uint64_t parsed = 0;
  if (!iree_string_view_atoi_uint64(value, &parsed)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "'%.*s' is not a non-negative integer",
                            (int)value.size, value.data);
  }
  *out_value = (iree_host_size_t)parsed;
  return iree_ok_status();
}

// Parses "a,b,c" into three floats.
static iree_status_t iree_llm_image_parse_floats3(iree_string_view_t value,
                                                  float out_values[3]) {
  iree_string_view_t rest = value;
  for (int i = 0; i < 3; ++i) {
    iree_string_view_t part = iree_string_view_empty();
    iree_string_view_split(rest, ',', &part, &rest);
    if (!iree_string_view_atof(iree_string_view_trim(part), &out_values[i]) ||
        (i < 2) == iree_string_view_is_empty(rest)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "'%.*s' is not three comma-separated numbers",
                              (int)value.size, value.data);
    }
  }
  return iree_ok_status();
}

// Parses |value|, as the flag of |option| takes it (e.g. "fit" for
// --image_resize), into |options|, and records that a flag set it.
static iree_status_t
iree_llm_image_options_parse(iree_llm_image_options_t *options,
                             iree_llm_image_option_t option,
                             iree_string_view_t value) {
  value = iree_string_view_trim(value);
  iree_status_t status = iree_ok_status();
  int index = 0;
  switch (option) {
  case IREE_LLM_IMAGE_OPTION_RESIZE:
    status = iree_llm_image_parse_enum(
        value, iree_llm_image_resize_names,
        IREE_ARRAYSIZE(iree_llm_image_resize_names), &index);
    options->resize = (iree_llm_image_resize_mode_t)index;
    break;
  case IREE_LLM_IMAGE_OPTION_SIZE: {
    // WxH, or N for NxN.
    iree_string_view_t width = value, height = value;
    iree_string_view_split(value, 'x', &width, &height);
    if (iree_string_view_is_empty(height))
      height = width;
    status = iree_llm_image_parse_size(width, &options->width);
    if (iree_status_is_ok(status))
      status = iree_llm_image_parse_size(height, &options->height);
    break;
  }
  case IREE_LLM_IMAGE_OPTION_RESAMPLE:
    status = iree_llm_image_parse_enum(
        value, iree_llm_image_resample_names,
        IREE_ARRAYSIZE(iree_llm_image_resample_names), &index);
    options->resample = (iree_llm_image_resample_t)index;
    break;
  case IREE_LLM_IMAGE_OPTION_PAD:
    // A bare --image_pad passes "".
    if (iree_string_view_is_empty(value) ||
        iree_string_view_equal(value, IREE_SV("true")) ||
        iree_string_view_equal(value, IREE_SV("1"))) {
      options->pad = true;
    } else if (iree_string_view_equal(value, IREE_SV("false")) ||
               iree_string_view_equal(value, IREE_SV("0"))) {
      options->pad = false;
    } else {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "'%.*s' is not true or false", (int)value.size,
                                value.data);
    }
    break;
  case IREE_LLM_IMAGE_OPTION_PAD_COLOR: {
    float color[3] = {0};
    status = iree_llm_image_parse_floats3(value, color);
    for (int i = 0; i < 3 && iree_status_is_ok(status); ++i) {
      if (color[i] < 0 || color[i] > 255 || color[i] != (int)color[i]) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "'%.*s' is not three integers 0-255",
                                  (int)value.size, value.data);
      }
      options->pad_color[i] = (uint8_t)color[i];
    }
    break;
  }
  case IREE_LLM_IMAGE_OPTION_RESCALE_FACTOR:
    if (!iree_string_view_atod(value, &options->rescale_factor)) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "'%.*s' is not a number", (int)value.size,
                                value.data);
    }
    break;
  case IREE_LLM_IMAGE_OPTION_MEAN:
    // Empty: no normalization.
    options->normalize = !iree_string_view_is_empty(value);
    if (options->normalize)
      status = iree_llm_image_parse_floats3(value, options->mean);
    break;
  case IREE_LLM_IMAGE_OPTION_STD:
    if (!iree_string_view_is_empty(value))
      status = iree_llm_image_parse_floats3(value, options->std);
    break;
  case IREE_LLM_IMAGE_OPTION_LAYOUT:
    status = iree_llm_image_parse_enum(
        value, iree_llm_image_layout_names,
        IREE_ARRAYSIZE(iree_llm_image_layout_names), &index);
    options->layout = (iree_llm_image_layout_t)index;
    break;
  case IREE_LLM_IMAGE_OPTION_PATCH_SIZE:
    status = iree_llm_image_parse_size(value, &options->patch_size);
    break;
  case IREE_LLM_IMAGE_OPTION_TEMPORAL_PATCH_SIZE:
    status = iree_llm_image_parse_size(value, &options->temporal_patch_size);
    break;
  case IREE_LLM_IMAGE_OPTION_MERGE_SIZE:
    status = iree_llm_image_parse_size(value, &options->merge_size);
    break;
  case IREE_LLM_IMAGE_OPTION_DTYPE:
    status = iree_llm_image_parse_enum(
        value, iree_llm_image_dtype_names,
        IREE_ARRAYSIZE(iree_llm_image_dtype_names), &index);
    options->dtype = (iree_llm_image_dtype_t)index;
    break;
  default:
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unknown image option %d", (int)option);
    break;
  }
  if (iree_status_is_ok(status)) {
    options->sources[option] = (iree_llm_option_source_t){
        .kind = IREE_LLM_OPTION_SOURCE_FLAG,
    };
  }
  return iree_status_annotate_f(status, "--%s",
                                iree_llm_image_option_flags[option].name);
}

// Prints the value of |option| in |options| as its flag takes it.
static void
iree_llm_image_option_print_value(const iree_llm_image_options_t *options,
                                  iree_llm_image_option_t option, FILE *file) {
  switch (option) {
  case IREE_LLM_IMAGE_OPTION_RESIZE:
    fputs(iree_llm_image_resize_names[options->resize], file);
    break;
  case IREE_LLM_IMAGE_OPTION_SIZE:
    fprintf(file, "%zux%zu", options->width, options->height);
    break;
  case IREE_LLM_IMAGE_OPTION_RESAMPLE:
    fputs(iree_llm_image_resample_names[options->resample], file);
    break;
  case IREE_LLM_IMAGE_OPTION_PAD:
    fputs(options->pad ? "true" : "false", file);
    break;
  case IREE_LLM_IMAGE_OPTION_PAD_COLOR:
    fprintf(file, "%d,%d,%d", options->pad_color[0], options->pad_color[1],
            options->pad_color[2]);
    break;
  case IREE_LLM_IMAGE_OPTION_RESCALE_FACTOR:
    fprintf(file, "%.17g", options->rescale_factor);
    break;
  case IREE_LLM_IMAGE_OPTION_MEAN:
    if (options->normalize) {
      fprintf(file, "%.9g,%.9g,%.9g", options->mean[0], options->mean[1],
              options->mean[2]);
    }
    break;
  case IREE_LLM_IMAGE_OPTION_STD:
    if (options->normalize) {
      fprintf(file, "%.9g,%.9g,%.9g", options->std[0], options->std[1],
              options->std[2]);
    }
    break;
  case IREE_LLM_IMAGE_OPTION_LAYOUT:
    fputs(iree_llm_image_layout_names[options->layout], file);
    break;
  case IREE_LLM_IMAGE_OPTION_PATCH_SIZE:
    fprintf(file, "%zu", options->patch_size);
    break;
  case IREE_LLM_IMAGE_OPTION_TEMPORAL_PATCH_SIZE:
    fprintf(file, "%zu", options->temporal_patch_size);
    break;
  case IREE_LLM_IMAGE_OPTION_MERGE_SIZE:
    fprintf(file, "%zu", options->merge_size);
    break;
  case IREE_LLM_IMAGE_OPTION_DTYPE:
    fputs(iree_llm_image_dtype_names[options->dtype], file);
    break;
  default:
    break;
  }
}

// Prints where the value of an option came from, as a comment.
static void iree_llm_image_option_print_source(iree_llm_option_source_t source,
                                               FILE *file) {
  switch (source.kind) {
  case IREE_LLM_OPTION_SOURCE_DEFAULT:
    fputs("  # default\n", file);
    break;
  case IREE_LLM_OPTION_SOURCE_PROCESSOR:
    fprintf(file, "  # %s default\n", source.detail ? source.detail : "");
    break;
  case IREE_LLM_OPTION_SOURCE_JSON:
    fprintf(file, "  # %s: %s\n", source.detail ? source.detail : "json",
            source.key ? source.key : "");
    break;
  case IREE_LLM_OPTION_SOURCE_FLAG:
    fputs("  # flag\n", file);
    break;
  }
}

void iree_llm_image_options_initialize(iree_llm_image_options_t *out_options) {
  memset(out_options, 0, sizeof(*out_options));
  out_options->resize = IREE_LLM_IMAGE_RESIZE_NONE;
  out_options->resample = IREE_LLM_IMAGE_RESAMPLE_BICUBIC;
  out_options->rescale_factor = 1.0 / 255.0;
  out_options->layout = IREE_LLM_IMAGE_LAYOUT_NCHW;
  out_options->patch_size = 14;
  out_options->temporal_patch_size = 2;
  out_options->merge_size = 2;
  out_options->dtype = IREE_LLM_IMAGE_DTYPE_F32;
}

// The value of each --image_* flag given, by option. They are applied over
// the --hf_dir values once those are loaded. The values point into the
// command line or a flagfile, which outlive the flags.
static struct {
  bool is_set;
  iree_string_view_t value;
} iree_llm_image_option_values[IREE_LLM_IMAGE_OPTION_COUNT];

// Stores |value| for the option of the flag |storage| points to, an entry of
// iree_llm_image_option_flags.
static iree_status_t
iree_llm_image_parse_option_flag(iree_string_view_t flag_name, void *storage,
                                 iree_string_view_t value) {
  const iree_llm_image_option_t option =
      (iree_llm_image_option_t)((const iree_llm_image_option_flag_t *)storage -
                                iree_llm_image_option_flags);
  // Parsed into scratch options here only so that a bad value fails at
  // startup.
  iree_llm_image_options_t scratch;
  iree_llm_image_options_initialize(&scratch);
  IREE_RETURN_IF_ERROR(iree_llm_image_options_parse(&scratch, option, value),
                       "--%.*s=%.*s", (int)flag_name.size, flag_name.data,
                       (int)value.size, value.data);
  iree_llm_image_option_values[option].is_set = true;
  iree_llm_image_option_values[option].value = value;
  return iree_ok_status();
}

static void iree_llm_image_print_option_flag(iree_string_view_t flag_name,
                                             void *storage, FILE *file) {
  // --print_config prints the effective values.
  fprintf(file, "# --%.*s=...\n", (int)flag_name.size, flag_name.data);
}

#if IREE_FLAGS_ENABLE_CLI == 1
IREE_STATIC_INITIALIZER(iree_llm_image_register_option_flags) {
  for (iree_host_size_t i = 0; i < IREE_LLM_IMAGE_OPTION_COUNT; ++i) {
    const iree_llm_image_option_flag_t *flag = &iree_llm_image_option_flags[i];
    iree_flag_register(__FILE__, __LINE__, IREE_FLAG_TYPE_callback,
                       (void *)flag, iree_llm_image_parse_option_flag,
                       iree_llm_image_print_option_flag,
                       iree_make_cstring_view(flag->name),
                       iree_make_cstring_view(flag->description));
  }
}
#endif // IREE_FLAGS_ENABLE_CLI

bool iree_llm_image_option_flag_is_set(iree_llm_image_option_t option) {
  return option < IREE_LLM_IMAGE_OPTION_COUNT &&
         iree_llm_image_option_values[option].is_set;
}

iree_status_t
iree_llm_image_apply_option_flags(iree_llm_image_options_t *options) {
  for (iree_host_size_t i = 0; i < IREE_LLM_IMAGE_OPTION_COUNT; ++i) {
    if (!iree_llm_image_option_values[i].is_set)
      continue;
    IREE_RETURN_IF_ERROR(
        iree_llm_image_options_parse(options, (iree_llm_image_option_t)i,
                                     iree_llm_image_option_values[i].value));
  }
  return iree_ok_status();
}

iree_status_t
iree_llm_image_options_validate(const iree_llm_image_options_t *options) {
  const bool needs_size = options->resize == IREE_LLM_IMAGE_RESIZE_STRETCH ||
                          options->resize == IREE_LLM_IMAGE_RESIZE_FIT ||
                          options->pad;
  if (needs_size && (options->width == 0 || options->height == 0)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--image_resize=stretch, --image_resize=fit and "
                            "--image_pad need a non-zero --image_size");
  }
  if (options->width > IREE_LLM_IMAGE_MAX_SIDE ||
      options->height > IREE_LLM_IMAGE_MAX_SIDE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--image_size=%zux%zu is above the limit of %d "
                            "per side",
                            options->width, options->height,
                            IREE_LLM_IMAGE_MAX_SIDE);
  }
  if (!isfinite(options->rescale_factor) || options->rescale_factor < 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--image_rescale_factor=%g is not a finite, "
                            "non-negative number",
                            options->rescale_factor);
  }
  if (options->normalize) {
    for (int c = 0; c < 3; ++c) {
      if (!isfinite(options->mean[c]) || !isfinite(options->std[c]) ||
          options->std[c] == 0) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "--image_mean and --image_std need finite "
                                "values, and a non-zero --image_std");
      }
    }
  }
  if (options->layout == IREE_LLM_IMAGE_LAYOUT_PATCHES) {
    const iree_host_size_t P = options->patch_size;
    const iree_host_size_t T = options->temporal_patch_size;
    const iree_host_size_t M = options->merge_size;
    if (P == 0 || M == 0 || P > IREE_LLM_IMAGE_MAX_SIDE ||
        M > IREE_LLM_IMAGE_MAX_SIDE || P * M > IREE_LLM_IMAGE_MAX_SIDE) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "--image_patch_size=%zu and "
                              "--image_merge_size=%zu need to be non-zero, "
                              "with a product of at most %d",
                              P, M, IREE_LLM_IMAGE_MAX_SIDE);
    }
    if (T == 0 || T > IREE_LLM_IMAGE_MAX_TEMPORAL_PATCH_SIZE) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "--image_temporal_patch_size=%zu is not in "
                              "1-%d",
                              T, IREE_LLM_IMAGE_MAX_TEMPORAL_PATCH_SIZE);
    }
    // Stretch and pad give an image of --image_size, which the blocks of
    // patches have to tile; fit's size depends on the image.
    const bool fixed_size =
        options->resize == IREE_LLM_IMAGE_RESIZE_STRETCH || options->pad;
    if (fixed_size && (options->width % (P * M) || options->height % (P * M))) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "--image_size=%zux%zu is not a multiple of "
                              "--image_patch_size * --image_merge_size = %zu "
                              "on each side",
                              options->width, options->height, P * M);
    }
  }
  return iree_ok_status();
}

void iree_llm_image_options_print(const iree_llm_image_options_t *options,
                                  FILE *file) {
  for (iree_host_size_t i = 0; i < IREE_LLM_IMAGE_OPTION_COUNT; ++i) {
    fprintf(file, "--%s=", iree_llm_image_option_flags[i].name);
    iree_llm_image_option_print_value(options, (iree_llm_image_option_t)i,
                                      file);
    iree_llm_image_option_print_source(options->sources[i], file);
  }
}
