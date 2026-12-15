// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "llm/image_flags.h"

#include <inttypes.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "iree/base/tooling/flags.h"
#include "llm/hf_config.h"
#include "llm/tokenizer.h"

//===----------------------------------------------------------------------===//
// --image: the image files, attached to prompts
//===----------------------------------------------------------------------===//

// At most this many --image flags.
#define IREE_LLM_IMAGE_MAX_FILES 64
// Limits of the preprocessing options, far above any model's, so that typos
// fail early and every size computed from them fits in an int (as the resize
// takes them) and its byte count in an iree_host_size_t.
#define IREE_LLM_IMAGE_MAX_SIDE 16384
#define IREE_LLM_IMAGE_MAX_TEMPORAL_PATCH_SIZE 64

typedef struct iree_llm_image_files_t {
  iree_host_size_t count;
  iree_llm_image_file_t values[IREE_LLM_IMAGE_MAX_FILES];
} iree_llm_image_files_t;
static iree_llm_image_files_t iree_llm_image_files;

// Attaches the image to the next prompt: the prompts so far are the ones
// before it on the command line.
static iree_status_t
iree_llm_image_parse_file_flag(iree_string_view_t flag_name, void *storage,
                               iree_string_view_t value) {
  iree_llm_image_files_t *files = (iree_llm_image_files_t *)storage;
  const iree_host_size_t prompt_index = iree_llm_cli_prompt_count();
  if (files->count > 0 &&
      files->values[files->count - 1].prompt_index == prompt_index) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--image='%.*s' follows another --image for the "
                            "same prompt; a prompt takes one",
                            (int)value.size, value.data);
  }
  if (files->count == IREE_LLM_IMAGE_MAX_FILES) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "at most %d --image flags",
                            IREE_LLM_IMAGE_MAX_FILES);
  }
  files->values[files->count++] = (iree_llm_image_file_t){
      .prompt_index = prompt_index,
      .path = value,
  };
  return iree_ok_status();
}

static void iree_llm_image_print_file_flag(iree_string_view_t flag_name,
                                           void *storage, FILE *file) {
  const iree_llm_image_files_t *files = (const iree_llm_image_files_t *)storage;
  for (iree_host_size_t i = 0; i < files->count; ++i) {
    const iree_string_view_t path = files->values[i].path;
    fprintf(file, "--%.*s=%.*s\n", (int)flag_name.size, flag_name.data,
            (int)path.size, path.data);
  }
  if (files->count == 0) {
    fprintf(file, "# --%.*s=...\n", (int)flag_name.size, flag_name.data);
  }
}

IREE_FLAG_CALLBACK(iree_llm_image_parse_file_flag,
                   iree_llm_image_print_file_flag, &iree_llm_image_files, image,
                   "Image file (PNG, JPEG or BMP) for the next --prompt or "
                   "--prompt_file; at most one per prompt. With "
                   "--interactive, a line `/image PATH` attaches one to the "
                   "next prompt from stdin.");

//===----------------------------------------------------------------------===//
// How the image goes into the prompt and the model
//===----------------------------------------------------------------------===//

IREE_FLAG(string, vision_function, "vision",
          "Name of the module's vision function: takes the pixel values of "
          "one image, returns its embeddings first, then any further values "
          "the image prefill function takes.");
IREE_FLAG(string, prefill_image_function, "prefill_image",
          "Name of the module's prefill function for a turn with an image: "
          "takes prefill's arguments, then the vision function's results.");
IREE_FLAG(string, image_token, "",
          "The image placeholder token, as its vocabulary string (e.g. "
          "<|image_pad|>), which --image_prompt holds once and which is "
          "repeated once per image embedding. Defaults to config.json's "
          "image_token_id / image_token_index in --hf_dir.");
IREE_FLAG(string, image_prompt, "{image_token}",
          "Text a turn's image becomes, with {image_token} for the image "
          "token, e.g. <|vision_start|>{image_token}<|vision_end|>. Takes "
          "\\n, \\t and \\\\ escapes. It goes where the --chat_template has "
          "{media}; a prompt with an image needs one.");
IREE_FLAG(int64_t, image_token_count, 0,
          "If not 0, the number of embeddings the vision function must "
          "return per image (a check).");
IREE_FLAG(string, pixel_values_output_prefix, "",
          "If set, writes each image's pixel values to <prefix><i>.npy, "
          "<i> counting the images from 0.");
IREE_FLAG(string, vision_output_prefix, "",
          "If set, writes the vision function's results for each image to "
          "<prefix><i>_<j>.npy, <i> counting the images and <j> the results "
          "from 0.");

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

// Sets |out_options| to the built-in defaults, below the --hf_dir values and
// the flags: no resize, no pad, rescale by 1/255, no normalization, NCHW, f32;
// Qwen2-VL's 14/2/2 patches.
static void
iree_llm_image_options_initialize(iree_llm_image_options_t *out_options) {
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

// Applies the --image_* flags given to |options|, over what they hold.
static iree_status_t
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

// Rejects |options| that preprocessing could not use: sizes of 0 where one is
// needed, sizes above the limits, image sizes that the patches do not divide,
// and values that are not finite or would divide by 0. Checked once, after the
// --hf_dir values and the flags are merged, as either can set them.
static iree_status_t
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

//===----------------------------------------------------------------------===//
// The image config
//===----------------------------------------------------------------------===//

iree_status_t
iree_llm_image_config_load_from_flags(iree_string_view_t hf_dir,
                                      iree_allocator_t host_allocator,
                                      iree_llm_image_config_t *out_config) {
  memset(out_config, 0, sizeof(*out_config));
  if (FLAG_image_token_count < 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--image_token_count=%" PRId64 " is negative",
                            FLAG_image_token_count);
  }
  out_config->host_allocator = host_allocator;
  out_config->config_token = -1;
  out_config->token = -1;
  out_config->token_count = (iree_host_size_t)FLAG_image_token_count;
  out_config->vision_function = iree_make_cstring_view(FLAG_vision_function);
  out_config->prefill_function =
      iree_make_cstring_view(FLAG_prefill_image_function);
  out_config->pixel_values_output_prefix =
      iree_make_cstring_view(FLAG_pixel_values_output_prefix);
  out_config->vision_output_prefix =
      iree_make_cstring_view(FLAG_vision_output_prefix);
  out_config->file_count = iree_llm_image_files.count;
  out_config->files = iree_llm_image_files.values;

  // The preprocessing, in layers: the built-in defaults, the image processor
  // of --hf_dir, the --image_* flags.
  iree_llm_image_options_initialize(&out_config->options);
  if (!iree_string_view_is_empty(hf_dir)) {
    // With the resize and the layout from flags, the class defaults of an
    // unknown processor are not needed.
    const bool allow_unknown_processor =
        iree_llm_image_option_values[IREE_LLM_IMAGE_OPTION_RESIZE].is_set &&
        iree_llm_image_option_values[IREE_LLM_IMAGE_OPTION_LAYOUT].is_set;
    IREE_RETURN_IF_ERROR(iree_llm_hf_load_image_options(
                             hf_dir, allow_unknown_processor, host_allocator,
                             &out_config->options, &out_config->config_token),
                         "--hf_dir=%.*s", (int)hf_dir.size, hf_dir.data);
  }
  IREE_RETURN_IF_ERROR(iree_llm_image_apply_option_flags(&out_config->options));
  return iree_llm_image_options_validate(&out_config->options);
}

// Resolves the \n, \t and \\ escapes of |value| into |builder|.
static iree_status_t iree_llm_image_unescape(iree_string_view_t value,
                                             iree_string_builder_t *builder) {
  for (iree_host_size_t i = 0; i < value.size; ++i) {
    char c = value.data[i];
    if (c == '\\' && i + 1 < value.size) {
      const char next = value.data[i + 1];
      if (next == 'n' || next == 't' || next == '\\') {
        c = next == 'n' ? '\n' : next == 't' ? '\t' : '\\';
        ++i;
      }
    }
    IREE_RETURN_IF_ERROR(iree_string_builder_append_string(
        builder, iree_make_string_view(&c, 1)));
  }
  return iree_ok_status();
}

// Builds config->text from --image_prompt and the image token's |token_text|.
// For example, '<|vision_start|>{image_token}<|vision_end|>' becomes
// "<|vision_start|><|image_pad|><|vision_end|>". The chat template inserts
// this text at {media} for every prompt with an image; the one image token is
// expanded to one per embedding later, after the vision function ran.
static iree_status_t
iree_llm_image_config_make_text(iree_llm_image_config_t *config,
                                iree_string_view_t token_text) {
  iree_string_builder_t unescaped;
  iree_string_builder_initialize(config->host_allocator, &unescaped);
  iree_status_t status = iree_llm_image_unescape(
      iree_make_cstring_view(FLAG_image_prompt), &unescaped);
  iree_string_view_t text = iree_string_builder_view(&unescaped);
  const iree_string_view_t marker = IREE_SV("{image_token}");
  iree_host_size_t position = IREE_STRING_VIEW_NPOS;
  iree_host_size_t occurrences = 0;
  for (iree_host_size_t i = 0; i + marker.size <= text.size; ++i) {
    if (memcmp(text.data + i, marker.data, marker.size) == 0) {
      if (occurrences++ == 0)
        position = i;
    }
  }
  if (iree_status_is_ok(status) && occurrences != 1) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "--image_prompt='%s' must hold {image_token} "
                              "exactly once",
                              FLAG_image_prompt);
  }
  iree_string_builder_t result;
  iree_string_builder_initialize(config->host_allocator, &result);
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(
        &result, iree_string_view_substr(text, 0, position));
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(&result, token_text);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(
        &result, iree_string_view_substr(text, position + marker.size,
                                         IREE_HOST_SIZE_MAX));
  }
  if (iree_status_is_ok(status)) {
    config->text = iree_string_builder_take_storage(&result);
    if (!config->text) {
      // An empty builder has no storage yet.
      status = iree_allocator_malloc(config->host_allocator, 1,
                                     (void **)&config->text);
      if (iree_status_is_ok(status))
        config->text[0] = '\0';
    }
  }
  iree_string_builder_deinitialize(&result);
  iree_string_builder_deinitialize(&unescaped);
  return status;
}

// Fails if an --image comes after the last prompt, which no prompt takes
// without --interactive.
static iree_status_t
iree_llm_image_config_check_files(const iree_llm_image_config_t *config) {
  if (iree_llm_cli_is_interactive())
    return iree_ok_status();
  const iree_host_size_t prompt_count = iree_llm_cli_prompt_count();
  for (iree_host_size_t i = 0; i < config->file_count; ++i) {
    const iree_llm_image_file_t *file = &config->files[i];
    if (file->prompt_index >= prompt_count) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "--image='%.*s' after the last prompt is "
                              "attached to no prompt; put it before the "
                              "prompt it is for",
                              (int)file->path.size, file->path.data);
    }
  }
  return iree_ok_status();
}

iree_status_t
iree_llm_image_config_resolve_token(iree_llm_image_config_t *config,
                                    const iree_tokenizer_t *tokenizer) {
  IREE_RETURN_IF_ERROR(iree_llm_image_config_check_files(config));
  if (FLAG_image_token[0] != '\0') {
    config->token = iree_llm_tokenizer_token_id(
        tokenizer, iree_make_cstring_view(FLAG_image_token));
    if (config->token < 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "--image_token='%s' is not a token of the "
                              "tokenizer",
                              FLAG_image_token);
    }
    config->token_source = "flag";
  } else if (config->config_token >= 0) {
    config->token = config->config_token;
    config->token_source = "config.json";
  } else {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing --image_token, or --hf_dir with a "
                            "config.json that has image_token_id");
  }
  // The token's text, to put into the prompt.
  const iree_string_view_t token_text =
      iree_llm_tokenizer_token_text(tokenizer, config->token);
  if (iree_string_view_is_empty(token_text)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "image token %" PRId64 " is not a token of the "
                            "tokenizer",
                            config->token);
  }
  return iree_llm_image_config_make_text(config, token_text);
}

iree_string_view_t
iree_llm_image_config_file(const iree_llm_image_config_t *config,
                           iree_host_size_t prompt_index) {
  if (config->interactive_path && config->interactive_index == prompt_index)
    return iree_make_cstring_view(config->interactive_path);
  for (iree_host_size_t i = 0; i < config->file_count; ++i) {
    if (config->files[i].prompt_index == prompt_index)
      return config->files[i].path;
  }
  return iree_string_view_empty();
}

// "/image PATH": attaches a copy of PATH to prompt |prompt_index|, instead of
// any image it had.
static iree_status_t iree_llm_image_config_attach(void *user_data,
                                                  iree_host_size_t prompt_index,
                                                  iree_string_view_t path) {
  iree_llm_image_config_t *config = (iree_llm_image_config_t *)user_data;
  char *copy = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(config->host_allocator,
                                             path.size + 1, (void **)&copy));
  memcpy(copy, path.data, path.size);
  copy[path.size] = '\0';
  iree_allocator_free(config->host_allocator, config->interactive_path);
  config->interactive_path = copy;
  config->interactive_index = prompt_index;
  return iree_ok_status();
}

iree_llm_cli_command_t
iree_llm_image_config_command(iree_llm_image_config_t *config) {
  return (iree_llm_cli_command_t){
      .name = "/image",
      .fn = iree_llm_image_config_attach,
      .user_data = config,
  };
}

void iree_llm_image_config_print(const iree_llm_image_config_t *config,
                                 FILE *file) {
  for (iree_host_size_t i = 0; i < IREE_LLM_IMAGE_OPTION_COUNT; ++i) {
    fprintf(file, "--%s=", iree_llm_image_option_flags[i].name);
    iree_llm_image_option_print_value(&config->options,
                                      (iree_llm_image_option_t)i, file);
    iree_llm_image_option_print_source(config->options.sources[i], file);
  }
  if (!config->text)
    return;
  fprintf(file, "--image_token_id=%" PRId64 "  # %s\n", config->token,
          config->token_source);
  fprintf(file, "# image text: ");
  for (const char *c = config->text; *c; ++c) {
    if (*c == '\n') {
      fputs("\\n", file);
    } else if (*c == '\t') {
      fputs("\\t", file);
    } else {
      fputc(*c, file);
    }
  }
  fputc('\n', file);
}

void iree_llm_image_config_deinitialize(iree_llm_image_config_t *config) {
  iree_allocator_free(config->host_allocator, config->text);
  iree_allocator_free(config->host_allocator, config->interactive_path);
  memset(config, 0, sizeof(*config));
}
