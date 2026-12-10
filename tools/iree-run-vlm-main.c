// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Runs a compiled VLM on images and prompts in a greedy generation loop.
//
// iree-run-llm (llm/cli.h) plus images: --image attaches an image file to the
// next prompt. For a turn with an image, the image is decoded and
// preprocessed on the host (llm/image.h), the module's vision function runs on
// it on the device (llm/vlm.h), and its results go to the image prefill
// function, together with the prompt in which the image's placeholder token
// is repeated once per image embedding (llm/media.h).
//
// The preprocessing and the image token come from the model's HuggingFace
// files in --hf_dir (llm/hf_config.h); --image_* flags override them.
//
// Example:
//   iree-run-vlm --device=hexagon --module=model.vmfb --flagfile=vlm.flags \
//       --image=photo.png --prompt="Describe this image."

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "iree/base/api.h"
#include "iree/base/tooling/flags.h"
#include "iree/hal/api.h"
#include "iree/io/stdio_stream.h"
#include "iree/modules/hal/types.h"
#include "iree/tooling/function_io.h"
#include "iree/tooling/function_util.h"
#include "iree/tooling/numpy_io.h"
#include "iree/vm/api.h"
#include "llm/cli.h"
#include "llm/hf_config.h"
#include "llm/image.h"
#include "llm/media.h"
#include "llm/tokenizer.h"
#include "llm/vlm.h"

//===----------------------------------------------------------------------===//
// Flags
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
IREE_FLAG(bool, print_config, false,
          "Prints the effective image preprocessing and image token, with "
          "where each value came from, to stderr.");
IREE_FLAG(bool, preprocess_only, false,
          "Only preprocesses the --image files and writes their pixel values "
          "to --pixel_values_output_prefix; needs no --module.");
IREE_FLAG(string, pixel_values_output_prefix, "",
          "If set, writes each image's pixel values to <prefix><i>.npy, "
          "<i> counting the images from 0.");
IREE_FLAG(string, vision_output_prefix, "",
          "If set, writes the vision function's results for each image to "
          "<prefix><i>_<j>.npy, <i> counting the images and <j> the results "
          "from 0.");

//===----------------------------------------------------------------------===//
// --image: the image files, attached to prompts
//===----------------------------------------------------------------------===//

// At most this many --image flags.
#define IREE_RUN_VLM_MAX_IMAGES 64

typedef struct iree_run_vlm_images_t {
  iree_host_size_t count;
  iree_string_view_t paths[IREE_RUN_VLM_MAX_IMAGES];
} iree_run_vlm_images_t;
static iree_run_vlm_images_t iree_run_vlm_images;

static iree_status_t iree_run_vlm_parse_image_flag(iree_string_view_t flag_name,
                                                   void *storage,
                                                   iree_string_view_t value) {
  iree_run_vlm_images_t *images = (iree_run_vlm_images_t *)storage;
  if (images->count == IREE_RUN_VLM_MAX_IMAGES) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "at most %d --image flags",
                            IREE_RUN_VLM_MAX_IMAGES);
  }
  IREE_RETURN_IF_ERROR(iree_llm_cli_attach(value), "--image=%.*s",
                       (int)value.size, value.data);
  images->paths[images->count++] = value;
  return iree_ok_status();
}

static void iree_run_vlm_print_image_flag(iree_string_view_t flag_name,
                                          void *storage, FILE *file) {
  const iree_run_vlm_images_t *images = (const iree_run_vlm_images_t *)storage;
  for (iree_host_size_t i = 0; i < images->count; ++i) {
    fprintf(file, "--%.*s=%.*s\n", (int)flag_name.size, flag_name.data,
            (int)images->paths[i].size, images->paths[i].data);
  }
  if (images->count == 0) {
    fprintf(file, "# --%.*s=...\n", (int)flag_name.size, flag_name.data);
  }
}

IREE_FLAG_CALLBACK(iree_run_vlm_parse_image_flag, iree_run_vlm_print_image_flag,
                   &iree_run_vlm_images, image,
                   "Image file (PNG, JPEG or BMP) for the next --prompt or "
                   "--prompt_file; at most one per prompt. With "
                   "--interactive, a line `/image PATH` attaches one to the "
                   "next prompt from stdin.");

//===----------------------------------------------------------------------===//
// --image_*: the preprocessing flags, applied over --hf_dir's values
//===----------------------------------------------------------------------===//

// The values of the --image_* preprocessing flags, by option: the last one
// given of each. They are applied over the --hf_dir values, once those are
// loaded (iree_run_vlm_load_image_options).
#define IREE_RUN_VLM_MAX_IMAGE_FLAG_LENGTH 128
static struct {
  bool is_set;
  char value[IREE_RUN_VLM_MAX_IMAGE_FLAG_LENGTH];
} iree_run_vlm_image_flags[IREE_LLM_IMAGE_OPTION_COUNT];

// Storage of an --image_* flag: the option it sets.
typedef struct iree_run_vlm_image_flag_t {
  iree_llm_image_option_t option;
} iree_run_vlm_image_flag_t;

// Checks |value| and stores it for iree_run_vlm_apply_image_flags.
static iree_status_t
iree_run_vlm_parse_image_option_flag(iree_string_view_t flag_name,
                                     void *storage, iree_string_view_t value) {
  const iree_run_vlm_image_flag_t *flag =
      (const iree_run_vlm_image_flag_t *)storage;
  if (value.size >= IREE_RUN_VLM_MAX_IMAGE_FLAG_LENGTH) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--%.*s: value is longer than %d characters",
                            (int)flag_name.size, flag_name.data,
                            IREE_RUN_VLM_MAX_IMAGE_FLAG_LENGTH - 1);
  }
  // Parsed into scratch options here only so that a bad value fails at
  // startup.
  iree_llm_image_options_t scratch;
  iree_llm_image_options_initialize(&scratch);
  IREE_RETURN_IF_ERROR(
      iree_llm_image_options_parse(&scratch, flag->option, value),
      "--%.*s=%.*s", (int)flag_name.size, flag_name.data, (int)value.size,
      value.data);
  iree_run_vlm_image_flags[flag->option].is_set = true;
  memcpy(iree_run_vlm_image_flags[flag->option].value, value.data, value.size);
  iree_run_vlm_image_flags[flag->option].value[value.size] = '\0';
  return iree_ok_status();
}

// Applies the stored --image_* flags to |options|, over what they hold.
static iree_status_t
iree_run_vlm_apply_image_flags(iree_llm_image_options_t *options) {
  for (int i = 0; i < IREE_LLM_IMAGE_OPTION_COUNT; ++i) {
    if (!iree_run_vlm_image_flags[i].is_set)
      continue;
    IREE_RETURN_IF_ERROR(iree_llm_image_options_parse(
        options, (iree_llm_image_option_t)i,
        iree_make_cstring_view(iree_run_vlm_image_flags[i].value)));
  }
  return iree_ok_status();
}

static void iree_run_vlm_print_image_option_flag(iree_string_view_t flag_name,
                                                 void *storage, FILE *file) {
  // --print_config prints the effective values.
  fprintf(file, "# --%.*s=...\n", (int)flag_name.size, flag_name.data);
}

#define IREE_RUN_VLM_IMAGE_FLAG(name, option_id, description)                  \
  static const iree_run_vlm_image_flag_t iree_run_vlm_flag_##name = {          \
      option_id};                                                              \
  IREE_FLAG_CALLBACK(iree_run_vlm_parse_image_option_flag,                     \
                     iree_run_vlm_print_image_option_flag,                     \
                     &iree_run_vlm_flag_##name, name, description)

IREE_RUN_VLM_IMAGE_FLAG(image_resize, IREE_LLM_IMAGE_OPTION_RESIZE,
                        "How the image is resized: none, stretch (to "
                        "--image_size), fit (into --image_size, keeping the "
                        "aspect ratio) or smart (Qwen's smart_resize).");
IREE_RUN_VLM_IMAGE_FLAG(image_size, IREE_LLM_IMAGE_OPTION_SIZE,
                        "WxH (or N for NxN): the stretch and fit target and "
                        "the --image_pad canvas.");
IREE_RUN_VLM_IMAGE_FLAG(image_min_pixels, IREE_LLM_IMAGE_OPTION_MIN_PIXELS,
                        "smart: the fewest pixels the resized image has.");
IREE_RUN_VLM_IMAGE_FLAG(image_max_pixels, IREE_LLM_IMAGE_OPTION_MAX_PIXELS,
                        "smart: the most pixels the resized image has.");
IREE_RUN_VLM_IMAGE_FLAG(image_size_multiple,
                        IREE_LLM_IMAGE_OPTION_SIZE_MULTIPLE,
                        "smart: what the resized sides are multiples of; "
                        "defaults to --image_patch_size * --image_merge_size.");
IREE_RUN_VLM_IMAGE_FLAG(image_resample, IREE_LLM_IMAGE_OPTION_RESAMPLE,
                        "Resize filter, as Pillow's: bilinear or bicubic.");
IREE_RUN_VLM_IMAGE_FLAG(image_pad, IREE_LLM_IMAGE_OPTION_PAD,
                        "Pads the resized image to --image_size, centered.");
IREE_RUN_VLM_IMAGE_FLAG(image_pad_color, IREE_LLM_IMAGE_OPTION_PAD_COLOR,
                        "R,G,B of the --image_pad border.");
IREE_RUN_VLM_IMAGE_FLAG(image_rescale_factor,
                        IREE_LLM_IMAGE_OPTION_RESCALE_FACTOR,
                        "Factor the 8-bit values are multiplied with, e.g. "
                        "0.00392156862745098 (1/255); 0 skips it.");
IREE_RUN_VLM_IMAGE_FLAG(image_mean, IREE_LLM_IMAGE_OPTION_MEAN,
                        "R,G,B mean to normalize with, (v - mean) / std; "
                        "empty skips normalization.");
IREE_RUN_VLM_IMAGE_FLAG(image_std, IREE_LLM_IMAGE_OPTION_STD,
                        "R,G,B standard deviation to normalize with.");
IREE_RUN_VLM_IMAGE_FLAG(image_layout, IREE_LLM_IMAGE_OPTION_LAYOUT,
                        "Layout of the pixel values: nchw ([1, 3, H, W]) or "
                        "patches (Qwen's flattened patches).");
IREE_RUN_VLM_IMAGE_FLAG(image_patch_size, IREE_LLM_IMAGE_OPTION_PATCH_SIZE,
                        "patches: the side of a patch.");
IREE_RUN_VLM_IMAGE_FLAG(image_temporal_patch_size,
                        IREE_LLM_IMAGE_OPTION_TEMPORAL_PATCH_SIZE,
                        "patches: frames per patch; an image is repeated.");
IREE_RUN_VLM_IMAGE_FLAG(image_merge_size, IREE_LLM_IMAGE_OPTION_MERGE_SIZE,
                        "patches: the side of a block of patches merged into "
                        "one embedding.");
IREE_RUN_VLM_IMAGE_FLAG(image_dtype, IREE_LLM_IMAGE_OPTION_DTYPE,
                        "Element type the vision function takes: f32, f16 "
                        "or bf16.");

//===----------------------------------------------------------------------===//
// Image settings
//===----------------------------------------------------------------------===//

// Everything a turn with an image needs, besides the cli.
typedef struct iree_run_vlm_t {
  iree_allocator_t host_allocator;
  iree_llm_image_options_t *image_options;
  // --image_prompt with its escapes resolved and {image_token} replaced by
  // the image token's text.
  char *image_text;
  int64_t image_token;
  iree_string_view_t image_token_source;
  iree_llm_vision_t *vision;
  iree_host_size_t prefill_image_function;
  // Images processed so far, for the output file names.
  iree_host_size_t image_index;
} iree_run_vlm_t;

// Resolves the \n, \t and \\ escapes of |value| into |builder|.
static iree_status_t iree_run_vlm_unescape(iree_string_view_t value,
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

// Builds vlm->image_text from --image_prompt and the image token's text.
// For example, '<|vision_start|>{image_token}<|vision_end|>' becomes
// "<|vision_start|><|image_pad|><|vision_end|>". The chat template inserts
// this text at {media} for every prompt with an image; the one image token is
// expanded to one per embedding later, after the vision function ran.
static iree_status_t iree_run_vlm_make_image_text(iree_run_vlm_t *vlm,
                                                  iree_string_view_t token) {
  iree_string_builder_t unescaped;
  iree_string_builder_initialize(vlm->host_allocator, &unescaped);
  iree_status_t status = iree_run_vlm_unescape(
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
  iree_string_builder_initialize(vlm->host_allocator, &result);
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(
        &result, iree_string_view_substr(text, 0, position));
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(&result, token);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(
        &result, iree_string_view_substr(text, position + marker.size,
                                         IREE_HOST_SIZE_MAX));
  }
  if (iree_status_is_ok(status)) {
    vlm->image_text = iree_string_builder_take_storage(&result);
    if (!vlm->image_text) {
      // An empty builder has no storage yet.
      status = iree_allocator_malloc(vlm->host_allocator, 1,
                                     (void **)&vlm->image_text);
      if (iree_status_is_ok(status))
        vlm->image_text[0] = '\0';
    }
  }
  iree_string_builder_deinitialize(&result);
  iree_string_builder_deinitialize(&unescaped);
  return status;
}

// Sets up |options| in layers, each over the one before: the built-in
// defaults, the image processor of --hf_dir, and the --image_* flags.
static iree_status_t
iree_run_vlm_load_image_options(iree_allocator_t host_allocator,
                                iree_llm_image_options_t *options,
                                int64_t *out_image_token) {
  iree_llm_image_options_initialize(options);
  *out_image_token = -1;
  const iree_string_view_t hf_dir = iree_llm_cli_hf_dir();
  if (!iree_string_view_is_empty(hf_dir)) {
    // With the resize and the layout from flags, the class defaults of an
    // unknown processor are not needed.
    const bool allow_unknown_processor =
        iree_run_vlm_image_flags[IREE_LLM_IMAGE_OPTION_RESIZE].is_set &&
        iree_run_vlm_image_flags[IREE_LLM_IMAGE_OPTION_LAYOUT].is_set;
    IREE_RETURN_IF_ERROR(iree_llm_hf_load_image_options(
                             hf_dir, allow_unknown_processor, host_allocator,
                             options, out_image_token),
                         "--hf_dir=%.*s", (int)hf_dir.size, hf_dir.data);
  }
  return iree_run_vlm_apply_image_flags(options);
}

// Sets up the image token and text of |vlm| from the flags and --hf_dir's
// |config_image_token|.
static iree_status_t
iree_run_vlm_resolve_image_token(iree_run_vlm_t *vlm,
                                 const iree_tokenizer_t *tokenizer,
                                 int64_t config_image_token) {
  if (FLAG_image_token[0] != '\0') {
    vlm->image_token = iree_llm_tokenizer_token_id(
        tokenizer, iree_make_cstring_view(FLAG_image_token));
    if (vlm->image_token < 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "--image_token='%s' is not a token of the "
                              "tokenizer",
                              FLAG_image_token);
    }
    vlm->image_token_source = IREE_SV("flag");
  } else if (config_image_token >= 0) {
    vlm->image_token = config_image_token;
    vlm->image_token_source = IREE_SV("config.json");
  } else {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing --image_token, or --hf_dir with a "
                            "config.json that has image_token_id");
  }
  // The token's text, to put into the prompt.
  const iree_string_view_t text =
      iree_llm_tokenizer_token_text(tokenizer, vlm->image_token);
  if (iree_string_view_is_empty(text)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "image token %" PRId64 " is not a token of the "
                            "tokenizer",
                            vlm->image_token);
  }
  return iree_run_vlm_make_image_text(vlm, text);
}

static void iree_run_vlm_print_config(const iree_run_vlm_t *vlm,
                                      const iree_llm_cli_t *cli) {
  fprintf(stderr, "# iree-run-vlm config\n");
  iree_llm_image_options_print(vlm->image_options, stderr);
  if (cli) {
    fprintf(stderr, "--image_token_id=%" PRId64 "  # %.*s\n", vlm->image_token,
            (int)vlm->image_token_source.size, vlm->image_token_source.data);
    fprintf(stderr, "# image text: ");
    for (const char *c = vlm->image_text; *c; ++c) {
      if (*c == '\n') {
        fputs("\\n", stderr);
      } else if (*c == '\t') {
        fputs("\\t", stderr);
      } else {
        fputc(*c, stderr);
      }
    }
    fputc('\n', stderr);
    fprintf(stderr, "--stop_token_id=");
    for (iree_host_size_t i = 0; i < cli->stop_token_count; ++i) {
      fprintf(stderr, "%s%" PRId64, i ? "," : "", cli->stop_tokens[i]);
    }
    fputc('\n', stderr);
  }
}

//===----------------------------------------------------------------------===//
// Output files
//===----------------------------------------------------------------------===//

static iree_hal_element_type_t
iree_run_vlm_element_type(iree_llm_image_dtype_t dtype) {
  switch (dtype) {
  case IREE_LLM_IMAGE_DTYPE_F16:
    return IREE_HAL_ELEMENT_TYPE_FLOAT_16;
  case IREE_LLM_IMAGE_DTYPE_BF16:
    return IREE_HAL_ELEMENT_TYPE_BFLOAT_16;
  default:
    return IREE_HAL_ELEMENT_TYPE_FLOAT_32;
  }
}

// Writes the dense host tensor |pixel_values| to |path| as a .npy file.
static iree_status_t
iree_run_vlm_write_npy(const char *path,
                       const iree_llm_pixel_values_t *pixel_values) {
  iree_allocator_t host_allocator = iree_allocator_system();
  const iree_byte_span_t data =
      iree_make_byte_span(pixel_values->data, pixel_values->byte_length);

  // Wraps the host data, without a copy, as IREE's numpy_io takes it. It is
  // only read on the host, so it need not have the heap buffer alignment.
  iree_hal_dim_t shape[IREE_ARRAYSIZE(pixel_values->shape)];
  for (iree_host_size_t i = 0; i < pixel_values->rank; ++i)
    shape[i] = (iree_hal_dim_t)pixel_values->shape[i];
  iree_hal_buffer_t *buffer = NULL;
  iree_status_t status = iree_hal_heap_buffer_wrap(
      iree_hal_buffer_placement_undefined(), IREE_HAL_MEMORY_TYPE_HOST_LOCAL,
      IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_UNALIGNED,
      IREE_HAL_BUFFER_USAGE_MAPPING, data.data_length, data,
      iree_hal_buffer_release_callback_null(), host_allocator, &buffer);
  iree_hal_buffer_view_t *buffer_view = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_hal_buffer_view_create(
        buffer, pixel_values->rank, shape,
        iree_run_vlm_element_type(pixel_values->dtype),
        IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, host_allocator, &buffer_view);
  }
  iree_io_stream_t *stream = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_status_annotate_f(
        iree_io_stdio_stream_open(
            IREE_IO_STDIO_STREAM_MODE_WRITE | IREE_IO_STDIO_STREAM_MODE_DISCARD,
            iree_make_cstring_view(path), host_allocator, &stream),
        "opening '%s'", path);
  }
  if (iree_status_is_ok(status)) {
    status = iree_status_annotate_f(
        iree_numpy_npy_save_ndarray(stream, IREE_NUMPY_NPY_SAVE_OPTION_DEFAULT,
                                    buffer_view, host_allocator),
        "writing '%s'", path);
  }
  iree_io_stream_release(stream);
  iree_hal_buffer_view_release(buffer_view);
  iree_hal_buffer_release(buffer);
  return status;
}

// Copies the vision function's |results| to the host and writes them to
// --vision_output_prefix files. A shallow clone is copied, so |results| keep
// their device buffers for prefill.
static iree_status_t iree_run_vlm_write_vision_outputs(
    iree_hal_device_t *device, iree_vm_list_t *results,
    iree_host_size_t image_index, iree_allocator_t host_allocator) {
  iree_vm_list_t *copy = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_list_clone(results, host_allocator, &copy));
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
      IREE_SV("copying the vision function's results to the host"));
  const iree_host_size_t count = iree_vm_list_size(copy);
  char *specs_storage = NULL;
  iree_string_view_t *specs = NULL;
  const iree_host_size_t spec_capacity = 1024;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(host_allocator,
                                   count * (sizeof(*specs) + spec_capacity),
                                   (void **)&specs);
    specs_storage = (char *)(specs + count);
  }
  for (iree_host_size_t i = 0; iree_status_is_ok(status) && i < count; ++i) {
    char *spec = specs_storage + i * spec_capacity;
    const int length =
        snprintf(spec, spec_capacity, "@%s%zu_%zu.npy",
                 FLAG_vision_output_prefix, image_index, (size_t)i);
    if (length < 0 || (iree_host_size_t)length >= spec_capacity) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "--vision_output_prefix is too long");
    }
    specs[i] = iree_make_cstring_view(spec);
  }
  if (iree_status_is_ok(status)) {
    const iree_string_view_list_t list = {count, specs};
    status = iree_status_annotate(
        iree_tooling_write_variants(copy, list, /*max_element_count=*/0,
                                    /*default_stream=*/NULL, host_allocator),
        IREE_SV("writing --vision_output_prefix files"));
  }
  iree_allocator_free(host_allocator, specs);
  iree_vm_list_release(copy);
  return status;
}

// Writes |pixel_values| of image |image_index| to --pixel_values_output_prefix,
// if set.
static iree_status_t
iree_run_vlm_write_pixel_values(const iree_llm_pixel_values_t *pixel_values,
                                iree_host_size_t image_index) {
  if (FLAG_pixel_values_output_prefix[0] == '\0')
    return iree_ok_status();
  char path[1024];
  const int length = snprintf(path, sizeof(path), "%s%zu.npy",
                              FLAG_pixel_values_output_prefix, image_index);
  if (length < 0 || (iree_host_size_t)length >= sizeof(path)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--pixel_values_output_prefix is too long");
  }
  return iree_run_vlm_write_npy(path, pixel_values);
}

//===----------------------------------------------------------------------===//
// Preprocessing
//===----------------------------------------------------------------------===//

// Decodes and preprocesses the image at |path| into |out_pixel_values|.
static iree_status_t
iree_run_vlm_preprocess(const iree_run_vlm_t *vlm, iree_string_view_t path,
                        iree_llm_pixel_values_t *out_pixel_values) {
  iree_llm_image_t image;
  memset(&image, 0, sizeof(image));
  IREE_RETURN_IF_ERROR(
      iree_llm_image_load_file(path, vlm->host_allocator, &image));
  iree_status_t status = iree_llm_image_preprocess(
      &image, vlm->image_options, vlm->host_allocator, out_pixel_values);
  iree_llm_image_deinitialize(&image, vlm->host_allocator);
  return status;
}

//===----------------------------------------------------------------------===//
// Turns
//===----------------------------------------------------------------------===//

// Builds a turn: with an image, preprocesses it, runs the vision function and
// expands the image token in the prompt; without one, a text turn.
static iree_status_t iree_run_vlm_build_turn(void *user_data,
                                             iree_llm_cli_t *cli,
                                             iree_string_view_t text,
                                             iree_host_size_t index,
                                             iree_string_view_t attachment,
                                             iree_llm_cli_turn_t *out_turn) {
  iree_run_vlm_t *vlm = (iree_run_vlm_t *)user_data;
  if (iree_string_view_is_empty(attachment)) {
    return iree_llm_cli_build_text_turn(cli, text, index, out_turn);
  }
  iree_allocator_t host_allocator = vlm->host_allocator;
  const iree_host_size_t image_index = vlm->image_index++;

  // Preprocessing.
  iree_time_t start = iree_time_now();
  iree_llm_pixel_values_t pixel_values;
  memset(&pixel_values, 0, sizeof(pixel_values));
  IREE_RETURN_IF_ERROR(iree_run_vlm_preprocess(vlm, attachment, &pixel_values),
                       "image '%.*s'", (int)attachment.size, attachment.data);
  out_turn->timings[out_turn->timing_count].name = "preprocess";
  out_turn->timings[out_turn->timing_count++].duration =
      iree_time_now() - start;
  iree_status_t status =
      iree_run_vlm_write_pixel_values(&pixel_values, image_index);

  // Vision.
  iree_hal_dim_t shape[4];
  for (iree_host_size_t i = 0; i < pixel_values.rank; ++i) {
    shape[i] = (iree_hal_dim_t)pixel_values.shape[i];
  }
  iree_vm_list_t *results = NULL;
  iree_host_size_t token_count = 0;
  iree_duration_t vision_duration = 0;
  if (iree_status_is_ok(status)) {
    status = iree_status_annotate_f(
        iree_llm_vision_encode(
            vlm->vision, iree_run_vlm_element_type(pixel_values.dtype),
            pixel_values.rank, shape, pixel_values.data,
            pixel_values.byte_length, &results, &token_count, &vision_duration),
        "running --vision_function=%s on '%.*s'", FLAG_vision_function,
        (int)attachment.size, attachment.data);
  }
  iree_llm_pixel_values_deinitialize(&pixel_values, host_allocator);
  if (iree_status_is_ok(status)) {
    out_turn->timings[out_turn->timing_count].name = "vision";
    out_turn->timings[out_turn->timing_count++].duration = vision_duration;
  }
  if (iree_status_is_ok(status) && FLAG_image_token_count != 0 &&
      token_count != (iree_host_size_t)FLAG_image_token_count) {
    status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "--vision_function returned %zu embeddings, "
                              "not --image_token_count=%" PRId64,
                              token_count, FLAG_image_token_count);
  }
  if (iree_status_is_ok(status) && FLAG_vision_output_prefix[0] != '\0') {
    status = iree_run_vlm_write_vision_outputs(cli->lead_device, results,
                                               image_index, host_allocator);
  }

  // The prompt, with the image token repeated once per embedding.
  int64_t *tokens = NULL;
  iree_host_size_t count = 0;
  start = iree_time_now();
  if (iree_status_is_ok(status)) {
    status = iree_llm_cli_encode_prompt(cli, text, index,
                                        iree_make_cstring_view(vlm->image_text),
                                        &tokens, &count);
  }
  if (iree_status_is_ok(status)) {
    status = iree_llm_media_expand(tokens, count, vlm->image_token, token_count,
                                   host_allocator, &out_turn->tokens,
                                   &out_turn->token_count);
  }
  iree_allocator_free(host_allocator, tokens);
  out_turn->tokenize_duration = iree_time_now() - start;

  if (iree_status_is_ok(status)) {
    out_turn->prefill_function = vlm->prefill_image_function;
    out_turn->prefill_inputs = results;
  } else {
    iree_vm_list_release(results);
  }
  return status;
}

//===----------------------------------------------------------------------===//
// Main
//===----------------------------------------------------------------------===//

// --preprocess_only: preprocesses every --image without a module.
static iree_status_t iree_run_vlm_preprocess_only(iree_run_vlm_t *vlm) {
  if (FLAG_print_config)
    iree_run_vlm_print_config(vlm, /*cli=*/NULL);
  if (iree_run_vlm_images.count == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--preprocess_only needs an --image");
  }
  for (iree_host_size_t i = 0; i < iree_run_vlm_images.count; ++i) {
    const iree_string_view_t path = iree_run_vlm_images.paths[i];
    iree_llm_pixel_values_t pixel_values;
    memset(&pixel_values, 0, sizeof(pixel_values));
    IREE_RETURN_IF_ERROR(iree_run_vlm_preprocess(vlm, path, &pixel_values),
                         "image '%.*s'", (int)path.size, path.data);
    fprintf(stderr, "image %zu: '%.*s' -> %zux%zu, pixel values [", i,
            (int)path.size, path.data, pixel_values.width, pixel_values.height);
    for (iree_host_size_t j = 0; j < pixel_values.rank; ++j) {
      fprintf(stderr, "%s%zu", j ? ", " : "", pixel_values.shape[j]);
    }
    fprintf(stderr, "]\n");
    iree_status_t status = iree_run_vlm_write_pixel_values(&pixel_values, i);
    iree_llm_pixel_values_deinitialize(&pixel_values, vlm->host_allocator);
    IREE_RETURN_IF_ERROR(status);
  }
  return iree_ok_status();
}

int main(int argc, char **argv) {
  IREE_TRACE_APP_ENTER();
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_flags_set_usage(
      "iree-run-vlm",
      "Runs a compiled VLM, exported as a vision function, `prefill`,\n"
      "`prefill_image` and `decode` with the KV cache in module state, in a\n"
      "greedy generation loop, as iree-run-llm does. --image attaches an\n"
      "image file to the next prompt: it is preprocessed on the host, as\n"
      "--hf_dir's HuggingFace image processor does unless --image_* flags\n"
      "say otherwise, and the vision function runs on it before prefill.\n"
      "\n"
      "Usage:\n"
      "  iree-run-vlm --device=hexagon --module=model.vmfb \\\n"
      "      --hf_dir=hf --chat_template=chat_template.txt \\\n"
      "      --image_prompt='<|vision_start|>{image_token}<|vision_end|>' \\\n"
      "      --image=photo.png --prompt=\"Describe this image.\" \\\n"
      "      --prompt=\"What color is it?\"\n"
      "\n"
      "vlm_config.py (integration_tests/tools) writes the --hf_dir, the\n"
      "chat template and a --flagfile for a model. --print_config shows the\n"
      "effective preprocessing; --preprocess_only only writes the pixel\n"
      "values.\n");
  iree_flags_parse_checked(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc, &argv);

  iree_allocator_t host_allocator = iree_allocator_system();
  iree_run_vlm_t vlm;
  memset(&vlm, 0, sizeof(vlm));
  vlm.host_allocator = host_allocator;
  iree_llm_image_options_t image_options;
  vlm.image_options = &image_options;
  int64_t config_image_token = -1;
  iree_status_t status = iree_run_vlm_load_image_options(
      host_allocator, vlm.image_options, &config_image_token);

  iree_llm_cli_t cli;
  memset(&cli, 0, sizeof(cli));
  if (iree_status_is_ok(status) && FLAG_preprocess_only) {
    status = iree_run_vlm_preprocess_only(&vlm);
  } else if (iree_status_is_ok(status)) {
    status = iree_llm_cli_initialize("iree-run-vlm", host_allocator, &cli);
    if (iree_status_is_ok(status)) {
      status = iree_run_vlm_resolve_image_token(&vlm, cli.tokenizer,
                                                config_image_token);
    }
    if (iree_status_is_ok(status) && FLAG_print_config) {
      iree_run_vlm_print_config(&vlm, &cli);
    }
    if (iree_status_is_ok(status)) {
      status = iree_status_annotate_f(
          iree_llm_vision_create(cli.context, cli.lead_device, cli.main_module,
                                 iree_make_cstring_view(FLAG_vision_function),
                                 host_allocator, &vlm.vision),
          "--vision_function=%s", FLAG_vision_function);
    }
    if (iree_status_is_ok(status)) {
      status = iree_status_annotate_f(
          iree_llm_model_add_prefill_function(
              cli.model, iree_make_cstring_view(FLAG_prefill_image_function),
              &vlm.prefill_image_function),
          "--prefill_image_function=%s", FLAG_prefill_image_function);
    }
    if (iree_status_is_ok(status)) {
      const iree_llm_cli_turn_builder_t builder = {
          .fn = iree_run_vlm_build_turn,
          .user_data = &vlm,
          .attach_command = "/image",
      };
      status = iree_llm_cli_run(&cli, builder);
    }
    iree_llm_vision_free(vlm.vision);
    iree_llm_cli_deinitialize(&cli);
  }
  iree_allocator_free(host_allocator, vlm.image_text);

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
