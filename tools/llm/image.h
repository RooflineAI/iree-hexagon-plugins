// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Image preprocessing for VLMs, on the host: decodes an image file and turns
// it into the pixel values a vision encoder takes, as HuggingFace's image
// processors (their PIL backend) do:
//
//   decode -> RGB (alpha dropped, gray replicated, as PIL's convert("RGB"))
//   -> resize (uint8, Pillow's resampling, see iree_llm_image_resize)
//   -> pad (uint8, centered)
//   -> rescale and normalize (f32, as HF: (float)((double)x * factor), then
//      (v - mean) / std)
//   -> layout (NCHW, or Qwen2-VL's flattened patches) and element type.
//
// How each step goes is set by iree_llm_image_options_t: from a model's HF
// preprocessor config (llm/hf_config.h) and flags. Reads no flags itself.
//
// PNG and BMP decode exactly as PIL does; JPEG may differ by a few levels, as
// stb_image's decoder is not libjpeg's.

#ifndef IREE_HEXAGON_PLUGINS_TOOLS_LLM_IMAGE_H_
#define IREE_HEXAGON_PLUGINS_TOOLS_LLM_IMAGE_H_

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

//===----------------------------------------------------------------------===//
// Images
//===----------------------------------------------------------------------===//

// An 8-bit RGB image: HWC, rows top-down.
typedef struct iree_llm_image_t {
  iree_host_size_t width;
  iree_host_size_t height;
  uint8_t *pixels;
} iree_llm_image_t;

// Decodes the PNG, JPEG or BMP |data| into |out_image|, which the caller frees
// with iree_llm_image_deinitialize.
iree_status_t iree_llm_image_decode(iree_const_byte_span_t data,
                                    iree_allocator_t allocator,
                                    iree_llm_image_t *out_image);

// iree_llm_image_decode of the file |path|.
iree_status_t iree_llm_image_load_file(iree_string_view_t path,
                                       iree_allocator_t allocator,
                                       iree_llm_image_t *out_image);

void iree_llm_image_deinitialize(iree_llm_image_t *image,
                                 iree_allocator_t allocator);

typedef enum iree_llm_image_resample_e {
  IREE_LLM_IMAGE_RESAMPLE_BILINEAR = 0,
  IREE_LLM_IMAGE_RESAMPLE_BICUBIC,
} iree_llm_image_resample_t;

// Resizes |image| to |width| x |height| into |out_image| as Pillow's
// Image.resize does: separable (horizontal pass, then vertical), with the
// filter widened by the scale when downscaling, 22-bit fixed-point weights and
// uint8 rounding after each pass; a pass whose size does not change is
// skipped. The caller frees |out_image|.
iree_status_t iree_llm_image_resize(const iree_llm_image_t *image,
                                    iree_host_size_t width,
                                    iree_host_size_t height,
                                    iree_llm_image_resample_t resample,
                                    iree_allocator_t allocator,
                                    iree_llm_image_t *out_image);

// Pads |image| to |width| x |height| with |color|, centered (offsets
// rounded down), into |out_image|. Fails if |image| is larger.
iree_status_t
iree_llm_image_pad(const iree_llm_image_t *image, iree_host_size_t width,
                   iree_host_size_t height, const uint8_t color[3],
                   iree_allocator_t allocator, iree_llm_image_t *out_image);

//===----------------------------------------------------------------------===//
// Options
//===----------------------------------------------------------------------===//

// How the image is resized before padding.
typedef enum iree_llm_image_resize_mode_e {
  // As it is.
  IREE_LLM_IMAGE_RESIZE_NONE = 0,
  // To size, ignoring the aspect ratio (e.g. Gemma 3).
  IREE_LLM_IMAGE_RESIZE_STRETCH,
  // Keeping the aspect ratio, as large as fits in size; with pad, padded to
  // it (e.g. a fixed-size Qwen export).
  IREE_LLM_IMAGE_RESIZE_FIT,
  // Qwen2-VL's smart_resize: about the image's own size, each side a
  // multiple of size_multiple, min_pixels to max_pixels in all.
  IREE_LLM_IMAGE_RESIZE_SMART,
} iree_llm_image_resize_mode_t;

// How the pixel values are laid out.
typedef enum iree_llm_image_layout_e {
  // [1, 3, height, width].
  IREE_LLM_IMAGE_LAYOUT_NCHW = 0,
  // Qwen2-VL's flattened patches: [grid_h * grid_w, 3 * temporal_patch_size *
  // patch_size^2], rows ordered by merge_size x merge_size blocks.
  IREE_LLM_IMAGE_LAYOUT_PATCHES,
} iree_llm_image_layout_t;

typedef enum iree_llm_image_dtype_e {
  IREE_LLM_IMAGE_DTYPE_F32 = 0,
  IREE_LLM_IMAGE_DTYPE_F16,
  IREE_LLM_IMAGE_DTYPE_BF16,
} iree_llm_image_dtype_t;

// The options, to say where each value came from.
typedef enum iree_llm_image_option_e {
  IREE_LLM_IMAGE_OPTION_RESIZE = 0,
  IREE_LLM_IMAGE_OPTION_SIZE,
  IREE_LLM_IMAGE_OPTION_MIN_PIXELS,
  IREE_LLM_IMAGE_OPTION_MAX_PIXELS,
  IREE_LLM_IMAGE_OPTION_SIZE_MULTIPLE,
  IREE_LLM_IMAGE_OPTION_RESAMPLE,
  IREE_LLM_IMAGE_OPTION_PAD,
  IREE_LLM_IMAGE_OPTION_PAD_COLOR,
  IREE_LLM_IMAGE_OPTION_RESCALE_FACTOR,
  IREE_LLM_IMAGE_OPTION_MEAN,
  IREE_LLM_IMAGE_OPTION_STD,
  IREE_LLM_IMAGE_OPTION_LAYOUT,
  IREE_LLM_IMAGE_OPTION_PATCH_SIZE,
  IREE_LLM_IMAGE_OPTION_TEMPORAL_PATCH_SIZE,
  IREE_LLM_IMAGE_OPTION_MERGE_SIZE,
  IREE_LLM_IMAGE_OPTION_DTYPE,
  IREE_LLM_IMAGE_OPTION_COUNT,
} iree_llm_image_option_t;

// Where an option's value came from. The sources are applied in this order,
// each overwriting the values the one before set.
typedef enum iree_llm_option_source_kind_e {
  // The built-in default.
  IREE_LLM_OPTION_SOURCE_DEFAULT = 0,
  // The default of the HF image processor class the config names.
  IREE_LLM_OPTION_SOURCE_PROCESSOR,
  // A key of the HF config.
  IREE_LLM_OPTION_SOURCE_JSON,
  // A flag.
  IREE_LLM_OPTION_SOURCE_FLAG,
} iree_llm_option_source_kind_t;

typedef struct iree_llm_option_source_t {
  iree_llm_option_source_kind_t kind;
  // The processor class, or the JSON file; static storage. NULL for a default
  // or a flag.
  const char *detail;
  // The JSON key, e.g. "size.height"; static storage. NULL if not from JSON.
  const char *key;
} iree_llm_option_source_t;

typedef struct iree_llm_image_options_t {
  iree_llm_image_resize_mode_t resize;
  // The target of stretch and fit, and the canvas of pad.
  iree_host_size_t width;
  iree_host_size_t height;
  // Smart: the bounds of width * height, and the multiple each side is.
  iree_host_size_t min_pixels;
  iree_host_size_t max_pixels;
  // 0: patch_size * merge_size.
  iree_host_size_t size_multiple;
  iree_llm_image_resample_t resample;
  bool pad;
  uint8_t pad_color[3];
  // Multiplies the uint8 values; 0 skips it.
  double rescale_factor;
  // (v - mean) / std per channel, if normalize.
  bool normalize;
  float mean[3];
  float std[3];
  iree_llm_image_layout_t layout;
  iree_host_size_t patch_size;
  iree_host_size_t temporal_patch_size;
  iree_host_size_t merge_size;
  iree_llm_image_dtype_t dtype;
  iree_llm_option_source_t sources[IREE_LLM_IMAGE_OPTION_COUNT];
} iree_llm_image_options_t;

// Sets |out_options| to the built-in defaults: no resize, no pad, rescale by
// 1/255, no normalization, NCHW, f32; Qwen2-VL's 14/2/2 patches.
void iree_llm_image_options_initialize(iree_llm_image_options_t *out_options);

// Returns the option's flag name without "--image_", e.g. "resize" for
// --image_resize.
const char *iree_llm_image_option_name(iree_llm_image_option_t option);

// Parses |value| as the flag of |option| (e.g. "fit" for --image_resize) into
// |options|, from a flag.
iree_status_t iree_llm_image_options_parse(iree_llm_image_options_t *options,
                                           iree_llm_image_option_t option,
                                           iree_string_view_t value);

// Prints every option as a flag, with where its value came from, e.g.
//   --image_resize=fit  # flag
//   --image_resample=bicubic  # Qwen2VLImageProcessor default
//   --image_size=896x896  # preprocessor_config.json: size
void iree_llm_image_options_print(const iree_llm_image_options_t *options,
                                  FILE *file);

//===----------------------------------------------------------------------===//
// Preprocessing
//===----------------------------------------------------------------------===//

// The pixel values of one image: a dense row-major tensor.
typedef struct iree_llm_pixel_values_t {
  iree_llm_image_dtype_t dtype;
  iree_host_size_t rank;
  iree_host_size_t shape[4];
  // Allocated with the allocator given to iree_llm_image_preprocess.
  void *data;
  iree_host_size_t byte_length;
  // The image's size after resize and pad.
  iree_host_size_t width;
  iree_host_size_t height;
} iree_llm_pixel_values_t;

// Turns |image| into |out_pixel_values| as |options| say; the caller frees
// them with iree_llm_pixel_values_deinitialize.
iree_status_t iree_llm_image_preprocess(
    const iree_llm_image_t *image, const iree_llm_image_options_t *options,
    iree_allocator_t allocator, iree_llm_pixel_values_t *out_pixel_values);

void iree_llm_pixel_values_deinitialize(iree_llm_pixel_values_t *pixel_values,
                                        iree_allocator_t allocator);

#ifdef __cplusplus
} // extern "C"
#endif // __cplusplus

#endif // IREE_HEXAGON_PLUGINS_TOOLS_LLM_IMAGE_H_
