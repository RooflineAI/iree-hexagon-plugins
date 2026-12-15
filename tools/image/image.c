// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "image/image.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "iree/base/internal/math.h"
#include "iree/io/file_contents.h"
#include "stb_image.h"

//===----------------------------------------------------------------------===//
// Basic handling (alloc, free, decode and file IO)
//===----------------------------------------------------------------------===//

static iree_status_t iree_llm_image_allocate(iree_host_size_t width,
                                             iree_host_size_t height,
                                             iree_allocator_t allocator,
                                             iree_llm_image_t *out_image) {
  memset(out_image, 0, sizeof(*out_image));
  iree_host_size_t byte_length = 0;
  if (!iree_host_size_checked_mul(width, height, &byte_length) ||
      !iree_host_size_checked_mul(byte_length, 3, &byte_length)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "a %zux%zu image is too large", width, height);
  }
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      allocator, iree_max(byte_length, 1), (void **)&out_image->pixels));
  out_image->width = width;
  out_image->height = height;
  return iree_ok_status();
}

void iree_llm_image_deinitialize(iree_llm_image_t *image,
                                 iree_allocator_t allocator) {
  iree_allocator_free(allocator, image->pixels);
  memset(image, 0, sizeof(*image));
}

static iree_status_t iree_llm_image_copy(const iree_llm_image_t *image,
                                         iree_allocator_t allocator,
                                         iree_llm_image_t *out_image) {
  IREE_RETURN_IF_ERROR(iree_llm_image_allocate(image->width, image->height,
                                               allocator, out_image));
  memcpy(out_image->pixels, image->pixels, image->width * image->height * 3);
  return iree_ok_status();
}

iree_status_t iree_llm_image_decode(iree_const_byte_span_t data,
                                    iree_allocator_t allocator,
                                    iree_llm_image_t *out_image) {
  memset(out_image, 0, sizeof(*out_image));
  if (data.data_length > INT32_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "the image file is too large");
  }
  int width = 0, height = 0, channels = 0;
  // 3 channels: stb drops alpha and replicates gray, as PIL's convert("RGB").
  stbi_uc *pixels = stbi_load_from_memory(data.data, (int)data.data_length,
                                          &width, &height, &channels,
                                          /*req_comp=*/3);
  if (!pixels) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "decoding the image failed: %s; PNG, JPEG and "
                            "BMP are supported",
                            stbi_failure_reason());
  }
  iree_status_t status =
      iree_llm_image_allocate(width, height, allocator, out_image);
  if (iree_status_is_ok(status)) {
    memcpy(out_image->pixels, pixels, (iree_host_size_t)width * height * 3);
  }
  stbi_image_free(pixels);
  return status;
}

iree_status_t iree_llm_image_load_file(iree_string_view_t path,
                                       iree_allocator_t allocator,
                                       iree_llm_image_t *out_image) {
  memset(out_image, 0, sizeof(*out_image));
  iree_io_file_contents_t *contents = NULL;
  IREE_RETURN_IF_ERROR(iree_io_file_contents_read(path, allocator, &contents),
                       "reading '%.*s'", (int)path.size, path.data);
  iree_status_t status = iree_status_annotate_f(
      iree_llm_image_decode(contents->const_buffer, allocator, out_image),
      "in '%.*s'", (int)path.size, path.data);
  iree_io_file_contents_free(contents);
  return status;
}

//===----------------------------------------------------------------------===//
// Resizing, as Pillow's ImagingResample on 8-bit images
//===----------------------------------------------------------------------===//

// A port of Pillow's resize, not a call into an image library, so that the
// pixel values match Pillow's exactly: HF's PIL image processors and the
// integration tests' references resize with Pillow. Libraries may compute
// differently. stb_image_resize2 (in third-party/stb) gives different values
// for 10-22% of the pixels, by up to 14 of 255 when upscaling, and stb has
// deprecated it. integration_tests/tools/test_vlm_preprocessing.py checks the
// match.

// Fractional bits of the fixed-point weights.
#define IREE_LLM_RESAMPLE_PRECISION_BITS (32 - 8 - 2)

static double iree_llm_bilinear_filter(double x) {
  if (x < 0.0)
    x = -x;
  if (x < 1.0)
    return 1.0 - x;
  return 0.0;
}

static double iree_llm_bicubic_filter(double x) {
  const double a = -0.5;
  if (x < 0.0)
    x = -x;
  if (x < 1.0)
    return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
  if (x < 2.0)
    return (((x - 5) * x + 8) * x - 4) * a;
  return 0.0;
}

// The weights of one pass: for each output position, the first input
// position and the count it reads, and ksize fixed-point weights.
typedef struct iree_llm_resample_coeffs_t {
  iree_host_size_t ksize;
  int32_t *bounds;  // [out_size * 2]: first, count
  int32_t *weights; // [out_size * ksize]
} iree_llm_resample_coeffs_t;

static void
iree_llm_resample_coeffs_deinitialize(iree_llm_resample_coeffs_t *coeffs,
                                      iree_allocator_t allocator) {
  iree_allocator_free(allocator, coeffs->bounds);
  iree_allocator_free(allocator, coeffs->weights);
}

// Pillow's precompute_coeffs and normalize_coeffs_8bpc, for in_size inputs
// to out_size outputs.
static iree_status_t
iree_llm_resample_coeffs(iree_host_size_t in_size, iree_host_size_t out_size,
                         iree_llm_image_resample_t resample,
                         iree_allocator_t allocator,
                         iree_llm_resample_coeffs_t *out_coeffs) {
  memset(out_coeffs, 0, sizeof(*out_coeffs));
  double (*filter)(double) = resample == IREE_LLM_IMAGE_RESAMPLE_BICUBIC
                                 ? iree_llm_bicubic_filter
                                 : iree_llm_bilinear_filter;
  const double filter_support =
      resample == IREE_LLM_IMAGE_RESAMPLE_BICUBIC ? 2.0 : 1.0;
  const double scale = (double)in_size / (double)out_size;
  const double filterscale = scale < 1.0 ? 1.0 : scale;
  const double support = filter_support * filterscale;
  const iree_host_size_t ksize = (iree_host_size_t)ceil(support) * 2 + 1;
  out_coeffs->ksize = ksize;
  double *kk = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      allocator, out_size * ksize, sizeof(double), (void **)&kk));
  iree_status_t status = iree_allocator_malloc_array(
      allocator, out_size * 2, sizeof(int32_t), (void **)&out_coeffs->bounds);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(allocator, out_size * ksize,
                                         sizeof(int32_t),
                                         (void **)&out_coeffs->weights);
  }
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(allocator, kk);
    iree_llm_resample_coeffs_deinitialize(out_coeffs, allocator);
    return status;
  }
  for (iree_host_size_t xx = 0; xx < out_size; ++xx) {
    const double center = (xx + 0.5) * scale;
    const double ss = 1.0 / filterscale;
    int xmin = (int)(center - support + 0.5);
    if (xmin < 0)
      xmin = 0;
    int xmax = (int)(center + support + 0.5);
    if (xmax > (int)in_size)
      xmax = (int)in_size;
    xmax -= xmin;
    double *k = &kk[xx * ksize];
    double ww = 0.0;
    int x = 0;
    for (; x < xmax; ++x) {
      const double w = filter((x + xmin - center + 0.5) * ss);
      k[x] = w;
      ww += w;
    }
    for (x = 0; x < xmax; ++x) {
      if (ww != 0.0)
        k[x] /= ww;
    }
    for (; x < (int)ksize; ++x)
      k[x] = 0;
    out_coeffs->bounds[xx * 2 + 0] = xmin;
    out_coeffs->bounds[xx * 2 + 1] = xmax;
  }
  for (iree_host_size_t i = 0; i < out_size * ksize; ++i) {
    const double w = kk[i] * (1 << IREE_LLM_RESAMPLE_PRECISION_BITS);
    out_coeffs->weights[i] = (int32_t)(kk[i] < 0 ? -0.5 + w : 0.5 + w);
  }
  iree_allocator_free(allocator, kk);
  return iree_ok_status();
}

// Pillow's clip8: the fixed-point sum to uint8.
static inline uint8_t iree_llm_resample_clip8(int32_t value) {
  value >>= IREE_LLM_RESAMPLE_PRECISION_BITS;
  return value < 0 ? 0 : value > 255 ? 255 : (uint8_t)value;
}

// Resamples the rows of |in| into |out|, which has the same height.
static void iree_llm_resample_horizontal(const iree_llm_image_t *in,
                                         const iree_llm_resample_coeffs_t *c,
                                         iree_llm_image_t *out) {
  for (iree_host_size_t y = 0; y < out->height; ++y) {
    const uint8_t *row = in->pixels + y * in->width * 3;
    uint8_t *out_row = out->pixels + y * out->width * 3;
    for (iree_host_size_t x = 0; x < out->width; ++x) {
      const int32_t xmin = c->bounds[x * 2 + 0];
      const int32_t xmax = c->bounds[x * 2 + 1];
      const int32_t *k = &c->weights[x * c->ksize];
      for (int channel = 0; channel < 3; ++channel) {
        int32_t sum = 1 << (IREE_LLM_RESAMPLE_PRECISION_BITS - 1);
        for (int32_t i = 0; i < xmax; ++i)
          sum += row[(xmin + i) * 3 + channel] * k[i];
        out_row[x * 3 + channel] = iree_llm_resample_clip8(sum);
      }
    }
  }
}

// Resamples the columns of |in| into |out|, which has the same width.
static void iree_llm_resample_vertical(const iree_llm_image_t *in,
                                       const iree_llm_resample_coeffs_t *c,
                                       iree_llm_image_t *out) {
  const iree_host_size_t stride = in->width * 3;
  for (iree_host_size_t y = 0; y < out->height; ++y) {
    const int32_t ymin = c->bounds[y * 2 + 0];
    const int32_t ymax = c->bounds[y * 2 + 1];
    const int32_t *k = &c->weights[y * c->ksize];
    uint8_t *out_row = out->pixels + y * stride;
    for (iree_host_size_t i = 0; i < stride; ++i) {
      int32_t sum = 1 << (IREE_LLM_RESAMPLE_PRECISION_BITS - 1);
      for (int32_t j = 0; j < ymax; ++j)
        sum += in->pixels[(ymin + j) * stride + i] * k[j];
      out_row[i] = iree_llm_resample_clip8(sum);
    }
  }
}

// One pass along |horizontal| to |out_size|, into |out_image|.
static iree_status_t iree_llm_image_resample_pass(
    const iree_llm_image_t *image, bool horizontal, iree_host_size_t out_size,
    iree_llm_image_resample_t resample, iree_allocator_t allocator,
    iree_llm_image_t *out_image) {
  iree_llm_resample_coeffs_t coeffs;
  IREE_RETURN_IF_ERROR(
      iree_llm_resample_coeffs(horizontal ? image->width : image->height,
                               out_size, resample, allocator, &coeffs));
  iree_status_t status = iree_llm_image_allocate(
      horizontal ? out_size : image->width,
      horizontal ? image->height : out_size, allocator, out_image);
  if (iree_status_is_ok(status)) {
    if (horizontal) {
      iree_llm_resample_horizontal(image, &coeffs, out_image);
    } else {
      iree_llm_resample_vertical(image, &coeffs, out_image);
    }
  }
  iree_llm_resample_coeffs_deinitialize(&coeffs, allocator);
  return status;
}

iree_status_t iree_llm_image_resize(const iree_llm_image_t *image,
                                    iree_host_size_t width,
                                    iree_host_size_t height,
                                    iree_llm_image_resample_t resample,
                                    iree_allocator_t allocator,
                                    iree_llm_image_t *out_image) {
  memset(out_image, 0, sizeof(*out_image));
  if (width == 0 || height == 0 || image->width == 0 || image->height == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "cannot resize %zux%zu to %zux%zu", image->width,
                            image->height, width, height);
  }
  const bool horizontal = width != image->width;
  const bool vertical = height != image->height;
  if (!horizontal && !vertical)
    return iree_llm_image_copy(image, allocator, out_image);
  if (!vertical) {
    return iree_llm_image_resample_pass(image, /*horizontal=*/true, width,
                                        resample, allocator, out_image);
  }
  if (!horizontal) {
    return iree_llm_image_resample_pass(image, /*horizontal=*/false, height,
                                        resample, allocator, out_image);
  }
  iree_llm_image_t temp;
  IREE_RETURN_IF_ERROR(iree_llm_image_resample_pass(
      image, /*horizontal=*/true, width, resample, allocator, &temp));
  iree_status_t status = iree_llm_image_resample_pass(
      &temp, /*horizontal=*/false, height, resample, allocator, out_image);
  iree_llm_image_deinitialize(&temp, allocator);
  return status;
}

// pad with constant |color|
iree_status_t
iree_llm_image_pad(const iree_llm_image_t *image, iree_host_size_t width,
                   iree_host_size_t height, const uint8_t color[3],
                   iree_allocator_t allocator, iree_llm_image_t *out_image) {
  memset(out_image, 0, sizeof(*out_image));
  if (image->width > width || image->height > height) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "cannot pad a %zux%zu image to %zux%zu",
                            image->width, image->height, width, height);
  }
  IREE_RETURN_IF_ERROR(
      iree_llm_image_allocate(width, height, allocator, out_image));
  for (iree_host_size_t i = 0; i < width * height; ++i)
    memcpy(out_image->pixels + i * 3, color, 3);
  const iree_host_size_t x0 = (width - image->width) / 2;
  const iree_host_size_t y0 = (height - image->height) / 2;
  for (iree_host_size_t y = 0; y < image->height; ++y) {
    memcpy(out_image->pixels + ((y0 + y) * width + x0) * 3,
           image->pixels + y * image->width * 3, image->width * 3);
  }
  return iree_ok_status();
}

// Resizes and pads |image| into |out_image|
// resize first and then pad, pad only or resize only, as |options| say.
static iree_status_t iree_llm_image_apply_geometry(
    const iree_llm_image_t *image, const iree_llm_image_options_t *options,
    iree_allocator_t allocator, iree_llm_image_t *out_image) {
  iree_host_size_t width = image->width, height = image->height;
  const bool needs_size = options->resize == IREE_LLM_IMAGE_RESIZE_STRETCH ||
                          options->resize == IREE_LLM_IMAGE_RESIZE_FIT ||
                          options->pad;
  if (needs_size && (options->width == 0 || options->height == 0)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--image_resize=stretch, --image_resize=fit and "
                            "--image_pad need --image_size");
  }
  switch (options->resize) {
  case IREE_LLM_IMAGE_RESIZE_NONE:
    break; // resize is no op, only pad
  case IREE_LLM_IMAGE_RESIZE_STRETCH:
    width = options->width;
    height = options->height;
    break; // pad is no-op, stretced to correct size
  case IREE_LLM_IMAGE_RESIZE_FIT: {
    // keep aspect ratio
    // The scale of the side that fits first, sizes rounded half to even (as
    // Python's round(), which the integration tests' reference uses).
    const double scale = iree_min((double)options->width / image->width,
                                  (double)options->height / image->height);
    width = (iree_host_size_t)iree_max(1.0, nearbyint(image->width * scale));
    height = (iree_host_size_t)iree_max(1.0, nearbyint(image->height * scale));
    break;
  }
  }
  iree_llm_image_t resized;
  IREE_RETURN_IF_ERROR(iree_llm_image_resize(
      image, width, height, options->resample, allocator, &resized));
  if (!options->pad) {
    // No pad: |out_image| takes over the resized pixels.
    *out_image = resized;
    return iree_ok_status();
  }
  iree_status_t status =
      iree_llm_image_pad(&resized, options->width, options->height,
                         options->pad_color, allocator, out_image);
  iree_llm_image_deinitialize(&resized, allocator);
  return status;
}

//===----------------------------------------------------------------------===//
// Output helpers
//===----------------------------------------------------------------------===//

// output dtype size, to allocate the output buffer
static iree_host_size_t
iree_llm_image_dtype_size(iree_llm_image_dtype_t dtype) {
  switch (dtype) {
  case IREE_LLM_IMAGE_DTYPE_F32:
    return 4;
  case IREE_LLM_IMAGE_DTYPE_F16:
  case IREE_LLM_IMAGE_DTYPE_BF16:
    return 2;
  }
  return 0;
}

// Stores |value| as element |index| of |data|.
// used to write a finished pixel to the output
static inline void iree_llm_store_element(void *data, iree_host_size_t index,
                                          iree_llm_image_dtype_t dtype,
                                          float value) {
  switch (dtype) {
  case IREE_LLM_IMAGE_DTYPE_F32:
    ((float *)data)[index] = value;
    break;
  case IREE_LLM_IMAGE_DTYPE_F16:
    ((uint16_t *)data)[index] = iree_math_f32_to_f16(value);
    break;
  case IREE_LLM_IMAGE_DTYPE_BF16:
    ((uint16_t *)data)[index] = iree_math_f32_to_bf16(value);
    break;
  }
}

// Sets the shape of |out| for a |width| x |height| image in the layout
// |options| ask for:
//   * NCHW: [1, 3, height, width].
//   * patches: [number of patches, 3 * T * P * P], one row per P x P patch.
// Patches need each side to be a multiple of P * M, so that the patches group
// into whole M x M blocks.
static iree_status_t
iree_llm_image_set_shape(const iree_llm_image_options_t *options,
                         iree_host_size_t width, iree_host_size_t height,
                         iree_llm_pixel_values_t *out) {
  if (options->layout == IREE_LLM_IMAGE_LAYOUT_NCHW) {
    out->rank = 4;
    out->shape[0] = 1;
    out->shape[1] = 3;
    out->shape[2] = height;
    out->shape[3] = width;
    return iree_ok_status();
  }
  const iree_host_size_t P = options->patch_size;
  const iree_host_size_t T = options->temporal_patch_size;
  const iree_host_size_t M = options->merge_size;
  if (P == 0 || T == 0 || M == 0 || height % (P * M) || width % (P * M)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--image_layout=patches needs the %zux%zu image "
                            "to be a multiple of patch_size * merge_size = "
                            "%zu on each side",
                            width, height, P * M);
  }
  out->rank = 2;
  out->shape[0] = (height / P) * (width / P);
  out->shape[1] = 3 * T * P * P;
  return iree_ok_status();
}

// Writes |image| into |out| as NCHW: all red values, then all green, then all
// blue, each plane row by row.
static void iree_llm_image_write_nchw(const iree_llm_image_t *image,
                                      const float values[3][256],
                                      iree_llm_pixel_values_t *out) {
  const iree_host_size_t plane = image->width * image->height;
  for (int c = 0; c < 3; ++c) {
    for (iree_host_size_t i = 0; i < plane; ++i) {
      iree_llm_store_element(out->data, c * plane + i, out->dtype,
                             values[c][image->pixels[i * 3 + c]]);
    }
  }
}

// Writes |image| into |out| as Qwen2-VL's flattened patches, as
// Qwen2VLImageProcessorPil.patchify does:
//   * Each row is one P x P patch. Its values are ordered [C, T, P, P]: per
//     channel, the patch repeated T times (an image is a video of T equal
//     frames).
//   * The rows are ordered so that each M x M block of neighboring patches is
//     contiguous, as the model merges them into one token: blocks row by
//     row, and within a block its patches row by row.
static void iree_llm_image_write_patches(
    const iree_llm_image_t *image, const iree_llm_image_options_t *options,
    const float values[3][256], iree_llm_pixel_values_t *out) {
  const iree_host_size_t P = options->patch_size;
  const iree_host_size_t T = options->temporal_patch_size;
  const iree_host_size_t M = options->merge_size;
  const iree_host_size_t width = image->width;
  const iree_host_size_t blocks_w = width / (P * M);
  const iree_host_size_t row_size = out->shape[1];
  for (iree_host_size_t row = 0; row < out->shape[0]; ++row) {
    // The patch of this row: its block (bw, bh), its place (mw, mh) in the
    // block, and from that its top-left pixel (x0, y0).
    const iree_host_size_t mw = row % M;
    const iree_host_size_t mh = (row / M) % M;
    const iree_host_size_t block = row / (M * M);
    const iree_host_size_t bw = block % blocks_w;
    const iree_host_size_t bh = block / blocks_w;
    const iree_host_size_t y0 = (bh * M + mh) * P;
    const iree_host_size_t x0 = (bw * M + mw) * P;
    for (iree_host_size_t col = 0; col < row_size; ++col) {
      // The pixel (pw, ph) in the patch and its channel c; the frame index
      // is not needed, as all T frames are the same.
      const iree_host_size_t pw = col % P;
      const iree_host_size_t ph = (col / P) % P;
      const iree_host_size_t c = col / (T * P * P);
      const uint8_t x = image->pixels[((y0 + ph) * width + x0 + pw) * 3 + c];
      iree_llm_store_element(out->data, row * row_size + col, out->dtype,
                             values[c][x]);
    }
  }
}

//===----------------------------------------------------------------------===//
// Rescale
//===----------------------------------------------------------------------===//

// Builds a lookup table for each pixel value to the corresponding float after
// rescale: rescaled (e.g. by 1/255), then normalized with the channel's mean
// and std. The operations and their precision follow HF: rescale in double,
// convert to f32, normalize in f32. A rescale factor of 0 skips the rescale.
// one table for each channel (some models have different means per channel)
static void
iree_llm_image_build_value_table(const iree_llm_image_options_t *options,
                                 float values[3][256]) {
  for (int c = 0; c < 3; ++c) {
    for (int x = 0; x < 256; ++x) {
      float v = options->rescale_factor != 0
                    ? (float)((double)x * options->rescale_factor)
                    : (float)x;
      if (options->normalize) {
        v = v - options->mean[c];
        v = v / options->std[c];
      }
      values[c][x] = v;
    }
  }
}

//===----------------------------------------------------------------------===//
// Preprocessing
//===----------------------------------------------------------------------===//

iree_status_t iree_llm_image_preprocess(
    const iree_llm_image_t *image, const iree_llm_image_options_t *options,
    iree_allocator_t allocator, iree_llm_pixel_values_t *out_pixel_values) {
  memset(out_pixel_values, 0, sizeof(*out_pixel_values));
  if (options->normalize) {
    for (int c = 0; c < 3; ++c) {
      if (options->std[c] == 0) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "--image_mean needs a non-zero --image_std");
      }
    }
  }

  // 1. Geometry: resize and pad the uint8 image to the model's input size.
  iree_llm_image_t shaped;
  IREE_RETURN_IF_ERROR(
      iree_llm_image_apply_geometry(image, options, allocator, &shaped));

  // 2. Values: what each uint8 value becomes after rescale and normalize.
  float values[3][256];
  iree_llm_image_build_value_table(options, values);

  // 3. Shape: the output tensor's shape for the layout.
  iree_llm_pixel_values_t *out = out_pixel_values;
  out->dtype = options->dtype;
  out->width = shaped.width;
  out->height = shaped.height;
  iree_status_t status =
      iree_llm_image_set_shape(options, shaped.width, shaped.height, out);

  // 4. Allocate the output. Patches hold each pixel T times.
  if (iree_status_is_ok(status)) {
    const iree_host_size_t count =
        shaped.width * shaped.height * 3 *
        (out->rank == 2 ? options->temporal_patch_size : 1);
    out->byte_length = count * iree_llm_image_dtype_size(options->dtype);
    status = iree_allocator_malloc(allocator, iree_max(out->byte_length, 1),
                                   &out->data);
  }

  // 5. Write each pixel's value in the layout, converted to the dtype.
  if (iree_status_is_ok(status)) {
    if (options->layout == IREE_LLM_IMAGE_LAYOUT_NCHW) {
      iree_llm_image_write_nchw(&shaped, values, out);
    } else {
      iree_llm_image_write_patches(&shaped, options, values, out);
    }
  }

  iree_llm_image_deinitialize(&shaped, allocator);
  if (!iree_status_is_ok(status))
    iree_llm_pixel_values_deinitialize(out, allocator);
  return status;
}

void iree_llm_pixel_values_deinitialize(iree_llm_pixel_values_t *pixel_values,
                                        iree_allocator_t allocator) {
  iree_allocator_free(allocator, pixel_values->data);
  memset(pixel_values, 0, sizeof(*pixel_values));
}
