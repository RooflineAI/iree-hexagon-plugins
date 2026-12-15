// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// The --image_* flags: one per preprocessing option of
// iree_llm_image_options_t (image/image.h), e.g. --image_resize=fit or
// --image_size=256. A bad value fails when the flags are parsed. The tool
// applies them over its other sources of the options (e.g. a model's
// HuggingFace files) and then validates the result.

#ifndef IREE_HEXAGON_PLUGINS_TOOLS_IMAGE_IMAGE_FLAGS_H_
#define IREE_HEXAGON_PLUGINS_TOOLS_IMAGE_IMAGE_FLAGS_H_

#include <stdbool.h>
#include <stdio.h>

#include "image/image.h"
#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

// Sets |out_options| to the built-in defaults, below any other source and the
// flags: no resize, no pad, rescale by 1/255, no normalization, NCHW, f32;
// Qwen2-VL's 14/2/2 patches.
void iree_llm_image_options_initialize(iree_llm_image_options_t *out_options);

// Returns whether the flag of |option| was given.
bool iree_llm_image_option_flag_is_set(iree_llm_image_option_t option);

// Applies the --image_* flags given to |options|, over what they hold, and
// records the flag as each value's source.
iree_status_t
iree_llm_image_apply_option_flags(iree_llm_image_options_t *options);

// Rejects |options| that preprocessing could not use: sizes of 0 where one is
// needed, sizes above the limits, image sizes that the patches do not divide,
// and values that are not finite or would divide by 0. Check once, after all
// sources and the flags are merged, as any of them can set a value.
iree_status_t
iree_llm_image_options_validate(const iree_llm_image_options_t *options);

// Prints |options| as flags, with where each value came from, e.g.
//   --image_resize=fit  # flag
//   --image_resample=bicubic  # Qwen2VLImageProcessor default
//   --image_size=896x896  # preprocessor_config.json: size
void iree_llm_image_options_print(const iree_llm_image_options_t *options,
                                  FILE *file);

#ifdef __cplusplus
} // extern "C"
#endif // __cplusplus

#endif // IREE_HEXAGON_PLUGINS_TOOLS_IMAGE_IMAGE_FLAGS_H_
