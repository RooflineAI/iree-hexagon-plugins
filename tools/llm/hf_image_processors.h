// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// The built-in table of HF image processor class defaults, for
// llm/hf_config.c only: it defines the table, so include it in one file.
// To support another class, add its entry here.

#ifndef IREE_HEXAGON_PLUGINS_TOOLS_LLM_HF_IMAGE_PROCESSORS_H_
#define IREE_HEXAGON_PLUGINS_TOOLS_LLM_HF_IMAGE_PROCESSORS_H_

#include "image/image.h"
#include "iree/base/api.h"

// What an HF image processor class does that its JSON may leave out.
typedef struct iree_llm_hf_image_processor_t {
  const char *type;
  iree_llm_image_resize_mode_t resize;
  iree_llm_image_layout_t layout;
  iree_llm_image_resample_t resample;
  iree_host_size_t width, height;
  float mean[3];
  float std[3];
  iree_host_size_t patch_size, temporal_patch_size, merge_size;
} iree_llm_hf_image_processor_t;

// The class defaults, as transformers 5 has them.
static const iree_llm_hf_image_processor_t iree_llm_hf_image_processors[] = {
    {
        // Qwen2-VL, Qwen2.5-VL and Qwen3-VL. HF's smart_resize gives each
        // image its own size, which a fixed-shape export cannot take, so the
        // image is fitted into --image_size instead, which has to be set.
        .type = "Qwen2VLImageProcessor",
        .resize = IREE_LLM_IMAGE_RESIZE_FIT,
        .layout = IREE_LLM_IMAGE_LAYOUT_PATCHES,
        .resample = IREE_LLM_IMAGE_RESAMPLE_BICUBIC,
        // OPENAI_CLIP_MEAN / OPENAI_CLIP_STD.
        .mean = {0.48145466f, 0.4578275f, 0.40821073f},
        .std = {0.26862954f, 0.26130258f, 0.27577711f},
        .patch_size = 14,
        .temporal_patch_size = 2,
        .merge_size = 2,
    },
    {
        .type = "Gemma3ImageProcessor",
        .resize = IREE_LLM_IMAGE_RESIZE_STRETCH,
        .layout = IREE_LLM_IMAGE_LAYOUT_NCHW,
        .resample = IREE_LLM_IMAGE_RESAMPLE_BILINEAR,
        .width = 224,
        .height = 224,
        // IMAGENET_STANDARD_MEAN / IMAGENET_STANDARD_STD.
        .mean = {0.5f, 0.5f, 0.5f},
        .std = {0.5f, 0.5f, 0.5f},
    },
};

#endif // IREE_HEXAGON_PLUGINS_TOOLS_LLM_HF_IMAGE_PROCESSORS_H_
