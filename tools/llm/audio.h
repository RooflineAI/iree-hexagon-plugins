// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Audio preprocessing for speech models run with the LLM inference engine
// (llm/engine.h): a WAV clip to the log-mel features an audio encoder takes,
// as Qwen3-ASR's (integration_tests/models/qwen3_asr.py).
//
// The features are those of transformers' Qwen3ASRFeatureExtractor
// (_torch_extract_fbank_features, the Whisper recipe): a 400-sample periodic
// Hann window every 160 samples over the reflect-padded clip, the power
// spectrum of its 201 frequency bins, a 128-bin Slaney mel filter bank over
// 0-8000 Hz, then log10 clamped at 1e-10, floored at 8 below the clip's
// maximum and scaled to (x + 4) / 4. A clip of F * 160 samples gives F frames.
//
// Like the engine, this reads no command line flags.

#ifndef IREE_HEXAGON_PLUGINS_TOOLS_LLM_AUDIO_H_
#define IREE_HEXAGON_PLUGINS_TOOLS_LLM_AUDIO_H_

#include <stdint.h>

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

// The sample rate the features are computed for, in Hz.
#define IREE_LLM_AUDIO_SAMPLE_RATE 16000
// Samples between two feature frames (10 ms).
#define IREE_LLM_AUDIO_HOP_LENGTH 160
// Mel bins per feature frame.
#define IREE_LLM_AUDIO_MEL_BINS 128

// Parses a RIFF/WAV file's |contents| into samples in [-1, 1]. Supports mono
// 16 kHz 16-bit PCM (scaled by 1/32768) and 32-bit IEEE float; anything else
// is an error, as there is no resampling or downmixing. The caller frees
// |*out_samples| with |host_allocator|.
iree_status_t iree_llm_audio_parse_wav(iree_const_byte_span_t contents,
                                       iree_allocator_t host_allocator,
                                       float **out_samples,
                                       iree_host_size_t *out_count);

// Reads the WAV file at |path| as iree_llm_audio_parse_wav parses it.
iree_status_t iree_llm_audio_read_wav_file(iree_string_view_t path,
                                           iree_allocator_t host_allocator,
                                           float **out_samples,
                                           iree_host_size_t *out_count);

// Computes the log-mel features of a clip of |frame_count| frames, the first
// |frame_count| * IREE_LLM_AUDIO_HOP_LENGTH of the |sample_count| |samples|,
// zero-padded if there are fewer. Writes them as f16 to |out_features|, which
// holds IREE_LLM_AUDIO_MEL_BINS * |frame_count| values, mel bin major: the
// layout [1, 128, frame_count] of the encoder's input.
iree_status_t iree_llm_audio_log_mel_f16(const float *samples,
                                         iree_host_size_t sample_count,
                                         iree_host_size_t frame_count,
                                         iree_allocator_t host_allocator,
                                         uint16_t *out_features);

// Rounds |value| to the nearest f16 (ties to even), as numpy's astype does.
uint16_t iree_llm_audio_f32_to_f16(float value);

#ifdef __cplusplus
} // extern "C"
#endif // __cplusplus

#endif // IREE_HEXAGON_PLUGINS_TOOLS_LLM_AUDIO_H_
