// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "llm/audio.h"

#include <math.h>
#include <string.h>

#include "iree/io/file_contents.h"

//===----------------------------------------------------------------------===//
// WAV
//===----------------------------------------------------------------------===//

#define IREE_LLM_WAVE_FORMAT_PCM 0x0001
#define IREE_LLM_WAVE_FORMAT_IEEE_FLOAT 0x0003
#define IREE_LLM_WAVE_FORMAT_EXTENSIBLE 0xFFFE

static uint16_t iree_llm_audio_load_le16(const uint8_t *p) {
  return (uint16_t)(p[0] | (p[1] << 8));
}

static uint32_t iree_llm_audio_load_le32(const uint8_t *p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
         ((uint32_t)p[3] << 24);
}

iree_status_t iree_llm_audio_parse_wav(iree_const_byte_span_t contents,
                                       iree_allocator_t host_allocator,
                                       float **out_samples,
                                       iree_host_size_t *out_count) {
  *out_samples = NULL;
  *out_count = 0;
  const uint8_t *data = contents.data;
  const iree_host_size_t size = contents.data_length;
  if (size < 12 || memcmp(data, "RIFF", 4) != 0 ||
      memcmp(data + 8, "WAVE", 4) != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "not a RIFF/WAVE file");
  }

  // The chunks after the RIFF header: "fmt " must come before "data".
  bool has_format = false;
  uint16_t format = 0, channels = 0, bits_per_sample = 0;
  uint32_t sample_rate = 0;
  const uint8_t *samples_data = NULL;
  iree_host_size_t samples_size = 0;
  iree_host_size_t offset = 12;
  while (offset + 8 <= size) {
    const uint8_t *chunk = data + offset;
    const uint32_t chunk_size = iree_llm_audio_load_le32(chunk + 4);
    const uint8_t *body = chunk + 8;
    // A truncated last chunk is cut to what is there: writers that stream
    // leave the data size unset (0 or 0xFFFFFFFF).
    const iree_host_size_t available = size - offset - 8;
    const iree_host_size_t body_size =
        chunk_size < available ? chunk_size : available;
    if (memcmp(chunk, "fmt ", 4) == 0) {
      if (body_size < 16) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "WAV 'fmt ' chunk of %u bytes is too short",
                                chunk_size);
      }
      format = iree_llm_audio_load_le16(body);
      channels = iree_llm_audio_load_le16(body + 2);
      sample_rate = iree_llm_audio_load_le32(body + 4);
      bits_per_sample = iree_llm_audio_load_le16(body + 14);
      if (format == IREE_LLM_WAVE_FORMAT_EXTENSIBLE) {
        // The sub-format GUID starts with the format code.
        if (body_size < 26) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "WAV extensible 'fmt ' chunk is too short");
        }
        format = iree_llm_audio_load_le16(body + 24);
      }
      has_format = true;
    } else if (memcmp(chunk, "data", 4) == 0) {
      samples_data = body;
      samples_size = body_size;
      break;
    }
    // Chunks are padded to an even size.
    offset += 8 + (iree_host_size_t)chunk_size + (chunk_size & 1);
  }
  if (!has_format || !samples_data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "WAV file without a 'fmt ' chunk followed by a "
                            "'data' chunk");
  }

  bool is_pcm16 = format == IREE_LLM_WAVE_FORMAT_PCM && bits_per_sample == 16;
  bool is_float32 =
      format == IREE_LLM_WAVE_FORMAT_IEEE_FLOAT && bits_per_sample == 32;
  if (!is_pcm16 && !is_float32) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "WAV format %u with %u bits per sample; only "
                            "16-bit PCM and 32-bit float are supported",
                            format, bits_per_sample);
  }
  if (channels != 1) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "WAV with %u channels; only mono is supported",
                            channels);
  }
  if (sample_rate != IREE_LLM_AUDIO_SAMPLE_RATE) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "WAV at %u Hz; only %d Hz is supported (no "
                            "resampling)",
                            sample_rate, IREE_LLM_AUDIO_SAMPLE_RATE);
  }

  const iree_host_size_t sample_size = bits_per_sample / 8;
  const iree_host_size_t count = samples_size / sample_size;
  float *samples = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, (count ? count : 1) * sizeof(float), (void **)&samples));
  for (iree_host_size_t i = 0; i < count; ++i) {
    const uint8_t *p = samples_data + i * sample_size;
    if (is_pcm16) {
      samples[i] = (float)(int16_t)iree_llm_audio_load_le16(p) / 32768.0f;
    } else {
      uint32_t bits = iree_llm_audio_load_le32(p);
      memcpy(&samples[i], &bits, sizeof(bits));
    }
  }
  *out_samples = samples;
  *out_count = count;
  return iree_ok_status();
}

iree_status_t iree_llm_audio_read_wav_file(iree_string_view_t path,
                                           iree_allocator_t host_allocator,
                                           float **out_samples,
                                           iree_host_size_t *out_count) {
  *out_samples = NULL;
  *out_count = 0;
  iree_io_file_contents_t *contents = NULL;
  IREE_RETURN_IF_ERROR(
      iree_io_file_contents_read(path, host_allocator, &contents),
      "reading '%.*s'", (int)path.size, path.data);
  iree_status_t status = iree_status_annotate_f(
      iree_llm_audio_parse_wav(contents->const_buffer, host_allocator,
                               out_samples, out_count),
      "parsing '%.*s'", (int)path.size, path.data);
  iree_io_file_contents_free(contents);
  return status;
}

//===----------------------------------------------------------------------===//
// Log-mel features
//===----------------------------------------------------------------------===//

// The STFT of Qwen3ASRFeatureExtractor (Whisper's): its window length, and
// the frequency bins of its one-sided spectrum.
#define IREE_LLM_AUDIO_N_FFT 400
#define IREE_LLM_AUDIO_FREQUENCY_BINS (IREE_LLM_AUDIO_N_FFT / 2 + 1)
// The mel filter bank's band.
#define IREE_LLM_AUDIO_MIN_HZ 0.0
#define IREE_LLM_AUDIO_MAX_HZ 8000.0

static const double iree_llm_audio_pi = 3.14159265358979323846;

// transformers.audio_utils.hertz_to_mel, mel_scale="slaney".
static double iree_llm_audio_hertz_to_mel(double hz) {
  const double min_log_hertz = 1000.0, min_log_mel = 15.0;
  const double logstep = 27.0 / log(6.4);
  if (hz >= min_log_hertz)
    return min_log_mel + log(hz / min_log_hertz) * logstep;
  return 3.0 * hz / 200.0;
}

// transformers.audio_utils.mel_to_hertz, mel_scale="slaney".
static double iree_llm_audio_mel_to_hertz(double mel) {
  const double min_log_hertz = 1000.0, min_log_mel = 15.0;
  const double logstep = log(6.4) / 27.0;
  if (mel >= min_log_mel)
    return min_log_hertz * exp(logstep * (mel - min_log_mel));
  return 200.0 * mel / 3.0;
}

// transformers.audio_utils.mel_filter_bank(201, 128, 0, 8000, 16000,
// norm="slaney", mel_scale="slaney"), transposed: |out_filters| holds
// [128][201] weights.
static void iree_llm_audio_mel_filter_bank(double *out_filters) {
  const int mels = IREE_LLM_AUDIO_MEL_BINS;
  const int bins = IREE_LLM_AUDIO_FREQUENCY_BINS;
  // The filters' corner frequencies: np.linspace over the mel band, in Hz.
  double filter_hz[IREE_LLM_AUDIO_MEL_BINS + 2];
  const double mel_min = iree_llm_audio_hertz_to_mel(IREE_LLM_AUDIO_MIN_HZ);
  const double mel_max = iree_llm_audio_hertz_to_mel(IREE_LLM_AUDIO_MAX_HZ);
  const double mel_step = (mel_max - mel_min) / (mels + 1);
  for (int i = 0; i < mels + 2; ++i) {
    const double mel = i == mels + 1 ? mel_max : mel_min + i * mel_step;
    filter_hz[i] = iree_llm_audio_mel_to_hertz(mel);
  }
  // The FFT bins' frequencies: np.linspace(0, sampling_rate // 2, bins).
  const double bin_step =
      (double)(IREE_LLM_AUDIO_SAMPLE_RATE / 2) / (double)(bins - 1);
  for (int m = 0; m < mels; ++m) {
    const double lower = filter_hz[m], center = filter_hz[m + 1];
    const double upper = filter_hz[m + 2];
    // Slaney area normalization.
    const double enorm = 2.0 / (upper - lower);
    for (int k = 0; k < bins; ++k) {
      const double hz = k == bins - 1 ? (double)(IREE_LLM_AUDIO_SAMPLE_RATE / 2)
                                      : k * bin_step;
      const double down = (hz - lower) / (center - lower);
      const double up = (upper - hz) / (upper - center);
      double weight = down < up ? down : up;
      if (weight < 0.0)
        weight = 0.0;
      out_filters[m * bins + k] = weight * enorm;
    }
  }
}

// torch.stft's center=True padding, pad_mode="reflect": the sample at
// |index| of the clip extended by |n_fft| / 2 on each side, the clip being
// |count| samples, the first |available| of them from |samples| and the
// rest zeros.
static double iree_llm_audio_reflect(const float *samples,
                                     iree_host_size_t available,
                                     iree_host_size_t count, int64_t index) {
  index -= IREE_LLM_AUDIO_N_FFT / 2;
  if (index < 0)
    index = -index;
  if (index >= (int64_t)count)
    index = 2 * ((int64_t)count - 1) - index;
  return (iree_host_size_t)index < available ? (double)samples[index] : 0.0;
}

iree_status_t iree_llm_audio_log_mel_f16(const float *samples,
                                         iree_host_size_t sample_count,
                                         iree_host_size_t frame_count,
                                         iree_allocator_t host_allocator,
                                         uint16_t *out_features) {
  const int n_fft = IREE_LLM_AUDIO_N_FFT;
  const int bins = IREE_LLM_AUDIO_FREQUENCY_BINS;
  const int mels = IREE_LLM_AUDIO_MEL_BINS;
  const iree_host_size_t count = frame_count * IREE_LLM_AUDIO_HOP_LENGTH;
  if (frame_count == 0 || count <= (iree_host_size_t)n_fft / 2) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "%" PRIhsz " frames is too short a clip",
                            frame_count);
  }
  const iree_host_size_t available =
      sample_count < count ? sample_count : count;

  // Scratch: the filter bank, the cos/sin table of the DFT (2 pi k n / n_fft
  // only depends on k * n mod n_fft), the window, one frame's power spectrum
  // and the mel spectrogram, all in double.
  const iree_host_size_t filters_size = (iree_host_size_t)mels * bins;
  const iree_host_size_t spec_size = (iree_host_size_t)mels * frame_count;
  double *scratch = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator,
      (filters_size + 3 * (iree_host_size_t)n_fft + bins + spec_size) *
          sizeof(double),
      (void **)&scratch));
  double *filters = scratch;
  double *cos_table = filters + filters_size;
  double *sin_table = cos_table + n_fft;
  double *window = sin_table + n_fft;
  double *power = window + n_fft;
  double *spec = power + bins;

  iree_llm_audio_mel_filter_bank(filters);
  for (int n = 0; n < n_fft; ++n) {
    const double angle = 2.0 * iree_llm_audio_pi * n / n_fft;
    cos_table[n] = cos(angle);
    sin_table[n] = sin(angle);
    // torch.hann_window(n_fft): periodic.
    window[n] = 0.5 - 0.5 * cos(angle);
  }

  // torch.stft gives count / hop + 1 frames; the last is dropped.
  double frame[IREE_LLM_AUDIO_N_FFT];
  double max_log = -INFINITY;
  for (iree_host_size_t t = 0; t < frame_count; ++t) {
    const int64_t start = (int64_t)(t * IREE_LLM_AUDIO_HOP_LENGTH);
    for (int n = 0; n < n_fft; ++n) {
      frame[n] = window[n] *
                 iree_llm_audio_reflect(samples, available, count, start + n);
    }
    // |X[k]|^2 of the one-sided DFT, X[k] = sum_n x[n] e^(-2 pi i k n / N).
    for (int k = 0; k < bins; ++k) {
      double re = 0.0, im = 0.0;
      int phase = 0;
      for (int n = 0; n < n_fft; ++n) {
        re += frame[n] * cos_table[phase];
        im -= frame[n] * sin_table[phase];
        phase += k;
        if (phase >= n_fft)
          phase -= n_fft;
      }
      power[k] = re * re + im * im;
    }
    for (int m = 0; m < mels; ++m) {
      const double *filter = filters + (iree_host_size_t)m * bins;
      double sum = 0.0;
      for (int k = 0; k < bins; ++k)
        sum += filter[k] * power[k];
      const double log_value = log10(sum > 1e-10 ? sum : 1e-10);
      spec[(iree_host_size_t)m * frame_count + t] = log_value;
      if (log_value > max_log)
        max_log = log_value;
    }
  }

  // Floored at 8 below the clip's maximum, then scaled. The f32 rounding
  // first, as the reference computes in f32.
  const double floor_value = max_log - 8.0;
  for (iree_host_size_t i = 0; i < spec_size; ++i) {
    const double value = spec[i] > floor_value ? spec[i] : floor_value;
    out_features[i] = iree_llm_audio_f32_to_f16((float)((value + 4.0) / 4.0));
  }
  iree_allocator_free(host_allocator, scratch);
  return iree_ok_status();
}

uint16_t iree_llm_audio_f32_to_f16(float value) {
  uint32_t bits = 0;
  memcpy(&bits, &value, sizeof(bits));
  const uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
  const uint32_t magnitude = bits & 0x7FFFFFFFu;
  if (magnitude >= 0x7F800000u) {
    // Inf, or NaN kept quiet.
    return sign | 0x7C00u | (magnitude > 0x7F800000u ? 0x0200u : 0u);
  }
  // 65520 and above round to infinity.
  if (magnitude >= 0x477FF000u)
    return sign | 0x7C00u;
  if (magnitude < 0x38800000u) {
    // Below the smallest normal f16 (2^-14): a subnormal, in units of 2^-24.
    if (magnitude < 0x33000000u)
      return sign; // Below 2^-25, which itself ties to 0.
    const uint32_t mantissa = (magnitude & 0x7FFFFFu) | 0x800000u;
    const uint32_t shift = 126u - (magnitude >> 23);
    uint32_t half = mantissa >> shift;
    const uint32_t rest = mantissa & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1u);
    if (rest > halfway || (rest == halfway && (half & 1u)))
      ++half;
    return sign | (uint16_t)half;
  }
  // Rebias the exponent from 127 to 15, keep 10 mantissa bits, round to
  // nearest even; a carry into the exponent is still the right value.
  uint32_t half = (magnitude >> 13) - (112u << 10);
  const uint32_t rest = magnitude & 0x1FFFu;
  if (rest > 0x1000u || (rest == 0x1000u && (half & 1u)))
    ++half;
  return sign | (uint16_t)half;
}
