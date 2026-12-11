// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Runs a compiled audio LLM on audio clips and prompts in a
// greedy generation loop.
//
// iree-run-llm (llm/cli.h) plus audio: --audio attaches a WAV clip to the next
// prompt. For a turn with a clip, its log-mel features are computed on the
// host (llm/audio.h), the module's audio function runs on them on the device
// (llm/vlm.h, which runs any encoder function), and its results go to the
// audio prefill function, together with the prompt in which the clip's
// placeholder token is repeated once per audio embedding (llm/media.h).
//
// The audio token comes from the model's HuggingFace files in --hf_dir
// (llm/hf_config.h); the audio flags (llm/audio_flags.h) override it.
//
// Example:
//   iree-run-audio-llm --device=hexagon --module=model.vmfb
//   --flagfile=audio_llm.flags \
//       --audio=clip.wav --prompt=English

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
#include "llm/audio.h"
#include "llm/audio_flags.h"
#include "llm/cli.h"
#include "llm/media.h"
#include "llm/vlm.h"

//===----------------------------------------------------------------------===//
// Flags
//===----------------------------------------------------------------------===//

IREE_FLAG(bool, print_config, false,
          "Prints the effective audio settings and audio token, with where "
          "the token came from, to stderr.");
IREE_FLAG(bool, preprocess_only, false,
          "Only computes the log-mel features of the --audio clips and writes "
          "them to --audio_features_output_prefix; needs no --module.");

//===----------------------------------------------------------------------===//
// Audio settings
//===----------------------------------------------------------------------===//

// Everything a turn with a clip needs, besides the cli.
typedef struct iree_run_audio_llm_t {
  iree_llm_audio_config_t audio;
  // The audio function; iree_llm_vision_t runs any encoder function.
  iree_llm_vision_t *encoder;
  iree_host_size_t prefill_audio_function;
  // Clips processed so far, for the output file names.
  iree_host_size_t clip_index;
} iree_run_audio_llm_t;

// Prints the effective audio config to stderr, and with |cli| (NULL for
// --preprocess_only), also the stop tokens.
static void
iree_run_audio_llm_print_config(const iree_run_audio_llm_t *audio_llm,
                                const iree_llm_cli_t *cli) {
  fprintf(stderr, "# iree-run-audio-llm config\n");
  iree_llm_audio_config_print(&audio_llm->audio, stderr);
  if (cli) {
    fprintf(stderr, "--stop_token_id=");
    for (iree_host_size_t i = 0; i < cli->text.stop_token_count; ++i) {
      fprintf(stderr, "%s%" PRId64, i ? "," : "", cli->text.stop_tokens[i]);
    }
    fputc('\n', stderr);
  }
}

//===----------------------------------------------------------------------===//
// Log-mel features
//===----------------------------------------------------------------------===//

// A clip's log-mel features, [1, IREE_LLM_AUDIO_MEL_BINS, frame_count] f16 on
// the host.
typedef struct iree_run_audio_llm_features_t {
  iree_host_size_t frame_count;
  uint16_t *data;
} iree_run_audio_llm_features_t;

static iree_host_size_t iree_run_audio_llm_features_byte_length(
    const iree_run_audio_llm_features_t *features) {
  return IREE_LLM_AUDIO_MEL_BINS * features->frame_count * sizeof(uint16_t);
}

static void
iree_run_audio_llm_features_shape(const iree_run_audio_llm_features_t *features,
                                  iree_hal_dim_t shape[3]) {
  shape[0] = 1;
  shape[1] = IREE_LLM_AUDIO_MEL_BINS;
  shape[2] = (iree_hal_dim_t)features->frame_count;
}

// Reads the clip at |path| and computes its log-mel features into
// |out_features|, zero-padded or trimmed to --audio_frames. The caller frees
// |out_features->data| with the host allocator.
static iree_status_t iree_run_audio_llm_compute_features(
    const iree_run_audio_llm_t *audio_llm, iree_string_view_t path,
    iree_run_audio_llm_features_t *out_features) {
  iree_allocator_t host_allocator = audio_llm->audio.host_allocator;
  memset(out_features, 0, sizeof(*out_features));
  out_features->frame_count = audio_llm->audio.frame_count;
  float *samples = NULL;
  iree_host_size_t sample_count = 0;
  IREE_RETURN_IF_ERROR(iree_llm_audio_read_wav_file(path, host_allocator,
                                                    &samples, &sample_count));
  iree_status_t status = iree_allocator_malloc(
      host_allocator, iree_run_audio_llm_features_byte_length(out_features),
      (void **)&out_features->data);
  if (iree_status_is_ok(status)) {
    status = iree_llm_audio_log_mel_f16(samples, sample_count,
                                        out_features->frame_count,
                                        host_allocator, out_features->data);
  }
  iree_allocator_free(host_allocator, samples);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(host_allocator, out_features->data);
    out_features->data = NULL;
  }
  return status;
}

//===----------------------------------------------------------------------===//
// Output files
//===----------------------------------------------------------------------===//

// Writes the dense f16 host tensor |features| to |path| as a .npy file.
static iree_status_t
iree_run_audio_llm_write_npy(const char *path,
                             const iree_run_audio_llm_features_t *features) {
  iree_allocator_t host_allocator = iree_allocator_system();
  const iree_host_size_t byte_length =
      iree_run_audio_llm_features_byte_length(features);
  const iree_byte_span_t data =
      iree_make_byte_span(features->data, byte_length);

  // Wraps the host data, without a copy, as IREE's numpy_io takes it. It is
  // only read on the host, so it need not have the heap buffer alignment.
  iree_hal_dim_t shape[3];
  iree_run_audio_llm_features_shape(features, shape);
  iree_hal_buffer_t *buffer = NULL;
  iree_status_t status = iree_hal_heap_buffer_wrap(
      iree_hal_buffer_placement_undefined(), IREE_HAL_MEMORY_TYPE_HOST_LOCAL,
      IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_UNALIGNED,
      IREE_HAL_BUFFER_USAGE_MAPPING, byte_length, data,
      iree_hal_buffer_release_callback_null(), host_allocator, &buffer);
  iree_hal_buffer_view_t *buffer_view = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_hal_buffer_view_create(
        buffer, IREE_ARRAYSIZE(shape), shape, IREE_HAL_ELEMENT_TYPE_FLOAT_16,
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

// Copies the audio function's |results| to the host and writes them to
// --audio_output_prefix files. A shallow clone is copied, so |results| keep
// their device buffers for prefill.
static iree_status_t iree_run_audio_llm_write_audio_outputs(
    iree_hal_device_t *device, iree_vm_list_t *results,
    iree_string_view_t prefix, iree_host_size_t clip_index,
    iree_allocator_t host_allocator) {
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
      IREE_SV("copying the audio function's results to the host"));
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
        snprintf(spec, spec_capacity, "@%.*s%zu_%zu.npy", (int)prefix.size,
                 prefix.data, clip_index, (size_t)i);
    if (length < 0 || (iree_host_size_t)length >= spec_capacity) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "--audio_output_prefix is too long");
    }
    specs[i] = iree_make_cstring_view(spec);
  }
  if (iree_status_is_ok(status)) {
    const iree_string_view_list_t list = {count, specs};
    status = iree_status_annotate(
        iree_tooling_write_variants(copy, list, /*max_element_count=*/0,
                                    /*default_stream=*/NULL, host_allocator),
        IREE_SV("writing --audio_output_prefix files"));
  }
  iree_allocator_free(host_allocator, specs);
  iree_vm_list_release(copy);
  return status;
}

// Writes |features| of clip |clip_index| to --audio_features_output_prefix, if
// set.
static iree_status_t
iree_run_audio_llm_write_features(const iree_run_audio_llm_t *audio_llm,
                                  const iree_run_audio_llm_features_t *features,
                                  iree_host_size_t clip_index) {
  const iree_string_view_t prefix = audio_llm->audio.features_output_prefix;
  if (iree_string_view_is_empty(prefix))
    return iree_ok_status();
  char path[1024];
  const int length = snprintf(path, sizeof(path), "%.*s%zu.npy",
                              (int)prefix.size, prefix.data, clip_index);
  if (length < 0 || (iree_host_size_t)length >= sizeof(path)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--audio_features_output_prefix is too long");
  }
  return iree_run_audio_llm_write_npy(path, features);
}

//===----------------------------------------------------------------------===//
// Turns
//===----------------------------------------------------------------------===//

// Builds a turn: with a clip, computes its features, runs the audio function
// and expands the audio token in the prompt; without one, a text turn.
static iree_status_t
iree_run_audio_llm_build_turn(void *user_data, iree_llm_cli_t *cli,
                              iree_string_view_t text, iree_host_size_t index,
                              iree_llm_cli_turn_t *out_turn) {
  iree_run_audio_llm_t *audio_llm = (iree_run_audio_llm_t *)user_data;
  const iree_string_view_t path =
      iree_llm_audio_config_file(&audio_llm->audio, index);
  if (iree_string_view_is_empty(path)) {
    return iree_llm_cli_build_text_turn(cli, text, index, out_turn);
  }
  iree_allocator_t host_allocator = audio_llm->audio.host_allocator;
  const iree_host_size_t clip_index = audio_llm->clip_index++;

  // Log-mel features.
  iree_time_t start = iree_time_now();
  iree_run_audio_llm_features_t features;
  IREE_RETURN_IF_ERROR(
      iree_run_audio_llm_compute_features(audio_llm, path, &features),
      "audio '%.*s'", (int)path.size, path.data);
  out_turn->timings[out_turn->timing_count].name = "log-mel";
  out_turn->timings[out_turn->timing_count++].duration =
      iree_time_now() - start;
  iree_status_t status =
      iree_run_audio_llm_write_features(audio_llm, &features, clip_index);

  // Audio encoder.
  iree_hal_dim_t shape[3];
  iree_run_audio_llm_features_shape(&features, shape);
  iree_vm_list_t *results = NULL;
  iree_host_size_t token_count = 0;
  iree_duration_t audio_duration = 0;
  if (iree_status_is_ok(status)) {
    status = iree_status_annotate_f(
        iree_llm_vision_encode(
            audio_llm->encoder, IREE_HAL_ELEMENT_TYPE_FLOAT_16,
            IREE_ARRAYSIZE(shape), shape, features.data,
            iree_run_audio_llm_features_byte_length(&features), &results,
            &token_count, &audio_duration),
        "running --audio_function=%.*s on '%.*s'",
        (int)audio_llm->audio.audio_function.size,
        audio_llm->audio.audio_function.data, (int)path.size, path.data);
  }
  iree_allocator_free(host_allocator, features.data);
  if (iree_status_is_ok(status)) {
    out_turn->timings[out_turn->timing_count].name = "audio";
    out_turn->timings[out_turn->timing_count++].duration = audio_duration;
  }
  if (iree_status_is_ok(status) && audio_llm->audio.token_count != 0 &&
      token_count != audio_llm->audio.token_count) {
    status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "--audio_function returned %zu embeddings, "
                              "not --audio_token_count=%zu",
                              token_count, audio_llm->audio.token_count);
  }
  if (iree_status_is_ok(status) &&
      !iree_string_view_is_empty(audio_llm->audio.audio_output_prefix)) {
    status = iree_run_audio_llm_write_audio_outputs(
        cli->lead_device, results, audio_llm->audio.audio_output_prefix,
        clip_index, host_allocator);
  }

  // The prompt, with the audio token repeated once per embedding.
  int64_t *tokens = NULL;
  iree_host_size_t count = 0;
  start = iree_time_now();
  if (iree_status_is_ok(status)) {
    status = iree_llm_cli_encode_prompt(
        cli, text, index, iree_make_cstring_view(audio_llm->audio.text),
        &tokens, &count);
  }
  if (iree_status_is_ok(status)) {
    status = iree_llm_media_expand(tokens, count, audio_llm->audio.token,
                                   token_count, host_allocator,
                                   &out_turn->tokens, &out_turn->token_count);
  }
  iree_allocator_free(host_allocator, tokens);
  out_turn->tokenize_duration = iree_time_now() - start;

  if (iree_status_is_ok(status)) {
    out_turn->prefill_function = audio_llm->prefill_audio_function;
    out_turn->prefill_inputs = results;
  } else {
    iree_vm_list_release(results);
  }
  return status;
}

//===----------------------------------------------------------------------===//
// Main
//===----------------------------------------------------------------------===//

// --preprocess_only: computes the features of every --audio without a module.
static iree_status_t
iree_run_audio_llm_preprocess_only(iree_run_audio_llm_t *audio_llm) {
  if (FLAG_print_config)
    iree_run_audio_llm_print_config(audio_llm, /*cli=*/NULL);
  if (audio_llm->audio.file_count == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--preprocess_only needs an --audio");
  }
  for (iree_host_size_t i = 0; i < audio_llm->audio.file_count; ++i) {
    const iree_string_view_t path = audio_llm->audio.files[i].path;
    iree_run_audio_llm_features_t features;
    IREE_RETURN_IF_ERROR(
        iree_run_audio_llm_compute_features(audio_llm, path, &features),
        "audio '%.*s'", (int)path.size, path.data);
    fprintf(stderr, "audio %zu: '%.*s' -> log-mel features [1, %d, %zu]\n", i,
            (int)path.size, path.data, IREE_LLM_AUDIO_MEL_BINS,
            features.frame_count);
    iree_status_t status =
        iree_run_audio_llm_write_features(audio_llm, &features, i);
    iree_allocator_free(audio_llm->audio.host_allocator, features.data);
    IREE_RETURN_IF_ERROR(status);
  }
  return iree_ok_status();
}

int main(int argc, char **argv) {
  IREE_TRACE_APP_ENTER();
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_flags_set_usage(
      "iree-run-audio-llm",
      "Runs a compiled audio language model, exported as an audio function,\n"
      "`prefill`, `prefill_audio` and `decode` with the KV cache in module\n"
      "state, in a greedy generation loop, as iree-run-llm does. --audio\n"
      "attaches a WAV clip to the next prompt: its log-mel features are\n"
      "computed on the host, and the audio function runs on them before\n"
      "prefill.\n"
      "\n"
      "Usage:\n"
      "  iree-run-audio-llm --device=hexagon --module=model.vmfb \\\n"
      "      --hf_dir=hf --chat_template=chat_template.txt \\\n"
      "      --audio_prompt='<|audio_start|>{audio_token}<|audio_end|>' \\\n"
      "      --audio_frames=400 --audio=clip.wav --prompt=English\n"
      "\n"
      "--print_config shows the effective audio settings; --preprocess_only\n"
      "only writes the log-mel features.\n");
  iree_flags_parse_checked(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc, &argv);

  iree_allocator_t host_allocator = iree_allocator_system();
  iree_run_audio_llm_t audio_llm;
  memset(&audio_llm, 0, sizeof(audio_llm));
  iree_status_t status = iree_llm_audio_config_load_from_flags(
      iree_llm_cli_hf_dir(), host_allocator, &audio_llm.audio);

  iree_llm_cli_t cli;
  memset(&cli, 0, sizeof(cli));
  if (iree_status_is_ok(status) && FLAG_preprocess_only) {
    status = iree_run_audio_llm_preprocess_only(&audio_llm);
  } else if (iree_status_is_ok(status)) {
    status =
        iree_llm_cli_initialize("iree-run-audio-llm", host_allocator, &cli);
    if (iree_status_is_ok(status)) {
      status = iree_llm_audio_config_resolve_token(&audio_llm.audio,
                                                   cli.text.tokenizer);
    }
    if (iree_status_is_ok(status) && FLAG_print_config) {
      iree_run_audio_llm_print_config(&audio_llm, &cli);
    }
    if (iree_status_is_ok(status)) {
      status = iree_status_annotate_f(
          iree_llm_vision_create(cli.context, cli.lead_device, cli.main_module,
                                 audio_llm.audio.audio_function, host_allocator,
                                 &audio_llm.encoder),
          "--audio_function=%.*s", (int)audio_llm.audio.audio_function.size,
          audio_llm.audio.audio_function.data);
    }
    if (iree_status_is_ok(status)) {
      status = iree_status_annotate_f(
          iree_llm_model_add_prefill_function(
              cli.model, audio_llm.audio.prefill_function,
              &audio_llm.prefill_audio_function),
          "--prefill_audio_function=%.*s",
          (int)audio_llm.audio.prefill_function.size,
          audio_llm.audio.prefill_function.data);
    }
    if (iree_status_is_ok(status)) {
      const iree_llm_cli_command_t commands[] = {
          iree_llm_audio_config_command(&audio_llm.audio),
      };
      const iree_llm_cli_turn_builder_t builder = {
          .fn = iree_run_audio_llm_build_turn,
          .user_data = &audio_llm,
          .commands = commands,
          .command_count = IREE_ARRAYSIZE(commands),
      };
      status = iree_llm_cli_run(&cli, builder);
    }
    iree_llm_vision_free(audio_llm.encoder);
    iree_llm_cli_deinitialize(&cli);
  }
  iree_llm_audio_config_deinitialize(&audio_llm.audio);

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
