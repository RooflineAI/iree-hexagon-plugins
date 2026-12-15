// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Runs a compiled VLM on images and prompts in a greedy generation loop.
//
// iree-run-llm (llm/cli.h) plus images: --image attaches an image file to the
// next prompt. For a turn with an image, the image is decoded and
// preprocessed on the host (image/image.h), the module's vision function runs
// on it on the device (vlm/vlm.h), and its results go to the image prefill
// function, together with the prompt in which the image's placeholder token
// is repeated once per image embedding (llm/media.h).
//
// The preprocessing and the image token come from the model's HuggingFace
// files in --hf_dir (llm/hf_config.h); the flags (vlm/vlm_flags.h,
// image/image_flags.h) override them.
//
// Example:
//   iree-run-vlm --device=hexagon --module=model.vmfb --flagfile=vlm.flags \
//       --image=photo.png --prompt="Describe this image."

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "image/image.h"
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
#include "llm/media.h"
#include "vlm/vlm.h"
#include "vlm/vlm_flags.h"

//===----------------------------------------------------------------------===//
// Flags
//===----------------------------------------------------------------------===//

IREE_FLAG(bool, print_config, false,
          "Prints the effective image preprocessing and image token, with "
          "where each value came from, to stderr.");
IREE_FLAG(bool, preprocess_only, false,
          "Only preprocesses the --image files and writes their pixel values "
          "to --pixel_values_output_prefix; needs no --module.");

//===----------------------------------------------------------------------===//
// Image settings
//===----------------------------------------------------------------------===//

// Everything a turn with an image needs, besides the cli.
typedef struct iree_run_vlm_t {
  iree_llm_image_config_t image;
  iree_llm_vision_t *vision;
  iree_host_size_t prefill_image_function;
  // Images processed so far, for the output file names.
  iree_host_size_t image_index;
} iree_run_vlm_t;

// Prints the effective image config to stderr, and with |cli| (NULL for
// --preprocess_only), also the stop tokens.
static void iree_run_vlm_print_config(const iree_run_vlm_t *vlm,
                                      const iree_llm_cli_t *cli) {
  fprintf(stderr, "# iree-run-vlm config\n");
  iree_llm_image_config_print(&vlm->image, stderr);
  if (cli) {
    fprintf(stderr, "--stop_token_id=");
    for (iree_host_size_t i = 0; i < cli->text.stop_token_count; ++i) {
      fprintf(stderr, "%s%" PRId64, i ? "," : "", cli->text.stop_tokens[i]);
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
    iree_string_view_t prefix, iree_host_size_t image_index,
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
        snprintf(spec, spec_capacity, "@%.*s%zu_%zu.npy", (int)prefix.size,
                 prefix.data, image_index, (size_t)i);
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
iree_run_vlm_write_pixel_values(const iree_run_vlm_t *vlm,
                                const iree_llm_pixel_values_t *pixel_values,
                                iree_host_size_t image_index) {
  const iree_string_view_t prefix = vlm->image.pixel_values_output_prefix;
  if (iree_string_view_is_empty(prefix))
    return iree_ok_status();
  char path[1024];
  const int length = snprintf(path, sizeof(path), "%.*s%zu.npy",
                              (int)prefix.size, prefix.data, image_index);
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
  iree_allocator_t host_allocator = vlm->image.host_allocator;
  IREE_RETURN_IF_ERROR(iree_llm_image_load_file(path, host_allocator, &image));
  iree_status_t status = iree_llm_image_preprocess(
      &image, &vlm->image.options, host_allocator, out_pixel_values);
  iree_llm_image_deinitialize(&image, host_allocator);
  return status;
}

//===----------------------------------------------------------------------===//
// Turns
//===----------------------------------------------------------------------===//

// Builds a turn: preprocesses its image, runs the vision function and expands
// the image token in the prompt.
static iree_status_t iree_run_vlm_build_turn(void *user_data,
                                             iree_llm_cli_t *cli,
                                             iree_string_view_t text,
                                             iree_host_size_t index,
                                             iree_llm_cli_turn_t *out_turn) {
  iree_run_vlm_t *vlm = (iree_run_vlm_t *)user_data;
  const iree_string_view_t path =
      iree_llm_image_config_file(&vlm->image, index);
  if (iree_string_view_is_empty(path)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "prompt %zu has no image; every prompt needs one (--image, or "
        "`/image PATH` with --interactive).",
        index + 1);
  }
  iree_allocator_t host_allocator = vlm->image.host_allocator;
  const iree_host_size_t image_index = vlm->image_index++;

  // Preprocessing.
  iree_time_t start = iree_time_now();
  iree_llm_pixel_values_t pixel_values;
  memset(&pixel_values, 0, sizeof(pixel_values));
  IREE_RETURN_IF_ERROR(iree_run_vlm_preprocess(vlm, path, &pixel_values),
                       "image '%.*s'", (int)path.size, path.data);
  out_turn->timings[out_turn->timing_count].name = "preprocess";
  out_turn->timings[out_turn->timing_count++].duration =
      iree_time_now() - start;
  iree_status_t status =
      iree_run_vlm_write_pixel_values(vlm, &pixel_values, image_index);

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
        "running --vision_function=%.*s on '%.*s'",
        (int)vlm->image.vision_function.size, vlm->image.vision_function.data,
        (int)path.size, path.data);
  }
  iree_llm_pixel_values_deinitialize(&pixel_values, host_allocator);
  if (iree_status_is_ok(status)) {
    out_turn->timings[out_turn->timing_count].name = "vision";
    out_turn->timings[out_turn->timing_count++].duration = vision_duration;
  }
  if (iree_status_is_ok(status) && vlm->image.token_count != 0 &&
      token_count != vlm->image.token_count) {
    status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "--vision_function returned %zu embeddings, "
                              "not --image_token_count=%zu",
                              token_count, vlm->image.token_count);
  }
  if (iree_status_is_ok(status) &&
      !iree_string_view_is_empty(vlm->image.vision_output_prefix)) {
    status = iree_run_vlm_write_vision_outputs(cli->lead_device, results,
                                               vlm->image.vision_output_prefix,
                                               image_index, host_allocator);
  }

  // The prompt, with the image token repeated once per embedding.
  int64_t *tokens = NULL;
  iree_host_size_t count = 0;
  start = iree_time_now();
  if (iree_status_is_ok(status)) {
    status = iree_llm_cli_encode_prompt(cli, text, index,
                                        iree_make_cstring_view(vlm->image.text),
                                        &tokens, &count);
  }
  if (iree_status_is_ok(status)) {
    status = iree_llm_media_expand(tokens, count, vlm->image.token, token_count,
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
  if (vlm->image.file_count == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "--preprocess_only needs an --image");
  }
  for (iree_host_size_t i = 0; i < vlm->image.file_count; ++i) {
    const iree_string_view_t path = vlm->image.files[i].path;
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
    iree_status_t status =
        iree_run_vlm_write_pixel_values(vlm, &pixel_values, i);
    iree_llm_pixel_values_deinitialize(&pixel_values,
                                       vlm->image.host_allocator);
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
      "      --image=photo.png --prompt=\"Describe this image.\"\n"
      "\n"
      "--print_config shows the\n"
      "effective preprocessing; --preprocess_only only writes the pixel\n"
      "values after preprocessing.\n");
  iree_flags_parse_checked(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc, &argv);

  iree_allocator_t host_allocator = iree_allocator_system();
  iree_run_vlm_t vlm;
  memset(&vlm, 0, sizeof(vlm));
  iree_status_t status = iree_llm_image_config_load_from_flags(
      iree_llm_cli_hf_dir(), host_allocator, &vlm.image);

  iree_llm_cli_t cli;
  memset(&cli, 0, sizeof(cli));
  if (iree_status_is_ok(status) && FLAG_preprocess_only) {
    status = iree_run_vlm_preprocess_only(&vlm);
  } else if (iree_status_is_ok(status)) {
    status = iree_llm_cli_initialize("iree-run-vlm", host_allocator, &cli);
    if (iree_status_is_ok(status)) {
      status =
          iree_llm_image_config_resolve_token(&vlm.image, cli.text.tokenizer);
    }
    if (iree_status_is_ok(status) && FLAG_print_config) {
      iree_run_vlm_print_config(&vlm, &cli);
    }
    if (iree_status_is_ok(status)) {
      status = iree_status_annotate_f(
          iree_llm_vision_create(cli.context, cli.lead_device, cli.main_module,
                                 vlm.image.vision_function, host_allocator,
                                 &vlm.vision),
          "--vision_function=%.*s", (int)vlm.image.vision_function.size,
          vlm.image.vision_function.data);
    }
    if (iree_status_is_ok(status)) {
      status = iree_status_annotate_f(iree_llm_model_add_prefill_function(
                                          cli.model, vlm.image.prefill_function,
                                          &vlm.prefill_image_function),
                                      "--prefill_image_function=%.*s",
                                      (int)vlm.image.prefill_function.size,
                                      vlm.image.prefill_function.data);
    }
    if (iree_status_is_ok(status)) {
      const iree_llm_cli_command_t commands[] = {
          iree_llm_image_config_command(&vlm.image),
      };
      const iree_llm_cli_turn_builder_t builder = {
          .fn = iree_run_vlm_build_turn,
          .user_data = &vlm,
          .commands = commands,
          .command_count = IREE_ARRAYSIZE(commands),
      };
      status = iree_llm_cli_run(&cli, builder);
    }
    iree_llm_vision_free(vlm.vision);
    iree_llm_cli_deinitialize(&cli);
  }
  iree_llm_image_config_deinitialize(&vlm.image);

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
