// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "llm/engine.h"

#include <string.h>

#include "iree/hal/api.h"
#include "iree/modules/hal/types.h"
#include "iree/tooling/function_util.h"

//===----------------------------------------------------------------------===//
// Model
//===----------------------------------------------------------------------===//

struct iree_llm_model_t {
  iree_allocator_t host_allocator;
  // The function names are not kept: they are only valid during creation.
  iree_llm_model_options_t options;
  iree_vm_context_t *context;
  iree_hal_device_t *lead_device;
  iree_hal_allocator_t *device_allocator; // Unretained; lead_device's.
  // Retained, as prefill and decode point into it.
  iree_vm_module_t *main_module;
  // prefill_functions[0] is options.prefill_function; the others come from
  // iree_llm_model_add_prefill_function.
  iree_host_size_t prefill_function_count;
  iree_vm_function_t prefill_functions[IREE_LLM_MAX_PREFILL_FUNCTIONS];
  iree_vm_function_t decode;
  // The position the next prefill or decode runs at; 0 for a new sequence.
  iree_host_size_t position;
  // The token prefill or decode returned last, which is not in the cache
  // yet; valid if position > 0.
  int64_t last_token;
  // 0, 1, 2, ... up to max_seq_len: every cache_position argument is a prefix.
  int64_t *positions;
  // max_seq_len tokens to pad the prompt in.
  int64_t *input_ids;
};

void iree_llm_model_options_initialize(iree_llm_model_options_t *out_options) {
  *out_options = (iree_llm_model_options_t)IREE_LLM_MODEL_OPTIONS_DEFAULTS;
}

void iree_llm_model_free(iree_llm_model_t *model) {
  if (!model)
    return;
  iree_vm_module_release(model->main_module);
  iree_vm_context_release(model->context);
  iree_hal_device_release(model->lead_device);
  iree_allocator_t host_allocator = model->host_allocator;
  iree_allocator_free(host_allocator, model->input_ids);
  iree_allocator_free(host_allocator, model->positions);
  iree_allocator_free(host_allocator, model);
}

static iree_status_t iree_llm_lookup_function(iree_vm_module_t *module,
                                              iree_string_view_t name,
                                              iree_vm_function_t *out) {
  return iree_status_annotate_f(
      iree_vm_module_lookup_function_by_name(
          module, IREE_VM_FUNCTION_LINKAGE_EXPORT, name, out),
      "looking up function '%.*s'", (int)name.size, name.data);
}

iree_status_t iree_llm_model_create(iree_vm_context_t *context,
                                    iree_hal_device_t *lead_device,
                                    iree_vm_module_t *main_module,
                                    const iree_llm_model_options_t *options,
                                    iree_allocator_t host_allocator,
                                    iree_llm_model_t **out_model) {
  *out_model = NULL;
  if (!context || !lead_device || !main_module) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "a context, a lead device and a main module are "
                            "required");
  }
  if (options->max_seq_len == 0 || options->block_seq_stride == 0 ||
      options->min_prefill_blocks == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "max_seq_len, block_seq_stride and "
                            "min_prefill_blocks must be positive");
  }

  iree_llm_model_t *model = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*model), (void **)&model));
  memset(model, 0, sizeof(*model));
  model->host_allocator = host_allocator;
  model->options = *options;
  model->options.prefill_function = iree_string_view_empty();
  model->options.decode_function = iree_string_view_empty();
  model->context = context;
  iree_vm_context_retain(context);
  model->lead_device = lead_device;
  iree_hal_device_retain(lead_device);
  model->device_allocator = iree_hal_device_allocator(lead_device);
  model->main_module = main_module;
  iree_vm_module_retain(main_module);

  const iree_host_size_t max_seq_len = options->max_seq_len;
  iree_status_t status = iree_allocator_malloc_array(
      host_allocator, max_seq_len, sizeof(int64_t), (void **)&model->positions);
  if (iree_status_is_ok(status)) {
    for (iree_host_size_t i = 0; i < max_seq_len; ++i)
      model->positions[i] = (int64_t)i;
    status = iree_allocator_malloc_array(host_allocator, max_seq_len,
                                         sizeof(int64_t),
                                         (void **)&model->input_ids);
  }
  if (iree_status_is_ok(status)) {
    status = iree_llm_lookup_function(main_module, options->prefill_function,
                                      &model->prefill_functions[0]);
    model->prefill_function_count = 1;
  }
  if (iree_status_is_ok(status)) {
    status = iree_llm_lookup_function(main_module, options->decode_function,
                                      &model->decode);
  }

  if (iree_status_is_ok(status)) {
    *out_model = model;
  } else {
    iree_llm_model_free(model);
  }
  return status;
}

iree_status_t iree_llm_model_add_prefill_function(iree_llm_model_t *model,
                                                  iree_string_view_t name,
                                                  iree_host_size_t *out_index) {
  if (model->prefill_function_count == IREE_LLM_MAX_PREFILL_FUNCTIONS) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "at most %d prefill functions",
                            IREE_LLM_MAX_PREFILL_FUNCTIONS);
  }
  IREE_RETURN_IF_ERROR(iree_llm_lookup_function(
      model->main_module, name,
      &model->prefill_functions[model->prefill_function_count]));
  *out_index = model->prefill_function_count++;
  return iree_ok_status();
}

const iree_llm_model_options_t *
iree_llm_model_options(const iree_llm_model_t *model) {
  return &model->options;
}

iree_host_size_t
iree_llm_model_padded_prompt_length(const iree_llm_model_t *model,
                                    iree_host_size_t prompt_length) {
  const iree_host_size_t stride = model->options.block_seq_stride;
  iree_host_size_t blocks = iree_host_size_ceil_div(prompt_length, stride);
  blocks = iree_max(blocks, model->options.min_prefill_blocks);
  return blocks * stride;
}

iree_host_size_t iree_llm_model_position(const iree_llm_model_t *model) {
  return model->position;
}

void iree_llm_model_reset(iree_llm_model_t *model) { model->position = 0; }

static iree_status_t
iree_llm_copy_to_mapping(iree_hal_buffer_mapping_t *mapping, void *user_data) {
  const iree_const_byte_span_t *data =
      (const iree_const_byte_span_t *)user_data;
  if (mapping->contents.data_length < data->data_length) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "mapping is smaller than the tensor");
  }
  memcpy(mapping->contents.data, data->data, data->data_length);
  return iree_ok_status();
}

// Written through a host mapping of the buffer, as iree-run-module does for
// its inputs: an upload with iree_hal_device_transfer_h2d would need command
// buffer update_buffer, which the Hexagon driver does not implement.
iree_status_t iree_llm_upload_tensor(
    iree_hal_device_t *device, iree_hal_allocator_t *device_allocator,
    iree_hal_element_type_t element_type, iree_host_size_t rank,
    const iree_hal_dim_t *shape, const void *data, iree_host_size_t byte_length,
    iree_hal_buffer_view_t **out_buffer_view) {
  const iree_hal_buffer_params_t params = {
      .type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
      .usage = IREE_HAL_BUFFER_USAGE_DEFAULT,
  };
  iree_const_byte_span_t span = iree_make_const_byte_span(data, byte_length);
  return iree_hal_buffer_view_generate_buffer(
      device, device_allocator, rank, shape, element_type,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, params, iree_llm_copy_to_mapping,
      &span, out_buffer_view);
}

// Appends an i64 tensor of |shape| holding |values| to |list|.
static iree_status_t iree_llm_append_i64(iree_llm_model_t *model,
                                         iree_host_size_t rank,
                                         const iree_hal_dim_t *shape,
                                         const int64_t *values,
                                         iree_vm_list_t *list) {
  iree_host_size_t count = 1;
  for (iree_host_size_t i = 0; i < rank; ++i)
    count *= shape[i];
  iree_hal_buffer_view_t *buffer_view = NULL;
  IREE_RETURN_IF_ERROR(iree_llm_upload_tensor(
      model->lead_device, model->device_allocator, IREE_HAL_ELEMENT_TYPE_INT_64,
      rank, shape, values, count * sizeof(values[0]), &buffer_view));
  iree_vm_ref_t ref = iree_hal_buffer_view_move_ref(buffer_view);
  return iree_vm_list_push_ref_move(list, &ref);
}

// Returns the second result in |outputs| of |function|, the logits, retained
// in |out_logits|.
static iree_status_t iree_llm_take_logits(iree_string_view_t name,
                                          iree_vm_list_t *outputs,
                                          iree_hal_buffer_view_t **out_logits) {
  if (iree_vm_list_size(outputs) < 2 ||
      !iree_vm_list_get_buffer_view_assign(outputs, 1)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "'%.*s' returned no logits tensor as its second "
                            "result",
                            (int)name.size, name.data);
  }
  *out_logits = iree_vm_list_get_buffer_view_retain(outputs, 1);
  return iree_ok_status();
}

// Invokes |function| with |inputs| and waits for it to complete. Returns the
// token in the first result, an integer tensor of one element, and, if
// |out_logits| is not NULL, the logits in the second, see
// iree_llm_take_logits.
static iree_status_t iree_llm_invoke(iree_llm_model_t *model,
                                     iree_vm_function_t function,
                                     iree_vm_list_t *inputs, int64_t *out_token,
                                     iree_hal_buffer_view_t **out_logits) {
  iree_string_view_t name = iree_vm_function_name(&function);

  // An async-external function gets fences to wait on; a sync one gets none.
  iree_hal_fence_t *finish_fence = NULL;
  IREE_RETURN_IF_ERROR(
      iree_tooling_append_async_fences(inputs, function, model->lead_device,
                                       /*wait_fence=*/NULL, &finish_fence));

  iree_vm_list_t *outputs = NULL;
  iree_status_t status = iree_vm_list_create(
      iree_vm_make_undefined_type_def(), 2, model->host_allocator, &outputs);
  if (iree_status_is_ok(status)) {
    status = iree_status_annotate_f(
        iree_vm_invoke(model->context, function, IREE_VM_INVOCATION_FLAG_NONE,
                       /*policy=*/NULL, inputs, outputs, model->host_allocator),
        "invoking '%.*s'", (int)name.size, name.data);
  }
  if (iree_status_is_ok(status) && finish_fence) {
    status = iree_hal_fence_wait(finish_fence, iree_infinite_timeout(),
                                 IREE_ASYNC_WAIT_FLAG_NONE);
  }
  iree_hal_fence_release(finish_fence);

  iree_hal_buffer_view_t *token_view = NULL;
  if (iree_status_is_ok(status)) {
    token_view = iree_vm_list_get_buffer_view_assign(outputs, 0);
    if (!token_view) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "'%.*s' returned no tensor as its first result",
                                (int)name.size, name.data);
    }
  }
  if (iree_status_is_ok(status)) {
    iree_hal_element_type_t type =
        iree_hal_buffer_view_element_type(token_view);
    iree_device_size_t element_size = iree_hal_element_dense_byte_count(type);
    if (!iree_hal_element_numerical_type_is_integer(type) ||
        (element_size != 4 && element_size != 8) ||
        iree_hal_buffer_view_element_count(token_view) != 1) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "'%.*s' must return the next token as one i32 or i64 element",
          (int)name.size, name.data);
    }
    if (iree_status_is_ok(status)) {
      union {
        int32_t i32;
        int64_t i64;
      } value = {0};
      status = iree_hal_device_transfer_d2h(
          model->lead_device, iree_hal_buffer_view_buffer(token_view), 0,
          &value, element_size, IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT,
          iree_infinite_timeout());
      *out_token = element_size == 4 ? value.i32 : value.i64;
    }
  }
  if (iree_status_is_ok(status) && out_logits) {
    status = iree_llm_take_logits(name, outputs, out_logits);
  }
  // Releases the remaining results unread, e.g. prefill's logits if not
  // asked for.
  iree_vm_list_release(outputs);
  return status;
}

// Returns whether a prompt of |prefill_length| tokens, padded, fits in
// max_seq_len after the current position.
static bool iree_llm_fits(const iree_llm_model_t *model,
                          iree_host_size_t prefill_length) {
  return iree_llm_model_padded_prompt_length(model, prefill_length) <=
         model->options.max_seq_len - model->position;
}

// Returns OUT_OF_RANGE if a prompt of |prefill_length| tokens, padded, does
// not fit in max_seq_len after the current position.
static iree_status_t iree_llm_check_fits(const iree_llm_model_t *model,
                                         iree_host_size_t prefill_length) {
  if (!iree_llm_fits(model, prefill_length)) {
    const iree_host_size_t max_seq_len = model->options.max_seq_len;
    const iree_host_size_t padded_length =
        iree_llm_model_padded_prompt_length(model, prefill_length);
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "a prefill of %zu tokens, %zu padded to a "
                            "multiple of block_seq_stride=%zu, does not fit "
                            "in max_seq_len=%zu after position %zu",
                            prefill_length, padded_length,
                            model->options.block_seq_stride, max_seq_len,
                            model->position);
  }
  return iree_ok_status();
}

// iree_llm_model_prefill with prefill function |function_index| on |prefix|
// followed by |prompt|, so that iree_llm_generate can put the last token in
// front of a prompt without copying it.
static iree_status_t
iree_llm_prefill_tokens(iree_llm_model_t *model,
                        iree_host_size_t function_index, const int64_t *prefix,
                        iree_host_size_t prefix_length, const int64_t *prompt,
                        iree_host_size_t prompt_length, int64_t pad_token,
                        iree_vm_list_t *extra_inputs, int64_t *out_token,
                        iree_hal_buffer_view_t **out_logits) {
  if (out_logits)
    *out_logits = NULL;
  if (function_index >= model->prefill_function_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "no prefill function %zu; the model has %zu",
                            function_index, model->prefill_function_count);
  }
  const iree_host_size_t prefill_length = prefix_length + prompt_length;
  if (prefill_length == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "the prompt has no tokens");
  }
  IREE_RETURN_IF_ERROR(iree_llm_check_fits(model, prefill_length));
  const iree_host_size_t start = model->position;
  const iree_host_size_t padded_length =
      iree_llm_model_padded_prompt_length(model, prefill_length);

  int64_t *input_ids = model->input_ids;
  if (prefix_length)
    memcpy(input_ids, prefix, prefix_length * sizeof(int64_t));
  memcpy(input_ids + prefix_length, prompt, prompt_length * sizeof(int64_t));
  for (iree_host_size_t i = prefill_length; i < padded_length; ++i) {
    input_ids[i] = pad_token;
  }
  const int64_t input_length = (int64_t)prefill_length - 1;

  const iree_host_size_t extra_count =
      extra_inputs ? iree_vm_list_size(extra_inputs) : 0;
  iree_vm_list_t *inputs = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_list_create(iree_vm_make_undefined_type_def(),
                                           3 + extra_count,
                                           model->host_allocator, &inputs));
  const iree_hal_dim_t input_ids_shape[2] = {1, padded_length};
  const iree_hal_dim_t positions_shape[1] = {start + padded_length};
  const iree_hal_dim_t input_length_shape[1] = {1};
  iree_status_t status =
      iree_llm_append_i64(model, 2, input_ids_shape, input_ids, inputs);
  if (iree_status_is_ok(status)) {
    status = iree_llm_append_i64(model, 1, positions_shape, model->positions,
                                 inputs);
  }
  if (iree_status_is_ok(status)) {
    status = iree_llm_append_i64(model, 1, input_length_shape, &input_length,
                                 inputs);
  }
  for (iree_host_size_t i = 0; i < extra_count && iree_status_is_ok(status);
       ++i) {
    iree_vm_variant_t value = iree_vm_variant_empty();
    status = iree_vm_list_get_variant_assign(extra_inputs, i, &value);
    if (iree_status_is_ok(status))
      status = iree_vm_list_push_variant_retain(inputs, &value);
  }
  if (iree_status_is_ok(status)) {
    // On failure, the sequence stays as it was: prefill writes the cache only
    // from start on, which is rewritten before it is read again.
    status = iree_llm_invoke(model, model->prefill_functions[function_index],
                             inputs, out_token, out_logits);
  }
  iree_vm_list_release(inputs);
  if (iree_status_is_ok(status)) {
    model->position = start + prefill_length;
    model->last_token = *out_token;
  }
  return status;
}

iree_status_t
iree_llm_model_prefill(iree_llm_model_t *model, const int64_t *prompt,
                       iree_host_size_t prompt_length, int64_t pad_token,
                       iree_vm_list_t *extra_inputs, int64_t *out_token,
                       iree_hal_buffer_view_t **out_logits) {
  return iree_llm_prefill_tokens(model, /*function_index=*/0, /*prefix=*/NULL,
                                 /*prefix_length=*/0, prompt, prompt_length,
                                 pad_token, extra_inputs, out_token,
                                 out_logits);
}

iree_status_t iree_llm_model_decode(iree_llm_model_t *model, int64_t token,
                                    int64_t *out_token) {
  const iree_host_size_t position = model->position;
  if (position == 0) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "decode needs a prefill first");
  }
  if (position >= model->options.max_seq_len) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "the KV cache is full at max_seq_len=%zu tokens",
                            model->options.max_seq_len);
  }

  iree_vm_list_t *inputs = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_list_create(iree_vm_make_undefined_type_def(), 2,
                                           model->host_allocator, &inputs));
  const iree_hal_dim_t input_ids_shape[2] = {1, 1};
  const iree_hal_dim_t positions_shape[1] = {position + 1};
  iree_status_t status =
      iree_llm_append_i64(model, 2, input_ids_shape, &token, inputs);
  if (iree_status_is_ok(status)) {
    status = iree_llm_append_i64(model, 1, positions_shape, model->positions,
                                 inputs);
  }
  if (iree_status_is_ok(status)) {
    status = iree_llm_invoke(model, model->decode, inputs, out_token,
                             /*out_logits=*/NULL);
  }
  iree_vm_list_release(inputs);
  if (iree_status_is_ok(status)) {
    ++model->position;
    model->last_token = *out_token;
  }
  return status;
}

//===----------------------------------------------------------------------===//
// Generation
//===----------------------------------------------------------------------===//

const char *iree_llm_stop_reason_string(iree_llm_stop_reason_t reason) {
  switch (reason) {
  case IREE_LLM_STOP_REASON_MAX_NEW_TOKENS:
    return "max_new_tokens reached";
  case IREE_LLM_STOP_REASON_STOP_TOKEN:
    return "stop token";
  case IREE_LLM_STOP_REASON_MAX_SEQ_LEN:
    return "max_seq_len reached";
  case IREE_LLM_STOP_REASON_CALLBACK:
    return "stopped by caller";
  default:
    return "unknown";
  }
}

// The number of tokens iree_llm_generate puts in front of a prompt: the last
// token when continuing a sequence, none when starting one.
static iree_host_size_t
iree_llm_generate_prefix_length(const iree_llm_model_t *model) {
  return model->position > 0 ? 1 : 0;
}

bool iree_llm_generate_prompt_fits(const iree_llm_model_t *model,
                                   iree_host_size_t prompt_length) {
  return iree_llm_fits(model,
                       iree_llm_generate_prefix_length(model) + prompt_length);
}

static bool iree_llm_is_stop_token(const iree_llm_generate_params_t *params,
                                   int64_t token) {
  for (iree_host_size_t i = 0; i < params->stop_token_count; ++i) {
    if (params->stop_tokens[i] == token)
      return true;
  }
  return false;
}

iree_status_t iree_llm_generate(iree_llm_model_t *model, const int64_t *prompt,
                                iree_host_size_t prompt_length,
                                const iree_llm_generate_params_t *params,
                                iree_llm_token_callback_t callback,
                                iree_llm_generate_stats_t *out_stats,
                                iree_hal_buffer_view_t **out_prefill_logits) {
  memset(out_stats, 0, sizeof(*out_stats));
  if (out_prefill_logits)
    *out_prefill_logits = NULL;
  const iree_host_size_t prefix_length = iree_llm_generate_prefix_length(model);
  out_stats->prompt_length = prompt_length;
  out_stats->start_position = model->position;
  out_stats->prefill_length = prefix_length + prompt_length;
  out_stats->padded_length =
      iree_llm_model_padded_prompt_length(model, out_stats->prefill_length);
  out_stats->stop_reason = IREE_LLM_STOP_REASON_MAX_NEW_TOKENS;
  if (prompt_length == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "the prompt has no tokens");
  }
  const iree_host_size_t max_seq_len = model->options.max_seq_len;
  IREE_RETURN_IF_ERROR(iree_llm_check_fits(model, out_stats->prefill_length));
  if (params->max_new_tokens == 0)
    return iree_ok_status();

  int64_t token = 0;
  const iree_time_t prefill_start = iree_time_now();
  iree_status_t status = iree_llm_prefill_tokens(
      model, params->prefill_function, &model->last_token, prefix_length,
      prompt, prompt_length, params->pad_token, params->prefill_inputs, &token,
      out_prefill_logits);
  out_stats->prefill_duration = iree_time_now() - prefill_start;
  while (iree_status_is_ok(status)) {
    if (iree_llm_is_stop_token(params, token)) {
      out_stats->stop_reason = IREE_LLM_STOP_REASON_STOP_TOKEN;
      break;
    }
    ++out_stats->generated_count;
    bool stop = false;
    status = callback.fn(callback.user_data, token, &stop);
    if (!iree_status_is_ok(status))
      break;
    if (stop) {
      out_stats->stop_reason = IREE_LLM_STOP_REASON_CALLBACK;
      break;
    }
    if (out_stats->generated_count == params->max_new_tokens)
      break;
    if (iree_llm_model_position(model) >= max_seq_len) {
      out_stats->stop_reason = IREE_LLM_STOP_REASON_MAX_SEQ_LEN;
      break;
    }
    // Only the decode itself is timed, not the callback or the checks.
    const iree_time_t decode_start = iree_time_now();
    status = iree_llm_model_decode(model, token, &token);
    out_stats->decode_duration += iree_time_now() - decode_start;
    ++out_stats->decode_steps;
  }
  return status;
}
