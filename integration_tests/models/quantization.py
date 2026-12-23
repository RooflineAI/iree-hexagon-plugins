# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Quantization with torchao, for a `model.py` to call in `get_model()`."""

import torch
from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_
from torchao.utils import unwrap_tensor_subclass


def quantize_int8(model: torch.nn.Module) -> torch.nn.Module:
    """Quantize the model's linear layers to int8, in place, and return it.

    int8 weights, symmetric per output channel, and int8 activations, symmetric
    per token and quantized at runtime inside the exported graph. The matmul is
    int8 x int8 -> int32. Everything else keeps its dtype.
    """
    quantize_(model, Int8DynamicActivationInt8WeightConfig())
    # Store each quantized weight as its plain int8 and scale tensors: a
    # weights archive cannot hold torchao's tensor subclasses.
    unwrap_tensor_subclass(model)
    return model
