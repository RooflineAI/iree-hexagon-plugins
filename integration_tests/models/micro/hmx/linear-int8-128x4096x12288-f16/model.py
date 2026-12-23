# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import torch

from integration_tests.models.quantization import quantize_int8


def get_model() -> torch.nn.Module:
    torch.manual_seed(0)
    # A child module, as torchao does not unwrap the weight of a root Linear.
    model = torch.nn.Sequential(
        torch.nn.Linear(12288, 4096, bias=False, dtype=torch.float16)
    )
    return quantize_int8(model)
