# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""A softmax over rows of 4096 in a rank-3 f32 tensor.

The VTCM tile must not cover several batches of a few rows each: such a slice
is strided only in an outer dimension, which is not lowered to a DMA, so the
VTCM tile search keeps one batch per tile.
"""

import torch


class Softmax(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(x, dim=-1)


def get_model() -> torch.nn.Module:
    return Softmax()
