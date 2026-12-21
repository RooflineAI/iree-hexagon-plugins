# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Swaps the outer two dimensions of a [1024, 16, 72] f16 tensor.

Each VTCM tile reads a slab of whole 72-element rows and writes it to rows
that are strided in two dimensions, which only the pipelined DMA path takes
as a single DMA.
"""

import torch


class Transpose(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(0, 1).contiguous()


def get_model() -> torch.nn.Module:
    return Transpose()
