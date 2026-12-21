# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""microsoft/resnet-50 with two bottleneck blocks in stages 0-2 and all three in stage 3.

The 4 stages have 3, 4, 6 and 3 bottleneck blocks. In every stage, block 0 has
the projection shortcut (and the stride, for stages 1-3) and the other blocks
have an identity shortcut. Each stage has its own shapes, so none can be
dropped. Blocks 0 and 1 give each stage both kinds of block, and the step from
block 0 to a regular block. Stage 3 also keeps its last block, which is
followed by the pooling and classifier and compiles to a kernel of its own.
(test_dispatch_set.py checks that this has every executable the full model has.)
"""

import torch

from integration_tests.models.layer_subset import load_parent

PARENT = "microsoft/resnet-50"
_KEEP = ((0, 1), (0, 1), (0, 1), (0, 1, 2))


def get_model() -> torch.nn.Module:
    model = load_parent(PARENT).get_model()
    config = model.config
    stages = model.resnet.encoder.stages
    for stage, keep in zip(stages, _KEEP):
        stage.layers = torch.nn.Sequential(*(stage.layers[i] for i in keep))
    config.depths = [len(keep) for keep in _KEEP]
    return model
