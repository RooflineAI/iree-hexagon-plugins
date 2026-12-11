#!/usr/bin/env python3
# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import sys
from pathlib import Path

import pytest
from elftools.elf.elffile import ELFFile
from elftools.elf.sections import SymbolTableSection

SYMBOLS = [
    "hexagon_runtime_dma_start",
    "hexagon_runtime_dma2d_start",
    "hexagon_runtime_dma2d_start_counted",
    "hexagon_runtime_dma2d_start_now",
    "hexagon_runtime_dma_finish",
    "hexagon_runtime_dma_wait",
    "hexagon_runtime_alloc_1d_dsp",
    "hexagon_runtime_free_1d_dsp",
    "hexagon_runtime_copy_dsp",
    "hexagon_runtime_vtcm_alloc",
    "hexagon_runtime_vtcm_shared",
    "hexagon_runtime_vtcm_persistent",
    "hexagon_runtime_workgroup_stage",
    "hexagon_runtime_ring_dma_start",
    "hexagon_runtime_workgroup_dma_save",
    "hexagon_runtime_workgroup_dma_await",
    "hexagon_runtime_workgroup_wait",
    "hexagon_runtime_workgroup_publish",
    "hexagon_runtime_workgroup_rebase",
    "hexagon_runtime_returned_add",
    "hexagon_runtime_returned_wait",
    "hexagon_runtime_vtcm_view",
    "hexagon_runtime_workgroup_level",
    "hexagon_runtime_workgroup_prepare_now",
    "hexagon_runtime_workgroup_prepare_late",
    "hexagon_runtime_workgroup_prepared",
    "hexagon_runtime_hmx_setup_read_f16",
    "hexagon_runtime_hmx_matmul_grid_f16",
    "hexagon_runtime_hmx_matmul_grid_f16_start",
    "hexagon_runtime_hmx_matmul_pairs_grid_f16",
    "hexagon_runtime_hmx_matmul_grid_a16",
    "hexagon_runtime_hmx_matmul_grid_a16_start",
    "hexagon_runtime_hmx_await",
    "hexagon_runtime_memref_copy",
    "hexagon_runtime_profiler_zone_begin",
    "hexagon_runtime_profiler_zone_end",
    "hexagon_runtime_zone_begin",
    "hexagon_runtime_zone_end",
    "hexagon_runtime_call_end",
    "hexagon_runtime_coro_alloc",
    "hexagon_runtime_coro_free",
    "hexagon_runtime_thread_group_create",
    "hexagon_runtime_thread_execute",
    "hexagon_runtime_thread_await_all",
    "mlirAsyncRuntimeAddRef",
    "mlirAsyncRuntimeDropRef",
    "mlirAsyncRuntimeCreateToken",
    "mlirAsyncRuntimeEmplaceToken",
    "mlirAsyncRuntimeIsTokenError",
    "mlirAsyncRuntimeAwaitToken",
    "mlirAsyncRuntimeAddTokenToGroup",
    "mlirAsyncRuntimeIsGroupError",
    "hexkl_matmul_f16f16_f32",
    "hexkl_matmul_f16f16_f32_scratch_bytes",
    "hexkl_matmul_f16f16_f32_with_scratch",
    "hexkl_micro_hmx_config_size",
    "hexkl_micro_hmx_mm_f16",
    "iree_hexagon_hmx_acc_setup_read_f16",
    "iree_hexagon_hmx_acc_clear_f16",
    "iree_hexagon_hmx_pack_f16",
    "iree_hexagon_hmx_pack_transposed_f16",
    "iree_hexagon_hmx_unpack_acc_f16_to_f32",
    "iree_hexagon_hmx_unpack_acc_f16_to_f16",
    "iree_hexagon_hmx_unpack_store_f16_to_f32",
    "iree_hexagon_hmx_mma_f16",
    "iree_hexagon_hmx_acc_read_f16",
    "iree_hexagon_hmx_matmul_grid_f16",
    "iree_hexagon_hmx_matmul_pairs_grid_f16",
    "iree_hexagon_hmx_matmul_grid_a16",
    "iree_hexagon_hmx_pack_strided_f16",
]


def exported_symbols(path: Path) -> set[str]:
    with path.open("rb") as file:
        elf = ELFFile(file)
        section = elf.get_section_by_name(".dynsym")
        if not isinstance(section, SymbolTableSection):
            return set()

        result = set()
        for symbol in section.iter_symbols():
            if not symbol.name:
                continue
            if (
                symbol.entry.st_shndx != "SHN_UNDEF"
                and symbol["st_info"]["bind"] in ("STB_GLOBAL", "STB_WEAK")
                and symbol["st_other"]["visibility"] in ("STV_DEFAULT", "STV_PROTECTED")
            ):
                result.add(symbol.name)
    return result


def test_dsp_runtime_exports(runtime_so: Path) -> None:
    exported = exported_symbols(runtime_so)
    # ignore additional symbols
    exported &= set(SYMBOLS)
    assert sorted(exported) == sorted(SYMBOLS), "missing exported DSP runtime symbols"


if __name__ == "__main__":
    args = sys.argv[1:]
    sys.exit(pytest.main([__file__, "-vv"] + args))
