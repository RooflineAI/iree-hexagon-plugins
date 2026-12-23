# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""A host test of `compare_dispatches.py`'s fingerprints, on hand-written dumps."""

from __future__ import annotations

from pathlib import Path

import pytest

from integration_tests.tools.compare_dispatches import (
    Comparison,
    normalize,
    read_executables,
)

pytestmark = pytest.mark.host

_EXECUTABLE = """\
hal.executable public @{fn}$async_dispatch_{n} {{
  hal.executable.variant public @hexagon target(#executable_target) {{
    hal.executable.export public @{fn}$async_dispatch_{n}_matmul_like_{shape}_f16xf16xf32 ordinal(0) layout(#pipeline_layout) count(%arg0: !hal.device) -> (index, index, index) {{
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }} loc({loc})
    builtin.module {{
      func.func @{fn}$async_dispatch_{n}_matmul_like_{shape}_f16xf16xf32() attributes {{translation_info = #translation}} {{
        return
      }}
    }}
  }}
}}
"""


def _write(directory: Path, name: str, **fields: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.mlir").write_text(_EXECUTABLE.format(**fields))


def test_names_and_locations_do_not_count(tmp_path: Path) -> None:
    full, reduced = tmp_path / "full", tmp_path / "reduced"
    _write(full, "a", fn="main", n="3", shape="128x64x64", loc='"model.py":10:2')
    _write(full, "b", fn="main", n="7", shape="128x64x256", loc='"model.py":12:2')
    # The same two executables, numbered and located differently.
    _write(reduced, "x", fn="main", n="0", shape="128x64x256", loc='"model.py":99:1')
    _write(reduced, "y", fn="prefill", n="12", shape="128x64x64", loc="unknown")

    comparison = Comparison(
        "full", "reduced", read_executables(full), read_executables(reduced)
    )

    assert len(comparison.full_executables) == 2
    assert comparison.missing == []
    assert comparison.extra == []


def test_reports_missing_executable_by_label(tmp_path: Path) -> None:
    full, reduced = tmp_path / "full", tmp_path / "reduced"
    _write(full, "a", fn="main", n="3", shape="128x64x64", loc="unknown")
    _write(full, "b", fn="main", n="7", shape="128x64x256", loc="unknown")
    _write(reduced, "x", fn="main", n="0", shape="128x64x64", loc="unknown")
    #  missing what is b in full

    comparison = Comparison(
        "full", "reduced", read_executables(full), read_executables(reduced)
    )

    assert [e.label for e in comparison.missing] == [
        "matmul_like_128x64x256_f16xf16xf32"
    ]


def test_same_count_different_executables(tmp_path: Path) -> None:
    full, reduced = tmp_path / "full", tmp_path / "reduced"
    _write(full, "a", fn="main", n="3", shape="128x64x64", loc="unknown")
    _write(full, "b", fn="main", n="7", shape="128x64x256", loc="unknown")
    # missing b add y
    _write(reduced, "x", fn="main", n="0", shape="128x64x64", loc="unknown")
    _write(reduced, "y", fn="main", n="1", shape="128x64x512", loc="unknown")

    comparison = Comparison(
        "full", "reduced", read_executables(full), read_executables(reduced)
    )

    assert len(comparison.full_executables) == len(comparison.reduced_executables)
    assert [e.label for e in comparison.missing] == [
        "matmul_like_128x64x256_f16xf16xf32"
    ]
    assert [e.label for e in comparison.extra] == ["matmul_like_128x64x512_f16xf16xf32"]


_OFFSETS_AS_CONSTANTS = """\
      func.func @main$async_dispatch_4_matmul_1x256x1024_f16xf16xf32() {
        %c5888 = arith.constant 5888 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#b]>) binding(0) alignment(128) offset(%c5888) : !t
        %1 = iree_tensor_ext.dispatch.tensor.load %0 : !t -> tensor<1x256xf16>
        return
      }
"""
_OFFSETS_PASSED_IN = """\
      func.func @main$async_dispatch_9_matmul_1x256x1024_f16xf16xf32() {
        %0 = hal.interface.constant.load layout(<constants = 1, bindings = [#b]>) ordinal(0) : i32
        %1 = arith.index_castui %0 : i32 to index
        %2 = util.assume.int
            %1[<umin = 5888, umax = 5888, udiv = 5888>, <umin = 6912, umax = 6912, udiv = 6912>]
          : index
        %3 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#b]>) binding(0) alignment(128) offset(%2) : !t
        %4 = iree_tensor_ext.dispatch.tensor.load %3 : !t -> tensor<1x256xf16>
        return
      }
"""


def test_offsets_passed_in_or_constant_match(tmp_path: Path) -> None:
    # The parent calls the executable at two offsets and passes them in; the
    # reduced entry calls it at one, which the compiler folds into a constant.
    # do difference except for this offset
    full, reduced = tmp_path / "full", tmp_path / "reduced"
    full.mkdir()
    reduced.mkdir()
    (full / "a.mlir").write_text(_OFFSETS_PASSED_IN)
    (reduced / "a.mlir").write_text(_OFFSETS_AS_CONSTANTS)

    comparison = Comparison(
        "full", "reduced", read_executables(full), read_executables(reduced)
    )

    assert comparison.missing == []


# constant is used as offset and in kernel
_SHARED_CONSTANT = """\
      func.func @main$async_dispatch_2_matmul_1x256x1024_f16xf16xf32() {{
        %c{n} = arith.constant {n} : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#b]>) binding(0) alignment(64) offset(%c{n}) : !t
        %1 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [%c{n}], sizes = [256], strides = [1] : !t -> tensor<256xf16>
        return
      }}
"""


def test_constant_used_as_offset_and_value_counts(tmp_path: Path) -> None:
    # The constant is an offset, but also where the executable reads: two
    # executables that differ in it compute differently.
    full, reduced = tmp_path / "full", tmp_path / "reduced"
    full.mkdir()
    reduced.mkdir()
    (full / "a.mlir").write_text(_SHARED_CONSTANT.format(n=64))
    (reduced / "a.mlir").write_text(_SHARED_CONSTANT.format(n=128))

    comparison = Comparison(
        "full", "reduced", read_executables(full), read_executables(reduced)
    )

    assert len(comparison.missing) == 1
    # Only the offset operand goes; the constant and its other use stay.
    normalized = normalize(_SHARED_CONSTANT.format(n=64))
    # constant stays as its used in kernel
    assert "%c64 = arith.constant 64 : index" in normalized
    assert "offset(?)" in normalized


def test_same_constant_used_as_offset_and_value_matches(tmp_path: Path) -> None:
    # The same executable, with the same shared constant, in both.
    full, reduced = tmp_path / "full", tmp_path / "reduced"
    full.mkdir()
    reduced.mkdir()
    (full / "a.mlir").write_text(_SHARED_CONSTANT.format(n=64))
    (reduced / "a.mlir").write_text(_SHARED_CONSTANT.format(n=64))

    comparison = Comparison(
        "full", "reduced", read_executables(full), read_executables(reduced)
    )
    normalized = normalize(_SHARED_CONSTANT.format(n=64))
    # constant stays as its used in kernel
    assert "%c64 = arith.constant 64 : index" in normalized
    assert "offset(?)" in normalized

    # since constants are same: dispatches are same
    assert comparison.missing == []
    assert comparison.extra == []


# e.g. a dispatch that is called with several different offsets
_OFFSET_ASSUMED_IN_ONE_LINE = """\
      func.func @main$async_dispatch_9_matmul_1x256x1024_f16xf16xf32() {
        %0 = hal.interface.constant.load layout(<constants = 1, bindings = [#b]>) ordinal(0) : i32
        %1 = arith.index_castui %0 : i32 to index
        %2 = util.assume.int %1<umin = 5888, umax = 6912, udiv = 1024> : index
        %3 = hal.interface.workgroup.id[0] : index
        %4 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#b]>) binding(0) alignment(128) offset(%2) : !t
        %5 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [%3], sizes = [256], strides = [1] : !t -> tensor<256xf16>
        return
      }
"""
# same one, if we only call with one offset: offset is folded into a constant
_OFFSET_FOLDED = """\
      func.func @main$async_dispatch_4_matmul_1x256x1024_f16xf16xf32() {
        %c5888 = arith.constant 5888 : index
        %0 = hal.interface.workgroup.id[0] : index
        %1 = hal.interface.binding.subspan layout(<bindings = [#b]>) binding(0) alignment(128) offset(%c5888) : !t
        %2 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [%0], sizes = [256], strides = [1] : !t -> tensor<256xf16>
        return
      }
"""


def test_one_line_assume_keeps_the_ops_after_it() -> None:
    # The op after a one-line `util.assume.int` is not part of it.
    assert normalize(_OFFSET_ASSUMED_IN_ONE_LINE) == normalize(_OFFSET_FOLDED)
    assert "hal.interface.workgroup.id" in normalize(_OFFSET_ASSUMED_IN_ONE_LINE)


_WITHOUT_BINDING = """\
      func.func @main$async_dispatch_1_fill() {
        %cst = arith.constant 1.0 : f32
        %0 = arith.addf %cst, %cst : f32
        return
      }
"""


def test_function_without_binding_is_unchanged() -> None:
    # Only the dispatch symbol is renamed; nothing is dropped or reordered.
    expected = _WITHOUT_BINDING.replace("main$async_dispatch_1", "dispatch")
    assert normalize(_WITHOUT_BINDING) == expected.rstrip("\n")


def test_function_end_found_with_locations() -> None:
    # Printed with locations, a function's closing brace has a `loc(...)`.
    # The second function must still get its own prologue cleanup.
    def two_functions(first: str, second: str) -> str:
        return (first + second).replace("      }\n", "      } loc(#loc1)\n")

    assert normalize(
        two_functions(_OFFSETS_AS_CONSTANTS, _OFFSETS_PASSED_IN)
    ) == normalize(two_functions(_OFFSETS_AS_CONSTANTS, _OFFSETS_AS_CONSTANTS))


def test_empty_dump_directory_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no executables dumped"):
        read_executables(tmp_path)


_DYNAMIC = """\
      func.func @main$async_dispatch_5_matmul_Dx1024_f16xf16xf32() {{
{offset}        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#b]>) ordinal(1) : i32
        %2 = arith.index_castui %1 : i32 to index
        %3 = util.assume.int %2<umin = 1, umax = 4096, udiv = {udiv}> : index
        %4 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#b]>) binding(0) alignment(128) offset({operand}) : !t{{%3}}
        %5 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0], sizes = [%3], strides = [1] : !t{{%3}} -> tensor<?xf16>
        return
      }}
"""
# The offset as one i32 push constant, or as a 64-bit one assembled from two.
_OFFSET_32 = """\
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#b]>) ordinal(0) : i32
        %o = arith.index_castui %0 : i32 to index
"""
_OFFSET_64 = """\
        %c32_i64 = arith.constant 32 : i64
        %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#b]>) ordinal(0) : i32
        %9 = hal.interface.constant.load layout(<constants = 3, bindings = [#b]>) ordinal(2) : i32
        %10 = arith.extui %0 : i32 to i64
        %11 = arith.extui %9 : i32 to i64
        %12 = arith.shli %11, %c32_i64 : i64
        %13 = arith.ori %10, %12 : i64
        %o = arith.index_castui %13 : i64 to index
"""
_OFFSET_CONSTANT = """\
        %c5888 = arith.constant 5888 : index
"""


def _dynamic(offset: str, operand: str, udiv: int = 16) -> str:
    return normalize(_DYNAMIC.format(offset=offset, operand=operand, udiv=udiv))


def test_dynamic_dimension_stays_offset_goes() -> None:
    # The offset's push constants go,
    #  the dimension's push constant and range stay.
    folded = _dynamic(_OFFSET_CONSTANT, "%c5888")
    assert _dynamic(_OFFSET_32, "%o") == folded
    assert _dynamic(_OFFSET_64, "%o") == folded
    assert "udiv = 16" in folded
    assert "hal.interface.constant.load" in folded


def test_dynamic_dimension_range_counts() -> None:
    assert _dynamic(_OFFSET_CONSTANT, "%c5888", udiv=16) != _dynamic(
        _OFFSET_CONSTANT, "%c5888", udiv=1
    )


# The parent passes the offset in, assumed together with the dimension.
_SHARED_ASSUME = """\
      func.func @main$async_dispatch_13_slow_memcpy() {
        %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#b]>) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#b]>) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %4:2 = util.assume.int
            %2[<umin = 0, umax = 0>, <umin = 61440, umax = 61440, udiv = 61440>],
            %3<umin = 0, umax = 127>
          : index, index
        %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#b]>) binding(0) alignment(128) offset(%4#0) : !t
        %6 = iree_tensor_ext.dispatch.workload.ordinal %4#1, 0 : index
        return
      }
"""
# The reduced entry has one call site: the offset is a constant, and the
# dimension is the only push constant.
_DIMENSION_ONLY = """\
      func.func @main$async_dispatch_2_slow_memcpy() {
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(<constants = 1, bindings = [#b]>) ordinal(0) : i32
        %1 = arith.index_castui %0 : i32 to index
        %2 = util.assume.int %1<umin = 0, umax = 127> : index
        %3 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#b]>) binding(0) alignment(128) offset(%c0) : !t
        %4 = iree_tensor_ext.dispatch.workload.ordinal %2, 0 : index
        return
      }
"""


def test_shared_assume_keeps_only_the_dimension() -> None:
    assert normalize(_SHARED_ASSUME) == normalize(_DIMENSION_ONLY)
    assert "umax = 127" in normalize(_SHARED_ASSUME)
    assert "61440" not in normalize(_SHARED_ASSUME)


_DIMENSION_RANGES = """\
      func.func @main$async_dispatch_22_elementwise_D_f16xf32() {{
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(<constants = 1, bindings = [#b]>) ordinal(0) : i32
        %1 = arith.index_castui %0 : i32 to index
        %2 = util.assume.int
            %1{ranges}
          : index
        %3 = hal.interface.binding.subspan layout(<constants = 1, bindings = [#b]>) binding(0) alignment(128) offset(%c0) : !t
        %4 = iree_tensor_ext.dispatch.workload.ordinal %2, 0 : index
        return
      }}
"""


def test_dimension_ranges_per_call_site_count_once() -> None:
    # The parent has more call sites with the same ranges than the reduced
    # entry; which ranges there are still counts.
    short, long = "<umin = 1, umax = 64>", "<umin = 1, umax = 128, udiv = 16>"

    def ranges(*entries: str) -> str:
        return normalize(_DIMENSION_RANGES.format(ranges=f"[{', '.join(entries)}]"))

    single = normalize(_DIMENSION_RANGES.format(ranges=short))
    assert ranges(short, short, short) == single
    assert ranges(short, long, short, long) == ranges(long, short)
    assert ranges(short, long) != single


_WEIGHT_AND_BIAS = """\
      func.func @main$async_dispatch_12_matmul_256x1024x1024_f16xf16xf32() {{
        %c0 = arith.constant 0 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [{layout}]>) binding(0) alignment(128) offset(%c0) flags("ReadOnly|Indirect") : !in
        %1 = hal.interface.binding.subspan layout(<bindings = [{layout}]>) binding(1) alignment(128) offset(%c0) flags("ReadOnly|Constant") : !weight
        %2 = hal.interface.binding.subspan layout(<bindings = [{layout}]>) binding({bias}) alignment(128) offset(%c0) flags("ReadOnly|Constant") : !bias
        return
      }}
"""


def test_weight_and_bias_in_one_or_two_buffers_match() -> None:
    # Packed into buffers of a maximum size, a weight and its bias share one
    # buffer or not depending on where the boundaries fall.
    one = normalize(_WEIGHT_AND_BIAS.format(layout="#in, #const", bias=1))
    two = normalize(_WEIGHT_AND_BIAS.format(layout="#in, #const, #const", bias=2))
    assert one == two
    assert 'flags("ReadOnly|Constant") : !bias' in one


_SLICE = """\
func.func @layer() {{
  %c0 = arith.constant 0 : index
  %0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x128x35x256x{element}>>
  %1 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, {layer}, {column}], sizes = [1, 128, 1, 256], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x128x35x256x{element}>> -> tensor<128x256x{element}>
  return
}}
"""


def _slice(layer: int, column: int = 0, element: str = "f16") -> str:
    return normalize(_SLICE.format(layer=layer, column=column, element=element))


def test_aligned_slice_offset_does_not_count() -> None:
    # Each layer reads its slice of a tensor all layers share: 256 f16 = 512 bytes.
    assert _slice(0) == _slice(8) == _slice(34)
    assert "offsets = [?]" in _slice(8)


def test_unaligned_slice_offset_counts() -> None:
    # 1 element of f16 is 2 bytes.
    assert _slice(0, column=1) != _slice(0, column=2)
    assert "offsets = [0, 0, 0, 1]" in _slice(0, column=1)
    # A layer of i8 is 256 bytes.
    assert _slice(1, element="i8") != _slice(2, element="i8")
    # 3 elements of i1 are not a whole number of bytes.
    assert "offsets = [0, 0, 0, 3]" in _slice(0, column=3, element="i1")


def test_slice_alignment_with_dynamic_prompt_length() -> None:
    def dynamic(layer: int, column: int = 0) -> str:
        text = _SLICE.format(layer=layer, column=column, element="f16")
        return normalize(text.replace("1x128x35", "1x?x35"))

    assert dynamic(2) == dynamic(4)
    assert dynamic(2) != _slice(2)
    assert dynamic(2, column=1) != dynamic(4, column=1)


def test_slice_with_dynamic_stride_keeps_offset() -> None:
    def dynamic(layer: int) -> str:
        text = _SLICE.format(layer=layer, column=0, element="f16")
        return normalize(text.replace("35x256", "35x?"))

    assert dynamic(2) != dynamic(4)
    assert "offsets = [0, 0, 2, 0]" in dynamic(2)
