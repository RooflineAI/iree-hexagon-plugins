# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check that a reduced entry compiles every executable its parent compiles.

`test_dispatch_set.py` runs the check, one test per reduced entry, on the
dumps the prefetcher writes with every compile
(`--iree-hal-dump-executable-configurations-to`): one file per executable of
the module, after the compiler picked its lowering strategy. iree-compile
already merges identical executables, so these files are the model's distinct
kernels. Each is reduced to a fingerprint, its text without the symbol names
that number the dispatches and without how it gets the byte offsets of the
buffers it reads: offsets and call sites change with the number of layers.
A reduced entry covers its parent when it has every executable of the parent.
No device is needed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from collections import Counter
from pathlib import Path

# A dispatch's symbol: the function it came from, its ordinal, and an
# optional `$<n>` suffix the compiler adds to keep names unique, e.g.
# `prefill$async_dispatch_12`. The rest of the name (e.g.
# `_matmul_like_128x576x576_f16xf16xf32`) describes the dispatch and stays.
_DISPATCH_SYMBOL = re.compile(r"[\w.-]*?(?:\$async)?_dispatch_\d+(?:\$\d+)?")
_LOCATION = re.compile(r"\s*loc\((?:[^()]|\([^()]*\))*\)")
_LOCATION_ALIAS = re.compile(r"^#loc\d*\s*=.*$", re.MULTILINE)
_PUSH_CONSTANT_COUNT = re.compile(r"constants = \d+, ")
# Which buffer a binding reads, and the layout's list of buffers. The module
# packs its constants into buffers of a maximum size: whether a weight and its
# bias share one depends on where the boundaries fall, not on the kernel.
_BINDING_INDEX = re.compile(r"\bbinding\(\d+\)")
_BINDING_LIST = re.compile(r"bindings = \[[^\]]*\]")
# The end of an op: its result types, e.g. `: index` or `: index, index`.
_RESULT_TYPES = re.compile(r"(?:^|\s):\s*[\w, ]+$")
# A binding's byte offset operand, where the compiler placed the buffer it
# reads, e.g. a layer's weights in the module's constants. It differs with
# the number of layers, not with what the executable computes.
_OFFSET_OPERAND = re.compile(r"offset\([^()]*\)")
# A load or store with constant slice offsets, and the type of the tensor it
# slices, e.g. `offsets = [0, 0, 8, 0]` into `tensor<1x128x35x256xf16>`.
# The compiler folds a layer index into such an offset, e.g. when each layer
# reads its slice of a tensor all layers share.
_SLICE = re.compile(
    r"(dispatch\.tensor\.(?:load|store)\b.*?offsets = )\[([\d, ]*)\]"
    r"(.*?dispatch\.tensor<\w+:tensor<([^>]*)>>)"
)
# A constant slice offset only moves the start address as long as it keeps
# this alignment in bytes. Then it differs with the layer, not with the code.
_SLICE_ALIGNMENT = 512
# An op's results: the ssa value it defines, e.g. `%4` in `%4:2 = ...` or `%a, %b` in `%a, %b = ...`.
_RESULTS = re.compile(r"^\s*(%[^=]*?) = ")
_SSA_NAME = re.compile(r"%\w+")
# An SSA name, or one result of a multi-result op, e.g. `%6#2`.
_SSA_USE = re.compile(r"%\w+(?:#\d+)?")
# The first line of a `util.assume.int` printed with one operand per line,
# e.g. `%6:3 = util.assume.int`, or `%2 = util.assume.int` for one result.
_MULTI_ASSUME = re.compile(r"^(\s*)(%\w+)(?::(\d+))? = util\.assume\.int\s*$")
# Which push constant a load reads. Offsets passed in come first, so a
# dimension's ordinal shifts when an offset becomes a constant.
_ORDINAL = re.compile(r"ordinal\(\d+\)")
# An assumed value's ranges, one per call site, e.g. `%3[<umin = 1, ...>, <...>]`.
# A dimension can have the same range at many call sites: how many differs
# with the number of layers, which ranges there are doesn't.
_RANGE_LIST = re.compile(r"(%[\w#]+)\[((?:<[^<>]*>(?:,\s*)?)+)\]")
_RANGE = re.compile(r"<[^<>]*>")
# A numbered SSA value, or one result of a multi-result op as a value of
# its own: which result a dimension is shifts like its ordinal.
_SSA_NUMBER = re.compile(r"%(\d+(?:#\d+)?)\b")
# The descriptive part of an export's name, for the report.
_EXPORT = re.compile(r"hal\.executable\.export\s+(?:public\s+)?@(\S+?)\s")


@dataclasses.dataclass(frozen=True)
class Executable:
    fingerprint: str
    # The export's name without its function and ordinal, e.g.
    # `matmul_like_128x576x576_f16xf16xf32`; empty if it has none.
    label: str
    file: Path


def _function_end(lines: list[str], start: int) -> int:
    """The index after the function starting at `lines[start]`: after its
    closing brace, which has the indentation of its `func.func`. A
    declaration, without a body, is just its own line."""
    if not lines[start].rstrip().endswith("{"):
        return start + 1
    func = lines[start]
    closing = func[: len(func) - len(func.lstrip())] + "}"
    for i in range(start + 1, len(lines)):
        # With locations printed, the brace is followed by `loc(...)`.
        if _LOCATION.sub("", lines[i]).rstrip() == closing:
            return i + 1
    return len(lines)


def _ops(lines: list[str]) -> list[str]:
    """`lines` as ops, one string each: a `util.assume.int` may span several
    lines, which this joins."""
    ops: list[str] = []
    in_assume = False
    for line in lines:
        if in_assume:
            ops[-1] += "\n" + line
        else:
            ops.append(line)
        if in_assume or "util.assume.int" in line:
            # The op ends with its result types, on its own line or a later one.
            in_assume = not _RESULT_TYPES.search(_LOCATION.sub("", line))
    return [split for op in ops for split in _split_assume(op)]


def _split_assume(op: str) -> list[str]:
    """`op`, or if it is a `util.assume.int` printed with one operand per
    line, one op per result on one line. E.g.

        %6:3 = util.assume.int
            %3[<umin = 0, umax = 0>, <umin = 61440, umax = 61440, udiv = 61440>],
            %4[<umin = 768, umax = 768, udiv = 768>, <umin = 384, umax = 384, udiv = 384>],
            %5<umin = 0, umax = 127>
          : index, index, index

    becomes

        %6#0 = util.assume.int %3[<umin = 0, umax = 0>, <umin = 61440, umax = 61440, udiv = 61440>] : index
        %6#1 = util.assume.int %4[<umin = 768, umax = 768, udiv = 768>, <umin = 384, umax = 384, udiv = 384>] : index
        %6#2 = util.assume.int %5<umin = 0, umax = 127> : index

    The result is not valid MLIR anymore, but it is only hashed, never parsed.
    Split, each result is its own "op", so `_without_unused` can drop the parts
    that only assumed offsets and keep the ones still used, e.g. a dynamic
    dimension's range.
    """
    lines = op.split("\n")
    header = _MULTI_ASSUME.match(lines[0])
    if header is None:
        return [op]
    indent, name, count = header[1], header[2], header[3]
    operands = [line.strip().rstrip(",") for line in lines[1:-1]]
    types = [t.strip() for t in _LOCATION.sub("", lines[-1]).strip(" :").split(",")]
    if not (len(operands) == len(types) == int(count or 1)):
        return [op]
    names = [f"{name}#{i}" for i in range(len(types))] if count else [name]
    return [
        f"{indent}{result} = util.assume.int {operand} : {type_}"
        for result, operand, type_ in zip(names, operands, types)
    ]


def _distinct_ranges(op: str) -> str:
    """`op` with each range list of a `util.assume.int` reduced to its distinct
    ranges, sorted, e.g. `%3[<a>, <b>, <a>]` to `%3[<a>, <b>]`, and one range
    written without brackets, `%3<a>`, as for a single call site."""

    def distinct(match: re.Match[str]) -> str:
        ranges = sorted(set(_RANGE.findall(match[2])))
        if len(ranges) == 1:
            return match[1] + ranges[0]
        return f"{match[1]}[{', '.join(ranges)}]"

    if "util.assume.int" not in op:
        return op
    return _RANGE_LIST.sub(distinct, op)


def _without_unused(ops: list[str], rest: list[str]) -> list[str]:
    """`ops` without those whose results nothing in `ops` or `rest` uses,
    repeated until none is left: dropping an op can leave the ops that
    computed its operands unused."""
    while True:
        names = _SSA_USE.findall("\n".join(ops + rest))
        # A use of `%6#2` counts for `%6#2` and for all of `%6`.
        # as they are artificially introduced by us (see _split_assume)
        uses = Counter(names) + Counter(n.split("#")[0] for n in names if "#" in n)
        used = [
            op
            for op in ops
            if not (results := _RESULTS.match(op))
            # an op's own result appears once, in its definition
            or any(uses[name] > 1 for name in _SSA_USE.findall(results[1]))
        ]
        if len(used) == len(ops):
            return ops
        ops = used


def _function_without_placement(function: list[str]) -> list[str]:
    """`function`, from `func.func` to its closing brace, without how it
    gets its buffer offsets.

    This writes every offset operand as `offset(?)` and drop ops only used to compute it (which are now unused)
    An op the function also computes with stays, e.g. a dynamic dimension's push constant.
    The SSA values are renumbered, which the dropped ops shift.
    """
    # find the end of prologue: 1 if it has none
    prologue_end = next(
        (
            i
            for i, line in enumerate(function)
            if "hal.interface.binding.subspan" in line
        ),
        1,
    )
    # normalize all offset operands to placeholders
    rest = [
        function[0],
        *(_OFFSET_OPERAND.sub("offset(?)", line) for line in function[prologue_end:]),
    ]
    prologue = [
        _distinct_ranges(_ORDINAL.sub("ordinal(?)", op))
        # remove ops from prolouge that where only used to calculate the offsets
        for op in _without_unused(_ops(function[1:prologue_end]), rest)
    ]
    lines = [rest[0], *prologue, *rest[1:]]
    # re-number numerical SSA values (dont touch named ones)
    numbers: dict[str, str] = {}
    return [
        _SSA_NUMBER.sub(
            # setdefault either returns the seen value or sets len(numbers), next num we need
            lambda m: "%" + numbers.setdefault(m.group(1), str(len(numbers))),
            line,
        )
        for line in lines
    ]


def _without_placement(text: str) -> str:
    """`text` with each function without how it gets its buffer offsets, see
    `_function_without_placement`, without the push-constant count, which
    changes with how the offsets arrive, and without which buffers the
    bindings read, see `_BINDING_INDEX`."""
    source = text.splitlines()
    lines: list[str] = []
    i = 0
    while i < len(source):
        if source[i].lstrip().startswith("func.func"):
            end = _function_end(source, i)
            lines += _function_without_placement(source[i:end])
            i = end
        else:
            lines.append(source[i])
            i += 1
    return "\n".join(
        _BINDING_LIST.sub(
            "bindings = [?]",
            _BINDING_INDEX.sub("binding(?)", _PUSH_CONSTANT_COUNT.sub("", line)),
        )
        for line in lines
    )


def _slice_offset_bytes(offsets: list[int], tensor_type: str) -> int | None:
    """The byte offset of `offsets` into `tensor_type`, e.g. `1x128x35x256xf16`,
    or None if the byte offset is dynamic or fractional."""
    *dims, element = tensor_type.split("x")
    bits = re.search(r"\d+$", element)
    if bits is None or len(offsets) != len(dims):
        return None
    offset = 0
    for index, dim in zip(offsets, dims):
        # A dynamic extent only affects the address when a preceding index
        # is nonzero. For [0, 0, layer, 0] into 1x?x35x256xf16 the offset
        # is always layer * 512 bytes, independent of the prompt length.
        if dim == "?" and offset == 0:
            offset = index
        elif dim.isdigit():
            offset = offset * int(dim) + index
        else:
            return None
    offset_bits = offset * int(bits.group())
    return offset_bits // 8 if offset_bits % 8 == 0 else None


def _without_slice_offset(line: str) -> str:
    """`line` with a constant slice offset as `offsets = [?]`, if it is aligned
    to `_SLICE_ALIGNMENT` bytes.

    Any other offset stays and counts: it can change the code, e.g. turn
    aligned vector loads into unaligned ones.
    """
    match = _SLICE.search(line)
    if match is None:
        return line
    offsets = [int(o) for o in match.group(2).split(",") if o.strip()]
    offset_bytes = _slice_offset_bytes(offsets, match.group(4)) if any(offsets) else 0
    if offset_bytes is None or offset_bytes % _SLICE_ALIGNMENT:
        return line
    # else: normalize to ?
    return (
        line[: match.start()]
        + match.group(1)
        + "[?]"
        + match.group(3)
        + line[match.end() :]
    )


def normalize(text: str) -> str:
    """An executable's text without what numbers, locates or places its
    dispatches.

    How the executable gets its buffer offsets, and what it assumes of them,
    depends on where all call sites' buffers sit, so leaving out layers can
    change it for an executable that is otherwise the same. Likewise a
    constant slice offset, if aligned, see `_without_slice_offset`.
    """
    text = _without_placement(text)
    text = "\n".join(_without_slice_offset(line) for line in text.splitlines())
    text = _LOCATION_ALIAS.sub("", text)
    text = _LOCATION.sub("", text)
    text = _DISPATCH_SYMBOL.sub("dispatch", text)
    return "\n".join(line.rstrip() for line in text.splitlines() if line.strip())


def _label(text: str) -> str:
    match = _EXPORT.search(text)
    if match is None:
        return ""
    return _DISPATCH_SYMBOL.sub("", match.group(1)).lstrip("_")


def read_executables(dump_dir: Path) -> dict[str, Executable]:
    """The executables dumped into `dump_dir`, by fingerprint."""
    found: dict[str, Executable] = {}
    for file in sorted(dump_dir.glob("*.mlir")):
        text = file.read_text()
        fingerprint = hashlib.sha256(normalize(text).encode()).hexdigest()[:16]
        found.setdefault(fingerprint, Executable(fingerprint, _label(text), file))
    if not found:
        # An empty set would cover nothing and be covered by anything.
        raise FileNotFoundError(f"no executables dumped in {dump_dir}")
    return found


@dataclasses.dataclass
class Comparison:
    full: str
    reduced: str
    full_executables: dict[str, Executable]
    reduced_executables: dict[str, Executable]

    @property
    def missing(self) -> list[Executable]:
        """The parent's executables the reduced entry lacks."""
        return [
            executable
            for fingerprint, executable in sorted(self.full_executables.items())
            if fingerprint not in self.reduced_executables
        ]

    @property
    def extra(self) -> list[Executable]:
        """The reduced entry's executables the parent lacks."""
        return [
            executable
            for fingerprint, executable in sorted(self.reduced_executables.items())
            if fingerprint not in self.full_executables
        ]

    def __str__(self) -> str:
        """The executable counts, then the missing and extra executables."""
        lines = [
            f"{self.full}: {len(self.full_executables)} executables, "
            f"{self.reduced}: {len(self.reduced_executables)}"
        ]
        for title, executables in (
            ("missing from", self.missing),
            ("only in", self.extra),
        ):
            if executables:
                lines += ["", f"{title} {self.reduced}:"]
                lines += [f"  {e.label or '?'}  ({e.file})" for e in executables]
        return "\n".join(lines)
