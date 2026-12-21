# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Import and compile on the host while tests run on the device.

The device stage (push, run, pull) stays serial, but import and compile only
need the host. At the start of the session, the imports and compiles of all
collected tests are queued, in test order, to one worker thread, so the host
work runs ahead of the device work. The worker does one import or compile at a
time.

A thread is enough: the main thread mostly waits on adb, and the import and
iree-compile run in other processes.

The imports run in one long-lived child process, so torch is loaded and warmed
up once per session. For each import the child points its stdout and stderr
(fds 1 and 2) at the model's `import.log`, which catches everything the import
prints, from Python, warnings, progress bars and C++. The first test that reads
the import prints that log.
The child is replaced once its memory grows past _RECYCLE_RSS_BYTES, and after a
crash.

Imports are shared per (model, whether the weights are external) and compiles
per (model, weights mode), so the run cases of one model and weights mode
share one module. With external weights, the compile job also encodes them
(`stages/encoding.py`) and hashes the result, so that this too overlaps the
device work.

The queue runs only `depth` compiles ahead of the test that uses one: each
`compiled()` call tops it up. Each test calls `release()` when it is done, and
once every test of a compile has, its compile outputs  are deleted;
once every compile of an import is, the import's outputs is deleted too.
Outputs that a failed test used, are kept to allow debugging it.
"""

from __future__ import annotations

import dataclasses
import gc
import multiprocessing
import os
import pathlib
import shutil
import sys
import time
import traceback
from collections.abc import Sequence
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Generic, TypeVar

import pytest

from integration_tests import timeline
from integration_tests.modeltree.spec import ModelSpec
from integration_tests.stages.artifacts import ImportedModel, ParameterArchive
from integration_tests.stages.compiling import compile_model
from integration_tests.stages.encoding import encoder_output_flags, parameter_archive

# import does not release some memory back to the os
# memory held by the import process may conflict with the memory needed for iree-compile step
# The import process is replaced when it holds more than this after an import.
_RECYCLE_RSS_BYTES = 4 << 30
# having a fresh import process for every import would need high setup costs e.g. loading torch

# Every compile dumps its executables (Compiled.executables): one small text
# file each, after iree-compile picked their lowering strategies.
# test_dispatch_set compares them.
_DUMP_EXECUTABLES_FLAG = "--iree-hal-dump-executable-configurations-to"


def new_import_pool() -> ProcessPoolExecutor:
    """A one-process pool for imports, which always export the same IR.

    The process starts with a fixed PYTHONHASHSEED. Some models iterate over
    a set of strings while they run, e.g. gemma-4 over
    `set(config.layer_types)`, and that order follows the hash seed, which
    Python otherwise picks per process. Another order exports the same
    model with its ops in another order, which the compiler may then lay
    out differently. Reported upstream:
    https://github.com/huggingface/transformers/issues/52247
    """
    # A spawned process inherits this process's environment.
    os.environ.setdefault("PYTHONHASHSEED", "0")
    # spawn, not fork: the caller has threads.
    return ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    )


# Set on a test's item when any of its phases failed; read by `release()`'s
# caller. Set by the pytest_runtest_makereport hook in conftest.py.
TEST_FAILED = pytest.StashKey[bool]()

ImportKey = tuple[str, bool]
CompileKey = tuple[str, str]
T = TypeVar("T")


class ModelImportError(Exception):
    """The import failed; the message carries its output."""


@dataclasses.dataclass(frozen=True)
class Compiled:
    """A compiled module, with the import it was compiled from."""

    # The inputs and references the run and check need.
    imported: ImportedModel
    vmfb: pathlib.Path
    # iree-compile's time for the module, without the encoding.
    seconds: float
    # What iree-compile printed (iree-compile.log).
    log: str
    # iree-compile's dump of the module's executables
    # (--iree-hal-dump-executable-configurations-to)
    executables: pathlib.Path
    # The weights the module loads at runtime, for the `external` weights
    # mode; None otherwise, or when the model has no weights.
    parameters: ParameterArchive | None = None
    # Compiling and running the encoder, and hashing its output.
    encode_seconds: float = 0.0


@dataclasses.dataclass(frozen=True)
class Import:
    model: ImportedModel
    # Everything the import printed, stdout and stderr interleaved.
    log: str
    seconds: float


@dataclasses.dataclass
class _Job(Generic[T]):
    """One import or compile: queued lazily, deleted once no test needs it."""

    # Compiles: tests not yet released. Imports: compiles not yet fully
    # released. At 0 the directory is deleted. A failed test never releases,
    # so what it used stays.
    users: int = 0
    # Set when queued, with the directory it writes to.
    future: Future[T] | None = None
    directory: pathlib.Path | None = None
    # Whether a test has printed its output already.
    logged: bool = False
    # Compiles only: the model and weights mode, to queue it.
    compile_config: tuple[ModelSpec, str] | None = None


def _rss_bytes() -> int:
    with open("/proc/self/statm") as statm:
        return int(statm.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def _import_in_child(
    name: str, output_dir: pathlib.Path, externalize: bool, iree_run_vlm: pathlib.Path
) -> tuple[ImportedModel | None, str, int]:
    """Runs in the import child: (the import or None, its log, the child's RSS after importing)."""
    # Imported here, so that only the child loads torch.
    from integration_tests.modeltree import discover
    from integration_tests.stages.importing import import_model

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "import.log"
    imported = None
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    try:
        with open(log_path, "w") as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            try:
                (spec,) = discover.select(names=[name])
                imported = import_model(
                    spec, output_dir, externalize=externalize, iree_run_vlm=iree_run_vlm
                )
            except Exception:
                traceback.print_exc()
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
    finally:
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        os.close(saved[0])
        os.close(saved[1])

    gc.collect()
    return imported, log_path.read_text(errors="replace"), _rss_bytes()


class Prefetcher:
    def __init__(
        self,
        items: Sequence[pytest.Item],
        iree_compile: pathlib.Path,
        iree_encode_parameters: pathlib.Path,
        lld: pathlib.Path | None,
        iree_run_vlm: pathlib.Path,
        tmp_path_factory: pytest.TempPathFactory,
        depth: int,
        keep_outputs: bool = False,
    ) -> None:
        self._iree_compile = iree_compile
        self._iree_encode_parameters = iree_encode_parameters
        self._lld = lld
        self._iree_run_vlm = iree_run_vlm
        self._tmp_path_factory = tmp_path_factory
        # the worker thread.
        # Only 1 worker is allowed:
        # - Memory: two LLM imports or compiles at once can exhaust the host
        # - _compile relies on the queue order: a compile is queued after its
        #   import, so with one worker the import is done when it starts.
        # - _import_pool is created and replaced by the worker without a lock.
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="prefetch"
        )
        # The import child; created and replaced by the worker thread only.
        self._import_pool: ProcessPoolExecutor | None = None
        # Every import and compile the tests use, by (model, external weights)
        # and (model, weights mode). _compiles is in test order,
        # which is the order they are queued in, lazily (see _top_up).
        self._imports: dict[ImportKey, _Job[Import]] = {}
        self._compiles: dict[CompileKey, _Job[Compiled]] = {}
        self._depth = depth
        self._keep_outputs = keep_outputs
        # collect the users of each compile and import
        for item in items:
            for compile_config in self._get_used_compile_configs(item):
                key = _compile_key(*compile_config)
                job = self._compiles.get(key)
                if job is None:
                    job = self._compiles[key] = _Job(compile_config=compile_config)
                    self._imports.setdefault(_import_key(key), _Job()).users += 1
                job.users += 1
        # Queue the first compiles, in test order. The first import overlaps
        # with the session setup (deploying RT to the device). Queue is worked
        # sequentially.
        if self._compiles:
            self._top_up(next(iter(self._compiles)))

    def compiled(self, spec: ModelSpec, weights: str = "embedded") -> Compiled:
        """Look up the compile that __init__ queued and wait for it; returns the
        compiled module with its import.

        Raises CompilationError, or ModelImportError if the import failed.
        Raises KeyError, if this compile was not queued
        Prints the import's output the first time a test asks for this model,
        and iree-compile's output, the first time a test asks for this compile.
        """
        key = _compile_key(spec, weights)
        # Raises KeyError if no test of this compile was collected.
        job = self._compiles[key]
        self._top_up(key)
        assert job.future is not None
        try:
            # raise compile or import error on failure
            result = job.future.result()
        finally:
            # print import log, even if compile raised
            import_job = self._imports[_import_key(key)]
            if not import_job.logged:
                import_job.logged = True
                # we know its done: the compile waited for it.
                imported = import_job.future
                assert imported is not None
                if imported.exception() is None:
                    done = imported.result()
                    print(
                        f"{spec.name}: imported ({weights} weights) in "
                        f"{done.seconds:.2f}s, output:"
                    )
                    print(done.log)
        # Only on success: print compile time and compile log (although probably empty)
        # a failed compile's output is in its CompilationError.
        if not job.logged:
            job.logged = True
            if result.log.strip():
                print(f"{spec.name} [{weights} weights]: iree-compile output:")
                print(result.log)
        return result

    def release(self, item: pytest.Item, failed: bool) -> None:
        """Called once a test is done with its compile.

        Once every test of a compile is released, deletes its output directory,
        and once every compile of an import is, the import's; unless a failed
        test used them, or the outputs are kept (--keep-outputs).
        """
        # Not released, the counts never reach 0, so nothing it used is deleted.
        if failed or self._keep_outputs:
            return
        for compile_config in self._get_used_compile_configs(item):
            key = _compile_key(*compile_config)
            job = self._compiles[key]
            job.users -= 1
            if job.users > 0:
                continue
            self._delete(job)
            # and reduce refcount on import used by this compile
            import_job = self._imports[_import_key(key)]
            import_job.users -= 1
            if import_job.users > 0:
                continue
            self._delete(import_job)

    @staticmethod
    def _delete(job: _Job) -> None:
        # A test can end before it asks for its compile (e.g. a failed setup),
        # so the job may never have been queued, or may still be writing.
        if job.future is not None and job.future.done() and job.directory is not None:
            shutil.rmtree(job.directory, ignore_errors=True)

    def close(self) -> None:
        # Cancels everything still queued, e.g. after -x
        # shutdown needs to wait for the currently running job
        self._executor.shutdown(wait=True, cancel_futures=True)
        if self._import_pool is not None:
            self._import_pool.shutdown(wait=True)

    @staticmethod
    def _get_used_compile_configs(
        item: pytest.Item,
    ) -> list[tuple[ModelSpec, str]]:
        """The compiles a test uses, as (model, weights mode); none if it is
        skipped.
        """
        callspec = getattr(item, "callspec", None)
        if callspec is None or item.get_closest_marker("skip") is not None:
            return []
        if "compiles" in callspec.params:
            return list(callspec.params["compiles"])
        spec = callspec.params.get("model_spec")
        weights = callspec.params.get("weights", "embedded")
        if spec is None:
            return []
        return [(spec, weights)]

    def _top_up(self, key: CompileKey) -> None:
        """Queue this compile and the next `depth` ones, unless queued already."""
        keys = list(self._compiles)
        start = keys.index(key)
        for queued in keys[start : start + self._depth + 1]:
            compile_config = self._compiles[queued].compile_config
            assert compile_config is not None
            self._submit_compile(*compile_config)

    # The two _submit_* queue their work unless it is queued already, so tests
    # sharing a model share its import, and tests sharing a (model, weights
    # mode) share its compile.
    def _submit_import(self, spec: ModelSpec, externalize: bool) -> Future[Import]:
        job = self._imports[(spec.name, externalize)]
        if job.future is None:
            suffix = "_external" if externalize else ""
            job.directory = self._tmp_path_factory.mktemp(
                spec.name.replace("/", "_") + suffix
            )
            job.future = self._executor.submit(
                self._import, spec, externalize, job.directory
            )
        return job.future

    def _submit_compile(self, spec: ModelSpec, weights: str) -> Future[Compiled]:
        job = self._compiles[_compile_key(spec, weights)]
        if job.future is None:
            # get or queue the relevant import
            imported = self._submit_import(spec, weights == "external")
            suffix = "_external" if weights == "external" else ""
            job.directory = self._tmp_path_factory.mktemp(
                f"{spec.name.replace('/', '_')}_compiled{suffix}"
            )
            job.future = self._executor.submit(
                self._compile, spec, weights, imported, job.directory
            )
        return job.future

    def _import(
        self, spec: ModelSpec, externalize: bool, output_dir: pathlib.Path
    ) -> Import:
        """The import job: runs on the worker thread, queued by _submit_import."""
        with timeline.span(timeline.HOST, "import", spec.name):
            return self._import_in_pool(spec, externalize, output_dir)

    def _import_in_pool(
        self, spec: ModelSpec, externalize: bool, output_dir: pathlib.Path
    ) -> Import:
        if self._import_pool is None:
            self._import_pool = new_import_pool()
        start = time.time()
        # manage the import process, detects if its still alive
        try:
            future = self._import_pool.submit(
                _import_in_child,
                spec.name,
                output_dir,
                externalize,
                self._iree_run_vlm,
            )
        except BrokenProcessPool:
            self._import_pool = new_import_pool()  # re-start
            # an error occurring with a fresh import process is checked below as it belongs to this import
            future = self._import_pool.submit(
                _import_in_child,
                spec.name,
                output_dir,
                externalize,
                self._iree_run_vlm,
            )
        # wait for completion
        try:
            model, log, rss = future.result()
        except BrokenProcessPool as err:
            # The child died during this import.
            # e.g. killed for running out of memory
            self._import_pool = None  # Re-start for next import
            log_path = output_dir / "import.log"
            log = log_path.read_text(errors="replace") if log_path.exists() else ""
            raise ModelImportError(
                f"the import process died while importing {spec.name} ({err}); "
                f"its output so far:\n{log}"
            ) from err
        if rss > _RECYCLE_RSS_BYTES:
            # stop if it has clobbered too much mem
            self._import_pool.shutdown(wait=True)
            self._import_pool = None
        if model is None:
            raise ModelImportError(f"importing {spec.name} failed:\n{log}")
        return Import(model, log, time.time() - start)

    def _compile(
        self,
        spec: ModelSpec,
        weights: str,
        imported: Future[Import],
        work_dir: pathlib.Path,
    ) -> Compiled:
        """The compile job: runs on the worker thread, queued by _submit_compile."""
        # Submitted after its import to the single worker, so already done.
        # Raises the import's ModelImportError if it failed.
        model = imported.result().model
        encoder_mlir = work_dir / "encoder.mlirbc"
        # A stale encoder from an earlier compile into the same directory would
        # otherwise pass for this compile's.
        encoder_mlir.unlink(missing_ok=True)
        external = weights == "external"
        executables = work_dir / "executables"
        # Likewise stale dumps: they would count as this compile's executables.
        shutil.rmtree(executables, ignore_errors=True)
        start = time.time()
        with timeline.span(timeline.HOST, "compile", spec.name):
            vmfb = compile_model(
                iree_compile=self._iree_compile,
                model_mlir=model.model_mlir,
                output_vmfb=work_dir / "model.vmfb",
                log_file=work_dir / "iree-compile.log",
                linker=self._lld,
                model_flags=spec.extra_compile_flags,
                extra_flags=(
                    f"{_DUMP_EXECUTABLES_FLAG}={executables}",
                    *(encoder_output_flags(encoder_mlir) if external else ()),
                ),
            )
        seconds = time.time() - start
        log = (work_dir / "iree-compile.log").read_text(errors="replace")
        if not external:
            return Compiled(model, vmfb, seconds, log, executables)

        start = time.time()
        if model.weights_archive is None:
            if encoder_mlir.exists():
                raise ModelImportError(
                    f"{spec.name}: the import for external weights wrote no archive"
                )
            parameters = None
        else:
            with timeline.span(timeline.HOST, "encode", spec.name):
                parameters = parameter_archive(
                    iree_compile=self._iree_compile,
                    iree_encode_parameters=self._iree_encode_parameters,
                    encoder_mlir=encoder_mlir,
                    weights_archive=model.weights_archive,
                    output_archive=work_dir / "model.irpa",
                    linker=self._lld,
                )
        return Compiled(
            model, vmfb, seconds, log, executables, parameters, time.time() - start
        )


def _compile_key(spec: ModelSpec, weights: str) -> CompileKey:
    return (spec.name, weights)


def _import_key(key: CompileKey) -> ImportKey:
    return (key[0], key[1] == "external")
