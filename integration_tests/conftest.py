# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Options and fixtures."""

from __future__ import annotations

import logging
import os
import re
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from integration_tests import coverage_report, timeline
from integration_tests.device import adb, coverage
from integration_tests.device.deploy import (
    DEFAULT_DEVICE_ROOT,
    Deployments,
    cleanup,
    deploy,
)
from integration_tests.modeltree import discover
from integration_tests.modeltree.spec import DERIVED_MARKS, MARKS, ModelSpec
from integration_tests.prefetch import TEST_FAILED, Prefetcher
from integration_tests.stages.compiling import WEIGHTS_MODES
from integration_tests.stages.running import (
    RUN_CASE_NAMES,
    RUN_CASES_BY_NAME,
    RunCase,
)
from integration_tests.tool_paths import (
    DEVICE_TOOLS_TARGET,
    IREE_COMPILE_TARGET,
    IREE_ENCODE_PARAMETERS_TARGET,
    IREE_RUN_VLM_TARGET,
    LLD_TARGET,
    RUNTIME_ZIP_COVERAGE_TARGET,
    RUNTIME_ZIP_TARGET,
    RUNTIME_ZIP_TRACY_TARGET,
    resolve_bazel_artifact,
    resolve_host_iree_run_vlm,
)


def pytest_configure(config: pytest.Config) -> None:
    # torch.export logs its whole tracing session at DEBUG. pytest captures it
    # and replays it into the report of any failing test, where it buries the
    # actual assertion under thousands of lines.
    logging.getLogger("torch").setLevel(logging.WARNING)
    for name, description in {**MARKS, **DERIVED_MARKS}.items():
        config.addinivalue_line("markers", f"{name}: {description}")


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("hexagon")
    group.addoption(
        "--iree-compile",
        default=None,
        help=(
            f"path to iree-compile ({IREE_COMPILE_TARGET}). Resolved with "
            "'bazel cquery' when omitted."
        ),
    )
    group.addoption(
        "--iree-encode-parameters",
        default=None,
        help=(
            f"path to iree-encode-parameters ({IREE_ENCODE_PARAMETERS_TARGET}), "
            "which encodes external weights. Resolved with 'bazel cquery' when "
            "omitted."
        ),
    )
    group.addoption(
        "--runtime-zip",
        default=None,
        help=(
            f"path to the Hexagon runtime package ({RUNTIME_ZIP_TARGET}). "
            "Resolved with 'bazel cquery' when omitted."
        ),
    )
    group.addoption(
        "--device-tools-zip",
        default=None,
        help=(
            f"path to the on-device test helpers ({DEVICE_TOOLS_TARGET}): "
            "limit_lifetime. Resolved with 'bazel cquery' when omitted."
        ),
    )
    group.addoption(
        "--lld",
        default=None,
        help=(
            f"path to ld.lld ({LLD_TARGET}), passed to iree-compile as the "
            "Hexagon and llvm-cpu linker. Omit to let iree-compile find one on "
            "PATH."
        ),
    )
    group.addoption(
        "--iree-run-vlm",
        default=None,
        help=(
            f"path to iree-run-vlm built for the host ({IREE_RUN_VLM_TARGET}), "
            "which preprocesses a VLM's images for the reference. Taken from "
            "bazel-bin when omitted."
        ),
    )
    group.addoption(
        "--runtime-zip-tracy",
        default=None,
        help=(
            f"path to the Hexagon runtime package with Tracy "
            f"({RUNTIME_ZIP_TRACY_TARGET}), for the profile run cases. Resolved "
            "with 'bazel cquery' when omitted."
        ),
    )
    group.addoption(
        "--tracy-port",
        type=int,
        default=8086,
        help="device port of the Tracy connection (default: 8086).",
    )
    group.addoption(
        "--device-root",
        default=DEFAULT_DEVICE_ROOT,
        help=(
            "root directory on the device for the per-run trees "
            f"(default: {DEFAULT_DEVICE_ROOT})."
        ),
    )
    group.addoption(
        "--keep-device-dir",
        action="store_true",
        default=False,
        help=(
            "leave this run's directory on the device, to inspect a failure. "
            "Don't remove earlier run's results in the same device directory, "
            "either."
        ),
    )
    group.addoption(
        "--prefetch-depth",
        type=int,
        default=4,
        help=(
            "how many compiles the host imports and compiles ahead of the test "
            "on the device (default: 4). Each holds a model's MLIR, module and "
            "weights on disk."
        ),
    )
    group.addoption(
        "--keep-outputs",
        action="store_true",
        default=False,
        help=(
            "keep every import's and compile's outputs to the end of the "
            "session. By default they are deleted once no remaining test needs "
            "them, unless a failed test used them."
        ),
    )
    group.addoption(
        "--coverage-dir",
        default=None,
        metavar="DIR",
        help=(
            "collect runtime coverage (ARM driver, iree-run-llm/vlm and DSP): "
            "run on the coverage runtime package "
            f"({RUNTIME_ZIP_COVERAGE_TARGET}, resolved with "
            "'bazel cquery' unless --runtime-zip is given), pull each device "
            "test's profiles from the phone into DIR/<test>/ on the host, and "
            "write the report to DIR/report/ at the end. Profiles of an "
            "earlier session in DIR are deleted. Tests on the Tracy runtime, "
            "or on a --runtime-zip without coverage, get none. See "
            "integration_tests/coverage_report.py."
        ),
    )
    for tool in ("llvm-profdata", "llvm-cov"):
        group.addoption(
            f"--{tool}",
            default=None,
            metavar="PATH",
            help=(
                f"{tool} for the --coverage-dir report. Give both or neither. "
                "Its LLVM must read the runtime's raw profile format "
                "(version 10: LLVM 19 to 22). Default: the Android NDK's."
            ),
        )
    group.addoption(
        "--model",
        action="append",
        default=[],
        metavar="ORG/NAME",
        help=(
            "filter: keep only the tests of this model from models/ "
            "(repeatable). Tests that use no model, e.g. host tests, are left out."
        ),
    )
    group.addoption(
        "--run-skipped",
        action="store_true",
        default=False,
        help="also run the models whose model.yaml sets 'skip'.",
    )
    group.addoption(
        "--weights",
        action="append",
        default=[],
        choices=WEIGHTS_MODES,
        metavar="MODE",
        help=("filter: keep only the tests of this weights mode"),
    )
    group.addoption(
        "--run-case",
        action="append",
        default=[],
        choices=RUN_CASE_NAMES,
        metavar="NAME",
        help=("filter: keep only the tests of this run case"),
    )


def _selected_specs(config: pytest.Config) -> list[ModelSpec]:
    return discover.select(names=config.getoption("--model") or None)


def _param(config: pytest.Config, spec: ModelSpec, *values: object, id: str):
    """One test parameter, with the model's marks from its yaml, and marked
    skipped if the yaml says so.

    A skip mark is evaluated before any fixture is set up, so a skipped model
    is never imported.
    """
    marks = [getattr(pytest.mark, name) for name in spec.marks]
    marks.append(pytest.mark.models(spec.name))
    if spec.name.startswith("micro/"):
        marks.append(pytest.mark.micro)
    if spec.skip is not None and not config.getoption("--run-skipped"):
        marks.append(pytest.mark.skip(reason=f"model.yaml skip: {spec.skip.strip()}"))
    return pytest.param(*values, marks=marks, id=id)


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Parametrize over the model tree, so adding a model needs no test code."""
    if "model_spec" not in metafunc.fixturenames:
        return
    specs = _selected_specs(metafunc.config)
    if "run_case" in metafunc.fixturenames:
        requested_run = set(metafunc.config.getoption("--run-case"))
        requested_weights = set(metafunc.config.getoption("--weights"))
        combinations: list[tuple[ModelSpec, RunCase, str]] = []
        for spec in specs:
            for weights in spec.weights:
                if requested_weights and weights not in requested_weights:
                    continue
                for run_name in spec.run_cases:
                    if not requested_run or run_name in requested_run:
                        combinations.append(
                            (spec, RUN_CASES_BY_NAME[run_name], weights)
                        )
        if not combinations:
            raise pytest.UsageError(
                "no model/run-case/weights combinations match "
                "--model, --run-case and --weights"
            )
        metafunc.parametrize(
            ("model_spec", "run_case", "weights"),
            [
                _param(
                    metafunc.config,
                    spec,
                    spec,
                    run,
                    weights,
                    # Embedded weights keep the ids tests had before the
                    # weights modes existed, so their history carries on.
                    id=f"{spec.name}-{run.name}"
                    + ("-external" if weights == "external" else ""),
                )
                for spec, run, weights in combinations
            ],
            scope="session",
        )
        return
    metafunc.parametrize(
        "model_spec",
        [_param(metafunc.config, spec, spec, id=spec.name) for spec in specs],
        scope="session",
    )


@pytest.fixture(scope="session")
def prefetcher(
    request: pytest.FixtureRequest,
    iree_compile: Path,
    iree_encode_parameters: Path,
    lld: Path | None,
    iree_run_vlm: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[Prefetcher]:
    """Imports and compiles all tests' models in the background, in test order."""
    active = Prefetcher(
        request.session.items,
        iree_compile,
        iree_encode_parameters,
        lld,
        iree_run_vlm,
        tmp_path_factory,
        depth=request.config.getoption("--prefetch-depth"),
        keep_outputs=request.config.getoption("--keep-outputs"),
    )
    yield active
    active.close()  # cleanup


@pytest.fixture
def release_compile(
    request: pytest.FixtureRequest, prefetcher: Prefetcher
) -> Iterator[None]:
    """Tells the prefetcher when the test is done with its compile, so it can
    delete outputs no remaining test needs."""
    yield
    prefetcher.release(request.node, failed=request.node.stash.get(TEST_FAILED, False))


def _run_order(item: pytest.Item) -> int:
    """micro/ models first"""
    callspec = getattr(item, "callspec", None)
    spec = callspec.params.get("model_spec") if callspec is not None else None
    return 0 if spec is not None and spec.name.startswith("micro/") else 1


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item) -> Iterator[pytest.TestReport]:
    # Marks the tests that failed in any phase, for Prefetcher.release.
    report = yield
    if report.failed:
        item.stash[TEST_FAILED] = True
    return report


_COVERAGE_PULLED = pytest.StashKey[bool]()


_COVERAGE_SUMMARY = pytest.StashKey[list[tuple[str, bool]]]()


def _coverage_tools(config: pytest.Config) -> coverage_report.Tools | None:
    """--llvm-profdata and --llvm-cov, or None to use the NDK's."""
    profdata = config.getoption("--llvm-profdata")
    cov = config.getoption("--llvm-cov")
    if not profdata and not cov:
        return None
    if not (profdata and cov):
        raise coverage_report.CoverageReportError(
            "give both --llvm-profdata and --llvm-cov, or neither"
        )
    tools = coverage_report.Tools(
        profdata=Path(profdata).resolve(), cov=Path(cov).resolve()
    )
    for path in (tools.profdata, tools.cov):
        if not path.exists():
            raise coverage_report.CoverageReportError(f"{path} does not exist")
    return tools


def _write_coverage_report(
    config: pytest.Config, coverage_dir: Path
) -> list[coverage_report.Total]:
    """Writes the report of the session's profiles, and keeps the lines to show
    for pytest_terminal_summary. A failure here is only shown: it doesn't change the
    tests' result. Returns the totals, empty without a report."""
    # (line, whether it is a warning)
    lines: list[tuple[str, bool]] = []
    config.stash[_COVERAGE_SUMMARY] = lines
    if not config.stash.get(_COVERAGE_PULLED, False):
        # E.g. a runtime without coverage: the tests ran as usual.
        lines.append(
            (
                f"no profiles in {coverage_dir}. The runtime has no coverage "
                "instrumentation, or no device test ran.",
                True,
            )
        )
        return []
    try:
        totals = coverage_report.generate(coverage_dir, _coverage_tools(config))
    except Exception as error:  # noqa: BLE001: never fail the session over it
        lines.append((f"no report: {error}", True))
        return []
    for total in totals:
        lines.append((f"{total.line()}  ({total.tests} tests)", False))
        lines.append((f"  {total.html}", False))
    return totals


def pytest_sessionfinish(session: pytest.Session) -> None:
    coverage_dir = session.config.getoption("--coverage-dir")
    coverage_totals = []
    if coverage_dir:
        coverage_totals = _write_coverage_report(
            session.config, Path(coverage_dir).resolve()
        )
    # On GitHub Actions: the host and phone timeline, and the runtime coverage,
    # in the job summary.
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    recorded = timeline.spans()
    if summary and recorded:
        with open(summary, "a") as out:
            out.write(timeline.summary_markdown(recorded))
    if summary and coverage_totals:
        with open(summary, "a") as out:
            out.write(coverage_report.summary_markdown(coverage_totals))


def pytest_terminal_summary(terminalreporter, config: pytest.Config) -> None:
    lines = config.stash.get(_COVERAGE_SUMMARY, None)
    if lines is None:
        return
    terminalreporter.write_sep("=", "runtime coverage (--coverage-dir)")
    for line, warning in lines:
        terminalreporter.write_line(line, yellow=warning)


# trylast: after pytest's own reordering, which groups the tests of a model.
# The sort is stable, so it keeps that grouping and the order within a group.
@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    _only_named_models(config, items)
    items.sort(key=_run_order)
    _next_to_their_models(items)


def _only_named_models(config: pytest.Config, items: list[pytest.Item]) -> None:
    """With --model, deselect the tests whose `models` mark names none of the
    named models, e.g. host tests, which have no such mark."""
    named = set(config.getoption("--model"))

    def uses_named(item: pytest.Item) -> bool:
        return bool(named & set(getattr(item.get_closest_marker("models"), "args", ())))

    if named:
        config.hook.pytest_deselected(items=[i for i in items if not uses_named(i)])
        items[:] = [i for i in items if uses_named(i)]


def _next_to_their_models(items: list[pytest.Item]) -> None:
    """Re-order tests: Move each test of several models' compiles
    next to the tests of those models, to save disk space.
    """

    def params(item: pytest.Item) -> dict:
        callspec = getattr(item, "callspec", None)
        return callspec.params if callspec is not None else {}

    several = [item for item in items if "compiles" in params(item)]
    if not several:
        return
    moved = {id(item) for item in several}
    ordered = [item for item in items if id(item) not in moved]
    for item in several:
        # Before the first test of its last model (for test_dispatch_set, the
        # reduced entry, which sorts right after its parent).
        spec, _ = params(item)["compiles"][-1]
        at = next(
            (
                index
                for index, other in enumerate(ordered)
                if params(other).get("model_spec") == spec
            ),
            len(ordered),
        )
        ordered.insert(at, item)
    items[:] = ordered


def pytest_itemcollected(item: pytest.Item) -> None:
    # The smoke set is the micro and reduced models and the host tests. Done
    # here and not in pytest_collection_modifyitems, because -m deselects
    # before that hook.
    if any(item.get_closest_marker(m) for m in ("micro", "reduced", "host")):
        item.add_marker(pytest.mark.smoke)


@pytest.fixture(scope="session")
def iree_compile(pytestconfig: pytest.Config) -> Path:
    return resolve_bazel_artifact(
        IREE_COMPILE_TARGET, pytestconfig.getoption("--iree-compile")
    )


@pytest.fixture(scope="session")
def iree_encode_parameters(pytestconfig: pytest.Config) -> Path:
    return resolve_bazel_artifact(
        IREE_ENCODE_PARAMETERS_TARGET,
        pytestconfig.getoption("--iree-encode-parameters"),
    )


@pytest.fixture(scope="session")
def iree_run_vlm(pytestconfig: pytest.Config) -> Path:
    return resolve_host_iree_run_vlm(pytestconfig.getoption("--iree-run-vlm"))


@pytest.fixture(scope="session")
def runtime_zip(pytestconfig: pytest.Config) -> Path:
    coverage_dir = pytestconfig.getoption("--coverage-dir")
    target = RUNTIME_ZIP_COVERAGE_TARGET if coverage_dir else RUNTIME_ZIP_TARGET
    path = resolve_bazel_artifact(target, pytestconfig.getoption("--runtime-zip"))
    if coverage_dir:
        _start_coverage_dir(Path(coverage_dir), path)
    return path


def _start_coverage_dir(coverage_dir: Path, runtime_zip: Path) -> None:
    """Deletes an earlier session's profiles and report from coverage_dir (host).
    also copies the runtime package there: the report reads its binaries."""
    if coverage_dir.is_dir():
        for entry in coverage_dir.iterdir():
            if entry.name == coverage_report.REPORT_DIR_NAME or (
                entry.is_dir() and any(entry.glob("*.profraw"))
            ):
                shutil.rmtree(entry)
    coverage_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(runtime_zip, coverage_dir / coverage_report.RUNTIME_ZIP_NAME)


@pytest.fixture(scope="session")
def device_tools_zip(pytestconfig: pytest.Config) -> Path:
    return resolve_bazel_artifact(
        DEVICE_TOOLS_TARGET, pytestconfig.getoption("--device-tools-zip")
    )


@pytest.fixture(scope="session")
def runtime_zip_tracy(pytestconfig: pytest.Config) -> Path:
    return resolve_bazel_artifact(
        RUNTIME_ZIP_TRACY_TARGET, pytestconfig.getoption("--runtime-zip-tracy")
    )


@pytest.fixture(scope="session")
def lld(pytestconfig: pytest.Config) -> Path | None:
    """The linker to hand iree-compile, or None to let it search PATH."""
    given = pytestconfig.getoption("--lld")
    return Path(given).resolve() if given else None


@pytest.fixture(scope="session")
def require_device() -> None:
    """Fail every device test if there is no usable device."""
    ok, detail = adb.available()
    if ok:
        return
    pytest.fail(
        f"no usable adb device ({detail}). The adb server is assumed to be up "
        "already - a restarted server silently drops a TCP device. Check "
        "'adb devices'; an 'unauthorized' phone needs 'Always allow' tapped on "
        "the handset, and $ANDROID_SERIAL picks between several.",
        pytrace=False,
    )


@pytest.fixture(scope="session")
def deployments(
    require_device: None,
    runtime_zip: Path,
    runtime_zip_tracy: Path,
    device_tools_zip: Path,
    pytestconfig: pytest.Config,
) -> Iterator[Deployments]:
    """Unpack both runtimes and the helper once per session, each in a fresh
    directory. The profile run cases use the Tracy one, the others the plain one.
    """
    root = pytestconfig.getoption("--device-root")
    keep_device_dir = pytestconfig.getoption("--keep-device-dir")
    active = Deployments(
        plain=deploy(
            runtime_zip=runtime_zip,
            tools_zip=device_tools_zip,
            root=root,
            keep_device_dir=keep_device_dir,
        ),
        tracy=deploy(
            runtime_zip=runtime_zip_tracy,
            tools_zip=device_tools_zip,
            root=root,
            has_tracy=True,
            keep_device_dir=keep_device_dir,
        ),
    )
    print(
        f"deployed to {active.plain.run_dir} (plain) and {active.tracy.run_dir} "
        f"(tracy) on {adb.describe_device()}"
    )
    yield active
    for deployment in (active.plain, active.tracy):
        if keep_device_dir:
            print(f"leaving {deployment.run_dir} on the device as requested")
        else:
            cleanup(deployment)


@pytest.fixture(scope="session")
def tracy_port(pytestconfig: pytest.Config) -> int:
    return pytestconfig.getoption("--tracy-port")


@pytest.fixture(autouse=True)
def runtime_coverage(request: pytest.FixtureRequest) -> Iterator[None]:
    """With --coverage-dir, gives each device test its own runtime profiles."""
    out_dir = request.config.getoption("--coverage-dir")
    if not out_dir or "deployments" not in request.fixturenames:
        yield
        return
    coverage.clear()
    yield
    callspec = getattr(request.node, "callspec", None)
    test_id = callspec.id if callspec is not None else request.node.name
    name = re.sub(r"[^A-Za-z0-9._-]", "_", test_id)
    if coverage.pull(Path(out_dir) / name):
        request.config.stash[_COVERAGE_PULLED] = True
