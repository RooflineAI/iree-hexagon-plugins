# Hexagon integration tests

End-to-end tests that compile a model with this repo's `iree-compile` and run it
on a physical Hexagon DSP over ADB, checking the result against a reference
produced by running the same model eagerly in torch.

A model is **two files and no test code**:

```
models/<org>/<name>/model.yaml   what to run, how close it has to be, known failures
models/<org>/<name>/model.py     get_model() -> torch.nn.Module
```

The path under `models/` **is** the model's name - what `--model` takes and what
the test id shows. The hub id and its pinned revision live in `model.py`, which
is what fetches the weights; `model.yaml` never repeats them.

## Running them

The device suite runs under **plain pytest**, not `bazel test`. The compiler binary,
the host `iree-run-vlm` (it preprocesses VLM images for the reference), both
runtime packages (plain and with Tracy) and the device-tools zip are expected
to be built separately and passed as an argument to the pytest command.

```sh
build_tools/create_test_venv.sh                 # creates ./.venv from requirements.txt
.venv/bin/pytest integration_tests/ -v -rA \
    --iree-compile=<path> --iree-encode-parameters=<path> --iree-run-vlm=<path> \
    --runtime-zip=<path> --runtime-zip-tracy=<path> \
    --device-tools-zip=<path> --lld=<path>
```

Omit the paths and they will try to be resolved with `bazel cquery`:

```sh
bazel build //integration_tests:device_test_deps   # all needed artifacts, see BUILD.bazel
pytest integration_tests/ -v -rA --model=microsoft/resnet-50
```

Both runtimes are deployed once per session, each in its own run directory; the
profile run cases (see [Profiling](#profiling)) use the Tracy one, all others
the plain one.

Options, all in `conftest.py`: `--model`, `--run-case` and `--weights` (all
repeatable filters), `--run-skipped`, `--keep-device-dir`,
`--device-root`, `--tracy-port` (default 8086), and the six artifact paths.

## Requirements

* An Android phone with a Hexagon DSP, in `adb devices` state `device`. **The
  adb server is assumed to be up already** - nothing here manages keys, servers
  or connections.
* With no usable phone the device tests **fail**.
* Network, on first run: models come from the HuggingFace hub. Set `HF_HOME` to
  a persistent directory so weights are fetched once.

## Layout

| | |
|---|---|
| `models/` | **data only**: `<org>/<name>/{model.yaml, model.py}` |
| `modeltree/` | code *about* that data - `spec.py` (schema), `discover.py` (finding and selecting), `outcomes.py` (known failures) |
| `stages/` | the pipeline, in order - `importing.py`, `compiling.py`, `running.py`, `checking.py`, plus `artifacts.py` |
| `device/` | the only package that knows a phone exists - `adb.py`, `deploy.py`, and `tools/` (the cross-compiled helper) |
| `prefetch.py` | import and compile the next test on the host while the current one runs on the device |
| `tool_paths.py` | resolve an artifact path, or ask Bazel |
| `conftest.py` | options and fixtures, the only pytest glue |
| `test_models.py` | the device test, parametrized over the tree |
| `test_kv_cache.py` | a host test of `models/kv_cache/llm.py`, no device needed |
| `test_generation_check.py` | a host test of the generation check in `stages/checking.py` |

## On the device

```
/data/local/tmp/hexagon_it/
    runs/<id>[-tracy]/      hash of host user and repo root; emptied when
                            a run starts, removed when it ends
        bin/    iree-run-module, iree-benchmark-module, iree-run-llm,
                limit_lifetime
        lib/    the DSP skel and libc++_shared
        cases/  one directory per test
    parameters/<sha256>.irpa  external weights, kept across runs
```

Each run pushes its module whole into the case directory with adb push. A
module with embedded weights is pushed with them every time, so a large model
should use [external weights](#external-weights).

A model compiled with [external weights](#external-weights) keeps them in
`parameters/`, in a parameter archive named after its sha256 and shared by
every module that uses it. A run whose archive is already there only touches
it (so that the phone's cleanup, which goes by age, keeps it); otherwise the
archive is pushed under a temporary name, checked against its sha256 on the
phone and renamed into place, so the file under a name is always complete and
never changes. Archives no run uses any more are left to the phone's cleanup.
Deleting `parameters/` is safe too.

**There is no device lock.** This suite assumes one runner executing serially.

## Adding a model

`models/HuggingFaceTB/SmolLM2-135M/model.yaml`:

```yaml
dtype: float16
inputs:
  - {shape: [1, 128], dtype: int64, generator: uniform, low: 0, high: null, seed: 0}
  - {shape: [1, 128], dtype: int64, generator: ones}
tolerances: {atol: 2.0e-1, rtol: 5.0e-2, relative_l2_percent: 0.2}
weights: [external]   # see External weights; omit to embed them in the vmfb
```

beside a `model.py` that pins what it fetches:

```python
_MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
```

Each model is compiled once (with VTCM tiling and HMX, which are always on) and
run on the device once per run case, a runtime
configuration passed as flags to `iree-benchmark-module`. Every run case uses the
caching allocator, which keeps released device buffers for reuse (up to
4 GiB). With no `run_cases`, a model runs only `parallel`:

* `parallel`: the runtime default, executing **up to** one dispatch per HVX context
  at the same time.

* `sequential`: `--hexagon_max_concurrent_dispatches=1`, one dispatch at a time.

* `parallel-profile`, `sequential-profile`: the same, run with the Tracy runtime
  and profiled, see [Profiling](#profiling).

* `parallel-debug-malloc`, `sequential-debug-malloc`: the same, run under
  bionic's [malloc debug](https://android.googlesource.com/platform/bionic/+/main/libc/malloc_debug/README.md)
  (`verify_pointers abort_on_error`), so a free of an invalid pointer aborts
  the run. Only for smaller models: malloc debug fails every single allocation
  of 2 GiB or more, which crashes iree-benchmark-module on a module that large.
  `parallel-profile-debug-malloc` and `sequential-profile-debug-malloc` are
  the profile run cases under malloc debug; it applies to iree-benchmark-module only,
  not to the Tracy tools.

```yaml
run_cases: [parallel, sequential]
```

`--run-case=sequential` filters a test invocation the same way.
A model's `expected_outcome` applies to all its run cases, since the outcome
should not differ between sequential and parallel execution.

For a classifier on a real photograph, `generator: image` plus a
`semantic_check`:

```yaml
inputs:
  - {shape: [1, 3, 224, 224], dtype: float32, generator: image, image: ../../../inputs/keyboard_grayscale.png}
semantic_check:
  expected_label: "computer keyboard, keypad"
```

`image:` is relative to `model.yaml`. Images live in `integration_tests/inputs/`
so that models can share them; reuse one there rather than checking in another
copy.

A large model may need more than the default 600 seconds to push its module
and to run on the device:

```yaml
run_timeout: 3600
```

### External weights

By default a model's weights are compiled into its vmfb, which is then pushed
whole on every run. A large model is better off with `external` weights: the
vmfb shrinks to a few MB and the weights go to a parameter archive (`.irpa`)
that stays on the phone (see [On the device](#on-the-device)), so a run only
pushes the weights when they change.

```yaml
weights: [external]             # or [embedded, external] to test both
```

Description of the flow:

1. The import keeps the weights out of the MLIR
   (iree-turbine external tensors) and writes them to `weights.irpa`; the
   MLIR names them in the scope `model`. A KV-cache model's cache stays in the
   MLIR.
2. `iree-compile` compiles the module with
   `--iree-parameter-encoder-output-file`, which splits off an encoder module:
   whatever the module would compute from the weights when it starts up.
3. The encoder module is compiled for the host CPU and run by
   `iree-encode-parameters` on `weights.irpa`. Its output, in the scope
   `encoded`, is the only archive the module needs on the device.

### Token generation: prefill and decode

By default the module has one function, `main`: the model's forward on the
spec's inputs. A `model.py` whose `get_model()` returns a `KvCacheLM`
(`models/kv_cache/llm.py`) instead gets a causal LM exported for token generation,
with the KV cache in module state (globals): `prefill` on a prompt, at
position 0 or after the tokens already in the cache, and `decode` of the next
token, with dynamic shapes. The spec's inputs, a prompt of token ids, only
serve as the example arguments of the export.

The two functions are not run one by one, each from an empty cache, but
together, as they are meant to: `iree-run-llm` (`tools/iree-run-llm-main.c`, on
the inference engine in `tools/llm/`) runs the module on the device as an
inference loop. It tokenizes the prompt itself, runs `prefill`, then `decode`
once per further token, and generates `max_new_tokens` tokens greedily,
ignoring stop tokens. Then it does the same for each further prompt, as a
further turn of a conversation: the prompt is prefilled after the tokens so
far, preceded by the last generated token, which no decode has written to the
cache yet. Such a model needs a `generation` list, one entry per prompt:

```yaml
generation:
  - prompt: "def fibonacci(n):\n"
    max_new_tokens: 32  # the default
    min_margin: 0.25    # the default
  - prompt: "\n\ndef factorial(n):\n"
    max_new_tokens: 16
```

All prompts, each padded, and their tokens have to fit in the export's
`max_seq_len`; the import fails if they do not.

`model.py` then also defines `get_tokenizer_json()`, the path of the model's
`tokenizer.json`, which the device gets too. The reference is
`KvCacheLM.generate_greedy`: the same functions run eagerly, with the prompts
padded as on the device. At every step, its most likely token has to lead the
runner-up by at least the prompt's `min_margin` in logits. Otherwise it is a
near-tie that rounding on the device may tip either way, after which the two
sides continue from different text, and the import fails with a `NearTieError`
naming the prompt, the step and both tokens: change the prompt, or shorten its
`max_new_tokens` to end before the near-tie. The import writes the margins to
`generation_reference.json`.

The check, in `stages/checking.py`, for each prompt:

* the prompt's token ids have to match the `tokenizers` library's exactly,
  which checks the device's tokenizer (the later prompts' without special
  tokens);
* prefill's logits, which `iree-run-llm --prefill_logits_output` writes, have
  to match the reference's within the model's `tolerances` at the positions
  prefill ran on (the padding's are never used);
* the generated tokens have to match the reference's exactly.

The reference's prefill and decode, mask and cache positions included, are
checked on the host by `test_kv_cache.py`, against a forward of the whole
history without a cache.

#### Image + text (VLM)

A VLM is a `KvCacheVLM` (`models/kv_cache/vlm.py`): a `KvCacheLM` whose `prefill`
also takes the vision encoder's outputs, and which has the encoder as a third
function, `vision`. All three are exported into one module at import time,
because the whole multimodal forward does not export as one graph.
`iree-run-llm` relies on these three functions.
 A model adds only its own hooks, e.g. `Qwen3VLKvCacheLM` in `models/Qwen/qwen3_vl.py` for
`Qwen/Qwen3-VL-2B-Instruct-kv-cache` to be able to export the vision tower.
Its prompt names an image, and is the only prompt: further prompts after an
image are not supported yet.

```yaml
generation:
  - prompt: "Describe this image in one short sentence."
    image: ../../../inputs/keyboard-256.png
```

The prompt is the user's prompt. The entry commits `vlm.flags` and
`chat_template.txt`, so `iree-run-vlm` runs without `--hf_dir`; the device
gets only these and the tokenizer. Write them by hand when adding an entry,
from the HF model that the entry's `model.py` names (`get_hf_model()`): the
image preprocessing, image token and stop tokens as flags (`iree-run-vlm
--print_config --hf_dir=...` prints them), the chat template and
`--image_prompt`. The export's own flags (e.g. a fixed image size) go at the
end of `vlm.flags`, after `# Not from the HF files:`. The
import preprocesses the image with the host `iree-run-vlm --preprocess_only`
and these flags, so the reference and the device get the same pixel values;
the model tests do not test the preprocessing
(`tools/test_vlm_preprocessing.py` does, `--hf_dir` included). It puts the
prompt into the chat template (`tools/vlm_chat.py`), with the image's token once per image embedding, as
iree-run-vlm does. It computes the image features with the model's `vision`
function, eagerly, on the processed image, and generates the reference from
both. On the device, `iree-run-vlm` preprocesses the image itself, runs the
module's `vision` function on it and feeds its results to `prefill`, end to
end. Its prompt token ids are checked against the reference's, so they check
its chat template and image token expansion. It also writes the vision
results out (`--vision_output_prefix`), and the test checks them first, against the eager
encoder's within the prompt's `vision_tolerances` (default: atol 0.2, rtol
0.05, 1% relative L2), so an encoder error shows as such. Image embeddings
affect attention, the KV cache and subsequent tokens. Generation samples the
last real prefill position first, but the test checks finite values and
compares logits at **every** real position, including image tokens. Padding
is excluded. By default the entry's `tolerances` apply to the whole prompt.
If encoder error is amplified at image positions, a prompt can specify
`image_logit_tolerances`. The test then checks image and text rows separately,
using the entry's original limits for text. Justify both sets of limits with
measurements and keep the independent vision and generated-token checks.

The log has the text and, under `generation timings:`, the time of the whole
`iree-run-llm` run (`generate`) and its own times of `prefill` and of one
decode step (`decode_per_token`), of the first prompt, and the same of each
further prompt N as `prefill_turnN` and `decode_per_token_turnN`; for a VLM
also of the encoder (`vision`). `perf_compare.py` compares those of the first and second prompt against the
recent main runs, each as `<test id>:<name>`, as it compares the `run:` of
other models.

These models cannot use a profile run case (e.g. `parallel-profile`):
`iree-run-llm` does not run under Tracy, and the test rejects it.

#### One-shot entries and KV-cache ones for integration tests

A model's KV-cache entry (`<model>-kv-cache`) does not replace its one-shot
entry (`<model>`), although both have the same weights and layers since the
compiler lowers them differently. Therefore, the CI runs both.

The one-shot `main` is static, with 128-token rows. The KV-cache `prefill` has a
dynamic sequence length, and `decode` is static with a single row. As a result:

* Only the one-shot entries cover the fully static paths
* Only the KV-cache entries cover the dynamic paths

The two also check different things: the one-shot entries check all logits
of random tokens, the KV-cache entries check prefill logits and greedy
tokens of real prompts.

## Profiling

A profile run case runs the module with the Tracy runtime and
`TRACY_NO_EXIT=1`, captures it with `tracy-capture` and exports the DSP zones
with `tracy-csvexport -g`, both on the device, from the Tracy runtime package.
Only the CSV is pulled, to `device_outputs/profile.csv` in the test's work
directory, and its path is printed. Both run on the device because the Tracy
port is not reachable from the host when adb talks to a remote adb server, as
in CI, and because the trace is thousands of times the size of the CSV.
The trace is not kept: to look at a profile that fails a check, profile the
model by hand, see [below](#profiling-a-model-by-hand).

The CSV has one row per DSP zone: name, source file, start and duration in ns.
Kernel zones are named after their dispatch function, e.g.
`main$async_dispatch_1_conv_32x64x64x32x3x3_f16xf16xf32`; the other zones have
fixed names ("DSP execution", "Schedule", "Barrier", ...). The export has no
column for the DSP thread a zone ran on, so checks only see names and times.

`profile_checks` says what a model's profile has to show. Each entry names a
check from `stages/profile_checks.py`, its `args`, and optionally the profile
run case it applies to (default `"*"`, every one):

```yaml
run_cases: [parallel, sequential, parallel-profile, sequential-profile]
profile_checks:
  # the two convs run in parallel
  - check: overlap
    run_case: parallel-profile
    args: {a: dispatch_1_conv, b: dispatch_2_conv}
  # the max reads both conv results, so it must not overlap either of them
  - check: no_overlap
    args: {a: dispatch_3_reduction, b: "dispatch_[12]_conv"}
```

`a` and `b` are regular expressions searched in the kernel names. A pattern that
matches no kernel fails the check, so a renamed dispatch cannot pass silently.
The checks:

| check | args | passes if |
|---|---|---|
| `overlap` | `a`, `b` | a kernel matching `a` ran at the same time as another matching `b` |
| `no_overlap` | `a`, `b` | no kernel matching `a` ran at the same time as one matching `b` |
| `max_kernel_concurrency` | `max` | never more than `max` kernels ran at once |
| `min_kernel_concurrency` | `min` | at some point at least `min` kernels ran at once |
| `kernel_count` | `count` | exactly `count` kernels ran |

A new check is a function in `stages/profile_checks.py` decorated with
`@profile_check("<name>")`, taking the `Profile` and its args and raising
`ProfileError`. The args in `model.yaml` are validated against its signature
when the model tree is loaded.


A check that does not pass is a `PROFILE_FAILURE`; a profile that could not be
captured or exported is a `CAPTURE_PROFILE_FAILURE`.
A profile run case with no checks still produces the CSV.

`test_profile_checks.py` tests the checks on hand-written CSVs, without a device.

## Performance

CI compares the run time of every passed test against its average in the same
job of the latest completed nightly runs (`.github/workflows/nightly.yml`), in a
step of its own after the tests:
`perf_compare.py` parses the `-rA` output of the session, the `run:` line under `timings:` of each passed test (or the `prefill:` and `decode_per_token:` lines under `generation timings:` of a token-generation test), and reads the earlier nightly runs' output from their GitHub logs with `gh`.
When no time can be found for any passed test, the check fails.
A case slower than the fail threshold in the nightly holds back the release.

The time is one invocation of the function, as `iree-benchmark-module` measures
it on the device (`--benchmark_min_time=1x`), without starting the process or
loading the module. The rest is printed as `adb_setup:`, but not compared: the
host's wall clock around the adb command minus the invocation, so the adb
round trip, starting the process, opening the DSP session and loading the
module. When there is no plausible device time, the
host's is printed as `run_host:` instead, and the test is not compared.
Profile and debug-malloc run cases are not compared.

A token-generation test has two times, each compared on its own as
`<test id>:<name>`: `iree-run-llm`'s own times of `prefill` and of one decode
step, `decode_per_token`. `generate`, the host's wall clock around the whole
`iree-run-llm` run, is printed but not compared, as `adb_setup:` is not.

The thresholds when a warning is raised are command-line arguments.
To compare a local session:
```sh
# collect the log from stdout
.venv/bin/pytest integration_tests/ -v -rA ... | tee pytest-output.log
# compare against CI's nightly runs
python -m integration_tests.perf_compare --current pytest-output.log \
    --num-recent-runs 5 --max-runs-searched 10 \
    --warn-percent 5 --fail-percent 10 --min-delta-s 0.005 \
    --job test-bazel # or --baseline-log <file>, repeatable
```

## Known failures

A model may record a known failure:

```yaml
expected_outcome:
  status: ACCURACY_FAILURE # or COMPILE_FAILURE, RUNTIME_FAILURE, PROFILE_FAILURE,
                           #    CAPTURE_PROFILE_FAILURE
  reason: "relative L2 error 2.9"
  comment: "measured 2026-08-27"
```

`reason` is a substring that **must appear in the log the failure produces**.

## Skipping a model

A model that is too expensive to run while a known failure stands can opt out
of the default run, while staying in the tree:

```yaml
skip: "known COMPILE_FAILURE; tracked by micro/conv-gelu-4x32x8x50-f16"
```

Its tests are reported as skipped with that reason, before any fixture runs,
so the model is not even imported. `--run-skipped` runs them anyway, e.g.
`--model=Qwen/Qwen3-ASR-0.6B --run-skipped`. Keep its `expected_outcome`
current, so that a run with `--run-skipped` still checks the failure.

## Marks

Tests carry pytest marks, which `-m` selects:

* `reduced`: a [reduced entry](#reduced-entries), set in its model.yaml
  (`marks: [reduced]`).
* `micro`: every model under `micro/`, set by `conftest.py`.
* `host`: a test that needs no device, set in its file
  (`pytestmark = pytest.mark.host`).
* `smoke`: `micro`, `reduced` and `host` together, set by `conftest.py`. CI
  runs it on PRs (`pytest -m smoke` in `test-bazel`); `test-cmake` runs only
  `-m micro`. The nightly runs everything.
* `dispatch_set`: a [comparison of compiled executables](#checking-that-a-reduced-model-can-stand-in-for-the-full-one)
  for each full model covered by a reduced entry. These checks compile the
  full models, so the nightly runs them outside the smoke set.

## Reduced entries

A reduced entry `<org>/<name>-reduced` keeps a subset of the full model's
layers with their original weights. Keep the first and last layer roles
and the transitions between layer types. For example, a residual add can
fuse with the following layer's normalization.

Its `model.py` names the parent and the layers to keep, with
`models/layer_subset.py`:

```python
from integration_tests.models.layer_subset import keep_layers, load_parent

PARENT = "HuggingFaceTB/SmolLM2-135M"


def get_model() -> torch.nn.Module:
    return keep_layers(load_parent(PARENT).get_model(), "model.layers", [0, 1])
```

`keep_layers` replaces the `ModuleList` at the given path with the kept
layers, renumbers their `layer_idx` and updates the config's
`num_hidden_layers`, `layer_types` and per-layer configuration overrides.
For a `KvCacheLM`, use `keep_kv_cache_layers(lm, "model.layers", indices)`
to rebuild the cache with the retained layers' head dimensions.
For Gemma 4, call `reduce_decoder` from `models/google/gemma4_reduced.py`
first. It updates which layers share keys and values and keeps the original
per-layer embedding indices. Then call `rebuild_kv_cache` so only layers
that write their own keys and values have buffers.

### Checking that a reduced model can stand in for the full one

```sh
bazel build //integration_tests:device_test_deps
.venv/bin/pytest integration_tests/test_dispatch_set.py -v -rA                 # every reduced entry
.venv/bin/pytest integration_tests/ -m dispatch_set --model=<org>/<name>-reduced  # one
```

Each nightly comparison takes both compiles from the
prefetcher, which compiles every model with
`--iree-hal-dump-executable-configurations-to`: one file per distinct
executable, after the compiler picked its lowering strategy.
Executables are compared without what changes with the number of layers:
dispatch numbering and how buffer offsets arrive. The test fails if the
reduced entry lacks any of the parent's executables and lists them: add the
layers they come from.

If another full model can use the same reduced entry, list it in that
entry's `ALSO_COVERS` tuple. For example, the Qwen3-4B KV-cache smoke test
also represents Thinking-2507. The nightly checks the reduced entry against
both full models. A skipped parent skips its comparison, so choose an active
parent. The host suite checks that each active generation entry has a
reduced generation test. Use separate entries for text and image generation
when the vision tower or cache layout adds executables.

### Limits of reduced models

The nightly runs the full models to check allocation limits, long weight
transfers, error accumulation across layers and full-model performance.

## Host and device overlap

The device stage (push, run, pull) is serial, one test at a time. The host
stages are not: at the start of the session, the imports and compiles of all
collected tests are queued, in test order, to one background thread
(`prefetch.py`), which runs ahead of the device. It does one import or compile
at a time. Each model is imported once, and compiled once per weights mode,
shared by its run cases.

The imports run in one long-lived child process, so torch loads and warms up
once per session. Each import's whole output (warnings, progress bars, C++
logs) goes to `import.log` next to its `model.mlirbc`, and is printed by the first
test of that model. The child is replaced when its memory grows past 4 GiB (`_RECYCLE_RSS_BYTES`), and after a crash.
