# Running an example

Assumes you have already produced a `.vmfb` — see [compiling.md](compiling.md).

## Choose an example

Same idea as in [compiling.md](compiling.md), plus the entry point and input shapes,
which are the only things that actually differ between the two examples:

```sh
EXAMPLE=matmul
FUNCTION=matmul
INPUTS="--input=32x32xf16=1 --input=32x32xf16=1"
```

```sh
# ...or the attention layer:
EXAMPLE=attention_layer
FUNCTION=main
INPUTS="--input=4x1024x128xf16=1 --input=4x1024x128xf16=1 --input=4x1024x128xf16=1"
```

Then, matching the variables from [compiling.md](compiling.md):

```sh
OUT="$PWD/examples/$EXAMPLE/dump"
```

`$INPUTS` is deliberately left unquoted where it is used below, so that it splits into
one argument per `--input=`.

## Run on the Hexagon DSP

**Requires** an Android phone with a Hexagon DSP, connected over ADB, and the Android
NDK installed (see the top-level [README](../README.md)). Verify the device first:

```sh
adb devices
```

### Build the runtime

#### Bazel

The runtime is cross-compiled for Android AArch64 plus the DSP and packaged as a zip.
It does not depend on which example you picked, so this only needs doing once:

```sh
bazel build //plugins/runtime/hexagon:hexagon_runtime_aarch64_android

RUNTIME_ZIP="$PWD/$(bazel cquery --output=files \
  //plugins/runtime/hexagon:hexagon_runtime_aarch64_android 2>/dev/null | head -n1)"
```

#### Cmake & Ninja

Perform the cmake & ninja build:

```sh
build_tools/cmake/all_in_one.sh
```

Set the variable for the IREE runtime:

```sh
RUNTIME_ZIP="$PWD/build-artifacts-cmake/hexagon_runtime_aarch64_android.zip"
```

### Deploy the runtime

Push and unpack it:

```sh
REMOTE_DIR=/data/local/tmp/hexagon-example

adb shell "rm -rf '$REMOTE_DIR/bin' '$REMOTE_DIR/lib'"
adb shell "mkdir -p '$REMOTE_DIR'"
adb push "$RUNTIME_ZIP" "$REMOTE_DIR"
adb shell "unzip -o '$REMOTE_DIR/hexagon_runtime_aarch64_android.zip' -d '$REMOTE_DIR'"
adb shell "chmod +x '$REMOTE_DIR/bin/'*"
```

The zip contains:

| Path | Contents |
|---|---|
| `bin/iree-run-module` | IREE runtime for the ARM host side, with the Hexagon HAL driver linked in. |
| `bin/iree-benchmark-module` | Same, for benchmarking. |
| `bin/iree-run-llm` | Token generation loop for LLMs exported with `prefill`/`decode`, see [Run an LLM](#run-an-llm). |
| `lib/hexagon/libhexagon_dsp_skel.so` | The DSP-side runtime. |
| `lib/libc++_shared.so` | NDK C++ runtime, required to match the build. |

### Push the model

```sh
adb push "$OUT/$EXAMPLE.vmfb" "$REMOTE_DIR/"
```

### Run

`DSP_LIBRARY_PATH` must point at the directory holding `libhexagon_dsp_skel.so`:
In order to avoid crashing the device on OOM error: reset the priority of the process: `echo 1000 > /proc/self/oom_score_adj`

<details>
<summary>Why OOM would crash the device</summary>

`adbd` runs with `oom_score_adj` -1000, which means the process is never killed
on OOM, and everything started with `adb shell` inherits it. When memory runs
out, Android then kills `system_server` (-900) instead of `iree-run-module`,
and the entire device crashes. A process may raise its own score without root, so
setting it to 1000 (the highest score) makes the run the first one that is
killed, before the `system_server`.

</details>

```sh
adb shell "echo 1000 > /proc/self/oom_score_adj && \
  export DSP_LIBRARY_PATH=$REMOTE_DIR/lib/hexagon && \
  $REMOTE_DIR/bin/iree-run-module \
    --module=$REMOTE_DIR/$EXAMPLE.vmfb \
    --function=$FUNCTION \
    $INPUTS \
    --device=hexagon \
    --output=@$REMOTE_DIR/$EXAMPLE-output0.npy"
```

## Run an LLM

`iree-run-llm` runs a model exported as `prefill` and `decode` with the KV
cache in module state (`KvCacheLM` in
[integration_tests/models/kv_cache.py](../integration_tests/models/kv_cache.py)),
in a greedy generation loop: it tokenizes the prompt with the model's
HuggingFace `tokenizer.json`, prefills it, then calls `decode` once per token
and prints the text as it is generated. Timings go to stderr.

```sh
adb push tokenizer.json model.vmfb "$REMOTE_DIR/"
adb shell "echo 1000 > /proc/self/oom_score_adj && \
  export DSP_LIBRARY_PATH=$REMOTE_DIR/lib/hexagon && \
  $REMOTE_DIR/bin/iree-run-llm \
    --module=$REMOTE_DIR/model.vmfb \
    --device=hexagon \
    --tokenizer=$REMOTE_DIR/tokenizer.json \
    --max_new_tokens=32 \
    --prompt='The capital of France is'"
```

`--max_seq_len`, `--block_seq_stride` and `--min_prefill_blocks` must match
the export (defaults: 128, 32 and 2, as in
`HuggingFaceTB/SmolLM2-135M-kv-cache`). The prompt is used as is, no chat
template is automatically applied. `--prompt_file` takes the prompt from a file
instead of from the command line. This can help to avoid quoting issues with
`adb shell`. Generation stops at the tokenizer's EOS token, or at the IDs given
with `--stop_token_id` (can be specified multiple times, take IDs them from the
model's `generation_config.json`).

Several `--prompt` and `--prompt_file` flags, mixed in any order, run as
turns of one conversation: each further prompt is prefilled after the tokens
so far, including the last generated one (e.g. the end-of-turn token), and
generated from in turn. Only the first prompt gets the tokenizer's special
tokens (e.g. BOS). `--max_new_tokens` applies to the prompts after it, up to
the next `--max_new_tokens` (64 before the first). `--prefill_logits_output`
applies to the next prompt only. All prompts, each padded, and the generated
tokens have to fit in `--max_seq_len`.

```sh
  $REMOTE_DIR/bin/iree-run-llm ... \
    --max_new_tokens=32 --prompt='The capital of France is' \
    --max_new_tokens=16 --prompt=' The capital of Germany is'
```

With `--interactive`, further prompts are read from stdin after those on the
command line, which may then be omitted: `iree-run-llm` prints `prompt> `,
reads a line and generates from it as a further turn, until EOF (Ctrl-D) or
until the KV cache has no room for another prompt. The line ending is dropped,
all else is used as is, also leading spaces; empty lines are ignored. A line
that does not fit in the KV cache any more is skipped with a message. The
`--max_new_tokens` after the last prompt on the command line applies to all
prompts from stdin, a `--prefill_logits_output` there to the first one. On the
phone, `adb shell -t` gives the tool a terminal; prompts can also be piped in:

```sh
adb shell -t "... $REMOTE_DIR/bin/iree-run-llm ... --max_new_tokens=32 --interactive"
printf ' The capital of Germany is\n' | adb shell "... $REMOTE_DIR/bin/iree-run-llm ... \
    --prompt='The capital of France is' --interactive"
```

### Image + text (VLM)

A VLM's language model takes image features in `prefill`, after the prompt
(`Qwen3VLKvCacheLM` in
[integration_tests/models/qwen3_vl.py](../integration_tests/models/qwen3_vl.py)).
With image features, `iree-run-llm` takes one prompt only, for now, and no
`--interactive`.
The prompt must already hold the image's tokens: for Qwen3-VL, the chat
template with its one `<|image_pad|>` repeated once per image embedding (64
for a 256x256 image). The features come either from files, in
`iree-run-module`'s `--input` syntax, in prefill's argument order:

```sh
  $REMOTE_DIR/bin/iree-run-llm --module=$REMOTE_DIR/model.vmfb ... \
    --prefill_input=@image_embeds.npy --prefill_input=@deepstack0.npy \
    --prefill_input=@deepstack1.npy --prefill_input=@deepstack2.npy \
    --prefill_input=2xi64=8,8
```

or from the vision encoder, run on the device first. It is a function of the
model's module, exported as `vision` next to `prefill` and `decode`. Its
results stay on the device and go to `prefill` as they are:

```sh
  $REMOTE_DIR/bin/iree-run-llm --module=$REMOTE_DIR/model.vmfb ... \
    --vision_function=vision --vision_input=@image.npy
```

`image.npy` is the image as the encoder takes it: for Qwen3-VL `[1, 3, 256,
256]` f16, RGB in 0..1. The stats then also give the encoder's time
(`vision:`). `--vision_output=@vision_output0.npy`, once per result, also
writes the encoder's results to files, e.g. to compare them with the
reference.

`iree-run-llm` knows nothing about the model, so `image.npy` and the prompt
are prepared on the host, by the model entry's processor
([integration_tests/models/vlm_preprocessor.py](../integration_tests/models/vlm_preprocessor.py)),
the same one the integration tests use. It fits the image to the encoder's
size (`--fit=stretch`, the default, or `--fit=pad` to keep the aspect ratio)
and puts the prompt into the chat template with the image's tokens
expanded:

```sh
.venv/bin/python -m integration_tests.tools.preprocess_vlm \
  --model=Qwen/Qwen3-VL-2B-Instruct-kv-cache --image=photo.jpg \
  --prompt="Describe this image in one short sentence." -o out/
adb push out/image.npy out/prompt.txt $REMOTE_DIR/
# then iree-run-llm ... --vision_input=@image.npy --prompt_file=prompt.txt
```

## DSP-side debug logging

DSP output does not appear on stdout; it goes to the Android log. Enable it by writing a
FARF mask next to the DSP library, named after the binary:

```sh
adb shell "printf '0x1f\n' > $REMOTE_DIR/lib/hexagon/iree-run-module.farf"
```

Then watch it while the model runs, in a second terminal:

```sh
adb logcat -s adsprpc
```

## Profiling with Tracy

### Build the Tracy-enabled runtime

#### Bazel

Build the tracing variant of the IREE runtime:

```sh
bazel build //plugins/runtime/hexagon:hexagon_runtime_aarch64_android_tracy

RUNTIME_ZIP_TRACY="$PWD/$(bazel cquery --output=files \
  //plugins/runtime/hexagon:hexagon_runtime_aarch64_android_tracy 2>/dev/null | head -n1)"
```

#### Cmake & Ninja

Perform the cmake & ninja build:

```sh
build_tools/cmake/all_in_one.sh
```

Set the variable for the tracing variant of the IREE runtime:
```sh
RUNTIME_ZIP_TRACY="$PWD/build-artifacts-cmake/hexagon_runtime_aarch64_android_tracy.zip"
```

### Deploy the runtime

Deploying work exactly as above, just using the different ZIP file:

```sh
REMOTE_DIR=/data/local/tmp/hexagon-example

adb shell "rm -rf '$REMOTE_DIR/bin' '$REMOTE_DIR/lib'"
adb shell "mkdir -p '$REMOTE_DIR'"
adb push "$RUNTIME_ZIP_TRACY" "$REMOTE_DIR"
adb shell "unzip -o '$REMOTE_DIR/hexagon_runtime_aarch64_android_tracy.zip' -d '$REMOTE_DIR'"
adb shell "chmod +x '$REMOTE_DIR/bin/iree-run-module'"
```

Forward the Tracy port and run with `TRACY_NO_EXIT=1` so the process waits for a
collector to attach:

```sh
adb forward tcp:8086 tcp:8086

adb shell "echo 1000 > /proc/self/oom_score_adj && \
  export DSP_LIBRARY_PATH=$REMOTE_DIR/lib/hexagon && \
  TRACY_NO_EXIT=1 $REMOTE_DIR/bin/iree-run-module \
    --module=$REMOTE_DIR/$EXAMPLE.vmfb \
    --function=$FUNCTION \
    $INPUTS \
    --device=hexagon"
```

Then attach the Tracy UI (expected version `0.11.2`), or capture headlessly.
DSP hardware counters can be selected per run:

```sh
--hexagon_pmu_events=0x0003,0x0004
```

See [`plugins/runtime/hexagon/README.md`](../plugins/runtime/hexagon/README.md) for the
profiler details and the full PMU event list.
