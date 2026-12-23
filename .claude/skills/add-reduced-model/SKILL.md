---
name: add-reduced-model
description: Add or fix the reduced entry (`<org>/<name>-reduced`) of an integration-test model, the reduced version of a full model with most repeated layers left out that PR CI runs instead of the full model. Use when a new model is added to integration_tests/models/, when a model's reduced entry is missing or test_dispatch_set fails, or when the user asks for "the reduced model" of an entry.
---

# Add a reduced entry

The rules are in `integration_tests/README.md`, section "Reduced entries". Read
that section first. This is the order of work.

1. **Read the parent.** Open its `model.py` and `model.yaml`, and its HF
   config (`~/.cache/huggingface/hub/models--<org>--<name>/snapshots/*/config.json`,
   or `AutoConfig.from_pretrained` with the pinned revision). List the layer
   kinds and the order they come in: `layer_types`, per-layer head sizes,
   KV-shared layers, layers that take extra inputs (deepstack, per-layer
   embeddings), and vision or audio towers with their own blocks.
2. **Check whether it needs one.** If another full entry with the same
   architecture already has a reduced entry, add the new full entry to the
   reduced entry's `ALSO_COVERS` tuple and run step 5. Keep the extra
   comparison if it passes. If it fails, remove that tuple member and
   add a dedicated reduced entry.
3. **Pick the layers.** Keep a short run of layers that has
   - every kind of layer,
   - every pair of kinds that follow each other in the full model: a layer's
     residual add is fused with the next layer's norm, so a boundary between
     two kinds is a kernel of its own,
   - the kinds of the first and the last layer, which follow the embeddings
     and feed the final norm.

   For a model whose layers are all alike, that is layers 0 and 1. For
   gemma-3 (five sliding layers, then one full one, repeated) it is four,
   e.g. sliding, sliding, full, sliding. Keep the inputs the module takes the
   same as the parent's. Write down why in the `model.py` docstring.
4. **Write the entry** `integration_tests/models/<org>/<name>-reduced/`:
   - `model.py`: `PARENT = "<org>/<name>"`, `get_model()` from
     `load_parent(PARENT).get_model()` plus `keep_layers` or
     `keep_kv_cache_layers` (`integration_tests/models/layer_subset.py`).
     Architecture-specific config fixes go here, with a comment.
   - `model.yaml`: the parent's `inputs`, `weights` and `run_cases`,
     `marks: [reduced]`, and the parent's tolerances for now.
5. **Compare on the host:**
   `.venv/bin/pytest integration_tests/ -v -rA -m dispatch_set --model=<org>/<name>-reduced`.
   For each missing executable the failure lists, find the layer it comes
   from (its label names the op and shapes), add that layer, and run it
   again. Done when nothing is missing. Executables
   only in the reduced entry are fine, but mention them.
6. **Run on the device.** Check that it is idle first (see CLAUDE.md), then
   `.venv/bin/pytest integration_tests/ -v -rA --model=<org>/<name>-reduced`.
   For a token-generation entry, a `NearTieError` at import means the
   prompt or `max_new_tokens` has to change.
7. **Set the tolerances** to about 3x the measured error (relative L2 and
   max abs from the log), with a `# Measured <date>:` comment as other
   entries have.
8. **Finish:** run `uvx pre-commit run --files <changed files>`. Report the
   dispatch_set result and the measured errors against the tolerances.

Don't change the parent entry.
