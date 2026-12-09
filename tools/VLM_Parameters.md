# implementation plan for future flags
# iree-run-vlm parameters

This plan lists some flags one may need to introduce for other model families for reference. disregard the last column

Precedence: command-line flags (or `--flagfile`) > HF JSON from `--hf_dir` >
the processor type's class defaults > built-in defaults. "HF JSON source" names
the key that sets a flag's default. Phases: P2 = Qwen3-VL and basic Gemma 3,
P4 = Gemma 4 and Gemma 3 pan-and-scan, P5 = other families.

## General

| Flag | Values (default) | HF JSON source | Needed by | Phase |
|---|---|---|---|---|
| `--hf_dir` | dir with HF JSONs | — | all | P2 |
| `--print_config` | bool | — | all | P2 |
| `--image` | path, repeatable | — | all | P2 |
| `--vision_function` | (`vision`) | — | all | P2 |
| `--prefill_image_function` | (`prefill_image`) | — | all | P2 |
| `--image_token` | vocab string, single token | `config.json` `image_token_id` / `image_token_index` | all: `<\|image_pad\|>` 151655, `<image_soft_token>` 262144, `<\|image\|>` 258880, `<image>`, `<IMG_CONTEXT>` | P2 |
| `--image_prompt` | text with `{image_tokens}` (`{image_tokens}`) | — (generator) | Qwen `<\|vision_start\|>{image_tokens}<\|vision_end\|>`; Gemma 3 `\n\n<start_of_image>{image_tokens}<end_of_image>\n\n`; Gemma 4 `<\|image>{image_tokens}<image\|>`; InternVL `<img>{image_tokens}</img>` | P2 |
| `--image_token_count` | int, check only | `processor_config.json` `image_seq_length` | fixed-count models | P2 |

## Geometry (applied in this order)

| Flag | Values (default) | HF JSON source | Needed by | Phase |
|---|---|---|---|---|
| `--image_pad_to_square` + `--image_pad_square_color` | bool; R,G,B | `do_pad` (LLaVA), `image_mean`·255 | LLaVA expand2square, OneVision multi-image | P5 |
| `--image_resize` | `none` \| `stretch` \| `fit` \| `smart` \| `shortest_edge` \| `longest_edge` \| `patch_budget` \| `area` | `image_processor_type`, `do_resize` | stretch: Gemma 3/3n, SigLIP/PaliGemma; fit: our fixed exports; smart: Qwen; shortest_edge: CLIP/LLaVA; longest_edge: Idefics3/SmolVLM, Pixtral; patch_budget: Gemma 4; area: MiniCPM | P2: none/stretch/fit/smart; P4: patch_budget; P5: rest |
| `--image_size` | WxH | `size.height` / `size.width` | stretch/fit target, pad canvas | P2 |
| `--image_min_pixels`, `--image_max_pixels` | int | `size.shortest_edge` / `size.longest_edge` (Qwen), `min_pixels` / `max_pixels` | Qwen smart_resize (65536 / 16777216 for Qwen3-VL) | P2 |
| `--image_size_multiple` + `--image_size_rounding` | int; `round` \| `floor` \| `ceil` | `patch_size`·`merge_size` (Qwen), `patch_size`·`pooling_kernel_size` (Gemma 4) | Qwen 32/28 round; Gemma 4 48 floor; Pixtral ceil; Idefics3 tile ceil; MiniCPM 56 round | P2 (round) / P4 / P5 |
| `--image_shortest_edge`, `--image_longest_edge` | int | `size.shortest_edge`, `size.longest_edge` (CLIP/Idefics3/Pixtral) | LLaVA 336; Idefics3 1456, SmolVLM 2048; Pixtral 1024 | P5 |
| `--image_upscale` | bool (true) | type | Pixtral false | P5 |
| `--image_short_edge_even` | bool | type | Idefics3/SmolVLM | P5 |
| `--image_max_patches` | int | `max_soft_tokens`·`pooling_kernel_size`² | Gemma 4 (2520) | P4 |
| `--image_resample` | `nearest` \| `box` \| `bilinear` \| `hamming` \| `bicubic` \| `lanczos` | `resample` (PIL int), else type default | Qwen/LLaVA/InternVL/Pixtral/Gemma 4 bicubic; Gemma 3 bilinear; SmolVLM lanczos | P2 |
| `--image_crop` | WxH, center | `do_center_crop`, `crop_size` | LLaVA 336x336 | P5 |
| `--image_pad` + `--image_pad_color` + `--image_pad_position` | bool; R,G,B (0,0,0); `center` \| `bottom_right` | — | our Qwen fit (128 grey, center); LLaVA-NeXT tiles (0, center); Llama 4 (0, bottom_right); Phi-4 (255, bottom_right) | P2 |
| `--image_exif_orientation` | bool (false) | — | JPEG photos (HF `load_image` transposes) | P5 |

## Tiling

| Flag | Values (default) | HF JSON source | Needed by | Phase |
|---|---|---|---|---|
| `--image_tiling` | `none` \| `pan_and_scan` \| `pinpoints` \| `aspect` \| `exact` \| `canvas` | `do_pan_and_scan`, `do_image_splitting`, type | Gemma 3; LLaVA-NeXT/OV; InternVL; Idefics3/SmolVLM; Llama 4 | P4 (pan_and_scan) / P5 |
| `--image_pan_scan_min_crop`, `--image_pan_scan_max_crops`, `--image_pan_scan_min_ratio` | 256, 4, 1.2 | `pan_and_scan_*` | Gemma 3 | P4 |
| `--image_tile_size` | WxH | `max_image_size`, type | 336/384/448/512/364 | P5 |
| `--image_tile_grids` | `CxR,…` | `image_grid_pinpoints` | LLaVA-NeXT | P5 |
| `--image_min_tiles`, `--image_max_tiles` | int | type | InternVL 1..12, Llama 4 16, Phi-4 36 | P5 |
| `--image_global` | `none` \| `first` \| `last` (+ `--image_global_if_tiled`) | type | NeXT/OV/Phi-4 first; InternVL/Idefics3/Llama 4 last | P5 |
| `--image_tile_prompt`, `--image_global_prompt`, `--image_row_end`, `--image_tile_separator` | text with `{row}` `{col}` `{image_tokens}` | — (generator) | SmolVLM row/col/global markers; Llama 4 tile separators; Gemma 3 pan-and-scan sentence | P4 / P5 |

## Values and layout

| Flag | Values (default) | HF JSON source | Needed by | Phase |
|---|---|---|---|---|
| `--image_rescale_factor` | float, 0 = skip | `do_rescale`, `rescale_factor` | all | P2 |
| `--image_mean`, `--image_std` | R,G,B, empty = skip | `do_normalize`, `image_mean`, `image_std` | 0.5: Qwen3-VL, Gemma 3, SmolVLM; CLIP: Qwen2/2.5, LLaVA, Pixtral; ImageNet: InternVL; none: Gemma 4 | P2 |
| `--image_layout` | `nchw` \| `nhwc` \| `patches` \| `patches_hwc` | type | nchw: Gemma 3, SigLIP, CLIP, tiles; patches: Qwen; patches_hwc: Gemma 4 | P2 / P4 |
| `--image_patch_size`, `--image_temporal_patch_size`, `--image_merge_size` | int | same keys | Qwen 16/14, 2, 2; Gemma 4 16 | P2 |
| `--image_pad_patches_to` | int | `max_soft_tokens`·`pooling_kernel_size`² | Gemma 4, if the export keeps HF's 2520 rows | P4 |
| `--image_dtype` | `f32` \| `f16` \| `bf16` \| `u8` (`f32`) | — (export) | vision input type; ours f16 | P2 |

## Debug and test

| Flag | Values (default) | HF JSON source | Needed by | Phase |
|---|---|---|---|---|
| `--pixel_values_output_prefix` | P → `P{image}.npy` | — | host checks | P2 |
| `--vision_output_prefix` | P → `P{image}_{result}.npy` (replaces `--vision_output`) | — | integration tests | P2 |
| `--preprocess_only` | no `--module`; writes the pixel values only | — | host checks against HF | P2 |
