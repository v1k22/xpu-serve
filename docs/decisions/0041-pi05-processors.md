# 0041: π0.5's processors (normalization, cameras of any size) and LIBERO

Status: **accepted**, done · 2026-11-29

## Context

xpu-serve served one π0.5 checkpoint, `lerobot/pi05_base`, whose processors normalize nothing, and refused a
checkpoint with normalization statistics by name. A success rate needs a checkpoint trained for a benchmark:
`lerobot/pi05_libero_finetuned_v044`, LeRobot's LIBERO fine-tune (97.5 % on its four suites as LeRobot reports it).
Three things kept it from loading or from acting as LeRobot does:

- its policy_preprocessor.json normalizes the state (MEAN_STD) before the state's bins go into the prompt, and its
  policy_postprocessor.json unnormalizes the actions, with statistics in `policy_*processor_step_*.safetensors`
  beside the weights (which the weight store read as weights, two files holding the same names);
- its config declares 256 x 256 cameras and LeRobot's LIBERO environment renders 360 x 360; LeRobot's
  `_preprocess_images` resizes any size to the network's 224 square (openpi's `resize_with_pad_torch`: bilinear,
  aspect kept, zeros around), where the policy API refused an image not at its camera's size;
- its weights are under `model.` (LeRobot's PI05Policy saves its PI05Pytorch so; pi05_base, converted from openpi,
  has no prefix), and its cameras are not in alphabetical order (image, image2, empty_camera_0), which a parsed
  nlohmann::json would give.

## Decision

- pi05 reads its processors (`pi05::read_processors`): the normalizer's mode for STATE and the unnormalizer's for
  ACTION, each with its statistics, in LeRobot's four modes (MEAN_STD, MIN_MAX, QUANTILES, QUANTILE10) as
  `normalize_processor.py` computes them in float32; a feature without statistics is left as it comes, as LeRobot
  leaves it. Steps it does not run are refused by name: a rename map, relative actions, normalized images, a
  tokenizer length other than the config's, any step it does not know.
- A policy says whether it resizes (`PolicySpec::any_camera_size`, `/v1/policy/info`'s `any_camera_size`). pi05
  does, so the API takes a camera at any size and pi05 resizes it as LeRobot does (`image::resize_bilinear_unit`:
  torch's bilinear interpolate on u8 / 255, then the clamp and the centred padding). The size config.json declares
  stays in the info as the size the checkpoint was trained at.
- Processor state files are side files: the weight store skips them and `convert` copies them into a pack
  (`is_processor_state_file`).
- Weight names are found under either prefix; cameras keep config.json's order.

## Evidence

Against LeRobot 0.7.0 in float32 (its whole pipeline: preprocessor, predict_action_chunk, postprocessor; raw state,
cameras at the declared sizes, one camera, and cameras at 360 x 360 and 320 x 240), max |action difference|:

| Checkpoint | cpu-ref f32 | B60 f32 | B60 f16 |
|---|---|---|---|
| pi05_libero_finetuned_v044 | 4.5e-6 | 3.6e-6 | 9.6e-4 |
| pi05_base | 9.2e-6 | | |

Prompt token ids equal in every case.

LIBERO success through LeRobot's own evaluation loop (Arc B390, LIBERO-Spatial, 500 episodes each, the same
episodes and noise seeds): f16 96.6 %, q8 96.8 %, q4 96.8 % (LeRobot reports 97.0 %); f16 on LIBERO-Object 99.6 %
(LeRobot 99.0 %). Details in model_recipes.md (π0.5 on LIBERO).

## Not done

- LeRobot's other processor steps (renamed observations, relative actions, image normalization) and π0.5's
  proprioceptive memory: refused by name.
- A camera image is resized on the host for every call (one at the network's 224 square is not).
