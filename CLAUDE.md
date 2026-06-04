# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

**EmbodiedComp** is a closed-loop benchmark that measures how lossy **image compression** degrades a **Vision-Language-Action (VLA)** robot policy's task success. A codec is inserted *inside* the perception→action loop, so distortion accumulates over hundreds of control steps. The headline metric is **Success Rate vs. average BPP** (bits-per-pixel), plus the number of **steps** to completion (efficiency). Paper: arXiv:2512.11612.

The simulated task is a UR5e arm performing a "Lift" task (`LiftTest` env) against randomized table textures and objects, driven by one of three policies: **OpenVLA-OFT**, **Pi0-FAST**, or **Pi0.5**.

## Commands

```bash
# Environment (see gotcha: env file name is "Ecomp2", README says "Ecomp")
conda env create -f environment.yml          # or: conda env create -n Ecomp
conda activate Ecomp2
pip install -r requirement.txt               # alternative to conda (note: filename has no 'e')
pip install -e packages/openpi-client        # required client for pi.py

# Sanity-check the simulator only (renders an UR5e doing a dummy action)
python minimal_work_example.py

# Run the OpenVLA-OFT benchmark (in-process model, needs ~20GB VRAM)
python openvla.py

# Run the Pi0 / Pi0.5 benchmark — START THE OPENPI SERVER FIRST (see doc/pisetup.md),
# then it connects to a websocket policy at host 0.0.0.0:8000
python pi.py

# Codec PSNR-vs-BPP sweep (used to design the Quality-Downsampling tables).
# Reads compress/codec/test/a.png; requires CUDA.
python -m compress.compressimg

# Unit tests (only the openpi-client package ships tests)
pytest packages/openpi-client/src/openpi_client/image_tools_test.py
pytest packages/openpi-client/src/openpi_client/msgpack_numpy_test.py
```

There is no lint/format/CI configuration in this repo.

## Configuring a benchmark run

Both `openvla.py` and `pi.py` are configured by editing the **`#====BENCHMARK PARAMETERS====`** block at the top of the file before running — there is no CLI. Key knobs: `PROMPT`, `BENCHMARKINFO` (output folder), `AGENT` (metadata label), `HORIZON`, `episodes_times`, `Control_freq`, `do_baseline`, `SAVEVIDEO`, and `ISDISPLAY` (**set `False` for headless machines** — `True` requires a MuJoCo display).

- `openvla.py`: set the checkpoint via `GenerateConfig.pretrained_checkpoint` (default `qruisjtu/openvla_ur5_finetuned`) and `unnorm_key` must match training.
- `pi.py`: the policy server host/port are hardcoded in `__main__` (`WebsocketClientPolicy(host="0.0.0.0", port=8000)`).

Results land in `data/benchmark/<BENCHMARKINFO>/`: per-codec subfolders with `result_*.json`, saved first-frame PNGs, optional rollout `.mp4`s, a `summary_*.json`, and a `bpp_successrate.png` plot.

## Architecture

### The benchmark loop (the two entry points are near-mirror images)
`openvla.py` and `pi.py` share the same structure; they differ only in **how the policy is invoked** and the **observation dict keys** each model expects:

1. Sweep over `MODELLIST` (codecs) × `MODELQUADOWN[codec]` (a list of `[quality, downsample]` pairs).
2. For each setting, call `cpr.changenet(model, q, d)` then run `episodes_times` episodes of `LiftTest`.
3. Each step: `build_obs_ur5(obs, ...)` extracts the two camera images (`agentview_image`, `robot0_eye_in_hand_image`, both flipped `[::-1,::-1]`), optionally compresses them via `cpr.compress(...)`, and packs the model-specific obs dict.
4. The policy returns an action chunk; actions are replayed open-loop for a few steps, then re-planned. Success is checked directly via `env._check_success()`.
5. `cpr.bpp` accumulates per-frame BPP; the per-setting average becomes the x-axis of the success-rate curve.

| | `openvla.py` | `pi.py` |
|---|---|---|
| Policy call | in-process `get_action(...)` from `vla/openvla_oft` | `policy.infer(obs)["actions"]` over websocket |
| Obs image keys | `full_image`, `wrist_image` | `base_rgb`, `wrist_rgb` |
| `state` vector | 9-dim (7 joints + 0 + gripper) | 8-dim (7 joints + gripper) |
| Server needed? | No (loads model locally) | **Yes** — external openpi server |

When editing benchmark behavior, **change both files** unless the change is genuinely policy-specific.

### `compress/compressimg.py` — the codec layer
- `COMPRESSIMG` is the facade used by the benchmark. `changenet(model, quality, downsample)` selects a codec; `compress(arr) -> (rec_np, bpp)` downsamples → encodes/decodes → upsamples back, and appends bpp to `self.bpp`. Call `initcache()` to reset accumulated bpp.
- Codecs subclass the `Codec` ABC: `CompressAICodec` (neural codecs from the `compressai` zoo), `JpegCodec`/`WebpCodec` (Pillow), and `AICODECEXT` subclasses (`LICHPCMCodec`, `DCAECodec`, `RwkvCodec`) that load checkpoints from external repos cloned into `compress/codec/<RepoName>/` (disabled by default — commented out of `MODELLIST`).
- **`MODELLIST`** = codecs the benchmark actually runs. **`MODELQUADOWN`** = per-codec `[quality, downsample]` pairs hand-picked from the upper-left envelope of each codec's PSNR-vs-downsampling curve so that *all* codecs span the same ~0.01–0.10 BPP range and are comparable. **`DOWNSAMPLEGRADE`** maps fraction strings (`'1/4'`, `'1/2'`, …) to integer `n/8` scale grades.
- **Requires CUDA** — `compressimg.py` asserts `torch.cuda.is_available()` at import time.

### Adding a codec (the main extension point)
1. Subclass `Codec` (or `CompressAICodec` / `AICODECEXT`) and implement `compress(image_array) -> (decoded_np_uint8, bpp_float)`.
2. Register it in `COMPRESSIMG.changenet`'s `codec_map` (anything not listed there falls through to `CompressAICodec`).
3. Add the name to `MODELLIST` and a tuned `[quality, downsample]` list to `MODELQUADOWN`.
The README has a worked example. To swap *what gets compressed*, edit `build_obs_ur5` in `pi.py` / `openvla.py`.

### `robosuite/` — vendored fork (NOT the pip package)
This is a customized copy of robosuite 1.5.1. Edits here are first-class repo code:
- **`environments/manipulation/lift_test.py` (`LiftTest`)** is the benchmark task. It randomizes the manipulated object (chosen from milk/can/cube/bottle/lemon/bread/cereal/nuts/capsule/hammer) and the table material, exposes the randomization via `env_metadata()` (logged into result JSONs), and defines `_check_success()` as "object lifted > 0.12 m". Several other custom envs (`ball`, `button`, `can`, `Milk`, `lift2`, `ball_and_cube`) are registered in `robosuite/__init__.py`.
- **`wrappers/data_collection_wrapper.py` (`Pi0UR5DataWrapper`)** captures teleoperation demos in the format the VLA models are fine-tuned on.
- UR5e composite controller config: `robosuite/controllers/config/robots/default_ur5e.json` (loaded by both entry points).

### `vla/` — policy integrations
- **`vla/openvla_oft/`**: a vendored OpenVLA-OFT checkout. `openvla.py` does `sys.path.append("vla/openvla_oft")` and imports `get_model`/`get_action`/`get_processor`/projectors/`get_action_head` from `experiments/robot/`. Training/LoRA-merge scripts live in `vla/openvla_oft/vla-scripts/`.
- **`vla/openpi/`**: config snippets (`ur5_policy.py` with `UR5Inputs`/`UR5Outputs` transforms, `config.txt`) meant to be **copied into a separate openpi installation** — see `doc/pisetup.md` for the full server setup.

### `packages/openpi-client/`
Installable client (`openpi_client`) used only by `pi.py` to talk to the openpi policy server: `WebsocketClientPolicy(host, port).infer(obs)`.

### `utils/`
`data_acq.py` (teleop data collection via keyboard/SpaceMouse/DualSense using `Pi0UR5DataWrapper`) and `playback.py` (record/replay trajectories). Not part of the benchmark run path.

## Gotchas
- **CUDA is mandatory** (codec import asserts it). The neural codecs and both VLA backends run on GPU.
- **Conda env name mismatch**: `environment.yml` defines `Ecomp2`, but the README's `conda activate Ecomp` / `-n Ecomp` disagrees. Use whichever name you actually created.
- **`requirement.txt`** is the real filename (README references `requirment.txt`).
- `pi.py` only works once an external openpi server is running; `openvla.py` is self-contained but downloads weights from HuggingFace on first run.
- The episode loop wraps each attempt in a `try/except` with up to 5 retries — failures are logged and counted as failures rather than crashing the sweep.
