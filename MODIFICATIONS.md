# Modifications in this fork (Wan2GP-mac)

This repository is a fork of [deepbeepmeep/Wan2GP](https://github.com/deepbeepmeep/Wan2GP), modified to run better on Apple Silicon Macs (MPS).
It is **not** an official WanGP release, and its changes are **not endorsed** by the WanGP Licensor. The WanGP Community License 2.0 (`LICENSE.txt`) applies unchanged.
These notes record the modifications as required by section 4.1(d) of that license.

## 2026-12-07: merge of upstream WanGP v20.41 (`5c3d1d9e`) and the Mac fixes it needed (`mac-v0.2.7`)

Upstream brings mmgp 4.8.0 (written for CUDA), MiniMax H3-Image and P-H3-Image, and many new models. Everything this file lists before stays. New Mac changes:

1. **`mmgp/pinned.py`:** without CUDA, pinned-memory registration is bookkeeping only (`cudaHostRegister`/`Unregister` skipped, no CUDA thread pool, `collect()` uses `torch.mps.synchronize`).
2. **`shared/mps/device_patch.py`:** the faked device properties gain `L2_cache_size` (1 GB, so `mlp_chunk_rows` leaves MLPs unchunked; tested: unchunked was no slower) and `is_integrated = False`; the faked event gains real timing when `enable_timing=True` (upstream's `_compute_rate` divided by its zero).
3. **MiniMax H3 `lora_affine.py`, `pdd.py`, `h3_image.py`, `hyperflow.py`, `lora_tables.py`:** float64 work moved to the CPU before the cast (MPS has no float64), as the fork's rule says.
4. **`shared/image_vae/output.py` `blend_edge_`:** the ramp is built on the CPU in float64, then moved (tested: MPS equals CPU exactly).
5. **LTX-2 `video_vae.py`:** `frames.is_cuda` became `frames.device.type != "cpu"` (two places), so MPS frames are not handed to numpy.
6. **`preprocessing/rembg/native.py`:** allows MPS.
7. **`requirements.txt`:** upstream's, plus `torchcodec==0.17.0` on macOS (`0.10.0` elsewhere). **`setup.py`:** the MPS profile keeps the fork's memory profiles by RAM (3 above 60 GB, 4 above 30 GB, else 5).

Known gaps (CUDA-only upstream code, not fixed): Hi3D `channel_moments`, dwpose, face_analysis.

Measured on an M4 Max (128 GB), PyTorch 2.15.0, same jobs and seeds as 2026-11-01:

| Job | 2026-11-01 (`mac-v0.2.6`) | 2026-12-07 (`mac-v0.2.7`) | Output |
|---|---|---|---|
| LTX-2.5 Distilled, 832x480, 97 frames | 154 s | 164 s | compared side by side with November's |
| Qwen Image Edit 2511, 2 steps | 477 s | 607 s | compared side by side with November's |
| MiniMax H3 FL2VA Pruned PDD, 512x288, 107 frames | 596 s (34.4 s/step) | 785–833 s (46.6–50.8 s/step) | SSIM 0.989 against the old code's run today |

**The H3 slowdown has two parts.** The November code (`mac-v0.2.6`) run today on the same machine took 753 s (41.8 s/step): about 7 s/step comes from the machine, most likely macOS 26.7.3 (installed 2026-11-10); stopping Docker made no difference. The merge adds about 5–9 s/step; profiling it is left for a later version (owner, 2026-12-07).

## 2026-11-01: PyTorch 2.15.0 on Apple Silicon (`mac-v0.2.6`)

1. **`setup_config.json`: the `mps` profile pins `torch==2.15.0 torchvision==0.29.2 torchaudio==2.11.1`** (was 2.14.1, 0.29.1, 2.11.0). `torchcodec==0.17.0` is unchanged.
   Other profiles are not touched, so NVIDIA and AMD installs behave as before.

**MPS now requires macOS 15 or later**: on macOS 14, PyTorch 2.15 reports MPS as unavailable, although its wheels still install there.

2.15 fixes the bugs behind `mac-v0.2.2` and `mac-v0.2.4`/`mac-v0.2.5` upstream: raw MPS `F.pad` was correct for every form in the lab's pad test, and a one-call MPS-to-CPU `float64` copy now raises an error instead of returning zeros.
The fork's `pad_frames` and move-then-cast code stay: they are still correct. GPU command buffer failures, such as out of memory, now raise errors instead of returning zeros.

Measured on an M4 Max (128 GB), 2.14.1 against 2.15.0, same jobs and seeds, fork code unchanged. Each 2.15 run happened with a large download in the background; the 2.14 baselines did not:

| Job | 2.14.1 | 2.15.0 | Output |
|---|---|---|---|
| LTX-2.5 Distilled, 832x480, 97 frames | 163 s | 154 s | SSIM 0.959 against 2.14 |
| Qwen Image Edit 2511, 2 steps | 676 s | 477 s | SSIM 0.989 against 2.14 |
| MiniMax H3 Ref2VA Pruned PDD, 1024x576, 124 frames | 2,128 s | 2,416 s | Decoded video and audio bit-identical |
| MiniMax H3 FL2VA Pruned PDD, 512x288, 107 frames | about 13 min | 596 s | Decoded video and audio bit-identical |

The H3 Ref2VA slowdown (+14%) is unexplained and may come from the background download. The FL2VA 2.14 time is approximate.
Weight transfers through mmgp's `_PinnedStager` were exact in 5 of 5 runs. Video and audio decoding through torchcodec were byte-identical on one H3 clip.

## 2026-10-22: the same time-axis pad fix for Wan Uni3C and the H3 control mask (`mac-v0.2.5`)

The MPS fault below is exact: `F.pad` on the time axis alone (spatial pad zero), at the front or the end, constant or replicate,
is wrong once a frame has 65,536 pixels or more (65,535: correct). Pads of space and time together are correct, so the Wan, Qwen
Image, LongCat and Hunyuan VAEs are not affected; the H3 transformer's frame pad (3D) and LongCat's latent pad are not either.
1. **`shared/kernels/vae_ops.py`: `pad_front_frames` became `pad_frames(x, front=0, back=0, mode="constant"|"replicate")`**
   (MPS: `torch.cat` of zero frames or edge-frame copies; other devices: `F.pad` as before). `pad_front_frames` remains, calling it.
2. **`models/wan/camera_control/uni3c.py`**: the condition chunks' leading empty frames (on the GPU, wrong on MPS from 480x832 up).
3. **`models/minimax_h3/pipeline.py` (`_resize_video_mask`)**: the control mask's trailing replicated frames. The mask is in RAM
   today, so this was correct already; the change keeps it correct if it moves to the GPU.
Tested against CPU `F.pad` for every form at 255x257, 256x256 and 576x1024 (lab `tools/test_pad_frames.py`: all pass). Uni3C
has not been run on a Mac.

## 2026-10-22: MiniMax H3 video VAE encodes pictures correctly on MPS (`mac-v0.2.4`)

1. **`shared/kernels/vae_ops.py`: new `pad_front_frames(x, front)`**, used by `frame_group_norm` and by
   **`models/minimax_h3/components/video_autoencoder.py`** (`MiniMaxH3VideoCausalConv3d.forward`) for the causal zero frames.
   PyTorch 2.14.1 on MPS corrupts a constant `F.pad` on the time axis of a 5D tensor once a frame exceeds about 4k pixels (the
   copied frames come back wrong; spatial padding is fine; 8x8 and 64x64 frames are fine, 290x514 is not). On MPS the zero frames are
   now joined with `torch.cat`; other devices keep `F.pad`, so NVIDIA and AMD behave as before.
   Effect: every H3 picture encode on the Mac was wrong (start/end frames, reference images, control videos). FL2VA rendered a
   flat brown field because it copies the start frame's latent into frame 0; Ref2VA only got a loose redraw of its references.
   Measured (512x288 start frame, encode then decode): latent cosine against a CPU fp32 encode went from −0.47 (fp32) / NaN (fp16)
   to 1.0000 untiled and 0.9867 tiled, the same as CPU tiled against CPU untiled; the decoded picture SSIM went from 0.19 to 0.53,
   equal to the CPU encode's.

## 2026-10-21: merged upstream `fdc63bdf`, H3 audio continuity (`mac-v0.2.3`)

Upstream's one commit (2026-10-19, 10 files) merged into `mac-fixes` with no conflicts; our MPS edits in `pipeline.py` and the
`torchcodec` pin are untouched. It brings: H3 sound that runs 0.1 s past each window so sliding windows and Continue Video join
cleanly (saved H3 videos keep that 0.1 s tail); an "End Image Strength" setting for H3 FL2VA and Ref2VA (default 1 = as before);
Discard Last Frames in steps of 1 for H3; a CUDA-only GGUF fix; `tensordict` dropped from `requirements.txt` (it stays installed in
`env_torch214`, unused). The changed files compile in `env_torch214`.

**Not yet tested by a render.** The planned test (lab PLAN.md, Phase U3: a two-window H3 FL2VA clip, listening at the join) is on
hold: the FL2VA path renders a flat brown field on MPS (MPT `tests/t-sf1/RESULT.md`, sf4, on the code before this merge), so that
test would show nothing about the sound. It runs after the FL2VA fix, or on Ref2VA if the owner prefers.

## 2026-10-18: MiniMax H3 runs on MPS (`mac-v0.2.2`)

1. **`models/minimax_h3/pipeline.py`: the pipeline's `device` property returns `mps` on Apple Silicon.**
   Before: without CUDA it returned the transformer's parameter device, which is the CPU under mmgp, so H3 tried to compute on the CPU.
   The `cuda` branch is still checked first, so NVIDIA and AMD behave as before.
2. **`models/minimax_h3/pdd.py` and `models/minimax_h3/lora_affine.py`: move to the CPU first, then cast to float64.**
   PyTorch 2.14.1 on MPS returns all zeros for a one-call `t.to(device="cpu", dtype=torch.float64)`; other dtypes, and moving then casting, are correct.
   With the device fix above, the PDD sigma schedule is built on MPS, and the zeroed copy failed the "strictly descending sigma boundaries" check.
   Values and dtypes are unchanged on every device.

Measured on an M4 Max (128 GB, torch 2.14.1, no `--preload`): MiniMax H3 Ref2VA Pruned PDD 8-step, 1024×576, 107 frames with 4 reference images,
finished in 39m 43s (about 4 min per denoising step), lowest free memory 38%, with video and stereo audio.

## 2026-10-18: MPS weight-transfer fix (`mac-v0.2.1`)

**`shared/mps/device_patch.py`: `torch.cuda.Event` and `torch.cuda.Stream` are real barriers on MPS.**
Before: the MPS shim replaced them with no-ops (`synchronize()` did nothing, `query()` always returned True). The mmgp bundled since v17 copies pageable
weights to the GPU through two reusable pinned staging slots and waits on an event before refilling a slot. With the no-op event, the CPU overwrote
a slot before MPS had copied it, so models ran with scrambled weights: LTX-2.5 produced noise after the first frames.
A 64 MB transfer through mmgp's `_PinnedStager` was corrupted 5 times out of 5.
Now: event `synchronize()`, `query()` and `wait()`, and stream `synchronize()` and `wait_event()`, call `torch.mps.synchronize()`. The transfer test is exact 5/5.
LTX-2.5 and Qwen Image Edit 2511 renders match their 2026-10-03 baselines. Denoising is slower than on `mac-v0.1.0` (LTX +27%, Qwen 2-step +61%),
but whole jobs are faster (LTX 530 s → 163 s, Qwen 736 s → 676 s) because model loading is much faster. This only affects MPS; `apply_mps_patch()` does not run elsewhere.

## 2026-10-18: merged upstream v17–v18 (`mac-v0.2.0`)

**Broken on MPS; use `mac-v0.2.1`.** See above.


Upstream `main` was merged at `22d1f261` (39 commits: WanGP v17 and v18). There were no conflicts. The four changes from 2026-10-03 below carry over unchanged, and they now apply against `22d1f261`.
No new modifications were made.

Notes for Mac installs:
- mmgp is now bundled in the repository (`mmgp/`), not installed with pip. Existing environments should run `pip uninstall mmgp` and then `pip install -r requirements.txt`.
- mmgp's new allocator (`mmgp/allocator`) is CUDA-only and stays inactive on MPS. The WanGP UI starts cleanly on an M4 Max with torch 2.14.1.
- `shared/mps/test_mps_forward.py` (upstream) no longer matches the current `WanModel.forward` signature, and this was already the case before the merge. It fails before the forward pass runs, so its result says nothing about MPS support.

## 2026-10-03: Apple Silicon installer and dependency fixes (`mac-fixes` branch)

Changes against upstream `main` at `b8b18f81`:

1. **`setup_config.json`: pinned torch stack for the `mps` profile.**
   Before: the profile installed unpinned `torch torchvision torchaudio`, which resolved to a mismatched set (torch 2.14.1 with torchaudio 2.11.0, beside the
   `torchcodec==0.10.0` pin). Now: `torch==2.14.1 torchvision==0.29.1 torchaudio==2.11.0`.
   Measured on an M4 Max (128 GB): torch 2.14 runs MPS attention as a fused, memory-efficient kernel (no extra memory at 16k tokens, where torch 2.10 ran out of memory),
   and real models run **about 2.3–2.4x faster per step** than on torch 2.10 (Qwen Image Edit 2511, LTX-2.5), with 22–29% lower peak memory.
2. **`requirements.txt`: platform-specific torchcodec pin.** `torchcodec==0.10.0` is kept for non-macOS platforms (unchanged behavior),
   and macOS gets `torchcodec==0.17.0`, the build matching torch 2.14. torchcodec 0.17 ships wheels for **macOS 14 or later**.
3. **`setup.py:get_system_specs()`: memory detection on macOS.** `/proc/meminfo` and `nvidia-smi` do not exist on macOS, so the installer defaulted to
   16 GB RAM / 8 GB VRAM. It now reads `sysctl -n hw.memsize` and reports unified memory as both RAM and VRAM.
4. **`setup.py:create_wgp_config()`: memory profile for unified memory.** For the `MPS` hardware profile it selects profile 3 above 60 GB,
   profile 4 above 30 GB, and profile 5 otherwise. Profiles 1 and 2 keep a reserved-RAM copy of the weights next to the "VRAM" copy, which on unified memory
   holds the model twice in the same pool.

Notes:
- The fused MPS attention kernel in torch 2.14 requires **macOS 26.2 or later**. Older macOS versions fall back to PyTorch's previous kernels.
- No NVIDIA, AMD or Windows code paths were changed.
