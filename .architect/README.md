# .architect/ — dvlt (Déjà View) on RunPod

Coordination layer for deploying `voxeloai/dvlt` (fork of `nv-tlabs/dvlt`) under the
**runpod-persistent-gpu-pod** pattern. 5th instance, bypass-conda variant.

## What dvlt is

Feed-forward multi-view 3D reconstruction transformer (NVIDIA Toronto AI Lab — same
lab as Lyra). Input: unordered images / a video / a glob. Output: camera poses
(extrinsics + intrinsics), depth maps, per-pixel world points, confidence. 117M params,
~5GB peak VRAM at 24 views. Looping shared attention block — `K` refinement steps are an
inference-time compute knob.

It does **pose + depth + pointmaps** — the same job as VGGT-X stage 1 / COLMAP in our
gsplat pipeline. It does NOT do Gaussian splatting. Eventual goal: bake-off vs VGGT-X
and COLMAP as a front-end pose source.

## Why this deploy is lean

dvlt is pure-PyTorch + DINOv2. **No custom CUDA kernels, no submodules, no git+ deps.**
Bootstrap is just: torch 2.5.1+cu124 → `pip install -e .[demos]` → weights. None of the
kernel-compile / cstdint / requirements-split machinery the 3DGS repos needed.

## Licence flag (standing)

Weights are NVIDIA **non-commercial, research/eval only** (code is Apache 2.0). Same as
Lyra. Fine for R&D + benchmarking; never ships in product without a licence conversation.

## Reading order

1. `task.md` — current cycle goal + verification commands
2. `handoff.md` — last cycle close + state
3. `../scripts/bootstrap.sh` — the install (sentinel-gated, idempotent)
4. `../scripts/smoke.py` — runnable inference smoke (README quickstart + PLY export)
5. `RECIPE.md` — written after cycle 3; the reproducible recipe

## Pod facts

- GPU: RTX A6000 48GB (~$0.49/hr). Volume: `dvlt-workspace` 60GB MFS.
- Base image: `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`.
- Env on volume: `/workspace/envs/dvlt` (Python 3.11, torch 2.5.1+cu124).
- Always re-fetch SSH after stop/start: `runpodctl pod get <id> -o json | jq .ssh`.
