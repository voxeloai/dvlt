# RECIPE — dvlt (Déjà View) on RunPod

**Status:** tested-via-incremental (cycles 1+2 clean). Full `tested` lock waits on a
fresh-pod re-deploy validating bootstrap zero-touch from scratch.
**Pattern:** runpod-persistent-gpu-pod (bypass-conda variant), 5th instance.
**Last validated:** 2026-06-11, pod `dvlt` (yob3e0al6ftij7), L40S 48GB, US-TX-3.

## What you get

DVLT inference: unordered images / video → camera poses (extrinsics + intrinsics),
depth maps, per-pixel world points, confidence. 117.1M params, **~3.9 GB peak VRAM at
25 views**, ~0.15 s/view on an L40S.

## Hardware

- **GPU:** RTX A6000 48GB ($0.49/hr) is the intended default — but it stocks out often.
  L40S 48GB ($0.86/hr, US-TX-3) was the cycle-1 fallback and works identically.
  **DVLT alone needs only ~4 GB**, so any 16GB+ card runs it. 48GB is headroom for the
  eventual bake-off (VGGT 14.7GB + MapAnything 20.1GB + Pi3 6.6GB all co-resident).
- **Base image:** `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`.
- **Volume:** 60 GB MFS. Env ~9 GB + weights 0.45 GB + DINOv2 0.33 GB + datasets.
- **Driver:** needs cu124-capable (550+). L40S pod shipped 550.127.05. ✓

## From-scratch deploy

```powershell
# laptop — creates volume + pod, auto-discovers DC (or pin -DataCenter on stockout)
.\scripts\deploy.ps1 -DataCenter US-TX-3 -GpuId 'NVIDIA L40S'
#   A6000 default: .\scripts\deploy.ps1   (works when A6000 stock exists)
```

```bash
# pod — cycle 1: env (no weights)
cd /workspace
git clone https://github.com/voxeloai/dvlt.git
cd dvlt && git checkout voxelo/main
REPO_REMOTE=https://github.com/voxeloai/dvlt.git bash scripts/bootstrap.sh
source /workspace/activate.sh

# verify
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"
#   expect: 2.5.1+cu124 True 12.4
python -c "from dvlt.model.dvlt.model import DVLT; m=DVLT(img_size=504); print('OK')"
#   builds at 117.1M params; pulls DINOv2 (330MB) into /workspace/torch-hub on first call

# cycle 2: weights + inference smoke
DVLT_DOWNLOAD_WEIGHTS=1 bash scripts/bootstrap.sh          # nvidia/dvlt, 447MB, not gated
# small multi-view scene (VGGT examples are a clean fit):
cd /workspace/datasets && git clone --depth 1 --filter=blob:none --sparse \
    https://github.com/facebookresearch/vggt.git && cd vggt && git sparse-checkout set examples
cd /workspace/dvlt
python scripts/smoke.py --input /workspace/datasets/vggt/examples/kitchen/images \
    --weights /workspace/weights/dvlt --out /workspace/outputs/kitchen.ply
#   expect: predict() ~4s for 25 views, peak VRAM ~3.9GB, PLY written, "[smoke] OK"
```

## Bootstrap design notes (why it's lean)

- dvlt is pure-PyTorch + DINOv2 — **no custom CUDA kernels, no submodules, no git+ deps.**
  Install = torch 2.5.1+cu124 (pinned, from the cu124 index) → `pip install -e .[demos]`.
- **`--no-build-isolation` on the editable install requires build backends in the venv
  first** (setuptools/wheel/hatchling/pathspec/editables). hydra-core pulls
  antlr4-python3-runtime==4.9.3 (sdist-only) which needs setuptools at build time.
  This bit cycle 1 — fixed in bootstrap step 6a.5. (Same class as the playbook's
  "No module named 'pathspec'" row.)
- **`TORCH_HOME=/workspace/torch-hub`** so the DINOv2 backbone (330MB, torch.hub) caches
  on the volume and does NOT re-download after stop/start. Verified across a stop/start.
- The torch cu124 build survives the editable resolve (uv keeps the already-satisfied
  2.5.1+cu124 rather than swapping the PyPI CPU wheel).

## Stop/start

- Volume + venv + weights + DINOv2 cache all persist. Re-run bootstrap → sentinel skips
  install. `source /workspace/activate.sh` and go.
- **SSH port re-issues on resume** (IP usually stable). The `pod get` JSON may briefly
  show the stale port — re-fetch until it settles:
  `runpodctl pod get yob3e0al6ftij7 -o json | jq .ssh`.

## Licence

Weights are NVIDIA **non-commercial, research/eval only** (code Apache 2.0). R&D only.

## Not installed here (add for the bake-off)

PyTorch3D + baseline wrappers (VGGT, VGGT-Omega, MapAnything, Pi3, DA3) per upstream
`docs/INSTALL.md`. Not needed for DVLT inference.
