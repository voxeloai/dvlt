# Cycle 1 — task

**Date:** 2026-06-11
**Set by:** architect
**Cycle:** 1

## Goal

Stand up a healthy dvlt env on the pod and prove it survives a stop/start. No weights, no
inference yet — just confirm the install lands and the package imports clean.

## Verification

```bash
cd /workspace
git clone https://github.com/voxeloai/dvlt.git
cd dvlt && git checkout voxelo/main
REPO_REMOTE=https://github.com/voxeloai/dvlt.git bash scripts/bootstrap.sh
source /workspace/activate.sh

# (a) torch sees CUDA, and it's the cu124 build we pinned
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"
# expect: 2.5.1+cu124 True 12.4

# (b) dvlt package imports (this also exercises DINOv2 / accelerate / open3d transitive imports)
python -c "from dvlt.model.dvlt.model import DVLT; print('dvlt import OK')"
# expect: dvlt import OK  (no ImportError)

# (c) model instantiates on GPU (no weights load — just the architecture)
python -c "from dvlt.model.dvlt.model import DVLT; m=DVLT(img_size=504); print('params:', sum(p.numel() for p in m.parameters())/1e6, 'M')"
# expect: params ~117 M
```

Then: **stop the pod from the RunPod console, start it again, re-fetch SSH**, re-source
activate.sh, re-run (a)/(b)/(c) — identical outputs, install sentinel skips the rebuild.

## Scope

**In scope:** `scripts/bootstrap.sh` (env install), `scripts/smoke.py`, `.architect/`.
**Out of scope:** the baseline packages (VGGT/MapAnything/Pi3/DA3) — don't install them.
PyTorch3D — not needed; if some import demands it, note it in handoff, don't chase it.

## Prior context

Cycle 1, fresh repo. Triage already done architect-side:
- pyproject pins torch==2.5.1 / torchvision==0.20.1, Python >=3.11. No requirements.txt,
  no kernels, no submodules. Install = editable `pip install -e .[demos]`.
- Weights: `nvidia/dvlt` on HF, NOT gated, <1GB. Cycle 2 downloads them.
- DINOv2 backbone may pull from torch.hub → `TORCH_HOME` is set to `/workspace/torch-hub`
  in activate.sh so it persists across stop/start.

## Open questions

1. Does `pip install -e .[demos]` pull a non-cu124 torch despite the pin? (Step 6a installs
   cu124 first + `--no-build-isolation` should prevent it. Verify with check (a).)
2. Does importing dvlt trigger any torch.hub / HF download at import time? (Watch for it.)
3. Does DVLT(img_size=504) need weights to instantiate, or is arch-only construction fine?

## Constraints

- Keep cycle 1 under ~1 GPU-hour. A6000 @ $0.49/hr → target < $0.50.
- Don't download weights this cycle (DVLT_DOWNLOAD_WEIGHTS stays 0).

## Notes

Inference smoke is cycle 2: `DVLT_DOWNLOAD_WEIGHTS=1 bash scripts/bootstrap.sh` then
`python scripts/smoke.py --input <scene>`. Need a small multi-view scene on the pod first —
check whether `nvidia/dvlt` ships example inputs, else extract ~12 frames from a short clip
with ffmpeg.
