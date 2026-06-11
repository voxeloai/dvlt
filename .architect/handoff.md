# Handoff

**Status:** cycles 1 + 2 DONE (2026-06-11). Pod built + inference proven. RECIPE locked
(incremental); fresh-pod re-deploy still needed for full `tested`.
**Last updated:** 2026-06-11 by architect

## What landed

- **Pod:** `dvlt` (yob3e0al6ftij7), L40S 48GB, US-TX-3 (A6000 stocked out — see below).
  Volume `dvlt-workspace` (5dzlje0al9, 60GB MFS, US-TX-3). **STOPPED** to save burn.
- **Cycle 1 (env + stop/start):** torch 2.5.1+cu124 / CUDA True / L40S; `dvlt` imports;
  DVLT(504) builds at **117.1M params** (matches paper). Stop/start clean — sentinel
  skips install, DINOv2 loads from volume cache (no re-download). ✓
- **Cycle 2 (weights + smoke):** nvidia/dvlt (447MB) downloaded; smoke on VGGT `kitchen`
  (25 views) → predict() 3.86s, **peak VRAM 3.89 GB**, correct output shapes, PLY written. ✓

## Deltas from triage assumptions

1. **antlr4 build fail** — `pip install -e .[demos] --no-build-isolation` died on
   antlr4-python3-runtime (hydra sub-dep, sdist) needing setuptools. Fixed: bootstrap
   step 6a.5 pre-installs build backends. (Banked as a cycle-1 finding.)
2. **A6000 stockout** — out in every volume-capable DC. RunPod's `datacenter list`
   returns blank stockStatus for some in-stock GPUs, and deploy.ps1 treats blank as
   unavailable → false "no stock." Worked around with explicit -DataCenter; switched to
   L40S US-TX-3 (Vlad approved). **Skeleton fix pending** (blank ≠ unavailable).
3. **DVLT is not an nn.Module** — the network is under `model.model`; `loss_fn` + `model`
   are the nn.Module attrs. Cosmetic; construction works.
4. **VRAM even lower than paper** — 3.89 GB at 25 views vs paper's 4.9 GB at 24.

## Cost

~$0.45 pod compute across both cycles (~30 min @ $0.86/hr) + volume idle ~$4.20/mo.
Well under the playbook's <$1 cycle-1 target.

## Next (not started)

- **Fresh-pod re-deploy** to promote RECIPE to full `tested` (validates bootstrap
  zero-touch from scratch — the antlr4 fix was validated on a wiped sentinel, close but
  not a clean pod).
- **The bake-off** (the actual point): DVLT vs VGGT-X vs COLMAP as pose source on Vlad's
  real iPhone scenes (jerrycan / washing_machine / garden). Needs the baseline wrappers +
  PyTorch3D per docs/INSTALL.md, and a COLMAP-format converter for the DVLT poses → gsplat.
- Optional: gradio demo (`python -m dvlt.scripts.gradio_demo`, port 7860) for interactive
  poking; the K refinement-steps knob sweep.
