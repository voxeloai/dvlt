#!/usr/bin/env python
"""smoke.py — minimal DVLT inference smoke test.

A runnable version of the README quickstart. Runs DVLT on a scene (directory of
images, a video, or a glob), prints output shapes + timing, and writes a coloured
point cloud (world_points masked by confidence) so we get a visual sanity check.

Usage:
  python scripts/smoke.py --input /workspace/datasets/scene_dir
  python scripts/smoke.py --input clip.mp4 --weights /workspace/weights/dvlt --out /workspace/outputs/scene.ply
  python scripts/smoke.py --input scene_dir --steps 16     # crank the K refinement knob

Notes:
  - --weights accepts a local dir, an HTTPS URL, or an HF repo id ("nvidia/dvlt").
  - --steps is the inference-time K knob (more steps = more refinement, more compute).
    Left unset, the checkpoint's default is used. Wiring is best-effort; if the
    model exposes K differently this still runs at the default and warns.
"""
import argparse
import glob
import os
import time

import numpy as np
import torch
from accelerate import Accelerator

from dvlt.model.dvlt.model import DVLT
from dvlt.util.preprocess import load_sequence, preprocess_images


def resolve_input(path: str):
    """A dir, a single video file, or a glob — return whatever load_sequence wants."""
    if os.path.isdir(path):
        return path
    if any(ch in path for ch in "*?[]"):
        files = sorted(glob.glob(path))
        if not files:
            raise SystemExit(f"glob matched nothing: {path}")
        return files
    if os.path.isfile(path):
        return path
    raise SystemExit(f"input not found: {path}")


def save_ply(xyz: np.ndarray, rgb: np.ndarray, out_path: str) -> None:
    """Minimal ASCII PLY writer. xyz (N,3) float, rgb (N,3) uint8."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    n = xyz.shape[0]
    header = (
        "ply\nformat ascii 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with open(out_path, "w") as f:
        f.write(header)
        for (x, y, z), (r, g, b) in zip(xyz, rgb):
            f.write(f"{x:.5f} {y:.5f} {z:.5f} {int(r)} {int(g)} {int(b)}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="scene dir, video file, or glob")
    ap.add_argument("--weights", default="nvidia/dvlt", help="local dir, URL, or HF repo id")
    ap.add_argument("--img-size", type=int, default=504)
    ap.add_argument("--patch-size", type=int, default=14)
    ap.add_argument("--steps", type=int, default=None, help="K refinement steps (inference-time knob)")
    ap.add_argument("--out", default="/workspace/outputs/smoke.ply", help="output PLY path")
    ap.add_argument("--max-points", type=int, default=400_000, help="subsample PLY to keep it small")
    args = ap.parse_args()

    print(f"[smoke] torch {torch.__version__} | cuda avail={torch.cuda.is_available()} | cuda {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"[smoke] gpu: {torch.cuda.get_device_name(0)}")

    accelerator = Accelerator(mixed_precision="bf16")

    print(f"[smoke] building DVLT(img_size={args.img_size}) and loading {args.weights}")
    t0 = time.time()
    model = DVLT(img_size=args.img_size)
    model.load_pretrained(args.weights, strict=True)
    model.setup_test(accelerator)
    # Best-effort K override. Different builds expose this differently; don't die on it.
    if args.steps is not None:
        for attr in ("num_refinement_steps", "n_steps", "K", "num_steps"):
            if hasattr(model, attr):
                setattr(model, attr, args.steps)
                print(f"[smoke] set model.{attr} = {args.steps}")
                break
        else:
            print(f"[smoke] WARN: could not find a K attribute to set --steps={args.steps}; using default")
    print(f"[smoke] model ready in {time.time() - t0:.1f}s")

    src = resolve_input(args.input)
    _, frames = load_sequence(src)
    print(f"[smoke] loaded {len(frames)} frames from {args.input}")
    batch = preprocess_images(frames, img_size=args.img_size, patch_size=args.patch_size, device=accelerator.device)

    t1 = time.time()
    with torch.no_grad(), accelerator.autocast():
        predictions = model.predict(batch, accelerator)
    dt = time.time() - t1
    print(f"[smoke] predict() done in {dt:.2f}s for {len(frames)} views ({dt / max(len(frames),1):.3f}s/view)")
    if torch.cuda.is_available():
        print(f"[smoke] peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    cameras = predictions["cameras"][0]
    extrinsics = cameras.camera_to_worlds            # (S,3,4)
    intrinsics = cameras.get_intrinsics_matrices()   # (S,3,3)
    depths = predictions["depths"][0]                # (S,H,W)
    world_points = predictions["world_points"][0]    # (S,H,W,3)
    print(f"[smoke] extrinsics {tuple(extrinsics.shape)} | intrinsics {tuple(intrinsics.shape)} | "
          f"depths {tuple(depths.shape)} | world_points {tuple(world_points.shape)}")

    # Build a coloured point cloud from world_points, coloured by the input frames.
    pts = world_points.reshape(-1, 3).float().cpu().numpy()
    conf = predictions.get("confidence", predictions.get("conf", None))
    mask = np.ones(pts.shape[0], dtype=bool)
    if conf is not None:
        c = conf[0].reshape(-1).float().cpu().numpy()
        thr = np.quantile(c, 0.5)
        mask = c >= thr
        print(f"[smoke] confidence gate @ p50={thr:.3f} keeps {mask.sum()}/{mask.size} points")

    # Colour from the resized input frames if shapes line up; else flat grey.
    try:
        imgs = batch["images"] if isinstance(batch, dict) and "images" in batch else None
        cols = (imgs[0].permute(0, 2, 3, 1).reshape(-1, 3).clamp(0, 1) * 255).byte().cpu().numpy()
        if cols.shape[0] != pts.shape[0]:
            cols = np.full_like(pts, 160, dtype=np.uint8)
    except Exception:
        cols = np.full((pts.shape[0], 3), 160, dtype=np.uint8)

    pts, cols = pts[mask], cols[mask]
    if pts.shape[0] > args.max_points:
        idx = np.random.choice(pts.shape[0], args.max_points, replace=False)
        pts, cols = pts[idx], cols[idx]

    save_ply(pts, cols, args.out)
    print(f"[smoke] wrote {pts.shape[0]} points -> {args.out}")
    print("[smoke] OK")


if __name__ == "__main__":
    main()
