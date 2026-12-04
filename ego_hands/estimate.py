#!/usr/bin/env python3
"""FAH (Fast and Accurate Hand estimation, github.com/noahcao/FAH) on extracted frames -> fah_hands.npz.

    python -m ego_hands.estimate --frames_dir out/clip/frames --out_dir out/clip

FAH's own code is used unmodified; this wrapper only
  * skips building SAM 3D Body's DINOv3-H+ backbone, which FAH-S/B/L never run (their ViT student replaces it; ~3 GB RAM),
  * disables torch.compile (no C++ compiler on this machine; same maths, eager mode),
  * moves the YOLO detector and the whole pose network to OpenVINO on the Intel iGPU (ov_pose.py: ViT encoder
    fp16, heads + contact head fp32).
With --contact (default) FAH's hand-object contact head (per-vertex contact, fingers, hand) and, in video mode, its
video contact model run too.
Output fah_hands.npz uses the render.py layout (valid, verts_img, joints2d, faces_left/right, ...), slot 0 = left
hand, slot 1 = right hand, + contact arrays (contact, contact_video, contact_fingers, ...).

LICENCE: FAH code Apache-2.0. FAH weights (pose model, fitter, refiner, detector) and the OpenVINO IR converted from them
are for research and NON-COMMERCIAL use only (FAH WEIGHTS_LICENSE; SAM License and DINOv3 License apply). MANO and the
MHR model keep their own licences. Credit: Cao, "Fast and Accurate Hand Estimation in Pixels, Interaction and World
Space", arXiv 2611.07711.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import cv2
import numpy as np
import torch
import torch.nn as nn


def parse_args():
    p = argparse.ArgumentParser(description="FAH hand mesh estimation on a folder of frames (CPU + OpenVINO iGPU)")
    p.add_argument("--frames_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--model", default="fah-s", choices=("fah-s", "fah-b", "fah", "fah-h"))
    p.add_argument("--mode", default="video", choices=("image", "video"))
    p.add_argument("--backend", default="ov_gpu", choices=("ov_gpu", "ov_cpu", "torch"))
    p.add_argument("--precision", default="f16", choices=("f16", "f32"),
                   help="OpenVINO precision of the detector and ViT encoder (the pose heads always run fp32; 30-frame "
                        "check vs PyTorch: 0.17 px median joint difference, 99.7 %% contact vertex agreement)")
    p.add_argument("--contact", action=argparse.BooleanOptionalAction, default=True,
                   help="hand-object contact head (+ FAH-Video contact model in video mode)")
    p.add_argument("--fps", type=float, default=30.045)
    p.add_argument("--save_every", type=int, default=250)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--first", type=int, default=0, help="first frame index to process (frame files are kept by name)")
    p.add_argument("--fx", type=float, default=0, help="focal length in px (fx = fy, principal point = centre); "
                   "0 = FAH default (image diagonal)")
    p.add_argument("--threads", type=int, default=8)
    return p.parse_args()


class _NoBackbone(nn.Module):
    """Stand-in for SAM 3D Body's DINOv3-H+ backbone: FAH-S/B/L feed the decoder from their ViT student instead."""
    embed_dims = embed_dim = 1280
    patch_size = 16

    def forward(self, x):
        raise RuntimeError("SAM 3D Body teacher backbone is not built (FAH student models only)")


def load_model(args):
    import fah.hand_model as hm
    hm.create_backbone = lambda *a, **k: _NoBackbone()
    import fah
    model = fah.load(args.model, mode=args.mode, device="cpu", fps=args.fps, contact=args.contact)
    if args.backend != "torch":
        dev = "GPU" if args.backend == "ov_gpu" else "CPU"
        from ego_hands.ov_detector import use_openvino   # OpenVINO backend for FAH's own detector.pt
        from ego_hands.ov_pose import use_openvino_pose
        use_openvino(model.method.detector, device=dev, precision=args.precision)
        use_openvino_pose(model.method.est, enc_device=dev, head_device=dev, enc_precision=args.precision)
    return model


def intrinsics(h, w, fx=0.0):
    f = float(fx) if fx > 0 else float(np.hypot(h, w))   # FAH's default: focal = image diagonal
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float32)


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.frames_dir).glob("*.jpg"))[args.first:]
    T = len(files) if args.limit <= 0 else min(args.limit, len(files))
    part = out / "fah_hands_partial.npz"
    log = open(out / "fah_extra_hands.log", "a", encoding="utf-8")

    A = dict(valid=np.zeros((T, 2), bool), score=np.zeros((T, 2), np.float32), bbox=np.zeros((T, 2, 4), np.float32),
             joints2d=np.zeros((T, 2, 21, 2), np.float32), joints3d=np.zeros((T, 2, 21, 3), np.float32),
             verts3d=np.zeros((T, 2, 778, 3), np.float32), verts_img=np.zeros((T, 2, 778, 3), np.float32),
             track_id=np.full((T, 2), -1, np.int32), n_hands=np.zeros(T, np.int16))
    if args.contact:   # per-vertex probabilities in float16 (778 MANO vertices); fingers = palm, thumb, index, middle, ring, pinky
        A.update(contact_valid=np.zeros((T, 2), bool), contact=np.zeros((T, 2, 778), np.float16),
                 contact_score=np.zeros((T, 2), np.float32), contact_fingers=np.zeros((T, 2, 6), np.float32),
                 contact_video=np.zeros((T, 2, 778), np.float16), contact_score_video=np.zeros((T, 2), np.float32),
                 contact_flag_video=np.zeros((T, 2), bool))
    start = 0
    if part.is_file():
        P = np.load(part)
        if P["valid"].shape[0] == T and all(k in P.files for k in A):
            start = int(P["done"])
            for k in A:
                A[k] = P[k].copy()
            print(f"Resuming at frame {start} (video state restarts here)", flush=True)

    t0 = time.perf_counter()
    model = load_model(args)
    faces = np.asarray(model.faces, np.int32)
    print(f"Loaded {args.model} ({args.mode}, {args.backend} {args.precision}, contact {'on' if args.contact else 'off'}) in {time.perf_counter() - t0:.0f}s; "
          f"{T} frames", flush=True)
    model.reset()
    K = None
    tl = time.perf_counter()
    for i in range(start, T):
        img = cv2.imread(str(files[i]))
        if K is None:
            K = intrinsics(*img.shape[:2], args.fx)
        hands = model(img, K)
        A["n_hands"][i] = len(hands)
        by_side = {0: [], 1: []}
        for h in hands:
            by_side[int(bool(h["is_right"]))].append(h)
        for s, hs in by_side.items():
            if not hs:
                continue
            hs.sort(key=lambda h: -float(h["score"]))
            if len(hs) > 1:   # same-side duplicates are kept in the log, never silently lost
                log.write(f"frame {i}: {len(hs)} {'right' if s else 'left'} hands, scores "
                          f"{[round(float(h['score']), 3) for h in hs]}; kept the highest\n")
            h = hs[0]
            if h.get("verts3d") is None:
                continue
            V = np.asarray(h["verts3d"], np.float32)
            Z = np.maximum(V[:, 2:3], 1e-4)
            A["valid"][i, s] = True
            A["score"][i, s] = float(h["score"])
            A["bbox"][i, s] = np.asarray(h["bbox"], np.float32)
            A["joints2d"][i, s] = np.asarray(h["joints2d"], np.float32)
            A["joints3d"][i, s] = np.asarray(h["joints3d"], np.float32)
            A["verts3d"][i, s] = V
            A["verts_img"][i, s] = np.concatenate([V[:, :2] / Z * K[0, 0] + K[:2, 2], Z * K[0, 0]], 1)
            A["track_id"][i, s] = int(h.get("track_id", -1) if h.get("track_id") is not None else -1)
            if args.contact and h.get("contact") is not None:   # gap-filled (refiner) hands carry no contact
                A["contact_valid"][i, s] = True
                A["contact"][i, s] = np.asarray(h["contact"], np.float16)
                A["contact_score"][i, s] = float(h["contact_score"])
                A["contact_fingers"][i, s] = np.asarray(h["contact_fingers"], np.float32)
                cv = h.get("contact_video")
                A["contact_video"][i, s] = np.asarray(cv if cv is not None else h["contact"], np.float16)
                A["contact_score_video"][i, s] = float(h.get("contact_score_video", h["contact_score"]))
                A["contact_flag_video"][i, s] = bool(h.get("contact_flag_video", h["contact_score"] > 0.5))
        if (i + 1) % 50 == 0 or i + 1 == T:
            el = time.perf_counter() - tl
            rate = el / (i + 1 - start)
            print(f"[{i + 1}/{T}] {rate * 1000:.0f} ms/frame, ETA {(T - i - 1) * rate / 60:.1f} min, "
                  f"L {A['valid'][:i + 1, 0].mean():.1%} R {A['valid'][:i + 1, 1].mean():.1%}", flush=True)
            log.flush()
        if (i + 1) % args.save_every == 0:
            np.savez(part, done=i + 1, **A)

    res = dict(A, faces_left=faces[:, ::-1].copy(), faces_right=faces, K=K,
               frame_files=np.array([f.name for f in files[:T]]), model=args.model, mode=args.mode,
               backend=f"{args.backend}-{args.precision}", contact_on=args.contact, first_frame=args.first)
    np.savez(out / "fah_hands.npz", **res)
    if part.is_file():
        part.unlink()
    v = A["valid"]
    print(f"Done in {(time.perf_counter() - tl) / 60:.1f} min. left {v[:, 0].mean():.1%}, right {v[:, 1].mean():.1%}, "
          f"both {(v[:, 0] & v[:, 1]).mean():.1%}, at least one {(v[:, 0] | v[:, 1]).mean():.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
