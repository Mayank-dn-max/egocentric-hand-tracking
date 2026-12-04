#!/usr/bin/env python3
"""Overlay FAH hand meshes (+ hand-object contact) on the video frames with OpenCV only (no OpenGL / pytorch3d).

    python -m ego_hands.render --run out/clip --hands fah_hands_smooth.npz --out out/clip/hands.mp4

Grey mesh as in the FAH paper figures; vertices FAH's contact head marks as touching are purple. An egocentric camera
sees the back of the hand, so contact on the palm side is drawn see-through. Painter's algorithm with flat shading,
per-face colour, sub-pixel anti-aliased polygons.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

SIDES = ("left", "right")
FAH_GREY = np.array([196, 196, 196], np.float32)       # BGR
CONTACT_PURPLE = np.array([210, 60, 150], np.float32)  # BGR (RGB 150, 60, 210)
LIGHT = np.array([0.0, -0.35, -1.0], np.float32)
LIGHT /= np.linalg.norm(LIGHT)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render FAH hand meshes + contact over the frames (OpenCV).")
    p.add_argument("--run", required=True, help="Folder with frames/ and the hands npz")
    p.add_argument("--hands", default="fah_hands_smooth.npz", help="npz inside --run (estimate.py or smooth.py output)")
    p.add_argument("--out", required=True, help="Output .mp4")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--alpha", type=float, default=0.85, help="Mesh opacity")
    p.add_argument("--no_wire", action="store_true", help="Disable thin edge lines")
    p.add_argument("--contact", default="video", choices=("none", "video", "image"),
                   help="video: FAH-Video contact model (temporally stable); image: per-frame contact head")
    p.add_argument("--contact_thresh", type=float, default=0.5, help="Vertex contact probability shown as contact")
    p.add_argument("--start", type=float, default=0.0, help="Start time (s)")
    p.add_argument("--duration", type=float, default=0.0, help="Seconds to render (0 = all)")
    p.add_argument("--title", default="FAH hand mesh + contact  |  OpenVINO, laptop iGPU")
    return p.parse_args()


def contact_face_colors(base: np.ndarray, faces: np.ndarray, prob: np.ndarray, thresh: float):
    """(F, 3) per-face colours: base blended to purple where the face's mean vertex contact probability passes thresh
    (soft ramp over thresh +- 0.15 so contact borders are not jagged), and the (F,) contact weight."""
    p = prob.astype(np.float32)[faces].mean(1)
    w = np.clip((p - (thresh - 0.15)) / 0.3, 0.0, 1.0)
    return base[None] * (1 - w[:, None]) + CONTACT_PURPLE[None] * w[:, None], w


def draw_mesh(img: np.ndarray, verts: np.ndarray, faces: np.ndarray, color: np.ndarray,
              alpha: float, wire: bool, xray: np.ndarray | None = None) -> None:
    """verts (V, 3) = (u px, v px, depth). color: (3,) or (F, 3) BGR. xray (F,) contact weights: contact faces that
    point away from the camera (palm / finger pads seen from above) are drawn through the hand as purple patches."""
    h, w = img.shape[:2]
    tri = verts[faces]  # F,3,3
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
    front = n[:, 2] < 0          # camera looks along +z (image y down): front faces have normal z < 0
    if not front.any():
        return
    back_c = (~front & (xray >= 0.5)) if xray is not None else np.zeros_like(front)
    tri_b = tri[back_c]
    tri, n = tri[front], n[front]
    fcol = color[front] if color.ndim == 2 else np.broadcast_to(color, (len(tri), 3))
    shade = 0.35 + 0.65 * np.clip(n @ LIGHT, 0.0, 1.0)
    order = np.argsort(-tri[:, :, 2].mean(axis=1))  # far -> near (painter's)

    x0 = int(max(0, np.floor(verts[:, 0].min()) - 2))
    y0 = int(max(0, np.floor(verts[:, 1].min()) - 2))
    x1 = int(min(w, np.ceil(verts[:, 0].max()) + 3))
    y1 = int(min(h, np.ceil(verts[:, 1].max()) + 3))
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    layer = roi.copy()
    mask = np.zeros(roi.shape[:2], np.uint8)
    off = np.array([x0, y0], np.float32)
    shift = 4  # sub-pixel precision
    scale = float(1 << shift)
    for k in order:
        pts = ((tri[k, :, :2] - off) * scale).round().astype(np.int32)
        c = tuple(float(v) for v in np.clip(fcol[k] * shade[k], 0, 255))
        cv2.fillConvexPoly(layer, pts, c, cv2.LINE_AA, shift)
        cv2.fillConvexPoly(mask, pts, 255, cv2.LINE_8, shift)
        if wire:
            ec = tuple(float(v) for v in np.clip(fcol[k] * shade[k] * 0.75, 0, 255))
            cv2.polylines(layer, [pts], True, ec, 1, cv2.LINE_AA, shift)
    if len(tri_b):   # see-through contact: after the visible surface, unlit flat purple
        xl = layer.copy()
        for k in np.argsort(-tri_b[:, :, 2].mean(axis=1)):
            pts = ((tri_b[k, :, :2] - off) * scale).round().astype(np.int32)
            cv2.fillConvexPoly(xl, pts, tuple(float(v) for v in CONTACT_PURPLE), cv2.LINE_AA, shift)
            cv2.fillConvexPoly(mask, pts, 255, cv2.LINE_8, shift)
        layer[:] = (0.7 * xl + 0.3 * layer).astype(np.uint8)
    m = (mask.astype(np.float32) / 255.0 * alpha)[..., None]
    roi[:] = (layer * m + roi * (1.0 - m)).astype(np.uint8)


def caption(img, text, sub=None):
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(img, text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    if sub:
        (tw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(img, sub, (img.shape[1] - tw - 12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1,
                    cv2.LINE_AA)


def main() -> int:
    args = parse_args()
    run = Path(args.run)
    H = np.load(run / args.hands)
    if args.contact != "none" and "contact_valid" not in H.files:
        print(f"{run / args.hands} has no contact arrays (estimate.py --no-contact?); use --contact none",
              file=sys.stderr)
        return 1
    names = [str(n) for n in H["frame_files"]]
    verts, valid = H["verts_img"], H["valid"].astype(bool)
    faces = (H["faces_left"], H["faces_right"])
    cprob = cflag = cvalid = None
    if args.contact != "none":
        cprob = H["contact_video" if args.contact == "video" else "contact"]
        cvalid = H["contact_valid"]
        cflag = H["contact_flag_video"] if args.contact == "video" else H["contact_score"] > 0.5
    n = len(names)
    i0 = int(round(args.start * args.fps))
    i1 = n if args.duration <= 0 else min(n, i0 + int(round(args.duration * args.fps)))
    last_c = [None, None]
    writer, both, anyh = None, 0, 0
    for i in tqdm(range(i0, i1), desc="render"):
        img = cv2.imread(str(run / "frames" / names[i]))
        if img is None:
            continue
        if writer is None:
            writer = cv2.VideoWriter(str(Path(args.out)), cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                                     (img.shape[1], img.shape[0]))
        shown = 0
        for s in (0, 1):
            if not valid[i, s]:
                continue
            v = verts[i, s]
            if not np.isfinite(v).all():
                continue
            if cprob is not None and cvalid[i, s]:   # gap-filled hands (no contact output) keep the last contact map
                last_c[s] = (cprob[i, s], bool(cflag[i, s]))
            col, cw, tag = FAH_GREY, None, "L" if s == 0 else "R"
            if cprob is not None and last_c[s] is not None:
                col, cw = contact_face_colors(FAH_GREY, faces[s], last_c[s][0], args.contact_thresh)
                if last_c[s][1]:
                    tag += "  contact"
            draw_mesh(img, v, faces[s], col, args.alpha, not args.no_wire, xray=cw)
            tcol = CONTACT_PURPLE if "contact" in tag else FAH_GREY
            org = (int(v[:, 0].min()), int(v[:, 1].min()) - 6)
            cv2.putText(img, tag, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, tag, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, tuple(int(c) for c in tcol), 2, cv2.LINE_AA)
            shown += 1
        both += shown == 2
        anyh += shown > 0
        caption(img, args.title, f"frame {i + 1}/{n}  hands: {shown}")
        writer.write(img)
    if writer is not None:
        writer.release()
    m = max(i1 - i0, 1)
    print(f"Wrote {args.out}: {i1 - i0} frames, both hands {100 * both / m:.1f}%, at least one {100 * anyh / m:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
