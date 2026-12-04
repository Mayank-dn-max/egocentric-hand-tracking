#!/usr/bin/env python3
"""Stream frames from a monocular or side-by-side stereo video (one eye). Never loads the whole file.

    python -m ego_hands.frames --video clip.mp4 --layout single --fps 30 --out_dir out/clip
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import json
import numpy as np
from tqdm import tqdm


def detect_content(cap, layout: str, eye: str, n_samples: int = 40, thr: int = 14):
    """Find the non-black content rectangle for one eye.

    Letterbox/pillarbox bars waste compute and, worse, move the apparent optical
    centre, which corrupts every 3D back-projection.
    Sampled frames are combined with a per-pixel MAX so that content which is
    bright in *any* sampled frame is kept.
    """
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n <= 0:
        return None
    acc = None
    for i in np.linspace(0, max(n - 1, 0), min(n_samples, n)).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(crop_eye(f, layout, eye), cv2.COLOR_BGR2GRAY)
        acc = g if acc is None else np.maximum(acc, g)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if acc is None:
        return None
    rows = np.flatnonzero(acc.mean(axis=1) >= thr)
    cols = np.flatnonzero(acc.mean(axis=0) >= thr)
    if len(rows) == 0 or len(cols) == 0:
        return None
    return int(cols[0]), int(rows[0]), int(cols[-1] - cols[0] + 1), int(rows[-1] - rows[0] + 1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract subsampled frames from a video (CPU, streaming).")
    p.add_argument("--video", required=True, help="Path to input video")
    p.add_argument("--layout", choices=("sbs", "single"), default="single",
                   help="sbs = side-by-side stereo (crop one eye). single = already one view.")
    p.add_argument("--eye", choices=("left", "right"), default="left")
    p.add_argument("--fps", type=float, default=30.0, help="Output sampling rate")
    p.add_argument("--max_width", type=int, default=1280, help="Downscale if wider; never upscale")
    p.add_argument("--out_dir", required=True, help="Output folder (frames go to <out_dir>/frames)")
    p.add_argument("--crop_bars", choices=("auto", "none"), default="auto",
                   help="auto = detect and remove black letterbox/pillarbox bars")
    p.add_argument("--start", type=float, default=0.0,
                   help="Start time in seconds. Negative = counted from the END (e.g. -180 = last 3 minutes)")
    p.add_argument("--duration", type=float, default=0.0, help="Seconds to extract after --start (0 = to end)")
    p.add_argument("--probe", action="store_true",
                   help="report geometry and exit without extracting")
    return p.parse_args()


def crop_eye(frame, layout: str, eye: str):
    if layout == "single":
        return frame
    h, w = frame.shape[:2]
    mid = w // 2
    if eye == "left":
        return frame[:, :mid]
    return frame[:, mid:]


def maybe_downscale(frame, max_width: int):
    h, w = frame.shape[:2]
    if w <= max_width or max_width <= 0:
        return frame
    scale = max_width / float(w)
    new_size = (int(w * scale), int(h * scale))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def main() -> int:
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.is_file():
        print(f"Video not found: {video_path}", file=sys.stderr)
        return 1

    out_root = Path(args.out_dir)
    frames_dir = out_root / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "frames.csv"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Failed to open video: {video_path}", file=sys.stderr)
        return 1

    full_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    full_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    eye_w = full_w // 2 if args.layout == "sbs" else full_w
    rect = detect_content(cap, args.layout, args.eye) if args.crop_bars == "auto" else None
    if rect is not None and rect[2:] == (eye_w, full_h):
        rect = None                                  # nothing to crop
    print(f"source {full_w}x{full_h}  layout={args.layout}  eye={args.eye}  "
          f"eye panel {eye_w}x{full_h}")
    if rect:
        print(f"content rect within eye panel: x={rect[0]} y={rect[1]} w={rect[2]} h={rect[3]} "
              f"(cropping {eye_w - rect[2]}px horizontally, {full_h - rect[3]}px vertically)")
    else:
        print("content rect: full panel (no bars detected)" if args.crop_bars == "auto"
              else "bar cropping disabled")

    if args.probe:
        cap.release()
        return 0

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if src_fps <= 1e-3:
        src_fps = 30.0
        print(f"WARNING: source FPS missing; assuming {src_fps}")
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(src_fps / args.fps, 1.0)
    start_frame = int(round(args.start * src_fps))
    if args.start < 0:
        start_frame = max(0, n_src + start_frame)
    end_frame = n_src if args.duration <= 0 else min(n_src, start_frame + int(round(args.duration * src_fps)))
    print(f"time window: source frames {start_frame}..{end_frame - 1} "
          f"({start_frame / src_fps:.2f}s .. {end_frame / src_fps:.2f}s, {(end_frame - start_frame) / src_fps:.1f}s)")

    rows = []
    out_idx = 0
    next_take = float(start_frame)
    src_idx = 0
    pbar = tqdm(total=n_src if n_src > 0 else None, desc="extract_frames")
    # Skip sequentially (grab) rather than seeking: CAP_PROP_POS_FRAMES is not frame-accurate on H.264.
    while src_idx < start_frame and cap.grab():
        src_idx += 1
        pbar.update(1)
    while src_idx < end_frame:
        ok, frame = cap.read()
        if not ok:
            break
        if src_idx + 1e-6 >= next_take:
            view = crop_eye(frame, args.layout, args.eye)
            if rect:
                x, y, cw, ch = rect
                view = view[y:y + ch, x:x + cw]
            view = maybe_downscale(view, args.max_width)
            fname = f"{out_idx:06d}.jpg"
            cv2.imwrite(str(frames_dir / fname), view, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            ts = src_idx / src_fps
            rows.append((out_idx, src_idx, f"{ts:.6f}"))
            out_idx += 1
            next_take += step
        src_idx += 1
        pbar.update(1)
    pbar.close()
    cap.release()

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "source_frame", "timestamp"])
        w.writerows(rows)

    geom = {"source_size": [full_w, full_h], "layout": args.layout, "eye": args.eye,
            "eye_panel": [eye_w, full_h],
            "content_rect": list(rect) if rect else [0, 0, eye_w, full_h],
            "max_width": args.max_width, "sample_fps": args.fps,
            "source_fps": src_fps, "start_frame": start_frame, "end_frame": end_frame}
    with (out_root / "geometry.json").open("w", encoding="utf-8") as f:
        json.dump(geom, f, indent=2)

    print(f"Wrote {out_idx} frames to {frames_dir}")
    print(f"Wrote {out_root / 'geometry.json'}")
    print(f"Wrote {csv_path}")
    print(f"Source FPS={src_fps:.3f} sampled at {args.fps} fps, layout={args.layout}, eye={args.eye}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
