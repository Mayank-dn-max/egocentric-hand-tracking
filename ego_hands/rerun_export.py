#!/usr/bin/env python3
"""Interactive 3D recording (.rrd) of the tracked hands for the Rerun viewer (desktop or web).

    python -m ego_hands.rerun_export --run out/clip --out out/clip/hands.rrd [--start 10 --duration 20]
    rerun out/clip/hands.rrd                       # or drop the file on https://app.rerun.io

Logged per frame (timelines "frame" and "time"); world = head-camera frame (RDF: x right, y down, z forward, metres):
  world/camera                pinhole with the run's K, drawn as a frustum; world/camera/rgb = the video frame
  world/hands/{left,right}    FAH MANO mesh (grey, purple where the video contact head says "touching"),
                              21 joints + skeleton, wrist trail
  plots/wrist_depth_m, plots/contact
Credit: FAH (Cao, arXiv 2611.07711; weights research / non-commercial only); Rerun (MIT / Apache-2.0).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
         (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]   # 21-joint OpenPose/MANO order
SIDES = ("left", "right")
SIDE_COL = {"left": (90, 170, 255), "right": (255, 150, 60)}   # RGB: left blue, right orange
GREY, PURPLE = np.array([200, 200, 205], np.uint8), np.array([170, 70, 230], np.uint8)


def vertex_normals(V, F):
    n = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def blueprint():
    return rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial3DView(name="3D hands (head-camera frame)", origin="world",
                                  contents=["+ /world/hands/**", "+ /world/camera"]),
                rrb.Spatial2DView(name="Video + projected joints", origin="world/camera",
                                  contents=["+ /world/camera/rgb", "+ /world/hands/*/skeleton",
                                            "+ /world/hands/*/joints"]),
                column_shares=[1.2, 1],
            ),
            rrb.Horizontal(
                rrb.TimeSeriesView(name="wrist depth (m)", origin="plots/wrist_depth_m"),
                rrb.TimeSeriesView(name="contact score (video model)", origin="plots/contact"),
            ),
            row_shares=[2.6, 1],
        ),
        rrb.TimePanel(expanded=True),
    )


def main():
    ap = argparse.ArgumentParser(description="Export tracked hands to a Rerun .rrd")
    ap.add_argument("--run", required=True, help="Folder with frames/ and the hands npz")
    ap.add_argument("--hands", default="fah_hands_smooth.npz")
    ap.add_argument("--out", required=True, help=".rrd file")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--start", type=float, default=0.0, help="Start time (s)")
    ap.add_argument("--duration", type=float, default=0.0, help="Seconds to export (0 = all)")
    ap.add_argument("--rgb_width", type=int, default=640, help="Width of the logged video frames (file size)")
    ap.add_argument("--jpeg", type=int, default=80)
    ap.add_argument("--trail", type=int, default=30, help="Wrist trail length (frames)")
    ap.add_argument("--step", type=int, default=1, help="Log every n-th frame (2 = half the file size, for the web)")
    args = ap.parse_args()

    run = Path(args.run)
    H = np.load(run / args.hands)
    names = [str(n) for n in H["frame_files"]]
    K = H["K"].astype(np.float64)
    n = len(names)
    i0 = int(round(args.start * args.fps))
    i1 = n if args.duration <= 0 else min(n, i0 + int(round(args.duration * args.fps)))
    img0 = cv2.imread(str(run / "frames" / names[i0]))
    h0, w0 = img0.shape[:2]
    s = min(1.0, args.rgb_width / w0)
    w, h = int(round(w0 * s)), int(round(h0 * s))
    has_contact = "contact_video" in H.files

    rr.init("egocentric_hand_tracking")
    out = Path(args.out)
    rr.save(str(out), default_blueprint=blueprint())
    rr.log("world", rr.ViewCoordinates.RDF, static=True)
    rr.log("world/camera", rr.Pinhole(focal_length=float(K[0, 0]) * s, principal_point=[K[0, 2] * s, K[1, 2] * s],
                                      width=w, height=h, camera_xyz=rr.ViewCoordinates.RDF,
                                      image_plane_distance=0.15), static=True)
    hist = {sd: [] for sd in SIDES}
    for si, side in enumerate(SIDES):   # the MANO triangle list never changes: log it once, not per frame
        rr.log(f"world/hands/{side}/mesh",
               rr.Mesh3D.from_fields(triangle_indices=H["faces_left" if si == 0 else "faces_right"]), static=True)
    for i in range(i0, i1, args.step):
        rr.set_time("frame", sequence=i)
        rr.set_time("time", duration=i / args.fps)
        bgr = cv2.resize(cv2.imread(str(run / "frames" / names[i])), (w, h), interpolation=cv2.INTER_AREA)
        _, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg])
        rr.log("world/camera/rgb", rr.EncodedImage(contents=jpg.tobytes(), media_type="image/jpeg"))
        for si, side in enumerate(SIDES):
            base = f"world/hands/{side}"
            if not bool(H["valid"][i, si]):
                rr.log(base, rr.Clear(recursive=True))
                hist[side].clear()
                continue
            V = H["verts3d"][i, si].astype(np.float32)
            J = H["joints3d"][i, si].astype(np.float32)
            F = H["faces_left" if si == 0 else "faces_right"]
            col = np.tile(GREY, (len(V), 1))
            if has_contact and bool(H["contact_valid"][i, si]):
                col[H["contact_video"][i, si].astype(np.float32) > 0.5] = PURPLE
                rr.log(f"plots/contact/{side}", rr.Scalars(float(H["contact_score_video"][i, si])))
            rr.log(f"{base}/mesh", rr.Mesh3D.from_fields(vertex_positions=V, vertex_normals=vertex_normals(V, F),
                                                         vertex_colors=col))
            rr.log(f"{base}/joints", rr.Points3D(J, colors=SIDE_COL[side], radii=0.004))
            rr.log(f"{base}/skeleton", rr.LineStrips3D([J[[a, b]] for a, b in BONES], colors=SIDE_COL[side],
                                                       radii=0.0015))
            hist[side].append(J[0].copy())
            del hist[side][:-max(2, args.trail // args.step)]
            if len(hist[side]) > 1:
                rr.log(f"{base}/trail", rr.LineStrips3D([np.array(hist[side])], colors=SIDE_COL[side], radii=0.002))
            rr.log(f"plots/wrist_depth_m/{side}", rr.Scalars(float(J[0, 2])))
    rr.disconnect()
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB), frames {i0}-{i1 - 1}")


if __name__ == "__main__":
    main()
