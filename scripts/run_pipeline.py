#!/usr/bin/env python3
"""Video in -> 3D hands + contact out, in one command.

    python scripts/run_pipeline.py --video my_clip.mp4 --out out/my_clip [--layout sbs] [--fx 660] [--seconds 20]

Steps (each one is also a standalone module, see README):
  1. ego_hands.frames         frames from the video (one eye of a side-by-side stereo video, or a normal video)
  2. ego_hands.estimate       FAH-S hand meshes + hand-object contact, OpenVINO on the Intel iGPU
  3. ego_hands.smooth         temporal smoothing (rigid + local shape, no collapsed rotated hands)
  4. ego_hands.render         overlay video: grey mesh, purple contact
  5. ego_hands.rerun_export   interactive 3D recording for the Rerun viewer
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


def step(name, args):
    print(f"\n=== {name}: python -m {' '.join(args)}", flush=True)
    t0 = time.time()
    subprocess.run([sys.executable, "-m", *args], check=True)
    print(f"=== {name} done in {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Egocentric video -> 3D hands + contact (FAH + OpenVINO)")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True, help="Output folder")
    ap.add_argument("--layout", choices=("single", "sbs"), default="single", help="sbs = side-by-side stereo")
    ap.add_argument("--eye", choices=("left", "right"), default="left")
    ap.add_argument("--fps", type=float, default=30.0, help="Frame sampling rate")
    ap.add_argument("--start", type=float, default=0.0, help="Start time in the video (s)")
    ap.add_argument("--seconds", type=float, default=0.0, help="Length to process (0 = whole video)")
    ap.add_argument("--fx", type=float, default=0.0,
                    help="Focal length in px of the extracted frames (0 = FAH default = image diagonal). "
                         "Needed for correct metric depth of the hands; 2D overlays look right either way.")
    ap.add_argument("--backend", choices=("ov_gpu", "ov_cpu", "torch"), default="ov_gpu")
    ap.add_argument("--rrd_seconds", type=float, default=20.0, help="Length of the Rerun recording (0 = all)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    step("1/5 frames", ["ego_hands.frames", "--video", a.video, "--layout", a.layout, "--eye", a.eye,
                        "--fps", str(a.fps), "--start", str(a.start), "--duration", str(a.seconds),
                        "--out_dir", str(out)])
    step("2/5 FAH + contact", ["ego_hands.estimate", "--frames_dir", str(out / "frames"), "--out_dir", str(out),
                               "--fps", str(a.fps), "--fx", str(a.fx), "--backend", a.backend])
    step("3/5 smoothing", ["ego_hands.smooth", "--run", str(out)])
    step("4/5 render", ["ego_hands.render", "--run", str(out), "--out", str(out / "hands_overlay.mp4"),
                        "--fps", str(a.fps)])
    step("5/5 rerun", ["ego_hands.rerun_export", "--run", str(out), "--out", str(out / "hands.rrd"),
                       "--fps", str(a.fps), "--duration", str(a.rrd_seconds)])
    print(f"\nAll done in {(time.time() - t0) / 60:.1f} min:\n  {out / 'hands_overlay.mp4'}\n  {out / 'hands.rrd'}"
          f"  (open with: rerun {out / 'hands.rrd'})")


if __name__ == "__main__":
    main()
