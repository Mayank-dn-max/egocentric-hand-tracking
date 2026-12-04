# Egocentric 3D Hand Tracking on a Laptop

**3D hand meshes and hand–object contact from head-mounted video, on an ordinary laptop: no discrete GPU, no depth sensor.**

![demo](docs/media/demo.gif)

*My own head-camera recording (left eye of a stereo rig). Grey = 3D hand mesh, purple = hand–object contact
predicted per vertex. Both hands are tracked while they work inside a bag and on a laptop.*

This repo wraps [FAH](https://github.com/noahcao/FAH) (Fast and Accurate Hand Estimation, Cao 2026) into a
video-in, 3D-hands-out pipeline that runs on an **Intel Iris Xe integrated GPU** through **OpenVINO**, plus the
pieces FAH doesn't ship: temporal smoothing that doesn't collapse rotating hands, an egocentric contact renderer
and an interactive 3D viewer export.

Why hands: teleoperation, imitation learning and dexterous manipulation all depend on reading hands well from
ordinary video. Egocentric video of people doing everyday tasks is one of the most scalable sources of
demonstration data for robot learning, and this is the first stage of turning it into 3D training data.

### ▶ [Open the interactive 3D demo in your browser](https://app.rerun.io/version/0.43.2/?url=https://raw.githubusercontent.com/Mayank-dn-max/egocentric-hand-tracking/main/docs/demo/hands_20s.rrd)

*No install. 20 s of my recording (23 MB, loads in a few seconds). Scrub the timeline, orbit around the 3D hands,
and watch the contact plot rise each time a finger touches an object.*

## Results on my own footage

Measured on a 90 s head-camera clip with constant hand–object interaction (Intel Iris Xe laptop, 8 GB RAM):

| | |
|---|---|
| Frames with a tracked hand mesh | **98.6 %** |
| Frames with both hands meshed | **90 %** |
| Mesh jitter after smoothing (median vertex acceleration) | **3.5 px → 1.6 px** |
| OpenVINO vs. PyTorch reference | **0.17 px** median joint difference, **99.7 %** contact-vertex agreement |
| Speed, detection + pose + contact + mesh fit | ~0.5–0.8 s per frame on the iGPU |

## Interactive 3D

[**Live demo**](https://app.rerun.io/version/0.43.2/?url=https://raw.githubusercontent.com/Mayank-dn-max/egocentric-hand-tracking/main/docs/demo/hands_20s.rrd) · `ego_hands.rerun_export` writes a [Rerun](https://rerun.io) recording: the 3D hand meshes in the head-camera frame,
the video with projected joints, and wrist-depth and contact plots on a scrubbable timeline. Open it with
`rerun hands.rrd`, or drag the file onto [app.rerun.io](https://app.rerun.io).

## How it works

```mermaid
flowchart LR
  V[Head-camera video] --> F[frames.py<br/>one eye, bars cropped]
  F --> D[FAH YOLOv8 hand detector<br/>OpenVINO iGPU]
  D --> P[FAH-S pose network<br/>encoder fp16 + heads fp32<br/>OpenVINO iGPU]
  P --> M[MANO mesh fit +<br/>video refiner + contact<br/>FAH, CPU]
  M --> S[smooth.py<br/>rigid + local-shape filter]
  S --> R[render.py<br/>overlay video]
  S --> X[rerun_export.py<br/>interactive 3D]
```

### Engineering decisions worth reading

**1. Splitting the network across precisions.** Running FAH's whole pose network on the iGPU in fp16 was ~10 %
faster but flipped the left/right decision on 2 of 54 test hands, because the side-verification logit is
precision-sensitive. OpenVINO's GPU plugin ignores per-node fp32 hints, so the network is exported as **two
graphs**: the ViT encoder in fp16 (where the compute is) and the heads in fp32 (where the decisions are).
Result: 0.17 px from PyTorch, contact agreement 99.7 %, no side flips. See [`ego_hands/ov_pose.py`](ego_hands/ov_pose.py).

**2. Plugging in without forking FAH.** FAH has a host-batch hook built for its Core ML export. The OpenVINO
graphs plug into that same hook, so FAH's cropping, ray conditioning, mesh fitting, video refiner and video contact
model run unchanged. The graphs are TorchScript traces: `torch.export` of the DINOv3 rotary embedding doesn't
convert in OpenVINO 2025.3. The SAM 3D Body teacher backbone, which FAH-S never runs, is stubbed out, saving
~3 GB of RAM.

**3. Smoothing that respects rotation.** FAH doesn't export MANO parameters, so the mesh itself has to be smoothed.
Averaging vertices over time collapses a rotating hand into a sliver. [`smooth.py`](ego_hands/smooth.py) splits
each frame into **orientation** (Kabsch rotation), **position** (centroid) and **articulation** (local shape in the
hand's own frame), and smooths each one separately: quaternions sign-aligned and renormalised, zero-phase Gaussian.
It also cuts segments at re-detections, repairs 1–2-frame spikes, slerp-fills short gaps and drops flicker.

**4. Contact from the egocentric viewpoint.** A head camera sees the *back* of the hand, but contact happens on
the palm and finger pads. The renderer draws back-facing contact faces see-through, so you can see where the hand
touches the object.

### How I got here

The first version used **FrankMocap**'s hand regressor with MediaPipe boxes on the CPU. It worked for free-moving
hands but broke down in grasp-heavy footage, where fingers are occluded by the object, which is exactly the case
robot learning needs. Switching to FAH, a 2026 model built for interaction with a per-vertex contact head, and then
making it fast enough on a laptop is what this repo is.

## Install

Tested on Windows 11, Python 3.12, CPU-only PyTorch, OpenVINO 2025.3.

```bash
# 1. FAH (tested at commit 2b13dd9)
git clone https://github.com/noahcao/FAH.git && cd FAH && git checkout 2b13dd9
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch==2.8.0 torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e .
# FAH weights, SAM 3D Body config + MHR model, MANO: follow FAH's README "Required files" (accept their licences)
cd ..

# 2. this repo, in the same environment
git clone https://github.com/Mayank-dn-max/egocentric-hand-tracking.git && cd egocentric-hand-tracking
pip install -r requirements.txt
```

The first run converts FAH's weights to OpenVINO IR files in `~/.cache/ego_hands/openvino` (a few minutes, once).

## Usage

```bash
# whole pipeline: video -> overlay video + 3D recording
python scripts/run_pipeline.py --video clip.mp4 --out out/clip --seconds 20

# side-by-side stereo video (uses the left eye), with your camera's focal length in px
python scripts/run_pipeline.py --video stereo.mp4 --layout sbs --fx 660 --out out/clip
```

Each step is also a module: `ego_hands.frames`, `ego_hands.estimate`, `ego_hands.smooth`, `ego_hands.render`,
`ego_hands.rerun_export` (`python -m ego_hands.<step> --help`).

**Output** (`fah_hands_smooth.npz`, slot 0 = left hand, 1 = right): `valid`, `verts3d` (778 MANO vertices,
camera frame, metres), `joints3d` (21), `verts_img`, `joints2d`, `contact` / `contact_video` (per-vertex
probabilities), `contact_fingers` (palm + 5 fingers), `K`, `faces_left/right`, `frame_files`.

## Limitations

- **Camera intrinsics matter for metric 3D.** Without `--fx`, FAH assumes a focal length equal to the image diagonal.
  2D overlays look right either way, but metric hand depth is only as good as the focal length you pass. My own rig
  is a wide fisheye and is not calibrated yet, so the metric numbers on it are approximate.
- Speed numbers are for an Iris Xe iGPU. On an NVIDIA GPU, FAH runs at 100+ fps natively.
- One camera wearer; other people's hands may be detected too.

## Licence and credits

- **Code:** Apache-2.0 (this repo). See [NOTICE](NOTICE).
- **FAH:** code Apache-2.0. **No weights are distributed here.** FAH weights and any models exported from them
  (including the OpenVINO files this repo builds locally) fall under FAH's
  [WEIGHTS_LICENSE](https://github.com/noahcao/FAH/blob/main/WEIGHTS_LICENSE). Please read it before any use beyond
  research.
- Cao, *Fast and Accurate Hand Estimation in Pixels, Interaction and World Space*, arXiv
  [2611.07711](https://arxiv.org/abs/2611.07711). MANO © MPI. [Rerun](https://rerun.io), [OpenVINO](https://github.com/openvinotoolkit/openvino).
