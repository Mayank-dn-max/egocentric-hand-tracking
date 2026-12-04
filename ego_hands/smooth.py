#!/usr/bin/env python3
"""Temporal smoothing of run_fah.py output (fah_hands.npz -> fah_hands_smooth.npz).

FAH's final mesh is a MANO fit plus 2D alignment and fingertip extension, and its MANO parameters are not exported,
so this smooths the mesh itself, in a way that does not collapse rotated hands (the problem with plain vertex
averaging):

  per frame   mesh + joints (799 points, camera frame) = R_t * L_t + c_t
              R_t  hand orientation (Kabsch onto the segment's reference frame), c_t  centroid,
              L_t  local shape in the hand's own frame (articulation only)
  1. segments    consecutive detections, split where the hand jumps (re-detection / side swap)
  2. spikes      1-2 frame local-shape outliers whose neighbours agree -> interpolated
  3. fill        gaps <= --max_gap frames between compatible ends: slerp R, lerp c and L
  4. drop        isolated segments shorter than --min_seg (flicker)
  5. smooth      zero-phase Gaussian: quaternions (sign-aligned, renormalised), centroid, local shape
  6. rebuild     X = R L + c -> verts3d / joints3d -> verts_img / joints2d with the run's K

    python -m ego_hands.smooth --run out/clip          (reads fah_hands.npz, writes fah_hands_smooth.npz)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp


def parse_args():
    p = argparse.ArgumentParser(description="Rigid + local-shape temporal smoothing of FAH hand meshes")
    p.add_argument("--run", required=True)
    p.add_argument("--in_file", default="fah_hands.npz")
    p.add_argument("--out_file", default="fah_hands_smooth.npz")
    p.add_argument("--sigma_rot", type=float, default=1.5, help="Gaussian sigma (frames), hand orientation")
    p.add_argument("--sigma_pos", type=float, default=1.2, help="Gaussian sigma (frames), hand position (3D centroid)")
    p.add_argument("--sigma_shape", type=float, default=1.5, help="Gaussian sigma (frames), local articulation")
    p.add_argument("--max_gap", type=int, default=8, help="Fill gaps up to N frames")
    p.add_argument("--min_seg", type=int, default=3, help="Drop isolated segments shorter than N frames")
    p.add_argument("--jump", type=float, default=0.6, help="Segment break: centroid moves > this x hand size in 1 frame")
    p.add_argument("--jump_deg", type=float, default=60.0, help="Segment break: orientation changes more (deg) in 1 frame")
    p.add_argument("--spike", type=float, default=0.12, help="Local-shape outlier threshold (x hand size)")
    return p.parse_args()


def kabsch(P, Q):
    """Rotation R minimising |R P_i - Q_i| for centred point sets P, Q (N, 3)."""
    U, _, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def segments(mask):
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def gauss(sigma):
    r = max(1, int(np.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return k / k.sum(), r


def smooth_seq(x, sigma):
    """Zero-phase Gaussian along axis 0 with edge renormalisation (no shrink towards zero at segment ends)."""
    if sigma <= 0 or len(x) < 2:
        return x
    k, r = gauss(sigma)
    n = len(x)
    out = np.zeros_like(x)
    wsum = np.zeros(n)
    for o in range(-r, r + 1):
        w = k[o + r]
        lo, hi = max(0, -o), min(n, n - o)
        if hi <= lo:
            continue
        out[lo:hi] += w * x[lo + o:hi + o]
        wsum[lo:hi] += w
    return out / wsum.reshape((-1,) + (1,) * (x.ndim - 1))


def process_hand(X, valid, args):
    """X (T, P, 3) camera-frame points, valid (T,) -> smoothed X, new valid, interp mask, stats."""
    T = len(X)
    c = np.where(valid[:, None], X.mean(1), 0.0)
    size = np.where(valid, np.ptp(X, axis=1).max(-1), 0.0)
    ok = valid.copy()
    st = dict(breaks=0, spikes=0, filled=0, dropped=0)

    # 1. segments with orientations relative to the segment's first frame (chained frame to frame: stable)
    Rm = np.tile(np.eye(3), (T, 1, 1))
    L = np.zeros_like(X)
    seg_id = np.full(T, -1)
    segs = []
    for a, b in segments(ok):
        s0 = a
        for t in range(a, b + 1):
            if t > s0:
                Rr = kabsch(X[t] - c[t], X[t - 1] - c[t - 1])   # this frame -> previous frame
                ang = np.degrees(np.linalg.norm(Rot.from_matrix(Rr).as_rotvec()))
                if np.linalg.norm(c[t] - c[t - 1]) > args.jump * size[t] or ang > args.jump_deg:
                    segs.append((s0, t - 1)); s0 = t; st["breaks"] += 1
        segs.append((s0, b))
    for k, (a, b) in enumerate(segs):
        ref = X[a] - c[a]
        for t in range(a, b + 1):
            Rm[t] = kabsch(ref, X[t] - c[t])        # reference -> frame t
            L[t] = (X[t] - c[t]) @ Rm[t]            # = R^T (X - c): local shape in the reference frame
            seg_id[t] = k

    def lshape_d(i, j):
        return np.linalg.norm(L[i] - L[j], axis=-1).mean() / max(size[i], size[j], 1e-6)

    # 2. spikes (1-2 frames) inside segments: neighbours agree with each other, not with the frame(s)
    for a, b in segs:
        for t in range(a + 1, b):
            for w in (1, 2):
                if t + w > b:
                    continue
                if lshape_d(t, t - 1) > args.spike and lshape_d(t + w - 1, t + w) > args.spike and \
                        lshape_d(t - 1, t + w) < args.spike / 2:
                    for u in range(t, t + w):
                        f = (u - t + 1) / (w + 1)
                        L[u] = (1 - f) * L[t - 1] + f * L[t + w]
                    st["spikes"] += 1
                    break

    # 3. fill short gaps between compatible segment ends (express both ends in the left segment's reference)
    interp = np.zeros(T, bool)
    merged = [list(segs[0])] if segs else []
    seg_R0 = {0: np.eye(3)}                      # each segment's reference expressed in the merged chain's reference
    for k in range(1, len(segs)):
        a, b = segs[k]
        pa, pb = merged[-1]
        gap = a - pb - 1
        # orientation of frame a in the left chain's reference: reference_left -> frame_a
        Ra_left = kabsch(X[pb] - c[pb], X[a] - c[a]) @ Rm[pb] if gap >= 0 else None
        ang = np.degrees(np.linalg.norm(Rot.from_matrix(Rm[pb].T @ Ra_left).as_rotvec())) if Ra_left is not None else 999
        close = np.linalg.norm(c[a] - c[pb]) < (1.0 + 0.15 * gap) * max(size[a], size[pb])
        if 0 <= gap <= args.max_gap and close and ang < 30 + 6 * gap:
            # re-express segment k in the left chain's reference: R' = R_k * D, L' = D^T L ... with D = ref_left -> ref_k
            D = Rm[a].T @ Ra_left                    # ref_left -> ref_k
            for t in range(a, b + 1):
                Rm[t] = Rm[t] @ D
                L[t] = (X[t] - c[t]) @ Rm[t]
            if gap:
                times = [pb, a]
                sl = Slerp(times, Rot.from_matrix(np.stack([Rm[pb], Rm[a]])))
                for t in range(pb + 1, a):
                    f = (t - pb) / (a - pb)
                    Rm[t] = sl([t]).as_matrix()[0]
                    c[t] = (1 - f) * c[pb] + f * c[a]
                    L[t] = (1 - f) * L[pb] + f * L[a]
                    size[t] = (1 - f) * size[pb] + f * size[a]
                    interp[t] = ok[t] = True
                st["filled"] += gap
            merged[-1][1] = b
        else:
            merged.append([a, b])

    # 4. drop isolated short segments (flicker)
    final = []
    for a, b in merged:
        if b - a + 1 < args.min_seg:
            ok[a:b + 1] = False; interp[a:b + 1] = False; st["dropped"] += b - a + 1
        else:
            final.append((a, b))

    # 5. smooth each segment, 6. rebuild
    out = X.copy()
    for a, b in final:
        q = Rot.from_matrix(Rm[a:b + 1]).as_quat()
        for t in range(1, len(q)):                    # sign continuity
            if np.dot(q[t], q[t - 1]) < 0:
                q[t] = -q[t]
        qs = smooth_seq(q, args.sigma_rot)
        qs /= np.linalg.norm(qs, axis=1, keepdims=True)
        Rs = Rot.from_quat(qs).as_matrix()
        cs = smooth_seq(c[a:b + 1], args.sigma_pos)
        Ls = smooth_seq(L[a:b + 1], args.sigma_shape)
        out[a:b + 1] = np.einsum("tij,tpj->tpi", Rs, Ls) + cs[:, None]
    out[~ok] = 0
    return out, ok, interp, st


def project(X, K):
    Z = np.maximum(X[..., 2:3], 1e-4)
    uv = X[..., :2] / Z * K[0, 0] + K[:2, 2]
    return uv, Z * K[0, 0]


def accel_px(V, valid):
    """Median / p95 per-frame vertex acceleration in px over runs of 3 valid frames."""
    m = valid[2:] & valid[1:-1] & valid[:-2]
    a = np.linalg.norm(V[2:, :, :2] - 2 * V[1:-1, :, :2] + V[:-2, :, :2], axis=-1).mean(-1)[m]
    return (np.median(a), np.percentile(a, 95)) if len(a) else (np.nan, np.nan)


def main():
    args = parse_args()
    run = Path(args.run)
    D = dict(np.load(run / args.in_file, allow_pickle=False))
    K = D["K"].astype(np.float64)
    T = D["valid"].shape[0]
    res = {k: v.copy() for k, v in D.items()}   # D stays the unsmoothed input (before/after stats)
    res["interp"] = np.zeros((T, 2), bool)
    for s, name in ((0, "left"), (1, "right")):
        valid = D["valid"][:, s].astype(bool)
        X = np.concatenate([D["verts3d"][:, s], D["joints3d"][:, s]], 1).astype(np.float64)
        Xs, ok, interp, st = process_hand(X, valid, args)
        V, J = Xs[:, :778], Xs[:, 778:]
        uv, zf = project(V, K)
        juv, _ = project(J, K)
        res["verts3d"][:, s] = V
        res["joints3d"][:, s] = J
        res["verts_img"][:, s] = np.concatenate([uv, zf], -1) * ok[:, None, None]
        # FAH's joints2d are its own 2D heatmap joints (~6 px from the projected 3D joints): keep them and add the
        # smoothing's correction; gap-filled frames take the projection
        J0 = D["joints3d"][:, s].astype(np.float64)
        juv0, _ = project(J0, K)
        j2 = np.where(valid[:, None, None] & ~interp[:, None, None], D["joints2d"][:, s] + (juv - juv0), juv)
        res["joints2d"][:, s] = j2 * ok[:, None, None]
        res["valid"][:, s] = ok
        res["interp"][:, s] = interp
        b0, b1 = accel_px(D["verts_img"][:, s], valid), accel_px(res["verts_img"][:, s], ok)
        print(f"{name}: valid {valid.mean():.1%} -> {ok.mean():.1%} | segment breaks {st['breaks']}, spikes fixed "
              f"{st['spikes']}, gap frames filled {st['filled']}, flicker frames dropped {st['dropped']} | "
              f"jitter (vertex accel px) median {b0[0]:.2f} -> {b1[0]:.2f}, p95 {b0[1]:.1f} -> {b1[1]:.1f}")
    for k in ("verts3d", "joints3d", "verts_img", "joints2d"):
        res[k] = res[k].astype(np.float32)
    np.savez(run / args.out_file, **res)
    v = res["valid"]
    print(f"Wrote {run / args.out_file}: both {(v[:, 0] & v[:, 1]).mean():.1%}, at least one {(v[:, 0] | v[:, 1]).mean():.1%}")


if __name__ == "__main__":
    main()
