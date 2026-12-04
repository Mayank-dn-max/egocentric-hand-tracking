"""OpenVINO backend for FAH's whole decoder-free pose network (FAH-S/B/L are `kp_only`: no SAM decoder).

Two OpenVINO graphs per batch size:
  encoder  ViT student encoder -> its tokens (+ with contact: the hidden state where the contact branch starts)   fp16
  heads    ray embedding + keypoint / dense-point / depth / verification heads (+ contact head and contact branch)  fp32
Splitting keeps the heads in fp32: one fp16 graph was 10 % faster but flipped the side of 2 / 54 test hands (the
side-verification logit), and the GPU plugin ignores per-node fp32 marks. Both graphs are traced from FAH's own modules
(the heads graph follows scripts/build_coreml.py `pose_net`, folded adapter + ray embedding). It plugs into FAH's
host-batch hook (HandEstimator.student_coreml + host_batch, built for the Core ML export), so FAH's crop / ray /
condition code and everything after the network (mesh fit, fingertips, video refiner, video contact model) run unchanged.

    use_openvino_pose(model.method.est, enc_device="GPU", head_device="GPU")

LICENCE: FAH code Apache-2.0 (the heads forward below follows scripts/build_coreml.py). FAH weights and the OpenVINO IR
converted from them are research / NON-COMMERCIAL use only (FAH WEIGHTS_LICENSE; SAM License and DINOv3 License apply).
Credit: Cao, "Fast and Accurate Hand Estimation in Pixels, Interaction and World Space", arXiv 2611.07711.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# IR files are built on first use from the user's own FAH weights and cached here (never shipped with the repo)
IR_DIR = Path.home() / ".cache" / "ego_hands" / "openvino" / "pose"
CONTACT_SRC = dict(contact_logits="last_contact", contact_hand="last_contact_hand",
                   contact_logits_k="last_contact_k", contact_hand_k="last_contact_hand_k")


def _fah_pose_net():
    """scripts/build_coreml.py:pose_net from the FAH repository (not part of the installed package)."""
    import fah.api
    path = os.path.join(fah.api.REPO, "scripts", "build_coreml.py")
    spec = importlib.util.spec_from_file_location("_fah_build_coreml", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.pose_net


class _Encoder(nn.Module):
    """crops (B, 3, S, S) RGB [0, 1] -> ViT tokens without prefix (B, g*g, D) [, hidden state at the branch block]."""

    def __init__(self, st, block):
        super().__init__()
        self.st, self.block, self._h = st, block, None
        self._hook = st.vit.blocks[block].register_forward_pre_hook(self._grab) if block is not None else None

    def _grab(self, mod, args):
        self._h = args[0]

    def forward(self, img):
        st = self.st
        t = st.vit.forward_features((img - st.mean) / st.std)[:, st.num_prefix:]
        return (t, self._h) if self.block is not None else t


class _Heads(nn.Module):
    """The rest of pose_net's forward (heads=True, fold=True) from the encoder tokens, + the contact outputs."""

    def __init__(self, pn, contact_keys):
        super().__init__()
        self.pn, self.contact_keys, self.names = pn, contact_keys, []

    def forward(self, t, img, ray, cond, hidden=None):
        pn = self.pn
        e, ce, kh = pn.enc, pn.ce, pn.kh
        B, g = img.shape[0], e.grid
        x = (img - pn.image_mean) / pn.image_std
        r = pn.uv_ds[None] * ray[:, [0, 2], None, None] + ray[:, [1, 3], None, None]   # (B, 2, g, g) ray grid
        r = r.permute(0, 2, 3, 1)
        r = torch.cat([r, torch.ones_like(r[..., :1])], -1).reshape(B, g * g, 3)
        re = ce.camera(pos=r)
        h = e.adapter[2](e.adapter[1](e.adapter[0](t)))
        tok = F.layer_norm(F.linear(h, pn.w_fold, pn.b_fold) + F.linear(re, pn.w_ray), (pn.w_fold.shape[0],),
                           ce.norm.weight, ce.norm.bias, ce.norm.eps)
        if hidden is not None:   # the contact branch's input (PyTorch: the encoder's forward pre-hook sets it)
            kh._br_in = (hidden, kh.contact_branch_kw)
        pose = kh.pool(torch.cat([tok.float().mean(1), cond.float()], -1))
        uv, xyz, _ = kh(tok, (g, g), pose, x, cond=cond, return_conf=True)
        res = dict(pt_uv=uv, pt_xyz=xyz, pt_conf=kh.last_conf)
        if getattr(kh, "vis", None) is not None:
            res["pt_vis"] = kh.last_vis
        if getattr(kh, "depth", None) is not None:
            res["pt_depth"] = kh.depth(pose)[:, 0]
            res["pt_token"] = pose
        if pn.vh is not None:
            res["verify_logits"] = pn.vh(pose)
        for k in self.contact_keys:
            res[k] = getattr(kh, CONTACT_SRC[k])
        self.names = list(res)
        return tuple(res.values())


class OVPose:
    """Drop-in for fah.coreml.CoreMLPose with heads: __call__(img=(B,3,S,S), ray=(B,4), cond=(B,C)) -> dict of numpy."""
    heads = True

    def __init__(self, est, enc_device="GPU", head_device="GPU", enc_precision="f16", head_precision="f32"):
        import openvino as ov
        self.ov, self.est = ov, est
        self.core = ov.Core()
        self.core.set_property({"CACHE_DIR": str(IR_DIR / "cache")})
        self.dev = dict(enc=enc_device, heads=head_device)
        self.cfg = dict(enc={"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": enc_precision},
                        heads={"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": head_precision})
        kh = est.model.keypoint_head
        self.contact = bool(getattr(kh, "contact_on", False)) and getattr(kh, "contact_geo", True) != "external"
        self.contact_keys = [k for k in CONTACT_SRC
                             if self.contact and (not k.endswith("_k") or getattr(kh, "contact_dists", None) is not None)]
        self.block = kh.contact_branch_block if self.contact and getattr(kh, "contact_branch", None) is not None else None
        self.tag = f"{est.student.name}_{est.input_size[0]}" + ("_contact" if self.contact else "")
        self.compiled = {}

    def _export(self, B, xml_enc, xml_heads):
        est = self.est
        kh = est.model.keypoint_head
        part = getattr(kh, "part_emb", None)
        kh.part_emb = None          # part maps are off in this pipeline: keep the part branch out of the graph
        import fah.models.heads.keypoint_head as khm
        # the contact branch's token grid side int(round(N ** 0.5)) sees a traced size: a constant at the fixed crop size
        khm.round = lambda v, *a: round(float(v), *a)
        enc = _Encoder(est.student, self.block).eval()
        try:
            pn = _fah_pose_net()(est, heads=True, fold=True, parts=True)   # parts=True: the same head object (no copy)
            heads = _Heads(pn, self.contact_keys).eval()
            S = est.input_size[0]
            cond_dim = kh.pool[0].normalized_shape[0] - est.student.out_dim   # pool input = [mean token, CLIFF condition]
            img = torch.rand(B, 3, S, S)
            with torch.no_grad():
                eo = enc(img)
                t, hid = eo if self.block is not None else (eo, None)
                ex = (t, img, torch.tensor([[1e-3, -0.2, 1e-3, -0.2]] * B), torch.zeros(B, cond_dim)) + \
                     ((hid,) if hid is not None else ())
                heads(*ex)
                # TorchScript traces (OpenVINO 2025.3 cannot convert torch.export's slicing of the DINOv3 RoPE)
                me = self.ov.convert_model(enc, example_input=img)
                mh = self.ov.convert_model(heads, example_input=ex)
        finally:
            kh.part_emb = part
            del khm.round
            if enc._hook is not None:
                enc._hook.remove()
        for o, n in zip(me.outputs, ["tok", "hidden"]):
            o.get_tensor().set_names({n})
        for o, n in zip(mh.outputs, heads.names):
            o.get_tensor().set_names({n})
        self.ov.save_model(me, str(xml_enc), compress_to_fp16=False)
        self.ov.save_model(mh, str(xml_heads), compress_to_fp16=False)

    def _models(self, B):
        if B not in self.compiled:
            xe, xh = (IR_DIR / f"pose_{p}_{self.tag}_b{B}.xml" for p in ("enc", "heads"))
            if not (xe.is_file() and xh.is_file()):
                IR_DIR.mkdir(parents=True, exist_ok=True)
                self._export(B, xe, xh)
            ce = self.core.compile_model(str(xe), self.dev["enc"], self.cfg["enc"])
            ch = self.core.compile_model(str(xh), self.dev["heads"], self.cfg["heads"])
            self.compiled[B] = (ce, ch, [next(iter(o.get_names())) for o in ch.outputs])
        return self.compiled[B]

    def __call__(self, img, ray, cond):
        ce, ch, names = self._models(len(img))
        img = np.ascontiguousarray(img, np.float32)
        re = ce(img)
        ins = [np.asarray(re[ce.outputs[0]]), img, np.ascontiguousarray(ray, np.float32), np.ascontiguousarray(cond, np.float32)]
        if self.block is not None:
            ins.append(np.asarray(re[ce.outputs[1]]))
        rh = ch(ins)
        out = {n: np.asarray(rh[o]) for n, o in zip(names, ch.outputs)}
        for k in ("pt_uv", "pt_xyz"):
            if not np.isfinite(out[k]).all():
                raise FloatingPointError(f"OpenVINO pose network returned nonfinite {k}; try --precision f32")
        return out


def use_openvino_pose(est, enc_device="GPU", head_device="GPU", enc_precision="f16", head_precision="f32"):
    """Route est's pose network through OpenVINO (FAH's host-batch path: est._forward -> est._forward_coreml)."""
    assert getattr(est.model, "kp_only", False), "OpenVINO pose path needs a decoder-free (kp_only) FAH model"
    assert getattr(est.model, "mano_head", None) is None, "MANO parameter head is not exported"
    assert getattr(est.model.keypoint_head, "part_emb", None) is None or not getattr(est, "parts", False), \
        "part maps are not exported (parts=False)"
    est.student_coreml = OVPose(est, enc_device, head_device, enc_precision, head_precision)
    est.host_batch = True
    est.batch_device = "cpu"
    return est.student_coreml
