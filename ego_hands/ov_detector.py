"""OpenVINO backend for FAH's YOLOv8m-seg hand detector (fah.yolo, CPU fast path).

Only the network forward pass moves to OpenVINO; FAH's own letterbox, box decode, NMS and mask code are unchanged.
The model is converted straight from FAH's torch network (ov.convert_model), so ultralytics is never needed.

    det = WiLoRHandDetector(weights=..., device="cpu", fast=True, imgsz=640, conf=..., iou=0.5)
    use_openvino(det, device="GPU")          # "GPU" = Intel Iris Xe iGPU, "CPU" = OpenVINO on the CPU

LICENCE: the detector weights (huggingface.co/noahcao/FAH shared/detector.pt) and the IR converted from them are for
research and NON-COMMERCIAL use only (FAH weights licence, Part 4). Credit FAH and Ultralytics YOLOv8.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

# IR files are built on first use from the user's own FAH weights and cached here (never shipped with the repo)
IR_DIR = Path.home() / ".cache" / "ego_hands" / "openvino" / "detector"


class OVNet:
    """Callable with the same contract as fah.yolo.YOLONet on CPU: x (1,3,H,W) float -> (out, proto) torch tensors."""

    def __init__(self, torch_net, device="GPU", precision=None, ir_dir=IR_DIR):
        import openvino as ov
        self.ov = ov
        self.core = ov.Core()
        self.core.set_property({"CACHE_DIR": str(ir_dir / "cache")})   # GPU kernels compiled once, then reused
        self.torch_net = torch_net
        self.device = device
        self.config = {"PERFORMANCE_HINT": "LATENCY"}
        if precision:                                                  # e.g. "f32" to force full precision on GPU
            self.config["INFERENCE_PRECISION_HINT"] = precision
        self.ir_dir = ir_dir
        self.compiled = {}                                             # input shape -> compiled model
        self.stride = torch_net.stride
        self.names = getattr(torch_net, "names", None)

    def _model(self, shape):
        if shape not in self.compiled:
            xml = self.ir_dir / f"detector_{shape[2]}x{shape[3]}.xml"
            if not xml.is_file():
                self.ir_dir.mkdir(parents=True, exist_ok=True)
                with torch.no_grad():
                    m = self.ov.convert_model(self.torch_net, example_input=torch.zeros(shape), input=[list(shape)])
                self.ov.save_model(m, str(xml), compress_to_fp16=False)
            self.compiled[shape] = self.core.compile_model(str(xml), self.device, self.config)
        return self.compiled[shape]

    def __call__(self, x):
        cm = self._model(tuple(x.shape))
        res = cm(x.numpy())
        outs = [torch.from_numpy(np.asarray(res[o])) for o in cm.outputs]
        return outs[0], outs[1]

    def to(self, *_a, **_k):
        return self

    def eval(self):
        return self


def use_openvino(det, device="GPU", precision=None):
    """Swap the detector's torch network for OpenVINO (CPU fast path only)."""
    assert det.fast and not det.use_graph, "OpenVINO backend replaces the CPU fast path network"
    det.net = OVNet(det.net, device=device, precision=precision)
    return det
