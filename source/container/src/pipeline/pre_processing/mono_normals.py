# MIT License
#
# Copyright (c) 2025 Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY

"""Monocular surface normals for training: MoGe-2 (Microsoft). Its code and weights are
MIT-licensed, and the DINOv2 code it includes is Apache-2.0. It replaces DSINE, whose
licence (Imperial College London) allows non-commercial research use only; dn-splatter's
other option, Omnidata, has non-commercial weights too.

    predict = MoGe2Normals()            # downloads the pinned weights on first use (~1.3 GB)
    normals, valid = predict(rgb)       # rgb: uint8 [h, w, 3]

normals: float32 [h, w, 3] unit normals in the OpenCV camera frame (x right, y down,
z forward), facing the camera, at the input size. MoGe-2 estimates the field of view
itself; it takes no intrinsics. valid: bool [h, w], False where MoGe-2 predicts no
surface (sky, far background). On an iPhone LiDAR scan the normals were 6.6 deg (median)
from the PCA normals of the LiDAR cloud, with no axis flip.

Used by normal_priors.py (gsplat-depth normal priors) and by dn_splatter_preprocess.py.
As a script it writes dn-splatter's mono-normal maps for a dataset:

    python mono_normals.py --data-dir <dataset>   # -> <dataset>/normals_from_pretrain/<stem>.png

for the images of transforms.json (else images/), like dn-splatter's NormalsFromPretrained.
They use the on-disk convention of dn-splatter's "dsine" normal format, i.e. what its DSINE
script wrote: OpenGL camera frame (x right, y up, z toward the camera), stored as
(n + 1) / 2 * 255 in an RGB PNG at the image's size. Train with --normal-format dsine.
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

MODEL_ID = "Ruicheng/moge-2-vitl-normal"
MODEL_REVISION = "cb0e8bbd6b1e243589717c78e750b1ba4c093acf"  # Hugging Face commit (pinned)
MODEL_NAME = f"MoGe-2 ({MODEL_ID}@{MODEL_REVISION[:7]})"
OPENCV_TO_OPENGL = np.array([1.0, -1.0, -1.0], np.float32)
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp")


def log(msg):
    print(f"[Mono-Normals] {msg}", flush=True)


class MoGe2Normals:
    """MoGe-2 normal estimation for one RGB image at a time."""

    def __init__(self, device="auto", num_tokens=None):
        import torch
        from moge.model.v2 import MoGeModel
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch = torch
        self.device = torch.device(device)
        # None = MoGe's default (the most tokens: slowest, finest)
        self.num_tokens = num_tokens
        self.model = MoGeModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION).to(self.device).eval()

    def __call__(self, rgb):
        """rgb: uint8 [h, w, 3]. -> (normals float32 [h, w, 3], valid bool [h, w])."""
        torch = self.torch
        x = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device).permute(2, 0, 1).float() / 255.0
        # fp16 only on the GPU (CPU autocast has no float16)
        out = self.model.infer(x, num_tokens=self.num_tokens, apply_mask=False,
                               use_fp16=self.device.type == "cuda")
        n = out["normal"].float().cpu().numpy()
        n = n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-8)
        valid = out["mask"].cpu().numpy().astype(bool) if "mask" in out else np.ones(n.shape[:2], bool)
        return n.astype(np.float32), valid


# --------------------------------------------------------------------------
# dn-splatter mono normals (normals_from_pretrain/)
# --------------------------------------------------------------------------

def encode_dn_splatter(normals):
    """OpenCV-frame unit normals [h, w, 3] -> RGB uint8 in dn-splatter's "dsine" format."""
    return np.clip(np.round((normals * OPENCV_TO_OPENGL + 1.0) * 127.5), 0, 255).astype(np.uint8)


def dn_splatter_image_paths(data_dir):
    """The images dn-splatter's NormalsFromPretrained would use: the frames of
    transforms.json if it exists, else the image files in images/."""
    transforms = os.path.join(data_dir, "transforms.json")
    if os.path.isfile(transforms):
        with open(transforms, encoding="utf-8") as f:
            meta = json.load(f)
        return [os.path.join(data_dir, frame["file_path"]) for frame in meta["frames"]]
    img_dir = os.path.join(data_dir, "images")
    return sorted(os.path.join(img_dir, f) for f in os.listdir(img_dir)
                  if f.lower().endswith(IMAGE_EXTS) and os.path.isfile(os.path.join(img_dir, f)))


def write_dn_splatter_normals(data_dir, predictor=None, device="auto"):
    """Write <data_dir>/normals_from_pretrain/<image stem>.png for dn-splatter. Returns
    the number of maps written."""
    paths = dn_splatter_image_paths(data_dir)
    if not paths:
        raise RuntimeError(f"no images found for {data_dir}")
    out_dir = os.path.join(data_dir, "normals_from_pretrain")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    if predictor is None:
        predictor = MoGe2Normals(device)
    log(f"{MODEL_NAME} on {predictor.device}: normals for {len(paths)} images -> {out_dir}")
    for k, path in enumerate(paths):
        # EXIF orientation ignored, as nerfstudio loads the training images
        bgr = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            raise RuntimeError(f"cannot read {path}")
        normals, _ = predictor(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        out = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + ".png")
        if not cv2.imwrite(out, encode_dn_splatter(normals)[..., ::-1]):  # OpenCV writes BGR
            raise RuntimeError(f"cannot write {out}")
        if k < 2 or (k + 1) % 100 == 0 or k + 1 == len(paths):
            log(f"{k + 1}/{len(paths)} {os.path.basename(path)} ({time.time() - t0:.0f} s)")
    return len(paths)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="Dataset with transforms.json or images/")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args(argv)
    write_dn_splatter_normals(args.data_dir, device=args.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
