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
#
# The certainty maps (certainty_maps: squared render gradients per Gaussian, rendered
# as exp(-c * H) and soft-thresholded), the per-view refinement schedule and the colour
# affine of the generated views (GenerativeRefiner.refine_on / gen_view_loss) are adapted
# from FreeFix (https://github.com/hyzhou404/FreeFix, recon/refiner.py and
# ours/refine_by_flux.py):
#
#   MIT License
#   Copyright (c) 2024 X-Dimensional Representations Lab (X-D Lab) of Zhejiang University
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.

"""Generative refinement of a trained gsplat splat (FreeFix-style, commercial-use parts).

Runs after gsplat's simple_trainer (gsplat-depth, gsplat-depth-mcmc and the multi-GPU
gsplat / gsplat-mcmc runs) and before GSplat-Metrics:

1. Plan novel views around the capture. Each seed camera backs away from what it sees
   ("dolly"), or the capture continues sideways past its ends ("extend"); "orbit" and
   "crane" are optional. Views that run into geometry or see too little of the scene are
   dropped.
2. For each view, in order: render it and compute FreeFix's certainty maps; repaint the
   uncertain part with FLUX.2 [klein] 4B Base (generative_refine_flux.py), conditioned on
   the nearest training photos; estimate the repainted view's geometry with MoGe-2 (its
   scale fitted to the render) and add Gaussians where the render is empty; then refine
   the splat for a few hundred steps on the training views, the new view and the earlier
   new views. Training views keep the trainer's losses (L1/SSIM with masks, SfM-point
   depth loss, normal-prior loss, transparent-sky loss). New views get FreeFix's weighted
   L1 with a per-view colour affine, plus MoGe-2 depth and normal losses where the splat
   was uncertain.
3. Write ckpt_<step + 1>_rank0.pt next to the trained checkpoints. gsplat_pt_to_ply.py and
   GSplat-Metrics use the newest step, so they pick it up. On failure nothing is written.

Licences: FLUX.2 [klein] 4B Base and its Qwen3 text encoder are Apache-2.0, MoGe-2 is MIT,
FreeFix (the method adapted here) is MIT. FLUX.1-dev, UniDepth, DSINE and Omnidata, which
FreeFix or similar tools use, are non-commercial and are not used.

Outputs in <result-dir>/generative_refine/: plan.json, report.json, views/<id>_gen.png
(lossless), views/<id>_compare.jpg (render | uncertain part in magenta | FLUX.2 | after;
JPEG quality 100) and contact_sheet.jpg.

Exit code 0: refined, or skipped (nothing to refine, unsupported camera model, ...).
Exit code 1: failed; the trained checkpoints are untouched.
"""

import argparse
import dataclasses
import gc
import inspect
import json
import math
import os
import re
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from generative_refine_flux import (  # noqa: E402
    DEFAULT_PROMPT, MODEL_ID, MODEL_REVISION, FluxRepainter)

GSPLAT_EXAMPLES_DIR = os.environ.get("GSPLAT_EXAMPLES_DIR", "/opt/ml/code/gsplat/examples")
PRE_PROCESSING_DIR = os.environ.get("PRE_PROCESSING_DIR", "/opt/ml/code/pre_processing")
# MoGe-2 weights as pinned in pre_processing/mono_normals.py (used if it can't be imported)
MOGE_MODEL_ID = "Ruicheng/moge-2-vitl-normal"
MOGE_MODEL_REVISION = "cb0e8bbd6b1e243589717c78e750b1ba4c093acf"

SH_C0 = 0.28209479177387814
CERTAINTY_EXPONENTS = (0.001, 0.01, 0.1)  # FreeFix's c_exp_index, loosest to strictest
CERTAINTY_REF_PIXELS = 1.0e6  # certainty is normalized to a 1 MP render
VIEW_TYPES = ("dolly", "extend", "orbit", "crane")
CKPT_RE = re.compile(r"^ckpt_(\d+)_rank(\d+)\.pt$")
SPLAT_KEYS = ("means", "quats", "scales", "opacities", "sh0", "shN")


def log(msg):
    print(f"[Generative-Refine] {msg}", flush=True)


class Skip(Exception):
    """Nothing to do, or a set-up this step doesn't support: exit 0, checkpoints unchanged."""


# simple_trainer's defaults for the cfg.yml values used here
TRAIN_DEFAULTS = {
    "data_factor": 1, "test_every": 8, "normalize_world_space": True, "global_scale": 1.0,
    "camera_model": "pinhole", "sh_degree": 3, "ssim_lambda": 0.2,
    "near_plane": 0.01, "far_plane": 1e10, "antialiased": False, "random_bkgd": False,
    "scales_lr": 5e-3, "opacities_lr": 5e-2, "quats_lr": 1e-3, "sh0_lr": 2.5e-3,
    "shN_lr": 2.5e-3 / 20, "depth_loss": False, "depth_lambda": 1e-2,
    "sky_alpha_lambda": 0.0, "normal_lambda": 0.0, "normal_edge_rel": 0.05,
    "post_processing": None, "pose_opt": False, "app_opt": False,
    "with_ut": False, "with_eval3d": False, "strategy": None,
}


class TrainConfig:
    """The training run's cfg.yml values, with simple_trainer's defaults for missing ones."""

    def __init__(self, values):
        merged = dict(TRAIN_DEFAULTS)
        merged.update(values or {})
        self.__dict__["values"] = merged

    def __getattr__(self, name):
        try:
            return self.__dict__["values"][name]
        except KeyError:
            raise AttributeError(name) from None


def load_train_cfg(result_dir):
    """simple_trainer's cfg.yml (yaml.dump(vars(cfg)): the strategy is a !!python/object
    tag, tuples are !!python/tuple). Read with a safe loader that turns such tags into plain
    dicts (with "__class__") and lists; nothing is imported or constructed."""
    path = os.path.join(result_dir, "cfg.yml")
    if not os.path.isfile(path):
        log(f"warning: {path} not found; using simple_trainer's defaults "
            f"(no depth, normal-prior or sky losses)")
        return TrainConfig({}), None
    import yaml

    class _Loader(yaml.SafeLoader):
        pass

    def _python_tag(loader, suffix, node):
        if isinstance(node, yaml.MappingNode):
            value = loader.construct_mapping(node, deep=True)
            if suffix.startswith(("object/new:", "object/apply:")) and isinstance(value.get("state"), dict):
                value = dict(value["state"])
            if suffix.startswith("object"):
                value = dict(value)
                value["__class__"] = suffix.split(":", 1)[-1]
            return value
        if isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node, deep=True)
        return loader.construct_scalar(node)

    _Loader.add_multi_constructor("tag:yaml.org,2002:python/", _python_tag)
    with open(path, encoding="utf-8") as f:
        values = yaml.load(f, Loader=_Loader) or {}  # nosec B506 - safe loader subclass
    return TrainConfig(values), path


def find_checkpoints(ckpt_dir):
    """The newest step's ckpt_<step>_rank<k>.pt files (one per GPU of the training run)."""
    found = {}
    if os.path.isdir(ckpt_dir):
        for name in os.listdir(ckpt_dir):
            m = CKPT_RE.match(name)
            if m:
                found.setdefault(int(m.group(1)), []).append((int(m.group(2)), os.path.join(ckpt_dir, name)))
    if not found:
        raise FileNotFoundError(f"no ckpt_<step>_rank<k>.pt in {ckpt_dir}")
    step = max(found)
    return step, [p for _, p in sorted(found[step])]


def load_checkpoints(paths):
    """Rank 0's checkpoint (for its extra entries) and the splats of all ranks, concatenated
    as simple_trainer's evaluation and gsplat_pt_to_ply.py do."""
    ckpts = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
    keys = list(ckpts[0]["splats"].keys())
    splats = {k: torch.cat([c["splats"][k] for c in ckpts], 0).float().contiguous() for k in keys}
    return ckpts[0], splats


def _import_gsplat_datasets():
    """The trainer's own Parser and Dataset (gsplat examples/datasets, patched by
    patch_gsplat.py for masks, sky masks and normal priors), so the cameras, the world
    normalization and the per-image data are exactly those of training.

    The package is called "datasets", like Hugging Face's. It is imported here, before
    diffusers, then moved out of sys.modules, so a later "import datasets" gets the real one."""
    examples = os.path.abspath(GSPLAT_EXAMPLES_DIR)
    if not os.path.isdir(os.path.join(examples, "datasets")):
        raise RuntimeError(f"gsplat examples not found in {examples} (set GSPLAT_EXAMPLES_DIR)")
    clash = sys.modules.get("datasets")
    if clash is not None and not os.path.normcase(str(getattr(clash, "__file__", ""))).startswith(
            os.path.normcase(examples)):
        raise RuntimeError("another 'datasets' package was imported before gsplat's examples")
    sys.path.insert(0, examples)
    try:
        from datasets.colmap import Dataset, Parser
        from datasets.normalize import similarity_from_cameras
    finally:
        sys.path.remove(examples)
    origin = os.path.normcase(os.path.abspath(sys.modules["datasets.colmap"].__file__))
    if not origin.startswith(os.path.normcase(examples) + os.sep):
        raise RuntimeError(f"datasets.colmap resolved to {origin}, not gsplat's examples")
    for name in [m for m in sys.modules if m == "datasets" or m.startswith("datasets.")]:
        sys.modules["_gsplat_examples_" + name] = sys.modules.pop(name)
    return Parser, Dataset, similarity_from_cameras


class Renderer:
    """gsplat rasterization of a splat dict, as simple_trainer.rasterize_splats renders it
    (pinhole camera, no post-processing; packed=False, which the strategies accept)."""

    def __init__(self, cfg, rasterize_fn=None):
        if rasterize_fn is None:
            from gsplat.rendering import rasterization as rasterize_fn
        self.rasterize_fn = rasterize_fn
        self.near = float(cfg.near_plane)
        self.far = float(cfg.far_plane)
        self.rasterize_mode = "antialiased" if cfg.antialiased else "classic"

    def __call__(self, splats, c2w, K, width, height, render_mode="RGB", sh_degree=None,
                 colors=None, absgrad=False):
        """c2w [C, 4, 4], K [C, 3, 3]. colors: per-Gaussian [N, D] values to render instead
        of the SH colours. Returns (renders [C, H, W, D], alphas [C, H, W, 1], info)."""
        if colors is None:
            colors = torch.cat([splats["sh0"], splats["shN"]], 1)
        else:
            sh_degree = None
        return self.rasterize_fn(
            means=splats["means"], quats=splats["quats"], scales=torch.exp(splats["scales"]),
            opacities=torch.sigmoid(splats["opacities"]), colors=colors,
            viewmats=torch.linalg.inv(c2w), Ks=K, width=int(width), height=int(height),
            near_plane=self.near, far_plane=self.far, sh_degree=sh_degree, packed=False,
            absgrad=absgrad, rasterize_mode=self.rasterize_mode, render_mode=render_mode)


def sh_degree_of(splats, cfg_degree):
    deg = int(round(math.sqrt(splats["shN"].shape[1] + 1))) - 1
    return max(0, min(int(cfg_degree), deg))


def certainty_maps(render, splats, c2w, K, width, height, sh_degree, means_scale,
                   exponents=CERTAINTY_EXPONENTS):
    """FreeFix's certainty of a view. The render's colour is back-propagated with unit
    weights; each Gaussian's squared gradients (means, quats, scales) form H, and
    exp(-c * H), rendered like a colour and multiplied by the opacity, gives one map per c
    (soft-thresholded at 0.5). 1 = the splat is reliable there; empty pixels get ~0.

    Two normalizations FreeFix doesn't need (it trains in a fixed normalized frame at one
    resolution) keep the fixed exponents meaningful here: the means gradients are scaled
    to the normalized frame (means_scale; 1 for normalized runs, PRESERVE_SCENE_SCALE runs
    are metric) and H is scaled to a 1 MP render (H grows with the pixel count squared).

    Returns the render (rgb [H, W, 3], depth [H, W], alpha [H, W]) and the maps, loosest
    first."""
    for p in splats.values():
        p.grad = None
    out, alphas, _ = render(splats, c2w, K, width, height, "RGB+ED", sh_degree=sh_degree)
    rgb = out[..., :3]
    rgb.backward(torch.ones_like(rgb))
    norm = (CERTAINTY_REF_PIXELS / float(width * height)) ** 2
    with torch.no_grad():
        grads = []
        for name, scale in (("means", means_scale), ("quats", 1.0), ("scales", 1.0)):
            g = splats[name].grad
            grads.append(torch.zeros_like(splats[name]) if g is None else g * scale)
        hess = torch.cat([g.square() for g in grads], -1) * norm  # [N, 10]
    for p in splats.values():
        p.grad = None
    with torch.no_grad():
        feats = torch.stack([torch.exp(-c * hess).mean(-1) for c in exponents], -1)  # [N, 3]
        del hess, grads
        cert, _, _ = render(splats, c2w, K, width, height, "RGB", colors=feats)
        alpha = alphas[0, ..., 0].detach()
        maps = [torch.sigmoid(10.0 * ((alpha * cert[0, ..., j]).clamp(0, 1) - 0.5))
                for j in range(len(exponents))]
        return out[0, ..., :3].detach(), out[0, ..., 3].detach(), alpha, maps


# ---------------------------------------------------------------------------------------
# Camera geometry (OpenCV camera frame: x right, y down, z forward; c2w is 4x4)
# ---------------------------------------------------------------------------------------

def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def world_up(c2ws):
    """Mean camera up (-y) direction of the cameras."""
    return _unit(-np.asarray(c2ws)[:, :3, 1].mean(0))


def axis_angle_matrix(axis, angle):
    a = _unit(np.asarray(axis, np.float64))
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def rotation_between(a, b):
    """The smallest rotation taking direction a to direction b."""
    a, b = _unit(np.asarray(a, np.float64)), _unit(np.asarray(b, np.float64))
    axis = np.cross(a, b)
    s, c = float(np.linalg.norm(axis)), float(np.clip(a @ b, -1.0, 1.0))
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        ortho = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
        return axis_angle_matrix(ortho, math.pi)
    return axis_angle_matrix(axis, math.atan2(s, c))


def orbit_c2w(c2w, pivot, up, angle):
    """Turn the camera (position and orientation) about the up axis through pivot."""
    rot = axis_angle_matrix(up, angle)
    out = np.array(c2w, np.float64, copy=True)
    out[:3, :3] = rot @ out[:3, :3]
    out[:3, 3] = pivot + rot @ (out[:3, 3] - pivot)
    return out


def scaled_camera(K, width, height, max_side, multiple=1):
    """Intrinsics and size for rendering at most max_side pixels on the long side, with
    both sides multiples of `multiple` (16 for FLUX.2)."""
    s = min(1.0, float(max_side) / max(width, height))
    w = max(multiple, int(round(width * s / multiple)) * multiple)
    h = max(multiple, int(round(height * s / multiple)) * multiple)
    K2 = np.array(K, np.float64, copy=True)
    K2[0, :] *= w / width
    K2[1, :] *= h / height
    return K2, w, h


def capture_axis(centres):
    """Mean, principal direction and length (along it) of the camera positions."""
    centres = np.asarray(centres, np.float64)
    mean = centres.mean(0)
    if len(centres) < 2:
        return mean, np.array([1.0, 0.0, 0.0]), 0.0
    _, _, vt = np.linalg.svd(centres - mean, full_matrices=False)
    proj = (centres - mean) @ vt[0]
    return mean, vt[0], float(proj.max() - proj.min())


def farthest_point_order(points, n):
    """Indices of up to n points, spread out (farthest-point sampling from the most central)."""
    points = np.asarray(points, np.float64)
    if len(points) == 0 or n <= 0:
        return []
    first = int(np.argmin(np.linalg.norm(points - points.mean(0), axis=1)))
    chosen, dist = [first], np.linalg.norm(points - points[first], axis=1)
    while len(chosen) < min(n, len(points)):
        i = int(np.argmax(dist))
        if dist[i] <= 1e-9:
            break
        chosen.append(i)
        dist = np.minimum(dist, np.linalg.norm(points - points[i], axis=1))
    return chosen


def gap_limit(e0, frac):
    """Largest empty fraction a view may have: frac of what the seed view shows (its own
    empty part e0 is usually sky), between frac and 0.95."""
    return min(0.95, max(frac, e0 + frac * (1.0 - e0)))


@torch.no_grad()
def push_pull_fill(image, weight):
    """Fill pixels of image [H, W, 3] where weight [H, W] is 0 from their surroundings:
    weighted averages down an image pyramid (zero padding for odd sizes carries no
    weight), then blended back up where the finer level has no weight."""
    x = (image * weight[..., None]).permute(2, 0, 1)[None]
    w = weight[None, None].clone()
    levels = []
    while min(x.shape[-2:]) > 1:
        levels.append((x, w))
        h, wd = x.shape[-2:]
        x = F.avg_pool2d(F.pad(x, (0, wd % 2, 0, h % 2)), 2)
        w = F.avg_pool2d(F.pad(w, (0, wd % 2, 0, h % 2)), 2)
    est = x / w.clamp_min(1e-8)
    for xf, wf in reversed(levels):
        up = F.interpolate(est, size=xf.shape[-2:], mode="bilinear", align_corners=False)
        a = wf.clamp(0.0, 1.0)
        est = (xf / wf.clamp_min(1e-8)) * a + up * (1.0 - a)
    return est[0].permute(1, 2, 0)


@torch.no_grad()
def fill_empty(rgb, alpha):
    """The render (premultiplied, over black) with its transparent part filled from the
    surrounding colours: FLUX.2's starting image. FreeFix starts from black, which biases
    the repainted part dark."""
    a = alpha.clamp(0.0, 1.0)
    colour = (rgb / a.clamp_min(1e-4)[..., None]).clamp(0.0, 1.0)
    return (rgb + (1.0 - a)[..., None] * push_pull_fill(colour, a)).clamp(0.0, 1.0)


_DEPTH_TO_NORMAL = []


def depth_to_normal_cam(depths, Ks):
    """Camera-frame normals of depth maps [B, H, W, 1] -> [B, H, W, 3] (facing the camera,
    zero on the border): gsplat.utils.depth_to_normal with an identity pose, which the
    trainer's normal-prior loss uses. A copy of its formula when gsplat isn't installed."""
    if not _DEPTH_TO_NORMAL:
        try:
            from gsplat.utils import depth_to_normal as fn
        except ImportError:
            fn = None
        _DEPTH_TO_NORMAL.append(fn)
    fn = _DEPTH_TO_NORMAL[0]
    if fn is not None:
        eye = torch.eye(4, device=depths.device, dtype=depths.dtype).expand(depths.shape[0], 4, 4)
        return fn(depths, eye, Ks)
    b, h, w, _ = depths.shape
    y, x = torch.meshgrid(torch.arange(h, device=depths.device, dtype=depths.dtype),
                          torch.arange(w, device=depths.device, dtype=depths.dtype), indexing="ij")
    fx, fy = Ks[:, 0, 0, None, None], Ks[:, 1, 1, None, None]
    cx, cy = Ks[:, 0, 2, None, None], Ks[:, 1, 2, None, None]
    dirs = torch.stack([(x - cx + 0.5) / fx, (y - cy + 0.5) / fy,
                        torch.ones(b, h, w, device=depths.device, dtype=depths.dtype)], -1)
    pts = dirs * depths
    dx = pts[:, 2:, 1:-1] - pts[:, :-2, 1:-1]
    dy = pts[:, 1:-1, 2:] - pts[:, 1:-1, :-2]
    return F.pad(F.normalize(torch.cross(dx, dy, dim=-1), dim=-1), (0, 0, 1, 1, 1, 1))


@torch.no_grad()
def depth_smooth_mask(d, rel):
    """Pixels of depth maps [B, H, W] away from depth edges, as the trainer's normal loss."""
    gx, gy = torch.zeros_like(d), torch.zeros_like(d)
    gx[:, :, 1:-1] = (d[:, :, 2:] - d[:, :, :-2]).abs()
    gy[:, 1:-1, :] = (d[:, 2:, :] - d[:, :-2, :]).abs()
    return torch.maximum(gx, gy) < rel * d.clamp_min(1e-6)


def disparity_l1(pred, gt, scene_scale):
    """gsplat.losses.depth_l1_loss (L1 of inverse depths, times the scene scale), with the
    division kept off zero depths so their gradients stay finite."""
    disp = torch.where(pred > 0, 1.0 / pred.clamp_min(1e-10), torch.zeros_like(pred))
    disp_gt = torch.where(gt > 0, 1.0 / gt.clamp_min(1e-10), torch.zeros_like(gt))
    return (disp - disp_gt).abs().mean() * scene_scale


def torch_ssim_loss(img1, img2, window_size=11):
    """1 - SSIM of [B, C, H, W] images (Gaussian window, sigma 1.5), for when gsplat's
    ssim_loss (fused_ssim) isn't available."""
    c = img1.shape[1]
    g = torch.arange(window_size, device=img1.device, dtype=img1.dtype) - window_size // 2
    g = torch.exp(-(g ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    win = (g[:, None] @ g[None, :]).expand(c, 1, window_size, window_size).contiguous()
    pad = window_size // 2

    def blur(x):
        return F.conv2d(x, win, padding=pad, groups=c)

    mu1, mu2 = blur(img1), blur(img2)
    s11 = blur(img1 * img1) - mu1 ** 2
    s22 = blur(img2 * img2) - mu2 ** 2
    s12 = blur(img1 * img2) - mu1 * mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2))
    return 1.0 - ssim.mean()


def get_ssim_loss():
    try:
        from gsplat.losses import ssim_loss
        return ssim_loss
    except ImportError:
        return torch_ssim_loss


def normal_cosine_loss(depths, Ks, alphas, prior, weight, valid, edge_rel):
    """The trainer's normal-prior loss (patch_gsplat.py patch 6): weighted mean of 1 - cos
    between the normals of the rendered depth and the prior, on pixels with a weight,
    alpha > 0.5, rendered depth and no depth edge. None if no pixel qualifies."""
    n_render = depth_to_normal_cam(depths, Ks)
    d = depths[..., 0]
    ok = valid & (weight > 0) & (alphas[..., 0] > 0.5) & depth_smooth_mask(d, edge_rel) & \
        (d > 0) & (n_render.norm(dim=-1) > 0.5)
    if not ok.any():
        return None
    cos = (n_render * prior).sum(-1)
    w = weight[ok]
    return ((1.0 - cos[ok]) * w).sum() / w.sum().clamp_min(1e-6)


class MoGeGeometry:
    """MoGe-2 (Microsoft, MIT) depth and normals of a repainted view, with the render's
    field of view. Depth is up to scale until fitted to the splat (lift_view)."""

    def __init__(self, device, offload=False):
        from moge.model.v2 import MoGeModel
        model_id, revision = MOGE_MODEL_ID, MOGE_MODEL_REVISION
        if PRE_PROCESSING_DIR not in sys.path:
            sys.path.append(PRE_PROCESSING_DIR)
        try:
            import mono_normals
            model_id, revision = mono_normals.MODEL_ID, mono_normals.MODEL_REVISION
        except ImportError:
            pass
        self.name = f"MoGe-2 ({model_id}@{revision[:7]})"
        self.device = torch.device(device)
        self.offload = bool(offload)
        self.model = MoGeModel.from_pretrained(model_id, revision=revision).eval()
        if not self.offload:
            self.model.to(self.device)

    @torch.no_grad()
    def __call__(self, rgb, fov_x):
        """rgb: uint8 [H, W, 3]; fov_x in degrees. -> depth [H, W], camera-frame normals
        [H, W, 3] facing the camera, valid [H, W] (False on sky and where MoGe-2 sees no
        surface)."""
        if self.offload:
            self.model.to(self.device)
        try:
            x = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device).permute(2, 0, 1).float() / 255.0
            out = self.model.infer(x, fov_x=float(fov_x), apply_mask=False,
                                   use_fp16=self.device.type == "cuda")
            # .clone() outside inference mode: inference tensors can't be used in autograd
            depth = out["depth"].float().clone()
            normal = F.normalize(out["normal"].float(), dim=-1).clone()
            valid = out["mask"].bool().clone() if "mask" in out else torch.ones_like(depth, dtype=torch.bool)
            valid &= torch.isfinite(depth) & (depth > 0) & torch.isfinite(normal).all(-1)
            return depth, normal, valid
        finally:
            if self.offload:
                self.model.to("cpu")
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------
# Images (PNG lossless, JPEG quality 100)
# ---------------------------------------------------------------------------------------

def _lanczos():
    from PIL import Image
    return getattr(Image, "Resampling", Image).LANCZOS


def to_uint8(img):
    return (img.detach().clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()


def save_png(path, img):
    from PIL import Image
    Image.fromarray(np.ascontiguousarray(img)).save(path, format="PNG", compress_level=6)


def save_jpeg(path, img):
    from PIL import Image
    Image.fromarray(np.ascontiguousarray(img)).save(path, format="JPEG", quality=100, subsampling=0)


def need_overlay(img, mask, strength=0.55):
    """The render with the uncertain part (what FLUX.2 repaints) tinted magenta."""
    m = mask.detach().float().cpu().numpy()[..., None] * strength
    out = img.astype(np.float32) * (1.0 - m) + np.array([255.0, 0.0, 255.0], np.float32) * m
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def compare_image(panels, height=384):
    from PIL import Image
    out = []
    for p in panels:
        im = Image.fromarray(np.ascontiguousarray(p))
        out.append(np.asarray(im.resize((max(1, round(im.width * height / im.height)), height), _lanczos())))
    return np.concatenate(out, 1)


def contact_sheet(items, width=1024):
    """Compare images of the refined views, one per row, labelled with the view id."""
    from PIL import Image, ImageDraw
    rows = []
    for label, img in items:
        im = Image.fromarray(np.ascontiguousarray(img))
        im = im.resize((width, max(1, round(im.height * width / im.width))), _lanczos())
        draw = ImageDraw.Draw(im)
        draw.rectangle([0, 0, 10 + 6 * len(label), 15], fill=(0, 0, 0))
        draw.text((4, 2), label, fill=(255, 255, 255))
        rows.append(np.asarray(im))
        rows.append(np.full((6, width, 3), 255, np.uint8))
    return np.concatenate(rows[:-1], 0)


# ---------------------------------------------------------------------------------------
# Lifting the repainted view into Gaussians
# ---------------------------------------------------------------------------------------

@torch.no_grad()
def lift_view(gen, m_depth, m_normal, m_valid, r_depth, alpha, strict, need, K, c2w, subject,
              lift=True, stride=3, flatten=0.2, opacity=0.7, max_fit_error=0.15,
              max_points=200_000, n_sh=16, seed=0):
    """Fit MoGe-2's depth to the splat and turn the empty part of the view into Gaussians.

    gen: repainted view, float [H, W, 3] in [0, 1]; m_*: MoGe-2's depth, normals, valid.
    r_depth, alpha, strict, need: the render's depth, opacity, strictest certainty map and
    uncertain mask. K, c2w: numpy camera. subject: the seed view's subject distance.

    The scale is the median depth ratio on pixels the splat renders reliably (opaque and
    certain; else all opaque ones). Pixels with alpha < 0.3 that MoGe-2 sees within
    0.1-10x the subject distance become flat Gaussians, every `stride` pixels, sized to
    overlap their neighbours and turned to MoGe-2's normal.

    Returns (stats, colour mask, geometry mask or None, fitted depth or None, new
    Gaussians or None)."""
    dev = m_depth.device
    stats = {"lifted": 0, "fit_scale": None, "fit_error": None}
    fit = m_valid & (r_depth > 0) & (alpha > 0.95) & (strict > 0.5)
    if int(fit.sum()) < 500:
        fit = m_valid & (r_depth > 0) & (alpha > 0.95)
    stats["fit_pixels"] = int(fit.sum())
    if stats["fit_pixels"] < 200:
        stats["geometry"] = "too few opaque pixels to fit MoGe-2's depth"
        return stats, alpha > 0.5, None, None, None
    r = torch.log(r_depth[fit]) - torch.log(m_depth[fit])
    log_s = r.median()
    inliers = (r - log_s).abs() < 0.1
    if int(inliers.sum()) >= 100:
        log_s = r[inliers].median()
    s = float(torch.exp(log_s))
    err = float(((m_depth[fit] * s - r_depth[fit]).abs() / r_depth[fit]).median())
    stats.update(fit_scale=round(s, 6), fit_error=round(err, 4))
    if not math.isfinite(err) or err > max_fit_error:
        stats["geometry"] = f"MoGe-2's depth doesn't match the splat (median error {err:.1%})"
        return stats, alpha > 0.5, None, None, None
    depth = m_depth * s
    in_range = m_valid & (depth > 0.1 * subject) & (depth < 10.0 * subject)
    color_mask = (alpha > 0.5) | in_range
    geo_mask = need & in_range
    stats["geometry"] = "ok"
    if not lift:
        return stats, color_mask, geo_mask, depth, None
    h, w = depth.shape
    v, u = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    grid = (v % stride == stride // 2) & (u % stride == stride // 2)
    idx = (in_range & (alpha < 0.3) & grid).nonzero()
    if len(idx) > max_points:
        pick = torch.randperm(len(idx), generator=torch.Generator().manual_seed(seed))[:max_points]
        idx = idx[pick.to(dev)]
    if len(idx) == 0:
        return stats, color_mask, geo_mask, depth, None
    vv, uu = idx[:, 0], idx[:, 1]
    z = depth[vv, uu]
    Kt = torch.as_tensor(np.asarray(K), dtype=torch.float32, device=dev)
    T = torch.as_tensor(np.asarray(c2w), dtype=torch.float32, device=dev)
    fx, fy, cx, cy = Kt[0, 0], Kt[1, 1], Kt[0, 2], Kt[1, 2]
    # pixel centres at +0.5, as gsplat's depth_to_points
    pts = torch.stack([(uu.float() + 0.5 - cx) / fx * z, (vv.float() + 0.5 - cy) / fy * z, z], -1)
    means = pts @ T[:3, :3].T + T[:3, 3]
    n = F.normalize(m_normal[vv, uu] @ T[:3, :3].T, dim=-1)
    # wxyz quaternion turning the Gaussian's flat (local z) axis to the normal
    quats = torch.stack([1.0 + n[:, 2], -n[:, 1], n[:, 0], torch.zeros_like(z)], -1)
    quats[quats[:, 0] < 1e-4] = torch.tensor([0.0, 1.0, 0.0, 0.0], device=dev)
    quats = F.normalize(quats, dim=-1)
    sigma = stride * z / (math.sqrt(2.0) * 0.5 * (fx + fy))
    scales = torch.log(torch.stack([sigma, sigma, flatten * sigma], -1).clamp_min(1e-12))
    rgb = gen[vv, uu].clamp(0.0, 1.0)
    new = {"means": means, "quats": quats, "scales": scales,
           "opacities": torch.full_like(z, math.log(opacity / (1.0 - opacity))),
           "sh0": ((rgb - 0.5) / SH_C0)[:, None, :],
           "shN": torch.zeros(len(z), n_sh - 1, 3, device=dev)}
    stats["lifted"] = int(len(z))
    return stats, color_mask, geo_mask, depth, new


@torch.no_grad()
def append_gaussians(splats, optimizers, strategy_state, new):
    """Append Gaussians to the parameters, their Adam state (zero moments, as gsplat's
    densification does) and the strategy's per-Gaussian running state (grad2d, count,
    radii; MCMC's binomial table isn't per Gaussian)."""
    n_new = len(new["means"])
    for name in list(splats.keys()):
        p = splats[name]
        q = torch.nn.Parameter(torch.cat([p.detach(), new[name].to(p.device, p.dtype)]),
                               requires_grad=p.requires_grad)
        splats[name] = q
        opt = optimizers.get(name)
        if opt is None:
            continue
        for group in opt.param_groups:
            st = opt.state.pop(p, None)
            group["params"] = [q]
            if st:
                for k, v in list(st.items()):
                    if k != "step" and torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == p.shape[0]:
                        st[k] = torch.cat([v, v.new_zeros((n_new, *v.shape[1:]))])
                opt.state[q] = st
    for k in ("grad2d", "count", "radii"):
        v = (strategy_state or {}).get(k)
        if torch.is_tensor(v):
            strategy_state[k] = torch.cat([v, v.new_zeros((n_new, *v.shape[1:]))])


def splats_finite(splats):
    return all(bool(torch.isfinite(v).all()) for v in splats.values())


class _NoPointsForMissing(dict):
    """Parser.point_indices that gives images without SfM observations an empty list:
    with depth_loss the trainer's Dataset raises KeyError for them (the pipeline adds
    projected observations before training, add_projected_observations_for_gsplat)."""

    def __missing__(self, key):
        return np.zeros(0, np.int32)


def _json_default(o):
    if isinstance(o, (np.ndarray, torch.Tensor)):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


class GenView:
    """A repainted view used as a training view: image [1, H, W, 3], colour mask, and the
    fitted MoGe-2 depth / camera-frame normals where the splat was uncertain. Its colour
    affine (FreeFix: render @ M + b, here b times alpha so empty pixels stay empty) absorbs
    FLUX.2's colour shifts instead of recolouring the splat."""

    def __init__(self, vid, c2w, K, width, height, image, color_mask, geo_mask=None,
                 depth=None, normal=None):
        self.id, self.c2w, self.K, self.width, self.height = vid, c2w, K, width, height
        self.image, self.color_mask, self.geo_mask = image, color_mask, geo_mask
        self.depth, self.normal = depth, normal
        eye = torch.zeros(3, 4, device=image.device)
        eye[:, :3] = torch.eye(3, device=image.device)
        self.affine = torch.nn.Parameter(eye)
        self.optimizer = torch.optim.Adam([self.affine], lr=1e-2)


def build_strategy(cfg, kind, total_steps, n_gaussians):
    """The training run's densification strategy (cfg.yml values), re-timed for
    refinement: refine every 200 steps from step 100 to 85% of the planned steps, no
    opacity resets (default strategy), no position noise (MCMC)."""
    from gsplat.strategy import DefaultStrategy, MCMCStrategy
    values = dict(cfg.strategy) if isinstance(cfg.strategy, dict) else {}
    trained_mcmc = "MCMC" in str(values.pop("__class__", ""))
    if kind == "auto":
        kind = "mcmc" if trained_mcmc else "default"
    cls = MCMCStrategy if kind == "mcmc" else DefaultStrategy
    names = {f.name for f in dataclasses.fields(cls)}
    kwargs = {k: v for k, v in values.items() if k in names} if trained_mcmc == (kind == "mcmc") else {}
    strategy = cls(**kwargs)
    strategy.verbose = False
    strategy.refine_start_iter = 100
    strategy.refine_every = 200
    strategy.refine_stop_iter = max(1, int(0.85 * total_steps))
    if kind == "mcmc":
        strategy.cap_max = max(int(strategy.cap_max), int(n_gaussians))
        if hasattr(strategy, "noise_injection_stop_iter"):
            strategy.noise_injection_stop_iter = 0
        else:
            strategy.noise_lr = 0.0
    else:
        strategy.reset_every = 10 ** 9
        strategy.pause_refine_after_reset = 0
        strategy.refine_scale2d_stop_iter = 0
    return kind, strategy


# ---------------------------------------------------------------------------------------
# The refinement run
# ---------------------------------------------------------------------------------------

class GenerativeRefiner:
    def __init__(self, args, rasterize_fn=None, repainter_factory=None, geometry_factory=None):
        self.args = args
        self.t0 = time.time()
        self.rasterize_fn = rasterize_fn
        self.repainter_factory = repainter_factory
        self.geometry_factory = geometry_factory
        self.out_dir = args.out_dir or os.path.join(args.result_dir, "generative_refine")
        self.views_dir = os.path.join(self.out_dir, "views")
        self.report = {"status": "started", "settings": dict(vars(args)), "views": []}
        self.rng = np.random.default_rng(args.seed)
        self.plan = []
        self.strategy = self.strategy_state = self.strategy_kind = None
        self.absgrad = False
        self.frozen = None
        self.prev_views = []
        self.compares = []
        self.n_refined = 0
        self.step = 0

    def run(self):
        os.makedirs(self.views_dir, exist_ok=True)
        try:
            self._run()
            return 0
        except Skip as e:
            self.report.update(status="skipped", reason=str(e))
            log(f"skipped: {e}")
            return 0
        except Exception as e:  # noqa: BLE001 - reported; the caller keeps the trained splat
            self.report.update(status="failed", reason=f"{type(e).__name__}: {e}")
            log(f"failed, the trained checkpoints are unchanged: {type(e).__name__}: {e}\n"
                f"{traceback.format_exc()}")
            return 1
        finally:
            self.report["elapsed_s"] = round(time.time() - self.t0, 1)
            self.write_json("report.json", self.report)

    def _run(self):
        self.setup()
        self.plan = self.make_plan()
        if not self.plan:
            raise Skip("no novel view passed the checks (see plan.json)")
        if self.args.dry_run:
            self.report["status"] = "dry-run"
            log(f"dry run: {len(self.plan)} views planned, see {self.out_dir}/plan.json")
            return
        self.setup_training()
        self.load_models()
        self.run_views()
        self.finish()

    def write_json(self, name, data):
        with open(os.path.join(self.out_dir, name), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=_json_default)

    # -- set-up ----------------------------------------------------------------------

    def setup(self):
        a = self.args
        torch.manual_seed(a.seed)
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif a.allow_cpu:
            self.device = torch.device("cpu")
        else:
            raise RuntimeError("no CUDA device")
        cfg, cfg_path = load_train_cfg(a.result_dir)
        self.cfg = cfg
        if str(cfg.camera_model) != "pinhole":
            raise Skip(f"camera model {cfg.camera_model!r}: only pinhole training is supported")
        if cfg.with_ut or cfg.with_eval3d:
            raise Skip("3DGUT rendering (with_ut / with_eval3d) isn't supported")
        if cfg.app_opt:
            raise Skip("appearance optimisation (app_opt) isn't supported")
        self.ckpt_step, self.ckpt_paths = find_checkpoints(os.path.join(a.result_dir, "ckpts"))
        ckpt0, splats = load_checkpoints(self.ckpt_paths)
        missing = [k for k in SPLAT_KEYS if k not in splats]
        if missing:
            raise Skip(f"the checkpoint has no {', '.join(missing)} (only SH-colour splats are supported)")
        self.ckpt_extras = {k: ckpt0[k] for k in ("scene_id", "pose_adjust", "app_module", "post_processing")
                            if k in ckpt0}
        # The trainer's Parser and Dataset. GSPLAT_NORMALS / GSPLAT_SKY_MASKS (set by the
        # pipeline's Train step) make them return the normal priors and sky masks.
        if float(cfg.normal_lambda) > 0:
            os.environ.setdefault("GSPLAT_NORMALS", "1")
        if float(cfg.sky_alpha_lambda) > 0:
            os.environ.setdefault("GSPLAT_SKY_MASKS", "1")
        Parser, Dataset, similarity_from_cameras = _import_gsplat_datasets()
        kwargs = dict(data_dir=a.data_dir, factor=int(cfg.data_factor),
                      normalize=bool(cfg.normalize_world_space), test_every=int(cfg.test_every))
        if "load_exposure" in inspect.signature(Parser.__init__).parameters:
            kwargs["load_exposure"] = False  # the EXIF exposure prior is only used by PPISP
        self.parser = Parser(**kwargs)
        self.parser.point_indices = _NoPointsForMissing(self.parser.point_indices)
        self.trainset = Dataset(self.parser, split="train", patch_size=None,
                                load_depths=bool(cfg.depth_loss))
        self.train_indices = np.asarray(self.trainset.indices)
        if len(self.train_indices) == 0:
            raise Skip("no training images")
        frame = similarity_from_cameras(np.asarray(self.parser.camtoworlds, np.float64))
        self.means_scale = 1.0 / max(abs(float(np.linalg.det(frame[:3, :3]))) ** (1.0 / 3.0), 1e-12)
        self.scene_scale = float(self.parser.scene_scale) * 1.1 * float(cfg.global_scale)
        # Training views are compared with the photos, unless the trained splat only matches
        # them through a module this step doesn't reproduce (PPISP or bilateral-grid colour
        # correction, per-image pose corrections): then with renders of the trained splat.
        extras = []
        if cfg.post_processing or "post_processing" in ckpt0:
            names = {"ppisp": "PPISP", "bilateral_grid": "bilateral grid"}
            extras.append(f"{names.get(cfg.post_processing, cfg.post_processing or 'post-processing')} "
                          f"colour correction")
        if cfg.pose_opt or "pose_adjust" in ckpt0:
            extras.append("pose optimisation")
        if "app_module" in ckpt0:
            extras.append("appearance module")
        self.anchor = a.anchor if a.anchor != "auto" else ("render" if extras else "gt")
        dev = self.device
        self.splats = torch.nn.ParameterDict(
            {k: torch.nn.Parameter(splats[k].to(dev)) for k in SPLAT_KEYS})
        del splats
        self.n0 = len(self.splats["means"])
        self.render = Renderer(cfg, self.rasterize_fn)
        self.sh_degree = sh_degree_of(self.splats, cfg.sh_degree)
        # the trainer only renders depth (and so has normals) with depth_loss
        self.normal_lambda = float(cfg.normal_lambda) if cfg.depth_loss else 0.0
        self.normal_edge_rel = float(cfg.normal_edge_rel)
        losses = [f"L1/SSIM (ssim_lambda {float(cfg.ssim_lambda):g})"]
        if cfg.depth_loss:
            losses.append(f"SfM depth {float(cfg.depth_lambda):g}")
        if self.normal_lambda > 0:
            losses.append(f"normal prior {self.normal_lambda:g}")
        if float(cfg.sky_alpha_lambda) > 0:
            losses.append(f"transparent sky {float(cfg.sky_alpha_lambda):g}")
        self.report.update(
            checkpoint_in=self.ckpt_paths, step_in=self.ckpt_step, n_gaussians_before=self.n0,
            train_cfg=cfg_path, anchor=self.anchor, anchor_reason=extras, losses=losses,
            n_train_images=int(len(self.train_indices)), means_scale=self.means_scale,
            scene_scale=self.scene_scale, sh_degree=self.sh_degree)
        log(f"checkpoint step {self.ckpt_step} ({len(self.ckpt_paths)} file(s), {self.n0:,} Gaussians, "
            f"SH degree {self.sh_degree}); {len(self.train_indices)} training images on {dev}")
        log("training views are compared with "
            + ("the photos" if self.anchor == "gt" else
               f"renders of the trained splat ({', '.join(extras) or 'requested'})")
            + f"; losses: {', '.join(losses)}")

    # -- planning --------------------------------------------------------------------

    def camera(self, idx):
        """Undistorted intrinsics and size of parser image idx, as the Dataset returns it."""
        cid = self.parser.camera_ids[idx]
        width, height = self.parser.imsize_dict[cid]
        return np.asarray(self.parser.Ks_dict[cid], np.float64), int(width), int(height)

    def tensors(self, c2w, K):
        dev = self.device
        return (torch.as_tensor(np.asarray(c2w), dtype=torch.float32, device=dev)[None],
                torch.as_tensor(np.asarray(K), dtype=torch.float32, device=dev)[None])

    @torch.no_grad()
    def depth_stats(self, idx):
        """Subject distance (median depth of the opaque pixels, None if almost nothing
        renders) and empty fraction of training view idx, at 320 px."""
        K, w, h = scaled_camera(*self.camera(idx), 320)
        c2w, Kt = self.tensors(self.parser.camtoworlds[idx], K)
        out, alphas, _ = self.render(self.splats, c2w, Kt, w, h, "RGB+ED", sh_degree=self.sh_degree)
        alpha, depth = alphas[0, ..., 0], out[0, ..., 3]
        opaque = (alpha > 0.5) & (depth > 0)
        d = float(depth[opaque].median()) if int(opaque.sum()) >= 0.01 * w * h else None
        return d, float((alpha < 0.5).float().mean())

    def gate_stats(self, c2w, seed_idx, d, e0):
        """A candidate view's empty fraction, fraction closer than max_near x the subject
        distance, and uncertain fraction beyond the seed view's own empty part, at 320 px."""
        K, w, h = scaled_camera(*self.camera(seed_idx), 320)
        c2w_t, K_t = self.tensors(c2w, K)
        _, depth, alpha, maps = certainty_maps(self.render, self.splats, c2w_t, K_t, w, h,
                                               self.sh_degree, self.means_scale)
        gap = float((alpha < 0.5).float().mean())
        near = float(((alpha > 0.5) & (depth < self.args.max_near * d)).float().mean())
        return gap, near, float((maps[1] < 0.5).float().mean()) - e0

    def make_path(self, kind, idx, d, e0, up, direction=None, spread=0.0):
        """path_steps poses moving away from training camera idx (subject distance d):
        dolly: back along the view direction, up to dolly_back x d;
        extend: along the capture's main direction past its end, `extend` x its length
            (at most extend_max_step x the view width per step);
        orbit: around the point d ahead, up to orbit_deg, away from the other cameras;
        crane: up by up to crane_up x d, turned to keep that point in view."""
        a = self.args
        c2w0 = np.asarray(self.parser.camtoworlds[idx], np.float64)
        centre, fwd = c2w0[:3, 3], c2w0[:3, 2]
        pivot = centre + fwd * d
        K, width, _ = self.camera(idx)
        n = a.path_steps
        step_len, sign = 0.0, 1.0
        if kind == "extend":
            step_len = min(a.extend * spread / n, a.extend_max_step * d * width / K[0, 0])
        elif kind == "orbit":
            others = np.asarray(self.parser.camtoworlds, np.float64)[self.train_indices][:, :3, 3]

            def novelty(s):
                c = orbit_c2w(c2w0, pivot, up, s * math.radians(a.orbit_deg))[:3, 3]
                return float(np.linalg.norm(others - c, axis=1).min())

            sign = 1.0 if novelty(1.0) >= novelty(-1.0) else -1.0
        poses = []
        for k in range(1, n + 1):
            f = k / n
            c2w = c2w0.copy()
            if kind == "dolly":
                c2w[:3, 3] = centre - fwd * (a.dolly_back * d * f)
            elif kind == "extend":
                c2w[:3, 3] = centre + direction * step_len * k
            elif kind == "orbit":
                c2w = orbit_c2w(c2w0, pivot, up, sign * math.radians(a.orbit_deg) * f)
            elif kind == "crane":
                c2w[:3, 3] = centre + up * (a.crane_up * d * f)
                c2w[:3, :3] = rotation_between(fwd, pivot - c2w[:3, 3]) @ c2w0[:3, :3]
            poses.append(c2w)
        return {"type": kind, "seed": int(idx), "d": float(d), "e0": float(e0), "poses": poses}

    def make_plan(self):
        """Candidate paths from spread-out seed cameras, gated on the trained splat at
        320 px. A path stops at its first view that runs into geometry (near_frac of the
        pixels within max_near x the subject distance) or sees too little of the scene
        (gap_limit with 0.75); views with too little uncertain area are left out. Views
        are ordered by step (every path's first view, then the second, ...)."""
        a, t = self.args, time.time()
        pc = np.asarray(self.parser.camtoworlds, np.float64)
        tr = self.train_indices
        sample = np.unique(np.linspace(0, len(tr) - 1, min(len(tr), 160)).round().astype(int))
        stats = {int(tr[j]): self.depth_stats(int(tr[j])) for j in sample}
        good = [i for i, (d, _) in stats.items() if d is not None]
        if not good:
            raise Skip("the splat renders (almost) nothing at the training views")
        d_med = float(np.median([stats[i][0] for i in good]))
        up = world_up(pc[tr])
        mean, axis, spread = capture_axis(pc[tr][:, :3, 3])
        size = max(spread, d_med)
        feats = np.concatenate([pc[good][:, :3, 3] / size, 0.5 * pc[good][:, :3, 2]], 1)
        seeds = [good[i] for i in farthest_point_order(feats, a.n_seeds)]
        paths = []
        for kind in a.view_types:
            if kind != "extend":
                paths += [self.make_path(kind, i, *stats[i], up) for i in seeds]
            elif spread < 0.5 * d_med:
                log("extend: the cameras barely move (capture shorter than half the subject "
                    "distance), no extend views")
            else:
                proj = (pc[good][:, :3, 3] - mean) @ axis
                for end in (1.0, -1.0):
                    p = end * proj
                    ends = [good[i] for i in np.nonzero(p >= np.quantile(p, 0.9))[0]]
                    picks = farthest_point_order(pc[ends][:, :3, 2], max(1, a.n_seeds // 2))
                    paths += [self.make_path("extend", ends[i], *stats[ends[i]], up, end * axis, spread)
                              for i in picks]
        rejected = {"runs into geometry": 0, "sees too little of the scene": 0, "nothing uncertain": 0}
        accepted = []
        for path in paths:
            ok = []
            for k, c2w in enumerate(path["poses"], 1):
                gap, near, need = self.gate_stats(c2w, path["seed"], path["d"], path["e0"])
                if near > a.near_frac:
                    rejected["runs into geometry"] += 1
                    break
                if gap > gap_limit(path["e0"], 0.75):
                    rejected["sees too little of the scene"] += 1
                    break
                if need < a.min_need:
                    rejected["nothing uncertain"] += 1
                    continue
                ok.append((k, c2w, gap, near, need))
            accepted.append(ok)
        plan = []
        for r in range(a.path_steps):
            for path, ok in zip(paths, accepted):
                if r >= len(ok) or len(plan) >= a.max_views:
                    continue
                k, c2w, gap, near, need = ok[r]
                idx = path["seed"]
                Kg, wg, hg = scaled_camera(*self.camera(idx), a.max_side, 16)
                name = self.parser.image_names[idx]
                stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.splitext(os.path.basename(name))[0])[:40]
                plan.append({"id": f"{len(plan):02d}_{path['type']}{k}_{stem}", "type": path["type"],
                             "step": k, "seed": idx, "seed_name": name, "d": path["d"], "e0": path["e0"],
                             "c2w": c2w.tolist(), "K": Kg.tolist(), "width": wg, "height": hg,
                             "plan_gap": round(gap, 4), "plan_near": round(near, 4),
                             "plan_need": round(need, 4)})
        n_candidates = sum(len(p["poses"]) for p in paths)
        self.write_json("plan.json", {
            "views": plan, "paths": len(paths), "candidates": n_candidates, "rejected": rejected,
            "seeds": [self.parser.image_names[i] for i in seeds], "subject_distance_median": d_med,
            "capture_length": spread, "up": up.tolist()})
        self.report.update(n_planned=len(plan), n_candidates=n_candidates, rejected=rejected)
        why = ", ".join(f"{v} {k}" for k, v in rejected.items() if v)
        log(f"planned {len(plan)} views from {len(paths)} paths ({n_candidates} candidates"
            + (f"; left out: {why}" if why else "") + f") in {time.time() - t:.0f} s")
        return plan

    # -- refinement set-up -----------------------------------------------------------

    def setup_training(self):
        """Adam per parameter (fresh state; the checkpoint has none) with the trainer's
        learning rates, except the means: FreeFix's 1e-4 x scene scale, decayed 100x over
        each view. The training run's densification strategy, re-timed. The data loader
        (training split only: the validation images stay unseen for GSplat-Metrics) is
        started before the models load, so its workers fork a small process."""
        a, cfg, dev = self.args, self.cfg, self.device
        lrs = {"means": 1e-4 * self.scene_scale, "scales": float(cfg.scales_lr),
               "quats": float(cfg.quats_lr), "opacities": float(cfg.opacities_lr),
               "sh0": float(cfg.sh0_lr), "shN": float(cfg.shN_lr)}
        self.means_lr = lrs["means"]
        self.optimizers = {k: torch.optim.Adam([{"params": [self.splats[k]], "lr": lrs[k], "name": k}],
                                               eps=1e-15, fused=dev.type == "cuda")
                           for k in SPLAT_KEYS}
        total = a.first_refine_steps + max(0, len(self.plan) - 1) * a.refine_steps
        self.growth_cap = int(self.n0 * (1.0 + a.max_growth))
        if a.no_densify:
            log("densification off (--no-densify)")
        else:
            kind, strategy = build_strategy(cfg, a.strategy, total, self.n0)
            strategy.check_sanity(self.splats, self.optimizers)
            self.strategy_state = (strategy.initialize_state() if kind == "mcmc"
                                   else strategy.initialize_state(scene_scale=self.scene_scale))
            self.strategy, self.strategy_kind = strategy, kind
            self.absgrad = kind == "default" and bool(getattr(strategy, "absgrad", False))
            if strategy.refine_stop_iter <= strategy.refine_start_iter + strategy.refine_every:
                log(f"densification: none ({total} refinement steps are too few for a "
                    f"{strategy.refine_every}-step interval); {kind} strategy state kept")
            else:
                log(f"densification: {kind} strategy with the training run's settings, every "
                    f"{strategy.refine_every} steps from step {strategy.refine_start_iter} to "
                    f"{strategy.refine_stop_iter}, until {self.growth_cap:,} Gaussians"
                    + (f" (MCMC cap {strategy.cap_max:,}, no position noise)" if kind == "mcmc"
                       else " (no opacity resets)"))
        if self.anchor == "render":
            self.frozen = {k: v.detach().clone() for k, v in self.splats.items()}
        self.ssim_loss = get_ssim_loss()
        self.loader = torch.utils.data.DataLoader(
            self.trainset, batch_size=1, shuffle=True, num_workers=a.workers,
            persistent_workers=a.workers > 0, pin_memory=dev.type == "cuda")
        self.train_iter = iter(self.loader)

    def next_train_batch(self):
        try:
            return next(self.train_iter)
        except StopIteration:
            self.train_iter = iter(self.loader)
            return next(self.train_iter)

    def load_models(self):
        """FLUX.2 [klein] (prompt encoded once, text encoder freed) and MoGe-2. On GPUs
        under 30 GB they wait on the CPU while the splat trains (--offload auto)."""
        a, dev = self.args, self.device
        prompt = resolve_prompt(a.prompt)
        if a.offload == "auto":
            offload = dev.type == "cuda" and \
                torch.cuda.get_device_properties(dev).total_memory < 30 * 1024 ** 3
        else:
            offload = a.offload == "on" and dev.type == "cuda"
        self.report.update(prompt=prompt, offload=offload, model=f"{a.model_id}@{a.model_revision}")
        log(f"prompt{' (generic; the reference photos carry the look)' if prompt == DEFAULT_PROMPT else ''}: "
            f"{prompt!r}")
        if self.repainter_factory is not None:
            self.repainter = self.repainter_factory(prompt=prompt, device=dev, model_id=a.model_id,
                                                    revision=a.model_revision, offload=offload)
        else:
            self.repainter = FluxRepainter.load(prompt, device=dev, model_id=a.model_id,
                                                revision=a.model_revision, offload=offload, log=log)
        if self.geometry_factory is not None:
            self.geometry = self.geometry_factory(device=dev, offload=offload)
        else:
            self.geometry = MoGeGeometry(dev, offload)
        self.report["geometry_model"] = getattr(self.geometry, "name", type(self.geometry).__name__)
        log(f"geometry: {self.report['geometry_model']}")
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # -- losses ----------------------------------------------------------------------

    def train_view_loss(self, batch):
        """The trainer's loss on a training view (simple_trainer + patch_gsplat.py): L1/SSIM
        without the masked pixels, transparent sky, normal prior on the rendered depth and
        the SfM-point depth loss, with the training run's weights. With render anchors the
        target is the trained splat over the same random background, on the pixels it
        renders opaque (its holes stay free to be filled)."""
        cfg, dev = self.cfg, self.device
        c2w, K = batch["camtoworld"].to(dev), batch["K"].to(dev)
        pixels = batch["image"].to(dev) / 255.0
        height, width = pixels.shape[1:3]
        masks = batch["mask"].to(dev) if "mask" in batch else None
        sky = batch["sky"].to(dev) if "sky" in batch else None
        out, alphas, info = self.render(self.splats, c2w, K, width, height,
                                        "RGB+ED" if cfg.depth_loss else "RGB",
                                        sh_degree=self.sh_degree, absgrad=self.absgrad)
        if masks is not None:
            out = out * masks[..., None]  # as rasterize_splats zeroes masked pixels
        colors = out[..., :3]
        depths = out[..., 3:4] if cfg.depth_loss else None
        loss = out.sum() * 0.0
        weight = masks
        if self.anchor == "render":
            with torch.no_grad():
                ref, ref_alpha, _ = self.render(self.frozen, c2w, K, width, height, "RGB",
                                                sh_degree=self.sh_degree)
            bkgd = torch.rand(1, 3, device=dev)
            target = ref + bkgd * (1.0 - ref_alpha)
            colors = colors + bkgd * (1.0 - alphas)
            opaque = ref_alpha[..., 0] > 0.5
            weight = opaque if weight is None else weight & opaque
        else:
            target = pixels
            if cfg.random_bkgd:
                colors = colors + torch.rand(1, 3, device=dev) * (1.0 - alphas)
        if weight is None:
            l1 = (colors - target).abs().mean()
            ssim = self.ssim_loss(colors.permute(0, 3, 1, 2), target.permute(0, 3, 1, 2))
            loss = loss + torch.lerp(l1, ssim, float(cfg.ssim_lambda))
        elif weight.any():
            l1 = (colors[weight] - target[weight]).abs().mean()
            wf = weight[..., None].float()
            ssim = self.ssim_loss((colors * wf).permute(0, 3, 1, 2), (target * wf).permute(0, 3, 1, 2))
            loss = loss + torch.lerp(l1, ssim, float(cfg.ssim_lambda))
        if sky is not None and float(cfg.sky_alpha_lambda) > 0 and sky.any():
            loss = loss + float(cfg.sky_alpha_lambda) * alphas[..., 0][sky].mean()
        if self.normal_lambda > 0 and depths is not None and "normal" in batch:
            valid = masks if masks is not None else torch.ones_like(alphas[..., 0], dtype=torch.bool)
            nl = normal_cosine_loss(depths, K, alphas, batch["normal"].to(dev),
                                    batch["normal_weight"].to(dev), valid, self.normal_edge_rel)
            if nl is not None:
                loss = loss + self.normal_lambda * nl
        if depths is not None and "points" in batch and batch["depths"].numel() > 0:
            points, depths_gt = batch["points"].to(dev), batch["depths"].to(dev)
            grid = torch.stack([points[..., 0] / (width - 1) * 2 - 1,
                                points[..., 1] / (height - 1) * 2 - 1], -1).unsqueeze(2)
            d = F.grid_sample(depths.permute(0, 3, 1, 2), grid, align_corners=True).squeeze(3).squeeze(1)
            ok = (d > 0) & (depths_gt > 0)
            if ok.any():
                loss = loss + float(cfg.depth_lambda) * disparity_l1(d[ok], depths_gt[ok], self.scene_scale)
        return loss, info

    def gen_view_loss(self, view):
        """FreeFix's loss on a repainted view (L1 x gen_weight, through the view's colour
        affine), on the pixels the splat rendered or MoGe-2 placed within range (not the
        sky), over a random background so new surfaces turn opaque. Where the splat was
        uncertain: MoGe-2's fitted depth (disparity L1, the trainer's depth weight) and
        normals (the trainer's normal weight), when training used those losses."""
        cfg, dev = self.cfg, self.device
        geo = view.geo_mask is not None and (bool(cfg.depth_loss) or self.normal_lambda > 0)
        out, alphas, info = self.render(self.splats, view.c2w, view.K, view.width, view.height,
                                        "RGB+ED" if geo else "RGB", sh_degree=self.sh_degree,
                                        absgrad=self.absgrad)
        rgb = out[..., :3] @ view.affine[:, :3] + view.affine[:, 3] * alphas
        pred = rgb + torch.rand(1, 3, device=dev) * (1.0 - alphas)
        loss = out.sum() * 0.0
        if view.color_mask.any():
            m = view.color_mask
            loss = loss + self.args.gen_weight * (pred[m] - view.image[m]).abs().mean()
        if geo:
            d = out[..., 3]
            g = view.geo_mask & (d > 0)
            if cfg.depth_loss and g.any():
                loss = loss + float(cfg.depth_lambda) * disparity_l1(d[g], view.depth[g], self.scene_scale)
            if self.normal_lambda > 0:
                nl = normal_cosine_loss(out[..., 3:4], view.K, alphas, view.normal,
                                        view.geo_mask.float(), view.geo_mask, self.normal_edge_rel)
                if nl is not None:
                    loss = loss + self.normal_lambda * nl
        return loss, info

    # -- refinement ------------------------------------------------------------------

    def refine_on(self, view, n_steps):
        """FreeFix's schedule: the new view every 3rd step in the first third, every 5th in
        the second, every 8th in the last; otherwise an earlier new view (prev_view_prob)
        or a training view. Step order as simple_trainer: render, strategy pre-backward,
        backward, optimizer steps, strategy post-backward."""
        a = self.args
        gamma = 0.01 ** (1.0 / max(1, n_steps))
        for k in range(n_steps):
            lr = self.means_lr * gamma ** k
            for group in self.optimizers["means"].param_groups:
                group["lr"] = lr
            if k <= n_steps / 3:
                use_new = k % 3 == 1
            elif k <= 2 * n_steps / 3:
                use_new = k % 5 == 1
            else:
                use_new = k % 8 == 1
            sample = view if use_new else None
            if sample is None and self.prev_views and self.rng.random() < a.prev_view_prob:
                sample = self.prev_views[int(self.rng.integers(len(self.prev_views)))]
            if sample is None:
                loss, info = self.train_view_loss(self.next_train_batch())
            else:
                loss, info = self.gen_view_loss(sample)
            if self.strategy is not None:
                self.strategy.step_pre_backward(params=self.splats, optimizers=self.optimizers,
                                                state=self.strategy_state, step=self.step, info=info)
            loss.backward()
            for opt in self.optimizers.values():
                opt.step()
                opt.zero_grad(set_to_none=True)
            if sample is not None:
                sample.optimizer.step()
                sample.optimizer.zero_grad(set_to_none=True)
            if self.strategy is not None:
                if self.strategy_kind == "mcmc":
                    self.strategy.step_post_backward(params=self.splats, optimizers=self.optimizers,
                                                     state=self.strategy_state, step=self.step,
                                                     info=info, lr=lr)
                else:
                    self.strategy.step_post_backward(params=self.splats, optimizers=self.optimizers,
                                                     state=self.strategy_state, step=self.step,
                                                     info=info, packed=False)
                if self.strategy.refine_stop_iter > 0 and len(self.splats["means"]) > self.growth_cap:
                    self.strategy.refine_stop_iter = 0
                    log(f"{len(self.splats['means']):,} Gaussians: densification stopped "
                        f"(growth cap {self.growth_cap:,}, --max-growth {a.max_growth:g})")
            self.step += 1

    def reference_images(self, c2w, d):
        """The training photos closest to the view (distance in subject distances plus
        1 - cos of the view directions; photos facing away are last), for FLUX.2's
        reference conditioning. Training split only: validation photos stay unseen."""
        k = int(self.args.reference_views)
        if k <= 0:
            return None
        tr = self.train_indices
        pc = np.asarray(self.parser.camtoworlds, np.float64)[tr]
        dist = np.linalg.norm(pc[:, :3, 3] - c2w[:3, 3], axis=1) / max(d, 1e-9)
        cos = pc[:, :3, 2] @ c2w[:3, 2]
        score = dist + (1.0 - cos) + np.where(cos < 0, 10.0, 0.0)
        return [self.load_reference(int(tr[j])) for j in np.argsort(score)[:k]]

    def load_reference(self, idx):
        """A photo at <= reference_pixels (FLUX.2 [klein] needs each side >= 64 px and an
        aspect ratio <= 8; its pipeline would shrink anything over 1 MP)."""
        cache = self.__dict__.setdefault("_ref_cache", {})
        if idx not in cache:
            from PIL import Image
            with Image.open(self.parser.image_paths[idx]) as im:
                im = im.convert("RGB")
            w, h = im.size
            if max(w, h) > 8 * min(w, h):
                cw, ch = min(w, 8 * h), min(h, 8 * w)
                im = im.crop(((w - cw) // 2, (h - ch) // 2, (w - cw) // 2 + cw, (h - ch) // 2 + ch))
                w, h = im.size
            s = min(1.0, math.sqrt(float(self.args.reference_pixels) / (w * h)))
            if s < 1.0:
                im = im.resize((max(64, round(w * s)), max(64, round(h * s))), _lanczos())
            cache[idx] = im
        return cache[idx]

    def process_view(self, n, view):
        """Check, repaint, lift and refine one planned view. Returns its report entry."""
        a, dev = self.args, self.device
        t_view = time.time()
        c2w_np, K_np = np.asarray(view["c2w"], np.float64), np.asarray(view["K"], np.float64)
        width, height = int(view["width"]), int(view["height"])
        c2w, K = self.tensors(c2w_np, K_np)
        rgb, depth, alpha, maps = certainty_maps(self.render, self.splats, c2w, K, width, height,
                                                 self.sh_degree, self.means_scale)
        gap = float((alpha < 0.5).float().mean())
        need_mask = maps[1] < 0.5
        need = float(need_mask.float().mean()) - float(view["e0"])
        entry = {"id": view["id"], "type": view["type"], "step": view["step"], "seed": view["seed_name"],
                 "size": [width, height], "need": round(need, 4), "gap": round(gap, 4)}
        # Run-time checks on the splat as refined so far (earlier views may have filled it)
        if need < a.min_need_run:
            entry.update(status="skipped", reason="nothing uncertain left")
            return entry
        if gap > gap_limit(float(view["e0"]), 0.6):
            entry.update(status="skipped", reason="sees too little of the scene")
            return entry
        first = self.n_refined == 0
        refs = self.reference_images(c2w_np, float(view["d"]))
        t = time.time()
        gen = self.repainter.repaint(fill_empty(rgb, alpha), maps, alpha, first, references=refs,
                                     strength=a.strength, num_steps=a.num_steps,
                                     guidance_scale=a.guidance_scale,
                                     generator=torch.Generator().manual_seed(a.seed + n))
        self.repainter.release()
        entry["repaint_s"] = round(time.time() - t, 1)
        t = time.time()
        fov_x = math.degrees(2.0 * math.atan(width / (2.0 * K_np[0, 0])))
        m_depth, m_normal, m_valid = (x.to(dev) for x in self.geometry(gen, fov_x))
        gen_t = torch.from_numpy(np.ascontiguousarray(gen)).to(dev).float() / 255.0
        stats, color_mask, geo_mask, fitted, new = lift_view(
            gen_t, m_depth, m_normal, m_valid, depth, alpha, maps[-1], need_mask, K_np, c2w_np,
            float(view["d"]), lift=not a.no_lift, stride=a.lift_stride, opacity=a.lift_opacity,
            max_fit_error=a.max_fit_error, max_points=a.max_lift,
            n_sh=self.splats["shN"].shape[1] + 1, seed=a.seed + n)
        if new is not None:
            append_gaussians(self.splats, self.optimizers, self.strategy_state, new)
            if self.strategy_kind == "mcmc":
                self.strategy.cap_max = max(int(self.strategy.cap_max), len(self.splats["means"]))
        entry.update(stats)
        entry["geometry_s"] = round(time.time() - t, 1)
        gv = GenView(view["id"], c2w, K, width, height, gen_t[None], color_mask[None],
                     geo_mask[None] if geo_mask is not None else None,
                     fitted[None] if fitted is not None else None,
                     m_normal[None] if fitted is not None else None)
        t = time.time()
        self.refine_on(gv, a.first_refine_steps if first else a.refine_steps)
        entry["refine_s"] = round(time.time() - t, 1)
        with torch.no_grad():
            out, _, _ = self.render(self.splats, c2w, K, width, height, "RGB", sh_degree=self.sh_degree)
            if color_mask.any():  # how far the render moved towards the repainted view
                entry["l1_to_repaint"] = [round(float((x - gen_t).abs()[color_mask].mean()), 4)
                                          for x in (rgb, out[0, ..., :3].clamp(0.0, 1.0))]
        before = to_uint8(rgb)
        after = to_uint8(out[0, ..., :3])
        save_png(os.path.join(self.views_dir, f"{view['id']}_gen.png"), gen)
        compare = compare_image([before, need_overlay(before, need_mask), gen, after])
        save_jpeg(os.path.join(self.views_dir, f"{view['id']}_compare.jpg"), compare)
        self.compares.append((view["id"], compare))
        self.prev_views.append(gv)
        self.n_refined += 1
        entry.update(status="refined", n_gaussians=len(self.splats["means"]),
                     seconds=round(time.time() - t_view, 1))
        log(f"view {n + 1}/{len(self.plan)} {view['id']}: uncertain {need:.0%}, empty {gap:.0%}; "
            f"repainted in {entry['repaint_s']:.0f} s; geometry {stats.get('geometry')}"
            + (f" (fit error {stats['fit_error']:.1%})" if stats.get("fit_error") is not None else "")
            + f", {stats['lifted']:,} Gaussians added; refined {entry['refine_s']:.0f} s; "
            f"{len(self.splats['means']):,} Gaussians")
        return entry

    def run_views(self):
        """The planned views in order, within the time limit. A view that fails or leaves
        non-finite values is undone (from a CPU copy taken before it) and ends the run;
        the views refined before it are kept."""
        a = self.args
        for n, view in enumerate(self.plan):
            if time.time() - self.t0 > a.time_limit_min * 60.0:
                log(f"time limit ({a.time_limit_min:g} min) reached after {self.n_refined} views")
                self.report["stopped"] = "time limit"
                break
            snapshot = {k: v.detach().to("cpu", copy=True) for k, v in self.splats.items()}
            kept = (self.n_refined, len(self.prev_views), len(self.compares))
            try:
                entry = self.process_view(n, view)
                if not splats_finite(self.splats):
                    raise FloatingPointError("non-finite Gaussian parameters")
            except Exception as e:  # noqa: BLE001 - keep what earlier views achieved
                log(f"view {view['id']} failed, undoing it and stopping: {type(e).__name__}: {e}\n"
                    f"{traceback.format_exc()}")
                # The optimizers now point at replaced tensors: refinement can't continue.
                for k, v in snapshot.items():
                    self.splats[k] = torch.nn.Parameter(v.to(self.device))
                self.n_refined = kept[0]
                del self.prev_views[kept[1]:], self.compares[kept[2]:]
                self.report["views"].append({"id": view["id"], "status": "failed",
                                             "reason": f"{type(e).__name__}: {e}"})
                self.report["stopped"] = "error"
                break
            finally:
                del snapshot
            self.report["views"].append(entry)
            if entry["status"] != "refined":
                log(f"view {n + 1}/{len(self.plan)} {view['id']}: skipped ({entry['reason']}; "
                    f"uncertain {entry['need']:.0%}, empty {entry['gap']:.0%})")

    def finish(self):
        self.report["n_refined"] = self.n_refined
        if self.compares:
            save_jpeg(os.path.join(self.out_dir, "contact_sheet.jpg"), contact_sheet(self.compares))
        if self.n_refined == 0:
            raise Skip("no view was refined")
        if not splats_finite(self.splats):
            raise FloatingPointError("non-finite Gaussian parameters; nothing written")
        path = self.save_checkpoint()
        n = len(self.splats["means"])
        self.report.update(status="refined", checkpoint=path, n_gaussians_after=n)
        log(f"refined {self.n_refined} views in {(time.time() - self.t0) / 60:.1f} min: "
            f"{self.n0:,} -> {n:,} Gaussians, written to {path}")

    def save_checkpoint(self):
        """ckpt_<step + 1>_rank0.pt with all Gaussians and rank 0's other entries (PPISP or
        bilateral-grid state, pose corrections), written to a temporary name first so a
        partial file is never picked up as the newest checkpoint."""
        step = self.ckpt_step + 1
        path = os.path.join(self.args.result_dir, "ckpts", f"ckpt_{step}_rank0.pt")
        data = {"step": step, "splats": {k: v.detach().cpu().contiguous() for k, v in self.splats.items()}}
        data.update(self.ckpt_extras)
        tmp = path + ".tmp"
        torch.save(data, tmp)
        os.replace(tmp, path)
        return path


def resolve_prompt(prompt):
    """--prompt, else GENERATIVE_PROMPT, else the generic prompt (the reference photos carry
    the scene's look). Control characters are dropped and the length is capped."""
    if prompt is None:
        prompt = os.environ.get("GENERATIVE_PROMPT", "")
    prompt = " ".join("".join(ch if ch.isprintable() else " " for ch in str(prompt)).split())[:500]
    return prompt or DEFAULT_PROMPT


def build_arg_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="Dataset the splat was trained on (images/, sparse/0/)")
    ap.add_argument("--result-dir", required=True, help="simple_trainer's --result-dir (cfg.yml, ckpts/)")
    ap.add_argument("--out-dir", default=None, help="Reports and images (default <result-dir>/generative_refine)")
    g = ap.add_argument_group("views")
    g.add_argument("--view-types", default="dolly,extend", help=f"Comma-separated, from: {', '.join(VIEW_TYPES)}")
    g.add_argument("--max-views", type=int, default=24)
    g.add_argument("--n-seeds", type=int, default=8, help="Seed cameras per view type")
    g.add_argument("--path-steps", type=int, default=5, help="Views per path, moving outwards")
    g.add_argument("--dolly-back", type=float, default=1.5, help="Dolly paths end this many subject distances back")
    g.add_argument("--extend", type=float, default=0.3, help="Extend paths continue the capture by this fraction of its length")
    g.add_argument("--extend-max-step", type=float, default=0.3, help="... by at most this fraction of the view width per step")
    g.add_argument("--orbit-deg", type=float, default=30.0)
    g.add_argument("--crane-up", type=float, default=0.5, help="Crane paths rise this many subject distances")
    g.add_argument("--max-near", type=float, default=0.2, help="'Near' = closer than this many subject distances ...")
    g.add_argument("--near-frac", type=float, default=0.25, help="... and a path stops at a view with more of it")
    g.add_argument("--min-need", type=float, default=0.02, help="Smallest uncertain fraction worth repainting (planning)")
    g.add_argument("--min-need-run", type=float, default=0.01, help="... checked again just before repainting")
    g = ap.add_argument_group("repainting (FLUX.2 [klein])")
    g.add_argument("--prompt", default=None, help="Default: GENERATIVE_PROMPT, else a generic prompt")
    g.add_argument("--model-id", default=MODEL_ID)
    g.add_argument("--model-revision", default=MODEL_REVISION)
    g.add_argument("--strength", type=float, default=0.8, help="Part of the schedule that is denoised (0-1]")
    g.add_argument("--num-steps", type=int, default=40)
    g.add_argument("--guidance-scale", type=float, default=4.0)
    g.add_argument("--reference-views", type=int, default=2, help="Nearest training photos given to FLUX.2 (0 = none)")
    g.add_argument("--reference-pixels", type=float, default=0.5e6)
    g.add_argument("--max-side", type=int, default=1024, help="Long side of the repainted views")
    g.add_argument("--offload", choices=["auto", "on", "off"], default="auto",
                   help="Keep FLUX.2 / MoGe-2 on the CPU between views (auto: GPUs under 30 GB)")
    g = ap.add_argument_group("refinement")
    g.add_argument("--refine-steps", type=int, default=300)
    g.add_argument("--first-refine-steps", type=int, default=None, help="Default: twice --refine-steps")
    g.add_argument("--gen-weight", type=float, default=0.2, help="Weight of the repainted views' L1")
    g.add_argument("--prev-view-prob", type=float, default=0.25, help="Chance a step uses an earlier repainted view")
    g.add_argument("--max-growth", type=float, default=1.0, help="Densification stops above (1 + this) x the Gaussians")
    g.add_argument("--anchor", choices=["auto", "gt", "render"], default="auto",
                   help="Training-view targets: photos, or renders of the trained splat (auto: renders "
                        "if PPISP / bilateral grid / pose optimisation was used)")
    g.add_argument("--strategy", choices=["auto", "default", "mcmc"], default="auto")
    g.add_argument("--no-densify", action="store_true")
    g.add_argument("--no-lift", action="store_true", help="Don't add Gaussians from MoGe-2's geometry")
    g.add_argument("--lift-stride", type=int, default=3)
    g.add_argument("--lift-opacity", type=float, default=0.7)
    g.add_argument("--max-fit-error", type=float, default=0.15, help="Largest median depth error of the MoGe-2 fit")
    g.add_argument("--max-lift", type=int, default=200_000, help="Most Gaussians added per view")
    g = ap.add_argument_group("run")
    g.add_argument("--time-limit-min", type=float, default=90.0, help="No new view is started after this")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--workers", type=int, default=4, help="Data loader workers")
    g.add_argument("--dry-run", action="store_true", help="Plan only (plan.json)")
    g.add_argument("--allow-cpu", action="store_true", help=argparse.SUPPRESS)
    return ap


def parse_args(argv=None):
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    types = [t for t in re.split(r"[,\s]+", args.view_types.strip().lower()) if t]
    bad = [t for t in types if t not in VIEW_TYPES]
    if bad or not types:
        ap.error(f"--view-types: unknown {bad or 'empty'}; choose from {', '.join(VIEW_TYPES)}")
    args.view_types = list(dict.fromkeys(types))
    if args.first_refine_steps is None:
        args.first_refine_steps = 2 * args.refine_steps
    for name in ("max_views", "n_seeds", "path_steps", "num_steps", "max_side", "refine_steps",
                 "first_refine_steps", "lift_stride", "max_lift"):
        if getattr(args, name) < 1:
            ap.error(f"--{name.replace('_', '-')} must be at least 1")
    if not 0.0 < args.strength <= 1.0:
        ap.error("--strength must be in (0, 1]")
    if not 0.0 < args.lift_opacity < 1.0:
        ap.error("--lift-opacity must be in (0, 1)")
    if args.workers < 0 or args.reference_views < 0 or args.max_growth < 0:
        ap.error("--workers, --reference-views and --max-growth can't be negative")
    return args


def main(argv=None, rasterize_fn=None, repainter_factory=None, geometry_factory=None):
    """rasterize_fn / repainter_factory / geometry_factory replace gsplat's rasterizer,
    FLUX.2 and MoGe-2 (tests)."""
    args = parse_args(argv)
    log(f"FreeFix-style refinement with FLUX.2 [klein] 4B Base + MoGe-2: {args.result_dir}")
    return GenerativeRefiner(args, rasterize_fn, repainter_factory, geometry_factory).run()


if __name__ == "__main__":
    sys.exit(main())
