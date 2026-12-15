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

"""Fuse (enhanced) depth maps into a COLMAP model's points3D for gsplat-depth.

gsplat's depth loss (simple_trainer --depth-loss) does not read depth maps: it
supervises each image with the depths of the 3D points that image sees. So the
way to give it the PromptDA-enhanced depth (ENHANCE_DEPTH) is to put that depth
into points3D:

1. Pair each depth map (depth/<image path without extension>.png, uint16 mm, as
   written by convert_lidar_bins / enhance_depth.py; also .npy and float TIFF)
   with its model image.
2. Fit the depth unit to the model: the median of model depth / map depth over the
   model's points projected into the image (all images together; each image then
   gets its own factor within +-5%). Images whose depth disagrees with the model
   (spread p75/p25 above 1.3, e.g. a wrong rotation) are left out.
3. Back-project the depth pixels with the model's pose and intrinsics: no depth
   edges (3x3 spread < 5% of the depth), masked pixels (masks/, black) left out.
   Large datasets keep at most SAMPLES_PER_TARGET_POINT x `target` samples in total.
4. Average them in voxels seen by at least two depth samples (1-5 cm, scaled to
   the model unit), up to `target` points. Large scenes, where even 5 cm voxels
   give more than twice `target`, continue with 7 cm - 1 m voxels (gsplat starts
   one Gaussian per point).
5. Replace the model's points near the fused cloud (within two voxels) with it and
   keep the others, so parts of the scene without depth maps keep their points.

All points are written without tracks, so add_projected_observations_for_gsplat
(run next in main.py) links every image to the points it sees with its z-buffer.
The original model is kept in <model>/before_depth_fusion/. Returns a dict for
the log (status 'fused' or 'skipped' with a reason); the model is unchanged when
skipped.
"""

import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bundle_adjust_model import find_mask, has_pose, voxel_downsample, VOXEL_SIZES_M  # noqa: E402

DEPTH_EXTS = (".png", ".npy", ".tif", ".tiff")
# bundle_adjust_model's 1-5 cm voxels suit room-sized captures. On large scenes even
# 5 cm voxels give tens of millions of points, and gsplat starts one Gaussian per point:
# 1,578 depth maps of a street-sized scene fused into 35 M points, and training ran out
# of memory on a 48 GB GPU at the first step. Those scenes continue with these sizes.
LARGE_SCENE_VOXEL_SIZES_M = (0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.56, 0.8, 1.0)
# All depth maps together keep at most this many samples per target point (still many
# per voxel), which bounds the voxel search's memory and time on large datasets.
SAMPLES_PER_TARGET_POINT = 100


def fuse_voxels(xyz, rgb, target, scale, rng):
    """Fused points from the depth samples: voxel_downsample with bundle_adjust_model's
    1-5 cm voxels (scaled to the model unit) and, when that leaves more than twice
    `target` points, with LARGE_SCENE_VOXEL_SIZES_M; a random `target` of the voxels
    if even 1 m voxels leave more than twice `target`.
    Returns (points, colours, voxel size, voxels dropped at random)."""
    P, C, voxel = voxel_downsample(xyz, rgb, target, min_count=2,
                                   sizes=tuple(v * scale for v in VOXEL_SIZES_M))
    if len(P) > 2 * target:
        P, C, voxel = voxel_downsample(xyz, rgb, target, min_count=2,
                                       sizes=tuple(v * scale for v in LARGE_SCENE_VOXEL_SIZES_M))
    dropped = 0
    if len(P) > 2 * target:
        k = np.sort(rng.choice(len(P), target, replace=False))
        dropped = len(P) - target
        P, C = P[k], C[k]
    return P, C, voxel, dropped


def _read_model(pycolmap, model_dir, log):
    """pycolmap.Reconstruction, reading cameras/images/points3D alone if the rig files
    are inconsistent (pycolmap raises IndexError 'unordered_map::at')."""
    try:
        return pycolmap.Reconstruction(model_dir)
    except (IndexError, RuntimeError, ValueError) as e:
        if not any(os.path.isfile(os.path.join(model_dir, f)) for f in ("rigs.bin", "frames.bin")):
            raise
        log(f"pycolmap could not read {model_dir} ({e}); reading it without rigs.bin/frames.bin")
        with tempfile.TemporaryDirectory() as tmp:
            for f in ("cameras.bin", "images.bin", "points3D.bin"):
                if os.path.isfile(os.path.join(model_dir, f)):
                    shutil.copy2(os.path.join(model_dir, f), os.path.join(tmp, f))
            return pycolmap.Reconstruction(tmp)


def _load_depth(path):
    """Depth as float32 (0 = unknown). uint16 images are millimetres, floats as stored."""
    import cv2
    if path.lower().endswith(".npy"):
        d = np.load(path).astype(np.float32)
    else:
        d = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if d is None:
            return None
        if d.ndim == 3:
            d = d[:, :, 0]
        d = d.astype(np.float32) / (1000.0 if d.dtype == np.uint16 else 1.0)
    d = np.squeeze(d)
    if d.ndim != 2:
        return None
    d[~np.isfinite(d) | (d < 0)] = 0.0
    return d


def _pair_depth_maps(rec, depth_dir):
    """[(depth path, image id)] for the depth maps that belong to a posed model image."""
    by_key = {}
    for iid, img in rec.images.items():
        if not has_pose(img):
            continue
        stem = os.path.splitext(img.name)[0].replace("\\", "/")
        # A set: for a flat name both keys are the same, and listing the image twice
        # made it look ambiguous (len(ids) == 2), so flat datasets never paired.
        for key in {stem, stem.replace("/", "_")}:
            by_key.setdefault(key, []).append(iid)
    pairs = []
    for root, _, files in os.walk(depth_dir):
        for f in sorted(files):
            if not f.lower().endswith(DEPTH_EXTS):
                continue
            rel = os.path.relpath(os.path.join(root, f), depth_dir).replace("\\", "/")
            ids = by_key.get(os.path.splitext(rel)[0], [])
            if len(ids) == 1:
                pairs.append((os.path.join(root, f), ids[0]))
    return pairs


def _model_depth_ratios(rec, iid, depth, xyz):
    """Model depth / map depth at the model points that project into the image."""
    img = rec.images[iid]
    cam = img.camera
    cfw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
    Xc = xyz @ np.asarray(cfw.rotation.matrix()).T + np.asarray(cfw.translation).reshape(3)
    front = Xc[:, 2] > 1e-6
    if not front.any():
        return np.zeros(0)
    uv = np.asarray(cam.img_from_cam(Xc[front]), dtype=np.float64)
    z = Xc[front, 2]
    w, h = int(cam.width), int(cam.height)
    ok = np.isfinite(uv).all(axis=1) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    uv, z = uv[ok], z[ok]
    dh, dw = depth.shape
    j = np.clip((uv[:, 0] * dw / w).astype(int), 0, dw - 1)
    i = np.clip((uv[:, 1] * dh / h).astype(int), 0, dh - 1)
    d = depth[i, j]
    sel = d > 0
    return z[sel] / d[sel]


def _backproject(rec, iid, depth, color_img=None, mask=None):
    """World points and colours from a z-depth map in model units. Like
    bundle_adjust_model.backproject, but without its metric 5 cm minimum depth, so it
    also works for models in arbitrary units. Depth edges (3x3 spread > 5%) are dropped."""
    import cv2
    img = rec.images[iid]
    cam = img.camera
    dh, dw = depth.shape
    sx, sy = cam.width / dw, cam.height / dh
    k = np.ones((3, 3), np.uint8)
    spread = cv2.dilate(depth, k) - cv2.erode(depth, k)
    ok = (depth > 0) & (spread < 0.05 * depth)
    if mask is not None:
        ok &= cv2.resize(mask, (dw, dh), interpolation=cv2.INTER_NEAREST) > 127
    v, u = np.nonzero(ok)
    if len(u) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
    xy = np.c_[(u + 0.5) * sx, (v + 0.5) * sy]  # COLMAP pixel centres
    nrm = np.asarray(cam.cam_from_img(xy), float)
    z = depth[v, u][:, None]
    X_cam = np.c_[nrm * z, z]
    cfw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
    R, t = np.asarray(cfw.rotation.matrix()), np.asarray(cfw.translation).reshape(3)
    X_world = (X_cam - t) @ R  # R^T (X - t)
    if color_img is not None:
        px = np.clip(xy.astype(int), 0, [color_img.shape[1] - 1, color_img.shape[0] - 1])
        rgb = color_img[px[:, 1], px[:, 0], ::-1]  # BGR -> RGB
    else:
        rgb = np.full((len(X_world), 3), 128, np.uint8)
    keep = np.isfinite(X_world).all(axis=1)
    return X_world[keep], rgb[keep]


def fuse_depth_into_model(model_dir, depth_dir, image_dir, masks_dir, log=print,
                          target=1_000_000, max_samples_per_image=400_000,
                          max_factor_dev=0.05, max_spread=1.3, seed=0):
    import cv2
    import pycolmap
    from scipy.spatial import cKDTree

    if not os.path.isdir(depth_dir):
        return {"status": "skipped", "reason": f"no depth folder {depth_dir}"}
    rec = _read_model(pycolmap, model_dir, log)
    pairs = _pair_depth_maps(rec, depth_dir)
    if not pairs:
        return {"status": "skipped", "reason": f"no depth map in {depth_dir} matches a posed model image"}
    if rec.num_points3D() == 0:
        return {"status": "skipped", "reason": "the model has no points to fit the depth unit to"}

    rng = np.random.default_rng(seed)
    pids = np.array(sorted(rec.point3D_ids()), dtype=np.int64)
    old_xyz = np.array([rec.points3D[int(p)].xyz for p in pids], dtype=np.float64)
    old_rgb = np.array([rec.points3D[int(p)].color for p in pids], dtype=np.uint8)
    fit_xyz = old_xyz if len(old_xyz) <= 200_000 else old_xyz[rng.choice(len(old_xyz), 200_000, replace=False)]

    # Depth unit: model units per depth-map unit, per image and overall.
    depths, ratios = {}, {}
    for path, iid in pairs:
        d = _load_depth(path)
        if d is None or not (d > 0).any():
            continue
        r = _model_depth_ratios(rec, iid, d, fit_xyz)
        if len(r) >= 30:
            p25, p75 = np.percentile(r, [25, 75])
            if p25 > 0 and p75 / p25 <= max_spread:
                ratios[iid] = r
                depths[iid] = (path, d)
    left_out = len(pairs) - len(depths)
    all_r = np.concatenate(list(ratios.values())) if ratios else np.zeros(0)
    if len(all_r) < 200:
        return {"status": "skipped", "reason": f"only {len(all_r)} model points agree with the depth maps "
                                               f"({len(pairs)} maps, {left_out} disagree or see no points)"}
    scale = float(np.median(all_r))

    # Samples per depth map: max_samples_per_image, less on large datasets so that all
    # maps together keep at most SAMPLES_PER_TARGET_POINT x target samples.
    per_map = int(min(max_samples_per_image,
                      max(1000, SAMPLES_PER_TARGET_POINT * target // max(1, len(depths)))))
    xyz, rgb = [], []
    for iid, (path, d) in depths.items():
        f = float(np.clip(np.median(ratios[iid]) / scale, 1 - max_factor_dev, 1 + max_factor_dev))
        d_model = d * (scale * f)
        img = rec.images[iid]
        color = cv2.imread(os.path.join(image_dir, img.name), cv2.IMREAD_COLOR)
        mask = None
        if masks_dir and os.path.isdir(masks_dir):
            mp = find_mask(masks_dir, img.name)
            m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) if mp else None
            if m is not None and m.min() <= 127:
                mask = m
        X, C = _backproject(rec, iid, d_model, color, mask)
        if len(X) > per_map:
            k = rng.choice(len(X), per_map, replace=False)
            X, C = X[k], C[k]
        xyz.append(X)
        rgb.append(C)
    xyz = np.concatenate(xyz) if xyz else np.zeros((0, 3))
    if len(xyz) == 0:
        return {"status": "skipped", "reason": "no valid depth pixels"}
    rgb = np.concatenate(rgb)

    # Voxel sizes are metres for metric depth; scale them to the model unit.
    P, Cf, voxel, dropped = fuse_voxels(xyz, rgb, target, scale, rng)
    if len(P) < 1000:
        return {"status": "skipped", "reason": f"the fused cloud has only {len(P)} points"}

    # Keep the model's points away from the fused surfaces (parts without depth maps).
    near = cKDTree(P).query(old_xyz, distance_upper_bound=2 * voxel)[0] < np.inf
    keep_xyz, keep_rgb = old_xyz[~near], old_rgb[~near]

    backup = os.path.join(model_dir, "before_depth_fusion")
    os.makedirs(backup, exist_ok=True)
    present = set()
    for f in ("cameras.bin", "images.bin", "points3D.bin", "rigs.bin", "frames.bin"):
        src = os.path.join(model_dir, f)
        if os.path.isfile(src):
            present.add(f)
            if not os.path.isfile(os.path.join(backup, f)):
                shutil.copy2(src, os.path.join(backup, f))

    for pid in pids:
        rec.delete_point3D(int(pid))
    for x, c in zip(np.concatenate([P, keep_xyz]), np.concatenate([Cf, keep_rgb])):
        rec.add_point3D(np.asarray(x, np.float64), pycolmap.Track(), np.asarray(c, np.uint8))
    rec.write_binary(model_dir)
    for f in ("rigs.bin", "frames.bin"):
        if f not in present and os.path.isfile(os.path.join(model_dir, f)):
            os.remove(os.path.join(model_dir, f))

    info = {"status": "fused", "depth_maps": len(depths), "left_out": left_out,
            "depth_unit_scale": scale, "samples": int(len(xyz)), "samples_per_map_max": per_map,
            "fused_points": int(len(P)), "voxels_dropped_at_random": int(dropped),
            "kept_points": int(len(keep_xyz)), "replaced_points": int(near.sum()),
            "voxel": float(voxel), "backup": backup}
    notes = ""
    if per_map < max_samples_per_image:
        notes += f", at most {per_map:,} samples per map"
    if dropped:
        notes += f", {dropped:,} voxels dropped at random to stay at {target:,} points"
    log(f"Fused {len(depths)} depth maps ({left_out} left out) into {model_dir}: {len(xyz):,} samples -> "
        f"{len(P):,} points (voxel {voxel:.4g} model units, >= 2 samples each{notes}); kept "
        f"{len(keep_xyz):,} model points away from them, replaced {int(near.sum()):,}; depth unit "
        f"x{scale:.4f}; original model in {backup}")
    return info


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="COLMAP model folder (sparse/0)")
    ap.add_argument("--depth-dir", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--masks-dir", default=None)
    ap.add_argument("--target", type=int, default=1_000_000)
    a = ap.parse_args()
    info = fuse_depth_into_model(a.model, a.depth_dir, a.images_dir, a.masks_dir, target=a.target)
    print(info)


if __name__ == "__main__":
    main()
