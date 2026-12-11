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

"""Normal priors for gsplat-depth and gsplat-depth-mcmc: dense monocular normals from the
images (MoGe-2, MIT licence, see mono_normals.py), checked against the scene's measured
geometry: the image's depth map where it has one (--depths, e.g. the PromptDA-enhanced
LiDAR depth of ENHANCE_DEPTH), else the model's own points3D (the init cloud that
gsplat-depth's depth loss also uses: fused LiDAR, or SfM points). This is the pairing
KIRI Engine 3.14 describes (image normals plus PromptDA depth), with AGS-Mesh's
depth-normal consistency check deciding where the image normals are trusted.

For every image of the COLMAP model gsplat trains on:
1. MoGe-2 predicts a normal map at a working size of at most --max-side pixels. It is
   dense; the checks below only set each pixel's weight.
2a. Images with a depth map: reference normals come from the depth itself, per pixel:
   back-projected, averaged over --depth-window pixels, central differences; a
   reference only where the depth is smooth at that scale (depth_reference). A pixel
   is verified (weight 1) when the prediction is within --max-angle degrees of the
   depth normal, and gets 0 when it disagrees or sits at a depth discontinuity. A depth
   map whose values don't follow the model's points (fuse_depth_points' spread test) is
   not used.
2b. Images without one: the points3D get normals from a PCA of their --knn nearest
   neighbours. Only locally planar points (surface variation <= --max-variation) whose
   neighbourhood is not too wide become reference points: radius <= the larger of
   --max-radius-rel x the scene depth and --max-radius-spacing x the cloud's median
   neighbourhood radius (the second limit is for clouds on a fixed grid: depth fusion
   uses 1-5 cm voxels at any distance). The reference points the image sees (z-buffer
   on --cell-px cells, as in utils.add_projected_observations_for_gsplat) verify the
   pixels within --verify-radius pixels: weight 1 when the prediction agrees, 0 when not.
3. Pixels nothing checks (no depth, curved or noisy depth, no cloud reference nearby)
   keep the image's normal with --unverified-weight (default 0.5): the image fills the
   holes, at half strength. Masked pixels (masks/, black = ignore) and pixels where
   MoGe-2 sees no surface (sky) get 0.
4. <out>/<image name>.png: RGBA at the working size. RGB = (n + 1) / 2 * 255, where
   n is the unit normal in the OpenCV camera frame (x right, y down, z forward),
   facing the camera. A = weight * 255. patch_gsplat.py (patch 6) reads them from
   <data dir>/normal_priors/, resizes (and undistorts) them like the training image
   and turns them into a normal loss on the rendered depth.
5. <out>/report.json: settings, per-image agreement and coverage.

Camera models: the ones gsplat's Parser treats as perspective (SIMPLE_PINHOLE, PINHOLE,
SIMPLE_RADIAL, RADIAL, OPENCV). Points are projected, and depth maps back-projected,
with the distortion; MoGe-2 takes no intrinsics. Fisheye cameras are skipped. Images
are read with their EXIF orientation ignored, as COLMAP does; when an image's size
differs from its camera's by a uniform factor (gsplat allows that), the intrinsics are
scaled. Depth maps must have the image's orientation and aspect ratio (any size).

The normal convention is checked against the references: if the predictions and the
references disagree on most images (pooled median angle > --fail-angle), nothing is
kept and the report says which axis flip would have fitted. Exit code 0 means the
report was written (status ok, skipped or failed); errors exit 1.
"""

import argparse
import json
import os
import struct
import sys
import time

import cv2
import numpy as np

CAMERA_MODELS = {  # id: (name, number of params)
    0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5),
    4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8), 6: ("FULL_OPENCV", 12), 7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4), 9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12),
    11: ("RAD_TAN_THIN_PRISM_FISHEYE", 16),
}
# gsplat's Parser undistorts these as "perspective" cameras (OPENCV_FISHEYE is its only
# other model; monocular normal models are not meant for fisheye images).
SUPPORTED_MODELS = ("SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV")


def log(msg):
    print(f"[Normal-Priors] {msg}", flush=True)


# --------------------------------------------------------------------------
# COLMAP model (binary or text), without pycolmap: rig files are not needed
# --------------------------------------------------------------------------

def qvec_to_rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def read_model(model_dir):
    """-> cameras {id: (model name, width, height, params)},
    images [(name, camera id, R_cam_from_world, t_cam_from_world)], xyz [N, 3]."""
    if os.path.isfile(os.path.join(model_dir, "cameras.bin")):
        return _read_bin(model_dir)
    if os.path.isfile(os.path.join(model_dir, "cameras.txt")):
        return _read_txt(model_dir)
    raise FileNotFoundError(f"no COLMAP model (cameras.bin or cameras.txt) in {model_dir}")


def _read_bin(d):
    cameras = {}
    with open(os.path.join(d, "cameras.bin"), "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            cid, mid = struct.unpack("<Ii", f.read(8))
            w, h = struct.unpack("<QQ", f.read(16))
            name, npar = CAMERA_MODELS[mid]
            cameras[cid] = (name, int(w), int(h), np.array(struct.unpack(f"<{npar}d", f.read(8 * npar))))
    images = []
    with open(os.path.join(d, "images.bin"), "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            struct.unpack("<I", f.read(4))
            q = struct.unpack("<4d", f.read(32))
            t = np.array(struct.unpack("<3d", f.read(24)))
            (cid,) = struct.unpack("<I", f.read(4))
            name = bytearray()
            while True:
                c = f.read(1)
                if c in (b"\0", b""):
                    break
                name += c
            (n2,) = struct.unpack("<Q", f.read(8))
            f.seek(24 * n2, 1)
            images.append((name.decode("utf-8"), cid, qvec_to_rotmat(q), t))
    raw = open(os.path.join(d, "points3D.bin"), "rb").read()
    (n,) = struct.unpack_from("<Q", raw, 0)
    xyz = np.empty((n, 3))
    off = 8
    for i in range(n):
        xyz[i] = struct.unpack_from("<3d", raw, off + 8)
        (tl,) = struct.unpack_from("<Q", raw, off + 43)
        off += 51 + 8 * tl
    return cameras, images, xyz


def _read_txt(d):
    def lines(name):
        with open(os.path.join(d, name), encoding="utf-8") as f:
            return [l.strip() for l in f if l.strip() and not l.startswith("#")]
    by_name = {v[0]: (k, v[1]) for k, v in CAMERA_MODELS.items()}
    cameras = {}
    for l in lines("cameras.txt"):
        p = l.split()
        cameras[int(p[0])] = (p[1], int(p[2]), int(p[3]), np.array([float(x) for x in p[4:4 + by_name[p[1]][1]]]))
    # images.txt: a header line, then a points2D line that may be empty, so blank lines
    # can't be dropped before pairing.
    images = []
    expect_header = True
    with open(os.path.join(d, "images.txt"), encoding="utf-8") as f:
        for l in f:
            if l.startswith("#"):
                continue
            if expect_header:
                p = l.split()
                if len(p) < 10:
                    continue
                q = [float(x) for x in p[1:5]]
                t = np.array([float(x) for x in p[5:8]])
                images.append((" ".join(p[9:]), int(p[8]), qvec_to_rotmat(q), t))
                expect_header = False
            else:
                expect_header = True
    xyz = np.array([[float(x) for x in l.split()[1:4]] for l in lines("points3D.txt")]).reshape(-1, 3)
    return cameras, images, xyz


def intrinsics(model_name, params):
    """-> (fx, fy, cx, cy, has_distortion). The pinhole part of the camera."""
    p = params
    if model_name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE",
                      "RADIAL_FISHEYE"):
        return p[0], p[0], p[1], p[2], model_name not in ("SIMPLE_PINHOLE",)
    return p[0], p[1], p[2], p[3], model_name != "PINHOLE"


def distort(x, y, model_name, p):
    """COLMAP's distortion of normalized image coordinates (x/z, y/z), for the
    SUPPORTED_MODELS (same formulas as COLMAP's camera models)."""
    if model_name in ("SIMPLE_PINHOLE", "PINHOLE"):
        return x, y
    r2 = x * x + y * y
    if model_name == "SIMPLE_RADIAL":
        radial = 1.0 + p[3] * r2
        return x * radial, y * radial
    if model_name == "RADIAL":
        radial = 1.0 + p[3] * r2 + p[4] * r2 * r2
        return x * radial, y * radial
    if model_name == "OPENCV":
        k1, k2, p1, p2 = p[4:8]
        radial = 1.0 + k1 * r2 + k2 * r2 * r2
        xy = x * y
        return (x * radial + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x * x),
                y * radial + 2.0 * p2 * xy + p1 * (r2 + 2.0 * y * y))
    raise ValueError(f"camera model {model_name} not supported")


# --------------------------------------------------------------------------
# Reference normals from the cloud
# --------------------------------------------------------------------------

def point_normals(xyz, knn, chunk=200_000):
    """Unoriented PCA normals, surface variation (smallest eigenvalue / sum) and the
    distance to the knn-th neighbour, for every point."""
    from scipy.spatial import cKDTree
    n = len(xyz)
    tree = cKDTree(xyz)
    normals = np.zeros((n, 3), np.float32)
    variation = np.ones(n, np.float32)
    radius = np.full(n, np.inf, np.float32)
    k = min(knn, n)
    for s in range(0, n, chunk):
        dist, idx = tree.query(xyz[s:s + chunk], k=k, workers=-1)
        P = xyz[idx]                                   # [m, k, 3]
        P = P - P.mean(axis=1, keepdims=True)
        C = np.einsum("mki,mkj->mij", P, P) / k
        w, v = np.linalg.eigh(C)                       # ascending eigenvalues
        normals[s:s + chunk] = v[:, :, 0]
        variation[s:s + chunk] = w[:, 0] / np.maximum(w.sum(axis=1), 1e-30)
        radius[s:s + chunk] = dist[:, -1]
    return normals, variation, radius


def visible_points(xyz, R, t, model_name, params, fx, fy, cx, cy, w, h, cell_px, margin):
    """Indices, pixel coordinates (COLMAP: pixel centres at +0.5) and camera-frame
    positions of the points that are visible: nearest per cell, and not behind a
    point that is more than `margin` closer in a neighbouring cell."""
    Xc = xyz @ R.T + t
    z = Xc[:, 2]
    front = np.nonzero(z > 1e-6)[0]
    x, y = Xc[front, 0] / z[front], Xc[front, 1] / z[front]
    # Only points near the field of view: far outside, a radial polynomial can fold
    # points back into the image.
    near = (np.abs(fx * x + cx - 0.5 * w) <= w) & (np.abs(fy * y + cy - 0.5 * h) <= h)
    front, x, y = front[near], x[near], y[near]
    xd, yd = distort(x, y, model_name, params)
    zf = z[front]
    u = fx * xd + cx
    v = fy * yd + cy
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    sel, u, v, zf = front[ok], u[ok], v[ok], zf[ok]
    if len(sel) == 0:
        return sel, u, v, np.zeros((0, 3))
    gw, gh = (w + cell_px - 1) // cell_px, (h + cell_px - 1) // cell_px
    cell = (v // cell_px).astype(np.int64) * gw + (u // cell_px).astype(np.int64)
    order = np.lexsort((zf, cell))
    first = np.ones(len(order), bool)
    first[1:] = cell[order][1:] != cell[order][:-1]
    near = order[first]
    zgrid = np.full(gh * gw, np.inf, np.float32)
    zgrid[cell[near]] = zf[near]
    zmin = cv2.erode(zgrid.reshape(gh, gw), np.ones((3, 3), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=float(np.inf)).reshape(-1)
    near = near[zf[near] <= (1.0 + margin) * zmin[cell[near]]]
    return sel[near], u[near], v[near], Xc[sel[near]]


# --------------------------------------------------------------------------
# Reference normals from depth maps
# --------------------------------------------------------------------------

DEPTH_EXTS = (".png", ".npy", ".tif", ".tiff")


def load_depth(path):
    """Depth as float32 (0 = unknown), as fuse_depth_points._load_depth reads it: uint16
    images are millimetres, float images and .npy as stored. The unit doesn't matter
    here: normals don't change with the depth scale."""
    if path.lower().endswith(".npy"):
        d = np.load(path).astype(np.float32)
    else:
        raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            return None
        if raw.ndim == 3:
            raw = raw[:, :, 0]
        d = raw.astype(np.float32) / (1000.0 if raw.dtype == np.uint16 else 1.0)
    d = np.squeeze(d)
    if d.ndim != 2:
        return None
    d[~np.isfinite(d) | (d < 0)] = 0.0
    return d


def index_depth_maps(depth_dir):
    """{key: path} of the depth maps under depth_dir. A map's keys are its path relative
    to depth_dir without the extension, and the same with '/' replaced by '_': depth/
    mirrors the image folders (depth/face_iphone/scan_000.png), while the model's image
    names are flattened for gsplat (face_iphone_scan_000.jpg). Keys that more than one
    file would match are dropped."""
    found, ambiguous = {}, set()
    for root, _, files in os.walk(depth_dir):
        for f in sorted(files):
            if not f.lower().endswith(DEPTH_EXTS):
                continue
            path = os.path.join(root, f)
            stem = os.path.splitext(os.path.relpath(path, depth_dir).replace("\\", "/"))[0]
            for key in {stem, stem.replace("/", "_")}:
                if key in found and found[key] != path:
                    ambiguous.add(key)
                found.setdefault(key, path)
    for key in ambiguous:
        found.pop(key)
    return found


def find_depth_map(index, image_name):
    stem = os.path.splitext(image_name)[0].replace("\\", "/")
    for key in (stem, stem.replace("/", "_")):
        if key in index:
            return index[key]
    return None


def resample_depth(z, size_wh):
    """z resized to size_wh without mixing in unknown (0) pixels: area averaging when
    shrinking, bilinear when enlarging; pixels with less than 75% known support -> 0."""
    w, h = size_wh
    if z.shape == (h, w):
        return z
    known = (z > 0).astype(np.float32)
    interp = cv2.INTER_AREA if (w <= z.shape[1] and h <= z.shape[0]) else cv2.INTER_LINEAR
    num = cv2.resize(z * known, (w, h), interpolation=interp)
    den = cv2.resize(known, (w, h), interpolation=interp)
    return np.where(den >= 0.75, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)


def undistort(xd, yd, model_name, p, iters=20):
    """Inverse of distort() by fixed-point iteration (as COLMAP inverts its models)."""
    if model_name in ("SIMPLE_PINHOLE", "PINHOLE"):
        return xd, yd
    x, y = xd.copy(), yd.copy()
    for _ in range(iters):
        ex, ey = distort(x, y, model_name, p)
        x, y = x + (xd - ex), y + (yd - ey)
    return x, y


def _shift(a, dy, dx):
    """a moved by (dy, dx) pixels; uncovered pixels are 0 / False."""
    out = np.zeros_like(a)
    h, w = a.shape[:2]
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        a[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def depth_reference(z, model_name, params, fx, fy, cx, cy, W, H, window=11, edge_rel=0.05,
                    smooth_angle=10.0):
    """Reference normals from a z-depth map z [h, w] at the working size (0 = unknown);
    intrinsics and distortion at the full image size W x H (COLMAP pixel centres).

    The depth is back-projected and averaged over window x window pixels, leaving out
    the band around depth discontinuities (3x3 depth spread > edge_rel x depth, grown by
    window/2 pixels, so no window mixes the two sides). The normal is the cross product
    of the central differences of the averaged points; it is a reference where at least
    half the window has depth and at least three of the normals window/2 pixels away
    (up, down, left, right) exist and are within smooth_angle degrees of it: the surface
    is smooth and the depth not too noisy at that scale.
    -> (normals [h, w, 3] float32, OpenCV camera frame, facing the camera;
        valid [h, w] bool; edge [h, w] bool, the pixels at a discontinuity, without
        the band)"""
    window = max(3, int(window) | 1)
    h, w = z.shape
    z = z.astype(np.float32)
    known = z > 0
    u = (np.arange(w, dtype=np.float64) + 0.5) * (W / w)
    v = (np.arange(h, dtype=np.float64) + 0.5) * (H / h)
    xd = np.broadcast_to(((u - cx) / fx)[None, :], (h, w))
    yd = np.broadcast_to(((v - cy) / fy)[:, None], (h, w))
    x, y = undistort(np.array(xd), np.array(yd), model_name, params)

    k3 = np.ones((3, 3), np.uint8)
    zmax = cv2.dilate(z, k3)
    zmin = cv2.erode(np.where(known, z, np.float32(np.inf)).astype(np.float32), k3)
    jump_px = known & (zmax - zmin > edge_rel * z)
    jump = cv2.dilate(jump_px.astype(np.uint8), np.ones((window, window), np.uint8)) > 0
    use = (known & ~jump).astype(np.float32)

    P = np.stack([x * z, y * z, z], axis=-1).astype(np.float32)
    box = dict(ddepth=-1, ksize=(window, window), normalize=False, borderType=cv2.BORDER_CONSTANT)
    den = cv2.boxFilter(use, **box)
    Ps = np.stack([cv2.boxFilter(P[..., i] * use, **box) for i in range(3)], axis=-1)
    Ps /= np.maximum(den, 1e-6)[..., None]
    support = (den >= 0.5 * window * window) & ~jump

    tu = np.zeros_like(Ps)
    tv = np.zeros_like(Ps)
    tu[:, 1:-1] = Ps[:, 2:] - Ps[:, :-2]
    tv[1:-1, :] = Ps[2:, :] - Ps[:-2, :]
    n = np.cross(tv, tu)
    norm = np.linalg.norm(n, axis=2)
    n /= np.maximum(norm, 1e-12)[..., None]
    n[(n * Ps).sum(axis=2) > 0] *= -1                 # face the camera
    # Central differences need the neighbours' averages too.
    base = (cv2.erode(support.astype(np.uint8), k3) > 0) & (norm > 0)
    s = window // 2
    cos_min = np.cos(np.radians(smooth_angle))
    n_ok = np.zeros((h, w), np.int8)
    n_bad = np.zeros((h, w), np.int8)
    for dy, dx in ((s, 0), (-s, 0), (0, s), (0, -s)):
        nb = _shift(base, dy, dx)
        agree = (n * _shift(n, dy, dx)).sum(axis=2) >= cos_min
        n_ok += nb & agree
        n_bad += nb & ~agree
    valid = base & (n_ok >= 3) & (n_bad == 0)
    return n.astype(np.float32), valid, jump_px


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------

def verify(N, ref_rc, ref_n, keep, max_angle, radius, unverified_weight):
    """N [h, w, 3] prior normals; ref_rc [M, 2] (row, col) of reference points at the
    working size, ref_n [M, 3] their normals (same frame, facing the camera); keep
    [h, w] bool or None. -> weight [h, w] float32 and stats."""
    from scipy.ndimage import distance_transform_edt
    h, w = N.shape[:2]
    weight = np.full((h, w), float(unverified_weight), np.float32)
    verified = np.zeros((h, w), bool)
    stats = {"points": int(len(ref_rc))}
    if len(ref_rc):
        ref_mask = np.zeros((h, w), bool)
        raster = np.zeros((h, w, 3), np.float32)
        r, c = ref_rc[:, 0], ref_rc[:, 1]
        ref_mask[r, c] = True
        raster[r, c] = ref_n
        dist, (ri, ci) = distance_transform_edt(~ref_mask, return_indices=True)
        near_n = raster[ri, ci]
        cos_px = np.clip((N * near_n).sum(axis=2), -1.0, 1.0)
        close = dist <= radius
        agree_px = cos_px >= np.cos(np.radians(max_angle))
        weight[close] = agree_px[close].astype(np.float32)
        verified = close & agree_px
        ang_pts = np.degrees(np.arccos(np.clip((N[r, c] * ref_n).sum(axis=1), -1.0, 1.0)))
        stats.update(median_angle=float(np.median(ang_pts)),
                     agree=float(np.mean(ang_pts <= max_angle)),
                     angles=ang_pts)
        stats["near_fraction"] = float(close.mean())
    no_prediction = np.linalg.norm(N, axis=2) < 0.5
    weight[no_prediction] = 0.0
    verified &= ~no_prediction
    if keep is not None:
        weight[~keep] = 0.0
        verified &= keep
    stats["verified"] = float(verified.mean())
    return weight, stats


def verify_dense(N, ref_n, ref_valid, edge, keep, max_angle, unverified_weight, rng, sample=2000,
                 veto_angle=None):
    """Per-pixel check of the prior normals N [h, w, 3] against reference normals from a
    depth map (depth_reference). Weight 1 where they agree (within max_angle), 0 where
    they disagree by more than veto_angle (default max_angle) and on the depth
    discontinuities themselves (edge), unverified_weight everywhere else: no reference
    (no depth, the smoothing band next to a discontinuity, curved or noisy depth) or a
    disagreement between max_angle and veto_angle.
    -> weight [h, w] float32, stats (with up to `sample` angles), (rc, normals) of the
    sampled reference pixels for the flip diagnostic."""
    h, w = N.shape[:2]
    veto_angle = max_angle if veto_angle is None else max(veto_angle, max_angle)
    weight = np.full((h, w), float(unverified_weight), np.float32)
    cos_px = np.clip((N * ref_n).sum(axis=2), -1.0, 1.0)
    agree_px = cos_px >= np.cos(np.radians(max_angle))
    veto_px = cos_px < np.cos(np.radians(veto_angle))
    weight[ref_valid & agree_px] = 1.0
    weight[ref_valid & veto_px] = 0.0
    weight[edge & ~ref_valid] = 0.0
    verified = ref_valid & agree_px
    rr, cc = np.nonzero(ref_valid)
    stats = {"points": int(len(rr)), "near_fraction": float(ref_valid.mean())}
    probe = (np.zeros((0, 2), np.int64), np.zeros((0, 3), np.float32))
    if len(rr):
        ang = np.degrees(np.arccos(cos_px[rr, cc]))
        stats.update(median_angle=float(np.median(ang)), agree=float(np.mean(ang <= max_angle)))
        if len(rr) > sample:
            pick = rng.choice(len(rr), sample, replace=False)
            rr, cc, ang = rr[pick], cc[pick], ang[pick]
        stats["angles"] = ang
        probe = (np.stack([rr, cc], axis=1), ref_n[rr, cc])
    no_prediction = np.linalg.norm(N, axis=2) < 0.5
    weight[no_prediction] = 0.0
    verified &= ~no_prediction
    if keep is not None:
        weight[~keep] = 0.0
        verified &= keep
    stats["verified"] = float(verified.mean())
    return weight, stats, probe


def flip_diagnostic(N_list, rc_list, n_list):
    """Median angle between the reference normals and the predicted normals for each
    sign flip of the predictions' axes."""
    out = {}
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                s = np.array([sx, sy, sz], np.float32)
                a = [np.degrees(np.arccos(np.clip((N[rc[:, 0], rc[:, 1]] * s * n).sum(axis=1), -1, 1)))
                     for N, rc, n in zip(N_list, rc_list, n_list) if len(rc)]
                if a:
                    out[f"{sx:+d}{sy:+d}{sz:+d}"] = float(np.median(np.concatenate(a)))
    return out


def encode_rgba(N, weight):
    rgb = np.clip(np.round((N + 1.0) * 127.5), 0, 255).astype(np.uint8)
    a = np.clip(np.round(weight * 255.0), 0, 255).astype(np.uint8)
    return np.dstack([rgb, a])


def read_keep(masks_dir, name, size_wh):
    """Keep-mask (white = keep) for image `name`, resized to size_wh, or None."""
    if not masks_dir or not os.path.isdir(masks_dir):
        return None
    stem = os.path.splitext(name)[0]
    for cand in (name + ".png", stem + ".png", name):
        p = os.path.join(masks_dir, cand)
        if os.path.isfile(p):
            m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if m is not None:
                return cv2.resize(m, size_wh, interpolation=cv2.INTER_NEAREST) > 127
    return None


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="COLMAP model gsplat trains on (sparse/0)")
    ap.add_argument("--images", required=True, help="Images folder of that model")
    ap.add_argument("--masks", default="", help="Keep-masks (white = keep), optional")
    ap.add_argument("--depths", default="",
                    help="Depth maps (depth/ or depth_images/: <image path without extension>.png, "
                         "uint16 mm, or .npy/.tif). Images with a depth map are checked per pixel "
                         "against it; the others against the cloud. Optional")
    ap.add_argument("--out", required=True,
                    help="Output folder; gsplat (patch 6) reads <data dir>/normal_priors/")
    ap.add_argument("--max-angle", type=float, default=25.0,
                    help="A predicted normal is kept within this many degrees of the reference normal")
    ap.add_argument("--verify-radius", type=float, default=16.0,
                    help="Cloud reference points verify pixels up to this many (training-image) pixels away")
    ap.add_argument("--unverified-weight", type=float, default=0.5,
                    help="Weight of the predicted normals where nothing checks them: no depth or cloud "
                         "reference nearby (0 = only verified pixels)")
    ap.add_argument("--depth-window", type=int, default=11,
                    help="Depth maps: smoothing window and normal scale, in working-size pixels")
    ap.add_argument("--depth-edge", type=float, default=0.05,
                    help="Depth maps: a 3x3 depth spread above this fraction of the depth is a discontinuity")
    ap.add_argument("--depth-smooth-angle", type=float, default=10.0,
                    help="Depth maps: a reference needs normals half a window away within this many degrees")
    ap.add_argument("--depth-veto-angle", type=float, default=0.0,
                    help="Depth maps: weight 0 only above this disagreement; between --max-angle and this, "
                         "--unverified-weight (0 = --max-angle: every disagreement gets 0)")
    ap.add_argument("--depth-max-spread", type=float, default=1.3,
                    help="Depth maps: not used when model depth / map depth at the model's points spreads "
                         "more than this (p75/p25), e.g. a rotated map (as fuse_depth_points)")
    ap.add_argument("--max-side", type=int, default=1024,
                    help="Working size (long side) for the normal model and the maps")
    ap.add_argument("--knn", type=int, default=32, help="Neighbours for the point normals")
    ap.add_argument("--max-variation", type=float, default=0.12,
                    help="Reference points must be this planar (smallest PCA eigenvalue / sum)")
    ap.add_argument("--max-radius-rel", type=float, default=0.03,
                    help="Reference points' neighbourhood radius limit, as a fraction of the scene depth")
    ap.add_argument("--max-radius-spacing", type=float, default=1.5,
                    help="... or as a multiple of the cloud's median neighbourhood radius, whichever "
                         "limit is larger")
    ap.add_argument("--max-points", type=int, default=1_000_000, help="Use at most this many points3D")
    ap.add_argument("--cell-px", type=int, default=8, help="Z-buffer cell size (training-image pixels)")
    ap.add_argument("--occlusion-margin", type=float, default=0.05)
    ap.add_argument("--fail-angle", type=float, default=45.0,
                    help="Keep nothing if the pooled median prediction-to-cloud angle is above this")
    ap.add_argument("--min-verified", type=float, default=0.01,
                    help="status ok needs at least this mean fraction of verified pixels")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--limit-images", type=int, default=0, help="Only the first N images (testing)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    args.max_side = max(32, args.max_side)

    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    report = {"status": "failed", "reason": "", "settings": {k: v for k, v in vars(args).items()}, "images": []}

    def finish(status, reason, code=0):
        report.update(status=status, reason=reason, seconds=round(time.time() - t0, 1))
        with open(os.path.join(args.out, "report.json"), "w") as f:
            json.dump(report, f, indent=1)
        log(f"{status}: {reason}")
        return code

    cameras, images, xyz = read_model(args.model)
    images = sorted(images, key=lambda x: x[0])
    if args.limit_images > 0:
        images = images[:args.limit_images]
    log(f"model {args.model}: {len(cameras)} cameras, {len(images)} images, {len(xyz):,} points")
    if len(xyz) < 100:
        return finish("skipped", f"only {len(xyz)} points3D: nothing to check the normals against")
    rng = np.random.default_rng(args.seed)
    if len(xyz) > args.max_points:
        xyz = xyz[np.sort(rng.choice(len(xyz), args.max_points, replace=False))]
        log(f"using {len(xyz):,} random points")

    t1 = time.time()
    normals, variation, radius = point_normals(xyz, args.knn)
    # Scene depth (the radius limit is relative to it): median depth of the points in front
    # of the first 20 cameras
    depths = []
    for name, cid, R, t in images[:20]:
        Xc = xyz @ R.T + t
        z = Xc[:, 2]
        depths.append(np.median(z[z > 0]) if (z > 0).any() else np.nan)
    scene_depth = float(np.nanmedian(depths)) if np.isfinite(depths).any() else float(np.median(radius))
    # A neighbourhood much wider than the cloud's usual one means sparse points; a fixed
    # fraction of the scene depth alone rejects every point of a fine voxel grid in a
    # close-range scan (1 cm voxels give ~3-4 cm 32-NN radii; 3% of 0.5 m is 1.5 cm).
    median_radius = float(np.median(radius))
    max_radius = max(args.max_radius_rel * scene_depth, args.max_radius_spacing * median_radius)
    planar = (variation <= args.max_variation) & (radius <= max_radius)
    report.update(points=int(len(xyz)), reference_points=int(planar.sum()), scene_depth=scene_depth,
                  median_radius=median_radius, max_radius=max_radius)
    log(f"point normals in {time.time() - t1:.0f} s: {planar.sum():,} of {len(xyz):,} points are planar "
        f"reference points (variation <= {args.max_variation}, {args.knn}-NN radius <= {max_radius:.4g}: the "
        f"larger of {args.max_radius_rel} x scene depth {scene_depth:.4g} and {args.max_radius_spacing} x "
        f"median radius {median_radius:.4g})")
    depth_index = index_depth_maps(args.depths) if args.depths and os.path.isdir(args.depths) else {}
    n_depth = sum(find_depth_map(depth_index, name) is not None for name, _, _, _ in images)
    report["images_with_depth_map"] = n_depth
    if args.depths:
        log(f"depth maps for {n_depth} of {len(images)} images in {args.depths}; the other images are "
            f"checked against the cloud")
    if planar.sum() < 100 and n_depth == 0:
        return finish("skipped", f"only {int(planar.sum())} planar reference points in the cloud "
                                 f"and no depth maps")

    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from mono_normals import MODEL_NAME, MoGe2Normals
        report["normal_model"] = MODEL_NAME
        predict = MoGe2Normals(args.device)
    except Exception as e:  # moge not installed, or the weights could not be downloaded
        return finish("failed", f"the normal model could not be loaded: {type(e).__name__}: {e}", code=1)
    log(f"{MODEL_NAME} loaded on {predict.device}")

    pooled, probe = [], {"N": [], "rc": [], "n": []}
    written = []

    def disagreement():
        """finish("failed") with the maps deleted when the predicted and the reference
        normals disagree on most points (pooled median angle above --fail-angle), else None."""
        all_a = np.concatenate(pooled) if pooled else np.zeros(0)
        if len(all_a) < 500 or np.median(all_a) <= args.fail_angle:
            return None
        diag = flip_diagnostic(probe["N"], probe["rc"], probe["n"])
        report["flip_diagnostic"] = diag
        for p in written:
            os.remove(p)
        return finish("failed", f"the predicted normals disagree with the reference normals (depth maps "
                                f"or cloud): median angle {np.median(all_a):.1f} deg over {len(all_a)} references "
                                f"(> {args.fail_angle}); per axis flip: {diag}")

    for k, (name, cid, R, t) in enumerate(images):
        model_name, W, H, params = cameras[cid]
        entry = {"image": name}
        if model_name not in SUPPORTED_MODELS:
            entry["skipped"] = f"{model_name} camera"
            report["images"].append(entry)
            continue
        path = os.path.join(args.images, name)
        img = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if img is None:
            entry["skipped"] = "image not readable"
            report["images"].append(entry)
            continue
        fx, fy, cx, cy, distorted = intrinsics(model_name, params)
        if img.shape[:2] != (H, W):
            # gsplat scales K by the image / camera size ratio; do the same, but only
            # for a uniform scale (a different aspect ratio means a different image).
            rw, rh = img.shape[1] / W, img.shape[0] / H
            if abs(rw / rh - 1.0) > 0.01:
                entry["skipped"] = f"image is {img.shape[1]}x{img.shape[0]}, camera {W}x{H}"
                report["images"].append(entry)
                continue
            fx, cx, fy, cy = fx * rw, cx * rw, fy * rh, cy * rh
            H, W = img.shape[:2]
        s = min(1.0, args.max_side / max(W, H))
        ws, hs = max(1, int(round(W * s))), max(1, int(round(H * s)))
        sx, sy = ws / W, hs / H
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if (ws, hs) != (W, H):
            rgb = cv2.resize(rgb, (ws, hs), interpolation=cv2.INTER_AREA)
        N, surface = predict(rgb)                     # no surface (sky): weight 0
        keep = read_keep(args.masks, name, (ws, hs))
        keep = surface if keep is None else keep & surface

        vis_idx, vis_u, vis_v, vis_Xc = visible_points(xyz, R, t, model_name, params, fx, fy, cx, cy,
                                                       W, H, args.cell_px, args.occlusion_margin)
        # Images with a depth map (e.g. the PromptDA-enhanced LiDAR depth): every pixel is
        # checked against the normals of the depth itself, not only the pixels near planar
        # cloud points.
        st = None
        depth_path = find_depth_map(depth_index, name) if depth_index else None
        if depth_path:
            d = load_depth(depth_path)
            reason = None
            if d is None or not (d > 0).any():
                reason = "unreadable or empty"
            elif abs((d.shape[1] / d.shape[0]) / (W / H) - 1.0) > 0.02:
                reason = f"{d.shape[1]}x{d.shape[0]} map for a {W}x{H} image"
            else:
                di = np.clip((vis_v * d.shape[0] / H).astype(np.int64), 0, d.shape[0] - 1)
                dj = np.clip((vis_u * d.shape[1] / W).astype(np.int64), 0, d.shape[1] - 1)
                dz = d[di, dj]
                ratio = vis_Xc[dz > 0, 2] / dz[dz > 0]
                if len(ratio) < 30:  # as fuse_depth_points: a map that can't be checked isn't used
                    reason = f"only {len(ratio)} model points to check it against"
                else:
                    p25, p75 = np.percentile(ratio, [25, 75])
                    if p25 <= 0 or p75 / p25 > args.depth_max_spread:
                        reason = f"disagrees with the model's points (spread {p75 / max(p25, 1e-12):.2f})"
            if reason:
                entry["depth"] = f"not used: {reason}"
            else:
                ref_n, ref_valid, edge = depth_reference(
                    resample_depth(d, (ws, hs)), model_name, params, fx, fy, cx, cy, W, H,
                    window=args.depth_window, edge_rel=args.depth_edge,
                    smooth_angle=args.depth_smooth_angle)
                weight, st, (rc, n_cam) = verify_dense(N, ref_n, ref_valid, edge, keep, args.max_angle,
                                                       args.unverified_weight, rng,
                                                       veto_angle=args.depth_veto_angle)
                entry["reference"] = "depth"
                entry["depth"] = os.path.relpath(depth_path, args.depths)
        if st is None:
            ref = planar[vis_idx]
            idx, u, v, Xc = vis_idx[ref], vis_u[ref], vis_v[ref], vis_Xc[ref]
            n_cam = (normals[idx].astype(np.float64) @ R.T).astype(np.float32)  # world -> camera
            flip = (n_cam * Xc).sum(axis=1) > 0           # point away from the camera -> flip
            n_cam[flip] *= -1
            rows = np.clip((v * sy).astype(np.int64), 0, hs - 1)
            cols = np.clip((u * sx).astype(np.int64), 0, ws - 1)
            rc = np.stack([rows, cols], axis=1)
            weight, st = verify(N, rc, n_cam, keep, args.max_angle, args.verify_radius * s,
                                args.unverified_weight)
            entry["reference"] = "cloud"
        if "angles" in st:
            pooled.append(st.pop("angles"))
        if len(probe["N"]) < 5 and len(rc):
            probe["N"].append(N)
            probe["rc"].append(rc)
            probe["n"].append(n_cam)
        out_path = os.path.join(args.out, name + ".png")
        os.makedirs(os.path.dirname(out_path) or args.out, exist_ok=True)
        rgba = encode_rgba(N, weight)
        cv2.imwrite(out_path, rgba[..., [2, 1, 0, 3]])  # OpenCV writes BGRA
        written.append(out_path)
        st["weighted"] = float((weight > 0).mean())
        entry.update({key: (round(val, 4) if isinstance(val, float) else val) for key, val in st.items()})
        entry["size"] = [ws, hs]
        if distorted:
            entry["note"] = f"{model_name}: points projected with the distortion"
        report["images"].append(entry)
        if k < 3 or (k + 1) % 50 == 0 or k + 1 == len(images):
            what = "pixels (depth map)" if entry["reference"] == "depth" else "points (cloud)"
            log(f"{k + 1}/{len(images)} {name}: {st['points']} reference {what}, median angle "
                f"{st.get('median_angle', float('nan')):.1f} deg, {100 * st['verified']:.1f}% of pixels verified, "
                f"{100 * st['weighted']:.1f}% with a weight")

        # After the first images: stop early if the predictions and the cloud disagree
        # everywhere (a convention or calibration problem), instead of running the
        # model on every image.
        if len(written) == 5:
            failed = disagreement()
            if failed is not None:
                return failed

    if not written:
        return finish("skipped", "no image could be processed")
    failed = disagreement()
    if failed is not None:
        return failed
    all_a = np.concatenate(pooled) if pooled else np.zeros(0)
    report["flip_diagnostic"] = flip_diagnostic(probe["N"], probe["rc"], probe["n"]) if probe["N"] else {}
    done = [e for e in report["images"] if "verified" in e]
    report.update(median_angle=float(np.median(all_a)) if len(all_a) else None,
                  agree=float(np.mean(all_a <= args.max_angle)) if len(all_a) else None,
                  mean_verified=float(np.mean([e["verified"] for e in done])) if done else 0.0,
                  mean_weighted=float(np.mean([e["weighted"] for e in done])) if done else 0.0,
                  checked_against_depth=sum(e.get("reference") == "depth" for e in done),
                  written=len(written))
    if report["mean_verified"] < args.min_verified:
        return finish("skipped", f"only {100 * report['mean_verified']:.2f}% of pixels verified on average "
                                 f"(too few depth or planar cloud references in view)")
    return finish("ok", f"{len(written)} normal maps ({report['checked_against_depth']} checked against their "
                        f"depth maps, {len(done) - report['checked_against_depth']} against the cloud); median "
                        f"angle to the reference normals {report['median_angle']:.1f} deg, "
                        f"{100 * report['agree']:.0f}% of references within {args.max_angle} deg; on average "
                        f"{100 * report['mean_verified']:.1f}% of pixels verified, "
                        f"{100 * report['mean_weighted']:.1f}% with a weight "
                        f"(unverified weight {args.unverified_weight:g})")


if __name__ == "__main__":
    sys.exit(main())
