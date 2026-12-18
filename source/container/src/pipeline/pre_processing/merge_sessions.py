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

"""Merge capture sessions of neighbouring areas into one COLMAP model.

An area is whatever one capture session covers: a room, a corridor, a bay of a warehouse, a
section of a plant floor. Each session is a COLMAP model with metric poses and a LiDAR point
cloud, e.g. one AtlasMobile (ARKit) export per area: <session>/colmap/{images, masks, depths,
sparse/0}. ARKit starts every session in its own world frame, so the sessions are first
registered to each other from what they both saw (capture each area so that it sees part of its
neighbour, e.g. look back through the doorway or opening between them). The result is one model
in the frame of a reference session, which the pipeline then trains as a single splat (with
BUNDLE_ADJUST_COLMAP_MODEL the poses of all areas are refined together).

Registration, for every pair of sessions:
1. Images with a depth map: ARKit depth maps (depths/<scan>_depth[_smoothed].bin, the
   iPhone images of an AtlasMobile export). A session without them uses all its images
   with depth rendered from its points3D.
2. SIFT features (OpenCV, RootSIFT) at --long-side pixels. Image retrieval with VLAD
   vectors of the features picks, for every image, the --top-k most similar images of
   the other sessions.
3. Those pairs are matched (mutual nearest neighbours with a ratio test, on the GPU when
   torch has CUDA) and verified with a fundamental matrix (MAGSAC). Each inlier match
   is lifted to 3D in both sessions with the image's depth and pose, which gives
   3D-3D correspondences between the two world frames.
4. RANSAC on the correspondences, then least squares on the inliers. ARKit worlds share
   gravity (world y), so when the cameras of both sessions of a pair agree on that axis the
   transform is a rotation about it plus a translation (4 degrees of freedom); otherwise a
   full rigid transform. Scale is kept at 1 (metric sessions); the similarity scale is only
   reported.
5. Checks: enough inlier correspondences from several image pairs and images, spread
   over more than a small spot; the cross-session matches triangulated with the
   aligned poses must reproject well; and seen from either session's depth maps, the
   other session's points must not float in front of the surfaces it measured (free
   space). A transform that fails is not used.

Sessions are joined along a spanning tree of the accepted registrations (most inliers
first) from the reference (--reference, default: the session with the most images). The
merged model keeps every session's cameras and rigs (new IDs), moves its frames and
points into the reference frame, and renames its files with the session name in front of
the file name (face_iphone/scan_000.jpg -> face_iphone/lab_scan_000.jpg, depth map
depths/lab_scan_000_depth_smoothed.bin, mask masks/face_iphone/lab_scan_000.png), so names
stay unique and depth maps still pair with their image by file stem. Other session files
(raw/, rig_config.json, ...) are not carried over. The output has the layout of a single
AtlasMobile export (<output>/colmap/...), so it can be zipped and uploaded as one. The report
(colmap/merge_sessions/report.json) holds the transforms and checks; plan.png next to it is
a plan view of the walls of all sessions in the merged frame.

Site mode (--per-area): instead of one model, every session stays its own area dataset with its
own layout and file names, in <site>/areas/<name>/, moved into one shared site frame. Areas are
then trained one by one (main.py sees site_area.json and keeps the site frame), and
post_processing/assemble_site.py puts their splats together, so an area can be re-captured and
retrained without touching the others: running --per-area again on an existing site adds new
areas, and a session with an area's name replaces that area. Areas already in the site never
move; new ones are registered to them. --bundle-adjust refines each new area on its own first
(the pipeline's bundle adjustment), because that rescales an area's ARKit camera path to its
LiDAR (5% and 9% on two AtlasMobile sessions) and would move an area registered before it.
site.json holds every area's transform, registration, floor height and level: floors more than
1 m apart are different levels (areas on different levels join through a capture that sees
both, e.g. of the stairs or a ramp), with a plan view per level (plan_level<k>.png).
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

TAG = "[Merge-Sessions]"
_BAM = None


def bam():
    """The bundle adjustment step's LiDAR helpers (same folder). Imported on first use, so main.py
    can import find_sessions without them: importing bundle_adjust_model sets OPENBLAS_NUM_THREADS=1,
    which every later step started by main.py would inherit."""
    global _BAM
    if _BAM is None:
        try:
            import bundle_adjust_model
        except ImportError:
            sys.path.append(os.path.dirname(os.path.abspath(__file__)))
            import bundle_adjust_model
        _BAM = bundle_adjust_model
    return _BAM

# Registration settings
LONG_SIDE = 1600          # image size for the features (long side, px)
NUM_FEATURES = 4000       # SIFT features per image
VLAD_CLUSTERS = 64
TOP_K = 8                 # retrieved images of the other sessions per image
RATIO = 0.8               # descriptor ratio test
MIN_PAIR_MATCHES = 20     # verified matches for an image pair to be used
RANSAC_TAU = 0.05         # m, RANSAC inlier distance between the two 3D lifts
INLIER_TAU = 0.03         # m, final inlier distance
MAX_DEPTH = 6.0           # m, depth range used for lifting
# Acceptance of a registration
MIN_INLIERS = 150
MIN_SUPPORT_PAIRS = 5     # image pairs with at least 5 inlier correspondences
MIN_SUPPORT_IMAGES = 3    # distinct images per session among them
MIN_SPREAD = 0.25         # m, second principal spread of the inlier points
MAX_REPROJ_DEG = 0.5      # median angular reprojection error of the triangulated matches
# Free space: the share of the other session's points (that land on or in front of a measured
# surface) in front of it may be at most the larger of these two. Clutter makes this noisy: a
# cluttered lab's own cloud scored 16% against its own depth maps (thin chair legs, cables,
# grazing floor), the right transform to the next area 19% / 25%, and the same transform turned
# by 3 deg 46-52%, by 10-30 deg 69-80%, shifted by 30 cm 60-76%.
MAX_FREE_SPACE = 0.45
FREE_SPACE_MARGIN = 0.30  # above the session's own share
MIN_FREE_SPACE_POINTS = 1000  # fewer points on or in front of the surfaces: no verdict
FREE_SPACE_MAX_DEPTH = 3.5    # m; ARKit depth further away is too unreliable to judge by


def log(msg):
    print(f"{TAG} {msg}", flush=True)


class MergeError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Sessions
# --------------------------------------------------------------------------

def model_dir_of(dataset):
    for d in (os.path.join(dataset, "sparse", "0"), os.path.join(dataset, "sparse")):
        if any(os.path.isfile(os.path.join(d, f)) for f in ("cameras.bin", "cameras.txt")):
            return d
    return None


def session_dataset(path):
    """The folder holding a session's images/ and sparse/ (the session folder or its colmap/), or None."""
    for d in (os.path.join(path, "colmap"), path):
        if os.path.isdir(os.path.join(d, "images")) and model_dir_of(d):
            return d
    return None


def find_sessions(root):
    """[(folder name, path)] of the session folders directly under root, each with its own COLMAP
    model and images, when there are at least two. A root that is a session itself (a single
    upload) gives []."""
    if not os.path.isdir(root) or session_dataset(root):
        return []
    out = []
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if os.path.isdir(p) and not d.startswith((".", "_")) and session_dataset(p):
            out.append((d, p))
    return out if len(out) >= 2 else []


def session_name(folder, taken):
    """Lower-case letters, digits and '-' (no '_', so '<name>_<stem>' splits unambiguously and
    no name ends another one after a '_'), without a trailing 'colmap'; unique."""
    n = re.sub(r"[^a-z0-9]+", "-", folder.lower()).strip("-")
    n = re.sub(r"-?colmap$", "", n).strip("-") or "session"
    base, k = n, 2
    while n in taken:
        n, k = f"{base}-{k}", k + 1
    taken.add(n)
    return n


def cam_from_world(img):
    return img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world


def has_pose(obj):
    hp = getattr(obj, "has_pose", True)
    return hp() if callable(hp) else bool(hp)


def spread(items, n):
    """At most n of items, evenly spaced from the first to the last. (items[::len // n][:n] drops
    the end of the list: the first 100 of 176 views.)"""
    items = list(items)
    if len(items) <= n:
        return items
    if n <= 1:
        return items[:max(n, 0)]
    return [items[k * (len(items) - 1) // (n - 1)] for k in range(n)]


def find_file(folder, rel, exts):
    """folder/<rel><ext> or folder/<rel without extension><ext> for the first ext that exists."""
    stem = os.path.splitext(rel)[0]
    for base in (rel, stem):
        for e in exts:
            p = os.path.join(folder, base + e)
            if os.path.isfile(p):
                return p
    return None


class Session:
    def __init__(self, name, path):
        import pycolmap
        self.name, self.path = name, path
        self.dataset = session_dataset(path)
        if self.dataset is None:
            raise MergeError(f"{path}: no images/ + sparse/ (or colmap/images + colmap/sparse)")
        self.model_dir = model_dir_of(self.dataset)
        try:
            self.rec = pycolmap.Reconstruction(self.model_dir)
        except (ValueError, RuntimeError, IndexError) as e:
            raise MergeError(f"session {name}: cannot read the COLMAP model in {self.model_dir} ({e})") from e
        self.image_dir = os.path.join(self.dataset, "images")
        self.mask_dir = next((d for d in (os.path.join(self.dataset, "masks"),) if os.path.isdir(d)), None)
        self.points = np.array([p.xyz for p in self.rec.points3D.values()], float).reshape(-1, 3)
        self.colors = np.array([p.color for p in self.rec.points3D.values()], np.uint8).reshape(-1, 3)
        self.depth_maps, self.rotation = {}, None
        self._find_depth_maps()
        posed = [i for i, im in self.rec.images.items() if has_pose(im)]
        if len(self.depth_maps) >= 10:
            self.reg_ids = sorted(self.depth_maps)
            self.depth_source = "depth maps"
        elif len(self.points) >= 1000:
            step = max(1, len(posed) // 400)
            self.reg_ids = sorted(posed)[::step]
            self.depth_source = "rendered from points3D"
        else:
            raise MergeError(f"session {name}: no depth maps (depths/*.bin) and no points3D to lift matches to 3D")
        self.feats = {}
        self._depth_cache = {}

    def _find_depth_maps(self):
        """ARKit depth maps paired with images, and their rotation to the image orientation (the one
        that reproduces the session's cloud, as in the bundle adjustment step)."""
        from scipy.spatial import cKDTree
        _, maps = bam().find_lidar_maps(self.dataset, self.rec)
        if not maps:
            return
        rotation = os.environ.get("LIDAR_DEPTH_ROTATION", "auto").lower()
        if rotation == "auto":
            cam = self.rec.images[maps[0][1]].camera
            rotation = "cw" if cam.height > cam.width else "none"
            if len(self.points):
                tree = cKDTree(self.points)
                scores = {}
                for r in ("cw", "ccw", "none"):
                    errs = []
                    for path, iid in spread(maps, 8):
                        c = self.rec.images[iid].camera
                        d = bam().load_lidar(path, c.width, c.height, r)
                        if d is None:
                            continue
                        X, _ = bam().backproject(self.rec, iid, d, MAX_DEPTH)
                        if len(X):
                            errs.append(np.median(tree.query(X[:: max(1, len(X) // 2000)])[0]))
                    scores[r] = float(np.median(errs)) if errs else np.inf
                rotation = min(scores, key=scores.get)
                if scores[rotation] > 0.10:
                    log(f"{self.name}: depth maps do not reproduce the point cloud "
                        f"({scores[rotation] * 100:.1f} cm); not using them")
                    return
        self.rotation = rotation
        self.depth_maps = {iid: path for path, iid in maps}

    def depth(self, iid):
        """(depth map in metres, valid mask) for a registration image: the ARKit map, or depth
        rendered from points3D at 1/8 of the image size. Valid: in range, no depth edge."""
        import cv2
        if iid in self._depth_cache:
            return self._depth_cache[iid]
        img = self.rec.images[iid]
        cam = img.camera
        if iid in self.depth_maps:
            d = bam().load_lidar(self.depth_maps[iid], cam.width, cam.height, self.rotation)
        else:
            d = render_depth(self.rec, iid, self.points, 8)
        if d is None:
            d = np.zeros((8, 8), np.float32)
        d = np.ascontiguousarray(d, np.float32)
        k = np.ones((3, 3), np.uint8)
        spread = cv2.dilate(d, k) - cv2.erode(d, k)
        ok = (d > 0.2) & (d < MAX_DEPTH) & (spread < 0.03 * d)
        if len(self._depth_cache) > 600:
            self._depth_cache.clear()
        self._depth_cache[iid] = (d, ok)
        return d, ok

    def lift(self, iid, xy):
        """World points of pixels xy (COLMAP convention, full resolution) of image iid from its
        depth (bilinear; all four neighbours valid). Returns (X, valid)."""
        img = self.rec.images[iid]
        cam = img.camera
        d, ok = self.depth(iid)
        dh, dw = d.shape
        u = xy[:, 0] * dw / cam.width - 0.5
        v = xy[:, 1] * dh / cam.height - 0.5
        j0 = np.clip(np.floor(u).astype(int), 0, dw - 2)
        i0 = np.clip(np.floor(v).astype(int), 0, dh - 2)
        fu, fv = np.clip(u - j0, 0, 1), np.clip(v - i0, 0, 1)
        z = (d[i0, j0] * (1 - fu) * (1 - fv) + d[i0, j0 + 1] * fu * (1 - fv)
             + d[i0 + 1, j0] * (1 - fu) * fv + d[i0 + 1, j0 + 1] * fu * fv)
        good = ok[i0, j0] & ok[i0, j0 + 1] & ok[i0 + 1, j0] & ok[i0 + 1, j0 + 1]
        nrm = np.asarray(cam.cam_from_img(np.asarray(xy, float)), float).reshape(-1, 2)
        Xc = np.c_[nrm * z[:, None], z]
        P = cam_from_world(img)
        R, t = np.asarray(P.rotation.matrix()), np.asarray(P.translation)
        return (Xc - t) @ R, good & np.isfinite(nrm).all(1)


def render_depth(rec, iid, points, factor):
    """z-depth of the nearest point of `points` per cell of 1/factor of the image size (0: none);
    single empty cells are filled from their nearest neighbour."""
    import cv2
    img = rec.images[iid]
    cam = img.camera
    P = cam_from_world(img)
    Xc = points @ np.asarray(P.rotation.matrix()).T + np.asarray(P.translation)
    Xc = Xc[(Xc[:, 2] > 0.1) & (Xc[:, 2] < MAX_DEPTH)]
    dw, dh = max(1, cam.width // factor), max(1, cam.height // factor)
    if not len(Xc):
        return np.zeros((dh, dw), np.float32)
    uv = np.asarray(cam.img_from_cam(Xc), float).reshape(-1, 2)
    j = np.floor(uv[:, 0] * dw / cam.width).astype(np.int64)
    i = np.floor(uv[:, 1] * dh / cam.height).astype(np.int64)
    k = (j >= 0) & (j < dw) & (i >= 0) & (i < dh) & np.isfinite(uv).all(1)
    zb = np.full(dh * dw, np.inf, np.float32)
    np.minimum.at(zb, i[k] * dw + j[k], Xc[k, 2].astype(np.float32))
    zb = zb.reshape(dh, dw)
    hole = ~np.isfinite(zb)
    filled = cv2.erode(np.where(hole, 1e9, zb).astype(np.float32), np.ones((3, 3), np.uint8))
    zb = np.where(hole & (filled < 1e8), filled, zb)
    zb[~np.isfinite(zb)] = 0.0
    return zb


# --------------------------------------------------------------------------
# Features, retrieval, matching
# --------------------------------------------------------------------------

def sift(path, mask_path, long_side, n_features):
    """RootSIFT features: (xy in COLMAP pixel coordinates at full resolution, uint8 descriptors)."""
    import cv2
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8)
    H, W = img.shape
    s = min(1.0, long_side / max(H, W))
    small = cv2.resize(img, (max(1, round(W * s)), max(1, round(H * s))), interpolation=cv2.INTER_AREA) \
        if s < 1 else img
    sx = small.shape[1] / W
    mask = None
    if mask_path:
        m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if m is not None and (m <= 127).any():
            mask = (cv2.resize(m, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
                    > 127).astype(np.uint8) * 255
    kp, desc = cv2.SIFT_create(nfeatures=n_features).detectAndCompute(small, mask)
    if desc is None or not len(kp):
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8)
    xy = (np.array([k.pt for k in kp], np.float32) + 0.5) / sx
    d = np.sqrt(desc / np.maximum(desc.sum(1, keepdims=True), 1e-9))
    return xy, np.round(d * 255).astype(np.uint8)


def extract_features(sessions, threads, long_side, n_features):
    import cv2
    old = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        for s in sessions:
            t0 = time.time()

            def job(iid, s=s):
                name = s.rec.images[iid].name
                mask = find_file(s.mask_dir, name, (".png",)) if s.mask_dir else None
                return iid, sift(os.path.join(s.image_dir, name), mask, long_side, n_features)

            with ThreadPoolExecutor(max(1, threads)) as ex:
                for iid, f in ex.map(job, s.reg_ids):
                    s.feats[iid] = f
            nk = [len(f[0]) for f in s.feats.values()]
            log(f"{s.name}: features for {len(s.reg_ids)} images ({s.depth_source}) in {time.time() - t0:.0f} s, "
                f"median {int(np.median(nk)) if nk else 0} per image")
    finally:
        cv2.setNumThreads(old)


def vlad_vectors(sessions, k, seed=0):
    """VLAD (intra-normalised, power-normalised) of every registration image's RootSIFT features."""
    import cv2
    rng = np.random.default_rng(seed)
    allf = [f[1] for s in sessions for f in s.feats.values() if len(f[1])]
    pool = np.concatenate(allf) if allf else np.zeros((0, 128), np.uint8)
    if len(pool) < k * 50:
        raise MergeError("too few features for image retrieval")
    sample = pool[rng.choice(len(pool), min(200_000, len(pool)), replace=False)].astype(np.float32) / 255
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1e-4)
    cv2.setRNGSeed(seed)
    _, _, centers = cv2.kmeans(sample, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    cn = (centers ** 2).sum(1)
    out = {}
    for s in sessions:
        for iid, (_, desc) in s.feats.items():
            v = np.zeros((k, 128), np.float32)
            if len(desc):
                d = desc.astype(np.float32) / 255
                lab = np.argmin(cn[None, :] - 2 * d @ centers.T, axis=1)
                np.add.at(v, lab, d - centers[lab])
                v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
            v = v.ravel()
            v = np.sign(v) * np.sqrt(np.abs(v))
            out[(s.name, iid)] = v / max(np.linalg.norm(v), 1e-9)
    return out


def candidate_pairs(sessions, vlad, top_k):
    """{(a, b): set((image a, image b))} for session indices a < b: every image's top_k most
    similar images among the other sessions."""
    keys = [(si, iid) for si, s in enumerate(sessions) for iid in s.reg_ids]
    V = np.stack([vlad[(sessions[si].name, iid)] for si, iid in keys])
    sess = np.array([si for si, _ in keys])
    pairs = {}
    for start in range(0, len(keys), 512):
        S = V[start:start + 512] @ V.T
        S[sess[start:start + 512, None] == sess[None, :]] = -2.0
        top = np.argsort(-S, axis=1)[:, :top_k]
        for r, row in enumerate(top):
            sa, ia = keys[start + r]
            for c in row:
                if S[r, c] <= -1.0:
                    continue
                sb, ib = keys[c]
                key, val = ((sa, sb), (ia, ib)) if sa < sb else ((sb, sa), (ib, ia))
                pairs.setdefault(key, set()).add(val)
    return pairs


class Matcher:
    """Mutual nearest neighbours with a ratio test on RootSIFT (cosine similarity), with torch on
    the GPU when available, else numpy."""

    def __init__(self, ratio):
        self.ratio = ratio
        self.torch, self.device = None, "numpy"
        try:  # torch is about twice as fast as numpy on the CPU too
            import torch
            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            pass

    def __call__(self, da, db):
        if not len(da) or not len(db):
            return np.zeros(0, int), np.zeros(0, int)
        r2 = self.ratio ** 2
        if self.torch is not None:
            t = self.torch
            dtype = t.float16 if self.device == "cuda" else t.float32
            A = t.from_numpy(da).to(self.device).to(dtype) / 255
            B = t.from_numpy(db).to(self.device).to(dtype) / 255
            S = (A @ B.T).float()
            s2, j2 = S.topk(min(2, S.shape[1]), dim=1)
            col = S.argmax(dim=0)
            j1 = j2[:, 0]
            rows = t.arange(len(da), device=S.device)
            sec = s2[:, 1] if s2.shape[1] > 1 else t.full_like(s2[:, 0], -1.0)
            keep = ((2 - 2 * s2[:, 0]) < r2 * (2 - 2 * sec)) & (col[j1] == rows)
            keep = keep.cpu().numpy()
            return np.nonzero(keep)[0], j1.cpu().numpy()[keep]
        A = da.astype(np.float32) / 255
        B = db.astype(np.float32) / 255
        S = A @ B.T
        rows = np.arange(len(A))
        j1 = S.argmax(1)
        s1 = S[rows, j1].copy()
        S[rows, j1] = -2.0
        s2 = S.max(1) if S.shape[1] > 1 else np.full(len(A), -1.0, np.float32)
        S[rows, j1] = s1
        col = S.argmax(0)
        keep = ((2 - 2 * s1) < r2 * (2 - 2 * s2)) & (col[j1] == rows)
        return rows[keep], j1[keep]


def verify(pa, pb, threshold):
    """Inlier mask of a fundamental matrix fit (MAGSAC, or RANSAC on older OpenCV)."""
    import cv2
    if len(pa) < 8:
        return None
    method = getattr(cv2, "USAC_MAGSAC", cv2.FM_RANSAC)
    F, inl = cv2.findFundamentalMat(pa.astype(np.float64), pb.astype(np.float64), method, threshold, 0.9999, 20000)
    if F is None or inl is None:
        return None
    return inl.ravel().astype(bool)


def match_pairs(sa, sb, pairs, matcher):
    """3D-3D correspondences between sessions sa and sb from their verified image matches."""
    out = {k: [] for k in ("XA", "XB", "PA", "PB", "IA", "IB")}
    n_verified = 0
    for ia, ib in sorted(pairs):
        xa, da = sa.feats[ia]
        xb, db = sb.feats[ib]
        i, j = matcher(da, db)
        if len(i) < MIN_PAIR_MATCHES:
            continue
        pa, pb = xa[i].astype(float), xb[j].astype(float)
        scale = max(sa.rec.images[ia].camera.width, sa.rec.images[ia].camera.height,
                    sb.rec.images[ib].camera.width, sb.rec.images[ib].camera.height) / LONG_SIDE
        inl = verify(pa, pb, 1.5 * max(1.0, scale))
        if inl is None or inl.sum() < MIN_PAIR_MATCHES:
            continue
        n_verified += 1
        pa, pb = pa[inl], pb[inl]
        XA, ga = sa.lift(ia, pa)
        XB, gb = sb.lift(ib, pb)
        g = ga & gb
        if g.sum() < 3:
            continue
        for k, v in (("XA", XA[g]), ("XB", XB[g]), ("PA", pa[g]), ("PB", pb[g]),
                     ("IA", np.full(g.sum(), ia)), ("IB", np.full(g.sum(), ib))):
            out[k].append(v)
    if not out["XA"]:
        return None, n_verified
    c = {k: np.concatenate(v) for k, v in out.items()}
    _, c["pair"] = np.unique(np.c_[c["IA"], c["IB"]], axis=0, return_inverse=True)
    c["pair"] = c["pair"].ravel()
    return c, n_verified


# --------------------------------------------------------------------------
# Transforms
# --------------------------------------------------------------------------

def rot_y(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def fit_yaw(a, b):
    """Least squares a = R_y(phi) b + t."""
    ca, cb = a.mean(0), b.mean(0)
    pa, pb = a - ca, b - cb
    phi = np.arctan2((pa[:, 0] * pb[:, 2] - pa[:, 2] * pb[:, 0]).sum(), (pa[:, 0] * pb[:, 0] + pa[:, 2] * pb[:, 2]).sum())
    R = rot_y(phi)
    return R, ca - R @ cb


def fit_rigid(a, b, scale=False):
    """Least squares a = s R b + t (Umeyama). Returns (R, t, s)."""
    ca, cb = a.mean(0), b.mean(0)
    pa, pb = a - ca, b - cb
    U, S, Vt = np.linalg.svd(pa.T @ pb / len(a))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / max((pb ** 2).sum(1).mean(), 1e-12)) if scale else 1.0
    return R, ca - s * R @ cb, s


def ransac(XA, XB, pair, gravity, rng, n_hyp=4000, tau=RANSAC_TAU):
    """Best (R, t) of XA = R XB + t by inlier count. Minimal samples: 2 correspondences with
    gravity (rotation about y), else 3; half of the samples from one image pair."""
    N = len(XA)
    m = 2 if gravity else 3
    by_pair = {}
    for k, p in enumerate(pair):
        by_pair.setdefault(int(p), []).append(k)
    groups = [np.array(v) for v in by_pair.values() if len(v) >= m]
    idx = np.empty((n_hyp, m), int)
    for h in range(n_hyp):
        if groups and h % 2 == 0:
            g = groups[rng.integers(len(groups))]
            idx[h] = rng.choice(g, m, replace=False)
        else:
            idx[h] = rng.choice(N, m, replace=False)
    score_idx = rng.choice(N, min(N, 20000), replace=False)
    A, B = XA[score_idx], XB[score_idx]
    best_n, best = -1, None
    hyps = []
    for h in range(n_hyp):
        a, b = XA[idx[h]], XB[idx[h]]
        da, db = a[1:] - a[0], b[1:] - b[0]
        if np.any(np.abs(np.linalg.norm(da, axis=1) - np.linalg.norm(db, axis=1)) > tau):
            continue
        if gravity:
            if np.hypot(da[0, 0], da[0, 2]) < 0.3 or abs(da[0, 1] - db[0, 1]) > tau:
                continue
            phi = np.arctan2(db[0, 2], db[0, 0]) - np.arctan2(da[0, 2], da[0, 0])
            R = rot_y(phi)
            t = (a - b @ R.T).mean(0)
        else:
            if np.linalg.norm(np.cross(da[0], da[1])) < 0.05:
                continue
            R, t, _ = fit_rigid(a, b)
        hyps.append((R, t))
    for start in range(0, len(hyps), 64):
        chunk = hyps[start:start + 64]
        Rs = np.stack([h[0] for h in chunk])
        ts = np.stack([h[1] for h in chunk])
        res = np.linalg.norm(A[None] - (np.einsum("hij,nj->hni", Rs, B) + ts[:, None]), axis=2)
        n = (res < tau).sum(1)
        k = int(np.argmax(n))
        if n[k] > best_n:
            best_n, best = int(n[k]), chunk[k]
    if best is None:
        return None
    R, t = best
    for thr in (tau, 0.04, INLIER_TAU, INLIER_TAU):
        inl = np.linalg.norm(XA - (XB @ R.T + t), axis=1) < thr
        if inl.sum() < m + 1:
            return None
        R, t = fit_yaw(XA[inl], XB[inl]) if gravity else fit_rigid(XA[inl], XB[inl])[:2]
    return R, t


def triangulation_error(sa, sb, c, inl, R, t):
    """Median angular reprojection error (deg) of the inlier matches, each triangulated (ray
    midpoint) from its two images with sb's poses moved by (R, t): the worse of the two views."""
    errs = []
    for ia in np.unique(c["IA"][inl]):
        sel = inl & (c["IA"] == ia)
        for ib in np.unique(c["IB"][sel]):
            k = sel & (c["IB"] == ib)
            imA, imB = sa.rec.images[int(ia)], sb.rec.images[int(ib)]
            PA, PB = cam_from_world(imA), cam_from_world(imB)
            RA, tA = np.asarray(PA.rotation.matrix()), np.asarray(PA.translation)
            RB = np.asarray(PB.rotation.matrix()) @ R.T
            tB = np.asarray(PB.translation) - RB @ t
            da = np.c_[np.asarray(imA.camera.cam_from_img(c["PA"][k]), float), np.ones(k.sum())] @ RA
            db = np.c_[np.asarray(imB.camera.cam_from_img(c["PB"][k]), float), np.ones(k.sum())] @ RB
            da /= np.linalg.norm(da, axis=1, keepdims=True)
            db /= np.linalg.norm(db, axis=1, keepdims=True)
            Ca, Cb = -RA.T @ tA, -RB.T @ tB
            w0 = Ca - Cb
            a, b, cc = 1.0, (da * db).sum(1), 1.0
            d, e = da @ w0, db @ w0
            den = np.maximum(a * cc - b * b, 1e-9)
            X = 0.5 * ((Ca + ((b * e - cc * d) / den)[:, None] * da) + (Cb + ((a * e - b * d) / den)[:, None] * db))
            ea = np.arccos(np.clip(((X - Ca) / np.linalg.norm(X - Ca, axis=1, keepdims=True) * da).sum(1), -1, 1))
            eb = np.arccos(np.clip(((X - Cb) / np.linalg.norm(X - Cb, axis=1, keepdims=True) * db).sum(1), -1, 1))
            errs.append(np.degrees(np.maximum(ea, eb)))
    return float(np.median(np.concatenate(errs))) if errs else float("inf")


def free_space(s, points, R, t, rng, max_images=30, max_points=200_000):
    """Share of `points` (another session's cloud, mapped into s's frame by (R, t)) that s's depth
    maps see in front of the surface they measured, among those that land on or in front of it."""
    if not len(points):
        return None
    P = points[rng.choice(len(points), min(len(points), max_points), replace=False)] @ R.T + t
    front = on = 0
    for iid in spread(s.reg_ids, max_images):
        img = s.rec.images[iid]
        cam = img.camera
        d, ok = s.depth(iid)
        T = cam_from_world(img)
        Xc = P @ np.asarray(T.rotation.matrix()).T + np.asarray(T.translation)
        Xc = Xc[(Xc[:, 2] > 0.2) & (Xc[:, 2] < MAX_DEPTH)]
        if not len(Xc):
            continue
        uv = np.asarray(cam.img_from_cam(Xc), float).reshape(-1, 2)
        dh, dw = d.shape
        j = np.floor(uv[:, 0] * dw / cam.width).astype(int)
        i = np.floor(uv[:, 1] * dh / cam.height).astype(int)
        k = (j >= 0) & (j < dw) & (i >= 0) & (i < dh) & np.isfinite(uv).all(1)
        j, i, z = j[k], i[k], Xc[k, 2]
        v = ok[i, j] & (d[i, j] < FREE_SPACE_MAX_DEPTH)
        z, dm = z[v], d[i[v], j[v]]
        tol = 0.05 + 0.03 * dm
        front += int((z < dm - tol).sum())
        on += int((np.abs(z - dm) <= tol).sum())
    if front + on < MIN_FREE_SPACE_POINTS:
        return None
    return front / (front + on)


def register(sa, sb, pairs, matcher, gravity, rng):
    """Transform taking session sb's world into sa's, with checks. Returns a dict (always) with
    'accepted' and, when a transform was found, R, t and the measurements."""
    t0 = time.time()
    rec = {"a": sa.name, "b": sb.name, "candidate_pairs": len(pairs), "accepted": False}
    c, n_verified = match_pairs(sa, sb, pairs, matcher)
    rec["verified_pairs"] = n_verified
    if c is None or len(c["XA"]) < MIN_INLIERS:
        rec["reason"] = f"{0 if c is None else len(c['XA'])} matches with depth in both sessions"
        return rec
    rec["correspondences"] = int(len(c["XA"]))
    fit = ransac(c["XA"], c["XB"], c["pair"], gravity, rng)
    if fit is None:
        rec["reason"] = "RANSAC found no consistent transform"
        return rec
    R, t = fit
    res = np.linalg.norm(c["XA"] - (c["XB"] @ R.T + t), axis=1)
    inl = res < INLIER_TAU
    sup = np.bincount(c["pair"][inl], minlength=int(c["pair"].max()) + 1)
    good = sup >= 5
    pair_ia = np.zeros(len(sup), int)
    pair_ib = np.zeros(len(sup), int)
    pair_ia[c["pair"]] = c["IA"]
    pair_ib[c["pair"]] = c["IB"]
    X = c["XA"][inl]
    spread = float(np.sqrt(max(np.linalg.eigvalsh(np.cov(X.T))[1], 0.0))) if len(X) > 3 else 0.0
    R6, t6, _ = fit_rigid(c["XA"][inl], c["XB"][inl])
    _, _, s7 = fit_rigid(c["XA"][inl], c["XB"][inl], scale=True)
    rec.update({
        "R": R.tolist(), "t": t.tolist(),
        "yaw_deg": float(np.degrees(np.arctan2(R[0, 2], R[0, 0]))) if gravity else None,
        "inliers": int(inl.sum()), "inlier_residual_cm": float(100 * np.median(res[inl])) if inl.any() else None,
        "support_pairs": int(good.sum()), "support_images_a": int(len(set(pair_ia[good]))),
        "support_images_b": int(len(set(pair_ib[good]))), "inlier_spread_m": spread,
        "rigid_vs_fit_deg": float(np.degrees(np.arccos(np.clip((np.trace(R6 @ R.T) - 1) / 2, -1, 1)))),
        "similarity_scale": s7,
    })
    rec["reprojection_deg"] = triangulation_error(sa, sb, c, inl, R, t)
    fa = free_space(sa, sb.points, R, t, rng)
    fa0 = free_space(sa, sa.points, np.eye(3), np.zeros(3), rng)
    fb = free_space(sb, sa.points, R.T, -R.T @ t, rng)
    fb0 = free_space(sb, sb.points, np.eye(3), np.zeros(3), rng)
    rec["free_space"] = {f"{sb.name} in {sa.name}": fa, f"{sa.name} itself": fa0,
                         f"{sa.name} in {sb.name}": fb, f"{sb.name} itself": fb0}
    problems = []
    if rec["inliers"] < MIN_INLIERS:
        problems.append(f"{rec['inliers']} inlier correspondences (< {MIN_INLIERS})")
    if rec["support_pairs"] < MIN_SUPPORT_PAIRS or min(rec["support_images_a"], rec["support_images_b"]) < MIN_SUPPORT_IMAGES:
        problems.append(f"supported by {rec['support_pairs']} image pairs ({rec['support_images_a']} / "
                        f"{rec['support_images_b']} images)")
    if spread < MIN_SPREAD:
        problems.append(f"inliers within {spread * 100:.0f} cm of each other")
    if rec["reprojection_deg"] > MAX_REPROJ_DEG:
        problems.append(f"matches reproject {rec['reprojection_deg']:.2f} deg off")
    for v, v0, label in ((fa, fa0, f"{sb.name} in {sa.name}'s free space"), (fb, fb0, f"{sa.name} in {sb.name}'s free space")):
        if v is not None and v0 is not None and v > max(MAX_FREE_SPACE, v0 + FREE_SPACE_MARGIN):
            problems.append(f"{v:.0%} of {label} (own cloud {v0:.0%})")
    rec["accepted"] = not problems
    if problems:
        rec["reason"] = "; ".join(problems)
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


MAX_VERTICAL_DEG = 5.0  # a session's vertical axis must be this close to world y to count as gravity


def vertical_axis(s):
    """(angle in degrees between world y and the session's vertical, sign of world y along the
    image down direction: +1 when y points down, as in ARKit), or (None, 0) with too few images.
    The vertical is the axis the image x axes are most perpendicular to: cameras held upright (an
    iPhone in an AtlasMobile capture) have their x axes in the horizontal plane. Cube faces cut
    from a tilted 360 camera do not, and their session gets a full rigid registration."""
    Xs, Ys = [], []
    for iid in s.reg_ids:
        R = np.asarray(cam_from_world(s.rec.images[iid]).rotation.matrix())
        Xs.append(R[0])
        Ys.append(R[1])
    if len(Xs) < 5:
        return None, 0
    _, v = np.linalg.eigh(np.array(Xs).T @ np.array(Xs))
    g = v[:, 0] * np.sign(v[:, 0] @ np.mean(Ys, axis=0))
    return float(np.degrees(np.arccos(min(1.0, abs(g[1]))))), int(np.sign(g[1]))


def has_vertical_y(s):
    a, _ = vertical_axis(s)
    return a is not None and a <= MAX_VERTICAL_DEG


def compose(a, b):
    return a[0] @ b[0], a[0] @ b[1] + a[1]


def invert(a):
    return a[0].T, -a[0].T @ a[1]


def spanning_transforms(edges, initial):
    """Transforms (R, t) from each session's world into the common frame along the maximum spanning
    tree of the accepted registrations (weight: inliers), grown from `initial` ({name: (R, t)}: the
    reference, or the areas already in a site). edges: [(a, b, R, t, weight)] with X_a = R X_b + t."""
    T = dict(initial)
    parent = {n: None for n in initial}
    while True:
        best = None
        for a, b, R, t, w in edges:
            for u, v, Tuv in ((a, b, (R, t)), (b, a, invert((R, t)))):  # Tuv: v -> u
                if u in T and v not in T and (best is None or w > best[0]):
                    best = (w, u, v, Tuv)
        if best is None:
            break
        _, u, v, Tuv = best
        T[v] = compose(T[u], Tuv)
        parent[v] = u
    return T, parent


# --------------------------------------------------------------------------
# Merged model
# --------------------------------------------------------------------------

def transfer_file(src, dst, how):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if how == "move":
        shutil.move(src, dst)
    elif how == "link":
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    else:
        shutil.copy2(src, dst)


def renamed(name, prefix):
    folder, base = os.path.split(name)
    return (folder + "/" if folder else "") + f"{prefix}_{base}"


def write_merged(sessions, T, out_root, transfer):
    """One COLMAP model (and images/masks/depths) for all sessions, in the reference frame."""
    import pycolmap
    out = os.path.join(out_root, "colmap")
    sparse = os.path.join(out, "sparse", "0")
    os.makedirs(sparse, exist_ok=True)
    merged = pycolmap.Reconstruction()
    next_cam = next_rig = next_frame = next_image = 1
    xyz, rgb = [], []
    counts = {}
    for s in sessions:
        R, t = T[s.name]
        rec = s.rec
        cam_map, rig_map, frame_map, image_map = {}, {}, {}, {}
        for cid in sorted(rec.cameras):
            cam = rec.cameras[cid]
            model = getattr(cam, "model_name", None) or str(cam.model).split(".")[-1]
            merged.add_camera(pycolmap.Camera(model=model, width=int(cam.width), height=int(cam.height),
                                              params=list(cam.params), camera_id=next_cam))
            cam_map[cid] = next_cam
            next_cam += 1

        def sensor(cid):
            return pycolmap.sensor_t(pycolmap.SensorType.CAMERA, cam_map[cid])

        posed = {fid for fid, fr in rec.frames.items() if has_pose(fr)}
        for rid in sorted({rec.frames[f].rig_id for f in posed}):
            rig = rec.rig(rid)  # (not rec.rigs: it crashes pycolmap 4.0.4 on Windows, COLMAP #3798)
            new = pycolmap.Rig()
            new.rig_id = next_rig
            new.add_ref_sensor(sensor(rig.ref_sensor_id.id))
            for sid in sorted(rig.sensor_ids(), key=lambda x: x.id):
                if not rig.is_ref_sensor(sid):
                    P = rig.sensor_from_rig(sid)
                    new.add_sensor(sensor(sid.id), pycolmap.Rigid3d(pycolmap.Rotation3d(np.asarray(P.rotation.matrix())),
                                                                    np.asarray(P.translation)))
            merged.add_rig(new)
            rig_map[rid] = next_rig
            next_rig += 1
        images = sorted(i for i, im in rec.images.items() if im.frame_id in posed)
        for iid in images:
            image_map[iid] = next_image
            next_image += 1
        for fid in sorted(posed):
            fr = rec.frames[fid]
            new = pycolmap.Frame()
            new.frame_id = next_frame
            new.rig_id = rig_map[fr.rig_id]
            Rf = np.asarray(fr.rig_from_world.rotation.matrix())
            tf = np.asarray(fr.rig_from_world.translation)
            new.rig_from_world = pycolmap.Rigid3d(pycolmap.Rotation3d(Rf @ R.T), tf - Rf @ R.T @ t)
            for d in fr.data_ids:
                if d.id in image_map:
                    new.add_data_id(pycolmap.data_t(sensor(d.sensor_id.id), image_map[d.id]))
            merged.add_frame(new)
            frame_map[fid] = next_frame
            next_frame += 1
            for d in fr.data_ids:
                if d.id not in image_map:
                    continue
                src = rec.images[d.id]
                img = pycolmap.Image(name=renamed(src.name, s.name), camera_id=cam_map[src.camera_id],
                                     image_id=image_map[d.id])
                img.frame_id = frame_map[fid]
                merged.add_image(img)
        if len(s.points):
            xyz.append(s.points @ R.T + t)
            rgb.append(s.colors)
        # files
        n_img = n_mask = n_depth = 0
        for iid in images:
            name = rec.images[iid].name
            src = os.path.join(s.image_dir, name)
            if os.path.isfile(src):
                transfer_file(src, os.path.join(out, "images", renamed(name, s.name)), transfer)
                n_img += 1
            if s.mask_dir:
                m = find_file(s.mask_dir, name, (".png",))
                if m:
                    rel = os.path.relpath(m, s.mask_dir).replace("\\", "/")
                    transfer_file(m, os.path.join(out, "masks", renamed(rel, s.name)), transfer)
                    n_mask += 1
            for dd in ("depth_images", "depth"):
                p = find_file(os.path.join(s.dataset, dd), name, (".png", ".npy", ".tif", ".tiff"))
                if p:
                    rel = os.path.relpath(p, os.path.join(s.dataset, dd)).replace("\\", "/")
                    transfer_file(p, os.path.join(out, dd, renamed(rel, s.name)), transfer)
        for iid, path in s.depth_maps.items():
            if iid in image_map:
                transfer_file(path, os.path.join(out, "depths", f"{s.name}_{os.path.basename(path)}"), transfer)
                n_depth += 1
        counts[s.name] = {"images": n_img, "masks": n_mask, "depth_maps": n_depth, "frames": len(frame_map),
                          "points": int(len(s.points))}
    # Frames added with a pose may not count as registered until they are registered.
    if merged.num_reg_frames() < merged.num_frames():
        reg = set(merged.reg_frame_ids())
        for fid in list(merged.frames.keys()):
            if fid not in reg:
                merged.register_frame(fid)
    if xyz:
        P, C, _ = bam().voxel_downsample(np.concatenate(xyz), np.concatenate(rgb), sum(len(x) for x in xyz),
                                         sizes=(0.01,))
        for p, col in zip(P, C):
            merged.add_point3D(p, pycolmap.Track(), col)
    merged.write_binary(sparse)
    return merged, counts


def plan_image(sessions, T, path, gravity):
    """Plan view of each session's walls (between floor and ceiling) and camera centres in the
    merged frame, one colour per session."""
    import cv2
    colours = [(255, 255, 255), (60, 60, 255), (60, 220, 60), (255, 160, 40), (0, 220, 255), (255, 60, 255),
               (180, 180, 0), (130, 90, 255)]
    clouds = []
    for s in sessions:
        R, t = T[s.name]
        P = s.points @ R.T + t if len(s.points) else np.zeros((0, 3))
        C = np.array([R @ (-np.asarray(cam_from_world(im).rotation.matrix()).T @ np.asarray(cam_from_world(im).translation)) + t
                      for im in s.rec.images.values() if has_pose(im)]).reshape(-1, 3)
        clouds.append((P, C))
    if gravity:
        axes, up = (0, 2), 1
    else:
        allC = np.concatenate([c for _, c in clouds])
        _, v = np.linalg.eigh(np.cov(allC.T))
        basis = v[:, ::-1]
        clouds = [(P @ basis, C @ basis) for P, C in clouds]
        axes, up = (0, 1), 2
    allP = np.concatenate([P for P, _ in clouds] + [C for _, C in clouds])
    lo = np.percentile(allP[:, axes], 0.2, axis=0) - 0.3
    hi = np.percentile(allP[:, axes], 99.8, axis=0) + 0.3
    px = max(0.01, float(np.max(hi - lo)) / 1600)
    W, H = int((hi[0] - lo[0]) / px) + 1, int((hi[1] - lo[1]) / px) + 1
    img = np.zeros((H, W, 3), np.uint8)
    for k, (P, C) in enumerate(clouds):
        col = colours[k % len(colours)]
        if len(P):
            hlo, hhi = np.percentile(P[:, up], 1), np.percentile(P[:, up], 99)
            sel = P[(P[:, up] > hlo + 0.15) & (P[:, up] < hhi - 0.15)]
            u = ((sel[:, axes[0]] - lo[0]) / px).astype(int)
            v = ((sel[:, axes[1]] - lo[1]) / px).astype(int)
            ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            dens = np.zeros((H, W), np.float32)
            np.add.at(dens, (v[ok], u[ok]), 1)
            if (dens > 0).any():
                img[dens > np.percentile(dens[dens > 0], 60)] = col
        for c in C:
            cv2.circle(img, (int((c[axes[0]] - lo[0]) / px), int((c[axes[1]] - lo[1]) / px)), 2,
                       tuple(int(x * 0.6) for x in col), -1)
    y = 22
    for k, s in enumerate(sessions):
        cv2.putText(img, s.name, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colours[k % len(colours)], 2)
        y += 24
    cv2.putText(img, f"{px * 100:.1f} cm/px", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.imwrite(path, img)


# --------------------------------------------------------------------------
# Main entry
# --------------------------------------------------------------------------

def register_sessions(sessions, threads, long_side, n_features, top_k, seed, fixed=()):
    """Register every pair of sessions with enough retrieved image pairs, except pairs of two
    `fixed` sessions (areas already placed in a site). A pair of sessions that both have world y
    as their vertical, pointing the same way (ARKit worlds), is registered with a rotation about it
    and a translation; any other pair with a full rigid transform. Returns (registrations, accepted
    edges)."""
    up = {s.name: vertical_axis(s) for s in sessions}
    level = {n: a is not None and a <= MAX_VERTICAL_DEG for n, (a, _) in up.items()}
    if all(level.values()) and len({d for _, d in up.values()}) == 1:
        log("All sessions have world y as the vertical (gravity): registering with a rotation about it "
            "and a translation")
    else:
        log("World y as the vertical (from the camera orientations): "
            + ", ".join(f"{n} {'yes' if level[n] else 'no'}"
                        + (f" ({up[n][0]:.0f} deg off)" if up[n][0] is not None and not level[n] else "")
                        for n in up)
            + "; pairs where both have it are registered with a rotation about it and a translation, "
              "the others with a full rigid transform")
    extract_features(sessions, threads, long_side, n_features)
    vlad = vlad_vectors(sessions, VLAD_CLUSTERS, seed)
    cands = candidate_pairs(sessions, vlad, top_k)
    cands = {k: v for k, v in cands.items()
             if not (sessions[k[0]].name in fixed and sessions[k[1]].name in fixed)}
    matcher = Matcher(RATIO)
    log(f"Image retrieval: {sum(len(v) for v in cands.values())} candidate image pairs between "
        f"{len(cands)} session pairs; matching on {'the GPU' if matcher.device == 'cuda' else 'the CPU'}")
    rng = np.random.default_rng(seed)
    registrations, edges = [], []
    for (a, b), pairs in sorted(cands.items(), key=lambda kv: -len(kv[1])):
        sa, sb = sessions[a], sessions[b]
        gravity = level[sa.name] and level[sb.name] and up[sa.name][1] == up[sb.name][1]
        r = register(sa, sb, pairs, matcher, gravity, rng)
        r["gravity_aligned"] = bool(gravity)
        registrations.append(r)
        if "R" in r:
            fs = r["free_space"]
            log(f"{sb.name} -> {sa.name}: {'accepted' if r['accepted'] else 'REJECTED'}; {r['inliers']} of "
                f"{r['correspondences']} correspondences within {INLIER_TAU * 100:.0f} cm (median "
                f"{r['inlier_residual_cm']:.1f} cm) from {r['support_pairs']} image pairs "
                f"({r['support_images_a']} / {r['support_images_b']} images); matches reproject "
                f"{r['reprojection_deg']:.2f} deg; similarity scale {r['similarity_scale']:.4f}; free space: "
                + ", ".join(f"{k} {v:.1%}" for k, v in fs.items() if v is not None)
                + (f"; yaw {r['yaw_deg']:.2f} deg" if r.get("yaw_deg") is not None else "")
                + (f" ({r['reason']})" if not r["accepted"] else "") + f" [{r['seconds']:.0f} s]")
        else:
            log(f"{sb.name} -> {sa.name}: no transform ({r.get('reason')}; {r.get('verified_pairs', 0)} of "
                f"{r['candidate_pairs']} image pairs verified)")
        if r["accepted"]:
            edges.append((sa.name, sb.name, np.array(r["R"]), np.array(r["t"]), r["inliers"]))
    return registrations, edges


def merge(paths, out_root, names=None, reference=None, transfer="copy", threads=None, register_only=False,
          long_side=LONG_SIDE, n_features=NUM_FEATURES, top_k=TOP_K, seed=0):
    """Register the sessions in `paths` and (unless register_only) write the merged dataset to
    out_root/colmap. Returns the report; raises MergeError when a session cannot be joined."""
    t_start = time.time()
    threads = threads or min(8, os.cpu_count() or 1)
    taken = set()
    names = list(names) if names else [os.path.basename(os.path.normpath(p)) for p in paths]
    if len(names) != len(paths):
        raise MergeError("give one name per session")
    names = [session_name(n, taken) for n in names]
    if len(paths) < 2:
        raise MergeError("need at least two sessions")
    sessions = []
    for n, p in zip(names, paths):
        s = Session(n, p)
        log(f"{n}: {s.rec.num_images()} images, {len(s.rec.frames)} frames, {len(s.points):,} points, "
            f"{len(s.depth_maps)} depth maps (rotation {s.rotation}); {len(s.reg_ids)} images for registration "
            f"({s.depth_source}) from {s.dataset}")
        sessions.append(s)
    if reference is not None:
        ref = session_name(reference, set())
        if ref not in names:
            raise MergeError(f"reference {reference!r} is not one of the sessions ({', '.join(names)})")
    else:
        ref = max(sessions, key=lambda s: s.rec.num_images()).name
    registrations, edges = register_sessions(sessions, threads, long_side, n_features, top_k, seed)
    gravity = has_vertical_y(next(s for s in sessions if s.name == ref))  # the merged frame is the reference's
    T, parent = spanning_transforms(edges, {ref: (np.eye(3), np.zeros(3))})
    report = {"status": "registered", "reference": ref, "gravity_aligned": gravity,
              "sessions": [], "registrations": registrations}
    for s in sessions:
        e = {"name": s.name, "source": s.path, "images": s.rec.num_images(), "frames": len(s.rec.frames),
             "depth_maps": len(s.depth_maps), "registration_images": len(s.reg_ids), "points": int(len(s.points))}
        if s.name in T:
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = T[s.name]
            e["to_reference"] = M.tolist()
            e["joined_via"] = parent[s.name]
        report["sessions"].append(e)
    missing = [s.name for s in sessions if s.name not in T]
    # Inside colmap/, so the output has the layout of one AtlasMobile export (a single folder,
    # colmap/, which the pipeline flattens); the report ends up in <dataset>/merge_sessions/.
    report_dir = os.path.join(out_root, "merge_sessions" if register_only else os.path.join("colmap", "merge_sessions"))
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, "report.json")
    if missing:
        report["status"] = "failed"
        report["reason"] = (f"could not register {', '.join(missing)} to the other sessions; capture more overlap "
                            f"(record part of the neighbouring area again from this one, e.g. through the doorway "
                            f"or opening between them)")
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        raise MergeError(report["reason"])
    try:
        plan_image(sessions, T, os.path.join(report_dir, "plan.png"), gravity)
    except Exception as e:  # a picture only
        log(f"plan view failed: {e}")
    if not register_only:
        t0 = time.time()
        merged, counts = write_merged(sessions, T, out_root, transfer)
        report["status"] = "merged"
        report["output"] = {"dataset": os.path.join(out_root, "colmap"), "images": merged.num_images(),
                            "frames": merged.num_frames(), "cameras": merged.num_cameras(),
                            "rigs": merged.num_rigs(), "points": merged.num_points3D(), "per_session": counts}
        log(f"Merged model: {merged.num_images()} images, {merged.num_frames()} frames, {merged.num_cameras()} "
            f"cameras, {merged.num_rigs()} rigs, {merged.num_points3D():,} points (1 cm voxels) in {ref}'s frame "
            f"-> {os.path.join(out_root, 'colmap')} [{time.time() - t0:.0f} s]")
    report["seconds"] = round(time.time() - t_start, 1)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    return report


# --------------------------------------------------------------------------
# Site mode: every area stays its own dataset, in one shared frame
# --------------------------------------------------------------------------

SITE_FILE = "site.json"
AREA_FILE = "site_area.json"  # written into each area's dataset; main.py reads it
LEVEL_GAP = 1.0  # m between floor heights that start a new level (a mezzanine or half level counts as one)


def copy_tree(src, dst, how):
    """Copy (or hard-link / move) every file under src to the same place under dst. With "link",
    the model (sparse/) and small text files are still copied: they are rewritten in the copy (bundle
    adjustment, site frame), and writing through a hard link would change the source too."""
    for root, _, files in os.walk(src):
        rel = os.path.relpath(root, src)
        parts = set(os.path.normpath(rel).split(os.sep))
        for f in files:
            mode = how
            if how == "link" and ("sparse" in parts or os.path.splitext(f)[1].lower() in (".json", ".txt", ".db", ".log")):
                mode = "copy"
            transfer_file(os.path.join(root, f), os.path.normpath(os.path.join(dst, rel, f)), mode)


def run_bundle_adjustment(root, ba_args, log_dir):
    """The pipeline's bundle adjustment (bundle_adjust_model.py) of one area in its own frame, so the
    area is registered with the poses it will be trained with: ARKit camera paths can be several
    per cent off the LiDAR (5% and 9% on two AtlasMobile sessions), and the adjustment rescales the
    path to the LiDAR, which would move an area registered before it. Its work folder goes to
    log_dir. Returns the status in its report ('refined', 'kept', ...) or None."""
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bundle_adjust_model.py")
    cmd = [sys.executable, script, "--dataset", root] + list(ba_args or [])
    os.makedirs(log_dir, exist_ok=True)
    for attempt in (1, 2):  # pycolmap's CPU matcher aborted once (exit code 3) and ran on a retry
        log(f"Bundle adjustment of {os.path.basename(root)}: {' '.join(cmd[2:])}"
            + (" (second attempt)" if attempt > 1 else ""))
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace")
        tail = []
        with open(os.path.join(log_dir, f"bundle_adjust_{attempt}.log"), "w", encoding="utf-8") as full:
            for line in proc.stdout:  # its summary lines only, not COLMAP's (all in the log file)
                full.write(line)
                tail = (tail + [line.rstrip()])[-12:]
                if line.startswith("[Bundle-Adjust]"):
                    print("    " + line.rstrip(), flush=True)
        code = proc.wait()
        if code == 0:
            break
        log("  bundle adjustment stopped; its last output:\n      " + "\n      ".join(tail))
    work = os.path.join(root, "bundle_adjust")
    status = None
    try:
        with open(os.path.join(work, "report.json")) as f:
            status = json.load(f).get("status")
    except (OSError, ValueError):
        pass
    if os.path.isdir(work):
        dst = os.path.join(log_dir, "bundle_adjust")
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        os.makedirs(log_dir, exist_ok=True)
        shutil.move(work, dst)
    if code != 0:
        log(f"  bundle adjustment exited with code {code}; the area keeps its input poses")
    return status


def camera_centres(rec):
    return np.array([-np.asarray(cam_from_world(im).rotation.matrix()).T @ np.asarray(cam_from_world(im).translation)
                     for im in rec.images.values() if has_pose(im)]).reshape(-1, 3)


def floor_height(points, centres, down):
    """World y of an area's floor: the densest 2 cm slab of points below the cameras (down = +1 when
    world y points down, as in ARKit exports). Falls back to 1.4 m below the cameras."""
    cam = float(np.median(centres[:, 1] * down)) if len(centres) else 0.0
    h = points[:, 1] * down if len(points) else np.zeros(0)
    below = h[(h > cam + 0.3) & (h < cam + 3.0)]
    if len(below) < 200:
        return down * (cam + 1.4)
    hist, edges = np.histogram(below, bins=max(1, int((below.max() - below.min()) / 0.02)))
    k = int(np.argmax(hist))
    return float(down * (edges[k] + edges[k + 1]) / 2)


def assign_levels(floors, down):
    """{area: level} with level 0 the lowest floor; floors more than LEVEL_GAP apart are different
    levels. Returns (levels, [{level, floor, areas}])."""
    order = sorted(floors, key=lambda n: -floors[n] * down)  # lowest floor first
    levels, out = {}, []
    for n in order:
        if out and abs(floors[n] - out[-1]["floor"]) <= LEVEL_GAP:
            out[-1]["areas"].append(n)
        else:
            out.append({"level": len(out), "floor": floors[n], "areas": [n]})
        levels[n] = out[-1]["level"]
    return levels, out


def matrix(R, t):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return M


def build_site(paths, site_dir, names=None, reference=None, transfer="copy", threads=None, bundle_adjust=False,
               ba_args=None, long_side=LONG_SIDE, n_features=NUM_FEATURES, top_k=TOP_K, seed=0):
    """Add areas to a site (create it if needed). Each session is copied to a staging folder
    (areas/_incoming/), optionally bundle-adjusted in its own frame, registered to the areas already
    in the site (whose poses stay as they are, so their trained splats stay valid) and to the other
    new areas, and its model is moved into the site frame. Only then are the new areas moved to
    areas/<name>/ and site.json saved, so a run that stops early (an error, Ctrl+C, a crash) leaves
    the site as it was. A session with the name of an area in the site replaces it: it is also
    registered to the current copy, which moves to areas/_previous/. site.json lists every area
    with its transform, level and registration. Returns the run's report; raises MergeError when
    a new area cannot be placed (it goes to areas/_unplaced/, the others are added)."""
    import pycolmap
    t_start = time.time()
    threads = threads or min(8, os.cpu_count() or 1)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    areas_dir = os.path.join(site_dir, "areas")
    incoming = os.path.join(areas_dir, "_incoming")
    site_path = os.path.join(site_dir, SITE_FILE)
    site = {"version": 1, "created": stamp, "areas": {}}
    if os.path.isfile(site_path):
        with open(site_path) as f:
            site = json.load(f)
    names = list(names) if names else [os.path.basename(os.path.normpath(p)) for p in paths]
    if len(names) != len(paths):
        raise MergeError("give one name per session")
    taken = set()
    names = [session_name(n, taken) for n in names]
    # Check every input before anything is copied
    for n, p in zip(names, paths):
        if not session_dataset(p):
            raise MergeError(f"{p}: no images/ + sparse/ (or colmap/images + colmap/sparse)")
        try:
            rel = os.path.relpath(os.path.abspath(p), os.path.abspath(areas_dir))
        except ValueError:  # on another drive
            rel = os.pardir
        top = rel.split(os.sep)[0]
        if top not in (os.pardir, os.curdir) and not top.startswith("_"):
            raise MergeError(f"{p} is an area of the site; give a new capture of it (or a copy from areas/_previous/)")
        if n not in site["areas"] and os.path.exists(os.path.join(areas_dir, n)):
            raise MergeError(f"{os.path.join(areas_dir, n)} exists but is not in {site_path}; move it away first")
    existing = [n for n in site["areas"] if n not in names]
    ref = None
    if not existing:
        ref = session_name(reference, set()) if reference else None
        if ref is not None and ref not in names:
            raise MergeError(f"reference {reference!r} is not one of the sessions ({', '.join(names)})")
    elif reference:
        log(f"--reference {reference} is not used: the site already has its frame")
    os.makedirs(incoming, exist_ok=True)
    leftovers = sorted(os.listdir(incoming))
    if leftovers:
        log(f"{incoming} holds copies left by an interrupted run ({', '.join(leftovers)}); they are not part "
            f"of the site and can be deleted")
    fixed = {n: Session(n, os.path.join(site_dir, site["areas"][n]["folder"])) for n in existing}
    staged, swapped, saved = {}, [], False

    def set_aside(n, why):
        """Move a new area's staging copy to areas/_unplaced/, without its site_area.json."""
        st = staged.pop(n, None)
        if not st or not os.path.exists(st):
            return
        bad = os.path.join(areas_dir, "_unplaced", f"{n}-{stamp}")
        os.makedirs(os.path.dirname(bad), exist_ok=True)
        shutil.move(st, bad)
        ds = session_dataset(bad)
        if ds and os.path.isfile(os.path.join(ds, AREA_FILE)):
            os.remove(os.path.join(ds, AREA_FILE))
        log(f"{n}: {why}; the copy of this capture is in {bad}")

    registrations, placed, failed, new_entries = [], [], [], {}
    try:
        for n, p in zip(names, paths):
            staged[n] = os.path.join(incoming, f"{n}-{stamp}")
            copy_tree(p, staged[n], transfer)
            if n in site["areas"]:
                fixed[f"{n}-previous"] = Session(f"{n}-previous", os.path.join(site_dir, site["areas"][n]["folder"]))
                log(f"{n} replaces the area of that name; the new capture is also registered to the current copy")
        sessions = list(fixed.values())
        for n, p in zip(names, paths):
            status = run_bundle_adjustment(staged[n], ba_args, os.path.join(site_dir, "logs", f"{n}-{stamp}")) \
                if bundle_adjust else None
            s = Session(n, staged[n])
            s.ba_status, s.source = status, os.path.abspath(p)
            log(f"{n}: {s.rec.num_images()} images, {len(s.rec.frames)} frames, {len(s.points):,} points, "
                f"{len(s.depth_maps)} depth maps; {len(s.reg_ids)} images for registration ({s.depth_source})"
                + (f"; bundle adjustment: {status}" if bundle_adjust else ""))
            sessions.append(s)
        for n, s in fixed.items():
            log(f"{n}: already in the site ({s.rec.num_images()} images), stays where it is")
        if fixed:
            initial = {n: (np.eye(3), np.zeros(3)) for n in fixed}
            frame = dict(site.get("frame") or {})
        else:
            ref = ref or max(sessions, key=lambda s: s.rec.num_images()).name
            initial = {ref: (np.eye(3), np.zeros(3))}
            # The site frame is the first area's world: its vertical (world y for ARKit captures)
            # is the site's, for the floor heights, levels and plan views
            a, d = vertical_axis(next(s for s in sessions if s.name == ref))
            frame = {"defined_by": ref, "gravity_aligned": a is not None and a <= MAX_VERTICAL_DEG,
                     "down": [0.0, float(d or 1), 0.0]}
            log(f"New site in {ref}'s frame" + ("" if frame["gravity_aligned"] else
                                                  " (its world y is not the vertical: no floor heights or levels)"))
        gravity = bool(frame.get("gravity_aligned"))
        down = float((frame.get("down") or [0.0, 1.0, 0.0])[1]) or 1.0
        edges = []
        if len(sessions) > 1:
            registrations, edges = register_sessions(sessions, threads, long_side, n_features, top_k, seed,
                                                     fixed=set(fixed))
        T, parent = spanning_transforms(edges, initial)
        by_name = {s.name: s for s in sessions}
        keys = ("inliers", "support_pairs", "inlier_residual_cm", "reprojection_deg", "similarity_scale",
                "yaw_deg", "free_space")
        for n in names:
            if n not in T:
                failed.append(n)
                set_aside(n, "could not be placed, so it is left out")
                continue
            R, t = T[n]
            dataset = session_dataset(staged[n])
            mdir = model_dir_of(dataset)
            rec = pycolmap.Reconstruction(mdir)
            rec.transform(pycolmap.Sim3d(1.0, pycolmap.Rotation3d(R), t))
            (rec.write_binary if os.path.isfile(os.path.join(mdir, "cameras.bin")) else rec.write_text)(mdir)
            reg = next((r for r in registrations if r.get("accepted") and {r["a"], r["b"]} == {n, parent[n]}), None)
            # main.py reads this: it keeps the site frame for the splat (PRESERVE_SCENE_SCALE) and
            # does not bundle-adjust the area again
            with open(os.path.join(dataset, AREA_FILE), "w") as f:
                json.dump({"area": n, "site": os.path.abspath(site_dir), "bundle_adjusted": by_name[n].ba_status,
                           "to_site": matrix(R, t).tolist(), "updated": stamp}, f, indent=2)
            new_entries[n] = {
                "folder": f"areas/{n}", "source": by_name[n].source, "images": by_name[n].rec.num_images(),
                "depth_maps": len(by_name[n].depth_maps), "bundle_adjusted": by_name[n].ba_status,
                "to_site": matrix(R, t).tolist(),
                "joined_via": None if parent[n] is None else parent[n].replace("-previous", " (its previous copy)"),
                "registration": {k: reg[k] for k in keys if reg and k in reg} or None, "updated": stamp}
            if n in site["areas"]:
                new_entries[n]["replaces"] = f"areas/_previous/{n}-{stamp}"
            placed.append(n)
        # Floors and levels of every area of the site as it will be
        areas = dict(site["areas"])
        areas.update(new_entries)
        floors, plan_sessions, plan_T = {}, [], {}
        for n in areas:
            if n in placed:
                s, Tn = by_name[n], T[n]
            elif n in fixed:
                s, Tn = fixed[n], (np.eye(3), np.zeros(3))
            else:  # its replacement failed: the current copy stays
                s, Tn = Session(n, os.path.join(site_dir, areas[n]["folder"])), (np.eye(3), np.zeros(3))
            P = s.points @ Tn[0].T + Tn[1] if len(s.points) else s.points
            C = camera_centres(s.rec) @ Tn[0].T + Tn[1]
            floors[n] = floor_height(P, C, down) if gravity else 0.0
            plan_sessions.append(s)
            plan_T[n] = Tn
        level_of, levels = assign_levels(floors, down)
        for n in areas:
            areas[n]["floor_y"] = round(floors[n], 3)
            areas[n]["level"] = level_of[n]
        # Swap the new copies in, then save site.json
        for n in placed:
            dst = os.path.join(areas_dir, n)
            step = [n, None, False]
            swapped.append(step)
            if os.path.exists(dst):
                prev = os.path.join(site_dir, new_entries[n]["replaces"])
                os.makedirs(os.path.dirname(prev), exist_ok=True)
                shutil.move(dst, prev)
                step[1] = prev
            shutil.move(staged[n], dst)
            step[2] = True
        site["areas"] = areas
        site["levels"] = levels
        site["frame"] = frame
        site["updated"] = stamp
        tmp = site_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(site, f, indent=2)
        os.replace(tmp, site_path)
        saved = True
        staged.clear()
        try:
            os.rmdir(incoming)  # only when empty
        except OSError:
            pass
        for n in placed:
            log(f"{n} placed in the site" + (f" via {parent[n]}" if parent[n] else " (it defines the site frame)"))
    except BaseException:
        if not saved:
            log("Stopped before site.json was saved; putting the site back as it was")
            for n, prev, moved_new in reversed(swapped):
                dst = os.path.join(areas_dir, n)
                if moved_new and os.path.exists(dst):
                    shutil.move(dst, staged[n])
                if prev and os.path.exists(prev):
                    shutil.move(prev, dst)
            for n in list(staged):
                set_aside(n, "the run stopped")
            try:
                os.rmdir(incoming)  # only when empty
            except OSError:
                pass
        raise
    for lv in levels:
        try:
            plan_image([s for s in plan_sessions if s.name in lv["areas"]], plan_T,
                       os.path.join(site_dir, "plan.png" if len(levels) == 1 else f"plan_level{lv['level']}.png"),
                       gravity)
        except Exception as e:  # a picture only
            log(f"plan view failed: {e}")
    report = {"status": "failed" if failed else "placed", "placed": placed, "failed": failed,
              "registrations": registrations, "seconds": round(time.time() - t_start, 1)}
    os.makedirs(os.path.join(site_dir, "logs"), exist_ok=True)
    with open(os.path.join(site_dir, "logs", f"register-{stamp}.json"), "w") as f:
        json.dump(report, f, indent=2)
    log(f"Site: {len(site['areas'])} areas on {len(levels)} level(s): "
        + "; ".join(f"level {lv['level']} (floor y {lv['floor']:.2f}): {', '.join(lv['areas'])}" for lv in levels)
        + f" -> {site_path}")
    if failed:
        raise MergeError(f"could not place {', '.join(failed)}: capture more overlap with an area already in the "
                         f"site (record part of it again from the new area, e.g. through a doorway or opening)")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", nargs="+", help="Session folders (each with sparse/ and images/, or colmap/...)")
    ap.add_argument("--root", help="Folder whose sub-folders are the sessions (instead of --sessions)")
    ap.add_argument("--names", nargs="+", help="Session (area) names (default: folder names)")
    ap.add_argument("--output", required=True,
                    help="Output folder: colmap/ and merge_sessions/ are written here (with --per-area: the site folder)")
    ap.add_argument("--reference", help="Session whose frame the merged model (or a new site) uses (default: most images)")
    ap.add_argument("--transfer", choices=("copy", "link", "move"), default="copy",
                    help="How files reach the output (link: hard links, falling back to copies)")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--long-side", type=int, default=LONG_SIDE)
    ap.add_argument("--features", type=int, default=NUM_FEATURES)
    ap.add_argument("--top-k", type=int, default=TOP_K)
    ap.add_argument("--register-only", action="store_true", help="Only register: write the report and plan view")
    ap.add_argument("--per-area", action="store_true",
                    help="Site mode: --output is a site folder; every session becomes areas/<name>/ in the site "
                         "frame (areas already in the site stay put; a session with an area's name replaces it)")
    ap.add_argument("--bundle-adjust", action="store_true",
                    help="Site mode: bundle-adjust each new area (bundle_adjust_model.py) before registering it "
                         "(recommended; the pipeline does not adjust site areas when it trains them)")
    ap.add_argument("--ba-args", default="",
                    help="Extra bundle_adjust_model.py arguments, e.g. \"--colmap none --gpu off\" without a GPU")
    args = ap.parse_args()
    if args.root:
        found = find_sessions(args.root)
        if not found:
            sys.exit(f"{TAG} no two session folders under {args.root}")
        paths, names = [p for _, p in found], args.names or [n for n, _ in found]
    elif args.sessions:
        paths, names = args.sessions, args.names
    else:
        sys.exit(f"{TAG} give --sessions or --root")
    try:
        if args.per_area:
            import shlex
            build_site(paths, args.output, names, args.reference, args.transfer, args.threads, args.bundle_adjust,
                       shlex.split(args.ba_args), args.long_side, args.features, args.top_k)
        else:
            merge(paths, args.output, names, args.reference, args.transfer, args.threads, args.register_only,
                  args.long_side, args.features, args.top_k)
    except MergeError as e:
        sys.exit(f"{TAG} failed: {e}")


if __name__ == "__main__":
    main()
