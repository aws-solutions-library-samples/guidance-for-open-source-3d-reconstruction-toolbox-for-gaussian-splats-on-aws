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

"""Assemble the splats of a site's areas into one splat.

A site (pre_processing/merge_sessions.py --per-area) keeps every area (a room, a corridor, a bay
of a warehouse, a section of a plant floor) as its own dataset in one shared frame. Each area is
trained on its own from its folder (main.py finds site_area.json there and sets
PRESERVE_SCENE_SCALE=true and BUNDLE_ADJUST_COLMAP_MODEL=false), so its splat already sits in the
right place, and an area is retrained without touching the others. Each area's splat also holds
what that area's cameras saw of its neighbours, through doorways and openings and at lower
quality. Assembly keeps, for every point in space, the Gaussians of the area that saw it best:

1. Frame: the pipeline turns exports for viewers (PLY_COORDS), so a splat and the site frame
   differ by one of the 24 axis-aligned rotations. The one that puts the splat's opaque Gaussians
   on the area's LiDAR points is found per area; all areas must share it, because Gaussians are not
   rotated here (train all areas with the same model and export settings).
2. Ownership: every Gaussian centre is scored for each area with a splat whose cameras are close
   enough: the sum of w/distance^2 over a sample of that area's views (with depth maps) that see
   it, scaled to all of its views. A view sees it if it is in the image, within 6 m and not behind
   the surface the view measured (where the depth map has no value, only within 3.5 m). w is the
   share of the cameras within 1 m that belong to the view's own area: a session that starts in
   the neighbouring area to capture the overlap has its first views among that area's cameras,
   and without w it took over part of that area. The frames a session took at its start or end
   in a neighbour's space (to capture the overlap) score only where they saw a surface that the
   other areas' own frames measured in the same place, from under 0.6 of the distance of the
   closest of those frames (e.g. the floor under where the session started, which the
   neighbour's frames saw only at a grazing angle from across the room); elsewhere they score
   nothing, and the Gaussians only they saw are left out: see visitor_frames. Without this the
   bathroom splat's pieces of the lab and of the hallway beyond it showed up over the lab's own
   surfaces (on a real site, the first 31 and last 18 of 176 frames; 13% of the session's LiDAR
   points were seen only from them); without the exception the lab's own, blurrier floor
   replaced the bathroom's sharp one under where the session started.
   The area with the highest score owns the
   Gaussian. One no area sees (outside the windows, far floaters) stays with its own area.
   Ownership is decided in 3D, so areas on different levels never take each other's Gaussians
   where they overlap in plan.
3. Tightening (default; --no-tighten keeps them): removes from each area what shows up as overlap
   from the neighbour's side, using what the neighbours' views measured (reliable LiDAR depth
   within 3.5 m), each in at least 2 of their views and half of those that measured the place:
   Gaussians that would cover a surface the neighbour itself shows (3% + 5 cm in front of it, as
   its views saw it), i.e. this splat's version of a wall, door or object in front of where the
   neighbour has it, or an object moved between the captures; Gaussians in space a neighbour's
   views saw through (10% + 10 cm in front of any surface) where the area's own LiDAR measured no
   surface, e.g. the loose Gaussians a splat fills a doorway view with; large Gaussians (5 cm
   standard deviation and up) whose footprint (2 standard deviations along their two longest
   axes) lies over cells only a neighbour keeps Gaussians in; the few an area keeps in a 10 cm
   cell where a neighbour keeps 75% or more; Gaussians no area sees inside a neighbour's part;
   and, anywhere, needles: the long thin Gaussians a splat grows where its capture saw only from
   far or through a doorway (a hallway, a closet), streaks from anywhere else (the rule of
   CLEAN_SPLAT's remove_needle_gaussians.py: longest axis over 8 times the middle one and over
   3.4 times the splat's median longest axis). With stand-in splats on a real two-room site this removed 76 to 87% of the floaters the
   neighbour's views measured, 74 to 82% of the large Gaussians lying over the neighbour's
   surfaces and 0.2 to 0.8% of the LiDAR points (some of them LiDAR noise). Where the area that
   owns a place by score also owns the surfaces behind it, its version stays, also if a neighbour
   has another one there: assembly cannot tell which capture is right.
4. Blending (--blend, default 0.3 m; 0 is a hard cut): keeps an area's Gaussians past the seam,
   within that width of its own part and where its views still score at least 35% (so not what
   it saw of the neighbour through a wall or doorway), with their opacity fading out over the
   width. The owner stays fully opaque, so the surface stays covered while the two cross-fade.
5. Color: each area is captured with its own exposure and white balance (and its light at the
   time), so two splats show the same surface in different colors, and where one area owns part
   of the other (what its session saw best, e.g. the floor outside a door) that shows as a patch
   of the wrong color. Where two areas' views both see a surface, the colors of the two splats'
   opaque, small Gaussians are compared in 5 cm cells. A gain per area and color channel makes
   them agree on average (least squares over all pairs of areas that meet; each group of
   connected areas keeps its average color, larger areas change less). With --color-match local
   (default), what the gains leave is also removed where the two areas' kept Gaussians meet:
   half on each side, in full within 0.3 m and fading out by 1.5 m, from the differences
   smoothed over 0.5 m across and 0.15 m up and down (a floor and the walls above it can differ,
   e.g. a glossy floor seen from far and from above). Where both areas saw a surface but one
   keeps all of it, it keeps its color. The DC term and the higher SH bands are scaled alike.
6. Output: <area>.ply with the Gaussians each area keeps, site.ply with all of them (areas with
   fewer SH bands are padded with zeros), and site_level<k>.ply per level when the site has more
   than one, so one level can be viewed without the others in the way. assembly.json has the
   counts and the color corrections. Gaussians are copied unchanged apart from their color and,
   where they cross-fade, their opacity.
"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", "pre_processing"), os.path.join(HERE, ".."), os.path.join(HERE, "..", "..")):
    _p = os.path.abspath(_p)
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)
import merge_sessions as ms  # noqa: E402  (pre_processing/, or /opt/ml/code/pre_processing in the container)

TAG = "[Assemble-Site]"
MAX_VIEWS = 100          # views per area used to score ownership
OWN_AREA_RADIUS = 1.0    # m, cameras counted around a view's camera for its own-area weight
VISIBLE_MAX_DEPTH = 6.0
NO_DEPTH_MAX = 3.5       # where a depth map has no value, a view sees a Gaussian only this close
MAX_FRAME_ERROR = 0.05   # m, median distance of the opaque Gaussians to the area's LiDAR points
SH_C0 = 0.28209479177387814  # DC term to color: 0.5 + SH_C0 * f_dc
COLOR_CELL = 0.05        # m, cells in which two splats' colors of the same surface are compared
COLOR_MIN_CELLS = 300    # cells both splats cover, for a pair of areas to be matched
COLOR_SAMPLES = 2_000_000  # Gaussians per splat and neighbour used to compare colors
COLOR_GRID = 0.10        # m, cells of the local correction near a seam
COLOR_SIGMA = 0.5        # m, smoothing of the local correction across (site frame x and z)
COLOR_SIGMA_UP = 0.15    # m, and up and down (y), so a floor and the walls above it get their own
COLOR_PRIOR_CELLS = 10   # compared cells near a point for half of the local correction there
CARVE_MAX_DEPTH = 3.5    # m, ARKit depth farther away is too unreliable to call a place empty
EMPTY_VIEWS = 2          # a neighbour's views that saw through a Gaussian's place, to remove it ...
EMPTY_SHARE = 0.5        # ... being at least this share of that neighbour's views that measured it
TERRITORY_CELL = 0.10    # m, cells of the map of which area keeps the Gaussians where
REACH_SIGMA = 2.0        # a Gaussian's extent: this many standard deviations along its longest axes
REACH_MIN = 0.05         # m, the standard deviation from which a Gaussian is checked for reaching across
VISITOR_RUN = 10         # frames in a row in no neighbour's space: where a session's own part begins and ends
VISITOR_RADIUS = 1.5     # m: a frame in a neighbour's measured empty space this close to its cameras is in its space
VISITOR_CLOSER = 0.6     # those frames count where they saw a place from under this share of the distance of any
#                          other area's own frames (2.8 times the detail per view); elsewhere they own nothing
MINORITY_SHARE = 0.25    # an area's Gaussians in a cell where it keeps less than this share go
NEEDLE_RATIO = 8.0       # needles, as CLEAN_SPLAT's remove_needle_gaussians.py: longest axis over this
NEEDLE_LENGTH = 3.4      # times the middle one, and over this many times the splat's median longest axis
BLEND_WIDTH = 0.3        # m, default --blend: past the seam, an area's Gaussians fade out over this
BLEND_MIN_SHARE = 0.35   # ... where its views score at least this share (not through a wall or doorway)
COLOR_SEAM_FULL = 0.3    # m from a seam (where the kept Gaussians of two areas meet): full local correction
COLOR_SEAM_FADE = 1.5    # m from a seam: none
COLOR_MAX_LOCAL = 0.4    # largest local correction (log gain: x1.5 or x0.67)
COLOR_MAX_GAIN = 0.7     # largest total correction (log gain: x2 or x0.5)

PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8", "uchar": "u1", "uint8": "u1",
             "char": "i1", "int8": "i1", "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
             "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4"}
PLY_NAMES = {"<f4": "float", "<f8": "double", "|u1": "uchar", "|i1": "char", "<i2": "short", "<u2": "ushort",
             "<i4": "int", "<u4": "uint"}


def log(msg):
    print(f"{TAG} {msg}", flush=True)


def read_ply(path):
    """(vertex array, header comments) of a binary little-endian PLY with one vertex element
    (standard 3DGS PLY). SuperSplat's compressed PLY is not supported."""
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: no end_header")
            header.append(line.decode("ascii", "replace").strip())
            if header[-1] == "end_header":
                break
        data = f.read()
    if not any(h.startswith("format binary_little_endian") for h in header):
        raise ValueError(f"{path}: only binary little-endian PLY is supported")
    elements = []
    for h in header:
        p = h.split()
        if p and p[0] == "element":
            elements.append([p[1], int(p[2]), []])
        elif p and p[0] == "property":
            if p[1] == "list":
                raise ValueError(f"{path}: list properties are not supported")
            elements[-1][2].append((p[2], PLY_TYPES[p[1]]))
    if len(elements) != 1 or elements[0][0] != "vertex":
        raise ValueError(f"{path}: expected a single vertex element (a standard 3DGS PLY, not a compressed one)")
    dtype = np.dtype(elements[0][2])
    arr = np.frombuffer(data, dtype=dtype, count=elements[0][1])
    return arr, [h for h in header if h.startswith("comment")]


def write_ply(path, arr, comments=()):
    head = ["ply", "format binary_little_endian 1.0", *comments, f"element vertex {len(arr)}"]
    head += [f"property {PLY_NAMES[arr.dtype[n].str]} {n}" for n in arr.dtype.names]
    head.append("end_header")
    with open(path, "wb") as f:
        f.write(("\n".join(head) + "\n").encode("ascii"))
        f.write(np.ascontiguousarray(arr).tobytes())


def sh_rest_count(dtype):
    return sum(1 for n in dtype.names if n.startswith("f_rest_"))


def union_dtype(arrays):
    """Fields of all arrays: the order of the one with the most SH coefficients (then the most
    fields), then any fields only the others have."""
    first = max(arrays, key=lambda a: (sh_rest_count(a.dtype), len(a.dtype.names)))
    fields = [(n, first.dtype[n]) for n in first.dtype.names]
    seen = set(first.dtype.names)
    for a in arrays:
        for n in a.dtype.names:
            if n not in seen:
                fields.append((n, a.dtype[n]))
                seen.add(n)
    return np.dtype(fields)


def concat(arrays):
    """All rows in one array with the union of the fields (fields an area lacks are zero). The
    higher-order SH coefficients (f_rest_*) are stored channel by channel (all of red's, then
    green's, then blue's), so an area with fewer SH bands is copied coefficient by coefficient into
    the layout of the most bands; copying by field name would mix up the channels."""
    dt = union_dtype(arrays)
    k_out = sh_rest_count(dt)
    out = np.zeros(sum(len(a) for a in arrays), dt)
    k = 0
    for a in arrays:
        k_in = sh_rest_count(a.dtype)
        remap = k_in != k_out and k_in % 3 == 0 and k_out % 3 == 0
        for n in a.dtype.names:
            if not (remap and n.startswith("f_rest_")):
                out[n][k:k + len(a)] = a[n]
        if remap:
            for c in range(3):
                for j in range(k_in // 3):
                    out[f"f_rest_{c * (k_out // 3) + j}"][k:k + len(a)] = a[f"f_rest_{c * (k_in // 3) + j}"]
        k += len(a)
    return out


def axis_rotations():
    """The 24 rotations that map axes to (signed) axes."""
    out = []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        for signs in np.ndindex(2, 2, 2):
            M = np.zeros((3, 3))
            for i, (j, s) in enumerate(zip(perm, signs)):
                M[i, j] = -1.0 if s else 1.0
            if np.linalg.det(M) > 0:
                out.append(M)
    return out


def splat_orientation(splat, area_points, rng):
    """A with splat = A @ site (an axis-aligned rotation): the one that puts the opaque Gaussian
    centres on the area's points. Returns (A, median distance, second best)."""
    from scipy.spatial import cKDTree
    xyz = np.stack([splat["x"], splat["y"], splat["z"]], 1).astype(np.float64)
    if "opacity" in splat.dtype.names:
        xyz = xyz[1.0 / (1.0 + np.exp(-splat["opacity"].astype(np.float64))) > 0.5]
    xyz = xyz[np.isfinite(xyz).all(1)]
    xyz = xyz[rng.choice(len(xyz), min(len(xyz), 20000), replace=False)]
    # (a sparser sample of the points would add its own spacing to the distance: 1.4 cm at 400k
    # of a 1.43M-point cloud)
    pts = area_points[rng.choice(len(area_points), min(len(area_points), 1_500_000), replace=False)]
    tree = cKDTree(pts)
    rots = axis_rotations()
    scores = sorted(((float(np.median(tree.query(xyz @ A, distance_upper_bound=1.0)[0])), k)
                     for k, A in enumerate(rots)), key=lambda x: x[0])
    return rots[scores[0][1]], scores[0][0], scores[1][0]


def project(cam, Xc):
    """Pixel coordinates of camera-frame points (pinhole cameras directly, others through pycolmap)."""
    model = getattr(cam, "model_name", None) or str(cam.model).split(".")[-1]
    p = np.asarray(cam.params, float)
    if model in ("PINHOLE", "SIMPLE_PINHOLE"):
        fx, fy, cx, cy = (p[0], p[1], p[2], p[3]) if model == "PINHOLE" else (p[0], p[0], p[1], p[2])
        return np.stack([fx * Xc[:, 0] / Xc[:, 2] + cx, fy * Xc[:, 1] / Xc[:, 2] + cy], 1)
    return np.asarray(cam.img_from_cam(Xc.astype(np.float64)), float).reshape(-1, 2)


def own_area_weights(areas, radius=OWN_AREA_RADIUS):
    """{area: {image id: weight}} for every area's registration views: the share of the cameras
    within `radius` of the view's camera that belong to its own area. A session that starts in the
    neighbouring area (to capture the overlap) has cameras there among that area's many cameras;
    they get a low weight, so an area claims what it saw from inside, and re-capturing one area
    does not change the middle of the next one."""
    from scipy.spatial import cKDTree
    centres = {}
    for n, a in areas.items():
        C = []
        for iid in a.reg_ids:
            P = ms.cam_from_world(a.rec.images[iid])
            C.append(-np.asarray(P.rotation.matrix()).T @ np.asarray(P.translation))
        centres[n] = np.array(C).reshape(-1, 3)
    trees = {n: cKDTree(C) for n, C in centres.items() if len(C)}
    out = {}
    for n, a in areas.items():
        if not len(centres[n]):
            out[n] = {}
            continue
        own = trees[n].query_ball_point(centres[n], radius, return_length=True)
        other = sum((trees[m].query_ball_point(centres[n], radius, return_length=True)
                     for m in trees if m != n), np.zeros(len(centres[n])))
        out[n] = dict(zip(a.reg_ids, (own / np.maximum(own + other, 1)).tolist()))
    return out


def view_scores(area, centres, rng, weights=None, evidence=False, ids=None, nearest=False):
    """Ownership score of `centres` (site frame) for one area: sum of weight/z^2 over the area's
    views that see them (weight: own_area_weights, 1 without). Up to MAX_VIEWS views are scored
    and the sum is scaled to all of the area's views, so an area with more views does not count
    for less (unscaled, an area with 366 views lost 8.6% of its floor to a neighbour with 176
    views, against 6.2% when all views are scored). With evidence, also per centre the number of
    those views that measured its place with reliable depth (no depth edge, within
    CARVE_MAX_DEPTH): in front of or on the surface they measured ("measured"), clearly in front
    of it, i.e. in space the view saw through ("empty"), and on it ("on surface"). ids: the views to
    score from (default all of the area's), of which up to MAX_VIEWS are used. With nearest, the
    distance of the closest of those views that see each centre is returned last (inf: none)."""
    score = np.zeros(len(centres), np.float32)
    closest = np.full(len(centres), np.inf, np.float32) if nearest else None
    if evidence:
        measured, empty, on_surface = (np.zeros(len(centres), np.uint16) for _ in range(3))
    population = list(area.reg_ids if ids is None else ids)
    ids = ms.spread(population, MAX_VIEWS)
    for iid in ids:
        w = 1.0 if weights is None else weights.get(iid, 1.0)
        if w <= 0.02 and not evidence:
            continue
        img = area.rec.images[iid]
        cam = img.camera
        d, ok = area.depth(iid)
        P = ms.cam_from_world(img)
        Xc = centres @ np.asarray(P.rotation.matrix(), np.float32).T + np.asarray(P.translation, np.float32)
        sel = np.nonzero((Xc[:, 2] > 0.2) & (Xc[:, 2] < VISIBLE_MAX_DEPTH))[0]
        if not len(sel):
            continue
        uv = project(cam, Xc[sel])
        inside = np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & \
            (uv[:, 1] < cam.height)
        sel, uv = sel[inside], uv[inside]
        dh, dw = d.shape
        j = np.clip((uv[:, 0] * dw / cam.width).astype(int), 0, dw - 1)
        i = np.clip((uv[:, 1] * dh / cam.height).astype(int), 0, dh - 1)
        z = Xc[sel, 2]
        # Every measured depth occludes, also at depth edges: the edge-filtered mask the
        # registration uses leaves out floors seen at a grazing angle, and the level below
        # showed through them.
        dm = d[i, j]
        seen = np.where(dm > 0.2, z <= dm * 1.03 + 0.05, z < NO_DEPTH_MAX)
        if w > 0.02:
            score[sel[seen]] += w / np.maximum(z[seen], 0.2) ** 2  # sel is unique within a view
            if nearest:
                s = sel[seen]
                closest[s] = np.minimum(closest[s], np.linalg.norm(Xc[s], axis=1))
        if evidence:
            rel = ok[i, j] & (dm < CARVE_MAX_DEPTH)
            measured[sel[rel & seen]] += 1
            empty[sel[rel & (z < 0.9 * dm - 0.10)]] += 1
            on_surface[sel[rel & (np.abs(z - dm) <= 0.03 * dm + 0.03)]] += 1
    score *= np.float32(len(population) / max(len(ids), 1))
    out = (score, measured, empty, on_surface) if evidence else (score,)
    if nearest:
        out += (closest,)
    return out if len(out) > 1 else score


def camera_centres(area, ids):
    out = []
    for iid in ids:
        P = ms.cam_from_world(area.rec.images[iid])
        out.append(-np.asarray(P.rotation.matrix()).T @ np.asarray(P.translation))
    return np.array(out, np.float32).reshape(-1, 3)


def visitor_frames(areas, weights, names):
    """({area: set of image ids}, {area: (frames at the start, frames at the end)}) of the frames its
    session took in a neighbouring area: those before
    its first and after its last VISITOR_RUN frames in a row (capture order, by image name) taken
    in no neighbour's space. A frame is in a neighbour's space when it is among the neighbour's
    cameras (own-area weight < 0.5) or the neighbour's LiDAR saw through the place it was taken
    (empty space in at least EMPTY_VIEWS of its views) within VISITOR_RADIUS of its cameras. A
    session that starts or ends in the next area to capture the overlap has these frames at its
    ends: they place it in the site (merge_sessions.py registered it with them) but own nothing,
    and what only they saw is not part of the area. Frames in a neighbour's space in the middle of
    a session (walking past a doorway) stay its own."""
    from scipy.spatial import cKDTree
    cams = {m: camera_centres(areas[m], areas[m].reg_ids) for m in areas}
    views = {m: surface_views(areas[m]) for m in areas}
    out, ends = {}, {}
    for n in names:
        ids = list(areas[n].reg_ids)
        out[n], ends[n] = set(), (0, 0)
        if len(ids) < 2 * VISITOR_RUN:
            continue
        flag = np.array([weights.get(n, {}).get(i, 1.0) < 0.5 for i in ids])
        for m in areas:
            if m == n or not len(cams[m]):
                continue
            empty = neighbour_evidence(areas[m], cams[n], views[m])[1]
            near = np.isfinite(cKDTree(cams[m]).query(cams[n], distance_upper_bound=VISITOR_RADIUS)[0])
            flag |= (empty >= EMPTY_VIEWS) & near
        order = np.argsort([areas[n].rec.images[i].name for i in ids], kind="stable")
        inside = (~flag[order]).astype(int)
        runs = np.nonzero(np.convolve(inside, np.ones(VISITOR_RUN, int), "valid") == VISITOR_RUN)[0]
        if not len(runs):
            continue  # never VISITOR_RUN frames in a row in its own space: cannot tell, so all are its own
        home = np.zeros(len(ids), bool)
        home[runs[0]:runs[-1] + VISITOR_RUN] = True
        out[n] = {ids[k] for k, h in zip(order, home) if not h}
        ends[n] = (int(runs[0]), int(len(ids) - runs[-1] - VISITOR_RUN))
    return out, ends


def dc_color(arr):
    """Colors (0-1, one row per Gaussian) of the SH DC term, or None if the splat has none."""
    if not all(f"f_dc_{c}" in arr.dtype.names for c in range(3)):
        return None
    return 0.5 + SH_C0 * np.stack([arr[f"f_dc_{c}"] for c in range(3)], 1).astype(np.float64)


def color_carriers(arr):
    """Gaussians whose color stands for the surface they are on: opaque (alpha > 0.5) and small
    (under 5 cm); large ones fill in between and in front of surfaces."""
    ok = np.ones(len(arr), bool)
    if "opacity" in arr.dtype.names:
        ok &= arr["opacity"] > 0.0  # stored as a logit
    scales = [arr[f"scale_{k}"] for k in range(3) if f"scale_{k}" in arr.dtype.names]
    if scales:
        ok &= np.max(np.stack(scales, 1), 1) < np.log(0.05)  # stored as logs
    return ok


def cell_keys(xyz, cell):
    """One int64 per point for the cube of side `cell` it is in (21 bits per axis)."""
    ijk = np.floor(xyz / cell).astype(np.int64) + (1 << 20)
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


def key_centres(keys, cell):
    ijk = np.stack([(keys >> 42) & 0x1FFFFF, (keys >> 21) & 0x1FFFFF, keys & 0x1FFFFF], 1) - (1 << 20)
    return (ijk + 0.5) * cell


def cell_colors(xyz, rgb):
    """(cell keys, mean color, count) of the colors binned in COLOR_CELL cubes."""
    keys, inv, cnt = np.unique(cell_keys(xyz, COLOR_CELL), return_inverse=True, return_counts=True)
    inv = inv.ravel()
    mean = np.stack([np.bincount(inv, rgb[:, c], len(keys)) for c in range(3)], 1) / cnt[:, None]
    return keys, mean, cnt


def compare_colors(cells_a, cells_b):
    """Cells both splats cover with at least two of their color carriers: (centres, log color of b
    minus log color of a per channel, nan where either is too dark or bright to compare)."""
    ka, ca, na = cells_a
    kb, cb, nb = cells_b
    common, ia, ib = np.intersect1d(ka, kb, assume_unique=True, return_indices=True)
    sel = (na[ia] >= 2) & (nb[ib] >= 2)
    common, ca, cb = common[sel], ca[ia[sel]], cb[ib[sel]]
    ok = (ca > 0.04) & (ca < 0.96) & (cb > 0.04) & (cb < 0.96)
    r = np.where(ok, np.log(np.clip(cb, 1e-3, None)) - np.log(np.clip(ca, 1e-3, None)), np.nan)
    return key_centres(common, COLOR_CELL), r


def color_gains(pairs, sizes):
    """Log gain per area and channel that make every pair's median log ratio zero: least squares
    weighted by the cells compared, each group of connected areas keeping its mean (weighted by
    the areas' sizes) at zero, so larger areas change less and the site keeps its overall color."""
    names = sorted(sizes)
    idx = {n: i for i, n in enumerate(names)}
    group = list(range(len(names)))

    def root(i):
        while group[i] != i:
            i = group[i]
        return i

    for p in pairs:
        group[root(idx[p["a"]])] = root(idx[p["b"]])
    rows, rhs = [], []
    for p in pairs:  # l_a - l_b = median(log c_b - log c_a)
        row = np.zeros(len(names))
        row[idx[p["a"]]], row[idx[p["b"]]] = 1.0, -1.0
        rows.append(np.sqrt(p["cells"]) * row)
        rhs.append(np.sqrt(p["cells"]) * np.asarray(p["log_ratio"]))
    big = 1e3 * np.sqrt(max([p["cells"] for p in pairs] + [1]))
    for g in sorted({root(i) for i in range(len(names))}):
        members = [i for i in range(len(names)) if root(i) == g]
        row = np.zeros(len(names))
        tot = sum(sizes[names[i]] for i in members) or 1
        for i in members:
            row[i] = big * sizes[names[i]] / tot
        rows.append(row)
        rhs.append(np.zeros(3))
    sol = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    return {n: np.clip(sol[idx[n]], -COLOR_MAX_GAIN, COLOR_MAX_GAIN) for n in names}


class SeamColorField:
    """Log color ratio of area b over area a to remove near their seams: the residual of the
    compared cells after the gains, smoothed (sum K r / (sum K + COLOR_PRIOR_CELLS), Gaussian kernel
    K, so it follows the cells and is zero away from them), in full up to COLOR_SEAM_FULL from a
    seam (seam: points where kept Gaussians of both areas meet) and fading out by COLOR_SEAM_FADE,
    so where the areas overlap without meeting (e.g. a neighbour seen from where a session
    started, all of it kept by that neighbour) each keeps its own color."""

    def __init__(self, centres, resid, seam):
        from scipy.ndimage import distance_transform_edt, gaussian_filter
        sigma = np.array([COLOR_SIGMA, COLOR_SIGMA_UP, COLOR_SIGMA])  # the site frame's y is vertical
        self.lo = centres.min(0) - 3 * sigma
        extent = centres.max(0) + 3 * sigma - self.lo
        self.grid = max(COLOR_GRID, float(np.prod(extent) / 8e6) ** (1 / 3))  # at most ~8M cells
        dims = np.ceil(extent / self.grid).astype(int) + 1
        flat = np.ravel_multi_index(np.clip(((centres - self.lo) / self.grid).astype(int), 0, dims - 1).T, dims)
        s = sigma / self.grid
        norm = (2 * np.pi) ** 1.5 * np.prod(s)  # gaussian_filter's kernel sums to one
        self.field = np.zeros(tuple(dims) + (3,), np.float32)
        for c in range(3):
            ok = np.isfinite(resid[:, c])
            num, den = (gaussian_filter(np.bincount(flat[ok], w, minlength=np.prod(dims)).reshape(dims).astype(np.float32),
                                        s, mode="constant", truncate=3.0) for w in (resid[ok, c], None))
            self.field[..., c] = num / (den + COLOR_PRIOR_CELLS / norm)
        self.dims = dims
        self.left = np.abs(self(centres)).max(1)  # what the gains leave where both see, smoothed
        ijk = ((seam - self.lo) / self.grid).astype(int)
        ijk = ijk[np.all((ijk >= 0) & (ijk < dims), 1)]
        if len(ijk):
            off = np.ones(tuple(dims), bool)
            off[tuple(ijk.T)] = False
            dist = distance_transform_edt(off, sampling=self.grid)
            fade = np.clip((COLOR_SEAM_FADE - dist) / (COLOR_SEAM_FADE - COLOR_SEAM_FULL), 0.0, 1.0)
            self.field *= fade[..., None].astype(np.float32)
        else:
            self.field[:] = 0.0

    def __call__(self, xyz):
        ijk = np.floor((xyz - self.lo) / self.grid).astype(int)
        inside = np.all((ijk >= 0) & (ijk < self.dims), 1)
        out = np.zeros((len(xyz), 3), np.float32)
        out[inside] = self.field[tuple(ijk[inside].T)]
        return out


def scale_colors(arr, log_gain):
    """Multiply the colors of a splat's rows by exp(log_gain) (rows x 3): the DC term and the higher
    SH bands (stored channel by channel) alike."""
    g = np.exp(log_gain.astype(np.float64))
    for c in range(3):
        f = f"f_dc_{c}"
        if f in arr.dtype.names:
            arr[f] = g[:, c] * arr[f] + 0.5 * (g[:, c] - 1.0) / SH_C0
    k = sh_rest_count(arr.dtype) // 3
    for c in range(3):
        for j in range(k):
            arr[f"f_rest_{c * k + j}"] *= g[:, c].astype(np.float32)


def match_colors(samples, kept, kept_xyz, mode):
    """Color corrections of the kept Gaussians (in place); returns the report. samples:
    {(area, other area): (site-frame centres, colors)} of the area's color carriers both see."""
    cells = {k: cell_colors(*v) for k, v in samples.items() if len(v[0])}
    pairs = []
    for a, b in sorted({tuple(sorted(k)) for k in cells}):
        if (a, b) not in cells or (b, a) not in cells:
            continue
        centres, r = compare_colors(cells[(a, b)], cells[(b, a)])
        good = np.isfinite(r).all(1)
        if good.sum() < COLOR_MIN_CELLS:
            log(f"color: {a} and {b} share {good.sum():,} comparable surface cells, too few to match their colors")
            continue
        med = np.median(r[good], 0)
        mad = 1.4826 * np.median(np.abs(r[good] - med), 0)
        inlier = np.isfinite(r) & (np.abs(r - med) <= 3 * np.maximum(mad, 0.02))
        r = np.where(inlier, r, np.nan)
        pairs.append({"a": a, "b": b, "cells": int(good.sum()), "log_ratio": med.tolist(),
                      "centres": centres, "r": r})
        q = np.exp(med)
        log(f"color: {b} / {a} on the same surfaces ({good.sum():,} cells of {COLOR_CELL * 100:.0f} cm): "
            f"R {q[0]:.2f}, G {q[1]:.2f}, B {q[2]:.2f}")
    report = {"mode": mode, "pairs": [], "gains": {}}
    if not pairs:
        return report
    sizes = {n: len(kept[n]) for n in kept}
    L = color_gains(pairs, sizes)
    G = {n: np.repeat(L[n][None].astype(np.float32), len(kept[n]), 0) for n in kept}
    for p in pairs:
        a, b = p["a"], p["b"]
        resid = p["r"] + (L[b] - L[a])
        before = float(np.nanmedian(np.abs(resid)))
        entry = {"areas": [a, b], "cells": p["cells"], "ratio": np.round(np.exp(p["log_ratio"]), 4).tolist(),
                 "residual_after_gains": round(before, 4)}
        if mode == "local":
            # the seam: cells (2 x COLOR_GRID) where both areas keep Gaussians, each at least a tenth
            # of them (a few Gaussians one area keeps among the other's are no seam to blend)
            (ka, na), (kb, nb) = (np.unique(cell_keys(kept_xyz[n], 2 * COLOR_GRID), return_counts=True) for n in (a, b))
            seam, ia, ib = np.intersect1d(ka, kb, assume_unique=True, return_indices=True)
            lo = np.minimum(na[ia], nb[ib])
            seam = key_centres(seam[(lo >= 3) & (lo >= 0.1 * (na[ia] + nb[ib]))], 2 * COLOR_GRID)
            field = SeamColorField(p["centres"], np.clip(resid, -COLOR_MAX_LOCAL, COLOR_MAX_LOCAL), seam)
            for n, sign in ((a, 0.5), (b, -0.5)):
                d = field(kept_xyz[n])
                G[n] += sign * d
                entry[f"changed_{n}"] = int((np.abs(d).max(1) > 0.005).sum())
            q50, q95 = (float(np.percentile(field.left, q)) for q in (50, 95))
            entry["seam_cells"], entry["local_median"], entry["local_p95"] = int(len(seam)), round(q50, 4), round(q95, 4)
            log(f"color near the {a}/{b} seam: the gains leave a difference of {np.expm1(q50):.1%} (median; 95th "
                f"percentile {np.expm1(q95):.1%}) where both areas see; removed half on each side where their "
                f"Gaussians meet, fading out by {COLOR_SEAM_FADE:g} m ({entry[f'changed_{a}']:,} {a} and "
                f"{entry[f'changed_{b}']:,} {b} Gaussians changed)")
        report["pairs"].append(entry)
    for n in kept:
        report["gains"][n] = np.round(np.exp(L[n]), 4).tolist()
        if np.any(G[n]):
            scale_colors(kept[n], np.clip(G[n], -COLOR_MAX_GAIN, COLOR_MAX_GAIN))
    log("color gains: " + "; ".join(f"{n} R {np.exp(L[n][0]):.2f} G {np.exp(L[n][1]):.2f} B {np.exp(L[n][2]):.2f}"
                                    for n in sorted(kept)))
    return report


def territory(centres_by_area):
    """Map of which area keeps Gaussians where: (sorted TERRITORY_CELL keys, Gaussians per cell and
    area)."""
    keys = [cell_keys(c.astype(np.float64), TERRITORY_CELL) for c in centres_by_area]
    who = np.concatenate([np.full(len(k), i, np.int64) for i, k in enumerate(keys)])
    uk, inv = np.unique(np.concatenate(keys), return_inverse=True)
    k = len(centres_by_area)
    counts = np.bincount(inv.ravel() * k + who, minlength=len(uk) * k).reshape(len(uk), k)
    return uk, counts


def others_only(terr, xyz, i):
    """True where a point is in a cell in which other areas keep Gaussians and area i keeps none."""
    uk, counts = terr
    keys = cell_keys(np.asarray(xyz, np.float64), TERRITORY_CELL)
    pos = np.minimum(np.searchsorted(uk, keys), len(uk) - 1)
    return (uk[pos] == keys) & (counts[pos, i] == 0)


def reaches_across(arr, A, centres, sel, terr, i):
    """For the Gaussians sel that are large (REACH_MIN): True where REACH_SIGMA standard deviations
    along one of their two longest axes ends in a cell only other areas keep Gaussians in, i.e.
    the Gaussian lies over a neighbour's surfaces past the seam."""
    out = np.zeros(len(sel), bool)
    if not all(f in arr.dtype.names for f in ("rot_0", "rot_1", "rot_2", "rot_3", "scale_0", "scale_1", "scale_2")):
        return out
    s = np.exp(np.stack([arr[f"scale_{k}"][sel] for k in range(3)], 1).astype(np.float64))
    big = np.nonzero(s.max(1) >= REACH_MIN)[0]
    if not len(big):
        return out
    s = s[big]
    q = np.stack([arr[f"rot_{k}"][sel[big]] for k in range(4)], 1).astype(np.float64)  # w, x, y, z
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w, x, y, z = q.T
    R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                  2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                  2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    order = np.argsort(-s, 1)[:, :2]
    rows = np.arange(len(big))
    # the two longest axes, REACH_SIGMA standard deviations long, in the site frame
    u, v = ((R[rows, :, order[:, k]] * (REACH_SIGMA * s[rows, order[:, k]])[:, None]) @ A for k in range(2))
    c = centres[sel[big]].astype(np.float64)
    hit = np.zeros(len(big), bool)
    # points on and inside the edge of the footprint: ends of both axes, half way, and the diagonals
    for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1), (0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5),
                 (0.7, 0.7), (0.7, -0.7), (-0.7, 0.7), (-0.7, -0.7)):
        hit |= others_only(terr, c + a * u + b * v, i)
    out[big] = hit
    return out


def surface_views(area, terr=None, i=None, ids=None):
    """For up to MAX_VIEWS of the area's views (ids, default all): (depth map, reliable pixels (no
    depth edge, within CARVE_MAX_DEPTH), pixels whose measured surface is in a cell where area i
    keeps the most Gaussians, i.e. what the area itself shows there; none without terr)."""
    uk, counts = terr if terr is not None else (np.zeros(0, np.int64), None)
    out = {}
    for iid in ms.spread(list(area.reg_ids if ids is None else ids), MAX_VIEWS):
        img = area.rec.images[iid]
        cam = img.camera
        d, ok = area.depth(iid)
        rel = ok & (d < CARVE_MAX_DEPTH)
        own = np.zeros(d.shape, bool)
        ii, jj = np.nonzero(rel)
        if len(ii) and len(uk):
            dh, dw = d.shape
            xy = np.stack([(jj + 0.5) * cam.width / dw, (ii + 0.5) * cam.height / dh], 1)
            nrm = np.asarray(cam.cam_from_img(xy.astype(np.float64)), float).reshape(-1, 2)
            z = d[ii, jj].astype(np.float64)
            P = ms.cam_from_world(img)
            X = (np.c_[nrm * z[:, None], z] - np.asarray(P.translation)) @ np.asarray(P.rotation.matrix())
            keys = cell_keys(X, TERRITORY_CELL)
            pos = np.minimum(np.searchsorted(uk, keys), len(uk) - 1)
            c = counts[pos]
            mine = (uk[pos] == keys) & (c[:, i] > 0) & (2 * c[:, i] >= c.sum(1))
            own[ii[mine], jj[mine]] = True
        out[iid] = (d, rel, own)
    return out


def neighbour_evidence(area, centres, views):
    """What a neighbouring area's views (surface_views) measured at the centres (site frame): per
    centre, the views that measured its place (reliable depth, not behind the surface), that saw
    through it (10% + 10 cm in front of the surface: empty space), and that saw through it to a
    surface the neighbour itself shows (3% + 5 cm in front of it: from there, it would cover that
    surface)."""
    measured, empty, covers = (np.zeros(len(centres), np.uint16) for _ in range(3))
    for iid, (d, rel, own) in views.items():
        img = area.rec.images[iid]
        cam = img.camera
        P = ms.cam_from_world(img)
        Xc = centres @ np.asarray(P.rotation.matrix(), np.float32).T + np.asarray(P.translation, np.float32)
        sel = np.nonzero((Xc[:, 2] > 0.2) & (Xc[:, 2] < CARVE_MAX_DEPTH * 1.05 + 0.05))[0]
        if not len(sel):
            continue
        uv = project(cam, Xc[sel])
        inside = np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & \
            (uv[:, 1] < cam.height)
        sel, uv = sel[inside], uv[inside]
        dh, dw = d.shape
        j = np.clip((uv[:, 0] * dw / cam.width).astype(int), 0, dw - 1)
        i = np.clip((uv[:, 1] * dh / cam.height).astype(int), 0, dh - 1)
        z, dm, r = Xc[sel, 2], d[i, j], rel[i, j]
        measured[sel[r & (z <= dm * 1.03 + 0.05)]] += 1
        empty[sel[r & (z < 0.9 * dm - 0.10)]] += 1
        covers[sel[r & own[i, j] & (z < 0.97 * dm - 0.05)]] += 1
    return measured, empty, covers


def needles(arr, rows):
    """True for the needle-shaped Gaussians among rows, by the rule of CLEAN_SPLAT's
    remove_needle_gaussians.py (parts the capture saw only from far or at a low angle train into
    long thin Gaussians: streaks and starbursts away from the capture path)."""
    if not all(f"scale_{k}" in arr.dtype.names for k in range(3)):
        return np.zeros(len(rows), bool)
    with np.errstate(over="ignore", invalid="ignore"):
        longest = np.exp(np.max(np.stack([arr[f"scale_{k}"] for k in range(3)], 1), 1).astype(np.float64))
        finite = np.isfinite(longest)
        median = float(np.median(longest[finite])) if finite.any() else 0.0
        s = np.sort(np.exp(np.stack([arr[f"scale_{k}"][rows] for k in range(3)], 1).astype(np.float64)), 1)
        return (s[:, 2] > NEEDLE_LENGTH * median) & (s[:, 2] > NEEDLE_RATIO * s[:, 1])


def scale_opacity(arr, rows, factor):
    """Multiply the opacity (stored as a logit) of arr[rows] by factor (0-1)."""
    if "opacity" not in arr.dtype.names:
        return
    a = 1.0 / (1.0 + np.exp(-arr["opacity"][rows].astype(np.float64)))
    a = np.clip(a * factor, 1e-4, 1 - 1e-6)
    arr["opacity"][rows] = np.log(a / (1 - a))


def tighten_and_blend(names, data, info, A, tighten, blend, areas, home=None):
    """The Gaussians each area keeps: its own (ownership), less (tighten) those that would cover a
    surface a neighbour shows, seen from that neighbour's views (one splat's version of a wall,
    door or object in front of the other's: a misplaced surface, or an object moved between the
    captures), those in space a neighbour's LiDAR saw through where its own LiDAR found no surface,
    the large ones that reach over a neighbour's surfaces past the seam, the few it keeps in a cell
    a neighbour keeps most of (MINORITY_SHARE), and those seen by no area inside a neighbour's part;
    plus (blend > 0) its Gaussians past the seam, within blend metres of its part and where its
    views score at least BLEND_MIN_SHARE, with their opacity fading out over that width. Returns
    ({area: kept rows}, {area: their site-frame centres}, {area: counts})."""
    from scipy.spatial import cKDTree
    terr = territory([info[n]["centres"][(info[n]["owner"] == n) & info[n]["seen"]] for n in names])
    views = {n: surface_views(areas[n], terr, i, ids=(home or {}).get(n)) for i, n in enumerate(names)} \
        if tighten else {}
    kept, kept_xyz, stats = {}, {}, {}
    for i, n in enumerate(names):
        f, arr = info[n], data[n]
        own = f["owner"] == n
        st = {"covers": 0, "empty": 0, "reach": 0, "needles": 0, "minority": 0, "unseen_elsewhere": 0, "blended": 0}
        if tighten:
            unseen = np.nonzero(own & ~f["seen"])[0]
            drop = unseen[others_only(terr, f["centres"][unseen], i)]
            own[drop] = False
            st["unseen_elsewhere"] = int(len(drop))
            # a few Gaussians in a cell a neighbour keeps most of: specks of this area's version
            seen_own = np.nonzero(own & f["seen"])[0]
            uk, counts = terr
            keys = cell_keys(f["centres"][seen_own].astype(np.float64), TERRITORY_CELL)
            c = counts[np.minimum(np.searchsorted(uk, keys), len(uk) - 1)]
            few = c[:, i] < MINORITY_SHARE * c.sum(1)
            own[seen_own[few]] = False
            st["minority"] = int(few.sum())
        blended = np.zeros(0, int)
        if blend > 0:  # owned by a neighbour (not the ones tightening just removed)
            cand = np.nonzero((f["owner"] != n) & f["seen"] & (f["share"] >= BLEND_MIN_SHARE))[0]
            mine = terr[1][:, i] > 0
            if len(cand) and mine.any():
                tree = cKDTree(key_centres(terr[0][mine], TERRITORY_CELL))
                d = tree.query(f["centres"][cand].astype(np.float64), distance_upper_bound=blend + TERRITORY_CELL)[0]
                fade = 1.0 - np.maximum(d - 0.5 * TERRITORY_CELL, 0.0) / blend
                ok = np.isfinite(d) & (fade > 0.05)
                blended, fade = cand[ok], fade[ok]
        rows = np.concatenate([np.nonzero(own)[0], blended])
        fades = np.concatenate([np.ones(int(own.sum())), fade if len(blended) else np.zeros(0)])
        if tighten and len(rows):
            measured, empty, covers = (np.zeros(len(rows), np.int32) for _ in range(3))
            xyz = f["centres"][rows]
            for m in f["neighbours"]:
                me, em, co = neighbour_evidence(areas[m], xyz, views[m])
                measured += me
                empty += em
                covers += co
            enough = lambda k: (k >= EMPTY_VIEWS) & (k >= EMPTY_SHARE * measured)  # noqa: E731
            cov = enough(covers) & f["seen"][rows]
            emp = enough(empty) & (f["on_own"][rows] == 0) & f["seen"][rows] & ~cov
            reach = reaches_across(arr, A, f["centres"], rows, terr, i) & ~cov & ~emp
            ndl = needles(arr, rows) & ~cov & ~emp & ~reach
            st["covers"], st["empty"], st["reach"], st["needles"] = \
                int(cov.sum()), int(emp.sum()), int(reach.sum()), int(ndl.sum())
            ok = ~(cov | emp | reach | ndl)
            rows, fades = rows[ok], fades[ok]
        order = np.argsort(rows, kind="stable")
        rows, fades = rows[order], fades[order]
        out = arr[rows]
        soft = np.nonzero(fades < 1.0)[0]
        st["blended"] = int(len(soft))
        scale_opacity(out, soft, fades[soft])
        kept[n], kept_xyz[n], stats[n] = out, f["centres"][rows], st
    return kept, kept_xyz, stats


def assemble(site_dir, splats, out_dir, seed=0, color_match="local", tighten=True, blend=BLEND_WIDTH):
    """splats: {area name: PLY path}. Writes the owned Gaussians per area, site.ply and per-level
    files to out_dir; returns the report. color_match: local, global or off; tighten: remove
    outliers next to the neighbours; blend: width of the cross-fade at the seams (m, 0: a hard
    cut). See the module doc."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    with open(os.path.join(site_dir, ms.SITE_FILE)) as f:
        site = json.load(f)
    unknown = sorted(set(splats) - set(site["areas"]))
    if unknown:
        raise SystemExit(f"{TAG} not areas of the site: {', '.join(unknown)} (areas: {', '.join(site['areas'])})")
    names = sorted(splats)
    areas = {n: ms.Session(n, os.path.join(site_dir, site["areas"][n]["folder"])) for n in site["areas"]}
    data, comments, A_all = {}, None, None
    for n in names:
        arr, com = read_ply(splats[n])
        A, err, second = splat_orientation(arr, areas[n].points, rng)
        log(f"{n}: {len(arr):,} Gaussians from {splats[n]}; splat frame = {np.round(A).astype(int).tolist()} x site "
            f"frame (opaque Gaussians {err * 100:.1f} cm from the area's LiDAR points; next best {second * 100:.0f} cm)")
        if err > MAX_FRAME_ERROR or err > 0.5 * second:
            raise SystemExit(f"{TAG} {n}: the splat does not line up with its area in the site frame "
                             f"({err * 100:.0f} cm). Train the area from the site's {site['areas'][n]['folder']} "
                             f"folder (its {ms.AREA_FILE} makes the pipeline keep the site frame), with a "
                             f"container that has this version of main.py")
        if A_all is not None and not np.allclose(A, A_all):
            raise SystemExit(f"{TAG} {n} was exported in a different orientation than {names[0]}; train all areas "
                             f"with the same model and PLY export settings")
        A_all = A
        data[n] = arr
        comments = comments if comments is not None else com
    # Areas whose cameras could see a splat's Gaussians: camera boxes within reach. Only areas with
    # a splat compete: an area not trained yet must not take Gaussians it would not replace.
    boxes = {n: (ms.camera_centres(areas[n].rec).min(0) - VISIBLE_MAX_DEPTH,
                 ms.camera_centres(areas[n].rec).max(0) + VISIBLE_MAX_DEPTH) for n in names}
    weights = own_area_weights(areas)  # all areas' cameras, trained or not, decide where a view was taken
    for n in names:
        w = np.array(list(weights[n].values()))
        if len(w):
            log(f"{n}: {np.mean(w < 0.5):.0%} of its views were taken among another area's cameras (weighted down)")
    visitors, ends = visitor_frames(areas, weights, names)
    home = {m: [i for i in areas[m].reg_ids if i not in visitors.get(m, ())] or list(areas[m].reg_ids) for m in names}
    for n in names:
        if visitors[n]:
            log(f"{n}: its first {ends[n][0]} and last {ends[n][1]} frames were taken in a neighbour's space; they "
                f"count only for surfaces they saw from much closer than the neighbour's own frames, and what only "
                f"they saw is otherwise left out")
    info, samples, report_areas = {}, {}, {}
    for n in names:
        arr = data[n]
        centres = (np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float64) @ A_all).astype(np.float32)
        finite = np.isfinite(centres).all(1)
        cands = [m for m in names if np.any(np.all((centres[finite] >= boxes[m][0]) & (centres[finite] <= boxes[m][1]), 1))]
        if n not in cands:
            cands.append(n)
        S = np.zeros((len(arr), len(cands)), np.float32)
        near = np.full((len(arr), len(cands)), np.inf, np.float32)  # closest own-part view of each area
        on_surf = np.zeros((len(arr), len(cands)), np.uint16)  # its own-part views that measured a surface there
        empty_at = np.zeros((len(arr), len(cands)), np.uint16)  # ... that saw through the place
        t1 = time.time()
        for k, m in enumerate(cands):
            sc, _, em, on_surface, nr = view_scores(areas[m], centres[finite], rng, weights.get(m), evidence=True,
                                                    ids=home[m], nearest=True)
            S[finite, k], near[finite, k], on_surf[finite, k], empty_at[finite, k] = sc, nr, on_surface, em
        on_own = on_surf[:, cands.index(n)].copy()  # where it lies on a surface its own LiDAR measured
        # A session's frames in a neighbour's space count only where they saw a surface that the
        # other areas' own frames measured in the same place (not a moved object or a misplaced copy)
        # from much closer than any of those frames (e.g. the floor under where the session started):
        # there they are the best views. Elsewhere they score nothing, and what only they saw is left out.
        visitor_only = np.zeros(len(arr), bool)
        home_n = S[:, cands.index(n)].copy()
        for k, m in enumerate(cands):
            if not visitors[m]:
                continue
            vs, vn = view_scores(areas[m], centres[finite], rng, weights.get(m), ids=sorted(visitors[m]), nearest=True)
            others = [c for c in range(len(cands)) if c != k]
            if others:
                closest_other = near[finite][:, others].min(1)
                agrees = (on_surf[finite][:, others].sum(1) >= 1) & (empty_at[finite][:, others].sum(1) == 0)
            else:
                closest_other, agrees = np.full(len(vs), np.inf, np.float32), np.ones(len(vs), bool)
            closer = (vs > 0) & (vn < VISITOR_CLOSER * closest_other) & agrees
            S[finite, k] += np.where(closer, vs, 0.0).astype(np.float32)
            if m == n:
                visitor_only[finite] = (vs > 0) & ~closer & (home_n[finite] <= 0)
        owner = np.array(cands)[np.argmax(S, 1)]
        seen = S.max(1) > 0
        owner[~seen] = n
        owner[visitor_only] = ""
        mine = S[:, cands.index(n)]
        best_other = np.max(np.where(np.array(cands)[None] == n, 0.0, S), 1) if len(cands) > 1 else np.zeros(len(arr))
        info[n] = {"centres": centres, "owner": owner, "seen": seen, "on_own": on_own,
                   "neighbours": [m for m in cands if m != n],
                   "share": (mine / np.maximum(mine + best_other, 1e-12)).astype(np.float32)}
        keep = owner == n
        rgb = dc_color(arr) if color_match != "off" else None
        if rgb is not None:
            # color carriers this area and a neighbour both see, to compare the two splats' colors
            base = finite & color_carriers(arr) & (S[:, cands.index(n)] > 0)
            for k, m in enumerate(cands):
                if m != n:
                    sel = np.nonzero(base & (S[:, k] > 0))[0]
                    if len(sel) > COLOR_SAMPLES:
                        sel = np.sort(rng.choice(sel, COLOR_SAMPLES, replace=False))
                    samples[(n, m)] = (centres[sel].astype(np.float64), rgb[sel])
        given = {m: int((owner == m).sum()) for m in cands if m != n and (owner == m).any()}
        report_areas[n] = {"input": os.path.abspath(splats[n]), "gaussians": int(len(arr)), "owned": int(keep.sum()),
                           "given_to": given, "unseen": int((~seen & ~visitor_only).sum()),
                           "visitor_frames": len(visitors[n]), "seen_only_from_visitor_frames": int(visitor_only.sum()),
                           "level": site["areas"][n].get("level", 0)}
        log(f"{n}: owns {keep.sum():,} of {len(arr):,} Gaussians ({keep.mean():.0%}); "
            + (", ".join(f"{v:,} owned by {m}" for m, v in given.items()) or "none owned by other areas")
            + (f"; {visitor_only.sum():,} seen only from its frames in a neighbour's space (and not from much "
               f"closer) left out" if visitors[n] else "")
            + f"; {report_areas[n]['unseen']:,} seen by no area [{time.time() - t1:.0f} s]")
    t1 = time.time()
    kept, kept_xyz, stats = tighten_and_blend(names, data, info, A_all, tighten, blend, areas, home)
    del info
    for n in names:
        st, r = stats[n], report_areas[n]
        r.update({"kept": int(len(kept[n])), "blended": st["blended"],
                  "removed": {k: st[k] for k in ("covers", "empty", "reach", "needles", "minority", "unseen_elsewhere")}})
        removed = sum(r["removed"].values())
        log(f"{n}: keeps {len(kept[n]):,}" + (f", {st['blended']:,} of them fading out within {blend:g} m past "
                                             f"the seam" if blend > 0 else "")
            + (f"; removed {removed:,}: {st['needles']:,} needles (streaks), {st['covers']:,} in front of a "
               f"neighbour's own surfaces as its views saw them, {st['empty']:,} more in space its LiDAR saw "
               f"through, {st['reach']:,} large ones reaching over its surfaces, {st['minority']:,} specks in "
               f"cells it keeps most of, {st['unseen_elsewhere']:,} seen by no area inside its part"
               if tighten else ""))
    log(f"seams tightened and blended [{time.time() - t1:.0f} s]")
    color_report = {"mode": "off"}
    if color_match != "off":
        t1 = time.time()
        color_report = match_colors(samples, kept, kept_xyz, color_match)
        if color_report["pairs"]:
            log(f"color matched [{time.time() - t1:.0f} s]")
    del samples, kept_xyz
    os.makedirs(out_dir, exist_ok=True)
    comments = list(comments or [])
    for n in names:
        write_ply(os.path.join(out_dir, f"{n}.ply"), kept[n], comments)
    all_areas = concat([kept[n] for n in names])
    write_ply(os.path.join(out_dir, "site.ply"), all_areas, comments)
    outputs = {"site": os.path.join(out_dir, "site.ply")}
    levels = sorted({report_areas[n]["level"] for n in names})
    if len(levels) > 1:
        for lv in levels:
            sel = [n for n in names if report_areas[n]["level"] == lv]
            p = os.path.join(out_dir, f"site_level{lv}.ply")
            write_ply(p, concat([kept[n] for n in sel]), comments)
            outputs[f"level {lv}"] = p
    missing = sorted(set(site["areas"]) - set(names))
    report = {"site": os.path.abspath(site_dir), "orientation": A_all.tolist(), "areas": report_areas,
              "gaussians": int(len(all_areas)), "outputs": outputs, "areas_without_splat": missing,
              "color": color_report, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(out_dir, "assembly.json"), "w") as f:
        json.dump(report, f, indent=2)
    log(f"site.ply: {len(all_areas):,} Gaussians from {len(names)} areas"
        + (f", {len(levels)} levels" if len(levels) > 1 else "")
        + (f"; no splat given for {', '.join(missing)}" if missing else "") + f" -> {out_dir}")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, help="Site folder (site.json + areas/) from merge_sessions.py --per-area")
    ap.add_argument("--splat", action="append", default=[], metavar="AREA=PLY",
                    help="An area's trained splat (repeat per area)")
    ap.add_argument("--splats", help="Folder with one <area>.ply (or <area>*.ply) per area, instead of --splat")
    ap.add_argument("--output", required=True, help="Folder for <area>.ply, site.ply, site_level<k>.ply, assembly.json")
    ap.add_argument("--color-match", choices=("local", "global", "off"), default="local",
                    help="Match the areas' colors: a gain per area and, with local (default), a "
                         "correction where they meet that fades out by 1.5 m; off keeps the trained colors")
    ap.add_argument("--blend", type=float, default=BLEND_WIDTH, metavar="METRES",
                    help=f"Cross-fade the areas over this width past each seam (default {BLEND_WIDTH:g}; 0: hard cut)")
    ap.add_argument("--no-tighten", action="store_true",
                    help="Keep the outliers next to the neighbours (in space a neighbour's LiDAR saw through, "
                         "large Gaussians reaching across a seam, unseen ones inside a neighbour's part)")
    args = ap.parse_args()
    splats = {}
    for s in args.splat:
        name, _, path = s.partition("=")
        splats[ms.session_name(name, set())] = path
    if args.splats:
        with open(os.path.join(args.site, ms.SITE_FILE)) as f:
            areas = json.load(f)["areas"]
        for n in areas:
            found = sorted(glob.glob(os.path.join(args.splats, f"{n}.ply")) or glob.glob(os.path.join(args.splats, f"{n}*.ply")))
            if found and n not in splats:
                splats[n] = found[0]
    if not splats:
        sys.exit(f"{TAG} no splats given (--splat AREA=PLY or --splats DIR)")
    assemble(args.site, splats, args.output, color_match=args.color_match, tighten=not args.no_tighten,
             blend=max(args.blend, 0.0))


if __name__ == "__main__":
    main()
