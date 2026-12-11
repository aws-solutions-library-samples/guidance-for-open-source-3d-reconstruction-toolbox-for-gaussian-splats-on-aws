#!/usr/bin/env python3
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

"""Generates monocular normals (MoGe-2, pre_processing/mono_normals.py) and scale-aligned
depth maps for dn-splatter/ags-mesh training."""

import argparse
import os
import shutil
import sys
from pathlib import Path
try:
    from image_formats import IMAGE_EXTS, imwrite as imwrite_image  # /opt/ml/code/image_formats.py (on PYTHONPATH)
except ImportError:  # run from the repo: the module is in src/pipeline/
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from image_formats import IMAGE_EXTS, imwrite as imwrite_image


def convert_lidar_bins(data_dir):
    """Convert raw ARKit LiDAR depth .bin files to uint16 mm PNGs in depth/.

    Input:  <data_dir>/depths/<stem>_depth[_smoothed].bin — headerless little-endian
            float32 depth in meters, row-major, at the LiDAR's native resolution
            (256x192 on current iPhones/iPads).
    Output: <data_dir>/depth/<image_stem>.png — uint16 millimeters, same size and
            orientation as the matching RGB image, named after the (flattened)
            image file so the depth_file_path injection matches it by stem.

    ARKit stores depth in the sensor's landscape orientation. When the RGB images
    are portrait, the depth map is rotated 90 degrees clockwise to match (verified
    against COLMAP points: ~3 cm median error clockwise vs ~1 m counter-clockwise).
    Set LIDAR_DEPTH_ROTATION=ccw|none|cw to override.

    Returns the number of converted maps (0 if there is nothing to convert).
    """
    import re
    import numpy as np
    import cv2

    src_dir = os.path.join(data_dir, "depths")
    images_dir = os.path.join(data_dir, "images")
    out_dir = os.path.join(data_dir, "depth")
    if not os.path.isdir(src_dir) or not os.path.isdir(images_dir):
        return 0
    if os.path.isdir(out_dir) and any(
        f.lower().endswith(".png") for _, _, fs in os.walk(out_dir) for f in fs
    ):
        print(f"[LiDAR depth] {out_dir} already has PNGs, skipping .bin conversion")
        return 0

    bins = sorted(f for f in os.listdir(src_dir) if f.lower().endswith(".bin"))
    if not bins:
        return 0

    # Map lidar stem ("scan_000") -> image path relative to images/. Images may be
    # nested (images/<subdir>/scan_000.jpg, before clean_images_dir runs) or
    # flattened (images/<subdir>_scan_000.jpg). Depth PNGs mirror the image's
    # relative path, so dn-splatter's depth/ subdir flattening still matches.
    image_files = sorted(
        os.path.relpath(os.path.join(r, f), images_dir)
        for r, _, fs in os.walk(images_dir) for f in fs
        if f.lower().endswith(IMAGE_EXTS)
    )
    by_stem = {}
    for f in image_files:
        by_stem.setdefault(os.path.splitext(os.path.basename(f))[0], []).append(f)

    def _find_image(lidar_stem):
        matches = by_stem.get(lidar_stem) or [
            f for s, fs in by_stem.items() if s.endswith("_" + lidar_stem) for f in fs
        ]
        if len(matches) > 1:
            # Rig sessions reuse the scan name for every camera (face_iphone/scan_044.jpg,
            # face_00/scan_044.jpg, ...). The ARKit LiDAR map belongs to the iPhone frame.
            matches = [f for f in matches if "iphone" in f.lower()]
        return matches[0] if len(matches) == 1 else None

    rotation = os.environ.get("LIDAR_DEPTH_ROTATION", "auto").lower()
    os.makedirs(out_dir, exist_ok=True)
    converted, skipped = 0, []
    ranges = []
    for fname in bins:
        lidar_stem = re.sub(r"_depth(_smoothed)?$", "", os.path.splitext(fname)[0])
        img_name = _find_image(lidar_stem)
        if img_name is None:
            skipped.append(f"{fname} (no matching image)")
            continue
        img = cv2.imread(os.path.join(images_dir, img_name), cv2.IMREAD_UNCHANGED)
        if img is None:
            skipped.append(f"{fname} (unreadable image {img_name})")
            continue
        img_h, img_w = img.shape[:2]

        raw = np.fromfile(os.path.join(src_dir, fname), dtype="<f4")
        # Infer the sensor shape: landscape with the RGB aspect ratio, falling back
        # to the standard ARKit 256x192.
        long_side, short_side = max(img_w, img_h), min(img_w, img_h)
        h = int(round(np.sqrt(raw.size * short_side / long_side)))
        w = raw.size // h if h else 0
        if h * w != raw.size:
            h, w = 192, 256
        if h * w != raw.size:
            skipped.append(f"{fname} ({raw.size} floats is not a recognised depth size)")
            continue
        depth = raw.reshape(h, w)

        portrait_rgb = img_h > img_w
        landscape_depth = w > h
        rot = rotation
        if rot == "auto":
            rot = "cw" if portrait_rgb and landscape_depth else "none"
        if rot == "cw":
            depth = np.rot90(depth, -1)
        elif rot == "ccw":
            depth = np.rot90(depth, 1)

        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        depth[depth < 0] = 0.0
        if depth.shape != (img_h, img_w):
            # Nearest-neighbour avoids blending foreground/background depth at edges.
            depth = cv2.resize(np.ascontiguousarray(depth), (img_w, img_h),
                               interpolation=cv2.INTER_NEAREST)
        depth_mm = np.clip(depth * 1000.0, 0, 65535).astype(np.uint16)
        out_path = os.path.join(out_dir, os.path.splitext(img_name)[0] + ".png")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        cv2.imwrite(out_path, depth_mm)
        valid = depth[depth > 0]
        if valid.size:
            ranges.append((float(valid.min()), float(valid.max())))
        converted += 1

    if converted:
        lo = min(r[0] for r in ranges) if ranges else 0.0
        hi = max(r[1] for r in ranges) if ranges else 0.0
        print(f"[LiDAR depth] Converted {converted}/{len(bins)} .bin maps -> {out_dir} "
              f"(rotation={rot}, range {lo:.2f}-{hi:.2f} m)")
    for s in skipped[:5]:
        print(f"[LiDAR depth] WARNING: skipped {s}")
    if len(skipped) > 5:
        print(f"[LiDAR depth] WARNING: ... and {len(skipped) - 5} more skipped")
    return converted


# Ensures colmap/sparse symlink exists for depth alignment script
def ensure_colmap_sparse_link(data_dir):
    """Create colmap/sparse symlink if sparse/ exists but colmap/sparse does not."""
    sparse_path = os.path.join(data_dir, "sparse")
    colmap_sparse_path = os.path.join(data_dir, "colmap", "sparse")
    if os.path.exists(sparse_path) and not os.path.exists(colmap_sparse_path):
        colmap_dir = os.path.join(data_dir, "colmap")
        os.makedirs(colmap_dir, exist_ok=True)
        os.symlink(os.path.abspath(sparse_path), colmap_sparse_path)
        print(f"Created symlink: {colmap_sparse_path} -> {sparse_path}")


# Removes non-image files, flattens image subdirectories, and removes unreadable images.
# dn-splatter's normals_from_pretrain.py and depth_from_pretrain.py iterate images/ flat
# and crash on subdirs (IsADirectoryError) or unreadable files (cv2 empty assertion).
def clean_images_dir(images_dir):
    """Flatten image subdirs, remove non-image files, and remove OpenCV-unreadable images."""
    import cv2
    valid_extensions = IMAGE_EXTS
    removed = 0
    flattened = 0
    invalid = 0

    # Pass 1: flatten subdirs and remove non-image files
    for entry in list(os.listdir(images_dir)):
        fpath = os.path.join(images_dir, entry)
        if os.path.isdir(fpath):
            for fname in os.listdir(fpath):
                if os.path.splitext(fname)[1].lower() in valid_extensions:
                    src = os.path.join(fpath, fname)
                    dst = os.path.join(images_dir, f"{entry}_{fname}")
                    os.rename(src, dst)
                    flattened += 1
            shutil.rmtree(fpath)
            print(f"Flattened subdir {entry}: moved {flattened} images")
        elif os.path.isfile(fpath) and os.path.splitext(entry)[1].lower() not in valid_extensions:
            os.remove(fpath)
            removed += 1

    # Pass 2: remove any image-extension file that OpenCV cannot decode
    for entry in list(os.listdir(images_dir)):
        fpath = os.path.join(images_dir, entry)
        if os.path.isfile(fpath) and os.path.splitext(entry)[1].lower() in valid_extensions:
            img = cv2.imread(fpath)
            if img is None:
                print(f"WARNING: Removing unreadable image: {fpath}")
                os.remove(fpath)
                invalid += 1

    print(f"clean_images_dir: flattened={flattened}, removed_non_image={removed}, removed_invalid={invalid}, "
          f"remaining={len([f for f in os.listdir(images_dir) if os.path.isfile(os.path.join(images_dir, f))])}")


_IMAGE_EXTS = IMAGE_EXTS


def _flat_key(rel_path):
    """Flattened stem of a path relative to images/ (or masks/, depth/).

    Matches clean_images_dir's flattening: "face_00/scan_044.jpg" -> "face_00_scan_044".
    A doubled image extension (COLMAP mask naming, "scan_044.jpg.png") is dropped too.
    """
    stem = os.path.splitext(rel_path)[0]
    if os.path.splitext(stem)[1].lower() in _IMAGE_EXTS:
        stem = os.path.splitext(stem)[0]
    return "_".join(Path(stem).parts)


def _image_wh(path):
    """(width, height) of an image file read from its header, or None if unreadable."""
    try:
        from PIL import Image
        with Image.open(path) as img:
            return img.size
    except Exception:
        pass
    import cv2
    img = cv2.imread(path)
    return None if img is None else (img.shape[1], img.shape[0])


def _center_crop_box(src_w, src_h, dst_w, dst_h):
    """(x0, y0, crop_w, crop_h) of the centered crop with the dst aspect ratio.

    This is the crop main() takes before resizing mixed-size images to a common size.
    Everything that maps data onto those images must use the same box.
    """
    target_ratio = dst_w / dst_h
    img_ratio = src_w / src_h
    x0, y0, crop_w, crop_h = 0, 0, src_w, src_h
    if img_ratio > target_ratio:
        crop_w = int(src_h * target_ratio)
        x0 = (src_w - crop_w) // 2
    elif img_ratio < target_ratio:
        crop_h = int(src_w / target_ratio)
        y0 = (src_h - crop_h) // 2
    return x0, y0, crop_w, crop_h


def _crop_resize(arr, dst_w, dst_h, interpolation):
    """Center-crop arr to the dst aspect ratio, then resize it to dst_w x dst_h."""
    import cv2
    h, w = arr.shape[:2]
    x0, y0, crop_w, crop_h = _center_crop_box(w, h, dst_w, dst_h)
    return cv2.resize(arr[y0:y0 + crop_h, x0:x0 + crop_w], (dst_w, dst_h),
                      interpolation=interpolation)


def _sync_cropped_images(data_dir, resized, dst_w, dst_h):
    """Apply main()'s crop + resize to the other data that describes those images.

    resized maps a flattened image stem to the image's original (width, height).
    transforms.json was written for the original images, so without this the cropped
    frames keep their old size and intrinsics, and their masks and depth maps stay
    uncropped. COLMAP is left as is; _generate_sfm_depths_pycolmap maps its pixels.
    """
    import json
    import cv2

    if not resized:
        return
    # Masks and any existing depth maps, nested (masks/face_00/scan_044.png) or flat.
    synced = 0
    for sub in ("masks", "depth", "depth_images"):
        sub_dir = os.path.join(data_dir, sub)
        for root, _, files in os.walk(sub_dir):
            for fname in files:
                if not fname.lower().endswith(_IMAGE_EXTS):
                    continue
                path = os.path.join(root, fname)
                if _flat_key(os.path.relpath(path, sub_dir)) not in resized:
                    continue
                arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                if arr is None or arr.shape[1::-1] == (dst_w, dst_h):
                    continue
                imwrite_image(path, _crop_resize(arr, dst_w, dst_h, cv2.INTER_NEAREST))
                synced += 1
    if synced:
        print(f"Cropped and resized {synced} masks/depth maps to {dst_w}x{dst_h} to match their images")

    # Per-frame intrinsics: the crop shifts the principal point, the resize scales all.
    transforms_path = os.path.join(data_dir, "transforms.json")
    if not os.path.isfile(transforms_path):
        return
    with open(transforms_path, "r") as f:
        meta = json.load(f)
    updated, shared = 0, 0
    for frame in meta.get("frames", []):
        parts = Path(frame.get("file_path", "")).parts
        if parts and parts[0] == "images":
            parts = parts[1:]
        key = _flat_key(os.path.join(*parts)) if parts else None
        if key not in resized:
            continue
        if not all(k in frame for k in ("fl_x", "fl_y", "cx", "cy")):
            shared += 1
            continue
        src_w = int(frame.get("w", resized[key][0]))
        src_h = int(frame.get("h", resized[key][1]))
        x0, y0, crop_w, crop_h = _center_crop_box(src_w, src_h, dst_w, dst_h)
        sx, sy = dst_w / crop_w, dst_h / crop_h
        frame["fl_x"] = float(frame["fl_x"]) * sx
        frame["fl_y"] = float(frame["fl_y"]) * sy
        frame["cx"] = (float(frame["cx"]) - x0) * sx
        frame["cy"] = (float(frame["cy"]) - y0) * sy
        frame["w"], frame["h"] = dst_w, dst_h
        updated += 1
    if updated:
        with open(transforms_path, "w") as f:
            json.dump(meta, f, indent=4)
        print(f"Updated transforms.json intrinsics for {updated} cropped frames")
    if shared:
        print(f"WARNING: {shared} cropped frames use the shared intrinsics in transforms.json, "
              f"which cannot describe both image sizes; those frames will be misaligned")


def _drop_fully_masked_frames(data_dir, transforms_path):
    """Remove frames whose mask keeps no pixel, e.g. X5 tiles that only see the operator or rig.

    dn-splatter's depth loss averages over the unmasked pixels, so such a frame gives NaN
    and ends training. The image file is deleted as well, because normals, mono depth and
    SfM depth are generated from transforms.json and images/ and must keep matching the
    frame list (the gsplat path does the same in remove_fully_masked_images_for_gsplat).

    Returns the number of dropped frames.
    """
    import json
    import numpy as np
    from PIL import Image

    with open(transforms_path, "r") as f:
        meta = json.load(f)
    frames = meta.get("frames", [])
    kept, dropped = [], []
    for fr in frames:
        mask_path = os.path.join(data_dir, fr["mask_path"]) if "mask_path" in fr else None
        if mask_path and os.path.isfile(mask_path):
            with Image.open(mask_path) as m:
                if not (np.asarray(m.convert("L")) > 127).any():
                    dropped.append(fr)
                    continue
        kept.append(fr)
    if not dropped:
        return 0
    if not kept:
        print(f"WARNING: the mask of every one of the {len(frames)} frames hides the whole image "
              f"(inverted masks?); keeping them all")
        return 0
    for fr in dropped:
        img = os.path.join(data_dir, fr["file_path"])
        if os.path.isfile(img):
            os.remove(img)
    meta["frames"] = kept
    with open(transforms_path, "w") as f:
        json.dump(meta, f, indent=2)
    names = [os.path.basename(fr["file_path"]) for fr in dropped]
    print(f"Dropped {len(dropped)}/{len(frames)} frames whose mask hides the whole image: "
          f"{', '.join(names[:8])}{' ...' if len(names) > 8 else ''}")
    return len(dropped)


def _generate_sfm_depths_pycolmap(data_dir: str, colmap_sparse: str) -> None:
    """Generate per-image SFM depth maps from a COLMAP reconstruction using pycolmap 4.x.

    Uses pycolmap.Reconstruction which correctly handles COLMAP 4.x rig format
    (rigs.bin/frames.bin) that breaks the legacy read_images_binary approach.
    Outputs to <data_dir>/sfm_depths/ as .npy files.
    """
    import numpy as np
    import pycolmap

    recon = pycolmap.Reconstruction(colmap_sparse)
    print(f"[SFM depths] Loaded: {recon.num_images()} images, "
          f"{recon.num_points3D()} 3D points")

    if recon.num_points3D() == 0:
        raise ValueError("Reconstruction has 0 3D points — cannot generate SFM depths")

    sfm_depths_dir = os.path.join(data_dir, "sfm_depths")
    os.makedirs(sfm_depths_dir, exist_ok=True)

    # COLMAP stores image names relative to the image root, e.g.
    # "face_iphone/scan_000.jpg". clean_images_dir() flattens such files to
    # images/face_iphone_scan_000.jpg, and mono_depth is named from the flattened
    # file. Derive SFM depth stems the same way so both sets match; otherwise the
    # reconcile step deletes every real SFM depth and keeps only zero stubs.
    def _flat_stem(colmap_name):
        return "_".join(Path(os.path.splitext(colmap_name)[0]).parts)

    # Build a stem->camera map so stubs have the correct (H, W).
    # Fall back to reading the image file if the camera lookup fails.
    stem_to_hw = {}
    for image_id, image in recon.images.items():
        cam = recon.cameras[image.camera_id] if image.camera_id in recon.cameras else None
        if cam is not None:
            stem = _flat_stem(image.name)
            stem_to_hw[stem] = (cam.height, cam.width)

    # Size every map like the image on disk, not like its COLMAP camera: main() may have
    # center-cropped and resized mixed-size images after COLMAP ran, and align_depth.py
    # stacks these maps with mono depth computed from the images on disk.
    images_dir = os.path.join(data_dir, "images")
    disk_wh = {}
    if os.path.isdir(images_dir):
        for fname in os.listdir(images_dir):
            if os.path.splitext(fname)[1].lower() in IMAGE_EXTS:
                wh = _image_wh(os.path.join(images_dir, fname))
                if wh is not None:
                    disk_wh[os.path.splitext(fname)[0]] = wh

    # Masks from transforms.json, by flattened image stem. Masked pixels get no SfM depth:
    # the operator and rig are not in the point cloud, so the points that project there
    # lie behind them, and fitting mono depth to those would skew the depth alignment.
    stem_to_mask = {}
    _tf_path = os.path.join(data_dir, "transforms.json")
    if os.path.isfile(_tf_path):
        import json
        with open(_tf_path, "r") as f:
            for fr in json.load(f).get("frames", []):
                if "mask_path" in fr:
                    stem_to_mask[os.path.splitext(os.path.basename(fr["file_path"]))[0]] = \
                        os.path.join(data_dir, fr["mask_path"])

    # Pre-create zero depth maps for every image so the count always matches mono_depth.
    # Images with no triangulated points will keep their zero map; images with points
    # will have their map overwritten below.
    if os.path.isdir(images_dir):
        for fname in os.listdir(images_dir):
            if os.path.splitext(fname)[1].lower() in IMAGE_EXTS:
                stem = os.path.splitext(fname)[0]
                zero_path = os.path.join(sfm_depths_dir, stem + ".npy")
                if not os.path.exists(zero_path):
                    if stem in disk_wh:
                        W, H = disk_wh[stem]
                    elif stem in stem_to_hw:
                        H, W = stem_to_hw[stem]
                    else:
                        H, W = 1, 1
                    np.save(zero_path, np.zeros((H, W), dtype=np.float32))

    # All 3D points as one array, plus an id->row lookup for observation-based images.
    point_ids = np.fromiter(recon.points3D.keys(), dtype=np.int64)
    all_xyz = np.stack([np.asarray(recon.points3D[int(pid)].xyz) for pid in point_ids])
    id_to_row = {int(pid): i for i, pid in enumerate(point_ids)}

    def _project(cam, pts_cam):
        """Project camera-space points (N,3, z>0) to pixel coords (N,2)."""
        xy = pts_cam[:, :2] / pts_cam[:, 2:3]
        try:
            uv = np.asarray(cam.img_from_cam(xy), dtype=np.float64)
            if uv.shape == xy.shape:
                return uv
        except Exception:
            pass
        # Fallback: pinhole intrinsics (exact for PINHOLE / SIMPLE_PINHOLE).
        K = np.asarray(cam.calibration_matrix(), dtype=np.float64)
        return xy @ K[:2, :2].T + K[:2, 2]

    generated = 0
    filled_counts = []
    all_depth_samples = []
    used_all_points = 0
    cropped_maps = 0
    masked_maps = 0
    for image_id, image in recon.images.items():
        has_pose = image.has_pose() if callable(image.has_pose) else image.has_pose
        if not has_pose:
            continue
        if disk_wh and _flat_stem(image.name) not in disk_wh:
            continue  # image was removed (e.g. fully masked); no mono depth to align
        cam = recon.cameras[image.camera_id]
        W, H = disk_wh.get(_flat_stem(image.name), (cam.width, cam.height))
        # The disk image differs from the camera when main() cropped and resized it:
        # map COLMAP pixel coordinates through the same crop + scale.
        crop = None
        if (W, H) != (cam.width, cam.height):
            x0, y0, crop_w, crop_h = _center_crop_box(cam.width, cam.height, W, H)
            crop = (x0, y0, W / crop_w, H / crop_h)
            cropped_maps += 1
        depth_map = np.zeros((H, W), dtype=np.float32)

        cfw = image.cam_from_world() if callable(image.cam_from_world) else image.cam_from_world
        R = np.asarray(cfw.rotation.matrix(), dtype=np.float64)
        t = np.asarray(cfw.translation, dtype=np.float64)

        # Prefer the image's own 2D-3D observations (they encode visibility).
        # Models built from known poses (e.g. ARKit/iPhone captures) often have
        # points3D but no per-image keypoints; in that case project every 3D point
        # and resolve occlusion with a coarse depth test below.
        obs_rows = []
        for p2d in image.points2D:
            has3d = p2d.has_point3D() if callable(p2d.has_point3D) else p2d.has_point3D
            if has3d and int(p2d.point3D_id) in id_to_row:
                obs_rows.append(id_to_row[int(p2d.point3D_id)])
        if obs_rows:
            xyz = all_xyz[np.asarray(obs_rows)]
        else:
            xyz = all_xyz
            used_all_points += 1

        pts_cam = xyz @ R.T + t
        pts_cam = pts_cam[pts_cam[:, 2] > 1e-6]
        if len(pts_cam):
            uv = _project(cam, pts_cam)
            if crop is not None:
                x0, y0, sx, sy = crop
                uv = np.column_stack([(uv[:, 0] - x0) * sx, (uv[:, 1] - y0) * sy])
            u = np.round(uv[:, 0]).astype(np.int64)
            v = np.round(uv[:, 1]).astype(np.int64)
            z = pts_cam[:, 2].astype(np.float32)
            inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            u, v, z = u[inb], v[inb], z[inb]

            if not obs_rows and len(z):
                # Without visibility info, background points can land on pixels
                # where the foreground surface is simply unsampled. Reject points
                # much deeper than the nearest point in their 16x16-pixel block.
                B = 16
                bw = (W + B - 1) // B
                blk = (v // B) * bw + (u // B)
                blk_min = np.full(((H + B - 1) // B) * bw, np.inf, dtype=np.float32)
                np.minimum.at(blk_min, blk, z)
                keep = z <= blk_min[blk] * 1.15
                u, v, z = u[keep], v[keep], z[keep]

            if len(z):
                # Per-pixel z-buffer: keep the nearest point for each pixel.
                zbuf = np.full(H * W, np.inf, dtype=np.float32)
                np.minimum.at(zbuf, v * W + u, z)
                zbuf[np.isinf(zbuf)] = 0.0
                depth_map = zbuf.reshape(H, W)

        mask_file = stem_to_mask.get(_flat_stem(image.name))
        if mask_file and os.path.isfile(mask_file):
            import cv2
            mask = cv2.imread(mask_file, cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                if mask.shape != (H, W):
                    mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
                hidden = mask <= 127
                if hidden.any():
                    depth_map[hidden] = 0.0
                    masked_maps += 1

        filled = int((depth_map > 0).sum())
        filled_counts.append(filled)
        if filled:
            all_depth_samples.append(depth_map[depth_map > 0][:: max(1, filled // 2000)])

        stem = _flat_stem(image.name)
        np.save(os.path.join(sfm_depths_dir, stem + ".npy"), depth_map)
        generated += 1

    print(f"[SFM depths] Generated {generated} depth maps in {sfm_depths_dir}")
    if cropped_maps:
        print(f"[SFM depths] {cropped_maps} maps were mapped from their COLMAP camera size "
              f"to the cropped/resized image on disk")
    if masked_maps:
        print(f"[SFM depths] Cleared SfM depth under the mask in {masked_maps} maps")
    if used_all_points:
        print(f"[SFM depths] {used_all_points} images had no 2D-3D observations; "
              f"projected all 3D points with occlusion filtering")
    if filled_counts:
        print(f"[SFM depths] Filled pixels per image: min={min(filled_counts)} "
              f"median={int(np.median(filled_counts))} max={max(filled_counts)}")
    if all_depth_samples:
        _d = np.concatenate(all_depth_samples)
        print(f"[SFM depths] Depth range: p5={np.percentile(_d, 5):.3f} "
              f"median={np.median(_d):.3f} p95={np.percentile(_d, 95):.3f} "
              f"(alignment uses 0.1-10.0; {100 * ((_d > 0.1) & (_d < 10)).mean():.1f}% in range)")
    else:
        print("[SFM depths] WARNING: every SFM depth map is empty — depth alignment will be invalid")


def _fill_missing_depth_from_mono(data_dir, transforms_path, out_dir_name="depth_sensor",
                                  min_points=100):
    """Give frames without depth_file_path a mono depth map aligned to the SfM depth.

    Only acts when some frames already have depth_file_path. Rig sessions have ARKit
    LiDAR for the iPhone frames only, so the other cameras (e.g. Insta360 tiles) get
    their ZoeDepth map scale/shift-aligned to their SfM depth and saved as uint16 mm
    PNGs, the same format as the sensor depth. The fit is the closed form and SfM depth
    range (0.1-10 m) of dn-splatter's align_depth.py, solved one image at a time.
    Frames with fewer than min_points usable SfM depths, or a non-positive scale, use
    the median fit of the frames that could be fitted (of the sensor-depth frames if
    none of the frames without sensor depth could be).

    Returns the number of frames that were given a depth_file_path.
    """
    import json
    import numpy as np
    import cv2

    with open(transforms_path, "r") as f:
        meta = json.load(f)
    frames = meta.get("frames", [])
    missing = [fr for fr in frames if "depth_file_path" not in fr]
    if not missing or len(missing) == len(frames):
        return 0

    mono_dir = os.path.join(data_dir, "mono_depth")
    sfm_dir = os.path.join(data_dir, "sfm_depths")

    def _stem(frame):
        return os.path.splitext(os.path.basename(frame.get("file_path", "")))[0]

    def _load(path):
        return np.load(path).squeeze().astype(np.float64) if os.path.isfile(path) else None

    # mono_depth/<stem>.npy is ZoeDepth in mm, sfm_depths/<stem>.npy is in meters, so
    # the fitted scale also converts mm -> m.
    def _fit(stem):
        mono = _load(os.path.join(mono_dir, stem + ".npy"))
        sfm = _load(os.path.join(sfm_dir, stem + ".npy"))
        if mono is None or sfm is None or mono.shape != sfm.shape:
            return None
        valid = (sfm > 0.1) & (sfm < 10.0) & np.isfinite(mono)
        n_valid = int(valid.sum())
        if n_valid < min_points:
            return None
        A = np.stack([mono[valid], np.ones(n_valid)], axis=1)
        (scale, shift), *_ = np.linalg.lstsq(A, sfm[valid], rcond=None)
        return (float(scale), float(shift)) if scale > 0 else None

    fits = {}
    for fr in missing:
        fit = _fit(_stem(fr))
        if fit is not None:
            fits[_stem(fr)] = fit
    pool = list(fits.values())
    if not pool:
        # No frame without sensor depth sees enough SfM points: take the typical fit
        # from the frames that have sensor depth instead.
        for fr in frames:
            if "depth_file_path" in fr:
                fit = _fit(_stem(fr))
                if fit is not None:
                    pool.append(fit)
    if not pool:
        print(f"WARNING: no frame has enough SfM depth to align mono depth, so the "
              f"{len(missing)} frames without sensor depth cannot be filled")
        return 0
    median_fit = (float(np.median([s for s, _ in pool])),
                  float(np.median([t for _, t in pool])))

    out_dir = os.path.join(data_dir, out_dir_name)
    os.makedirs(out_dir, exist_ok=True)
    filled, used_median = 0, 0
    for fr in missing:
        stem = _stem(fr)
        mono = _load(os.path.join(mono_dir, stem + ".npy"))
        if mono is None:
            continue
        scale, shift = fits.get(stem, median_fit)
        used_median += stem not in fits
        depth_m = np.nan_to_num(scale * mono + shift, nan=0.0, posinf=0.0, neginf=0.0)
        depth_mm = np.clip(depth_m * 1000.0, 0, 65535).astype(np.uint16)
        cv2.imwrite(os.path.join(out_dir, stem + ".png"), depth_mm)
        fr["depth_file_path"] = f"{out_dir_name}/{stem}.png"
        filled += 1
    if filled:
        with open(transforms_path, "w") as f:
            json.dump(meta, f, indent=2)
    print(f"Filled depth_file_path for {filled}/{len(missing)} frames without sensor depth "
          f"using SfM-aligned mono depth in {out_dir_name}/ ({used_median} used the median fit)")
    return filled


def _ensure_depth_paths_all_or_none(data_dir, transforms_path):
    """Drop depth_file_path from every frame if only some frames have it.

    dn-splatter's normal-nerfstudio dataparser asserts that depth_file_path is set for
    every frame or for none. Without sensor depth it falls back to mono depth.
    """
    import json

    with open(transforms_path, "r") as f:
        meta = json.load(f)
    frames = meta.get("frames", [])
    with_depth = sum("depth_file_path" in fr for fr in frames)
    if 0 < with_depth < len(frames):
        for fr in frames:
            fr.pop("depth_file_path", None)
        with open(transforms_path, "w") as f:
            json.dump(meta, f, indent=2)
        marker = os.path.join(data_dir, ".sensor_depth_valid")
        if os.path.exists(marker):
            os.remove(marker)
        print(f"WARNING: depth_file_path was set on only {with_depth}/{len(frames)} frames; "
              f"removed it from every frame so training uses mono depth instead of failing")


def main():
    parser = argparse.ArgumentParser(description="Generate normals and aligned depth for dn-splatter")
    parser.add_argument("--data-dir", required=True, help="Path to dataset root")
    # MoGe-2 only: dn-splatter's own options are DSINE and Omnidata, and both have
    # non-commercial licences (DSINE code and weights, Omnidata weights).
    parser.add_argument("--normal-model", default="moge-2", choices=["moge-2"],
                        help="Normal estimation network to use")
    parser.add_argument("--skip-normals", action="store_true", help="Skip normal generation")
    parser.add_argument("--skip-depth", action="store_true", help="Skip depth alignment")
    parser.add_argument("--has-sensor-depth", action="store_true",
                        help="Sensor depth images are in depth/ dir; skip mono depth generation")
    parser.add_argument("--generate-depth-masks", action="store_true",
                        help="Generate depth-normal consistency masks (required for ags-mesh)")
    args = parser.parse_args()

    data_dir = args.data_dir
    images_dir = os.path.join(data_dir, "images")

    # Clean non-image files
    if os.path.exists(images_dir):
        clean_images_dir(images_dir)

    # Normalize image dimensions after flattening — mixed sizes crash depth_from_pretrain.py
    # (torch.stack requires identical tensor shapes). Must run after clean_images_dir flattens
    # subdirectories so all images are in the flat images/ directory.
    if os.path.exists(images_dir):
        import cv2 as _cv2
        _img_files = [f for f in os.listdir(images_dir)
                      if f.lower().endswith(IMAGE_EXTS)
                      and os.path.isfile(os.path.join(images_dir, f))]
        if _img_files:
            _dims = set()
            for _f in _img_files:
                _img = _cv2.imread(os.path.join(images_dir, _f))
                if _img is not None:
                    _dims.add((_img.shape[1], _img.shape[0]))
            if len(_dims) > 1:
                print(f"Mixed image dimensions detected {_dims} — normalizing to smallest common size")
                _target_w = min(d[0] for d in _dims)
                _target_h = min(d[1] for d in _dims)
                _resized = {}  # flattened image stem -> original (width, height)
                for _f in _img_files:
                    _fp = os.path.join(images_dir, _f)
                    _img = _cv2.imread(_fp)
                    if _img is None:
                        continue
                    _h, _w = _img.shape[:2]
                    if _w != _target_w or _h != _target_h:
                        _img = _crop_resize(_img, _target_w, _target_h, _cv2.INTER_AREA)
                        imwrite_image(_fp, _img)
                        _resized[os.path.splitext(_f)[0]] = (_w, _h)
                print(f"Normalized {len(_resized)}/{len(_img_files)} images to {_target_w}x{_target_h}")
                # transforms.json, masks and depth maps still describe the uncropped images.
                _sync_cropped_images(data_dir, _resized, _target_w, _target_h)

                # Resize masks to match the new image dimensions
                _masks_dir = os.path.join(data_dir, "masks")
                if os.path.isdir(_masks_dir):
                    _mask_files = [f for f in os.listdir(_masks_dir)
                                   if f.lower().endswith(IMAGE_EXTS)
                                   and os.path.isfile(os.path.join(_masks_dir, f))]
                    _mask_resized = 0
                    for _mf in _mask_files:
                        _mp = os.path.join(_masks_dir, _mf)
                        _mask = _cv2.imread(_mp, _cv2.IMREAD_GRAYSCALE)
                        if _mask is None:
                            continue
                        _mh, _mw = _mask.shape[:2]
                        if _mw != _target_w or _mh != _target_h:
                            _mask = _cv2.resize(_mask, (_target_w, _target_h),
                                                interpolation=_cv2.INTER_NEAREST)
                            _cv2.imwrite(_mp, _mask)
                            _mask_resized += 1
                    if _mask_resized:
                        print(f"Resized {_mask_resized} masks to {_target_w}x{_target_h}")

            else:
                # Uniform dimensions — still resize masks if they don't match
                _target_w, _target_h = next(iter(_dims))
                _masks_dir = os.path.join(data_dir, "masks")
                if os.path.isdir(_masks_dir):
                    _mask_files = [f for f in os.listdir(_masks_dir)
                                   if f.lower().endswith(IMAGE_EXTS)
                                   and os.path.isfile(os.path.join(_masks_dir, f))]
                    _mask_resized = 0
                    for _mf in _mask_files:
                        _mp = os.path.join(_masks_dir, _mf)
                        _mask = _cv2.imread(_mp, _cv2.IMREAD_GRAYSCALE)
                        if _mask is None:
                            continue
                        _mh, _mw = _mask.shape[:2]
                        if _mw != _target_w or _mh != _target_h:
                            _mask = _cv2.resize(_mask, (_target_w, _target_h),
                                                interpolation=_cv2.INTER_NEAREST)
                            _cv2.imwrite(_mp, _mask)
                            _mask_resized += 1
                    if _mask_resized:
                        print(f"Resized {_mask_resized} masks to {_target_w}x{_target_h}")

                # Update transforms.json intrinsics to match the new image dimensions
                _transforms_path = os.path.join(data_dir, "transforms.json")
                if os.path.isfile(_transforms_path):
                    import json as _json
                    with open(_transforms_path, 'r') as _f:
                        _tdata = _json.load(_f)
                    _cam_w = _tdata.get('w', _target_w)
                    _cam_h = _tdata.get('h', _target_h)
                    if _cam_w != _target_w or _cam_h != _target_h:
                        _sx = _target_w / _cam_w
                        _sy = _target_h / _cam_h
                        _tdata['w'] = _target_w
                        _tdata['h'] = _target_h
                        for _k in ('fl_x', 'cx'):
                            if _k in _tdata:
                                _tdata[_k] = _tdata[_k] * _sx
                        if 'fl_y' in _tdata:
                            _tdata['fl_y'] = _tdata['fl_y'] * _sy
                        if 'cy' in _tdata:
                            _tdata['cy'] = _tdata['cy'] * _sy
                        for _frame in _tdata.get('frames', []):
                            for _k in ('w', 'h', 'fl_x', 'fl_y', 'cx', 'cy'):
                                if _k in _frame:
                                    _s = _sx if _k in ('w', 'fl_x', 'cx') else _sy
                                    _frame[_k] = int(_frame[_k] * _s) if _k in ('w', 'h') else _frame[_k] * _s
                        with open(_transforms_path, 'w') as _f:
                            _json.dump(_tdata, _f, indent=4)
                        print(f"Updated transforms.json intrinsics to {_target_w}x{_target_h}")

    # If images/ is empty, search for images in common alternative locations
    # (e.g. colmap/images/ when the zip was a COLMAP reconstruction export)
    if not os.path.isdir(images_dir) or not any(
        f.lower().endswith(IMAGE_EXTS)
        for f in os.listdir(images_dir)
        if os.path.isfile(os.path.join(images_dir, f))
    ):
        for alt in ['colmap/images', 'colmap/images/images']:
            alt_path = os.path.join(data_dir, alt)
            if os.path.isdir(alt_path) and any(
                f.lower().endswith(IMAGE_EXTS)
                for f in os.listdir(alt_path)
                if os.path.isfile(os.path.join(alt_path, f))
            ):
                print(f"images/ is empty, copying images from {alt_path}")
                os.makedirs(images_dir, exist_ok=True)
                for f in os.listdir(alt_path):
                    if f.lower().endswith(IMAGE_EXTS):
                        shutil.copy2(os.path.join(alt_path, f), os.path.join(images_dir, f))
                break

    # Ensure colmap/sparse structure for depth alignment
    ensure_colmap_sparse_link(data_dir)

    # Ensure sparse.ply exists for dn-splatter's normal_nerfstudio.py (load_3D_points=True).
    # colmap_to_nerfstudio_cam.py writes the ply_file_path into transforms.json but does not
    # create the file itself. Generate it from points3D.bin/txt using pycolmap if missing.
    def ensure_sparse_ply(data_dir):
        for sparse_subdir in ["sparse/0", "colmap/sparse/0"]:
            sparse_dir = os.path.join(data_dir, sparse_subdir)
            if not os.path.isdir(sparse_dir):
                continue
            ply_path = os.path.join(sparse_dir, "sparse.ply")
            if os.path.isfile(ply_path):
                return  # already exists
            points3d_bin = os.path.join(sparse_dir, "points3D.bin")
            points3d_txt = os.path.join(sparse_dir, "points3D.txt")
            if os.path.isfile(points3d_bin) or os.path.isfile(points3d_txt):
                try:
                    import pycolmap
                    reconstruction = pycolmap.Reconstruction(sparse_dir)
                    reconstruction.export_PLY(ply_path)
                    print(f"Generated sparse.ply with {reconstruction.num_points3D()} points at {ply_path}")
                    return
                except Exception as e:
                    print(f"WARNING: Could not generate sparse.ply: {e}")

    ensure_sparse_ply(data_dir)

    # Ensure sparse/0/ mirrors colmap/sparse/0/ so NerfStudio's default colmap_path
    # (colmap/sparse/0) and any ply_file_path entries in transforms.json that point
    # to sparse/0/sparse.ply both resolve correctly.
    _colmap_s0 = os.path.join(data_dir, "colmap", "sparse", "0")
    _sparse_s0 = os.path.join(data_dir, "sparse", "0")
    if os.path.isdir(_colmap_s0) and os.listdir(_colmap_s0):
        os.makedirs(_sparse_s0, exist_ok=True)
        for _f in os.listdir(_colmap_s0):
            _src = os.path.join(_colmap_s0, _f)
            _dst = os.path.join(_sparse_s0, _f)
            if not os.path.exists(_dst):
                os.symlink(_src, _dst)
        print(f"Linked colmap/sparse/0/ files into sparse/0/ ({len(os.listdir(_colmap_s0))} files)")

    # Patch dn_model.py: combined_depth_normalized is only set inside
    # 'if sensor_depth in batch' but referenced unconditionally at line 956.
    # Fix: initialize it right after combined_depth is first assigned.
    def _patch_dn_model_depth():
        path = "/opt/ml/code/dn-splatter/dn_splatter/dn_model.py"
        try:
            with open(path, 'r') as f:
                src = f.read()
            if 'combined_depth_normalized' in src and \
               'combined_depth = (\n            predicted_depth  # a placeholder' in src and \
               'combined_depth_normalized = combined_depth / combined_depth.max()' in src:
                patched = src.replace(
                    'combined_depth = (\n            predicted_depth  # a placeholder if no sensor depth is available\n        )',
                    'combined_depth = (\n            predicted_depth  # a placeholder if no sensor depth is available\n        )\n        combined_depth_normalized = combined_depth / (combined_depth.max() + 1e-8)  # default; overwritten if sensor_depth present'
                )
                if patched != src:
                    with open(path, 'w') as f:
                        f.write(patched)
                    print(f"Patched dn_model.py combined_depth_normalized initialization")
                else:
                    print("WARNING: dn_model.py combined_depth patch did not apply (text not found)")
            else:
                print("INFO: dn_model.py combined_depth already patched or has different structure")
        except Exception as e:
            print(f"WARNING: Could not patch dn_model.py: {e}")
    _patch_dn_model_depth()

    # Sanitize transforms.json: normals_from_pretrain.py reads file_path entries directly
    # and passes them to cv2.imread — it does NOT scan images/ on disk. After clean_images_dir
    # flattens subdirs (e.g. images/face_00/x.jpg -> images/face_00_x.jpg), the old paths in
    # transforms.json no longer exist, causing cv2.imread to return None -> cvtColor crash.
    # Fix: rewrite stale file_path entries to their flattened equivalents, drop unreadable ones.
    def sanitize_transforms_json(data_dir):
        import json
        import cv2 as _cv2
        transforms_path = os.path.join(data_dir, "transforms.json")
        if not os.path.exists(transforms_path):
            return
        with open(transforms_path, "r") as f:
            meta = json.load(f)
        frames = meta.get("frames", [])
        clean_frames = []
        rewritten = 0
        dropped = 0
        for frame in frames:
            fp = frame.get("file_path", "")
            abs_path = os.path.join(data_dir, fp)
            if not os.path.exists(abs_path):
                # Try to find the flattened equivalent: images/<subdir>_<filename>
                parts = Path(fp).parts  # e.g. ('images', 'face_00', 'frame.jpg')
                if len(parts) >= 3:
                    flat_name = "_".join(parts[1:])  # face_00_frame.jpg
                    flat_path = os.path.join(data_dir, parts[0], flat_name)
                    if os.path.exists(flat_path):
                        frame["file_path"] = str(Path(parts[0]) / flat_name)
                        abs_path = flat_path
                        rewritten += 1
                    else:
                        print(f"WARNING: dropping frame, file not found: {abs_path}")
                        dropped += 1
                        continue
                else:
                    print(f"WARNING: dropping frame, file not found: {abs_path}")
                    dropped += 1
                    continue
            if _cv2.imread(abs_path) is None:
                print(f"WARNING: dropping frame, unreadable image: {abs_path}")
                dropped += 1
                continue
            clean_frames.append(frame)
        meta["frames"] = clean_frames
        with open(transforms_path, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"sanitize_transforms_json: rewritten={rewritten}, dropped={dropped}, "
              f"remaining={len(clean_frames)}")

    sanitize_transforms_json(data_dir)

    # Drop frames whose mask hides the whole image before anything is generated per frame:
    # X5 tiles that only see the operator or rig, or whose unmasked part fell outside the
    # crop above. Their depth loss would be a mean over zero pixels (NaN).
    if os.path.isfile(os.path.join(data_dir, "transforms.json")):
        _drop_fully_masked_frames(data_dir, os.path.join(data_dir, "transforms.json"))

    # Patch normal_nerfstudio.py: replace natsorted with sorted for normal file paths.
    # natsorted can order files differently than the image list, causing normals from
    # one image to be applied to a different image, severely degrading quality.
    def _patch_normal_nerfstudio():
        path = "/opt/ml/code/dn-splatter/dn_splatter/data/normal_nerfstudio.py"
        try:
            with open(path, 'r') as f:
                src = f.read()
            patched = src.replace(
                'return natsorted(glob.glob(f"{self.normal_save_dir}/*.png"))',
                'return sorted(glob.glob(f"{self.normal_save_dir}/*.png"))'
            )
            # Also fix mono depth path ordering for the same reason
            patched = patched.replace(
                'depth_paths = natsorted(\n            glob.glob(f"{self.config.data}/mono_depth/*_aligned.npy")',
                'depth_paths = sorted(\n            glob.glob(f"{self.config.data}/mono_depth/*_aligned.npy")'
            ).replace(
                'depth_paths = natsorted(glob.glob(f"{self.config.data}/mono_depth/*.npy"))',
                'depth_paths = sorted(glob.glob(f"{self.config.data}/mono_depth/*.npy"))'
            )
            if patched != src:
                with open(path, 'w') as f:
                    f.write(patched)
                print("Patched normal_nerfstudio.py: natsorted -> sorted for normal file paths")
            # Evict cached module so the patch takes effect
            import sys
            for mod in list(sys.modules.keys()):
                if 'normal_nerfstudio' in mod:
                    del sys.modules[mod]
        except Exception as e:
            print(f"WARNING: Could not patch normal_nerfstudio.py: {e}")
    _patch_normal_nerfstudio()

    # Generate monocular normals: normals_from_pretrain/<stem>.png for the transforms.json
    # frames, like dn-splatter's NormalsFromPretrained, in the on-disk convention of its
    # "dsine" normal format (OpenGL camera frame), which training reads with
    # --normal-format dsine.
    if not args.skip_normals:
        print(f"Generating {args.normal_model} normals for {data_dir}")
        sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'pre_processing')))
        from mono_normals import write_dn_splatter_normals
        write_dn_splatter_normals(data_dir)

    # Convert raw ARKit LiDAR depth (depths/<stem>_depth*.bin, float32 meters at the
    # sensor's native resolution, e.g. 256x192) into depth/<image_stem>.png uint16 mm
    # at RGB resolution, so the sensor-depth injection below picks it up.
    convert_lidar_bins(data_dir)

    # Inject depth_file_path into transforms.json only when sensor depth is valid
    # uint16 mm PNGs (cv2.IMREAD_ANYDEPTH gives uint16, x0.001 -> meters in plausible range).
    # ARKit .depth.png files are uint8 confidence maps and are NOT valid sensor depth.
    # When valid sensor depth is present, depth_file_path enables EdgeAwareLogL1 supervision.
    # Otherwise training uses scale-aligned mono depth via mono_depth/*_aligned.npy.
    import json as _json
    _depth_dir = os.path.join(data_dir, "depth")
    if not os.path.isdir(_depth_dir):
        _depth_dir = os.path.join(data_dir, "depth_images")
    _transforms_path = os.path.join(data_dir, "transforms.json")
    if os.path.isdir(_depth_dir) and os.path.isfile(_transforms_path):
        # Flatten depth subdirs to match flattened images/ convention:
        # depth/face_00/pano_008.png -> depth/face_00_pano_008.png
        for _entry in list(os.listdir(_depth_dir)):
            _entry_path = os.path.join(_depth_dir, _entry)
            if os.path.isdir(_entry_path):
                for _fname in os.listdir(_entry_path):
                    if os.path.splitext(_fname)[1].lower() in {'.png', '.jpg', '.npy'}:
                        _src = os.path.join(_entry_path, _fname)
                        _dst = os.path.join(_depth_dir, f"{_entry}_{_fname}")
                        os.rename(_src, _dst)
                shutil.rmtree(_entry_path)
                print(f"Flattened depth subdir {_entry}")

        _depth_files = {os.path.splitext(f)[0].lower(): f
                        for f in os.listdir(_depth_dir)
                        if f.lower().endswith(('.png', '.jpg', '.npy'))}
        if _depth_files:
            # Validate format: sample one file and check it's uint16 PNG with plausible metric range
            _sample_file = os.path.join(_depth_dir, next(iter(_depth_files.values())))
            _valid_sensor_depth = False
            try:
                import cv2 as _cv2
                _sample = _cv2.imread(_sample_file, _cv2.IMREAD_ANYDEPTH)
                if _sample is not None and _sample.dtype == 'uint16':
                    _meters_max = float(_sample.max()) * 0.001
                    _meters_min = float(_sample[_sample > 0].min()) * 0.001 if (_sample > 0).any() else 0
                    # Plausible scene depth: 0.1m to 1000m
                    if _meters_min >= 0.1 and _meters_max <= 1000.0:
                        _valid_sensor_depth = True
                        print(f"Sensor depth validated: uint16 PNG, range [{_meters_min:.2f}, {_meters_max:.2f}]m")
                    else:
                        print(f"WARNING: Sensor depth rejected — range [{_meters_min:.3f}, {_meters_max:.3f}]m is not plausible metric depth. "
                              f"Expected uint16 mm values (e.g. 2500 = 2.5m). Falling back to mono depth.")
                else:
                    print(f"WARNING: Sensor depth rejected — expected uint16 PNG but got dtype={getattr(_sample, 'dtype', 'None')}. "
                          f"Falling back to mono depth.")
            except Exception as _e:
                print(f"WARNING: Could not validate sensor depth: {_e}. Falling back to mono depth.")

            if _valid_sensor_depth:
                with open(_transforms_path, "r") as _f:
                    _transforms = _json.load(_f)
                _injected = 0
                _depth_dir_name = os.path.basename(_depth_dir)
                for _frame in _transforms.get("frames", []):
                    if "depth_file_path" not in _frame:
                        _img = _frame.get("file_path", "")
                        _stem = os.path.splitext(os.path.basename(_img))[0].lower()
                        if _stem in _depth_files:
                            _frame["depth_file_path"] = f"{_depth_dir_name}/{_depth_files[_stem]}"
                            _injected += 1
                        else:
                            _num = ''.join(filter(str.isdigit, _stem))
                            _matched = next((k for k in _depth_files if ''.join(filter(str.isdigit, k)) == _num and _num), None)
                            if _matched:
                                _frame["depth_file_path"] = f"{_depth_dir_name}/{_depth_files[_matched]}"
                                _injected += 1
                if _injected > 0:
                    with open(_transforms_path, "w") as _f:
                        _json.dump(_transforms, _f, indent=2)
                    print(f"Injected depth_file_path into {_injected} frames from {_depth_dir_name}/")
                    # Write marker so training knows to use EdgeAwareLogL1 for sensor depth
                    open(os.path.join(data_dir, ".sensor_depth_valid"), 'w').close()
                    # dn-splatter loads sensor depth only when every frame has a
                    # depth_file_path; otherwise it needs mono depth for all frames.
                    _frames = _transforms.get("frames", [])
                    _sensor_depth_all_frames = bool(_frames) and all(
                        "depth_file_path" in _fr for _fr in _frames
                    )
                    if not _sensor_depth_all_frames:
                        print(f"WARNING: sensor depth matched only {_injected}/{len(_frames)} frames; "
                              f"mono depth will still be generated.")
                else:
                    print(f"WARNING: Could not match sensor depth files to transforms.json frames. Falling back to mono depth.")

            else:
                # Sensor depth rejected (e.g. uint8 ARKit maps).
                # After alignment, convert mono_depth/*_aligned.npy -> uint16 mm PNGs
                # so dn-splatter can use them as proper sensor depth supervision.
                print(f"INFO: Sensor depth rejected. Will convert aligned mono depth to uint16 mm PNGs after alignment.")
                _convert_mono_to_sensor = True
        else:
            print(f"INFO: No depth files found in {_depth_dir}. Using mono depth.")

    # Monkey-patch ZoeDepth model_io to use strict=False, fixing timm>=0.9
    # relative_position_index buffer key mismatch with the ZoeD_M12_N checkpoint.
    # torch.hub downloads ZoeDepth on first torch.hub.load call, so we pre-trigger
    # the download with source_only=True, patch the file, then the real load proceeds.
    def _patch_zoedepth_model_io():
        try:
            import torch.hub as _hub
            import glob as _glob
            # Pre-download ZoeDepth repo (no model weights, just source) so we can patch.
            # skip_validation=True avoids the GitHub fork-check HTTP call that fails in
            # network-restricted SageMaker/Batch environments (HTTP 504).
            _hub.load("isl-org/ZoeDepth", "ZoeD_N", pretrained=False,
                      trust_repo=True, skip_validation=True)
        except Exception:
            pass  # may fail without weights; we only need the source on disk
        # Pre-download MiDaS so its beit.py is on disk before we patch it.
        try:
            _hub.load("intel-isl/MiDaS", "DPT_BEiT_L_512", pretrained=False,
                      trust_repo=True, skip_validation=True)
        except Exception:
            pass
        try:
            hub_dir = _hub.get_dir()
            candidates = _glob.glob(
                os.path.join(hub_dir, "isl-org_ZoeDepth*", "zoedepth", "models", "model_io.py")
            )
            for path in candidates:
                with open(path, "r") as f:
                    src = f.read()
                patched = src.replace(
                    "model.load_state_dict(state)\n",
                    "model.load_state_dict(state, strict=False)\n",
                )
                if patched != src:
                    with open(path, "w") as f:
                        f.write(patched)
                    print(f"Patched ZoeDepth model_io: {path}")
            # Evict cached in-memory copies of the patched module so the next
            # torch.hub.load re-imports from the patched file rather than the
            # stale in-memory version loaded during the pretrained=False call.
            for mod_name in list(sys.modules.keys()):
                if "zoedepth" in mod_name or "model_io" in mod_name:
                    del sys.modules[mod_name]
        except Exception as e:
            print(f"WARNING: Could not patch ZoeDepth model_io: {e}")
        # Patch MiDaS beit.py: timm>=0.9 renamed Block.drop_path -> drop_path1/drop_path2.
        # The MiDaS hub code calls self.drop_path(...) which no longer exists.
        try:
            hub_dir = _hub.get_dir()
            midas_beit_candidates = _glob.glob(
                os.path.join(hub_dir, "intel-isl_MiDaS*", "midas", "backbones", "beit.py")
            )
            for path in midas_beit_candidates:
                with open(path, "r") as f:
                    src = f.read()
                patched = src
                # Replace both occurrences: drop_path( -> drop_path1(
                # The MiDaS block_forward uses drop_path for both attn and mlp paths;
                # timm 0.9+ splits these into drop_path1 and drop_path2 respectively.
                patched = patched.replace(
                    "self.drop_path(self.attn(",
                    "self.drop_path1(self.attn("
                ).replace(
                    "self.drop_path(self.gamma_1",
                    "self.drop_path1(self.gamma_1"
                ).replace(
                    "self.drop_path(self.mlp(",
                    "self.drop_path2(self.mlp("
                ).replace(
                    "self.drop_path(self.gamma_2",
                    "self.drop_path2(self.gamma_2"
                )
                if patched != src:
                    with open(path, "w") as f:
                        f.write(patched)
                    print(f"Patched MiDaS beit.py: {path}")
            for mod_name in list(sys.modules.keys()):
                if "midas" in mod_name or "beit" in mod_name:
                    del sys.modules[mod_name]
        except Exception as e:
            print(f"WARNING: Could not patch MiDaS beit.py: {e}")

    # Generate scale-aligned mono depth (ZoeDepth + SFM alignment) only when it will
    # be used. When valid sensor depth covers every frame, dn-splatter trains on it
    # and never reads mono_depth/, so skip the ~1.3 GB download and several minutes.
    if locals().get('_sensor_depth_all_frames', False) and not args.skip_depth:
        print("Valid sensor depth found for every frame; skipping ZoeDepth mono depth generation.")
    elif not args.skip_depth:
        # Monkey-patch torch.hub.load to always pass skip_validation=True so the
        # GitHub fork-check HTTP call (which fails in network-restricted environments
        # with HTTP 504) is bypassed for all subsequent hub.load calls, including
        # those made inside dn-splatter's depth_from_pretrain.py.
        # Also force trust_repo=True so torch.hub never blocks on the interactive
        # "Do you trust this repository? (y/N)" prompt for untrusted repos such as
        # intel-isl/MiDaS (pulled transitively by ZoeDepth) — that prompt hangs
        # non-interactive Batch/SageMaker runs and requires a manual "y" locally.
        import torch.hub as _hub
        _orig_hub_load = _hub.load
        def _hub_load_no_validate(*a, **kw):
            kw.setdefault("skip_validation", True)
            kw.setdefault("trust_repo", True)
            return _orig_hub_load(*a, **kw)
        _hub.load = _hub_load_no_validate
        # Also patch torch.hub.load globally so depth_from_pretrain.py
        # (which imports torch.hub directly) also gets skip_validation=True.
        import torch
        torch.hub.load = _hub_load_no_validate
        _patch_zoedepth_model_io()
        colmap_sparse = os.path.join(data_dir, "colmap", "sparse", "0")
        if os.path.exists(colmap_sparse):
            print(f"Generating SFM depths from {colmap_sparse} using pycolmap")
            try:
                _generate_sfm_depths_pycolmap(data_dir, colmap_sparse)
                from dn_splatter.scripts.align_depth import ColmapToAlignedMonoDepths
                # Run mono depth generation first (skip_mono_depth_creation=False,
                # skip_alignment=True) so we know the exact set of mono_depth files
                # before attempting alignment — this avoids the count mismatch assert.
                mono_depth_dir = os.path.join(data_dir, "mono_depth")
                mono_already_done = os.path.isdir(mono_depth_dir) and \
                    any(f.endswith(".npy") for f in os.listdir(mono_depth_dir))
                if not mono_already_done:
                    depth_aligner_mono = ColmapToAlignedMonoDepths(
                        data=Path(data_dir),
                        skip_colmap_to_depths=True,
                        skip_mono_depth_creation=False,
                        skip_alignment=True,
                    )
                    depth_aligner_mono.main()
                else:
                    print(f"INFO: mono_depth already exists ({mono_depth_dir}), skipping re-generation.")
                # Reconcile sfm_depths to exactly match mono_depth stems.
                # align_depth.py asserts len(sfm)==len(filtered_mono) where
                # filtered_mono keeps only items whose stem appears in sfm_name.
                # Any mismatch in either direction triggers the assert.
                import numpy as np
                sfm_depths_dir = os.path.join(data_dir, "sfm_depths")
                mono_stems = {os.path.splitext(f)[0] for f in os.listdir(mono_depth_dir) if f.endswith(".npy")}
                sfm_stems = {os.path.splitext(f)[0] for f in os.listdir(sfm_depths_dir) if f.endswith(".npy")}
                # Add zero placeholders for mono stems missing from sfm.
                # Always derive shape from mono_depth — sfm placeholders may be (1,1) stubs.
                for stem in mono_stems - sfm_stems:
                    _ref_mono = os.path.join(mono_depth_dir, stem + '.npy')
                    _shape = np.load(_ref_mono).shape[:2]
                    np.save(os.path.join(sfm_depths_dir, stem + '.npy'), np.zeros(_shape, dtype=np.float32))
                    print(f"[SFM depths] Added zero placeholder for {stem}")
                # Remove sfm files that have no corresponding mono_depth
                for stem in sfm_stems - mono_stems:
                    os.remove(os.path.join(sfm_depths_dir, stem + ".npy"))
                    print(f"[SFM depths] Removed unmatched sfm file for {stem}")
                # Now run alignment only — both sets are guaranteed equal size.
                depth_aligner = ColmapToAlignedMonoDepths(
                    data=Path(data_dir),
                    skip_colmap_to_depths=True,
                    skip_mono_depth_creation=True,
                    skip_alignment=False,
                )
                depth_aligner.main()
            except Exception as depth_err:
                print(f"WARNING: SFM depth alignment failed ({depth_err}). "
                      f"Falling back to mono depth without scale alignment.")
                import traceback; traceback.print_exc()
                from dn_splatter.scripts.align_depth import ColmapToAlignedMonoDepths
                mono_depth_dir = os.path.join(data_dir, "mono_depth")
                mono_already_done = os.path.isdir(mono_depth_dir) and \
                    any(f.endswith(".npy") for f in os.listdir(mono_depth_dir))
                if not mono_already_done:
                    _img_dir = os.path.join(data_dir, "images")
                    if os.path.isdir(_img_dir) and any(
                        f.lower().endswith(IMAGE_EXTS)
                        for f in os.listdir(_img_dir)
                    ):
                        depth_aligner = ColmapToAlignedMonoDepths(
                            data=Path(data_dir),
                            skip_colmap_to_depths=True,
                            skip_mono_depth_creation=False,
                            skip_alignment=True,
                        )
                        depth_aligner.main()
                    else:
                        print(f"WARNING: images/ is empty, skipping mono depth generation")
                else:
                    print(f"INFO: mono_depth already exists ({mono_depth_dir}), skipping re-generation.")
        else:
            print(f"WARNING: No colmap/sparse/0 found at {colmap_sparse}, skipping depth alignment")
            from dn_splatter.scripts.align_depth import ColmapToAlignedMonoDepths
            depth_aligner = ColmapToAlignedMonoDepths(
                data=Path(data_dir),
                skip_colmap_to_depths=True,
                skip_mono_depth_creation=False,
                skip_alignment=True,
            )
            depth_aligner.main()

    # Generate depth-normal consistency masks for AGS-Mesh
    # Only run when sensor depth exists — depth_normal_consistency.py requires
    # depth_file_path in every transforms.json frame, which is only injected
    # when a depth/ or depth_images/ directory is present.
    # Convert aligned mono depth to uint16 mm PNGs and inject as depth_file_path
    # when sensor depth was rejected (e.g. uint8 ARKit maps).
    # This gives dn-splatter proper metric depth supervision from the SFM-aligned mono depth.
    if locals().get('_convert_mono_to_sensor', False):
        import numpy as np
        import cv2 as _cv2
        _mono_depth_dir = os.path.join(data_dir, "mono_depth")
        _sensor_out_dir = os.path.join(data_dir, "depth_sensor")
        os.makedirs(_sensor_out_dir, exist_ok=True)
        _aligned_files = sorted([f for f in os.listdir(_mono_depth_dir) if f.endswith('_aligned.npy')])
        _converted = 0
        for _af in _aligned_files:
            _stem = _af.replace('_aligned.npy', '')
            _depth_m = np.load(os.path.join(_mono_depth_dir, _af)).squeeze().astype(np.float32)
            # Convert meters to uint16 mm, clip to valid uint16 range
            _depth_mm = np.clip(_depth_m * 1000.0, 0, 65535).astype(np.uint16)
            _cv2.imwrite(os.path.join(_sensor_out_dir, f"{_stem}.png"), _depth_mm)
            _converted += 1
        print(f"Converted {_converted} aligned mono depth maps to uint16 mm PNGs in depth_sensor/")
        # Inject depth_file_path into transforms.json
        if _converted > 0 and os.path.isfile(_transforms_path):
            with open(_transforms_path, 'r') as _f:
                _transforms = _json.load(_f)
            _injected = 0
            for _frame in _transforms.get('frames', []):
                if 'depth_file_path' not in _frame:
                    _img_stem = os.path.splitext(os.path.basename(_frame.get('file_path', '')))[0]
                    _png = os.path.join(_sensor_out_dir, f"{_img_stem}.png")
                    if os.path.exists(_png):
                        _frame['depth_file_path'] = f"depth_sensor/{_img_stem}.png"
                        _injected += 1
            if _injected > 0:
                with open(_transforms_path, 'w') as _f:
                    _json.dump(_transforms, _f, indent=2)
                print(f"Injected depth_file_path into {_injected} frames from depth_sensor/")
                open(os.path.join(data_dir, '.sensor_depth_valid'), 'w').close()

    # dn-splatter needs depth_file_path on every frame or on none. Rig sessions have
    # LiDAR only for the iPhone frames: fill the rest with SfM-aligned mono depth, and
    # if that is not possible, drop sensor depth so training falls back to mono depth.
    if os.path.isfile(_transforms_path):
        _fill_missing_depth_from_mono(data_dir, _transforms_path)
        _ensure_depth_paths_all_or_none(data_dir, _transforms_path)

    # Only generate depth-normal consistency masks when valid sensor depth was confirmed
    # (depth_file_path entries injected, marked by .sensor_depth_valid).
    # depth_normal_consistency.py requires depth_file_path in every frame.
    _sensor_depth_valid_marker = os.path.join(data_dir, ".sensor_depth_valid")
    if args.generate_depth_masks and os.path.exists(_sensor_depth_valid_marker):
        print(f"Generating depth-normal consistency masks for {data_dir}")
        from dn_splatter.scripts.depth_normal_consistency import DepthNormalConsistency
        mask_generator = DepthNormalConsistency(
            data_dir=Path(data_dir),
            transforms_name="transforms.json",
            # dn-splatter's name for the on-disk convention of normals_from_pretrain/
            # (OpenGL camera frame), which mono_normals.py writes; not the DSINE model.
            normal_format="dsine",
        )
        mask_generator.main()

        # Resize generated masks to match actual image dimensions.
        # DepthNormalConsistency outputs masks at the normal estimator's native
        # resolution (e.g. 1536x1536 square) which may differ from the RGB images.
        import cv2 as _cv2
        _masks_dir = os.path.join(data_dir, "masks")
        if os.path.isdir(_masks_dir) and os.path.isdir(images_dir):
            _sample_img = next(
                (f for f in os.listdir(images_dir)
                 if f.lower().endswith(IMAGE_EXTS)
                 and os.path.isfile(os.path.join(images_dir, f))), None
            )
            if _sample_img is not None:
                _ref = _cv2.imread(os.path.join(images_dir, _sample_img))
                if _ref is not None:
                    _img_h, _img_w = _ref.shape[:2]
                    _mask_resized = 0
                    for _mf in os.listdir(_masks_dir):
                        if not _mf.lower().endswith(('.png', '.jpg', '.jpeg')):
                            continue
                        _mp = os.path.join(_masks_dir, _mf)
                        _mask = _cv2.imread(_mp, _cv2.IMREAD_GRAYSCALE)
                        if _mask is None:
                            continue
                        if _mask.shape[0] != _img_h or _mask.shape[1] != _img_w:
                            _mask = _cv2.resize(_mask, (_img_w, _img_h),
                                                interpolation=_cv2.INTER_NEAREST)
                            _cv2.imwrite(_mp, _mask)
                            _mask_resized += 1
                    if _mask_resized:
                        print(f"Resized {_mask_resized} depth-normal masks to {_img_w}x{_img_h}")

    # Final mask resize pass: runs unconditionally at the end after all image
    # processing is complete. Reads actual image dimensions fresh from disk so
    # it works regardless of whether images were in subdirs, mixed sizes, or
    # already uniform when the earlier resize blocks ran.
    import cv2 as _cv2
    _masks_dir = os.path.join(data_dir, "masks")
    if os.path.isdir(_masks_dir) and os.path.isdir(images_dir):
        _img_sample = next(
            (f for f in os.listdir(images_dir)
             if f.lower().endswith(IMAGE_EXTS)
             and os.path.isfile(os.path.join(images_dir, f))), None
        )
        if _img_sample is not None:
            _ref = _cv2.imread(os.path.join(images_dir, _img_sample))
            if _ref is not None:
                _img_h, _img_w = _ref.shape[:2]
                _mask_resized = 0
                for _mf in os.listdir(_masks_dir):
                    if not _mf.lower().endswith(('.png', '.jpg', '.jpeg')):
                        continue
                    _mp = os.path.join(_masks_dir, _mf)
                    _mask = _cv2.imread(_mp, _cv2.IMREAD_GRAYSCALE)
                    if _mask is None:
                        continue
                    if _mask.shape[0] != _img_h or _mask.shape[1] != _img_w:
                        _mask = _cv2.resize(_mask, (_img_w, _img_h),
                                            interpolation=_cv2.INTER_NEAREST)
                        _cv2.imwrite(_mp, _mask)
                        _mask_resized += 1
                if _mask_resized:
                    print(f"Final mask resize: {_mask_resized} masks resized to {_img_w}x{_img_h}")

    print("DN-Splatter pre-processing complete.")


if __name__ == "__main__":
    main()
