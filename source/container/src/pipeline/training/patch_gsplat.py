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
# Patches gsplat examples/datasets/colmap.py and examples/simple_trainer.py:
#   1. colmap.py Parser: load per-image segmentation masks from masks/ directory
#   2. colmap.py Dataset.__getitem__: merge seg mask into existing mask
#   3. simple_trainer.py: guard depth loss against empty depth tensors (NaN)
#   4. simple_trainer.py: guard L1/SSIM loss against all-masked images
#   5. simple_trainer.py + colmap.py: transparent sky (--sky_alpha_lambda, sky_masks/)
#   6. simple_trainer.py + colmap.py: normal priors (--normal_lambda, normals/)

import sys

code_path = sys.argv[1] if len(sys.argv) > 1 else "/opt/ml/code"

# --- Patch 1: colmap.py — add seg_mask_dict to Parser ---
path = f"{code_path}/gsplat/examples/datasets/colmap.py"
with open(path) as f:
    src = f.read()

anchor = 'print(\n            f"[Parser] {len(imdata)} images, taken by {len(set(camera_ids))} cameras."\n        )'
injection = '''# Load per-image segmentation masks from masks/ directory
        import imageio as _iio
        seg_masks_dir = os.path.join(data_dir, "masks")
        seg_mask_dict = {}
        if os.path.isdir(seg_masks_dir):
            for _img_name in [imdata[k].name for k in imdata]:
                # Masks may be named exactly like the image, COLMAP-style
                # (<image>.png), or as <image stem>.png (e.g. scan_000.jpg ->
                # scan_000.png). Use the first that exists.
                _cands = [_img_name, _img_name + ".png",
                          os.path.splitext(_img_name)[0] + ".png"]
                _mpath = next((os.path.join(seg_masks_dir, _c) for _c in _cands
                               if os.path.isfile(os.path.join(seg_masks_dir, _c))), "")
                if _mpath:
                    _m = _iio.imread(_mpath)
                    if _m.ndim == 3:
                        _m = _m[..., 0]  # take first channel if RGB/RGBA
                    seg_mask_dict[_img_name] = (_m > 127).astype(bool)
        print(f"[Seg masks] Loaded {len(seg_mask_dict)} masks from {seg_masks_dir}")
        self.seg_mask_dict = seg_mask_dict
        # Sky masks (sky_masks/<image stem>.png, 255 = sky, written by the sky step) for
        # transparent-sky training (--sky_alpha_lambda): only loaded when that is on.
        sky_masks_dir = os.path.join(data_dir, "sky_masks")
        sky_mask_dict = {}
        if os.environ.get("GSPLAT_SKY_MASKS", "0") == "1" and os.path.isdir(sky_masks_dir):
            for _img_name in [imdata[k].name for k in imdata]:
                _cands = [_img_name + ".png", os.path.splitext(_img_name)[0] + ".png", _img_name]
                _mpath = next((os.path.join(sky_masks_dir, _c) for _c in _cands
                               if os.path.isfile(os.path.join(sky_masks_dir, _c))), "")
                if _mpath:
                    _m = _iio.imread(_mpath)
                    if _m.ndim == 3:
                        _m = _m[..., 0]
                    _m = _m > 127
                    if _m.any():
                        sky_mask_dict[_img_name] = _m
            print(f"[Sky masks] Loaded {len(sky_mask_dict)} masks with sky from {sky_masks_dir}")
        self.sky_mask_dict = sky_mask_dict

        '''
assert anchor in src, f"Patch 1 anchor not found in {path}"
src = src.replace(anchor, injection + anchor)
with open(path, "w") as f:
    f.write(src)
print("Patched colmap.py: seg_mask_dict added to Parser")

# --- Patch 2: colmap.py — merge seg_mask into mask in Dataset.__getitem__ ---
with open(path) as f:
    src = f.read()
old = "        mask = self.parser.mask_dict[camera_id]"
new = """        mask = self.parser.mask_dict[camera_id]
        seg_mask = self.parser.seg_mask_dict.get(self.parser.image_names[index])
        if seg_mask is None:
            # Fallback: try basename in case image_names has a path prefix
            seg_mask = self.parser.seg_mask_dict.get(os.path.basename(self.parser.image_names[index]))
        if seg_mask is not None:
            seg_mask = seg_mask.astype(bool)
            mask = (mask & seg_mask) if mask is not None else seg_mask
        sky_mask = self.parser.sky_mask_dict.get(self.parser.image_names[index])
        if sky_mask is None:
            sky_mask = self.parser.sky_mask_dict.get(os.path.basename(self.parser.image_names[index]))"""
assert old in src, f"Patch 2 anchor not found in {path}"
src = src.replace(old, new)
# Return a sky mask with every sample once sky masks are loaded (all False for images
# without sky, so batches always have the key). A mask that no longer matches the image
# (undistortion or cropping changed its layout) is replaced by an all-False one.
old2b = '        if mask is not None:\n            data["mask"] = torch.from_numpy(mask).bool()\n'
new2b = old2b + ('        if self.parser.sky_mask_dict:\n'
                 '            if sky_mask is None or sky_mask.shape != image.shape[:2]:\n'
                 '                sky_mask = np.zeros(image.shape[:2], dtype=bool)\n'
                 '            data["sky"] = torch.from_numpy(sky_mask).bool()\n')
assert src.count(old2b) == 1, f"Patch 2b anchor not found exactly once in {path}"
src = src.replace(old2b, new2b)
with open(path, "w") as f:
    f.write(src)
print("Patched colmap.py: seg_mask merged into mask, sky mask returned, in Dataset.__getitem__")

# --- Patch 3: simple_trainer.py — guard depth loss against empty depths and zero values ---
# 1. When depths_gt is empty (no 3D point observations), skip depth loss.
# 2. When predicted or gt depth is 0, filter before depth_l1_loss (1/0 = inf -> NaN).
path = f"{code_path}/gsplat/examples/simple_trainer.py"
with open(path) as f:
    src = f.read()
old3 = "            if cfg.depth_loss:\n                # query depths from depth map"
new3 = "            depthloss = torch.tensor(0.0, device=device)\n            if cfg.depth_loss and depths_gt.numel() > 0:\n                # query depths from depth map"
assert old3 in src, f"Patch 3 anchor not found in {path}"
src = src.replace(old3, new3)
old3b = "                depthloss = depth_l1_loss(\n                    depths, depths_gt, scene_scale=self.scene_scale\n                )"
new3b = "                valid = (depths > 0) & (depths_gt > 0)\n                if valid.any():\n                    depthloss = depth_l1_loss(\n                        depths[valid], depths_gt[valid], scene_scale=self.scene_scale\n                    )\n                else:\n                    depthloss = torch.tensor(0.0, device=device)"
assert old3b in src, f"Patch 3b anchor not found in {path}"
src = src.replace(old3b, new3b)
with open(path, "w") as f:
    f.write(src)
print("Patched simple_trainer.py: depth loss guarded against empty/zero depths")

# --- Patch 4: simple_trainer.py — guard L1/SSIM loss against all-masked images ---
# When a segmentation mask covers all pixels, colors[masks] and pixels[masks]
# are empty tensors and .mean() returns NaN, corrupting training.
# Fully-masked images are removed from the dataset before training, but guard
# here as a safety net for any edge cases.
with open(path) as f:
    src = f.read()
old = "            if masks is not None:\n                # Exclude masked pixels (e.g. ego vehicle) from L1.\n                # For SSIM (patch-based), zero out both sides at masked locations\n                # so masked patches don't pull colors toward an arbitrary value.\n                l1loss = l1_loss(colors[masks], pixels[masks]).mean()\n                colors_ssim = colors * masks[..., None]\n                pixels_ssim = pixels * masks[..., None]\n            else:\n                l1loss = l1_loss(colors, pixels).mean()\n                colors_ssim = colors\n                pixels_ssim = pixels"
new = "            if masks is not None and masks.any():\n                # Exclude masked pixels (e.g. ego vehicle) from L1.\n                # For SSIM (patch-based), zero out both sides at masked locations\n                # so masked patches don't pull colors toward an arbitrary value.\n                l1loss = l1_loss(colors[masks], pixels[masks]).mean()\n                colors_ssim = colors * masks[..., None]\n                pixels_ssim = pixels * masks[..., None]\n            elif masks is not None and not masks.any():\n                # All pixels masked — skip loss for this image to avoid NaN from mean([]).\n                l1loss = torch.tensor(0.0, device=device)\n                colors_ssim = colors\n                pixels_ssim = pixels\n            else:\n                l1loss = l1_loss(colors, pixels).mean()\n                colors_ssim = colors\n                pixels_ssim = pixels"
assert old in src, f"Patch 4 anchor not found in {path}"
src = src.replace(old, new)
with open(path, "w") as f:
    f.write(src)
print("Patched simple_trainer.py: L1/SSIM loss guarded against all-masked images")

# --- Patch 5: simple_trainer.py — transparent sky (alpha supervision) ---
# Masked pixels (masks/, which include the sky when REMOVE_SKY is on) are left out of
# the photometric loss, so nothing removes Gaussians that end up in the sky: they stay
# as floaters. With --sky_alpha_lambda > 0 the rendered alpha of the sky pixels
# (sky_masks/, loaded when GSPLAT_SKY_MASKS=1) is pushed to 0, which lowers the
# opacity of whatever covers the sky until densification prunes (default strategy)
# or relocates (MCMC) it. Only the sky gets this: people and uploaded masks occlude a
# real background, so they stay ignore-only. rasterize_splats zeroes only the colours
# of masked pixels, not their alphas, so the sky can stay in the ignore mask.
with open(path) as f:
    src = f.read()
old5a = "    # Weight for depth loss\n    depth_lambda: float = 1e-2\n"
new5a = old5a + ("    # Weight of the transparent-sky loss: mean rendered alpha of sky pixels\n"
                 "    # (sky_masks/, GSPLAT_SKY_MASKS=1). 0 = off.\n"
                 "    sky_alpha_lambda: float = 0.0\n")
assert src.count(old5a) == 1, f"Patch 5a anchor not found exactly once in {path}"
src = src.replace(old5a, new5a)
old5b = '            masks = data["mask"].to(device) if "mask" in data else None  # [1, H, W]\n'
new5b = old5b + '            sky = data["sky"].to(device) if "sky" in data else None  # [1, H, W]\n'
assert src.count(old5b) == 1, f"Patch 5b anchor not found exactly once in {path}"
src = src.replace(old5b, new5b)
old5c = "            loss = torch.lerp(l1loss, ssimloss, cfg.ssim_lambda)\n"
new5c = old5c + ("            skyloss = None\n"
                 "            if sky is not None and cfg.sky_alpha_lambda > 0 and sky.any():\n"
                 "                skyloss = alphas[..., 0][sky].mean()\n"
                 "                loss = loss + cfg.sky_alpha_lambda * skyloss\n")
assert src.count(old5c) == 1, f"Patch 5c anchor not found exactly once in {path}"
src = src.replace(old5c, new5c)
old5d = '            desc = f"loss={loss.item():.3f}| sh degree={sh_degree_to_use}| "\n'
new5d = old5d + ('            if skyloss is not None:\n'
                 '                desc += f"sky alpha={skyloss.item():.4f}| "\n')
assert src.count(old5d) == 1, f"Patch 5d anchor not found exactly once in {path}"
src = src.replace(old5d, new5d)
with open(path, "w") as f:
    f.write(src)
print("Patched simple_trainer.py: transparent-sky alpha loss (--sky_alpha_lambda)")

# --- Patch 6: colmap.py + simple_trainer.py — normal priors (normal loss) ---
# pre_processing/normal_priors.py writes normal_priors/<image name>.png: RGBA, RGB =
# the prior normal in the OpenCV camera frame ((n + 1) / 2 * 255, facing the camera),
# A = its weight (MoGe-2 normals that agree with the init cloud). With --normal_lambda > 0
# (and GSPLAT_NORMALS=1 so the maps are looked up) the normals of the rendered depth
# (gsplat.utils.depth_to_normal, the depth that --depth-loss already renders) are
# pulled towards the prior: weighted mean of 1 - cos, on pixels with a prior weight,
# alpha > 0.5, no mask and no depth edge. No extra render pass, so it works the same
# for the default and the MCMC strategy.
path = f"{code_path}/gsplat/examples/datasets/colmap.py"
with open(path) as f:
    src = f.read()
old6a = "        self.sky_mask_dict = sky_mask_dict\n"
new6a = old6a + '''        # Normal priors (normal_priors/<image name>.png or <stem>.png, RGBA) for the
        # normal loss (--normal_lambda): only looked up when GSPLAT_NORMALS=1, read per image.
        normals_dir = os.path.join(data_dir, "normal_priors")
        normal_path_dict = {}
        if os.environ.get("GSPLAT_NORMALS", "0") == "1" and os.path.isdir(normals_dir):
            for _img_name in [imdata[k].name for k in imdata]:
                for _c in (_img_name + ".png", os.path.splitext(_img_name)[0] + ".png"):
                    if os.path.isfile(os.path.join(normals_dir, _c)):
                        normal_path_dict[_img_name] = os.path.join(normals_dir, _c)
                        break
            print(f"[Normals] {len(normal_path_dict)} normal maps in {normals_dir}")
        self.normal_path_dict = normal_path_dict
'''
assert src.count(old6a) == 1, f"Patch 6a anchor not found exactly once in {path}"
src = src.replace(old6a, new6a)
# Read the prior before the random crop, resized to the image (the maps are written at
# a smaller working size). Distorted images get the same undistortion as the image
# (the maps were computed on the distorted images): pixels move, but a normal in the
# camera frame stays the same, so remapping the map is enough.
old6b = "        if self.patch_size is not None:\n            # Random crop.\n"
new6b = '''        normal_prior = None
        _npath = self.parser.normal_path_dict.get(self.parser.image_names[index])
        if _npath:
            _nr = imageio.imread(_npath)
            if _nr.ndim == 3 and _nr.shape[2] == 4:
                _nrgb, _nw = _nr[..., :3].astype(np.float32), _nr[..., 3]
                if len(params) > 0:
                    _sh, _sw = mapx.shape[:2]  # size of the distorted image
                    _nrgb = cv2.resize(_nrgb, (_sw, _sh), interpolation=cv2.INTER_LINEAR)
                    _nw = cv2.resize(_nw, (_sw, _sh), interpolation=cv2.INTER_NEAREST)
                    _nrgb = cv2.remap(_nrgb, mapx, mapy, cv2.INTER_LINEAR)[y : y + h, x : x + w]
                    _nw = cv2.remap(_nw, mapx, mapy, cv2.INTER_NEAREST)[y : y + h, x : x + w]
                if _nrgb.shape[:2] != image.shape[:2]:
                    _hh, _ww = image.shape[:2]
                    _nrgb = cv2.resize(_nrgb, (_ww, _hh), interpolation=cv2.INTER_LINEAR)
                    _nw = cv2.resize(_nw, (_ww, _hh), interpolation=cv2.INTER_NEAREST)
                normal_prior = (_nrgb, _nw)
''' + old6b
assert src.count(old6b) == 1, f"Patch 6b anchor not found exactly once in {path}"
src = src.replace(old6b, new6b)
old6c = "            image = image[y : y + self.patch_size, x : x + self.patch_size]\n"
new6c = old6c + ('            if normal_prior is not None:\n'
                 '                normal_prior = tuple(_p[y : y + self.patch_size, x : x + self.patch_size]\n'
                 '                                     for _p in normal_prior)\n')
assert src.count(old6c) == 1, f"Patch 6c anchor not found exactly once in {path}"
src = src.replace(old6c, new6c)
# Every sample gets the keys once normal maps are used (weight 0 without a map), so
# batches always collate.
old6d = '            data["sky"] = torch.from_numpy(sky_mask).bool()\n'
new6d = old6d + '''        if self.parser.normal_path_dict:
            if normal_prior is None or normal_prior[0].shape[:2] != image.shape[:2]:
                data["normal"] = torch.zeros(image.shape[0], image.shape[1], 3)
                data["normal_weight"] = torch.zeros(image.shape[0], image.shape[1])
            else:
                _n = normal_prior[0] / 127.5 - 1.0
                _n = _n / np.maximum(np.linalg.norm(_n, axis=2, keepdims=True), 1e-6)
                data["normal"] = torch.from_numpy(_n.astype(np.float32))
                data["normal_weight"] = torch.from_numpy(normal_prior[1].astype(np.float32) / 255.0)
'''
assert src.count(old6d) == 1, f"Patch 6d anchor not found exactly once in {path}"
src = src.replace(old6d, new6d)
with open(path, "w") as f:
    f.write(src)
print("Patched colmap.py: normal priors (normal_priors/, GSPLAT_NORMALS=1) returned by Dataset.__getitem__")

path = f"{code_path}/gsplat/examples/simple_trainer.py"
with open(path) as f:
    src = f.read()
old6e = "    sky_alpha_lambda: float = 0.0\n"
new6e = old6e + ("    # Weight of the normal-prior loss: weighted mean of 1 - cos between the normals\n"
                 "    # of the rendered depth and normals/<image>.png (GSPLAT_NORMALS=1). Needs\n"
                 "    # depth_loss (the depth map is only rendered then). 0 = off.\n"
                 "    normal_lambda: float = 0.0\n"
                 "    # Step at which the normal loss starts (scaled by steps_scaler)\n"
                 "    normal_start_iter: int = 7_000\n"
                 "    # Leave out depth edges: pixels whose rendered depth differs from the\n"
                 "    # neighbouring pixels' by more than this fraction of the depth\n"
                 "    normal_edge_rel: float = 0.05\n")
assert src.count(old6e) == 1, f"Patch 6e anchor not found exactly once in {path}"
src = src.replace(old6e, new6e)
old6f = "        self.sh_degree_interval = int(self.sh_degree_interval * factor)\n"
new6f = old6f + "        self.normal_start_iter = int(self.normal_start_iter * factor)\n"
assert src.count(old6f) == 1, f"Patch 6f anchor not found exactly once in {path}"
src = src.replace(old6f, new6f)
# After the sky loss (patch 5c) and before the depth loss, which replaces `depths`
# (the depth map) with the depths sampled at the points.
old6g = "                loss = loss + cfg.sky_alpha_lambda * skyloss\n"
new6g = old6g + '''            normalloss = None
            if cfg.normal_lambda > 0 and depths is not None and "normal" in data \\
                    and step >= cfg.normal_start_iter:
                from gsplat.utils import depth_to_normal
                n_prior = data["normal"].to(device)  # [B, H, W, 3], OpenCV camera frame
                n_wt = data["normal_weight"].to(device)  # [B, H, W]
                # Normals of the rendered (expected) depth in the camera frame (identity
                # pose), facing the camera like the prior. Zero on the image border.
                _eye = torch.eye(4, device=device).expand(depths.shape[0], 4, 4)
                n_render = depth_to_normal(depths, _eye, Ks)  # [B, H, W, 3]
                _d = depths[..., 0]
                _gx = torch.zeros_like(_d)
                _gy = torch.zeros_like(_d)
                _gx[:, :, 1:-1] = (_d[:, :, 2:] - _d[:, :, :-2]).abs()
                _gy[:, 1:-1, :] = (_d[:, 2:, :] - _d[:, :-2, :]).abs()
                _smooth = torch.maximum(_gx, _gy) < cfg.normal_edge_rel * _d.clamp_min(1e-6)
                _valid = (n_wt > 0) & (alphas[..., 0] > 0.5) & _smooth & (_d > 0) & \\
                    (n_render.norm(dim=-1) > 0.5)
                if masks is not None:
                    _valid = _valid & masks
                if _valid.any():
                    _cos = (n_render * n_prior).sum(dim=-1)
                    _wv = n_wt[_valid]
                    normalloss = ((1.0 - _cos[_valid]) * _wv).sum() / _wv.sum().clamp_min(1e-6)
                    loss = loss + cfg.normal_lambda * normalloss
'''
assert src.count(old6g) == 1, f"Patch 6g anchor not found exactly once in {path}"
src = src.replace(old6g, new6g)
old6h = '                desc += f"sky alpha={skyloss.item():.4f}| "\n'
new6h = old6h + ('            if normalloss is not None:\n'
                 '                desc += f"normal={normalloss.item():.4f}| "\n')
assert src.count(old6h) == 1, f"Patch 6h anchor not found exactly once in {path}"
src = src.replace(old6h, new6h)
old6i = ('                if cfg.depth_loss:\n'
         '                    self.writer.add_scalar("train/depthloss", depthloss.item(), step)\n')
new6i = old6i + ('                if normalloss is not None:\n'
                 '                    self.writer.add_scalar("train/normalloss", normalloss.item(), step)\n')
assert src.count(old6i) == 1, f"Patch 6i anchor not found exactly once in {path}"
src = src.replace(old6i, new6i)
with open(path, "w") as f:
    f.write(src)
print("Patched simple_trainer.py: normal-prior loss on the rendered depth (--normal_lambda)")
