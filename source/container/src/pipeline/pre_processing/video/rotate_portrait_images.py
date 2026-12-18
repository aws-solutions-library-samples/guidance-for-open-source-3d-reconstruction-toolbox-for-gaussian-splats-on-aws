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

"""Turn frames extracted from a video upright.

Phones store a portrait video as landscape frames plus a display rotation (the display
matrix; ffprobe reports its counterclockwise angle as side-data "rotation", -90 for an
iPhone portrait video, i.e. turn 90 degrees clockwise to show). Frames must reach SfM
upright: the pipeline takes the scene's up direction from the cameras' up direction, so
frames turned on their side give a splat on its side.

The extractors differ. simple_video_to_images.py and adaptive_video_to_images.py decode
with OpenCV, which applies the rotation, so their frames are already upright.
sharp-frame-extractor (sharp_video_to_images.py) decodes with PyAV, which doesn't;
sharp_video_to_images.py turns its frames upright with turn_frames_upright() below.

This step (RotatePortraitImages in main.py) runs after every extractor. It turns only frames
that still have the stored frames' shape (landscape frames of a portrait video), in the
direction of the video's rotation. It used to turn every frame of a portrait video 90
degrees clockwise, which laid the already upright OpenCV frames on their side (and turned
the frames of a video rotated the other way upside down).
"""

import os
import cv2
import argparse
import subprocess
import json
import sys
from PIL import Image
try:
    from image_formats import IMAGE_EXTS, imwrite as imwrite_image  # /opt/ml/code/image_formats.py (on PYTHONPATH)
except ImportError:  # run from the repo: the module is in src/pipeline/
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
    from image_formats import IMAGE_EXTS, imwrite as imwrite_image

TAG = "[RotatePortraitImages]"
_TURNS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def display_rotation(video_file):
    """(stored width, stored height, clockwise degrees that turn a stored frame upright) of
    the first video stream, from ffprobe. The display matrix's side-data rotation is
    counterclockwise; older ffmpeg reports a clockwise 'rotate' tag instead."""
    out = subprocess.run(  # nosemgrep: dangerous-subprocess-use-audit
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_streams', '-print_format', 'json', video_file],
        capture_output=True, text=True, check=True).stdout
    stream = json.loads(out)['streams'][0]
    rotations = [sd['rotation'] for sd in stream.get('side_data_list', []) if 'rotation' in sd]
    if rotations:
        clockwise = -float(rotations[0])
    else:
        clockwise = float(stream.get('tags', {}).get('rotate', 0))
    return int(stream['width']), int(stream['height']), int(round(clockwise / 90.0)) * 90 % 360


def turn_frames_upright(video_file, image_dir, frames_as_stored=False, log=print):
    """Turn the frames in image_dir upright with the video's display rotation; returns how
    many were turned. A quarter turn is recognised from the frame shape: frames shaped like
    the stored frames are turned, frames already in the shown orientation are left alone. A
    half turn (landscape video with the phone turned over) keeps the shape, so it is applied
    only when the caller knows the frames are as stored (frames_as_stored)."""
    width, height, clockwise = display_rotation(video_file)
    log(f"{TAG} {os.path.basename(video_file)}: stored frames {width}x{height}, "
        f"display rotation {clockwise} degrees clockwise")
    if clockwise == 0:
        return 0
    if clockwise == 180 and not frames_as_stored:
        log(f"{TAG} Half turn: frames are left as extracted (the OpenCV-based extractors apply it)")
        return 0
    images = sorted(f for f in os.listdir(image_dir) if f.lower().endswith(IMAGE_EXTS))
    stored_portrait = height > width
    turned = upright = 0
    for name in images:
        path = os.path.join(image_dir, name)
        if clockwise != 180:
            with Image.open(path) as im:  # reads the header only
                w, h = im.size
            if w == h or (h > w) != stored_portrait:
                upright += 1  # already in the shown orientation (a square frame can't tell)
                continue
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            log(f"{TAG} Could not read {name}; left as is")
            continue
        imwrite_image(path, cv2.rotate(img, _TURNS[clockwise]))
        turned += 1
    log(f"{TAG} Turned {turned} of {len(images)} frames {clockwise} degrees clockwise; "
        f"{upright} were already upright")
    return turned


def check_and_rotate_portrait(image_dir: str, dataset_path: str) -> None:
    """Turn the extracted frames of the dataset's video upright where the extractor didn't."""
    video_file = None
    for f in sorted(os.listdir(dataset_path)):
        if f.lower().endswith(('.mov', '.mp4')):
            video_file = os.path.join(dataset_path, f)
            break
    if not video_file:
        print(f"{TAG} No video file in {dataset_path}, nothing to check")
        return
    try:
        turn_frames_upright(video_file, image_dir)
    except (OSError, ValueError, KeyError, IndexError, subprocess.CalledProcessError) as e:
        print(f"{TAG} Could not read the display rotation of {video_file} ({e}); frames are left as extracted")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--image_dir', required=True)
    parser.add_argument('-d', '--dataset_path', required=True)
    args = parser.parse_args()

    check_and_rotate_portrait(args.image_dir, args.dataset_path)
