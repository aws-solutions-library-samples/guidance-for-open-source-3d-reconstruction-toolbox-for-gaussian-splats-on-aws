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

"""
Remove needle-shaped Gaussians ("spikes") from a 3DGS PLY.

Parts of a scene that the capture only saw from far away or at a low angle often train into long,
thin Gaussians. They look fine from the capture path but show up as spiky starbursts from anywhere
else. splat-transform's floater filter keeps them: an opaque needle makes its own voxel solid.

A Gaussian is removed when its longest axis is more than --ratio times its middle axis AND longer
than --length-factor times the median longest axis of the splat (or --min-length, in scene units).
The length limit is relative so that it works in any scene scale; on a metric AtlasMobile scan the
defaults came to about 3 cm. Real thin objects (cables, poles, wires) are needles too, so they can
be thinned.

Usage:
    remove_needle_gaussians.py -i splat.ply [-o out.ply] [--ratio 8] [--length-factor 3.4 | --min-length 0.03]
"""

import argparse
import os
import re
import sys

import numpy as np

PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
    "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
}
CHUNK_ROWS = 500_000


def read_header(path):
    """Return (header bytes, vertex count, numpy row dtype), or raise ValueError if this PLY isn't supported."""
    with open(path, "rb") as f:
        head = f.read(1 << 20)
    end = head.find(b"end_header")
    if end < 0:
        raise ValueError("no end_header in the first 1 MB")
    end = head.index(b"\n", end) + 1
    lines = head[:end].decode("ascii", errors="replace").splitlines()
    if len(lines) < 2 or lines[1].split()[:2] != ["format", "binary_little_endian"]:
        raise ValueError(f"not a binary little-endian PLY ({lines[1] if len(lines) > 1 else '?'})")
    elements, props = [], []
    for line in lines:
        parts = line.split()
        if parts[:1] == ["element"]:
            elements.append((parts[1], int(parts[2])))
        elif parts[:1] == ["property"]:
            if len(elements) != 1:
                continue  # properties of a later element; rejected below
            if parts[1] == "list":
                raise ValueError(f"list property {parts[-1]} in the vertex element")
            if parts[1] not in PLY_TYPES:
                raise ValueError(f"unknown property type {parts[1]}")
            props.append((parts[2], PLY_TYPES[parts[1]]))
    if [e[0] for e in elements] != ["vertex"]:
        raise ValueError(f"expected a single vertex element, found {[e[0] for e in elements]}")
    names = [p[0] for p in props]
    missing = [c for c in ("scale_0", "scale_1", "scale_2") if c not in names]
    if missing:
        raise ValueError(f"no {', '.join(missing)} column (not a 3D Gaussian splat)")
    return head[:end], elements[0][1], np.dtype(props)


def iter_rows(path, offset, count, dtype):
    """Yield (start row, rows) chunks without memory-mapping, so the file can be replaced afterwards."""
    with open(path, "rb") as f:
        f.seek(offset)
        for start in range(0, count, CHUNK_ROWS):
            n = min(CHUNK_ROWS, count - start)
            rows = np.frombuffer(f.read(n * dtype.itemsize), dtype=dtype, count=n)
            yield start, rows


def axis_lengths(path, offset, count, dtype):
    """Longest and middle axis (linear scale) of every Gaussian, as float32."""
    longest = np.empty(count, np.float32)
    middle = np.empty(count, np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        for start, rows in iter_rows(path, offset, count, dtype):
            s = np.sort(np.exp(np.stack([rows["scale_0"], rows["scale_1"], rows["scale_2"]], 1).astype(np.float32)), 1)
            longest[start:start + len(rows)] = s[:, 2]
            middle[start:start + len(rows)] = s[:, 1]
    return longest, middle


def main():
    parser = argparse.ArgumentParser(description="Remove needle-shaped Gaussians (spikes) from a 3DGS PLY")
    parser.add_argument("-i", "--input", required=True, help="Input PLY file path")
    parser.add_argument("-o", "--output", help="Output PLY file path (default: overwrite input)")
    parser.add_argument("--ratio", type=float, default=8.0,
                        help="Remove Gaussians whose longest axis is more than this many times the middle one (default 8)")
    parser.add_argument("--length-factor", type=float, default=3.4,
                        help="...and longer than this many times the splat's median longest axis (default 3.4)")
    parser.add_argument("--min-length", type=float,
                        help="Absolute length limit in scene units; overrides --length-factor")
    args = parser.parse_args()
    output = args.output or args.input

    if not os.path.isfile(args.input):
        print(f"Info: PLY file not found, skipping needle removal: {args.input}")
        return 0
    try:
        header, count, dtype = read_header(args.input)
    except ValueError as e:
        print(f"Info: skipping needle removal for {args.input}: {e}")
        return 0
    expected = len(header) + count * dtype.itemsize
    if os.path.getsize(args.input) < expected:
        print(f"Error: {args.input} is truncated ({os.path.getsize(args.input):,} bytes, header says {expected:,})")
        return 1
    if count == 0:
        print("Info: PLY has no Gaussians, nothing to do")
        return 0

    longest, middle = axis_lengths(args.input, len(header), count, dtype)
    finite = np.isfinite(longest)
    median = float(np.median(longest[finite])) if finite.any() else 0.0
    min_length = args.min_length if args.min_length is not None else args.length_factor * median
    with np.errstate(invalid="ignore"):
        needle = (longest > min_length) & (longest > args.ratio * middle)
    removed = int(needle.sum())
    limit = (f"{min_length:.4g} (--min-length)" if args.min_length is not None
             else f"{min_length:.4g} ({args.length_factor:g} x median longest axis {median:.4g})")
    print(f"Needle filter: longest axis > {args.ratio:g} x middle axis and > {limit}: "
          f"removing {removed:,} of {count:,} Gaussians ({100.0 * removed / count:.2f}%)")
    if removed == 0:
        if output != args.input:
            with open(args.input, "rb") as src, open(output, "wb") as dst:
                while True:
                    buf = src.read(1 << 24)
                    if not buf:
                        break
                    dst.write(buf)
        return 0

    new_header, n_sub = re.subn(rb"^element vertex \d+", f"element vertex {count - removed}".encode(), header,
                                count=1, flags=re.M)
    if n_sub != 1:
        print("Error: could not find the vertex count line in the PLY header")
        return 1
    tmp = output + ".needles.tmp"
    try:
        with open(tmp, "wb") as out:
            out.write(new_header)
            for start, rows in iter_rows(args.input, len(header), count, dtype):
                out.write(rows[~needle[start:start + len(rows)]].tobytes())
        os.replace(tmp, output)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    print(f"Wrote {output}: {count - removed:,} Gaussians")
    return 0


if __name__ == "__main__":
    sys.exit(main())
