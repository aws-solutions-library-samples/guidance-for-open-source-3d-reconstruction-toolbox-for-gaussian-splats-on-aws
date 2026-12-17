#!/bin/bash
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
# Runs generative_refine.py (FLUX.2 [klein] + MoGe-2 refinement of a gsplat checkpoint)
# with the pycolmap that gsplat's examples Parser needs, as run_gsplat_trainer.sh does.

export PYTHONPATH="/opt/gsplat_pycolmap:${PYTHONPATH}"
export GSPLAT_EXAMPLES_DIR="${GSPLAT_EXAMPLES_DIR:-/opt/ml/code/gsplat/examples}"

# One GPU: the first visible one (multi-GPU runs are refined on a single GPU)
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
fi
unset WORLD_SIZE RANK LOCAL_RANK

# FLUX.2 moves between the CPU and the GPU between views on smaller GPUs
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1

exec python /opt/ml/code/training/generative_refine.py "$@"
