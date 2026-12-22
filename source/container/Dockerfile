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
# This file serves as the Dockerfile code that is used to build the container image for
# building splats using NerfStudio, GSplat, Colmap, etc

# nosemgrep: dockerfile-source-not-pinned
FROM pytorch/pytorch:2.12.1-cuda13.2-cudnn9-devel

# Pinned versions
ENV PYTHON_VERSION="3.12.0"
ENV PYTHON_VERSION_="3.12"
ENV CUDA_VERSION="13.2"
ENV CUDA_VERSION_="132"
ENV CUDSS_VERSION="1.0.0"
ENV TORCH_VERSION="2.14.1"
ENV TORCH_VISION_VERSION="0.29.1"
ENV CMAKE_VERSION="3.31.12"
ENV NODE_VERSION="26"
ENV EIGEN_VERSION="3.4.0"
ENV COLMAP_VERSION="4.2.1"
ENV SPLAT_TRANSFORM_VERSION="3.13.1"
ENV MAPANYTHING_VERSION="1.1.3"
ENV SPZ_VERSION="3.0.0"
ENV OPENEXR_VERSION="3.5.5"
ENV OPENIMAGEIO_VERSION="3.2.3.0"

# Pinned versions
ENV CERES_HASH="b7511d1b8e4db01139656f5876e8c0e1752e2ca2"
ENV NERFSTUDIO_HASH="50e0e3c70c775e89333256213363badbf074f29d"
ENV GSPLAT_HASH="90d7b4b349e379ccf9ee6a8cef76aa40f48bb32e"
ENV THREEDGRUT_HASH="a37ef721012dea0f29c0fcfff2d525023b4e854a"
ENV BGREMOVER_HASH="fa480627829759b902f8c233388d7aa67ab38099"
ENV SAM2_HASH="2b90b9f5ceec907a1c18123530e92e794ad901a4"
ENV PROMPTDA_HASH="9161547ca7151e14fcc8f490ad3cc02fa9437483"
ENV MOGE_HASH="74fbce054ebed49800de42d0ad0e83495065719a"
ENV UTILS3D_MOGE_HASH="62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
ENV NERFICG_HASH="88cc7c1fa697dc859a63101e6f6aae1ffc8307df"
ENV FASTERGS_HASH="cd06cb24f5150a6d78d1d5a8bb9687747d2ac9e4"
ENV FUSED_SSIM_HASH="a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38"
ENV PPISP_HASH="a247368047651db2e03e6f97a36e4f5bebbe5c5f"
ARG FRAME_EXTRACTOR_TAG=v0.2.0-rc.3
ARG FRAME_EXTRACTOR_PKG=frame-extractor-0.2.0-Linux-x86_64
ARG FRAME_EXTRACTOR_SHA256=431584d5b546ac645c156294ba7b0feaee7b57d32e4a15b21413c5177cb17753
ARG SHARP_FRAME_EXTRACTOR_VERSION=2.0.0
ARG ONNXRUNTIME_VERSION=1.32.0
ARG ONNXRUNTIME_PKG=onnxruntime-linux-x64-gpu_cuda13-1.32.0
ARG ONNXRUNTIME_SHA256=335f58026f622ef733e5b13ca5d023e84678194efe44f6e79d60327584d69aa6

# Only build for the GPU architectures the Batch queues and SageMaker instance types use:
# g5=8.6 (A10G), g6/g6e=8.9 (L4, L40S). Each extra architecture multiplies the CUDA compile
# time and memory; gsplat's heaviest kernels take tens of minutes per architecture. For
# G4dn (7.5) or P4d (8.0), build with e.g.
#   --build-arg TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6 8.9" --build-arg TCNN_CUDA_ARCHITECTURES="75;80;86;89"
ARG TORCH_CUDA_ARCH_LIST="8.6 8.9"
ARG TCNN_CUDA_ARCHITECTURES="86;89"
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
ENV TCNN_CUDA_ARCHITECTURES=${TCNN_CUDA_ARCHITECTURES}
# Build parallelism (build time only, not set in the final image). The defaults suit a
# small local Docker machine; the CodeBuild buildspec raises them on its larger host.
#   NINJA_JOBS  - Ceres, OpenEXR, OpenImageIO
#   COLMAP_JOBS - COLMAP (with Caspar) needs the most memory per compile job
#   MAX_JOBS    - PyTorch CUDA extensions (tiny-cuda-nn, gsplat, 3DGRUT, NeRFICG). Unset,
#                 PyTorch runs about one job per CPU core, which ran an 8-vCPU/15 GB
#                 CodeBuild host out of memory in gsplat
#   NVCC_APPEND_FLAGS - "--threads 2" lets nvcc compile both architectures of a file in
#                 parallel; the slowest gsplat files otherwise set the build time
ARG NINJA_JOBS=1
ARG COLMAP_JOBS=1
ARG MAX_JOBS
ARG NVCC_APPEND_FLAGS="--threads 2"
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/lib
ENV PATH=/usr/local/cuda-${CUDA_VERSION}/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/cuda-${CUDA_VERSION}/lib64:${LD_LIBRARY_PATH}
ENV OPTIX_FORCE_DEPRECATED_LAUNCHER=1
ENV CUDA_MODULE_LOADING=LAZY

# CUDA forward-compatibility: the image is built against CUDA 13.2, which
# normally requires an R580+ host driver. The cuda-compat-13-2 package (installed
# below) provides a newer user-mode libcuda that lets the CUDA 13.2 runtime run on
# older base drivers (e.g. R570) on data-center GPUs. This directory must come
# FIRST on LD_LIBRARY_PATH so the compat libcuda is loaded ahead of the host-
# injected driver libcuda.
ENV LD_LIBRARY_PATH=/usr/local/cuda-${CUDA_VERSION}/compat:${LD_LIBRARY_PATH}

# Expose compute + graphics + utility caps so the NVIDIA Container Toolkit
# projects the host's NVIDIA driver libraries and Vulkan ICD into the
# container at runtime.
ENV NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility

# Set SSL cert bundle so libcurl (used by COLMAP/pycolmap) can verify HTTPS connections
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
ENV CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt

# Ensures that Python outputs everything that's printed directly to the terminal (so logs can be seen in real-time)
ENV PYTHONUNBUFFERED=TRUE

# Ensures Python doesn't try to write .pyc files to disk (useful for improving performance in some scenarios)
ENV PYTHONDONTWRITEBYTECODE=TRUE

# Create code path ENV VAR for container
ARG CODE_PATH
ENV CODE_PATH="/opt/ml/code"

# Create model path ENV VAR for container
ARG MODEL_PATH
ENV MODEL_PATH="/opt/ml/input/data/model"

# Create build argument for container
ARG DATASET_PATH
ENV DATASET_PATH="/opt/ml/input/data/train"

ARG LOCAL_DEBUG
ENV LOCAL_DEBUG=${LOCAL_DEBUG}

ARG UUID
ENV UUID=${UUID}

ARG S3_INPUT
ENV S3_INPUT=${S3_INPUT}

ARG S3_OUTPUT
ENV S3_OUTPUT=${S3_OUTPUT}

ARG FILENAME
ENV FILENAME=${FILENAME}

ENV PATH="/usr/local/bin:${PATH}"

# Disable conda by default - using system Python
ENV CONDA_AUTO_ACTIVATE_BASE=false

# Prepare the container environment and directories
RUN mkdir -p ${CODE_PATH}
WORKDIR ${CODE_PATH}

## Setup tzdata, update package index, upgrade packages and install needed software
RUN truncate -s0 /tmp/preseed.cfg && \
    (echo "tzdata tzdata/Areas select America" >> /tmp/preseed.cfg) && \
    (echo "tzdata tzdata/Zones/America select Los_Angeles" >> /tmp/preseed.cfg) && \
    debconf-set-selections /tmp/preseed.cfg && \
    rm -f /etc/timezone /etc/localtime && \
    apt-get update && \
    DEBIAN_FRONTEND=noninteractive DEBCONF_NONINTERACTIVE_SEEN=true \
    apt-get install -y tzdata
## cleanup of files from setup
RUN rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

RUN DEBIAN_FRONTEND=noninteractive apt-get clean && apt-get update -y && apt-get upgrade -y && apt-get install -y --no-install-recommends \
    git \
    unzip \
    wget \
# Building from source for specific version    cmake \ 
    make \
    ninja-build \
    build-essential \
    libboost-program-options-dev \
    libboost-filesystem-dev \
    libboost-graph-dev \
    libboost-system-dev \
# Building from source for specific version    libeigen3-dev \
    libflann-dev \
    libfreeimage-dev \
    libmetis-dev \
    libgoogle-glog-dev \
    libgtest-dev \
    libgmock-dev \
    libsqlite3-dev \
    libglew-dev \
    qtbase5-dev \
    libqt5opengl5-dev \
    libqt5svg5-dev \
    libcgal-dev \
    libopenimageio-dev \
# Building from source for specific version    libceres-dev \
    libffi-dev \
    libgflags-dev \
    libatlas-base-dev \
    libsuitesparse-dev \
    gcc-10 g++-10 \
    gfortran \
    libssl-dev \
    libcurl4-openssl-dev \
    libbz2-dev \
    libexpat1-dev \
    zlib1g-dev \
    liblzma-dev \
    libreadline-dev \
    libncursesw5-dev \
    libdb-dev \
    curl \
    vulkan-tools \
    libvulkan1 \
    libvulkan-dev \
    mesa-vulkan-drivers \
    libgl1 \
    libglvnd0 \
    libglx0 \
    libegl1 \
    libxext6 \
    libboost-thread-dev \
    libboost-regex-dev \
    libtiff-dev \
    libjpeg-dev \
    libpng-dev \
    libraw-dev \
    # WebP for OpenImageIO (COLMAP reads images through it); checked after the OIIO build
    libwebp-dev \
    && rm -rf /var/lib/apt/lists/*

# Use base image Python 3.12 and PyTorch 2.12.1+cu132 directly (already in dist-packages)
ENV PYTHONPATH=/usr/local/lib/python${PYTHON_VERSION_}/dist-packages:${CODE_PATH}
ENV PIP_BREAK_SYSTEM_PACKAGES=1
WORKDIR ${CODE_PATH}

# setuptools<70 avoids 'cannot import name packaging from pkg_resources'; keep pkg_resources available
RUN pip install "typing-extensions>=4.10.0" "setuptools>=59.6.0,<70.0.0" wheel packaging ninja

# Upgrade the base image's PyTorch to TORCH_VERSION before anything is compiled against it.
# Every CUDA extension below is built with --no-build-isolation, i.e. against the torch
# installed at that moment. Without this step torch was only upgraded later (by gsplat's
# examples/requirements.txt), so extensions built earlier or in that same pip call
# (tiny-cuda-nn, gsplat, fused-ssim, fused-bilagrid, ppisp) were compiled against the base
# image's torch and failed at import with "undefined symbol" errors.
RUN pip install "torch==${TORCH_VERSION}" "torchvision==${TORCH_VISION_VERSION}" \
    && python -c "import torch, torchvision, sys; print('torch', torch.__version__, 'torchvision', torchvision.__version__); sys.exit(0 if torch.__version__.split('+')[0] == '${TORCH_VERSION}' else 1)"

# Install tiny-cuda-nn latest stable (requires torch to be installed first)
# libcuda.so stub is required for linking but not in the default linker search path.
# PyTorch >= 2.13 headers need C++20 for the g++ sources (see the 3DGRUT step below).
RUN git clone --recursive https://github.com/NVlabs/tiny-cuda-nn.git /tmp/tiny-cuda-nn \
    && grep -qF 'base_cflags = [f"-std=c++{cpp_standard}"]' /tmp/tiny-cuda-nn/bindings/torch/setup.py \
    && sed -i 's/base_cflags = \[f"-std=c++{cpp_standard}"\]/base_cflags = ["-std=c++20"]/' /tmp/tiny-cuda-nn/bindings/torch/setup.py \
    && LIBRARY_PATH=/usr/local/cuda/lib64/stubs:${LIBRARY_PATH} \
       pip install --no-build-isolation /tmp/tiny-cuda-nn/bindings/torch \
    && rm -rf /tmp/tiny-cuda-nn

# Install Cmake and Eigen
RUN wget https://github.com/Kitware/CMake/releases/download/v${CMAKE_VERSION}/cmake-${CMAKE_VERSION}-linux-x86_64.sh \
    && mkdir /opt/cmake \
    && sh cmake-${CMAKE_VERSION}-linux-x86_64.sh --prefix=/opt/cmake --skip-license \
    && ln -sf /opt/cmake/bin/cmake /usr/local/bin/cmake \
    && rm cmake-${CMAKE_VERSION}-linux-x86_64.sh \
    && git clone --single-branch --depth=1 --branch ${EIGEN_VERSION} https://gitlab.com/libeigen/eigen.git \
    && mkdir -p ${CODE_PATH}/eigen/build \
    && cd ${CODE_PATH}/eigen/build \
    && cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
    && make install \
    && cd ${CODE_PATH}

# Install cuDSS library
RUN wget https://developer.download.nvidia.com/compute/cudss/${CUDSS_VERSION}/local_installers/cudss-local-repo-ubuntu2204-${CUDSS_VERSION}_${CUDSS_VERSION}-1_amd64.deb \
    && dpkg -i cudss-local-repo-ubuntu2204-${CUDSS_VERSION}_${CUDSS_VERSION}-1_amd64.deb \
    && cp /var/cudss-local-repo-ubuntu2204-${CUDSS_VERSION}/cudss-*-keyring.gpg /usr/share/keyrings/ \
    && apt-get update \
    && apt-mark hold libcudss0-cuda-13 libcudss0-dev-cuda-13 libcudss0-static-cuda-13 \
    && echo "/usr/lib/x86_64-linux-gnu/libcudss/13" > /etc/ld.so.conf.d/cudss.conf \
    && ldconfig \
    && ln -sf /usr/include/libcudss/13/cudss.h /usr/include/cudss.h \
    && ln -sf /usr/include/libcudss/13/cudss_data_types.h /usr/include/cudss_data_types.h \
    && ln -sf /usr/include/libcudss/13/cudss_threading_interface.h /usr/include/cudss_threading_interface.h \
    && ln -sf /usr/include/libcudss/13/cudss_distributed_interface.h /usr/include/cudss_distributed_interface.h \
    && cd ${CODE_PATH}

# Install CUDA forward-compatibility package so the CUDA 13.2 runtime can run on
# older host drivers (e.g. R570, which otherwise reports "driver too old" and
# falls back to CPU). The NVIDIA CUDA apt repo is already configured by the cuDSS
# local-repo step above. The matching LD_LIBRARY_PATH entry is set in the ENV
# block near the top of this file so /usr/local/cuda-${CUDA_VERSION}/compat is
# searched before the host-injected driver libcuda at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends cuda-compat-13-2 \
    && rm -rf /var/lib/apt/lists/*

# Build Ceres with cuDSS support
RUN git clone https://github.com/ceres-solver/ceres-solver.git --recursive \
    && cd ${CODE_PATH}/ceres-solver \
    && git reset --hard ${CERES_HASH} \
    && cd ${CODE_PATH} \
    && mkdir ceres-bin && cd ceres-bin \
    && cmake -DCUDA=ON -DUSE_CUDSS=ON -DCUDA_ARCHITECTURES="${TCNN_CUDA_ARCHITECTURES}" -Dcudss_DIR=/usr/lib/x86_64-linux-gnu/libcudss/13/cmake/cudss -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF ../ceres-solver \
    && make -j${NINJA_JOBS} && make install \
    && cd ${CODE_PATH}

ENV CMAKE_PREFIX_PATH="/usr/local"
ENV Eigen3_DIR="/usr/local/share/eigen3/cmake"
ENV Ceres_DIR=${CODE_PATH}/ceres-bin
ENV cudss_DIR=/usr/lib/x86_64-linux-gnu/libcudss/13/cmake/cudss

# Install NerfStudio from source to get get full access to repo files
# Includes patch to purge stale optimizer state before checkpoint save —
# gsplat densification (split/prune) leaves dangling entries causing KeyError.
COPY ./src/pipeline/training/patch_optimizer_save.py /tmp/patch_optimizer_save.py
RUN git clone https://github.com/nerfstudio-project/nerfstudio.git \
    && cd ${CODE_PATH}/nerfstudio \
    && git reset --hard ${NERFSTUDIO_HASH} \
    && find . -name "*.py" -exec sed -i 's/torch\.load(\([^,)]*\))/torch.load(\1, weights_only=False)/g' {} \; \
    && find . -name "*.py" -exec sed -i 's/torch\.load(\([^,)]*,\s*[^,)]*\))/torch.load(\1, weights_only=False)/g' {} \; \
    && sed -i '/pycolmap/d' pyproject.toml \
    && sed -i '/gsplat/s/^/# /' pyproject.toml \
    && sed -i '/# TODO(1480) enable when pycolmap windows wheels are available/,+1d' pyproject.toml \
    && sed -i '/@torch_compile()/d' nerfstudio/models/splatfacto.py \
    && cp /tmp/patch_optimizer_save.py nerfstudio/engine/patch_optimizer_save.py \
    && sed -i '/^from __future__ import annotations/a from nerfstudio.engine import patch_optimizer_save  # noqa: F401' nerfstudio/engine/trainer.py \
    && pip install --no-deps -e . \
    && cd ${CODE_PATH}

# Install latest gsplat from source (for splatfacto, splatfacto-big, splatfacto-mcmc)
RUN git clone https://github.com/nerfstudio-project/gsplat.git --recursive \
    && cd ${CODE_PATH}/gsplat \
    && git reset --hard ${GSPLAT_HASH} \
    && sed -i '/os.environ\["MASTER_ADDR"\] = "localhost"/s/^/# /' gsplat/distributed.py \
    && sed -i '/os.environ\["MASTER_PORT"\] = str(_find_free_port())/s/^/# /' gsplat/distributed.py \
    && sed -i 's/point_indices = self\.parser\.point_indices\[image_name\]/point_indices = self.parser.point_indices.get(image_name, np.array([], dtype=np.int32))/' examples/datasets/colmap.py \
    # No separate "python setup.py build_ext --inplace": the editable install below compiles
    # the CUDA extension itself (in its own build directory), so building it first as well
    # compiled gsplat twice.
    # Editable install in setuptools "compat" mode: a .pth file adds the repo to sys.path,
    # like the old "setup.py develop". The newer default (an import hook, used by
    # "setup.py develop" too since torch pulls in setuptools >= 77) loses to the repo
    # folder /opt/ml/code/gsplat on PYTHONPATH, which Python then imports as an empty
    # namespace package ("cannot import name ... from 'gsplat' (unknown location)").
    && pip install --no-build-isolation -e . --config-settings editable_mode=compat \
    # Fail the build if the compiled extension is missing (gsplat would otherwise JIT-compile it at job start)
    && ls ${CODE_PATH}/gsplat/gsplat/csrc*.so \
    # Fail the build if gsplat doesn't resolve to the real package (no CUDA is loaded)
    && cd / && PYTHONPATH=/opt/gsplat_pycolmap:${PYTHONPATH} python -c "import importlib.util as u, sys; o=getattr(u.find_spec('gsplat'), 'origin', None); print('gsplat resolves to:', o); sys.exit(0 if o == '${CODE_PATH}/gsplat/gsplat/__init__.py' else 1)" \
    && cd ${CODE_PATH}/gsplat \
    && sed -i 's/^torch==.*$/torch==${TORCH_VERSION}/' examples/requirements.txt \
    && sed -i 's/^torchvision==.*$/torchvision==${TORCH_VISION_VERSION}/' examples/requirements.txt \
    && sed -i 's/^numpy>=.*$/numpy>=1.26.4,<2.0/' examples/requirements.txt \
    && pip install --no-build-isolation -r examples/requirements.txt \
    && pip install --force-reinstall imageio tqdm \
    && cd ${CODE_PATH}

COPY ./src/pipeline/training/patch_gsplat.py ${CODE_PATH}/
RUN python3 ${CODE_PATH}/patch_gsplat.py ${CODE_PATH} \
    && rm ${CODE_PATH}/patch_gsplat.py

# Install DN-Splatter (dn-splatter + ags-mesh models)
ENV DN_SPLATTER_HASH="main"
RUN git clone https://github.com/maturk/dn-splatter.git ${CODE_PATH}/dn-splatter \
    && cd ${CODE_PATH}/dn-splatter \
    && pip install -e . --no-deps \
    && pip install --no-cache-dir scikit-learn PyMCubes pymeshlab open3d \
    && cd ${CODE_PATH}

# Apply compatibility patches to dn-splatter for gsplat 1.5.x
# dn_model_patched.py replaces the cloned dn_model.py with a known-working version
# Cache-bust: bd4b5d4a0175861ed881c84384bb9e30
# patch_dn_splatter.py also deletes dn-splatter's DSINE code and switches off its DSINE and
# Omnidata normal estimators (non-commercial licences); the normals come from MoGe-2.
# geffnet, which only DSINE used, is no longer installed. Fail if DSINE comes back.
COPY src/pipeline/training/dn_model_patched.py ${CODE_PATH}/dn-splatter/dn_splatter/dn_model.py
COPY src/pipeline/training/patch_dn_splatter.py ${CODE_PATH}/
RUN python3 ${CODE_PATH}/patch_dn_splatter.py ${CODE_PATH}/dn-splatter \
    && rm ${CODE_PATH}/patch_dn_splatter.py \
    && test ! -e ${CODE_PATH}/dn-splatter/dn_splatter/scripts/dsine \
    && ! grep -rq --include="*.py" "dn_splatter.scripts.dsine" ${CODE_PATH}/dn-splatter/dn_splatter
# Fix normal map loading order: natsorted causes normals to load in a different order
# than images when filenames are numeric (e.g. 1.png, 2.png ... 10.png, 100.png).
# Replacing with sorted() ensures consistent alphabetical/numeric ordering.
RUN sed -i 's/return natsorted(glob.glob(f"{self.normal_save_dir}\/\*.png"))/return sorted(glob.glob(f"{self.normal_save_dir}\/\*.png"))/' \
    ${CODE_PATH}/dn-splatter/dn_splatter/data/normal_nerfstudio.py

# Install Splatfacto-w with gsplat==1.4.0 to separate location
# Install with dependencies to get complete environment
RUN mkdir -p /opt/splatfacto_w_env \
    && git clone https://github.com/KevinXu02/splatfacto-w ${CODE_PATH}/splatfacto-w \
    && pip install --target=/opt/splatfacto_w_env --no-deps gsplat==1.4.0 \
    && pip install --target=/opt/splatfacto_w_env --upgrade --no-deps git+https://github.com/KevinXu02/splatfacto-w \
    # splatfactow/nerfw_dataparser.py imports pandas, which --no-deps skips and nothing
    # else in the image installs any more. Install it in the shared env (where numpy
    # lives); pandas 2.2 works with both NumPy 1.26 and 2.x, so numpy is left alone.
    && pip install --no-cache-dir 'pandas>=2.2.2,<3' \
    && python -c "import pandas; print('pandas', pandas.__version__)"

# Copy and make wrapper scripts executable
COPY src/pipeline/training/run_splatfacto_w_wrapper.py /opt/ml/code/training/run_splatfacto_w_wrapper.py
COPY src/pipeline/training/run_splatfacto_w_export.py /opt/ml/code/training/run_splatfacto_w_export.py
COPY src/pipeline/training/run_splatfacto_w_eval.py /opt/ml/code/training/run_splatfacto_w_eval.py
COPY src/pipeline/training/run_splatfacto_w_render.py /opt/ml/code/training/run_splatfacto_w_render.py
COPY src/pipeline/training/run_dn_splatter_wrapper.py /opt/ml/code/training/run_dn_splatter_wrapper.py
RUN chmod +x /opt/ml/code/training/run_splatfacto_w_wrapper.py \
    /opt/ml/code/training/run_splatfacto_w_export.py \
    /opt/ml/code/training/run_splatfacto_w_eval.py \
    /opt/ml/code/training/run_splatfacto_w_render.py \
    /opt/ml/code/training/run_dn_splatter_wrapper.py

# Install gsplat-specific pycolmap to separate location
# rmbrualla fork is pycolmap==0.0.1 which lacks pycolmap.Reconstruction (requires 3.x+)
# Use pycolmap==3.12.6 which has the Reconstruction API gsplat's colmap.py requires
RUN mkdir -p /opt/gsplat_pycolmap \
    && pip install --target=/opt/gsplat_pycolmap --no-deps pycolmap==3.12.6 \
    && rm -rf /opt/gsplat_pycolmap/numpy* /opt/gsplat_pycolmap/scipy* \
    && pip install --target=/opt/gsplat_pycolmap --upgrade 'numpy==1.26.4'

# Build OpenEXR + OpenImageIO from source (system libopenimageio-dev is built against old OpenEXR
# and its cmake config pins an incompatible version requirement for COLMAP 4.x)
RUN wget https://github.com/AcademySoftwareFoundation/openexr/archive/refs/tags/v${OPENEXR_VERSION}.tar.gz \
    && tar -xzf v${OPENEXR_VERSION}.tar.gz && rm v${OPENEXR_VERSION}.tar.gz \
    && cmake -S ${CODE_PATH}/openexr-${OPENEXR_VERSION} -B ${CODE_PATH}/openexr-${OPENEXR_VERSION}/build -GNinja \
       -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
       -DBUILD_TESTING=OFF -DOPENEXR_BUILD_TOOLS=OFF \
    && ninja -C ${CODE_PATH}/openexr-${OPENEXR_VERSION}/build -j${NINJA_JOBS} install \
    && rm -rf ${CODE_PATH}/openexr-${OPENEXR_VERSION} && ldconfig
# OpenImageIO 3.x requires OpenColorIO >= 2.3, newer than Ubuntu's package, so let the
# OIIO build download and build OpenColorIO itself (OpenImageIO_BUILD_MISSING_DEPS),
# plus OpenColorIO's own dependencies yaml-cpp, pystring and minizip-ng, which the image lacks.
# Only packages that are not found are built.
RUN wget https://github.com/AcademySoftwareFoundation/OpenImageIO/archive/refs/tags/v${OPENIMAGEIO_VERSION}.tar.gz \
    && tar -xzf v${OPENIMAGEIO_VERSION}.tar.gz && rm v${OPENIMAGEIO_VERSION}.tar.gz \
    && cmake -S ${CODE_PATH}/OpenImageIO-${OPENIMAGEIO_VERSION} -B ${CODE_PATH}/OpenImageIO-${OPENIMAGEIO_VERSION}/build -GNinja \
       -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
       -DCMAKE_PREFIX_PATH=/usr/local \
       -DOIIO_BUILD_TESTS=OFF -DOIIO_BUILD_TOOLS=OFF -DUSE_PYTHON=OFF -DINSTALL_DOCS=OFF \
       -DUSE_WEBP=ON \
       -DOpenImageIO_BUILD_MISSING_DEPS=OpenColorIO,yaml-cpp,pystring,minizip-ng \
    && ninja -C ${CODE_PATH}/OpenImageIO-${OPENIMAGEIO_VERSION}/build -j${NINJA_JOBS} install \
    && rm -rf ${CODE_PATH}/OpenImageIO-${OPENIMAGEIO_VERSION} && ldconfig \
    && find /usr/local/lib/cmake -name 'OpenImageIOConfig.cmake' \
    # .webp uploads: fail the build if OIIO came out without its WebP plugin (embedded
    # in libOpenImageIO), since COLMAP would then skip every .webp image.
    && (ldd /usr/local/lib/libOpenImageIO.so* | grep -q libwebp \
        || (echo "ERROR: OpenImageIO was built without WebP support" && exit 1)) \
    && echo "OpenImageIO: WebP support OK"

# Install COLMAP from source
# ONNX Runtime (COLMAP's ALIKED/LightGlue features): COLMAP 4.1.1's CMake downloads
# onnxruntime 1.24.4 from github.com/microsoft/onnxruntime releases, which return 404
# since 2026-11-17 (repo removed). Use COLMAP's own mirror of the 1.32.0 C API package
# (CUDA 13 build, checksum from the release's SHA256SUMS) and hand it to FetchContent
# through FETCHCONTENT_SOURCE_DIR_ONNXRUNTIME, so CMake skips the broken download.
RUN wget -q https://github.com/colmap/colmap/releases/download/deps-onnxruntime-v${ONNXRUNTIME_VERSION}/${ONNXRUNTIME_PKG}.tgz \
    && echo "${ONNXRUNTIME_SHA256}  ${ONNXRUNTIME_PKG}.tgz" | sha256sum -c - \
    && mkdir -p /opt/onnxruntime \
    && tar -xzf ${ONNXRUNTIME_PKG}.tgz -C /opt/onnxruntime --strip-components=1 \
    && rm ${ONNXRUNTIME_PKG}.tgz \
    && test -f /opt/onnxruntime/include/onnxruntime_cxx_api.h \
    && test -f /opt/onnxruntime/lib/cmake/onnxruntime/onnxruntimeConfig.cmake
RUN wget https://github.com/colmap/colmap/archive/refs/tags/${COLMAP_VERSION}.zip \
    && unzip ${COLMAP_VERSION}.zip && rm ${COLMAP_VERSION}.zip \
    && cd colmap-${COLMAP_VERSION}/ && mkdir build && cd build \
    && cmake .. -GNinja -DCMAKE_CUDA_ARCHITECTURES="${TCNN_CUDA_ARCHITECTURES}" -DCASPAR_ENABLED=ON -DCUDA_ENABLED=ON -DONNX_ENABLED=ON -DFETCHCONTENT_SOURCE_DIR_ONNXRUNTIME=/opt/onnxruntime -DMARCH_NATIVE=OFF -DCMAKE_PREFIX_PATH=/usr/local -Dcudss_DIR=/usr/lib/x86_64-linux-gnu/libcudss/13/cmake/cudss && ninja -j${COLMAP_JOBS} install \
    # Fallback runtime path in case COLMAP's install step leaves libonnxruntime out of /usr/local/lib
    && echo /opt/onnxruntime/lib > /etc/ld.so.conf.d/onnxruntime.conf && ldconfig \
    && (! ldd "$(command -v colmap)" | grep "not found") \
    && ldd "$(command -v colmap)" | grep -m1 libonnxruntime \
    && colmap -h > /dev/null \
    && cd ${CODE_PATH}/colmap-${COLMAP_VERSION} \
    # pycolmap (python/CMakeLists.txt) links the installed COLMAP; pass the same
    # onnxruntime location in case its configure step looks for it again
    && CMAKE_ARGS="-DFETCHCONTENT_SOURCE_DIR_ONNXRUNTIME=/opt/onnxruntime" python -m pip install . \
    && cd ${CODE_PATH}

# Download vocab tree as fallback if not provided via S3 models archive
RUN git clone https://github.com/ZachMckennedyFWig/ColmapFaissVocabTrees.git \
    && mv ${CODE_PATH}/ColmapFaissVocabTrees/vocab_tree_flickr100K_words32K.bin ${CODE_PATH} \
    && rm -rf ${CODE_PATH}/ColmapFaissVocabTrees

# Install AWS CLI
RUN wget "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -O "awscliv2.zip" \
    && unzip awscliv2.zip && ./aws/install && rm -rf aws awscliv2.zip

# Install utilities and ensure numpy==1.26.4 for compatibility
RUN pip install --no-cache-dir scipy 'numpy==1.26.4' Pillow>=10.3.0 'timm>=1.0.0' einops omegaconf fvcore iopath rembg rich natsort trimesh onnxruntime onnxruntime-gpu boto3 appdirs rawpy fpsample

# Install nerfstudio runtime deps omitted by --no-deps install
# Excludes: torch, torchvision, gsplat, pycolmap (managed separately)
RUN pip install --no-cache-dir \
    'appdirs>=1.4' \
    'av>=9.2.0' \
    fpsample \
    'gdown>=4.6.0' \
    'h5py>=2.9.0' \
    'imageio>=2.21.1' \
    'jaxtyping>=0.2.15' \
    'matplotlib>=3.6.0' \
    'mediapy>=1.1.0' \
    'msgpack>=1.0.4' \
    'msgpack_numpy>=0.4.8' \
    'ninja>=1.10' \
    'open3d>=0.16.0' \
    'opencv-python-headless==4.10.0.84' \
    pathos \
    'plotly>=5.7.0' \
    'protobuf<=5,!=3.20.0' \
    'pyngrok>=5.1.0' \
    'pyquaternion>=0.9.9' \
    'python-socketio>=5.7.1' \
    pytorch-msssim \
    rawpy \
    'scikit-image>=0.19.3' \
    'splines==0.3.0' \
    'tensorboard>=2.13.0' \
    tensorly \
    'torchmetrics[image]>=1.0.1' \
    'tyro>=0.9.8' \
    'viser==1.0.0' \
    'wandb>=0.13.3' \
    'nerfacc==0.5.2' \
    xatlas

# Install sharp-frame-extractor without its dependencies. 2.0.0 declares numpy>=2.4
# (and opencv-python>=4.11), so a normal install upgrades the shared env to NumPy 2
# and a newer OpenCV wheel, which the training stack (numba, nerfstudio, gsplat,
# 3DGRUT) can't use. Its code only uses basic numpy/cv2 calls that work on 1.26.
# Its other deps (av, psutil, rich, rich-argparse) don't pin numpy and are installed
# alone. The import check runs Tenengrad scoring on numpy 1.26 at build time.
RUN pip install --no-cache-dir --no-deps sharp-frame-extractor==${SHARP_FRAME_EXTRACTOR_VERSION} \
    && pip install --no-cache-dir --no-deps 'av>=14.0.1' 'psutil>=7.2.1' 'rich>=14.2.0' 'rich-argparse>=1.7.2' \
    && sharp-frame-extractor --help > /dev/null
# (numpy may be 2.x at this point: the nerfstudio deps above upgrade it. The final
# NumPy pin further down restores 1.26, and the check after it scores frames on 1.x.)

# Install adaptive-frame-extractor CLI (MIT, prebuilt for Ubuntu 24.04; bundles its own OpenCV/FFmpeg libs via rpath)
# Used by ADAPTIVE_FRAME_EXTRACTION (pre_processing/video/adaptive_video_to_images.py). GUI parts are removed.
RUN wget -q https://github.com/morishuz/adaptive-frame-extractor/releases/download/${FRAME_EXTRACTOR_TAG}/${FRAME_EXTRACTOR_PKG}.tar.gz \
    && echo "${FRAME_EXTRACTOR_SHA256}  ${FRAME_EXTRACTOR_PKG}.tar.gz" | sha256sum -c - \
    && mkdir -p /opt/frame-extractor \
    && tar -xzf ${FRAME_EXTRACTOR_PKG}.tar.gz -C /opt/frame-extractor --strip-components=1 \
    && rm ${FRAME_EXTRACTOR_PKG}.tar.gz \
    && rm -rf /opt/frame-extractor/bin/frame-extractor-gui /opt/frame-extractor/bin/fonts /opt/frame-extractor/bin/icons \
        /opt/frame-extractor/bin/install-desktop-integration.py /opt/frame-extractor/share/icons /opt/frame-extractor/share/applications \
    && ln -s /opt/frame-extractor/bin/configs /opt/frame-extractor/configs \
    && ln -s /opt/frame-extractor/bin/frame-extractor /usr/local/bin/frame-extractor \
    && frame-extractor --version \
    && test -f /opt/frame-extractor/configs/medium.yaml

# Install PromptDA for depth enhancement (ENHANCE_DEPTH feature)
RUN git clone https://github.com/DepthAnything/PromptDA.git ${CODE_PATH}/PromptDA \
    && cd ${CODE_PATH}/PromptDA \
    && git reset --hard ${PROMPTDA_HASH} \
    && pip install --no-deps -e . \
    && echo "${CODE_PATH}/PromptDA" > /usr/local/lib/python3.12/dist-packages/promptda.pth
ENV PYTHONPATH=/usr/local/lib/python3.12/dist-packages:${CODE_PATH}/PromptDA:${CODE_PATH}

# Install MoGe-2 (Microsoft; code and weights MIT, the DINOv2 code it includes Apache-2.0)
# for monocular normals: dn-splatter/ags-mesh normal supervision and the gsplat-depth normal
# priors (pre_processing/mono_normals.py). It replaces dn-splatter's DSINE and Omnidata,
# whose licences are non-commercial. --no-deps: MoGe 3.x declares numpy>=2, gradio>=6 and
# flex-gemm for MoGe-3; the MoGe-2 model (moge.model.v2) only needs torch, numpy (1.26 or
# 2.x), scipy, OpenCV, huggingface_hub and utils3d_moge (MIT, pure Python). NumPy is 2.x at
# this point of the build and is pinned back to 1.x further down, where MoGe-2 is checked
# again. The weights (Ruicheng/moge-2-vitl-normal, about 1.3 GB, revision pinned in
# mono_normals.py) are downloaded from Hugging Face at run time.
RUN pip install --no-cache-dir --no-deps \
        "git+https://github.com/microsoft/MoGe.git@${MOGE_HASH}" \
        "git+https://github.com/EasternJournalist/utils3d-moge.git@${UTILS3D_MOGE_HASH}" \
    && python -c "import numpy, utils3d_moge; from moge.model.v2 import MoGeModel; print('MoGe-2 import OK, numpy', numpy.__version__)"

# Install Background Removal and SAM2 in single layer
RUN git clone https://github.com/nadermx/backgroundremover.git \
    && cd ${CODE_PATH}/backgroundremover \
    && git reset --hard ${BGREMOVER_HASH} \
    && sed -i '53s/^        print/        #print/' ${CODE_PATH}/backgroundremover/backgroundremover/u2net/detect.py \
    && sed -i 's/from moviepy import VideoFileClip/from moviepy.editor import VideoFileClip/' ${CODE_PATH}/backgroundremover/backgroundremover/bg.py \
    && pip install --no-cache-dir -r ${CODE_PATH}/backgroundremover/requirements.txt \
    && pip install --force-reinstall --no-cache-dir 'numpy==1.26.4' 'moviepy==1.0.3' \
    && git clone https://github.com/facebookresearch/sam2.git ${CODE_PATH}/sam \
    && cd ${CODE_PATH}/sam \
    && git reset --hard ${SAM2_HASH} \
    && sed -i 's/"torch>=2.5.1",/#"torch>=2.5.1",/' setup.py \
    && sed -i 's/"torchvision>=0.20.1",/#"torchvision>=0.20.1",/' setup.py \
    && sed -i '/^    "pillow>=9.4.0",$/a \    "cog>=0.14.12",' setup.py \
    && sed -i 's/"hydra-core>=1.3.2",/"hydra-core==1.3.2",/' setup.py \
    # --no-build-isolation: sam2's pyproject lists torch as a build requirement, so pip's
    # isolated build env downloaded a second torch (2.15 + CUDA 13 wheels, several GB) and
    # ran the builder out of disk. SAM2_BUILD_CUDA=0 skips the optional _C extension (hole
    # filling in mask post-processing); built against that other torch it could not load
    # anyway, and SAM 2 falls back to skipping that step.
    && SAM2_BUILD_CUDA=0 pip install --no-deps --no-build-isolation --no-cache-dir -e . \
    && pip install --no-cache-dir hydra-core==1.3.2 'cog>=0.14.12' opencv-python matplotlib \
    && pip install --force-reinstall --no-cache-dir 'numpy==1.26.4' \
    && cd ${CODE_PATH}

# U2NET models will be provided via S3 models archive
ENV U2NET_PATH=/root/.u2net/u2net.pth
ENV U2NETP_PATH=/root/.u2net/u2netp.pth

# Install 3DGRUT runtime deps omitted by --no-deps install
# Excludes: torch, torchvision, torchmetrics, numpy, setuptools (managed separately)
RUN pip install --no-cache-dir \
    addict \
    dataclasses_json \
    fire \
    imageio \
    kornia \
    msgpack \
    'nvidia-ncore>=19.0.0' \
    piexif \
    plyfile \
    scikit-learn \
    simplejpeg \
    'slangtorch==1.3.18' \
    'usd-core>=26.5'

# Build NVIDIA 3DGRUT and Attentive Eraser in single layer
# Stable Diffusion XL model will be downloaded from HuggingFace at runtime if using eraser
RUN git clone --recursive https://github.com/nv-tlabs/3dgrut.git \
    && cd ${CODE_PATH}/3dgrut \
    && git reset --hard ${THREEDGRUT_HASH} \
    && sed -i 's/checkpoint = torch.load(checkpoint_path)/checkpoint = torch.load(checkpoint_path, weights_only=False)/' threedgrut/render.py \
    && sed -i 's/checkpoint = torch.load(conf.resume)/checkpoint = torch.load(conf.resume, weights_only=False)/' threedgrut/trainer.py \
    && sed -i 's/exporter = NuRecExporter()/exporter = NuRecExporter(export_cameras=False)/' threedgrut/export/scripts/ply_to_usd.py \
    && sed -i '/fused-ssim/d' requirements_extra.txt \
    && sed -i 's/^xformers/#xformers/' requirements_extra.txt \
    && python -m pip install --no-build-isolation --no-deps -r requirements_extra.txt \
    # PyTorch >= 2.13 headers require C++20, but tiny-cuda-nn's torch bindings build
    # everything as C++17. Only the g++ sources (bindings.cpp, which includes PyTorch, and
    # fmt) move to C++20. The .cu sources don't include PyTorch and stay C++17 for nvcc:
    # under C++20, nvcc rejects fmt's consteval format strings and std::chrono.
    # grep fails the build if the line changes, so the patch can't be skipped silently.
    && grep -qF 'base_cflags = [f"-std=c++{cpp_standard}"]' thirdparty/tiny-cuda-nn/bindings/torch/setup.py \
    && sed -i 's/base_cflags = \[f"-std=c++{cpp_standard}"\]/base_cflags = ["-std=c++20"]/' thirdparty/tiny-cuda-nn/bindings/torch/setup.py \
    # 3DGRT/3DGUT compile their tracers at job start (threedgrut/utils/jit.py) with nvcc
    # -std=c++17. Their .cu files include torch/extension.h, which needs C++20 since
    # PyTorch 2.13 ("C++20 or later compatible compiler is required"), so build them as C++20.
    # Under C++20, 3DGUT's gutRenderer.cu also needs -DFMT_USE_CONSTEXPR=1 for fmt; that flag
    # is added to jit.py near the end of this file (see "lib3dgut_cc" below).
    && grep -qF '"-std=c++17",' threedgrut/utils/jit.py \
    && sed -i 's/"-std=c++17",/"-std=c++20",/' threedgrut/utils/jit.py \
    # The SelectiveAdam optimizer (lib_optimizers_cc, optimizer.type=selective_adam) is also
    # compiled at job start, but by its own threedgrut/optimizers/setup_optimizers.py (not
    # jit.py), with cpp_standard = 17 for both g++ and nvcc. Its .cu file includes only
    # ATen/c10 and cooperative_groups (no fmt), so it builds as C++20 like the tracers.
    && grep -qF 'cpp_standard = 17' threedgrut/optimizers/setup_optimizers.py \
    && sed -i 's/cpp_standard = 17/cpp_standard = 20/' threedgrut/optimizers/setup_optimizers.py \
    && LIBRARY_PATH=/usr/local/cuda/lib64/stubs:${LIBRARY_PATH} python -m pip install --no-build-isolation -r requirements_tinycudann.txt \
    && python -m pip install --no-build-isolation --no-deps -e . \
    && cd ${CODE_PATH} \
    && git clone https://github.com/Anonym0u3/AttentiveEraser.git \
    && cd ${CODE_PATH}/AttentiveEraser \
    && sed -i 's/^torchvision/#torchvision/' requirements.txt \
    && sed -i 's/^transformers/#transformers/' requirements.txt \
    && sed -i 's/^xformers/#xformers/' requirements.txt \
    && sed -i 's/^diffusers/#diffusers/' requirements.txt \
    && sed -i 's/^pytorch_lightning/#pytorch_lightning/' requirements.txt \
    && pip install -r requirements.txt \
    && cd ${CODE_PATH} \
    && python3 - <<'PATCH_SCRIPT'
import urllib.request, re

# Download latest SIP pipeline from AttentiveEraser repo
urls = [
    ('https://raw.githubusercontent.com/Anonym0u3/AttentiveEraser/master/pipelines/pipeline_stable_diffusion_xl_attentive_eraser.py',
     '/opt/ml/code/AttentiveEraser/pipelines/pipeline_stable_diffusion_xl_attentive_eraser.py'),
    ('https://raw.githubusercontent.com/Anonym0u3/AttentiveEraser/master/pipelines/pipeline_stable_diffusion_xl_attentive_eraser_inversion.py',
     '/opt/ml/code/AttentiveEraser/pipelines/pipeline_stable_diffusion_xl_attentive_eraser_inversion.py'),
]
for url, path in urls:
    urllib.request.urlretrieve(url, path)
    print(f'Downloaded: {path}')

# Patch DIP inversion pipeline for PyTorch 2.9 + diffusers 0.37+ compatibility
with open('/opt/ml/code/AttentiveEraser/pipelines/pipeline_stable_diffusion_xl_attentive_eraser_inversion.py') as f:
    content = f.read()

# Fix 1: record_list dtype cast to prevent Half/Float mismatch
content = content.replace(
    'latents = (1 - mask) * self._record_list[i] + mask * latents',
    'latents = (1 - mask) * self._record_list[i].to(latents.dtype) + mask * latents'
)
# Fix 2: x0_latents dtype cast
content = content.replace(
    'latents = latents * mask + (1-mask) * self._x0_latents',
    'latents = latents * mask + (1-mask) * self._x0_latents.to(latents.dtype)'
)
# Fix 3: init_image cast - use VAE dtype instead of hardcoded float32
content = content.replace(
    'init_image = init_image.to(dtype=torch.float32)',
    'init_image = init_image.to(dtype=next(self.vae.parameters()).dtype)'
)

with open('/opt/ml/code/AttentiveEraser/pipelines/pipeline_stable_diffusion_xl_attentive_eraser_inversion.py', 'w') as f:
    f.write(content)
print('Patched DIP inversion pipeline for PyTorch 2.9 compatibility')
PATCH_SCRIPT

# Copy and apply patch for 3DGRUT to fix all CUDA extension import issues with v13
COPY ./src/pipeline/training/patch_tracer.py ${CODE_PATH}/
RUN python3 ${CODE_PATH}/patch_tracer.py \
    ${CODE_PATH}/3dgrut/threedgut_tracer/tracer.py \
    ${CODE_PATH}/3dgrut/threedgrt_tracer/tracer.py \
    ${CODE_PATH}/3dgrut/threedgrut/strategy/mcmc.py \
    ${CODE_PATH}/3dgrut/threedgrut/optimizers/__init__.py && \
    echo "Patches applied successfully" && \
    rm ${CODE_PATH}/patch_tracer.py

# Compute 3DGRUT LPIPS on a downscaled copy of large images (e.g. 4K fisheyes) to avoid
# CUDA OOM in the end-of-training and metrics renders. PSNR/SSIM stay full resolution.
COPY ./src/pipeline/training/patch_3dgrut_render.py ${CODE_PATH}/
RUN python3 ${CODE_PATH}/patch_3dgrut_render.py ${CODE_PATH}/3dgrut/threedgrut/render.py \
    && rm ${CODE_PATH}/patch_3dgrut_render.py

# Install NeRFICG (MIT) + Faster-GS (Apache-2.0) for the "faster-gs" model
# License guard: the non-commercial simple-knn and diff-gaussian-rasterization (Inria
# Gaussian-Splatting License) must not be used. NeRFICG's knn_utils used to default to
# simple-knn; since 88cc7c1 it uses NeRFICG's own KNN3D. The build fails if knn_utils
# references SimpleKNN again or if either Inria package ends up in the image.
# RoMa v2 (DINOv3-licensed weights, used only for Faster-GS dense initialization) is
# switched off the same way, and the build fails if romav2 gets installed.
# The NeRFICG GUI submodule (ICGui) is intentionally not cloned (headless container).
# fused-ssim (MIT) and ppisp (Apache-2.0) are only installed if not already present
# (gsplat may have installed them) to avoid replacing versions other models rely on.
COPY ./src/pipeline/training/patch_faster_gs_masks.py /tmp/patch_faster_gs_masks.py
RUN pip install --no-cache-dir munch lpips tabulate \
    && git clone https://github.com/nerficg-project/nerficg.git ${CODE_PATH}/nerficg \
    && cd ${CODE_PATH}/nerficg \
    && git reset --hard ${NERFICG_HASH} \
    # Since 88cc7c1, knn_utils uses NeRFICG's own CudaUtils.KNN3D (the old switch for the
    # non-commercial SimpleKNN is gone). Fail if SimpleKNN comes back in a future pin.
    && ! grep -rq 'SimpleKNN' src/Optim \
    # point_cloud_utils imports RoMa v2 (dense initialization) at module load. RoMa v2's
    # weights contain DINOv3 weights (DINOv3 License), so switch it off: the import is then
    # skipped, and only USE_DENSE_INITIALIZATION (off by default in Faster-GS) would fail.
    && sed -i 's/^_ALLOW_DINOV3_LICENSED_CODE = True/_ALLOW_DINOV3_LICENSED_CODE = False/' src/Optim/point_cloud_utils.py \
    && grep -q '^_ALLOW_DINOV3_LICENSED_CODE = False' src/Optim/point_cloud_utils.py \
    && git clone https://github.com/nerficg-project/faster-gaussian-splatting.git src/Methods/FasterGS \
    && git -C src/Methods/FasterGS reset --hard ${FASTERGS_HASH} \
    && python /tmp/patch_faster_gs_masks.py src/Methods/FasterGS/Trainer.py \
    && pip install --no-cache-dir --no-build-isolation --no-deps src/CudaUtils/MortonEncoding \
    # NeRFICG CUDA extensions: knn_utils (Gaussian initial scales) imports KNN3D, and
    # Faster-GS Model.py imports MortonEncoding and MultinomialSampling
    && pip install --no-cache-dir --no-build-isolation --no-deps src/CudaUtils/KNN3D \
    && pip install --no-cache-dir --no-build-isolation --no-deps src/CudaUtils/MultinomialSampling \
    # Fail the build (not the first job) if any of them is missing: checks each compiled
    # _C library is installed, without loading CUDA on the build host
    && python -c "import glob, importlib.util as u, os, sys; m=[n for n in ('MortonEncoding','MultinomialSampling','KNN3D') if not ((s:=u.find_spec(n)) and any(glob.glob(os.path.join(p,'_C*.so')) for p in s.submodule_search_locations))]; print('Missing NeRFICG CUDA extensions:', m) if m else None; sys.exit(1 if m else 0)" \
    && pip install --no-cache-dir --no-build-isolation --no-deps src/Methods/FasterGS/FasterGSCudaBackend \
    && (python -c "from fused_ssim import fused_ssim" 2>/dev/null \
        || pip install --no-cache-dir --no-build-isolation --no-deps "git+https://github.com/rahul-goel/fused-ssim@${FUSED_SSIM_HASH}") \
    && (python -c "from ppisp import PPISP, PPISPConfig; from ppisp.report import export_ppisp_report" 2>/dev/null \
        || pip install --no-cache-dir --no-build-isolation --no-deps "git+https://github.com/nv-tlabs/ppisp@${PPISP_HASH}") \
    && python -c "import importlib.util, sys; bad=[m for m in ('simple_knn','diff_gaussian_rasterization','romav2') if importlib.util.find_spec(m)]; print('Non-commercial packages present:', bad) if bad else None; sys.exit(1 if bad else 0)" \
    && rm -rf ${CODE_PATH}/nerficg/.git ${CODE_PATH}/nerficg/src/Methods/FasterGS/.git ${CODE_PATH}/nerficg/src/Methods/FasterGS/resources \
    && cd ${CODE_PATH}

# Install Node.js, npm, and ffmpeg
RUN curl -fsSL https://deb.nodesource.com/setup_${NODE_VERSION}.x | bash - \
    && apt-get install -y nodejs ffmpeg

# Install PlayCanvas splat-transform globally for SOG capability
RUN npm install -g @playcanvas/splat-transform@${SPLAT_TRANSFORM_VERSION}

# Install Map-Anything with pycolmap 3.10.0 in separate location
RUN mkdir -p /opt/mapanything_pycolmap \
    && pip install --target=/opt/mapanything_pycolmap --no-deps pycolmap==3.10.0 \
    && wget https://github.com/facebookresearch/map-anything/archive/refs/tags/v${MAPANYTHING_VERSION}.tar.gz \
    && tar -xzf v${MAPANYTHING_VERSION}.tar.gz \
    && mv map-anything-${MAPANYTHING_VERSION} map-anything \
    && rm v${MAPANYTHING_VERSION}.tar.gz
WORKDIR ${CODE_PATH}/map-anything
RUN pip install -e .
WORKDIR ${CODE_PATH}

# Install light glue
RUN pip install git+https://github.com/cvg/LightGlue.git hydra-core

# Remove xformers if LightGlue installed it
RUN pip uninstall -y xformers || true

# Reinstall pycolmap after map-anything to ensure ABI compatibility
# Map-anything may have installed incompatible dependencies that conflict with pycolmap
RUN pip install --force-reinstall --no-cache-dir --no-deps pycolmap==4.0.4 

# Install diffusers without torch dependencies to avoid overwriting
RUN pip install --no-cache-dir --no-deps diffusers && pip install --no-cache-dir accelerate safetensors regex requests transformers

# Final NumPy constraint to fix Numba compatibility (requires NumPy < 2.0)
# Pin Pillow < 10.0.0 last to prevent NerfStudio pil_to_numpy breakage (ImagingCore.setimage API change)
# Pin pyarrow < 26: pyarrow 26 (Oct 2026) refuses to import on NumPy 1.x, and Map-Anything's
# demo_colmap.py imports rerun (mapanything.utils.viz), which imports pyarrow. rerun-sdk's own
# "numpy1" extra pins the same range.
# Remove torchaudio if installed by transitive deps — it pulls a CUDA 13.0 build that mismatches
# PyTorch 13.2 and breaks diffusers/transformers imports via torchaudio._extension CUDA version check
RUN pip install --force-reinstall --no-cache-dir 'numpy<2.0,>=1.26.4' 'moviepy==1.0.3' 'Pillow>=9.4.0,<10.0.0' \
        'pyarrow>=18,<26' \
    && (pip uninstall -y torchaudio || true)

# sharp-frame-extractor (installed --no-deps above; it declares numpy>=2.4) must work on
# the NumPy 1.x the training stack needs: score frames with its Tenengrad analyzer.
RUN python -c "import numpy as np; assert np.__version__.startswith('1.'), np.__version__; \
from sharp_frame_extractor.analyzer.frame_analyzer_base import FrameAnalyzerTask; \
from sharp_frame_extractor.analyzer.tenegrad_frame_analyzer import TenengradFrameAnalyzer; \
s = TenengradFrameAnalyzer().process(FrameAnalyzerTask(0, None), np.random.randint(0, 255, (2, 64, 64, 3), np.uint8)).scores; \
print('sharp-frame-extractor OK on numpy', np.__version__, 'scores', s)"

# MoGe-2 (monocular normals, installed while NumPy was 2.x) must import on the final
# NumPy 1.x stack too.
RUN python -c "import numpy as np; assert np.__version__.startswith('1.'), np.__version__; \
import utils3d_moge; from moge.model.v2 import MoGeModel; \
print('MoGe-2 import OK on numpy', np.__version__)"

# Map-Anything reconstruction imports rerun -> pyarrow at startup (demo_colmap.py), so a
# pyarrow that needs NumPy 2 fails every Map-Anything job. Fail the build instead.
RUN python -c "import numpy as np; assert np.__version__.startswith('1.'), np.__version__; \
import pyarrow; from mapanything.utils.viz import predictions_to_glb; \
print('Map-Anything viz import OK on numpy', np.__version__, 'pyarrow', pyarrow.__version__)"

# Aggressively remove xformers completely after ALL installations
RUN pip uninstall -y xformers || true && \
    rm -rf /usr/local/lib/python3.12/site-packages/xformers* && \
    rm -rf /usr/local/lib/python3.12/site-packages/xFormers* && \
    find /usr/local -name "*xformers*" -exec rm -rf {} + 2>/dev/null || true && \
    python3 -c "import sys; sys.exit(0 if 'xformers' not in sys.modules else 1)" && \
    echo "xformers successfully removed"

# Build the SPZ tool (New version not supported with Gradio 3D Model Viewer)
RUN wget https://github.com/nianticlabs/spz/archive/refs/tags/v${SPZ_VERSION}.tar.gz \
    && tar -xzf v${SPZ_VERSION}.tar.gz \
    && mv spz-${SPZ_VERSION} spz \
    && rm v${SPZ_VERSION}.tar.gz
WORKDIR ${CODE_PATH}/spz
RUN pip install scikit-build-core nanobind \
    && sed -i 's/add_library(zstd::zstd ALIAS zstd::libzstd_static)/add_library(zstd::zstd ALIAS zstd::libzstd_shared)/' CMakeLists.txt \
    && pip install . \
    && mkdir -p build \
    && cd build \
    && cmake .. -DCMAKE_BUILD_TYPE=Release \
    && make ply_to_spz \
    && ln -sf ${CODE_PATH}/spz/build/ply_to_spz /usr/local/bin/ply_to_spz
WORKDIR ${CODE_PATH}

# Install gsplat-specific pycolmap for multi-GPU (MUST BE LAST to avoid being overwritten)
RUN mkdir -p /opt/gsplat_pycolmap \
    && pip install --target=/opt/gsplat_pycolmap --no-deps pycolmap==3.12.6 \
    && rm -rf /opt/gsplat_pycolmap/numpy* /opt/gsplat_pycolmap/scipy* \
    && pip install --target=/opt/gsplat_pycolmap --upgrade 'numpy==1.26.4'

# gsplat's simple_trainer reads each image's EXIF exposure (for PPISP) with
# examples/exif.py, which only treats piexif.InvalidImageDataError (PNG) as "no EXIF".
# For a WebP without metadata (no VP8X header) piexif raises ValueError("doesnot have
# exif"), which stopped every gsplat-depth run on such WebP images. Treat any EXIF read
# error as "no exposure data", as 3DGRUT's reader does, and test it on such a WebP.
# Patched here rather than in patch_gsplat.py so the change doesn't rebuild COLMAP.
RUN printf '%s\n' '' '' \
        '# Added by the toolbox Dockerfile: unreadable EXIF means no exposure data.' \
        '_compute_exposure_from_exif_unguarded = compute_exposure_from_exif' \
        '' '' \
        'def compute_exposure_from_exif(path):' \
        '    try:' \
        '        return _compute_exposure_from_exif_unguarded(path)' \
        '    except Exception:  # e.g. WebP without a VP8X header (ValueError), 0/0 values' \
        '        return None' \
        >> ${CODE_PATH}/gsplat/examples/exif.py \
    && cd ${CODE_PATH}/gsplat/examples \
    && python -c "import piexif; from PIL import Image; im = Image.new('RGB', (16, 16)); \
im.save('/tmp/no_exif.webp', lossless=True); \
im.save('/tmp/exif.jpg', exif=piexif.dump({'0th': {}, 'Exif': {33434: (1, 125), 33437: (18, 10), 34855: 200}})); \
from exif import compute_exposure_from_exif as f; e = f('/tmp/exif.jpg'); \
assert f('/tmp/no_exif.webp') is None and isinstance(e, float), e; \
print('gsplat EXIF reader OK: WebP without EXIF -> None, JPEG with EXIF ->', round(e, 3), 'EV')" \
    && rm -f /tmp/no_exif.webp /tmp/exif.jpg

# After the last evaluation, gsplat's render_traj makes the trajectory video (render.mp4 for
# gsplat-depth and multi-GPU gsplat) from a spline fitted through the camera poses with
# scipy's splprep. splprep rejects two consecutive poses that are the same ("ValueError:
# Invalid inputs."), so a dataset with a repeated camera pose failed the training step after
# the final checkpoint was written. Skip poses that repeat the previous one (or aren't finite)
# before the fit, and render the captured camera path if the fit still fails. Poses without
# repeats give the same path as before (checked below). Patched here rather than in
# patch_gsplat.py so the change doesn't rebuild COLMAP.
RUN printf '%s\n' '' '' \
        '# Added by the toolbox Dockerfile: a repeated camera pose must not stop the video.' \
        '_generate_interpolated_path_unguarded = generate_interpolated_path' \
        '' '' \
        'def generate_interpolated_path(poses, n_interp, spline_degree=5, smoothness=0.03, rot_weight=0.1):' \
        '    poses = np.asarray(poses)' \
        '    # The (position, lookat, up) points the spline is fitted to, as in poses_to_points' \
        '    pts = np.concatenate([poses[:, :3, 3], poses[:, :3, 3] - rot_weight * poses[:, :3, 2],' \
        '                          poses[:, :3, 3] + rot_weight * poses[:, :3, 1]], axis=1)' \
        '    finite = np.flatnonzero(np.isfinite(pts).all(axis=1))' \
        '    tol = 1e-9 * np.linalg.norm(np.diff(pts[finite], axis=0), axis=1).sum()' \
        '    keep = []' \
        '    for i in finite:' \
        '        if not keep or np.linalg.norm(pts[i] - pts[keep[-1]]) > tol:' \
        '            keep.append(i)' \
        '    if len(keep) < len(poses):' \
        '        print(f"Trajectory: skipped {len(poses) - len(keep)} of {len(poses)} camera poses that repeat the previous pose or are not finite")' \
        '    poses = poses[np.asarray(keep, dtype=int)]' \
        '    if len(poses) >= 2:' \
        '        try:' \
        '            return _generate_interpolated_path_unguarded(poses, n_interp, spline_degree, smoothness, rot_weight)' \
        '        except (ValueError, TypeError) as e:' \
        '            print(f"Trajectory: spline fit failed ({e}); rendering the captured camera path")' \
        '    return poses[:, :3, :]' \
        >> ${CODE_PATH}/gsplat/examples/datasets/traj.py \
    && cd ${CODE_PATH}/gsplat/examples \
    && python -c "import numpy as np; \
from datasets.traj import generate_interpolated_path as g, _generate_interpolated_path_unguarded as g0, viewmatrix; \
t = np.linspace(0, np.pi, 40); pos = np.stack([np.cos(t), np.sin(t), 0.1 * t], 1); \
c2w = np.stack([np.vstack([viewmatrix(p, np.array([0.0, 0.0, 1.0]), p), [0, 0, 0, 1]]) for p in pos]); \
ref = g0(c2w, 1); assert np.array_equal(g(c2w, 1), ref); \
out = g(np.concatenate([c2w[:12], c2w[11:12], c2w[12:]]), 1); \
assert out.shape == ref.shape and np.allclose(out, ref), out.shape; \
one = g(np.repeat(c2w[:1], 12, 0), 1); assert one.shape == (1, 3, 4), one.shape; \
print('gsplat trajectory OK: repeated pose skipped,', len(out), 'frames, same path as without it')"

# lib3dgut_cc, 3DGUT's tracer, is compiled at job time by threedgrut/utils/jit.py, both for
# 3DGUT training and for every USDZ export (ply_to_usd.py builds a 3DGUT model). Its
# gutRenderer.cu includes tiny-cuda-nn's common_host.h, which uses fmt 9. Under jit.py's
# nvcc -std=c++20 (3DGRUT step above), fmt 9 makes format strings consteval but, because
# __NVCC__ is defined, leaves its own helpers non-constexpr. nvcc then rejected the
# fmt::format call in common_host.h ("call to consteval function ... did not produce a valid
# constant expression") and USDZ-Export failed. -DFMT_USE_CONSTEXPR=1 gives nvcc the fmt
# settings g++ already uses. The nvcc compile of common_host.h below fails the build if the
# flag stops working. Patched here rather than in the 3DGRUT step so the change doesn't
# rebuild 3DGRUT, tiny-cuda-nn and the layers after them.
RUN JIT_PY=${CODE_PATH}/3dgrut/threedgrut/utils/jit.py \
    && TCNN=${CODE_PATH}/3dgrut/thirdparty/tiny-cuda-nn \
    && grep -qF '"-std=c++20",' ${JIT_PY} \
    && sed -i 's/"-std=c++20",/"-std=c++20", "-DFMT_USE_CONSTEXPR=1",/' ${JIT_PY} \
    && grep -qF '"-std=c++20", "-DFMT_USE_CONSTEXPR=1",' ${JIT_PY} \
    && printf '%s\n' '#include <tiny-cuda-nn/common_host.h>' \
        'int tcnn_version_length() { return (int)tcnn::cuda_runtime_version_string().size(); }' \
        > /tmp/tcnn_fmt_check.cu \
    && /usr/local/cuda/bin/nvcc -std=c++20 -DFMT_USE_CONSTEXPR=1 -DTCNN_MIN_GPU_ARCH=70 \
        --extended-lambda --expt-relaxed-constexpr -gencode=arch=compute_75,code=sm_75 \
        -I${TCNN}/include -I${TCNN}/dependencies -I${TCNN}/dependencies/fmt/include \
        -c /tmp/tcnn_fmt_check.cu -o /tmp/tcnn_fmt_check.o \
    && rm -f /tmp/tcnn_fmt_check.cu /tmp/tcnn_fmt_check.o \
    && echo "lib3dgut_cc fmt check OK: nvcc -std=c++20 compiles tiny-cuda-nn common_host.h"

# Copy over application files
RUN mkdir -p ${CODE_PATH}/reconstruction ${CODE_PATH}/training ${CODE_PATH}/spherical \
    ${CODE_PATH}/pre_processing/segmentation ${CODE_PATH}/pre_processing/video \
    ${CODE_PATH}/post_processing ${CODE_PATH}/sam
# Copy application source — grouped to minimize layers
# Cache-bust: increment when pipeline source files change
ARG PIPELINE_CACHE_BUST=48
COPY ./src/entrypoint.sh ./src/main.py ./src/config.json ./src/pipeline/pipeline.py ./src/pipeline/utils.py ./src/pipeline/image_formats.py ./src/pipeline/check_webp_support.sh ${CODE_PATH}/
COPY ./src/pipeline/reconstruction/extract_poses_imgs.py \
     ./src/pipeline/reconstruction/process_pose_transforms.py \
     ./src/pipeline/reconstruction/update_camera_model.py \
     ./src/pipeline/reconstruction/convert_cameras_to_pinhole.py \
     ./src/pipeline/reconstruction/run_map_anything.py \
     ${CODE_PATH}/reconstruction/
COPY ./src/pipeline/training/colmap_to_nerfstudio_cam.py \
     ./src/pipeline/training/dn_splatter_preprocess.py \
     ./src/pipeline/training/view_depth.py \
     ./src/pipeline/training/run_gsplat_trainer.sh \
     ./src/pipeline/training/run_faster_gs.py \
     ./src/pipeline/training/generative_refine.py \
     ./src/pipeline/training/generative_refine_flux.py \
     ./src/pipeline/training/run_generative_refine.sh \
     ${CODE_PATH}/training/
COPY ./src/pipeline/reconstruction/spherical/panorama_sfm.py ${CODE_PATH}/spherical/
COPY ./src/pipeline/pre_processing/segmentation/remove_object_using_mask.py \
     ./src/pipeline/pre_processing/segmentation/remove_background.py \
     ./src/pipeline/pre_processing/segmentation/erase_object_using_mask.py \
     ./src/pipeline/pre_processing/segmentation/remove_object_rig.py \
     ./src/pipeline/pre_processing/segmentation/person_segmentation.py \
     ./src/pipeline/pre_processing/segmentation/write_person_masks.py \
     ${CODE_PATH}/pre_processing/segmentation/
COPY ./src/pipeline/pre_processing/segmentation/remove_background_sam2.py ${CODE_PATH}/sam/
COPY ./src/pipeline/pre_processing/video/simple_video_to_images.py \
     ./src/pipeline/pre_processing/video/sharp_video_to_images.py \
     ./src/pipeline/pre_processing/video/adaptive_video_to_images.py \
     ./src/pipeline/pre_processing/video/rotate_portrait_images.py \
     ${CODE_PATH}/pre_processing/video/
COPY ./src/pipeline/pre_processing/autoscale_dataset.py \
     ./src/pipeline/pre_processing/autogroup_images.py \
     ./src/pipeline/pre_processing/auto_matcher.py \
     ./src/pipeline/pre_processing/enhance_depth.py \
     ./src/pipeline/pre_processing/normalize_dataset.py \
     ./src/pipeline/pre_processing/calibrate_rig.py \
     ./src/pipeline/pre_processing/bundle_adjust_model.py \
     #./src/pipeline/pre_processing/merge_sessions.py \
     ./src/pipeline/pre_processing/fuse_depth_points.py \
     ./src/pipeline/pre_processing/normal_priors.py \
     ./src/pipeline/pre_processing/mono_normals.py \
     ./src/pipeline/pre_processing/blur_filter.py \
     ./src/pipeline/pre_processing/gps_priors.py \
     ./src/pipeline/pre_processing/mask_io.py \
     ./src/pipeline/pre_processing/lens_flare_mask.py \
     ./src/pipeline/pre_processing/sky_mask.py \
     ${CODE_PATH}/pre_processing/
COPY ./src/pipeline/post_processing/rotate_splat.py \
     ./src/pipeline/post_processing/mirror_splat.py \
     ./src/pipeline/post_processing/gsplat_pt_to_ply.py \
     ./src/pipeline/post_processing/crop_splat.py \
     ./src/pipeline/post_processing/extract_center_cube.py \
     ./src/pipeline/post_processing/refine_center_object.py \
     ./src/pipeline/post_processing/coordinate_systems.py \
     ./src/pipeline/post_processing/remove_ply_comments.py \
     ./src/pipeline/post_processing/remove_needle_gaussians.py \
     ./src/pipeline/post_processing/clean_point_cloud.py \
     ./src/pipeline/post_processing/extract_video_thumbnail.py \
     ./src/pipeline/post_processing/images_to_video.py \
     ./src/pipeline/post_processing/create_derivative_plys.py \
     ./src/pipeline/post_processing/convert_ply_to_sog.py \
     ./src/pipeline/post_processing/create_collision_mesh.py \
     ./src/pipeline/post_processing/generate_collision.py \
     ./src/pipeline/post_processing/generate_lod.py \
     #./src/pipeline/post_processing/assemble_site.py \
     ./src/pipeline/post_processing/extract_mesh.py \
     ./src/pipeline/post_processing/extract_mesh_gs.py \
     ./src/pipeline/post_processing/mesh_extraction_cameras.py \
     ./src/pipeline/post_processing/mesh_extraction_config.py \
     ./src/pipeline/post_processing/mesh_extraction_density.py \
     ./src/pipeline/post_processing/mesh_extraction_diagnose.py \
     ./src/pipeline/post_processing/mesh_extraction_extract.py \
     ./src/pipeline/post_processing/mesh_extraction_gaussian_model.py \
     ./src/pipeline/post_processing/mesh_extraction_losses.py \
     ./src/pipeline/post_processing/mesh_extraction_refine.py \
     ./src/pipeline/post_processing/mesh_extraction_regularize.py \
     ./src/pipeline/post_processing/mesh_extraction_utils.py \
     ./src/pipeline/post_processing/splat_transform_safe_exit.mjs \
     ${CODE_PATH}/post_processing/
RUN sed -i 's/\r$//' ${CODE_PATH}/check_webp_support.sh ${CODE_PATH}/training/run_generative_refine.sh \
    && chmod +x ${CODE_PATH}/entrypoint.sh ${CODE_PATH}/training/run_gsplat_trainer.sh ${CODE_PATH}/check_webp_support.sh \
       ${CODE_PATH}/training/run_generative_refine.sh

# GENERATIVE_REFINE (training/generative_refine.py) repaints novel views with FLUX.2 [klein]
# 4B Base (Black Forest Labs; weights and its Qwen3 text encoder Apache-2.0, about 16 GB,
# revision pinned in generative_refine_flux.py, downloaded from Hugging Face at run time).
# It needs diffusers' Flux2KleinPipeline (diffusers >= 0.37), which the unpinned diffusers
# install above provides; checked here, on the final NumPy 1.x stack, with the gsplat
# pycolmap path the step runs with. Here rather than next to that install, so a change
# only rebuilds the application layers.
RUN PYTHONPATH=/opt/gsplat_pycolmap:${PYTHONPATH} python -c "import diffusers, transformers; \
from diffusers import Flux2KleinPipeline; \
print('Flux2KleinPipeline OK: diffusers', diffusers.__version__, 'transformers', transformers.__version__)"

# splat-transform calls process.exit() with its WebGPU device still alive, and Dawn
# intermittently segfaults (exit 139) tearing it down after the output is written.
# This wrapper (first on PATH, ahead of npm's /usr/bin link) preloads a hook that
# destroys the device before exit. Every pipeline call uses plain "splat-transform".
RUN ST_CLI="$(npm root -g)/@playcanvas/splat-transform/bin/cli.mjs" \
    && test -f "${ST_CLI}" \
    && rm -f /usr/local/bin/splat-transform \
    && printf '#!/bin/sh\nexec node --import %s %s "$@"\n' \
       "${CODE_PATH}/post_processing/splat_transform_safe_exit.mjs" "${ST_CLI}" \
       > /usr/local/bin/splat-transform \
    && chmod +x /usr/local/bin/splat-transform \
    && splat-transform --version

# Verify installed versions match expected versions
RUN echo "=== VERSION VERIFICATION ===" \
    && echo "Expected versions:" \
    && echo "  Python: ${PYTHON_VERSION}" \
    && echo "  CUDA: ${CUDA_VERSION}" \
    && echo "  PyTorch: ${TORCH_VERSION}" \
    && echo "  TorchVision: ${TORCH_VISION_VERSION}" \
    && echo "  CMake: ${CMAKE_VERSION}" \
    && echo "  Eigen: ${EIGEN_VERSION}" \
    && echo "  Ceres: ${CERES_VERSION}" \
    && echo "  COLMAP: ${COLMAP_VERSION}" \
    && echo "" \
    && echo "Installed versions:" \
    && echo "  Python: $(python --version 2>&1 | cut -d' ' -f2)" \
    && echo "  CUDA: $(nvcc --version 2>/dev/null | grep 'release' | sed 's/.*release \([0-9]\+\.[0-9]\+\).*/\1/' || echo 'Not found')" \
    && echo "  PyTorch: $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'Not found')" \
    && echo "  TorchVision: $(python -c 'import torchvision; print(torchvision.__version__)' 2>/dev/null || echo 'Not found')" \
    && echo "  CMake: $(cmake --version 2>/dev/null | head -1 | cut -d' ' -f3 || echo 'Not found')" \
    && echo "  COLMAP: $(colmap -h 2>/dev/null | head -1 | cut -d' ' -f2 || echo 'Not found')" \
    && echo "  PyColmap (base): $(python -c 'import pycolmap; print(pycolmap.__version__)' 2>/dev/null || echo 'Not found')" \
    && echo "  PyColmap (gsplat): $(PYTHONPATH=/opt/gsplat_pycolmap:$PYTHONPATH python -c 'import pycolmap; print(pycolmap.__version__)' 2>/dev/null || echo 'Not found')" \
    && echo "  NerfStudio: $(python -c 'import nerfstudio; print(getattr(nerfstudio, "__version__", "installed"))' 2>/dev/null || echo 'Not found')" \
    && echo "  GSplat: $(python -c 'import gsplat; print(gsplat.__version__)' 2>/dev/null || echo 'Not found')" \
    && echo "  FasterGS backend: $(python -c 'import FasterGSCudaBackend; print("installed")' 2>/dev/null || echo 'Not found')" \
    && echo "=== END VERSION VERIFICATION ==="
