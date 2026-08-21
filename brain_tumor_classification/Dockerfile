# we use the official tensorflow image
FROM python:3.9-slim

# set environment variables
ENV PYTHONUNBUFFERED=TRUE

# Maintainer information
LABEL maintainer="npagonia@auth.gr"
LABEL version="1.0"
LABEL description="A Python-based service for the prediction of brain tumor type (glioma/meningioma) of an input image series."
LABEL authorization="This Dockerfile is intended to build a container image that will be publicly accessible in the EUCAIM images repository."
# FIXME: update once repo/commit/version are known
# LABEL image.source="https://github.com/username/repo"
# LABEL image.revision="commit-sha"
# LABEL image.version="tag-or-version"

# Set defaults for build arguments
ARG USER_UID=2610
ARG USER_GID=2610

# Create non-root user and group, and prevent login
RUN groupadd -g $USER_GID eucaim && \
    useradd -r -u $USER_GID -g eucaim -d /home/eucaim -m -s /usr/sbin/nologin eucaim

# install required OS packages
# dcm2niix added — required by preprocess.py's DICOM -> NIfTI conversion
# (convert_dicom: true), not present in the original template list.
RUN apt-get update && \
    apt-get install --no-install-recommends -y build-essential gcc g++ git wget ffmpeg libsm6 libxext6 dcm2niix && \
    apt-get clean && rm -rf /var/lib/apt/lists/* && \
    pip3 install --upgrade pip

# define and create working directory
WORKDIR /usr/application

# copy the files inside the working directory (the .dockerignore file
# excludes files not needed in the build context; see .dockerignore)
COPY . .

# install required python packages
#
# hd-bet==2.0.1 officially requires Python >=3.10 (per PyPI metadata), but
# this template is pinned to python:3.9-slim (EUCAIM requirement). The
# core conflict traces to a transitive dependency chain: nnunetv2 ->
# acvl_utils -> blosc2, where SOME acvl_utils releases require
# blosc2>=3.0.0b4, which itself requires Python >=3.10. This is an
# independently documented issue in the nnU-Net ecosystem (see
# MIC-DKFZ/acvl_utils#4, MIC-DKFZ/acvl_utils#2; Spinal Cord Toolbox pins
# acvl_utils==0.2.1 for the same reason).
#
# Verified 2026-08-07, in two passes: an incremental discovery pass (one
# ImportError at a time, in throwaway python:3.9-slim containers) followed
# by a final confirmation pass installing the COMPLETE combined package
# list below in one shot, in a genuinely fresh container, with real
# HD-BET weights mounted at /root/hd-bet_params/release_2.0.0/ (matching
# this Dockerfile's own weight-relocation step below). That final pass
# confirms:
#   `from HD_BET.hd_bet_prediction import get_hdbet_predictor,
#    hdbet_predict` succeeds, AND
#   `get_hdbet_predictor(device=torch.device('cpu'), use_tta=False)`
#    fully initializes a real predictor end-to-end — trainer class
#    discovery, logging module import, checkpoint loading — not just a
#    bare import. Printed "Predictor fully initialized: OK".
#
# The full extra dependency list below beyond hd-bet's own bare-import
# requirements comes from nnU-Net's `recursive_find_python_class` trainer
# discovery mechanism: initializing a predictor eagerly imports every
# .py file under nnunetv2/training/nnUNetTrainer/ just to locate one
# class by name. This transitively imports nnUNetTrainer's logging module
# (needs matplotlib, seaborn), and nnunetv2's own declared package
# requirements (yacs, graphviz, imagecodecs, requests, batchgeneratorsv2)
# — none of which are exercised by a bare import alone, which is why an
# earlier verification pass (import-only, no real predictor
# initialization) under-counted this list. dicom2nifti — also declared by
# nnunetv2 — was tested and confirmed NOT needed for this code path, and
# is deliberately excluded: its optional dependency python-gdcm fails to
# build from source in this environment (unrelated packaging bug in that
# project), and preprocess.py already performs DICOM conversion via
# dcm2niix (installed via apt above), so nnunetv2's own DICOM path is
# never invoked.
#
# Every package below is installed with --no-deps and an exact pinned
# version where one was captured during verification (a small number of
# pure-Python leaf packages with no conflicting requirements of their own
# are left unpinned deliberately, matching what was verified). This is
# deliberate: letting pip freely resolve nnunetv2/acvl_utils/
# batchgenerators would risk re-encountering the blosc2/Python-3.10 wall
# on a future release, and would pull an unpinned, untested torch build
# before requirements.txt's explicit torch==2.3.0 pin runs. torch is
# installed exactly once, via requirements.txt below.
#
# IMPORTANT: if any future work touches this block, do not swap the
# --no-deps + exact-pin approach for a free `pip install nnunetv2` — that
# reopens the Python-version wall this block exists to close. If a version
# bump is genuinely needed, re-verify with an isolated python:3.9-slim
# container test — including mounting real HD-BET weights and calling
# get_hdbet_predictor() to completion, not just a bare import — before
# changing these pins.
RUN pip install --no-cache-dir --ignore-requires-python --no-deps hd-bet==2.0.1 && \
    pip install --no-cache-dir --no-deps "blosc2<2.6.0" && \
    pip install --no-cache-dir --no-deps acvl_utils==0.2.6 && \
    pip install --no-cache-dir --no-deps nnunetv2==2.5.2 && \
    pip install --no-cache-dir --no-deps \
        batchgenerators==0.25.3 \
        connected-components-3d==4.0.0 \
        dynamic_network_architectures==0.4.4 \
        einops==0.8.2 \
        future==1.0.0 \
        linecache2==1.0.0 \
        traceback2==1.4.0 \
        unittest2==1.1.0 \
        threadpoolctl==3.6.0 \
        scikit-learn==1.6.1 \
        pandas==2.3.3 \
        tifffile==2024.8.30 \
        ImageIO==2.37.2 \
        joblib==1.5.3 \
        tqdm==4.70.0 \
        py-cpuinfo \
        ndindex \
        msgpack \
        pytz \
        python-dateutil \
        six \
        tzdata \
        batchgeneratorsv2 \
        matplotlib \
        contourpy \
        cycler \
        fonttools \
        kiwisolver \
        pyparsing \
        seaborn \
        yacs \
        graphviz \
        imagecodecs \
        requests && \
    pip install --no-cache-dir -r src/requirements.txt --verbose

# Relocate HD-BET's pretrained weights from the project folder (where they
# were baked in via the general COPY . . above) to the non-root user's home
# directory, which is where HD-BET actually looks for them at runtime.
# The source folder is removed afterward to avoid keeping a duplicate copy
# inside /usr/application.
RUN mkdir -p /home/eucaim/hd-bet_params/release_2.0.0 && \
    cp -r hdbet_weights/* /home/eucaim/hd-bet_params/release_2.0.0/ && \
    rm -rf hdbet_weights

# Set any necessary executable permissions for non-root user
RUN chown -R eucaim:eucaim /usr/application /home/eucaim/hd-bet_params && \
    chmod 755 /usr/application

ENV HOSTNAME=brain-tumor-service

# Patient input/output — supplied at `docker run` time via -v, never baked in.
# weights/ and reference/ (fixed, non-patient components) remain under
# /usr/application, copied in by COPY . . above.
VOLUME ["/usr/application/input", "/usr/application/output"]

# EXPOSE 8080
USER eucaim

# NOT API IMPLEMENTATION
ENTRYPOINT ["python3", "src/main.py"]

HEALTHCHECK --interval=60s --timeout=10s --retries=3 CMD python src/healthcheck.py || exit 1