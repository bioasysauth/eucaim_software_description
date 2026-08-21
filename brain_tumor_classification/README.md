# Brain Tumor Classification Pipeline

3D ResNet-34 + CBAM model for Glioma vs. Meningioma classification from
multimodal MRI (T1c, T1n, T2f, T2w). Packaged as a Docker image built on
python:3.9-slim per the EUCAIM image repository template.

## Contents baked into the image (fixed, not patient data)

- weights/fold_2_best_model.pth - trained model checkpoint
- reference/BraTS-GLI-01302-000-t1c.nii.gz - BraTS grid reference used for
  rigid registration (geometry only; the reference patient's own pathology
  does not affect the result)
- HD-BET skull-stripping weights, relocated at build time to
  /home/eucaim/hd-bet_params/release_2.0.0/
- src/inference.py, src/preprocess.py, src/model.py, src/main.py,
  src/healthcheck.py, inference_config.yaml

## Not baked in - supplied at run time via mounts

- /usr/application/input - patient MRI data (raw or already-preprocessed)
- /usr/application/output - where results are written

No patient data is ever stored inside the image. The same build works for
any patient, on any machine, by changing the mount paths.

## Building the image

From the project root (the folder containing Dockerfile):

    docker build -t brain-tumor-inference .

The install step resolves a real Python 3.9 / HD-BET 2.0.1 dependency
conflict via pinned package versions. See the comment block above the
relevant RUN instruction in the Dockerfile for the full explanation and
verification notes. Do not change those pins without re-verifying in an
isolated container first (instructions in the same comment block).

## Required run flags

Every run needs:

    --gpus all          (omit for CPU-only; falls back automatically)
    --shm-size=2g        (required - see Known issues below)

Without --shm-size=2g, skull stripping crashes with no error message
and no traceback (exit code 135, SIGBUS). This is a Docker default
shared-memory limit (64MB) being too small for HD-BET's background
export worker, not a bug in the pipeline. 2g has been sufficient in
testing; increase if this recurs on larger inputs.

## Modes

Two independent settings control behavior, both read from environment
variables at container start:

    SKIP_PREPROCESS   true or false (default false)
    PATIENT_MODE      single, batch, or auto (default auto)

SKIP_PREPROCESS decides whether the full preprocessing pipeline (skull
strip, co-register, BraTS-grid registration, mask harmonization) runs
before inference, or whether the input is already preprocessed and
inference runs directly.

PATIENT_MODE decides whether /usr/application/input is treated as one
patient or a folder of per-patient subfolders. auto detects this from
the input folder structure but cannot reliably distinguish a single
patient's raw DICOM folder from a batch of patients - if using
CONVERT_DICOM=true, set PATIENT_MODE explicitly.

### Input folder structure by mode

SKIP_PREPROCESS=false, single patient - input directly contains
modality subfolders:

    input/
      t1c/    (one .nii or .nii.gz file)
      t1/
      flair/
      t2/

SKIP_PREPROCESS=false, batch - input contains one subfolder per patient,
each shaped as above. Subfolder names become the patient IDs used in
output and in batch_summary.json:

    input/
      patientA/
        t1c/
        t1/
        flair/
        t2/
      patientB/
        t1c/
        t1/
        flair/
        t2/

SKIP_PREPROCESS=true, single patient - input contains the four files
directly, named exactly:

    input/
      t1c.nii.gz
      t1n.nii.gz
      t2f.nii.gz
      t2w.nii.gz

SKIP_PREPROCESS=true, batch - one subfolder per patient, each containing
the four flat files as above.

## Example commands

Single patient, full preprocessing:

    docker run --rm --gpus all --shm-size=2g \
      -e SKIP_PREPROCESS=false -e PATIENT_MODE=single \
      -v "D:\path\to\patient:/usr/application/input" \
      -v "D:\path\to\output:/usr/application/output" \
      brain-tumor-inference

Single patient, already preprocessed:

    docker run --rm --gpus all \
      -e SKIP_PREPROCESS=true -e PATIENT_MODE=single \
      -v "D:\path\to\preprocessed_patient:/usr/application/input" \
      -v "D:\path\to\output:/usr/application/output" \
      brain-tumor-inference

Batch, full preprocessing:

    docker run --rm --gpus all --shm-size=2g \
      -e SKIP_PREPROCESS=false -e PATIENT_MODE=batch \
      -v "D:\path\to\patients:/usr/application/input" \
      -v "D:\path\to\output:/usr/application/output" \
      brain-tumor-inference

Batch, already preprocessed:

    docker run --rm --gpus all \
      -e SKIP_PREPROCESS=true -e PATIENT_MODE=batch \
      -v "D:\path\to\patients:/usr/application/input" \
      -v "D:\path\to\output:/usr/application/output" \
      brain-tumor-inference

## Overriding preprocessing settings without rebuilding

The following preprocessing toggles can be overridden per run via -e,
without touching the image. If not set, the value baked into
inference_config.yaml is used.

    CONVERT_DICOM              true/false
    SKULL_STRIP                true/false
    SKULL_STRIP_TTA             true/false
    COREGISTER                  true/false
    HARMONIZE_MASKS              true/false
    WHITESTRIPE                  true/false
    MEAN_HISTOGRAM_MATCHING      true/false

Example, enabling WhiteStripe normalization for one run:

    docker run --rm --gpus all --shm-size=2g \
      -e SKIP_PREPROCESS=false -e PATIENT_MODE=single -e WHITESTRIPE=true \
      -v "D:\path\to\patient:/usr/application/input" \
      -v "D:\path\to\output:/usr/application/output" \
      brain-tumor-inference

model.checkpoint and preprocessing.brats_reference_image are not
overridable this way - they point at paths baked into the image and
changing them without a rebuild would break the run.

WHITESTRIPE and MEAN_HISTOGRAM_MATCHING default to false. Testing found
neither reliably changes classification on the one difficult case
examined so far, and combining SKULL_STRIP_TTA with
MEAN_HISTOGRAM_MATCHING produced a measurable intensity-clipping
artifact (15 to 33 percent of brain voxels pinned to the reference
histogram's ceiling value across repeated runs) tied to the fixed
reference histogram not being calibrated for TTA-preprocessed hospital
data. Recommended before enabling this combination: recompute
brats_reference_histogram.npy from the actual deployment cohort, or
switch to per-patient percentile-based clipping in
mean_histogram_matching().

## Output

Written to whatever host folder is mounted at /usr/application/output:

- result.json - predicted class, confidence, per-class probabilities,
  model path, input file paths (single patient mode)
- preprocessing_manifest.json - only when SKIP_PREPROCESS=false
- nifti_final/ - only when SKIP_PREPROCESS=false; the four preprocessed
  volumes actually used for inference
- In batch mode, the above are written per patient under a subfolder
  named after that patient, plus one batch_summary.json listing status,
  predicted class, and confidence for every patient, or the error
  message for any patient that failed. One patient failing does not
  stop the others.

## Known issues and notes

Registration non-determinism: SimpleITK's registration uses random
sampling (SetMetricSamplingStrategy(RANDOM)). Repeated runs on the same
patient with identical settings can produce different confidence scores
and, on cases near the decision boundary, different predicted classes.
Observed directly on one QTSE-sequence hospital patient across many
repeated runs this session. Do not treat a single run's result as
final for a borderline case.

Docker file sharing on Windows: confirm the drive containing your input
and output paths is enabled under Docker Desktop Settings, Resources,
File Sharing. A drive not shared produces an empty directory inside the
container with no error - PATIENT_MODE=batch will report "Patients
detected: 0" rather than failing loudly.

HEALTHCHECK has limited effect here: this container runs main.py once
and exits (a one-shot batch job, not a long-running service). Docker's
HEALTHCHECK polling is designed for long-running containers, so
src/healthcheck.py may rarely or never actually be invoked before the
container finishes. It performs a fast check (config file present and
parses, model checkpoint exists, reference image exists) rather than
anything that monitors an in-progress run.

CONVERT_DICOM=true is implemented but has not been exercised in testing
this session - only the pre-converted NIfTI path
(nifti_input_dir / nifti_modality_map) has been validated end to end.

## Cleaning up

    docker rmi brain-tumor-inference

Avoid docker system prune on a shared machine without first checking
docker images and docker ps -a - it removes unused images and
containers system-wide, not scoped to this project.

## Building from source (this repository)

This repository contains source code, the Dockerfile, and this README
only. The following are NOT included in the repository and must be
supplied before building - COPY . . in the Dockerfile expects them
physically present in the project folder at build time:

    weights/fold_2_best_model.pth
        Trained model checkpoint. Contact Nikos Pagonis
        (npagonia@auth.gr) to obtain this file.

    reference/BraTS-GLI-01302-000-t1c.nii.gz
        Single BraTS training image, used only as a rigid-registration
        grid reference (geometry only). Obtain from the BraTS 2023
        dataset directly, respecting its data usage agreement, or
        contact Nikos Pagonis (npagonia@auth.gr) for the exact file
        already in use.

    reference/brats_reference_histogram.npy (optional)
        Only required if enabling MEAN_HISTOGRAM_MATCHING. See note in
        inference_config.yaml.

    hdbet_weights/
        HD-BET pretrained skull-stripping weights. Download via:

            pip install hd-bet==2.0.1
            python -c "from HD_BET.checkpoint_download import maybe_download_parameters; maybe_download_parameters()"

        This downloads to ~/hd-bet_params/release_2.0.0/ on whatever
        machine runs the command. Copy the contents of that folder
        (dataset.json, dataset_fingerprint.json, plans.json,
        fold_all/checkpoint_final.pth) into hdbet_weights/ at the
        project root before building.

Expected folder layout before running docker build:

    inference_pipeline/
      Dockerfile
      README.md
      src/
      inference_config.yaml
      weights/
        fold_2_best_model.pth
      reference/
        BraTS-GLI-01302-000-t1c.nii.gz
      hdbet_weights/
        dataset.json
        dataset_fingerprint.json
        plans.json
        fold_all/
          checkpoint_final.pth

Then build normally:

    docker build -t brain-tumor-inference .
