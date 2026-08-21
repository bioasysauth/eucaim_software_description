"""
main.py — Entrypoint for the brain tumor classification container.

Orchestrates preprocess.py and inference.py by importing their functions
directly (not subprocess calls) — the model is loaded once and reused
across all patients in batch mode, and per-patient failures are caught as
real Python exceptions rather than parsed from subprocess exit codes.

Modes:

  Preprocessing mode — controlled by the SKIP_PREPROCESS environment variable:
    SKIP_PREPROCESS=false (default) — run the full preprocessing pipeline
      (skull strip, co-register, BraTS-grid registration, mask harmonization)
      before inference.
    SKIP_PREPROCESS=true — input is already preprocessed; go straight to
      inference.

  Patient mode — controlled by the PATIENT_MODE environment variable:
    PATIENT_MODE=single — INPUT_DIR is treated as exactly one patient.
    PATIENT_MODE=batch  — INPUT_DIR is treated as a folder of per-patient
      subfolders, each processed independently. One patient's failure does
      not stop the others. A batch_summary.json is written listing
      status/result for every patient.
    PATIENT_MODE=auto (default) — best-effort auto-detection from the
      input folder structure. Auto-detection is reliable for the
      NIfTI-subfolder and pre-processed-flat-file cases, but CANNOT
      reliably distinguish a single patient's raw DICOM folder (which
      itself contains several series subfolders) from a batch of patient
      folders — if you are using convert_dicom: true, set PATIENT_MODE
      explicitly rather than relying on auto.

  In all modes, the number of patients detected is printed before any
  processing starts, so you can confirm the tool read your input the way
  you intended before it spends time on GPU work.

Environment variables:
    CONFIG_PATH      Path to inference_config.yaml
                      (default: /usr/application/inference_config.yaml)
    INPUT_DIR        Path to mounted input data
                      (default: /usr/application/input)
    OUTPUT_DIR       Path to mounted output location
                      (default: /usr/application/output)
    SKIP_PREPROCESS  "true" or "false" (default: "false")
    PATIENT_MODE     "single", "batch", or "auto" (default: "auto")
"""

import os
import sys
import json
import shutil
import traceback

import torch

# Ensure src/ is on the import path regardless of working directory
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

import preprocess
import inference


# ── Config / environment ────────────────────────────────────────────────

CONFIG_PATH = os.environ.get('CONFIG_PATH', '/usr/application/inference_config.yaml')
INPUT_DIR   = os.environ.get('INPUT_DIR', '/usr/application/input')
OUTPUT_DIR  = os.environ.get('OUTPUT_DIR', '/usr/application/output')
SKIP_PREPROCESS = os.environ.get('SKIP_PREPROCESS', 'false').strip().lower() == 'true'
PATIENT_MODE = os.environ.get('PATIENT_MODE', 'auto').strip().lower()

if PATIENT_MODE not in ('single', 'batch', 'auto'):
    raise ValueError(f"PATIENT_MODE must be 'single', 'batch', or 'auto' — got '{PATIENT_MODE}'")


def log(patient_id, message):
    """Print with an optional patient-id prefix for traceability in batch runs."""
    if patient_id:
        print(f"[{patient_id}] {message}")
    else:
        print(message)


# ── Runtime overrides for preprocessing toggles ─────────────────────────
#
# inference_config.yaml is baked into the image at build time — editing it
# on the host has no effect on an already-built image. The specific
# booleans below are instead overridable per `docker run` via environment
# variables, without needing a rebuild. Everything else in the config
# (model.checkpoint, preprocessing.brats_reference_image, and other paths
# that only resolve inside the container) stays fixed to what was baked
# in at build time — those are NOT exposed here on purpose, since a bad
# override would point at a path that doesn't exist in the image.
#
# If an environment variable is not set, the value from
# inference_config.yaml is used unchanged (i.e. these are opt-in
# overrides, not required).

_BOOL_OVERRIDE_ENV_VARS = {
    'convert_dicom':           'CONVERT_DICOM',
    'skull_strip':             'SKULL_STRIP',
    'skull_strip_tta':         'SKULL_STRIP_TTA',
    'coregister':              'COREGISTER',
    'harmonize_masks':         'HARMONIZE_MASKS',
    'whitestripe':             'WHITESTRIPE',
    'mean_histogram_matching': 'MEAN_HISTOGRAM_MATCHING',
}


def apply_preprocessing_overrides(config):
    """
    Mutates config['preprocessing'] in place, applying any of the
    environment variables in _BOOL_OVERRIDE_ENV_VARS that are actually
    set. Logs each override that was applied, so it's visible in the run
    log which settings differ from the baked-in default.
    """
    preprocessing = config['preprocessing']
    for config_key, env_var in _BOOL_OVERRIDE_ENV_VARS.items():
        raw = os.environ.get(env_var)
        if raw is None:
            continue  # not set — keep the baked-in config value
        value = raw.strip().lower() == 'true'
        baked_in = preprocessing.get(config_key)
        if value != baked_in:
            print(f"[main] Override: preprocessing.{config_key} "
                  f"{baked_in} -> {value} (from ${env_var})")
        preprocessing[config_key] = value
    return config


# ── Mode detection (used only when PATIENT_MODE=auto) ──────────────────

def looks_like_single_patient(directory, config, skip_preprocess):
    """
    Return True if `directory` directly contains one patient's data
    (rather than a folder of per-patient subfolders).

    NOTE: this only recognises the NIfTI-subfolder structure
    (nifti_modality_map) and the flat pre-processed-file structure.
    It does NOT recognise a raw DICOM series folder as "single patient" —
    convert_dicom: true deployments should set PATIENT_MODE explicitly
    rather than relying on auto-detection, since a DICOM patient folder
    (containing several series subfolders) is structurally
    indistinguishable from a batch folder (containing several patient
    subfolders) without inspecting DICOM headers.
    """
    if skip_preprocess:
        required = ['t1c.nii.gz', 't1n.nii.gz', 't2f.nii.gz', 't2w.nii.gz']
        return all(os.path.exists(os.path.join(directory, f)) for f in required)
    elif not config['preprocessing'].get('convert_dicom', False):
        nifti_modality_map = config['input'].get('nifti_modality_map', {})
        if not nifti_modality_map:
            return False
        return all(
            os.path.isdir(os.path.join(directory, subfolder))
            for subfolder in nifti_modality_map.values()
        )
    else:
        # convert_dicom: true — auto-detection is not reliable here.
        return None  # signals "unknown" to the caller


def resolve_patient_mode(config):
    """
    Decide single vs batch based on PATIENT_MODE, falling back to
    auto-detection only when PATIENT_MODE=auto. Raises with a clear
    message if auto-detection cannot determine the answer (DICOM case).
    """
    if PATIENT_MODE in ('single', 'batch'):
        return PATIENT_MODE

    detected = looks_like_single_patient(INPUT_DIR, config, SKIP_PREPROCESS)
    if detected is None:
        raise RuntimeError(
            "Cannot auto-detect single vs batch mode for raw DICOM input "
            "(convert_dicom: true). Set the PATIENT_MODE environment "
            "variable explicitly to 'single' or 'batch'."
        )
    return 'single' if detected else 'batch'


def list_patient_subfolders(directory):
    return sorted([
        d for d in os.listdir(directory)
        if os.path.isdir(os.path.join(directory, d))
    ])


# ── Preprocessing orchestration (calls preprocess.py's functions directly) ─

def run_preprocessing_for_patient(nifti_input_dir, patient_output_dir, config, device):
    """
    Replicates preprocess.py's main() step sequence for one patient,
    calling its functions directly rather than duplicating their logic.
    Returns the dict of final {modality: path} NIfTI paths, same as
    preprocess.py's main() returns.
    """
    preprocessing = config['preprocessing']

    temp_base       = os.path.join(patient_output_dir, '_tmp')
    nifti_raw_dir   = os.path.join(temp_base, 'nifti_raw')
    nifti_bet_dir   = os.path.join(temp_base, 'nifti_bet')
    nifti_reg_dir   = os.path.join(temp_base, 'nifti_registered')
    nifti_brats_dir = os.path.join(temp_base, 'nifti_brats')
    nifti_mask_dir  = os.path.join(temp_base, 'nifti_masked')
    nifti_ws_dir    = os.path.join(temp_base, 'nifti_whitestripe')
    nifti_match_dir = os.path.join(temp_base, 'nifti_matched')
    nifti_final_dir = os.path.join(patient_output_dir, 'nifti_final')

    os.makedirs(temp_base, exist_ok=True)
    os.makedirs(nifti_final_dir, exist_ok=True)

    nifti_modality_map = config['input'].get('nifti_modality_map', {})
    nifti_paths = preprocess.load_nifti_inputs(nifti_input_dir, nifti_modality_map, nifti_raw_dir)

    if preprocessing['skull_strip']:
        bet_paths = {}
        for modality, path in nifti_paths.items():
            bet_paths[modality] = preprocess.skull_strip(
                path, nifti_bet_dir, modality, device,
                use_tta=preprocessing.get('skull_strip_tta', False)
            )
        nifti_paths = bet_paths

    if preprocessing['coregister']:
        nifti_paths = preprocess.coregister_to_t1c(nifti_paths, nifti_reg_dir)

    brats_ref_image = preprocessing.get('brats_reference_image', '')
    nifti_paths = preprocess.register_to_brats(nifti_paths, brats_ref_image, nifti_brats_dir)

    if preprocessing.get('harmonize_masks', True):
        nifti_paths = preprocess.harmonize_brain_masks(nifti_paths, nifti_mask_dir)

    if preprocessing.get('whitestripe', False):
        nifti_paths = preprocess.whitestripe_normalize(nifti_paths, nifti_ws_dir)

    if preprocessing.get('mean_histogram_matching', False):
        ref_hist_path = preprocessing.get('brats_reference_histogram', '')
        if not ref_hist_path or not os.path.exists(ref_hist_path):
            raise FileNotFoundError(
                f"BraTS reference histogram not found: {ref_hist_path}"
            )
        nifti_paths = preprocess.mean_histogram_matching(nifti_paths, ref_hist_path, nifti_match_dir)

    final_paths = {}
    for modality, path in nifti_paths.items():
        dest = os.path.join(nifti_final_dir, f'{modality}.nii.gz')
        shutil.copy2(path, dest)
        final_paths[modality] = dest

    manifest = {
        'status': 'preprocessing_complete',
        'final_niftis': {m: os.path.abspath(p) for m, p in final_paths.items()},
        'ready_for_inference': True
    }
    with open(os.path.join(patient_output_dir, 'preprocessing_manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)

    return final_paths


# ── Per-patient processing ──────────────────────────────────────────────

def process_one_patient(patient_input_dir, patient_output_dir, config, model, device,
                         skip_preprocess, patient_id=None):
    """
    Run (optionally) preprocessing then inference for one patient.
    Returns the result dict (same shape as inference.run_inference's output,
    plus model_path/input_files). Raises on failure — caller decides whether
    to catch (batch mode) or let it propagate (single-patient mode).
    """
    os.makedirs(patient_output_dir, exist_ok=True)

    if skip_preprocess:
        log(patient_id, "Using pre-processed input directly")
        nifti_paths = {
            't1c': os.path.join(patient_input_dir, 't1c.nii.gz'),
            't1n': os.path.join(patient_input_dir, 't1n.nii.gz'),
            't2f': os.path.join(patient_input_dir, 't2f.nii.gz'),
            't2w': os.path.join(patient_input_dir, 't2w.nii.gz'),
        }
        for modality, path in nifti_paths.items():
            if not os.path.exists(path):
                raise FileNotFoundError(f"Expected file not found: {path}")
    else:
        log(patient_id, "Running preprocessing pipeline...")
        nifti_paths = run_preprocessing_for_patient(
            patient_input_dir, patient_output_dir, config, device
        )

    log(patient_id, "Running inference...")
    volume_tensor = inference.preprocess_patient(
        t1c_path=nifti_paths['t1c'],
        t1n_path=nifti_paths['t1n'],
        t2f_path=nifti_paths['t2f'],
        t2w_path=nifti_paths['t2w'],
    )
    result = inference.run_inference(model, volume_tensor, device)
    result['model_path'] = os.path.abspath(config['model']['checkpoint'])
    result['input_files'] = {m: os.path.abspath(p) for m, p in nifti_paths.items()}

    result_path = os.path.join(patient_output_dir, 'result.json')
    with open(result_path, 'w') as f:
        json.dump(result, f, indent=2)

    log(patient_id, f"Predicted: {result['predicted_class']} ({result['confidence']*100:.1f}%)")
    return result


# ── Main ─────────────────────────────────────────────────────────────────

def main():
    print(f"[main] Config: {CONFIG_PATH}")
    print(f"[main] Input:  {INPUT_DIR}")
    print(f"[main] Output: {OUTPUT_DIR}")
    print(f"[main] SKIP_PREPROCESS: {SKIP_PREPROCESS}")
    print(f"[main] PATIENT_MODE: {PATIENT_MODE}")

    config = preprocess.load_config(CONFIG_PATH)
    config = apply_preprocessing_overrides(config)

    device_setting = config['model'].get('device', 'auto')
    device = torch.device('cuda' if (device_setting == 'auto' and torch.cuda.is_available())
                           else (device_setting if device_setting != 'auto' else 'cpu'))
    print(f"[main] Device: {device}")

    mode = resolve_patient_mode(config)

    if mode == 'single':
        print("[main] Patients detected: 1 (single-patient mode)")
    else:
        patient_ids = list_patient_subfolders(INPUT_DIR)
        print(f"[main] Patients detected: {len(patient_ids)} (batch mode)")
        if patient_ids:
            preview = ', '.join(patient_ids[:5])
            more = f", ... (+{len(patient_ids) - 5} more)" if len(patient_ids) > 5 else ""
            print(f"[main]   {preview}{more}")

    print("[main] Loading model...")
    model = inference.load_model(config['model']['checkpoint'], device)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if mode == 'single':
        process_one_patient(INPUT_DIR, OUTPUT_DIR, config, model, device, SKIP_PREPROCESS)
    else:
        patient_ids = list_patient_subfolders(INPUT_DIR)
        if not patient_ids:
            raise RuntimeError(
                f"PATIENT_MODE=batch but no subfolders found in {INPUT_DIR}."
            )

        summary = []
        for patient_id in patient_ids:
            patient_input_dir  = os.path.join(INPUT_DIR, patient_id)
            patient_output_dir = os.path.join(OUTPUT_DIR, patient_id)
            try:
                result = process_one_patient(
                    patient_input_dir, patient_output_dir, config, model, device,
                    SKIP_PREPROCESS, patient_id=patient_id
                )
                summary.append({
                    'patient_id': patient_id,
                    'status': 'success',
                    'predicted_class': result['predicted_class'],
                    'confidence': result['confidence'],
                })
            except Exception as e:
                log(patient_id, f"FAILED: {e}")
                traceback.print_exc()
                summary.append({
                    'patient_id': patient_id,
                    'status': 'failed',
                    'error': str(e),
                })

        summary_path = os.path.join(OUTPUT_DIR, 'batch_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

        n_success = sum(1 for s in summary if s['status'] == 'success')
        n_failed  = len(summary) - n_success
        print(f"\n[main] Batch complete: {n_success} succeeded, {n_failed} failed")
        print(f"[main] Summary: {summary_path}")


if __name__ == '__main__':
    main()