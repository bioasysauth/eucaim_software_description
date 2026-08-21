"""
preprocess.py — Hospital DICOM/NIfTI preprocessing pipeline for brain tumor inference.

Converts raw hospital DICOM data (or pre-converted NIfTIs) into BraTS-compatible
NIfTI format ready for inference.py. All steps are configurable via inference_config.yaml.

Pipeline (each step can be toggled in config):
    1. Auto-detect modalities from DICOM series descriptions
    2. DICOM -> NIfTI conversion (dcm2niix)
       OR: read pre-converted NIfTIs from nifti_input_dir (when convert_dicom: false)
    3. Skull stripping (HD-BET, GPU-accelerated)
    4. Co-registration — register T1n, T2f, T2w to T1c space (SimpleITK)
    5. Register to BraTS reference GRID  <-- replaces old resample-1mm + MNI152 steps
       Resamples every modality onto an actual BraTS image so the output inherits
       BraTS geometry EXACTLY: 240x240x155, 1mm isotropic, LPS orientation —
       identical to the training data, so inference.py's resize/normalize match.
    5b. Harmonize brain masks to T1c — apply T1c mask to all modalities (matches BraTS)
    5c. WhiteStripe normalization (self-contained)
    5d. Mean histogram matching to BraTS training set reference

Output:
    One NIfTI file per modality in output_dir/nifti_final/, named:
    t1c.nii.gz, t1n.nii.gz, t2f.nii.gz, t2w.nii.gz — ready for inference.py.

Usage:
    # From DICOM input:
    python preprocess.py --config inference_config.yaml \
                         --dicom_dir /path/to/dicoms \
                         --output_dir /path/to/output

    # From pre-converted NIfTI input:
    python preprocess.py --config inference_config.yaml \
                         --output_dir /path/to/output
    (set convert_dicom: false and nifti_input_dir in inference_config.yaml)
"""

import os
import sys
import yaml
import json
import shutil
import argparse
import subprocess
import tempfile
import torch
import numpy as np
import nibabel as nib
import SimpleITK as sitk


# Config loading

def load_config(config_path):
    """Load inference_config.yaml into a Python dict."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


# Step 1: Auto-detect modalities from DICOM headers

def detect_modalities(dicom_dir, modality_map):
    """
    Scan all DICOM series in dicom_dir and match them to modalities
    using substring matching against modality_map descriptions.
    """
    try:
        import pydicom
    except ImportError:
        raise ImportError("pydicom required for modality detection. Run: pip install pydicom")

    print("\n[Step 1] Auto-detecting modalities from DICOM headers...")

    series_dirs = []
    entries = os.listdir(dicom_dir)
    subdirs = [e for e in entries if os.path.isdir(os.path.join(dicom_dir, e))]

    if subdirs:
        for subdir in sorted(subdirs):
            series_dirs.append(os.path.join(dicom_dir, subdir))
    else:
        series_dirs.append(dicom_dir)

    series_descriptions = {}
    for series_path in series_dirs:
        dcm_dir = series_path
        inner = os.listdir(series_path)
        inner_dirs = [i for i in inner if os.path.isdir(os.path.join(series_path, i))]
        if inner_dirs:
            dcm_dir = os.path.join(series_path, inner_dirs[0])

        dcm_files = [
            f for f in os.listdir(dcm_dir)
            if f.endswith('.dcm') or f.endswith('.DCM') or '.' not in f
        ]
        if not dcm_files:
            continue

        try:
            dcm = pydicom.dcmread(
                os.path.join(dcm_dir, dcm_files[0]),
                stop_before_pixels=True
            )
            desc = str(getattr(dcm, 'SeriesDescription', '')).lower()
            series_descriptions[series_path] = desc
            print(f"  {os.path.basename(series_path)}: {desc}")
        except Exception as e:
            print(f"  WARNING: Could not read {series_path}: {e}")

    sorted_modalities = sorted(
        modality_map.items(),
        key=lambda x: len(x[1]),
        reverse=True
    )

    matched = {}
    used_series = set()

    for modality, description_substring in sorted_modalities:
        substring_lower = description_substring.lower()
        for series_path, desc in series_descriptions.items():
            if series_path in used_series:
                continue
            if substring_lower in desc:
                matched[modality] = series_path
                used_series.add(series_path)
                print(f"  Matched '{modality}' -> {os.path.basename(series_path)} ({desc})")
                break

    required = ['t1c', 't1n', 't2f', 't2w']
    missing = [m for m in required if m not in matched]
    if missing:
        raise ValueError(
            f"Could not match modalities: {missing}\n"
            f"Check modality_map in inference_config.yaml.\n"
            f"Available series descriptions: {list(series_descriptions.values())}"
        )

    print(f"  All 4 modalities detected successfully.")
    return matched


# Step 2a: DICOM -> NIfTI conversion

def convert_dicom_to_nifti(series_path, output_dir, modality_name):
    """Convert one DICOM series to NIfTI using dcm2niix."""
    dcm_dir = series_path
    inner = os.listdir(series_path)
    inner_dirs = [i for i in inner if os.path.isdir(os.path.join(series_path, i))]
    if inner_dirs:
        dcm_dir = os.path.join(series_path, inner_dirs[0])

    os.makedirs(output_dir, exist_ok=True)

    cmd = [
        'dcm2niix',
        '-o', output_dir,
        '-f', modality_name,
        '-z', 'y',
        '-w', '1',
        dcm_dir
    ]

    print(f"  Converting {modality_name}...")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(f"dcm2niix failed for {modality_name}:\n{result.stderr}")

    output_file = os.path.join(output_dir, f'{modality_name}.nii.gz')
    if not os.path.exists(output_file):
        candidates = [
            f for f in os.listdir(output_dir)
            if f.startswith(modality_name) and f.endswith('.nii.gz')
        ]
        if not candidates:
            raise RuntimeError(
                f"dcm2niix ran but output file not found for {modality_name}.\n"
                f"Files in output_dir: {os.listdir(output_dir)}"
            )
        src = os.path.join(output_dir, candidates[0])
        os.rename(src, output_file)
        print(f"  Renamed {candidates[0]} -> {modality_name}.nii.gz")

    print(f"  Saved: {output_file}")
    return output_file


# Step 2b: Load pre-converted NIfTIs

def load_nifti_inputs(nifti_input_dir, nifti_modality_map, output_dir):
    """
    Load pre-converted NIfTI files from named subfolders.
    Each subfolder must contain exactly one .nii.gz file.
    """
    print("\n[Step 2] Loading pre-converted NIfTIs from subfolders...")
    os.makedirs(output_dir, exist_ok=True)

    nifti_paths = {}
    required = ['t1c', 't1n', 't2f', 't2w']

    for modality in required:
        if modality not in nifti_modality_map:
            raise ValueError(
                f"Modality '{modality}' not found in nifti_modality_map.\n"
                f"Check inference_config.yaml under input.nifti_modality_map."
            )

        subfolder_name = nifti_modality_map[modality]
        subfolder_path = os.path.join(nifti_input_dir, subfolder_name)

        if not os.path.exists(subfolder_path):
            raise FileNotFoundError(
                f"Subfolder not found: {subfolder_path}\n"
                f"Check nifti_input_dir and nifti_modality_map in inference_config.yaml."
            )

        nii_files = [
            f for f in os.listdir(subfolder_path)
            if f.endswith('.nii.gz') or f.endswith('.nii')
        ]

        if not nii_files:
            raise FileNotFoundError(f"No NIfTI file found in {subfolder_path}")
        if len(nii_files) > 1:
            print(f"  WARNING: Multiple NIfTI files in {subfolder_path} — using first: {nii_files[0]}")

        src_path = os.path.join(subfolder_path, nii_files[0])
        dest_path = os.path.join(output_dir, f'{modality}.nii.gz')
        shutil.copy2(src_path, dest_path)

        nifti_paths[modality] = dest_path
        print(f"  Loaded '{modality}' <- {subfolder_name}/{nii_files[0]}")
        print(f"  Copied to: {dest_path}")

    print(f"  All 4 modalities loaded successfully.")
    return nifti_paths


# Step 3: Skull stripping (HD-BET v2.0.1 API)

def skull_strip(nifti_path, output_dir, modality_name, device='cuda', use_tta=False):
    """
    Remove non-brain tissue using HD-BET (v2.0.1 API).
    Package must be installed as HD_BET (uppercase folder name).

    use_tta: test-time augmentation. More robust but slower, and — per
    local testing — can shift the reconstructed intensity scale enough to
    interact badly with fixed-range histogram matching (observed: ~15% of
    brain voxels clipped to the reference ceiling on one QTSE patient when
    use_tta=True was combined with mean_histogram_matching). Off by
    default; see project notes before enabling at scale.
    """
    from HD_BET.hd_bet_prediction import get_hdbet_predictor, hdbet_predict

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f'{modality_name}_bet.nii.gz')

    print(f"  Skull stripping {modality_name} (HD-BET, device={device}, use_tta={use_tta})...")

    torch_device = torch.device(device)

    predictor = get_hdbet_predictor(
        device=torch_device,
        use_tta=use_tta
    )

    hdbet_predict(
        input_file_or_folder=nifti_path,
        output_file_or_folder=output_path,
        predictor=predictor,
        keep_brain_mask=False,
        compute_brain_extracted_image=True
    )

    if not os.path.exists(output_path):
        raise RuntimeError(f"HD-BET output not found: {output_path}")

    print(f"  Skull-stripped: {output_path}")
    return output_path


# Step 4: Co-registration to T1c space

def coregister_to_t1c(nifti_paths, output_dir):
    """
    Register T1n, T2f, T2w to T1c space using SimpleITK rigid registration.
    T1c is the fixed (reference) image — matches BraTS convention.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n[Step 4] Co-registering modalities to T1c space...")

    t1c_path = nifti_paths['t1c']
    fixed_image = sitk.ReadImage(t1c_path, sitk.sitkFloat32)
    print(f"  Fixed image (reference): t1c")

    registered_paths = {'t1c': t1c_path}

    for modality in ['t1n', 't2f', 't2w']:
        moving_path = nifti_paths[modality]
        print(f"  Registering {modality} -> t1c space...")

        moving_image = sitk.ReadImage(moving_path, sitk.sitkFloat32)

        registration = sitk.ImageRegistrationMethod()
        registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
        registration.SetMetricSamplingStrategy(registration.RANDOM)
        registration.SetMetricSamplingPercentage(0.01)
        registration.SetInterpolator(sitk.sitkLinear)
        registration.SetOptimizerAsGradientDescent(
            learningRate=1.0,
            numberOfIterations=100,
            convergenceMinimumValue=1e-6,
            convergenceWindowSize=10
        )
        registration.SetOptimizerScalesFromPhysicalShift()

        initial_transform = sitk.CenteredTransformInitializer(
            fixed_image,
            moving_image,
            sitk.Euler3DTransform(),
            sitk.CenteredTransformInitializerFilter.GEOMETRY
        )
        registration.SetInitialTransform(initial_transform, inPlace=False)
        registration.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2, 1])
        registration.SetSmoothingSigmasPerLevel(smoothingSigmas=[2, 1, 0])
        registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

        final_transform = registration.Execute(fixed_image, moving_image)

        registered = sitk.Resample(
            moving_image,
            fixed_image,
            final_transform,
            sitk.sitkLinear,
            0.0,
            moving_image.GetPixelID()
        )

        output_path = os.path.join(output_dir, f'{modality}_registered.nii.gz')
        sitk.WriteImage(registered, output_path)
        registered_paths[modality] = output_path
        print(f"  Registered: {output_path}")

    return registered_paths


# Step 5: Register to the BraTS reference GRID

def register_to_brats(nifti_paths, brats_reference_image, output_dir):
    """
    Spatially normalise into BraTS space AND resample every modality onto the
    EXACT BraTS grid (size, spacing, direction, origin) taken from a real BraTS
    training image. This is THE step that makes the final NIfTIs geometrically
    identical to the training data: 240x240x155, 1mm isotropic, LPS orientation.

    Why this replaces resample-to-1mm + MNI152:
      - resample_to_1mm kept each image's own direction/origin, so it never
        converged onto the BraTS grid (left output in HD-BET's RAS, odd sizes).
      - MNI152 targeted the wrong template (BraTS is SRI24 space, ~240x240x155),
        producing 182x218x182 — still a mismatch.
    Resampling onto a BraTS image as the fixed reference fixes shape AND
    orientation in one operation, because sitk.Resample inherits the fixed
    image's full geometry.

    Strategy:
      - Compute a rigid T1c -> BraTS transform (Mattes mutual information).
      - Apply that single transform to every modality (already co-registered to
        T1c) and resample each onto the BraTS reference grid.

    Args:
        nifti_paths:           Dict of {modality: path} (co-registered to T1c)
        brats_reference_image: Path to a BraTS training t1c .nii.gz (the grid donor)
        output_dir:            Where to save BraTS-grid NIfTIs

    Returns:
        Dict of {modality: path} — all on the BraTS grid.
    """
    if not os.path.exists(brats_reference_image):
        raise FileNotFoundError(
            f"BraTS reference image not found: {brats_reference_image}\n"
            f"Set preprocessing.brats_reference_image in inference_config.yaml to a "
            f"BraTS training t1c .nii.gz (e.g. a BraTS-GLI-XXXXX-000-t1c.nii.gz)."
        )

    os.makedirs(output_dir, exist_ok=True)
    print(f"\n[Step 5] Registering to BraTS reference grid...")
    print(f"  Reference: {brats_reference_image}")

    fixed_image = sitk.ReadImage(brats_reference_image, sitk.sitkFloat32)
    print(f"  BraTS grid: size={fixed_image.GetSize()} "
          f"spacing={tuple(round(s, 2) for s in fixed_image.GetSpacing())}")

    # Compute T1c -> BraTS transform
    print(f"  Computing T1c -> BraTS transform...")
    moving_t1c = sitk.ReadImage(nifti_paths['t1c'], sitk.sitkFloat32)

    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    registration.SetMetricSamplingStrategy(registration.RANDOM)
    registration.SetMetricSamplingPercentage(0.01)
    registration.SetInterpolator(sitk.sitkLinear)
    registration.SetOptimizerAsGradientDescent(
        learningRate=1.0,
        numberOfIterations=200,
        convergenceMinimumValue=1e-6,
        convergenceWindowSize=10
    )
    registration.SetOptimizerScalesFromPhysicalShift()

    initial_transform = sitk.CenteredTransformInitializer(
        fixed_image,
        moving_t1c,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY
    )
    registration.SetInitialTransform(initial_transform, inPlace=False)
    registration.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2, 1])
    registration.SetSmoothingSigmasPerLevel(smoothingSigmas=[2, 1, 0])
    registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    brats_transform = registration.Execute(fixed_image, moving_t1c)
    print(f"  Transform computed. Resampling all modalities onto BraTS grid...")

    registered_paths = {}
    for modality, path in nifti_paths.items():
        moving = sitk.ReadImage(path, sitk.sitkFloat32)
        # fixed_image as the reference -> output inherits BraTS size/spacing/direction/origin
        registered = sitk.Resample(
            moving,
            fixed_image,
            brats_transform,
            sitk.sitkLinear,
            0.0,
            moving.GetPixelID()
        )
        output_path = os.path.join(output_dir, f'{modality}_brats.nii.gz')
        sitk.WriteImage(registered, output_path)
        registered_paths[modality] = output_path
        print(f"  {modality}: -> size {registered.GetSize()} on BraTS grid -> {output_path}")

    return registered_paths


# Step 5b: Harmonize brain masks to T1c

def harmonize_brain_masks(nifti_paths, output_dir):
    """
    Apply T1c brain mask to all other modalities.

    BraTS training data uses a single common brain mask across all 4
    modalities — all channels have identical nonzero voxel regions.
    Hospital data skull-stripped independently produces different masks
    per modality, which confuses the model because it has never seen
    mismatched spatial coverage during training. This forces all modalities
    to share the T1c brain mask, matching BraTS format exactly.

    Note: run AFTER register_to_brats so all modalities share the BraTS grid.
    A small epsilon threshold is used because linear resampling can leave tiny
    nonzero halos at the brain edge.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n[Step 5b] Harmonizing brain masks to T1c space...")

    t1c_img  = nib.load(nifti_paths['t1c'])
    t1c_data = t1c_img.get_fdata().astype(np.float32)
    eps      = 1e-5
    t1c_mask = t1c_data > eps
    print(f"  T1c brain voxels: {int(t1c_mask.sum())}")

    harmonized_paths = {}

    for modality, path in nifti_paths.items():
        img  = nib.load(path)
        data = img.get_fdata().astype(np.float32)

        before = np.count_nonzero(data)
        data[~t1c_mask] = 0.0
        after = np.count_nonzero(data)
        print(f"  {modality}: {before} -> {after} nonzero voxels "
              f"(removed {before - after})")

        harmonized_img = nib.Nifti1Image(data, img.affine, img.header)
        output_path = os.path.join(output_dir, f'{modality}_masked.nii.gz')
        nib.save(harmonized_img, output_path)
        harmonized_paths[modality] = output_path

    print(f"  All modalities now share T1c brain mask.")
    return harmonized_paths


# Step 5c: WhiteStripe Normalization (self-contained)

def whitestripe_normalize(nifti_paths, output_dir):
    """
    WhiteStripe intensity normalization — self-contained implementation.

    Algorithm:
        1. Find the white matter peak in the brain intensity histogram
           T1: WM is bright — peak in upper portion of intensity range
           T2: WM is dark  — peak in lower portion of intensity range
        2. Extract a stripe of voxels around that peak (width = 5% of range)
        3. Normalize: (image - stripe_mean) / stripe_std
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n[Step 5c] WhiteStripe normalization (self-contained)...")

    t1_modalities = ['t1c', 't1n']
    normalized_paths = {}

    for modality, path in nifti_paths.items():
        print(f"  WhiteStripe normalizing {modality}...")

        try:
            img  = nib.load(path)
            data = img.get_fdata().astype(np.float32)

            brain_mask   = data > 0
            brain_voxels = data[brain_mask]

            if len(brain_voxels) == 0:
                print(f"  WARNING: No brain voxels found for {modality} — skipping.")
                normalized_paths[modality] = path
                continue

            n_bins = 1000
            hist, bin_edges = np.histogram(brain_voxels, bins=n_bins)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

            if modality in t1_modalities:
                search_start = int(n_bins * 0.4)
                hist_search  = hist[search_start:]
                wm_peak_idx  = search_start + np.argmax(hist_search)
            else:
                search_end  = int(n_bins * 0.4)
                hist_search = hist[:search_end]
                wm_peak_idx = np.argmax(hist_search)

            wm_peak_intensity = bin_centers[wm_peak_idx]
            intensity_range   = brain_voxels.max() - brain_voxels.min()
            width = 0.05 * intensity_range

            stripe_mask   = (
                (brain_voxels >= wm_peak_intensity - width) &
                (brain_voxels <= wm_peak_intensity + width)
            )
            stripe_voxels = brain_voxels[stripe_mask]

            if len(stripe_voxels) < 100:
                width *= 3
                stripe_mask   = (
                    (brain_voxels >= wm_peak_intensity - width) &
                    (brain_voxels <= wm_peak_intensity + width)
                )
                stripe_voxels = brain_voxels[stripe_mask]

            stripe_mean = stripe_voxels.mean()
            stripe_std  = stripe_voxels.std()

            if stripe_std < 1e-6:
                print(f"  WARNING: stripe std too small for {modality} — skipping.")
                normalized_paths[modality] = path
                continue

            normalized_data = np.zeros_like(data)
            normalized_data[brain_mask] = (data[brain_mask] - stripe_mean) / stripe_std

            normalized_img = nib.Nifti1Image(normalized_data, img.affine, img.header)
            output_path = os.path.join(output_dir, f'{modality}_ws.nii.gz')
            nib.save(normalized_img, output_path)
            normalized_paths[modality] = output_path
            print(f"  Normalized: {modality} | WM peak: {wm_peak_intensity:.1f} | "
                  f"stripe mean: {stripe_mean:.1f} | stripe std: {stripe_std:.1f}")

        except Exception as e:
            print(f"  WARNING: WhiteStripe failed for {modality}: {e}")
            print(f"  Falling back to original file.")
            normalized_paths[modality] = path

    return normalized_paths


# Step 5d: Mean Histogram Matching to BraTS Reference

def mean_histogram_matching(nifti_paths, reference_histogram_path, output_dir):
    """
    Match intensity histogram of each modality to the mean BraTS training
    histogram (computed once by compute_brats_reference.py).
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n[Step 5d] Mean histogram matching to BraTS training reference...")
    print(f"  Reference: {reference_histogram_path}")

    reference = np.load(reference_histogram_path, allow_pickle=True).item()

    matched_paths = {}

    for modality, path in nifti_paths.items():
        print(f"  Matching {modality}...")

        try:
            img  = nib.load(path)
            data = img.get_fdata().astype(np.float32)

            if modality not in reference:
                print(f"  WARNING: No reference histogram for {modality} — skipping.")
                matched_paths[modality] = path
                continue

            ref             = reference[modality]
            ref_bin_centers = ref['bin_centers']
            ref_mean_hist   = ref['mean_hist']
            vmin = float(ref['vmin'])
            vmax = float(ref['vmax'])

            ref_cdf = np.cumsum(ref_mean_hist)
            ref_cdf = ref_cdf / ref_cdf[-1]

            brain_mask   = data > 0
            brain_voxels = data[brain_mask].flatten()
            brain_voxels = np.clip(brain_voxels, vmin, vmax)

            n_bins = len(ref_bin_centers)
            src_hist, src_edges = np.histogram(
                brain_voxels, bins=n_bins, range=(vmin, vmax), density=True
            )
            src_bin_centers = (src_edges[:-1] + src_edges[1:]) / 2

            src_cdf = np.cumsum(src_hist)
            src_cdf = src_cdf / src_cdf[-1]

            matched_voxels = np.interp(
                np.interp(brain_voxels, src_bin_centers, src_cdf),
                ref_cdf,
                ref_bin_centers
            )

            matched_data = np.zeros_like(data)
            matched_data[brain_mask] = matched_voxels

            matched_img = nib.Nifti1Image(matched_data, img.affine, img.header)
            output_path = os.path.join(output_dir, f'{modality}_matched.nii.gz')
            nib.save(matched_img, output_path)
            matched_paths[modality] = output_path
            print(f"  Matched: {modality} -> {output_path}")

        except Exception as e:
            print(f"  WARNING: Histogram matching failed for {modality}: {e}")
            print(f"  Falling back to original file.")
            matched_paths[modality] = path

    return matched_paths


# Main

def parse_args():
    parser = argparse.ArgumentParser(
        description='Preprocess hospital DICOM/NIfTI data for brain tumor inference'
    )
    parser.add_argument('--config', required=True,
                        help='Path to inference_config.yaml')
    parser.add_argument('--dicom_dir', default=None,
                        help='Override config: path to input DICOM folder')
    parser.add_argument('--nifti_input_dir', default=None,
                        help='Override config: path to pre-converted NIfTI input folder')
    parser.add_argument('--output_dir', default=None,
                        help='Override config: path to output folder')
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)

    dicom_dir     = args.dicom_dir  or config['input'].get('dicom_dir', '')
    output_dir    = args.output_dir or config['input']['output_dir']
    modality_map  = config['input'].get('modality_map', {})
    preprocessing = config['preprocessing']
    device        = config['model'].get('device', 'auto')

    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n[Preprocess] Device: {device}")
    print(f"[Preprocess] Output: {output_dir}")

    temp_base        = os.path.join(tempfile.gettempdir(), 'brain_tumor_inference')
    nifti_raw_dir    = os.path.join(temp_base, 'nifti_raw')
    nifti_bet_dir    = os.path.join(temp_base, 'nifti_bet')
    nifti_reg_dir    = os.path.join(temp_base, 'nifti_registered')
    nifti_brats_dir  = os.path.join(temp_base, 'nifti_brats')
    nifti_mask_dir   = os.path.join(temp_base, 'nifti_masked')
    nifti_ws_dir     = os.path.join(temp_base, 'nifti_whitestripe')
    nifti_match_dir  = os.path.join(temp_base, 'nifti_matched')
    nifti_final_dir  = os.path.join(output_dir, 'nifti_final')

    os.makedirs(temp_base, exist_ok=True)
    os.makedirs(nifti_final_dir, exist_ok=True)
    print(f"[Preprocess] Temp dir: {temp_base}")

    # Step 1 & 2: Get NIfTIs
    nifti_paths = {}

    if preprocessing['convert_dicom']:
        if not dicom_dir:
            raise ValueError("convert_dicom is true but no dicom_dir provided.")
        print(f"[Preprocess] Input (DICOM): {dicom_dir}")
        series_map = detect_modalities(dicom_dir, modality_map)
        print("\n[Step 2] Converting DICOM -> NIfTI...")
        for modality, series_path in series_map.items():
            nifti_paths[modality] = convert_dicom_to_nifti(
                series_path, nifti_raw_dir, modality
            )
    else:
        nifti_input_dir    = args.nifti_input_dir or config['input'].get('nifti_input_dir', '')
        nifti_modality_map = config['input'].get('nifti_modality_map', {})
        if not nifti_input_dir:
            raise ValueError(
                "convert_dicom is false but nifti_input_dir is not set in config."
            )
        print(f"[Preprocess] Input (NIfTI): {nifti_input_dir}")
        print("\n[Step 1] Skipped (no DICOM — using pre-converted NIfTIs)")
        nifti_paths = load_nifti_inputs(
            nifti_input_dir, nifti_modality_map, nifti_raw_dir
        )

    # Step 3: Skull stripping
    if preprocessing['skull_strip']:
        print("\n[Step 3] Skull stripping...")
        bet_paths = {}
        for modality, path in nifti_paths.items():
            bet_paths[modality] = skull_strip(
                path, nifti_bet_dir, modality, device,
                use_tta=preprocessing.get('skull_strip_tta', False)
            )
        nifti_paths = bet_paths
    else:
        print("\n[Step 3] Skull stripping skipped (skull_strip: false)")

    # Step 4: Co-registration to T1c
    if preprocessing['coregister']:
        nifti_paths = coregister_to_t1c(nifti_paths, nifti_reg_dir)
    else:
        print("\n[Step 4] Co-registration skipped (coregister: false)")

    # Step 5: Register to BraTS reference grid (shape + orientation)
    # This single step replaces the old resample-to-1mm and MNI152 steps.
    brats_ref_image = preprocessing.get('brats_reference_image', '')
    nifti_paths = register_to_brats(nifti_paths, brats_ref_image, nifti_brats_dir)

    # Step 5b: Harmonize brain masks (after geometry is final)
    if preprocessing.get('harmonize_masks', True):
        nifti_paths = harmonize_brain_masks(nifti_paths, nifti_mask_dir)
    else:
        print("\n[Step 5b] Mask harmonization skipped (harmonize_masks: false)")

    # Step 5c: WhiteStripe normalization
    if preprocessing.get('whitestripe', False):
        nifti_paths = whitestripe_normalize(nifti_paths, nifti_ws_dir)
    else:
        print("\n[Step 5c] WhiteStripe skipped (whitestripe: false)")

    # Step 5d: Mean histogram matching
    if preprocessing.get('mean_histogram_matching', False):
        ref_hist_path = preprocessing.get('brats_reference_histogram', '')
        if not ref_hist_path or not os.path.exists(ref_hist_path):
            raise FileNotFoundError(
                f"BraTS reference histogram not found: {ref_hist_path}\n"
                f"Run: python scripts/compute_brats_reference.py --config config.yaml\n"
                f"Then set brats_reference_histogram in inference_config.yaml"
            )
        nifti_paths = mean_histogram_matching(
            nifti_paths, ref_hist_path, nifti_match_dir
        )
    else:
        print("\n[Step 5d] Mean histogram matching skipped (mean_histogram_matching: false)")

    # Copy final NIfTIs from temp to output dir
    print(f"\n  Copying final NIfTIs to output dir...")
    final_paths = {}
    for modality, path in nifti_paths.items():
        dest = os.path.join(nifti_final_dir, f'{modality}.nii.gz')
        shutil.copy2(path, dest)
        final_paths[modality] = dest
        print(f"  Copied: {modality} -> {dest}")
    nifti_paths = final_paths

    # Save manifest for inference.py
    manifest = {
        'status': 'preprocessing_complete',
        'final_niftis': {m: os.path.abspath(p) for m, p in nifti_paths.items()},
        'ready_for_inference': True
    }
    manifest_path = os.path.join(output_dir, 'preprocessing_manifest.json')
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 50)
    print("PREPROCESSING COMPLETE")
    print("=" * 50)
    for modality, path in nifti_paths.items():
        print(f"  {modality}: {path}")
    print(f"\n  Manifest saved: {manifest_path}")
    print(f"\n  Ready for inference.py:")
    print(f"  python scripts/inference.py \\")
    print(f"    --t1c \"{nifti_paths['t1c']}\" \\")
    print(f"    --t1n \"{nifti_paths['t1n']}\" \\")
    print(f"    --t2f \"{nifti_paths['t2f']}\" \\")
    print(f"    --t2w \"{nifti_paths['t2w']}\" \\")
    print(f"    --model \"{config['model']['checkpoint']}\" \\")
    print(f"    --output \"{os.path.join(output_dir, 'result.json')}\"")

    return nifti_paths


if __name__ == '__main__':
    main()