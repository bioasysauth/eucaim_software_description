"""
inference.py — Single-patient brain tumor classification inference.

Usage:
    python inference.py \
        --t1c  /path/to/patient-t1c.nii.gz \
        --t1n  /path/to/patient-t1n.nii.gz \
        --t2f  /path/to/patient-t2f.nii.gz \
        --t2w  /path/to/patient-t2w.nii.gz \
        --model /path/to/fold_2_best_model.pth \
        --output /path/to/result.json   (optional)

Output (printed + optionally saved as JSON):
    {
        "predicted_class":  "Glioma" | "Meningioma",
        "predicted_label":  0 | 1,
        "confidence":       float (0-1),
        "prob_glioma":      float (0-1),
        "prob_meningioma":  float (0-1),
        "model_path":       str,
        "input_files":      { "t1c": ..., "t1n": ..., "t2f": ..., "t2w": ... }
    }

Architecture assumptions (must match training):
    - ResNet3D with CBAM after layer2 and layer3
    - 4-channel multimodal input [t1c, t1n, t2f, t2w]
    - Input size: [128, 128, 128]
    - use_clinical: False (MRI only)
    - Checkpoint: raw state_dict (no wrapper dict)
"""

import os # file paths and system operations
import sys # file paths and system operations
import json # saving the output result as a JSON file
import argparse # handling command-line args (the --t1c, --model, etc flags)
import numpy as np # array manipulation
import nibabel as nib # loading NIFTI MRI files
import torch # loading and running the PyTorch model, applying softmax
import torch.nn.functional as F # loading and running the PyTorch model, applying softmax
from scipy.ndimage import zoom # resampling the MRI volumes to the target size, same as in dataset.py

# Import model architecture from the same scripts/ directory
# Ensures that Python can find model.py regardless of where inference.py is called from
# Adjust sys.path if inference.py is placed outside scripts/
script_dir = os.path.dirname(os.path.abspath(__file__)) # gets the absolute path of the directory where inference.py lives
if script_dir not in sys.path:
    sys.path.insert(0, script_dir) # adds that directory to Python's import search path if it's not already there

from model import ResNet3D  # import architecture directly — no get_model needed for inference, no get_model() wrapper needed since inference just needs to instantiate the model once with fixed settings


# ── Constants (must match config.yaml and training) ───────────────────────
INPUT_SIZE   = (128, 128, 128)          # every volume gets resized to 128³, same as dataset.py
MODALITIES   = ['t1c', 't1n', 't2f', 't2w']  # defines the channel stacking order; must be identical to training or the model receives wrong inputs
CLASS_NAMES  = {0: 'Glioma', 1: 'Meningioma'} # maps model output indices to human-readable labels
NUM_CLASSES  = 2                        # match the model architecture instantiation
IN_CHANNELS  = 4                        # one per modality
USE_CLINICAL = False                    # MRI-only model


# Preprocessing (identical to dataset.py — DO NOT change) MUST BE IN SYNC WITH dataset.py
# Simple NIFTI loader, checks if the file exists first
def load_nifti(filepath):
    """Load a NIfTI file and return the raw numpy volume."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"NIfTI file not found: {filepath}")
    nii = nib.load(filepath)
    return nii.get_fdata() # Loads with nibabel and returns the raw numpy array


def resize_volume(volume, target_size):
    """
    Resize a 3D volume to target_size using trilinear interpolation (order=1).
    Identical to dataset.py BrainTumorDataset.resize_volume().
    """
    current_size = volume.shape
    zoom_factors = [t / c for t, c in zip(target_size, current_size)]
    return zoom(volume, zoom_factors, order=1)


def normalize_volume(volume):
    """
    Z-score normalize a single channel [H, W, D].
    Identical to dataset.py BrainTumorDataset.normalize() per-channel logic.
    If std == 0 (blank channel), leaves values unchanged.
    """
    mean = volume.mean()
    std  = volume.std()
    if std > 0:
        volume = (volume - mean) / std
    return volume


def preprocess_patient(t1c_path, t1n_path, t2f_path, t2w_path):
    """
    Full preprocessing pipeline for one patient.
    Mirrors the subfolder-structure multimodal path in dataset.py __getitem__().

    Steps:
        1. Load each modality NIfTI → numpy [H, W, D]
        2. Resize each modality independently to INPUT_SIZE
        3. Stack → [4, H, W, D]
        4. Z-score normalize each channel independently
        5. Convert to float32 tensor [1, 4, H, W, D]  (batch dim added)

    Returns:
        torch.Tensor of shape [1, 4, 128, 128, 128], dtype=float32
    """
    paths = {
        't1c': t1c_path,
        't1n': t1n_path,
        't2f': t2f_path,
        't2w': t2w_path,
    }

    volumes = []
    for modality in MODALITIES:
        print(f"  Loading {modality}: {paths[modality]}")
        vol = load_nifti(paths[modality])           # [H, W, D] raw
        vol = resize_volume(vol, INPUT_SIZE)         # [128, 128, 128]
        volumes.append(vol)

    # Stack → [4, 128, 128, 128]
    volume = np.stack(volumes, axis=0)

    # Normalize per channel, z-score each channel independently
    for c in range(volume.shape[0]):
        volume[c] = normalize_volume(volume[c])

    # To tensor, add batch dim → [1, 4, 128, 128, 128]
    # Converts to float32 tensor and adds the batch dimension
    tensor = torch.from_numpy(volume.copy()).float().unsqueeze(0)

    return tensor

# In main(), we just call preprocess_patient(...) once and get back a ready tensor, instead of manually repeating the load → resize → stack → normalize → tensor sequence every time.


# Model loading

def load_model(model_path, device):
    """
    Reconstruct ResNet3D architecture and load the saved state_dict.

    The checkpoint was saved as raw state_dict (torch.save(model.state_dict(), ...))
    so we load it directly — no wrapper dict to unpack.

    Args:
        model_path: path to fold_2_best_model.pth
        device:     torch.device

    Returns:
        model in eval() mode on the correct device
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    model = ResNet3D(
        num_classes=NUM_CLASSES,
        use_clinical=USE_CLINICAL,
        in_channels=IN_CHANNELS
    )

    print(f"  Loading checkpoint: {model_path}")
    state_dict = torch.load(model_path, map_location=device) # loads the weights onto the correct device (CPU or GPU) regardless of where it was trained

    # Defensive check — handle unexpected wrapper dict (just in case)
    # check handles the case where the checkpoint was saved as a full dict with a 'model_state_dict' key rather than a raw state dict — a safety net even though our checkpoints are raw
    if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
        state_dict = state_dict['model_state_dict']

    model.load_state_dict(state_dict, strict=True) # crashes immediately if there's any mismatch between the loaded weights and the architecture, preventing silent wrong-weight loading
    model.to(device)
    model.eval()  # CRITICAL: disables dropout and fixes batchnorm — must be set for inference

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Model loaded. Parameters: {total_params:,}")

    return model


# Inference

def run_inference(model, volume_tensor, device):
    """
    Run a single forward pass and compute prediction + confidence.

    Args:
        model:         ResNet3D in eval() mode
        volume_tensor: [1, 4, 128, 128, 128] float32 tensor (preprocessed)
        device:        torch.device

    Returns:
        dict with predicted_label, predicted_class, confidence, prob_glioma, prob_meningioma
    """
    volume_tensor = volume_tensor.to(device) # Moves the tensor to the correct device

    with torch.no_grad():  # no gradients needed — saves memory and speeds up inference
        logits = model(volume_tensor, clinical_data=None)  # [1, 2], explicitly passed to match the forward() signature for the imaging-only model
        probs  = F.softmax(logits, dim=1)                  # [1, 2] → probabilities, converts raw logits to probabilities (the model doesn't apply softmax internally)

    prob_glioma     = probs[0, 0].item()
    prob_meningioma = probs[0, 1].item()

    predicted_label = int(torch.argmax(probs, dim=1).item()) # picks the predicted class
    predicted_class = CLASS_NAMES[predicted_label]

    # Confidence = probability of the predicted class
    confidence = prob_glioma if predicted_label == 0 else prob_meningioma

    # Returns a clean dict ready for printing or JSON export
    return {
        'predicted_class':  predicted_class,
        'predicted_label':  predicted_label,
        'confidence':       round(confidence, 4),
        'prob_glioma':      round(prob_glioma, 4),
        'prob_meningioma':  round(prob_meningioma, 4),
    }


# Main
# Defines the command-line interface
def parse_args():
    parser = argparse.ArgumentParser(
        description='Brain tumor classification inference (Glioma vs Meningioma)'
    )
    # required paths to the four modality NIfTI files
    parser.add_argument('--t1c',   required=True,  help='Path to T1c NIfTI file (.nii or .nii.gz)')
    parser.add_argument('--t1n',   required=True,  help='Path to T1n NIfTI file')
    parser.add_argument('--t2f',   required=True,  help='Path to T2f NIfTI file')
    parser.add_argument('--t2w',   required=True,  help='Path to T2w NIfTI file')
    parser.add_argument('--model', required=True,  help='Path to fold_2_best_model.pth') # required path to the checkpoint
    parser.add_argument('--output', required=False, default=None,
                        help='Optional: path to save result as JSON (e.g. result.json)')
    parser.add_argument('--cpu',   action='store_true',
                        help='Force CPU inference even if GPU is available') # optional flag to force CPU inference, useful when running on a hospital node without a GPU
    return parser.parse_args()


def main():
    args = parse_args()

    # Device selection
    # respects --cpu flag, otherwise auto-detects GPU
    if args.cpu:
        device = torch.device('cpu')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[Inference] Device: {device}")

    # Step 1 — Preprocess
    # calls preprocess_patient(), prints shape and mean/std as a sanity check that preprocessing ran correctly
    print("\n[Step 1] Preprocessing MRI volumes...")
    volume_tensor = preprocess_patient(
        t1c_path=args.t1c,
        t1n_path=args.t1n,
        t2f_path=args.t2f,
        t2w_path=args.t2w,
    )
    print(f"  Input tensor shape: {volume_tensor.shape}")   # should be [1, 4, 128, 128, 128]
    print(f"  Input mean: {volume_tensor.mean():.4f} | std: {volume_tensor.std():.4f}")

    # Step 2 — Load model
    # calls load_model()
    print("\n[Step 2] Loading model...")
    model = load_model(args.model, device)

    # Step 3 — Run inference
    # calls run_inference()
    print("\n[Step 3] Running inference...")
    result = run_inference(model, volume_tensor, device)

    # Step 4 — Build and display result
    # enriches the result dict with absolute paths to the model and input files (useful for traceability/auditing), then prints a clean formatted summary
    result['model_path'] = os.path.abspath(args.model)
    result['input_files'] = {
        't1c': os.path.abspath(args.t1c),
        't1n': os.path.abspath(args.t1n),
        't2f': os.path.abspath(args.t2f),
        't2w': os.path.abspath(args.t2w),
    }

    print("\n" + "=" * 50)
    print("RESULT")
    print("=" * 50)
    print(f"  Predicted class : {result['predicted_class']}")
    print(f"  Confidence      : {result['confidence']:.4f}  ({result['confidence']*100:.1f}%)")
    print(f"  P(Glioma)       : {result['prob_glioma']:.4f}")
    print(f"  P(Meningioma)   : {result['prob_meningioma']:.4f}")
    print("=" * 50)

    # Step 5 — Save JSON if requested
    # optionally saves the full result as JSON; os.makedirs(..., exist_ok=True) ensures the output directory exists before writing
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"\n  Result saved to: {args.output}")

    return result


# standard Python guard so main() only runs when the script is executed directly, not when imported
if __name__ == '__main__':
    main()