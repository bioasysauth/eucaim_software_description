"""
healthcheck.py — Container health check for the HEALTHCHECK Dockerfile instruction.

NOTE: this container runs main.py once and exits (a one-shot batch job, not
a long-running service). Docker's HEALTHCHECK polling model is designed for
long-running containers, so in normal operation this script may rarely or
never actually be invoked before the container finishes and stops. It is
included because the EUCAIM template requires it, and is written as a fast,
cheap check rather than something that meaningfully monitors an in-progress
batch run.

Checks (fast, no model loading, no GPU use):
    1. The model checkpoint file exists.
    2. The BraTS reference image exists.
    3. The inference_config.yaml file exists and parses as valid YAML.

Exits 0 if all checks pass, 1 otherwise (matches `CMD ... || exit 1` in the
Dockerfile's HEALTHCHECK instruction).
"""

import os
import sys
import yaml

CONFIG_PATH = os.environ.get('CONFIG_PATH', '/usr/application/inference_config.yaml')


def check():
    if not os.path.exists(CONFIG_PATH):
        print(f"HEALTHCHECK FAILED: config not found at {CONFIG_PATH}")
        return False

    try:
        with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        print(f"HEALTHCHECK FAILED: could not parse config: {e}")
        return False

    checkpoint_path = config.get('model', {}).get('checkpoint', '')
    if not checkpoint_path or not os.path.exists(checkpoint_path):
        print(f"HEALTHCHECK FAILED: model checkpoint not found at {checkpoint_path}")
        return False

    reference_path = config.get('preprocessing', {}).get('brats_reference_image', '')
    if not reference_path or not os.path.exists(reference_path):
        print(f"HEALTHCHECK FAILED: BraTS reference image not found at {reference_path}")
        return False

    print("HEALTHCHECK OK")
    return True


if __name__ == '__main__':
    sys.exit(0 if check() else 1)