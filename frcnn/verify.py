"""
Static verification script — runs without training/inference.

Performs:
  1. Syntax check on every .py file via py_compile
  2. Config completeness check: all 8 model configs exist with valid flags
  3. Dependency check: dataset_analysis.pkl error message is present in all
     class-imbalance-aware training scripts (grep-based)

Usage:
    python verify.py

Exit codes:
    0 — all checks passed
    1 — one or more checks failed
"""

import py_compile
import sys
import os
import importlib.util
from pathlib import Path
import re

BASE = Path(__file__).parent


def syntax_check():
    """Compile every .py file, skip __pycache__."""
    print("=== Syntax Check ===")
    failed = []
    for path in sorted(BASE.glob("*.py")):
        try:
            py_compile.compile(str(path), doraise=True)
            print(f"  OK: {path.name}")
        except py_compile.PyCompileError as e:
            print(f"  FAIL: {path.name} — {e}")
            failed.append(path.name)
    if failed:
        print(f"\nFAILED: {failed}")
        return False
    print(f"\nAll {len(list(BASE.glob('*.py')))} files passed syntax check.")
    return True


def config_check():
    """Import config.py and assert all 8 model configs are valid."""
    print("\n=== Config Completeness Check ===")
    try:
        spec = importlib.util.spec_from_file_location("config", BASE / "config.py")
        cfg_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cfg_mod)
    except Exception as e:
        print(f"  FAIL: Could not import config.py — {e}")
        return False

    MODEL_CONFIGS = cfg_mod.MODEL_CONFIGS
    REQUIRED_FLAGS = {"augmentation", "small_bbox", "class_imbalance"}

    if len(MODEL_CONFIGS) != 8:
        print(f"  FAIL: Expected 8 model configs, got {len(MODEL_CONFIGS)}")
        return False

    all_valid = True
    for name, cfg in MODEL_CONFIGS.items():
        missing = REQUIRED_FLAGS - set(cfg.keys())
        if missing:
            print(f"  FAIL: {name} missing flags: {missing}")
            all_valid = False
        elif not isinstance(cfg["augmentation"], bool):
            print(f"  FAIL: {name} 'augmentation' is not bool")
            all_valid = False
        elif not isinstance(cfg["small_bbox"], bool):
            print(f"  FAIL: {name} 'small_bbox' is not bool")
            all_valid = False
        elif not isinstance(cfg["class_imbalance"], bool):
            print(f"  FAIL: {name} 'class_imbalance' is not bool")
            all_valid = False
        else:
            print(
                f"  OK: {name} — aug={cfg['augmentation']}, "
                f"small={cfg['small_bbox']}, imbalance={cfg['class_imbalance']}"
            )

    # Check feature flag combinations match ablation study
    expected_combos = {
        "model_00_baseline": (False, False, False),
        "model_01_augmentation": (True, False, False),
        "model_02_small_bbox": (False, True, False),
        "model_03_imbalance": (False, False, True),
        "model_04_aug_small_bbox": (True, True, False),
        "model_05_aug_imbalance": (True, False, True),
        "model_06_small_bbox_imbalance": (False, True, True),
        "model_07_aug_small_bbox_imbalance": (True, True, True),
    }
    for name, (aug, small, imb) in expected_combos.items():
        actual = (
            MODEL_CONFIGS[name]["augmentation"],
            MODEL_CONFIGS[name]["small_bbox"],
            MODEL_CONFIGS[name]["class_imbalance"],
        )
        if actual != (aug, small, imb):
            print(
                f"  FAIL: {name} flag combination mismatch. "
                f"Expected {expected_combos[name]}, got {actual}"
            )
            all_valid = False

    if all_valid:
        print("All 8 model configs are valid.")
    return all_valid


def dependency_check():
    """Verify dataset_analysis.pkl error message is present in relevant scripts."""
    print("\n=== Dependency Check ===")
    required_msg = "analyze_dataset.py"
    scripts_to_check = [
        BASE / "losses.py",
        BASE / "utils.py",
        BASE / "train.py",
    ]
    imbalance_models = [
        "model_03_imbalance",
        "model_05_aug_imbalance",
        "model_06_small_bbox_imbalance",
        "model_07_aug_small_bbox_imbalance",
    ]

    failed = []
    for script in scripts_to_check:
        if not script.exists():
            print(f"  FAIL: {script.name} not found")
            failed.append(script.name)
            continue
        content = script.read_text()
        if required_msg not in content:
            print(
                f"  FAIL: {script.name} does not mention 'analyze_dataset.py' "
                f"— imbalance-aware models will give unclear errors"
            )
            failed.append(script.name)
        else:
            print(f"  OK: {script.name} references 'analyze_dataset.py'")

    if failed:
        print(f"\nFAILED scripts: {failed}")
        return False
    print("\nAll dependency checks passed.")
    return True


def main():
    print(f"Verification starting in: {BASE}\n")
    results = [syntax_check(), config_check(), dependency_check()]
    print("\n" + "=" * 50)
    if all(results):
        print("ALL CHECKS PASSED")
        sys.exit(0)
    else:
        print("SOME CHECKS FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
