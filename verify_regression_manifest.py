"""
verify_regression_manifest.py
==============================
Validates regression_manifest.json for completeness and correctness.

Checks:
  1. JSON is valid and readable by Python
  2. All 8 required protected_video_filenames are present
  3. All 6 required protected_identity_ids are present
  4. No duplicates exist in either list
  5. Required top-level keys exist

Usage:
    python verify_regression_manifest.py
    python verify_regression_manifest.py --path /custom/path/regression_manifest.json
"""

import json
import sys
import os
import argparse

REQUIRED_FILENAMES = [
    "866.mp4",
    "878.mp4",
    "481.mp4",
    "599.mp4",
    "866_878.mp4",
    "878_866.mp4",
    "481_469.mp4",
    "599_585.mp4",
]

REQUIRED_IDENTITY_IDS = [
    "866",
    "878",
    "481",
    "469",
    "599",
    "585",
]

REQUIRED_KEYS = ["description", "protected_identity_ids", "protected_video_filenames"]

PASS = 0
FAIL = 0


def check(label, condition, detail=""):
    global PASS, FAIL
    if condition:
        print(f"  [PASS] {label}" + (f" | {detail}" if detail else ""))
        PASS += 1
    else:
        print(f"  [FAIL] {label}" + (f" | {detail}" if detail else ""))
        FAIL += 1


def main():
    parser = argparse.ArgumentParser(description="Verify regression_manifest.json")
    parser.add_argument(
        "--path",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "regression_manifest.json"),
        help="Path to regression_manifest.json",
    )
    args = parser.parse_args()

    manifest_path = args.path
    print("=" * 60)
    print("REGRESSION MANIFEST VERIFICATION")
    print(f"File: {manifest_path}")
    print("=" * 60)

    # ----------------------------------------------------------------
    # CHECK 1: File exists
    # ----------------------------------------------------------------
    print("\n[1] File existence")
    check("File exists", os.path.isfile(manifest_path), manifest_path)
    if FAIL > 0:
        print(f"\nABORTED — manifest file not found at: {manifest_path}")
        sys.exit(1)

    # ----------------------------------------------------------------
    # CHECK 2: Valid JSON / Python-readable
    # ----------------------------------------------------------------
    print("\n[2] JSON validity")
    manifest = None
    try:
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        check("JSON parses without error", True)
        check("Root is a dict", isinstance(manifest, dict))
    except json.JSONDecodeError as e:
        check("JSON parses without error", False, str(e))
        print("\nABORTED — invalid JSON.")
        sys.exit(1)
    except Exception as e:
        check("File readable by Python", False, str(e))
        sys.exit(1)

    # ----------------------------------------------------------------
    # CHECK 3: Required top-level keys
    # ----------------------------------------------------------------
    print("\n[3] Required keys")
    for key in REQUIRED_KEYS:
        check(f"Key '{key}' present", key in manifest)

    # ----------------------------------------------------------------
    # CHECK 4: All 8 filenames present
    # ----------------------------------------------------------------
    print("\n[4] Protected video filenames (expected 8)")
    found_filenames = manifest.get("protected_video_filenames", [])
    check(
        "protected_video_filenames is a list",
        isinstance(found_filenames, list),
        f"type={type(found_filenames).__name__}",
    )
    check("Count is exactly 8", len(found_filenames) == 8, f"found {len(found_filenames)}")

    for fname in REQUIRED_FILENAMES:
        check(f"  Filename '{fname}' present", fname in found_filenames)

    # ----------------------------------------------------------------
    # CHECK 5: All 6 identity IDs present
    # ----------------------------------------------------------------
    print("\n[5] Protected identity IDs (expected 6)")
    found_ids = manifest.get("protected_identity_ids", [])
    check(
        "protected_identity_ids is a list",
        isinstance(found_ids, list),
        f"type={type(found_ids).__name__}",
    )
    check("Count is exactly 6", len(found_ids) == 6, f"found {len(found_ids)}")

    for pid in REQUIRED_IDENTITY_IDS:
        check(f"  Identity ID '{pid}' present", pid in found_ids)

    # ----------------------------------------------------------------
    # CHECK 6: No duplicates
    # ----------------------------------------------------------------
    print("\n[6] Duplicate check")
    fn_dupes = [f for f in found_filenames if found_filenames.count(f) > 1]
    id_dupes = [i for i in found_ids if found_ids.count(i) > 1]
    check(
        "No duplicate filenames",
        len(fn_dupes) == 0,
        f"duplicates: {set(fn_dupes)}" if fn_dupes else "none",
    )
    check(
        "No duplicate identity IDs",
        len(id_dupes) == 0,
        f"duplicates: {set(id_dupes)}" if id_dupes else "none",
    )

    # ----------------------------------------------------------------
    # SUMMARY
    # ----------------------------------------------------------------
    print()
    print("=" * 60)
    print(f"RESULT: {PASS} passed, {FAIL} failed")
    print(f"Protected videos:    {len(found_filenames)}")
    print(f"Protected identities: {len(found_ids)}")
    if FAIL == 0:
        print("STATUS: MANIFEST VALID")
    else:
        print("STATUS: MANIFEST INVALID — fix failures before proceeding")
    print("=" * 60)

    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
