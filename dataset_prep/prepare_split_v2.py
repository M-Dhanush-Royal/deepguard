import os
import re
import shutil
from pathlib import Path

# ============================================================
# CLEAN SOURCE-LEVEL SPLIT FOR DEEPFAKE DATASET
# ============================================================

PROJECT = Path(r"D:\royal\my projects\realtimedeepfake")

SOURCE = PROJECT / "dataset" / "faces"
OUTPUT = PROJECT / "dataset" / "split_v2"

# ------------------------------------------------------------
# SOURCE GROUPS
#
# Each group contains two original identities and their
# corresponding DeepFake pair.
# ------------------------------------------------------------

GROUPS = {
    "train": [
        ("469", "481"),
        ("585", "599"),
        ("672", "720"),
    ],

    "validation": [
        ("866", "878"),
    ],

    "test": [
        ("183", "253"),
    ],
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# ------------------------------------------------------------
# Create output directories
# ------------------------------------------------------------

for split in GROUPS:
    for label in ["real", "fake"]:
        folder = OUTPUT / split / label
        folder.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Helper function
# ------------------------------------------------------------

def copy_file(src, destination):
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, destination / src.name)


# ------------------------------------------------------------
# Process each split
# ------------------------------------------------------------

for split, groups in GROUPS.items():

    print()
    print("=" * 70)
    print(f"PROCESSING {split.upper()}")
    print("=" * 70)

    real_count = 0
    fake_count = 0

    for a, b in groups:

        print(f"\nSource pair: {a} + {b}")

        # ====================================================
        # REAL IMAGES
        # ====================================================

        real_folder = SOURCE / "real"

        for source_id in [a, b]:

            pattern = f"face_{source_id}_"

            files = [
                f for f in real_folder.iterdir()
                if f.is_file()
                and f.suffix.lower() in IMAGE_EXTENSIONS
                and f.name.startswith(pattern)
            ]

            for file in files:
                copy_file(
                    file,
                    OUTPUT / split / "real"
                )

            real_count += len(files)

            print(
                f"  REAL {source_id}: "
                f"{len(files)} images"
            )

        # ====================================================
        # FAKE IMAGES
        # ====================================================

        fake_folder = SOURCE / "fake"

        for fake_pair in [f"{a}_{b}", f"{b}_{a}"]:

            pattern = f"face_{fake_pair}_"

            files = [
                f for f in fake_folder.iterdir()
                if f.is_file()
                and f.suffix.lower() in IMAGE_EXTENSIONS
                and f.name.startswith(pattern)
            ]

            for file in files:
                copy_file(
                    file,
                    OUTPUT / split / "fake"
                )

            fake_count += len(files)

            print(
                f"  FAKE {fake_pair}: "
                f"{len(files)} images"
            )

    print()
    print(f"{split.upper()} REAL : {real_count}")
    print(f"{split.upper()} FAKE : {fake_count}")
    print(f"{split.upper()} TOTAL: {real_count + fake_count}")


# ------------------------------------------------------------
# Final summary
# ------------------------------------------------------------

print()
print("=" * 70)
print("FINAL SPLIT SUMMARY")
print("=" * 70)

for split in ["train", "validation", "test"]:

    real_dir = OUTPUT / split / "real"
    fake_dir = OUTPUT / split / "fake"

    real_count = len([
        f for f in real_dir.iterdir()
        if f.is_file()
    ])

    fake_count = len([
        f for f in fake_dir.iterdir()
        if f.is_file()
    ])

    print()
    print(split.upper())
    print("-" * 40)
    print(f"REAL : {real_count}")
    print(f"FAKE : {fake_count}")
    print(f"TOTAL: {real_count + fake_count}")

print()
print("Clean split created successfully.")
print(f"Location: {OUTPUT}")