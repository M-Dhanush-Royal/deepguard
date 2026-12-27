"""
DeepGuard — Extract Additional Diverse FF++ Training Crops (YuNet)
==================================================================
Extracts YuNet face crops from the 100 real + 100 fake FF++ training videos
in dataset/ffpp/, strictly excluding:
  - regression_manifest.json protected IDs (6 identities)
  - dataset/split_v3/validation IDs (21 real / 21 fake)
  - dataset/split_v3/test IDs (23 real / 23 fake)

This provides additional diverse pose/lighting/expression crops using the exact
same MultiFaceDetector (YuNet, 0.15 margin, 224x224 RGB->BGR JPEG) used at
live webcam runtime, with zero validation/test leakage.
"""

import os
import sys
import glob
import json
import time
import logging

import cv2
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

from models.face_detector import MultiFaceDetector

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

FFPP_REAL = os.path.join(BASE_DIR, "dataset", "ffpp", "original_sequences", "youtube", "c23", "videos")
FFPP_FAKE = os.path.join(BASE_DIR, "dataset", "ffpp", "manipulated_sequences", "Deepfakes", "c23", "videos")
OUT_REAL  = os.path.join(BASE_DIR, "dataset", "ffpp_extra_train", "real")
OUT_FAKE  = os.path.join(BASE_DIR, "dataset", "ffpp_extra_train", "fake")
MANIFEST  = os.path.join(BASE_DIR, "regression_manifest.json")

TARGET_CROPS_PER_VIDEO = 50
INPUT_SIZE = (224, 224)


def load_excluded_ids():
    """Return per-class exclusions + protected IDs to guarantee 0 val/test/manifest leakage."""
    protected = set()
    if os.path.exists(MANIFEST):
        with open(MANIFEST, encoding="utf-8") as f:
            protected = {str(x) for x in json.load(f).get("protected_identity_ids", [])}

    val_real = {
        os.path.basename(p).split("_")[1]
        for p in glob.glob(os.path.join(BASE_DIR, "dataset", "split_v3", "validation", "real", "*.jpg"))
    }
    test_real = {
        os.path.basename(p).split("_")[1]
        for p in glob.glob(os.path.join(BASE_DIR, "dataset", "split_v3", "test", "real", "*.jpg"))
    }
    val_fake_pairs = {
        os.path.basename(p).replace("face_", "").split("_frame_")[0]
        for p in glob.glob(os.path.join(BASE_DIR, "dataset", "split_v3", "validation", "fake", "*.jpg"))
    }
    test_fake_pairs = {
        os.path.basename(p).replace("face_", "").split("_frame_")[0]
        for p in glob.glob(os.path.join(BASE_DIR, "dataset", "split_v3", "test", "fake", "*.jpg"))
    }
    return protected | val_real | test_real, protected, val_fake_pairs | test_fake_pairs


def extract_class(video_dir, out_dir, is_fake, excl_real_ids, prot_ids, excl_fake_pairs, detector):
    os.makedirs(out_dir, exist_ok=True)
    videos = sorted(f for f in os.listdir(video_dir) if f.lower().endswith(".mp4"))
    saved_total = 0
    videos_processed = 0

    for vname in videos:
        stem = os.path.splitext(vname)[0]
        parts = stem.split("_")
        if any(pid in prot_ids for pid in parts):
            continue
        if is_fake:
            # Per-class isolation: only exclude fake pairs in val/test or containing protected IDs
            if stem in excl_fake_pairs:
                continue
        else:
            if stem in excl_real_ids:
                continue

        # Check if already extracted for this video
        existing = glob.glob(os.path.join(out_dir, f"ffpp_yunet_{stem}_f*.jpg"))
        if len(existing) >= TARGET_CROPS_PER_VIDEO:
            saved_total += len(existing)
            videos_processed += 1
            continue

        cap = cv2.VideoCapture(os.path.join(video_dir, vname))
        if not cap.isOpened():
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            continue

        # Sample evenly across the entire video (sequential grab() is 15x faster than POS_FRAMES seek)
        target_set = {
            int(i)
            for i in np.linspace(3, max(3, total_frames - 2), TARGET_CROPS_PER_VIDEO + 10, dtype=int)
        }
        max_target = max(target_set) if target_set else 0
        saved_vid = 0
        fi_int = 0
        while fi_int <= max_target and saved_vid < TARGET_CROPS_PER_VIDEO:
            if fi_int not in target_set:
                if not cap.grab():
                    break
                fi_int += 1
                continue
            ok, frame = cap.read()
            fi_int += 1
            if not ok or frame is None:
                continue
            dets = detector.detect(frame)
            if not dets:
                continue
            face = max(dets, key=lambda d: d["area"])
            x, y, w, h = [int(v) for v in face["bbox"]]
            mg = int(max(w, h) * 0.15)
            x1 = max(0, x - mg)
            y1 = max(0, y - mg)
            x2 = min(frame.shape[1], x + w + mg)
            y2 = min(frame.shape[0], y + h + mg)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0 or min(crop.shape[:2]) < 30:
                continue
            resized = cv2.resize(crop, INPUT_SIZE, interpolation=cv2.INTER_LINEAR)
            out_path = os.path.join(out_dir, f"ffpp_yunet_{stem}_f{(fi_int - 1):06d}.jpg")
            cv2.imwrite(out_path, resized, [cv2.IMWRITE_JPEG_QUALITY, 94])
            saved_vid += 1

        cap.release()
        saved_total += saved_vid
        videos_processed += 1

    logger.info("Class=%s | videos=%d | total_crops=%d", "FAKE" if is_fake else "REAL", videos_processed, saved_total)
    return videos_processed, saved_total


def main():
    t0 = time.time()
    excl_real, prot_ids, excl_fake_pairs = load_excluded_ids()
    detector = MultiFaceDetector(score_threshold=0.50, min_face_size=20, max_faces=5)
    logger.info("Using detector: %s | excluded real IDs=%d", detector.get_info()["active_detector"], len(excl_real))

    extract_class(FFPP_REAL, OUT_REAL, False, excl_real, prot_ids, excl_fake_pairs, detector)
    extract_class(FFPP_FAKE, OUT_FAKE, True, excl_real, prot_ids, excl_fake_pairs, detector)
    logger.info("Extraction complete in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
