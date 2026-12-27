"""
DeepGuard -- Phase 10H: OOD Generalisation Eval
================================================
Tests the EnsembleDetector on videos NOT in the protected regression set.
These are non-training, non-protected identities that verify OOD performance.

Videos:
  REAL: 253.mp4, 672.mp4  (unseen identities)
  FAKE: 183_253.mp4, 253_183.mp4, 585_599.mp4, 672_720.mp4

Protocol: Same as Phase 10D v2 — face crops from dataset/faces/ (max 30)
          If face crops don't exist, extract on-the-fly from raw video.
"""

import os, sys, json, glob, datetime, logging
import numpy as np, cv2

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR  = os.path.join(BASE_DIR, "models", "saved", "advanced")
FACES_REAL = os.path.join(BASE_DIR, "dataset", "faces", "real")
FACES_FAKE = os.path.join(BASE_DIR, "dataset", "faces", "fake")
RAW_REAL   = os.path.join(BASE_DIR, "dataset", "raw", "real")
RAW_FAKE   = os.path.join(BASE_DIR, "dataset", "raw", "fake")
REPORTS    = os.path.join(BASE_DIR, "reports")
INPUT_SIZE = (224, 224)
THRESHOLD  = 0.080
MAX_CROPS  = 30

# OOD videos (non-protected, not in regression manifest)
OOD_VIDEOS = {
    "253.mp4":     ("REAL", "face_253_frame_",     FACES_REAL),
    "672.mp4":     ("REAL", "face_672_frame_",     FACES_REAL),
    "183_253.mp4": ("FAKE", "face_183_253_frame_", FACES_FAKE),
    "253_183.mp4": ("FAKE", "face_253_183_frame_", FACES_FAKE),
    "585_599.mp4": ("FAKE", "face_585_599_frame_", FACES_FAKE),
    "672_720.mp4": ("FAKE", "face_672_720_frame_", FACES_FAKE),
}

import tensorflow as tf


def load_crops_from_dir(prefix, face_dir):
    files = sorted(glob.glob(os.path.join(face_dir, prefix + "*.jpg")))[:MAX_CROPS]
    crops = [cv2.imread(f) for f in files]
    return [c for c in crops if c is not None]


def extract_crops_from_video(video_path, max_crops=MAX_CROPS):
    """On-the-fly face extraction if pre-extracted crops don't exist."""
    from models.face_detector import MultiFaceDetector
    detector = MultiFaceDetector()
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, max(0, n - 1), max_crops, dtype=int)
    crops = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        faces = detector.detect(frame)
        if not faces:
            continue
        face = sorted(faces, key=lambda f: f['area'], reverse=True)[0]
        x, y, w, h = [int(v) for v in face['bbox']]
        mg = int(max(w, h) * 0.15)
        x1 = max(0, x - mg); y1 = max(0, y - mg)
        x2 = min(frame.shape[1], x + w + mg)
        y2 = min(frame.shape[0], y + h + mg)
        crop = frame[y1:y2, x1:x2]
        if crop.size > 0 and min(crop.shape[:2]) >= 30:
            crops.append(cv2.resize(crop, INPUT_SIZE, interpolation=cv2.INTER_LINEAR))
    cap.release()
    return crops


def predict_crops(model, crops):
    probs = []
    for c in crops:
        rgb = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
        arr = np.expand_dims(cv2.resize(rgb, INPUT_SIZE,
                                        interpolation=cv2.INTER_LINEAR).astype(np.float32), 0)
        probs.append(float(model.predict(arr, verbose=0)[0][0]))
    return float(np.mean(probs))


def ensemble_predict(orig, gen, crops):
    """Phase 10D ensemble: trust orig when REAL, gen as veto for FAKE."""
    GEN_T = 0.20
    frame_labels = []
    p_origs = []
    for c in crops:
        rgb = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
        arr = np.expand_dims(cv2.resize(rgb, INPUT_SIZE,
                                        interpolation=cv2.INTER_LINEAR).astype(np.float32), 0)
        po = float(orig.predict(arr, verbose=0)[0][0])
        pg = float(gen.predict(arr,  verbose=0)[0][0])
        p_origs.append(po)
        if po >= THRESHOLD:
            frame_labels.append("REAL")
        elif pg >= GEN_T:
            frame_labels.append("SUSPICIOUS")
        else:
            frame_labels.append("FAKE")
    real_n = frame_labels.count("REAL")
    fake_n = len(frame_labels) - real_n
    verdict = "REAL" if real_n > fake_n else "DEEPFAKE"
    mean_fp = round(1.0 - float(np.mean(p_origs)), 4)
    return mean_fp, verdict


def main():
    logger.info("=" * 65)
    logger.info("PHASE 10H -- OOD GENERALISATION EVAL")
    logger.info("=" * 65)
    ts = datetime.datetime.utcnow().isoformat()

    logger.info("[1] Loading models")
    orig = tf.keras.models.load_model(os.path.join(MODEL_DIR, "advanced_attention_best.keras"))
    gen  = tf.keras.models.load_model(os.path.join(MODEL_DIR, "advanced_attention_generalized.keras"))
    logger.info("  Models loaded.")

    results = {}
    correct = total = 0

    print("\n" + "=" * 65)
    print("OOD VIDEO EVALUATION (EnsembleDetector Phase 10D)")
    print("=" * 65)
    hdr = f"  {'File':<20} {'GT':<6} {'N':>4} | {'Orig10C':^12} {'Ensemble':^14}"
    print(hdr)
    print("  " + "-" * 63)

    for fname, (gt, prefix, face_dir) in OOD_VIDEOS.items():
        # Try pre-extracted crops first
        crops = load_crops_from_dir(prefix, face_dir)
        source = "pre-extracted"

        if not crops:
            # Fall back to on-the-fly extraction
            raw_path = os.path.join(RAW_REAL if gt == "REAL" else RAW_FAKE, fname)
            if os.path.exists(raw_path):
                logger.info("  %s: no pre-extracted crops — extracting from video...", fname)
                crops = extract_crops_from_video(raw_path)
                source = "on-the-fly"
            else:
                print(f"  {fname:<20} {gt:<6} {'0':>4} | SKIP (no crops, no video)")
                continue

        if not crops:
            print(f"  {fname:<20} {gt:<6} {'0':>4} | NO FACES DETECTED")
            continue

        expected = "REAL" if gt == "REAL" else "DEEPFAKE"

        # Single-model
        mean_real_orig = predict_crops(orig, crops)
        v_orig = "REAL" if mean_real_orig >= THRESHOLD else "DEEPFAKE"
        fp_orig = round(1.0 - mean_real_orig, 4)
        ok_orig = v_orig == expected

        # Ensemble
        fp_ens, v_ens = ensemble_predict(orig, gen, crops)
        ok_ens = v_ens == expected

        if ok_ens:
            correct += 1
        total += 1

        icon_o = "OK" if ok_orig else "NO"
        icon_e = "OK" if ok_ens  else "NO"

        print(f"  {fname:<20} {gt:<6} {len(crops):>4} | "
              f"{icon_o} fp={fp_orig:.3f}   {icon_e} {v_ens:<10} fp={fp_ens:.3f}  [{source}]")

        results[fname] = {
            "gt": gt, "expected": expected, "n_crops": len(crops), "source": source,
            "orig10c": {"fp": fp_orig, "verdict": v_orig, "ok": ok_orig},
            "ensemble": {"fp": fp_ens, "verdict": v_ens, "ok": ok_ens},
        }

    print("\n" + "=" * 65)
    print(f"  OOD Ensemble: {correct}/{total}")
    if total > 0:
        pct = 100 * correct / total
        status = "EXCELLENT" if pct >= 90 else "GOOD" if pct >= 75 else "POOR"
        print(f"  OOD Accuracy: {pct:.1f}% — {status}")
    print("=" * 65)

    # Count per-class
    real_ok = sum(1 for v in results.values() if v["gt"]=="REAL" and v["ensemble"]["ok"])
    real_tot = sum(1 for v in results.values() if v["gt"]=="REAL")
    fake_ok  = sum(1 for v in results.values() if v["gt"]=="FAKE" and v["ensemble"]["ok"])
    fake_tot = sum(1 for v in results.values() if v["gt"]=="FAKE")
    print(f"  Real correctly identified: {real_ok}/{real_tot}")
    print(f"  Fake correctly identified: {fake_ok}/{fake_tot}")

    # Save report
    report = {
        "phase": "10H", "timestamp": ts,
        "detector": "EnsembleDetector (orig10C + generalized, Phase 10D)",
        "ood_correct": correct, "ood_total": total,
        "real_correct": real_ok, "real_total": real_tot,
        "fake_correct": fake_ok, "fake_total": fake_tot,
        "videos": results,
    }
    out = os.path.join(REPORTS, "phase10h_ood_eval.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Report: %s", out)

if __name__ == "__main__":
    main()
