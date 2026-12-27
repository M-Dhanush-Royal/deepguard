"""
DeepGuard -- Phase 10D-v2: EnsembleDetector Regression on Face Crops
=====================================================================
Uses pre-extracted face crops (dataset/faces/real|fake/face_<id>_frame_*.jpg)
matching the exact evaluation protocol from Phase 10B-2.
Runs both the original model (backup_pre10c) and the EnsembleDetector.
"""

import os, sys, json, glob, datetime, hashlib
import numpy as np, cv2

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

MODEL_DIR    = os.path.join(BASE_DIR, "models", "saved", "advanced")
ORIG_MODEL   = os.path.join(MODEL_DIR, "advanced_attention_best.keras")
BACKUP_MODEL = os.path.join(MODEL_DIR, "advanced_attention_best_backup_pre10c.keras")
GEN_MODEL    = os.path.join(MODEL_DIR, "advanced_attention_generalized.keras")
FACES_REAL   = os.path.join(BASE_DIR, "dataset", "faces", "real")
FACES_FAKE   = os.path.join(BASE_DIR, "dataset", "faces", "fake")
REPORTS_DIR  = os.path.join(BASE_DIR, "reports")

THRESHOLD = 0.080

# Maps: video filename --> (ground_truth, face-crop prefix in faces/ dir)
VIDEOS = {
    "866.mp4":     ("REAL", "face_866_frame_",     FACES_REAL),
    "878.mp4":     ("REAL", "face_878_frame_",     FACES_REAL),
    "481.mp4":     ("REAL", "face_481_frame_",     FACES_REAL),
    "599.mp4":     ("REAL", "face_599_frame_",     FACES_REAL),
    "866_878.mp4": ("FAKE", "face_866_878_frame_", FACES_FAKE),
    "878_866.mp4": ("FAKE", "face_878_866_frame_", FACES_FAKE),
    "481_469.mp4": ("FAKE", "face_481_469_frame_", FACES_FAKE),
    "599_585.mp4": ("FAKE", "face_599_585_frame_", FACES_FAKE),
}

BASELINE = {
    "866.mp4":     {"b2_verdict": "DEEPFAKE", "b2_fake_prob": 0.9209, "b2_correct": False},
    "878.mp4":     {"b2_verdict": "REAL",     "b2_fake_prob": 0.2150, "b2_correct": True},
    "481.mp4":     {"b2_verdict": "REAL",     "b2_fake_prob": 0.1396, "b2_correct": True},
    "599.mp4":     {"b2_verdict": "REAL",     "b2_fake_prob": 0.1601, "b2_correct": True},
    "866_878.mp4": {"b2_verdict": "DEEPFAKE", "b2_fake_prob": 0.9444, "b2_correct": True},
    "878_866.mp4": {"b2_verdict": "DEEPFAKE", "b2_fake_prob": 0.9497, "b2_correct": True},
    "481_469.mp4": {"b2_verdict": "DEEPFAKE", "b2_fake_prob": 0.7102, "b2_correct": True},
    "599_585.mp4": {"b2_verdict": "DEEPFAKE", "b2_fake_prob": 0.8683, "b2_correct": True},
}


import tensorflow as tf

def load_model_safe(path, name):
    print(f"  Loading {name}...")
    m = tf.keras.models.load_model(path)
    print(f"  {name} loaded OK.")
    return m


def get_face_crops(prefix, face_dir, max_crops=30):
    """Return sorted face crop images for this video prefix."""
    pattern = os.path.join(face_dir, prefix + "*.jpg")
    files   = sorted(glob.glob(pattern))
    if not files:
        pattern = os.path.join(face_dir, prefix + "*.png")
        files   = sorted(glob.glob(pattern))
    files = files[:max_crops]
    imgs  = []
    for f in files:
        img = cv2.imread(f)
        if img is not None:
            imgs.append(img)
    return imgs


def preprocess(img, size=(224, 224)):
    rgb     = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR)
    return np.expand_dims(resized.astype(np.float32), axis=0)


def eval_video_single(model, face_crops, threshold=THRESHOLD):
    """Evaluate a list of face crops with a single model. Returns (mean_fake_prob, verdict)."""
    fake_probs = []
    for crop in face_crops:
        arr  = preprocess(crop)
        raw  = float(model.predict(arr, verbose=0)[0][0])  # real probability
        fake = 1.0 - raw
        fake_probs.append(fake)
    mean_fake = float(np.mean(fake_probs))
    # Video-level: mean real_prob vs threshold
    mean_real = 1.0 - mean_fake
    verdict   = "REAL" if mean_real >= threshold else "DEEPFAKE"
    return mean_fake, verdict, len(face_crops)


def eval_video_ensemble(orig_model, gen_model, face_crops, threshold=THRESHOLD):
    """Evaluate with per-frame ensemble voting, then majority decision."""
    GEN_REAL_THRESHOLD = 0.20   # current threshold — we'll also show scores to tune
    frame_labels = []
    p_origs, p_gens = [], []

    for crop in face_crops:
        arr    = preprocess(crop)
        p_orig = float(orig_model.predict(arr, verbose=0)[0][0])   # real prob
        p_gen  = float(gen_model.predict(arr,  verbose=0)[0][0])   # real prob
        p_origs.append(p_orig)
        p_gens.append(p_gen)

        # Same voting logic as EnsembleDetector
        gen_says_real  = p_gen  >= GEN_REAL_THRESHOLD
        orig_says_fake = p_orig < threshold

        if gen_says_real:
            if p_orig < 0.02:
                label = "FAKE"
            else:
                label = "REAL"
        elif orig_says_fake:
            label = "FAKE"
        else:
            label = "SUSPICIOUS"
        frame_labels.append(label)

    real_count = frame_labels.count("REAL")
    fake_count = frame_labels.count("FAKE") + frame_labels.count("SUSPICIOUS")
    verdict    = "REAL" if real_count > fake_count else "DEEPFAKE"
    mean_fake  = float(np.mean([1.0 - p for p in p_origs]))

    return mean_fake, verdict, len(face_crops), float(np.mean(p_origs)), float(np.mean(p_gens))


def run():
    print("=" * 70)
    print("PHASE 10D-v2 -- ENSEMBLE REGRESSION EVAL ON FACE CROPS")
    print("=" * 70)
    ts = datetime.datetime.utcnow().isoformat()

    # --------------------------------------------------------
    # Load models
    # --------------------------------------------------------
    print("\n[1] Loading models")
    backup = load_model_safe(BACKUP_MODEL, "backup (pre-10C, Phase 10B-2 baseline)")
    orig   = load_model_safe(ORIG_MODEL,   "orig (post-10C)")
    gen    = load_model_safe(GEN_MODEL,    "gen (generalized)")

    # --------------------------------------------------------
    # Per-video evaluation
    # --------------------------------------------------------
    print("\n[2] Evaluating 8 protected videos on face crops")
    print("-" * 70)
    print(f"  {'File':<20} {'GT':<6} {'B2 verdict':<12} | "
          f"{'Backup':<12} {'Orig10C':<12} {'Ensemble':<12}")
    print("  " + "-" * 68)

    results = {}
    backup_correct, orig_correct, ens_correct = 0, 0, 0
    fp_fixed_backup, fp_fixed_orig, fp_fixed_ens = False, False, False

    for fname, (gt, prefix, face_dir) in VIDEOS.items():
        crops = get_face_crops(prefix, face_dir)
        b     = BASELINE[fname]

        if not crops:
            print(f"  {fname:<20} -- NO FACE CROPS FOUND (prefix={prefix})")
            results[fname] = {"error": "no_face_crops"}
            continue

        expected = "REAL" if gt == "REAL" else "DEEPFAKE"

        mf_bk,  v_bk,  n_bk  = eval_video_single(backup, crops)
        mf_orig, v_orig, n_orig = eval_video_single(orig, crops)
        mf_ens, v_ens, n_ens, mp_orig, mp_gen = eval_video_ensemble(orig, gen, crops)

        ok_bk  = (v_bk  == expected)
        ok_orig = (v_orig == expected)
        ok_ens = (v_ens == expected)

        if ok_bk:  backup_correct += 1
        if ok_orig: orig_correct  += 1
        if ok_ens:  ens_correct   += 1

        if fname == "866.mp4":
            fp_fixed_backup = ok_bk
            fp_fixed_orig   = ok_orig
            fp_fixed_ens    = ok_ens

        bk_str  = f"{v_bk:<6} fp={mf_bk:.3f}"
        orig_str = f"{v_orig:<6} fp={mf_orig:.3f}"
        ens_str = f"{v_ens:<6} fp={mf_ens:.3f}"

        print(f"  {fname:<20} {gt:<6} {b['b2_verdict']:<12} | "
              f"{'OK' if ok_bk else 'FAIL'} {bk_str:<11}  "
              f"{'OK' if ok_orig else 'FAIL'} {orig_str:<11}  "
              f"{'OK' if ok_ens else 'FAIL'} {ens_str:<11}")

        results[fname] = {
            "gt": gt, "expected": expected, "n_crops": n_bk,
            "backup":  {"verdict": v_bk,  "mean_fake": round(mf_bk, 4),  "correct": ok_bk},
            "orig10c": {"verdict": v_orig, "mean_fake": round(mf_orig, 4), "correct": ok_orig},
            "ensemble": {"verdict": v_ens, "mean_fake": round(mf_ens, 4), "correct": ok_ens,
                         "mean_p_orig": round(mp_orig, 4), "mean_p_gen": round(mp_gen, 4)},
        }

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    n = len([v for v in results.values() if "error" not in v])
    print(f"  {'Model':<30} {'Correct':>8}  {'866 FP Fixed':>14}")
    print(f"  {'-'*55}")
    print(f"  {'Backup  (Phase 10B-2 baseline)':<30} {backup_correct}/{n:>5}  {'YES' if fp_fixed_backup else 'NO':>14}")
    print(f"  {'Orig10C (post-retrain)':<30} {orig_correct}/{n:>5}  {'YES' if fp_fixed_orig else 'NO':>14}")
    print(f"  {'Ensemble (Orig10C + Gen)':<30} {ens_correct}/{n:>5}  {'YES' if fp_fixed_ens else 'NO':>14}")

    # Find which ensemble model gives best result
    best_n = max(backup_correct, orig_correct, ens_correct)
    recommendation = []
    if backup_correct == best_n:
        recommendation.append("Backup (pre-10C model)")
    if orig_correct == best_n:
        recommendation.append("Orig10C model alone")
    if ens_correct == best_n:
        recommendation.append("EnsembleDetector")
    print(f"\n  Best model(s): {', '.join(recommendation)} ({best_n}/{n})")

    # Identify regressions in ensemble vs backup
    ens_regressions = []
    for fname, r in results.items():
        if "error" in r: continue
        if r["backup"]["correct"] and not r["ensemble"]["correct"]:
            ens_regressions.append(fname)
    if ens_regressions:
        print(f"  Ensemble regressions vs backup: {ens_regressions}")

    # --------------------------------------------------------
    # Save report
    # --------------------------------------------------------
    report = {
        "phase": "10D-v2", "timestamp": ts,
        "eval_method": "face_crops",
        "backup_correct": backup_correct, "orig_correct": orig_correct,
        "ens_correct": ens_correct, "total": n,
        "fp_866_fixed": {"backup": fp_fixed_backup, "orig": fp_fixed_orig, "ens": fp_fixed_ens},
        "ens_regressions_vs_backup": ens_regressions,
        "videos": results,
    }
    out = os.path.join(REPORTS_DIR, "phase10d_v2_face_crop_eval.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Report: {out}")
    return report


if __name__ == "__main__":
    run()
