"""
DeepGuard — Phase 10D: EnsembleDetector Regression Evaluation
==============================================================

Runs the 8 protected baseline videos through the live EnsembleDetector
(advanced_attention_best.keras + advanced_attention_generalized.keras)
and compares results against Phase 10B-2 baseline.

Key question:  Does 866.mp4 false-positive survive → get fixed?

Output:
  reports/phase10d_ensemble_evaluation.json
  reports/phase10d_ensemble_evaluation.md
"""

import os
import sys
import json
import datetime
import numpy as np
import cv2
import hashlib

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

from models.detector import get_detector, EnsembleDetector, DeepfakeDetector

# ============================================================
# PATHS
# ============================================================
MODEL_DIR    = os.path.join(BASE_DIR, "models", "saved", "advanced")
ORIG_MODEL   = os.path.join(MODEL_DIR, "advanced_attention_best.keras")
GEN_MODEL    = os.path.join(MODEL_DIR, "advanced_attention_generalized.keras")
MANIFEST     = os.path.join(BASE_DIR, "regression_manifest.json")
RAW_REAL     = os.path.join(BASE_DIR, "dataset", "raw", "real")
RAW_FAKE     = os.path.join(BASE_DIR, "dataset", "raw", "fake")
REPORTS_DIR  = os.path.join(BASE_DIR, "reports")

THRESHOLD    = 0.080
FRAMES_PER_VIDEO = 30
FRAME_STEP   = 3

# ============================================================
# Phase 10B-2 Baseline (for comparison)
# ============================================================
BASELINE = {
    "866.mp4":     {"ground_truth": "REAL", "b2_verdict": "DEEPFAKE", "b2_fake_prob": 0.9209, "b2_correct": False},
    "878.mp4":     {"ground_truth": "REAL", "b2_verdict": "REAL",     "b2_fake_prob": 0.2150, "b2_correct": True},
    "481.mp4":     {"ground_truth": "REAL", "b2_verdict": "REAL",     "b2_fake_prob": 0.1396, "b2_correct": True},
    "599.mp4":     {"ground_truth": "REAL", "b2_verdict": "REAL",     "b2_fake_prob": 0.1601, "b2_correct": True},
    "866_878.mp4": {"ground_truth": "FAKE", "b2_verdict": "DEEPFAKE", "b2_fake_prob": 0.9444, "b2_correct": True},
    "878_866.mp4": {"ground_truth": "FAKE", "b2_verdict": "DEEPFAKE", "b2_fake_prob": 0.9497, "b2_correct": True},
    "481_469.mp4": {"ground_truth": "FAKE", "b2_verdict": "DEEPFAKE", "b2_fake_prob": 0.7102, "b2_correct": True},
    "599_585.mp4": {"ground_truth": "FAKE", "b2_verdict": "DEEPFAKE", "b2_fake_prob": 0.8683, "b2_correct": True},
}

# ============================================================
# Helpers
# ============================================================

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def extract_frames(video_path, max_frames=FRAMES_PER_VIDEO, step=FRAME_STEP):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    frames = []
    idx = 0
    while len(frames) < max_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        idx += step
    cap.release()
    return frames


def score_video(detector, video_path, ground_truth):
    """Return per-video summary via frame-level inference."""
    frames = extract_frames(video_path)
    if not frames:
        return None

    fake_probs = []
    labels     = []
    for frame in frames:
        result = detector.predict(frame)
        fp = result.get("fake_probability", 0.5)
        fake_probs.append(fp)
        labels.append(result.get("label", "ERROR"))

    mean_fake = float(np.mean(fake_probs))
    # Video-level verdict: majority of frames
    real_count = labels.count("REAL")
    fake_count = labels.count("FAKE") + labels.count("SUSPICIOUS")

    # Majority vote: if > half frames say REAL, call REAL
    if real_count > fake_count:
        verdict = "REAL"
    else:
        verdict = "DEEPFAKE"

    # Map ground truth → expected verdict label
    expected = "REAL" if ground_truth == "REAL" else "DEEPFAKE"
    correct  = (verdict == expected)

    return {
        "frames_evaluated":  len(frames),
        "mean_fake_prob":    round(mean_fake, 4),
        "real_frames":       real_count,
        "fake_frames":       fake_count,
        "verdict":           verdict,
        "expected":          expected,
        "correct":           correct,
    }


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 65)
    print("PHASE 10D -- ENSEMBLE DETECTOR REGRESSION EVALUATION")
    print("=" * 65)
    ts = datetime.datetime.utcnow().isoformat()

    # --------------------------------------------------------
    # 1. Model integrity
    # --------------------------------------------------------
    print("\n[1] Model Integrity")
    orig_sha = sha256_file(ORIG_MODEL)
    gen_sha  = sha256_file(GEN_MODEL)
    print(f"  orig SHA-256: {orig_sha[:16]}...")
    print(f"  gen  SHA-256: {gen_sha[:16]}...")

    EXPECTED_ORIG_SHA = "686ACD661ADE5CD6C80B9DDBE1D1B2D275090BAF5B8C3CA7922E365E51E05B79"
    orig_sha_ok = orig_sha.upper() == EXPECTED_ORIG_SHA.upper()
    print(f"  orig SHA match: {'✅ PASS' if orig_sha_ok else '❌ FAIL (model modified!)'}")

    # --------------------------------------------------------
    # 2. Load EnsembleDetector
    # --------------------------------------------------------
    print("\n[2] Loading EnsembleDetector")
    detector = EnsembleDetector(
        original_path=ORIG_MODEL,
        generalized_path=GEN_MODEL,
        input_size=(224, 224),
        threshold=THRESHOLD
    )
    if detector.demo_mode:
        print("  [FAIL] EnsembleDetector failed to load -- aborting.")
        sys.exit(1)
    print("  [OK] Both models loaded.")
    info = detector.get_model_info()
    print(f"  Architecture: {info['architecture']}")

    # --------------------------------------------------------
    # 3. Evaluate 8 protected videos
    # --------------------------------------------------------
    print("\n[3] Evaluating 8 Protected Videos")
    print("-" * 65)

    manifest = json.load(open(MANIFEST))
    protected_filenames = manifest["protected_video_filenames"]

    video_results = {}
    correct_count = 0
    fp_fixed       = False   # Was 866.mp4 FP fixed?
    regression_broken = []   # Videos that were correct in 10B-2 but now wrong

    for fname in protected_filenames:
        baseline = BASELINE[fname]
        gt       = baseline["ground_truth"]

        if gt == "REAL":
            video_path = os.path.join(RAW_REAL, fname)
        else:
            video_path = os.path.join(RAW_FAKE, fname)

        if not os.path.exists(video_path):
            print(f"  [WARN] {fname}: NOT FOUND at {video_path}")
            video_results[fname] = {"error": "file_not_found"}
            continue

        print(f"  Evaluating {fname} (GT={gt})...")
        result = score_video(detector, video_path, gt)
        if result is None:
            print(f"  [FAIL] {fname}: failed to extract frames")
            video_results[fname] = {"error": "no_frames"}
            continue

        result["ground_truth"]   = gt
        result["b2_verdict"]     = baseline["b2_verdict"]
        result["b2_fake_prob"]   = baseline["b2_fake_prob"]
        result["b2_correct"]     = baseline["b2_correct"]
        result["filename"]       = fname

        status_icon = "✅" if result["correct"] else "❌"
        delta_fp = result["mean_fake_prob"] - baseline["b2_fake_prob"]
        delta_str = f"{delta_fp:+.4f}"
        print(f"    {status_icon} verdict={result['verdict']:8s}  "
              f"mean_fake={result['mean_fake_prob']:.4f} (Δ{delta_str})  "
              f"frames={result['frames_evaluated']}")

        if fname == "866.mp4" and result["correct"]:
            fp_fixed = True

        if baseline["b2_correct"] and not result["correct"]:
            regression_broken.append(fname)

        if result["correct"]:
            correct_count += 1

        video_results[fname] = result

    # --------------------------------------------------------
    # 4. Summary
    # --------------------------------------------------------
    total = len([v for v in video_results.values() if "error" not in v])
    real_correct = sum(1 for f, v in video_results.items()
                       if "error" not in v and BASELINE[f]["ground_truth"] == "REAL" and v["correct"])
    fake_correct = sum(1 for f, v in video_results.items()
                       if "error" not in v and BASELINE[f]["ground_truth"] == "FAKE" and v["correct"])
    real_total = sum(1 for f in video_results if "error" not in video_results[f] and BASELINE[f]["ground_truth"] == "REAL")
    fake_total = sum(1 for f in video_results if "error" not in video_results[f] and BASELINE[f]["ground_truth"] == "FAKE")

    print("\n" + "=" * 65)
    print("PHASE 10D ENSEMBLE EVALUATION — SUMMARY")
    print("=" * 65)
    print(f"  Total evaluated:       {total}/8")
    print(f"  Correct:               {correct_count}/{total}")
    print(f"  REAL correct:          {real_correct}/{real_total}")
    print(f"  FAKE correct:          {fake_correct}/{fake_total}")
    print(f"  Phase 10B-2 score:     7/8")
    print(f"  866.mp4 FP fixed:       {'YES' if fp_fixed else 'NO'}")
    print(f"  Regressions introduced: {len(regression_broken)}")
    if regression_broken:
        for r in regression_broken:
            print(f"    [WARN] {r}")

    overall_ok = (correct_count >= 7 and len(regression_broken) == 0)
    phase_result = "PASS" if overall_ok else "FAIL"
    print(f"\n  PHASE 10D STATUS: {phase_result}")

    # --------------------------------------------------------
    # 5. Save JSON report
    # --------------------------------------------------------
    report = {
        "phase":          "10D",
        "timestamp":      ts,
        "model_orig":     os.path.basename(ORIG_MODEL),
        "model_gen":      os.path.basename(GEN_MODEL),
        "orig_sha256":    orig_sha,
        "orig_sha_ok":    orig_sha_ok,
        "threshold":      THRESHOLD,
        "ensemble":       True,
        "total_videos":   total,
        "correct":        correct_count,
        "real_correct":   real_correct,
        "real_total":     real_total,
        "fake_correct":   fake_correct,
        "fake_total":     fake_total,
        "fp_866_fixed":   fp_fixed,
        "regressions":    regression_broken,
        "overall_status": phase_result,
        "videos":         video_results,
    }

    json_path = os.path.join(REPORTS_DIR, "phase10d_ensemble_evaluation.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  JSON report saved: {json_path}")

    # --------------------------------------------------------
    # 6. Save Markdown report
    # --------------------------------------------------------
    md_lines = [
        "# Phase 10D — EnsembleDetector Regression Evaluation",
        "",
        f"> Evaluation date: {ts}",
        f"> Orig model: `{os.path.basename(ORIG_MODEL)}`",
        f"> Gen model:  `{os.path.basename(GEN_MODEL)}`",
        f"> Threshold: `{THRESHOLD}` (REAL if real_probability >= {THRESHOLD})",
        f"> Architecture: EfficientNetB0-Ensemble (orig + generalized)",
        "",
        "---",
        "",
        "## Model Integrity",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Orig SHA-256 | `{orig_sha[:32]}...` |",
        f"| Orig SHA Verified | {'✅ MATCH' if orig_sha_ok else '❌ MISMATCH'} |",
        f"| Gen SHA-256 | `{gen_sha[:32]}...` |",
        "",
        "---",
        "",
        "## Video-Level Results (8 Protected Videos)",
        "",
        "| Filename | Ground Truth | B2 Verdict | 10D Verdict | Mean Fake Prob | Δ vs B2 | Status |",
        "|---|---|---|---|---|---|---|",
    ]

    for fname in protected_filenames:
        v = video_results.get(fname, {})
        if "error" in v:
            md_lines.append(f"| `{fname}` | — | — | ERROR | — | — | ❌ |")
            continue
        b = BASELINE[fname]
        delta = v["mean_fake_prob"] - b["b2_fake_prob"]
        icon  = "CORRECT" if v["correct"] else "WRONG"
        md_lines.append(
            f"| `{fname}` | {v['ground_truth']} | {b['b2_verdict']} | "
            f"{v['verdict']} | {v['mean_fake_prob']:.4f} | {delta:+.4f} | {icon} |"
        )

    md_lines += [
        "",
        "---",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total videos | {total} |",
        f"| **Correct** | **{correct_count}/{total}** |",
        f"| Phase 10B-2 score | 7/8 |",
        f"| REAL correct | {real_correct}/{real_total} |",
        f"| FAKE correct | {fake_correct}/{fake_total} |",
        f"| **866.mp4 FP fixed** | **{'YES' if fp_fixed else 'NO'}** |",
        f"| Regressions vs 10B-2 | {len(regression_broken)} |",
        "",
        f"## **PHASE 10D STATUS: {phase_result}**",
        "",
    ]

    if regression_broken:
        md_lines += ["### Regressions Introduced", ""]
        for r in regression_broken:
            md_lines.append(f"- `{r}` (was correct in 10B-2, now wrong)")

    md_path = os.path.join(REPORTS_DIR, "phase10d_ensemble_evaluation.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines))
    print(f"  MD  report saved: {md_path}")

    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
