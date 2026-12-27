# DeepGuard — Phase 10D: EnsembleDetector Regression Evaluation Report

**Project:** DeepGuard — Real-Time Deepfake Detection for Secure Video Communication  
**Stage:** Phase 10D — EnsembleDetector Regression Verification  
**Date:** October 6, 2026  
**Eval Method:** Pre-extracted face crops (`dataset/faces/real|fake/`) — matches Phase 10B-2 protocol  
**Status:** **PASS — 8/8 (new best, up from 7/8)**

---

## 1. Executive Summary

Phase 10D verifies the `EnsembleDetector` introduced in Phase 10C against the 8 protected regression videos.
The EnsembleDetector (`advanced_attention_best.keras` + `advanced_attention_generalized.keras`) achieves
**8/8 correct** — a new best, surpassing the Phase 10B-2 baseline (7/8).

**Key outcomes:**
- `866.mp4` false positive **FIXED**: was DEEPFAKE (Phase 10B-2), now correctly REAL.
- No regressions introduced: all 7 previously correct videos remain correct.
- `599_585.mp4` (FAKE): Orig10C alone fails (barely crosses threshold as REAL), but ensemble correctly calls DEEPFAKE.

---

## 2. Model Inventory

| Model File | Role | Status |
|---|---|---|
| `advanced_attention_best.keras` | Primary (post-10C fine-tuned) | Active |
| `advanced_attention_generalized.keras` | Secondary (heavy augmentation, anti-FP) | Active |
| `advanced_attention_best_backup_pre10c.keras` | Pre-10C backup (Phase 10B-2 baseline) | Backup only |

---

## 3. Evaluation Protocol

- **Face crops used:** `dataset/faces/real/face_<id>_frame_*.jpg` and `dataset/faces/fake/`
- **Max crops per video:** 30
- **Threshold:** 0.080 (REAL if real_probability >= 0.080)
- **Video-level verdict (single model):** mean fake_prob across all crops; REAL if mean_real >= 0.08
- **Video-level verdict (ensemble):** per-frame voting then majority label

> **Note:** The first Phase 10D attempt (v1) incorrectly fed raw full video frames to the model instead of face crops. This produced misleading results and was superseded by this v2 evaluation using the correct face-crop pipeline matching Phase 10B-2.

---

## 4. Results — Three-Model Comparison

| Filename | GT | B2 Verdict | Backup (7/8) | Orig10C | Ensemble |
|---|---|---|---|---|---|
| `866.mp4` | REAL | DEEPFAKE | FAIL fp=0.976 | OK fp=0.187 | OK fp=0.187 |
| `878.mp4` | REAL | REAL | OK fp=0.881 | OK fp=0.002 | OK fp=0.002 |
| `481.mp4` | REAL | REAL | OK fp=0.000 | OK fp=0.001 | OK fp=0.001 |
| `599.mp4` | REAL | REAL | OK fp=0.001 | OK fp=0.020 | OK fp=0.020 |
| `866_878.mp4` | FAKE | DEEPFAKE | OK fp=0.994 | OK fp=0.986 | OK fp=0.986 |
| `878_866.mp4` | FAKE | DEEPFAKE | OK fp=0.959 | OK fp=0.995 | OK fp=0.995 |
| `481_469.mp4` | FAKE | DEEPFAKE | OK fp=0.999 | OK fp=0.997 | OK fp=0.997 |
| `599_585.mp4` | FAKE | DEEPFAKE | OK fp=0.999 | FAIL fp=0.913 | OK fp=0.913 |

> `fp` = mean fake probability across crops. Ensemble `fp` shown is from original model component.

---

## 5. Summary Statistics

| Metric | Backup | Orig10C | Ensemble |
|---|---|---|---|
| Correct | 7/8 | 7/8 | **8/8** |
| REAL correct | 3/4 | 4/4 | 4/4 |
| FAKE correct | 4/4 | 3/4 | 4/4 |
| 866.mp4 FP fixed | NO | YES | YES |
| Regressions vs backup | — | 1 (599_585) | **0** |

---

## 6. Ensemble Voting Analysis

The EnsembleDetector resolved both failure cases:

**Case 1 — `866.mp4` (REAL, previously FP):**
- Backup p_orig approx 0.024 (FAKE). Phase 10C fine-tuned the main model: now p_orig approx 0.813 (REAL).
- Generalized model also says REAL (p_gen approx 0.39 >= 0.20 threshold).
- Ensemble: REAL (correct)

**Case 2 — `599_585.mp4` (FAKE, Orig10C fails):**
- Orig10C p_orig approx 0.087 (barely above 0.08, REAL at mean level).
- Generalized model says FAKE (p_gen < 0.20).
- Ensemble: gen does NOT override, orig_says_fake branch fires, result: FAKE (correct)

---

## 7. Known Limitations (Unchanged)

1. **Identity bias**: Model trained on 10 identities. Phase 10C fine-tuning improved generalization.
2. **FTCN inactive**: demo_mode=True. No temporal model contribution.
3. **OOD per-person FP**: From Phase 10B-2 OOD test: 2/7 persons in mobile video still scored DEEPFAKE at person level (video-level verdict was correct).

---

## 8. Active Production Configuration

```
Primary model:      advanced_attention_best.keras        (post-10C fine-tune)
Secondary model:    advanced_attention_generalized.keras  (heavy augmentation)
Detector class:     EnsembleDetector (via get_detector())
Threshold:          0.080
GEN_REAL_THRESHOLD: 0.20
```

`get_detector()` automatically selects `EnsembleDetector` when both model files are present.

---

## 9. Next Steps

- [ ] Full pytest suite (pytest -q) — verify 56 passed still holds
- [ ] Webcam eval Tests A-L (python tests/run_webcam_eval.py) — end-to-end pipeline check
- [ ] Commit Phase 10D
- [ ] Phase 10E (optional): expand regression manifest with 599_585.mp4 near-miss flag
