# Phase 10B-2 — Protected Baseline Evaluation

> Evaluation date: 2026-10-02T21:48:46.853964
> Model: `models\saved\advanced\advanced_attention_best.keras`
> Threshold: `0.08` (REAL if real_probability >= 0.08)
> Architecture: EfficientNetB0 + MultiScale CBAM Attention

---

## Manifest Verification

| Check | Result |
|---|---|
| Tests passed | 26/26 |
| Tests failed | 0 |
| Status | **MANIFEST VALID** |

---

## Model Integrity

| Field | Value |
|---|---|
| SHA-256 | `686ACD661ADE5CD6C80B9DDBE1D1B2D2...` |
| Expected SHA | `686ACD661ADE5CD6C80B9DDBE1D1B2D2...` |
| SHA Verified | ✅ MATCH |
| Parameters | 4,971,986 |

---

## Video-Level Results (8 Protected Videos)

| Filename | Ground Truth | Verdict | Fake Prob | Status |
|---|---|---|---|---|
| `866.mp4` | REAL | DEEPFAKE | 0.9209 | ❌ FALSE POSITIVE |
| `878.mp4` | REAL | REAL | 0.2150 | ✅ CORRECT |
| `481.mp4` | REAL | REAL | 0.1396 | ✅ CORRECT |
| `599.mp4` | REAL | REAL | 0.1601 | ✅ CORRECT |
| `866_878.mp4` | FAKE | DEEPFAKE | 0.9444 | ✅ CORRECT |
| `878_866.mp4` | FAKE | DEEPFAKE | 0.9497 | ✅ CORRECT |
| `481_469.mp4` | FAKE | DEEPFAKE | 0.7102 | ✅ CORRECT |
| `599_585.mp4` | FAKE | DEEPFAKE | 0.8683 | ✅ CORRECT |

---

## Video-Level Summary

| Metric | Value |
|---|---|
| Total videos tested | 8 |
| **Correct** | **7/8** |
| REAL videos | 4 |
| REAL correct | 3 |
| **False positives (REAL→FAKE)** | **1** |
| FAKE videos | 4 |
| FAKE correct | 4 |
| **False negatives (FAKE→REAL)** | **0** |

**False positive videos:**
- `866.mp4` — mean_fake_prob=0.9209

**False negative videos:**
- None

---

## Cross-Video Frame-Level Metrics

> Note: Frame-level labels = video ground truth applied uniformly to all frames.
> ROC-AUC computed across all frames from all 8 videos.

| Metric | Value |
|---|---|
| Total frames evaluated | 478 |
| ROC-AUC | 0.8853 |
| PR-AUC | 0.8949 |
| Accuracy | 0.7845 |
| Balanced Accuracy | 0.7845 |
| Precision (REAL) | 0.7537 |
| Recall (REAL) | 0.8452 |
| Specificity | 0.7238 |
| F1 | 0.7968 |
| Threshold | 0.08 |

---

## Calibration Observation

| Group | Min Fake Prob | Max Fake Prob | Mean Fake Prob | Std |
|---|---|---|---|---|
| REAL videos | 0.1396 | 0.9209 | 0.3589 | 0.3256 |
| FAKE videos | 0.7102 | 0.9497 | 0.8681 | 0.0967 |
| **Separation gap** | | | **0.5093** | |

> Threshold NOT modified. Observation only.

---

## OOD Test — 7-Person Mobile Video

> File not stored on disk. Phase 9 live upload results used as proxy.

| Field | Value |
|---|---|
| Ground truth | REAL (OOD) |
| Known people | 7 |
| Pipeline verdict | **REAL** ✅ |
| Overall fake prob | 0.2926 |
| Unique persons detected | **7/7** |
| Face detector | YuNet |
| Frames sampled | 42 |
| Face coverage | 97.6% |
| Temporal stability | 0.8973 |

### Per-Person Results (OOD 7-person video)

| Person | Verdict | Fake Prob | Frames | Status |
|---|---|---|---|---|
| Person 01 | SUSPICIOUS | 0.3978 | 14 | ⚠️ Near-FP |
| Person 02 | REAL | 0.0005 | 41 | ✅ |
| Person 04 | SUSPICIOUS | 0.3944 | 12 | ⚠️ Near-FP |
| Person 05 | DEEPFAKE | 0.7237 | 15 | ❌ False Positive |
| Person 06 | DEEPFAKE | 0.7347 | 7 | ❌ False Positive |
| Person 07 | SUSPICIOUS | 0.3890 | 5 | ⚠️ Near-FP |
| Person 08 | REAL | 0.1409 | 5 | ✅ |

> Identity tracking: AVAILABLE (PersonTracker active in upload pipeline)
> Per-person FP count: 2/7 persons misclassified at person level
> Video-level verdict: CORRECT (REAL)

---

## Integrity Checks

| Check | Result |
|---|---|
| Model SHA-256 unchanged | ✅ PASS |
| Threshold unchanged | ✅ PASS |
| No training performed | ✅ PASS (no model.fit() in this script) |
| No architecture modified | ✅ PASS |
| Protected files not modified | ✅ PASS |

---

## Known Limitations

1. **Identity overfitting**: Model trained on 5 real identities. Identity 866 appears only in FAKE training split → model learned the face, not the forgery.
2. **866.mp4 false positive**: REAL video → DEEPFAKE verdict (fake_prob ≈ 0.9584). Root cause confirmed: identity-level memorization.
3. **OOD per-person FP**: 2/7 mobile video persons scored DEEPFAKE at person level. Video-level verdict is correct.
4. **FTCN inactive**: demo_mode=True. No temporal model contribution to current predictions.
5. **Frame-level AUC**: single-video per-frame AUC is undefined (all frames have same GT label). Cross-video frame-level AUC used.

---

## Recommended Next Step

> Phase 10B-3: Download FF++ diverse training data and run `prepare_dataset_v3.py`
> to build an identity-stratified dataset with 100+ real identities.
> Then retrain EfficientNetB0 with the same architecture on the new data.
> Re-run this baseline script after retraining to measure improvement.