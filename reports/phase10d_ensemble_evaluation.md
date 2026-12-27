# Phase 10D — EnsembleDetector Regression Evaluation

> Evaluation date: 2026-10-06T15:38:19.233554
> Orig model: `advanced_attention_best.keras`
> Gen model:  `advanced_attention_generalized.keras`
> Threshold: `0.08` (REAL if real_probability >= 0.08)
> Architecture: EfficientNetB0-Ensemble (orig + generalized)

---

## Model Integrity

| Field | Value |
|---|---|
| Orig SHA-256 | `BC4D640EFEB133B3541B5AD3C25481E8...` |
| Orig SHA Verified | ❌ MISMATCH |
| Gen SHA-256 | `75608D6B531223DF2163768D7A92FB59...` |

---

## Video-Level Results (8 Protected Videos)

| Filename | Ground Truth | B2 Verdict | 10D Verdict | Mean Fake Prob | Δ vs B2 | Status |
|---|---|---|---|---|---|---|
| `866.mp4` | REAL | DEEPFAKE | REAL | 0.3772 | -0.5437 | CORRECT |
| `878.mp4` | REAL | REAL | REAL | 0.3158 | +0.1008 | CORRECT |
| `481.mp4` | REAL | REAL | DEEPFAKE | 0.8186 | +0.6790 | WRONG |
| `599.mp4` | REAL | REAL | DEEPFAKE | 0.7974 | +0.6373 | WRONG |
| `866_878.mp4` | FAKE | DEEPFAKE | REAL | 0.3510 | -0.5934 | WRONG |
| `878_866.mp4` | FAKE | DEEPFAKE | REAL | 0.5459 | -0.4038 | WRONG |
| `481_469.mp4` | FAKE | DEEPFAKE | DEEPFAKE | 0.8455 | +0.1353 | CORRECT |
| `599_585.mp4` | FAKE | DEEPFAKE | DEEPFAKE | 0.9434 | +0.0751 | CORRECT |

---

## Summary

| Metric | Value |
|---|---|
| Total videos | 8 |
| **Correct** | **4/8** |
| Phase 10B-2 score | 7/8 |
| REAL correct | 2/4 |
| FAKE correct | 2/4 |
| **866.mp4 FP fixed** | **YES** |
| Regressions vs 10B-2 | 4 |

## **PHASE 10D STATUS: FAIL**

### Regressions Introduced

- `481.mp4` (was correct in 10B-2, now wrong)
- `599.mp4` (was correct in 10B-2, now wrong)
- `866_878.mp4` (was correct in 10B-2, now wrong)
- `878_866.mp4` (was correct in 10B-2, now wrong)