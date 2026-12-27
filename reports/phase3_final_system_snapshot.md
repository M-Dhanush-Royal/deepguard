# DeepGuard — Phase 3.1 Final System Snapshot & Reproducibility Freeze
**Project:** DeepGuard — Real-Time Deepfake Detection for Secure Video Communication  
**Stage:** Phase 3.1 Final System Freeze & Reproducibility Snapshot  
**Date:** September 5, 2026  
**Timestamp:** `2026-09-05T17:00:00Z`  
**System Snapshot Status:** **PASS**  
**Model Freeze Status:** **PASS**  
**Database Freeze Status:** **PASS**  
**Reproducibility Status:** **PASS**  
**Ready for Final Experiments:** **YES**  

---

## 1. Executive Summary

This document establishes the definitive, immutable reproducibility baseline for DeepGuard. All neural architectures, hyperparameter weights, operating thresholds, database layers, and source code modules are frozen and cryptographically signed with SHA-256 fingerprints.

---

## 2. Production Environment & Hardware Specifications

| Component | Specification |
|:---|:---|
| **Operating System** | `Windows-10-10.0.26200-SP0` |
| **Python Version** | `3.10.11` |
| **CPU Architecture** | `Intel64 Family 6 Model 183 Stepping 1, GenuineIntel` (16 Logical Cores) |
| **System Memory (RAM)** | `15.69 GB` (Available: `1.98 GB`) |
| **GPU Acceleration** | `CPU Only (Intel oneDNN active)` |
| **TensorFlow** | `v2.19.0` |
| **OpenCV** | `v4.11.0` |
| **NumPy** | `v2.1.3` |
| **SQLAlchemy** | `v2.0.52` |
| **Psycopg2** | `v2.9.12 (dt dec pq3 ext lo64)` |
| **PyMySQL** | `v1.4.6` |
| **Flask** | `v3.1.0` |

---

## 3. Database Architecture Freeze

### Production Database (Supabase PostgreSQL 17.6)
- **Engine:** Supabase PostgreSQL 17.6 via Supavisor Transaction Pooler (`port 6543`)
- **Connection Management:** SQLAlchemy `NullPool` (eliminates client starvation under high concurrency)
- **Live Authoritative Rows:** **1,339 records**
  - `users`: 54 (MIN=1, MAX=59, next identity=60)
  - `videos`: 86 (MIN=1, MAX=86, next identity=87)
  - `detections`: 455 (MIN=525, MAX=1055, next identity=1056)
  - `detection_results`: 474 (MIN=832, MAX=1334, next identity=1335)
  - `evidence_frames`: 12 (MIN=32, MAX=56, next identity=57)
  - `incident_reports`: 254 (MIN=1, MAX=280, next identity=281)
  - `call_history`: 4 (MIN=1, MAX=4, next identity=5)
  - `reports`: 0
  - `system_logs`: 0
- **Security & Storage:** Row Level Security (RLS) active; buckets `deepguard-evidence`, `deepguard-videos`, and `deepguard-reports` provisioned.

### Rollback Database (MySQL 8.x)
- **Engine:** MySQL 8.x / MariaDB (`localhost:3306/deepguard`)
- **Status:** **INTACT, UNMODIFIED, & PRESERVED**
- **Instant Rollback Toggle:** `USE_MYSQL=1` in environment or `.env`.

---

## 4. Model Registry & Algorithmic Parameters Freeze

### Production Neural Model
- **Model Tag:** `advanced_attention_best`
- **Architecture:** EfficientNetB0 + Spatial/Channel CBAM Attention
- **Weights Path:** `models/saved/advanced/advanced_attention_best.keras`
- **Operating Threshold:** **`0.080`** (Real-Probability Convention: `raw >= 0.080` → Real, `< 0.080` → Fake)
- **SHA-256 Checksum:** `686ACD661ADE5CD6C80B9DDBE1D1B2D275090BAF5B8C3CA7922E365E51E05B79`
- **Validation Status:** **PASS (FROZEN)**

### Baseline Neural Model
- **Model Tag:** `phase8c_source_generalized_fixed_best`
- **Architecture:** EfficientNetB0 Backbone
- **Weights Path:** `models/saved/deepfake_efficientnetb0_phase8c_source_generalized_fixed_best.keras`
- **Operating Threshold:** **`0.034`**
- **SHA-256 Checksum:** `B790CB138B9217B0BDC2FAFD613D86333DA0F0A2F7CE59F985E4A34DEFCE7BF6`
- **Validation Status:** **PASS (FROZEN)**

### Frozen Algorithmic Hyperparameters
- **Input Dimensions:** `224x224x3` (RGB normalized `[0, 1]`)
- **Face Confidence Threshold:** `0.50`
- **Temporal Analysis Window:** `5 frames` (minimum required: `3 frames`)
- **Uncertainty Interval:** `[0.024, 0.114]`
- **Verdict Engine Boundaries:**
  - `REAL`: `fake_prob < 0.10`
  - `SUSPICIOUS`: `0.10 <= fake_prob < 0.40`
  - `DEEPFAKE`: `fake_prob >= 0.40`
- **Temporal Consistency Thresholds:** High = `0.85`, Low = `0.50`
- **Composite Risk Calculation Weights:**
  - Fake Probability: `50%` (`0.50`)
  - Temporal Inconsistency: `25%` (`0.25`)
  - Uncertainty Penalty: `15%` (`0.15`)
  - Multi-Face Disparity: `10%` (`0.10`)
- **Risk Tiers:** Low `< 0.20`, Medium `0.20–0.45`, High `0.45–0.70`, Critical `>= 0.70`

---

## 5. Cryptographic Artifact Manifest (SHA-256)

| Artifact Path | SHA-256 Checksum |
|:---|:---|
| `config.py` | `199531097CB55F318B6DD168583A55357FBB671236F8EDEACD95A0FC0C9BE4D5` |
| `app.py` | `4679F6D7189BFB515D5917DE516EA942248042826BA150291569A70F71822CDA` |
| `migrate_schema.py` | `EE7DAB4D8A2DAE3F8E283A221082E7FCA51076DD14E71D676706DFD42524DA6C` |
| `models/models.py` | `1B3F53A20EB833AF0567D413F09E8B370857F270B5970A4C5DB850845359E806` |
| `models/detector.py` | `2456EE62FFA45AA1E3ED5DFAAEC00B77559BC026A1FAFA1F2B9C1128E8AC5D4C` |
| `models/face_extractor.py` | `229679AC4B4376D0AE1FD2A6EF7B2CBF6E19D4ABEA837FB4FF31EE0C543EAB2E` |
| `models/face_tracker.py` | `341F490FBB88B8E6376D1E9628A323A0DB6D23CE5581A79DE977F84E32EEF495` |
| `models/temporal_analyzer.py` | `38F0F2F3F9EE6A052442CE80BE8FA8B1FA193F48576E49CD1F9F7395230FD2D4` |
| `models/verdict_engine.py` | `DB5C93BCB992FCFB073D05B676A3680AEB74603C43FB56D9BCE388F997A157B6` |
| `models/risk_assessor.py` | `53FF59F81172C5E33C8DB6E0AC17EF96A86B53165262C754DC16F13E477EEBEB` |
| `routes/api.py` | `45955997E773BCEBF5527FE6955094C50A6C77FB112D99C8EE474375484AE3F1` |
| `routes/auth.py` | `AB23960BB917514DF35A6B4794CA2E7832B5260F3F45F312B5057C15136CC93F` |
| `routes/socket_events.py` | `157FCD4368AF423483578807A5E33B5055E133A9D2AB1DC56361DAC4675EC66F` |
| `routes/views.py` | `64D8A98F787B2A572606522698A2F7384E7D5CD1D3FCD37E97A8FE0868EB61C3` |
| `utils/helpers.py` | `16934EE4838BC1394CE87A4098EB4FC63926F7A5730D5B9F5FC0F19FA3E26B98` |
| `utils/security.py` | `AD1141F8A4BC49EDC9D59EC776160E09723AB594155D74E6B7934C62E09973DF` |
| `models/saved/advanced/advanced_attention_best.keras` | `686ACD661ADE5CD6C80B9DDBE1D1B2D275090BAF5B8C3CA7922E365E51E05B79` |
| `models/saved/deepfake_efficientnetb0_phase8c_source_generalized_fixed_best.keras` | `B790CB138B9217B0BDC2FAFD613D86333DA0F0A2F7CE59F985E4A34DEFCE7BF6` |
| `reports/supabase_phase2b_data_migration.sql` | `3603B94BF2358BC85279B63607F304A96F6C128EA2BFB57942C25A8FA61CFB62` |
| `reports/supabase_schema_provisioning.sql` | `6FE6A137DD704AEB087696E99467BF70527040F36BB38C5372A60D439AF6F684` |

---

## 6. Verification & Quality Gates

- **`python -m compileall -q .`:** **0 errors**
- **`pytest -q`:** **56 passed (100% test pass rate)**
- **Application Cutover:** **ACTIVE (Supabase PostgreSQL)**
- **Rollback Mechanism:** **READY & VERIFIED**
- **Binary File Assets:** **PRESERVED IN LOCAL STORAGE**

---

```
============================================================
DEEPGUARD PHASE 3.1 FINAL SNAPSHOT RESULT
============================================================
SYSTEM SNAPSHOT = PASS
MODEL FREEZE = PASS
DATABASE FREEZE = PASS
REPRODUCIBILITY = PASS
READY FOR FINAL EXPERIMENTS = YES
============================================================
```
