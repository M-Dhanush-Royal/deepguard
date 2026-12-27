# DeepGuard — Real-Time Deepfake Detection for Secure Video Communication

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.1.0-green.svg)](https://flask.palletsprojects.com)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19.0-orange.svg)](https://tensorflow.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0-red.svg)](https://pytorch.org)
[![Tests](https://img.shields.io/badge/tests-98%20passing-brightgreen.svg)](#testing)
[![Regression](https://img.shields.io/badge/regression-8%2F8-brightgreen.svg)](#regression-baseline)
[![Database](https://img.shields.io/badge/database-Supabase%20PostgreSQL%20%2F%20SQLite%20Fallback-3ECF8E.svg)](https://supabase.com)

---

## Overview

**DeepGuard** is a full-stack real-time deepfake detection platform built for secure video communication. It combines an EfficientNet-B0 + CBAM spatial ensemble (`0.60 * advanced_attention_ffpp.keras + 0.40 * advanced_attention_v3.keras`, weighted log-odds fusion) and an advisory 3D-ResNet FTCN temporal backbone with a multi-stage forensic pipeline for live webcam streams, video calls, and uploaded video files.

> **Research context:** Built as part of an IEEE project on deepfake detection in secure video communication. On identity-isolated evaluation (`reports/ensemble_ffpp_v3_benchmark.json`), the active `ffpp + v3` (`60/40` log-odds) ensemble achieves **0.9654 OOD frame ROC-AUC** (`736` unseen frames, `0.9388` webcam-sim ROC-AUC), **93.5% video accuracy** across `46` unseen OOD videos (`100%` real, `87.0%` fake at `fake>=0.55`), **8/8 protected baseline**, **11/11 upload baseline+eval clips**, and **12/12 live webcam eval**. On the broader `20`-video raw set it passes **19/20** (`469_481.mp4` missed at `fake_prob=0.1643`). Real-world detection is probabilistic, not 100% guaranteed under unseen generators or extreme compression.

---

## Key Features

| Feature | Details |
|---|---|
| **Live Webcam Analysis** | Real-time frame-by-frame detection with temporal consistency tracking |
| **Video Upload Analysis** | Full video forensics with sliding-window temporal analysis |
| **Video Call Integration** | WebRTC + SocketIO deepfake detection during live calls |
| **Multi-Person Tracking** | Independent deepfake scores per tracked person (IoU tracker) |
| **Temporal Consistency** | Frame-to-frame flip rate and probability variance analysis |
| **Verdict Engine** | Three-tier verdict: `REAL` / `SUSPICIOUS` / `DEEPFAKE` |
| **Risk Assessment** | Weighted composite score: fake + temporal + uncertainty + multi-face |
| **Forensic Evidence** | Auto-capture of suspicious frames with metadata |
| **Security Alerts** | Real-time buzzer + UI alerts on CRITICAL/HIGH risk |
| **Incident Reports** | Persistent incident logs with JSONB forensic payloads |
| **Google OAuth 2.0** | Single sign-on via Google (OpenID Connect via Authlib) |
| **Supabase PostgreSQL** | Cloud-hosted primary database with automatic local SQLite fallback (`instance/deepguard.db`) and MySQL rollback |

---

## Architecture

```
Browser (Webcam / Upload / Video Call)
           |
    Flask REST API + SocketIO
           |
    ┌──────┴──────────────────┐
    |  FaceDetector (YuNet)   |   OpenCV YuNet ONNX + 0.15 margin crop
    |  EnsembleDetector       |   0.60 ffpp + 0.40 v3 (log-odds fusion)
    |  FTCNDetector (advisory)|   3D ResNet-18 temporal clip scoring
    |  FaceTracker (IoU)      |   Per-person multi-face tracking
    |  TemporalAnalyzer       |   Sliding-window consistency scoring
    └──────┬──────────────────┘
           |
    VerdictEngine  →  REAL / SUSPICIOUS / DEEPFAKE
    RiskAssessor   →  LOW / MEDIUM / HIGH / CRITICAL
           |
    Supabase PostgreSQL  (auto SQLite fallback: instance/deepguard.db; MySQL rollback)
```

---

## Decision Thresholds (Frozen — Do Not Modify)

```python
DETECTION_THRESHOLD  = 0.080   # P(real) < 0.080 → FAKE signal from model
VERDICT_REAL_MAX     = 0.10    # fake_prob < 0.10  → REAL verdict
VERDICT_FAKE_MIN     = 0.55    # fake_prob >= 0.55 → DEEPFAKE verdict
# 0.10 <= fake_prob < 0.55     → SUSPICIOUS verdict

# Risk formula weights
RISK_W_FAKE        = 0.50
RISK_W_TEMPORAL    = 0.25
RISK_W_UNCERTAINTY = 0.15
RISK_W_MULTIFACE   = 0.10
```

---

## Project Structure

```
realtimedeepfake/
├── app.py                   # Flask application factory
├── config.py                # All configuration (thresholds, DB, paths)
├── requirements.txt         # Production dependencies
├── .env.example             # Environment variable template
├── migrate_schema.py        # DB schema migration utility
├── pytest.ini               # Pytest configuration
│
├── models/                  # Detection pipeline
│   ├── detector.py          # EnsembleDetector (ffpp + v3 60/40 log-odds, orig+gen fallback)
│   ├── face_extractor.py    # Face detection + video analysis
│   ├── face_detector.py     # YuNet / DNN / Haar face detector
│   ├── face_tracker.py      # Multi-person IoU tracker
│   ├── temporal_analyzer.py # Sliding-window temporal consistency
│   ├── verdict_engine.py    # Three-tier verdict engine
│   ├── risk_assessor.py     # Weighted composite risk scorer
│   ├── ftcn_detector.py     # FTCN 3D-ResNet temporal model (Phase 10G)
│   ├── models.py            # SQLAlchemy ORM models
│   └── saved/               # Trained model weights
│
├── routes/
│   ├── api.py               # REST API endpoints
│   ├── auth.py              # Authentication + Google OAuth 2.0
│   ├── views.py             # Page rendering routes
│   └── socket_events.py     # WebRTC + SocketIO event handlers
│
├── templates/               # 13 Jinja2 HTML templates
├── static/css/              # 9 CSS stylesheets
├── static/js/               # 11 JavaScript modules
│
├── tests/                   # 98 pytest tests
│   └── run_webcam_eval.py   # Live webcam eval A-L (12/12 PASS)
│
├── train/                   # Training scripts (IEEE reproducibility)
├── reports/                 # Audit + migration reports
└── utils/                   # helpers.py, security.py
```

---

## Setup & Installation

### Prerequisites
- Python 3.10+
- [Supabase](https://supabase.com) project (or local MySQL for rollback)
- Google Cloud OAuth 2.0 credentials (optional)

### 1. Clone & Install
```bash
git clone <repo-url>
cd realtimedeepfake
pip install -r requirements.txt
```

### 2. Configure Environment
```bash
cp .env.example .env
# Edit .env:
#   SECRET_KEY           - strong random key
#   SUPABASE_DB_URL      - Supabase transaction pooler connection string
#   GOOGLE_CLIENT_ID     - Google OAuth client ID
#   GOOGLE_CLIENT_SECRET - Google OAuth client secret
```

### 3. Initialize Database
```bash
python migrate_schema.py
```

### 4. Run
```bash
python app.py
# → http://localhost:5001
```

### 5. MySQL Rollback (instant, no code changes)
```bash
USE_MYSQL=1 python app.py
```

---

## Testing

```bash
# Full suite (97 tests)
python -m pytest -q

# Targeted
python -m pytest tests/test_webcam_ui.py -v           # Webcam UI (3 tests)
python -m pytest tests/test_google_oauth.py -v        # Google OAuth (8 tests)
python -m pytest tests/test_system_verification.py -v # System health (4 tests)
python -m pytest tests/test_dashboard_ui.py -v        # Dashboard UI (3 tests)

# Live webcam pipeline eval A-L (requires dataset/)
python tests/run_webcam_eval.py

# Regression manifest integrity (26/26 valid)
python verify_regression_manifest.py
```

### Latest Verification Summary

| Suite | Result |
|---|---|
| `pytest -q` | **98 passed** (0 failed) |
| Live webcam eval (`tests/run_webcam_eval.py`) | **12/12 PASS** (including 30/30 continuous REAL frames) |
| Upload baseline + eval clips (`analyze_video_v2`) | **11/11** (`6/6` REAL, `5/5` DEEPFAKE) |
| OOD benchmark (`reports/ensemble_ffpp_v3_benchmark.json`) | **0.9654 AUC** (`93.5%` video acc @ `fake>=0.55`, `19/20` raw) |
| Regression manifest (`verify_regression_manifest.py`) | **26/26 valid** |

---

## Regression Baseline (8/8)

Protected set — permanently excluded from training/validation:

| Video | GT | Phase 10J | Note |
|---|---|---|---|
| `866.mp4` | REAL | ✅ REAL | Fixed FP in 10C |
| `878.mp4` | REAL | ✅ REAL | Stable |
| `481.mp4` | REAL | ✅ REAL | P(real) > 0.99 |
| `599.mp4` | REAL | ✅ REAL | Stable |
| `866_878.mp4` | DEEPFAKE | ✅ DEEPFAKE | fp ≈ 0.986 |
| `878_866.mp4` | DEEPFAKE | ✅ DEEPFAKE | fp ≈ 0.995 |
| `481_469.mp4` | DEEPFAKE | ✅ DEEPFAKE | fp ≈ 0.997 |
| `599_585.mp4` | DEEPFAKE | ✅ DEEPFAKE | Near-miss; ensemble required |

---

## API Reference

### Webcam
```
POST /api/analyze-frame   { "image": "data:image/jpeg;base64,..." }
POST /api/webcam/reset
```

### Upload
```
POST /api/upload   multipart/form-data (video file)
```

### Data
```
GET  /api/history
GET  /api/dashboard/stats
GET  /api/evidence/<id>
GET  /api/incidents
POST /api/incidents/<id>/report
```

### Auth
```
POST /auth/register
POST /auth/login
POST /auth/logout
GET  /auth/google           → Google OAuth redirect
GET  /auth/google/callback  → OAuth callback
GET  /auth/me               → 200 (user JSON) or 401
```

---

## Model Provenance

| Model | Role | SHA-256 | Threshold |
|---|---|---|---|
| `advanced_attention_ffpp.keras` | Active ensemble primary (`0.60` log-odds) | `C255411720E009BA18A2D7BB8D81B4D7D7CA1BA7727664E5EE71565F7D5DA71C` | 0.080 |
| `advanced_attention_v3.keras` | Active ensemble secondary (`0.40` log-odds) | `08766E531F7CE47A8BBBA0E2898290151D008C332A7BBA7463CBEF31DA21F851` | 0.080 |
| `advanced_attention_best.keras` | Legacy / fallback baseline | `BC4D640EFEB133B3541B5AD3C25481E8292E274ECCB52098AAC029A5F6A36041` | 0.080 |
| `ftcn_deepfake.pth` | Advisory 3D-ResNet temporal model | `D6A6BDC1A0D9649DAB72F79E738B8759F181C4A9FBB571B5FCFE64EC546DBB53` | — |

Verify:
```bash
python -c "import hashlib; print(hashlib.sha256(open('models/saved/advanced/advanced_attention_ffpp.keras','rb').read()).hexdigest().upper())"
```

---

## Security

- Flask-Bcrypt password hashing (PBKDF2-SHA256)
- Flask-Login session management
- Rate limiting on all analysis endpoints
- Secure HTTP headers (CSP, X-Frame-Options, HSTS)
- File upload validation (extension + MIME)
- Supabase Row-Level Security enabled

---

## Development Phase Log

| Phase | Description |
|---|---|
| 6–8 | EfficientNet-B0 baseline, augmentation, attention layers |
| 10A | Multi-person face tracking (IoU) |
| 10B/10B2 | Temporal consistency + protected regression baseline (7/8) |
| 10C | EnsembleDetector + generalized model → 8/8 regression |
| 10D | Ensemble voting fix + webcam eval A–L 12/12 PASS |
| 10E | FF++ multi-identity evaluation |
| 10F | FF++ diverse-identity fine-tuning pipeline |
| 10G | FTCN 3D ResNet-18 backbone (Kinetics-400 pretrained) |
| 10H | OOD evaluation 6/6 (100%) — generalization confirmed |
| 10I | Google OAuth 2.0 (8/8 tests pass) |
| 10J | FTCN key-mismatch fix + SA 2.0 deprecations → 61/61 tests |
| 10M | FTCN trained weights (ftcn_deepfake.pth 133MB, val_acc=83.3%, demo_mode=False) |
| 10N | OAuth test mocked (network-independent), VERDICT_FAKE_MIN raised to 0.55 → 61/61 pass |
| 10O | Promoted `ffpp + v3` (`60/40` weighted log-odds) ensemble (`0.9654` OOD AUC, `0.9388` webcam-sim AUC, `8/8` protected, `11/11` upload clips, `12/12` webcam eval), automatic SQLite DB fallback, Dark/Light monochrome UI toggle, **97/97 pytest pass** |

---

## License

Academic/research use — IEEE project on real-time deepfake detection for secure video communication.
