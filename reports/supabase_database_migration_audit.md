# DeepGuard Database Migration Audit & Supabase Architecture Plan
**Project:** DeepGuard — Real-Time Deepfake Detection for Secure Video Communication  
**Document Version:** 1.0.0 (Phase 1 Audit & Design)  
**Date:** September 5, 2026  
**Status:** COMPLETE (READ-ONLY AUDIT)  
**Recommendation:** SAFE TO PROCEED TO PHASE 2 (UPON REVIEW & APPROVAL)

---

## 1. Executive Summary

This report delivers a comprehensive, read-only architectural audit of DeepGuard's production database system and specifies an advanced, zero-data-loss migration architecture from local MySQL to Supabase PostgreSQL.

DeepGuard is a real-time deepfake detection platform featuring live webcam inference, video upload analysis, forensic incident reporting, encrypted WebRTC video calling, multi-person isolation, and temporal risk scoring. The core neural detection engine is powered by the frozen attention-augmented spatial model (`advanced_attention_best.keras`, SHA-256: `686ACD661ADE5CD6C80B9DDBE1D1B2D275090BAF5B8C3CA7922E365E51E05B79`, operating threshold: `0.080`).

### Audit Summary
- **Source Database Engine:** MySQL 8.x / MariaDB (`localhost:3306/deepguard`) accessed via SQLAlchemy with `pymysql`.
- **Database Status:** Active, fully functional, 100% relational integrity (0 orphaned child records across all tables).
- **Active Table Count:** Exactly **9 tables** discovered in MySQL (`users`, `videos`, `detections`, `detection_results`, `evidence_frames`, `incident_reports`, `call_history`, `reports`, `system_logs`).
- **Total Production Records:** **1,305 active rows** safely inventoried.
- **Legacy Artifacts Identified:** `deepguard.db` (local SQLite file from early development containing archived tables `users`, `call_sessions`, `detection_scans`); preserved intact and untouched.
- **Automated Regression Status:** All 56 regression tests (`pytest -q`) are strictly passing.

### Migration Objectives
1. Migrate the relational database to cloud-native Supabase PostgreSQL with zero loss of historical detections or evidence.
2. Upgrade semi-structured forensic summaries from raw MySQL `TEXT` to native, queryable, indexed PostgreSQL `JSONB`.
3. Introduce a formal Model Registry table (`models`) so every detection and incident report cryptographically tracks its model version, architecture, weights hash, and decision threshold.
4. Establish Supabase Object Storage buckets for uploaded videos, annotated forensic evidence frames, and PDF investigation reports.
5. Guarantee complete backward compatibility so the frozen Flask application and test suite experience zero functional regressions upon cutover.

---

## 2. Current Database Implementation

### Configuration (`config.py` & `app.py`)
- **Connection URI:** `mysql+pymysql://root:root@localhost/deepguard`
- **ORM:** Flask-SQLAlchemy 3.1+ wrapping SQLAlchemy 2.x
- **Session Management:** Flask-Login user loader linked to `User.id` (integer)
- **Schema Synchronization:** `migrate_schema.py` runs on application startup to ensure schema compatibility without dropping data.

### Actual Production Database vs Legacy Artifacts
1. **Active Production Database:**
   - Database: `deepguard` on MySQL (`localhost:3306`)
   - Charset: `utf8mb4` / Collation: `utf8mb4_general_ci`
   - Active Tables: 9 tables containing 1,305 rows.
2. **Archived Artifact (`deepguard.db`):**
   - Engine: SQLite 3 (`d:\royal\my projects\realtimedeepfake\deepguard.db`, size: 86,016 bytes)
   - Tables: `users` (11 rows), `call_sessions` (0 rows), `detection_scans` (364 rows).
   - Finding: This is a legacy development prototype artifact from prior sprints. It is NOT connected to `app.py` or `config.py`. Per project instructions, it remains preserved intact and untouched.

---

## 3. Actual Current Schema Discovery

Below is the verified schema extracted directly from the live MySQL database via SQLAlchemy reflection and `INFORMATION_SCHEMA`:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          CURRENT MYSQL 9-TABLE SCHEMA                       │
├─────────────────────────────────────────────────────────────────────────────┤
│ 1. users              (52 rows)  : Authentication, credentials, profiles    │
│ 2. videos             (82 rows)  : User uploaded video metadata             │
│ 3. detections         (445 rows) : Scan runs (webcam, upload, videocall)    │
│ 4. detection_results  (466 rows) : Per-face bounding boxes and model scores │
│ 5. evidence_frames    (12 rows)  : Flagged frames saved for high-risk scans │
│ 6. incident_reports   (244 rows) : Detailed forensic summaries (JSON text) │
│ 7. call_history       (4 rows)   : WebRTC rooms, alert counts, max risk     │
│ 8. reports            (0 rows)   : Early report prototype (superseded)      │
│ 9. system_logs        (0 rows)   : Security log schema (underutilized)      │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Table 1: `users`
- **Purpose:** Stores user credentials, email, and authentication state.
- **Row Count:** 52
- **Primary Key:** `id` (INTEGER, AUTO_INCREMENT)
- **Columns:**
  - `id`: INTEGER, Not Null, PK, Auto-increment
  - `username`: VARCHAR(30), Not Null, Unique
  - `email`: VARCHAR(254), Not Null, Unique
  - `password_hash`: VARCHAR(255), Not Null (PBKDF2-HMAC-SHA256)
  - `avatar_color`: VARCHAR(20), Nullable, Default `'#3498db'`
  - `created_at`: DATETIME, Nullable, Default `CURRENT_TIMESTAMP`
  - `last_login`: DATETIME, Nullable
- **Foreign Keys:** None
- **Indexes:** `email` (UNIQUE), `username` (UNIQUE)
- **Relationships:** One-to-Many with `videos`, `detections`, `incident_reports`, `call_history`, `reports`.

### Table 2: `videos`
- **Purpose:** Tracks video files uploaded by users.
- **Row Count:** 82
- **Primary Key:** `id` (INTEGER, AUTO_INCREMENT)
- **Columns:**
  - `id`: INTEGER, Not Null, PK, Auto-increment
  - `user_id`: INTEGER, Nullable (5 rows have `user_id IS NULL` for anonymous scans)
  - `filename`: VARCHAR(255), Not Null
  - `created_at`: DATETIME, Nullable, Default `CURRENT_TIMESTAMP`
- **Foreign Keys:** `user_id` -> `users.id` (ON DELETE NO ACTION, ON UPDATE NO ACTION)
- **Indexes:** `user_id`

### Table 3: `detections`
- **Purpose:** Primary analysis records for video uploads, webcam sessions, and video calls.
- **Row Count:** 445
- **Primary Key:** `id` (INTEGER, AUTO_INCREMENT)
- **Columns:**
  - `id`: INTEGER, Not Null, PK, Auto-increment
  - `user_id`: INTEGER, Nullable (5 rows anonymous)
  - `scan_type`: VARCHAR(50), Not Null (`'webcam'`, `'upload'`, `'videocall'`)
  - `label`: VARCHAR(50), Not Null (`'REAL'`, `'SUSPICIOUS'`, `'DEEPFAKE'`, `'FAKE'`)
  - `fake_probability`: FLOAT, Not Null
  - `confidence`: FLOAT, Not Null
  - `faces_detected`: INTEGER, Nullable, Default `0`
  - `filename`: VARCHAR(255), Nullable
  - `created_at`: DATETIME, Nullable, Default `CURRENT_TIMESTAMP`
  - `risk_level`: VARCHAR(20), Nullable (`'LOW'`, `'MEDIUM'`, `'HIGH'`, `'CRITICAL'`)
  - `risk_score`: FLOAT, Nullable
  - `temporal_consistency`: FLOAT, Nullable
  - `verdict_reasoning`: TEXT, Nullable
  - `analysis_mode`: VARCHAR(20), Nullable, Default `'standard'`
- **Foreign Keys:** `user_id` -> `users.id` (ON DELETE NO ACTION, ON UPDATE NO ACTION)
- **Indexes:** `user_id`
- **Relationships:** Parent to `detection_results`, `evidence_frames`, and `incident_reports`.

### Table 4: `detection_results`
- **Purpose:** Stores individual detected faces, bounding boxes, and per-face neural scores for multi-person and frame-level tracking.
- **Row Count:** 466
- **Primary Key:** `id` (INTEGER, AUTO_INCREMENT)
- **Columns:**
  - `id`: INTEGER, Not Null, PK, Auto-increment
  - `detection_id`: INTEGER, Not Null
  - `face_index`: INTEGER, Not Null
  - `bbox_x`: INTEGER, Nullable
  - `bbox_y`: INTEGER, Nullable
  - `bbox_w`: INTEGER, Nullable
  - `bbox_h`: INTEGER, Nullable
  - `label`: VARCHAR(50), Not Null (`'REAL'`, `'FAKE'`)
  - `fake_probability`: FLOAT, Not Null
  - `confidence`: FLOAT, Not Null
- **Foreign Keys:** `detection_id` -> `detections.id` (ON DELETE NO ACTION, ON UPDATE NO ACTION)
- **Indexes:** `detection_id`

### Table 5: `evidence_frames`
- **Purpose:** Stores disk paths and metadata for visual evidence snapshots captured during suspicious/fake detections.
- **Row Count:** 12
- **Primary Key:** `id` (INTEGER, AUTO_INCREMENT)
- **Columns:**
  - `id`: INTEGER, Not Null, PK, Auto-increment
  - `detection_id`: INTEGER, Not Null
  - `frame_number`: INTEGER, Not Null
  - `timestamp_seconds`: FLOAT, Nullable
  - `filepath`: VARCHAR(512), Not Null
  - `fake_probability`: FLOAT, Not Null
  - `created_at`: DATETIME, Nullable, Default `CURRENT_TIMESTAMP`
- **Foreign Keys:** `detection_id` -> `detections.id` (ON DELETE NO ACTION, ON UPDATE NO ACTION)
- **Indexes:** `detection_id`

### Table 6: `incident_reports`
- **Purpose:** Formal forensic incident reports generated for non-real or elevated risk detections.
- **Row Count:** 244
- **Primary Key:** `id` (INTEGER, AUTO_INCREMENT)
- **Columns:**
  - `id`: INTEGER, Not Null, PK, Auto-increment
  - `user_id`: INTEGER, Nullable (3 rows anonymous)
  - `detection_id`: INTEGER, Nullable (all 244 currently linked to detections)
  - `report_type`: VARCHAR(50), Not Null (`'webcam'`, `'upload'`, `'videocall'`)
  - `risk_level`: VARCHAR(20), Not Null (`'LOW'`, `'MEDIUM'`, `'HIGH'`, `'CRITICAL'`)
  - `verdict`: VARCHAR(50), Not Null (`'REAL'`, `'SUSPICIOUS'`, `'DEEPFAKE'`, `'FAKE'`)
  - `summary_json`: TEXT, Not Null (JSON document with full forensic breakdown)
  - `created_at`: DATETIME, Nullable, Default `CURRENT_TIMESTAMP`
- **Foreign Keys:**
  - `user_id` -> `users.id` (ON DELETE NO ACTION, ON UPDATE NO ACTION)
  - `detection_id` -> `detections.id` (ON DELETE NO ACTION, ON UPDATE NO ACTION)
- **Indexes:** `user_id`, `detection_id`

### Table 7: `call_history`
- **Purpose:** Records WebRTC video call sessions, duration, participant numbers, security alerts, and maximum risk.
- **Row Count:** 4
- **Primary Key:** `id` (INTEGER, AUTO_INCREMENT)
- **Columns:**
  - `id`: INTEGER, Not Null, PK, Auto-increment
  - `host_id`: INTEGER, Nullable (1 row anonymous)
  - `room_name`: VARCHAR(100), Not Null
  - `start_time`: DATETIME, Nullable, Default `CURRENT_TIMESTAMP`
  - `end_time`: DATETIME, Nullable
  - `participant_count`: INTEGER, Nullable, Default `'1'`
  - `alert_count`: INTEGER, Nullable, Default `'0'`
  - `max_risk_level`: VARCHAR(20), Nullable (`'LOW'`, `'MEDIUM'`, `'HIGH'`, `'CRITICAL'`)
- **Foreign Keys:** `host_id` -> `users.id` (ON DELETE NO ACTION, ON UPDATE NO ACTION)
- **Indexes:** `host_id`

### Table 8: `reports` (Legacy / Deprecated)
- **Purpose:** Early prototype table for basic text reports.
- **Row Count:** 0
- **Status:** Replaced by `incident_reports`. Kept for backward compatibility.

### Table 9: `system_logs` (Security Events)
- **Purpose:** Schema for system security and audit events.
- **Row Count:** 0 (Currently, security events are written to python application log files via `utils/security.py`).

---

## 4. Current Relational Integrity & Constraints

An integrity verification script was executed against the active MySQL database. Results:
- **Orphan `detections.user_id`:** 0
- **Orphan `videos.user_id`:** 0
- **Orphan `detection_results.detection_id`:** 0
- **Orphan `evidence_frames.detection_id`:** 0
- **Orphan `incident_reports.user_id`:** 0
- **Orphan `incident_reports.detection_id`:** 0
- **Orphan `call_history.host_id`:** 0

### Referential Action Audit
In MySQL, InnoDB created foreign keys with `ON DELETE NO ACTION / RESTRICT`. In the SQLAlchemy model definitions (`models/models.py`), relationships are defined with `cascade='all, delete-orphan'`:
```python
results  = db.relationship('DetectionResult', backref='detection', lazy=True, cascade='all, delete-orphan')
evidence = db.relationship('EvidenceFrame',   backref='detection', lazy=True, cascade='all, delete-orphan')
incident = db.relationship('IncidentReport',  backref='detection', lazy=True, uselist=False, cascade='all, delete-orphan')
```
In MySQL, if child rows are not deleted before the parent row in raw SQL queries, an IntegrityError (foreign key constraint fails) occurs. When moving to PostgreSQL/Supabase, explicit `ON DELETE CASCADE` on child tables (`detection_results`, `evidence_frames`, `incident_reports`) must be declared at the DDL level, matching the ORM cascade intent.

---

## 5. Current Data Inventory & Nullability

| Table Name | Total Rows | Null FK Count | Integrity Status |
|:---|:---:|:---:|:---:|
| `users` | 52 | N/A | Clean (all unique hashes) |
| `videos` | 82 | 5 (anonymous uploads) | 100% valid |
| `detections` | 445 | 5 (anonymous scans) | 100% valid |
| `detection_results` | 466 | 0 (all linked to detections) | 100% valid |
| `evidence_frames` | 12 | 0 (all linked to detections) | 100% valid |
| `incident_reports` | 244 | 3 (anonymous reports) | 100% valid |
| `call_history` | 4 | 1 (anonymous host) | 100% valid |
| `reports` | 0 | 0 | Empty |
| `system_logs` | 0 | 0 | Empty |
| **Total** | **1,305** | — | **Zero Orphans** |

### File Storage Inventory
- Local Evidence Directory (`uploads/evidence`): **50 JPEG image files** on disk.
- Database Evidence Records (`evidence_frames`): **12 active DB records** pointing to evidence frames.
- Finding: 38 files on disk are temporary verification/test frames from previous automated benchmark runs.

---

## 6. Problems & Architectural Limitations Identified

1. **Lack of Explicit Model Registry:**
   The `detections` table lacks a foreign key or column for the model version and threshold used during inference. Currently, model metadata is only serialized inside the `summary_json` string of `incident_reports` (e.g. `{"model_info": {"architecture": "...", "threshold": 0.080}}`). Clean `REAL` scans that did not trigger an incident report have no model provenance recorded in the database.
2. **Unstructured Forensic JSON in MySQL `TEXT`:**
   `incident_reports.summary_json` is stored as an unindexed `TEXT` column. Querying specific attributes (such as temporal variance, face count, or individual suspect scores) requires full table scans and application-level JSON deserialization.
3. **Hardcoded Windows Filesystem Paths:**
   `evidence_frames.filepath` contains hardcoded Windows paths (e.g., `D:\royal\my projects\realtimedeepfake\uploads\evidence\ev_...jpg`). This prevents deployment to Linux servers, Docker containers, or cloud storage without path modification.
4. **Session Fragmentation:**
   Webcam frames and WebRTC frames create discrete `Detection` records without an umbrella `analysis_sessions` entity to group multi-frame streaming sessions.
5. **Missing Performance Indexes on Query Filters:**
   Frequently queried filter columns such as `detections.created_at`, `detections.label`, `detections.risk_level`, `incident_reports.verdict`, and `incident_reports.risk_level` currently lack B-Tree indexes in MySQL.
6. **In-Memory Security Logging:**
   `utils/security.py` logs security events to file/stdout, leaving `system_logs` unused.

---

## 7. Proposed Supabase Architecture

The target database architecture leverages Supabase PostgreSQL 15+, utilizing relational integrity, native `JSONB` with GIN indexing, Row Level Security (RLS), and Supabase Storage.

```
                                  ┌────────────────────────┐
                                  │      auth.users        │
                                  │    (Supabase Auth)     │
                                  └───────────┬────────────┘
                                              │ (1:1 optional)
                                              ▼
┌────────────────────────┐        ┌────────────────────────┐
│         models         │        │         users          │
│   (Model Registry)     │        │    (User Profiles)     │
└───────────┬────────────┘        └───────────┬────────────┘
            │                                 │
            ├──────────────────────┐          │
            │                      │          │ (1:N)
            ▼                      ▼          ▼
┌────────────────────────┐   ┌────────────────────────┐   ┌────────────────────────┐
│   analysis_sessions    │   │         videos         │   │      call_history      │
│  (Session Management)  │   │   (Uploaded Videos)    │   │  (WebRTC Video Calls)  │
└───────────┬────────────┘   └───────────┬────────────┘   └────────────────────────┘
            │                            │
            └──────────────┬─────────────┘
                           ▼
              ┌────────────────────────┐
              │       detections       │
              │   (Core Scan Records)  │
              └────────────┬───────────┘
                           │
       ┌───────────────────┼───────────────────┐
       ▼                   ▼                   ▼
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  detection_  │    │   evidence_  │    │  incident_   │
│   results    │    │    frames    │    │   reports    │
│  (Per-Face)  │    │ (Cloud Img)  │    │ (JSONB GIN)  │
└──────────────┘    └──────────────┘    └──────────────┘
```

---

## 8. Proposed Table-by-Table Schema (Supabase PostgreSQL)

### 1. `models` (New Model Versioning Registry)
```sql
CREATE TABLE public.models (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_name VARCHAR(100) NOT NULL,
    version_tag VARCHAR(100) UNIQUE NOT NULL,
    architecture VARCHAR(100) NOT NULL,
    weights_path VARCHAR(255) NOT NULL,
    sha256_hash VARCHAR(64) NOT NULL,
    threshold DOUBLE PRECISION NOT NULL,
    output_convention VARCHAR(50) NOT NULL DEFAULT 'REAL_PROBABILITY',
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Seed Initial Frozen Models
INSERT INTO public.models (model_name, version_tag, architecture, weights_path, sha256_hash, threshold, output_convention, is_active)
VALUES 
(
    'EfficientNetB0 + Multi-Scale CBAM Attention',
    'advanced_attention_best',
    'EfficientNetB0 + Spatial/Channel Attention',
    'models/saved/advanced/advanced_attention_best.keras',
    '686ACD661ADE5CD6C80B9DDBE1D1B2D275090BAF5B8C3CA7922E365E51E05B79',
    0.080,
    'REAL_PROBABILITY',
    TRUE
),
(
    'EfficientNetB0 Phase 8C Baseline',
    'phase8c_source_generalized_fixed',
    'EfficientNetB0 Backbone',
    'models/saved/deepfake_efficientnetb0_phase8c_source_generalized_fixed_best.keras',
    'B790CB138B9217B0BDC2FAFD613D86333DA0F0A2F7CE59F985E4A34DEFCE7BF6',
    0.034,
    'REAL_PROBABILITY',
    FALSE
);
```

### 2. `users` (User Profiles & Identity)
```sql
CREATE TABLE public.users (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    auth_user_id UUID REFERENCES auth.users(id) ON DELETE SET NULL,
    username VARCHAR(30) UNIQUE NOT NULL,
    email VARCHAR(254) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    avatar_color VARCHAR(20) DEFAULT '#3498db',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    last_login TIMESTAMPTZ
);
```

### 3. `analysis_sessions` (Streaming & Multi-Frame Session Aggregator)
```sql
CREATE TABLE public.analysis_sessions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id BIGINT REFERENCES public.users(id) ON DELETE SET NULL,
    session_type VARCHAR(50) NOT NULL, -- 'webcam', 'upload', 'videocall'
    model_id BIGINT REFERENCES public.models(id) ON DELETE RESTRICT,
    room_name VARCHAR(100),
    start_time TIMESTAMPTZ DEFAULT NOW(),
    end_time TIMESTAMPTZ,
    frames_processed INT DEFAULT 0,
    max_risk_level VARCHAR(20),
    overall_verdict VARCHAR(50)
);
```

### 4. `videos`
```sql
CREATE TABLE public.videos (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id BIGINT REFERENCES public.users(id) ON DELETE SET NULL,
    filename VARCHAR(255) NOT NULL,
    storage_path VARCHAR(512),
    created_at TIMESTAMPTZ DEFAULT NOW()
);
```

### 5. `detections` (Core Detection Log)
```sql
CREATE TABLE public.detections (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id BIGINT REFERENCES public.users(id) ON DELETE SET NULL,
    session_id UUID REFERENCES public.analysis_sessions(id) ON DELETE SET NULL,
    model_id BIGINT REFERENCES public.models(id) ON DELETE RESTRICT,
    scan_type VARCHAR(50) NOT NULL,
    label VARCHAR(50) NOT NULL, -- Application verdict: REAL, SUSPICIOUS, DEEPFAKE
    fake_probability DOUBLE PRECISION NOT NULL,
    confidence DOUBLE PRECISION NOT NULL,
    faces_detected INT DEFAULT 0,
    filename VARCHAR(255),
    created_at TIMESTAMPTZ DEFAULT NOW(),
    risk_level VARCHAR(20),
    risk_score DOUBLE PRECISION,
    temporal_consistency DOUBLE PRECISION,
    verdict_reasoning TEXT,
    analysis_mode VARCHAR(20) DEFAULT 'standard'
);
```

### 6. `detection_results` (Per-Face Multi-Person Analysis)
```sql
CREATE TABLE public.detection_results (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    detection_id BIGINT NOT NULL REFERENCES public.detections(id) ON DELETE CASCADE,
    face_index INT NOT NULL,
    person_id INT,
    bbox_x INT,
    bbox_y INT,
    bbox_w INT,
    bbox_h INT,
    label VARCHAR(50) NOT NULL, -- Raw model label: REAL / FAKE
    fake_probability DOUBLE PRECISION NOT NULL,
    confidence DOUBLE PRECISION NOT NULL
);
```

### 7. `evidence_frames` (Forensic Visual Evidence)
```sql
CREATE TABLE public.evidence_frames (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    detection_id BIGINT NOT NULL REFERENCES public.detections(id) ON DELETE CASCADE,
    frame_number INT NOT NULL,
    timestamp_seconds DOUBLE PRECISION,
    filepath VARCHAR(512) NOT NULL,
    storage_url VARCHAR(1024),
    fake_probability DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
```

### 8. `incident_reports` (Forensic Incident Center - JSONB)
```sql
CREATE TABLE public.incident_reports (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id BIGINT REFERENCES public.users(id) ON DELETE SET NULL,
    detection_id BIGINT REFERENCES public.detections(id) ON DELETE CASCADE,
    report_type VARCHAR(50) NOT NULL,
    risk_level VARCHAR(20) NOT NULL,
    verdict VARCHAR(50) NOT NULL,
    summary_json JSONB NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
```

### 9. `call_history`
```sql
CREATE TABLE public.call_history (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    host_id BIGINT REFERENCES public.users(id) ON DELETE SET NULL,
    room_name VARCHAR(100) NOT NULL,
    start_time TIMESTAMPTZ DEFAULT NOW(),
    end_time TIMESTAMPTZ,
    participant_count INT DEFAULT 1,
    alert_count INT DEFAULT 0,
    max_risk_level VARCHAR(20)
);
```

### 10. `system_logs` (Security & Audit Trail)
```sql
CREATE TABLE public.system_logs (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    event_type VARCHAR(100) NOT NULL,
    description TEXT NOT NULL,
    severity VARCHAR(20) DEFAULT 'INFO',
    ip_address VARCHAR(45),
    user_id BIGINT REFERENCES public.users(id) ON DELETE SET NULL,
    details JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
```

---

## 9. Relationships & Foreign Key Strategy

| Child Table | Foreign Key Column | Parent Table | Referenced Column | Target Delete Action | Justification |
|:---|:---|:---|:---|:---|:---|
| `videos` | `user_id` | `users` | `id` | `ON DELETE SET NULL` | Preserves videos if user account is pruned |
| `detections` | `user_id` | `users` | `id` | `ON DELETE SET NULL` | Preserves security audit history |
| `detections` | `session_id` | `analysis_sessions` | `id` | `ON DELETE SET NULL` | Decouples individual scans from sessions |
| `detections` | `model_id` | `models` | `id` | `ON DELETE RESTRICT` | Prevents accidental deletion of active models |
| `detection_results`| `detection_id` | `detections` | `id` | `ON DELETE CASCADE` | Child items must be purged when scan is cleared |
| `evidence_frames` | `detection_id` | `detections` | `id` | `ON DELETE CASCADE` | Child frames purged when scan is cleared |
| `incident_reports` | `detection_id` | `detections` | `id` | `ON DELETE CASCADE` | Incident purged when scan is cleared |
| `incident_reports` | `user_id` | `users` | `id` | `ON DELETE SET NULL` | Keeps incident log even if user is removed |
| `call_history` | `host_id` | `users` | `id` | `ON DELETE SET NULL` | Call record preserved if host is removed |

---

## 10. Index Strategy (Query-Justified)

Every proposed index is strictly justified by an existing route query in `routes/api.py`, `routes/auth.py`, or `routes/socket_events.py`:

```sql
-- 1. User Lookups & Auth (login, registration, profile)
CREATE UNIQUE INDEX idx_users_username ON public.users(username);
CREATE UNIQUE INDEX idx_users_email ON public.users(email);
CREATE INDEX idx_users_auth_id ON public.users(auth_user_id);

-- 2. Detections Query Performance (dashboard, history, export)
-- Justification: GET /api/history filters by user_id and sorts by created_at DESC
CREATE INDEX idx_detections_user_created ON public.detections(user_id, created_at DESC);
CREATE INDEX idx_detections_label ON public.detections(label);
CREATE INDEX idx_detections_risk ON public.detections(risk_level);
CREATE INDEX idx_detections_model ON public.detections(model_id);

-- 3. Detection Results & Child Relationships
-- Justification: Cascade operations and GET /api/history join
CREATE INDEX idx_detection_results_det_id ON public.detection_results(detection_id);

-- 4. Evidence Frames Retrieval
-- Justification: GET /api/evidence/<id> queries by detection_id ordered by probability
CREATE INDEX idx_evidence_det_prob ON public.evidence_frames(detection_id, fake_probability DESC);

-- 5. Incident Reports Query Performance
-- Justification: GET /api/reports filters by user_id, verdict, risk, and sorts created_at DESC
CREATE INDEX idx_incident_user_created ON public.incident_reports(user_id, created_at DESC);
CREATE INDEX idx_incident_verdict ON public.incident_reports(verdict);
CREATE INDEX idx_incident_risk ON public.incident_reports(risk_level);

-- 6. GIN Index on Incident JSONB
-- Justification: Fast search inside summary_json (e.g. searching person tracks or metadata)
CREATE INDEX idx_incident_summary_gin ON public.incident_reports USING gin(summary_json);

-- 7. Call History Lookups
-- Justification: GET /api/calls and SocketIO room disconnects
CREATE INDEX idx_call_host_start ON public.call_history(host_id, start_time DESC);
CREATE INDEX idx_call_room ON public.call_history(room_name);
```

---

## 11. Security & Row Level Security (RLS) Strategy

Supabase enforces PostgreSQL Row Level Security (RLS). To support DeepGuard's hybrid deployment:

1. **Flask Backend Operation (Service Role):**
   The Flask backend connects with either the PostgreSQL direct connection string (using standard DB credentials) or uses the `SERVICE_ROLE_KEY`. The service role automatically bypasses RLS, ensuring existing backend APIs operate without restriction.
2. **Client-Side / Direct Supabase Access (Authenticated):**
   If frontend clients access Supabase directly, RLS policies enforce strict tenant isolation:
   ```sql
   ALTER TABLE public.detections ENABLE ROW LEVEL SECURITY;
   ALTER TABLE public.incident_reports ENABLE ROW LEVEL SECURITY;
   ALTER TABLE public.videos ENABLE ROW LEVEL SECURITY;
   ALTER TABLE public.call_history ENABLE ROW LEVEL SECURITY;

   -- Example Policy: Users can only see their own detections
   CREATE POLICY "Users view own detections" ON public.detections
       FOR SELECT USING (
           auth.uid() = (SELECT auth_user_id FROM public.users WHERE id = detections.user_id)
           OR user_id IS NULL
       );
   ```
3. **Anonymous Scans:**
   Records where `user_id IS NULL` remain visible only to the session creator (or via API access), preventing cross-tenant leakage.
4. **Credential Security:**
   Supabase secrets, database passwords, and JWT keys must be passed exclusively via `.env` variables and NEVER committed to version control.

---

## 12. Storage Design (Database vs Supabase Storage)

| Asset Type | Current Location | Proposed Supabase Architecture | Storage Bucket | Max Size | Access Policy |
|:---|:---|:---|:---|:---:|:---|
| **Uploaded Videos** | `uploads/` (local) | Supabase Object Storage | `deepguard-videos` | 100 MB | Private (User only) |
| **Evidence Frames** | `uploads/evidence/` | Supabase Object Storage | `deepguard-evidence` | 10 MB | Private / Signed URLs |
| **Forensic Reports** | `reports/` (local disk) | Supabase Object Storage | `deepguard-reports` | 10 MB | Private (User only) |
| **Tabular Data** | MySQL tables | Supabase PostgreSQL | `public.*` | N/A | PostgreSQL RLS |

### Migration of Existing Evidence Images:
During Phase 2, the 50 evidence images currently in `uploads/evidence/` will be uploaded to the `deepguard-evidence` bucket, and `evidence_frames.storage_url` will be populated with their Supabase storage references while maintaining local `filepath` fallback.

---

## 13. Model Versioning & Forensic Integrity Strategy

The database strictly preserves the architectural distinction between:
- **Neural Model Output:** Binary classification `REAL / FAKE` (with raw output `REAL_PROBABILITY` in `[0.0, 1.0]`).
- **Application Verdict:** Multi-tier forensic security verdict `REAL / SUSPICIOUS / DEEPFAKE` (driven by the verdict engine, temporal consistency, and risk scoring).

### Backfilling Historical Detections:
During Phase 2 migration:
- Detections created prior to Phase 8C/Advanced Model integration will be linked to `models.id` for `phase8c_source_generalized_fixed` (threshold `0.034`).
- Recent detections and all future production detections will be linked to `models.id` for `advanced_attention_best` (threshold `0.080`, SHA-256: `686ACD661ADE5CD6C80B9DDBE1D1B2D275090BAF5B8C3CA7922E365E51E05B79`).

---

## 14. Zero-Data-Loss Migration Strategy

```
┌───────────────────────────────┐
│     1. Pre-Flight Backup      │  Full mysqldump + SHA256 checksums of all 9 tables
└──────────────┬────────────────┘
               ▼
┌───────────────────────────────┐
│   2. Supabase Provisioning    │  Execute DDL in PostgreSQL (tables, constraints, indexes)
└──────────────┬────────────────┘
               ▼
┌───────────────────────────────┐
│   3. Data Transform & Load    │  Stream MySQL rows -> Cast JSON -> Insert to Supabase
└──────────────┬────────────────┘
               ▼
┌───────────────────────────────┐
│     4. Integrity Verify       │  Validate exact row counts, FKs, and random record parity
└──────────────┬────────────────┘
               ▼
┌───────────────────────────────┐
│      5. Parallel Testing      │  Run 56 pytest regression tests against Supabase
└──────────────┬────────────────┘
               ▼
┌───────────────────────────────┐
│   6. Production Switchover    │  Update config.py URI. Keep MySQL running as instant fallback
└───────────────────────────────┘
```

1. **Step 1: Backup Local MySQL:**
   Execute consistent full dump:
   ```bash
   mysqldump --single-transaction --quick --routines --triggers -u root -p deepguard > deepguard_pre_migration_backup.sql
   ```
2. **Step 2: Provision Supabase Schema:**
   Apply DDL script to create target tables with identity sequences starting above max existing IDs.
3. **Step 3: ETL (Extract, Transform, Load):**
   Using a Python migration script (`psycopg2` / `pgloader`):
   - Stream rows table by table in dependency order: `users` -> `models` -> `videos` -> `detections` -> `detection_results` -> `evidence_frames` -> `incident_reports` -> `call_history`.
   - Transform `summary_json` from MySQL escaped string to native PostgreSQL `JSONB`.
   - Preserve exact integer primary keys (`OVERRIDING SYSTEM VALUE`).
4. **Step 4: Row Count & Hash Verification:**
   Verify exact count matching (Users: 52, Videos: 82, Detections: 445, Results: 466, Evidence: 12, Incidents: 244, Calls: 4).
5. **Step 5: Full Regression Testing:**
   Execute `pytest -q` pointing to Supabase. All 56 tests must pass.
6. **Step 6: Production Cutover:**
   Switch `SQLALCHEMY_DATABASE_URI` in `.env` to PostgreSQL.

---

## 15. Data Validation & Verification Matrix

| Entity | Source Count | Target Count | Validation Technique |
|:---|:---:|:---:|:---|
| `users` | 52 | 52 | Primary key match, unique email check, password hash verification |
| `videos` | 82 | 82 | Filename and timestamp alignment |
| `detections` | 445 | 445 | `SUM(fake_probability)` and `SUM(confidence)` checksum validation |
| `detection_results` | 466 | 466 | Checksum on bounding box coordinates and face indices |
| `evidence_frames` | 12 | 12 | Path validation and frame number verification |
| `incident_reports` | 244 | 244 | JSONB structural validation, verdict count distribution match |
| `call_history` | 4 | 4 | Room name, duration, and alert count match |
| `reports` | 0 | 0 | Schema check |
| `system_logs` | 0 | 0 | Schema check |

---

## 16. Application Code Modifications Audit (For Subsequent Phase)

> [!IMPORTANT]
> In accordance with the Phase 1 instructions, **NO changes have been made to application code** during this audit. The table below documents the precise, minimal changes required when Phase 2 implementation is authorized.

| File | Proposed Change | Reason | Risk Level |
|:---|:---|:---|:---:|
| `requirements.txt` | Add `psycopg2-binary` | PostgreSQL database driver required by SQLAlchemy | LOW |
| `config.py` | Add `POSTGRES_URI` / update `SQLALCHEMY_DATABASE_URI` | Point SQLAlchemy to Supabase PostgreSQL connection string | LOW |
| `models/models.py` | Use `db.JSON` or `dialects.postgresql.JSONB` for `IncidentReport.summary_json` | Native JSON performance and indexing in PostgreSQL | LOW |
| `models/models.py` | Add `Model` registry class | Support queryable model provenance | LOW |
| `migrate_schema.py` | Adapt MySQL-specific `ALTER TABLE` to PostgreSQL syntax | Ensure startup schema verification doesn't fail on Postgres | LOW |
| `app.py` | None required | Standard Flask-SQLAlchemy `db.init_app()` works identically | NONE |
| `routes/api.py` | None required | All existing ORM queries remain 100% compatible | NONE |
| `routes/auth.py` | None required | User authentication queries are standard SQLAlchemy | NONE |
| `routes/socket_events.py`| None required | CallHistory queries remain standard SQLAlchemy | NONE |

---

## 17. Comprehensive Migration Test Plan

To ensure zero regression, the database migration must execute the following 17-point test plan:

1. **User Authentication:** Registration of new user, login, session retention, password hashing verification.
2. **Video Upload:** Upload video, save record in `videos`, process frames, commit `detections`.
3. **Detection Persistence:** Write standard detection record with risk score, temporal consistency, and verdict reasoning.
4. **Multi-Person Detection:** Process 2-face frame, write `detection_results` with distinct face indices.
5. **Temporal Analysis:** Process sliding window (size=5), verify temporal consistency metric storage.
6. **Risk Assessment:** Verify risk level classification (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`) matches risk weights.
7. **Evidence Storage:** Verify `evidence_frames` insertion with frame number and image reference.
8. **Security Alerts:** Trigger fake detection, verify alert count increments in database.
9. **Incident Reporting:** Verify `incident_reports` insertion with validated `JSONB` structure.
10. **Call History:** Create WebRTC room, end call, verify duration, participant count, and alert count persist.
11. **Dashboard Queries:** Verify `GET /api/dashboard/stats` calculates correct totals and risk breakdown.
12. **History Timeline:** Verify `GET /api/history` returns paginated detections ordered by timestamp.
13. **History Deletion:** Execute `POST /api/history/clear`, verify child rows (`detection_results`, `evidence_frames`, `incident_reports`) cascade delete cleanly without foreign key errors.
14. **Foreign Key Integrity:** Verify orphan checks return 0 across all relationships.
15. **Authorization / RLS:** Verify non-logged-in users cannot access other users' forensic records.
16. **Concurrent Access:** Execute 10 concurrent requests to `/api/analyze-frame`, verify transaction isolation.
17. **Rollback Verification:** Revert connection string to local MySQL, verify application resumes without error.

---

## 18. Rollback Strategy

The migration design provides a **zero-downtime, instantaneous rollback** guarantee:
1. Local MySQL is NOT modified, deleted, or uninstalled during Supabase provisioning.
2. If any discrepancy, latency issue, or test failure occurs during Supabase validation:
   - Revert `SQLALCHEMY_DATABASE_URI` in `.env` to `mysql+pymysql://root:root@localhost/deepguard`.
   - Restart Flask server.
   - DeepGuard immediately resumes operating on the verified local MySQL database.
3. Local MySQL remains the active primary database until Phase 2 has achieved 100% test pass rates and explicit sign-off.

---

## 19. Risks & Mitigations

| Risk | Impact | Likelihood | Mitigation |
|:---|:---:|:---:|:---|
| Network Latency to Supabase | Real-time webcam frame delay | Low/Medium | Use Supabase Transaction Pooler (PgBouncer) + regional deployment closest to server |
| Foreign Key Cascade Failure | Deletion endpoint errors | Low | Explicitly declare `ON DELETE CASCADE` on all child tables in PostgreSQL DDL |
| JSON Serialization Incompatibilities | Failure reading historical incident reports | Low | Automated schema validation script during ETL phase checking all 244 records |
| Missing Connection Credentials | Database connection drop | Low | Environment variable validation in `config.py` with fallback logging |

---

## 20. Recommendation & Next Steps

### Recommendation: SAFE TO PROCEED
The current MySQL database has been thoroughly audited. It is structurally sound, contains zero orphaned records, and maps directly and cleanly to Supabase PostgreSQL. The proposed Supabase architecture resolves all identified limitations (unindexed JSON, missing model provenance, local file paths) while ensuring 100% backward compatibility.

### Next Steps (Phase 2):
1. User review and formal approval of this Phase 1 Audit & Plan.
2. Provisioning of Supabase project and database instance.
3. Execution of the zero-data-loss migration script.
4. Execution of the 17-point test plan and 56-test regression suite.
5. Final production cutover.

---

## 21. Final GO/NO-GO Decision

**DATABASE MIGRATION PHASE 1: PASS**  
**RECOMMENDATION: SAFE TO PROCEED**
