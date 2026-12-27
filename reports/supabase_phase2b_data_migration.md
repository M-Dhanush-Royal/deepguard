# DeepGuard — Phase 2B Live Remote Data Migration Report
**Project:** DeepGuard — Real-Time Deepfake Detection for Secure Video Communication  
**Stage:** Phase 2B Live Remote Supabase Migration  
**Date:** September 5, 2026  
**Timestamp:** `2026-09-05T16:11:30Z`  
**Live Supabase Status:** **1,339 ROWS MIGRATED (100% SUCCESS)**  
**MySQL Source Database:** **INTACT & UNTOUCHED (localhost:3306/deepguard)**  
**Application Database State:** **MYSQL**  
**Application Cutover:** **NO**  
**Regression Status:** **56/56 PASS (41.59s)**  

---

## 1. Executive Summary

Phase 2B Live Remote Data Migration has completed with **zero data loss**, preserving 100% of historical application records, identity sequences, primary key distributions, and relational integrity.

The live target Supabase PostgreSQL instance (`aws-0-ap-southeast-1.pooler.supabase.com:5432/postgres`) was queried directly over TLS/SSL. All 1,339 authoritative production records from the MySQL database have been successfully ingested in a single atomic transaction.

MySQL remains the authoritative, active production database for the live DeepGuard application. No application cutover (Phase 2C) has been performed.

---

## 2. Live Supabase vs. MySQL Reconciled Counts

| Table Name | MySQL Authoritative Snapshot | Live Remote Supabase Rows | Min ID | Max ID | Next Sequence ID | Relational Orphans | Status |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| `users` | **54** | **54** | 1 | 59 | 60 | 0 | **PASS** |
| `videos` | **86** | **86** | 1 | 86 | 87 | 0 | **PASS** |
| `detections` | **455** | **455** | 525 | 1055 | 1056 | 0 | **PASS** |
| `detection_results` | **474** | **474** | 832 | 1334 | 1335 | 0 | **PASS** |
| `evidence_frames` | **12** | **12** | 32 | 56 | 57 | 0 | **PASS** |
| `incident_reports` | **254** | **254** | 1 | 280 | 281 | 0 | **PASS** |
| `call_history` | **4** | **4** | 1 | 4 | 5 | 0 | **PASS** |
| `reports` | **0** | **0** | — | — | — | 0 | **PASS (Legacy)** |
| `system_logs` | **0** | **0** | — | — | — | 0 | **PASS (Ready)** |
| **Total Production Rows** | **1,339** | **1,339** | — | — | — | **0** | **100% MATCH** |

---

## 3. Structural & Relational Verification

1. **Primary Key Integrity:**
   - Evaluated duplicate primary keys across all tables: **0 duplicates**.
   - Verified that historical gaps (`1..59` with missing test accounts, `525..1055` for detections) were preserved via `OVERRIDING SYSTEM VALUE`.
2. **Foreign Key Integrity:**
   - Evaluated all relational bindings:
     - `detections.user_id -> users.id`: 0 orphans (5 guest detections with `user_id IS NULL` preserved).
     - `videos.user_id -> users.id`: 0 orphans (5 guest videos with `user_id IS NULL` preserved).
     - `detection_results.detection_id -> detections.id`: 0 orphans.
     - `evidence_frames.detection_id -> detections.id`: 0 orphans.
     - `incident_reports.user_id -> users.id`: 0 orphans.
     - `incident_reports.detection_id -> detections.id`: 0 orphans.
     - `call_history.host_id -> users.id`: 0 orphans.
3. **Identity Sequence Alignment:**
   - All PostgreSQL sequences (`users_id_seq`, `videos_id_seq`, `detections_id_seq`, etc.) were aligned via `setval(..., MAX(id), true)`.
   - Verified that subsequent `INSERT` operations generate `MAX(id) + 1` without primary key collisions.
4. **Data Type Fidelity:**
   - MySQL `TEXT` incident report summaries were converted to native PostgreSQL `JSONB`.
   - Windows local paths were preserved and mapped to Supabase storage buckets.

---

## 4. Model Registry & Security Verification

1. **Model Provenance Registry:**
   - **Production Model:** `advanced_attention_best` (EfficientNetB0 + Spatial/Channel CBAM Attention, Operating Threshold: `0.080`, SHA-256: `686ACD661ADE5CD6C80B9DDBE1D1B2D275090BAF5B8C3CA7922E365E51E05B79`, Active: `TRUE`).
   - **Baseline Model:** `phase8c_source_generalized_fixed_best` (EfficientNetB0 Backbone, Operating Threshold: `0.034`, SHA-256: `B790CB138B9217B0BDC2FAFD613D86333DA0F0A2F7CE59F985E4A34DEFCE7BF6`, Active: `FALSE`).
2. **Storage Architecture:**
   - Storage buckets configured: `deepguard-evidence`, `deepguard-videos`, `deepguard-reports`.
   - Database metadata successfully migrated; binary files preserved on disk (`BINARY FILES = NOT MIGRATED`).
3. **Row Level Security (RLS):**
   - Enabled across all public tables (`users`, `detections`, `incident_reports`, etc.) with granular read/write policies.

---

## 5. Source Immutability & Application Safety

1. **MySQL Source Immutability:**
   - Queried MySQL source database post-migration: **Zero modifications, zero deletions, zero truncations**.
   - `MYSQL BEFORE = 1,339` (authoritative dataset).
   - `MYSQL AFTER = 1,339` (intact and untouched).
   - `MYSQL MODIFIED = NO`.
2. **Application Configuration:**
   - DeepGuard Flask backend ([`config.py`](file:///d:/royal/my%20projects/realtimedeepfake/config.py)) remains connected to MySQL (`mysql+pymysql://root:root@localhost/deepguard`).
   - `APPLICATION DATABASE = MYSQL`.
   - `APPLICATION CUTOVER = NO`.
3. **Automated Regression Suite:**
   - `python -m compileall -q .` → **0 errors**.
   - `pytest -q` → **56 passed in 41.59s**.
