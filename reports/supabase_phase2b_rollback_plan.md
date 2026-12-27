# DeepGuard Phase 2B — Rollback & Disaster Recovery Plan
**Project:** DeepGuard — Real-Time Deepfake Detection for Secure Video Communication  
**Stage:** Phase 2B Production Data Migration (Post-Execution Status)  
**Date:** September 5, 2026  
**Status:** **ACTIVE & OPERATIONAL (MySQL Authoritative Baseline Locked)**  

---

## 1. Authoritative Source Lock Guarantee

Throughout Phase 2A and Phase 2B, **MySQL (`localhost:3306/deepguard`) has remained and continues to remain the sole active production source of truth.**

- **Application Connection:** The Flask application ([`config.py`](file:///d:/royal/my%20projects/realtimedeepfake/config.py)) connects exclusively to MySQL via `mysql+pymysql://root:root@localhost/deepguard`.
- **Zero Schema Alterations:** MySQL schema has not been altered.
- **Zero Destructive Queries:** MySQL was accessed exclusively via read-only `SELECT` queries during data extraction and reconciliation.
- **Immutability Verified:** Exactly **1,339 rows** verified in MySQL before and after migration execution.
- **Automated Tests:** All **56 automated regression tests** continue to pass against the active MySQL database.

---

## 2. Decoupled Migration Architecture

The migration architecture adheres to a strict read-only source and write-only target paradigm:

```
[ Active Production Client ]
             │
             ▼
[ Flask Application (DeepGuard) ]
             │
             ▼
[ Local MySQL Database (localhost:3306) ]  <--- AUTHORITATIVE SOURCE (NEVER MODIFIED)
             │ (Read-Only Extract)
             ▼
[ Deterministic ETL Migration Tool ]
             │ (Write-Only / Staged SQL)
             ▼
[ Live Supabase PostgreSQL Target ]       <--- VERIFIED (1,339 ROWS INGESTED)
```

Because the target database is completely decoupled from the running application:
1. **Application Cutover Has NOT Occurred:** The running Flask server, WebRTC signaling, webcam detector, and video upload endpoints have zero runtime dependency on the Supabase target during Phase 2B.
2. **Instant Rollback Availability:** Since the application never pointed to Supabase, rolling back requires zero code changes or downtime. Supabase data can be wiped, re-seeded, or ignored at any time without impacting users.

---

## 3. Step-by-Step Rollback Procedures

### Scenario A: Supabase Reset (Discard Live Target Data)
- **Action:** If Supabase data needs to be completely reset:
  1. Do **NOT** touch MySQL.
  2. In the Supabase SQL Editor or CLI, execute a clean target reset:
     ```sql
     TRUNCATE TABLE 
         public.call_history,
         public.incident_reports,
         public.risk_assessments,
         public.evidence_frames,
         public.detection_results,
         public.detections,
         public.videos,
         public.users
     RESTART IDENTITY CASCADE;
     ```
  3. Re-run `python scratch/execute_phase2b_live.py` or re-apply `reports/supabase_phase2b_data_migration.sql`.

### Scenario B: Emergency Reversion of Application Configuration (Post-Phase 2C Safeguard)
- **Action:** If at any future point in Phase 2C the application is switched to Supabase and an error occurs:
  1. In `config.py`, revert `SQLALCHEMY_DATABASE_URI` to `mysql+pymysql://root:root@localhost/deepguard`.
  2. Restart the Flask application.
  3. Run `pytest -q` to verify MySQL operation.
