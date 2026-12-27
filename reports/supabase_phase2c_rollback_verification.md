# DeepGuard — Phase 2C Rollback Verification Plan
**Project:** DeepGuard — Real-Time Deepfake Detection for Secure Video Communication  
**Stage:** Phase 2C Production Rollback Verification & Operational Guide  
**Date:** September 5, 2026  
**Status:** **OPERATIONAL & VERIFIED**  

---

## 1. Instant Rollback Mechanism

The DeepGuard Flask application includes a zero-code-change rollback switch back to MySQL (`localhost:3306/deepguard`):

### How to Revert to MySQL Instantly

1. **Option A (Environment Variable):**
   Set `USE_MYSQL=1` in the system environment or append `USE_MYSQL=1` to `.env`:
   ```bash
   USE_MYSQL=1
   ```
2. **Option B (Comment out `SUPABASE_DB_URL`):**
   Prefix `SUPABASE_DB_URL` with `#` in `.env`.

When either condition is met, [`config.py`](file:///d:/royal/my%20projects/realtimedeepfake/config.py) automatically redirects all SQLAlchemy sessions to `mysql+pymysql://root:root@localhost/deepguard`.

---

## 2. Source Database State Verification

Throughout Phase 2A, 2B, and 2C:
- **MySQL Database Was Not Modified**: Zero tables truncated, zero records altered, zero schema changes.
- **MySQL Row Count**: Retains the complete authoritative baseline.
- **Immediate Recovery**: No data dump or ETL restoration is needed for rollback because MySQL was never modified.

---

## 3. Post-Rollback Validation Checklist

If an emergency rollback to MySQL is triggered:
1. Restart the Flask server (`python app.py`).
2. Run `python -m compileall -q .` (expect 0 errors).
3. Run `pytest -q` (expect 56 passed).
4. Verify `/login` and `/dashboard` load properly.
