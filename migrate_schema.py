"""
DeepGuard — Safe Database Schema Migration

Adds missing columns to existing tables without touching or deleting any existing records.
Uses a single bulk schema check at startup to avoid slow per-column round-trips.
"""

import logging
from sqlalchemy import inspect, text
from models.models import db

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("db_migration")

_MIGRATIONS = [
    # users table
    ("users", "auth_provider", "VARCHAR(50) DEFAULT 'local'"),
    ("users", "google_id", "VARCHAR(100) NULL"),
    # detections table
    ("detections", "risk_level", "VARCHAR(20) NULL"),
    ("detections", "risk_score", "FLOAT NULL"),
    ("detections", "temporal_consistency", "FLOAT NULL"),
    ("detections", "verdict_reasoning", "TEXT NULL"),
    ("detections", "analysis_mode", "VARCHAR(20) DEFAULT 'standard'"),
    # call_history table
    ("call_history", "participant_count", "INT DEFAULT 1"),
    ("call_history", "alert_count", "INT DEFAULT 0"),
    ("call_history", "max_risk_level", "VARCHAR(20) NULL"),
]


_INDEXES = [
    ("idx_videos_user_id", "videos", "user_id"),
    ("idx_detections_user_created", "detections", "user_id, created_at DESC"),
    ("idx_detections_video_id", "detections", "video_id"),
    ("idx_detection_results_detection_id", "detection_results", "detection_id"),
    ("idx_evidence_frames_detection_prob", "evidence_frames", "detection_id, fake_probability DESC"),
    ("idx_incident_reports_user_created", "incident_reports", "user_id, created_at DESC"),
    ("idx_incident_reports_detection_id", "incident_reports", "detection_id"),
    ("idx_call_history_host_start", "call_history", "host_id, start_time DESC"),
]


def _ensure_postgres_indexes(conn):
    """Create missing PostgreSQL indexes in one bulk check."""
    existing = {
        row[0]
        for row in conn.execute(
            text("SELECT indexname FROM pg_indexes WHERE schemaname = current_schema()")
        ).fetchall()
    }
    created_any = False
    for idx_name, table_name, cols_sql in _INDEXES:
        if idx_name not in existing:
            conn.execute(
                text(f'CREATE INDEX IF NOT EXISTS "{idx_name}" ON "{table_name}" ({cols_sql})')
            )
            created_any = True
            logger.info(f"Created index '{idx_name}' on '{table_name}'.")
    if created_any:
        conn.commit()


def _fetch_schema_map(conn, dialect_name, target_tables):
    """Fetch existing tables and their columns with minimal round-trips."""
    if dialect_name == 'postgresql':
        rows = conn.execute(
            text(
                "SELECT table_name, column_name "
                "FROM information_schema.columns "
                "WHERE table_schema = current_schema()"
            )
        ).fetchall()
        schema_map = {}
        for tbl, col in rows:
            schema_map.setdefault(tbl, set()).add(col)
        return schema_map

    inspector = inspect(conn)
    existing_tables = set(inspector.get_table_names())
    schema_map = {}
    for tbl in existing_tables:
        if tbl in target_tables:
            schema_map[tbl] = {col["name"] for col in inspector.get_columns(tbl)}
        else:
            schema_map[tbl] = set()
    return schema_map


def run_migration(app=None):
    if app is None:
        from app import create_app
        app = create_app()

    model_tables = set(db.metadata.tables.keys())
    target_tables = model_tables | {t for t, _, _ in _MIGRATIONS}

    with app.app_context():
        with db.engine.connect() as conn:
            schema_map = _fetch_schema_map(conn, db.engine.dialect.name, target_tables)

            if not model_tables.issubset(schema_map.keys()):
                db.create_all()
                schema_map = _fetch_schema_map(conn, db.engine.dialect.name, target_tables)

            logger.info(f"Existing database tables: {sorted(schema_map.keys())}")

            quote = '"' if db.engine.dialect.name == 'postgresql' else '`'
            added_any = False
            for table_name, column_name, col_def in _MIGRATIONS:
                if table_name in schema_map and column_name not in schema_map[table_name]:
                    sql = f"ALTER TABLE {quote}{table_name}{quote} ADD COLUMN {quote}{column_name}{quote} {col_def}"
                    conn.execute(text(sql))
                    schema_map[table_name].add(column_name)
                    added_any = True
                    logger.info(f"Successfully added '{column_name}' to '{table_name}'.")

            if added_any:
                conn.commit()

            if db.engine.dialect.name == 'postgresql':
                _ensure_postgres_indexes(conn)

            logger.info(f"Verified detections columns: {sorted(schema_map.get('detections', set()))}")
            logger.info(f"Verified call_history columns: {sorted(schema_map.get('call_history', set()))}")


def ensure_schema(app):
    """Safe schema check called on app initialization."""
    try:
        run_migration(app)
    except Exception as e:
        logger.warning(f"Schema check error: {e}")


if __name__ == "__main__":
    run_migration()
