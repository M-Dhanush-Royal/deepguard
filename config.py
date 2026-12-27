import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


class Config:
    """DeepGuard application configuration."""

    # ============================================================
    # APPLICATION
    # ============================================================

    SECRET_KEY = os.environ.get(
        'SECRET_KEY',
        'deepguard-secret-key-change-in-production'
    )

    # ============================================================
    # GOOGLE OAUTH 2.0 / OPENID CONNECT
    # ============================================================

    GOOGLE_CLIENT_ID = os.environ.get('GOOGLE_CLIENT_ID')
    GOOGLE_CLIENT_SECRET = os.environ.get('GOOGLE_CLIENT_SECRET')
    GOOGLE_REDIRECT_URI = os.environ.get(
        'GOOGLE_REDIRECT_URI',
        'http://localhost:5001/auth/google/callback'
    )

    # ============================================================
    # UPLOAD SETTINGS
    # ============================================================

    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')

    MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100 MB

    ALLOWED_EXTENSIONS = {
        'mp4',
        'avi',
        'mov',
        'mkv',
        'webm'
    }

    # ============================================================
    # DEEPFAKE MODEL
    # ============================================================

    # Frozen Advanced Model (M2/M3 Attention-Augmented Spatial Model)
    #
    MODEL_PATH = os.path.join(
        BASE_DIR,
        'models',
        'saved',
        'advanced',
        'advanced_attention_best.keras'
    )

    # FTCN Temporal Model (Phase 10M — trained weights, demo_mode=False).
    #
    # Trained on 200 clips (20 FF++ videos/class), val_acc=83.3%, 30 epochs.
    # 124/124 keys matched. Pass to FTCNDetector(weights_path=...) to activate.
    #
    FTCN_WEIGHTS_PATH = os.path.join(
        BASE_DIR,
        'models',
        'saved',
        'ftcn',
        'ftcn_deepfake.pth'
    )

    # Step M2/M3 validation-frozen threshold.
    #
    # Selected exclusively from validation data.
    #
    DETECTION_THRESHOLD = 0.080

    # Production model convention:
    #
    # RAW MODEL OUTPUT = REAL probability
    #
    # 0.0 -> FAKE
    # 1.0 -> REAL
    #
    MODEL_OUTPUT_CONVENTION = 'REAL_PROBABILITY'

    # Model input size.
    INPUT_SIZE = (224, 224)

    # Video frame sampling.
    FRAME_SAMPLE_RATE = 10

    # Advanced video analysis — temporal window size (frames).
    # Frames are grouped into sliding windows for temporal consistency.
    FRAME_WINDOW_SIZE = 5

    # Minimum analyzed frames before issuing a DEEPFAKE verdict.
    # 10 frames (~10 seconds at 1fps) gives temporal averaging time
    # to prevent false positives from profile/angled face positions.
    MIN_ANALYZED_FRAMES = 10

    # ============================================================
    # FACE DETECTION
    # ============================================================

    FACE_CONFIDENCE_THRESHOLD = 0.5

    MIN_FACE_SIZE = (30, 30)

    # IoU threshold for face tracking across frames.
    # Lower value = more tolerant of bbox jitter / head movement.
    FACE_TRACKING_IOU_THRESHOLD = 0.25

    # Maximum consecutive missed detections before a person track is evicted.
    # At ~1 detection/sec webcam rate, 30 frames = 30 seconds of tolerance.
    FACE_TRACKING_MAX_MISSING_FRAMES = 30

    # ============================================================
    # DATABASE CONFIGURATION (PRIMARY: SUPABASE, ROLLBACK: MYSQL)
    # ============================================================

    # MySQL Configuration (Preserved for Rollback)
    MYSQL_USER = os.environ.get('MYSQL_USER', 'root')
    MYSQL_PASSWORD = os.environ.get('MYSQL_PASSWORD', 'root')
    MYSQL_HOST = os.environ.get('MYSQL_HOST', 'localhost')
    MYSQL_DB = os.environ.get('MYSQL_DB', 'deepguard')

    MYSQL_DATABASE_URI = (
        f"mysql+pymysql://"
        f"{MYSQL_USER}:"
        f"{MYSQL_PASSWORD}@"
        f"{MYSQL_HOST}/"
        f"{MYSQL_DB}"
    )

    # Supabase PostgreSQL Configuration (Primary Production)
    SUPABASE_DB_URL = os.environ.get('SUPABASE_DB_URL')

    # Explicit Rollback Switch: set USE_MYSQL=1 to revert immediately to MySQL
    USE_MYSQL = os.environ.get('USE_MYSQL', '0').lower() in ('1', 'true', 'yes')

    if SUPABASE_DB_URL and not USE_MYSQL:
        # Standardize postgres:// to postgresql:// for SQLAlchemy compatibility
        if SUPABASE_DB_URL.startswith('postgres://'):
            url = SUPABASE_DB_URL.replace('postgres://', 'postgresql://', 1)
        else:
            url = SUPABASE_DB_URL
        
        # Use transaction pooler port 6543 for Supabase pooler instances
        if ':5432/' in url and 'pooler.supabase.com' in url:
            url = url.replace(':5432/', ':6543/')

        SQLALCHEMY_DATABASE_URI = url
        ACTIVE_DATABASE_ENGINE = 'SUPABASE_POSTGRESQL'
    else:
        SQLALCHEMY_DATABASE_URI = MYSQL_DATABASE_URI
        ACTIVE_DATABASE_ENGINE = 'MYSQL'

    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # Reuse a small persistent connection pool instead of NullPool so every
    # HTTP request doesn't pay a ~500ms TCP+TLS handshake to Supabase Singapore.
    SQLALCHEMY_ENGINE_OPTIONS = {
        'pool_pre_ping': True,
        'pool_size': 5,
        'max_overflow': 5,
        'pool_timeout': 15,
        'pool_recycle': 240,
    }

    # ============================================================
    # ADVANCED DETECTION — UNCERTAINTY THRESHOLDS
    # ============================================================
    #
    # When fake_probability falls in [UNCERTAINTY_LOW, UNCERTAINTY_HIGH],
    # the pipeline triggers additional spatial sub-sampling.
    #
    # These are NOT the model threshold. The model threshold (0.080)
    # is fixed in detector.py and config DETECTION_THRESHOLD above.
    #
    UNCERTAINTY_LOW  = 0.024
    UNCERTAINTY_HIGH = 0.114

    # ============================================================
    # ADVANCED DETECTION — VERDICT ENGINE THRESHOLDS
    # ============================================================
    #
    # Applied AFTER model inference. Do NOT confuse with DETECTION_THRESHOLD.
    #
    # REAL     : fake_prob < VERDICT_REAL_MAX
    # SUSPICIOUS: VERDICT_REAL_MAX <= fake_prob < VERDICT_FAKE_MIN
    # DEEPFAKE : fake_prob >= VERDICT_FAKE_MIN
    #
    # 0.55 threshold (raised from 0.40) eliminates false positives on
    # real people viewed at profile angles or in low-confidence frames.
    # Clear deepfakes (benchmark avg 79-97%) are still caught correctly.
    #
    VERDICT_REAL_MAX  = 0.10
    VERDICT_FAKE_MIN  = 0.55

    # Temporal consistency threshold for verdict adjustment.
    VERDICT_CONSISTENCY_HIGH = 0.85
    VERDICT_CONSISTENCY_LOW  = 0.50

    # ============================================================
    # ADVANCED DETECTION — EVIDENCE FRAMES
    # ============================================================

    EVIDENCE_FOLDER     = os.path.join(BASE_DIR, 'uploads', 'evidence')
    MAX_EVIDENCE_FRAMES = 5

    # ============================================================
    # ADVANCED DETECTION — RISK SCORE WEIGHTS
    # ============================================================
    #
    # risk_score = (
    #     fake_probability          * RISK_W_FAKE
    #   + (1-temporal_consistency)  * RISK_W_TEMPORAL
    #   + uncertainty_penalty       * RISK_W_UNCERTAINTY
    #   + multi_face_inconsistency  * RISK_W_MULTIFACE
    # )
    #
    RISK_W_FAKE        = 0.50
    RISK_W_TEMPORAL    = 0.25
    RISK_W_UNCERTAINTY = 0.15
    RISK_W_MULTIFACE   = 0.10

    RISK_LEVEL_LOW      = 0.20
    RISK_LEVEL_MEDIUM   = 0.45
    RISK_LEVEL_HIGH     = 0.70

    # ============================================================
    # WEBRTC ICE / TURN CONFIGURATION (OPTIONAL)
    # ============================================================

    TURN_URL        = os.environ.get('TURN_URL', '').strip()
    TURN_USERNAME   = os.environ.get('TURN_USERNAME', '').strip()
    TURN_CREDENTIAL = os.environ.get('TURN_CREDENTIAL', '').strip()