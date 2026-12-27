"""
DeepGuard — Flask Application Entry Point

Real-Time Deepfake Detection Platform
with Video Calls and Authentication
"""

import os
import gzip
import time
import threading
import logging
from flask import Flask, jsonify, g, request
from flask_cors import CORS
from config import Config

# Thread-safe short-TTL user cache for read-only GET requests (avoids a ~250ms
# Supabase round-trip inside Flask-Login's load_user on every page navigation).
_USER_CACHE = {}
_USER_CACHE_LOCK = threading.Lock()
_USER_CACHE_TTL = 30.0


class _CachedUser:
    """Lightweight read-only User proxy for GET requests."""
    is_authenticated = True
    is_active = True
    is_anonymous = False

    def __init__(self, user):
        self.id = user.id
        self.username = user.username
        self.email = user.email
        self.avatar_color = user.avatar_color
        self.created_at = user.created_at
        self.last_login = user.last_login
        self.auth_provider = user.auth_provider
        self.google_id = user.google_id

    def get_id(self):
        return str(self.id)


def invalidate_user_cache(user_id=None):
    """Invalidate cached user entry (call on login/logout/password update)."""
    with _USER_CACHE_LOCK:
        if user_id is None:
            _USER_CACHE.clear()
        else:
            _USER_CACHE.pop(int(user_id), None)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger(__name__)


def _configure_database_fallback(app):
    """Fall back to local SQLite if the configured remote DB is unreachable at startup."""
    uri = app.config.get('SQLALCHEMY_DATABASE_URI', '')
    if not uri or 'sqlite' in uri.lower():
        return

    from sqlalchemy import create_engine

    connect_args = {}
    if uri.startswith(('postgresql', 'postgres', 'mysql')):
        connect_args['connect_timeout'] = 3

    try:
        probe_engine = create_engine(uri, connect_args=connect_args, pool_pre_ping=True)
        with probe_engine.connect() as conn:
            conn.exec_driver_sql("SELECT 1")
        probe_engine.dispose()
    except Exception as exc:
        instance_dir = os.path.join(app.root_path, 'instance')
        os.makedirs(instance_dir, exist_ok=True)
        sqlite_path = os.path.join(instance_dir, 'deepguard.db').replace('\\', '/')
        logger.warning(
            "Primary DB (%s) unreachable (%s); falling back to local SQLite at %s",
            app.config.get('ACTIVE_DATABASE_ENGINE', 'UNKNOWN'), exc, sqlite_path
        )
        app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{sqlite_path}'
        app.config['SQLALCHEMY_ENGINE_OPTIONS'] = {
            'connect_args': {'check_same_thread': False, 'timeout': 15},
            'pool_pre_ping': True,
        }
        app.config['ACTIVE_DATABASE_ENGINE'] = 'SQLITE_LOCAL'


def create_app(test_config=None):
    """Application factory."""
    app = Flask(__name__)
    app.config.from_object(Config)

    # Allow tests to inject config overrides (e.g. TESTING=True) BEFORE DB init
    if test_config:
        app.config.update(test_config)

    _configure_database_fallback(app)

    # Enable CORS
    CORS(app)

    # Ensure upload directory exists
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

    # Ensure evidence frame directory exists
    os.makedirs(app.config['EVIDENCE_FOLDER'], exist_ok=True)


    # Initialize Database (SQLAlchemy)
    from models.models import db
    db.init_app(app)
    
    # Ensure schema exists cleanly in a single DB check (skipped in testing)
    if not app.config.get('TESTING'):
        with app.app_context():
            try:
                from migrate_schema import ensure_schema
                ensure_schema(app)
            except Exception as e:
                logger.warning(
                    "DB init skipped at startup (will retry on first request): %s", e
                )
    elif 'sqlite' in app.config.get('SQLALCHEMY_DATABASE_URI', '').lower():
        # SQLite test mode — create all tables in the shared in-memory DB
        with app.app_context():
            db.create_all()

    # Configure Flask-Login
    from flask_login import LoginManager
    login_manager = LoginManager()
    login_manager.init_app(app)
    login_manager.login_view = 'views.login_page'
    login_manager.login_message = "Please log in to access this page."
    login_manager.login_message_category = "error"

    @login_manager.user_loader
    def load_user(user_id):
        # Cache per-request first, and use short-TTL in-memory cache for read-only GETs
        # so navigating between pages doesn't incur a remote Supabase query per request.
        cache_key = f'_cached_user_{user_id}'
        if hasattr(g, cache_key):
            return getattr(g, cache_key)

        uid = int(user_id)
        can_use_ttl = (
            not app.config.get('TESTING')
            and request.method == 'GET'
            and not (request.blueprint == 'auth' and request.endpoint != 'auth.get_profile')
        )
        if can_use_ttl:
            now = time.monotonic()
            with _USER_CACHE_LOCK:
                entry = _USER_CACHE.get(uid)
                if entry and (now - entry[0]) < _USER_CACHE_TTL:
                    setattr(g, cache_key, entry[1])
                    return entry[1]

        from models.models import db, User
        try:
            user = db.session.get(User, uid)
        except Exception:
            # Supabase SSL / connection pool error — treat as anonymous
            user = None

        if user is not None and can_use_ttl:
            snapshot = _CachedUser(user)
            with _USER_CACHE_LOCK:
                _USER_CACHE[uid] = (time.monotonic(), snapshot)
            setattr(g, cache_key, snapshot)
            return snapshot

        setattr(g, cache_key, user)
        return user

    # Register blueprints
    from routes.api import api_bp
    from routes.views import views_bp
    from routes.auth import auth_bp, init_oauth
    app.register_blueprint(api_bp)
    app.register_blueprint(views_bp)
    app.register_blueprint(auth_bp)

    # Initialize Google OAuth (Authlib)
    init_oauth(app)

    # Initialize SocketIO
    from routes.socket_events import init_socketio
    socketio = init_socketio(app)
    app._socketio = socketio

    # Security & Gzip compression middleware
    from utils.security import apply_security_headers

    @app.after_request
    def add_security_headers(response):
        response = apply_security_headers(response)
        if (
            response.status_code < 200
            or response.status_code >= 300
            or response.direct_passthrough
            or 'Content-Encoding' in response.headers
            or 'gzip' not in request.headers.get('Accept-Encoding', '').lower()
        ):
            return response

        mimetype = response.mimetype or ''
        if not (
            mimetype.startswith('text/')
            or mimetype in ('application/json', 'application/javascript', 'text/javascript')
        ):
            return response

        body = response.get_data()
        if len(body) < 1024:
            return response

        compressed = gzip.compress(body, compresslevel=5)
        if len(compressed) < len(body):
            response.set_data(compressed)
            response.headers['Content-Encoding'] = 'gzip'
            response.headers['Vary'] = 'Accept-Encoding'
            response.headers['Content-Length'] = str(len(compressed))
        return response


    # Note: MAX_CONTENT_LENGTH is set to 100MB in config.py.
    # Do NOT override it here with a smaller value.


    # Error handlers
    from flask import render_template

    @app.errorhandler(404)
    def not_found(e):
        return render_template('404.html'), 404

    @app.errorhandler(500)
    def server_error(e):
        return render_template('500.html'), 500

    @app.errorhandler(413)
    def too_large(e):
        return jsonify({'error': 'File too large. Maximum size is 100MB.'}), 413

    @app.errorhandler(429)
    def rate_limited(e):
        return jsonify({'error': 'Too many requests. Please slow down.'}), 429

    logger.info("DeepGuard application initialized")
    logger.info(f"Upload folder: {app.config['UPLOAD_FOLDER']}")

    return app


def _schedule_detector_warmup(app):
    """Quietly preload Ensemble + FTCN models ~2s after boot so the first scan is instant."""
    def _warmup():
        time.sleep(2.0)
        with app.app_context():
            try:
                from models.detector import get_detector
                from models.ftcn_detector import get_ftcn_detector
                get_detector(app.config.get('MODEL_PATH'))
                get_ftcn_detector(app.config.get('FTCN_WEIGHTS_PATH'))
                logger.info("Background AI model warmup completed.")
            except Exception:
                logger.warning("Background AI model warmup failed", exc_info=True)

    threading.Thread(target=_warmup, daemon=True).start()


if __name__ == '__main__':
    app = create_app()
    _schedule_detector_warmup(app)
    print("""
    ==================================================
    
       DeepGuard - Deepfake Detection
       Real-Time Video Communication Platform
    
       Server:  http://localhost:5001
       Auth:    JWT + Session
       Calls:   WebRTC + SocketIO
    
    ==================================================
    """)
    app._socketio.run(app, debug=True, use_reloader=False, host='0.0.0.0', port=5001, allow_unsafe_werkzeug=True)
