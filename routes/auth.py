"""
DeepGuard â€” Authentication Routes (Security Hardened)

Handles user registration, login, logout, and profile
with rate limiting, brute force protection, and input validation.
"""

import logging
import re
import secrets
from flask import Blueprint, request, jsonify, make_response, current_app, redirect, url_for, session
from flask_login import login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from authlib.integrations.flask_client import OAuth
from models.models import db, User
from utils.security import (
    rate_limit, brute_force, sanitize_string,
    validate_email, validate_password_strength, validate_username,
    log_security_event
)
from datetime import datetime

logger = logging.getLogger(__name__)
auth_bp = Blueprint('auth', __name__, url_prefix='/auth')

oauth = OAuth()


def init_oauth(app):
    """Initialize Authlib OAuth with the Flask application."""
    oauth.init_app(app)
    oauth.register(
        name='google',
        client_id=app.config.get('GOOGLE_CLIENT_ID'),
        client_secret=app.config.get('GOOGLE_CLIENT_SECRET'),
        server_metadata_url='https://accounts.google.com/.well-known/openid-configuration',
        authorize_url='https://accounts.google.com/o/oauth2/v2/auth',
        access_token_url='https://oauth2.googleapis.com/token',
        userinfo_endpoint='https://openidconnect.googleapis.com/v1/userinfo',
        jwks_uri='https://www.googleapis.com/oauth2/v3/certs',
        client_kwargs={'scope': 'openid email profile'}
    )


@auth_bp.route('/register', methods=['POST'])
@rate_limit(max_requests=5, window_seconds=60)  # 5 registrations per minute per IP
def register():
    """
    Register a new user account.

    Expects JSON: { username, email, password }
    """
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No data provided'}), 400

    username = sanitize_string(data.get('username', ''), max_length=30)
    email = sanitize_string(data.get('email', ''), max_length=254).lower()
    password = data.get('password', '')

    valid, msg = validate_username(username)
    if not valid:
        return jsonify({'error': msg}), 400

    if not validate_email(email):
        return jsonify({'error': 'Valid email address is required'}), 400

    valid, msg = validate_password_strength(password)
    if not valid:
        return jsonify({'error': msg}), 400

    # Check if exists
    if User.query.filter_by(email=email).first():
        return jsonify({'error': 'Email already registered'}), 409
    if User.query.filter_by(username=username).first():
        return jsonify({'error': 'Username already taken'}), 409

    try:
        password_hash = generate_password_hash(password, method='pbkdf2:sha256:260000')
        new_user = User(username=username, email=email, password_hash=password_hash)
        db.session.add(new_user)
        db.session.commit()

        log_security_event('USER_REGISTERED', f'username={username}', 'INFO')

        return jsonify({
            'status': 'success',
            'message': 'Account created successfully',
            'user_id': new_user.id
        }), 201

    except Exception as e:
        db.session.rollback()
        logger.error(f"Registration error: {str(e)}")
        return jsonify({'error': 'Failed to create account'}), 500


@auth_bp.route('/login', methods=['POST'])
@rate_limit(max_requests=10, window_seconds=60)
def login():
    """
    Authenticate user and set Flask-Login session.

    Expects JSON: { email, password }
    """
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No data provided'}), 400

    email = sanitize_string(data.get('email', ''), max_length=254).lower()
    password = data.get('password', '')

    if not email or not password:
        return jsonify({'error': 'Email and password are required'}), 400

    # Check brute force lockout
    ip = request.remote_addr or '0.0.0.0'
    locked, remaining = brute_force.is_locked(email)
    if locked:
        log_security_event('LOGIN_LOCKED', f'email={email} remaining={remaining}s')
        return jsonify({
            'error': f'Account temporarily locked. Try again in {remaining} seconds.',
            'locked': True,
            'retry_after': remaining
        }), 429

    ip_locked, ip_remaining = brute_force.is_locked(ip)
    if ip_locked:
        log_security_event('IP_LOCKED', f'ip={ip} remaining={ip_remaining}s')
        return jsonify({
            'error': f'Too many failed attempts. Try again in {ip_remaining} seconds.',
            'locked': True,
            'retry_after': ip_remaining
        }), 429

    # Find user
    user = User.query.filter_by(email=email).first()
    if not user:
        brute_force.record_failure(ip)
        attempts = brute_force.attempts_remaining(ip)
        log_security_event('LOGIN_FAILED', f'email={email} reason=not_found')
        return jsonify({
            'error': 'Invalid email or password',
            'attempts_remaining': attempts
        }), 401

    # Check password
    if not check_password_hash(user.password_hash, password):
        brute_force.record_failure(email)
        brute_force.record_failure(ip)
        attempts = brute_force.attempts_remaining(email)
        log_security_event('LOGIN_FAILED', f'email={email} reason=wrong_password')
        return jsonify({
            'error': 'Invalid email or password',
            'attempts_remaining': attempts
        }), 401

    # Success
    brute_force.record_success(email)
    brute_force.record_success(ip)

    login_user(user, remember=True)
    user.last_login = datetime.utcnow()
    db.session.commit()
    from app import invalidate_user_cache
    invalidate_user_cache(user.id)

    log_security_event('LOGIN_SUCCESS', f'username={user.username}', 'INFO')

    return jsonify({
        'status': 'success',
        'user': {
            'id': user.id,
            'username': user.username,
            'email': user.email,
            'avatar_color': user.avatar_color
        }
    })


@auth_bp.route('/logout', methods=['POST'])
@login_required
def logout():
    """Logout and clear session."""
    from app import invalidate_user_cache
    uid = getattr(current_user, 'id', None)
    logout_user()
    if uid is not None:
        invalidate_user_cache(uid)
    log_security_event('LOGOUT', '', 'INFO')
    return jsonify({'status': 'success', 'message': 'Logged out'})


@auth_bp.route('/me', methods=['GET'])
def get_profile():
    """Get current user profile."""
    if not current_user.is_authenticated:
        return jsonify({'error': 'Unauthorized'}), 401
    return jsonify({
        'user': {
            'id': current_user.id,
            'username': current_user.username,
            'email': current_user.email,
            'avatar_color': current_user.avatar_color,
            'created_at': current_user.created_at,
            'last_login': current_user.last_login
        }
    })


@auth_bp.route('/change-password', methods=['POST'])
@login_required
@rate_limit(max_requests=3, window_seconds=300)
def change_password():
    """Change user password."""
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No data provided'}), 400

    current_pw = data.get('current_password', '')
    new_pw = data.get('new_password', '')

    if not current_pw or not new_pw:
        return jsonify({'error': 'Both current and new password are required'}), 400

    valid, msg = validate_password_strength(new_pw)
    if not valid:
        return jsonify({'error': msg}), 400

    if not check_password_hash(current_user.password_hash, current_pw):
        log_security_event('PASSWORD_CHANGE_FAILED', f'user={current_user.username}')
        return jsonify({'error': 'Current password is incorrect'}), 401

    new_hash = generate_password_hash(new_pw, method='pbkdf2:sha256:260000')
    current_user.password_hash = new_hash
    db.session.commit()
    from app import invalidate_user_cache
    invalidate_user_cache(current_user.id)

    log_security_event('PASSWORD_CHANGED', f'user={current_user.username}', 'INFO')
    return jsonify({'status': 'success', 'message': 'Password updated'})


# ============================================================
# GOOGLE OAUTH 2.0 / OPENID CONNECT ROUTES
# ============================================================

@auth_bp.route('/google', methods=['GET'])
def google_login():
    """
    Initiate Google OAuth 2.0 / OpenID Connect authorization flow.
    Redirects user to Google's consent screen.
    """
    client_id = current_app.config.get('GOOGLE_CLIENT_ID')
    client_secret = current_app.config.get('GOOGLE_CLIENT_SECRET')

    if not client_id or not client_secret:
        logger.warning("Google login attempted but GOOGLE_CLIENT_ID or GOOGLE_CLIENT_SECRET is missing.")
        log_security_event('GOOGLE_LOGIN_FAILED', 'reason=missing_oauth_configuration', 'WARNING')
        return redirect(url_for('views.login_page', error='Google OAuth is not configured on this server.'))

    # Ensure client credentials match current application configuration
    oauth.google.client_id = client_id
    oauth.google.client_secret = client_secret

    redirect_uri = current_app.config.get(
        'GOOGLE_REDIRECT_URI',
        url_for('auth.google_callback', _external=True)
    )

    try:
        return oauth.google.authorize_redirect(redirect_uri)
    except Exception as e:
        logger.error(f"Error initiating Google OAuth redirect: {e}")
        log_security_event('GOOGLE_LOGIN_FAILED', f'reason=init_exception: {str(e)[:50]}', 'WARNING')
        return redirect(url_for('views.login_page', error='Failed to initiate Google authentication.'))


@auth_bp.route('/google/callback', methods=['GET'])
def google_callback():
    """
    Handle Google OAuth 2.0 / OpenID Connect callback.
    Authenticates existing user or creates a new user, then logs in with Flask-Login.
    """
    # 1. Check for user cancellation or Google authorization error
    error = request.args.get('error')
    if error:
        log_security_event('GOOGLE_LOGIN_FAILED', f'reason=google_callback_error error={error}', 'WARNING')
        return redirect(url_for('views.login_page', error='Google authentication was cancelled or denied.'))

    client_id = current_app.config.get('GOOGLE_CLIENT_ID')
    client_secret = current_app.config.get('GOOGLE_CLIENT_SECRET')
    if not client_id or not client_secret:
        log_security_event('GOOGLE_LOGIN_FAILED', 'reason=missing_oauth_configuration', 'WARNING')
        return redirect(url_for('views.login_page', error='Google OAuth is not configured on this server.'))

    # Ensure client credentials match current application configuration
    oauth.google.client_id = client_id
    oauth.google.client_secret = client_secret

    # 2. Exchange authorization code for tokens
    try:
        token = oauth.google.authorize_access_token()
    except Exception as e:
        logger.error(f"Google OAuth token exchange error: {e}")
        log_security_event('GOOGLE_LOGIN_FAILED', f'reason=token_exchange_error: {type(e).__name__}', 'WARNING')
        return redirect(url_for('views.login_page', error='Google authentication failed. Please try again.'))

    # 3. Retrieve user information from token or userinfo endpoint
    userinfo = token.get('userinfo') if token else None
    if not userinfo:
        try:
            userinfo = oauth.google.userinfo(token=token)
        except Exception as e:
            logger.warning(f"Could not retrieve userinfo via endpoint: {e}")

    if not userinfo or not userinfo.get('email'):
        log_security_event('GOOGLE_LOGIN_FAILED', 'reason=missing_email', 'WARNING')
        return redirect(url_for('views.login_page', error='Could not retrieve verified email from Google.'))

    raw_email = userinfo.get('email', '')
    email = sanitize_string(raw_email, max_length=254).lower()
    google_id = str(userinfo.get('sub', '')) if userinfo.get('sub') else None
    display_name = userinfo.get('name') or userinfo.get('given_name') or ''

    if not validate_email(email):
        log_security_event('GOOGLE_LOGIN_FAILED', f'reason=invalid_email email={email}', 'WARNING')
        return redirect(url_for('views.login_page', error='Invalid email address returned from Google.'))

    try:
        user = User.query.filter_by(email=email).first()

        if user:
            # Existing user - link Google ID/provider if not yet linked
            if google_id and not user.google_id:
                user.google_id = google_id
            if not user.auth_provider:
                user.auth_provider = 'google'
            user.last_login = datetime.utcnow()
            db.session.commit()

            login_user(user, remember=True)
            from app import invalidate_user_cache
            invalidate_user_cache(user.id)
            log_security_event('GOOGLE_LOGIN_SUCCESS', f'username={user.username} existing_user=True', 'INFO')
            return redirect(url_for('views.dashboard'))

        else:
            # New user creation
            # Derive valid username
            base_candidate = ''
            if display_name:
                cleaned = re.sub(r'[^a-zA-Z0-9_.-]', '', display_name.replace(' ', '.'))
                if len(cleaned) >= 3:
                    base_candidate = cleaned[:24]

            if not base_candidate:
                email_prefix = re.sub(r'[^a-zA-Z0-9_.-]', '', email.split('@')[0])
                if len(email_prefix) >= 3:
                    base_candidate = email_prefix[:24]
                else:
                    base_candidate = f"user_{secrets.token_hex(4)}"

            # Ensure valid format according to validate_username
            valid, _ = validate_username(base_candidate)
            if not valid:
                base_candidate = f"user_{secrets.token_hex(4)}"

            # Handle collision
            candidate = base_candidate
            counter = 1
            while User.query.filter_by(username=candidate).first():
                candidate = f"{base_candidate[:24]}_{counter}"
                counter += 1

            unusable_pw = secrets.token_urlsafe(32)
            password_hash = generate_password_hash(unusable_pw, method='pbkdf2:sha256:260000')

            new_user = User(
                username=candidate,
                email=email,
                password_hash=password_hash,
                auth_provider='google',
                google_id=google_id,
                created_at=datetime.utcnow(),
                last_login=datetime.utcnow()
            )
            db.session.add(new_user)
            db.session.commit()

            log_security_event('GOOGLE_USER_CREATED', f'username={new_user.username} email={email}', 'INFO')
            login_user(new_user, remember=True)
            from app import invalidate_user_cache
            invalidate_user_cache(new_user.id)
            log_security_event('GOOGLE_LOGIN_SUCCESS', f'username={new_user.username} existing_user=False', 'INFO')
            return redirect(url_for('views.dashboard'))

    except Exception as e:
        db.session.rollback()
        logger.error(f"Database error during Google login: {e}")
        log_security_event('GOOGLE_LOGIN_FAILED', f'reason=db_error: {str(e)[:50]}', 'CRITICAL')
        return redirect(url_for('views.login_page', error='An error occurred while signing in with Google.'))
