"""
DeepGuard — Security Middleware

Comprehensive security hardening: rate limiting, brute force protection,
secure headers, input sanitization, and request validation.
"""

import time
import re
import logging
import hashlib
from functools import wraps
from collections import defaultdict
from flask import request, jsonify, g

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════
#  Rate Limiter (in-memory, per IP)
# ══════════════════════════════════════════════════════

class RateLimiter:
    """
    Sliding-window rate limiter per IP address.
    Protects against brute force and DDoS.
    """

    def __init__(self):
        self._requests = defaultdict(list)  # IP -> [timestamps]
        self._blocked = {}  # IP -> unblock_time

    def _get_client_ip(self):
        """Get real client IP (handles proxies)."""
        forwarded = request.headers.get('X-Forwarded-For', '')
        if forwarded:
            return forwarded.split(',')[0].strip()
        return request.remote_addr or '0.0.0.0'

    def _cleanup(self, ip, window):
        """Remove expired entries."""
        cutoff = time.time() - window
        self._requests[ip] = [t for t in self._requests[ip] if t > cutoff]

    def is_blocked(self, ip):
        """Check if IP is temporarily blocked."""
        if ip in self._blocked:
            if time.time() < self._blocked[ip]:
                return True
            del self._blocked[ip]
        return False

    def block_ip(self, ip, duration_seconds=300):
        """Block an IP for a duration (e.g., after too many failed logins)."""
        self._blocked[ip] = time.time() + duration_seconds
        logger.warning(f"IP blocked for {duration_seconds}s: {ip}")

    def check(self, max_requests, window_seconds):
        """
        Check rate limit. Returns (allowed: bool, retry_after: int).
        """
        ip = self._get_client_ip()

        if self.is_blocked(ip):
            retry = int(self._blocked[ip] - time.time())
            return False, retry

        self._cleanup(ip, window_seconds)
        self._requests[ip].append(time.time())

        if len(self._requests[ip]) > max_requests:
            return False, window_seconds

        return True, 0


# Global rate limiter instance
rate_limiter = RateLimiter()


def rate_limit(max_requests=30, window_seconds=60):
    """
    Decorator: rate-limit a route.
    Default: 30 requests per minute per IP.
    """
    def decorator(f):
        @wraps(f)
        def wrapped(*args, **kwargs):
            allowed, retry_after = rate_limiter.check(max_requests, window_seconds)
            if not allowed:
                logger.warning(f"Rate limit exceeded for {rate_limiter._get_client_ip()} on {request.path}")
                resp = jsonify({
                    'error': 'Too many requests. Please try again later.',
                    'retry_after': retry_after
                })
                resp.status_code = 429
                resp.headers['Retry-After'] = str(retry_after)
                return resp
            return f(*args, **kwargs)
        return wrapped
    return decorator


# ══════════════════════════════════════════════════════
#  Brute Force Protection (Login)
# ══════════════════════════════════════════════════════

class BruteForceProtector:
    """Tracks failed login attempts and locks accounts/IPs."""

    def __init__(self, max_attempts=5, lockout_seconds=300):
        self.max_attempts = max_attempts
        self.lockout_seconds = lockout_seconds
        self._attempts = defaultdict(list)  # key -> [timestamps]
        self._locked = {}  # key -> unlock_time

    def _key(self, identifier):
        """Hash the identifier for privacy."""
        return hashlib.sha256(identifier.encode()).hexdigest()[:16]

    def is_locked(self, identifier):
        """Check if identifier (email/IP) is locked out."""
        key = self._key(identifier)
        if key in self._locked:
            if time.time() < self._locked[key]:
                remaining = int(self._locked[key] - time.time())
                return True, remaining
            del self._locked[key]
            self._attempts[key] = []
        return False, 0

    def record_failure(self, identifier):
        """Record a failed attempt. Returns True if now locked."""
        key = self._key(identifier)
        now = time.time()

        # Cleanup old attempts
        cutoff = now - self.lockout_seconds
        self._attempts[key] = [t for t in self._attempts[key] if t > cutoff]
        self._attempts[key].append(now)

        if len(self._attempts[key]) >= self.max_attempts:
            self._locked[key] = now + self.lockout_seconds
            logger.warning(f"Account locked due to {self.max_attempts} failed attempts: {identifier}")
            return True
        return False

    def record_success(self, identifier):
        """Clear attempts on successful login."""
        key = self._key(identifier)
        self._attempts.pop(key, None)
        self._locked.pop(key, None)

    def attempts_remaining(self, identifier):
        key = self._key(identifier)
        cutoff = time.time() - self.lockout_seconds
        recent = [t for t in self._attempts.get(key, []) if t > cutoff]
        return max(0, self.max_attempts - len(recent))


# Global brute force protector
brute_force = BruteForceProtector(max_attempts=5, lockout_seconds=300)


# ══════════════════════════════════════════════════════
#  Secure Headers
# ══════════════════════════════════════════════════════

def apply_security_headers(response):
    """
    Add security headers to every response.
    Protects against XSS, clickjacking, MIME sniffing, etc.
    """
    # Prevent clickjacking
    response.headers['X-Frame-Options'] = 'DENY'

    # Prevent MIME type sniffing
    response.headers['X-Content-Type-Options'] = 'nosniff'

    # XSS protection (legacy browsers)
    response.headers['X-XSS-Protection'] = '1; mode=block'

    # Referrer policy
    response.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'

    # Permissions policy (disable unnecessary browser features)
    response.headers['Permissions-Policy'] = 'geolocation=(), payment=(), usb=()'

    # Content Security Policy
    response.headers['Content-Security-Policy'] = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' 'unsafe-eval' https://cdn.socket.io https://cdn.jsdelivr.net https://cdnjs.cloudflare.com; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data: blob:; "
        "connect-src 'self' ws: wss:; "
        "media-src 'self' blob:; "
        "frame-src 'none';"
    )

    # Strict Transport Security (when using HTTPS)
    response.headers['Strict-Transport-Security'] = 'max-age=31536000; includeSubDomains'

    # Cache control: disable caching for sensitive endpoints, allow browser caching for static assets
    if request.path.startswith(('/auth/', '/api/', '/profile')):
        response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        response.headers['Pragma'] = 'no-cache'
    elif request.path.startswith('/static/'):
        response.headers.setdefault('Cache-Control', 'public, max-age=86400')

    return response


# ══════════════════════════════════════════════════════
#  Input Sanitization
# ══════════════════════════════════════════════════════

def sanitize_string(value, max_length=200, allow_html=False):
    """
    Sanitize user input string.
    - Strip whitespace
    - Enforce max length
    - Remove dangerous HTML/script tags
    """
    if not isinstance(value, str):
        return ''

    value = value.strip()

    if len(value) > max_length:
        value = value[:max_length]

    if not allow_html:
        # Remove script tags
        value = re.sub(r'<script[^>]*>.*?</script>', '', value, flags=re.IGNORECASE | re.DOTALL)
        # Remove event handlers
        value = re.sub(r'\bon\w+\s*=', '', value, flags=re.IGNORECASE)
        # Remove HTML tags
        value = re.sub(r'<[^>]+>', '', value)

    return value


def validate_email(email):
    """Validate email format strictly."""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email)) and len(email) <= 254


def validate_password_strength(password):
    """
    Validate password strength.
    Returns (is_valid, message).
    """
    if len(password) < 6:
        return False, 'Password must be at least 6 characters'
    if len(password) > 128:
        return False, 'Password must be 128 characters or less'
    if password.isdigit():
        return False, 'Password cannot be all numbers'
    if password.lower() in ('password', '123456', 'qwerty', 'abc123', 'password1'):
        return False, 'Password is too common'
    return True, 'OK'


def validate_username(username):
    """
    Validate username format.
    Returns (is_valid, message).
    """
    if len(username) < 3:
        return False, 'Username must be at least 3 characters'
    if len(username) > 30:
        return False, 'Username must be 30 characters or less'
    if not re.match(r'^[a-zA-Z0-9_.-]+$', username):
        return False, 'Username can only contain letters, numbers, dots, hyphens, and underscores'
    return True, 'OK'


# ══════════════════════════════════════════════════════
#  Request Validation
# ══════════════════════════════════════════════════════

def validate_json_request(required_fields=None, max_size_bytes=1048576):
    """
    Decorator: validate incoming JSON requests.
    Checks content type, size, and required fields.
    """
    def decorator(f):
        @wraps(f)
        def wrapped(*args, **kwargs):
            # Check content length
            content_length = request.content_length or 0
            if content_length > max_size_bytes:
                return jsonify({'error': 'Request too large'}), 413

            # Check content type for POST/PUT
            if request.method in ('POST', 'PUT'):
                if not request.is_json:
                    return jsonify({'error': 'Content-Type must be application/json'}), 415

            # Check required fields
            if required_fields:
                data = request.get_json(silent=True) or {}
                missing = [f for f in required_fields if not data.get(f)]
                if missing:
                    return jsonify({
                        'error': f'Missing required fields: {", ".join(missing)}'
                    }), 400

            return f(*args, **kwargs)
        return wrapped
    return decorator


# ══════════════════════════════════════════════════════
#  Security Logging
# ══════════════════════════════════════════════════════

def log_security_event(event_type, details='', severity='WARNING'):
    """Log a security-relevant event."""
    ip = request.remote_addr if request else 'unknown'
    msg = f"[SECURITY] [{event_type}] IP={ip} {details}"
    if severity == 'CRITICAL':
        logger.critical(msg)
    elif severity == 'WARNING':
        logger.warning(msg)
    else:
        logger.info(msg)
