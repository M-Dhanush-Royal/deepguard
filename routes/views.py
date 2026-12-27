"""
DeepGuard — View Routes

Serves the frontend HTML pages with authentication.
"""

from flask import Blueprint, render_template, Response, g
from flask_login import login_required

views_bp = Blueprint('views', __name__)


_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="7" fill="#0f0f1a"/>'
    '<path d="M16 5l9 4v6c0 5.6-3.8 10.6-9 12-5.2-1.4-9-6.4-9-12V9l9-4z" '
    'fill="none" stroke="#6366f1" stroke-width="2.2" stroke-linejoin="round"/>'
    '<circle cx="16" cy="15" r="3" fill="#6366f1"/>'
    '</svg>'
)


@views_bp.route('/favicon.ico')
def favicon():
    """Serve inline SVG favicon to avoid 404 console errors."""
    return Response(
        _FAVICON_SVG,
        mimetype='image/svg+xml',
        headers={'Cache-Control': 'public, max-age=86400'},
    )


@views_bp.route('/')
def index():
    """Landing page."""
    return render_template('index.html')


@views_bp.route('/login')
def login_page():
    """Login page."""
    return render_template('login.html')


@views_bp.route('/register')
def register_page():
    """Registration page."""
    return render_template('register.html')


@views_bp.route('/webcam')
@login_required
def webcam():
    """Live webcam detection page (requires login)."""
    return render_template('webcam.html')


@views_bp.route('/upload')
@login_required
def upload():
    """Video upload analysis page (requires login)."""
    return render_template('upload.html')


@views_bp.route('/dashboard')
@login_required
def dashboard():
    """Detection history dashboard (requires login)."""
    return render_template('dashboard.html')


@views_bp.route('/videocall')
@login_required
def videocall():
    """Video call room page (requires login)."""
    return render_template('videocall.html')


@views_bp.route('/history')
@login_required
def history():
    """Forensic security history and timeline (requires login)."""
    return render_template('history.html')


@views_bp.route('/reports')
@views_bp.route('/incidents')
@login_required
def reports():
    """Security incident center and formal investigation reports (requires login)."""
    return render_template('reports.html')


@views_bp.route('/profile')
@login_required
def profile():
    """User profile page (requires login)."""
    return render_template('profile.html')

