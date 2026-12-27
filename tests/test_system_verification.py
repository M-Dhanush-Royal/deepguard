import pytest
from app import create_app
from models.models import User, db
from werkzeug.security import generate_password_hash


@pytest.fixture
def test_client():
    app = create_app({'TESTING': True, 'WTF_CSRF_ENABLED': False})

    with app.app_context():
        user = User.query.filter_by(username="verify_operator").first()
        pw_hash = generate_password_hash("OperatorPass123!", method='pbkdf2:sha256:260000')
        if not user:
            user = User(username="verify_operator", email="operator@deepguard.internal", password_hash=pw_hash)
            db.session.add(user)
        else:
            user.password_hash = pw_hash
        db.session.commit()
        user_id = user.id

    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess['_user_id'] = str(user_id)
            sess['_fresh'] = True
        yield client, app, user_id


def test_unauthenticated_page_access_controls():
    """Verify unauthenticated requests to protected pages are properly redirected."""
    app = create_app({'TESTING': True})

    protected_routes = [
        '/dashboard',
        '/upload',
        '/webcam',
        '/videocall',
        '/history',
        '/reports',
        '/incidents',
        '/profile',
    ]

    with app.test_client() as anon_client:
        for route in protected_routes:
            resp = anon_client.get(route)
            assert resp.status_code in [302, 401], f"Route {route} was accessible without authentication"


def test_public_pages_accessibility():
    """Verify public pages render correctly without authentication."""
    app = create_app({'TESTING': True})

    public_routes = ['/', '/login', '/register']
    with app.test_client() as client:
        for route in public_routes:
            resp = client.get(route)
            assert resp.status_code == 200, f"Public route {route} failed to load"
            html = resp.data.decode('utf-8')
            assert 'viewport' in html.lower(), f"Viewport meta tag missing on {route}"


def test_authenticated_page_rendering_and_viewports(test_client):
    """Verify all protected pages render HTTP 200 with responsive viewport tags and core components."""
    client, app, user_id = test_client

    routes = [
        ('/', 'Real-Time Deepfake Detection for Secure Video Communication'),
        ('/dashboard', 'DASHBOARD'),
        ('/upload', 'VIDEO ANALYSIS'),
        ('/webcam', 'LIVE WEBCAM ANALYSIS'),
        ('/videocall', 'SECURE VIDEO CALL'),
        ('/history', 'SECURITY HISTORY'),
        ('/reports', 'SECURITY INCIDENT CENTER'),
        ('/incidents', 'SECURITY INCIDENT CENTER'),
        ('/profile', 'PROFILE &amp; SECURITY'),
    ]

    for route, expected_keyword in routes:
        resp = client.get(route)
        assert resp.status_code == 200, f"Route {route} returned status {resp.status_code}"
        html = resp.data.decode('utf-8')

        # 1. Responsive Viewport Meta Check
        assert '<meta name="viewport" content="width=device-width, initial-scale=1.0">' in html, \
            f"Missing or malformed responsive viewport meta tag on {route}"

        # 2. Page Content Keyword Check
        assert expected_keyword in html or expected_keyword.replace('&amp;', '&') in html, \
            f"Expected keyword '{expected_keyword}' not found on {route}"

        # 3. Base Navigation Shell Check
        assert 'id="navbar"' in html, f"Navbar missing on {route}"
        assert 'id="alarmToggleBtn"' in html, f"Alarm toggle button missing on {route}"
        assert 'id="navLinks"' in html, f"Nav links missing on {route}"


def test_core_api_endpoints_health_and_schema(test_client):
    """Verify core API endpoints return expected structure and statuses."""
    client, app, user_id = test_client

    # 1. Health check
    res_health = client.get('/api/health')
    assert res_health.status_code == 200
    data_health = res_health.get_json()
    assert 'status' in data_health
    assert data_health['status'] in ['ok', 'healthy']

    # 2. Dashboard stats
    res_stats = client.get('/api/dashboard/stats')
    assert res_stats.status_code == 200
    data_stats = res_stats.get_json()
    assert 'total_detections' in data_stats
    assert 'fake_detections' in data_stats

    # 3. Detections history
    res_history = client.get('/api/history?limit=10')
    assert res_history.status_code == 200
    data_history = res_history.get_json()
    assert 'history' in data_history
    assert isinstance(data_history['history'], list)

    # 4. Reports incidents
    res_reports = client.get('/api/reports')
    assert res_reports.status_code == 200
    data_reports = res_reports.get_json()
    assert 'reports' in data_reports
    assert isinstance(data_reports['reports'], list)

    # 5. Calls history
    res_calls = client.get('/api/calls')
    assert res_calls.status_code == 200
    data_calls = res_calls.get_json()
    assert 'calls' in data_calls
    assert isinstance(data_calls['calls'], list)

    # 6. Current User Profile
    res_me = client.get('/auth/me')
    assert res_me.status_code == 200
    data_me = res_me.get_json()
    assert 'user' in data_me
    assert data_me['user']['username'] == 'verify_operator'
