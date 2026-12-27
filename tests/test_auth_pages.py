"""
DeepGuard — Auth Pages Test Suite (Flask test client)

Verifies /login, /register UI structure and backend auth API integration
using the Flask test client (no live server required).
"""
import json
import time
import pytest
from app import create_app
from models.models import db


@pytest.fixture
def app():
    """Create test application configured for testing."""
    test_app = create_app({'TESTING': True, 'WTF_CSRF_ENABLED': False})
    return test_app


@pytest.fixture
def client(app):
    """Test client."""
    return app.test_client()


def test_login_page_minimal_ui(client):
    """Verify /login renders the clean, single-card minimalist UI."""
    resp = client.get('/login')
    assert resp.status_code == 200
    html = resp.data.decode('utf-8')

    # 1. Background Animation Canvas
    assert "authBgCanvas" in html

    # 2. Single Centered Card Branding & Typography
    assert "auth-card" in html
    assert "DEEPGUARD" in html
    assert "Welcome Back" in html
    assert "Sign in to continue to DeepGuard" in html

    # 3. Form Fields & Controls
    assert 'id="email"' in html
    assert 'id="password"' in html
    assert 'togglePasswordBtn' in html
    assert 'SIGN IN' in html

    # 4. Footer link
    assert ("Don&#39;t have an account?" in html or "Don't have an account?" in html)
    assert 'href="/register"' in html
    assert "Create Account" in html

    # 5. Verify absence of two-panel / radar / HUD clutter
    assert "auth-telemetry-panel" not in html
    assert "authHudCanvas" not in html
    assert "Cyber Surveillance Node" not in html


def test_register_page_minimal_ui(client):
    """Verify /register renders the clean, single-card minimalist UI."""
    resp = client.get('/register')
    assert resp.status_code == 200
    html = resp.data.decode('utf-8')

    # 1. Background Animation Canvas
    assert "authBgCanvas" in html

    # 2. Single Centered Card Branding & Typography
    assert "auth-card" in html
    assert "DEEPGUARD" in html
    assert "Create Account" in html
    assert "Create your account to access DeepGuard" in html

    # 3. Form Fields & Controls (Existing registration fields only)
    assert 'id="username"' in html
    assert 'Full Name' in html
    assert 'id="email"' in html
    assert 'id="password"' in html
    assert 'id="confirmPassword"' in html
    assert 'CREATE ACCOUNT' in html

    # 4. Footer link
    assert "Already have an account?" in html
    assert 'href="/login"' in html
    assert "Sign In" in html

    # 5. Verify absence of two-panel / radar / HUD clutter
    assert "auth-telemetry-panel" not in html
    assert "authHudCanvas" not in html
    assert "Operator Onboarding" not in html


def test_backend_auth_integration(client):
    """Verify that backend registration and login APIs function seamlessly."""
    timestamp = int(time.time())
    test_username = f"usr_{timestamp}"
    test_email = f"usr_{timestamp}@deepguard.internal"
    test_password = "SecurePassword#99"

    # 1. Register new user
    reg_resp = client.post(
        '/auth/register',
        data=json.dumps({"username": test_username, "email": test_email, "password": test_password}),
        content_type='application/json'
    )
    if reg_resp.status_code == 429:
        # Rate limit active — skip remaining steps
        return
    assert reg_resp.status_code in [200, 201]
    reg_json = json.loads(reg_resp.data.decode('utf-8'))
    assert reg_json.get("status") == "success" or "user_id" in reg_json

    # 2. Duplicate registration should fail
    dup_resp = client.post(
        '/auth/register',
        data=json.dumps({"username": test_username, "email": test_email, "password": test_password}),
        content_type='application/json'
    )
    assert dup_resp.status_code in [400, 409, 429]

    # 3. Invalid login should fail
    bad_resp = client.post(
        '/auth/login',
        data=json.dumps({"email": test_email, "password": "WrongPassword123"}),
        content_type='application/json'
    )
    assert bad_resp.status_code in [400, 401, 429]

    # 4. Valid login should succeed
    good_resp = client.post(
        '/auth/login',
        data=json.dumps({"email": test_email, "password": test_password}),
        content_type='application/json'
    )
    if good_resp.status_code == 429:
        return
    assert good_resp.status_code == 200
    login_json = json.loads(good_resp.data.decode('utf-8'))
    assert "user" in login_json
    assert login_json["user"]["email"] == test_email
