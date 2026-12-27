"""
DeepGuard â€” Google OAuth and Auth Integration Test Suite

Verifies:
1. GET /login renders Google button and OR divider cleanly.
2. GET /auth/google redirects cleanly when unconfigured or configured.
3. GET /auth/google/callback handles errors cleanly.
4. Existing registration, login, logout, and /auth/me remain fully functional.
5. Protected routes redirect unauthenticated users to /login.
6. Google OAuth user provisioning (existing user linking & new user creation).
"""

import pytest
import secrets
from unittest.mock import patch, MagicMock
from app import create_app
from models.models import db, User


@pytest.fixture
def app():
    """Create test application configured for testing."""
    test_app = create_app({'TESTING': True, 'WTF_CSRF_ENABLED': False})
    return test_app


@pytest.fixture
def client(app):
    """Test client."""
    return app.test_client()


def test_login_page_renders_google_button(client):
    """Verify /login contains the Continue with Google button and OR divider."""
    response = client.get('/login')
    assert response.status_code == 200
    html = response.data.decode('utf-8')

    # Existing form elements
    assert 'id="email"' in html
    assert 'id="password"' in html
    assert 'SIGN IN' in html

    # Google Login Button and Divider
    assert 'auth-divider' in html
    assert 'OR' in html
    assert 'Continue with Google' in html
    assert 'href="/auth/google"' in html
    assert 'id="googleLoginBtn"' in html


def test_auth_me_unauthenticated(client):
    """Verify GET /auth/me returns 401 when not logged in."""
    response = client.get('/auth/me')
    assert response.status_code == 401


def test_protected_routes_require_login(client):
    """Verify protected view routes redirect unauthenticated users to /login."""
    protected_urls = [
        '/dashboard',
        '/upload',
        '/webcam',
        '/videocall',
        '/history',
        '/reports',
        '/profile',
    ]
    for url in protected_urls:
        response = client.get(url)
        assert response.status_code == 302
        assert '/login' in response.headers.get('Location', '')


def test_google_login_unconfigured(client, app):
    """Verify /auth/google redirects to /login with error when OAuth is unconfigured."""
    with app.app_context():
        orig_id = app.config.get('GOOGLE_CLIENT_ID')
        orig_sec = app.config.get('GOOGLE_CLIENT_SECRET')
        app.config['GOOGLE_CLIENT_ID'] = None
        app.config['GOOGLE_CLIENT_SECRET'] = None
        try:
            response = client.get('/auth/google')
            assert response.status_code == 302
            assert '/login' in response.headers.get('Location', '')
            assert 'error=' in response.headers.get('Location', '')
        finally:
            app.config['GOOGLE_CLIENT_ID'] = orig_id
            app.config['GOOGLE_CLIENT_SECRET'] = orig_sec


def test_google_login_configured_redirects_to_google(client, app):
    """Verify /auth/google redirects to Google authorization URL when credentials exist.

    Uses unittest.mock to patch authorize_redirect so no real network call is made.
    The test verifies the route calls authorize_redirect when credentials are present
    and returns a 302 to an OAuth URL.
    """
    from unittest.mock import patch, MagicMock
    from werkzeug.wrappers import Response as WerkzeugResponse

    with app.app_context():
        orig_id = app.config.get('GOOGLE_CLIENT_ID')
        orig_sec = app.config.get('GOOGLE_CLIENT_SECRET')
        app.config['GOOGLE_CLIENT_ID'] = 'dummy-client-id.apps.googleusercontent.com'
        app.config['GOOGLE_CLIENT_SECRET'] = 'dummy-client-secret'
        try:
            from routes.auth import oauth
            # Build a fake redirect response that mimics what Authlib returns
            fake_redirect = WerkzeugResponse(
                status=302,
                headers={
                    'Location': (
                        'https://accounts.google.com/o/oauth2/v2/auth'
                        '?client_id=dummy-client-id.apps.googleusercontent.com'
                        '&response_type=code'
                        '&scope=openid+email+profile'
                        '&redirect_uri=http%3A%2F%2Flocalhost%2Fauth%2Fgoogle%2Fcallback'
                        '&state=mock_state'
                    )
                }
            )
            with patch.object(oauth.google, 'authorize_redirect', return_value=fake_redirect):
                response = client.get('/auth/google')
                assert response.status_code == 302
                location = response.headers.get('Location', '')
                assert 'accounts.google.com' in location
                assert 'client_id=dummy-client-id' in location
                assert 'response_type=code' in location
        finally:
            app.config['GOOGLE_CLIENT_ID'] = orig_id
            app.config['GOOGLE_CLIENT_SECRET'] = orig_sec


def test_google_callback_user_cancelled(client):
    """Verify callback handles user cancellation gracefully."""
    response = client.get('/auth/google/callback?error=access_denied')
    assert response.status_code == 302
    location = response.headers.get('Location', '')
    assert '/login' in location
    assert 'error=' in location


def test_google_callback_mock_flow_new_and_existing_user(client, app):
    """
    Verify callback completes login flow for new user creation and existing user login.
    Uses mocked OAuth token exchange to simulate Google authentication.
    """
    test_id = secrets.token_hex(4)
    google_email = f"oauth_test_{test_id}@example.com"
    mock_userinfo = {
        'sub': f'google_sub_{test_id}',
        'email': google_email,
        'name': f'OAuth Test {test_id}',
        'email_verified': True
    }
    mock_token = {
        'access_token': 'mock-access-token',
        'id_token': 'mock-id-token',
        'userinfo': mock_userinfo
    }

    with app.app_context():
        app.config['GOOGLE_CLIENT_ID'] = 'mock-id'
        app.config['GOOGLE_CLIENT_SECRET'] = 'mock-secret'

        from routes.auth import oauth
        with patch.object(oauth.google, 'authorize_access_token', return_value=mock_token):
            # 1. New User Flow
            resp1 = client.get('/auth/google/callback')
            assert resp1.status_code == 302
            assert resp1.headers.get('Location', '').endswith('/dashboard')

            # Verify user created in DB
            created_user = User.query.filter_by(email=google_email).first()
            assert created_user is not None
            assert created_user.auth_provider == 'google'
            assert created_user.google_id == f'google_sub_{test_id}'
            assert created_user.password_hash != ''

            # Verify authenticated session can access /dashboard and /auth/me
            me_resp = client.get('/auth/me')
            assert me_resp.status_code == 200
            assert me_resp.get_json()['user']['email'] == google_email

            dash_resp = client.get('/dashboard')
            assert dash_resp.status_code == 200

            # Logout
            client.post('/auth/logout')

            # 2. Existing User Flow (linking / logging in)
            resp2 = client.get('/auth/google/callback')
            assert resp2.status_code == 302
            assert resp2.headers.get('Location', '').endswith('/dashboard')

            # User count should not have increased
            count = User.query.filter_by(email=google_email).count()
            assert count == 1

            # Clean up test user
            db.session.delete(created_user)
            db.session.commit()


def test_standard_email_password_flow(client, app):
    """Verify that traditional email/password registration, login, and logout remain functional."""
    rand_hex = secrets.token_hex(4)
    username = f"user_{rand_hex}"
    email = f"user_{rand_hex}@deepguard.internal"
    password = "StrongPassword#2026"

    # 1. Register
    reg_res = client.post('/auth/register', json={
        'username': username,
        'email': email,
        'password': password
    })
    assert reg_res.status_code == 201

    # 2. Login
    login_res = client.post('/auth/login', json={
        'email': email,
        'password': password
    })
    assert login_res.status_code == 200
    assert login_res.get_json()['status'] == 'success'

    # 3. Access profile via /auth/me
    me_res = client.get('/auth/me')
    assert me_res.status_code == 200
    assert me_res.get_json()['user']['email'] == email

    # 4. Access protected page
    dash_res = client.get('/dashboard')
    assert dash_res.status_code == 200

    # 5. Logout
    logout_res = client.post('/auth/logout')
    assert logout_res.status_code == 200

    # 6. Verify protected access fails after logout
    dash_after = client.get('/dashboard')
    assert dash_after.status_code == 302

    # Clean up test user
    with app.app_context():
        u = User.query.filter_by(email=email).first()
        if u:
            db.session.delete(u)
            db.session.commit()
