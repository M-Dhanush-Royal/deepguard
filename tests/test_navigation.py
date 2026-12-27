import pytest
from app import create_app
from models.models import User, db

@pytest.fixture
def test_client():
    app = create_app({'TESTING': True, 'WTF_CSRF_ENABLED': False})

    with app.app_context():
        user = User.query.first()
        if not user:
            user = User(username="admin_test", email="admin_test@deepguard.internal", password_hash="dummy")
            db.session.add(user)
            db.session.commit()
        user_id = user.id

    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess['_user_id'] = str(user_id)
            sess['_fresh'] = True
        yield client, app


def test_navigation_destinations_and_active_states(test_client):
    """Verify all 5 destinations render with correct active navigation state for authenticated user."""
    client, app = test_client

    routes_and_checks = [
        ("/", 'href="/" class="active"'),
        ("/webcam", 'href="/webcam" class="active"'),
        ("/upload", 'href="/upload" class="active"'),
        ("/videocall", 'href="/videocall" class="active"'),
        ("/dashboard", 'href="/dashboard" class="active"'),
    ]

    for path, active_snippet in routes_and_checks:
        resp = client.get(path)
        assert resp.status_code == 200, f"Failed to load {path}"
        html = resp.data.decode("utf-8")

        # 1. Common Navigation Shell Elements
        assert 'id="navbar"' in html, f"Navbar missing on {path}"
        assert 'DeepGuard' in html, f"Brand missing on {path}"
        assert 'PRO 2.0' in html, f"Badge missing on {path}"
        assert 'id="navLinks"' in html, f"Nav links missing on {path}"
        assert 'id="navToggle"' in html, f"Nav mobile toggle missing on {path}"

        # 2. Alarm Control Presence
        assert 'id="alarmToggleBtn"' in html, f"Alarm toggle button missing on {path}"
        assert 'DeepGuardBuzzer.toggleMuteUI' in html, f"Alarm onclick handler missing on {path}"

        # 3. Auth Section Presence
        assert 'id="navAuthSection"' in html, f"Auth section missing on {path}"

        # 4. Active state check
        assert active_snippet in html, f"Active state missing for {path}"


def test_login_and_register_pages_unaffected():
    """Verify /login and /register remain completely intact and unchanged."""
    app = create_app({'TESTING': True})
    with app.test_client() as client:
        resp_login = client.get("/login")
        assert resp_login.status_code == 200
        html_login = resp_login.data.decode("utf-8")
        assert "Welcome Back" in html_login
        assert "Sign in to continue to DeepGuard" in html_login
        assert 'id="email"' in html_login
        assert 'id="password"' in html_login
        assert 'id="loginBtn"' in html_login

        resp_reg = client.get("/register")
        assert resp_reg.status_code == 200
        html_reg = resp_reg.data.decode("utf-8")
        assert "Create Account" in html_reg
        assert "Create your account to access DeepGuard" in html_reg
        assert 'id="username"' in html_reg
        assert 'id="email"' in html_reg
        assert 'id="password"' in html_reg
        assert 'id="confirmPassword"' in html_reg
        assert 'id="registerBtn"' in html_reg
