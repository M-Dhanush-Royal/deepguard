import pytest
from app import create_app
from models.models import User, db
from werkzeug.security import generate_password_hash


@pytest.fixture
def test_client():
    app = create_app({'TESTING': True, 'WTF_CSRF_ENABLED': False})

    with app.app_context():
        user = User.query.filter_by(username="profile_tester").first()
        pw_hash = generate_password_hash("ValidPass123!", method='pbkdf2:sha256:260000')
        if not user:
            user = User(username="profile_tester", email="profile_tester@deepguard.internal", password_hash=pw_hash)
            db.session.add(user)
        else:
            user.password_hash = pw_hash
        db.session.commit()
        user_id = user.id

    from utils.security import rate_limiter
    rate_limiter._requests.clear()
    rate_limiter._blocked.clear()

    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess['_user_id'] = str(user_id)
            sess['_fresh'] = True
        yield client, app, user_id


def test_profile_route_authentication():
    """Verify /profile requires authentication and redirects anonymous users."""
    app = create_app({'TESTING': True})
    with app.test_client() as anon_client:
        resp = anon_client.get('/profile')
        assert resp.status_code in [302, 401]


def test_profile_page_rendering_and_components(test_client):
    """Verify /profile page renders all Step 15 control console elements."""
    client, app, user_id = test_client
    resp = client.get('/profile')
    assert resp.status_code == 200
    html = resp.data.decode('utf-8')

    # 1. Header & Protocol
    assert 'PROFILE &amp; SECURITY' in html or 'PROFILE & SECURITY' in html
    assert 'Authenticated identity, account protection, and security preferences' in html
    assert 'id="profileRefreshBtn"' in html
    assert 'id="profileSignOutBtn"' in html

    # 2. Authenticated Identity Card
    assert 'id="cardIdentity"' in html
    assert 'AUTHENTICATED IDENTITY' in html
    assert 'id="profileAvatar"' in html
    assert 'id="profileUsername"' in html
    assert 'id="profileEmail"' in html
    assert 'id="profileAccountStatus"' in html
    assert 'id="profileJoined"' in html
    assert 'id="profileLastLogin"' in html

    # 3. Protection Status Card
    assert 'id="cardProtectionStatus"' in html
    assert 'PROTECTION STATUS' in html
    assert 'AI SURVEILLANCE ENGINE' in html
    assert 'REAL-TIME VIDEO PIPELINE' in html
    assert 'SECURITY THREAT ALERTS' in html
    assert 'AUDIBLE RESPONSE SYSTEM' in html
    assert 'id="statusAudibleBadge"' in html

    # 4. Active Session Card
    assert 'id="cardSessionStatus"' in html
    assert 'CURRENT SESSION' in html
    assert 'SECURE HTTP-ONLY SESSION' in html
    assert 'executeSignOut' in html

    # 5. Security Preferences (Alarm & Buzzer)
    assert 'id="cardPreferences"' in html
    assert 'SECURITY PREFERENCES' in html
    assert 'id="alarmHeroBanner"' in html
    assert 'id="alarmStateTitle"' in html
    assert 'id="profileAlarmToggleBtn"' in html
    assert 'testWarningTone' in html
    assert 'testAlarmTone' in html

    # 6. Account Security (Change Password)
    assert 'id="cardAccountSecurity"' in html
    assert 'ACCOUNT SECURITY' in html
    assert 'id="changePasswordForm"' in html
    assert 'id="currentPassword"' in html
    assert 'id="newPassword"' in html
    assert 'id="confirmNewPassword"' in html
    assert 'id="passwordSubmitBtn"' in html

    # 7. Security Disclosure
    assert 'id="cardDisclosure"' in html
    assert 'Continuous Biometric Analysis Architecture' in html


def test_auth_me_profile_endpoint(test_client):
    """Verify /auth/me returns real authenticated profile telemetry."""
    client, app, user_id = test_client
    resp = client.get('/auth/me')
    assert resp.status_code == 200
    data = resp.get_json()

    assert 'user' in data
    user = data['user']
    assert user['id'] == user_id
    assert user['username'] == 'profile_tester'
    assert user['email'] == 'profile_tester@deepguard.internal'
    assert 'avatar_color' in user


def test_change_password_api_validation(test_client):
    """Verify /auth/change-password operates securely with proper validation and hashing."""
    client, app, user_id = test_client

    # 1. Incorrect current password
    resp_bad = client.post('/auth/change-password', json={
        'current_password': 'WrongPassword999!',
        'new_password': 'NewValidPassword123!'
    })
    assert resp_bad.status_code == 401
    assert 'Current password is incorrect' in resp_bad.get_json()['error']

    # 2. Short / weak new password
    resp_weak = client.post('/auth/change-password', json={
        'current_password': 'ValidPass123!',
        'new_password': '123'
    })
    assert resp_weak.status_code == 400

    # 3. Successful change
    resp_ok = client.post('/auth/change-password', json={
        'current_password': 'ValidPass123!',
        'new_password': 'UpdatedPass9876!'
    })
    assert resp_ok.status_code == 200
    assert resp_ok.get_json()['status'] == 'success'

    # Revert back to original password for fixture cleanliness
    client.post('/auth/change-password', json={
        'current_password': 'UpdatedPass9876!',
        'new_password': 'ValidPass123!'
    })


def test_logout_endpoint(test_client):
    """Verify /auth/logout terminates authenticated session."""
    client, app, user_id = test_client
    resp = client.post('/auth/logout')
    assert resp.status_code == 200
    assert resp.get_json()['status'] == 'success'

    # Verify session is now unauthenticated
    resp_check = client.get('/auth/me')
    assert resp_check.status_code in [302, 401]
