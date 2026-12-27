import pytest
from app import create_app
from models.models import User, db
from werkzeug.security import generate_password_hash


@pytest.fixture
def auth_client():
    app = create_app({'TESTING': True, 'WTF_CSRF_ENABLED': False})

    with app.app_context():
        user = User.query.filter_by(email="admin_test@deepguard.internal").first()
        if not user:
            user = User(
                username="admin_test",
                email="admin_test@deepguard.internal",
                password_hash=generate_password_hash("AdminSecure123!"),
            )
            db.session.add(user)
            db.session.commit()
        user_id = user.id  # capture inside context before session closes

    client = app.test_client()
    with client.session_transaction() as sess:
        sess['_user_id'] = str(user_id)
        sess['_fresh'] = True
    return client


def test_navbar_buzzer_alarm_controls(auth_client):
    """Verify navbar buzzer alarm toggle is present and properly hooked to DeepGuardBuzzer."""
    res = auth_client.get("/dashboard")
    assert res.status_code == 200
    html = res.data.decode("utf-8")

    assert 'id="alarmToggleBtn"' in html
    assert "DeepGuardBuzzer.toggleMuteUI" in html
    assert "Alarm ON" in html
    assert "nav-alarm-toggle" in html


def test_webcam_security_alerts_and_buzzer(auth_client):
    """Verify webcam security alert banner, global status, and buzzer toggle."""
    res = auth_client.get("/webcam")
    assert res.status_code == 200
    html = res.data.decode("utf-8")

    # Global security status badge
    assert 'id="webcamSecurityStatusBadge"' in html
    assert 'id="webcamSecurityStatusDot"' in html
    assert 'id="webcamSecurityStatusText"' in html
    assert "SECURITY NOMINAL" in html

    # Buzzer alarm toggle button
    assert 'id="alarmToggleBtn"' in html
    assert "DeepGuardBuzzer.toggleMuteUI" in html
    assert "Alarm ON" in html

    # High-visibility security alert banner
    assert 'id="webcamAlertBanner"' in html
    assert 'id="webcamAlertIcon"' in html
    assert 'id="webcamAlertTitle"' in html
    assert 'id="webcamAlertText"' in html
    assert 'id="webcamAlertTime"' in html
    assert 'id="webcamAlertEvidenceBtn"' in html
    assert "VIEW EVIDENCE" in html

    # Recent detections stream container
    assert 'id="recentDetections"' in html


def test_videocall_security_alerts_and_buzzer(auth_client):
    """Verify video call security alert banner, call security panel, and buzzer alarm toggle."""
    res = auth_client.get("/videocall")
    assert res.status_code == 200
    html = res.data.decode("utf-8")

    # In-call detection banner
    assert 'id="callDetectionBanner"' in html
    assert 'id="callDetectionText"' in html

    # Call security panel with live status
    assert 'id="callDetectionPanel"' in html
    assert 'id="callDetectionStatus"' in html

    # Buzzer alarm toggle in call controls
    assert 'id="alarmBtn"' in html
    assert "DeepGuardBuzzer.toggleMuteUI" in html
    assert 'id="alarmIcon"' in html

    # Security alert box in Call Security
    assert 'id="securityAlertBox"' in html
    assert 'id="securityAlertDetail"' in html
    assert "INCIDENT MONITOR" in html


def test_upload_security_presentation(auth_client):
    """Verify upload detection result workspace and verdict banner."""
    res = auth_client.get("/upload")
    assert res.status_code == 200
    html = res.data.decode("utf-8")

    assert 'id="resultsPanel"' in html
    assert 'id="verdictBanner"' in html
    assert 'id="verdictLabel"' in html
    assert 'id="verdictDetail"' in html
    assert 'id="resConfidence"' in html
    assert 'id="resProbability"' in html
