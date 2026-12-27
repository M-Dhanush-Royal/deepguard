import re
import pytest
from app import create_app
from models.models import User, db

@pytest.fixture
def auth_client():
    app = create_app({'TESTING': True, 'WTF_CSRF_ENABLED': False})

    with app.app_context():
        user = User.query.first()
        if not user:
            user = User(username="webcam_tester", email="webcam_tester@deepguard.internal", password_hash="dummy")
            db.session.add(user)
            db.session.commit()
        user_id = user.id

    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess['_user_id'] = str(user_id)
            sess['_fresh'] = True
        yield client, app, user_id


def test_webcam_requires_auth():
    """Unauthenticated access to /webcam must redirect to login."""
    app = create_app({'TESTING': True})
    with app.test_client() as client:
        resp = client.get('/webcam')
        assert resp.status_code == 302
        assert '/login' in resp.headers.get('Location', '')


def test_webcam_redesign_structure(auth_client):
    """Verify the redesigned webcam page contains all required workflow sections and elements."""
    client, app, user_id = auth_client
    resp = client.get('/webcam')
    assert resp.status_code == 200
    html = resp.data.decode('utf-8')

    # 1. Header and Page Title
    assert "LIVE WEBCAM ANALYSIS" in html
    assert "Real-time deepfake detection from your camera." in html
    assert "webcam.css" in html
    assert "webcam.js" in html

    # 2. Main Live Camera Centerpiece
    assert 'id="videoContainer"' in html
    assert 'id="webcamVideo"' in html
    assert 'id="overlayCanvas"' in html
    assert 'id="detectionBadge"' in html
    assert 'id="badgeText"' in html
    assert "hud-corner tl" in html
    assert "hud-corner tr" in html
    assert "hud-corner bl" in html
    assert "hud-corner br" in html
    assert "webcam-scanlines" in html

    # 3. Clean Camera Controls
    assert 'id="startBtn"' in html
    assert 'onclick="startDetection()"' in html
    assert 'id="stopBtn"' in html
    assert 'onclick="stopDetection()"' in html
    assert 'id="alarmToggleBtn"' in html
    assert 'DeepGuardBuzzer.toggleMuteUI' in html
    assert 'id="fpsTelemetry"' not in html
    assert '30 FPS Sensor' not in html


    # 4. Security Alert & Forensic Evidence
    assert 'id="webcamAlertBanner"' in html
    assert 'SECURITY ALERT' in html
    assert 'id="webcamEvidenceCard"' in html
    assert 'DETECTION EVIDENCE' in html
    assert 'id="webcamEvidenceList"' in html

    # 5. Live Detection Status & Probability Gauge
    assert 'id="verdictPanel"' in html
    assert 'data-verdict-label' in html
    assert 'data-verdict-reason' in html
    assert 'data-verdict-flags' in html
    assert 'id="probValue"' in html
    assert 'id="probGauge"' in html

    # 6. Detection Telemetry
    assert 'id="statusText"' in html
    assert 'id="faceCount"' in html
    assert 'id="confidenceText"' in html
    assert 'id="frameCount"' in html
    assert 'id="modelMode"' in html

    # 7. Person Tracking
    assert 'id="personTrackingPanel"' in html
    assert 'data-person-count' in html
    assert 'data-person-list' in html

    # 8. Temporal Analysis
    assert 'id="temporalPanel"' in html
    assert 'data-temporal-score' in html
    assert 'data-temporal-bar' in html
    assert 'data-flip-rate' in html
    assert 'data-prob-variance' in html
    assert 'data-sample-count' in html
    assert "Frame-to-frame consistency" in html

    # 9. Risk Assessment
    assert 'id="riskPanel"' in html
    assert 'data-risk-level' in html
    assert 'data-risk-score' in html
    assert 'data-risk-bar' in html

    # 10. Recent Detections Stream
    assert 'id="recentDetections"' in html


def test_webcam_css_monochrome_palette():
    """Verify webcam.css strictly adheres to DeepGuard monochrome palette and security colors."""
    import os
    css_path = os.path.join(os.path.dirname(__file__), '..', 'static', 'css', 'webcam.css')
    assert os.path.exists(css_path)

    with open(css_path, 'r', encoding='utf-8') as f:
        content = f.read().lower()

    # Banned accent color keywords
    banned_terms = ['purple', 'cyan', 'pink', 'magenta', 'linear-gradient(to right, #', 'linear-gradient(45deg']
    for term in banned_terms:
        assert term not in content, f"Banned styling '{term}' found in webcam.css"

    # DeepGuard security and theme tokens
    assert '#000000' in content or '#070707' in content
    assert '#10b981' in content  # Real green
    assert '#f59e0b' in content  # Suspicious amber
    assert '#ef4444' in content  # Deepfake red
