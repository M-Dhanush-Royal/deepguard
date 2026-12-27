import os
import pytest
from app import create_app
from models.models import User, db

@pytest.fixture
def auth_client():
    app = create_app({'TESTING': True, 'WTF_CSRF_ENABLED': False})

    with app.app_context():
        user = User.query.first()
        if not user:
            user = User(username="temporal_risk_tester", email="tester_tr@deepguard.internal", password_hash="dummy")
            db.session.add(user)
            db.session.commit()
        user_id = user.id

    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess['_user_id'] = str(user_id)
            sess['_fresh'] = True
        yield client, app, user_id


def test_upload_temporal_and_risk_presentation(auth_client):
    """Verify Upload page contains the redesigned Temporal Consistency and Risk Assessment components."""
    client, app, user_id = auth_client
    resp = client.get('/upload')
    assert resp.status_code == 200
    html = resp.data.decode('utf-8')

    # Container
    assert 'id="temporalRiskSection"' in html

    # Temporal Consistency
    assert 'id="resTemporalCard"' in html
    assert "TEMPORAL CONSISTENCY" in html
    assert "Frame-to-frame consistency" in html
    assert 'id="resTemporal"' in html
    assert 'id="resTemporalBar"' in html
    assert 'id="resFlipRate"' in html
    assert 'id="resProbVariance"' in html
    assert 'id="resSamples"' in html

    # Risk Assessment
    assert 'id="resRiskCard"' in html
    assert "RISK ASSESSMENT" in html
    assert 'id="resRiskBadge"' in html
    assert 'id="resRiskScore"' in html
    assert 'id="resRiskBar"' in html

    # Relationship note
    assert "Temporal evidence" in html
    assert "Frame-to-frame consistency used in risk assessment" in html
    assert "Multi-signal security assessment integrating model &amp; temporal consistency" in html or "Multi-signal security assessment integrating model & temporal consistency" in html


def test_webcam_temporal_and_risk_presentation(auth_client):
    """Verify Webcam page contains the redesigned Temporal Consistency and Risk Assessment components."""
    client, app, user_id = auth_client
    resp = client.get('/webcam')
    assert resp.status_code == 200
    html = resp.data.decode('utf-8')

    # Temporal Consistency
    assert 'id="temporalPanel"' in html
    assert "TEMPORAL CONSISTENCY" in html
    assert "Frame-to-frame consistency" in html
    assert 'data-temporal-score' in html
    assert 'data-temporal-bar' in html
    assert 'data-flip-rate' in html
    assert 'data-prob-variance' in html
    assert 'data-sample-count' in html

    # Risk Assessment
    assert 'id="riskPanel"' in html
    assert "RISK ASSESSMENT" in html
    assert 'data-risk-level' in html
    assert 'data-risk-score' in html
    assert 'data-risk-bar' in html

    # Relationship note
    assert "Temporal evidence" in html
    assert "Frame-to-frame consistency used in risk assessment" in html
    assert "Multi-signal security assessment integrating model &amp; temporal consistency" in html or "Multi-signal security assessment integrating model & temporal consistency" in html


def test_css_temporal_risk_palette_compliance():
    """Ensure upload.css and webcam.css strictly adhere to monochrome and security state tokens."""
    css_dir = os.path.join(os.path.dirname(__file__), "..", "static", "css")

    for fname in ["upload.css", "webcam.css"]:
        path = os.path.join(css_dir, fname)
        assert os.path.exists(path)
        with open(path, "r", encoding="utf-8") as f:
            css = f.read().lower()

        # Banned flashy/neon colors
        for banned in ["purple", "cyan", "pink", "magenta"]:
            assert banned not in css, f"Banned color '{banned}' detected in {fname}"

        # Approved security colors must be present
        assert "#10b981" in css, f"Green security color missing in {fname}"
        assert "#f59e0b" in css, f"Amber security color missing in {fname}"
        assert "#ef4444" in css, f"Red security color missing in {fname}"
