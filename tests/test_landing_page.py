"""
DeepGuard — Landing Page Test Suite (Flask test client)

Verifies the public landing page ('/') reflects only implemented features,
real pipeline stages, and measured evaluation metrics.
"""
import pytest
from app import create_app


@pytest.fixture
def app():
    """Create test application configured for testing."""
    return create_app({'TESTING': True, 'WTF_CSRF_ENABLED': False})


@pytest.fixture
def client(app):
    """Test client."""
    return app.test_client()


def test_landing_page_live(client):
    response = client.get('/')
    assert response.status_code == 200
    html = response.data.decode('utf-8')

    # 1. Branding & Project Title
    assert "DEEPGUARD" in html
    assert "Real-Time Deepfake Detection for Secure Video Communication" in html

    # 2. Hero elements & CTAs
    assert "lpHeroCanvas" in html
    assert "lpHeroScanline" in html
    assert 'lp-char' in html
    assert 'lp-title-line' in html
    assert 'href="/login"' in html
    assert 'href="#pipeline"' in html
    assert "ENTER DEEPGUARD" in html

    # 3. Implemented 6-Stage Pipeline
    assert 'data-section="pipeline"' in html
    for step in [
        "Video Input",
        "YuNet Face Detection",
        "Person Tracking",
        "Ensemble &amp; FTCN",
        "Temporal &amp; Verdict",
        "Alerts &amp; Evidence",
    ]:
        assert step in html

    # 4. Implemented 6 Core Modules
    assert 'data-section="features"' in html
    for module in [
        "Live Webcam Scanner",
        "Video Upload Forensics",
        "Real-Time Video Calls",
        "Alerts &amp; Audible Buzzer",
        "History, Reports &amp; Exports",
        "Auth &amp; Resilient Database",
    ]:
        assert module in html

    # 5. Verified evaluation results section
    assert 'data-section="results"' in html
    for metric in ["0.9654 AUC", "0.9388 AUC", "11/11 Pass", "98 Passed"]:
        assert metric in html

    # 6. Removed fabricated placeholder demos, overstated copy, and stale v4 metrics
    for removed in [
        "EV-8042",
        "SECURE-CALL-77",
        "sub-50ms",
        "Microsecond-precision",
        "PERSON 01 // REAL",
        "TEMPORAL STABILITY OSCILLOSCOPE",
        "0.9198 AUC",
    ]:
        assert removed not in html

    # 7. Login and favicon routes accessible
    assert client.get('/login').status_code == 200
    assert client.get('/favicon.ico').status_code == 200
