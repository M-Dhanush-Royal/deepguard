import pytest
from app import create_app
from models.models import User, db, Detection

@pytest.fixture
def auth_client():
    app = create_app({'TESTING': True, 'WTF_CSRF_ENABLED': False})

    with app.app_context():
        user = User.query.first()
        if not user:
            user = User(username="dash_tester", email="dash_tester@deepguard.internal", password_hash="dummy")
            db.session.add(user)
            db.session.commit()
        user_id = user.id

    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess['_user_id'] = str(user_id)
            sess['_fresh'] = True
        yield client, app, user_id


def test_dashboard_requires_auth():
    """Unauthenticated access must redirect to login."""
    app = create_app({'TESTING': True})
    with app.test_client() as client:
        resp = client.get('/dashboard')
        assert resp.status_code == 302
        assert '/login' in resp.headers.get('Location', '')


def test_dashboard_redesign_structure_and_metrics(auth_client):
    """Verify the redesigned dashboard renders all required UI elements and data containers."""
    client, app, user_id = auth_client
    resp = client.get('/dashboard')
    assert resp.status_code == 200
    html = resp.data.decode('utf-8')

    # 1. Header & Title
    assert "Security Dashboard" in html
    assert "SECURITY DASHBOARD" in html
    assert "Real-time deepfake detection and video communication security" in html
    assert "dashboard.css" in html

    # 2. Stat counter elements
    assert 'id="totalScans"' in html
    assert 'id="realDetected"' in html
    assert 'id="suspiciousDetected"' in html
    assert 'id="threatsDetected"' in html
    assert 'id="avgConfidence"' in html

    # 3. Chart containers
    assert 'id="distributionChart"' in html
    assert 'id="timelineChart"' in html

    # 4. Tabs & Action controls
    assert 'id="dashTabs"' in html
    assert 'data-tab="history"' in html
    assert 'data-tab="incidents"' in html
    assert 'data-tab="calls"' in html
    assert 'id="exportBtn"' in html
    assert 'id="refreshBtn"' in html
    assert 'id="clearBtn"' in html

    # 5. Table containers
    assert 'id="historyTable"' in html
    assert 'id="incidentsTable"' in html
    assert 'id="callHistoryTable"' in html

    # 6. Forensic Evidence Inspection Modal
    assert 'id="evidenceModal"' in html
    assert 'id="modalEvidenceTitle"' in html
    assert 'id="modalEvidenceImg"' in html
    assert 'id="modalEvidenceMeta"' in html


def test_dashboard_css_color_palette():
    """Ensure dashboard.css adheres strictly to DeepGuard monochrome palette and no disallowed neon."""
    import os
    css_path = os.path.join(os.path.dirname(__file__), "..", "static", "css", "dashboard.css")
    with open(css_path, "r", encoding="utf-8") as f:
        css = f.read().lower()

    # Disallowed colors
    assert "purple" not in css
    assert "#8b5cf6" not in css
    assert "#00f0ff" not in css
    assert "cyan" not in css
    assert "pink" not in css
