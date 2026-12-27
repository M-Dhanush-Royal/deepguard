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
            user = User(username="evidence_tester", email="tester_ev@deepguard.internal", password_hash="dummy")
            db.session.add(user)
            db.session.commit()
        user_id = user.id

    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess['_user_id'] = str(user_id)
            sess['_fresh'] = True
        yield client, app, user_id


def test_upload_evidence_presentation_structure(auth_client):
    """Verify Upload page evidence section, empty state, and modal inspection viewer."""
    client, app, user_id = auth_client
    resp = client.get('/upload')
    assert resp.status_code == 200
    html = resp.data.decode('utf-8')

    # Section Header & Subtitle
    assert 'id="evidenceSection"' in html
    assert "DETECTION EVIDENCE" in html
    assert "Visual evidence captured during deepfake analysis." in html

    # Main Frame Container & Elements
    assert 'id="evidenceFrameContainer"' in html
    assert 'id="evidenceImgStage"' in html
    assert 'id="evidenceImg"' in html
    assert 'id="evidenceThumbsStrip"' in html
    assert 'id="evidenceVerdictBadge"' in html
    assert 'id="evidenceMeta"' in html
    assert 'id="evidenceReasoningBox"' in html
    assert 'id="evidenceReasoningText"' in html
    assert "DETECTION REASONING" in html

    # Empty state
    assert 'id="evidenceEmpty"' in html
    assert "NO EVIDENCE CAPTURED" in html
    assert "No suspicious evidence frames are currently available." in html

    # Forensic Inspection Modal Viewer
    assert 'id="evidenceModal"' in html
    assert 'id="modalEvidenceTitle"' in html
    assert 'id="modalEvidenceImg"' in html
    assert 'id="modalEvidenceMeta"' in html
    assert "closeEvidenceModal()" in html


def test_webcam_evidence_presentation_structure(auth_client):
    """Verify Webcam page evidence card, empty state, and modal inspection viewer."""
    client, app, user_id = auth_client
    resp = client.get('/webcam')
    assert resp.status_code == 200
    html = resp.data.decode('utf-8')

    # Card Header & Subtitle
    assert 'id="webcamEvidenceCard"' in html
    assert "DETECTION EVIDENCE" in html
    assert "Visual evidence captured during deepfake analysis." in html

    # Evidence List & Empty State
    assert 'id="webcamEvidenceList"' in html
    assert 'id="evidenceEmptyState"' in html
    assert "NO EVIDENCE CAPTURED" in html
    assert "No suspicious evidence frames are currently available." in html

    # Modal Inspection Viewer
    assert 'id="evidenceModal"' in html
    assert 'id="modalEvidenceTitle"' in html
    assert 'id="modalEvidenceImg"' in html
    assert 'id="modalEvidenceMeta"' in html


def test_dashboard_evidence_modal_structure(auth_client):
    """Verify Dashboard page evidence modal viewer structure."""
    client, app, user_id = auth_client
    resp = client.get('/dashboard')
    assert resp.status_code == 200
    html = resp.data.decode('utf-8')

    assert 'id="evidenceModal"' in html
    assert 'id="modalEvidenceTitle"' in html
    assert 'id="modalEvidenceImg"' in html
    assert 'id="modalEvidenceMeta"' in html
    assert "DETECTION EVIDENCE" in html
    assert "Visual evidence captured during deepfake analysis." in html


def test_evidence_css_palette_compliance():
    """Ensure upload.css, webcam.css, and dashboard.css follow monochrome palette and security colors."""
    css_dir = os.path.join(os.path.dirname(__file__), "..", "static", "css")

    for fname in ["upload.css", "webcam.css", "dashboard.css"]:
        path = os.path.join(css_dir, fname)
        assert os.path.exists(path)
        with open(path, "r", encoding="utf-8") as f:
            css = f.read().lower()

        for banned in ["purple", "cyan", "pink", "magenta"]:
            assert banned not in css, f"Banned color '{banned}' detected in {fname}"

        assert "#10b981" in css, f"Green security color missing in {fname}"
        assert "#ef4444" in css, f"Red security color missing in {fname}"
