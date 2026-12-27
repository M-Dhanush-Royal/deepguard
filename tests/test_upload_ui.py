import os
import io
import pytest
from app import create_app
from models.models import User, db

@pytest.fixture
def auth_client():
    app = create_app({'TESTING': True, 'WTF_CSRF_ENABLED': False})

    with app.app_context():
        user = User.query.first()
        if not user:
            user = User(username="upload_tester", email="upload_tester@deepguard.internal", password_hash="dummy")
            db.session.add(user)
            db.session.commit()
        user_id = user.id

    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess['_user_id'] = str(user_id)
            sess['_fresh'] = True
        yield client, app, user_id


def test_upload_requires_auth():
    """Unauthenticated access must redirect to login."""
    app = create_app({'TESTING': True})
    with app.test_client() as client:
        resp = client.get('/upload')
        assert resp.status_code == 302
        assert '/login' in resp.headers.get('Location', '')


def test_upload_redesign_structure(auth_client):
    """Verify the redesigned upload page contains all required workflow sections and elements."""
    client, app, user_id = auth_client
    resp = client.get('/upload')
    assert resp.status_code == 200
    html = resp.data.decode('utf-8')

    # 1. Header
    assert "VIDEO ANALYSIS" in html
    assert "Analyze a video for potential deepfake manipulation." in html
    assert "upload.css" in html

    # 2. Upload Panel & Staging
    assert 'id="uploadZone"' in html
    assert 'id="fileInput"' in html
    assert 'id="stagedFileBox"' in html
    assert 'id="stagedFileName"' in html
    assert 'id="stagedFileSize"' in html
    assert 'id="previewContainer"' in html
    assert 'id="videoPreview"' in html
    assert 'id="analyzeBtn"' in html
    assert 'id="changeVideoBtn"' in html

    # 3. Dedicated Processing State
    assert 'id="progressContainer"' in html
    assert 'id="progressStatus"' in html
    assert 'id="progressLabel"' in html
    assert 'id="progressFile"' in html

    # 4. Prominent Result Section & Details
    assert 'id="resultsPanel"' in html
    assert 'id="verdictBanner"' in html
    assert 'id="verdictLabel"' in html
    assert 'id="verdictDetail"' in html
    assert 'id="resConfidence"' in html
    assert 'id="resProbability"' in html
    assert 'id="resFrames"' in html
    assert 'id="resFaces"' in html

    # 5. Multi-Person & Evidence
    assert 'id="multiPersonBox"' in html
    assert 'id="personResultsGrid"' in html
    assert 'id="evidenceSection"' in html
    assert 'id="evidenceFrameContainer"' in html
    assert 'id="evidenceImg"' in html
    assert 'id="evidenceEmpty"' in html

    # 6. Action
    assert 'id="analyzeAnotherBtn"' in html


def test_upload_css_color_palette():
    """Ensure upload.css strictly adheres to the DeepGuard cybersecurity monochrome palette."""
    css_path = os.path.join(os.path.dirname(__file__), "..", "static", "css", "upload.css")
    with open(css_path, "r", encoding="utf-8") as f:
        css = f.read().lower()

    # Disallowed colors & neon
    assert "purple" not in css
    assert "#8b5cf6" not in css
    assert "#00f0ff" not in css
    assert "cyan" not in css
    assert "pink" not in css


def test_upload_api_real_video(auth_client):
    """Test the existing /api/upload-video endpoint with a real video file from dataset."""
    client, app, user_id = auth_client
    video_path = os.path.join(os.path.dirname(__file__), "..", "dataset", "raw", "real", "183.mp4")
    if not os.path.exists(video_path):
        pytest.skip("Test video dataset/raw/real/183.mp4 not found")

    with open(video_path, "rb") as f:
        video_bytes = f.read()

    data = {
        'video': (io.BytesIO(video_bytes), '183.mp4')
    }

    resp = client.post('/api/upload-video', data=data, content_type='multipart/form-data')
    assert resp.status_code == 200
    json_data = resp.get_json()
    assert json_data is not None
    assert json_data.get('status') == 'success'
    assert 'verdict' in json_data
    assert json_data['verdict'] in ('REAL', 'SUSPICIOUS', 'FAKE', 'DEEPFAKE')
    assert 'overall_fake_probability' in json_data
    assert 'overall_confidence' in json_data
    assert 'analyzed_frames' in json_data
    assert 'faces_detected' in json_data
