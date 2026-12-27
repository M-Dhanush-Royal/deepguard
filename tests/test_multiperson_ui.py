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
            user = User(username="multiperson_tester", email="multiperson_tester@deepguard.internal", password_hash="dummy")
            db.session.add(user)
            db.session.commit()
        user_id = user.id

    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess['_user_id'] = str(user_id)
            sess['_fresh'] = True
        yield client, app, user_id


def test_upload_multiperson_structure(auth_client):
    """Verify upload page contains overall verdict and dedicated person-specific results section."""
    client, app, user_id = auth_client
    resp = client.get('/upload')
    assert resp.status_code == 200
    html = resp.data.decode('utf-8')

    # Distinct Overall vs Person-Specific
    assert 'DETECTION VERDICT' in html
    assert 'id="verdictLabel"' in html
    assert 'id="multiPersonBox"' in html
    assert 'PERSON-SPECIFIC RESULTS' in html
    assert 'id="personResultsGrid"' in html


def test_webcam_multiperson_structure(auth_client):
    """Verify webcam page contains overall status and dedicated person-specific results section."""
    client, app, user_id = auth_client
    resp = client.get('/webcam')
    assert resp.status_code == 200
    html = resp.data.decode('utf-8')

    # Distinct Overall vs Person-Specific
    assert 'Live Detection Status' in html
    assert 'id="verdictPanel"' in html
    assert 'id="personTrackingPanel"' in html
    assert 'PERSON-SPECIFIC RESULTS' in html
    assert 'data-person-count' in html
    assert 'data-person-list' in html
    assert 'NO FACE DETECTED' in html


def test_unified_multiperson_css():
    """Verify that both upload.css and webcam.css use the unified dg-person-card design tokens."""
    base_dir = os.path.dirname(__file__)
    upload_css_path = os.path.join(base_dir, '..', 'static', 'css', 'upload.css')
    webcam_css_path = os.path.join(base_dir, '..', 'static', 'css', 'webcam.css')

    assert os.path.exists(upload_css_path)
    assert os.path.exists(webcam_css_path)

    with open(upload_css_path, 'r', encoding='utf-8') as f:
        u_css = f.read().lower()

    with open(webcam_css_path, 'r', encoding='utf-8') as f:
        w_css = f.read().lower()

    # Both must define the unified card hierarchy tokens
    required_tokens = [
        'dg-person-card',
        'dg-person-header',
        'dg-person-id',
        'dg-person-verdict',
        'dg-person-primary-row',
        'dg-person-key',
        'dg-person-risk',
        'dg-person-metrics-grid',
        'dg-person-metric',
        'dg-person-empty'
    ]

    for token in required_tokens:
        assert token in u_css, f"Missing token '{token}' in upload.css"
        assert token in w_css, f"Missing token '{token}' in webcam.css"

    # Color audit: DeepGuard security colors must be present
    assert '#10b981' in u_css and '#10b981' in w_css  # Real green
    assert '#f59e0b' in u_css and '#f59e0b' in w_css  # Suspicious amber
    assert '#ef4444' in u_css and '#ef4444' in w_css  # Deepfake red

    # Disallowed keywords
    for css_content, filename in [(u_css, 'upload.css'), (w_css, 'webcam.css')]:
        for banned in ['purple', 'cyan', 'pink', 'magenta']:
            assert banned not in css_content, f"Disallowed styling '{banned}' found in {filename}"
