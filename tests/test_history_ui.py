import json
import pytest
from app import create_app
from models.models import User, Detection, DetectionResult, EvidenceFrame, db


@pytest.fixture
def test_client():
    app = create_app({'TESTING': True, 'WTF_CSRF_ENABLED': False})

    with app.app_context():
        user = User.query.filter_by(username="history_tester").first()
        if not user:
            user = User(username="history_tester", email="history_tester@deepguard.internal", password_hash="dummy")
            db.session.add(user)
            db.session.commit()
        user_id = user.id

    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess['_user_id'] = str(user_id)
            sess['_fresh'] = True
        yield client, app, user_id


def test_history_route_authentication():
    """Verify /history route requires login and redirects unauthenticated users."""
    app = create_app({'TESTING': True})
    with app.test_client() as anon_client:
        resp = anon_client.get('/history')
        assert resp.status_code in [302, 401]


def test_history_page_rendering_and_structure(test_client):
    """Verify /history page renders all Step 13 cyber-forensic components."""
    client, app, user_id = test_client
    resp = client.get('/history')
    assert resp.status_code == 200
    html = resp.data.decode('utf-8')

    # 1. Header & Subtitle
    assert 'SECURITY HISTORY' in html
    assert 'Forensic detection events and security activity timeline' in html
    assert 'id="headerEventCount"' in html
    assert 'id="historyRefreshBtn"' in html
    assert 'id="historyExportBtn"' in html
    assert 'id="historyClearBtn"' in html

    # 2. Security Telemetry Strip
    assert 'id="statTotalEvents"' in html
    assert 'id="statRealEvents"' in html
    assert 'id="statSuspiciousEvents"' in html
    assert 'id="statDeepfakeEvents"' in html
    assert 'id="statHighRiskEvents"' in html

    # 3. Forensic Search & Filters
    assert 'id="historySearchInput"' in html
    assert 'data-verdict="ALL"' in html
    assert 'data-verdict="REAL"' in html
    assert 'data-verdict="SUSPICIOUS"' in html
    assert 'data-verdict="DEEPFAKE"' in html
    assert 'id="historySourceFilter"' in html
    assert 'id="historyRiskFilter"' in html

    # 4. Forensic Timeline Stream
    assert 'id="historyTimelineStream"' in html
    assert 'id="historyLoading"' in html
    assert 'id="historyError"' in html
    assert 'id="historyEmpty"' in html
    assert 'NO SECURITY EVENTS' in html

    # 5. Dedicated Forensic Detail Panel
    assert 'id="forensicDetailPanel"' in html
    assert 'id="detailEmptyPlaceholder"' in html
    assert 'id="detailContent"' in html
    assert 'id="detailVerdictBanner"' in html
    assert 'id="detailReasoning"' in html
    assert 'id="detailViewEvidenceBtn"' in html

    # 6. Step 10 Evidence Modal Connection
    assert 'id="evidenceModal"' in html
    assert 'id="modalEvidenceTitle"' in html
    assert 'id="modalEvidenceImg"' in html
    assert 'id="modalEvidenceMeta"' in html


def test_api_history_enrichment_and_filters(test_client):
    """Verify /api/history returns required fields and supports filtering."""
    client, app, user_id = test_client

    with app.app_context():
        # Clean existing test detections for isolation (children first)
        existing = Detection.query.filter_by(user_id=user_id).all()
        det_ids = [d.id for d in existing]
        if det_ids:
            DetectionResult.query.filter(DetectionResult.detection_id.in_(det_ids)).delete(synchronize_session=False)
            EvidenceFrame.query.filter(EvidenceFrame.detection_id.in_(det_ids)).delete(synchronize_session=False)
            Detection.query.filter(Detection.id.in_(det_ids)).delete(synchronize_session=False)
            db.session.commit()

        # Seed realistic detections
        d1 = Detection(
            user_id=user_id,
            scan_type="webcam",
            label="REAL",
            fake_probability=0.04,
            confidence=0.96,
            faces_detected=1,
            risk_level="LOW",
            risk_score=0.08,
            temporal_consistency=0.94,
            verdict_reasoning="Normal facial biometrics verified"
        )
        d2 = Detection(
            user_id=user_id,
            scan_type="upload",
            label="DEEPFAKE",
            fake_probability=0.92,
            confidence=0.95,
            faces_detected=2,
            risk_level="HIGH",
            risk_score=0.88,
            temporal_consistency=0.42,
            verdict_reasoning="Inconsistent boundary blending and temporal flicker flagged",
            filename="suspect_briefing.mp4"
        )
        db.session.add_all([d1, d2])
        db.session.commit()

        # Add child result and evidence frame to d2
        dr = DetectionResult(
            detection_id=d2.id,
            face_index=0,
            label="DEEPFAKE",
            fake_probability=0.92,
            confidence=0.95
        )
        ef = EvidenceFrame(
            detection_id=d2.id,
            frame_number=45,
            timestamp_seconds=1.5,
            filepath="evidence/sample.jpg",
            fake_probability=0.92
        )
        db.session.add_all([dr, ef])
        db.session.commit()
        d2_id = d2.id

    # Query /api/history
    resp = client.get('/api/history')
    assert resp.status_code == 200
    data = resp.get_json()

    assert 'history' in data
    assert 'stats' in data
    assert 'total_records' in data
    assert data['total_records'] == 2

    stats = data['stats']
    assert stats['total'] == 2
    assert stats['reals'] == 1
    assert stats['fakes'] == 1
    assert stats['high_risk'] == 1

    records = data['history']
    assert len(records) == 2

    # Check d2 details
    deepfake_rec = next(r for r in records if r['id'] == d2_id)
    assert deepfake_rec['type'] == 'upload'
    assert deepfake_rec['label'] == 'DEEPFAKE'
    assert deepfake_rec['risk_level'] == 'HIGH'
    assert deepfake_rec['has_evidence'] is True
    assert deepfake_rec['evidence_count'] == 1
    assert 'Inconsistent boundary blending' in deepfake_rec['verdict_reasoning']
    assert len(deepfake_rec['results']) == 1

    # Test query filters
    resp_filter_verdict = client.get('/api/history?verdict=REAL')
    data_fv = resp_filter_verdict.get_json()
    assert len(data_fv['history']) == 1
    assert data_fv['history'][0]['label'] == 'REAL'

    resp_filter_type = client.get('/api/history?type=upload')
    data_ft = resp_filter_type.get_json()
    assert len(data_ft['history']) == 1
    assert data_ft['history'][0]['type'] == 'upload'

    resp_filter_search = client.get('/api/history?search=suspect_briefing')
    data_fs = resp_filter_search.get_json()
    assert len(data_fs['history']) == 1
    assert data_fs['history'][0]['filename'] == 'suspect_briefing.mp4'


def test_base_navigation_includes_history(test_client):
    """Verify base template dropdown includes link to /history."""
    client, app, user_id = test_client
    resp = client.get('/dashboard')
    assert resp.status_code == 200
    html = resp.data.decode('utf-8')
    assert 'href="/history"' in html
    assert 'Security History' in html
