import json
import pytest
from app import create_app
from models.models import User, Detection, DetectionResult, EvidenceFrame, IncidentReport, db


@pytest.fixture
def test_client():
    app = create_app({'TESTING': True, 'WTF_CSRF_ENABLED': False})

    with app.app_context():
        user = User.query.filter_by(username="incident_tester").first()
        if not user:
            user = User(username="incident_tester", email="incident_tester@deepguard.internal", password_hash="dummy")
            db.session.add(user)
            db.session.commit()
        user_id = user.id

    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess['_user_id'] = str(user_id)
            sess['_fresh'] = True
        yield client, app, user_id


def test_reports_route_authentication():
    """Verify /reports and /incidents require authentication."""
    app = create_app({'TESTING': True})
    with app.test_client() as anon_client:
        resp = anon_client.get('/reports')
        assert resp.status_code in [302, 401]

        resp_inc = anon_client.get('/incidents')
        assert resp_inc.status_code in [302, 401]


def test_reports_page_rendering_and_structure(test_client):
    """Verify /reports page renders all Step 14 cyber-incident components."""
    client, app, user_id = test_client
    resp = client.get('/reports')
    assert resp.status_code == 200
    html = resp.data.decode('utf-8')

    # 1. Page Identity & Header
    assert 'SECURITY INCIDENT CENTER' in html
    assert 'Investigation, evidence, and incident reporting for detected security threats.' in html
    assert 'id="headerIncidentCount"' in html
    assert 'id="reportsRefreshBtn"' in html
    assert 'id="reportsHistoryBtn"' in html
    assert 'id="printReportBtn"' in html

    # 2. Incident Overview Telemetry Strip
    assert 'id="statTotalIncidents"' in html
    assert 'id="statDeepfakeIncidents"' in html
    assert 'id="statSuspiciousIncidents"' in html
    assert 'id="statHighRiskIncidents"' in html
    assert 'id="statEvidenceIncidents"' in html

    # 3. Forensic Search & Filter Toolbar
    assert 'id="incidentSearchInput"' in html
    assert 'data-verdict="ALL"' in html
    assert 'data-verdict="DEEPFAKE"' in html
    assert 'data-verdict="SUSPICIOUS"' in html
    assert 'data-verdict="REAL"' in html
    assert 'id="incidentChannelFilter"' in html
    assert 'id="incidentRiskFilter"' in html

    # 4. Investigation Queue
    assert 'id="incidentQueueList"' in html
    assert 'id="incidentsLoading"' in html
    assert 'id="incidentsError"' in html
    assert 'id="incidentsEmpty"' in html
    assert 'NO SECURITY INCIDENTS' in html

    # 5. Formal Incident Investigation Document
    assert 'id="formalIncidentDocument"' in html
    assert 'id="documentPlaceholder"' in html
    assert 'id="documentBody"' in html
    assert 'id="docSummaryBanner"' in html
    assert 'id="docIdRef"' in html
    assert 'id="docDetectionRef"' in html
    assert 'id="docTargetPerson"' in html
    assert 'id="docVerdictValue"' in html
    assert 'id="docIncidentTimeline"' in html
    assert 'id="docReasoningBox"' in html
    assert 'id="docEvidenceBox"' in html

    # 6. Evidence Connection (Step 10 Reused Modal)
    assert 'id="evidenceModal"' in html
    assert 'id="modalEvidenceTitle"' in html
    assert 'id="modalEvidenceImg"' in html
    assert 'id="modalEvidenceMeta"' in html


def test_api_reports_enrichment_and_filters(test_client):
    """Verify /api/reports returns enriched records, telemetry stats, and supports query filters."""
    client, app, user_id = test_client

    with app.app_context():
        # Clean existing test incidents & detections for isolation
        existing_inc = IncidentReport.query.filter_by(user_id=user_id).all()
        for inc in existing_inc:
            db.session.delete(inc)
        existing_det = Detection.query.filter_by(user_id=user_id).all()
        det_ids = [d.id for d in existing_det]
        if det_ids:
            DetectionResult.query.filter(DetectionResult.detection_id.in_(det_ids)).delete(synchronize_session=False)
            EvidenceFrame.query.filter(EvidenceFrame.detection_id.in_(det_ids)).delete(synchronize_session=False)
            Detection.query.filter(Detection.id.in_(det_ids)).delete(synchronize_session=False)
        db.session.commit()

        # Seed detection + confirmed incident report
        det = Detection(
            user_id=user_id,
            scan_type="videocall",
            label="DEEPFAKE",
            fake_probability=0.94,
            confidence=0.97,
            faces_detected=1,
            risk_level="CRITICAL",
            risk_score=0.95,
            temporal_consistency=0.38,
            verdict_reasoning="Facial boundary warping and temporal flicker detected during call session."
        )
        db.session.add(det)
        db.session.commit()
        det_id = det.id

        # Add evidence frame
        ef = EvidenceFrame(
            detection_id=det_id,
            frame_number=88,
            timestamp_seconds=2.4,
            filepath="evidence/incident_test_frame.jpg",
            fake_probability=0.94
        )
        db.session.add(ef)
        db.session.commit()

        summary_data = {
            'report_version': '1.0',
            'timestamp': '2026-09-05T12:00:00',
            'scan_type': 'videocall',
            'verdict': 'DEEPFAKE',
            'risk_level': 'CRITICAL',
            'risk_score': 0.95,
            'fake_probability': 0.94,
            'temporal_consistency': 0.38,
            'faces_detected': 1,
            'analysis_mode': 'enhanced',
            'evidence_frames': 1,
            'person_tracks': [{'person_id': 0, 'mean_fake_prob': 0.94}],
            'model_info': {'architecture': 'EfficientNetB0', 'threshold': 0.034}
        }

        inc = IncidentReport(
            user_id=user_id,
            detection_id=det_id,
            report_type="videocall",
            risk_level="CRITICAL",
            verdict="DEEPFAKE",
            summary_json=json.dumps(summary_data)
        )
        db.session.add(inc)
        db.session.commit()
        inc_id = inc.id

    # Test GET /api/reports
    resp = client.get('/api/reports')
    assert resp.status_code == 200
    data = resp.get_json()

    assert 'reports' in data
    assert 'stats' in data
    assert 'total_records' in data
    assert data['total_records'] == 1

    stats = data['stats']
    assert stats['total'] == 1
    assert stats['high_critical'] == 1
    assert stats['deepfakes'] == 1
    assert stats['with_evidence'] == 1

    rec = data['reports'][0]
    assert rec['id'] == inc_id
    assert rec['report_type'] == 'videocall'
    assert rec['verdict'] == 'DEEPFAKE'
    assert rec['risk_level'] == 'CRITICAL'
    assert rec['has_evidence'] is True
    assert rec['evidence_count'] == 1
    assert 'Facial boundary warping' in rec['verdict_reasoning']
    assert rec['status'] == 'CONFIRMED INCIDENT'

    # Test GET /api/reports/<id>
    resp_single = client.get(f'/api/reports/{inc_id}')
    assert resp_single.status_code == 200
    single_data = resp_single.get_json()
    assert single_data['id'] == inc_id
    assert single_data['incident_ref'] == f"INC-2026-{inc_id:04d}"
    assert single_data['has_evidence'] is True
    assert len(single_data['evidence_frames']) == 1

    # Test query filter
    resp_filter = client.get('/api/reports?verdict=REAL')
    data_f = resp_filter.get_json()
    assert len(data_f['reports']) == 0

    resp_filter_match = client.get('/api/reports?type=videocall')
    data_fm = resp_filter_match.get_json()
    assert len(data_fm['reports']) == 1


def test_navigation_and_cross_links(test_client):
    """Verify navigation to /reports exists in user menu and /history links to /reports."""
    client, app, user_id = test_client

    # 1. Base user dropdown
    resp_dash = client.get('/dashboard')
    html_dash = resp_dash.data.decode('utf-8')
    assert 'href="/reports"' in html_dash
    assert 'Incident Center' in html_dash

    # 2. History page link to Incident Center
    resp_hist = client.get('/history')
    html_hist = resp_hist.data.decode('utf-8')
    assert 'href="/reports"' in html_hist
    assert 'Incident Center' in html_hist
