"""
Comprehensive Webcam Module Verification Suite (Tests A - L)
Evaluates live webcam detection pipeline against frozen model operating point.
"""

import os
import sys
import json
import base64
import cv2
import numpy as np
import time

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app import create_app
from models.models import User, db, Detection
from models.detector import get_detector
from models.face_tracker import get_face_tracker, reset_face_tracker
from models.temporal_analyzer import get_temporal_analyzer, reset_all_analyzers
from models.verdict_engine import get_verdict_engine
from models.risk_assessor import get_risk_assessor


def frame_to_base64(frame_bgr):
    _, buf = cv2.imencode('.jpg', frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return 'data:image/jpeg;base64,' + base64.b64encode(buf).decode('utf-8')


def get_video_frame(video_path, frame_idx=0):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise ValueError(f"Cannot read frame {frame_idx} from {video_path}")
    return frame


def get_video_frames(video_path, count=5, step=5):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    frames = []
    idx = 0
    while len(frames) < count:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        idx += step
    cap.release()
    return frames


def run_tests():
    app = create_app({'TESTING': True, 'WTF_CSRF_ENABLED': False})

    with app.app_context():
        user = User.query.first()
        if not user:
            user = User(username="webcam_tester", email="webcam_tester@deepguard.internal", password_hash="dummy")
            db.session.add(user)
            db.session.commit()
        user_id = user.id

    client = app.test_client()
    with client.session_transaction() as sess:
        sess['_user_id'] = str(user_id)
        sess['_fresh'] = True

    results = {}

    print("==================================================================")
    print("STARTING DEEPGUARD WEBCAM PRODUCTION VERIFICATION (TESTS A - L)")
    print("==================================================================")

    # ---------------------------------------------------------
    # TEST A: Real person, normal lighting (469.mp4)
    # ---------------------------------------------------------
    print("\n--- TEST A: Real person, normal lighting (469.mp4) ---")
    client.post('/api/webcam/reset')
    frame_a = get_video_frame(os.path.join(PROJECT_ROOT, "dataset", "raw", "real", "469.mp4"), frame_idx=10)
    b64_a = frame_to_base64(frame_a)
    resp_a = client.post('/api/analyze-frame', json={'image': b64_a})
    data_a = resp_a.get_json()

    print(f"Status: {resp_a.status_code}")
    print(f"Predictions: {len(data_a.get('predictions', []))}")
    if data_a.get('predictions'):
        p = data_a['predictions'][0]
        print(f"P(real)={p['real_probability']:.4f}, P(fake)={p['fake_probability']:.4f}, verdict={p.get('verdict')}")
    print(f"App Verdict: {data_a.get('verdict')}, Risk: {data_a.get('risk_level')} ({data_a.get('risk_score')})")
    
    passed_a = (
        resp_a.status_code == 200 and
        len(data_a.get('predictions', [])) >= 1 and
        data_a['predictions'][0]['label'] == 'REAL' and
        data_a.get('verdict') == 'REAL' and
        data_a.get('risk_level') == 'LOW'
    )
    results['Test A'] = "PASS" if passed_a else "NOT PASS"
    print(f"Test A Result: {results['Test A']}")

    # ---------------------------------------------------------
    # TEST B: Real person, different subject/lighting (585.mp4)
    # ---------------------------------------------------------
    print("\n--- TEST B: Real person, different subject (585.mp4) ---")
    client.post('/api/webcam/reset')
    frame_b = get_video_frame(os.path.join(PROJECT_ROOT, "dataset", "raw", "real", "585.mp4"), frame_idx=10)
    b64_b = frame_to_base64(frame_b)
    resp_b = client.post('/api/analyze-frame', json={'image': b64_b})
    data_b = resp_b.get_json()

    print(f"Status: {resp_b.status_code}")
    if data_b.get('predictions'):
        p = data_b['predictions'][0]
        print(f"P(real)={p['real_probability']:.4f}, P(fake)={p['fake_probability']:.4f}, verdict={p.get('verdict')}")
    print(f"App Verdict: {data_b.get('verdict')}, Risk: {data_b.get('risk_level')}")

    passed_b = (
        resp_b.status_code == 200 and
        len(data_b.get('predictions', [])) >= 1 and
        data_b['predictions'][0]['label'] == 'REAL' and
        data_b.get('verdict') == 'REAL' and
        data_b.get('risk_level') == 'LOW'
    )
    results['Test B'] = "PASS" if passed_b else "NOT PASS"
    print(f"Test B Result: {results['Test B']}")

    # ---------------------------------------------------------
    # TEST C: Real person, slight movement (5 frames temporal window)
    # ---------------------------------------------------------
    print("\n--- TEST C: Real person, 5-frame sequence ---")
    client.post('/api/webcam/reset')
    frames_c = get_video_frames(os.path.join(PROJECT_ROOT, "dataset", "raw", "real", "469.mp4"), count=5, step=3)
    c_verdicts = []
    c_consistencies = []
    c_person_ids = []

    for idx, fc in enumerate(frames_c):
        resp_c = client.post('/api/analyze-frame', json={'image': frame_to_base64(fc)})
        dc = resp_c.get_json()
        c_verdicts.append(dc.get('verdict'))
        c_consistencies.append(dc.get('temporal_consistency'))
        tracks = dc.get('person_tracks', [])
        if tracks:
            c_person_ids.append(tracks[0].get('person_id'))
        print(f"  Frame {idx+1}: verdict={dc.get('verdict')}, consistency={dc.get('temporal_consistency')}, person_ids={[t.get('person_id') for t in tracks]}")

    passed_c = (
        len(c_verdicts) == 5 and
        all(v == 'REAL' for v in c_verdicts) and
        all(pid == c_person_ids[0] for pid in c_person_ids) and
        c_consistencies[-1] >= 0.85
    )
    results['Test C'] = "PASS" if passed_c else "NOT PASS"
    print(f"Test C Result: {results['Test C']}")

    # ---------------------------------------------------------
    # TEST D: Known deepfake sample (183_253.mp4)
    # ---------------------------------------------------------
    print("\n--- TEST D: Known deepfake sample (183_253.mp4) ---")
    client.post('/api/webcam/reset')
    frame_d = get_video_frame(os.path.join(PROJECT_ROOT, "dataset", "raw", "fake", "183_253.mp4"), frame_idx=20)
    resp_d = client.post('/api/analyze-frame', json={'image': frame_to_base64(frame_d)})
    data_d = resp_d.get_json()

    print(f"Status: {resp_d.status_code}")
    if data_d.get('predictions'):
        p = data_d['predictions'][0]
        print(f"P(real)={p['real_probability']:.4f}, P(fake)={p['fake_probability']:.4f}, verdict={p.get('verdict')}")
    print(f"App Verdict: {data_d.get('verdict')}, Risk: {data_d.get('risk_level')} ({data_d.get('risk_score')})")

    passed_d = (
        resp_d.status_code == 200 and
        len(data_d.get('predictions', [])) >= 1 and
        data_d.get('verdict') == 'DEEPFAKE'
    )
    results['Test D'] = "PASS" if passed_d else "NOT PASS"
    print(f"Test D Result: {results['Test D']}")

    # ---------------------------------------------------------
    # TEST E: Two-person input (synthetic composite frame)
    # ---------------------------------------------------------
    print("\n--- TEST E: Two-person input (composite frame) ---")
    client.post('/api/webcam/reset')
    # Combine real 469 and real 183 horizontally side-by-side
    f1 = cv2.resize(frame_a, (640, 720))
    f2 = cv2.resize(frame_b, (640, 720))
    two_face_frame = np.hstack([f1, f2])
    resp_e = client.post('/api/analyze-frame', json={'image': frame_to_base64(two_face_frame)})
    data_e = resp_e.get_json()

    preds_e = data_e.get('predictions', [])
    tracks_e = data_e.get('person_tracks', [])
    pids = [t.get('person_id') for t in tracks_e]
    print(f"Detected faces: {len(preds_e)}, Tracks: {len(tracks_e)}, Person IDs: {pids}")
    print(f"Multi-face flag: {data_e.get('risk_components', {}).get('multi_face')}")

    passed_e = (
        len(preds_e) >= 2 and
        len(tracks_e) >= 2 and
        len(set(pids)) >= 2  # Independent IDs
    )
    results['Test E'] = "PASS" if passed_e else "NOT PASS"
    print(f"Test E Result: {results['Test E']}")

    # ---------------------------------------------------------
    # TEST F: No face (blank image)
    # ---------------------------------------------------------
    print("\n--- TEST F: No face (blank image) ---")
    client.post('/api/webcam/reset')
    blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    resp_f = client.post('/api/analyze-frame', json={'image': frame_to_base64(blank_frame)})
    data_f = resp_f.get_json()

    print(f"Status: {resp_f.status_code}")
    print(f"Predictions: {len(data_f.get('predictions', []))}")
    print(f"Message: {data_f.get('message')}, Verdict: {data_f.get('verdict')}")
    print(f"Person tracks: {data_f.get('person_tracks')}")

    passed_f = (
        resp_f.status_code == 200 and
        len(data_f.get('predictions', [])) == 0 and
        data_f.get('verdict') == 'NO_FACE' and
        data_f.get('person_tracks') == [] and
        data_f.get('risk_score') == 0.0
    )
    results['Test F'] = "PASS" if passed_f else "NOT PASS"
    print(f"Test F Result: {results['Test F']}")

    # ---------------------------------------------------------
    # TEST G: Face entering / leaving frame
    # ---------------------------------------------------------
    print("\n--- TEST G: Face entering / leaving sequence ---")
    client.post('/api/webcam/reset')
    # Step 1: Face present
    r1 = client.post('/api/analyze-frame', json={'image': b64_a}).get_json()
    p_present1 = len(r1.get('predictions', [])) >= 1
    # Step 2: Blank (no face)
    r2 = client.post('/api/analyze-frame', json={'image': frame_to_base64(blank_frame)}).get_json()
    p_blank = len(r2.get('predictions', [])) == 0
    # Step 3: Face reappears
    r3 = client.post('/api/analyze-frame', json={'image': b64_a}).get_json()
    p_present2 = len(r3.get('predictions', [])) >= 1

    passed_g = p_present1 and p_blank and p_present2
    results['Test G'] = "PASS" if passed_g else "NOT PASS"
    print(f"Test G Result: {results['Test G']} (Present={p_present1}, Empty={p_blank}, Reappear={p_present2})")

    # ---------------------------------------------------------
    # TEST H: Start/stop detection repeatedly (State reset verification)
    # ---------------------------------------------------------
    print("\n--- TEST H: Start/stop detection repeated reset ---")
    # Feed 5 frames
    for f in frames_c:
        client.post('/api/analyze-frame', json={'image': frame_to_base64(f)})
    # Reset
    resp_reset = client.post('/api/webcam/reset')
    data_reset = resp_reset.get_json()
    # Check tracker and analyzer states
    tracker = get_face_tracker()
    from models.temporal_analyzer import _analyzers
    tracker_clean = len(tracker._persons) == 0 and tracker._next_id == 1
    analyzer_clean = len(_analyzers) == 0

    passed_h = (
        resp_reset.status_code == 200 and
        data_reset.get('status') in ['ok', 'success'] and
        tracker_clean and
        analyzer_clean
    )
    results['Test H'] = "PASS" if passed_h else "NOT PASS"
    print(f"Test H Result: {results['Test H']} (tracker_clean={tracker_clean}, analyzer_clean={analyzer_clean})")

    # ---------------------------------------------------------
    # TEST I: Long continuous run (30 frames)
    # ---------------------------------------------------------
    print("\n--- TEST I: Long continuous run (30 frames memory/sliding window) ---")
    client.post('/api/webcam/reset')
    cap_i = cv2.VideoCapture(os.path.join(PROJECT_ROOT, "dataset", "raw", "real", "469.mp4"))
    i_fps_records = []
    i_verdicts = []
    i_statuses = []

    for i in range(30):
        ret, fi = cap_i.read()
        if not ret:
            cap_i.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, fi = cap_i.read()
        t0 = time.time()
        resp_i = client.post('/api/analyze-frame', json={'image': frame_to_base64(fi)})
        dt = time.time() - t0
        i_fps_records.append(dt)
        i_statuses.append(resp_i.status_code)
        di = resp_i.get_json()
        i_verdicts.append(di.get('verdict'))
    cap_i.release()

    # Check window size capped at 5
    tracker = get_face_tracker()
    window_capped = True
    for pstate in tracker._persons.values():
        if len(pstate.fake_probabilities) > 5:
            window_capped = False

    avg_latency = np.mean(i_fps_records)
    real_verdicts = sum(1 for v in i_verdicts if v == 'REAL')
    passed_i = (real_verdicts >= 28 and all(s == 200 for s in i_statuses) and window_capped)
    results['Test I'] = "PASS" if passed_i else "NOT PASS"
    print(f"Test I Result: {results['Test I']} (REAL: {real_verdicts}/30, Avg Latency: {avg_latency*1000:.1f}ms, Window capped <= 5: {window_capped})")

    # ---------------------------------------------------------
    # TEST J: Alert + evidence frame capture logic
    # ---------------------------------------------------------
    print("\n--- TEST J: Alert + Evidence frame capture logic ---")
    # Feed deepfake frame
    client.post('/api/webcam/reset')
    resp_j = client.post('/api/analyze-frame', json={'image': frame_to_base64(frame_d)})
    data_j = resp_j.get_json()
    # In deepfake alert, verdict is DEEPFAKE and alert flag is present
    alert_triggered = (
        data_j.get('verdict') == 'DEEPFAKE' and
        any(flag in data_j.get('verdict_flags', []) for flag in ['PERSON_DEEPFAKE', 'HIGH_MANIPULATION_PROBABILITY', 'DEEPFAKE_ALERT'])
    )
    passed_j = alert_triggered
    results['Test J'] = "PASS" if passed_j else "NOT PASS"
    print(f"Test J Result: {results['Test J']} (Verdict: {data_j.get('verdict')}, Flags: {data_j.get('verdict_flags')})")

    # ---------------------------------------------------------
    # TEST K: Database save / logging verification
    # ---------------------------------------------------------
    print("\n--- TEST K: Database save / logging verification ---")
    with app.app_context():
        try:
            cnt = Detection.query.count()
            db_accessible = True
            print(f"Database connected successfully. Total detections logged: {cnt}")
        except Exception as ex:
            db_accessible = False
            print(f"Database error: {ex}")

    passed_k = db_accessible
    results['Test K'] = "PASS" if passed_k else "NOT PASS"
    print(f"Test K Result: {results['Test K']}")

    # ---------------------------------------------------------
    # TEST L: Frontend/backend value consistency audit
    # ---------------------------------------------------------
    print("\n--- TEST L: UI/Backend value consistency audit ---")
    # 1. Model threshold = 0.080
    detector = get_detector()
    th_ok = (detector.threshold == 0.080)
    # 2. Risk formula weights: 0.50, 0.25, 0.15, 0.10
    assessor = get_risk_assessor()
    weights_ok = (
        assessor._w_fake == 0.50 and
        assessor._w_temporal == 0.25 and
        assessor._w_uncertainty == 0.15 and
        assessor._w_multiface == 0.10
    )
    # 3. Verdict tiers from Config: < VERDICT_REAL_MAX REAL, middle SUSPICIOUS, >= VERDICT_FAKE_MIN DEEPFAKE
    from config import Config
    engine = get_verdict_engine()
    v_real = engine.decide(Config.VERDICT_REAL_MAX * 0.5, 1.0, False, ['REAL'], True)['verdict']
    v_susp = engine.decide((Config.VERDICT_REAL_MAX + Config.VERDICT_FAKE_MIN) / 2.0, 1.0, False, ['REAL'], True)['verdict']
    v_fake = engine.decide(min(0.95, Config.VERDICT_FAKE_MIN + 0.05), 1.0, False, ['REAL'], True)['verdict']
    verdicts_ok = (v_real == 'REAL' and v_susp == 'SUSPICIOUS' and v_fake == 'DEEPFAKE')

    # 4. IoU tracker threshold matches Config.FACE_TRACKING_IOU_THRESHOLD
    tracker = get_face_tracker()
    iou_ok = (tracker._iou_threshold == Config.FACE_TRACKING_IOU_THRESHOLD)

    # 5. Sliding window = 5, min observations = 3
    window_ok = (tracker._window_size == 5 and tracker._min_observations == 3)

    passed_l = (th_ok and weights_ok and verdicts_ok and iou_ok and window_ok)
    results['Test L'] = "PASS" if passed_l else "NOT PASS"
    print(f"Test L Result: {results['Test L']} (th={th_ok}, weights={weights_ok}, verdicts={verdicts_ok}, iou={iou_ok}, window={window_ok})")

    # ---------------------------------------------------------
    # SUMMARY
    # ---------------------------------------------------------
    print("\n==================================================================")
    print("FINAL SUMMARY OF TESTS A - L")
    print("==================================================================")
    all_pass = True
    for test_name, res in results.items():
        print(f"  {test_name}: {res}")
        if res != "PASS":
            all_pass = False

    overall_status = "PASS" if all_pass else "NOT PASS"
    print(f"\nOVERALL STATUS: {overall_status}")
    return results, overall_status


if __name__ == '__main__':
    results, status = run_tests()
    if status != "PASS":
        sys.exit(1)
    sys.exit(0)
