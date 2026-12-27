"""
DeepGuard — End-to-End Regression Tests for Core ML & App Modules
===================================================================
Verifies the fixes across:
  1. ML Modules: FTCNDetector, EnsembleDetector/DeepfakeDetector, VideoAnalyzer, PersonTracker, FaceTracker, TemporalAnalyzer
  2. Live Webcam: min_observations calibration completes in 3 frames (not stuck at 10 > 5), overlay bbox scaling, inference_ms variable safety
  3. Video Upload: immutable per-frame bbox snapshot, FTCN confirmed-track selection, verdict_reasoning, Forensic Audit fallback
  4. Live Video Call: scoped tracker/analyzer isolation, /api/calls/start + /api/calls/end lifecycle, SocketIO payload hardening, DEEPFAKE alert + overlay scaling
"""

import os
import types
import numpy as np
import pytest

from app import create_app
from models.models import CallHistory, Detection, User, db


@pytest.fixture
def auth_client():
    app = create_app({"TESTING": True, "WTF_CSRF_ENABLED": False})
    with app.app_context():
        user = User.query.filter_by(username="e2e_tester").first()
        if not user:
            user = User(
                username="e2e_tester",
                email="e2e_tester@deepguard.internal",
                password_hash="dummy",
            )
            db.session.add(user)
            db.session.commit()
        user_id = user.id

    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess["_user_id"] = str(user_id)
            sess["_fresh"] = True
        yield client, app, user_id


# ================================================================
# 1. ML MODULE INVARIANTS
# ================================================================

def test_person_tracker_instance_isolation():
    """Concurrent PersonTracker instances must keep independent track IDs."""
    from models.person_tracker import PersonTracker

    t1 = PersonTracker()
    t2 = PersonTracker()

    det_a = [{"bbox": (10, 10, 50, 50), "confidence": 0.9}]
    det_b = [{"bbox": (100, 100, 60, 60), "confidence": 0.9}]

    t1.update(det_a, 0)
    t2.update(det_b, 0)
    t1.update(det_a, 1)
    t2.update(det_b, 1)

    assert t1.get_stats()["confirmed_track_ids"] == [1]
    assert t2.get_stats()["confirmed_track_ids"] == [1]


def test_temporal_and_face_tracker_clamp_min_observations():
    """min_observations must never exceed window_size so calibration can always complete."""
    from models.face_tracker import FaceTracker
    from models.temporal_analyzer import TemporalAnalyzer

    ta = TemporalAnalyzer(window_size=5, min_observations=10)
    assert ta._min_observations == 5

    ft = FaceTracker(window_size=5, min_observations=10)
    assert ft._min_observations == 5


def test_ftcn_preprocessing_and_label_convention():
    """FTCN must match training input size (112x112), downsample >16 frames, and interpret sigmoid as REAL prob."""
    import torch
    from models.ftcn_detector import FTCNDetector

    ft = FTCNDetector()  # demo_mode=True (safe offline)
    assert ft.INPUT_SIZE == (112, 112)
    assert ft.get_model_info()["model_convention"] == "REAL_PROBABILITY"

    crops_30 = [np.full((80, 80, 3), i * 5, dtype=np.uint8) for i in range(30)]
    tensor = ft._preprocess_clip(crops_30)
    assert tensor is not None
    assert tuple(tensor.shape) == (1, 3, 16, 112, 112)
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0

    # Mock active weights returning high real probability -> low fake_probability, REAL label
    class _DummyRealModel:
        def eval(self):
            return self

        def __call__(self, x):
            return torch.tensor([[3.0]])  # sigmoid(3.0) ≈ 0.9526 REAL -> fake ≈ 0.0474

    ft.demo_mode = False
    ft.model = _DummyRealModel()
    res = ft.predict_clip(crops_30)
    assert res["demo_mode"] is False
    assert res["frames_used"] == 30
    assert res["real_probability"] > 0.90
    assert res["fake_probability"] < 0.10
    assert res["label"] == "REAL"


def test_video_analyzer_preserves_per_frame_bbox_snapshot(tmp_path, monkeypatch):
    """Per-frame predictions in video_analyzer must keep the bbox from frame i, not the track's final frame bbox."""
    import cv2
    import models.face_detector as fd_mod
    import models.video_analyzer as va_mod

    # Write a tiny 10-frame dummy video
    vid_path = str(tmp_path / "moving_face.avi")
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(vid_path, fourcc, 10.0, (320, 240))
    for _ in range(10):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    # Fake face detector that moves bbox slightly every frame (still IoU-matched within max_centre_dist)
    call_boxes = [(50 + i * 5, 50, 80, 80) for i in range(12)]
    idx_holder = {"i": 0}

    class _MovingFaceDet:
        def __init__(self, *args, **kwargs):
            pass

        def get_info(self):
            return {"active_detector": "mock_det"}

        def detect(self, frame):
            i = idx_holder["i"]
            idx_holder["i"] += 1
            bx = call_boxes[min(i, len(call_boxes) - 1)]
            return [{"bbox": bx, "confidence": 0.99, "face_size": (80, 80), "area": 6400, "detector": "mock_det"}]

    class _DummyEffNet:
        def predict_batch(self, crops):
            return [
                {"real_probability": 0.95, "fake_probability": 0.05, "confidence": 0.95, "label": "REAL"}
                for _ in crops
            ]

        def predict(self, crop):
            return {"real_probability": 0.95, "fake_probability": 0.05, "confidence": 0.95, "label": "REAL"}

    monkeypatch.setattr(fd_mod, "MultiFaceDetector", _MovingFaceDet)
    monkeypatch.setattr(va_mod, "compute_sample_indices", lambda total, fps: list(range(8)))

    res = va_mod.analyze_video_v2(vid_path, _DummyEffNet(), ftcn_detector=None, evidence_folder=None)
    assert res["status"] == "success"
    assert res.get("verdict_reasoning")
    preds = res["per_person_results"][0]["efficientnet_predictions"]
    assert len(preds) >= 2
    bboxes = [tuple(p["bbox"]) for p in preds]
    # Before fix, every bbox was identical (mutated track.bbox at final frame)
    assert len(set(bboxes)) > 1, f"Expected per-frame moving bboxes, got identical snapshots: {bboxes}"


# ================================================================
# 2. LIVE WEBCAM & VIDEO CALL API ISOLATION
# ================================================================

def test_analyze_frame_completes_warmup_and_isolates_videocall(auth_client, monkeypatch):
    """Webcam calibration completes by frame 3; Video Call source='videocall' stays isolated from webcam."""
    import routes.api as api_mod
    from models.face_tracker import reset_face_tracker
    from models.temporal_analyzer import reset_all_analyzers

    reset_face_tracker()
    reset_all_analyzers()

    class _FakeYuNet:
        def detect(self, img):
            return [{"bbox": [20, 20, 100, 100], "confidence": 0.99}]

    class _FakeDetector:
        def predict(self, face):
            return {"real_probability": 0.95, "fake_probability": 0.05, "confidence": 0.95, "label": "REAL", "is_demo": False}

        def get_model_info(self):
            return {"architecture": "EfficientNetB0-Ensemble"}

    monkeypatch.setattr(api_mod, "_get_webcam_yunet", lambda: _FakeYuNet())
    monkeypatch.setattr(api_mod, "get_detector", lambda *a, **kw: _FakeDetector())
    monkeypatch.setattr(api_mod, "decode_base64_image", lambda s: np.zeros((240, 320, 3), dtype=np.uint8))

    client, app, user_id = auth_client

    # Send 3 webcam frames -> sample_count reaches 3 and has_min_observations becomes True
    last_json = None
    for _ in range(3):
        resp = client.post("/api/analyze-frame", json={"image": "data:image/jpeg;base64,abc"})
        assert resp.status_code == 200
        last_json = resp.get_json()

    assert last_json["temporal_metrics"]["min_observations"] == 3
    assert last_json["temporal_metrics"]["sample_count"] == 3
    assert last_json["temporal_metrics"]["has_min_observations"] is True

    # Send a frame from Video Call -> isolated tracker (sample_count starts at 1, does not bump webcam to 4)
    vc_resp = client.post(
        "/api/analyze-frame",
        json={"image": "data:image/jpeg;base64,abc", "source": "videocall", "peer_id": "sid_peer_1"},
    )
    assert vc_resp.status_code == 200
    vc_json = vc_resp.get_json()
    assert vc_json["temporal_metrics"]["sample_count"] == 1
    assert vc_json["temporal_metrics"]["has_min_observations"] is False


def test_call_lifecycle_and_socket_events(auth_client):
    """/api/calls/start + /api/calls/end + SocketIO room leave/malformed payload handling work end-to-end."""
    client, app, user_id = auth_client

    start_resp = client.post("/api/calls/start", json={"room_code": "TST999"})
    assert start_resp.status_code == 200
    call_id = start_resp.get_json()["call_id"]

    end_resp = client.post(
        "/api/calls/end",
        json={"call_id": call_id, "alert_count": 2, "max_risk_level": "HIGH", "participant_count": 2},
    )
    assert end_resp.status_code == 200

    with app.app_context():
        rec = db.session.get(CallHistory, call_id)
        assert rec is not None
        assert rec.room_name == "TST999"
        assert rec.end_time is not None
        assert rec.alert_count == 2
        assert rec.max_risk_level == "HIGH"


def test_socketio_signaling_and_malformed_payload_safety(auth_client):
    """SocketIO handlers safely ignore malformed payloads and close empty room CallHistory on leave."""
    from routes.socket_events import socketio, active_rooms

    client, app, user_id = auth_client
    sio_client = socketio.test_client(app, flask_test_client=client)
    assert sio_client.is_connected()

    # Empty/None payloads must not raise exceptions
    sio_client.emit("leave", None)
    sio_client.emit("offer", None)
    sio_client.emit("security_alert", None)

    sio_client.emit("create_room", {"username": "host_u"})
    received = sio_client.get_received()
    created = [m["args"][0] for m in received if m["name"] == "room_created"]
    assert len(created) == 1
    room_code = created[0]["room_code"]

    with app.app_context():
        call = CallHistory(host_id=user_id, room_name=room_code, participant_count=1, alert_count=0)
        db.session.add(call)
        db.session.commit()
        cid = call.id

    sio_client.emit("security_alert", {"room_code": room_code.lower(), "username": "host_u", "risk_level": "HIGH", "risk_score": 0.8, "verdict": "DEEPFAKE"})
    received2 = sio_client.get_received()
    assert any(m["name"] == "security_alert" for m in received2)

    sio_client.emit("leave", {"room_code": room_code.lower()})
    assert room_code not in active_rooms

    with app.app_context():
        closed = db.session.get(CallHistory, cid)
        assert closed is not None
        assert closed.end_time is not None

    sio_client.disconnect()


# ================================================================
# 3. FRONTEND JS CONTRACT CHECKS
# ================================================================

def test_frontend_js_contracts():
    """Verify fixed regression hooks across webcam.js, upload.js, and videocall.js."""
    base = os.path.join(os.path.dirname(__file__), "..", "static", "js")

    with open(os.path.join(base, "webcam.js"), encoding="utf-8") as f:
        webcam_js = f.read()
    assert "data.inference_ms" not in webcam_js
    assert "result.inference_ms" in webcam_js
    assert "lastCaptureSize" in webcam_js

    with open(os.path.join(base, "upload.js"), encoding="utf-8") as f:
        upload_js = f.read()
    assert "per_person_results" in upload_js
    assert "renderFrameResults(data.results, data.per_person_results)" in upload_js

    with open(os.path.join(base, "videocall.js"), encoding="utf-8") as f:
        vc_js = f.read()
    assert "/api/calls/start" in vc_js
    assert "/api/calls/end" in vc_js
    assert 'source:\n                                        "videocall"' in vc_js or 'source: "videocall"' in vc_js or '"videocall"' in vc_js
    assert 'prediction.label === "DEEPFAKE"' in vc_js
    assert "state.captureWidth" in vc_js


def test_ensemble_combine_probs_webcam_calibration():
    """ffpp + v3 weighted log-odds (60/40) ensemble calibrates real/fake cleanly and catches near-miss fakes."""
    from models.detector import EnsembleDetector

    ens = EnsembleDetector.__new__(EnsembleDetector)
    ens.threshold = 0.080

    # Real webcam face where both models agree strongly (e.g. 469.mp4)
    real_both = ens._combine_probs(p_orig=0.95, p_gen=0.92)
    assert real_both["label"] == "REAL"
    assert real_both["real_probability"] > 0.93
    assert real_both["fake_probability"] < 0.07

    # Subtle deepfake where ffpp strongly catches it (e.g. 599_585.mp4: ffpp=0.033, v3=0.865)
    near_miss = ens._combine_probs(p_orig=0.033, p_gen=0.865)
    assert near_miss["label"] in ("SUSPICIOUS", "FAKE")
    assert near_miss["fake_probability"] >= 0.55

    # Strong consensus FAKE below model threshold
    strong_fake = ens._combine_probs(p_orig=0.022, p_gen=0.052)
    assert strong_fake["label"] == "FAKE"
    assert strong_fake["fake_probability"] > 0.95

    # FaceTracker threshold aligns with Config.VERDICT_FAKE_MIN (0.55)
    from models.face_tracker import PersonState
    ps = PersonState(person_id=1)
    ps.update({"label": "SUSPICIOUS", "fake_probability": 0.45}, [0, 0, 100, 100])
    assert ps.verdict == "SUSPICIOUS"
    ps.update({"label": "FAKE", "fake_probability": 0.70}, [0, 0, 100, 100])
    assert ps.verdict == "DEEPFAKE"


def test_filter_dominant_faces_removes_background_thumbnails():
    """Upload pipeline keeps co-speakers while dropping tiny background posters/thumbnails."""
    from models.video_analyzer import _filter_dominant_faces

    speaker = {"bbox": (500, 100, 200, 250), "area": 50000, "confidence": 0.94}
    co_speaker = {"bbox": (150, 110, 160, 210), "area": 33600, "confidence": 0.91}
    poster_thumb = {"bbox": (214, 315, 57, 79), "area": 4503, "confidence": 0.89}

    filtered = _filter_dominant_faces([speaker, co_speaker, poster_thumb])
    assert len(filtered) == 2
    assert poster_thumb not in filtered
    assert speaker in filtered and co_speaker in filtered


def test_app_falls_back_to_local_sqlite_when_remote_db_unreachable(tmp_path, monkeypatch):
    """If remote PostgreSQL/MySQL is unreachable at boot, _configure_database_fallback switches to SQLite."""
    from flask import Flask
    import sqlalchemy
    import app as app_mod

    probe_app = Flask(__name__)
    probe_app.root_path = str(tmp_path)
    probe_app.config["SQLALCHEMY_DATABASE_URI"] = "postgresql://bad_user:bad_pw@127.0.0.1:1/bad_db"
    probe_app.config["ACTIVE_DATABASE_ENGINE"] = "SUPABASE_POSTGRESQL"

    class _FailEngine:
        def connect(self):
            raise RuntimeError("simulated unreachable remote DB")

        def dispose(self):
            pass

    monkeypatch.setattr(sqlalchemy, "create_engine", lambda *a, **kw: _FailEngine())
    app_mod._configure_database_fallback(probe_app)
    assert probe_app.config["ACTIVE_DATABASE_ENGINE"] == "SQLITE_LOCAL"
    assert probe_app.config["SQLALCHEMY_DATABASE_URI"].startswith("sqlite:///")
    assert str(tmp_path).replace("\\", "/") in probe_app.config["SQLALCHEMY_DATABASE_URI"]
