"""
DeepGuard — REST API Routes
DB-backed API for:

- Health check
- Real-time webcam frame analysis (basic + advanced)
- Video upload analysis (basic + advanced)
- Detection history
- Dashboard statistics
- Clear detection history
- CSV export
- Evidence frames
- Incident reports
- Call history management
"""

import os
import io
import csv
import json
import time
import logging
import threading
import cv2

from flask import (
    Blueprint,
    request,
    jsonify,
    current_app,
    make_response,
    send_file
)

from flask_login import current_user, login_required

from sqlalchemy import and_, case as sa_case, exists as sa_exists, func
from sqlalchemy.orm import joinedload, selectinload

from models.models import (
    db,
    Detection,
    DetectionResult,
    Video,
    EvidenceFrame,
    IncidentReport,
    CallHistory,
)

from models.detector import get_detector, get_loaded_detector
from models.face_extractor import get_extractor
from models.face_detector import MultiFaceDetector
from models.face_tracker import get_face_tracker, get_scoped_face_tracker, reset_face_tracker
from models.temporal_analyzer import get_temporal_analyzer, reset_all_analyzers
from models.verdict_engine import get_verdict_engine
from models.risk_assessor import get_risk_assessor

from utils.helpers import (
    decode_base64_image,
    encode_evidence_frame_base64,
    generate_filename,
    generate_incident_summary,
    allowed_file,
    format_timestamp,
    sanitize_for_json
)

from utils.security import rate_limit


# ============================================================
# LOGGER / BLUEPRINT
# ============================================================

logger = logging.getLogger(__name__)

api_bp = Blueprint(
    'api',
    __name__,
    url_prefix='/api'
)


# ============================================================
# WEBCAM HELPERS  (module-level singletons)
# ============================================================

_webcam_yunet = None
_webcam_yunet_lock = threading.Lock()

# Thread-safe short-TTL read cache for expensive remote DB reads
_API_CACHE = {}
_API_CACHE_LOCK = threading.Lock()
_API_CACHE_TTL = 15.0


def _cache_get(bucket, user_id):
    """Return cached dict payload if fresh and caching is enabled, else None."""
    if current_app.config.get('TESTING') or request.args.get('refresh') == '1':
        return None
    now = time.monotonic()
    key = (bucket, user_id)
    with _API_CACHE_LOCK:
        entry = _API_CACHE.get(key)
        if entry and (now - entry[0]) < _API_CACHE_TTL:
            return entry[1]
    return None


def _cache_set(bucket, user_id, payload):
    """Store payload in short-TTL cache when not in TESTING mode."""
    if current_app.config.get('TESTING'):
        return
    with _API_CACHE_LOCK:
        _API_CACHE[(bucket, user_id)] = (time.monotonic(), payload)


def invalidate_api_cache(user_id=None):
    """Invalidate per-user read caches after writes (new detection, clear, call)."""
    with _API_CACHE_LOCK:
        if user_id is None:
            _API_CACHE.clear()
        else:
            for k in [k for k in _API_CACHE if k[1] == user_id]:
                _API_CACHE.pop(k, None)


def _get_webcam_yunet():
    """Return a singleton YuNet detector for the webcam route."""
    global _webcam_yunet
    if _webcam_yunet is None:
        with _webcam_yunet_lock:
            if _webcam_yunet is None:
                from models.face_detector import MultiFaceDetector
                _webcam_yunet = MultiFaceDetector()
                logger.info("Webcam YuNet detector initialised: %s",
                            _webcam_yunet.get_info().get('active_detector'))
    return _webcam_yunet


def _save_webcam_detection_async(**kwargs):
    """Write one webcam detection to the DB in a daemon thread.

    This keeps the /api/analyze-frame response fast (~30-80 ms)
    instead of blocking on DB I/O (200-500 ms) every frame.
    """
    app = kwargs.pop('app')

    def _worker():
        with app.app_context():
            try:
                user_id          = kwargs['user_id']
                verdict          = kwargs['verdict']
                primary_fake     = kwargs['primary_fake_prob']
                primary_conf     = kwargs['primary_conf']
                n_faces          = kwargs['n_faces']
                risk_result      = kwargs['risk_result']
                consistency      = kwargs['consistency']
                verdict_result   = kwargs['verdict_result']
                predictions      = kwargs['predictions']
                person_tracks    = kwargs['person_tracks']
                temporal_metrics = kwargs['temporal_metrics']
                has_min_obs      = kwargs.get('has_min_observations', True)

                detection = Detection(
                    user_id=user_id,
                    scan_type='webcam',
                    label=verdict,
                    fake_probability=primary_fake,
                    confidence=primary_conf,
                    faces_detected=n_faces,
                    risk_level=risk_result['risk_level'],
                    risk_score=risk_result['risk_score'],
                    temporal_consistency=consistency,
                    verdict_reasoning=verdict_result.get('reasoning', ''),
                    analysis_mode=predictions[0].get('analysis_mode', 'standard') if predictions else 'standard',
                )
                db.session.add(detection)
                db.session.flush()
                det_id = detection.id

                for p in predictions:
                    bbox = p.get('bbox', [0, 0, 0, 0])
                    if not bbox or len(bbox) < 4:
                        bbox = [0, 0, 0, 0]
                    db.session.add(DetectionResult(
                        detection_id=detection.id,
                        face_index=p.get('face_index', 0),
                        bbox_x=int(bbox[0]), bbox_y=int(bbox[1]),
                        bbox_w=int(bbox[2]), bbox_h=int(bbox[3]),
                        label=p.get('label', 'UNKNOWN'),
                        fake_probability=float(p.get('fake_probability', 0)),
                        confidence=float(p.get('confidence', 0)),
                    ))

                # Only create incident reports once temporal analyzer has enough
                # observations (>= 3 frames). During warm-up, SUSPICIOUS verdicts
                # are unreliable and create false-positive evidence entries.
                if has_min_obs and (
                    verdict in ('DEEPFAKE', 'SUSPICIOUS')
                    or risk_result['risk_level'] in ('HIGH', 'CRITICAL')
                ):
                    try:
                        summary = generate_incident_summary(
                            scan_type='webcam', verdict=verdict,
                            risk_level=risk_result['risk_level'],
                            risk_score=risk_result['risk_score'],
                            fake_probability=primary_fake,
                            temporal_consistency=consistency,
                            faces_detected=n_faces,
                            analysis_mode=predictions[0].get('analysis_mode', 'standard') if predictions else 'standard',
                            evidence_frame_count=0,
                            person_tracks=person_tracks,
                            temporal_metrics=temporal_metrics,
                        )
                        db.session.add(IncidentReport(
                            user_id=user_id,
                            detection_id=detection.id,
                            report_type='webcam',
                            risk_level=risk_result['risk_level'],
                            verdict=verdict,
                            summary_json=json.dumps(summary),
                        ))
                    except Exception:
                        logger.warning('Failed to create webcam incident report', exc_info=True)

                db.session.commit()
                invalidate_api_cache(user_id)
                logger.info("Webcam detection saved async: id=%s verdict=%s fake_prob=%.4f",
                            det_id, verdict, primary_fake)

            except Exception:
                db.session.rollback()
                logger.exception("Async webcam DB save failed")

    if app.config.get('TESTING'):
        _worker()
    else:
        t = threading.Thread(target=_worker, daemon=True)
        t.start()


# ============================================================
# HEALTH CHECK
# ============================================================

@api_bp.route('/health', methods=['GET'])
def health_check():
    """
    Fast server health check endpoint.
    Avoids blocking normal page loads on synchronous 75MB TensorFlow model loading.
    Pass ?warmup=1 to trigger asynchronous background model loading if not loaded yet.
    """
    model_path = current_app.config.get('MODEL_PATH')
    detector = get_loaded_detector()

    if detector is None and request.args.get('warmup') == '1':
        app_obj = current_app._get_current_object()

        def _warmup():
            with app_obj.app_context():
                try:
                    get_detector(model_path)
                except Exception:
                    logger.warning("Background detector warmup failed", exc_info=True)

        threading.Thread(target=_warmup, daemon=True).start()

    model_ready = bool(model_path and os.path.exists(model_path))
    return jsonify({
        'status': 'ok',
        'model_loaded': (not detector.demo_mode) if detector is not None else False,
        'model_ready': model_ready,
        'demo_mode': detector.demo_mode if detector is not None else False,
        'timestamp': format_timestamp()
    })


@api_bp.route('/webrtc-config', methods=['GET'])
@login_required
def get_webrtc_config():
    """Return WebRTC ICE server configuration (Google STUN + optional TURN)."""
    ice_servers = [
        {'urls': 'stun:stun.l.google.com:19302'},
        {'urls': 'stun:stun1.l.google.com:19302'},
        {'urls': 'stun:stun2.l.google.com:19302'},
    ]
    turn_url = current_app.config.get('TURN_URL')
    if turn_url:
        turn_entry = {'urls': turn_url}
        if current_app.config.get('TURN_USERNAME'):
            turn_entry['username'] = current_app.config.get('TURN_USERNAME')
        if current_app.config.get('TURN_CREDENTIAL'):
            turn_entry['credential'] = current_app.config.get('TURN_CREDENTIAL')
        ice_servers.append(turn_entry)
    return jsonify({'iceServers': ice_servers})


# ============================================================
# WEBCAM SESSION RESET
# ============================================================

@api_bp.route('/webcam/reset', methods=['POST'])
def reset_webcam_session():
    """
    Reset temporal analyzers and face tracker for live webcam session.
    Requires authentication to prevent unauthenticated session resets.
    """
    if not current_user.is_authenticated:
        return jsonify({'error': 'Unauthorized'}), 401
    reset_face_tracker()
    reset_all_analyzers()
    return jsonify({
        'status': 'ok',
        'message': 'Webcam tracking and temporal state reset successfully',
        'timestamp': format_timestamp()
    })


# ============================================================
# REAL-TIME FRAME ANALYSIS
# ============================================================

@api_bp.route('/analyze-frame', methods=['POST'])
@rate_limit(
    max_requests=120,
    window_seconds=60
)
def analyze_frame():
    """
    Analyze one webcam frame.

    Expected JSON:

    {
        "image": "<base64 encoded image>"
    }
    """

    data = request.get_json(
        silent=True
    )
    t_req_start = time.perf_counter()

    if not data or 'image' not in data:

        return jsonify({
            'error':
                'No image data provided'
        }), 400

    source = str(data.get('source', 'webcam') or 'webcam').strip().lower()
    peer_id = str(data.get('peer_id', '') or '').strip()
    window_size = max(2, int(current_app.config.get('FRAME_WINDOW_SIZE', 5)))
    min_obs = min(max(1, int(current_app.config.get('WEBCAM_MIN_OBSERVATIONS', 3))), window_size)


    # --------------------------------------------------------
    # Decode image
    # --------------------------------------------------------

    image = decode_base64_image(
        data['image']
    )

    if image is None:

        return jsonify({
            'error':
                'Invalid image data'
        }), 400


    # --------------------------------------------------------
    # Face detection — YuNet (same detector as upload pipeline)
    # --------------------------------------------------------

    yunet = _get_webcam_yunet()
    raw_detections = yunet.detect(image)

    faces = []
    boxes = []
    face_meta = []

    if raw_detections:
        # Sort by face area descending (largest face first)
        raw_detections = sorted(
            raw_detections,
            key=lambda d: d['bbox'][2] * d['bbox'][3],
            reverse=True
        )
        for det in raw_detections:
            x, y, w, h = [int(v) for v in det['bbox']]
            margin = int(max(w, h) * 0.15)
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(image.shape[1], x + w + margin)
            y2 = min(image.shape[0], y + h + margin)
            crop = image[y1:y2, x1:x2]
            if crop.size == 0 or min(crop.shape[:2]) < 30:
                continue
            # Resize with INTER_LINEAR — matches training pipeline exactly
            crop_resized = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)
            faces.append(crop_resized)
            boxes.append([x, y, w, h])
            face_meta.append({'confidence': float(det.get('confidence', 1.0)), 'source': 'yunet'})


    # --------------------------------------------------------
    # No faces
    # --------------------------------------------------------

    if not faces:

        return jsonify({
            'faces_detected': 0,
            'predictions': [],
            'person_tracks': [],
            'timestamp': format_timestamp(),
            'message': 'No faces detected in frame',
            'risk_level': 'LOW',
            'risk_score': 0.0,
            'temporal_consistency': 1.0,
            'temporal_metrics': {
                'sample_count': 0,
                'consistency_score': 1.0,
                'flip_rate': 0.0,
                'probability_variance': 0.0,
                'mean_fake_probability': 0.0,
                'has_min_observations': False,
                'min_observations': min_obs
            },
            'verdict': 'NO_FACE',
            'verdict_reasoning': 'No face detected in frame',
            'verdict_flags': [],
        })


    # --------------------------------------------------------
    # Detector
    # --------------------------------------------------------

    detector = get_detector(
        current_app.config.get('MODEL_PATH')
    )

    # --------------------------------------------------------
    # Advanced analysis helpers (Stages 3, 4, 6, 8)
    # --------------------------------------------------------

    iou_thresh = current_app.config.get('FACE_TRACKING_IOU_THRESHOLD', 0.4)
    scope_key = (
        f"videocall:{peer_id or (current_user.id if current_user.is_authenticated else 'anon')}"
        if source == 'videocall'
        else None
    )

    verdict_real_max = current_app.config.get('VERDICT_REAL_MAX', 0.10)
    verdict_fake_min = current_app.config.get('VERDICT_FAKE_MIN', 0.55)

    if scope_key is not None:
        face_tracker = get_scoped_face_tracker(
            scope_key,
            iou_threshold=iou_thresh,
            max_missing_frames=current_app.config.get('FACE_TRACKING_MAX_MISSING_FRAMES', 30),
            window_size=window_size,
            min_observations=min_obs,
            real_max=verdict_real_max,
            fake_min=verdict_fake_min,
        )
    else:
        face_tracker = get_face_tracker(
            iou_threshold=iou_thresh,
            max_missing_frames=current_app.config.get('FACE_TRACKING_MAX_MISSING_FRAMES', 30),
            window_size=window_size,
            min_observations=min_obs,
            real_max=verdict_real_max,
            fake_min=verdict_fake_min,
        )
    verdict_engine   = get_verdict_engine(
        real_max=verdict_real_max,
        fake_min=verdict_fake_min,
        consistency_high=current_app.config.get('VERDICT_CONSISTENCY_HIGH', 0.85),
        consistency_low=current_app.config.get('VERDICT_CONSISTENCY_LOW', 0.50),
    )
    risk_assessor    = get_risk_assessor(
        w_fake=current_app.config.get('RISK_W_FAKE', 0.50),
        w_temporal=current_app.config.get('RISK_W_TEMPORAL', 0.25),
        w_uncertainty=current_app.config.get('RISK_W_UNCERTAINTY', 0.15),
        w_multiface=current_app.config.get('RISK_W_MULTIFACE', 0.10),
        low_threshold=current_app.config.get('RISK_LEVEL_LOW', 0.20),
        medium_threshold=current_app.config.get('RISK_LEVEL_MEDIUM', 0.45),
        high_threshold=current_app.config.get('RISK_LEVEL_HIGH', 0.70),
    )

    uncertainty_low  = current_app.config.get('UNCERTAINTY_LOW', 0.024)
    uncertainty_high = current_app.config.get('UNCERTAINTY_HIGH', 0.114)

    predictions = []

    # Primary prediction used for history
    primary_label = 'UNKNOWN'
    primary_fake_prob = 0.0
    primary_conf = 0.0


    # --------------------------------------------------------
    # Analyze every detected face (batched when multi-person)
    # --------------------------------------------------------

    t_infer_start = time.perf_counter()
    if len(faces) > 1 and hasattr(detector, 'predict_batch'):
        raw_preds = detector.predict_batch(faces)
    else:
        raw_preds = [detector.predict(faces[0])]

    for i, (face, pred) in enumerate(zip(faces, raw_preds)):

        pred['face_index'] = i
        pred['bbox'] = list(boxes[i]) if i < len(boxes) else []

        # Stage 5: uncertain zone adaptive re-analysis
        fake_prob = float(pred.get('fake_probability', 0.0))
        if uncertainty_low <= fake_prob <= uncertainty_high:
            from models.face_extractor import analyze_uncertain_face
            pred = analyze_uncertain_face(face, detector, pred)
            pred['analysis_mode'] = 'enhanced'
        else:
            pred['analysis_mode'] = 'standard'

        if face_meta and i < len(face_meta):
            pred['face_metadata'] = face_meta[i]

        predictions.append(pred)

        # Primary face (largest, index 0)
        if i == 0:
            primary_label     = pred.get('label', 'UNKNOWN')
            primary_fake_prob = float(pred.get('fake_probability', 0))
            primary_conf      = float(pred.get('confidence', 0))

    inference_ms = round((time.perf_counter() - t_infer_start) * 1000.0, 1)


    # --------------------------------------------------------
    # Stage 3: face tracking
    # --------------------------------------------------------

    person_tracks = face_tracker.update(
        predictions,
        [list(b) for b in boxes]
    )
    person_verdicts = [p.get('verdict', 'REAL') for p in person_tracks]


    # --------------------------------------------------------
    # Stage 4: temporal consistency (per primary face)
    # --------------------------------------------------------

    person_id_0 = person_tracks[0].get('person_id', 0) if person_tracks else 0
    t_analyzer  = get_temporal_analyzer(
        person_id_0,
        window_size=window_size,
        min_observations=min_obs,
        scope=scope_key
    )
    t_analyzer.update(primary_label, primary_fake_prob)
    temporal_metrics = t_analyzer.to_dict()
    consistency      = temporal_metrics['consistency_score']
    has_min_obs      = temporal_metrics.get('has_min_observations', False)


    # --------------------------------------------------------
    # Stage 5: uncertainty flag
    # --------------------------------------------------------

    uncertainty_flag = (uncertainty_low <= primary_fake_prob <= uncertainty_high)


    # --------------------------------------------------------
    # Stage 6: verdict engine
    # --------------------------------------------------------

    # Use rolling-window smoothed probability for live stability (equals single-frame on frame 1)
    smoothed_fake_prob = float(temporal_metrics.get('mean_fake_probability', primary_fake_prob))

    verdict_result   = verdict_engine.decide(
        fake_probability=smoothed_fake_prob,
        temporal_consistency=consistency,
        uncertainty_flag=uncertainty_flag,
        person_verdicts=person_verdicts,
        has_min_observations=has_min_obs,
    )
    verdict = verdict_result['verdict']

    # Enrich predictions with application-level verdict (per-person if matched, otherwise frame verdict)
    # The raw neural model label remains untouched in pred['label'] for internal/diagnostic reference
    for idx_p, p_item in enumerate(predictions):
        p_item['verdict'] = (
            person_tracks[idx_p].get('verdict')
            if idx_p < len(person_tracks) and person_tracks[idx_p].get('verdict')
            else verdict
        )


    # --------------------------------------------------------
    # Stage 8: risk assessment
    # --------------------------------------------------------

    risk_result = risk_assessor.assess(
        fake_probability=smoothed_fake_prob,
        temporal_consistency=consistency,
        uncertainty_flag=uncertainty_flag,
        person_verdicts=person_verdicts,
        has_min_observations=has_min_obs,
    )


    # ========================================================
    # SAVE DETECTION TO DATABASE — async to avoid frame latency
    # ========================================================
    # DB write is done in a background thread so the API
    # responds immediately. This eliminates 200-500ms of
    # per-frame latency that was causing webcam lag and timeouts.

    new_detection_id = None  # ID not needed in real-time response

    user_id = (
        current_user.id
        if current_user.is_authenticated
        else None
    )

    if source != 'videocall':
        _save_webcam_detection_async(
            app=current_app._get_current_object(),
            user_id=user_id,
            verdict=verdict,
            primary_fake_prob=primary_fake_prob,
            primary_conf=primary_conf,
            n_faces=len(faces),
            risk_result=risk_result,
            consistency=consistency,
            verdict_result=verdict_result,
            predictions=predictions,
            person_tracks=person_tracks,
            temporal_metrics=temporal_metrics,
            has_min_observations=has_min_obs,
        )





    # --------------------------------------------------------
    # API response (Stages 2-8 data included)
    # --------------------------------------------------------

    response = {

        'faces_detected':      len(faces),

        'predictions':         predictions,

        'person_tracks':       person_tracks,

        'temporal_consistency': round(consistency, 4),
        'temporal_metrics':    temporal_metrics,

        'verdict':             verdict,
        'verdict_reasoning':   verdict_result.get('reasoning', ''),
        'verdict_flags':       verdict_result.get('flags', []),

        'risk_level':          risk_result['risk_level'],
        'risk_score':          risk_result['risk_score'],
        'risk_components':     risk_result.get('components', {}),

        'detection_id':        new_detection_id,

        'inference_ms':        inference_ms,
        'pipeline_ms':         round((time.perf_counter() - t_req_start) * 1000.0, 1),
        'detector_architecture': detector.get_model_info().get('architecture', 'EfficientNetB0'),

        'timestamp':           format_timestamp()
    }


    return jsonify(
        sanitize_for_json(
            response
        )
    )


# ============================================================
# VIDEO UPLOAD
# ============================================================

def _persist_upload_children(detection, user_id, analysis, orig_filename):
    """Save DetectionResult, EvidenceFrame, and IncidentReport rows for an upload."""
    verdict = analysis.get('verdict', 'UNKNOWN')
    fake_probability = float(analysis.get('overall_fake_probability', 0.0))

    # 1. Per-person face results (from v2 pipeline)
    for idx, p in enumerate(analysis.get('per_person_results', [])):
        p_fake = float(p.get('mean_fake_probability', fake_probability))
        p_conf = float(p.get('temporal_stability') or abs(p_fake - 0.5) * 2.0)
        db.session.add(DetectionResult(
            detection_id=detection.id,
            face_index=int(p.get('person_id', idx)),
            label=p.get('verdict', verdict),
            fake_probability=p_fake,
            confidence=p_conf,
        ))

    # 2. Evidence frame DB records
    for ev in analysis.get('evidence_frames', []):
        db.session.add(EvidenceFrame(
            detection_id=detection.id,
            frame_number=int(ev.get('frame_number', 0)),
            timestamp_seconds=ev.get('timestamp_seconds'),
            filepath=ev.get('filepath', ''),
            fake_probability=float(ev.get('fake_probability', 0.0)),
        ))

    # 3. Auto-create incident report for SUSPICIOUS/DEEPFAKE/HIGH/CRITICAL
    if verdict in ('SUSPICIOUS', 'DEEPFAKE') or analysis.get('risk_level') in ('HIGH', 'CRITICAL'):
        try:
            summary = generate_incident_summary(
                scan_type='upload',
                verdict=verdict,
                risk_level=analysis.get('risk_level', 'LOW'),
                risk_score=float(analysis.get('risk_score', 0.0)),
                fake_probability=fake_probability,
                temporal_consistency=float(analysis.get('temporal_consistency', 1.0)),
                faces_detected=int(analysis.get('faces_detected', 0)),
                analysis_mode=analysis.get('analysis_mode', 'standard'),
                evidence_frame_count=len(analysis.get('evidence_frames', [])),
                temporal_metrics=analysis.get('temporal_metrics', {}),
                filename=orig_filename,
            )
            db.session.add(IncidentReport(
                user_id=user_id,
                detection_id=detection.id,
                report_type='upload',
                risk_level=analysis.get('risk_level', 'LOW'),
                verdict=verdict,
                summary_json=json.dumps(summary),
            ))
        except Exception:
            logger.warning('Failed to create upload incident report', exc_info=True)


@api_bp.route(
    '/upload-video',
    methods=['POST']
)
@rate_limit(
    max_requests=10,
    window_seconds=60
)
def upload_video():
    """
    Upload and analyze a video.
    """

    if 'video' not in request.files:

        return jsonify({
            'error':
                'No video file provided'
        }), 400


    file = request.files['video']


    if file.filename == '':

        return jsonify({
            'error':
                'No file selected'
        }), 400


    # --------------------------------------------------------
    # Validate extension
    # --------------------------------------------------------

    allowed_ext = current_app.config.get(
        'ALLOWED_EXTENSIONS',
        {
            'mp4',
            'avi',
            'mov'
        }
    )


    if not allowed_file(
        file.filename,
        allowed_ext
    ):

        return jsonify({
            'error':
                'Invalid file type. '
                f'Allowed: {", ".join(allowed_ext)}'
        }), 400


    # --------------------------------------------------------
    # Save temporary upload
    # --------------------------------------------------------

    upload_dir = current_app.config.get(
        'UPLOAD_FOLDER',
        'uploads'
    )

    os.makedirs(
        upload_dir,
        exist_ok=True
    )


    filename = generate_filename(
        file.filename
    )

    filepath = os.path.join(
        upload_dir,
        filename
    )


    file.save(
        filepath
    )


    logger.info(
        f"Saved uploaded video: {filepath}"
    )


    try:

        user_id = (
            current_user.id
            if current_user.is_authenticated
            else None
        )


        # ----------------------------------------------------
        # Store video and get video_id
        # ----------------------------------------------------

        video_id = None

        if user_id:

            video_record = Video(
                user_id=user_id,
                filename=file.filename
            )

            db.session.add(
                video_record
            )

            db.session.commit()
            video_id = video_record.id


        # ----------------------------------------------------
        # Detector
        # ----------------------------------------------------

        detector = get_detector(
            current_app.config.get(
                'MODEL_PATH'
            )
        )


        # ----------------------------------------------------
        # Analyze video  (advanced pipeline with temporal
        # consistency, verdict engine & risk assessment)
        # ----------------------------------------------------

        # --------------------------------------------------
        # Upload pipeline v2 — Phase 1-14 rebuild
        # MultiFaceDetector + PersonTracker + per-person
        # temporal analysis + SUSPICIOUS state
        # --------------------------------------------------
        from models.video_analyzer import analyze_video_v2
        from models.ftcn_detector import get_ftcn_detector

        ftcn = get_ftcn_detector(weights_path=current_app.config.get('FTCN_WEIGHTS_PATH'))

        analysis = analyze_video_v2(
            video_path=filepath,
            efficientnet_detector=detector,
            ftcn_detector=ftcn,
            evidence_folder=current_app.config.get('EVIDENCE_FOLDER'),
            max_evidence_frames=current_app.config.get('MAX_EVIDENCE_FRAMES', 5),
        )

        # Backward-compat alias
        if 'temporal_consistency' not in analysis:
            analysis['temporal_consistency'] = analysis.get(
                'temporal_info', {}
            ).get('temporal_stability', 1.0)
        if 'analysis_mode' not in analysis:
            analysis['analysis_mode'] = 'advanced_v2'
        if 'verdict_reasoning' not in analysis:
            analysis['verdict_reasoning'] = ''

        logger.info(
            "[upload] analyze_video_advanced finished | "
            f"status={analysis.get('status')} | "
            f"total_frames={analysis.get('total_frames')} | "
            f"analyzed_frames={analysis.get('analyzed_frames')} | "
            f"faces_detected={analysis.get('faces_detected')} | "
            f"verdict={analysis.get('verdict')}"
        )

        verdict = analysis.get('verdict', 'UNKNOWN')
        fake_probability = float(analysis.get('overall_fake_probability', 0.0))
        overall_conf = float(analysis.get('overall_confidence', 0.0))

        # ----------------------------------------------------
        # Save video detection
        # ----------------------------------------------------

        try:

            detection = Detection(

                user_id=user_id,

                video_id=video_id,

                scan_type='upload',

                label=verdict,

                fake_probability=fake_probability,

                # Fixed bug: use overall_confidence, not fake_probability
                confidence=overall_conf,

                faces_detected=int(analysis.get('faces_detected', 0)),

                filename=file.filename,

                # Advanced fields (Stage 6-8)
                risk_level=analysis.get('risk_level'),
                risk_score=analysis.get('risk_score'),
                temporal_consistency=analysis.get('temporal_consistency'),
                verdict_reasoning=analysis.get('verdict_reasoning', ''),
                analysis_mode=analysis.get('analysis_mode', 'standard'),
            )


            db.session.add(detection)

            db.session.flush()

            _persist_upload_children(detection, user_id, analysis, file.filename)

            db.session.commit()
            analysis['detection_id'] = detection.id
            invalidate_api_cache(user_id)

        except Exception as e:

            db.session.rollback()

            logger.exception(
                "Failed to save video detection"
            )


        analysis['filename'] = (
            file.filename
        )

        analysis['timestamp'] = (
            format_timestamp()
        )

        # Include base64 evidence thumbnails inline so the upload viewer displays
        # captured evidence immediately without requiring a follow-up request.
        for ev in analysis.get('evidence_frames', []):
            if isinstance(ev, dict) and ev.get('filepath') and not ev.get('thumbnail'):
                thumb = encode_evidence_frame_base64(ev['filepath'])
                if thumb:
                    ev['thumbnail'] = thumb

        return jsonify(
            sanitize_for_json(
                analysis
            )
        )


    except Exception as e:

        logger.exception(
            "Video analysis failed"
        )

        return jsonify({
            'error':
                f'Analysis failed: {str(e)}'
        }), 500


    finally:

        try:

            os.remove(
                filepath
            )

        except OSError:

            pass


# ============================================================
# GET DETECTION HISTORY
# ============================================================

@api_bp.route(
    '/history',
    methods=['GET']
)
def get_history():
    """
    Return detection history and dashboard statistics.
    """

    # --------------------------------------------------------
    # User
    # --------------------------------------------------------

    user_id = (
        current_user.id
        if current_user.is_authenticated
        else None
    )


    # --------------------------------------------------------
    # Base query
    # --------------------------------------------------------

    query = Detection.query


    if user_id is not None:

        query = query.filter_by(
            user_id=user_id
        )


    # --------------------------------------------------------
    # Filters & Pagination
    # --------------------------------------------------------
    scan_type = request.args.get('type')
    verdict = request.args.get('verdict')
    risk = request.args.get('risk')
    search = (request.args.get('search') or '').strip()
    limit = request.args.get('limit', 100, type=int)
    offset = request.args.get('offset', 0, type=int)

    if limit is None or limit < 1:
        limit = 100
    limit = min(limit, 500)

    if offset is None or offset < 0:
        offset = 0

    is_default_view = (
        (not scan_type or scan_type.lower() == 'all')
        and (not verdict or verdict.upper() == 'ALL')
        and (not risk or risk.upper() == 'ALL')
        and not search
        and limit == 100
        and offset == 0
    )
    if is_default_view:
        cached = _cache_get('history', user_id)
        if cached is not None:
            return jsonify(cached)

    history_query = query

    if scan_type and scan_type.lower() != 'all':
        history_query = history_query.filter(Detection.scan_type == scan_type.lower())

    if verdict and verdict.upper() != 'ALL':
        v_upper = verdict.upper()
        if v_upper in ['FAKE', 'DEEPFAKE']:
            history_query = history_query.filter(Detection.label.in_(['FAKE', 'DEEPFAKE']))
        else:
            history_query = history_query.filter(Detection.label == v_upper)

    if risk and risk.upper() != 'ALL':
        history_query = history_query.filter(Detection.risk_level == risk.upper())

    if search:
        search_pattern = f"%{search}%"
        history_query = history_query.filter(
            (Detection.filename.ilike(search_pattern)) |
            (Detection.scan_type.ilike(search_pattern)) |
            (Detection.label.ilike(search_pattern)) |
            (Detection.verdict_reasoning.ilike(search_pattern)) |
            (Detection.risk_level.ilike(search_pattern))
        )

    filtered_count = history_query.count()

    # --------------------------------------------------------
    # History
    # --------------------------------------------------------

    history = (
        history_query
        .options(
            selectinload(Detection.evidence),
            selectinload(Detection.results),
        )
        .order_by(
            Detection.created_at.desc()
        )
        .offset(offset)
        .limit(limit)
        .all()
    )


    # --------------------------------------------------------
    # Statistics — single aggregated query (avoids 7× Supabase RTTs)
    # --------------------------------------------------------

    agg = (
        query
        .with_entities(
            func.count().label('total'),
            func.sum(
                sa_case(
                    (Detection.label.in_(['FAKE', 'DEEPFAKE']), 1),
                    else_=0
                )
            ).label('fakes'),
            func.sum(
                sa_case(
                    (Detection.label == 'SUSPICIOUS', 1),
                    else_=0
                )
            ).label('suspicious'),
            func.sum(
                sa_case(
                    (Detection.label == 'REAL', 1),
                    else_=0
                )
            ).label('reals'),
            func.sum(
                sa_case(
                    (Detection.risk_level.in_(['HIGH', 'CRITICAL']), 1),
                    else_=0
                )
            ).label('high_risk'),
            func.avg(Detection.confidence).label('avg_confidence'),
            func.avg(Detection.fake_probability).label('avg_fake_probability'),
        )
        .one()
    )

    total_scans          = int(agg.total or 0)
    fake_scans           = int(agg.fakes or 0)
    suspicious_scans     = int(agg.suspicious or 0)
    real_scans           = int(agg.reals or 0)
    high_risk_scans      = int(agg.high_risk or 0)
    avg_confidence       = float(agg.avg_confidence or 0)
    avg_fake_probability = float(agg.avg_fake_probability or 0)

    unknown_scans = total_scans - fake_scans - suspicious_scans - real_scans


    # --------------------------------------------------------
    # Statistics response
    # --------------------------------------------------------

    stats = {

        # Main fields
        'total':     total_scans,
        'fakes':     fake_scans,
        'suspicious': suspicious_scans,
        'reals':     real_scans,
        'unknown':   unknown_scans,
        'high_risk': high_risk_scans,

        'fake_ratio': round(
            (fake_scans / total_scans * 100)
            if total_scans > 0 else 0,
            1
        ),

        # Dashboard-compatible fields
        'total_scans':       total_scans,
        'threats_detected':  fake_scans + suspicious_scans,
        'real_detected':     real_scans,
        'avg_confidence':    avg_confidence,
        'avg_fake_probability': avg_fake_probability
    }


    # --------------------------------------------------------
    # Format history
    # --------------------------------------------------------

    formatted = []


    for detection in history:

        ev_count = len(detection.evidence) if detection.evidence else 0
        has_ev = ev_count > 0

        results_list = []
        if detection.results:
            for r in detection.results:
                results_list.append({
                    'face_index': r.face_index,
                    'label': r.label,
                    'confidence': float(r.confidence or 0),
                    'fake_probability': float(r.fake_probability or 0)
                })

        formatted.append({

            'id':              detection.id,
            'type':            detection.scan_type,
            'label':           detection.label,
            'fake_probability': float(detection.fake_probability or 0),
            'confidence':      float(detection.confidence or 0),
            'faces_detected':  detection.faces_detected or 0,
            'filename':        detection.filename,
            'risk_level':      detection.risk_level,
            'risk_score':      float(detection.risk_score or 0),
            'temporal_consistency': (
                float(detection.temporal_consistency)
                if detection.temporal_consistency is not None
                else None
            ),
            'verdict_reasoning': detection.verdict_reasoning or '',
            'analysis_mode':   detection.analysis_mode or 'standard',
            'has_evidence':    has_ev,
            'evidence_count':  ev_count,
            'results':         results_list,
            'timestamp': (
                detection.created_at.isoformat()
                if detection.created_at
                else ''
            )
        })


    # --------------------------------------------------------
    # Final response
    # --------------------------------------------------------

    payload = {
        'history':       formatted,
        'stats':         stats,
        'total_records': filtered_count,
        'limit':         limit,
        'offset':        offset,
        'timestamp':     format_timestamp()
    }
    if is_default_view:
        _cache_set('history', user_id, payload)
    return jsonify(payload)


# ============================================================
# CLEAR DETECTION HISTORY
# ============================================================

@api_bp.route(
    '/history/clear',
    methods=['POST']
)
def clear_history():
    """
    Delete all detection history belonging
    to the currently logged-in user.

    IMPORTANT:
    DetectionResult child rows are deleted first.
    """

    # --------------------------------------------------------
    # Authentication
    # --------------------------------------------------------

    if not current_user.is_authenticated:

        return jsonify({
            'status':
                'error',

            'error':
                'Unauthorized'
        }), 401


    user_id = current_user.id


    try:

        logger.info(
            f"Clear history requested "
            f"for user_id={user_id}"
        )


        # ----------------------------------------------------
        # Get user's detection IDs
        # ----------------------------------------------------

        detections = (
            Detection.query
            .filter_by(
                user_id=user_id
            )
            .all()
        )


        detection_ids = [
            detection.id
            for detection in detections
        ]


        deleted_results = 0
        evidence_paths = []

        # ----------------------------------------------------
        # Delete child records FIRST to satisfy FK constraints
        # ----------------------------------------------------

        if detection_ids:
            evidence_paths = [
                row[0] for row in
                EvidenceFrame.query.filter(
                    EvidenceFrame.detection_id.in_(detection_ids)
                ).with_entities(EvidenceFrame.filepath).all()
                if row[0]
            ]

            EvidenceFrame.query.filter(
                EvidenceFrame.detection_id.in_(detection_ids)
            ).delete(synchronize_session=False)

            IncidentReport.query.filter(
                IncidentReport.detection_id.in_(detection_ids)
            ).delete(synchronize_session=False)

            deleted_results = (
                DetectionResult.query
                .filter(
                    DetectionResult.detection_id.in_(
                        detection_ids
                    )
                )
                .delete(
                    synchronize_session=False
                )
            )


        # ----------------------------------------------------
        # Delete parent Detection records
        # ----------------------------------------------------

        deleted_detections = (
            Detection.query
            .filter_by(
                user_id=user_id
            )
            .delete(
                synchronize_session=False
            )
        )


        # ----------------------------------------------------
        # Commit & clean orphaned evidence files on disk
        # ----------------------------------------------------

        db.session.commit()
        invalidate_api_cache(user_id)

        evidence_root = os.path.abspath(current_app.config.get('EVIDENCE_FOLDER', ''))
        if evidence_root:
            for ep in evidence_paths:
                try:
                    abs_ep = os.path.abspath(ep)
                    if abs_ep.startswith(evidence_root + os.sep) and os.path.isfile(abs_ep):
                        os.remove(abs_ep)
                except OSError:
                    pass


        logger.info(
            f"History cleared successfully. "
            f"user_id={user_id}, "
            f"detections={deleted_detections}, "
            f"results={deleted_results}"
        )


        return jsonify({

            'status':
                'cleared',

            'deleted_detections':
                deleted_detections,

            'deleted_results':
                deleted_results,

            'timestamp':
                format_timestamp()
        }), 200


    except Exception as e:

        db.session.rollback()


        logger.exception(
            "Failed to clear detection history"
        )


        return jsonify({

            'status':
                'error',

            'error':
                str(e)
        }), 500


# ============================================================
# EXPORT HISTORY CSV
# ============================================================

@api_bp.route(
    '/history/export',
    methods=['GET']
)
@rate_limit(max_requests=10, window_seconds=60)
def export_history():
    """
    Export detection history as CSV.
    """

    user_id = (
        current_user.id
        if current_user.is_authenticated
        else None
    )


    query = Detection.query


    if user_id is not None:

        query = query.filter_by(
            user_id=user_id
        )


    history = (
        query
        .order_by(
            Detection.created_at.desc()
        )
        .limit(5000)
        .all()
    )


    output = io.StringIO()


    writer = csv.writer(
        output
    )


    writer.writerow([
        'ID', 'Type', 'Label', 'Verdict',
        'Fake Probability', 'Confidence',
        'Risk Level', 'Risk Score', 'Temporal Consistency',
        'Faces', 'Filename', 'Analysis Mode', 'Timestamp'
    ])


    for detection in history:

        writer.writerow([
            detection.id,
            detection.scan_type,
            detection.label,
            detection.label,       # verdict = label in new system
            round(float(detection.fake_probability or 0), 4),
            round(float(detection.confidence or 0), 4),
            detection.risk_level or '',
            round(float(detection.risk_score or 0), 4),
            round(float(detection.temporal_consistency or 1.0), 4),
            detection.faces_detected or 0,
            detection.filename or '',
            detection.analysis_mode or 'standard',
            (
                detection.created_at.isoformat()
                if detection.created_at
                else ''
            )
        ])


    response = make_response(
        output.getvalue()
    )


    response.headers[
        'Content-Type'
    ] = 'text/csv'


    response.headers[
        'Content-Disposition'
    ] = (
        'attachment; '
        'filename='
        'deepguard_detection_report.csv'
    )


    return response


# ============================================================
# DASHBOARD STATS
# ============================================================

@api_bp.route(
    '/dashboard/stats',
    methods=['GET']
)
def dashboard_stats():
    """
    Return comprehensive dashboard statistics.
    """

    if not current_user.is_authenticated:

        return jsonify({'error': 'Unauthorized'}), 401


    user_id = current_user.id
    cached = _cache_get('stats', user_id)
    if cached is not None:
        return jsonify(cached)

    from sqlalchemy import case as sa_case

    # Single aggregated query for Detection stats (avoids 4× Supabase RTTs)
    det_agg = (
        Detection.query
        .filter_by(user_id=user_id)
        .with_entities(
            func.count().label('total'),
            func.sum(
                sa_case(
                    (Detection.label.in_(['FAKE', 'DEEPFAKE']), 1),
                    else_=0
                )
            ).label('fakes'),
            func.sum(
                sa_case(
                    (Detection.label == 'SUSPICIOUS', 1),
                    else_=0
                )
            ).label('suspicious'),
            func.sum(
                sa_case(
                    (Detection.label == 'REAL', 1),
                    else_=0
                )
            ).label('reals'),
        )
        .one()
    )

    total_detections      = int(det_agg.total or 0)
    fake_detections       = int(det_agg.fakes or 0)
    suspicious_detections = int(det_agg.suspicious or 0)
    safe_detections       = int(det_agg.reals or 0)

    # Two remaining single queries
    total_videos    = Video.query.filter_by(user_id=user_id).count()
    total_incidents = IncidentReport.query.filter_by(user_id=user_id).count()

    payload = {
        'total_videos':          total_videos,
        'total_detections':      total_detections,
        'fake_detections':       fake_detections,
        'suspicious_detections': suspicious_detections,
        'safe_detections':       safe_detections,
        'total_incidents':       total_incidents,
    }
    _cache_set('stats', user_id, payload)
    return jsonify(payload)


# ============================================================
# ADVANCED VIDEO UPLOAD  (Stage 1)
# ============================================================

@api_bp.route('/upload-video-advanced', methods=['POST'])
@rate_limit(max_requests=5, window_seconds=60)
def upload_video_advanced():
    """
    Advanced video upload analysis using the full Stage 1-8 pipeline.
    Returns richer data: temporal consistency, sliding windows, evidence frames,
    risk assessment, three-tier verdict, and incident report.
    """
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400

    file = request.files['video']

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    allowed_ext = current_app.config.get(
        'ALLOWED_EXTENSIONS', {'mp4', 'avi', 'mov', 'mkv', 'webm'}
    )

    if not allowed_file(file.filename, allowed_ext):
        return jsonify({'error': f'Invalid file type. Allowed: {", ".join(allowed_ext)}'}), 400

    upload_dir = current_app.config.get('UPLOAD_FOLDER', 'uploads')
    os.makedirs(upload_dir, exist_ok=True)

    filename = generate_filename(file.filename)
    filepath = os.path.join(upload_dir, filename)

    file.save(filepath)

    logger.info(f'Advanced upload saved: {filepath}')

    try:
        user_id = current_user.id if current_user.is_authenticated else None

        extractor = get_extractor(current_app.config.get('FACE_CONFIDENCE_THRESHOLD', 0.5))
        detector  = get_detector(current_app.config.get('MODEL_PATH'))

        from models.face_extractor import analyze_video_advanced

        analysis = analyze_video_advanced(
            extractor=extractor,
            video_path=filepath,
            detector=detector,
            sample_rate=current_app.config.get('FRAME_SAMPLE_RATE', 10),
            window_size=current_app.config.get('FRAME_WINDOW_SIZE', 5),
            min_analyzed_frames=current_app.config.get('MIN_ANALYZED_FRAMES', 3),
            uncertainty_low=current_app.config.get('UNCERTAINTY_LOW', 0.024),
            uncertainty_high=current_app.config.get('UNCERTAINTY_HIGH', 0.114),
            evidence_folder=current_app.config.get('EVIDENCE_FOLDER'),
            max_evidence_frames=current_app.config.get('MAX_EVIDENCE_FRAMES', 5),
            verdict_real_max=current_app.config.get('VERDICT_REAL_MAX', 0.10),
            verdict_fake_min=current_app.config.get('VERDICT_FAKE_MIN', 0.40),
            consistency_high=current_app.config.get('VERDICT_CONSISTENCY_HIGH', 0.85),
            consistency_low=current_app.config.get('VERDICT_CONSISTENCY_LOW', 0.50),
        )

        verdict          = analysis.get('verdict', 'UNKNOWN')
        fake_probability = float(analysis.get('overall_fake_probability', 0))
        overall_conf     = float(analysis.get('overall_confidence', 0))

        try:
            if user_id:
                video_record = Video(user_id=user_id, filename=file.filename)
                db.session.add(video_record)
                db.session.commit()

            detection = Detection(
                user_id=user_id,
                scan_type='upload',
                label=verdict,
                fake_probability=fake_probability,
                confidence=overall_conf,
                faces_detected=int(analysis.get('faces_detected', 0)),
                filename=file.filename,
                risk_level=analysis.get('risk_level'),
                risk_score=analysis.get('risk_score'),
                temporal_consistency=analysis.get('temporal_consistency'),
                verdict_reasoning=analysis.get('verdict_reasoning', ''),
                analysis_mode=analysis.get('analysis_mode', 'standard'),
            )
            db.session.add(detection)
            db.session.flush()

            _persist_upload_children(detection, user_id, analysis, file.filename)

            db.session.commit()
            analysis['detection_id'] = detection.id
            invalidate_api_cache(user_id)

        except Exception:
            db.session.rollback()
            logger.exception('Failed to save advanced video detection')

        analysis['filename']  = file.filename
        analysis['timestamp'] = format_timestamp()

        return jsonify(sanitize_for_json(analysis))

    except Exception as e:
        logger.exception('Advanced video analysis failed')
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500

    finally:
        try:
            os.remove(filepath)
        except OSError:
            pass


# ============================================================
# EVIDENCE FRAMES  (Stage 7)
# ============================================================

@api_bp.route('/evidence/<int:detection_id>', methods=['GET'])
def get_evidence(detection_id):
    """
    Return evidence frames for a given detection_id as base64 data URIs.
    """
    frames = (
        EvidenceFrame.query
        .filter_by(detection_id=detection_id)
        .order_by(EvidenceFrame.fake_probability.desc())
        .all()
    )

    result = []
    for f in frames:
        b64 = encode_evidence_frame_base64(f.filepath)
        result.append({
            'id':               f.id,
            'frame_number':     f.frame_number,
            'timestamp_seconds': f.timestamp_seconds,
            'fake_probability': float(f.fake_probability),
            'thumbnail':        b64,
        })

    return jsonify({'detection_id': detection_id, 'evidence_frames': result})


# ============================================================
# INCIDENT REPORTS  (Stage 9)
# ============================================================

@api_bp.route('/reports', methods=['GET'])
def get_reports():
    """
    Return incident reports for the current user with filtering, search, and telemetry stats.
    """
    if not current_user.is_authenticated:
        return jsonify({'error': 'Unauthorized'}), 401

    user_id = current_user.id

    # Query parameters
    report_type = request.args.get('type')
    verdict = request.args.get('verdict')
    risk = request.args.get('risk')
    search = (request.args.get('search') or '').strip()
    limit = request.args.get('limit', 100, type=int)
    offset = request.args.get('offset', 0, type=int)

    if limit is None or limit < 1:
        limit = 100
    limit = min(limit, 500)

    if offset is None or offset < 0:
        offset = 0

    is_default_view = (
        (not report_type or report_type.lower() == 'all')
        and (not verdict or verdict.upper() == 'ALL')
        and (not risk or risk.upper() == 'ALL')
        and not search
        and limit == 100
        and offset == 0
    )
    if is_default_view:
        cached = _cache_get('reports', user_id)
        if cached is not None:
            return jsonify(cached)

    base_query = IncidentReport.query.filter_by(user_id=user_id)

    # Single SQL aggregation for telemetry stats (eliminates full-table fetch + N+1)
    has_ev_subq = sa_exists().where(EvidenceFrame.detection_id == IncidentReport.detection_id)
    agg = (
        base_query
        .with_entities(
            func.count().label('total'),
            func.sum(sa_case((IncidentReport.risk_level.in_(['HIGH', 'CRITICAL']), 1), else_=0)).label('high_critical'),
            func.sum(sa_case((IncidentReport.risk_level == 'MEDIUM', 1), else_=0)).label('medium'),
            func.sum(sa_case((IncidentReport.risk_level == 'LOW', 1), else_=0)).label('low'),
            func.sum(sa_case((IncidentReport.verdict.in_(['DEEPFAKE', 'FAKE']), 1), else_=0)).label('deepfakes'),
            func.sum(sa_case((IncidentReport.verdict == 'SUSPICIOUS', 1), else_=0)).label('suspicious'),
            func.sum(sa_case((IncidentReport.report_type == 'webcam', 1), else_=0)).label('webcam'),
            func.sum(sa_case((IncidentReport.report_type == 'upload', 1), else_=0)).label('upload'),
            func.sum(sa_case((IncidentReport.report_type == 'videocall', 1), else_=0)).label('videocall'),
            func.sum(sa_case((and_(IncidentReport.detection_id.isnot(None), has_ev_subq), 1), else_=0)).label('with_evidence'),
        )
        .one()
    )

    stats = {
        'total':         int(agg.total or 0),
        'high_critical': int(agg.high_critical or 0),
        'medium':        int(agg.medium or 0),
        'low':           int(agg.low or 0),
        'deepfakes':     int(agg.deepfakes or 0),
        'suspicious':    int(agg.suspicious or 0),
        'with_evidence': int(agg.with_evidence or 0),
        'by_channel': {
            'webcam':    int(agg.webcam or 0),
            'upload':    int(agg.upload or 0),
            'videocall': int(agg.videocall or 0),
        }
    }

    # Apply filters to query
    filtered_query = base_query

    if report_type and report_type.lower() != 'all':
        filtered_query = filtered_query.filter(IncidentReport.report_type == report_type.lower())

    if verdict and verdict.upper() != 'ALL':
        v_upper = verdict.upper()
        if v_upper in ('FAKE', 'DEEPFAKE'):
            filtered_query = filtered_query.filter(IncidentReport.verdict.in_(['FAKE', 'DEEPFAKE']))
        else:
            filtered_query = filtered_query.filter(IncidentReport.verdict == v_upper)

    if risk and risk.upper() != 'ALL':
        filtered_query = filtered_query.filter(IncidentReport.risk_level == risk.upper())

    if search:
        search_pattern = f"%{search}%"
        filtered_query = filtered_query.filter(
            (IncidentReport.report_type.ilike(search_pattern)) |
            (IncidentReport.verdict.ilike(search_pattern)) |
            (IncidentReport.risk_level.ilike(search_pattern)) |
            (IncidentReport.summary_json.ilike(search_pattern))
        )

    filtered_count = filtered_query.count()

    incidents = (
        filtered_query
        .options(
            joinedload(IncidentReport.detection).selectinload(Detection.evidence)
        )
        .order_by(IncidentReport.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    formatted = []
    for i in incidents:
        try:
            summary = json.loads(i.summary_json) if i.summary_json else {}
        except Exception:
            summary = {}

        has_ev = False
        ev_count = 0
        if i.detection and i.detection.evidence:
            ev_count = len(i.detection.evidence)
            has_ev = ev_count > 0
        elif summary.get('evidence_frames'):
            ev_count = int(summary.get('evidence_frames', 0))
            has_ev = ev_count > 0

        filename = summary.get('filename') or (i.detection.filename if i.detection else '')
        reasoning = i.detection.verdict_reasoning if (i.detection and i.detection.verdict_reasoning) else ''

        formatted.append({
            'id':                  i.id,
            'incident_ref':        f"INC-2026-{i.id:04d}",
            'report_type':         i.report_type,
            'risk_level':          i.risk_level,
            'verdict':             i.verdict,
            'detection_id':        i.detection_id,
            'timestamp':           i.created_at.isoformat() if i.created_at else '',
            'summary':             summary,
            'filename':            filename,
            'verdict_reasoning':   reasoning,
            'fake_probability':    float(summary.get('fake_probability', 0.0)),
            'risk_score':          float(summary.get('risk_score', 0.0)),
            'temporal_consistency': summary.get('temporal_consistency'),
            'faces_detected':      int(summary.get('faces_detected', 1 if i.detection else 0)),
            'analysis_mode':       summary.get('analysis_mode', 'standard'),
            'has_evidence':        has_ev,
            'evidence_count':      ev_count,
            'person_tracks':       summary.get('person_tracks', []),
            'status':              'CONFIRMED INCIDENT'
        })

    payload = {
        'reports':       formatted,
        'total':         filtered_count,
        'total_records': filtered_count,
        'stats':         stats,
        'limit':         limit,
        'offset':        offset,
        'timestamp':     format_timestamp()
    }
    if is_default_view:
        _cache_set('reports', user_id, payload)
    return jsonify(payload)


@api_bp.route('/reports/<int:report_id>', methods=['GET'])
def get_report(report_id):
    """
    Return full incident report detail.
    Requires authentication — reports contain forensic evidence.
    """
    if not current_user.is_authenticated:
        return jsonify({'error': 'Unauthorized'}), 401
    incident = (
        IncidentReport.query
        .options(
            joinedload(IncidentReport.detection).selectinload(Detection.evidence)
        )
        .filter_by(id=report_id)
        .first_or_404()
    )

    try:
        summary = json.loads(incident.summary_json) if incident.summary_json else {}
    except Exception:
        summary = {}

    has_ev = False
    evidence_frames = []
    reasoning = ''
    filename = summary.get('filename')

    if incident.detection:
        if not filename and incident.detection.filename:
            filename = incident.detection.filename
        if incident.detection.verdict_reasoning:
            reasoning = incident.detection.verdict_reasoning
        if incident.detection.evidence:
            has_ev = len(incident.detection.evidence) > 0
            evidence_frames = [
                {
                    'id': ef.id,
                    'frame_number': ef.frame_number,
                    'timestamp_seconds': ef.timestamp_seconds,
                    'fake_probability': float(ef.fake_probability)
                }
                for ef in incident.detection.evidence
            ]

    return jsonify({
        'id':                incident.id,
        'incident_ref':      f"INC-2026-{incident.id:04d}",
        'report_type':       incident.report_type,
        'risk_level':        incident.risk_level,
        'verdict':           incident.verdict,
        'detection_id':      incident.detection_id,
        'timestamp':         incident.created_at.isoformat() if incident.created_at else '',
        'summary':           summary,
        'filename':          filename or '',
        'verdict_reasoning': reasoning,
        'has_evidence':      has_ev,
        'evidence_frames':   evidence_frames,
        'status':            'CONFIRMED INCIDENT'
    })


# ============================================================
# CALL HISTORY  (Stage 11)
# ============================================================

@api_bp.route('/calls/start', methods=['POST'])
def call_start():
    """
    Record the start of a video call session.
    Returns call_id for tracking.
    """
    data = request.get_json(silent=True) or {}
    room_name = data.get('room_code', data.get('room_name', 'unknown'))

    user_id = current_user.id if current_user.is_authenticated else None

    try:
        call = CallHistory(
            host_id=user_id,
            room_name=room_name,
            participant_count=1,
            alert_count=0,
        )
        db.session.add(call)
        db.session.commit()
        invalidate_api_cache(user_id)

        return jsonify({'status': 'started', 'call_id': call.id, 'room_name': room_name})

    except Exception as e:
        db.session.rollback()
        logger.exception('Failed to start call record')
        return jsonify({'error': str(e)}), 500


@api_bp.route('/calls/end', methods=['POST'])
def call_end():
    """
    Record the end of a video call session.
    """
    from datetime import datetime

    data    = request.get_json(silent=True) or {}
    call_id = data.get('call_id')

    if not call_id:
        return jsonify({'error': 'call_id required'}), 400

    try:
        call = db.session.get(CallHistory, call_id)

        if call is None:
            return jsonify({'error': 'call not found'}), 404

        if current_user.is_authenticated and call.host_id and call.host_id != current_user.id:
            return jsonify({'error': 'Forbidden'}), 403

        call.end_time          = datetime.utcnow()
        call.participant_count = data.get('participant_count', call.participant_count)
        call.alert_count       = data.get('alert_count', call.alert_count)
        call.max_risk_level    = data.get('max_risk_level', call.max_risk_level)

        db.session.commit()
        invalidate_api_cache(call.host_id)

        return jsonify({'status': 'ended', 'call_id': call_id})

    except Exception as e:
        db.session.rollback()
        logger.exception('Failed to end call record')
        return jsonify({'error': str(e)}), 500


@api_bp.route('/calls', methods=['GET'])
def get_calls():
    """
    Return call history for the current user.
    """
    if not current_user.is_authenticated:
        return jsonify({'error': 'Unauthorized'}), 401

    user_id = current_user.id
    limit   = min(int(request.args.get('limit', 50)), 200)

    if limit == 50:
        cached = _cache_get('calls', user_id)
        if cached is not None:
            return jsonify(cached)

    calls = (
        CallHistory.query
        .filter_by(host_id=user_id)
        .order_by(CallHistory.start_time.desc())
        .limit(limit)
        .all()
    )

    payload = {
        'calls': [
            {
                'id':               c.id,
                'room_name':        c.room_name,
                'start_time':       c.start_time.isoformat() if c.start_time else '',
                'end_time':         c.end_time.isoformat()   if c.end_time   else None,
                'participant_count': c.participant_count,
                'alert_count':      c.alert_count,
                'max_risk_level':   c.max_risk_level,
                'duration_seconds': (
                    int((c.end_time - c.start_time).total_seconds())
                    if c.end_time and c.start_time else None
                )
            }
            for c in calls
        ],
        'total': len(calls)
    }
    if limit == 50:
        _cache_set('calls', user_id, payload)
    return jsonify(payload)