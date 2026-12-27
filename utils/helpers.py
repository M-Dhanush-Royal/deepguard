"""
DeepGuard — Utility Functions
"""

import base64
import uuid
import os
import cv2
import numpy as np
from datetime import datetime


def sanitize_for_json(obj):
    """
    Recursively convert numpy types to native Python types
    so they can be serialized by Flask's jsonify.
    """
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [sanitize_for_json(item) for item in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def decode_base64_image(base64_string):
    """
    Decode a base64-encoded image string to a numpy array.

    Args:
        base64_string: base64 string (may include data URI prefix)

    Returns:
        numpy array (H, W, 3) BGR image, or None on failure
    """
    try:
        # Remove data URI prefix if present
        if ',' in base64_string:
            base64_string = base64_string.split(',', 1)[1]

        img_bytes = base64.b64decode(base64_string)
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        return image
    except Exception:
        return None


def generate_filename(original_name, extension=None):
    """Generate a unique filename preserving the original extension."""
    if extension is None:
        extension = os.path.splitext(original_name)[1]
    unique_id = uuid.uuid4().hex[:8]
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return f"{timestamp}_{unique_id}{extension}"


def allowed_file(filename, allowed_extensions):
    """Check if a filename has an allowed extension."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in allowed_extensions


def format_timestamp():
    """Return current timestamp as formatted string."""
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def calculate_stats(history):
    """
    Calculate aggregate statistics from detection history.

    Args:
        history: list of detection result dicts

    Returns:
        dict with total_scans, threats, real, avg_confidence
    """
    if not history:
        return {
            'total_scans': 0,
            'threats_detected': 0,
            'real_detected': 0,
            'avg_confidence': 0.0
        }

    total = len(history)
    threats = sum(1 for h in history if h.get('label') == 'FAKE')
    real = sum(1 for h in history if h.get('label') == 'REAL')
    confidences = [h.get('confidence', 0) for h in history]
    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

    return {
        'total_scans': total,
        'threats_detected': threats,
        'real_detected': real,
        'avg_confidence': round(avg_conf, 4)
    }


# ============================================================
# STAGE 7 — EVIDENCE FRAME HELPERS
# ============================================================

def encode_evidence_frame_base64(filepath: str) -> str | None:
    """
    Read an evidence frame JPEG from disk and return as a
    base64-encoded data URI suitable for embedding in JSON/HTML.

    Args:
        filepath: absolute path to the evidence JPEG

    Returns:
        data URI string, or None if the file cannot be read
    """
    try:
        with open(filepath, 'rb') as f:
            raw = f.read()
        encoded = base64.b64encode(raw).decode('utf-8')
        return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        return None


def save_annotated_evidence_frame(
    frame,
    bbox: list,
    fake_probability: float,
    output_path: str,
    quality: int = 70
) -> bool:
    """
    Draw bounding box + probability overlay on a BGR frame and save to disk.

    This is pure OpenCV drawing — no model inference happens here.

    Args:
        frame:            numpy BGR image
        bbox:             [x, y, w, h]
        fake_probability: float [0, 1]
        output_path:      full path to save the JPEG
        quality:          JPEG quality (default 70 to reduce size)

    Returns:
        True on success, False on failure
    """
    try:
        annotated = frame.copy()

        if bbox and len(bbox) == 4:
            x, y, w, h = [int(v) for v in bbox]

            # Colour: red for fake, orange for suspicious, green for real
            if fake_probability >= 0.40:
                colour = (0, 0, 220)       # red (BGR)
            elif fake_probability >= 0.10:
                colour = (0, 140, 255)     # orange
            else:
                colour = (0, 200, 80)      # green

            cv2.rectangle(annotated, (x, y), (x + w, y + h), colour, 2)

            label_text = f"FAKE {fake_probability:.2%}"
            cv2.putText(
                annotated,
                label_text,
                (x, max(y - 8, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                colour,
                2,
                cv2.LINE_AA
            )

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, annotated, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return True

    except Exception:
        return False


# ============================================================
# STAGE 9 — INCIDENT REPORT HELPERS
# ============================================================

def generate_incident_summary(
    scan_type: str,
    verdict: str,
    risk_level: str,
    risk_score: float,
    fake_probability: float,
    temporal_consistency: float,
    faces_detected: int,
    analysis_mode: str,
    evidence_frame_count: int,
    person_tracks: list = None,
    temporal_metrics: dict = None,
    filename: str = None,
    timestamp: str = None,
) -> dict:
    """
    Build the structured incident report JSON stored in IncidentReport.summary_json.

    Args:
        scan_type:            'webcam' | 'upload' | 'videocall'
        verdict:              'REAL' | 'SUSPICIOUS' | 'DEEPFAKE'
        risk_level:           'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL'
        risk_score:           float [0, 1]
        fake_probability:     overall mean fake probability
        temporal_consistency: consistency score [0, 1]
        faces_detected:       number of faces in analysis
        analysis_mode:        'standard' | 'enhanced'
        evidence_frame_count: number of evidence frames captured
        person_tracks:        list of per-person tracking dicts
        temporal_metrics:     dict from TemporalAnalyzer.to_dict()
        filename:             original video filename (for upload scans)
        timestamp:            ISO timestamp string

    Returns:
        dict (to be serialised as JSON)
    """
    return {
        'report_version':      '1.0',
        'timestamp':           timestamp or datetime.now().isoformat(),
        'scan_type':           scan_type,
        'filename':            filename,
        'verdict':             verdict,
        'risk_level':          risk_level,
        'risk_score':          round(float(risk_score), 4),
        'fake_probability':    round(float(fake_probability), 4),
        'temporal_consistency': round(float(temporal_consistency), 4),
        'faces_detected':      faces_detected,
        'analysis_mode':       analysis_mode,
        'evidence_frames':     evidence_frame_count,
        'person_tracks':       person_tracks or [],
        'temporal_metrics':    temporal_metrics or {},
        'model_info': {
            'architecture':  'EfficientNetB0+Attention',
            'threshold':     0.080,
            'convention':    'REAL_PROBABILITY',
            'model_version': 'advanced_attention_best',
        },
    }

