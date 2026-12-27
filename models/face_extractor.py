"""
DeepGuard — Face Extraction Pipeline

Handles:
  - Face detection in single frames (OpenCV DNN)
  - Frame extraction from video files
  - Face cropping and preprocessing
  - Basic video-level deepfake analysis (analyze_video)
  - Advanced video-level analysis with:
      · Sliding-window temporal consistency (Stage 1)
      · Sorted multi-face metadata (Stage 2)
      · Uncertainty-adaptive extra sampling (Stage 5)
      · Evidence frame capture (Stage 7)
      · Verdict engine + risk assessment (Stages 6, 8)
"""

import cv2
import numpy as np
import os
import json
import uuid
import logging

logger = logging.getLogger(__name__)



class FaceExtractor:
    """
    Detects and extracts faces from images and video frames
    using OpenCV's DNN face detector (Caffe model) with a
    Haar Cascade fallback.
    """

    def __init__(self, confidence_threshold=0.5, min_face_size=(30, 30)):
        self.confidence_threshold = confidence_threshold
        self.min_face_size = min_face_size
        self.detector = None
        self.use_haar = False

        self._init_detector()

    # ============================================================
    # FACE DETECTOR INITIALIZATION
    # ============================================================

    def _init_detector(self):
        """
        Initialize face detector.

        Try OpenCV DNN first.
        Fall back to Haar Cascade if DNN files are unavailable.
        """

        try:
            prototxt = os.path.join(
                cv2.data.haarcascades,
                "..",
                "deploy.prototxt"
            )

            caffemodel = os.path.join(
                cv2.data.haarcascades,
                "..",
                "res10_300x300_ssd_iter_140000.caffemodel"
            )

            if os.path.exists(prototxt) and os.path.exists(caffemodel):

                self.detector = cv2.dnn.readNetFromCaffe(
                    prototxt,
                    caffemodel
                )

                self.use_haar = False

                logger.info(
                    "Using OpenCV DNN face detector"
                )

                return

        except Exception as e:

            logger.debug(
                f"DNN detector not available: {e}"
            )

        # --------------------------------------------------------
        # Haar Cascade fallback
        # --------------------------------------------------------

        haar_path = (
            cv2.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )

        self.detector = cv2.CascadeClassifier(
            haar_path
        )

        self.use_haar = True

        logger.info(
            "Using Haar Cascade face detector (fallback)"
        )

    # ============================================================
    # FACE DETECTION
    # ============================================================

    def detect_faces(self, frame):
        """
        Detect faces in a single frame.

        Args:
            frame:
                numpy array (H, W, 3) BGR image

        Returns:
            list of (x, y, w, h) bounding boxes
        """

        if frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]

        if self.use_haar:
            return self._detect_haar(frame)

        return self._detect_dnn(
            frame,
            w,
            h
        )

    # ============================================================
    # OPENCV DNN FACE DETECTION
    # ============================================================

    def _detect_dnn(self, frame, w, h):
        """
        Detect faces using OpenCV DNN.
        """

        blob = cv2.dnn.blobFromImage(
            cv2.resize(
                frame,
                (300, 300)
            ),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0)
        )

        self.detector.setInput(blob)

        detections = self.detector.forward()

        boxes = []

        for i in range(
            detections.shape[2]
        ):

            confidence = float(
                detections[0, 0, i, 2]
            )

            if confidence <= self.confidence_threshold:
                continue

            box = (
                detections[0, 0, i, 3:7]
                *
                np.array(
                    [w, h, w, h]
                )
            )

            x1, y1, x2, y2 = [
                int(v)
                for v in box
            ]

            # Clamp coordinates
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))

            x2 = max(0, min(x2, w))
            y2 = max(0, min(y2, h))

            bw = x2 - x1
            bh = y2 - y1

            if (
                bw >= self.min_face_size[0]
                and
                bh >= self.min_face_size[1]
            ):

                boxes.append(
                    (
                        x1,
                        y1,
                        bw,
                        bh
                    )
                )

        return boxes

    # ============================================================
    # HAAR FACE DETECTION
    # ============================================================

    def _detect_haar(self, frame):
        """
        Detect faces using Haar Cascade.
        """

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=self.min_face_size
        )

        return [
            (
                int(x),
                int(y),
                int(w),
                int(h)
            )
            for (
                x,
                y,
                w,
                h
            ) in faces
        ]

    # ============================================================
    # FACE EXTRACTION
    # ============================================================

    def extract_faces(
        self,
        frame,
        padding=0.2
    ):
        """
        Detect and crop face regions from a frame.

        Args:
            frame:
                numpy array (H, W, 3) BGR image

            padding:
                fractional padding around detected face

        Returns:
            tuple:
                faces
                boxes
        """

        if frame is None or frame.size == 0:
            return [], []

        boxes = self.detect_faces(frame)

        faces = []

        frame_height, frame_width = frame.shape[:2]

        for (
            x,
            y,
            w,
            h
        ) in boxes:

            # ----------------------------------------------------
            # Add padding around face
            # ----------------------------------------------------

            pad_w = int(
                w * padding
            )

            pad_h = int(
                h * padding
            )

            x1 = max(
                0,
                x - pad_w
            )

            y1 = max(
                0,
                y - pad_h
            )

            x2 = min(
                frame_width,
                x + w + pad_w
            )

            y2 = min(
                frame_height,
                y + h + pad_h
            )

            face_crop = frame[
                y1:y2,
                x1:x2
            ]

            if (
                face_crop is not None
                and
                face_crop.size > 0
            ):

                faces.append(
                    face_crop
                )

        return faces, boxes

    # ============================================================
    # MULTI-FACE EXTRACTION — SORTED BY AREA  (Stage 2)
    # ============================================================

    def extract_faces_sorted(
        self,
        frame,
        padding=0.2
    ):
        """
        Detect, crop, and sort face regions by bounding-box area
        (largest first). Returns metadata alongside each crop.

        Args:
            frame:   numpy array (H, W, 3) BGR image
            padding: fractional padding around detected face

        Returns:
            tuple:
                faces   — list of BGR crops
                boxes   — list of (x, y, w, h)
                metadata — list of dicts with face_id, area, position_score
        """
        if frame is None or frame.size == 0:
            return [], [], []

        boxes = self.detect_faces(frame)

        if not boxes:
            return [], [], []

        frame_h, frame_w = frame.shape[:2]
        frame_area = max(frame_h * frame_w, 1)

        face_data = []

        for (x, y, w, h) in boxes:
            area = w * h
            # Crude position score: centred faces score higher
            cx = x + w / 2
            cy = y + h / 2
            dist_from_centre = (
                ((cx - frame_w / 2) / frame_w) ** 2 +
                ((cy - frame_h / 2) / frame_h) ** 2
            ) ** 0.5
            position_score = round(max(0.0, 1.0 - dist_from_centre), 4)

            # Padded crop
            pad_w = int(w * padding)
            pad_h = int(h * padding)
            x1 = max(0, x - pad_w)
            y1 = max(0, y - pad_h)
            x2 = min(frame_w, x + w + pad_w)
            y2 = min(frame_h, y + h + pad_h)
            crop = frame[y1:y2, x1:x2]

            if crop is None or crop.size == 0:
                continue

            face_data.append({
                'crop':           crop,
                'bbox':           (x, y, w, h),
                'area':           area,
                'position_score': position_score,
            })

        # Sort largest face first (primary face = index 0)
        face_data.sort(key=lambda d: d['area'], reverse=True)

        faces    = [d['crop'] for d in face_data]
        boxes_out = [d['bbox'] for d in face_data]
        metadata = [
            {
                'face_id':        i,
                'area':           d['area'],
                'position_score': d['position_score'],
            }
            for i, d in enumerate(face_data)
        ]

        return faces, boxes_out, metadata

    # ============================================================

    def extract_frames_from_video(
        self,
        video_path,
        sample_rate=10
    ):
        """
        Extract frames from a video file.

        Args:
            video_path:
                path to video file

            sample_rate:
                extract every Nth frame (adaptive: reduced automatically
                for short videos so at least 5 frames are sampled)

        Returns:
            list of
            (frame_number, frame_image)
            tuples
        """

        if not os.path.exists(video_path):
            logger.error(f"Video file not found: {video_path}")
            return []

        # ----------------------------------------------------------
        # Step 1: Read video metadata before decoding any frames
        # ----------------------------------------------------------
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            logger.error(f"Could not open video: {video_path}")
            return []

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        # Clamp FPS to a sane range to guard against corrupt metadata
        if fps <= 0 or fps > 1000:
            fps = 25.0
            logger.warning(
                f"Video reported invalid FPS — defaulting to {fps:.1f}"
            )

        duration_s = total_frames / fps if fps > 0 else 0.0

        logger.debug(
            f"[upload] Video metadata | file={os.path.basename(video_path)}"
            f" | total_frames={total_frames} | fps={fps:.2f}"
            f" | duration={duration_s:.2f}s | requested_sample_rate={sample_rate}"
        )

        # ----------------------------------------------------------
        # Step 2: Adaptive sample-rate
        #
        # Target at least MIN_SAMPLE_FRAMES sampled frames.
        # If the current sample_rate would yield fewer, reduce it
        # proportionally (floor of total_frames / MIN_SAMPLE_FRAMES).
        # Minimum effective sample_rate is always 1 (every frame).
        # ----------------------------------------------------------
        MIN_SAMPLE_FRAMES = 5
        TARGET_SAMPLE_FRAMES = 10

        effective_sample_rate = sample_rate

        if total_frames > 0:
            projected = max(1, total_frames // max(1, sample_rate))
            if projected < MIN_SAMPLE_FRAMES:
                # Compute rate needed to hit TARGET_SAMPLE_FRAMES
                adaptive_rate = max(1, total_frames // TARGET_SAMPLE_FRAMES)
                effective_sample_rate = min(sample_rate, adaptive_rate)
                logger.info(
                    f"[upload] Short video detected — adapting sample rate:"
                    f" {sample_rate} → {effective_sample_rate}"
                    f" (projected samples: {projected} → ~{total_frames // max(1, effective_sample_rate)})"
                )

        logger.info(
            f"[upload] Starting frame extraction | total_frames={total_frames}"
            f" | fps={fps:.2f} | effective_sample_rate={effective_sample_rate}"
        )

        # ----------------------------------------------------------
        # Step 3: Decode and sample frames
        # ----------------------------------------------------------
        frames = []
        frame_count = 0
        read_errors = 0

        while True:
            ret, frame = cap.read()

            if not ret:
                if frame_count < total_frames and read_errors == 0:
                    logger.warning(
                        f"[upload] cap.read() returned False at frame {frame_count}"
                        f" (expected {total_frames} total frames)"
                    )
                break

            if frame is None or frame.size == 0:
                read_errors += 1
                logger.debug(f"[upload] Skipped corrupt/empty frame at index {frame_count}")
                frame_count += 1
                continue

            if effective_sample_rate > 0 and frame_count % effective_sample_rate == 0:
                frames.append((frame_count, frame))

            frame_count += 1

        cap.release()

        logger.info(
            f"[upload] Frame extraction complete"
            f" | sampled={len(frames)} frames"
            f" | read_errors={read_errors}"
            f" | effective_sample_rate=1/{effective_sample_rate}"
        )

        return frames

    # ============================================================
    # VIDEO ANALYSIS
    # ============================================================

    def analyze_video(
        self,
        video_path,
        detector,
        sample_rate=10
    ):
        """
        Full deepfake analysis pipeline.

        Pipeline:

            Video
              ↓
            Frame extraction
              ↓
            Face detection
              ↓
            Face cropping
              ↓
            Deepfake model
              ↓
            Per-face predictions
              ↓
            Probability aggregation
              ↓
            Final verdict

        Args:
            video_path:
                path to video file

            detector:
                DeepfakeDetector instance

            sample_rate:
                analyze every Nth frame

        Returns:
            dictionary containing complete
            video analysis results
        """

        # --------------------------------------------------------
        # 1. Extract video frames
        # --------------------------------------------------------

        frames = self.extract_frames_from_video(
            video_path,
            sample_rate
        )

        if not frames:

            return {
                "status": "error",
                "message": (
                    "Could not extract frames "
                    "from video"
                ),
                "total_frames": 0,
                "analyzed_frames": 0,
                "faces_detected": 0,
                "fake_detections": 0,
                "real_detections": 0,
                "overall_fake_probability": 0.0,
                "overall_real_probability": 0.0,
                "overall_confidence": 0.0,
                "verdict": "UNKNOWN",
                "results": []
            }

        # --------------------------------------------------------
        # Storage
        # --------------------------------------------------------

        results = []

        fake_count = 0

        real_count = 0

        fake_probabilities = []

        real_probabilities = []

        confidence_values = []

        # --------------------------------------------------------
        # 2. Analyze every sampled frame
        # --------------------------------------------------------

        for (
            frame_num,
            frame
        ) in frames:

            faces, boxes = self.extract_faces(
                frame
            )

            if not faces:
                continue

            # ----------------------------------------------------
            # Analyze every detected face
            # ----------------------------------------------------

            for i, face in enumerate(faces):

                try:

                    prediction = detector.predict(
                        face
                    )

                except Exception as e:

                    logger.exception(
                        "Deepfake prediction failed "
                        f"at frame {frame_num}, "
                        f"face {i}: {e}"
                    )

                    continue

                if not isinstance(
                    prediction,
                    dict
                ):

                    logger.warning(
                        "Detector returned invalid "
                        "prediction"
                    )

                    continue

                # ------------------------------------------------
                # Add video metadata
                # ------------------------------------------------

                prediction["frame_number"] = (
                    frame_num
                )

                prediction["face_index"] = i

                prediction["bbox"] = (
                    list(boxes[i])
                    if i < len(boxes)
                    else []
                )

                # ------------------------------------------------
                # Normalize probability fields
                # ------------------------------------------------

                fake_probability = float(
                    prediction.get(
                        "fake_probability",
                        0.0
                    )
                    or 0.0
                )

                real_probability = float(
                    prediction.get(
                        "real_probability",
                        0.0
                    )
                    or 0.0
                )

                confidence = float(
                    prediction.get(
                        "confidence",
                        0.0
                    )
                    or 0.0
                )

                # Keep probabilities in valid range
                fake_probability = max(
                    0.0,
                    min(
                        1.0,
                        fake_probability
                    )
                )

                real_probability = max(
                    0.0,
                    min(
                        1.0,
                        real_probability
                    )
                )

                confidence = max(
                    0.0,
                    min(
                        1.0,
                        confidence
                    )
                )

                # Put normalized values back
                prediction[
                    "fake_probability"
                ] = round(
                    fake_probability,
                    6
                )

                prediction[
                    "real_probability"
                ] = round(
                    real_probability,
                    6
                )

                prediction[
                    "confidence"
                ] = round(
                    confidence,
                    6
                )

                # ------------------------------------------------
                # Store prediction
                # ------------------------------------------------

                results.append(
                    prediction
                )

                # ------------------------------------------------
                # Store probability values
                # ------------------------------------------------

                fake_probabilities.append(
                    fake_probability
                )

                real_probabilities.append(
                    real_probability
                )

                confidence_values.append(
                    confidence
                )

                # ------------------------------------------------
                # Count labels
                # ------------------------------------------------

                label = str(
                    prediction.get(
                        "label",
                        "UNKNOWN"
                    )
                ).upper()

                if label == "FAKE":

                    fake_count += 1

                elif label == "REAL":

                    real_count += 1

        # --------------------------------------------------------
        # 3. No successful predictions
        # --------------------------------------------------------

        if not results:

            return {
                "status": "error",
                "message": (
                    "No faces could be analyzed "
                    "in the video"
                ),
                "total_frames": len(frames),
                "analyzed_frames": 0,
                "faces_detected": 0,
                "fake_detections": 0,
                "real_detections": 0,
                "overall_fake_probability": 0.0,
                "overall_real_probability": 0.0,
                "overall_confidence": 0.0,
                "verdict": "UNKNOWN",
                "results": []
            }

        # --------------------------------------------------------
        # 4. Number of analyzed faces
        # --------------------------------------------------------

        total_faces = len(results)

        # --------------------------------------------------------
        # 5. IMPORTANT:
        #
        # Do NOT calculate:
        #
        # fake_count / total_faces
        #
        # That only measures the percentage of faces whose
        # final label was FAKE.
        #
        # Instead, aggregate the actual probabilities produced
        # by the deepfake model.
        # --------------------------------------------------------

        if fake_probabilities:

            overall_fake_probability = (
                sum(fake_probabilities)
                /
                len(fake_probabilities)
            )

        else:

            overall_fake_probability = 0.0

        if real_probabilities:

            overall_real_probability = (
                sum(real_probabilities)
                /
                len(real_probabilities)
            )

        else:

            overall_real_probability = 0.0

        if confidence_values:

            overall_confidence = (
                sum(confidence_values)
                /
                len(confidence_values)
            )

        else:

            overall_confidence = 0.0

        # --------------------------------------------------------
        # 6. Clamp values
        # --------------------------------------------------------

        overall_fake_probability = max(
            0.0,
            min(
                1.0,
                overall_fake_probability
            )
        )

        overall_real_probability = max(
            0.0,
            min(
                1.0,
                overall_real_probability
            )
        )

        overall_confidence = max(
            0.0,
            min(
                1.0,
                overall_confidence
            )
        )

        # --------------------------------------------------------
        # 7. Final video verdict
        # --------------------------------------------------------
        #
        # Keep your existing thresholds:
        #
        # >= 50%  → FAKE
        # >= 30%  → SUSPICIOUS
        # <  30%  → REAL
        #
        # We are NOT changing the model threshold here.
        # --------------------------------------------------------

        if overall_fake_probability >= 0.50:

            verdict = "FAKE"

        elif overall_fake_probability >= 0.30:

            verdict = "SUSPICIOUS"

        else:

            verdict = "REAL"

        # --------------------------------------------------------
        # 8. Final result
        # --------------------------------------------------------

        analysis = {
            "status": "success",

            "total_frames": len(frames),

            "analyzed_frames": len(
                set(
                    result["frame_number"]
                    for result in results
                )
            ),

            "faces_detected": total_faces,

            "fake_detections": fake_count,

            "real_detections": real_count,

            "overall_fake_probability": round(
                overall_fake_probability,
                4
            ),

            "overall_real_probability": round(
                overall_real_probability,
                4
            ),

            "overall_confidence": round(
                overall_confidence,
                4
            ),

            "verdict": verdict,

            # Limit detailed results
            "results": results[:50]
        }

        # --------------------------------------------------------
        # Logging
        # --------------------------------------------------------

        logger.info(
            "Video analysis completed | "
            f"frames={analysis['total_frames']} | "
            f"analyzed_frames={analysis['analyzed_frames']} | "
            f"faces={analysis['faces_detected']} | "
            f"fake={analysis['fake_detections']} | "
            f"real={analysis['real_detections']} | "
            f"fake_probability="
            f"{analysis['overall_fake_probability']:.4f} | "
            f"real_probability="
            f"{analysis['overall_real_probability']:.4f} | "
            f"confidence="
            f"{analysis['overall_confidence']:.4f} | "
            f"verdict={analysis['verdict']}"
        )

        return analysis


# ================================================================
# SINGLETON INSTANCE
# ================================================================

_extractor_instance = None


def get_extractor(
    confidence_threshold=0.5,
    min_face_size=(30, 30)
):
    """
    Get or create the singleton FaceExtractor instance.
    """

    global _extractor_instance

    if _extractor_instance is None:

        _extractor_instance = FaceExtractor(
            confidence_threshold,
            min_face_size
        )

    return _extractor_instance


# ================================================================
# ADVANCED VIDEO ANALYSIS  (Stages 1, 5, 7)
# ================================================================

def _is_uncertain(
    fake_probability: float,
    low: float = 0.024,
    high: float = 0.114
) -> bool:
    """Return True if fake_probability is in the uncertain zone."""
    return low <= fake_probability <= high


def analyze_uncertain_face(
    face_crop,
    detector,
    original_prediction: dict,
    n_perturb: int = 3
) -> dict:
    """
    Stage 5 — Re-analyse an uncertain face with spatial perturbations.

    Produces (n_perturb + 1) predictions, weighted:
        original prediction weight = 0.5
        each perturbation weight   = 0.5 / n_perturb

    IMPORTANT: detector.predict() is called unchanged. No model
    threshold or preprocessing is modified here.

    Args:
        face_crop:           BGR numpy array of the face
        detector:            DeepfakeDetector singleton
        original_prediction: dict from detector.predict()
        n_perturb:           number of additional perturbations

    Returns:
        Updated prediction dict with analysis_mode='enhanced'
    """
    if face_crop is None or face_crop.size == 0:
        return {**original_prediction, 'analysis_mode': 'standard'}

    h, w = face_crop.shape[:2]
    orig_fake  = float(original_prediction.get('fake_probability', 0.0))
    orig_real  = float(original_prediction.get('real_probability', 0.0))
    orig_w     = 0.5

    weighted_fake = orig_fake * orig_w
    weighted_real = orig_real * orig_w

    # Preserve YuNet 0.15 framing using horizontal flip + subtle center jitter (<=5% total)
    shifts = [0.015, 0.025]
    perturb_crops = [cv2.flip(face_crop, 1)]
    for shift in shifts:
        dw = int(w * shift)
        dh = int(h * shift)
        cropped = face_crop[dh:h - dh, dw:w - dw] if dh > 0 and dw > 0 else face_crop
        perturb_crops.append(cropped if cropped.size > 0 else face_crop)
    perturb_crops = perturb_crops[:max(0, int(n_perturb))]

    if perturb_crops:
        sub_w = 0.5 / len(perturb_crops)
        preds = []
        if hasattr(detector, 'predict_batch'):
            try:
                preds = detector.predict_batch(perturb_crops)
            except Exception:
                preds = []
        if not preds:
            for c in perturb_crops:
                try:
                    preds.append(detector.predict(c))
                except Exception:
                    pass
        for pred in preds:
            weighted_fake += float(pred.get('fake_probability', 0.0)) * sub_w
            weighted_real += float(pred.get('real_probability', 0.0)) * sub_w

    # Normalise
    total = weighted_fake + weighted_real
    if total > 0:
        weighted_fake /= total
        weighted_real /= total

    # Rebuild result using the enhanced probabilities
    threshold = float(original_prediction.get('threshold', 0.080))
    real_probability = float(np.clip(weighted_real, 0.0, 1.0))
    fake_prob_val    = float(np.clip(weighted_fake, 0.0, 1.0))
    label = 'REAL' if real_probability >= threshold else 'FAKE'
    confidence = real_probability if label == 'REAL' else fake_prob_val

    return {
        **original_prediction,
        'real_probability':  round(real_probability, 4),
        'fake_probability':  round(fake_prob_val, 4),
        'confidence':        round(confidence, 4),
        'label':             label,
        'analysis_mode':     'enhanced',
    }


def analyze_video_advanced(
    extractor,
    video_path: str,
    detector,
    sample_rate: int = 10,
    window_size: int = 5,
    min_analyzed_frames: int = 3,
    uncertainty_low: float = 0.024,
    uncertainty_high: float = 0.114,
    evidence_folder: str = None,
    max_evidence_frames: int = 5,
    verdict_real_max: float = 0.10,
    verdict_fake_min: float = 0.40,
    consistency_high: float = 0.85,
    consistency_low: float = 0.50,
    risk_weights: dict = None,
    risk_thresholds: dict = None,
) -> dict:
    """
    Advanced video-level deepfake analysis pipeline.

    Extends the basic analyze_video() with:
      Stage 1 — sliding-window temporal analysis
      Stage 2 — sorted multi-face detection
      Stage 5 — uncertainty-adaptive extra sampling
      Stage 6 — three-tier verdict engine
      Stage 7 — evidence frame capture
      Stage 8 — risk assessment

    IMPORTANT:
    - detector.predict() is called UNCHANGED.
    - The model threshold 0.080 is NEVER modified here.
    - No model inference code is in this function.

    Returns:
        dict with full analysis results including advanced fields.
    """
    from models.temporal_analyzer import TemporalAnalyzer
    from models.verdict_engine    import VerdictEngine
    from models.risk_assessor     import RiskAssessor
    from utils.helpers import save_annotated_evidence_frame

    # --------------------------------------------------------
    # 1. Extract frames
    # --------------------------------------------------------
    frames = extractor.extract_frames_from_video(video_path, sample_rate)

    _empty = {
        'status': 'error',
        'message': 'Could not extract frames from video',
        'total_frames': 0, 'analyzed_frames': 0, 'faces_detected': 0,
        'fake_detections': 0, 'real_detections': 0,
        'overall_fake_probability': 0.0, 'overall_real_probability': 0.0,
        'overall_confidence': 0.0, 'verdict': 'UNKNOWN',
        'risk_level': 'LOW', 'risk_score': 0.0,
        'temporal_consistency': 1.0, 'analysis_mode': 'standard',
        'results': [], 'evidence_frames': [], 'per_window_verdicts': [],
    }

    if not frames:
        return _empty

    # --------------------------------------------------------
    # Setup
    # --------------------------------------------------------
    try:
        fps = cv2.VideoCapture(video_path).get(cv2.CAP_PROP_FPS)
    except Exception:
        fps = 25.0

    temporal = TemporalAnalyzer(window_size=max(window_size, 2))

    verdict_engine = VerdictEngine(
        real_max=verdict_real_max,
        fake_min=verdict_fake_min,
        consistency_high=consistency_high,
        consistency_low=consistency_low,
    )

    rw = risk_weights or {}
    rt = risk_thresholds or {}
    risk_assessor = RiskAssessor(
        w_fake=rw.get('fake', 0.50),
        w_temporal=rw.get('temporal', 0.25),
        w_uncertainty=rw.get('uncertainty', 0.15),
        w_multiface=rw.get('multiface', 0.10),
        low_threshold=rt.get('low', 0.20),
        medium_threshold=rt.get('medium', 0.45),
        high_threshold=rt.get('high', 0.70),
    )

    results            = []
    fake_probs         = []
    real_probs         = []
    confidence_values  = []
    fake_count         = 0
    real_count         = 0
    uncertainty_count  = 0
    enhanced_count     = 0

    # For evidence capture: track (fake_prob, frame_img, bbox)
    evidence_candidates = []

    # Sliding window tracking
    window_buffer        = []   # list of fake_probs in current window
    window_verdicts      = []   # completed window-level verdicts

    # --------------------------------------------------------
    # 2. Analyse each sampled frame
    # --------------------------------------------------------
    for (frame_num, frame) in frames:

        # Stage 2: sorted multi-face extraction
        faces, boxes, meta = extractor.extract_faces_sorted(frame)

        if not faces:
            continue

        for i, (face, box) in enumerate(zip(faces, boxes)):

            # Stage 2: batch-predict all faces (uses existing predict_batch)
            try:
                pred = detector.predict(face)
            except Exception as exc:
                logger.warning('predict() failed frame=%d face=%d: %s', frame_num, i, exc)
                continue

            if not isinstance(pred, dict):
                continue

            fake_prob = float(pred.get('fake_probability', 0.0))
            real_prob = float(pred.get('real_probability', 0.0))
            conf      = float(pred.get('confidence', 0.0))

            # Stage 5: uncertain zone check
            is_uncertain_pred = _is_uncertain(fake_prob, uncertainty_low, uncertainty_high)
            analysis_mode = 'standard'

            if is_uncertain_pred:
                uncertainty_count += 1
                pred = analyze_uncertain_face(face, detector, pred)
                fake_prob = float(pred.get('fake_probability', fake_prob))
                real_prob = float(pred.get('real_probability', real_prob))
                conf      = max(fake_prob, real_prob)
                analysis_mode = 'enhanced'
                enhanced_count += 1

            # Annotate prediction with video metadata
            pred['frame_number']   = frame_num
            pred['face_index']     = i
            pred['bbox']           = list(box)
            pred['analysis_mode']  = analysis_mode
            if meta and i < len(meta):
                pred['face_metadata'] = meta[i]

            ts_seconds = round(frame_num / max(fps, 1.0), 3)
            pred['timestamp_seconds'] = ts_seconds

            # Clamp
            fake_prob = max(0.0, min(1.0, fake_prob))
            real_prob = max(0.0, min(1.0, real_prob))
            conf      = max(0.0, min(1.0, conf))

            pred['fake_probability'] = round(fake_prob, 6)
            pred['real_probability'] = round(real_prob, 6)
            pred['confidence']       = round(conf, 6)

            results.append(pred)
            fake_probs.append(fake_prob)
            real_probs.append(real_prob)
            confidence_values.append(conf)

            label = str(pred.get('label', 'UNKNOWN')).upper()
            if label == 'FAKE':
                fake_count += 1
            elif label == 'REAL':
                real_count += 1

            # Stage 4: update temporal tracker (per primary face)
            if i == 0:
                temporal.update(label, fake_prob)
                window_buffer.append(fake_prob)

                # Emit window verdict when buffer is full
                if len(window_buffer) >= window_size:
                    w_fake_mean = sum(window_buffer) / len(window_buffer)
                    w_verdict   = 'DEEPFAKE' if w_fake_mean >= verdict_fake_min else (
                                  'SUSPICIOUS' if w_fake_mean >= verdict_real_max else 'REAL')
                    window_verdicts.append({
                        'window_index':      len(window_verdicts),
                        'mean_fake_prob':    round(w_fake_mean, 4),
                        'verdict':           w_verdict,
                        'frame_range':       [frame_num - window_size + 1, frame_num],
                    })
                    window_buffer = []  # non-overlapping windows

            # Stage 7: collect evidence candidates
            evidence_candidates.append({
                'fake_prob':    fake_prob,
                'frame':        frame,
                'bbox':         list(box),
                'frame_number': frame_num,
                'ts_seconds':   ts_seconds,
            })

    # --------------------------------------------------------
    # 3. Insufficient-evidence guard
    #
    # Require at least MIN_FACE_SAMPLES valid face predictions
    # before issuing a verdict.  Fewer than that means the video
    # is either too short, too dark, or genuinely face-free.
    # --------------------------------------------------------
    MIN_FACE_SAMPLES = 3

    logger.debug(
        f"[upload] Advanced analysis | sampled_frames={len(frames)}"
        f" | valid_face_results={len(results)}"
        f" | min_required={MIN_FACE_SAMPLES}"
    )

    if not results:
        err = dict(_empty)
        err['status']  = 'error'
        err['message'] = 'No faces could be analysed in the video'
        err['total_frames'] = len(frames)
        return err

    if len(results) < MIN_FACE_SAMPLES:
        logger.warning(
            f"[upload] Insufficient face evidence: {len(results)} sample(s) found,"
            f" minimum required is {MIN_FACE_SAMPLES}."
            " Returning 'insufficient-evidence' verdict."
        )
        insuf = dict(_empty)
        insuf['status']          = 'insufficient_evidence'
        insuf['verdict']         = 'INSUFFICIENT_EVIDENCE'
        insuf['verdict_reasoning'] = (
            f"Only {len(results)} valid face sample(s) found in the video."
            f" At least {MIN_FACE_SAMPLES} are required for a reliable verdict."
        )
        insuf['message'] = (
            f"Insufficient evidence: {len(results)} of {MIN_FACE_SAMPLES} required face samples found."
        )
        insuf['total_frames']    = len(frames)
        insuf['faces_detected']  = len(results)
        insuf['results']         = results
        return insuf

    # --------------------------------------------------------
    # 4. Aggregate probabilities
    # --------------------------------------------------------
    overall_fake_prob = sum(fake_probs) / len(fake_probs)
    overall_real_prob = sum(real_probs) / len(real_probs)
    overall_conf      = sum(confidence_values) / len(confidence_values)

    overall_fake_prob = max(0.0, min(1.0, overall_fake_prob))
    overall_real_prob = max(0.0, min(1.0, overall_real_prob))
    overall_conf      = max(0.0, min(1.0, overall_conf))

    # --------------------------------------------------------
    # 5. Temporal consistency metrics
    # --------------------------------------------------------
    temporal_metrics = temporal.to_dict()
    consistency      = temporal_metrics['consistency_score']
    is_uncertain_overall = uncertainty_count > len(results) * 0.3  # >30% frames uncertain

    # --------------------------------------------------------
    # 6. Verdict engine  (Stage 6)
    # --------------------------------------------------------
    verdict_result = verdict_engine.decide(
        fake_probability=overall_fake_prob,
        temporal_consistency=consistency,
        uncertainty_flag=is_uncertain_overall,
    )
    verdict = verdict_result['verdict']

    # --------------------------------------------------------
    # 7. Risk assessment  (Stage 8)
    # --------------------------------------------------------
    risk_result = risk_assessor.assess(
        fake_probability=overall_fake_prob,
        temporal_consistency=consistency,
        uncertainty_flag=is_uncertain_overall,
    )

    # --------------------------------------------------------
    # 8. Evidence frame capture  (Stage 7)
    # --------------------------------------------------------
    saved_evidence = []

    if evidence_folder and verdict in ('SUSPICIOUS', 'DEEPFAKE'):
        # Pick top-N highest fake_prob candidates
        top_candidates = sorted(
            evidence_candidates,
            key=lambda c: c['fake_prob'],
            reverse=True
        )[:max_evidence_frames]

        for idx, cand in enumerate(top_candidates):
            uid = uuid.uuid4().hex[:8]
            fname = f"ev_{uid}_f{cand['frame_number']}.jpg"
            fpath = os.path.join(evidence_folder, fname)

            ok = save_annotated_evidence_frame(
                frame=cand['frame'],
                bbox=cand['bbox'],
                fake_probability=cand['fake_prob'],
                output_path=fpath,
            )

            if ok:
                saved_evidence.append({
                    'filepath':         fpath,
                    'frame_number':     cand['frame_number'],
                    'timestamp_seconds': cand['ts_seconds'],
                    'fake_probability':  round(cand['fake_prob'], 4),
                })

    # --------------------------------------------------------
    # 9. Final analysis dict
    # --------------------------------------------------------
    analysis_mode_str = 'enhanced' if enhanced_count > 0 else 'standard'

    analysis = {
        'status':                  'success',
        'total_frames':            len(frames),
        'analyzed_frames':         len(set(r['frame_number'] for r in results)),
        'faces_detected':          len(results),
        'fake_detections':         fake_count,
        'real_detections':         real_count,
        'uncertainty_count':       uncertainty_count,
        'enhanced_count':          enhanced_count,
        'overall_fake_probability': round(overall_fake_prob, 4),
        'overall_real_probability': round(overall_real_prob, 4),
        'overall_confidence':      round(overall_conf, 4),
        'verdict':                 verdict,
        'verdict_reasoning':       verdict_result.get('reasoning', ''),
        'verdict_flags':           verdict_result.get('flags', []),
        'risk_level':              risk_result['risk_level'],
        'risk_score':              risk_result['risk_score'],
        'risk_components':         risk_result.get('components', {}),
        'temporal_consistency':    round(consistency, 4),
        'temporal_metrics':        temporal_metrics,
        'analysis_mode':           analysis_mode_str,
        'per_window_verdicts':     window_verdicts,
        'evidence_frames':         saved_evidence,
        'results':                 results[:20],   # capped for payload size
    }

    logger.info(
        'Advanced video analysis | frames=%d | faces=%d | '
        'fake_prob=%.4f | verdict=%s | risk=%s | consistency=%.4f',
        analysis['total_frames'], analysis['faces_detected'],
        overall_fake_prob, verdict,
        risk_result['risk_level'], consistency
    )

    return analysis
