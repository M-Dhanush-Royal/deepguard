"""
DeepGuard - Multi-Face Detector  (Phase 1)
==========================================

Primary:  OpenCV YuNet (face_detection_yunet_2023mar.onnx)
          - Handles multiple faces, moderate rotation, partial occlusion,
            small faces, mobile-video conditions.
          - Requires cv2.FaceDetectorYN (OpenCV 4.5.4+).

Fallback: OpenCV DNN (res10_300x300_ssd_iter_140000.caffemodel)
          - Better than Haar but limited to ~1 face per scale.

Last resort: Haar Cascade (frontal only).

Per-frame output contract:
    [
        {
            "bbox": (x, y, w, h),       # int, pixel coords
            "confidence": float,         # 0.0-1.0
            "face_size": (w, h),         # int pixels
            "area": int,                 # w * h
            "detector": str,             # "yunet" | "dnn" | "haar"
        },
        ...
    ]
"""

import cv2
import numpy as np
import os
import logging
import threading

logger = logging.getLogger(__name__)

# Path to the YuNet ONNX model (downloaded from official OpenCV zoo)
_YUNET_MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "face_detection_yunet_2023mar.onnx"
)

# Path to OpenCV DNN Caffe model (only present if user has installed it)
_DNN_PROTOTXT = os.path.join(
    cv2.data.haarcascades, "..", "deploy.prototxt"
)
_DNN_CAFFEMODEL = os.path.join(
    cv2.data.haarcascades, "..", "res10_300x300_ssd_iter_140000.caffemodel"
)


class MultiFaceDetector:
    """
    Multi-face detector with priority fallback chain.

    Priority:
        1. YuNet (ONNX) - best multi-face, rotation-robust
        2. OpenCV DNN (SSD) - if YuNet unavailable
        3. Haar Cascade - last resort, frontal only

    Usage:
        detector = MultiFaceDetector()
        faces = detector.detect(frame)   # returns list of face dicts
        info  = detector.get_info()      # dict with active detector info
    """

    def __init__(
        self,
        yunet_model_path=None,
        score_threshold=0.75,
        nms_threshold=0.3,
        min_face_size=36,
        max_faces=20,
    ):
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.min_face_size = min_face_size
        self.max_faces = max_faces

        self._yunet = None
        self._dnn = None
        self._haar = None
        self._active = None
        self._yunet_path = yunet_model_path or _YUNET_MODEL_PATH
        self._yunet_input_size = (320, 320)   # last initialized size
        self._lock = threading.Lock()          # protects detect() for thread safety

        self._init()

    def _init(self):
        if self._try_init_yunet():
            self._active = "yunet"
            logger.info("[FaceDetector] Active: YuNet (%s)", self._yunet_path)
            return
        if self._try_init_dnn():
            self._active = "dnn"
            logger.info("[FaceDetector] Active: OpenCV DNN SSD")
            return
        self._init_haar()
        self._active = "haar"
        logger.warning("[FaceDetector] Active: Haar Cascade (fallback)")

    def _try_init_yunet(self):
        try:
            if not os.path.exists(self._yunet_path):
                return False
            self._yunet = cv2.FaceDetectorYN.create(
                self._yunet_path, "", (320, 320),
                score_threshold=self.score_threshold,
                nms_threshold=self.nms_threshold,
                top_k=self.max_faces,
            )
            return True
        except Exception as e:
            logger.debug("[FaceDetector] YuNet init failed: %s", e)
            return False

    def _try_init_dnn(self):
        try:
            if os.path.exists(_DNN_PROTOTXT) and os.path.exists(_DNN_CAFFEMODEL):
                self._dnn = cv2.dnn.readNetFromCaffe(_DNN_PROTOTXT, _DNN_CAFFEMODEL)
                return True
        except Exception as e:
            logger.debug("[FaceDetector] DNN init failed: %s", e)
        return False

    def _init_haar(self):
        haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._haar = cv2.CascadeClassifier(haar_path)

    def detect(self, frame):
        """
        Detect all faces in a BGR frame.

        Returns list of dicts with keys:
            bbox (x,y,w,h), confidence, face_size (w,h), area, detector

        Thread-safe: protected by self._lock.
        """
        if frame is None or frame.size == 0:
            return []
        with self._lock:
            if self._active == "yunet":
                return self._detect_yunet(frame)
            if self._active == "dnn":
                return self._detect_dnn(frame)
            return self._detect_haar(frame)

    def get_info(self):
        return {
            "active_detector": self._active,
            "yunet_available": self._yunet is not None,
            "dnn_available": self._dnn is not None,
            "haar_available": self._haar is not None,
            "score_threshold": self.score_threshold,
            "min_face_size": self.min_face_size,
            "max_faces": self.max_faces,
        }

    def _detect_yunet(self, frame):
        h, w = frame.shape[:2]
        target_size = (w, h)

        # OpenCV 4.11.0 bug: calling setInputSize() on an already-created
        # YuNet detector with a DIFFERENT size corrupts internal layer state
        # and raises an assertion in BaseConvolutionLayerImpl::finalize.
        # Safe workaround: recreate the detector when the frame size changes.
        if target_size != self._yunet_input_size or self._yunet is None:
            try:
                self._yunet = cv2.FaceDetectorYN.create(
                    self._yunet_path, "", target_size,
                    score_threshold=self.score_threshold,
                    nms_threshold=self.nms_threshold,
                    top_k=self.max_faces,
                )
                self._yunet_input_size = target_size
            except Exception as e:
                logger.warning("[FaceDetector] YuNet reinit failed for size %s: %s — falling back to DNN/Haar", target_size, e)
                self._active = "dnn" if self._dnn else "haar"
                return self._detect_dnn(frame) if self._active == "dnn" else self._detect_haar(frame)

        try:
            _, faces = self._yunet.detect(frame)
        except cv2.error as e:
            logger.warning("[FaceDetector] YuNet detect error (reiniting): %s", e)
            # Force reinit on next call
            self._yunet_input_size = (-1, -1)
            return []

        if faces is None or len(faces) == 0:
            return []
        results = []
        for face in faces:
            x, y, fw, fh = int(face[0]), int(face[1]), int(face[2]), int(face[3])
            # YuNet face row: [x,y,w,h, landmarks x5 (10 values), score]
            score = float(face[14]) if len(face) > 14 else 0.8
            x = max(0, x)
            y = max(0, y)
            fw = min(fw, w - x)
            fh = min(fh, h - y)
            if fw < self.min_face_size or fh < self.min_face_size:
                continue
            results.append({
                "bbox": (x, y, fw, fh),
                "confidence": round(score, 4),
                "face_size": (fw, fh),
                "area": fw * fh,
                "detector": "yunet",
            })
        results.sort(key=lambda d: d["area"], reverse=True)
        return results[: self.max_faces]

    def _detect_dnn(self, frame):
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0)
        )
        self._dnn.setInput(blob)
        detections = self._dnn.forward()
        results = []
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf < self.score_threshold:
                continue
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = [int(v) for v in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            fw, fh = x2 - x1, y2 - y1
            if fw < self.min_face_size or fh < self.min_face_size:
                continue
            results.append({
                "bbox": (x1, y1, fw, fh),
                "confidence": round(conf, 4),
                "face_size": (fw, fh),
                "area": fw * fh,
                "detector": "dnn",
            })
        results.sort(key=lambda d: d["area"], reverse=True)
        return results[: self.max_faces]

    def _detect_haar(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._haar.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(self.min_face_size, self.min_face_size),
        )
        results = []
        for (x, y, fw, fh) in faces:
            results.append({
                "bbox": (int(x), int(y), int(fw), int(fh)),
                "confidence": 0.5,
                "face_size": (int(fw), int(fh)),
                "area": int(fw * fh),
                "detector": "haar",
            })
        results.sort(key=lambda d: d["area"], reverse=True)
        return results[: self.max_faces]
