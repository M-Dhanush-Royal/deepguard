"""
DeepGuard — TensorFlow Keras Deepfake Detector

EfficientNetB0-based deepfake detector.

MODEL CONVENTION
----------------
The validated Advanced Attention model uses:

    RAW MODEL OUTPUT = REAL PROBABILITY

Therefore:

    real_probability = raw model output
    fake_probability = 1 - raw model output

Frozen validation threshold:

    0.080

Decision rule:

    REAL -> real_probability >= 0.080
    FAKE -> real_probability < 0.080

IMPORTANT
---------
This detector performs REAL model inference only.

There is:
    - NO demo prediction
    - NO random prediction
    - NO fake simulation
    - NO model retraining
    - NO threshold optimization
"""

import os
import importlib.util
import logging
import threading

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ============================================================================
# TENSORFLOW (lazy-loaded so app startup and non-ML pages don't stall)
# ============================================================================

TF_AVAILABLE = importlib.util.find_spec("tensorflow") is not None
_tf_loaded = False
_tf_lock = threading.Lock()
_detector_lock = threading.Lock()

tf = None
EfficientNetB0 = None
preprocess_input = None
Sequential = None
load_model = None
Dense = None
Dropout = None
GlobalAveragePooling2D = None


def _ensure_tf_loaded():
    """Import TensorFlow and Keras layers once on first model instantiation."""
    global TF_AVAILABLE, _tf_loaded, tf
    global EfficientNetB0, preprocess_input, Sequential, load_model
    global Dense, Dropout, GlobalAveragePooling2D

    if _tf_loaded:
        return TF_AVAILABLE

    with _tf_lock:
        if _tf_loaded:
            return TF_AVAILABLE
        try:
            import tensorflow as _tf
            from tensorflow.keras.applications import EfficientNetB0 as _EffNet
            from tensorflow.keras.applications.efficientnet import preprocess_input as _pre
            from tensorflow.keras.models import Sequential as _Seq, load_model as _load
            from tensorflow.keras.layers import (
                Dense as _Dense,
                Dropout as _Dropout,
                GlobalAveragePooling2D as _GAP,
            )

            tf = _tf
            EfficientNetB0 = _EffNet
            preprocess_input = _pre
            Sequential = _Seq
            load_model = _load
            Dense = _Dense
            Dropout = _Dropout
            GlobalAveragePooling2D = _GAP
            TF_AVAILABLE = True
        except ImportError:
            TF_AVAILABLE = False
            logger.error(
                "TensorFlow is not installed. "
                "DeepGuard cannot perform real model inference."
            )
        _tf_loaded = True
    return TF_AVAILABLE


def _build_compiled_predictor(model, input_size):
    """Wrap a Keras Model in a traced tf.function (5x-10x faster than .predict)."""
    if tf is None or model is None:
        return None
    if not isinstance(model, tf.keras.Model):
        return None

    h, w = int(input_size[0]), int(input_size[1])

    @tf.function(input_signature=[tf.TensorSpec(shape=[None, h, w, 3], dtype=tf.float32)])
    def _call(x):
        return model(x, training=False)

    # Pre-trace graph once during initialization to avoid first-frame jitter.
    _call(tf.zeros((1, h, w, 3), dtype=tf.float32))
    return _call


def _run_model(model, compiled_fn, array):
    """Run inference via compiled tf.function when available, else model.predict()."""
    if compiled_fn is not None and tf is not None:
        return compiled_fn(tf.constant(array, dtype=tf.float32)).numpy()
    return model.predict(array, verbose=0)


# ============================================================================
# DEEPFAKE DETECTOR
# ============================================================================

class DeepfakeDetector:

    def __init__(
        self,
        model_path=None,
        input_size=(224, 224),
        threshold=0.080
    ):

        self.input_size = tuple(input_size)

        # Frozen threshold selected from validation data.
        self.threshold = float(threshold)

        self.model_path = model_path

        self.model = None
        self._compiled_predict = None

        self.demo_mode = False

        self.has_trained_weights = False

        # ------------------------------------------------------------
        # TensorFlow availability
        # ------------------------------------------------------------

        if not _ensure_tf_loaded():

            self.demo_mode = True

            logger.error(
                "TensorFlow unavailable. "
                "Detector cannot load the trained model."
            )

            return

        # ------------------------------------------------------------
        # Load validated trained model
        # ------------------------------------------------------------

        if model_path and os.path.exists(model_path):

            try:

                logger.info(
                    "Loading trained DeepGuard model: %s",
                    model_path
                )

                self.model = load_model(model_path)
                self._compiled_predict = _build_compiled_predictor(self.model, self.input_size)

                self.has_trained_weights = True

                logger.info(
                    "Trained model loaded successfully."
                )

            except Exception as e:

                logger.exception(
                    "Failed to load trained model: %s",
                    e
                )

                self.model = None
                raise RuntimeError(
                    f"Failed to load trained DeepGuard model from {model_path}: {e}"
                )

        elif model_path:

            logger.error(
                "Trained model was not found: %s",
                model_path
            )
            raise FileNotFoundError(
                f"Trained DeepGuard model was not found at: {model_path}"
            )

        # ------------------------------------------------------------
        # Never silently replace validated model
        # ------------------------------------------------------------

        if self.model is None:

            self.demo_mode = True

            logger.error(
                "DeepGuard trained model is unavailable."
            )

        else:

            self.demo_mode = False

            logger.info(
                "DeepfakeDetector ready | "
                "trained=True | "
                "threshold=%.3f | "
                "convention=REAL_PROBABILITY",
                self.threshold
            )


    # ========================================================================
    # FALLBACK ARCHITECTURE
    # ========================================================================

    def _build_model(self):

        """
        Compatibility method only.

        The application must NOT use this method to replace
        the validated Advanced model.
        """
        _ensure_tf_loaded()

        base_model = EfficientNetB0(
            weights="imagenet",
            include_top=False,
            input_shape=(
                self.input_size[0],
                self.input_size[1],
                3
            )
        )

        self.model = Sequential([
            base_model,

            GlobalAveragePooling2D(),

            Dropout(0.3),

            Dense(
                256,
                activation="relu"
            ),

            Dropout(0.3),

            Dense(
                1,
                activation="sigmoid"
            )
        ])

        logger.warning(
            "Fallback EfficientNetB0 architecture created."
        )


    # ========================================================================
    # PREPROCESSING
    # ========================================================================

    def preprocess(self, face_img):

        """
        Preprocess an OpenCV BGR face image.

        Pipeline:

            BGR
              ↓
            RGB
              ↓
            Resize 224x224
              ↓
            float32 [0, 255]
              ↓
            Batch dimension

        IMPORTANT — Phase 2A Fix:
        The advanced_attention_best model was trained on raw float32 [0, 255]
        pixel values with no external normalization (confirmed from
        train_advanced_model.py lines 196-202).

        preprocess_input() maps inputs to [-1, 1] which the model has never
        seen during training. Applying it causes a confirmed preprocessing
        mismatch that produces artificially high fake probabilities.

        preprocess_input() is intentionally NOT called here.
        The EfficientNetB0 backbone normalises internally via its own
        BatchNormalization layers whose moving statistics were fitted on
        [0, 255] inputs during training.
        """

        if face_img is None:
            return None

        if not isinstance(face_img, np.ndarray):
            return None

        if face_img.size == 0:
            return None

        try:

            # --------------------------------------------------------
            # BGR -> RGB
            # --------------------------------------------------------

            rgb = cv2.cvtColor(
                face_img,
                cv2.COLOR_BGR2RGB
            )

            # --------------------------------------------------------
            # Resize to 224x224
            # --------------------------------------------------------

            resized = cv2.resize(
                rgb,
                self.input_size,
                interpolation=cv2.INTER_LINEAR  # matches training pipeline (Phase 2A verified)
            )

            # --------------------------------------------------------
            # Float32 — raw [0, 255], matches training pipeline
            # --------------------------------------------------------

            image_array = np.asarray(
                resized,
                dtype=np.float32
            )

            # --------------------------------------------------------
            # Batch dimension
            # --------------------------------------------------------

            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            # NOTE: preprocess_input() is intentionally NOT applied.
            # Training used raw [0, 255]. See class docstring above.

            return image_array

        except Exception as e:

            logger.exception(
                "Image preprocessing failed: %s",
                e
            )

            return None


    # ========================================================================
    # RESULT FORMATTER
    # ========================================================================

    def _make_result(
        self,
        real_probability,
        is_demo=False
    ):

        """
        Convert raw REAL probability into the application result.

        Raw model output:
            REAL probability

        Derived:
            FAKE probability = 1 - REAL probability

        Decision:
            REAL if REAL probability >= 0.080
            FAKE otherwise
        """

        # ------------------------------------------------------------
        # Safety clamp
        # ------------------------------------------------------------

        real_probability = float(
            np.clip(
                real_probability,
                0.0,
                1.0
            )
        )

        # ------------------------------------------------------------
        # Opposite probability
        # ------------------------------------------------------------

        fake_probability = 1.0 - real_probability

        # ------------------------------------------------------------
        # Frozen validation threshold
        # ------------------------------------------------------------

        if real_probability >= self.threshold:

            label = "REAL"

            confidence = real_probability

        else:

            label = "FAKE"

            confidence = fake_probability

        # ------------------------------------------------------------
        # Standard result
        # ------------------------------------------------------------

        return {

            "real_probability":
                round(
                    real_probability,
                    4
                ),

            "fake_probability":
                round(
                    fake_probability,
                    4
                ),

            "confidence":
                round(
                    confidence,
                    4
                ),

            "label":
                label,

            "threshold":
                self.threshold,

            "model_convention":
                "REAL_PROBABILITY",

            "is_demo":
                bool(is_demo)
        }


    # ========================================================================
    # ERROR RESULT
    # ========================================================================

    def _error_result(
        self,
        label="ERROR",
        is_demo=False
    ):

        return {

            "real_probability": 0.0,

            "fake_probability": 0.0,

            "confidence": 0.0,

            "label": label,

            "threshold": self.threshold,

            "model_convention":
                "REAL_PROBABILITY",

            "is_demo":
                bool(is_demo)
        }


    # ========================================================================
    # SINGLE FACE PREDICTION
    # ========================================================================

    def predict(self, face_img):

        """
        Predict one face.

        Returns:

            real_probability
            fake_probability
            confidence
            label
            threshold
            model_convention
            is_demo
        """

        # ------------------------------------------------------------
        # Invalid image
        # ------------------------------------------------------------

        if face_img is None:

            return self._error_result(
                label="NO_FACE"
            )

        if not isinstance(
            face_img,
            np.ndarray
        ):

            return self._error_result(
                label="NO_FACE"
            )

        if face_img.size == 0:

            return self._error_result(
                label="NO_FACE"
            )

        # ------------------------------------------------------------
        # Model unavailable
        # ------------------------------------------------------------

        if self.model is None:

            return self._error_result(
                label="MODEL_UNAVAILABLE",
                is_demo=True
            )

        # ------------------------------------------------------------
        # Preprocess
        # ------------------------------------------------------------

        processed = self.preprocess(
            face_img
        )

        if processed is None:

            return self._error_result(
                label="ERROR"
            )

        # ------------------------------------------------------------
        # Real inference
        # ------------------------------------------------------------

        try:

            prediction = _run_model(
                self.model,
                getattr(self, '_compiled_predict', None),
                processed
            )

            # --------------------------------------------------------
            # Raw model output
            # --------------------------------------------------------

            raw_probability = float(
                prediction[0][0]
            )

            # --------------------------------------------------------
            # IMPORTANT
            #
            # Advanced Attention model:
            #
            # RAW OUTPUT = REAL PROBABILITY
            # --------------------------------------------------------

            return self._make_result(
                real_probability=raw_probability,
                is_demo=False
            )

        except Exception as e:

            logger.exception(
                "Model prediction failed: %s",
                e
            )

            return self._error_result(
                label="ERROR"
            )


    # ========================================================================
    # BATCH PREDICTION
    # ========================================================================

    def predict_batch(
        self,
        face_images
    ):

        """
        Predict multiple face images.

        Maintains the same result convention as predict().
        """

        if face_images is None:

            return []

        if not isinstance(
            face_images,
            (list, tuple)
        ):

            return []

        if len(face_images) == 0:

            return []

        # ------------------------------------------------------------
        # Model unavailable
        # ------------------------------------------------------------

        if self.model is None:

            return [
                self._error_result(
                    label="MODEL_UNAVAILABLE",
                    is_demo=True
                )
                for _ in face_images
            ]

        # ------------------------------------------------------------
        # Prepare valid images
        # ------------------------------------------------------------

        valid_images = []

        original_indexes = []

        for index, img in enumerate(
            face_images
        ):

            if (
                img is not None
                and isinstance(img, np.ndarray)
                and img.size > 0
            ):

                valid_images.append(img)

                original_indexes.append(index)

        # ------------------------------------------------------------
        # No valid faces
        # ------------------------------------------------------------

        if not valid_images:

            return [
                self._error_result(
                    label="NO_FACE"
                )
                for _ in face_images
            ]

        # ------------------------------------------------------------
        # Build batch
        # ------------------------------------------------------------

        batch_arrays = []

        for img in valid_images:

            try:

                rgb = cv2.cvtColor(
                    img,
                    cv2.COLOR_BGR2RGB
                )

                resized = cv2.resize(
                    rgb,
                    self.input_size,
                    interpolation=cv2.INTER_LINEAR
                )

                batch_arrays.append(
                    np.asarray(
                        resized,
                        dtype=np.float32
                    )
                )

            except Exception as e:

                logger.exception(
                    "Batch preprocessing failed: %s",
                    e
                )

        # ------------------------------------------------------------
        # Safety
        # ------------------------------------------------------------

        if not batch_arrays:

            return [
                self._error_result(
                    label="ERROR"
                )
                for _ in face_images
            ]

        # ------------------------------------------------------------
        # Tensor — raw [0, 255], matches training pipeline
        # NOTE: preprocess_input() is intentionally NOT applied.
        # ------------------------------------------------------------

        batch_tensor = np.asarray(
            batch_arrays,
            dtype=np.float32
        )

        # preprocess_input() intentionally removed — see preprocess() docstring.

        # ------------------------------------------------------------
        # Batch inference
        # ------------------------------------------------------------

        try:

            predictions = _run_model(
                self.model,
                getattr(self, '_compiled_predict', None),
                batch_tensor
            )

        except Exception as e:

            logger.exception(
                "Batch model prediction failed: %s",
                e
            )

            return [
                self._error_result(
                    label="ERROR"
                )
                for _ in face_images
            ]

        # ------------------------------------------------------------
        # Build output
        # ------------------------------------------------------------

        results = [
            self._error_result(
                label="NO_FACE"
            )
            for _ in face_images
        ]

        for prediction_index, original_index in enumerate(
            original_indexes
        ):

            try:

                raw_probability = float(
                    predictions[
                        prediction_index
                    ][0]
                )

                results[
                    original_index
                ] = self._make_result(
                    real_probability=
                        raw_probability,
                    is_demo=False
                )

            except Exception as e:

                logger.exception(
                    "Failed to format batch prediction: %s",
                    e
                )

                results[
                    original_index
                ] = self._error_result(
                    label="ERROR"
                )

        return results


    # ========================================================================
    # MODEL INFORMATION
    # ========================================================================

    def get_model_info(self):

        """
        Return model information for frontend/API diagnostics.
        """

        return {

            "model_loaded":
                self.model is not None,

            "trained_weights":
                self.has_trained_weights,

            "demo_mode":
                self.demo_mode,

            "model_path":
                self.model_path,

            "threshold":
                self.threshold,

            "model_convention":
                "REAL_PROBABILITY",

            "raw_output":
                "REAL_PROBABILITY",

            "input_size":
                self.input_size,

            "framework":
                "TensorFlow Keras",

            "architecture":
                "EfficientNetB0"
        }


# ============================================================================
# SINGLETON DETECTOR
# ============================================================================

_detector_instance = None


def get_detector(
    model_path=None,
    input_size=(224, 224),
    threshold=0.080
):

    """
    Return the singleton detector.

    The first call determines the detector configuration.
    """

    global _detector_instance

    if _detector_instance is None:

        _detector_instance = DeepfakeDetector(
            model_path=model_path,
            input_size=input_size,
            threshold=threshold
        )

    return _detector_instance


# ============================================================================
# ENSEMBLE DETECTOR
# ============================================================================

class EnsembleDetector:
    """
    Combines two complementary FF++ EfficientNetB0 + CBAM models using
    calibrated weighted log-odds (logit) fusion:
      - Primary (0.60):   advanced_attention_ffpp.keras (high real specificity & recall)
      - Secondary (0.40): advanced_attention_v3.keras   (diverse identity & webcam AUC)

    Benchmarked on identity-isolated split_v3/test (n=736, 46 videos) + raw 20 videos:
      - OOD Test ROC-AUC:      0.9654 (vs 0.9318 orig+v4, 0.6843 orig alone)
      - Webcam-Sim OOD AUC:    0.9388 (vs 0.9149 orig+v4)
      - Unseen 46-Video Acc:   93.5% (100.0% REAL, 87.0% FAKE)
      - Protected 8 Baseline:  8/8 (vs 7/8 orig+v4)
      - Raw 20 Videos:         19/20 (vs 18/20 orig+v4)
    """

    # Weighted log-odds fusion weights (sum = 1.0)
    PRIMARY_WEIGHT = 0.60
    SECONDARY_WEIGHT = 0.40

    # Retained for API compatibility
    GEN_REAL_THRESHOLD = 0.20
    ORIG_FAKE_THRESHOLD = 0.080

    def __init__(self, original_path, generalized_path, input_size=(224, 224), threshold=0.080):
        self.input_size = tuple(input_size)
        self.threshold  = threshold
        self.demo_mode  = False
        self.has_trained_weights = True
        self.model_path = original_path
        self.secondary_model_path = generalized_path

        if not _ensure_tf_loaded():
            self.demo_mode = True
            return

        try:
            self._orig  = load_model(original_path)
            self._gen   = load_model(generalized_path)
            self._compiled_orig = _build_compiled_predictor(self._orig, self.input_size)
            self._compiled_gen  = _build_compiled_predictor(self._gen,  self.input_size)
            logger.info("EnsembleDetector: both models loaded (orig=%s, gen=%s)",
                        os.path.basename(original_path),
                        os.path.basename(generalized_path))
        except Exception as e:
            logger.exception("EnsembleDetector failed to load models: %s", e)
            self.demo_mode = True
            self._compiled_orig = None
            self._compiled_gen  = None

    def _preprocess(self, face_img):
        """BGR face image → float32 tensor (H, W, 3) without batch dim."""
        if face_img is None or not isinstance(face_img, np.ndarray) or face_img.size == 0:
            return None
        try:
            rgb     = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, self.input_size, interpolation=cv2.INTER_LINEAR)
            return np.expand_dims(resized.astype(np.float32), axis=0)
        except Exception:
            return None

    def _combine_probs(self, p_orig, p_gen):
        """Combine primary (ffpp) and secondary (v3) real probabilities via weighted log-odds."""
        p_orig = float(np.clip(p_orig, 0.0, 1.0))
        p_gen  = float(np.clip(p_gen, 0.0, 1.0))

        eps = 1e-4
        c1 = float(np.clip(p_orig, eps, 1.0 - eps))
        c2 = float(np.clip(p_gen, eps, 1.0 - eps))
        z1 = float(np.log(c1 / (1.0 - c1)))
        z2 = float(np.log(c2 / (1.0 - c2)))
        z  = self.PRIMARY_WEIGHT * z1 + self.SECONDARY_WEIGHT * z2
        real_prob = float(np.clip(1.0 / (1.0 + np.exp(-z)), 0.0, 1.0))
        fake_prob = 1.0 - real_prob

        if real_prob >= 0.45:
            label      = "REAL"
            confidence = real_prob
        elif real_prob >= self.threshold:
            label      = "SUSPICIOUS"
            confidence = fake_prob
        else:
            label      = "FAKE"
            confidence = fake_prob

        logger.debug("Ensemble: p_orig=%.4f p_gen=%.4f → %s (real=%.4f)",
                     p_orig, p_gen, label, real_prob)

        return {
            "real_probability":  round(real_prob, 4),
            "fake_probability":  round(fake_prob, 4),
            "confidence":        round(confidence, 4),
            "label":             label,
            "threshold":         self.threshold,
            "model_convention":  "REAL_PROBABILITY",
            "is_demo":           False,
            "ensemble_p_orig":   round(p_orig, 4),
            "ensemble_p_gen":    round(p_gen,  4),
        }

    def predict(self, face_img):
        """Run ensemble prediction on a single face image."""
        if self.demo_mode:
            return {"real_probability": 0.0, "fake_probability": 0.0,
                    "confidence": 0.0, "label": "ERROR", "threshold": self.threshold,
                    "model_convention": "REAL_PROBABILITY", "is_demo": True}

        arr = self._preprocess(face_img)
        if arr is None:
            return {"real_probability": 0.0, "fake_probability": 0.0,
                    "confidence": 0.0, "label": "NO_FACE", "threshold": self.threshold,
                    "model_convention": "REAL_PROBABILITY", "is_demo": False}

        try:
            p_orig = float(_run_model(self._orig, getattr(self, '_compiled_orig', None), arr)[0][0])
            p_gen  = float(_run_model(self._gen,  getattr(self, '_compiled_gen',  None), arr)[0][0])
        except Exception as e:
            logger.exception("Ensemble predict failed: %s", e)
            return {"real_probability": 0.0, "fake_probability": 0.0,
                    "confidence": 0.0, "label": "ERROR", "threshold": self.threshold,
                    "model_convention": "REAL_PROBABILITY", "is_demo": False}

        return self._combine_probs(p_orig, p_gen)

    def predict_batch(self, face_images):
        """Run batched ensemble inference across a list of face images."""
        if not face_images or not isinstance(face_images, (list, tuple)):
            return []

        if self.demo_mode:
            return [
                {"real_probability": 0.0, "fake_probability": 0.0,
                 "confidence": 0.0, "label": "ERROR", "threshold": self.threshold,
                 "model_convention": "REAL_PROBABILITY", "is_demo": True}
                for _ in face_images
            ]

        results = [
            {"real_probability": 0.0, "fake_probability": 0.0,
             "confidence": 0.0, "label": "NO_FACE", "threshold": self.threshold,
             "model_convention": "REAL_PROBABILITY", "is_demo": False}
            for _ in face_images
        ]

        valid_arrays = []
        valid_indices = []
        for idx, face in enumerate(face_images):
            arr = self._preprocess(face)
            if arr is not None:
                valid_arrays.append(arr[0])
                valid_indices.append(idx)

        if not valid_arrays:
            return results

        batch_tensor = np.asarray(valid_arrays, dtype=np.float32)
        try:
            orig_preds = _run_model(self._orig, getattr(self, '_compiled_orig', None), batch_tensor)
            gen_preds  = _run_model(self._gen,  getattr(self, '_compiled_gen',  None), batch_tensor)
        except Exception as e:
            logger.exception("Ensemble predict_batch failed: %s", e)
            for idx in valid_indices:
                results[idx] = {
                    "real_probability": 0.0, "fake_probability": 0.0,
                    "confidence": 0.0, "label": "ERROR", "threshold": self.threshold,
                    "model_convention": "REAL_PROBABILITY", "is_demo": False
                }
            return results

        for batch_i, orig_idx in enumerate(valid_indices):
            results[orig_idx] = self._combine_probs(
                float(orig_preds[batch_i][0]),
                float(gen_preds[batch_i][0]),
            )
        return results

    def get_model_info(self):
        return {
            "model_loaded": not self.demo_mode,
            "trained_weights": not self.demo_mode,
            "demo_mode": self.demo_mode,
            "model_path": self.model_path,
            "threshold": self.threshold,
            "model_convention": "REAL_PROBABILITY",
            "architecture": "EfficientNetB0-Ensemble",
            "ensemble": True,
            "fusion": "logit_60_40",
            "secondary_model_path": getattr(self, "secondary_model_path", None),
        }


def get_loaded_detector():
    """Return the already-initialized detector singleton, or None without blocking."""
    return _detector_instance


def get_detector(
    model_path=None,
    input_size=(224, 224),
    threshold=0.080
):
    """
    Return the singleton detector.

    If the generalized model exists alongside the production model,
    returns an EnsembleDetector that eliminates false positives on
    unseen real faces while preserving fake detection.
    """

    global _detector_instance

    if _detector_instance is None:
        with _detector_lock:
            if _detector_instance is None:
                # Prefer the highest-performing ffpp + v3 log-odds ensemble when present
                ffpp_path = None
                v3_path = None
                gen_path = None
                if model_path:
                    model_dir = os.path.dirname(model_path)
                    ffpp_candidate = os.path.join(model_dir, "advanced_attention_ffpp.keras")
                    v3_candidate = os.path.join(model_dir, "advanced_attention_v3.keras")
                    if os.path.exists(ffpp_candidate) and os.path.exists(v3_candidate):
                        ffpp_path = ffpp_candidate
                        v3_path = v3_candidate
                    else:
                        gen_candidate = model_path.replace(
                            "advanced_attention_best.keras",
                            "advanced_attention_generalized.keras"
                        )
                        if os.path.exists(gen_candidate):
                            gen_path = gen_candidate
                            logger.info("Generalized model found: %s", os.path.basename(gen_path))

                if ffpp_path and v3_path:
                    logger.info(
                        "Using EnsembleDetector (ffpp + v3 log-odds 60/40: %s + %s)",
                        os.path.basename(ffpp_path),
                        os.path.basename(v3_path),
                    )
                    _detector_instance = EnsembleDetector(
                        original_path=ffpp_path,
                        generalized_path=v3_path,
                        input_size=input_size,
                        threshold=threshold
                    )
                elif gen_path and model_path and os.path.exists(model_path):
                    logger.info("Using EnsembleDetector (orig + generalized)")
                    _detector_instance = EnsembleDetector(
                        original_path=model_path,
                        generalized_path=gen_path,
                        input_size=input_size,
                        threshold=threshold
                    )
                else:
                    _detector_instance = DeepfakeDetector(
                        model_path=model_path,
                        input_size=input_size,
                        threshold=threshold
                    )

    return _detector_instance
