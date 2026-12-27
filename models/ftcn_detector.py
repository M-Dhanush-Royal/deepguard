"""
DeepGuard - FTCN Video Deepfake Detector  (Phase 5)
=====================================================

Architecture:
    FTCN = Fully Temporal Convolutional Network
    Backbone: 3D ResNet-50 (Kinetics-400 pretrained via I3D_8x8_R50.pth)
    Temporal head: global average pooling + linear classifier

Reference:
    Zhenglin Tian et al., "Detecting Deepfakes with Self-Blended Images"
    CVPR 2022 - temporal variant (FTCN)
    https://github.com/SCLBD/DeepfakeBench

Input contract:
    Clip of N frames of face crops (all from the SAME tracked person)
    Shape: (N, C, H, W) = (16, 3, 112, 112)
    Values: float32, [0, 1] normalised (matching Phase 10G/10M training pipeline)
    Colour order: RGB

Output contract:
    {
        "fake_probability": float,   # 0-1
        "real_probability": float,   # 0-1
        "label": "REAL"|"FAKE",
        "confidence": float,
        "model": "ftcn",
        "demo_mode": bool,
        "clip_length": int,
        "frames_used": int,
    }

MODEL STATE (Phase 10M - TRAINED):
    demo_mode = False  (ftcn_deepfake.pth trained and activated)

    Training: 200 clips (20 FF++ videos/class), 30 epochs, val_acc=83.3%.
    124/124 keys matched. Backbone: Kinetics-400 pretrained r3d_18.
    Head: 2-layer MLP (512->256->1) fine-tuned on deepfake face clips.

    In demo_mode, predict_clip() returns a clearly-labeled
    demo result and does NOT fabricate detection numbers.

HOW TO ACTIVATE:
    Already active via config.py FTCN_WEIGHTS_PATH (Phase 10M).
    Weights: models/saved/ftcn/ftcn_deepfake.pth
    If weights are missing, re-run: python train/train_phase10m_ftcn_fast.py

RUNTIME:
    CPU-only is supported but inference on a 16-frame clip
    takes ~1-3s per person on CPU. For upload forensic mode
    this is acceptable.
"""

import os
import logging
import threading
import numpy as np

logger = logging.getLogger(__name__)

# Optional: torch (required for FTCN inference)
try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    logger.warning("[FTCN] PyTorch not available - FTCN will run in demo_mode")


# ------------------------------------------------------------------
# FTCN Architecture (faithful to DeepfakeBench FTCN)
# ------------------------------------------------------------------

if _TORCH_AVAILABLE:

    class _TemporalHead(nn.Module):
        """
        Two-layer MLP temporal classification head.
        Matches training script (train_phase10g_ftcn.py) exactly:
            AdaptiveAvgPool3d(1) → Flatten → Dropout(0.5)
            → Linear(in, 256) → ReLU → Dropout(0.3) → Linear(256, 1)
        """
        def __init__(self, in_features=512, num_classes=1):
            super().__init__()
            self.pool  = nn.AdaptiveAvgPool3d(1)
            self.drop1 = nn.Dropout(0.5)
            self.fc1   = nn.Linear(in_features, 256)
            self.relu  = nn.ReLU()
            self.drop2 = nn.Dropout(0.3)
            self.fc2   = nn.Linear(256, num_classes)

        def forward(self, x):
            x = self.pool(x)
            x = x.flatten(1)
            x = self.drop1(x)
            x = self.fc1(x)
            x = self.relu(x)
            x = self.drop2(x)
            return self.fc2(x)

    class _FTCNModel(nn.Module):
        """
        FTCN: 3D ResNet-18 backbone (Kinetics-400 pretrained) + temporal head.
        Backbone provides motion feature extraction; head is fine-tuned on deepfakes.
        """

        def __init__(self, use_pretrained=True):
            super().__init__()
            try:
                import torchvision.models.video as vm
                if use_pretrained:
                    try:
                        backbone = vm.r3d_18(weights=vm.R3D_18_Weights.DEFAULT)
                        logger.info("[FTCN] Loaded Kinetics-400 pretrained r3d_18 backbone")
                    except Exception as pre_err:
                        # Offline or read-only cache environments: stay clean without deprecated pretrained=True warnings
                        logger.warning("[FTCN] Could not load pretrained Kinetics-400 weights (%s); using random backbone", pre_err)
                        backbone = vm.r3d_18(weights=None)
                else:
                    backbone = vm.r3d_18(weights=None)
                    logger.info("[FTCN] r3d_18 backbone (random weights)")

                # Remove the original fc head
                self.stem   = backbone.stem
                self.layer1 = backbone.layer1
                self.layer2 = backbone.layer2
                self.layer3 = backbone.layer3
                self.layer4 = backbone.layer4
                in_features = 512  # r3d_18 final feature dim
            except Exception as e:
                logger.warning("[FTCN] torchvision video not available: %s", e)
                self.stem = None
                in_features = 512

            self.head = _TemporalHead(in_features=in_features, num_classes=1)
            self._in_features = in_features


        def forward(self, x):
            # x: (B, C, T, H, W)
            if self.stem is None:
                # No backbone - return random placeholder
                B = x.shape[0]
                return torch.zeros(B, 1)
            x = self.stem(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            return self.head(x)


# ------------------------------------------------------------------
# FTCNDetector - Public Interface
# ------------------------------------------------------------------

class FTCNDetector:
    """
    FTCN video deepfake detector.

    Accepts temporal clips (ordered face crops from a single tracked person)
    and returns a deepfake probability.

    When demo_mode=True: results are labelled demo and not used in
    final verdicts. The model structure is real but weights are
    Kinetics-pretrained or random (not deepfake-trained).
    """

    CLIP_LENGTH = 16          # frames per clip (matches train_phase10m_ftcn_fast.py)
    INPUT_SIZE = (112, 112)   # W, H per frame (matches train_phase10g/10m INPUT_SIZE)
    THRESHOLD = 0.5           # fake_probability threshold

    def __init__(self, weights_path=None):
        self.weights_path = weights_path
        self.demo_mode = True
        self.model = None
        self.device = "cpu"
        self._load_model()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load_model(self):
        if not _TORCH_AVAILABLE:
            logger.warning("[FTCN] PyTorch not available. demo_mode=True.")
            return

        try:
            has_checkpoint = bool(self.weights_path and os.path.exists(self.weights_path))
            # Skip slow Kinetics-400 weight initialization when full checkpoint exists
            self.model = _FTCNModel(use_pretrained=not has_checkpoint)
            self.model.eval()
            self.device = "cpu"

            if has_checkpoint:
                try:
                    state = torch.load(self.weights_path, map_location="cpu", weights_only=True)
                except TypeError:
                    state = torch.load(self.weights_path, map_location="cpu")
                if isinstance(state, dict) and "model" in state:
                    state = state["model"]
                elif isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                # Only load if keys match (do not force-load mismatched weights)
                own_keys = set(self.model.state_dict().keys())
                loaded_keys = set(state.keys())
                overlap = own_keys & loaded_keys
                if len(overlap) > 0:
                    # Fallback to pretrained backbone if a partial checkpoint lacks backbone keys
                    if len(overlap) < len(own_keys):
                        self.model = _FTCNModel(use_pretrained=True)
                        self.model.eval()
                    self.model.load_state_dict(state, strict=False)
                    logger.info(
                        "[FTCN] Weights loaded from %s (%d/%d keys matched)",
                        self.weights_path, len(overlap), len(own_keys)
                    )
                    if len(overlap) >= len(own_keys) * 0.8:
                        self.demo_mode = False
                        logger.info("[FTCN] Model activated (demo_mode=False)")
                    else:
                        logger.warning(
                            "[FTCN] Only %d/%d keys matched - remaining in demo_mode",
                            len(overlap), len(own_keys)
                        )
                else:
                    logger.warning("[FTCN] No matching keys in checkpoint - demo_mode")
            else:
                logger.info("[FTCN] No weights path provided - demo_mode (architecture ready)")

        except Exception as e:
            logger.exception("[FTCN] Model init failed: %s", e)
            self.model = None

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def _preprocess_clip(self, face_crops):
        """
        Convert list of BGR face crops to FTCN input tensor.

        Input:  list of numpy arrays (H, W, 3) BGR uint8 or float32
        Output: torch.Tensor (1, 3, T, 112, 112) float32 in [0, 1]
                (matches train_phase10g_ftcn.py & train_phase10m_ftcn_fast.py)
        """
        if not _TORCH_AVAILABLE:
            return None

        import cv2
        valid_crops = [c for c in face_crops if c is not None and c.size > 0]
        if not valid_crops:
            return None

        # Uniformly sample down to CLIP_LENGTH when a video yields > 16 frames
        if len(valid_crops) > self.CLIP_LENGTH:
            sample_idxs = np.linspace(0, len(valid_crops) - 1, self.CLIP_LENGTH, dtype=int)
            valid_crops = [valid_crops[i] for i in sample_idxs]

        frames = []
        for crop in valid_crops:
            # BGR -> RGB, resize with INTER_LINEAR matching training scripts, scale [0, 1]
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, self.INPUT_SIZE, interpolation=cv2.INTER_LINEAR)
            arr = resized.astype(np.float32) / 255.0
            frames.append(arr)

        # Stack: (T, H, W, C) -> transpose -> (T, C, H, W)
        clip = np.stack(frames, axis=0)
        clip = clip.transpose(0, 3, 1, 2)

        # (T, C, H, W) -> unsqueeze -> (1, T, C, H, W) -> permute -> (1, C, T, H, W)
        tensor = torch.from_numpy(clip).unsqueeze(0).permute(0, 2, 1, 3, 4)
        return tensor.to(self.device)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_clip(self, face_crops):
        """
        Predict deepfake probability from a temporal clip of face crops.

        Args:
            face_crops: list of BGR numpy arrays (ordered face crops,
                        all from the SAME tracked person)

        Returns:
            dict with fake_probability, real_probability, label,
                 confidence, model, demo_mode, clip_length, frames_used
        """
        frames_used = len(face_crops) if face_crops else 0

        if self.demo_mode:
            return self._demo_result(frames_used)

        if not _TORCH_AVAILABLE or self.model is None:
            return self._demo_result(frames_used)

        try:
            tensor = self._preprocess_clip(face_crops)
            if tensor is None:
                return self._demo_result(frames_used)

            with torch.no_grad():
                logits = self.model(tensor)    # (1, 1)
                prob = torch.sigmoid(logits).item()

            # Convention matching train_phase10g/10m: label 1.0 = REAL, label 0.0 = FAKE
            real_prob = float(np.clip(prob, 0.0, 1.0))
            fake_prob = 1.0 - real_prob
            label = "FAKE" if fake_prob >= self.THRESHOLD else "REAL"
            confidence = abs(fake_prob - 0.5) * 2.0  # 0=uncertain, 1=certain

            return {
                "fake_probability": round(fake_prob, 6),
                "real_probability": round(real_prob, 6),
                "label": label,
                "confidence": round(confidence, 6),
                "model": "ftcn",
                "demo_mode": False,
                "clip_length": self.CLIP_LENGTH,
                "frames_used": frames_used,
            }

        except Exception as e:
            logger.exception("[FTCN] Inference failed: %s", e)
            return self._demo_result(frames_used)

    def predict_person_video(self, face_crops_by_person):
        """
        Predict deepfake probability for each tracked person.

        Args:
            face_crops_by_person: dict {track_id: [crop_1, crop_2, ...]}

        Returns:
            dict {track_id: predict_clip_result}
        """
        return {
            track_id: self.predict_clip(crops)
            for track_id, crops in face_crops_by_person.items()
        }

    # ------------------------------------------------------------------
    # Info / Demo
    # ------------------------------------------------------------------

    def get_model_info(self):
        return {
            "model_name": "FTCN",
            "architecture": "3D ResNet-18 temporal backbone + classification head",
            "framework": "PyTorch",
            "device": self.device,
            "model_loaded": self.model is not None,
            "demo_mode": self.demo_mode,
            "model_path": self.weights_path,
            "input_shape": f"(1, 3, {self.CLIP_LENGTH}, {self.INPUT_SIZE[1]}, {self.INPUT_SIZE[0]})",
            "clip_length": self.CLIP_LENGTH,
            "threshold": self.THRESHOLD,
            "model_convention": "REAL_PROBABILITY",
            "preprocessing": "BGR->RGB, resize 112x112, /255.0 [0,1]",
            "weights_source": (
                "No deepfake weights available - using architecture only. "
                "DeepfakeBench v1.0.3 does not include FTCN pretrained deepfake weights."
                if self.demo_mode else self.weights_path
            ),
        }

    def _demo_result(self, frames_used=0):
        return {
            "fake_probability": None,
            "real_probability": None,
            "label": "DEMO",
            "confidence": 0.0,
            "model": "ftcn",
            "demo_mode": True,
            "clip_length": self.CLIP_LENGTH,
            "frames_used": frames_used,
            "message": (
                "FTCN is in demo_mode - no deepfake-trained weights loaded. "
                "Result is not used in final verdict."
            ),
        }


_ftcn_instances = {}
_ftcn_lock = threading.Lock()


def get_ftcn_detector(weights_path=None):
    """Return a cached singleton FTCNDetector per weights path so uploads avoid reloading 133 MB."""
    key = os.path.abspath(weights_path) if weights_path else None
    if key not in _ftcn_instances:
        with _ftcn_lock:
            if key not in _ftcn_instances:
                _ftcn_instances[key] = FTCNDetector(weights_path=weights_path)
    return _ftcn_instances[key]
