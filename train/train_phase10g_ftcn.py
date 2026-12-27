"""
DeepGuard -- Phase 10G: FTCN Head Fine-Tuning on FF++ Temporal Clips
======================================================================
Strategy:
  1. Use Kinetics-400 pretrained r3d_18 as frozen backbone (motion features)
  2. Fine-tune only the _TemporalHead on 16-frame face-crop clips from FF++
  3. Save to models/saved/ftcn/ftcn_deepfake.pth
  4. This activates FTCNDetector (demo_mode=False)

The Kinetics backbone captures temporal motion patterns;
the head learns to map those patterns to fake/real probability.

Clip extraction:
  - For each FF++ video (real + fake), sample 16 consecutive face frames
  - Multiple clips per video (step=8 for overlap)
  - Skip if face detection fails for any frame
"""

import os, sys, json, glob, random, logging, datetime
import numpy as np, cv2

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR    = os.path.join(BASE_DIR, "models", "saved", "advanced")
FTCN_DIR     = os.path.join(BASE_DIR, "models", "saved", "ftcn")
FTCN_OUT     = os.path.join(FTCN_DIR, "ftcn_deepfake.pth")
FFPP_REAL    = os.path.join(BASE_DIR, "dataset", "ffpp", "original_sequences", "youtube", "c23", "videos")
FFPP_FAKE    = os.path.join(BASE_DIR, "dataset", "ffpp", "manipulated_sequences", "Deepfakes", "c23", "videos")
MANIFEST     = os.path.join(BASE_DIR, "regression_manifest.json")
REPORTS      = os.path.join(BASE_DIR, "reports")

CLIP_LEN     = 16       # frames per clip
INPUT_SIZE   = (112, 112)  # spatial size for r3d_18
BATCH_SIZE   = 8        # small due to 3D conv memory
EPOCHS       = 30
LR           = 1e-4
CLIP_STEP    = 8        # overlap between clips
MAX_CLIPS_PER_VIDEO = 10

os.makedirs(FTCN_DIR, exist_ok=True)


def load_protected():
    if not os.path.exists(MANIFEST):
        return set()
    with open(MANIFEST) as f:
        m = json.load(f)
    return set(str(x) for x in m.get("protected_identity_ids", []))


# ─────────────────────────────────────────────────────────
# Clip extraction from FF++ videos
# ─────────────────────────────────────────────────────────

def extract_clips_from_video(video_path, label, max_clips=MAX_CLIPS_PER_VIDEO):
    """
    Extract overlapping 16-frame clips of face crops from a video.
    Returns list of (clip_array, label) where clip_array is (16, H, W, 3) BGR float32.
    """
    sys.path.insert(0, BASE_DIR)
    from models.face_detector import MultiFaceDetector
    detector = MultiFaceDetector()

    cap = cv2.VideoCapture(video_path)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n_frames < CLIP_LEN:
        cap.release()
        return []

    # Sample frame indices
    all_frames = []
    for fi in range(n_frames):
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        all_frames.append(frame)
    cap.release()

    if len(all_frames) < CLIP_LEN:
        return []

    clips = []
    # Extract face crops for every frame first
    face_crops = []
    for frame in all_frames:
        faces = detector.detect(frame)
        if faces:
            face = sorted(faces, key=lambda f: f['area'], reverse=True)[0]
            x, y, w, h = [int(v) for v in face['bbox']]
            mg = int(max(w, h) * 0.15)
            x1 = max(0, x - mg); y1 = max(0, y - mg)
            x2 = min(frame.shape[1], x + w + mg)
            y2 = min(frame.shape[0], y + h + mg)
            crop = frame[y1:y2, x1:x2]
            if crop.size > 0 and min(crop.shape[:2]) >= 30:
                crop = cv2.resize(crop, INPUT_SIZE, interpolation=cv2.INTER_LINEAR)
                face_crops.append(crop.astype(np.float32))
            else:
                face_crops.append(None)
        else:
            face_crops.append(None)

    # Slide window over face_crops to extract clips
    n = len(face_crops)
    for start in range(0, n - CLIP_LEN + 1, CLIP_STEP):
        window = face_crops[start:start + CLIP_LEN]
        if any(c is None for c in window):
            continue  # Skip if any frame missed a face
        clip = np.stack(window)  # (16, H, W, 3)
        clips.append((clip, label))
        if len(clips) >= max_clips:
            break

    return clips


def build_clip_dataset(protected):
    """Extract all clips from FF++ real and fake videos."""
    clips_real, clips_fake = [], []

    logger.info("Extracting clips from FF++ REAL videos...")
    real_vids = sorted(glob.glob(os.path.join(FFPP_REAL, "*.mp4")))
    for vpath in real_vids:
        stem = os.path.basename(vpath).replace(".mp4", "").split("_")[0]
        if stem in protected:
            continue
        try:
            clips = extract_clips_from_video(vpath, label=1.0)
            clips_real.extend(clips)
            if clips:
                logger.debug("  real %s: %d clips", os.path.basename(vpath), len(clips))
        except Exception as e:
            logger.warning("  SKIP real %s: %s", os.path.basename(vpath), e)

    logger.info("  Real clips: %d", len(clips_real))

    logger.info("Extracting clips from FF++ FAKE videos...")
    fake_vids = sorted(glob.glob(os.path.join(FFPP_FAKE, "*.mp4")))
    for vpath in fake_vids:
        stem = os.path.basename(vpath).replace(".mp4", "").split("_")[0]
        if stem in protected:
            continue
        try:
            clips = extract_clips_from_video(vpath, label=0.0)
            clips_fake.extend(clips)
            if clips:
                logger.debug("  fake %s: %d clips", os.path.basename(vpath), len(clips))
        except Exception as e:
            logger.warning("  SKIP fake %s: %s", os.path.basename(vpath), e)

    logger.info("  Fake clips: %d", len(clips_fake))
    return clips_real, clips_fake


# ─────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────

def train_ftcn_head(clips_real, clips_fake):
    """Fine-tune only the temporal head using Kinetics-pretrained r3d_18 backbone."""
    try:
        import torch
        import torch.nn as nn
        import torchvision.models.video as vm
        from torch.utils.data import DataLoader, TensorDataset
        from sklearn.model_selection import train_test_split
    except ImportError as e:
        logger.error("PyTorch not available: %s", e)
        return False

    # ── Prepare data ────────────────────────────────────
    all_clips = clips_real + clips_fake
    random.shuffle(all_clips)
    X = np.stack([c[0] for c in all_clips])   # (N, 16, H, W, 3) BGR float32
    y = np.array([c[1] for c in all_clips], dtype=np.float32)

    logger.info("Total clips: %d (real=%d, fake=%d)", len(X), int(y.sum()), int((1-y).sum()))

    # Convert BGR → RGB, normalize [0,255] → [0,1], reshape to (N, 3, T, H, W)
    X = X[..., ::-1].copy()   # BGR→RGB
    X = X / 255.0
    X = X.transpose(0, 4, 1, 2, 3).astype(np.float32)   # (N, 3, T, H, W)

    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.15,
                                                  random_state=42, stratify=(y>0.5))

    X_tr_t  = torch.FloatTensor(X_tr)
    y_tr_t  = torch.FloatTensor(y_tr).unsqueeze(1)
    X_val_t = torch.FloatTensor(X_val)
    y_val_t = torch.FloatTensor(y_val).unsqueeze(1)

    tr_ds  = TensorDataset(X_tr_t, y_tr_t)
    val_ds = TensorDataset(X_val_t, y_val_t)
    tr_dl  = DataLoader(tr_ds,  batch_size=BATCH_SIZE, shuffle=True,  drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    logger.info("Train: %d clips | Val: %d clips", len(X_tr), len(X_val))

    # ── Build model ─────────────────────────────────────
    # Load Kinetics-pretrained r3d_18 backbone
    logger.info("Loading Kinetics-pretrained r3d_18 backbone...")
    backbone = vm.r3d_18(weights=vm.R3D_18_Weights.DEFAULT)

    # Remove original fc layer
    backbone.fc = nn.Identity()

    # Freeze ALL backbone layers — only train head
    for p in backbone.parameters():
        p.requires_grad = False

    # Temporal classification head
    head = nn.Sequential(
        nn.AdaptiveAvgPool3d(1),
        nn.Flatten(),
        nn.Dropout(0.5),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 1),
    )

    class FTCNFull(nn.Module):
        def __init__(self, backbone, head):
            super().__init__()
            self.backbone = backbone
            self.head = head

        def forward(self, x):
            # backbone returns (B, 512, T', H', W') feature map
            feat = self.backbone.stem(x)
            feat = self.backbone.layer1(feat)
            feat = self.backbone.layer2(feat)
            feat = self.backbone.layer3(feat)
            feat = self.backbone.layer4(feat)
            return self.head(feat)

    model = FTCNFull(backbone, head)
    device = "cpu"
    model = model.to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    logger.info("Trainable params: %d / %d", trainable, total)

    # ── Optimizer ───────────────────────────────────────
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    patience_counter = 0
    PATIENCE = 8

    # ── Training loop ────────────────────────────────────
    for epoch in range(1, EPOCHS + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in tr_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item()
        scheduler.step()

        model.eval()
        val_loss = 0.0; correct = 0; total_n = 0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                val_loss += criterion(pred, yb).item()
                preds_bin = (torch.sigmoid(pred) >= 0.5).float()
                correct  += (preds_bin == yb).sum().item()
                total_n  += len(yb)

        avg_tr  = tr_loss / max(1, len(tr_dl))
        avg_val = val_loss / max(1, len(val_dl))
        acc     = correct / max(1, total_n) * 100
        logger.info("Epoch %2d/%d  tr_loss=%.4f  val_loss=%.4f  val_acc=%.1f%%",
                    epoch, EPOCHS, avg_tr, avg_val, acc)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
            # ----------------------------------------------------------------
            # Save weights in _FTCNModel-compatible format.
            #
            # FTCNFull state_dict has keys like:
            #   "backbone.stem.0.weight", "head.0.weight", ...
            # _FTCNModel (used at inference) has keys like:
            #   "stem.0.weight", "layer1.0.conv1.weight", "head.fc.weight", ...
            #
            # Strategy: strip the "backbone." prefix from backbone keys so
            # they match _FTCNModel's stem/layer*/head keys, and remap the
            # flat Sequential head to _FTCNModel._TemporalHead keys.
            # ----------------------------------------------------------------
            full_sd = model.state_dict()
            mapped = {}
            # Backbone keys: "backbone.stem.*" -> "stem.*", etc.
            for k, v in full_sd.items():
                if k.startswith("backbone."):
                    new_k = k[len("backbone."):]
                    mapped[new_k] = v
            # Head keys: FTCNFull uses Sequential with positional indices:
            #   head.0 = AdaptiveAvgPool3d  (no params)
            #   head.1 = Flatten            (no params)
            #   head.2 = Dropout(0.5)       (no params)
            #   head.3 = Linear(512, 256)   -> head.fc1.weight / head.fc1.bias
            #   head.4 = ReLU               (no params)
            #   head.5 = Dropout(0.3)       (no params)
            #   head.6 = Linear(256, 1)     -> head.fc2.weight / head.fc2.bias
            head_map = {
                "head.3.weight": "head.fc1.weight",
                "head.3.bias":   "head.fc1.bias",
                "head.6.weight": "head.fc2.weight",
                "head.6.bias":   "head.fc2.bias",
            }
            for k, v in full_sd.items():
                if k in head_map:
                    mapped[head_map[k]] = v
            # Also carry through any head keys not in map (e.g. BatchNorm)
            for k, v in full_sd.items():
                if k.startswith("head.") and k not in head_map:
                    if k not in mapped:
                        mapped[k] = v

            state = {
                "epoch": epoch,
                "model": mapped,
                "val_loss": avg_val,
                "val_acc": acc,
            }
            torch.save(state, FTCN_OUT)
            logger.info("  -> Saved best model (val_loss=%.4f, %d keys)", avg_val, len(mapped))
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                logger.info("Early stopping at epoch %d", epoch)
                break

    logger.info("Best val_loss: %.4f, saved: %s", best_val_loss, FTCN_OUT)
    return True


# ─────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────

def main():
    logger.info("=" * 60)
    logger.info("DEEPGUARD PHASE 10G -- FTCN HEAD FINE-TUNING")
    logger.info("=" * 60)
    ts = datetime.datetime.utcnow().isoformat()

    protected = load_protected()
    logger.info("Protected IDs: %s", protected)

    logger.info("\n[1] Extracting temporal clips from FF++ videos")
    clips_real, clips_fake = build_clip_dataset(protected)

    if not clips_real and not clips_fake:
        logger.error("No clips extracted — check FF++ paths and face detector.")
        return

    logger.info("\n[2] Fine-tuning FTCN head")
    ok = train_ftcn_head(clips_real, clips_fake)
    if not ok:
        logger.error("FTCN training failed.")
        return

    logger.info("\n[3] Verify FTCNDetector loads in production mode")
    try:
        from models.ftcn_detector import FTCNDetector
        det = FTCNDetector(weights_path=FTCN_OUT)
        if det.demo_mode:
            logger.warning("FTCNDetector still in demo_mode after training — key mismatch?")
        else:
            logger.info("FTCNDetector activated: demo_mode=False")
    except Exception as e:
        logger.exception("FTCNDetector load failed: %s", e)

    report = {
        "phase": "10G", "timestamp": ts,
        "ftcn_weights": FTCN_OUT,
        "clips_real": len(clips_real),
        "clips_fake": len(clips_fake),
    }
    out = os.path.join(REPORTS, "phase10g_ftcn_training.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Report: %s", out)
    logger.info("Done. Restart server to activate FTCN.")

if __name__ == "__main__":
    main()
