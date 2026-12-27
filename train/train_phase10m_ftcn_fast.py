"""
DeepGuard -- Phase 10M: FTCN Head Fine-Tuning (Fast / Memory-Safe)
===================================================================
Key improvements over Phase 10G script:
  1. SEEK-based extraction: cv2.CAP_PROP_POS_FRAMES instead of loading ALL
     frames into RAM.  Memory usage drops from O(n_frames) to O(clip_len).
  2. MAX_VIDEOS_PER_CLASS = 20  =>  clip extraction finishes in ~10-15 min
     instead of 4-5 hours.
  3. MAX_CLIPS_PER_VIDEO = 5   =>  balanced, avoids one long video dominating.
  4. Identical weight-saving format as 10G -- FTCNDetector is compatible.
"""

import os, sys, json, glob, random, logging, datetime
import numpy as np, cv2

BASE_DIR  = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Paths ───────────────────────────────────────────────────────────
FTCN_DIR  = os.path.join(BASE_DIR, "models", "saved", "ftcn")
FTCN_OUT  = os.path.join(FTCN_DIR, "ftcn_deepfake.pth")
FFPP_REAL = os.path.join(BASE_DIR, "dataset", "ffpp", "original_sequences",
                         "youtube", "c23", "videos")
FFPP_FAKE = os.path.join(BASE_DIR, "dataset", "ffpp", "manipulated_sequences",
                         "Deepfakes", "c23", "videos")
MANIFEST  = os.path.join(BASE_DIR, "regression_manifest.json")
REPORTS   = os.path.join(BASE_DIR, "reports")
os.makedirs(FTCN_DIR, exist_ok=True)

# ── Hyper-parameters ────────────────────────────────────────────────
CLIP_LEN            = 16       # frames per temporal clip
INPUT_SIZE          = (112, 112)
BATCH_SIZE          = 4        # smaller: safer on CPU RAM
EPOCHS              = 30
LR                  = 1e-4
MAX_VIDEOS_PER_CLASS = 20      # key speed knob (was 144)
MAX_CLIPS_PER_VIDEO  = 5       # clips per video
CLIP_STEP            = 8       # frame step between clips
PATIENCE             = 8


# ── Protected identity loader ────────────────────────────────────────
def load_protected():
    if not os.path.exists(MANIFEST):
        return set()
    with open(MANIFEST) as f:
        m = json.load(f)
    return set(str(x) for x in m.get("protected_identity_ids", []))


# ── Seek-based (memory-safe) clip extractor ──────────────────────────
def extract_clips_seek(video_path, label, max_clips=MAX_CLIPS_PER_VIDEO):
    """
    Extract up to `max_clips` temporal clips WITHOUT loading all frames.
    Uses cv2 CAP_PROP_POS_FRAMES to seek directly to each clip start.
    Memory footprint: O(CLIP_LEN) frames at any one time.
    """
    from models.face_detector import MultiFaceDetector
    det = MultiFaceDetector()

    cap = cv2.VideoCapture(video_path)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n_frames < CLIP_LEN + 1:
        cap.release()
        return []

    # Choose clip start positions evenly spaced through the video
    max_start = n_frames - CLIP_LEN
    n_possible = max_start // CLIP_STEP + 1
    n_try = min(max_clips * 3, n_possible)   # try 3× to find valid ones
    starts = sorted(random.sample(range(0, max_start, max(1, CLIP_STEP)), min(n_try, max_start // max(1, CLIP_STEP) + 1)))

    clips = []
    for start in starts:
        if len(clips) >= max_clips:
            break
        # Seek and read CLIP_LEN frames
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        face_crops = []
        ok = True
        for _ in range(CLIP_LEN):
            ret, frame = cap.read()
            if not ret or frame is None:
                ok = False
                break
            faces = det.detect(frame)
            if not faces:
                ok = False
                break
            face = sorted(faces, key=lambda f: f['area'], reverse=True)[0]
            x, y, w, h = [int(v) for v in face['bbox']]
            mg = int(max(w, h) * 0.15)
            x1 = max(0, x - mg);  y1 = max(0, y - mg)
            x2 = min(frame.shape[1], x + w + mg)
            y2 = min(frame.shape[0], y + h + mg)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0 or min(crop.shape[:2]) < 30:
                ok = False
                break
            crop = cv2.resize(crop, INPUT_SIZE, interpolation=cv2.INTER_LINEAR)
            face_crops.append(crop.astype(np.float32))

        if ok and len(face_crops) == CLIP_LEN:
            clips.append((np.stack(face_crops), label))   # (16,H,W,3)

    cap.release()
    return clips


# ── Build dataset ────────────────────────────────────────────────────
def build_dataset(protected):
    clips_real, clips_fake = [], []

    real_vids = [v for v in sorted(glob.glob(os.path.join(FFPP_REAL, "*.mp4")))
                 if os.path.basename(v).replace(".mp4","").split("_")[0] not in protected]
    fake_vids = [v for v in sorted(glob.glob(os.path.join(FFPP_FAKE, "*.mp4")))
                 if os.path.basename(v).replace(".mp4","").split("_")[0] not in protected]

    real_vids = real_vids[:MAX_VIDEOS_PER_CLASS]
    fake_vids = fake_vids[:MAX_VIDEOS_PER_CLASS]

    logger.info("Extracting REAL clips from %d videos...", len(real_vids))
    for i, vp in enumerate(real_vids, 1):
        try:
            c = extract_clips_seek(vp, label=1.0)
            clips_real.extend(c)
            logger.info("  [%d/%d] %s -> %d clips  (total=%d)",
                        i, len(real_vids), os.path.basename(vp), len(c), len(clips_real))
        except Exception as e:
            logger.warning("  SKIP %s: %s", os.path.basename(vp), e)

    logger.info("  Real clips: %d", len(clips_real))

    logger.info("Extracting FAKE clips from %d videos...", len(fake_vids))
    for i, vp in enumerate(fake_vids, 1):
        try:
            c = extract_clips_seek(vp, label=0.0)
            clips_fake.extend(c)
            logger.info("  [%d/%d] %s -> %d clips  (total=%d)",
                        i, len(fake_vids), os.path.basename(vp), len(c), len(clips_fake))
        except Exception as e:
            logger.warning("  SKIP %s: %s", os.path.basename(vp), e)

    logger.info("  Fake clips: %d", len(clips_fake))
    return clips_real, clips_fake


# ── Training ─────────────────────────────────────────────────────────
def train(clips_real, clips_fake):
    try:
        import torch, torch.nn as nn
        import torchvision.models.video as vm
        from torch.utils.data import DataLoader, TensorDataset
        from sklearn.model_selection import train_test_split
    except ImportError as e:
        logger.error("PyTorch not available: %s", e)
        return False

    all_clips = clips_real + clips_fake
    random.shuffle(all_clips)
    X = np.stack([c[0] for c in all_clips])          # (N,16,H,W,3)
    y = np.array([c[1] for c in all_clips], dtype=np.float32)
    logger.info("Dataset: %d clips (real=%d  fake=%d)", len(X), int(y.sum()), int((1-y).sum()))

    # BGR→RGB, normalise, transpose to (N,3,T,H,W)
    X = X[..., ::-1].copy() / 255.0
    X = X.transpose(0, 4, 1, 2, 3).astype(np.float32)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=(y > 0.5))

    tr_dl  = DataLoader(TensorDataset(torch.FloatTensor(X_tr),
                                      torch.FloatTensor(y_tr).unsqueeze(1)),
                        batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_dl = DataLoader(TensorDataset(torch.FloatTensor(X_val),
                                      torch.FloatTensor(y_val).unsqueeze(1)),
                        batch_size=BATCH_SIZE, shuffle=False)

    logger.info("Train: %d  Val: %d", len(X_tr), len(X_val))

    # ── Model ──────────────────────────────────────────────────────
    logger.info("Loading Kinetics-pretrained r3d_18...")
    backbone = vm.r3d_18(weights=vm.R3D_18_Weights.DEFAULT)
    backbone.fc = nn.Identity()
    for p in backbone.parameters():
        p.requires_grad = False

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
        def __init__(self, bb, hd):
            super().__init__()
            self.backbone = bb;  self.head = hd
        def forward(self, x):
            f = self.backbone.stem(x)
            f = self.backbone.layer1(f)
            f = self.backbone.layer2(f)
            f = self.backbone.layer3(f)
            f = self.backbone.layer4(f)
            return self.head(f)

    model = FTCNFull(backbone, head).to("cpu")
    logger.info("Trainable: %d / %d params",
                sum(p.numel() for p in model.parameters() if p.requires_grad),
                sum(p.numel() for p in model.parameters()))

    opt  = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    crit  = nn.BCEWithLogitsLoss()

    best_val = float("inf")
    pat = 0

    for ep in range(1, EPOCHS + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in tr_dl:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            tr_loss += loss.item()
        sched.step()

        model.eval()
        vl = 0.0;  correct = 0;  total_n = 0
        with torch.no_grad():
            for xb, yb in val_dl:
                out = model(xb)
                vl += crit(out, yb).item()
                correct += ((torch.sigmoid(out) >= 0.5).float() == yb).sum().item()
                total_n += len(yb)

        avg_tr  = tr_loss / max(1, len(tr_dl))
        avg_val = vl / max(1, len(val_dl))
        acc     = correct / max(1, total_n) * 100
        logger.info("Epoch %2d/%d  tr=%.4f  val=%.4f  acc=%.1f%%",
                    ep, EPOCHS, avg_tr, avg_val, acc)

        if avg_val < best_val:
            best_val = avg_val;  pat = 0
            # ── Save in _FTCNModel-compatible format ───────────────
            sd = model.state_dict()
            mapped = {}
            # Strip "backbone." prefix
            for k, v in sd.items():
                if k.startswith("backbone."):
                    mapped[k[len("backbone."):]] = v
            # Remap Sequential head indices to named attributes
            head_map = {
                "head.3.weight": "head.fc1.weight",
                "head.3.bias":   "head.fc1.bias",
                "head.6.weight": "head.fc2.weight",
                "head.6.bias":   "head.fc2.bias",
            }
            for k, v in sd.items():
                if k in head_map:
                    mapped[head_map[k]] = v
                elif k.startswith("head.") and k not in head_map and k not in mapped:
                    mapped[k] = v

            torch.save({"epoch": ep, "model": mapped,
                        "val_loss": avg_val, "val_acc": acc}, FTCN_OUT)
            logger.info("  -> Saved best (val=%.4f, %d keys) -> %s",
                        avg_val, len(mapped), FTCN_OUT)
        else:
            pat += 1
            if pat >= PATIENCE:
                logger.info("Early stopping at epoch %d", ep)
                break

    logger.info("Best val_loss: %.4f", best_val)
    return True


# ── Main ─────────────────────────────────────────────────────────────
def main():
    logger.info("=" * 60)
    logger.info("DEEPGUARD PHASE 10M -- FTCN FAST TRAINING")
    logger.info("Videos/class: %d | Clips/video: %d | Epochs: %d",
                MAX_VIDEOS_PER_CLASS, MAX_CLIPS_PER_VIDEO, EPOCHS)
    logger.info("=" * 60)
    ts = datetime.datetime.utcnow().isoformat()

    protected = load_protected()
    logger.info("Protected IDs: %s", protected)

    clips_real, clips_fake = build_dataset(protected)

    if not clips_real or not clips_fake:
        logger.error("No clips extracted. Check FF++ dataset paths.")
        logger.error("  REAL: %s", FFPP_REAL)
        logger.error("  FAKE: %s", FFPP_FAKE)
        return

    ok = train(clips_real, clips_fake)
    if not ok:
        logger.error("Training failed.")
        return

    # Verify detector activates
    logger.info("\nVerifying FTCNDetector activates...")
    try:
        from models.ftcn_detector import FTCNDetector
        det = FTCNDetector(weights_path=FTCN_OUT)
        if det.demo_mode:
            logger.warning("Still in demo_mode — possible key mismatch")
        else:
            logger.info("SUCCESS: FTCNDetector demo_mode=False")
    except Exception as e:
        logger.exception("FTCNDetector load error: %s", e)

    report = {
        "phase": "10M", "timestamp": ts,
        "ftcn_weights": FTCN_OUT,
        "clips_real": len(clips_real),
        "clips_fake": len(clips_fake),
        "videos_per_class": MAX_VIDEOS_PER_CLASS,
    }
    out = os.path.join(REPORTS, "phase10m_ftcn_training.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Report: %s", out)
    logger.info("Done. Restart server to activate FTCN.")


if __name__ == "__main__":
    main()
