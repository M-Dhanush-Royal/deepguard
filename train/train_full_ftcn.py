"""
DeepGuard — Complete-Dataset FTCN 3D ResNet-18 Training Pipeline (v2)
====================================================================
Extracts YuNet 0.15-margin 16-frame clips across ALL leak-free FF++ videos:
  - Train videos: ALL 100 real + 100 fake non-protected FF++ videos (3 clips/video = ~600 clips:
    both short-stride temporal clips AND full-video sparse clips matching analyze_video_v2)
  - Val videos:   ALL 21 real + 21 fake split_v3/validation videos (2 clips/video = ~84 clips)
  - Test videos:  ALL 23 real + 23 fake split_v3/test videos STRICTLY HELD OUT for final OOD evaluation
  - Protected:    regression_manifest.json 6 identities permanently excluded from train & val

Caches extracted clips in scratch/artifacts to avoid re-decoding video across restarts.
Trains _FTCNModel (Stage 1: temporal head warmup, Stage 2: layer4 + temporal head fine-tuning)
selecting checkpoint by unseen-identity validation ROC-AUC.

Saves:
  models/saved/ftcn/ftcn_deepfake_v2.pth
  reports/full_ftcn_v2_training.json
"""

import os
import sys
import glob
import json
import time
import random
import logging

import cv2
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

FFPP_REAL = os.path.join(BASE_DIR, "dataset", "ffpp", "original_sequences", "youtube", "c23", "videos")
FFPP_FAKE = os.path.join(BASE_DIR, "dataset", "ffpp", "manipulated_sequences", "Deepfakes", "c23", "videos")
SPLIT_V3 = os.path.join(BASE_DIR, "dataset", "split_v3")
MANIFEST_PATH = os.path.join(BASE_DIR, "regression_manifest.json")
FTCN_DIR = os.path.join(BASE_DIR, "models", "saved", "ftcn")
CANDIDATE_WEIGHTS = os.path.join(FTCN_DIR, "ftcn_deepfake_v2.pth")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
CACHE_PATH = os.path.join(BASE_DIR, "dataset", "ftcn_full_clips_cache.npz")

CLIP_LEN = 16
INPUT_SIZE = (112, 112)
BATCH_SIZE = 8
STAGE1_EPOCHS = 4
STAGE2_EPOCHS = 6


def load_split_videos():
    """Return train/val/test video paths partitioned identically to split_v3 (excluding protected)."""
    protected = set()
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, encoding="utf-8") as f:
            protected = {str(x) for x in json.load(f).get("protected_identity_ids", [])}

    def _split_srcs(split_name, cls):
        out = set()
        folder = os.path.join(SPLIT_V3, split_name, cls)
        for p in glob.glob(os.path.join(folder, "*.jpg")):
            name = os.path.splitext(os.path.basename(p))[0]
            out.add(name.replace("face_", "").split("_frame_")[0])
        return out

    splits = {"train": [], "val": [], "test": []}
    for cls, video_dir, lbl in [("real", FFPP_REAL, 1.0), ("fake", FFPP_FAKE, 0.0)]:
        val_s = _split_srcs("validation", cls)
        test_s = _split_srcs("test", cls)
        for fname in sorted(os.listdir(video_dir)):
            if not fname.lower().endswith(".mp4"):
                continue
            stem = os.path.splitext(fname)[0]
            if any(p in protected for p in stem.split("_")):
                continue
            full = os.path.join(video_dir, fname)
            if stem in val_s:
                splits["val"].append((full, lbl, stem))
            elif stem in test_s:
                splits["test"].append((full, lbl, stem))
            else:
                splits["train"].append((full, lbl, stem))

    logger.info(
        "FTCN video split | train=%d | val=%d | test=%d",
        len(splits["train"]), len(splits["val"]), len(splits["test"]),
    )
    return splits


def extract_clips_from_video(video_path, detector, n_clips=3):
    """Extract dense + sparse whole-video YuNet (0.15 margin) 16-frame clips with sequential reads."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < CLIP_LEN + 2:
        cap.release()
        return []

    # Define desired frame index sets cleanly:
    # clip 0: evenly across whole video (matches analyze_video_v2)
    # clip 1..n-1: local stride-2 windows at ~25% and ~65% of video
    clip_specs = [list(np.linspace(2, max(2, total - 3), CLIP_LEN, dtype=int))]
    if n_clips >= 2:
        s1 = max(0, min(total - CLIP_LEN * 2 - 2, int(total * 0.22)))
        clip_specs.append([s1 + i * 2 for i in range(CLIP_LEN)])
    if n_clips >= 3:
        s2 = max(0, min(total - CLIP_LEN * 2 - 2, int(total * 0.62)))
        clip_specs.append([s2 + i * 2 for i in range(CLIP_LEN)])

    needed = sorted({int(fi) for spec in clip_specs for fi in spec})
    needed_set = set(needed)
    max_fi = needed[-1] if needed else 0

    frame_map = {}
    fi = 0
    while fi <= max_fi:
        if fi not in needed_set:
            if not cap.grab():
                break
            fi += 1
            continue
        ok, frame = cap.read()
        if ok and frame is not None:
            frame_map[fi] = frame
        fi += 1
    cap.release()

    clips = []
    last_bbox = None
    for spec in clip_specs:
        crops = []
        valid = True
        for k, f_idx in enumerate(spec):
            frame = frame_map.get(int(f_idx))
            if frame is None:
                valid = False
                break
            # Detect via YuNet every frame on sparse full-video clips, or every 2nd frame on stride-2 local clips
            is_sparse = (int(spec[-1]) - int(spec[0])) > CLIP_LEN * 3
            if k % 2 == 0 or is_sparse or last_bbox is None:
                dets = detector.detect(frame)
                if dets:
                    d = max(dets, key=lambda z: z["area"])
                    last_bbox = [int(v) for v in d["bbox"]]
            if last_bbox is None:
                valid = False
                break
            x, y, w, h = last_bbox
            mg = int(max(w, h) * 0.15)
            x1 = max(0, x - mg)
            y1 = max(0, y - mg)
            x2 = min(frame.shape[1], x + w + mg)
            y2 = min(frame.shape[0], y + h + mg)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0 or min(crop.shape[:2]) < 30:
                valid = False
                break
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crops.append(cv2.resize(rgb, INPUT_SIZE, interpolation=cv2.INTER_LINEAR))
        if valid and len(crops) == CLIP_LEN:
            clips.append(np.stack(crops, axis=0))  # (16, 112, 112, 3) uint8 RGB
    return clips


def build_or_load_clips(splits):
    if os.path.exists(CACHE_PATH):
        logger.info("Loading cached FTCN clips from %s", CACHE_PATH)
        d = np.load(CACHE_PATH)
        return (
            d["X_train"], d["y_train"],
            d["X_val"], d["y_val"],
            d["X_test"], d["y_test"],
        )

    from models.face_detector import MultiFaceDetector
    detector = MultiFaceDetector(score_threshold=0.70, min_face_size=30, max_faces=5)

    def _run_split(items, n_clips, name):
        xs, ys = [], []
        t0 = time.time()
        for i, (vp, lbl, _) in enumerate(items, 1):
            clips = extract_clips_from_video(vp, detector, n_clips=n_clips)
            for c in clips:
                xs.append(c)
                ys.append(lbl)
            if i % 25 == 0 or i == len(items):
                logger.info("  [%s] %d/%d videos -> %d clips (%.1fs)", name, i, len(items), len(xs), time.time() - t0)
        return np.asarray(xs, dtype=np.uint8), np.asarray(ys, dtype=np.float32)

    X_tr, y_tr = _run_split(splits["train"], n_clips=3, name="TRAIN")
    X_va, y_va = _run_split(splits["val"], n_clips=2, name="VAL")
    X_te, y_te = _run_split(splits["test"], n_clips=2, name="TEST")

    np.savez(CACHE_PATH, X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va, X_test=X_te, y_test=y_te)
    logger.info("Saved FTCN clip cache -> %s", CACHE_PATH)
    return X_tr, y_tr, X_va, y_va, X_te, y_te


def augment_clip_batch(xb):
    """Clip-consistent horizontal flip + exposure jitter in [0, 1] float32 RGB."""
    # xb: (B, 3, T, H, W)
    import torch
    if random.random() < 0.5:
        xb = torch.flip(xb, dims=[4])
    if random.random() < 0.6:
        scale = random.uniform(0.82, 1.18)
        shift = random.uniform(-0.08, 0.08)
        xb = torch.clamp(xb * scale + shift, 0.0, 1.0)
    return xb


def to_tensor_ncthw(X_uint8):
    # (N, T, H, W, 3) uint8 RGB -> (N, 3, T, H, W) float32 [0, 1]
    arr = X_uint8.astype(np.float32) / 255.0
    return arr.transpose(0, 4, 1, 2, 3)


def main():
    import torch
    import torch.nn as nn
    import torchvision.models.video as vm
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.metrics import roc_auc_score, accuracy_score

    torch.manual_seed(SEED)
    t0 = time.time()
    os.makedirs(FTCN_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    splits = load_split_videos()
    X_tr_u8, y_tr, X_va_u8, y_va, X_te_u8, y_te = build_or_load_clips(splits)
    logger.info(
        "FTCN Clips Ready | Train=%d (real=%d fake=%d) | Val=%d | Test=%d",
        len(X_tr_u8), int(y_tr.sum()), int((1 - y_tr).sum()), len(X_va_u8), len(X_te_u8),
    )

    tr_dl = DataLoader(
        TensorDataset(torch.from_numpy(to_tensor_ncthw(X_tr_u8)), torch.from_numpy(y_tr).unsqueeze(1)),
        batch_size=BATCH_SIZE, shuffle=True, drop_last=False,
    )
    va_dl = DataLoader(
        TensorDataset(torch.from_numpy(to_tensor_ncthw(X_va_u8)), torch.from_numpy(y_va).unsqueeze(1)),
        batch_size=BATCH_SIZE, shuffle=False,
    )
    te_dl = DataLoader(
        TensorDataset(torch.from_numpy(to_tensor_ncthw(X_te_u8)), torch.from_numpy(y_te).unsqueeze(1)),
        batch_size=BATCH_SIZE, shuffle=False,
    )

    from models.ftcn_detector import _FTCNModel
    try:
        model = _FTCNModel(use_pretrained=True).to("cpu")
    except Exception:
        model = _FTCNModel(use_pretrained=False).to("cpu")
    # If Torch cache wasn't reachable, load exact Kinetics-400 r3d_18 backbone directly from local checkpoint
    orig_pth = os.path.join(FTCN_DIR, "ftcn_deepfake.pth")
    if os.path.exists(orig_pth):
        ckpt_orig = torch.load(orig_pth, map_location="cpu", weights_only=False)
        sd_orig = ckpt_orig.get("model", ckpt_orig) if isinstance(ckpt_orig, dict) else ckpt_orig
        bb_state = {k: v for k, v in sd_orig.items() if not k.startswith("head.")}
        if bb_state:
            model.load_state_dict(bb_state, strict=False)
            logger.info("Loaded Kinetics r3d_18 backbone weights cleanly from local %s (%d keys)",
                        os.path.basename(orig_pth), len(bb_state))

    def eval_loader(dl):
        model.eval()
        probs, ys = [], []
        vl = 0.0
        crit_eval = nn.BCEWithLogitsLoss()
        with torch.no_grad():
            for xb, yb in dl:
                logits = model(xb)
                vl += crit_eval(logits, yb).item() * len(yb)
                probs.append(torch.sigmoid(logits).squeeze(1).numpy())
                ys.append(yb.squeeze(1).numpy())
        p = np.concatenate(probs)
        y = np.concatenate(ys)
        return {
            "loss": round(vl / max(1, len(y)), 4),
            "acc": round(float(accuracy_score(y > 0.5, p >= 0.5)), 4),
            "auc": round(float(roc_auc_score(y, p)), 4),
            "real_mean": round(float(np.mean(p[y > 0.5])), 4),
            "fake_mean": round(float(np.mean(p[y <= 0.5])), 4),
        }

    crit = nn.BCEWithLogitsLoss()
    best_val_auc = -1.0
    history = []

    def run_epochs(n_ep, lr, unfreeze_layer4, stage_name):
        nonlocal best_val_auc
        for p in model.parameters():
            p.requires_grad = False
        for p in model.head.parameters():
            p.requires_grad = True
        if unfreeze_layer4:
            for p in model.layer4.parameters():
                p.requires_grad = True

        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=lr * 0.1)

        logger.info("=== FTCN %s (%d epochs, trainable=%d params) ===",
                    stage_name, n_ep, sum(p.numel() for p in params))
        for ep in range(1, n_ep + 1):
            model.train()
            tr_loss = 0.0
            for xb, yb in tr_dl:
                xb_aug = augment_clip_batch(xb)
                opt.zero_grad()
                loss = crit(model(xb_aug), yb)
                loss.backward()
                opt.step()
                tr_loss += loss.item() * len(yb)
            sched.step()
            avg_tr = tr_loss / max(1, len(X_tr_u8))
            vm_res = eval_loader(va_dl)
            history.append({"stage": stage_name, "epoch": ep, "tr_loss": round(avg_tr, 4), **vm_res})
            logger.info(
                "%s Ep %d/%d | tr_loss=%.4f | val_loss=%.4f | val_acc=%.1f%% | val_auc=%.4f",
                stage_name, ep, n_ep, avg_tr, vm_res["loss"], vm_res["acc"] * 100, vm_res["auc"],
            )
            if vm_res["auc"] > best_val_auc:
                best_val_auc = vm_res["auc"]
                torch.save(
                    {
                        "epoch": ep,
                        "stage": stage_name,
                        "model": model.state_dict(),
                        "val_loss": vm_res["loss"],
                        "val_acc": vm_res["acc"],
                        "val_auc": vm_res["auc"],
                    },
                    CANDIDATE_WEIGHTS,
                )
                logger.info("  -> Saved improved FTCN checkpoint (val_auc=%.4f)", best_val_auc)

    run_epochs(STAGE1_EPOCHS, lr=5e-4, unfreeze_layer4=False, stage_name="Stage1_Head")
    run_epochs(STAGE2_EPOCHS, lr=6e-5, unfreeze_layer4=True, stage_name="Stage2_Layer4")

    # Reload best weights and evaluate on held-out test set
    best_state = torch.load(CANDIDATE_WEIGHTS, map_location="cpu", weights_only=False)
    model.load_state_dict(best_state["model"])
    val_final = eval_loader(va_dl)
    test_final = eval_loader(te_dl)

    report = {
        "weights_path": CANDIDATE_WEIGHTS,
        "duration_seconds": round(time.time() - t0, 1),
        "clips": {"train": int(len(X_tr_u8)), "val": int(len(X_va_u8)), "test": int(len(X_te_u8))},
        "best_val": val_final,
        "ood_test": test_final,
        "history": history,
    }
    report_path = os.path.join(REPORTS_DIR, "full_ftcn_v2_training.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("FTCN v2 complete in %.1fs | Val=%s | OOD Test=%s", time.time() - t0, val_final, test_final)


if __name__ == "__main__":
    main()
