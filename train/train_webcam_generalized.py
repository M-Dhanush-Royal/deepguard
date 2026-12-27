"""
DeepGuard — Webcam-Robust Multi-Source Fine-Tuning (Phase 11)
==============================================================
Fine-tunes the Attention-Augmented EfficientNetB0 model on 25,000+
multi-identity face crops (split_v3/train + ffpp_extra_train YuNet crops
+ leak-free dataset/faces/) with webcam-realistic domain augmentations:
  - Indoor lighting white-balance color shifts (warm tungsten / cool LED)
  - Exposure/brightness & contrast variation
  - Dynamic framing / crop-zoom jitter
  - Webcam JPEG compression, soft-focus blur & ISO sensor noise

Zero data leakage invariant:
  - Strictly excludes ALL regression_manifest.json protected IDs
  - Strictly excludes ALL dataset/split_v3/validation IDs
  - Strictly excludes ALL dataset/split_v3/test IDs (incl. pair IDs like 672)

Saves candidate checkpoint to:
  models/saved/advanced/advanced_attention_webcam_v4.keras
and JSON evaluation report to:
  reports/webcam_v4_training.json
"""

import os
import sys
import re
import glob
import json
import time
import hashlib
import logging

import cv2
import numpy as np

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

import tensorflow as tf
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

MODEL_DIR = os.path.join(BASE_DIR, "models", "saved", "advanced")
BASE_MODEL = os.path.join(MODEL_DIR, "advanced_attention_v3.keras")
CANDIDATE_MODEL = os.path.join(MODEL_DIR, "advanced_attention_webcam_v4.keras")
MANIFEST_PATH = os.path.join(BASE_DIR, "regression_manifest.json")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

SPLIT_V3 = os.path.join(BASE_DIR, "dataset", "split_v3")
FFPP_EXTRA = os.path.join(BASE_DIR, "dataset", "ffpp_extra_train")
FACES_DIR = os.path.join(BASE_DIR, "dataset", "faces")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 8
STEPS_PER_EPOCH = 180   # 5,760 source-balanced augmented samples/epoch -> ~46,080 total
LR_MAX = 2.5e-5
LR_MIN = 1.0e-6
UNFREEZE_BACKBONE_NON_BN = 35


def load_exclusions():
    """Return protected, val, and test IDs so training never sees eval subjects."""
    protected = set()
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, encoding="utf-8") as f:
            protected = {str(x) for x in json.load(f).get("protected_identity_ids", [])}

    val_ids = set()
    test_ids = set()
    for split_name, target in [("validation", val_ids), ("test", test_ids)]:
        for cls in ("real", "fake"):
            for p in glob.glob(os.path.join(SPLIT_V3, split_name, cls, "*.jpg")):
                stem = os.path.basename(p).replace("face_", "").split("_frame_")[0]
                for part in stem.split("_"):
                    if part.isdigit():
                        target.add(part)
    return protected, val_ids, test_ids


def parse_source_id(filepath):
    """Extract video source key (e.g. '008' or '055_147') for balanced weighting."""
    name = os.path.splitext(os.path.basename(filepath))[0]
    m1 = re.match(r"^face_(.+)_frame_\d+$", name, re.IGNORECASE)
    if m1:
        return m1.group(1)
    m2 = re.match(r"^ffpp_yunet_(.+)_f\d+$", name, re.IGNORECASE)
    if m2:
        return m2.group(1)
    return name


def collect_records(folder, label, blocked_ids):
    """Collect image paths whose numeric identity components do not intersect blocked_ids."""
    if not os.path.isdir(folder):
        return []
    records = []
    for fname in sorted(os.listdir(folder)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        fpath = os.path.join(folder, fname)
        src = parse_source_id(fpath)
        id_parts = {part for part in src.split("_") if part.isdigit()}
        if id_parts & blocked_ids:
            continue
        records.append((fpath, float(label), src))
    return records


def build_datasets(protected, val_ids, test_ids):
    """Gather leak-free training pool and untouched validation/test sets."""
    blocked_all = protected | val_ids | test_ids

    train_records = []
    train_records.extend(collect_records(os.path.join(SPLIT_V3, "train", "real"), 1.0, blocked_all))
    train_records.extend(collect_records(os.path.join(SPLIT_V3, "train", "fake"), 0.0, blocked_all))
    train_records.extend(collect_records(os.path.join(FFPP_EXTRA, "real"), 1.0, blocked_all))
    train_records.extend(collect_records(os.path.join(FFPP_EXTRA, "fake"), 0.0, blocked_all))
    train_records.extend(collect_records(os.path.join(FACES_DIR, "real"), 1.0, blocked_all))
    train_records.extend(collect_records(os.path.join(FACES_DIR, "fake"), 0.0, blocked_all))

    val_records = []
    val_records.extend(collect_records(os.path.join(SPLIT_V3, "validation", "real"), 1.0, set()))
    val_records.extend(collect_records(os.path.join(SPLIT_V3, "validation", "fake"), 0.0, set()))

    test_records = []
    test_records.extend(collect_records(os.path.join(SPLIT_V3, "test", "real"), 1.0, set()))
    test_records.extend(collect_records(os.path.join(SPLIT_V3, "test", "fake"), 0.0, set()))

    # Source + class balanced sample weights so no single face identity dominates
    from collections import Counter
    counts = Counter(r[2] for r in train_records)
    mean_c = float(np.mean(list(counts.values())))
    raw_w = np.array([np.clip(mean_c / counts[r[2]], 0.25, 3.0) for r in train_records], dtype=np.float32)

    labels_arr = np.array([r[1] for r in train_records], dtype=np.float32)
    real_mask = labels_arr > 0.5
    fake_mask = ~real_mask
    if np.any(real_mask) and np.any(fake_mask):
        raw_w[real_mask] /= np.mean(raw_w[real_mask])
        raw_w[fake_mask] /= np.mean(raw_w[fake_mask])

    return train_records, raw_w, val_records, test_records


def augment_webcam_rgb(image):
    """Pure-TF RGB [0, 255] augmentation modeling live laptop webcam conditions."""
    image = tf.image.random_flip_left_right(image)

    # Indoor lighting exposure & contrast
    image = tf.image.random_brightness(image, max_delta=32.0)
    image = tf.image.random_contrast(image, lower=0.72, upper=1.35)
    image = tf.image.random_saturation(image, lower=0.72, upper=1.30)

    # White-balance color cast (warm tungsten / cool monitor glow on real faces)
    def _wb_shift(img):
        gains = tf.random.uniform([1, 1, 3], minval=0.88, maxval=1.12, dtype=tf.float32)
        return img * gains

    image = tf.cond(tf.random.uniform([]) < 0.60, lambda: _wb_shift(image), lambda: image)

    # Framing / distance zoom variation (0.82 - 1.00)
    def _crop_zoom(img):
        scale = tf.random.uniform([], minval=0.82, maxval=0.98)
        crop_sz = tf.cast(tf.cast(IMG_SIZE[0], tf.float32) * scale, tf.int32)
        cropped = tf.image.random_crop(img, size=[crop_sz, crop_sz, 3])
        return tf.image.resize(cropped, IMG_SIZE, method=tf.image.ResizeMethod.BILINEAR)

    image = tf.cond(tf.random.uniform([]) < 0.50, lambda: _crop_zoom(image), lambda: image)

    # Mild webcam soft-focus blur (3x3 depthwise filter)
    def _blur(img):
        k = tf.ones((3, 3, 1, 1), dtype=tf.float32) / 9.0
        k = tf.tile(k, [1, 1, 3, 1])
        x = tf.expand_dims(img, 0)
        x = tf.nn.depthwise_conv2d(x, k, strides=[1, 1, 1, 1], padding="SAME")
        return tf.squeeze(x, 0)

    image = tf.cond(tf.random.uniform([]) < 0.35, lambda: _blur(image), lambda: image)

    # Webcam JPEG recompression simulation
    def _jpeg(img):
        u8 = tf.cast(tf.clip_by_value(img, 0.0, 255.0), tf.uint8)
        u8 = tf.image.random_jpeg_quality(u8, min_jpeg_quality=48, max_jpeg_quality=95)
        return tf.cast(u8, tf.float32)

    image = tf.cond(tf.random.uniform([]) < 0.50, lambda: _jpeg(image), lambda: image)

    # Mild ISO sensor noise
    def _noise(img):
        return img + tf.random.normal(tf.shape(img), mean=0.0, stddev=3.5)

    image = tf.cond(tf.random.uniform([]) < 0.45, lambda: _noise(image), lambda: image)

    return tf.clip_by_value(image, 0.0, 255.0)


def make_tf_dataset(records, weights=None, augment=False, shuffle=False, repeat=False):
    paths = np.array([r[0] for r in records], dtype=str)
    labels = np.array([r[1] for r in records], dtype=np.float32)

    if weights is not None:
        ds = tf.data.Dataset.from_tensor_slices((paths, labels, weights))
    else:
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    if shuffle:
        ds = ds.shuffle(buffer_size=len(records), seed=SEED, reshuffle_each_iteration=True)
    if repeat:
        ds = ds.repeat()

    def _load(*items):
        path = items[0]
        label = items[1]
        raw = tf.io.read_file(path)
        img = tf.image.decode_image(raw, channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, IMG_SIZE, method=tf.image.ResizeMethod.BILINEAR)
        img = tf.cast(img, tf.float32)
        if augment:
            img = augment_webcam_rgb(img)
        if len(items) == 3:
            return img, label, items[2]
        return img, label

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def prepare_model(base_path):
    """Unfreeze top non-BN backbone layers + CBAM + Dense head cleanly."""
    model = tf.keras.models.load_model(base_path)

    # Freeze everything first
    for layer in model.layers:
        layer.trainable = False

    # Unfreeze CBAM + Dense head layers (keep BatchNorm frozen for stability)
    for layer in model.layers:
        if any(k in layer.name for k in ("cbam_", "head_dense", "real_probability")):
            layer.trainable = True

    # Unfreeze top N non-BN layers inside efficientnetb0_backbone
    backbone = model.get_layer("efficientnetb0_backbone")
    backbone.trainable = True
    non_bn_indices = [
        i for i, l in enumerate(backbone.layers)
        if not isinstance(l, tf.keras.layers.BatchNormalization)
    ]
    unfreeze_set = set(non_bn_indices[-UNFREEZE_BACKBONE_NON_BN:])
    for i, l in enumerate(backbone.layers):
        l.trainable = (i in unfreeze_set)

    trainable_params = int(sum(p.numpy().size for p in model.trainable_weights))
    logger.info(
        "Model ready: %s | total_params=%s | trainable_params=%s",
        os.path.basename(base_path), f"{model.count_params():,}", f"{trainable_params:,}"
    )

    total_steps = EPOCHS * STEPS_PER_EPOCH
    lr_sched = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=LR_MAX,
        decay_steps=total_steps,
        alpha=LR_MIN / LR_MAX,
    )
    opt = tf.keras.optimizers.AdamW(learning_rate=lr_sched, weight_decay=1e-4)
    model.compile(
        optimizer=opt,
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.02),
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="auc", curve="ROC"),
        ],
    )
    return model


def eval_split(model, records, desc, simulate_webcam=False):
    """Evaluate model across full records (and optional webcam domain perturbations)."""
    paths = [r[0] for r in records]
    y_true = np.array([int(r[1]) for r in records], dtype=int)

    imgs = []
    rng = np.random.default_rng(123)
    for p in paths:
        im = cv2.imread(p)
        if im is None:
            continue
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        arr = cv2.resize(rgb, IMG_SIZE, interpolation=cv2.INTER_LINEAR).astype(np.float32)
        if simulate_webcam:
            # Warm/cool cast + slight brightness + mild Gaussian blur + JPEG compression
            gains = rng.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
            arr = arr * gains + rng.uniform(-20, 20)
            arr = cv2.GaussianBlur(np.clip(arr, 0, 255).astype(np.uint8), (3, 3), 0)
            _, buf = cv2.imencode(".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 75])
            dec = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            arr = dec.astype(np.float32)
        imgs.append(arr)

    X = np.asarray(imgs, dtype=np.float32)
    y_true = y_true[:len(X)]
    preds = model.predict(X, batch_size=32, verbose=0).reshape(-1)

    metrics = {
        "n": int(len(X)),
        "roc_auc": float(roc_auc_score(y_true, preds)) if len(set(y_true)) > 1 else None,
        "mean_real_score": float(np.mean(preds[y_true == 1])) if np.any(y_true == 1) else None,
        "mean_fake_score": float(np.mean(preds[y_true == 0])) if np.any(y_true == 0) else None,
    }
    for thr_name, thr in [("0.08", 0.080), ("0.45", 0.450), ("0.50", 0.500)]:
        real_mask = y_true == 1
        fake_mask = y_true == 0
        real_rec = float(np.mean(preds[real_mask] >= thr)) if np.any(real_mask) else None
        fake_rec = float(np.mean(preds[fake_mask] < thr)) if np.any(fake_mask) else None
        bal = (real_rec + fake_rec) / 2.0 if (real_rec is not None and fake_rec is not None) else None
        metrics[f"tau_{thr_name}"] = {
            "real_acc": round(real_rec, 4) if real_rec is not None else None,
            "fake_acc": round(fake_rec, 4) if fake_rec is not None else None,
            "bal_acc": round(bal, 4) if bal is not None else None,
        }
    logger.info(
        "[%s] n=%d AUC=%s | @0.45 real=%.1f%% fake=%.1f%% bal=%.1f%% | @0.08 real=%.1f%% fake=%.1f%%",
        desc, metrics["n"],
        f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "N/A",
        (metrics["tau_0.45"]["real_acc"] or 0) * 100,
        (metrics["tau_0.45"]["fake_acc"] or 0) * 100,
        (metrics["tau_0.45"]["bal_acc"] or 0) * 100,
        (metrics["tau_0.08"]["real_acc"] or 0) * 100,
        (metrics["tau_0.08"]["fake_acc"] or 0) * 100,
    )
    return metrics


def eval_regression_videos(model, desc):
    from models.face_detector import MultiFaceDetector
    fd = MultiFaceDetector()
    vids = [
        ("REAL", "dataset/raw/real/866.mp4"),
        ("REAL", "dataset/raw/real/878.mp4"),
        ("REAL", "dataset/raw/real/481.mp4"),
        ("REAL", "dataset/raw/real/599.mp4"),
        ("FAKE", "dataset/raw/fake/866_878.mp4"),
        ("FAKE", "dataset/raw/fake/878_866.mp4"),
        ("FAKE", "dataset/raw/fake/481_469.mp4"),
        ("FAKE", "dataset/raw/fake/599_585.mp4"),
    ]
    rows = []
    ok_045 = 0
    ok_008 = 0
    for gt, rel_p in vids:
        cap = cv2.VideoCapture(os.path.join(BASE_DIR, rel_p))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idxs = np.linspace(0, max(0, n - 1), 16, dtype=int)
        crops = []
        for fi in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ret, fr = cap.read()
            if not ret or fr is None:
                continue
            dets = fd.detect(fr)
            if not dets:
                continue
            d = max(dets, key=lambda z: z["area"])
            x, y, w, h = [int(v) for v in d["bbox"]]
            mg = int(max(w, h) * 0.15)
            c = fr[max(0, y - mg):min(fr.shape[0], y + h + mg), max(0, x - mg):min(fr.shape[1], x + w + mg)]
            if c.size and min(c.shape[:2]) >= 30:
                rgb = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
                crops.append(cv2.resize(rgb, IMG_SIZE, interpolation=cv2.INTER_LINEAR).astype(np.float32))
        cap.release()
        mean_real = float(np.mean(model.predict(np.asarray(crops, dtype=np.float32), batch_size=16, verbose=0).reshape(-1)))
        pred_045 = "REAL" if mean_real > 0.45 else "FAKE"
        pred_008 = "REAL" if mean_real >= 0.080 else "FAKE"
        if pred_045 == gt:
            ok_045 += 1
        if pred_008 == gt:
            ok_008 += 1
        rows.append({
            "file": os.path.basename(rel_p),
            "gt": gt,
            "mean_real": round(mean_real, 4),
            "mean_fake": round(1.0 - mean_real, 4),
            "ok_045": pred_045 == gt,
            "ok_008": pred_008 == gt,
        })
    logger.info("[%s] Protected 8-video regression: @0.45=%d/8 | @0.08=%d/8", desc, ok_045, ok_008)
    for r in rows:
        logger.info("   %-12s GT=%-4s real=%.4f (@0.45:%s @0.08:%s)", r["file"], r["gt"], r["mean_real"], r["ok_045"], r["ok_008"])
    return {"ok_045": ok_045, "ok_008": ok_008, "rows": rows}


def main():
    t0 = time.time()
    os.makedirs(REPORTS_DIR, exist_ok=True)
    protected, val_ids, test_ids = load_exclusions()
    train_records, train_weights, val_records, test_records = build_datasets(protected, val_ids, test_ids)

    n_real_tr = sum(1 for r in train_records if r[1] > 0.5)
    n_fake_tr = len(train_records) - n_real_tr
    logger.info(
        "Dataset summary | Train=%d (real=%d, fake=%d) | Val=%d | Test=%d",
        len(train_records), n_real_tr, n_fake_tr, len(val_records), len(test_records)
    )

    train_ds = make_tf_dataset(train_records, weights=train_weights, augment=True, shuffle=True, repeat=True)
    # Deterministic balanced validation subset for fast per-epoch checkpointing (full val & test evaluated after fit)
    val_real = [r for r in val_records if r[1] > 0.5]
    val_fake = [r for r in val_records if r[1] <= 0.5]
    val_fast = [x for pair in zip(val_real[::2], val_fake[::2]) for x in pair]
    val_ds = make_tf_dataset(val_fast, augment=False, shuffle=False, repeat=False)

    model = prepare_model(BASE_MODEL)

    ckpt = tf.keras.callbacks.ModelCheckpoint(
        CANDIDATE_MODEL,
        monitor="val_auc",
        mode="max",
        save_best_only=True,
        verbose=1,
    )
    early = tf.keras.callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=4,
        restore_best_weights=True,
        verbose=1,
    )

    hist = model.fit(
        train_ds,
        steps_per_epoch=STEPS_PER_EPOCH,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[ckpt, early],
        verbose=1,
    )

    best_model = tf.keras.models.load_model(CANDIDATE_MODEL)
    logger.info("\n=== EVALUATING CANDIDATE MODEL ON FULL HELD-OUT SPLITS ===")
    val_metrics = eval_split(best_model, val_records, "v4-val")
    test_metrics = eval_split(best_model, test_records, "v4-test-OOD")
    webcam_real_test = eval_split(best_model, [r for r in test_records if r[1] > 0.5], "v4-webcam-sim-real", simulate_webcam=True)
    reg_metrics = eval_regression_videos(best_model, "v4-reg8")

    with open(CANDIDATE_MODEL, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest().upper()

    report = {
        "model_path": CANDIDATE_MODEL,
        "sha256": sha,
        "duration_seconds": round(time.time() - t0, 1),
        "train_pool_size": len(train_records),
        "train_real": n_real_tr,
        "train_fake": n_fake_tr,
        "val_size": len(val_records),
        "test_size": len(test_records),
        "epochs_run": len(hist.epoch),
        "history": {k: [float(v) for v in vals] for k, vals in hist.history.items()},
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "webcam_sim_real": webcam_real_test,
        "regression_8": reg_metrics,
    }
    report_path = os.path.join(REPORTS_DIR, "webcam_v4_training.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("Training complete in %.1fs | Report: %s", time.time() - t0, report_path)


if __name__ == "__main__":
    main()
