"""
DeepGuard — Complete-Dataset Spatial Training Pipeline (v5)
==========================================================
Trains the Attention-Augmented EfficientNetB0 + Dual CBAM spatial model on the
COMPLETE leak-free multi-source training pool (~28,976 crops covering 100% of
all 100 real + 100 fake FF++ training videos across split_v3/train,
ffpp_extra_train YuNet crops, and dataset/faces/).

Leakage Invariants (enforced by assertion before training):
  - Strictly excludes ALL regression_manifest.json protected identity IDs
    (and any fake pair containing a protected ID) from BOTH classes.
  - Strictly excludes ALL split_v3/validation and split_v3/test real IDs
    from real training sources.
  - Strictly excludes ALL split_v3/validation and split_v3/test fake pairs
    (and leading IDs for single-ID ffpp_fake_<id> filenames) from fake sources.

Saves:
  models/saved/advanced/advanced_attention_full_v5.keras
  reports/full_spatial_v5_training.json
"""

import os
import re
import sys
import glob
import json
import time
import hashlib
import logging
from collections import Counter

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
ORIG_MODEL = os.path.join(MODEL_DIR, "advanced_attention_best.keras")
BASE_MODEL = os.path.join(MODEL_DIR, "advanced_attention_webcam_v4.keras")
CANDIDATE_MODEL = os.path.join(MODEL_DIR, "advanced_attention_full_v5.keras")
MANIFEST_PATH = os.path.join(BASE_DIR, "regression_manifest.json")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

SPLIT_V3 = os.path.join(BASE_DIR, "dataset", "split_v3")
FFPP_EXTRA = os.path.join(BASE_DIR, "dataset", "ffpp_extra_train")
FACES_DIR = os.path.join(BASE_DIR, "dataset", "faces")

IMG_SIZE = (224, 224)
BATCH_SIZE = 48
EPOCHS = 4
LR_MAX = 2.0e-5
LR_MIN = 1.0e-6
UNFREEZE_BACKBONE_NON_BN = 45


def load_exclusions():
    """Return protected IDs and per-class val/test sources."""
    protected = set()
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, encoding="utf-8") as f:
            protected = {str(x) for x in json.load(f).get("protected_identity_ids", [])}

    def _collect_sources(folder):
        srcs = set()
        if not os.path.isdir(folder):
            return srcs
        for p in glob.glob(os.path.join(folder, "*.jpg")):
            src = parse_source_id(p)
            srcs.add(src)
        return srcs

    val_real = _collect_sources(os.path.join(SPLIT_V3, "validation", "real"))
    test_real = _collect_sources(os.path.join(SPLIT_V3, "test", "real"))
    val_fake = _collect_sources(os.path.join(SPLIT_V3, "validation", "fake"))
    test_fake = _collect_sources(os.path.join(SPLIT_V3, "test", "fake"))
    return protected, val_real, test_real, val_fake, test_fake


def parse_source_id(filepath):
    """Extract canonical video source key across face_*, ffpp_yunet_*, ffpp_real_*, ffpp_fake_*."""
    name = os.path.splitext(os.path.basename(filepath))[0]
    for pat in (
        r"^face_(.+?)_frame_\d+$",
        r"^ffpp_yunet_(.+?)_f\d+$",
        r"^ffpp_real_(.+?)_f\d+$",
        r"^ffpp_fake_(.+?)_f\d+$",
    ):
        m = re.match(pat, name, re.IGNORECASE)
        if m:
            return m.group(1)
    return name


def collect_records(folder, label, protected, blocked_sources, blocked_single_fake_leads=None):
    """Collect leak-free records from a class folder."""
    if not os.path.isdir(folder):
        return []
    is_fake = label < 0.5
    records = []
    for fname in sorted(os.listdir(folder)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        fpath = os.path.join(folder, fname)
        src = parse_source_id(fpath)
        id_parts = {part for part in src.split("_") if part.isdigit()}
        if id_parts & protected:
            continue
        if is_fake:
            if src in blocked_sources:
                continue
            # ffpp_fake_<lead>_f*.jpg only records the primary target ID; exclude if it leads any eval fake video
            if "_" not in src and blocked_single_fake_leads and src in blocked_single_fake_leads:
                continue
        else:
            if src in blocked_sources:
                continue
        records.append((fpath, float(label), src))
    return records


def build_datasets():
    """Assemble the complete leak-free training pool and untouched full validation/test sets."""
    protected, val_real, test_real, val_fake, test_fake = load_exclusions()
    blocked_real = val_real | test_real
    blocked_fake = val_fake | test_fake
    eval_fake_leads = {s.split("_")[0] for s in blocked_fake}

    train_records = []
    for folder, lbl, blk, leads in [
        (os.path.join(SPLIT_V3, "train", "real"), 1.0, blocked_real, None),
        (os.path.join(SPLIT_V3, "train", "fake"), 0.0, blocked_fake, eval_fake_leads),
        (os.path.join(FFPP_EXTRA, "real"), 1.0, blocked_real, None),
        (os.path.join(FFPP_EXTRA, "fake"), 0.0, blocked_fake, eval_fake_leads),
        (os.path.join(FACES_DIR, "real"), 1.0, blocked_real, None),
        (os.path.join(FACES_DIR, "fake"), 0.0, blocked_fake, eval_fake_leads),
    ]:
        recs = collect_records(folder, lbl, protected, blk, leads)
        logger.info("Source %-38s -> %5d images (%d unique sources)", folder, len(recs), len({r[2] for r in recs}))
        train_records.extend(recs)

    val_records = (
        collect_records(os.path.join(SPLIT_V3, "validation", "real"), 1.0, set(), set())
        + collect_records(os.path.join(SPLIT_V3, "validation", "fake"), 0.0, set(), set())
    )
    test_records = (
        collect_records(os.path.join(SPLIT_V3, "test", "real"), 1.0, set(), set())
        + collect_records(os.path.join(SPLIT_V3, "test", "fake"), 0.0, set(), set())
    )

    # Zero-leakage safety assertions
    tr_real_srcs = {r[2] for r in train_records if r[1] > 0.5}
    tr_fake_srcs = {r[2] for r in train_records if r[1] <= 0.5}
    assert not (tr_real_srcs & blocked_real), f"Real leakage detected: {tr_real_srcs & blocked_real}"
    assert not (tr_fake_srcs & blocked_fake), f"Fake leakage detected: {tr_fake_srcs & blocked_fake}"
    for _, _, src in train_records:
        parts = {p for p in src.split("_") if p.isdigit()}
        assert not (parts & protected), f"Protected ID leaked into training: {src}"

    # Source + class balanced sample weights (preserve exact 50/50 real/fake class mass)
    counts = Counter((r[2], int(r[1] > 0.5)) for r in train_records)
    mean_c = float(np.mean(list(counts.values())))
    raw_w = np.array(
        [np.clip(mean_c / counts[(r[2], int(r[1] > 0.5))], 0.35, 2.5) for r in train_records],
        dtype=np.float32,
    )
    labels_arr = np.array([r[1] for r in train_records], dtype=np.float32)
    real_mask = labels_arr > 0.5
    fake_mask = ~real_mask
    raw_w[real_mask] /= np.mean(raw_w[real_mask])
    raw_w[fake_mask] /= np.mean(raw_w[fake_mask])

    return train_records, raw_w, val_records, test_records


def augment_seam_preserving_rgb(image):
    """Pure-TF RGB [0, 255] augmentation preserving subtle blending seams on ~70% sharp samples."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=28.0)
    image = tf.image.random_contrast(image, lower=0.78, upper=1.28)
    image = tf.image.random_saturation(image, lower=0.78, upper=1.25)

    def _wb_shift(img):
        gains = tf.random.uniform([1, 1, 3], minval=0.90, maxval=1.10, dtype=tf.float32)
        return img * gains

    image = tf.cond(tf.random.uniform([]) < 0.50, lambda: _wb_shift(image), lambda: image)

    def _crop_zoom(img):
        scale = tf.random.uniform([], minval=0.85, maxval=0.98)
        crop_sz = tf.cast(tf.cast(IMG_SIZE[0], tf.float32) * scale, tf.int32)
        cropped = tf.image.random_crop(img, size=[crop_sz, crop_sz, 3])
        return tf.image.resize(cropped, IMG_SIZE, method=tf.image.ResizeMethod.BILINEAR)

    image = tf.cond(tf.random.uniform([]) < 0.40, lambda: _crop_zoom(image), lambda: image)

    def _blur(img):
        k = tf.ones((3, 3, 1, 1), dtype=tf.float32) / 9.0
        k = tf.tile(k, [1, 1, 3, 1])
        x = tf.expand_dims(img, 0)
        x = tf.nn.depthwise_conv2d(x, k, strides=[1, 1, 1, 1], padding="SAME")
        return tf.squeeze(x, 0)

    image = tf.cond(tf.random.uniform([]) < 0.25, lambda: _blur(image), lambda: image)

    def _jpeg(img):
        u8 = tf.cast(tf.clip_by_value(img, 0.0, 255.0), tf.uint8)
        u8 = tf.image.random_jpeg_quality(u8, min_jpeg_quality=52, max_jpeg_quality=95)
        return tf.cast(u8, tf.float32)

    image = tf.cond(tf.random.uniform([]) < 0.30, lambda: _jpeg(image), lambda: image)

    def _noise(img):
        return img + tf.random.normal(tf.shape(img), mean=0.0, stddev=2.8)

    image = tf.cond(tf.random.uniform([]) < 0.30, lambda: _noise(image), lambda: image)
    return tf.clip_by_value(image, 0.0, 255.0)


def make_tf_dataset(records, weights=None, augment=False, shuffle=False, repeat=False, drop_remainder=False):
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
        raw = tf.io.read_file(items[0])
        img = tf.image.decode_image(raw, channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, IMG_SIZE, method=tf.image.ResizeMethod.BILINEAR)
        img = tf.cast(img, tf.float32)
        if augment:
            img = augment_seam_preserving_rgb(img)
        if len(items) == 3:
            return img, items[1], items[2]
        return img, items[1]

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE, drop_remainder=drop_remainder).prefetch(tf.data.AUTOTUNE)


def prepare_model(base_path, steps_per_epoch):
    """Unfreeze top non-BN backbone layers + CBAM + head Dense layers."""
    model = tf.keras.models.load_model(base_path)

    for layer in model.layers:
        layer.trainable = False

    for layer in model.layers:
        if any(k in layer.name for k in ("cbam_", "head_dense", "real_probability")):
            layer.trainable = True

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
        "Spatial model ready: %s | total_params=%s | trainable_params=%s | steps/epoch=%d",
        os.path.basename(base_path), f"{model.count_params():,}", f"{trainable_params:,}", steps_per_epoch,
    )

    total_steps = EPOCHS * steps_per_epoch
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


def load_eval_arrays(records, simulate_webcam=False):
    imgs, ys = [], []
    rng = np.random.default_rng(123)
    for path, lbl, _ in records:
        im = cv2.imread(path)
        if im is None:
            continue
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        arr = cv2.resize(rgb, IMG_SIZE, interpolation=cv2.INTER_LINEAR).astype(np.float32)
        if simulate_webcam:
            gains = rng.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
            arr = arr * gains + rng.uniform(-20, 20)
            arr = cv2.GaussianBlur(np.clip(arr, 0, 255).astype(np.uint8), (3, 3), 0)
            _, buf = cv2.imencode(".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 75])
            arr = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32)
        imgs.append(arr)
        ys.append(int(lbl > 0.5))
    return np.asarray(imgs, dtype=np.float32), np.asarray(ys, dtype=int)


def compute_metrics(y_true, preds):
    real_m = y_true == 1
    fake_m = y_true == 0
    out = {
        "n": int(len(y_true)),
        "roc_auc": round(float(roc_auc_score(y_true, preds)), 4) if len(set(y_true)) > 1 else None,
        "mean_real_score": round(float(np.mean(preds[real_m])), 4) if np.any(real_m) else None,
        "mean_fake_score": round(float(np.mean(preds[fake_m])), 4) if np.any(fake_m) else None,
    }
    for thr_name, thr in [("0.08", 0.080), ("0.45", 0.450), ("0.90", 0.900)]:
        r_acc = float(np.mean(preds[real_m] >= thr)) if np.any(real_m) else None
        f_acc = float(np.mean(preds[fake_m] < thr)) if np.any(fake_m) else None
        bal = (r_acc + f_acc) / 2.0 if (r_acc is not None and f_acc is not None) else None
        out[f"tau_{thr_name}"] = {
            "real_acc": round(r_acc, 4) if r_acc is not None else None,
            "fake_acc": round(f_acc, 4) if f_acc is not None else None,
            "bal_acc": round(bal, 4) if bal is not None else None,
        }
    return out


def eval_protected_8(orig_model, cand_model):
    from models.detector import EnsembleDetector
    from models.face_detector import MultiFaceDetector

    ens = EnsembleDetector.__new__(EnsembleDetector)
    ens.threshold = 0.080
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
    rows = {}
    for gt, rel_p in vids:
        cap = cv2.VideoCapture(os.path.join(BASE_DIR, rel_p))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        crops = []
        for fi in np.linspace(0, max(0, n - 1), 16, dtype=int):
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
                crops.append(cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2RGB), IMG_SIZE, interpolation=cv2.INTER_LINEAR).astype(np.float32))
        cap.release()
        arr = np.asarray(crops, dtype=np.float32)
        po = orig_model.predict(arr, batch_size=16, verbose=0).reshape(-1)
        pg = cand_model.predict(arr, batch_size=16, verbose=0).reshape(-1)
        pe = np.array([ens._combine_probs(float(a), float(b))["real_probability"] for a, b in zip(po, pg)])
        rows[os.path.basename(rel_p)] = {
            "gt": gt,
            "orig_real": round(float(np.mean(po)), 4),
            "v5_real": round(float(np.mean(pg)), 4),
            "ensemble_real": round(float(np.mean(pe)), 4),
            "ensemble_fake": round(float(1.0 - np.mean(pe)), 4),
        }
    return rows


def main():
    t0 = time.time()
    os.makedirs(REPORTS_DIR, exist_ok=True)
    train_records, train_weights, val_records, test_records = build_datasets()

    n_real_tr = sum(1 for r in train_records if r[1] > 0.5)
    n_fake_tr = len(train_records) - n_real_tr
    steps_per_epoch = max(1, len(train_records) // BATCH_SIZE)
    logger.info(
        "Complete Spatial Pool | Train=%d (real=%d, fake=%d) | Val=%d | Test=%d | Batch=%d | Steps/epoch=%d",
        len(train_records), n_real_tr, n_fake_tr, len(val_records), len(test_records), BATCH_SIZE, steps_per_epoch,
    )

    train_ds = make_tf_dataset(
        train_records, weights=train_weights, augment=True, shuffle=True, repeat=True, drop_remainder=True
    )
    val_ds = make_tf_dataset(val_records, augment=False, shuffle=False, repeat=False)

    start_weights = BASE_MODEL if os.path.exists(BASE_MODEL) else ORIG_MODEL
    model = prepare_model(start_weights, steps_per_epoch)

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
        patience=2,
        restore_best_weights=True,
        verbose=1,
    )

    hist = model.fit(
        train_ds,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[ckpt, early],
        verbose=1,
    )

    cand = tf.keras.models.load_model(CANDIDATE_MODEL)
    orig = tf.keras.models.load_model(ORIG_MODEL)

    from models.detector import EnsembleDetector
    ens = EnsembleDetector.__new__(EnsembleDetector)
    ens.threshold = 0.080

    def combine_vec(po, pg):
        return np.array([ens._combine_probs(float(a), float(b))["real_probability"] for a, b in zip(po, pg)])

    X_val, y_val = load_eval_arrays(val_records)
    X_test, y_test = load_eval_arrays(test_records)
    X_wc, y_wc = load_eval_arrays([r for r in test_records if r[1] > 0.5], simulate_webcam=True)

    pv_o = orig.predict(X_val, batch_size=32, verbose=0).reshape(-1)
    pv_g = cand.predict(X_val, batch_size=32, verbose=0).reshape(-1)
    pt_o = orig.predict(X_test, batch_size=32, verbose=0).reshape(-1)
    pt_g = cand.predict(X_test, batch_size=32, verbose=0).reshape(-1)
    pw_o = orig.predict(X_wc, batch_size=32, verbose=0).reshape(-1)
    pw_g = cand.predict(X_wc, batch_size=32, verbose=0).reshape(-1)

    pv_e = combine_vec(pv_o, pv_g)
    pt_e = combine_vec(pt_o, pt_g)
    pw_e = combine_vec(pw_o, pw_g)

    reg8 = eval_protected_8(orig, cand)

    with open(CANDIDATE_MODEL, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest().upper()

    report = {
        "model_path": CANDIDATE_MODEL,
        "base_model": start_weights,
        "sha256": sha,
        "duration_seconds": round(time.time() - t0, 1),
        "dataset_counts": {
            "train": len(train_records),
            "train_real": n_real_tr,
            "train_fake": n_fake_tr,
            "val": len(val_records),
            "test": len(test_records),
            "wc_sim_real": len(X_wc),
        },
        "epochs_run": len(hist.epoch),
        "history": {k: [float(v) for v in vals] for k, vals in hist.history.items()},
        "val_metrics": {"v5": compute_metrics(y_val, pv_g), "ensemble": compute_metrics(y_val, pv_e)},
        "ood_test_metrics": {"v5": compute_metrics(y_test, pt_g), "ensemble": compute_metrics(y_test, pt_e)},
        "wc_sim_real_metrics": {"v5": compute_metrics(y_wc, pw_g), "ensemble": compute_metrics(y_wc, pw_e)},
        "protected_regression_videos": reg8,
    }
    report_path = os.path.join(REPORTS_DIR, "full_spatial_v5_training.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("Full Spatial v5 complete in %.1fs | Report: %s", time.time() - t0, report_path)
    logger.info("v5  OOD Test: %s", report["ood_test_metrics"]["v5"])
    logger.info("Ens OOD Test: %s", report["ood_test_metrics"]["ensemble"])
    logger.info("Protected 8:  %s", json.dumps(reg8))


if __name__ == "__main__":
    main()
