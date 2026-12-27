"""
DeepGuard -- Phase 10F: FF++ Diverse-Identity Fine-Tuning
==========================================================
Fine-tunes advanced_attention_best.keras on:
  - split_v3 FF++ dataset (100 real identities, 150 fake pairs)
  - Existing dataset/faces/ (non-protected original training crops)

Goal: Improve OOD generalisation (real unseen identities) while keeping
strong discrimination on same-subject deepfakes.

Architecture: EfficientNetB0 + attention head (same as current model)
Unfreezes top 50 layers (vs 30 in Phase 10C) for deeper adaptation.
Uses CosineDecay LR with warmup to avoid catastrophic forgetting.
Saves: models/saved/advanced/advanced_attention_v3.keras
"""

import os, sys, glob, json, datetime, logging
import numpy as np, cv2

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR  = os.path.join(BASE_DIR, "models", "saved", "advanced")
BASE_MODEL = os.path.join(MODEL_DIR, "advanced_attention_best.keras")
NEW_MODEL  = os.path.join(MODEL_DIR, "advanced_attention_v3.keras")
SPLIT_V3   = os.path.join(BASE_DIR, "dataset", "split_v3")
FACES_REAL = os.path.join(BASE_DIR, "dataset", "faces", "real")
FACES_FAKE = os.path.join(BASE_DIR, "dataset", "faces", "fake")
MANIFEST   = os.path.join(BASE_DIR, "regression_manifest.json")
REPORTS    = os.path.join(BASE_DIR, "reports")

INPUT_SIZE  = (224, 224)
BATCH_SIZE  = 32
EPOCHS      = 50
WARMUP_EP   = 3
LR_MAX      = 2e-5    # conservative; model already well-trained
LR_MIN      = 1e-7
THRESHOLD   = 0.080
UNFREEZE_N  = 50      # unfreeze top N non-BN layers

# Protected IDs to exclude from training data
def load_protected():
    if not os.path.exists(MANIFEST):
        return set()
    with open(MANIFEST) as f:
        m = json.load(f)
    ids = set(str(x) for x in m.get("protected_identity_ids", []))
    logger.info("Protected IDs: %s", ids)
    return ids

# ─────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────
# tf.data pipelines (disk-based, no RAM spike)
# ─────────────────────────────────────────────────────────

def make_file_lists(split_dir, protected):
    """Return (file_paths, labels) lists for a split directory."""
    paths, labels = [], []
    for cls, lbl in [("real", 1.0), ("fake", 0.0)]:
        folder = os.path.join(split_dir, cls)
        if not os.path.isdir(folder):
            continue
        for fpath in sorted(glob.glob(os.path.join(folder, "*.jpg"))):
            fname = os.path.basename(fpath)
            # Check protected IDs
            parts = fname.replace(".jpg","").replace(".png","").split("_")
            vid_id = parts[1] if len(parts) >= 2 else None
            if vid_id and vid_id in protected:
                continue
            paths.append(fpath)
            labels.append(lbl)
    return paths, labels


def make_existing_face_lists(protected):
    """Return (file_paths, labels) for existing dataset/faces/, excluding protected IDs."""
    paths, labels = [], []
    for cls_dir, lbl in [(FACES_REAL, 1.0), (FACES_FAKE, 0.0)]:
        if not os.path.isdir(cls_dir):
            continue
        for fname in sorted(os.listdir(cls_dir)):
            if not fname.lower().endswith((".jpg", ".png")):
                continue
            parts = fname.replace(".jpg","").replace(".png","").split("_")
            vid_id = parts[1] if len(parts) >= 2 else None
            if vid_id and vid_id in protected:
                continue
            paths.append(os.path.join(cls_dir, fname))
            labels.append(lbl)
    return paths, labels


def decode_and_resize(path, label):
    """Load image from disk, resize, convert to float32."""
    import tensorflow as tf
    raw  = tf.io.read_file(path)
    img  = tf.image.decode_jpeg(raw, channels=3)
    img  = tf.image.resize(img, INPUT_SIZE)
    return tf.cast(img, tf.float32), label


def aug_fn_tf(img, label):
    """Apply numpy augmentation in tf.data pipeline."""
    import tensorflow as tf
    img_aug = tf.numpy_function(augment, [img], tf.float32)
    img_aug.set_shape([INPUT_SIZE[0], INPUT_SIZE[1], 3])
    return img_aug, label


def make_dataset(paths, labels, augment_data=True, shuffle=True):
    """Build a tf.data.Dataset from file path lists."""
    import tensorflow as tf
    ds = tf.data.Dataset.from_tensor_slices(
        (np.array(paths), np.array(labels, dtype=np.float32))
    )
    if shuffle:
        ds = ds.shuffle(len(paths), reshuffle_each_iteration=True)
    ds = ds.map(decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
    if augment_data:
        ds = ds.map(aug_fn_tf, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


# ─────────────────────────────────────────────────────────
# Train (disk-based pipeline)
# ─────────────────────────────────────────────────────────

def train(train_paths, train_labels, val_paths, val_labels):
    import tensorflow as tf
    logger.info("Train: %d | Val: %d", len(train_paths), len(val_paths))
    real_pct = 100.0 * sum(1 for l in train_labels if l == 1.0) / len(train_labels)
    logger.info("Class balance — real: %.1f%%", real_pct)

    model = tf.keras.models.load_model(BASE_MODEL)
    logger.info("Base model loaded: %s params", f"{model.count_params():,}")

    # Freeze all, unfreeze top UNFREEZE_N non-BN layers
    for layer in model.layers:
        layer.trainable = False
    unfrozen = 0
    for layer in reversed(model.layers):
        if unfrozen >= UNFREEZE_N:
            break
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            continue
        layer.trainable = True
        unfrozen += 1
    logger.info("Trainable layers: %d/%d",
                sum(l.trainable for l in model.layers), len(model.layers))

    steps_per_epoch = max(1, len(train_paths) // BATCH_SIZE)
    total_steps     = steps_per_epoch * EPOCHS
    warmup_steps    = steps_per_epoch * WARMUP_EP

    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=LR_MAX,
        decay_steps=max(1, total_steps - warmup_steps),
        alpha=LR_MIN / LR_MAX,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr_schedule),
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.05),
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )

    train_ds = make_dataset(train_paths, train_labels, augment_data=True,  shuffle=True)
    val_ds   = make_dataset(val_paths,   val_labels,   augment_data=False, shuffle=False)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            NEW_MODEL, monitor="val_auc", mode="max",
            save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max",
            patience=10, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5,
            min_lr=LR_MIN, verbose=1),
    ]

    logger.info("Training — epochs=%d, LR_max=%.1e, batch=%d, unfreeze=%d",
                EPOCHS, LR_MAX, BATCH_SIZE, UNFREEZE_N)
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS,
              callbacks=callbacks, verbose=1)

    return tf.keras.models.load_model(NEW_MODEL)


# ─────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────

def main():
    logger.info("=" * 60)
    logger.info("DEEPGUARD PHASE 10F -- FF++ DIVERSE-IDENTITY FINE-TUNING")
    logger.info("=" * 60)
    ts = datetime.datetime.utcnow().isoformat()

    protected = load_protected()

    # ── Build file lists ────────────────────────────────
    logger.info("\n[1] Building file lists (no RAM load)")
    tr_paths, tr_lbls = make_file_lists(os.path.join(SPLIT_V3, "train"), protected)
    vl_paths, vl_lbls = make_file_lists(os.path.join(SPLIT_V3, "validation"), protected)
    ex_paths, ex_lbls = make_existing_face_lists(protected)

    logger.info("  split_v3/train:      %d files", len(tr_paths))
    logger.info("  split_v3/validation: %d files", len(vl_paths))
    logger.info("  existing faces:      %d files", len(ex_paths))

    # Reserve 15% of existing faces for validation
    from sklearn.model_selection import train_test_split
    ex_arr = np.array(ex_paths); ex_y = np.array(ex_lbls)
    ex_tr_p, ex_vl_p, ex_tr_y, ex_vl_y = train_test_split(
        ex_arr, ex_y, test_size=0.15, random_state=42, stratify=ex_y)

    # Combine
    train_paths  = tr_paths + list(ex_tr_p)
    train_labels = tr_lbls  + list(ex_tr_y)
    val_paths    = vl_paths + list(ex_vl_p)
    val_labels   = vl_lbls  + list(ex_vl_y)

    # Shuffle combined lists
    idx = np.random.permutation(len(train_paths))
    train_paths  = [train_paths[i]  for i in idx]
    train_labels = [train_labels[i] for i in idx]

    logger.info("  Final train=%d | val=%d", len(train_paths), len(val_paths))

    # ── Pre-training regression baseline ────────────────
    import tensorflow as tf
    logger.info("\n[2] Pre-training regression (base model)")
    base_m = tf.keras.models.load_model(BASE_MODEL)
    pre_correct, pre_total, _ = regression_eval(base_m, "base")
    del base_m

    # ── Train ───────────────────────────────────────────
    logger.info("\n[3] Fine-tuning on combined FF++ + existing dataset")
    new_model = train(train_paths, train_labels, val_paths, val_labels)

    # ── Post-training regression ─────────────────────────
    logger.info("\n[4] Post-training regression (v3 model)")
    post_correct, post_total, rows = regression_eval(new_model, "v3")

    # ── Summary ─────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 10F SUMMARY")
    logger.info("=" * 60)
    logger.info("  Pre-training:  %d/%d", pre_correct,  pre_total)
    logger.info("  Post-training: %d/%d", post_correct, post_total)
    delta = post_correct - pre_correct
    if delta > 0:   logger.info("  IMPROVEMENT: +%d", delta)
    elif delta == 0: logger.info("  NO CHANGE from baseline")
    else:            logger.warning("  REGRESSION: %d", delta)

    report = {
        "phase": "10F", "timestamp": ts,
        "base_model":  os.path.basename(BASE_MODEL),
        "new_model":   os.path.basename(NEW_MODEL),
        "train_size":  len(train_paths), "val_size": len(val_paths),
        "epochs": EPOCHS, "lr_max": LR_MAX, "unfreeze_n": UNFREEZE_N,
        "pre_regression":  {"correct": pre_correct,  "total": pre_total},
        "post_regression": {"correct": post_correct, "total": post_total},
        "regression_rows": rows,
        "recommendation": (
            "Use v3 as new primary in ensemble" if post_correct >= 8 and post_correct > pre_correct
            else "Keep existing ensemble" if post_correct <= pre_correct
            else f"v3 scores {post_correct}/{post_total} — evaluate ensemble integration"
        )
    }
    out = os.path.join(REPORTS, "phase10f_v3_training.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("  Report: %s", out)
    logger.info("Done.")



def augment(img):
    if np.random.rand() < 0.5:
        img = cv2.flip(img, 1)
    if np.random.rand() < 0.8:
        img = np.clip(img + np.random.uniform(-30, 30), 0, 255)
    if np.random.rand() < 0.7:
        alpha = np.random.uniform(0.75, 1.35)
        mean  = img.mean()
        img   = np.clip((img - mean) * alpha + mean, 0, 255)
    if np.random.rand() < 0.5:
        hsv = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:,:,0] = (hsv[:,:,0] + np.random.uniform(-12, 12)) % 180
        hsv[:,:,1] = np.clip(hsv[:,:,1] * np.random.uniform(0.75, 1.25), 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    if np.random.rand() < 0.35:
        k = np.random.choice([3, 5])
        img = cv2.GaussianBlur(img.astype(np.uint8), (k, k), 0).astype(np.float32)
    if np.random.rand() < 0.5:
        q = int(np.random.randint(65, 95))
        _, buf = cv2.imencode(".jpg", img.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR).astype(np.float32)
    if np.random.rand() < 0.45:
        h, w = img.shape[:2]
        s = np.random.uniform(0.88, 1.0)
        nh, nw = int(h*s), int(w*s)
        y0 = np.random.randint(0, h - nh + 1)
        x0 = np.random.randint(0, w - nw + 1)
        img = cv2.resize(img[y0:y0+nh, x0:x0+nw].astype(np.uint8),
                         (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.float32)


# ─────────────────────────────────────────────────────────
# Regression eval (face crops)
# ─────────────────────────────────────────────────────────

REGRESSION = {
    "866.mp4":     ("REAL", "face_866_frame_",     os.path.join(BASE_DIR,"dataset","faces","real")),
    "878.mp4":     ("REAL", "face_878_frame_",     os.path.join(BASE_DIR,"dataset","faces","real")),
    "481.mp4":     ("REAL", "face_481_frame_",     os.path.join(BASE_DIR,"dataset","faces","real")),
    "599.mp4":     ("REAL", "face_599_frame_",     os.path.join(BASE_DIR,"dataset","faces","real")),
    "866_878.mp4": ("FAKE", "face_866_878_frame_", os.path.join(BASE_DIR,"dataset","faces","fake")),
    "878_866.mp4": ("FAKE", "face_878_866_frame_", os.path.join(BASE_DIR,"dataset","faces","fake")),
    "481_469.mp4": ("FAKE", "face_481_469_frame_", os.path.join(BASE_DIR,"dataset","faces","fake")),
    "599_585.mp4": ("FAKE", "face_599_585_frame_", os.path.join(BASE_DIR,"dataset","faces","fake")),
}

def regression_eval(model, label="v3"):
    import tensorflow as tf
    correct = total = 0
    rows = []
    for fname, (gt, prefix, face_dir) in REGRESSION.items():
        files = sorted(glob.glob(os.path.join(face_dir, prefix + "*.jpg")))[:30]
        crops = [cv2.imread(f) for f in files]
        crops = [c for c in crops if c is not None]
        if not crops:
            logger.warning("  No crops: %s", fname)
            continue
        probs = []
        for c in crops:
            rgb = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
            arr = np.expand_dims(cv2.resize(rgb, INPUT_SIZE,
                                            interpolation=cv2.INTER_LINEAR).astype(np.float32), 0)
            probs.append(float(model.predict(arr, verbose=0)[0][0]))
        mean_real = float(np.mean(probs))
        verdict   = "REAL" if mean_real >= THRESHOLD else "DEEPFAKE"
        expected  = "REAL" if gt == "REAL" else "DEEPFAKE"
        ok = verdict == expected
        if ok: correct += 1
        total += 1
        icon = "OK" if ok else "NO"
        fp   = round(1.0 - mean_real, 4)
        logger.info("  [%s] %-20s  real=%.4f fp=%.4f -> %s (expected %s)",
                    icon, fname, mean_real, fp, verdict, expected)
        rows.append({"file": fname, "gt": gt, "ok": ok, "fp": fp, "verdict": verdict})
    logger.info("  Regression [%s]: %d/%d", label, correct, total)
    return correct, total, rows



if __name__ == "__main__":
    main()
