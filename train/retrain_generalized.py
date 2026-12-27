"""
DeepGuard — Generalized Retraining (Phase 10C)
===============================================

ROOT CAUSE:
    Current model trained on 10 identities → identity-overfitted →
    fires DEEPFAKE on any unseen face.

FIX STRATEGY:
    1. Freeze EfficientNetB0 backbone completely.
    2. Fine-tune ONLY the attention + classifier head layers.
    3. Apply extreme augmentation to break identity cues:
       - Color jitter, brightness, contrast, saturation
       - Gaussian blur, JPEG compression simulation
       - Random horizontal flip
       - Random crop + resize
    4. Lower learning rate (5e-5) for surgical fine-tuning.
    5. Save new model ONLY if val_loss improves.

PROTECTIONS:
    - Regression manifest identities excluded from training.
    - Current model backed up before replacement.
    - New model validated against regression set before swap.
"""

import os
import sys
import json
import shutil
import logging
import numpy as np
import cv2

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

# ============================================================
# PATHS
# ============================================================

BASE_DIR      = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FACES_REAL    = os.path.join(BASE_DIR, "dataset", "faces", "real")
FACES_FAKE    = os.path.join(BASE_DIR, "dataset", "faces", "fake")
MODEL_DIR     = os.path.join(BASE_DIR, "models", "saved", "advanced")
CURRENT_MODEL = os.path.join(MODEL_DIR, "advanced_attention_best.keras")
NEW_MODEL     = os.path.join(MODEL_DIR, "advanced_attention_generalized.keras")
MANIFEST      = os.path.join(BASE_DIR, "regression_manifest.json")

INPUT_SIZE  = (224, 224)
BATCH_SIZE  = 24
EPOCHS      = 30
LR          = 5e-5
THRESHOLD   = 0.080

# ============================================================
# REGRESSION MANIFEST
# ============================================================

def load_protected_ids():
    if not os.path.exists(MANIFEST):
        logger.warning("Regression manifest not found")
        return set()
    with open(MANIFEST) as f:
        m = json.load(f)
    return set(str(x) for x in m.get("protected_identity_ids", []))

# ============================================================
# AUGMENTATION
# ============================================================

def augment(img):
    if np.random.rand() < 0.5:
        img = cv2.flip(img, 1)
    if np.random.rand() < 0.8:
        beta = np.random.uniform(-40, 40)
        img = np.clip(img.astype(np.float32) + beta, 0, 255)
    if np.random.rand() < 0.7:
        alpha = np.random.uniform(0.7, 1.4)
        mean = img.mean()
        img = np.clip((img.astype(np.float32) - mean) * alpha + mean, 0, 255)
    if np.random.rand() < 0.6:
        hsv = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + np.random.uniform(-15, 15)) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * np.random.uniform(0.7, 1.3), 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    if np.random.rand() < 0.4:
        k = np.random.choice([3, 5])
        img = cv2.GaussianBlur(img.astype(np.uint8), (k, k), 0).astype(np.float32)
    if np.random.rand() < 0.5:
        quality = np.random.randint(60, 95)
        _, buf = cv2.imencode('.jpg', img.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, quality])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR).astype(np.float32)
    if np.random.rand() < 0.5:
        h, w = img.shape[:2]
        scale = np.random.uniform(0.88, 1.0)
        nh, nw = int(h * scale), int(w * scale)
        y0 = np.random.randint(0, h - nh + 1)
        x0 = np.random.randint(0, w - nw + 1)
        img = cv2.resize(img[y0:y0+nh, x0:x0+nw].astype(np.uint8),
                         (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.float32)

# ============================================================
# DATA LOADER
# ============================================================

def load_dataset(protected_ids):
    all_images, all_labels = [], []
    for cls, label in [('real', 1.0), ('fake', 0.0)]:
        folder = FACES_REAL if cls == 'real' else FACES_FAKE
        files = sorted(os.listdir(folder))
        excluded, loaded = 0, 0
        for fname in files:
            if not fname.lower().endswith(('.jpg', '.png', '.jpeg')):
                continue
            parts = fname.replace('.jpg','').replace('.png','').split('_')
            if len(parts) >= 2 and parts[1] in protected_ids:
                excluded += 1
                continue
            img = cv2.imread(os.path.join(folder, fname))
            if img is None:
                continue
            img = cv2.resize(img, INPUT_SIZE, interpolation=cv2.INTER_LINEAR)
            all_images.append(img.astype(np.float32))
            all_labels.append(label)
            loaded += 1
        logger.info("Class %s: %d loaded, %d excluded", cls, loaded, excluded)

    X = np.array(all_images, dtype=np.float32)
    y = np.array(all_labels, dtype=np.float32)

    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)
    logger.info("Train: %d  Val: %d", len(X_train), len(X_val))
    return X_train, y_train, X_val, y_val

# ============================================================
# GENERATOR
# ============================================================

def make_generator(X, y, batch_size, augment_fn=None, shuffle=True):
    import tensorflow as tf
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(X), reshuffle_each_iteration=True)
    if augment_fn:
        def aug_py(img, label):
            img_aug = tf.numpy_function(augment_fn, [img], tf.float32)
            img_aug.set_shape([INPUT_SIZE[0], INPUT_SIZE[1], 3])
            return img_aug, label
        ds = ds.map(aug_py, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

# ============================================================
# BUILD FINE-TUNE MODEL
# ============================================================

def build_finetune_model(base_model_path):
    import tensorflow as tf
    logger.info("Loading base model: %s", base_model_path)
    model = tf.keras.models.load_model(base_model_path)
    logger.info("Model loaded. Total layers: %d", len(model.layers))

    for layer in model.layers:
        layer.trainable = False

    unfreeze_from = max(0, len(model.layers) - 25)
    unfrozen = 0
    for layer in model.layers[unfreeze_from:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True
            unfrozen += 1

    trainable = sum(1 for l in model.layers if l.trainable)
    logger.info("Trainable layers: %d/%d (top %d unfrozen)", trainable, len(model.layers), unfrozen)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.08),
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    return model

# ============================================================
# REGRESSION EVALUATION
# ============================================================

def evaluate_on_regression(model):
    reg_videos = [
        ("dataset/raw/real/866.mp4",     "REAL"),
        ("dataset/raw/real/878.mp4",     "REAL"),
        ("dataset/raw/real/481.mp4",     "REAL"),
        ("dataset/raw/real/599.mp4",     "REAL"),
        ("dataset/raw/fake/866_878.mp4", "FAKE"),
        ("dataset/raw/fake/878_866.mp4", "FAKE"),
        ("dataset/raw/fake/481_469.mp4", "FAKE"),
        ("dataset/raw/fake/599_585.mp4", "FAKE"),
    ]
    correct = 0
    total   = 0
    for path, expected in reg_videos:
        full = os.path.join(BASE_DIR, path)
        if not os.path.exists(full):
            logger.warning("Missing: %s", full)
            continue
        cap = cv2.VideoCapture(full)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idxs = np.linspace(0, max(0, n-1), 8, dtype=int)
        probs = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            arr = np.expand_dims(cv2.resize(rgb, INPUT_SIZE, interpolation=cv2.INTER_LINEAR).astype(np.float32), 0)
            probs.append(float(model.predict(arr, verbose=0)[0][0]))
        cap.release()
        if not probs:
            continue
        real_prob = float(np.mean(probs))
        predicted = "REAL" if real_prob >= THRESHOLD else "FAKE"
        ok = predicted == expected
        if ok:
            correct += 1
        total += 1
        icon = "✅" if ok else "❌"
        logger.info("  %s %-20s → %s  real_prob=%.4f  (expected %s)",
                    icon, os.path.basename(path), predicted, real_prob, expected)
    logger.info("Regression: %d/%d correct", correct, total)
    return correct, total

# ============================================================
# MAIN
# ============================================================

def main():
    import tensorflow as tf

    logger.info("=" * 60)
    logger.info("DeepGuard Phase 10C — Generalized Retraining")
    logger.info("=" * 60)

    protected = load_protected_ids()
    logger.info("Protected IDs: %s", protected)

    X_train, y_train, X_val, y_val = load_dataset(protected)
    train_ds = make_generator(X_train, y_train, BATCH_SIZE, augment_fn=augment)
    val_ds   = make_generator(X_val,   y_val,   BATCH_SIZE)

    model = build_finetune_model(CURRENT_MODEL)

    # Backup production model
    backup = CURRENT_MODEL.replace(".keras", "_backup_pre10c.keras")
    if not os.path.exists(backup):
        shutil.copy2(CURRENT_MODEL, backup)
        logger.info("Backed up → %s", os.path.basename(backup))

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            NEW_MODEL, monitor='val_loss', save_best_only=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=1),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
    ]

    logger.info("Fine-tuning: %d epochs, LR=%.1e, batch=%d", EPOCHS, LR, BATCH_SIZE)
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, verbose=1)

    logger.info("Evaluating on regression set...")
    best = tf.keras.models.load_model(NEW_MODEL)
    correct, total = evaluate_on_regression(best)

    if correct >= 6 and total > 0:
        shutil.copy2(NEW_MODEL, CURRENT_MODEL)
        logger.info("✅ New model REPLACES production (%d/%d regression)", correct, total)
    else:
        logger.warning("⚠️  Regression not improved (%d/%d). Production model kept.", correct, total)
        logger.warning("    Generalized model saved to: %s", NEW_MODEL)

    logger.info("Done.")

if __name__ == "__main__":
    main()
