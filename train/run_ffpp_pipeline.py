"""
DeepGuard — Full FF++ Pipeline (Phase 10D)
==========================================
Orchestrates:
  1. Download Deepfakes fake videos (150 videos, c23)
  2. Extract face crops from all FF++ videos (real + fake)
  3. Combine with existing dataset/faces/
  4. Retrain with diverse identities
  5. Run regression check — deploy if passes

Run after real videos download completes.
Usage: python train/run_ffpp_pipeline.py
"""

import os, sys, json, shutil, logging, subprocess
import numpy as np
import cv2

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

BASE_DIR   = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FFPP_REAL  = os.path.join(BASE_DIR, "dataset", "ffpp", "original_sequences", "youtube", "c23", "videos")
FFPP_FAKE  = os.path.join(BASE_DIR, "dataset", "ffpp", "manipulated_sequences", "Deepfakes", "c23", "videos")
FACES_REAL = os.path.join(BASE_DIR, "dataset", "faces", "real")
FACES_FAKE = os.path.join(BASE_DIR, "dataset", "faces", "fake")
MODEL_DIR  = os.path.join(BASE_DIR, "models", "saved", "advanced")
ORIG_MODEL = os.path.join(MODEL_DIR, "advanced_attention_best.keras")
GEN_MODEL  = os.path.join(MODEL_DIR, "advanced_attention_generalized.keras")
NEW_MODEL  = os.path.join(MODEL_DIR, "advanced_attention_ffpp.keras")
MANIFEST   = os.path.join(BASE_DIR, "regression_manifest.json")

INPUT_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS     = 40
LR         = 3e-5
THRESHOLD  = 0.080

sys.path.insert(0, BASE_DIR)

# ============================================================
# PROTECTED IDs
# ============================================================

def load_protected_ids():
    if not os.path.exists(MANIFEST):
        return set()
    with open(MANIFEST) as f:
        m = json.load(f)
    return set(str(x) for x in m.get("protected_identity_ids", []))

# ============================================================
# FACE EXTRACTION
# ============================================================

def extract_faces_from_videos(video_dir, out_dir, label, protected_ids, max_per_video=40):
    """Extract face crops from FF++ videos into out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    sys.path.insert(0, BASE_DIR)
    from models.face_detector import MultiFaceDetector
    detector = MultiFaceDetector()

    videos = [f for f in os.listdir(video_dir) if f.endswith('.mp4')]
    total_saved = 0
    skipped_protected = 0

    for vname in sorted(videos):
        # Extract identity from FF++ filename like "000.mp4" or "000_003.mp4"
        stem = vname.replace('.mp4', '')
        parts = stem.split('_')
        vid_id = parts[0]  # primary identity

        # Skip if protected
        if vid_id in protected_ids:
            skipped_protected += 1
            continue

        vpath = os.path.join(video_dir, vname)
        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(fps / 3.0))  # 3 fps sampling
        idxs = list(range(0, total_frames, step))
        if len(idxs) > max_per_video:
            import random
            idxs = sorted(random.sample(idxs, max_per_video))

        saved = 0
        for fi in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            faces = detector.detect(frame)
            if not faces:
                continue
            face = sorted(faces, key=lambda f: f['area'], reverse=True)[0]
            x, y, w, h = [int(v) for v in face['bbox']]
            mg = int(max(w, h) * 0.15)
            x1 = max(0, x - mg); y1 = max(0, y - mg)
            x2 = min(frame.shape[1], x + w + mg)
            y2 = min(frame.shape[0], y + h + mg)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0 or min(crop.shape[:2]) < 30:
                continue
            crop = cv2.resize(crop, INPUT_SIZE, interpolation=cv2.INTER_LINEAR)
            fname = f"ffpp_{label}_{vid_id}_f{fi:06d}.jpg"
            cv2.imwrite(os.path.join(out_dir, fname), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1

        cap.release()
        total_saved += saved

    logger.info("Extracted %d face crops from %s (%d protected skipped)",
                total_saved, label, skipped_protected)
    return total_saved

# ============================================================
# AUGMENTATION (same as Phase 10C)
# ============================================================

def augment(img):
    if np.random.rand() < 0.5:
        img = cv2.flip(img, 1)
    if np.random.rand() < 0.8:
        img = np.clip(img.astype(np.float32) + np.random.uniform(-40, 40), 0, 255)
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
        quality = int(np.random.randint(60, 95))
        _, buf = cv2.imencode('.jpg', img.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, quality])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR).astype(np.float32)
    if np.random.rand() < 0.5:
        h, w = img.shape[:2]
        scale = np.random.uniform(0.88, 1.0)
        nh, nw = int(h * scale), int(w * scale)
        y0 = np.random.randint(0, h - nh + 1)
        x0 = np.random.randint(0, w - nw + 1)
        img = cv2.resize(img[y0:y0+nh, x0:x0+nw].astype(np.uint8), (w, h),
                         interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.float32)

# ============================================================
# DATA LOADING
# ============================================================

def load_all_faces(protected_ids):
    """Load all face images from dataset/faces/ excluding protected IDs."""
    all_images, all_labels = [], []
    for cls, label in [('real', 1.0), ('fake', 0.0)]:
        folder = FACES_REAL if cls == 'real' else FACES_FAKE
        files  = sorted(os.listdir(folder))
        loaded = excl = 0
        for fname in files:
            if not fname.lower().endswith(('.jpg', '.png')):
                continue
            # Check if protected (format: face_<id>_frame_... or ffpp_<cls>_<id>_...)
            parts = fname.replace('.jpg', '').replace('.png', '').split('_')
            vid_id = parts[1] if len(parts) >= 2 else None
            if vid_id and vid_id in protected_ids:
                excl += 1
                continue
            img = cv2.imread(os.path.join(folder, fname))
            if img is None:
                continue
            img = cv2.resize(img, INPUT_SIZE, interpolation=cv2.INTER_LINEAR)
            all_images.append(img.astype(np.float32))
            all_labels.append(label)
            loaded += 1
        logger.info("  %s: %d loaded, %d excluded (protected)", cls, loaded, excl)
    X = np.array(all_images, dtype=np.float32)
    y = np.array(all_labels, dtype=np.float32)
    from sklearn.model_selection import train_test_split
    return train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

# ============================================================
# TRAIN
# ============================================================

def train(X_train, y_train, X_val, y_val):
    import tensorflow as tf

    logger.info("Train: %d | Val: %d", len(X_train), len(X_val))
    logger.info("Class balance — train real: %.1f%%",
                100 * y_train.mean())

    # Load original model (best baseline)
    logger.info("Loading base model: %s", os.path.basename(ORIG_MODEL))
    model = tf.keras.models.load_model(ORIG_MODEL)

    # Freeze backbone, unfreeze top 30 layers
    for layer in model.layers:
        layer.trainable = False
    for layer in model.layers[max(0, len(model.layers) - 30):]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True
    trainable = sum(1 for l in model.layers if l.trainable)
    logger.info("Trainable layers: %d/%d", trainable, len(model.layers))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR),
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.06),
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )

    def aug_fn(img, label):
        img_aug = tf.numpy_function(augment, [img], tf.float32)
        img_aug.set_shape([INPUT_SIZE[0], INPUT_SIZE[1], 3])
        return img_aug, label

    train_ds = (tf.data.Dataset.from_tensor_slices((X_train, y_train))
                .shuffle(len(X_train), reshuffle_each_iteration=True)
                .map(aug_fn, num_parallel_calls=tf.data.AUTOTUNE)
                .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))
    val_ds   = (tf.data.Dataset.from_tensor_slices((X_val, y_val))
                .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            NEW_MODEL, monitor='val_loss', save_best_only=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=6, min_lr=1e-7, verbose=1),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=12, restore_best_weights=True, verbose=1),
    ]

    logger.info("Training: %d epochs, LR=%.1e, batch=%d", EPOCHS, LR, BATCH_SIZE)
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS,
              callbacks=callbacks, verbose=1)

    return tf.keras.models.load_model(NEW_MODEL)

# ============================================================
# REGRESSION
# ============================================================

def evaluate_regression(model):
    reg = [
        ("dataset/raw/real/866.mp4",     "REAL"),
        ("dataset/raw/real/878.mp4",     "REAL"),
        ("dataset/raw/real/481.mp4",     "REAL"),
        ("dataset/raw/real/599.mp4",     "REAL"),
        ("dataset/raw/fake/866_878.mp4", "FAKE"),
        ("dataset/raw/fake/878_866.mp4", "FAKE"),
        ("dataset/raw/fake/481_469.mp4", "FAKE"),
        ("dataset/raw/fake/599_585.mp4", "FAKE"),
    ]
    correct = total = 0
    for path, expected in reg:
        full = os.path.join(BASE_DIR, path)
        if not os.path.exists(full):
            logger.warning("Missing: %s", full)
            continue
        cap = cv2.VideoCapture(full)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idxs = np.linspace(0, max(0, n - 1), 10, dtype=int)
        probs = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            arr = np.expand_dims(cv2.resize(rgb, INPUT_SIZE,
                                            interpolation=cv2.INTER_LINEAR).astype(np.float32), 0)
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
        logger.info("  %s %-20s real_prob=%.4f → %s (expected %s)",
                    icon, os.path.basename(path), real_prob, predicted, expected)
    logger.info("Regression: %d/%d", correct, total)
    return correct, total

# ============================================================
# MAIN
# ============================================================

def main():
    logger.info("=" * 60)
    logger.info("DeepGuard Phase 10D — FF++ Full Retraining")
    logger.info("=" * 60)

    protected = load_protected_ids()
    logger.info("Protected IDs: %s", protected)

    # ── Step 1: Extract face crops from FF++ real videos ───────
    real_videos = [f for f in os.listdir(FFPP_REAL) if f.endswith('.mp4')] if os.path.exists(FFPP_REAL) else []
    fake_videos = [f for f in os.listdir(FFPP_FAKE) if f.endswith('.mp4')] if os.path.exists(FFPP_FAKE) else []

    logger.info("FF++ real videos: %d | fake videos: %d", len(real_videos), len(fake_videos))

    if real_videos:
        logger.info("Extracting faces from FF++ real videos...")
        extract_faces_from_videos(FFPP_REAL, FACES_REAL, "real", protected, max_per_video=35)

    if fake_videos:
        logger.info("Extracting faces from FF++ fake videos...")
        extract_faces_from_videos(FFPP_FAKE, FACES_FAKE, "fake", protected, max_per_video=35)

    # ── Step 2: Load all faces ─────────────────────────────────
    logger.info("Loading all face images...")
    X_train, X_val, y_train, y_val = load_all_faces(protected)

    # ── Step 3: Train ──────────────────────────────────────────
    best_model = train(X_train, y_train, X_val, y_val)

    # ── Step 4: Regression check ───────────────────────────────
    logger.info("Running regression evaluation...")
    correct, total = evaluate_regression(best_model)

    # ── Step 5: Deploy if passes ───────────────────────────────
    if correct >= 7 and total > 0:
        # Backup original
        backup = ORIG_MODEL.replace(".keras", "_backup_pre10d.keras")
        if not os.path.exists(backup):
            shutil.copy2(ORIG_MODEL, backup)
        # Replace production model
        shutil.copy2(NEW_MODEL, ORIG_MODEL)
        # Replace generalized too so ensemble uses new model
        shutil.copy2(NEW_MODEL, GEN_MODEL)
        logger.info("✅ NEW MODEL DEPLOYED — regression %d/%d", correct, total)
        logger.info("   Restart the server to load the new model.")
    elif correct >= 6:
        # Keep ensemble but update generalized model
        shutil.copy2(NEW_MODEL, GEN_MODEL)
        logger.info("⚠️  Partial improvement (%d/%d) — updated generalized model", correct, total)
        logger.info("   Restart the server to pick up the new generalized model.")
    else:
        logger.warning("❌ Regression not passed (%d/%d). No deployment.", correct, total)
        logger.warning("   New model saved to: %s", NEW_MODEL)

    logger.info("Done.")

if __name__ == "__main__":
    main()
