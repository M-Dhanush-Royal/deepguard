import os
import re
import time
import json
import random
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# ============================================================
# REPRODUCIBILITY SEED & ENVIRONMENT
# ============================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

PROJECT_ROOT = Path(r"d:\royal\my projects\realtimedeepfake")
DATASET_DIR = PROJECT_ROOT / "dataset" / "split_v3"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "validation"

ADVANCED_DIR = PROJECT_ROOT / "models" / "saved" / "advanced"
ADVANCED_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = ADVANCED_DIR / "advanced_attention_best.keras"
HISTORY_PATH = ADVANCED_DIR / "training_history.json"
CONFIG_PATH = ADVANCED_DIR / "training_config.json"
VAL_RESULTS_PATH = ADVANCED_DIR / "validation_results.json"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
STAGE1_EPOCHS = 8
STAGE1_LR = 1e-3
STAGE2_EPOCHS = 15
STAGE2_LR = 1e-4

print("=" * 80)
print("DEEPGUARD ADVANCED DEEPFAKE MODEL — STEP M2 TRAINING PIPELINE")
print("=" * 80)
print(f"TensorFlow Version: {tf.__version__}")
print(f"Train Directory:    {TRAIN_DIR}")
print(f"Val Directory:      {VAL_DIR}")
print(f"Output Directory:   {ADVANCED_DIR}")
print("Test Data Status:   STRICTLY FROZEN / NOT LOADED")

# ============================================================
# 1. DISCOVER & AUDIT DATASET
# ============================================================
def discover_records(folder):
    pattern = r"^face_(.+)_frame_(\d+)\.(jpg|jpeg|png|bmp|webp)$"
    records = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            m = re.match(pattern, p.name, re.IGNORECASE)
            if m:
                source = m.group(1)
                frame = int(m.group(2))
                label = 0 if "_" in source else 1  # 1 = REAL, 0 = FAKE
                records.append({
                    "path": str(p),
                    "filename": p.name,
                    "source": source,
                    "frame": frame,
                    "label": label,
                })
    return records

train_records = discover_records(TRAIN_DIR)
val_records = discover_records(VAL_DIR)

print(f"\nDiscovered Train Records: {len(train_records)}")
print(f"Discovered Val Records:   {len(val_records)}")

# Verify train / val source isolation — per class.
# FF++ fake filenames (e.g. 951_947.mp4) share the leading numeric ID with the
# corresponding real video (951.mp4), so a global source-set intersection would
# produce false positives. The real safety invariant is that no real identity
# appears in both train/real and val/real, and no fake identity appears in both
# train/fake and val/fake.
train_real_sources = set(r["source"] for r in train_records if r["label"] == 1)
train_fake_sources = set(r["source"] for r in train_records if r["label"] == 0)
val_real_sources   = set(r["source"] for r in val_records   if r["label"] == 1)
val_fake_sources   = set(r["source"] for r in val_records   if r["label"] == 0)

overlap_real = train_real_sources & val_real_sources
overlap_fake = train_fake_sources & val_fake_sources
if overlap_real:
    raise RuntimeError(f"FATAL: Real source overlap between train and val: {overlap_real}")
if overlap_fake:
    raise RuntimeError(f"FATAL: Fake source overlap between train and val: {overlap_fake}")
print(f"Source Isolation Verified (REAL): {len(train_real_sources)} train / {len(val_real_sources)} val — 0 overlap")
print(f"Source Isolation Verified (FAKE): {len(train_fake_sources)} train / {len(val_fake_sources)} val — 0 overlap")

# ============================================================
# 2. SOURCE-BALANCED SAMPLE WEIGHTS (TRAINING ONLY)
# ============================================================
train_counts = Counter(r["source"] for r in train_records)
mean_count = np.mean(list(train_counts.values()))
source_weights = {s: float(mean_count / c) for s, c in train_counts.items()}
raw_weights = np.array([source_weights[r["source"]] for r in train_records], dtype=np.float32)
sample_weights = raw_weights / np.mean(raw_weights)

print("\nTraining Source Sample Weights:")
for s, c in sorted(train_counts.items()):
    w = source_weights[s]
    lbl = "REAL" if "_" not in s else "FAKE"
    print(f"  {s:12s} N={c:4d} ({lbl}) -> raw_weight={w:.4f}")

# ============================================================
# 3. ROBUST DATA AUGMENTATION (FORENSIC-PRESERVING)
# ============================================================
def augment_image_tensor(image):
    """
    Forensic-preserving augmentation pipeline:
    - Horizontal Flip (p=0.5)
    - Brightness Jitter (+-15%)
    - Contrast Jitter (0.85 - 1.15)
    - Saturation Jitter (0.85 - 1.15)
    - Mild JPEG compression simulation (quality 45-95, p=0.5)
    - Mild Gaussian blur (3x3 depthwise kernel, p=0.3)
    - Mild Gaussian noise (std=3.0, p=0.4)
    - Mild Cutout (single 20x20 patch zeroed, p=0.3)
    Preserves dynamic range [0, 255].
    """
    # 1. Flip
    image = tf.image.random_flip_left_right(image)

    # 2. Brightness
    image = tf.image.random_brightness(image, max_delta=35.0)

    # 3. Contrast
    image = tf.image.random_contrast(image, lower=0.85, upper=1.15)

    # 4. Saturation
    image = tf.image.random_saturation(image, lower=0.85, upper=1.15)

    # 5. JPEG Compression simulation (p=0.5)
    def apply_jpeg(img):
        img_u8 = tf.cast(tf.clip_by_value(img, 0.0, 255.0), tf.uint8)
        quality = tf.random.uniform([], minval=45, maxval=95, dtype=tf.int32)
        adjusted = tf.image.adjust_jpeg_quality(img_u8, quality)
        return tf.cast(adjusted, tf.float32)

    image = tf.cond(tf.random.uniform([]) > 0.5, lambda: apply_jpeg(image), lambda: image)

    # 6. Gaussian blur (p=0.3)
    def apply_blur(img):
        kernel = tf.constant([
            [1.0/16.0, 2.0/16.0, 1.0/16.0],
            [2.0/16.0, 4.0/16.0, 2.0/16.0],
            [1.0/16.0, 2.0/16.0, 1.0/16.0]
        ], dtype=tf.float32)
        kernel = kernel[:, :, tf.newaxis, tf.newaxis]
        kernel = tf.tile(kernel, [1, 1, 3, 1])
        img_4d = img[tf.newaxis, ...]
        blurred = tf.nn.depthwise_conv2d(img_4d, kernel, strides=[1, 1, 1, 1], padding='SAME')
        return blurred[0]

    image = tf.cond(tf.random.uniform([]) > 0.7, lambda: apply_blur(image), lambda: image)

    # 7. Additive Gaussian noise (p=0.4)
    def apply_noise(img):
        noise = tf.random.normal(tf.shape(img), mean=0.0, stddev=3.0)
        return img + noise

    image = tf.cond(tf.random.uniform([]) > 0.6, lambda: apply_noise(image), lambda: image)

    # 8. Mild Cutout / Erasing (p=0.3)
    def apply_cutout(img):
        h, w = 224, 224
        patch_size = 20
        y = tf.random.uniform([], minval=0, maxval=h - patch_size, dtype=tf.int32)
        x = tf.random.uniform([], minval=0, maxval=w - patch_size, dtype=tf.int32)
        mask = tf.ones((patch_size, patch_size, 3), dtype=tf.float32)
        paddings = [[y, h - y - patch_size], [x, w - x - patch_size], [0, 0]]
        mask = 1.0 - tf.pad(mask, paddings)
        return img * mask

    image = tf.cond(tf.random.uniform([]) > 0.7, lambda: apply_cutout(image), lambda: image)

    # Final safety clip
    image = tf.clip_by_value(image, 0.0, 255.0)
    return image

def load_train_item(path, label, weight):
    raw = tf.io.read_file(path)
    img = tf.image.decode_image(raw, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, IMG_SIZE, method=tf.image.ResizeMethod.BILINEAR)
    img = tf.cast(img, tf.float32)
    img = augment_image_tensor(img)
    return img, tf.cast(label, tf.float32), tf.cast(weight, tf.float32)

def load_val_item(path, label):
    raw = tf.io.read_file(path)
    img = tf.image.decode_image(raw, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, IMG_SIZE, method=tf.image.ResizeMethod.BILINEAR)
    img = tf.cast(img, tf.float32)
    return img, tf.cast(label, tf.float32)

# Build tf.data datasets
train_paths = np.array([r["path"] for r in train_records], dtype=str)
train_labels = np.array([r["label"] for r in train_records], dtype=np.float32)

val_paths = np.array([r["path"] for r in val_records], dtype=str)
val_labels = np.array([r["label"] for r in val_records], dtype=np.float32)

AUTOTUNE = tf.data.AUTOTUNE

train_ds = tf.data.Dataset.from_tensor_slices((train_paths, train_labels, sample_weights))
train_ds = train_ds.shuffle(buffer_size=len(train_records), seed=SEED, reshuffle_each_iteration=True)
train_ds = train_ds.map(load_train_item, num_parallel_calls=AUTOTUNE)
train_ds = train_ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
val_ds = val_ds.map(load_val_item, num_parallel_calls=AUTOTUNE)
val_ds = val_ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)

# ============================================================
# 4. ATTENTION-AUGMENTED MULTI-SCALE SPATIAL MODEL
# ============================================================
def build_advanced_model():
    """
    Backbone: EfficientNetB0 (ImageNet pre-trained)
    Multi-Scale Extraction:
      - Mid-scale: block4c_add (14x14x80) -> captures local edge/seam artifacts
      - Deep-scale: top_activation (7x7x1280) -> captures high-level semantic inconsistencies
    Attention Mechanisms:
      - Mid-scale CBAM (Channel Attention + Spatial Attention)
      - Deep-scale CBAM (Channel Attention + Spatial Attention)
    Dual Pooling:
      - GlobalAveragePooling + GlobalMaxPooling for both scales -> 2720-dim feature vector
    Classification Head:
      - Dense(256) + BatchNorm + Dropout(0.4)
      - Dense(64) + BatchNorm + Dropout(0.2)
      - Dense(1, sigmoid) -> REAL probability in [0, 1]
    """
    base = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3)
    )
    base.trainable = False

    inputs = layers.Input(shape=(224, 224, 3), name="face_input")

    # Multi-scale backbone extraction
    mid_raw = base.get_layer("block4c_add").output
    deep_raw = base.get_layer("top_activation").output
    backbone = models.Model(inputs=base.input, outputs=[mid_raw, deep_raw], name="efficientnetb0_backbone")

    mid_feat, deep_feat = backbone(inputs, training=False)

    # --- CBAM 1: Mid-scale Attention (14x14x80) ---
    ch_mid = 80
    r_mid = 8
    d1_mid = layers.Dense(ch_mid // r_mid, activation="relu", name="cbam_mid_d1")
    d2_mid = layers.Dense(ch_mid, name="cbam_mid_d2")
    avg_mid = layers.Reshape((1, 1, ch_mid))(layers.GlobalAveragePooling2D()(mid_feat))
    max_mid = layers.Reshape((1, 1, ch_mid))(layers.GlobalMaxPooling2D()(mid_feat))
    ca_mid = layers.Activation("sigmoid", name="cbam_mid_ca_sig")(layers.Add()([d2_mid(d1_mid(avg_mid)), d2_mid(d1_mid(max_mid))]))
    mid_ca = layers.Multiply(name="cbam_mid_ca_mult")([mid_feat, ca_mid])

    avg_s_mid = tf.keras.ops.mean(mid_ca, axis=-1, keepdims=True)
    max_s_mid = tf.keras.ops.max(mid_ca, axis=-1, keepdims=True)
    concat_s_mid = layers.Concatenate(axis=-1)([avg_s_mid, max_s_mid])
    sa_mid = layers.Conv2D(1, 7, padding="same", activation="sigmoid", use_bias=False, name="cbam_mid_sa_conv")(concat_s_mid)
    mid_cbam = layers.Multiply(name="cbam_mid_sa_mult")([mid_ca, sa_mid])

    # --- CBAM 2: Deep-scale Attention (7x7x1280) ---
    ch_deep = 1280
    r_deep = 16
    d1_deep = layers.Dense(ch_deep // r_deep, activation="relu", name="cbam_deep_d1")
    d2_deep = layers.Dense(ch_deep, name="cbam_deep_d2")
    avg_deep = layers.Reshape((1, 1, ch_deep))(layers.GlobalAveragePooling2D()(deep_feat))
    max_deep = layers.Reshape((1, 1, ch_deep))(layers.GlobalMaxPooling2D()(deep_feat))
    ca_deep = layers.Activation("sigmoid", name="cbam_deep_ca_sig")(layers.Add()([d2_deep(d1_deep(avg_deep)), d2_deep(d1_deep(max_deep))]))
    deep_ca = layers.Multiply(name="cbam_deep_ca_mult")([deep_feat, ca_deep])

    avg_s_deep = tf.keras.ops.mean(deep_ca, axis=-1, keepdims=True)
    max_s_deep = tf.keras.ops.max(deep_ca, axis=-1, keepdims=True)
    concat_s_deep = layers.Concatenate(axis=-1)([avg_s_deep, max_s_deep])
    sa_deep = layers.Conv2D(1, 7, padding="same", activation="sigmoid", use_bias=False, name="cbam_deep_sa_conv")(concat_s_deep)
    deep_cbam = layers.Multiply(name="cbam_deep_sa_mult")([deep_ca, sa_deep])

    # --- Dual Pooling & Multi-Scale Fusion ---
    mid_avg_pool = layers.GlobalAveragePooling2D(name="pool_mid_avg")(mid_cbam)
    mid_max_pool = layers.GlobalMaxPooling2D(name="pool_mid_max")(mid_cbam)

    deep_avg_pool = layers.GlobalAveragePooling2D(name="pool_deep_avg")(deep_cbam)
    deep_max_pool = layers.GlobalMaxPooling2D(name="pool_deep_max")(deep_cbam)

    fused = layers.Concatenate(name="multiscale_concat")([mid_avg_pool, mid_max_pool, deep_avg_pool, deep_max_pool])

    # --- Classification Head ---
    x = layers.Dropout(0.4, name="head_dropout1")(fused)
    x = layers.Dense(256, activation="relu", name="head_dense1")(x)
    x = layers.BatchNormalization(name="head_bn1")(x)
    x = layers.Dropout(0.3, name="head_dropout2")(x)
    x = layers.Dense(64, activation="relu", name="head_dense2")(x)
    x = layers.BatchNormalization(name="head_bn2")(x)
    x = layers.Dropout(0.2, name="head_dropout3")(x)

    outputs = layers.Dense(1, activation="sigmoid", name="real_probability")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="DeepGuard_Advanced_Attention_Spatial")
    return model, base

# ============================================================
# 5. VALIDATION EVALUATION ROUTINE
# ============================================================
def evaluate_model_on_val(model, val_records, title="VALIDATION"):
    print(f"\n--- {title} ---")
    start_time = time.time()
    raw_images = []
    y_true = []
    sources = []
    for r in val_records:
        raw = tf.io.read_file(r["path"])
        img = tf.image.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, IMG_SIZE)
        img = tf.cast(img, tf.float32)
        raw_images.append(img)
        y_true.append(r["label"])
        sources.append(r["source"])

    X_val = tf.stack(raw_images)
    y_true = np.array(y_true, dtype=int)

    # Measure latency
    t0 = time.time()
    preds = model.predict(X_val, batch_size=BATCH_SIZE, verbose=0).flatten()
    infer_duration = time.time() - t0
    ms_per_frame = (infer_duration / len(val_records)) * 1000.0

    roc = float(roc_auc_score(y_true, preds))
    pr = float(average_precision_score(y_true, preds))

    # Evaluate at tau = 0.034 (baseline comparison)
    p_034 = (preds >= 0.034).astype(int)
    cm_034 = confusion_matrix(y_true, p_034)
    spec_034 = float(cm_034[0, 0] / (cm_034[0, 0] + cm_034[0, 1]))
    rec_034 = float(recall_score(y_true, p_034, zero_division=0))
    acc_034 = float(accuracy_score(y_true, p_034))
    prec_034 = float(precision_score(y_true, p_034, zero_division=0))
    f1_034 = float(f1_score(y_true, p_034, zero_division=0))
    bacc_034 = 0.5 * (rec_034 + spec_034)

    # Evaluate at tau = 0.50 (balanced decision boundary)
    p_050 = (preds >= 0.50).astype(int)
    cm_050 = confusion_matrix(y_true, p_050)
    spec_050 = float(cm_050[0, 0] / (cm_050[0, 0] + cm_050[0, 1]))
    rec_050 = float(recall_score(y_true, p_050, zero_division=0))
    acc_050 = float(accuracy_score(y_true, p_050))
    prec_050 = float(precision_score(y_true, p_050, zero_division=0))
    f1_050 = float(f1_score(y_true, p_050, zero_division=0))
    bacc_050 = 0.5 * (rec_050 + spec_050)

    # Source-wise breakdown
    source_results = {}
    for s in sorted(set(sources)):
        mask = [src == s for src in sources]
        s_preds = preds[mask]
        s_y = y_true[mask]
        s_bin_034 = (s_preds >= 0.034).astype(int)
        s_bin_050 = (s_preds >= 0.50).astype(int)
        s_acc_034 = float(accuracy_score(s_y, s_bin_034))
        s_acc_050 = float(accuracy_score(s_y, s_bin_050))
        mean_p = float(np.mean(s_preds))
        source_results[s] = {
            "count": int(sum(mask)),
            "ground_truth": "REAL" if "_" not in s else "FAKE",
            "mean_pred": mean_p,
            "accuracy_tau_0.034": s_acc_034,
            "accuracy_tau_0.50": s_acc_050,
        }
        print(f"  Source {s:12s} N={sum(mask):3d} ({source_results[s]['ground_truth']}): "
              f"MeanPred={mean_p:.4f} | Acc@0.034={s_acc_034*100:5.1f}% | Acc@0.50={s_acc_050*100:5.1f}%")

    print(f"\nSummary [{title}]:")
    print(f"  ROC-AUC:            {roc:.6f}")
    print(f"  PR-AUC:             {pr:.6f}")
    print(f"  Accuracy (@0.50):   {acc_050:.6f} | (@0.034): {acc_034:.6f}")
    print(f"  Balanced Acc(@0.50):{bacc_050:.6f} | (@0.034): {bacc_034:.6f}")
    print(f"  Specificity (@0.50):{spec_050:.6f} | (@0.034): {spec_034:.6f}")
    print(f"  Recall (@0.50):     {rec_050:.6f} | (@0.034): {rec_034:.6f}")
    print(f"  Precision (@0.50):  {prec_050:.6f} | (@0.034): {prec_034:.6f}")
    print(f"  F1 (@0.50):         {f1_050:.6f} | (@0.034): {f1_034:.6f}")
    print(f"  Inference Latency:  {ms_per_frame:.2f} ms/frame")

    return {
        "roc_auc": roc,
        "pr_auc": pr,
        "tau_0.034": {
            "accuracy": acc_034,
            "precision": prec_034,
            "recall": rec_034,
            "specificity": spec_034,
            "f1": f1_034,
            "balanced_accuracy": bacc_034,
            "confusion_matrix": {
                "tn": int(cm_034[0, 0]),
                "fp": int(cm_034[0, 1]),
                "fn": int(cm_034[1, 0]),
                "tp": int(cm_034[1, 1]),
            },
        },
        "tau_0.50": {
            "accuracy": acc_050,
            "precision": prec_050,
            "recall": rec_050,
            "specificity": spec_050,
            "f1": f1_050,
            "balanced_accuracy": bacc_050,
            "confusion_matrix": {
                "tn": int(cm_050[0, 0]),
                "fp": int(cm_050[0, 1]),
                "fn": int(cm_050[1, 0]),
                "tp": int(cm_050[1, 1]),
            },
        },
        "source_breakdown": source_results,
        "latency_ms_per_frame": ms_per_frame,
    }

# ============================================================
# 6. EXECUTE TRAINING PIPELINE
# ============================================================
training_start_time = time.time()
model, base = build_advanced_model()

total_params = model.count_params()
trainable_stage1 = sum(p.numpy().size for p in model.trainable_weights)

print("\nModel Architecture Summary:")
print(f"  Total Parameters:        {total_params:,}")
print(f"  Stage 1 Trainable:       {trainable_stage1:,}")
print(f"  Stage 1 Frozen Backbone: {total_params - trainable_stage1:,}")

# STAGE 1: Train Attention & Classification Heads (Backbone Frozen)
print("\n" + "=" * 80)
print("STAGE 1: TRAINING ATTENTION & HEADS (8 EPOCHS, LR=1e-3)")
print("=" * 80)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=STAGE1_LR),
    loss=tf.keras.losses.BinaryCrossentropy(),
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name="accuracy"),
        tf.keras.metrics.AUC(name="auc", curve="ROC"),
        tf.keras.metrics.AUC(name="pr_auc", curve="PR"),
    ]
)

stage1_history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=STAGE1_EPOCHS,
    verbose=1
)

stage1_val_eval = evaluate_model_on_val(model, val_records, title="POST-STAGE 1 VALIDATION")

# STAGE 2: Fine-Tuning Upper Backbone with Attention
print("\n" + "=" * 80)
print("STAGE 2: FINE-TUNING UPPER BACKBONE + ATTENTION (15 EPOCHS, LR=1e-4 -> DECAY)")
print("=" * 80)

# Unfreeze top 50 layers of EfficientNetB0, keep BatchNorm frozen for numerical stability
base.trainable = True
total_base_layers = len(base.layers)
unfreeze_from = max(0, total_base_layers - 50)

for i, layer in enumerate(base.layers):
    if i < unfreeze_from or isinstance(layer, layers.BatchNormalization):
        layer.trainable = False
    else:
        layer.trainable = True

trainable_stage2 = sum(p.numpy().size for p in model.trainable_weights)
print(f"Backbone Total Layers:     {total_base_layers}")
print(f"Unfrozen Backbone Layers:  {sum(1 for l in base.layers if l.trainable)}")
print(f"Stage 2 Trainable Params:  {trainable_stage2:,}")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=STAGE2_LR),
    loss=tf.keras.losses.BinaryCrossentropy(),
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name="accuracy"),
        tf.keras.metrics.AUC(name="auc", curve="ROC"),
        tf.keras.metrics.AUC(name="pr_auc", curve="PR"),
    ]
)

stage2_callbacks = [
    callbacks.ReduceLROnPlateau(
        monitor="val_auc",
        mode="max",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    ),
    callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
]

stage2_history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=STAGE2_EPOCHS,
    callbacks=stage2_callbacks,
    verbose=1
)

total_duration = time.time() - training_start_time
print(f"\nTotal Training Duration: {total_duration:.1f} seconds ({total_duration/60.0:.2f} minutes)")

# Final Validation Evaluation
final_val_eval = evaluate_model_on_val(model, val_records, title="FINAL BEST CHECKPOINT VALIDATION")

# Save Best Model
print(f"\nSaving Best Advanced Model to: {BEST_MODEL_PATH}")
model.save(str(BEST_MODEL_PATH))

# Compute SHA-256
with open(BEST_MODEL_PATH, "rb") as f:
    model_sha256 = hashlib.sha256(f.read()).hexdigest().upper()
print(f"Saved Model SHA-256: {model_sha256}")

# Save History & Config
full_history = {
    "stage1": {k: [float(v) for v in vals] for k, vals in stage1_history.history.items()},
    "stage2": {k: [float(v) for v in vals] for k, vals in stage2_history.history.items()},
}
with open(HISTORY_PATH, "w") as f:
    json.dump(full_history, f, indent=2)

config_data = {
    "architecture": "EfficientNetB0 + MultiScale (block4c_add & top_activation) + Dual CBAM Attention",
    "total_parameters": total_params,
    "stage1_trainable_params": trainable_stage1,
    "stage2_trainable_params": trainable_stage2,
    "input_shape": [224, 224, 3],
    "output": "real_probability (in [0, 1])",
    "loss": "BinaryCrossentropy",
    "batch_size": BATCH_SIZE,
    "stage1_epochs_completed": len(stage1_history.epoch),
    "stage2_epochs_completed": len(stage2_history.epoch),
    "total_epochs": len(stage1_history.epoch) + len(stage2_history.epoch),
    "training_duration_seconds": total_duration,
    "model_path": str(BEST_MODEL_PATH),
    "model_sha256": model_sha256,
}
with open(CONFIG_PATH, "w") as f:
    json.dump(config_data, f, indent=2)

with open(VAL_RESULTS_PATH, "w") as f:
    json.dump(final_val_eval, f, indent=2)

print("\n" + "=" * 80)
print("ADVANCED MODEL STEP M2 TRAINING COMPLETE")
print("=" * 80)
