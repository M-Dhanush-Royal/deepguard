import os
import json
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

# IMPORTANT:
# Phase 6 uses the clean identity-level split_v2 dataset.
DATASET_DIR = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "split_v2"
)

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "models",
    "saved"
)

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


# ------------------------------------------------------------
# IMAGE / TRAINING CONFIGURATION
# ------------------------------------------------------------

IMG_SIZE = (224, 224)

BATCH_SIZE = 32

INITIAL_EPOCHS = 8

FINE_TUNE_EPOCHS = 12

SEED = 42

AUTOTUNE = tf.data.AUTOTUNE


# ------------------------------------------------------------
# CLASS MAPPING
# ------------------------------------------------------------

# Explicit class order.
#
# 0 = REAL
# 1 = FAKE
#
# NEVER allow alphabetical ordering to decide this.
CLASS_NAMES = [
    "real",
    "fake"
]

REAL_CLASS = 0
FAKE_CLASS = 1


# ============================================================
# DATASET PATHS
# ============================================================

TRAIN_DIR = os.path.join(
    DATASET_DIR,
    "train"
)

VAL_DIR = os.path.join(
    DATASET_DIR,
    "validation"
)

TEST_DIR = os.path.join(
    DATASET_DIR,
    "test"
)


# ============================================================
# MODEL PATHS
# ============================================================

BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "deepfake_efficientnetb0_best.keras"
)

FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "deepfake_efficientnetb0_final.keras"
)

METRICS_PATH = os.path.join(
    MODEL_DIR,
    "evaluation_metrics.json"
)


# ============================================================
# HEADER
# ============================================================

print()
print("=" * 72)
print("PHASE 6 — EFFICIENTNETB0 DEEPFAKE DETECTOR")
print("=" * 72)

print()
print("Project:")
print(PROJECT_ROOT)

print()
print("Dataset:")
print(DATASET_DIR)

print()
print("Class mapping:")
print("0 = REAL")
print("1 = FAKE")


# ============================================================
# DATASET IMAGE COUNT
# ============================================================

def count_images(folder):

    extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp"
    }

    if not os.path.exists(folder):
        return 0

    count = 0

    for root, _, files in os.walk(folder):

        for filename in files:

            extension = os.path.splitext(
                filename
            )[1].lower()

            if extension in extensions:
                count += 1

    return count


# ============================================================
# DATASET CHECK
# ============================================================

def check_dataset():

    print()
    print("=" * 72)
    print("CHECKING DATASET")
    print("=" * 72)

    required_dirs = [
        TRAIN_DIR,
        VAL_DIR,
        TEST_DIR
    ]

    for directory in required_dirs:

        if not os.path.isdir(directory):

            raise FileNotFoundError(
                f"\nDataset directory not found:\n{directory}"
            )

    splits = {

        "TRAIN": TRAIN_DIR,

        "VALIDATION": VAL_DIR,

        "TEST": TEST_DIR

    }

    for split_name, split_dir in splits.items():

        real_dir = os.path.join(
            split_dir,
            "real"
        )

        fake_dir = os.path.join(
            split_dir,
            "fake"
        )

        real_count = count_images(
            real_dir
        )

        fake_count = count_images(
            fake_dir
        )

        print()
        print(split_name)
        print("-" * 40)

        print(
            f"REAL : {real_count}"
        )

        print(
            f"FAKE : {fake_count}"
        )

        print(
            f"TOTAL: {real_count + fake_count}"
        )

        if real_count == 0:

            raise RuntimeError(
                f"\nNo real images found in:\n{real_dir}"
            )

        if fake_count == 0:

            raise RuntimeError(
                f"\nNo fake images found in:\n{fake_dir}"
            )


# ============================================================
# LOAD DATASETS
# ============================================================

def load_datasets():

    print()
    print("=" * 72)
    print("LOADING DATASETS")
    print("=" * 72)

    train_ds = (
        tf.keras.utils.image_dataset_from_directory(

            TRAIN_DIR,

            labels="inferred",

            label_mode="binary",

            class_names=CLASS_NAMES,

            image_size=IMG_SIZE,

            batch_size=BATCH_SIZE,

            shuffle=True,

            seed=SEED
        )
    )

    val_ds = (
        tf.keras.utils.image_dataset_from_directory(

            VAL_DIR,

            labels="inferred",

            label_mode="binary",

            class_names=CLASS_NAMES,

            image_size=IMG_SIZE,

            batch_size=BATCH_SIZE,

            shuffle=False
        )
    )

    test_ds = (
        tf.keras.utils.image_dataset_from_directory(

            TEST_DIR,

            labels="inferred",

            label_mode="binary",

            class_names=CLASS_NAMES,

            image_size=IMG_SIZE,

            batch_size=BATCH_SIZE,

            shuffle=False
        )
    )

    print()
    print("CLASS MAPPING")
    print("-" * 40)

    print(
        "Train classes     :",
        train_ds.class_names
    )

    print(
        "Validation classes:",
        val_ds.class_names
    )

    print(
        "Test classes      :",
        test_ds.class_names
    )

    expected = [
        "real",
        "fake"
    ]

    if train_ds.class_names != expected:

        raise RuntimeError(
            "Unexpected train class mapping: "
            f"{train_ds.class_names}"
        )

    if val_ds.class_names != expected:

        raise RuntimeError(
            "Unexpected validation class mapping: "
            f"{val_ds.class_names}"
        )

    if test_ds.class_names != expected:

        raise RuntimeError(
            "Unexpected test class mapping: "
            f"{test_ds.class_names}"
        )

    # --------------------------------------------------------
    # Performance pipeline
    # --------------------------------------------------------

    train_ds = train_ds.prefetch(
        AUTOTUNE
    )

    val_ds = val_ds.cache().prefetch(
        AUTOTUNE
    )

    test_ds = test_ds.cache().prefetch(
        AUTOTUNE
    )

    return (
        train_ds,
        val_ds,
        test_ds
    )


# ============================================================
# DATA AUGMENTATION
# ============================================================

# Keep augmentation conservative.
#
# Deepfake detection depends on subtle facial artifacts.
# Excessive transformations can remove useful artifacts.

data_augmentation = tf.keras.Sequential(

    [

        layers.RandomFlip(
            "horizontal"
        ),

        layers.RandomRotation(
            0.02
        ),

        layers.RandomZoom(
            0.05
        ),

        layers.RandomContrast(
            0.05
        )

    ],

    name="data_augmentation"
)


# ============================================================
# BUILD MODEL
# ============================================================

def build_model():

    print()
    print("=" * 72)
    print("BUILDING EFFICIENTNETB0")
    print("=" * 72)

    # --------------------------------------------------------
    # EfficientNetB0 backbone
    # --------------------------------------------------------

    base_model = EfficientNetB0(

        weights="imagenet",

        include_top=False,

        input_shape=(

            IMG_SIZE[0],

            IMG_SIZE[1],

            3

        )

    )

    # --------------------------------------------------------
    # Phase 6A:
    # Freeze EfficientNet backbone.
    # --------------------------------------------------------

    base_model.trainable = False

    # --------------------------------------------------------
    # Input
    # --------------------------------------------------------

    inputs = layers.Input(

        shape=(

            IMG_SIZE[0],

            IMG_SIZE[1],

            3

        ),

        name="input_image"

    )

    # --------------------------------------------------------
    # Data augmentation
    # --------------------------------------------------------

    x = data_augmentation(
        inputs
    )

    # --------------------------------------------------------
    # EfficientNet
    #
    # training=False keeps BatchNorm stable.
    # --------------------------------------------------------

    x = base_model(

        x,

        training=False

    )

    # --------------------------------------------------------
    # Classification head
    # --------------------------------------------------------

    x = layers.GlobalAveragePooling2D()(
        x
    )

    x = layers.Dropout(
        0.35
    )(x)

    x = layers.Dense(
        128,
        activation="relu"
    )(x)

    x = layers.Dropout(
        0.30
    )(x)

    output = layers.Dense(

        1,

        activation="sigmoid",

        name="deepfake_probability"

    )(x)

    model = models.Model(

        inputs=inputs,

        outputs=output,

        name="EfficientNetB0_DeepfakeDetector"

    )

    return (
        model,
        base_model
    )


# ============================================================
# COMPILE MODEL
# ============================================================

def compile_model(
    model,
    learning_rate=1e-4
):

    model.compile(

        optimizer=tf.keras.optimizers.Adam(

            learning_rate=learning_rate

        ),

        loss=tf.keras.losses.BinaryCrossentropy(),

        metrics=[

            tf.keras.metrics.BinaryAccuracy(

                name="accuracy",

                threshold=0.5

            ),

            tf.keras.metrics.Precision(

                name="precision"

            ),

            tf.keras.metrics.Recall(

                name="recall"

            ),

            tf.keras.metrics.AUC(

                name="auc",

                curve="ROC"

            )

        ]

    )


# ============================================================
# INITIAL TRAINING CALLBACKS
# ============================================================

def create_initial_callbacks():

    callbacks = [

        ModelCheckpoint(

            filepath=BEST_MODEL_PATH,

            monitor="val_auc",

            mode="max",

            save_best_only=True,

            save_weights_only=False,

            verbose=1

        ),

        EarlyStopping(

            monitor="val_auc",

            mode="max",

            patience=3,

            restore_best_weights=True,

            verbose=1

        ),

        ReduceLROnPlateau(

            monitor="val_loss",

            mode="min",

            factor=0.5,

            patience=1,

            min_lr=1e-6,

            verbose=1

        )

    ]

    return callbacks


# ============================================================
# FINE-TUNING CALLBACKS
# ============================================================

def create_fine_tune_callbacks():

    callbacks = [

        ModelCheckpoint(

            filepath=BEST_MODEL_PATH,

            monitor="val_auc",

            mode="max",

            save_best_only=True,

            save_weights_only=False,

            verbose=1

        ),

        EarlyStopping(

            monitor="val_auc",

            mode="max",

            patience=4,

            restore_best_weights=True,

            verbose=1

        ),

        ReduceLROnPlateau(

            monitor="val_loss",

            mode="min",

            factor=0.5,

            patience=2,

            min_lr=1e-7,

            verbose=1

        )

    ]

    return callbacks


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights():

    real_count = count_images(

        os.path.join(

            TRAIN_DIR,

            "real"

        )

    )

    fake_count = count_images(

        os.path.join(

            TRAIN_DIR,

            "fake"

        )

    )

    total = (
        real_count +
        fake_count
    )

    real_weight = (

        total /

        (2.0 * real_count)

    )

    fake_weight = (

        total /

        (2.0 * fake_count)

    )

    class_weights = {

        REAL_CLASS: real_weight,

        FAKE_CLASS: fake_weight

    }

    print()
    print("=" * 72)
    print("CLASS WEIGHTS")
    print("=" * 72)

    print(
        f"REAL weight: {real_weight:.4f}"
    )

    print(
        f"FAKE weight: {fake_weight:.4f}"
    )

    return class_weights


# ============================================================
# DATASET SANITY CHECK
# ============================================================

def inspect_dataset(
    ds,
    name
):

    print()
    print("=" * 72)
    print(
        f"{name} DATASET SANITY CHECK"
    )
    print("=" * 72)

    labels = []

    for _, batch_labels in ds:

        labels.extend(

            batch_labels.numpy()

            .flatten()

            .astype(int)

            .tolist()

        )

    labels = np.asarray(
        labels
    )

    unique, counts = np.unique(

        labels,

        return_counts=True

    )

    for label, count in zip(
        unique,
        counts
    ):

        label_name = (

            "REAL"

            if label == REAL_CLASS

            else "FAKE"

        )

        print(
            f"{label} = {label_name}: {count}"
        )

    print(
        f"Total samples: {len(labels)}"
    )


# ============================================================
# PHASE 6A — INITIAL TRAINING
# ============================================================

def train_model(

    model,

    train_ds,

    val_ds,

    class_weights

):

    print()
    print("=" * 72)
    print("PHASE 6A — INITIAL TRAINING")
    print("=" * 72)

    print()
    print(
        "EfficientNetB0 backbone is FROZEN."
    )

    print(
        "Only the classification head is trainable."
    )

    print()
    print(
        f"Maximum epochs: {INITIAL_EPOCHS}"
    )

    callbacks = create_initial_callbacks()

    history = model.fit(

        train_ds,

        validation_data=val_ds,

        epochs=INITIAL_EPOCHS,

        class_weight=class_weights,

        callbacks=callbacks,

        verbose=1

    )

    return history


# ============================================================
# PHASE 6B — FINE-TUNING
# ============================================================

def fine_tune_model(

    model,

    base_model,

    train_ds,

    val_ds,

    class_weights

):

    print()
    print("=" * 72)
    print("PHASE 6B — EFFICIENTNETB0 FINE-TUNING")
    print("=" * 72)

    print()
    print(
        "Preparing EfficientNetB0 for fine-tuning..."
    )

    # --------------------------------------------------------
    # Unfreeze backbone
    # --------------------------------------------------------

    base_model.trainable = True

    # --------------------------------------------------------
    # Freeze lower 70% of EfficientNet.
    #
    # Fine-tune only the upper 30%.
    # --------------------------------------------------------

    fine_tune_from = int(

        len(base_model.layers) * 0.70

    )

    for layer in base_model.layers:

        layer.trainable = True

    for layer in base_model.layers[
        :fine_tune_from
    ]:

        layer.trainable = False

    # --------------------------------------------------------
    # Keep BatchNormalization frozen.
    #
    # This is important for stable transfer learning.
    # --------------------------------------------------------

    for layer in base_model.layers:

        if isinstance(

            layer,

            tf.keras.layers.BatchNormalization

        ):

            layer.trainable = False

    # --------------------------------------------------------
    # Count trainable layers
    # --------------------------------------------------------

    trainable_layers = sum(

        1

        for layer in base_model.layers

        if layer.trainable

    )

    frozen_layers = sum(

        1

        for layer in base_model.layers

        if not layer.trainable

    )

    print()
    print(
        f"Total EfficientNet layers : "
        f"{len(base_model.layers)}"
    )

    print(
        f"Frozen EfficientNet layers: "
        f"{frozen_layers}"
    )

    print(
        f"Trainable EfficientNet layers: "
        f"{trainable_layers}"
    )

    print()
    print(
        "BatchNormalization layers remain frozen."
    )

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Recompile after changing trainable status.
    #
    # Use a much smaller learning rate.
    # --------------------------------------------------------

    compile_model(

        model,

        learning_rate=1e-5

    )

    print()
    print(
        "Fine-tuning learning rate: 1e-5"
    )

    print(
        f"Maximum fine-tuning epochs: "
        f"{FINE_TUNE_EPOCHS}"
    )

    callbacks = create_fine_tune_callbacks()

    history = model.fit(

        train_ds,

        validation_data=val_ds,

        epochs=FINE_TUNE_EPOCHS,

        class_weight=class_weights,

        callbacks=callbacks,

        verbose=1

    )

    return history


# ============================================================
# PREDICTIONS
# ============================================================

def get_predictions(

    model,

    dataset

):

    y_true = []

    y_prob = []

    for images, labels in dataset:

        probabilities = model.predict(

            images,

            verbose=0

        ).reshape(-1)

        y_prob.extend(

            probabilities.tolist()

        )

        y_true.extend(

            labels.numpy()

            .reshape(-1)

            .astype(int)

            .tolist()

        )

    return (

        np.asarray(y_true),

        np.asarray(y_prob)

    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(

    model,

    dataset,

    dataset_name

):

    print()
    print("=" * 72)
    print(
        f"{dataset_name} EVALUATION"
    )
    print("=" * 72)

    y_true, y_prob = get_predictions(

        model,

        dataset

    )

    # --------------------------------------------------------
    # Default classification threshold
    # --------------------------------------------------------

    y_pred = (

        y_prob >= 0.5

    ).astype(int)

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(

        y_true,

        y_pred

    )

    precision = precision_score(

        y_true,

        y_pred,

        zero_division=0

    )

    recall = recall_score(

        y_true,

        y_pred,

        zero_division=0

    )

    f1 = f1_score(

        y_true,

        y_pred,

        zero_division=0

    )

    cm = confusion_matrix(

        y_true,

        y_pred,

        labels=[

            REAL_CLASS,

            FAKE_CLASS

        ]

    )

    if len(
        np.unique(y_true)
    ) == 2:

        auc = roc_auc_score(

            y_true,

            y_prob

        )

    else:

        auc = float("nan")

    # --------------------------------------------------------
    # Print metrics
    # --------------------------------------------------------

    print()

    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall   : {recall:.4f}"
    )

    print(
        f"F1 Score : {f1:.4f}"
    )

    print(
        f"ROC AUC  : {auc:.4f}"
    )

    print()
    print(
        "Confusion Matrix:"
    )

    print(cm)

    print()

    print(
        classification_report(

            y_true,

            y_pred,

            labels=[

                REAL_CLASS,

                FAKE_CLASS

            ],

            target_names=[

                "REAL",

                "FAKE"

            ],

            zero_division=0

        )

    )

    # --------------------------------------------------------
    # Probability diagnostics
    # --------------------------------------------------------

    real_probs = y_prob[
        y_true == REAL_CLASS
    ]

    fake_probs = y_prob[
        y_true == FAKE_CLASS
    ]

    print()
    print(
        "Probability diagnostic"
    )

    print(
        "-" * 40
    )

    if len(real_probs) > 0:

        print(

            "Average REAL probability: "

            f"{np.mean(real_probs):.4f}"

        )

        print(

            "REAL probability std: "

            f"{np.std(real_probs):.4f}"

        )

    if len(fake_probs) > 0:

        print(

            "Average FAKE probability: "

            f"{np.mean(fake_probs):.4f}"

        )

        print(

            "FAKE probability std: "

            f"{np.std(fake_probs):.4f}"

        )

    # --------------------------------------------------------
    # Return metrics
    # --------------------------------------------------------

    return {

        "accuracy":
            float(accuracy),

        "precision":
            float(precision),

        "recall":
            float(recall),

        "f1_score":
            float(f1),

        "roc_auc":
            float(auc),

        "confusion_matrix":
            cm.tolist(),

        "samples":
            int(len(y_true)),

        "average_real_probability":
            (
                float(np.mean(real_probs))
                if len(real_probs) > 0
                else None
            ),

        "average_fake_probability":
            (
                float(np.mean(fake_probs))
                if len(fake_probs) > 0
                else None
            ),

        "real_probability_std":
            (
                float(np.std(real_probs))
                if len(real_probs) > 0
                else None
            ),

        "fake_probability_std":
            (
                float(np.std(fake_probs))
                if len(fake_probs) > 0
                else None
            )

    }


# ============================================================
# SAVE METRICS
# ============================================================

def save_metrics(

    validation_metrics,

    test_metrics

):

    metrics = {

        "project":
            "Real-Time Deepfake Detection",

        "model":
            "EfficientNetB0",

        "dataset":
            "split_v2",

        "image_size":
            list(IMG_SIZE),

        "class_mapping": {

            "0": "REAL",

            "1": "FAKE"

        },

        "validation":
            validation_metrics,

        "test":
            test_metrics

    }

    with open(

        METRICS_PATH,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            metrics,

            file,

            indent=4

        )

    print()
    print(
        "Metrics saved to:"
    )

    print(
        METRICS_PATH
    )


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. Dataset check
    # --------------------------------------------------------

    check_dataset()

    # --------------------------------------------------------
    # 2. Load datasets
    # --------------------------------------------------------

    (

        train_ds,

        val_ds,

        test_ds

    ) = load_datasets()

    # --------------------------------------------------------
    # 3. Dataset sanity checks
    # --------------------------------------------------------

    inspect_dataset(

        val_ds,

        "VALIDATION"

    )

    inspect_dataset(

        test_ds,

        "TEST"

    )

    # --------------------------------------------------------
    # 4. Class weights
    # --------------------------------------------------------

    class_weights = (
        calculate_class_weights()
    )

    # --------------------------------------------------------
    # 5. Build model
    # --------------------------------------------------------

    (

        model,

        base_model

    ) = build_model()

    # --------------------------------------------------------
    # 6. Compile Phase 6A model
    # --------------------------------------------------------

    compile_model(

        model,

        learning_rate=1e-4

    )

    print()
    print("=" * 72)
    print("MODEL SUMMARY")
    print("=" * 72)

    model.summary()

    # --------------------------------------------------------
    # 7. Phase 6A
    # --------------------------------------------------------

    train_model(

        model,

        train_ds,

        val_ds,

        class_weights

    )

    # --------------------------------------------------------
    # 8. Load best Phase 6A model
    #
    # This ensures Phase 6B starts from the best checkpoint,
    # rather than simply the final epoch.
    # --------------------------------------------------------

    if not os.path.exists(
        BEST_MODEL_PATH
    ):

        raise FileNotFoundError(

            "Best model was not created:\n"

            f"{BEST_MODEL_PATH}"

        )

    print()
    print("=" * 72)
    print("LOADING BEST PHASE 6A MODEL")
    print("=" * 72)

    model = tf.keras.models.load_model(

        BEST_MODEL_PATH

    )

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # The loaded model contains the EfficientNet backbone.
    # Find it by name.
    # --------------------------------------------------------

    try:

        base_model = model.get_layer(
            "efficientnetb0"
        )

    except ValueError:

        raise RuntimeError(

            "Could not find EfficientNetB0 backbone "
            "inside the loaded model."

        )

    # --------------------------------------------------------
    # 9. Phase 6B
    # --------------------------------------------------------

    fine_tune_model(

        model,

        base_model,

        train_ds,

        val_ds,

        class_weights

    )

    # --------------------------------------------------------
    # 10. Load final best model
    # --------------------------------------------------------

    if not os.path.exists(
        BEST_MODEL_PATH
    ):

        raise FileNotFoundError(

            "Best model was not created:\n"

            f"{BEST_MODEL_PATH}"

        )

    print()
    print("=" * 72)
    print("LOADING FINAL BEST MODEL")
    print("=" * 72)

    model = tf.keras.models.load_model(

        BEST_MODEL_PATH

    )

    # --------------------------------------------------------
    # 11. Validation evaluation
    # --------------------------------------------------------

    validation_metrics = evaluate_model(

        model,

        val_ds,

        "VALIDATION"

    )

    # --------------------------------------------------------
    # 12. Final test evaluation
    # --------------------------------------------------------

    test_metrics = evaluate_model(

        model,

        test_ds,

        "FINAL TEST"

    )

    # --------------------------------------------------------
    # 13. Save metrics
    # --------------------------------------------------------

    save_metrics(

        validation_metrics,

        test_metrics

    )

    # --------------------------------------------------------
    # 14. Save final model
    # --------------------------------------------------------

    model.save(

        FINAL_MODEL_PATH

    )

    # --------------------------------------------------------
    # 15. Final output
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print("PHASE 6 COMPLETE")
    print("=" * 72)

    print()
    print("Best model:")

    print(
        BEST_MODEL_PATH
    )

    print()
    print("Final model:")

    print(
        FINAL_MODEL_PATH
    )

    print()
    print("Metrics:")

    print(
        METRICS_PATH
    )

    print()
    print("=" * 72)
    print("TRAINING PIPELINE COMPLETE")
    print("=" * 72)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()