import os
import tensorflow as tf
from dataset_prep.config import SPLIT_DIR, FACE_TARGET_SIZE

def get_tf_datasets(batch_size=32):
    """
    Creates and returns TensorFlow datasets for Train, Validation, and Test.
    Applies the EfficientNet preprocessing function.
    """
    print(f"Setting up TensorFlow data pipeline (Batch Size: {batch_size})")
    
    train_dir = os.path.join(SPLIT_DIR, 'train')
    val_dir = os.path.join(SPLIT_DIR, 'validation')
    test_dir = os.path.join(SPLIT_DIR, 'test')

    if not os.path.exists(train_dir):
        print("Error: Dataset split directory not found. Please run the preprocessing pipeline first.")
        return None, None, None

    train_ds, val_ds, test_ds = None, None, None
    try:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            labels='inferred',
            label_mode='binary',
            class_names=['real', 'fake'],
            color_mode='rgb',
            batch_size=batch_size,
            image_size=FACE_TARGET_SIZE,
            shuffle=True,
        )

        val_ds = tf.keras.utils.image_dataset_from_directory(
            val_dir,
            labels='inferred',
            label_mode='binary',
            class_names=['real', 'fake'],
            color_mode='rgb',
            batch_size=batch_size,
            image_size=FACE_TARGET_SIZE,
            shuffle=False,
        )

        test_ds = tf.keras.utils.image_dataset_from_directory(
            test_dir,
            labels='inferred',
            label_mode='binary',
            class_names=['real', 'fake'],
            color_mode='rgb',
            batch_size=batch_size,
            image_size=FACE_TARGET_SIZE,
            shuffle=False,
        )
    except ValueError as e:
        print(f"Warning: Could not load datasets (likely empty directories). {e}")
        return None, None, None

    # Preprocessing and Optimization
    # EfficientNetB0 expects inputs scaled depending on tf.keras version. 
    # Current TF includes preprocess_input
    preprocess_input = tf.keras.applications.efficientnet.preprocess_input

    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = train_ds.map(lambda x, y: (preprocess_input(x), y), num_parallel_calls=AUTOTUNE)
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)

    val_ds = val_ds.map(lambda x, y: (preprocess_input(x), y), num_parallel_calls=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

    test_ds = test_ds.map(lambda x, y: (preprocess_input(x), y), num_parallel_calls=AUTOTUNE)
    test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

    print("TF Pipeline ready.")
    return train_ds, val_ds, test_ds

if __name__ == "__main__":
    train, val, test = get_tf_datasets()
    if train:
        for images, labels in train.take(1):
            print("Batch shape:", images.shape)
            print("Labels shape:", labels.shape)
