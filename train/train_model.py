"""
DeepGuard — TensorFlow Keras Model Training Script

Train the EfficientNetB0-based deepfake detector on your dataset.

Usage:
    python train/train_model.py --data_dir ./dataset --epochs 20 --batch_size 32

Dataset Structure:
    dataset/
    ├── train/
    │   ├── real/      # Real face images
    │   └── fake/      # Fake/manipulated face images
    └── val/
        ├── real/
        └── fake/

Supported datasets:
    - FaceForensics++ (FF++)
    - Celeb-DF
    - DFDC (DeepFake Detection Challenge)
    - Custom datasets in the above folder structure

Output:
    models/deepguard_model.h5  — Trained weights
    train/training_history.png  — Accuracy/loss plots
"""

import os
import sys
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

def build_model(input_size=224, fine_tune_layers=20):
    """Build EfficientNetB0 model for binary classification."""
    base_model = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=(input_size, input_size, 3)
    )

    # Freeze early layers
    for layer in base_model.layers[:-fine_tune_layers]:
        layer.trainable = False

    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dropout(0.3),
        Dense(256, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])

    return model

def train(args):
    """Main training loop."""
    print("=" * 60)
    print("  🛡️  DeepGuard — TensorFlow Keras Model Training")
    print("=" * 60)
    print(f"  Dataset:     {args.data_dir}")
    print(f"  Epochs:      {args.epochs}")
    print(f"  Batch size:  {args.batch_size}")
    print(f"  Input size:  {args.input_size}x{args.input_size}")
    print(f"  Output:      {args.output}")
    print("=" * 60)

    # Data Generators
    print("\n📂 Loading dataset...")
    
    train_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.efficientnet.preprocess_input,
        rotation_range=20,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        zoom_range=0.1
    )

    val_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.efficientnet.preprocess_input
    )

    train_generator = train_datagen.flow_from_directory(
        os.path.join(args.data_dir, 'train'),
        target_size=(args.input_size, args.input_size),
        batch_size=args.batch_size,
        class_mode='binary'
    )

    val_generator = val_datagen.flow_from_directory(
        os.path.join(args.data_dir, 'val'),
        target_size=(args.input_size, args.input_size),
        batch_size=args.batch_size,
        class_mode='binary'
    )
    
    print(f"   Classes: {train_generator.class_indices}")

    # Build model
    print("\n📦 Building model...")
    model = build_model(args.input_size, args.fine_tune)
    
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()

    # Callbacks
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    checkpoint = ModelCheckpoint(
        args.output,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )

    # Training
    print("\n🚀 Starting training...\n")
    
    history = model.fit(
        train_generator,
        epochs=args.epochs,
        validation_data=val_generator,
        callbacks=[checkpoint, early_stop, reduce_lr]
    )

    print(f"\n✅ Training complete!")
    print(f"   Model saved to: {args.output}")

    # Plot history
    try:
        plot_history(history.history, os.path.join('train', 'training_history.png'))
    except Exception as e:
        print(f"   Could not save plot: {e}")

def plot_history(history, save_path):
    """Plot and save training history."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history['accuracy'], label='Train Acc', linewidth=2)
    axes[0].plot(history['val_accuracy'], label='Val Acc', linewidth=2)
    axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history['loss'], label='Train Loss', linewidth=2)
    axes[1].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"   Training plots saved to: {save_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='DeepGuard Keras Training')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to dataset directory')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--input_size', type=int, default=224,
                        help='Input image size')
    parser.add_argument('--fine_tune', type=int, default=20,
                        help='Number of base layers to fine-tune')
    parser.add_argument('--output', type=str, default='models/deepguard_model.h5',
                        help='Output model weights path')

    args = parser.parse_args()
    train(args)
