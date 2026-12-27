import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')

# Subdirectories
RAW_DIR = os.path.join(DATASET_DIR, 'raw')
FRAMES_DIR = os.path.join(DATASET_DIR, 'frames')
FACES_DIR = os.path.join(DATASET_DIR, 'faces')
SPLIT_DIR = os.path.join(DATASET_DIR, 'split')

# Classes
CLASSES = ['real', 'fake']

# Parameters
FRAME_SAMPLE_RATE = 5  # Extract 1 frame out of every 5 (or set to 1 for all)
FACE_TARGET_SIZE = (224, 224)  # Required for EfficientNetB0
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

# Ensure directories exist
def create_directories():
    directories = [
        os.path.join(RAW_DIR, c) for c in CLASSES
    ] + [
        os.path.join(FRAMES_DIR, c) for c in CLASSES
    ] + [
        os.path.join(FACES_DIR, c) for c in CLASSES
    ] + [
        os.path.join(SPLIT_DIR, s, c) for s in ['train', 'validation', 'test'] for c in CLASSES
    ]
    
    for d in directories:
        os.makedirs(d, exist_ok=True)
