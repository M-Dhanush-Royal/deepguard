import os
import argparse
import sys

# Ensure project root is in Python Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset_prep.config import create_directories, RAW_DIR, CLASSES

def generate_dummy_videos():
    """Generates a few seconds of dummy video with a moving 'face' for testing the pipeline."""
    import cv2
    import numpy as np
    
    print("Generating dummy test videos...")
    for c in CLASSES:
        for i in range(2):
            video_name = f"dummy_{c}_{i}.mp4"
            video_path = os.path.join(RAW_DIR, c, video_name)
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(video_path, fourcc, 20.0, (640, 480))
            
            for frame_num in range(60): # 3 seconds
                frame = np.ones((480, 640, 3), dtype=np.uint8) * 200 # gray background
                
                # Draw a "face" that MediaPipe can hopefully detect, or at least we test extraction
                # Wait, MediaPipe needs a realistic face. It might fail on simple shapes.
                # If it fails, our pipeline gracefully ignores it. 
                # Let's draw a crude face.
                center_x = 320 + int(100 * np.sin(frame_num * 0.1))
                center_y = 240
                
                # Head
                cv2.circle(frame, (center_x, center_y), 100, (150, 150, 200), -1)
                # Eyes
                cv2.circle(frame, (center_x - 30, center_y - 20), 10, (0, 0, 0), -1)
                cv2.circle(frame, (center_x + 30, center_y - 20), 10, (0, 0, 0), -1)
                # Mouth
                cv2.ellipse(frame, (center_x, center_y + 30), (40, 20), 0, 0, 180, (0, 0, 255), 5)
                
                out.write(frame)
            out.release()
    print("Dummy videos generated.")

def run_pipeline(test_mode=False):
    print("="*50)
    print(" DEEPGUARD DATASET PREPARATION PIPELINE")
    print("="*50)

    print("\n[STEP 0] Initialization")
    create_directories()
    
    if test_mode:
        generate_dummy_videos()

    print("\n[STEP 1] Extracting Frames")
    import dataset_prep.step1_extract_frames as step1
    step1.extract_frames()

    print("\n[STEP 2] Extracting Faces")
    import dataset_prep.step2_extract_faces as step2
    step2.extract_faces()

    print("\n[STEP 3] Splitting Dataset")
    import dataset_prep.step3_split_dataset as step3
    step3.split_dataset()

    print("\n[STEP 4] Generating Report")
    import dataset_prep.step4_generate_report as step4
    step4.generate_report()

    print("\n[STEP 5] Quality Check")
    import dataset_prep.step5_quality_check as step5
    issues = step5.run_quality_check()

    print("\n[STEP 6] Testing TF Data Loader")
    import dataset_prep.step6_tf_pipeline as step6
    train, val, test = step6.get_tf_datasets(batch_size=2)
    if train:
        for images, labels in train.take(1):
            print(f"TF Dataset verified! Batch shape: {images.shape}, Labels shape: {labels.shape}")

    print("="*50)
    print(" PIPELINE COMPLETE")
    print(f" Status: {'PASS' if issues == 0 else 'PARTIAL/FAIL'}")
    print("="*50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run DeepGuard Dataset Preparation Pipeline")
    parser.add_argument('--test-mode', action='store_true', help="Generate dummy videos and test the pipeline end-to-end")
    args = parser.parse_args()
    
    run_pipeline(args.test_mode)
