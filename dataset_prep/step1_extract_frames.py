import os
import cv2
import json
from tqdm import tqdm
from dataset_prep.config import RAW_DIR, FRAMES_DIR, CLASSES, FRAME_SAMPLE_RATE

def extract_frames():
    print(f"Starting frame extraction... (Sampling 1 in {FRAME_SAMPLE_RATE} frames)")
    stats = {'total_videos': 0, 'failed_videos': 0, 'total_frames_extracted': 0}

    for c in CLASSES:
        raw_class_dir = os.path.join(RAW_DIR, c)
        frames_class_dir = os.path.join(FRAMES_DIR, c)

        if not os.path.exists(raw_class_dir):
            print(f"Warning: Raw directory {raw_class_dir} does not exist. Skipping.")
            continue

        videos = [v for v in os.listdir(raw_class_dir) if v.endswith(('.mp4', '.avi', '.mov'))]
        if not videos:
            print(f"No videos found in {raw_class_dir}.")
            continue

        for video_file in tqdm(videos, desc=f"Extracting {c} videos"):
            video_path = os.path.join(raw_class_dir, video_file)
            video_name = os.path.splitext(video_file)[0]
            
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                stats['failed_videos'] += 1
                continue
                
            stats['total_videos'] += 1
            frame_count = 0
            extracted_count = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                if frame_count % FRAME_SAMPLE_RATE == 0:
                    # Save frame. Use video name as prefix to ensure we can split by video later
                    frame_filename = f"{video_name}_frame_{frame_count:04d}.jpg"
                    frame_path = os.path.join(frames_class_dir, frame_filename)
                    cv2.imwrite(frame_path, frame)
                    extracted_count += 1
                    stats['total_frames_extracted'] += 1
                
                frame_count += 1
            
            cap.release()

    print("\nFrame Extraction Complete.")
    print(json.dumps(stats, indent=4))
    return stats

if __name__ == "__main__":
    extract_frames()
