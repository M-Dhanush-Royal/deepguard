import os
import shutil
import random
import json
from tqdm import tqdm
from dataset_prep.config import FACES_DIR, SPLIT_DIR, CLASSES, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, RANDOM_SEED

def split_dataset():
    print(f"Starting dataset split (Train:{TRAIN_RATIO}, Val:{VAL_RATIO}, Test:{TEST_RATIO})")
    random.seed(RANDOM_SEED)

    stats = {
        'total_faces_processed': 0,
        'train': {'real': 0, 'fake': 0},
        'validation': {'real': 0, 'fake': 0},
        'test': {'real': 0, 'fake': 0}
    }

    for c in CLASSES:
        faces_class_dir = os.path.join(FACES_DIR, c)
        if not os.path.exists(faces_class_dir):
            continue

        faces = [f for f in os.listdir(faces_class_dir) if f.endswith(('.jpg', '.png'))]
        if not faces:
            print(f"No face images found in {faces_class_dir}")
            continue

        # Group faces by source video to prevent data leakage
        # Filename format from step 2: "face_VIDEONAME_frame_0000.jpg"
        # We need to extract the VIDEONAME.
        video_groups = {}
        for face in faces:
            # face_test_video_frame_0000.jpg -> test_video
            # Remove "face_" prefix and "_frame_XXXX.jpg" suffix
            parts = face.split("_frame_")
            if len(parts) == 2:
                video_name = parts[0].replace("face_", "", 1)
            else:
                # Fallback if naming convention wasn't followed
                video_name = face 
            
            if video_name not in video_groups:
                video_groups[video_name] = []
            video_groups[video_name].append(face)

        video_names = list(video_groups.keys())
        random.shuffle(video_names)

        total_videos = len(video_names)
        train_end = int(total_videos * TRAIN_RATIO)
        val_end = train_end + int(total_videos * VAL_RATIO)

        train_videos = video_names[:train_end]
        val_videos = video_names[train_end:val_end]
        test_videos = video_names[val_end:]

        # Copy files to respective split directories
        def copy_files(video_list, split_name):
            for v_name in tqdm(video_list, desc=f"Copying {c} to {split_name}"):
                for face_file in video_groups[v_name]:
                    src = os.path.join(faces_class_dir, face_file)
                    dst = os.path.join(SPLIT_DIR, split_name, c, face_file)
                    shutil.copy2(src, dst)
                    stats[split_name][c] += 1
                    stats['total_faces_processed'] += 1

        copy_files(train_videos, 'train')
        copy_files(val_videos, 'validation')
        copy_files(test_videos, 'test')

    print("\nDataset Split Complete.")
    print(json.dumps(stats, indent=4))
    return stats

if __name__ == "__main__":
    split_dataset()
