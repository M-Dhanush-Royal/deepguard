import os
import cv2
import json
from tqdm import tqdm
from dataset_prep.config import FRAMES_DIR, FACES_DIR, CLASSES, FACE_TARGET_SIZE

def extract_faces():
    print("Starting face extraction using OpenCV Haar Cascades...")
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    stats = {'total_frames_processed': 0, 'faces_found': 0, 'no_face_found': 0, 'failed_read': 0}

    for c in CLASSES:
        frames_class_dir = os.path.join(FRAMES_DIR, c)
        faces_class_dir = os.path.join(FACES_DIR, c)

        if not os.path.exists(frames_class_dir):
            continue

        frames = [f for f in os.listdir(frames_class_dir) if f.endswith(('.jpg', '.png'))]
        if not frames:
            print(f"No frames found in {frames_class_dir}.")
            continue

        for frame_file in tqdm(frames, desc=f"Detecting faces in {c} frames"):
            frame_path = os.path.join(frames_class_dir, frame_file)
            img = cv2.imread(frame_path)
            
            if img is None:
                stats['failed_read'] += 1
                continue
                
            stats['total_frames_processed'] += 1
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

            if len(faces) == 0:
                stats['no_face_found'] += 1
                continue

            # Take the largest face
            faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
            x, y, w, h = faces[0]

            # Add a small margin
            margin_x = int(w * 0.2)
            margin_y = int(h * 0.2)
            
            ih, iw = img.shape[:2]
            x1 = max(0, x - margin_x)
            y1 = max(0, y - margin_y)
            x2 = min(iw, x + w + margin_x)
            y2 = min(ih, y + h + margin_y)

            face_crop = img[y1:y2, x1:x2]
            
            if face_crop.size == 0:
                stats['no_face_found'] += 1
                continue
                
            # Resize to target size (224x224)
            try:
                face_resized = cv2.resize(face_crop, FACE_TARGET_SIZE)
                
                # Save face
                face_filename = f"face_{frame_file}"
                face_path = os.path.join(faces_class_dir, face_filename)
                
                cv2.imwrite(face_path, face_resized)
                stats['faces_found'] += 1
            except Exception as e:
                stats['failed_read'] += 1

    print("\nFace Extraction Complete.")
    print(json.dumps(stats, indent=4))
    return stats

if __name__ == "__main__":
    extract_faces()
