import os
import cv2
from dataset_prep.config import SPLIT_DIR, CLASSES, FACE_TARGET_SIZE

def run_quality_check():
    print("Running Quality Check...")
    issues_found = 0
    total_images = 0

    class_counts = {c: 0 for c in CLASSES}

    for split in ['train', 'validation', 'test']:
        for c in CLASSES:
            d = os.path.join(SPLIT_DIR, split, c)
            if not os.path.exists(d):
                continue

            images = [f for f in os.listdir(d) if f.endswith(('.jpg', '.png'))]
            for img_name in images:
                total_images += 1
                class_counts[c] += 1
                img_path = os.path.join(d, img_name)
                
                # Check readability and dimensions
                img = cv2.imread(img_path)
                if img is None:
                    print(f"ERROR: Unreadable image {img_path}")
                    issues_found += 1
                    continue
                
                if img.shape[:2] != FACE_TARGET_SIZE[::-1]: # cv2 shape is (h, w), target is (w, h)
                    print(f"WARNING: Incorrect dimension for {img_path}. Expected {FACE_TARGET_SIZE}, got {img.shape[:2][::-1]}")
                    issues_found += 1

    print("\nQuality Check Summary:")
    print(f"Total Images Checked: {total_images}")
    print(f"Issues Found: {issues_found}")
    
    if total_images > 0:
        real_ratio = class_counts['real'] / total_images
        fake_ratio = class_counts['fake'] / total_images
        print(f"Class Balance -> REAL: {real_ratio*100:.1f}%, FAKE: {fake_ratio*100:.1f}%")
        
        if abs(real_ratio - fake_ratio) > 0.4:
            print("WARNING: Significant class imbalance detected!")

    if issues_found == 0:
        print("[PASS] Quality Check Passed: All images are valid and properly sized.")
    else:
        print("[FAIL] Quality Check Failed: Found corrupted or incorrectly sized images.")
    
    return issues_found

if __name__ == "__main__":
    run_quality_check()
