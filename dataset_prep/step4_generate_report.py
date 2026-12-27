import os
import json
from dataset_prep.config import RAW_DIR, FRAMES_DIR, FACES_DIR, SPLIT_DIR, CLASSES

def generate_report():
    print("Generating Dataset Report...")
    
    report = {
        'source_videos': {'real': 0, 'fake': 0, 'total': 0},
        'extracted_frames': {'real': 0, 'fake': 0, 'total': 0},
        'detected_faces': {'real': 0, 'fake': 0, 'total': 0},
        'splits': {
            'train': {'real': 0, 'fake': 0, 'total': 0},
            'validation': {'real': 0, 'fake': 0, 'total': 0},
            'test': {'real': 0, 'fake': 0, 'total': 0}
        }
    }

    # Count Videos
    for c in CLASSES:
        d = os.path.join(RAW_DIR, c)
        if os.path.exists(d):
            count = len([f for f in os.listdir(d) if f.endswith(('.mp4', '.avi', '.mov'))])
            report['source_videos'][c] = count
            report['source_videos']['total'] += count

    # Count Frames
    for c in CLASSES:
        d = os.path.join(FRAMES_DIR, c)
        if os.path.exists(d):
            count = len([f for f in os.listdir(d) if f.endswith(('.jpg', '.png'))])
            report['extracted_frames'][c] = count
            report['extracted_frames']['total'] += count

    # Count Faces
    for c in CLASSES:
        d = os.path.join(FACES_DIR, c)
        if os.path.exists(d):
            count = len([f for f in os.listdir(d) if f.endswith(('.jpg', '.png'))])
            report['detected_faces'][c] = count
            report['detected_faces']['total'] += count

    # Count Splits
    for split in ['train', 'validation', 'test']:
        for c in CLASSES:
            d = os.path.join(SPLIT_DIR, split, c)
            if os.path.exists(d):
                count = len([f for f in os.listdir(d) if f.endswith(('.jpg', '.png'))])
                report['splits'][split][c] = count
                report['splits'][split]['total'] += count

    report_path = os.path.join(os.path.dirname(SPLIT_DIR), 'dataset_report.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=4)

    print(f"Report saved to {report_path}")
    print(json.dumps(report, indent=4))
    return report

if __name__ == "__main__":
    generate_report()
