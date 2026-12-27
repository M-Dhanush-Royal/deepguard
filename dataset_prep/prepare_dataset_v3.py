"""
prepare_dataset_v3.py -- FaceForensics++ identity-stratified split
Reads regression_manifest.json to exclude protected IDs.
Usage: python dataset_prep/prepare_dataset_v3.py --real_dir <path> --fake_dir <path>
"""

import os, re, sys, json, random, argparse, datetime
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np

SEED = 42
random.seed(SEED); np.random.seed(SEED)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

MANIFEST_PATH = Path(__file__).resolve().parent.parent / "regression_manifest.json"

def load_protected_ids():
    if not MANIFEST_PATH.exists():
        print("[WARN] regression_manifest.json not found.")
        return set()
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        m = json.load(f)
    ids = set(str(i) for i in m.get("protected_identity_ids", []))
    print(f"[Manifest] Protected IDs: {sorted(ids)}")
    return ids

def get_face_detector():
    from models.face_detector import MultiFaceDetector
    return MultiFaceDetector()

def extract_id(filename):
    stem = Path(filename).stem
    match = re.match(r"^(\d+)", stem)
    return match.group(1) if match else stem

def extract_crops(video_path, face_detector, vid_id, out_dir, max_frames=80, target_fps=3.0):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(fps / target_fps))
    idxs = list(range(0, total, step))
    if len(idxs) > max_frames:
        idxs = sorted(random.sample(idxs, max_frames))
    saved = 0
    for fi in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        faces = face_detector.detect(frame)
        if not faces:
            continue
        face = sorted(faces, key=lambda f: f["bbox"][2]*f["bbox"][3], reverse=True)[0]
        x,y,w,h = [int(v) for v in face["bbox"]]
        mg = int(max(w,h)*0.15)
        x1,y1 = max(0,x-mg), max(0,y-mg)
        x2,y2 = min(frame.shape[1],x+w+mg), min(frame.shape[0],y+h+mg)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0 or min(crop.shape[:2]) < 30:
            continue
        crop = cv2.resize(crop, (224,224), interpolation=cv2.INTER_LINEAR)
        fpath = out_dir / f"face_{vid_id}_frame_{fi:06d}.jpg"
        cv2.imwrite(str(fpath), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved += 1
    cap.release()
    return saved

def split_pairs(pairs, train_frac, val_frac):
    ids = [p[0] for p in pairs]
    random.shuffle(ids)
    n = len(ids)
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)
    return {
        "train":      set(ids[:n_train]),
        "validation": set(ids[n_train:n_train+n_val]),
        "test":       set(ids[n_train+n_val:]),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real_dir",   required=True)
    ap.add_argument("--fake_dir",   required=True)
    ap.add_argument("--out_dir",    default="dataset/split_v3")
    ap.add_argument("--max_videos", type=int,   default=100)
    ap.add_argument("--max_frames", type=int,   default=80)
    ap.add_argument("--target_fps", type=float, default=3.0)
    ap.add_argument("--train_frac", type=float, default=0.70)
    ap.add_argument("--val_frac",   type=float, default=0.15)
    args = ap.parse_args()

    real_dir = Path(args.real_dir)
    fake_dir = Path(args.fake_dir)
    out_dir  = Path(args.out_dir)
    t0 = datetime.datetime.now()

    print("="*60)
    print("PREPARE_DATASET_V3  —  FF++ Identity-Stratified")
    print("="*60)

    protected = load_protected_ids()
    det = get_face_detector()

    def gather(vdir, limit, use_full_stem=False):
        """Collect (protection_id, crop_id, path) triples.
        protection_id: leading digits only (matches regression_manifest IDs).
        crop_id: leading digits for real videos; full stem for fake videos
                 so that face_920_811_frame_*.jpg != face_920_frame_*.jpg,
                 preserving the underscore-based label convention in discover_records.
        """
        pairs = []
        for v in sorted(vdir.glob("*.mp4")):
            prot_id = extract_id(v.name)   # e.g. '920'
            full_id = Path(v.name).stem    # e.g. '920_811'
            if prot_id in protected:
                print(f"  [SKIP] {v.name} (protected)")
                continue
            crop_id = full_id if use_full_stem else prot_id
            pairs.append((prot_id, crop_id, v))
            if len(pairs) >= limit:
                break
        return pairs

    # Real videos: use leading-digit ID (no underscore → label=REAL in discover_records)
    real_pairs = gather(real_dir, args.max_videos, use_full_stem=False)
    # Fake videos: use full stem  (underscore present → label=FAKE in discover_records)
    fake_pairs = gather(fake_dir, args.max_videos, use_full_stem=True)
    print(f"REAL selected: {len(real_pairs)}  FAKE selected: {len(fake_pairs)}")

    # split_pairs uses the protection_id (index 0) for the split map
    rs = split_pairs([(p[0], p[2]) for p in real_pairs], args.train_frac, args.val_frac)
    fs = split_pairs([(p[0], p[2]) for p in fake_pairs], args.train_frac, args.val_frac)

    for s in ["train","validation","test"]:
        for l in ["real","fake"]:
            (out_dir / s / l).mkdir(parents=True, exist_ok=True)

    stats = defaultdict(int)

    def process(pairs, label, split_map):
        for prot_id, crop_id, vpath in pairs:
            for s in ["train","validation","test"]:
                if prot_id in split_map[s]:
                    dest = out_dir / s / label
                    n = extract_crops(vpath, det, crop_id, dest, args.max_frames, args.target_fps)
                    stats[f"{s}/{label}_crops"] += n
                    stats[f"{s}/{label}_videos"] += 1
                    print(f"  [{s}/{label}] {vpath.name}  id={crop_id}  crops={n}")
                    break

    print("\n[REAL]")
    process(real_pairs, "real", rs)
    print("\n[FAKE]")
    process(fake_pairs, "fake", fs)

    elapsed = (datetime.datetime.now() - t0).total_seconds()
    print(f"\nDone in {elapsed:.1f}s")
    for s in ["train","validation","test"]:
        for l in ["real","fake"]:
            print(f"  {s}/{l}: {stats[f'{s}/{l}_crops']} crops from {stats[f'{s}/{l}_videos']} videos")

    report = {
        "created": datetime.datetime.now().isoformat(),
        "protected_ids_excluded": sorted(protected),
        "split_fractions": {"train": args.train_frac, "validation": args.val_frac,
                            "test": round(1-args.train_frac-args.val_frac, 2)},
        "real_split_ids": {k: sorted(v) for k,v in rs.items()},
        "fake_split_ids": {k: sorted(v) for k,v in fs.items()},
        "stats": dict(stats),
        "duration_seconds": round(elapsed, 1),
        "seed": SEED,
    }
    with open(out_dir/"dataset_v3_report.json","w",encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to {out_dir}/dataset_v3_report.json")
    print("Next: python train/train_advanced_model.py --dataset_dir dataset/split_v3")

if __name__ == "__main__":
    main()