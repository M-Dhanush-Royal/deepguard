"""
Diagnostic: print mean p_orig and p_gen per video for ensemble threshold tuning.
"""
import os, sys, json
import numpy as np, cv2

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

MODEL_DIR  = os.path.join(BASE_DIR, "models", "saved", "advanced")
ORIG_MODEL = os.path.join(MODEL_DIR, "advanced_attention_best.keras")
GEN_MODEL  = os.path.join(MODEL_DIR, "advanced_attention_generalized.keras")
RAW_REAL   = os.path.join(BASE_DIR, "dataset", "raw", "real")
RAW_FAKE   = os.path.join(BASE_DIR, "dataset", "raw", "fake")
MANIFEST   = os.path.join(BASE_DIR, "regression_manifest.json")

VIDEOS = {
    "866.mp4":     ("REAL", RAW_REAL),
    "878.mp4":     ("REAL", RAW_REAL),
    "481.mp4":     ("REAL", RAW_REAL),
    "599.mp4":     ("REAL", RAW_REAL),
    "866_878.mp4": ("FAKE", RAW_FAKE),
    "878_866.mp4": ("FAKE", RAW_FAKE),
    "481_469.mp4": ("FAKE", RAW_FAKE),
    "599_585.mp4": ("FAKE", RAW_FAKE),
}

import tensorflow as tf
print("Loading orig model...")
orig = tf.keras.models.load_model(ORIG_MODEL)
print("Loading gen model...")
gen  = tf.keras.models.load_model(GEN_MODEL)
print("Both models loaded.\n")

def preprocess(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    return np.expand_dims(resized.astype(np.float32), axis=0)

def eval_video(path, max_frames=20, step=5):
    cap = cv2.VideoCapture(path)
    frames, idx = [], 0
    while len(frames) < max_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, f = cap.read()
        if not ret: break
        frames.append(f)
        idx += step
    cap.release()
    p_origs, p_gens = [], []
    for f in frames:
        arr = preprocess(f)
        p_origs.append(float(orig.predict(arr, verbose=0)[0][0]))
        p_gens.append(float(gen.predict(arr,  verbose=0)[0][0]))
    return p_origs, p_gens

print(f"{'File':<20} {'GT':<6} {'mean_p_orig':>12} {'mean_p_gen':>11} {'orig_says':>10} {'gen_says':>10}")
print("-" * 74)

for fname, (gt, folder) in VIDEOS.items():
    path = os.path.join(folder, fname)
    p_origs, p_gens = eval_video(path)
    mo = np.mean(p_origs)
    mg = np.mean(p_gens)
    orig_lbl = "REAL" if mo >= 0.08  else "FAKE"
    gen_lbl  = "REAL" if mg >= 0.20  else "FAKE"
    print(f"{fname:<20} {gt:<6} {mo:>12.4f} {mg:>11.4f} {orig_lbl:>10} {gen_lbl:>10}")

print()
print("Thresholds used for display: orig=0.08, gen=0.20")
print("Adjust GEN_REAL_THRESHOLD in EnsembleDetector based on above.")
