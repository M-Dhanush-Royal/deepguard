"""
DeepGuard -- Phase 10E: FF++ Model Evaluation on Protected Regression Videos
============================================================================
Evaluates advanced_attention_ffpp.keras on the 8 protected face crops,
then tests a 3-model ensemble (orig10C + gen + ffpp) to see if FF++ helps.
Compares all configurations against the Phase 10D baseline (8/8).
"""

import os, sys, json, glob, datetime
import numpy as np, cv2

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

MODEL_DIR    = os.path.join(BASE_DIR, "models", "saved", "advanced")
ORIG_MODEL   = os.path.join(MODEL_DIR, "advanced_attention_best.keras")
GEN_MODEL    = os.path.join(MODEL_DIR, "advanced_attention_generalized.keras")
FFPP_MODEL   = os.path.join(MODEL_DIR, "advanced_attention_ffpp.keras")
FACES_REAL   = os.path.join(BASE_DIR, "dataset", "faces", "real")
FACES_FAKE   = os.path.join(BASE_DIR, "dataset", "faces", "fake")
REPORTS_DIR  = os.path.join(BASE_DIR, "reports")
SPLIT_V3     = os.path.join(BASE_DIR, "dataset", "split_v3")

THRESHOLD  = 0.080
MAX_CROPS  = 30

VIDEOS = {
    "866.mp4":     ("REAL", "face_866_frame_",     FACES_REAL),
    "878.mp4":     ("REAL", "face_878_frame_",     FACES_REAL),
    "481.mp4":     ("REAL", "face_481_frame_",     FACES_REAL),
    "599.mp4":     ("REAL", "face_599_frame_",     FACES_REAL),
    "866_878.mp4": ("FAKE", "face_866_878_frame_", FACES_FAKE),
    "878_866.mp4": ("FAKE", "face_878_866_frame_", FACES_FAKE),
    "481_469.mp4": ("FAKE", "face_481_469_frame_", FACES_FAKE),
    "599_585.mp4": ("FAKE", "face_599_585_frame_", FACES_FAKE),
}

import tensorflow as tf

def load(path, name):
    print(f"  Loading {name}...")
    m = tf.keras.models.load_model(path)
    print(f"    -> {m.count_params():,} params")
    return m

def get_crops(prefix, face_dir):
    files = sorted(glob.glob(os.path.join(face_dir, prefix + "*.jpg")))[:MAX_CROPS]
    imgs  = [cv2.imread(f) for f in files]
    return [i for i in imgs if i is not None]

def prep(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.expand_dims(cv2.resize(rgb, (224,224), interpolation=cv2.INTER_LINEAR).astype(np.float32), 0)

def eval_single(model, crops, threshold=THRESHOLD):
    """Mean real_prob across crops -> video verdict."""
    probs = [float(model.predict(prep(c), verbose=0)[0][0]) for c in crops]
    mean_real = float(np.mean(probs))
    return 1.0 - mean_real, "REAL" if mean_real >= threshold else "DEEPFAKE"

def eval_ensemble_2model(orig, gen, crops):
    """Phase 10D ensemble: trust orig if REAL, else use gen."""
    frame_labels, p_origs = [], []
    GEN_T = 0.20
    for c in crops:
        arr  = prep(c)
        po   = float(orig.predict(arr, verbose=0)[0][0])
        pg   = float(gen.predict(arr,  verbose=0)[0][0])
        p_origs.append(po)
        if po >= THRESHOLD:
            frame_labels.append("REAL")
        elif pg >= GEN_T:
            frame_labels.append("SUSPICIOUS")
        else:
            frame_labels.append("FAKE")
    real_n = frame_labels.count("REAL")
    fake_n = len(frame_labels) - real_n
    verdict = "REAL" if real_n > fake_n else "DEEPFAKE"
    return 1.0 - float(np.mean(p_origs)), verdict

def eval_ensemble_3model(orig, gen, ffpp, crops):
    """3-model ensemble: majority vote across all three."""
    frame_labels = []
    p_origs = []
    GEN_T  = 0.20
    FFPP_T = 0.080
    for c in crops:
        arr = prep(c)
        po  = float(orig.predict(arr, verbose=0)[0][0])
        pg  = float(gen.predict(arr,  verbose=0)[0][0])
        pf  = float(ffpp.predict(arr, verbose=0)[0][0])
        p_origs.append(po)
        # Each model votes
        votes_real = sum([po >= THRESHOLD, pg >= GEN_T, pf >= FFPP_T])
        if votes_real >= 2:
            frame_labels.append("REAL")
        else:
            frame_labels.append("FAKE")
    real_n = frame_labels.count("REAL")
    fake_n = len(frame_labels) - real_n
    verdict = "REAL" if real_n > fake_n else "DEEPFAKE"
    return 1.0 - float(np.mean(p_origs)), verdict

def score(v, gt):
    expected = "REAL" if gt == "REAL" else "DEEPFAKE"
    return v == expected, expected

def run():
    print("=" * 70)
    print("PHASE 10E -- FF++ MODEL EVALUATION")
    print("=" * 70)
    ts = datetime.datetime.utcnow().isoformat()

    print("\n[1] Loading models")
    orig  = load(ORIG_MODEL, "orig10C")
    gen   = load(GEN_MODEL,  "generalized")
    ffpp  = load(FFPP_MODEL, "ffpp")

    print(f"\n[2] Evaluating 8 protected videos")
    print("-" * 70)
    header = f"  {'File':<20} {'GT':<6} | {'Orig10C':^12} {'Gen':^12} {'FFPP':^12} {'Ens2':^12} {'Ens3':^12}"
    print(header)
    print("  " + "-" * 68)

    results = {}
    counters = {k: 0 for k in ["orig", "gen", "ffpp", "ens2", "ens3"]}

    for fname, (gt, prefix, face_dir) in VIDEOS.items():
        crops = get_crops(prefix, face_dir)
        if not crops:
            print(f"  {fname:<20} {gt:<6} | NO CROPS FOUND")
            continue

        expected = "REAL" if gt == "REAL" else "DEEPFAKE"

        fp_orig, v_orig  = eval_single(orig,  crops)
        fp_gen,  v_gen   = eval_single(gen,   crops)
        fp_ffpp, v_ffpp  = eval_single(ffpp,  crops)
        fp_e2,   v_ens2  = eval_ensemble_2model(orig, gen, crops)
        fp_e3,   v_ens3  = eval_ensemble_3model(orig, gen, ffpp, crops)

        ok_orig  = v_orig  == expected
        ok_gen   = v_gen   == expected
        ok_ffpp  = v_ffpp  == expected
        ok_ens2  = v_ens2  == expected
        ok_ens3  = v_ens3  == expected

        for k, ok in [("orig",ok_orig),("gen",ok_gen),("ffpp",ok_ffpp),("ens2",ok_ens2),("ens3",ok_ens3)]:
            if ok: counters[k] += 1

        def fmt(ok, fp): return f"{'OK' if ok else 'NO'} {fp:.3f}"
        print(f"  {fname:<20} {gt:<6} | {fmt(ok_orig,fp_orig):^12} {fmt(ok_gen,fp_gen):^12} "
              f"{fmt(ok_ffpp,fp_ffpp):^12} {fmt(ok_ens2,fp_e2):^12} {fmt(ok_ens3,fp_e3):^12}")

        results[fname] = {
            "gt": gt, "expected": expected, "n_crops": len(crops),
            "orig10c": {"fp": round(fp_orig,4), "verdict": v_orig,  "ok": ok_orig},
            "gen":     {"fp": round(fp_gen, 4), "verdict": v_gen,   "ok": ok_gen},
            "ffpp":    {"fp": round(fp_ffpp,4), "verdict": v_ffpp,  "ok": ok_ffpp},
            "ens2":    {"fp": round(fp_e2,  4), "verdict": v_ens2,  "ok": ok_ens2},
            "ens3":    {"fp": round(fp_e3,  4), "verdict": v_ens3,  "ok": ok_ens3},
        }

    n = len(results)
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  {'Configuration':<30} {'Correct':>8}")
    print(f"  {'-'*40}")
    for k, label in [("orig","Orig10C alone"),("gen","Gen alone"),
                     ("ffpp","FF++ alone"),("ens2","Ensemble (orig+gen)"),("ens3","Ensemble (orig+gen+ffpp)")]:
        marker = " <-- BEST" if counters[k] == max(counters.values()) else ""
        print(f"  {label:<30} {counters[k]}/{n}{marker}")

    # FF++ specific analysis
    print(f"\n  FF++ model details:")
    print(f"    Trained: 2026-10-03  |  File: {os.path.basename(FFPP_MODEL)}")
    print(f"    Params: {ffpp.count_params():,}  (orig10C: {orig.count_params():,})")

    # Decide recommendation
    best_n = max(counters.values())
    if counters["ens3"] == best_n and counters["ens3"] > counters["ens2"]:
        recommendation = "UPGRADE to 3-model ensemble (orig+gen+ffpp)"
    elif counters["ffpp"] == best_n and counters["ffpp"] > counters["orig"]:
        recommendation = "REPLACE orig with ffpp in ensemble"
    elif counters["ens2"] == best_n:
        recommendation = "KEEP current 2-model ensemble (orig+gen) — Phase 10D result"
    else:
        recommendation = "KEEP current ensemble — FF++ does not improve"

    print(f"\n  RECOMMENDATION: {recommendation}")

    # Save JSON
    report = {
        "phase": "10E", "timestamp": ts,
        "models": {
            "orig10c":  os.path.basename(ORIG_MODEL),
            "gen":      os.path.basename(GEN_MODEL),
            "ffpp":     os.path.basename(FFPP_MODEL),
        },
        "scores": counters, "total": n,
        "recommendation": recommendation,
        "videos": results,
    }
    out = os.path.join(REPORTS_DIR, "phase10e_ffpp_evaluation.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Report: {out}")
    return report

if __name__ == "__main__":
    run()
