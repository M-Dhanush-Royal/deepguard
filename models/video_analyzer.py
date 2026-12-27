"""
DeepGuard - Video Analyzer (Upload Rebuild - Phases 1-5, 10, 12-14)
====================================================================

Replaces the face_extractor.analyze_video_advanced() pipeline with:

Phase 1: MultiFaceDetector (YuNet primary, DNN/Haar fallback)
Phase 2: PersonTracker (IoU + centre-distance identity persistence)
Phase 3: Adaptive temporal sampling (FPS-aware)
Phase 4: Per-person face clip collection
Phase 5: FTCN temporal model (architecture ready, demo_mode until trained)
Phase 6: EfficientNetB0 per-frame baseline (existing, unchanged)
Phase 10: SUSPICIOUS state (not just binary REAL/FAKE)
Phase 12: Per-person independent temporal state
Phase 13: Evidence capture (only on suspicious/deepfake)
Phase 14: Risk engine (revised - temporal consistency no longer inflates confidence)

API contract: identical to analyze_video_advanced() - no breaking changes.
New fields added backwards-compatibly.

IMPORTANT:
- detector.predict() is called UNCHANGED.
- Model threshold 0.080 is NEVER modified here.
- FTCN is demo_mode=True until trained weights are available.
- Fusion is NOT enabled until validated on held-out data.
- Per-person verdicts are computed independently, NOT mixed.
"""

import cv2
import numpy as np
import os
import uuid
import logging
import time
from collections import defaultdict

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Adaptive sampling parameters
# ------------------------------------------------------------------
_MIN_SAMPLES = 8       # minimum sampled frames for any video
_MAX_SAMPLES = 60      # cap on sampled frames
_TARGET_RATE_HZ = 3.0  # target sampling rate (frames per second of video)


def compute_sample_indices(total_frames, fps, min_samples=_MIN_SAMPLES, max_samples=_MAX_SAMPLES):
    """
    Compute which frame indices to sample from a video.

    Strategy:
        - Aim for TARGET_RATE_HZ samples per real-time second
        - Clamp between min_samples and max_samples
        - Distribute evenly across the video duration
        - Never duplicate frames

    Returns:
        sorted list of integer frame indices
    """
    if total_frames <= 0:
        return []

    fps = max(fps, 1.0)
    target = max(min_samples, min(max_samples, int(total_frames / fps * _TARGET_RATE_HZ)))
    step = max(1, total_frames // target)
    indices = list(range(0, total_frames, step))[:max_samples]

    logger.debug(
        "[Sampler] total_frames=%d fps=%.1f target=%d step=%d actual=%d",
        total_frames, fps, target, step, len(indices)
    )
    return indices


def _filter_dominant_faces(detections, min_area_ratio=0.20, min_foreground_area=10000):
    """Drop tiny background posters/thumbnails when a clear foreground face exists."""
    if not detections or len(detections) <= 1:
        return detections or []

    def _area(det):
        if "area" in det and det["area"] is not None:
            return float(det["area"])
        bbox = det.get("bbox") or (0, 0, 0, 0)
        return float(max(0, bbox[2]) * max(0, bbox[3]))

    max_area = max(_area(d) for d in detections)
    if max_area < min_foreground_area:
        return detections
    cutoff = max_area * min_area_ratio
    return [d for d in detections if _area(d) >= cutoff]


# ------------------------------------------------------------------
# Main pipeline
# ------------------------------------------------------------------

def analyze_video_v2(
    video_path,
    efficientnet_detector,       # existing DeepfakeDetector (EfficientNetB0)
    ftcn_detector=None,          # FTCNDetector (Phase 5), optional
    evidence_folder=None,
    max_evidence_frames=5,
):
    """
    Full upload video analysis pipeline (rebuilt).

    Args:
        video_path:             path to uploaded video file
        efficientnet_detector:  existing DeepfakeDetector instance
        ftcn_detector:          FTCNDetector instance (or None)
        evidence_folder:        directory to save evidence images
        max_evidence_frames:    max evidence images per video

    Returns:
        dict - backward-compatible with analyze_video_advanced()
        with additional fields for per-person results, tracking stats, etc.
    """
    from models.face_detector import MultiFaceDetector
    from models.person_tracker import PersonTracker
    from models.risk_assessor import RiskAssessor
    from models.verdict_engine import VerdictEngine
    from utils.helpers import save_annotated_evidence_frame

    t_start = time.time()

    # ---------------------------------------------------------------
    # 0. Open video and read metadata
    # ---------------------------------------------------------------
    if not os.path.exists(video_path):
        return _error_result("Video file not found", video_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return _error_result("Could not open video", video_path)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 1000:
        fps = 25.0
    duration_s = total_frames / fps
    cap.release()

    logger.info(
        "[VideoAnalyzer] %s | total_frames=%d fps=%.1f duration=%.1fs",
        os.path.basename(video_path), total_frames, fps, duration_s
    )

    # ---------------------------------------------------------------
    # Phase 3: Adaptive sampling
    # ---------------------------------------------------------------
    sample_indices = set(compute_sample_indices(total_frames, fps))

    # ---------------------------------------------------------------
    # Phase 1: MultiFaceDetector
    # ---------------------------------------------------------------
    face_det = MultiFaceDetector(score_threshold=0.85, min_face_size=40, max_faces=10)
    det_info = face_det.get_info()
    logger.info("[VideoAnalyzer] Face detector: %s", det_info["active_detector"])

    # ---------------------------------------------------------------
    # Phase 2: PersonTracker
    # ---------------------------------------------------------------
    tracker = PersonTracker(
        iou_threshold=0.30,
        max_missing_frames=6,
        min_hits=2,
        max_centre_dist=400,
    )

    # ---------------------------------------------------------------
    # Per-person state
    # ---------------------------------------------------------------
    # person_face_crops[track_id] = list of (frame_idx, crop) tuples
    person_face_crops = defaultdict(list)
    # person_predictions[track_id] = list of prediction dicts
    person_predictions = defaultdict(list)
    # per-person temporal history: [fake_prob_0, fake_prob_1, ...]
    person_temporal = defaultdict(list)

    total_face_detections = 0
    frames_with_faces = 0
    frames_sampled = 0
    pending_items = []
    sampled_frames = {}

    # ---------------------------------------------------------------
    # Main frame loop (collect crops across sampled frames)
    # ---------------------------------------------------------------
    cap = cv2.VideoCapture(video_path)
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx in sample_indices:
                frames_sampled += 1
                ts = frame_idx / fps

                # Phase 1: detect all faces in frame and filter tiny background thumbnails
                detections = _filter_dominant_faces(face_det.detect(frame))
                total_face_detections += len(detections)

                # Phase 2: update tracker
                active_tracks = tracker.update(detections, frame_idx)

                if not active_tracks:
                    frame_idx += 1
                    continue

                frames_with_faces += 1
                if evidence_folder:
                    sampled_frames[frame_idx] = frame

                # Phase 4: collect per-person crops + immutable bbox snapshot for this frame
                for track in active_tracks:
                    tid = track.track_id
                    x, y, w, h = [int(v) for v in track.bbox]

                    fh, fw = frame.shape[:2]
                    pad = int(max(w, h) * 0.15)
                    x1 = max(0, x - pad)
                    y1 = max(0, y - pad)
                    x2 = min(fw, x + w + pad)
                    y2 = min(fh, y + h + pad)
                    crop = frame[y1:y2, x1:x2]

                    if crop is None or crop.size == 0:
                        continue

                    bbox_snap = [x, y, w, h]
                    person_face_crops[tid].append((frame_idx, crop))
                    pending_items.append((frame_idx, ts, tid, track.person_label, bbox_snap, crop))

            frame_idx += 1
    finally:
        cap.release()

    # ---------------------------------------------------------------
    # Phase 6: Batched EfficientNet inference across sampled crops
    # ---------------------------------------------------------------
    evidence_candidates = []
    batch_size = 16
    use_batch = hasattr(efficientnet_detector, "predict_batch")

    for start in range(0, len(pending_items), batch_size):
        chunk = pending_items[start:start + batch_size]
        try:
            if use_batch and len(chunk) > 1:
                preds = efficientnet_detector.predict_batch([item[5] for item in chunk])
            else:
                preds = [efficientnet_detector.predict(item[5]) for item in chunk]
        except Exception as e:
            logger.warning("[VideoAnalyzer] EfficientNet chunk failed at %d (%s); falling back per-frame", start, e)
            preds = []
            for item in chunk:
                try:
                    preds.append(efficientnet_detector.predict(item[5]))
                except Exception:
                    preds.append(None)

        for (f_idx, ts_val, tid, person_label, bbox_snap, _), pred in zip(chunk, preds):
            if not isinstance(pred, dict):
                continue

            x, y, w, h = bbox_snap
            fake_prob = float(pred.get("fake_probability", 0.0))

            pred["frame_number"] = f_idx
            pred["timestamp_seconds"] = round(ts_val, 3)
            pred["track_id"] = tid
            pred["person_label"] = person_label
            pred["bbox"] = bbox_snap
            pred["face_detector"] = det_info["active_detector"]

            person_predictions[tid].append(pred)
            person_temporal[tid].append(fake_prob)

            if evidence_folder and f_idx in sampled_frames:
                evidence_candidates.append({
                    "fake_prob": fake_prob,
                    "frame_number": f_idx,
                    "bbox": bbox_snap,
                    "ts_seconds": round(ts_val, 3),
                    "track_id": tid,
                    "person_label": person_label,
                })

    # ---------------------------------------------------------------
    # Phase 2: Tracking statistics
    # ---------------------------------------------------------------
    tracker_stats = tracker.get_stats()
    all_confirmed = tracker.get_all_confirmed_tracks()

    logger.info(
        "[VideoAnalyzer] Tracking complete | total_detections=%d | "
        "unique_persons=%d | frames_sampled=%d | frames_with_faces=%d",
        tracker_stats["total_face_detections"],
        tracker_stats["unique_tracked_persons"],
        frames_sampled,
        frames_with_faces,
    )

    # ---------------------------------------------------------------
    # Phase 5: FTCN clip-level analysis (per person)
    # ---------------------------------------------------------------
    ftcn_results = {}
    ftcn_demo_mode = True

    if ftcn_detector is not None:
        confirmed_ids = {t.track_id for t in all_confirmed}
        clips_by_person = {
            tid: [crop for (_, crop) in crops]
            for tid, crops in person_face_crops.items()
            if (not confirmed_ids or tid in confirmed_ids) and len(crops) >= 2
        }
        if not clips_by_person and person_face_crops:
            clips_by_person = {
                tid: [crop for (_, crop) in crops]
                for tid, crops in person_face_crops.items()
                if not confirmed_ids or tid in confirmed_ids
            }
        raw_ftcn = ftcn_detector.predict_person_video(clips_by_person)
        ftcn_demo_mode = ftcn_detector.demo_mode

        for tid, r in raw_ftcn.items():
            ftcn_results[tid] = r
            if not r.get("demo_mode", True):
                logger.info(
                    "[VideoAnalyzer] FTCN tid=%d frames=%d fake_prob=%s",
                    tid, r.get("frames_used", 0), r.get("fake_probability")
                )

    # ---------------------------------------------------------------
    # Per-person verdicts (Phase 10: SUSPICIOUS state)
    # ---------------------------------------------------------------
    per_person_results = []
    all_fake_probs = []
    all_real_probs = []

    for track in all_confirmed:
        tid = track.track_id
        preds = person_predictions.get(tid, [])
        temp_hist = person_temporal.get(tid, [])

        if not preds:
            continue

        fp_list = [float(p.get("fake_probability", 0.0)) for p in preds]
        rp_list = [float(p.get("real_probability", 0.0)) for p in preds]

        mean_fake = np.mean(fp_list)
        mean_real = np.mean(rp_list)
        std_fake = float(np.std(fp_list)) if len(fp_list) > 1 else 0.0
        n_samples = len(fp_list)

        # Phase 12: per-person temporal stability
        temporal_stability = _compute_temporal_stability(temp_hist)
        label_flips = _count_label_flips(temp_hist, threshold=0.5)

        # Phase 10: SUSPICIOUS criteria
        verdict = _person_verdict(
            mean_fake=mean_fake,
            n_samples=n_samples,
            std_fake=std_fake,
            temporal_stability=temporal_stability,
        )

        all_fake_probs.extend(fp_list)
        all_real_probs.extend(rp_list)

        per_person_results.append({
            "person_id": tid,
            "person_label": track.person_label,
            "n_frames": n_samples,
            "mean_fake_probability": round(float(mean_fake), 4),
            "mean_real_probability": round(float(mean_real), 4),
            "std_fake_probability": round(std_fake, 4),
            "verdict": verdict,
            "temporal_stability": round(temporal_stability, 4),
            "label_flip_rate": round(label_flips / max(n_samples - 1, 1), 4),
            "temporal_evidence_samples": n_samples,
            "ftcn_result": ftcn_results.get(tid),
            "efficientnet_predictions": preds[:5],  # capped for payload
        })

    # ---------------------------------------------------------------
    # Video-level aggregation
    # ---------------------------------------------------------------
    if not all_fake_probs:
        sampled_frames.clear()
        return _insufficient_evidence_result(
            total_frames=total_frames,
            frames_sampled=frames_sampled,
            face_detections=total_face_detections,
            tracker_stats=tracker_stats,
        )

    overall_fake_prob = float(np.mean(all_fake_probs))
    overall_real_prob = float(np.mean(all_real_probs))
    overall_std = float(np.std(all_fake_probs))

    # Video-level temporal consistency across all persons
    # Phase 14: temporal consistency does NOT artificially inflate confidence
    all_temporal = []
    for track in all_confirmed:
        all_temporal.extend(person_temporal.get(track.track_id, []))
    video_temporal_stability = _compute_temporal_stability(all_temporal)

    # Suspicious / fake fractions weighted by tracked frames so transient artifacts don't dominate
    suspicious_persons = [p for p in per_person_results if p["verdict"] == "SUSPICIOUS"]
    fake_persons = [p for p in per_person_results if p["verdict"] == "DEEPFAKE"]
    n_persons = len(per_person_results)
    total_person_frames = sum(p["n_frames"] for p in per_person_results)
    suspicious_fraction = (
        sum(p["n_frames"] for p in suspicious_persons) / total_person_frames
        if total_person_frames > 0 else len(suspicious_persons) / max(n_persons, 1)
    )
    fake_fraction = (
        sum(p["n_frames"] for p in fake_persons) / total_person_frames
        if total_person_frames > 0 else len(fake_persons) / max(n_persons, 1)
    )

    # Phase 10: video-level verdict
    video_verdict = _video_verdict(
        overall_fake_prob=overall_fake_prob,
        n_samples=len(all_fake_probs),
        n_persons=n_persons,
        suspicious_fraction=suspicious_fraction,
        fake_fraction=fake_fraction,
        overall_std=overall_std,
    )

    # Phase 14: risk score (revised - consistent-fake is HIGH risk, not lower)
    risk_score, risk_level = _compute_risk(
        overall_fake_prob=overall_fake_prob,
        temporal_stability=video_temporal_stability,
        n_samples=len(all_fake_probs),
        n_persons=n_persons,
        has_fake_persons=len(fake_persons) > 0,
    )

    # Phase 13: Evidence capture
    saved_evidence = []
    if evidence_folder and video_verdict in ("SUSPICIOUS", "DEEPFAKE"):
        os.makedirs(evidence_folder, exist_ok=True)
        top_candidates = sorted(evidence_candidates, key=lambda c: c["fake_prob"], reverse=True)
        top_candidates = top_candidates[:max_evidence_frames]
        for cand in top_candidates:
            uid = uuid.uuid4().hex[:8]
            fname = f"ev_{uid}_f{cand['frame_number']}.jpg"
            fpath = os.path.join(evidence_folder, fname)
            cand_frame = sampled_frames.get(cand["frame_number"])
            if cand_frame is None:
                continue
            try:
                ok = save_annotated_evidence_frame(
                    frame=cand_frame,
                    bbox=cand["bbox"],
                    fake_probability=cand["fake_prob"],
                    output_path=fpath,
                )
                if ok:
                    saved_evidence.append({
                        "filepath": fpath,
                        "frame_number": cand["frame_number"],
                        "timestamp_seconds": cand["ts_seconds"],
                        "fake_probability": round(cand["fake_prob"], 4),
                        "track_id": cand["track_id"],
                        "person_label": cand["person_label"],
                    })
            except Exception as e:
                logger.warning("[VideoAnalyzer] Evidence save failed: %s", e)

    sampled_frames.clear()

    t_elapsed = time.time() - t_start

    # Forensic reasoning summary
    ftcn_notes = [
        f"FTCN 3D score {p['ftcn_result']['fake_probability']*100:.1f}% ({p['ftcn_result']['label']})"
        for p in per_person_results
        if p.get("ftcn_result") and not p["ftcn_result"].get("demo_mode") and p["ftcn_result"].get("fake_probability") is not None
    ]
    verdict_reasoning = (
        f"Analyzed {len(all_fake_probs)} face sample(s) across {n_persons} tracked person(s) "
        f"(mean fake probability {overall_fake_prob*100:.1f}%, temporal stability {video_temporal_stability*100:.1f}%)"
        + (f"; {', '.join(ftcn_notes[:2])}" if ftcn_notes else "")
        + "."
    )

    # ---------------------------------------------------------------
    # Build result dict (backward-compatible + new fields)
    # ---------------------------------------------------------------
    result = {
        # --- Existing API fields (unchanged) ---
        "status": "success",
        "total_frames": total_frames,
        "analyzed_frames": frames_sampled,
        "faces_detected": tracker_stats["total_face_detections"],
        "fake_detections": sum(1 for p in all_fake_probs if p >= 0.5),
        "real_detections": sum(1 for p in all_fake_probs if p < 0.5),
        "overall_fake_probability": round(overall_fake_prob, 4),
        "overall_real_probability": round(overall_real_prob, 4),
        "overall_confidence": round(abs(overall_fake_prob - 0.5) * 2.0, 4),
        "verdict": video_verdict,
        "verdict_reasoning": verdict_reasoning,
        "risk_level": risk_level,
        "risk_score": round(risk_score, 4),
        "temporal_consistency": round(video_temporal_stability, 4),
        "evidence_frames": saved_evidence,
        "results": [],  # legacy field - use per_person_results instead

        # --- New fields (Phase 15 frontend) ---
        "video_info": {
            "fps": round(fps, 2),
            "duration_seconds": round(duration_s, 2),
            "total_frames": total_frames,
        },
        "detection_info": {
            "face_detector": det_info["active_detector"],
            "frames_sampled": frames_sampled,
            "frames_with_faces": frames_with_faces,
            "total_face_detections": tracker_stats["total_face_detections"],
            "unique_tracked_persons": tracker_stats["unique_tracked_persons"],
            "face_coverage_pct": round(
                frames_with_faces / max(frames_sampled, 1) * 100, 1
            ),
        },
        "model_info": {
            "primary_model": "efficientnetb0_cbam",
            "temporal_model": "ftcn" if ftcn_detector else "none",
            "ftcn_demo_mode": ftcn_demo_mode,
            "fusion_enabled": False,  # not validated yet
        },
        "temporal_info": {
            "temporal_samples": len(all_temporal),
            "temporal_stability": round(video_temporal_stability, 4),
            "prediction_variance": round(overall_std ** 2, 4),
            "label_flip_rate": round(
                _count_label_flips(all_temporal, threshold=0.5) / max(len(all_temporal) - 1, 1),
                4
            ),
        },
        "per_person_results": per_person_results,
        "tracking_stats": tracker_stats,
        "processing_time_seconds": round(t_elapsed, 2),
        "pipeline_version": "v2.0",
    }

    logger.info(
        "[VideoAnalyzer] Complete | verdict=%s | risk=%s | "
        "persons=%d | fake_prob=%.4f | time=%.1fs",
        video_verdict, risk_level,
        tracker_stats["unique_tracked_persons"],
        overall_fake_prob, t_elapsed
    )

    return result


# ------------------------------------------------------------------
# Per-person verdict (Phase 10 - SUSPICIOUS state)
# ------------------------------------------------------------------

def _person_verdict(mean_fake, n_samples, std_fake, temporal_stability):
    """
    Compute per-person verdict with SUSPICIOUS state.

    SUSPICIOUS when:
    - too few samples
    - near decision boundary
    - high variance (contradictory signals)
    - unstable temporal pattern

    Thresholds (tightened to reduce false positives on real faces):
    - REAL:        mean_fake < 0.40
    - SUSPICIOUS:  0.40 <= mean_fake < 0.65
    - DEEPFAKE:    mean_fake >= 0.65  (raised from 0.60)

    Also requires n_samples >= 5 before issuing any SUSPICIOUS/DEEPFAKE.
    """
    # Insufficient evidence — stay neutral
    if n_samples < 5:
        if mean_fake < 0.40:
            return "REAL"
        return "SUSPICIOUS"

    # High variance - model is contradicting itself
    if std_fake > 0.30:
        return "SUSPICIOUS"

    # Clear DEEPFAKE: high fake prob AND reasonable confidence
    if mean_fake >= 0.65:
        return "DEEPFAKE"

    # Near decision boundary [0.40, 0.65] — uncertain
    if mean_fake >= 0.40:
        return "SUSPICIOUS"

    # Clear real
    return "REAL"


def _video_verdict(
    overall_fake_prob,
    n_samples,
    n_persons,
    suspicious_fraction,
    fake_fraction,
    overall_std,
):
    """
    Video-level verdict combining all person signals.
    Uses REAL / SUSPICIOUS / DEEPFAKE.

    Thresholds:
    - REAL:        overall_fake_prob < 0.40  OR  model confidence < 0.25 with no confirmed fakes
    - SUSPICIOUS:  0.40 <= overall_fake_prob < 0.70
    - DEEPFAKE:    overall_fake_prob >= 0.70  OR  fake_fraction > 0.3
    """
    # Insufficient evidence
    if n_samples < 5 or n_persons == 0:
        return "SUSPICIOUS"

    # -------------------------------------------------------------------
    # Confidence gate (Phase 10X — applied FIRST, before variance check):
    # If model confidence < 0.25 (fake_prob in ~37-63% zone) AND no person
    # was definitively flagged DEEPFAKE, the model is genuinely uncertain.
    # High flip rate / variance on a real face should NOT be penalised.
    # Treat as REAL — there is no clear evidence of manipulation.
    # -------------------------------------------------------------------
    overall_confidence = abs(overall_fake_prob - 0.5) * 2.0
    if overall_confidence < 0.25 and fake_fraction == 0:
        return "REAL"

    # High variance across all persons - mixed/inconclusive
    if overall_std > 0.35 and overall_fake_prob < 0.70:
        return "SUSPICIOUS"

    # Any confirmed fake person with high probability
    if fake_fraction > 0.3 or overall_fake_prob >= 0.70:
        return "DEEPFAKE"

    # Near boundary [0.40, 0.70] with enough confidence
    if overall_fake_prob >= 0.40:
        return "SUSPICIOUS"

    # Majority suspicious persons
    if suspicious_fraction > 0.5:
        return "SUSPICIOUS"

    # Low fake probability — REAL
    return "REAL"


# ------------------------------------------------------------------
# Temporal analysis helpers (Phase 12)
# ------------------------------------------------------------------

def _compute_temporal_stability(fake_probs):
    """
    Temporal stability = 1 - mean(|diff between consecutive predictions|)
    Range: 0 (completely unstable) to 1 (perfectly consistent).
    A stable FAKE sequence and a stable REAL sequence both get high stability.
    """
    if len(fake_probs) < 2:
        return 1.0
    diffs = [abs(fake_probs[i] - fake_probs[i - 1]) for i in range(1, len(fake_probs))]
    return float(np.clip(1.0 - np.mean(diffs), 0.0, 1.0))


def _count_label_flips(fake_probs, threshold=0.5):
    """Count number of times the label flips across consecutive frames."""
    if len(fake_probs) < 2:
        return 0
    labels = [int(p >= threshold) for p in fake_probs]
    return sum(1 for i in range(1, len(labels)) if labels[i] != labels[i - 1])


# ------------------------------------------------------------------
# Risk engine (Phase 14 - revised)
# ------------------------------------------------------------------

def _compute_risk(overall_fake_prob, temporal_stability, n_samples, n_persons, has_fake_persons):
    """
    Revised risk score.

    Key change from previous version:
    - Temporal consistency NO LONGER reduces risk if the underlying fake_prob is high.
    - A stably-fake video gets HIGHER risk, not lower.
    - Risk is a function of: fake probability + evidence quantity + person coverage.

    Returns:
        (risk_score float 0-1, risk_level str)
    """
    # Base risk from fake probability
    risk = overall_fake_prob * 0.60

    # Evidence quality bonus (more samples = more reliable)
    evidence_factor = min(1.0, n_samples / 30.0)
    risk += evidence_factor * 0.15

    # Person coverage (more confirmed persons = broader signal)
    person_factor = min(1.0, n_persons / 5.0)
    risk += person_factor * 0.10

    # Confirmed fake person bonus
    if has_fake_persons:
        risk += 0.15

    risk = float(np.clip(risk, 0.0, 1.0))

    if risk >= 0.70:
        level = "HIGH"
    elif risk >= 0.40:
        level = "MEDIUM"
    elif risk >= 0.15:
        level = "LOW"
    else:
        level = "MINIMAL"

    return risk, level


# ------------------------------------------------------------------
# Standard results (error / insufficient evidence)
# ------------------------------------------------------------------

def _error_result(message, video_path=""):
    return {
        "status": "error",
        "message": message,
        "video_path": video_path,
        "total_frames": 0, "analyzed_frames": 0, "faces_detected": 0,
        "fake_detections": 0, "real_detections": 0,
        "overall_fake_probability": 0.0, "overall_real_probability": 0.0,
        "overall_confidence": 0.0, "verdict": "UNKNOWN",
        "risk_level": "UNKNOWN", "risk_score": 0.0,
        "temporal_consistency": 1.0, "results": [],
        "evidence_frames": [], "per_person_results": [],
        "pipeline_version": "v2.0",
    }


def _insufficient_evidence_result(total_frames, frames_sampled, face_detections, tracker_stats):
    return {
        "status": "insufficient_evidence",
        "message": (
            f"Insufficient face evidence: {face_detections} face detection(s) found "
            f"across {frames_sampled} sampled frames. "
            "At least 5 valid face predictions are required for a reliable verdict."
        ),
        "total_frames": total_frames,
        "analyzed_frames": frames_sampled,
        "faces_detected": face_detections,
        "fake_detections": 0, "real_detections": 0,
        "overall_fake_probability": 0.0, "overall_real_probability": 0.0,
        "overall_confidence": 0.0,
        "verdict": "SUSPICIOUS",
        "verdict_reasoning": "Insufficient face evidence for a reliable verdict.",
        "risk_level": "LOW", "risk_score": 0.0,
        "temporal_consistency": 1.0,
        "tracking_stats": tracker_stats,
        "per_person_results": [],
        "results": [], "evidence_frames": [],
        "pipeline_version": "v2.0",
    }
