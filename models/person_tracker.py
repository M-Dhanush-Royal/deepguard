"""
DeepGuard - Person Tracker  (Phase 2)
======================================

Lightweight SORT-style tracker using:
    - IoU + centre-distance association
    - Track ID persistence
    - Track lifecycle (tentative -> confirmed -> lost -> dead)

Designed for upload video analysis where frames are sampled
(not continuous streaming). Works well with 5-20 sampled frames.

Each active track represents a UNIQUE PERSON with a stable person_id.

Output per frame (via update()):
    list of Track objects, each with:
        track_id        int  (1-based, e.g. 1 = "Person 01")
        bbox            (x, y, w, h)
        confidence      float
        age             int  (frames since first detected)
        hits            int  (total confirmed detections)
        time_since_update int (frames since last matched)
        is_confirmed    bool (True once hits >= min_hits)

Usage:
    tracker = PersonTracker()

    for frame_idx, frame in sampled_frames:
        detections = face_detector.detect(frame)
        tracks = tracker.update(detections, frame_idx)

        for track in tracks:
            if track.is_confirmed:
                # track.track_id   -> stable person ID
                # track.bbox       -> (x, y, w, h) in current frame
                ...
"""

import numpy as np
import logging

logger = logging.getLogger(__name__)


def _iou(bb1, bb2):
    """Compute IoU between two (x,y,w,h) boxes."""
    x1, y1, w1, h1 = bb1
    x2, y2, w2, h2 = bb2
    ix1 = max(x1, x2)
    iy1 = max(y1, y2)
    ix2 = min(x1 + w1, x2 + w2)
    iy2 = min(y1 + h1, y2 + h2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0


def _centre_dist(bb1, bb2):
    """Normalised centre distance between two (x,y,w,h) boxes."""
    cx1 = bb1[0] + bb1[2] / 2
    cy1 = bb1[1] + bb1[3] / 2
    cx2 = bb2[0] + bb2[2] / 2
    cy2 = bb2[1] + bb2[3] / 2
    return ((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2) ** 0.5


def _match_detections(tracks, detections, iou_threshold=0.35, max_centre_dist=200):
    """
    Hungarian-style greedy assignment of detections to tracks.

    Returns:
        matched     list of (track_idx, det_idx)
        unmatched_tracks  list of track indices
        unmatched_dets    list of det indices
    """
    if not tracks or not detections:
        return [], list(range(len(tracks))), list(range(len(detections)))

    # Score matrix: combined IoU + proximity (higher = better match)
    score_matrix = np.zeros((len(tracks), len(detections)), dtype=np.float32)
    for ti, track in enumerate(tracks):
        for di, det in enumerate(detections):
            iou = _iou(track.bbox, det["bbox"])
            cd = _centre_dist(track.bbox, det["bbox"])
            # Proximity bonus decays with distance
            prox = max(0.0, 1.0 - cd / max_centre_dist)
            score_matrix[ti, di] = 0.7 * iou + 0.3 * prox

    matched, unmatched_tracks, unmatched_dets = [], [], []
    used_tracks, used_dets = set(), set()

    # Greedy best-match assignment
    flat_order = np.argsort(-score_matrix.ravel())
    for idx in flat_order:
        ti = idx // len(detections)
        di = idx % len(detections)
        if ti in used_tracks or di in used_dets:
            continue
        if score_matrix[ti, di] < iou_threshold:
            break  # sorted, so all remaining are worse
        matched.append((ti, di))
        used_tracks.add(ti)
        used_dets.add(di)

    unmatched_tracks = [i for i in range(len(tracks)) if i not in used_tracks]
    unmatched_dets = [i for i in range(len(detections)) if i not in used_dets]
    return matched, unmatched_tracks, unmatched_dets


class Track:
    """Single tracked person."""

    _id_counter = 0

    def __init__(self, bbox, confidence, frame_idx, track_id=None):
        if track_id is None:
            Track._id_counter += 1
            self.track_id = Track._id_counter
        else:
            self.track_id = track_id
        self.bbox = bbox          # (x, y, w, h)
        self.confidence = confidence
        self.age = 1
        self.hits = 1
        self.time_since_update = 0
        self.first_frame = frame_idx
        self.last_frame = frame_idx
        self.is_confirmed = False  # confirmed after min_hits

    @property
    def person_label(self):
        return f"Person {self.track_id:02d}"

    def update(self, bbox, confidence, frame_idx):
        self.bbox = bbox
        self.confidence = confidence
        self.hits += 1
        self.time_since_update = 0
        self.last_frame = frame_idx

    def mark_missed(self):
        self.time_since_update += 1
        self.age += 1

    def __repr__(self):
        return (
            f"Track(id={self.track_id}, hits={self.hits}, "
            f"tsu={self.time_since_update}, confirmed={self.is_confirmed})"
        )


class PersonTracker:
    """
    Tracks unique persons across sampled video frames.

    Distinguishes:
        total face detections  (raw count across all frames)
        unique tracked persons (stable track IDs that survived min_hits)
    """

    def __init__(
        self,
        iou_threshold=0.35,
        max_missing_frames=5,
        min_hits=2,
        max_centre_dist=300,
    ):
        """
        Args:
            iou_threshold:      minimum combined score to associate detection->track
            max_missing_frames: frames without detection before track is removed
            min_hits:           detections needed before track is "confirmed"
            max_centre_dist:    max pixel distance for proximity matching
        """
        self._next_track_id = 1  # Per-instance counter (thread-safe across concurrent uploads)
        self.iou_threshold = iou_threshold
        self.max_missing_frames = max_missing_frames
        self.min_hits = min_hits
        self.max_centre_dist = max_centre_dist

        self._tracks: list[Track] = []
        self._dead_tracks: list[Track] = []  # confirmed tracks that ended
        self._total_detections = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, detections, frame_idx):
        """
        Update tracker with detections from a single frame.

        Args:
            detections: list of dicts from MultiFaceDetector.detect()
            frame_idx:  frame index (for metadata)

        Returns:
            list of currently active confirmed Track objects
        """
        self._total_detections += len(detections)

        matched, unmatched_tracks, unmatched_dets = _match_detections(
            self._tracks, detections,
            iou_threshold=self.iou_threshold,
            max_centre_dist=self.max_centre_dist,
        )

        # Update matched tracks
        for ti, di in matched:
            self._tracks[ti].update(
                detections[di]["bbox"],
                detections[di]["confidence"],
                frame_idx,
            )

        # Mark unmatched tracks as missed
        for ti in unmatched_tracks:
            self._tracks[ti].mark_missed()

        # Create new tracks for unmatched detections
        for di in unmatched_dets:
            t = Track(
                detections[di]["bbox"],
                detections[di]["confidence"],
                frame_idx,
                track_id=self._next_track_id,
            )
            self._next_track_id += 1
            self._tracks.append(t)

        # Confirm tracks with enough hits
        for t in self._tracks:
            if t.hits >= self.min_hits:
                t.is_confirmed = True

        # Retire lost tracks
        still_active = []
        for t in self._tracks:
            if t.time_since_update > self.max_missing_frames:
                if t.is_confirmed:
                    self._dead_tracks.append(t)
                # else discard tentative track - it was probably a false detection
            else:
                still_active.append(t)
        self._tracks = still_active

        # Return only confirmed active tracks
        return [t for t in self._tracks if t.is_confirmed]

    def get_all_confirmed_tracks(self):
        """Return all tracks (active + dead) that were confirmed."""
        active_confirmed = [t for t in self._tracks if t.is_confirmed]
        return self._dead_tracks + active_confirmed

    def get_stats(self):
        """Return tracking statistics for this video."""
        all_confirmed = self.get_all_confirmed_tracks()
        return {
            "total_face_detections": self._total_detections,
            "unique_tracked_persons": len(all_confirmed),
            "confirmed_track_ids": [t.track_id for t in all_confirmed],
            "person_labels": [t.person_label for t in all_confirmed],
            "active_tracks": len([t for t in self._tracks if t.is_confirmed]),
            "dead_tracks": len(self._dead_tracks),
        }

    def reset(self):
        """Reset tracker for a new video."""
        self._next_track_id = 1
        self._tracks.clear()
        self._dead_tracks.clear()
        self._total_detections = 0
        self._tracks = []
        self._dead_tracks = []
        self._total_detections = 0
