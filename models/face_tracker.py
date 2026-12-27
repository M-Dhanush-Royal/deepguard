"""
DeepGuard — IoU-Based Face Tracker (Stage 3)

Tracks individual faces across consecutive webcam frames using
Intersection-over-Union (IoU) spatial matching.

Each tracked person accumulates prediction history so per-person
verdicts can be computed independently.

IMPORTANT:
- This tracker does NOT perform model inference.
- It only organises the results already produced by detector.predict().
- The validated Advanced model and threshold 0.080 are never touched here.
"""

import logging

logger = logging.getLogger(__name__)


from collections import deque

# ============================================================
# PERSON STATE
# ============================================================

class PersonState:
    """
    Running statistics for one tracked person with rolling temporal window.
    """

    def __init__(
        self,
        person_id: int,
        window_size: int = 5,
        min_observations: int = 3,
        real_max: float = 0.10,
        fake_min: float = 0.55,
    ):
        self.person_id = person_id
        self.window_size = max(2, window_size)
        self.min_observations = min(max(1, min_observations), self.window_size)
        self.real_max = real_max
        self.fake_min = fake_min
        self.frame_count = 0
        self.fake_count = 0
        self.real_count = 0
        self.fake_probabilities = deque(maxlen=self.window_size)
        self.labels = deque(maxlen=self.window_size)
        self.last_bbox = None        # (x, y, w, h)
        self.last_label = "UNKNOWN"
        self.missing_frames = 0      # consecutive frames without detection

    # ----------------------------------------------------------

    def update(self, prediction: dict, bbox: list):
        """
        Record one new prediction for this person.

        Args:
            prediction: dict from detector.predict()
            bbox:       [x, y, w, h]
        """
        self.frame_count += 1
        self.last_bbox = bbox

        label = str(prediction.get("label", "UNKNOWN")).upper()
        fake_prob = float(prediction.get("fake_probability", 0.0))

        self.fake_probabilities.append(fake_prob)
        self.labels.append(label)

        if label == "FAKE":
            self.fake_count += 1
        elif label == "REAL":
            self.real_count += 1

        self.last_label = label
        self.missing_frames = 0

    # ----------------------------------------------------------

    @property
    def running_fake_probability(self) -> float:
        if not self.fake_probabilities:
            return 0.0
        return sum(self.fake_probabilities) / len(self.fake_probabilities)

    # ----------------------------------------------------------

    @property
    def has_min_observations(self) -> bool:
        return len(self.fake_probabilities) >= self.min_observations

    # ----------------------------------------------------------

    @property
    def verdict(self) -> str:
        """
        Per-person verdict from rolling temporal observations.
        Aligned with Config.VERDICT_REAL_MAX (0.10) and Config.VERDICT_FAKE_MIN (0.55).
        """
        p = self.running_fake_probability
        if p >= self.fake_min:
            return "DEEPFAKE"
        elif p >= self.real_max:
            return "SUSPICIOUS"
        else:
            return "REAL"

    # ----------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "person_id":                self.person_id,
            "frame_count":              self.frame_count,
            "fake_count":               self.fake_count,
            "real_count":               self.real_count,
            "running_fake_probability": round(self.running_fake_probability, 4),
            "verdict":                  self.verdict,
            "has_min_observations":     self.has_min_observations,
            "observation_count":        len(self.fake_probabilities),
            "last_label":               self.last_label,
            "last_bbox":                self.last_bbox or [],
        }


# ============================================================
# FACE TRACKER
# ============================================================

class FaceTracker:
    """
    IoU-based face tracker that maintains identity continuity
    across consecutive webcam frames.

    Usage:
        tracker = FaceTracker(iou_threshold=0.4)
        tracker.update(predictions, boxes)  # per frame
        states = tracker.get_all_states()
    """

    def __init__(
        self,
        iou_threshold: float = 0.25,
        max_missing_frames: int = 30,
        window_size: int = 5,
        min_observations: int = 3,
        real_max: float = 0.10,
        fake_min: float = 0.55,
    ):
        self._iou_threshold = iou_threshold
        self._max_missing = max_missing_frames
        self._window_size = max(2, window_size)
        self._min_observations = min(max(1, min_observations), self._window_size)
        self._real_max = real_max
        self._fake_min = fake_min
        self._persons = {}           # internal_id -> PersonState
        self._next_id = 1            # internal IDs start at 1
        # Centroid distance threshold: if the nearest existing track is
        # within this many pixels, match it (regardless of IoU).
        # 250px is robust for close-up webcam faces that shift or scale.
        self._centroid_px = 250
        # Display number map: internal_id -> user-facing sequential number
        # Always 1, 2, 3 ... in order of first appearance in the session.
        self._display_map  = {}      # internal_id -> display_num
        self._next_display = 1       # next display number to assign

    # ----------------------------------------------------------
    # IoU CALCULATION
    # ----------------------------------------------------------

    @staticmethod
    def _iou(a: list, b: list) -> float:
        """
        Compute Intersection-over-Union of two (x, y, w, h) boxes.
        """
        ax1, ay1, aw, ah = a
        bx1, by1, bw, bh = b

        ax2 = ax1 + aw
        ay2 = ay1 + ah
        bx2 = bx1 + bw
        by2 = by1 + bh

        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        inter_w = max(0, ix2 - ix1)
        inter_h = max(0, iy2 - iy1)
        inter   = inter_w * inter_h

        area_a = aw * ah
        area_b = bw * bh
        union  = area_a + area_b - inter

        if union <= 0:
            return 0.0

        return inter / union

    # ----------------------------------------------------------
    # UPDATE
    # ----------------------------------------------------------

    def update(
        self,
        predictions: list,
        boxes: list
    ) -> list:
        """
        Match each detected face to an existing tracked person
        (or create a new one) and record the prediction.

        Args:
            predictions: list of dicts from detector.predict()
            boxes:       list of [x, y, w, h] — same order as predictions

        Returns:
            list of PersonState.to_dict() for matched persons (current frame)
        """

        # --------------------------------------------------------
        # Increment missing-frame counter for all persons.
        # It resets to 0 when a face is matched.
        # --------------------------------------------------------
        for state in self._persons.values():
            state.missing_frames += 1

        matched_ids = set()
        frame_results = []

        for pred, box in zip(predictions, boxes):

            if not box or len(box) < 4:
                continue

            # --------------------------------------------------------
            # Find best-matching existing person.
            #
            # Strategy: nearest-centroid-first.
            #
            # We match the incoming face to the CLOSEST existing
            # tracked person by centroid distance.  IoU is only used
            # as a tiebreaker.  A match is accepted if the centroid
            # distance is <= max_centroid_px (250 px) OR if IoU >=
            # iou_threshold.  This prevents ID churn when the face
            # detector produces slightly different bboxes between
            # frames (scale change, slight position shift, etc.).
            # --------------------------------------------------------
            best_id   = None
            best_dist = float('inf')
            best_iou  = 0.0

            # Compute incoming centroid
            bx, by, bw, bh = box
            cx_new = bx + bw / 2
            cy_new = by + bh / 2

            for pid, state in self._persons.items():
                if pid in matched_ids:
                    continue
                if state.last_bbox is None:
                    continue

                lx, ly, lw, lh = state.last_bbox
                cx_old = lx + lw / 2
                cy_old = ly + lh / 2
                dist    = ((cx_new - cx_old) ** 2 + (cy_new - cy_old) ** 2) ** 0.5
                iou_val = self._iou(state.last_bbox, box)

                # Prefer smaller centroid distance; break ties by higher IoU
                if dist < best_dist or (dist == best_dist and iou_val > best_iou):
                    best_dist = dist
                    best_iou  = iou_val
                    best_id   = pid

            # --------------------------------------------------------
            # Assign to existing person or create new
            # --------------------------------------------------------
            matched = (
                best_id is not None
                and (
                    best_dist <= self._centroid_px      # close enough
                    or best_iou >= self._iou_threshold  # OR good IoU overlap
                )
            )

            if matched:
                person_id = best_id
            else:
                # New person — assign next internal ID
                person_id = self._next_id
                self._next_id += 1
                self._persons[person_id] = PersonState(
                    person_id,
                    window_size=self._window_size,
                    min_observations=self._min_observations,
                    real_max=self._real_max,
                    fake_min=self._fake_min,
                )
                # Assign the next sequential display number (1, 2, 3 ...)
                self._display_map[person_id] = self._next_display
                self._next_display += 1
                logger.debug(
                    "FaceTracker: new person internal_id=%d display_num=%d "
                    "(dist=%.1f iou=%.3f)",
                    person_id, self._display_map[person_id],
                    best_dist, best_iou
                )

            state = self._persons[person_id]
            state.update(pred, list(box))
            matched_ids.add(person_id)

            result = state.to_dict()
            # Replace internal person_id with the clean 1-based display number
            result['person_id'] = self._display_map.get(person_id, person_id)
            frame_results.append(result)

        # --------------------------------------------------------
        # Evict persons missing too long
        # --------------------------------------------------------
        evict = [
            pid for pid, state in self._persons.items()
            if state.missing_frames > self._max_missing
        ]
        for pid in evict:
            del self._persons[pid]
            logger.debug("FaceTracker: evicted person %d", pid)

        return frame_results

    # ----------------------------------------------------------

    def get_all_states(self) -> list:
        """Return to_dict() for every currently tracked person."""
        results = []
        for pid, s in self._persons.items():
            d = s.to_dict()
            d['person_id'] = self._display_map.get(pid, pid)
            results.append(d)
        return results

    def reset(self):
        """Clear all tracked persons. Next session starts at PERSON 1."""
        self._persons.clear()
        self._display_map.clear()
        self._next_id      = 1
        self._next_display = 1
        logger.info("FaceTracker: reset — next session starts at PERSON 1")


# ============================================================
# MODULE-LEVEL SINGLETON
# ============================================================

_tracker_instance = None
_scoped_trackers: dict = {}


def get_face_tracker(
    iou_threshold: float = 0.25,
    max_missing_frames: int = 30,
    window_size: int = 5,
    min_observations: int = 3,
    real_max: float = 0.10,
    fake_min: float = 0.55,
) -> FaceTracker:
    """Return the singleton FaceTracker."""
    global _tracker_instance
    if _tracker_instance is None:
        _tracker_instance = FaceTracker(
            iou_threshold=iou_threshold,
            max_missing_frames=max_missing_frames,
            window_size=window_size,
            min_observations=min_observations,
            real_max=real_max,
            fake_min=fake_min,
        )
    return _tracker_instance


def get_scoped_face_tracker(
    scope: str,
    iou_threshold: float = 0.25,
    max_missing_frames: int = 30,
    window_size: int = 5,
    min_observations: int = 3,
    real_max: float = 0.10,
    fake_min: float = 0.55,
) -> FaceTracker:
    """Return an isolated FaceTracker for a non-webcam channel/peer (e.g. videocall)."""
    if scope not in _scoped_trackers:
        _scoped_trackers[scope] = FaceTracker(
            iou_threshold=iou_threshold,
            max_missing_frames=max_missing_frames,
            window_size=window_size,
            min_observations=min_observations,
            real_max=real_max,
            fake_min=fake_min,
        )
    return _scoped_trackers[scope]


def reset_face_tracker():
    """Reset the singleton face tracker state and scoped trackers."""
    global _tracker_instance, _scoped_trackers
    if _tracker_instance is not None:
        _tracker_instance.reset()
        logger.info("FaceTracker singleton reset.")
    _scoped_trackers.clear()

