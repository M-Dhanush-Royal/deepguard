"""
DeepGuard — Phase 1-5 Pipeline Unit Tests (pytest version)
Tests the low-level detection pipeline components without Flask context.
"""
import numpy as np
import pytest


# ================================================================
# SYNTAX CHECKS
# ================================================================

@pytest.mark.parametrize("fname", [
    'models/face_detector.py',
    'models/person_tracker.py',
    'models/video_analyzer.py',
    'models/ftcn_detector.py',
])
def test_syntax(fname):
    import ast
    with open(fname, encoding='utf-8') as f:
        ast.parse(f.read())  # raises SyntaxError on bad syntax


# ================================================================
# FACE DETECTOR
# ================================================================

@pytest.fixture(scope="module")
def face_detector():
    from models.face_detector import MultiFaceDetector
    return MultiFaceDetector()


def test_face_detector_init(face_detector):
    info = face_detector.get_info()
    assert info['active_detector'] == 'yunet', f"Expected yunet, got {info['active_detector']}"


def test_face_detector_black_frame(face_detector):
    black = np.zeros((480, 640, 3), dtype=np.uint8)
    faces = face_detector.detect(black)
    assert isinstance(faces, list)


def test_face_detector_none_frame(face_detector):
    assert face_detector.detect(None) == []


def test_face_detector_empty_frame(face_detector):
    empty = np.zeros((0, 0, 3), dtype=np.uint8)
    assert face_detector.detect(empty) == []


def test_face_detector_result_structure(face_detector):
    noise = np.random.randint(100, 200, (480, 640, 3), dtype=np.uint8)
    faces = face_detector.detect(noise)
    if faces:
        f = faces[0]
        required = ['bbox', 'confidence', 'face_size', 'area', 'detector']
        assert all(k in f for k in required), f"Missing keys: {set(required) - set(f.keys())}"


# ================================================================
# PERSON TRACKER
# ================================================================

def test_person_tracker_basic():
    from models.person_tracker import PersonTracker
    tracker = PersonTracker()
    d1 = [{'bbox': (100, 100, 80, 80), 'confidence': 0.9},
          {'bbox': (300, 200, 70, 70), 'confidence': 0.85}]
    tracker.update(d1, 0)
    d2 = [{'bbox': (104, 102, 80, 80), 'confidence': 0.91},
          {'bbox': (302, 201, 70, 70), 'confidence': 0.86}]
    tracker.update(d2, 5)
    stats = tracker.get_stats()
    assert stats['unique_tracked_persons'] == 2
    assert stats['total_face_detections'] == 4


def test_person_tracker_unique_less_than_total():
    from models.person_tracker import PersonTracker
    tracker = PersonTracker()
    d1 = [{'bbox': (100, 100, 80, 80), 'confidence': 0.9},
          {'bbox': (300, 200, 70, 70), 'confidence': 0.85}]
    tracker.update(d1, 0)
    tracker.update(d1, 1)
    stats = tracker.get_stats()
    assert stats['unique_tracked_persons'] < stats['total_face_detections']


def test_person_tracker_empty_list():
    from models.person_tracker import PersonTracker
    tracker = PersonTracker()
    result = tracker.update([], 0)
    assert result == []


def test_person_tracker_sequential_ids():
    from models.person_tracker import PersonTracker
    tracker = PersonTracker()
    d = [{'bbox': (10*i, 10*i, 50, 50), 'confidence': 0.9} for i in range(5)]
    tracker.update(d, 0)
    tracker.update(d, 1)
    all_tracks = tracker.get_all_confirmed_tracks()
    ids = [t.track_id for t in all_tracks]
    assert ids == sorted(ids)


def test_person_tracker_label_format():
    from models.person_tracker import Track
    t = Track((0, 0, 50, 50), 0.9, 0)
    assert t.person_label.startswith('Person ')


# ================================================================
# VIDEO ANALYZER (sampling + temporal)
# ================================================================

def test_sampler_normal_video():
    from models.video_analyzer import compute_sample_indices
    idxs = compute_sample_indices(300, 30.0)
    assert 8 <= len(idxs) <= 60


def test_sampler_short_video():
    from models.video_analyzer import compute_sample_indices
    idxs = compute_sample_indices(30, 30.0)
    assert len(idxs) >= 1


def test_sampler_empty_video():
    from models.video_analyzer import compute_sample_indices
    idxs = compute_sample_indices(0, 30.0)
    assert idxs == []


def test_sampler_long_video_capped():
    from models.video_analyzer import compute_sample_indices
    idxs = compute_sample_indices(3000, 30.0)
    assert len(idxs) <= 60


def test_temporal_stable_fake():
    from models.video_analyzer import _compute_temporal_stability
    stable = [0.80, 0.82, 0.79, 0.83, 0.81]
    stab = _compute_temporal_stability(stable)
    assert stab > 0.9, f"Expected >0.9, got {stab:.4f}"


def test_temporal_unstable_signal():
    from models.video_analyzer import _compute_temporal_stability
    unstable = [0.1, 0.9, 0.1, 0.9, 0.1]
    stab = _compute_temporal_stability(unstable)
    assert stab < 0.5, f"Expected <0.5, got {stab:.4f}"


def test_temporal_label_flip_count():
    from models.video_analyzer import _count_label_flips
    flips = _count_label_flips([0.1, 0.9, 0.1, 0.9], threshold=0.5)
    assert flips == 3


# ================================================================
# FTCN DETECTOR
# ================================================================

@pytest.fixture(scope="module")
def ftcn_no_weights():
    from models.ftcn_detector import FTCNDetector
    return FTCNDetector()  # no weights path → demo_mode


def test_ftcn_init_demo_mode(ftcn_no_weights):
    info = ftcn_no_weights.get_model_info()
    assert info['demo_mode'] is True


def test_ftcn_invalid_path_stays_demo():
    from models.ftcn_detector import FTCNDetector
    ftcn = FTCNDetector(weights_path='/nonexistent/path.pth')
    assert ftcn.demo_mode is True


def test_ftcn_demo_result_structure(ftcn_no_weights):
    crops = [np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8) for _ in range(4)]
    r = ftcn_no_weights.predict_clip(crops)
    assert r['demo_mode'] is True
    assert r['fake_probability'] is None, "demo must not produce a numeric fake_probability"
    assert 'message' in r
    assert r['frames_used'] == 4


def test_ftcn_predict_person_video(ftcn_no_weights):
    per_person = {
        1: [np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8) for _ in range(3)],
        2: [np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8) for _ in range(2)],
    }
    results = ftcn_no_weights.predict_person_video(per_person)
    assert isinstance(results, dict)
    assert set(results.keys()) == {1, 2}
