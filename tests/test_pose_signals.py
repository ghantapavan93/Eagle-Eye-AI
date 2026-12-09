"""Pose-based signals, each with a control that must stay silent."""

from eagleeye.detection import Detection
from eagleeye.signals import SignalEngine, hands_raised, is_horizontal, torso_angle


def body(track_id, x, y, *, lying=False, hands_up=False, wrist_dx=0.0, scale=100.0):
    """A synthetic COCO-17 skeleton. Upright: head at top, torso ~scale/2 long."""
    kp = [[0.0, 0.0, 0.0] for _ in range(17)]

    def put(i, px, py):
        kp[i] = [x + px * scale, y + py * scale, 0.9]

    if lying:
        put(0, 0.0, 0.0)            # nose
        put(5, 0.2, -0.05); put(6, 0.2, 0.05)      # shoulders
        put(11, 0.7, -0.05); put(12, 0.7, 0.05)    # hips
        put(9, 0.3, 0.2); put(10, 0.3, -0.2)
        box = (x - 10, y - 30, x + scale, y + 30)
    else:
        put(0, 0.0, 0.0)
        put(5, -0.1, 0.2); put(6, 0.1, 0.2)
        put(11, -0.08, 0.7); put(12, 0.08, 0.7)
        wy = -0.15 if hands_up else 0.65
        put(9, -0.15 + wrist_dx, wy); put(10, 0.15 + wrist_dx, wy)
        box = (x - 25, y - 10, x + 25, y + scale)
    return Detection(track_id, "person", 0.9, box, kp, "pose")


def names(signals):
    return {s.name for s in signals}


def test_torso_geometry():
    assert torso_angle(body(1, 100, 100)) < 10
    assert is_horizontal(body(1, 100, 100, lying=True))
    assert not is_horizontal(body(1, 100, 100))


def test_pose_fall_and_someone_standing_over():
    engine = SignalEngine()
    engine.update(0.0, [body(1, 100, 100), body(2, 300, 100)], 0.05)
    _, s = engine.update(0.5, [body(1, 100, 180, lying=True), body(2, 160, 100)], 0.05)
    assert {"person_down", "standing_over_down_person"} <= names(s)


def test_lying_from_the_start_is_not_a_fall():
    engine = SignalEngine()
    _, s = engine.update(0.0, [body(1, 100, 180, lying=True)], 0.0)
    assert "person_down" not in names(s)


def test_hands_raised_and_control():
    assert hands_raised(body(1, 100, 100, hands_up=True))
    assert not hands_raised(body(1, 100, 100))


def test_strike_needs_a_person_nearby():
    engine = SignalEngine()
    engine.update(0.0, [body(1, 100, 100), body(2, 150, 100)], 0.05)
    _, s = engine.update(0.25, [body(1, 100, 100, wrist_dx=1.0), body(2, 150, 100)], 0.05)
    assert "strike_motion" in names(s)

    engine = SignalEngine()
    engine.update(0.0, [body(1, 100, 100), body(2, 900, 100)], 0.05)
    _, s = engine.update(0.25, [body(1, 100, 100, wrist_dx=1.0), body(2, 900, 100)], 0.05)
    assert "strike_motion" not in names(s)


def test_open_vocab_weapon_counts_less_than_coco():
    engine = SignalEngine()
    vocab = Detection(None, "gun", 0.4, (0, 0, 10, 10), source="open-vocab")
    score_vocab, _ = engine.update(0.0, [body(1, 100, 100), vocab], 0.0)
    engine = SignalEngine()
    coco = Detection(None, "knife", 0.6, (0, 0, 10, 10))
    score_coco, _ = engine.update(0.0, [body(1, 100, 100), coco], 0.0)
    assert 0 < score_vocab < score_coco


def test_wide_box_with_hidden_torso_is_not_down():
    # Crowd / edge-of-frame: the pose model ran but saw no torso. A wide box
    # alone is a partial person, not evidence of someone on the ground.
    hidden = [[0.0, 0.0, 0.02] for _ in range(17)]
    partial = Detection(7, "person", 0.6, (0, 0, 200, 150), hidden, "pose")
    assert not is_horizontal(partial)


def test_wide_box_without_pose_model_still_uses_aspect():
    assert is_horizontal(Detection(7, "person", 0.6, (0, 0, 200, 150), None, "coco"))
