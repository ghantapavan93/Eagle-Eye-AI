"""Deterministic risk signals computed from tracked detections.

These rules decide how risky a moment looks *before* any language model is
consulted. Each signal carries a plain-English reason, so every score on screen
can be traced back to a measurable fact about the footage.

Distances are normalised by person height ("body lengths") so the same
thresholds work for near and far cameras.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import asdict, dataclass

from .detection import VEHICLES, WEAPON_LIKE, Detection

# Thresholds, in body lengths per second or body lengths.
RUNNING_SPEED = 1.6
FAST_APPROACH_SPEED = 1.2  # how fast the gap between two people closes
CONTACT_DISTANCE = 0.55  # centre-to-centre gap for "in contact"
DOWN_ASPECT = 1.15  # box width / height above this reads as lying down
# Trackers often give a falling person a new id (the box shape changes
# abruptly). An upright box seen this recently, overlapping the new horizontal
# box, counts as the same person having been upright.
UPRIGHT_MEMORY_S = 2.0
UPRIGHT_OVERLAP = 0.3
LOITER_SECONDS = 20.0
LOITER_MAX_TRAVEL = 1.5  # body lengths travelled during the loiter window
CROWD_MIN_PEOPLE = 8  # dense scenes: contact alone is normal, not a fight

# Pose thresholds (COCO-17 keypoints). Torso angle is measured from vertical.
HORIZONTAL_TORSO_DEG = 60.0
UPRIGHT_TORSO_DEG = 25.0
STRIKE_WRIST_CHANGE = 0.9  # torso lengths a wrist moves relative to the body between samples
STRIKE_MAX_DT = 0.6
STRIKE_NEAR = 1.2  # another person within this many body lengths
OVER_DOWN_DISTANCE = 1.0

WEIGHTS = {
    "weapon_like_object": 45.0,
    "weapon_open_vocab": 30.0,
    "person_down": 30.0,
    "strike_motion": 22.0,
    "hands_raised": 20.0,
    "standing_over_down_person": 15.0,
    "contact_with_motion": 25.0,
    "running": 18.0,
    "fast_approach": 15.0,
    "loitering": 10.0,
    "person_at_vehicle": 8.0,
}


@dataclass
class Signal:
    name: str
    weight: float
    reason: str
    track_ids: tuple[int, ...] = ()

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Observation:
    t: float
    cx: float
    cy: float
    w: float
    h: float


class SignalEngine:
    """Keeps a short history per track and scores each new frame."""

    def __init__(self, history_seconds: float = 30.0) -> None:
        self._history: dict[int, deque[_Observation]] = defaultdict(deque)
        self._history_seconds = history_seconds
        self._first_seen: dict[int, float] = {}
        self._max_upright_aspect: dict[int, float] = {}
        # Recent upright boxes from any track: (t, box).
        self._recent_upright: deque[tuple[float, tuple]] = deque()
        # Last wrist offsets per track: (t, [(dx, dy) per wrist or None]).
        self._wrists: dict[int, tuple[float, list]] = {}

    # ------------------------------------------------------------------ state
    def _observe(self, t: float, people: list[Detection]) -> None:
        for det in people:
            if det.track_id is None:
                continue
            cx, cy = det.center
            track = self._history[det.track_id]
            track.append(_Observation(t, cx, cy, det.width, det.height))
            self._first_seen.setdefault(det.track_id, t)
            while track and t - track[0].t > self._history_seconds:
                track.popleft()

    def _speed(self, track_id: int, now: float, window: float = 1.0) -> float | None:
        """Body lengths per second over roughly the last ``window`` seconds."""
        track = self._history.get(track_id)
        if not track or len(track) < 2:
            return None
        latest = track[-1]
        earlier = next((o for o in reversed(track) if now - o.t >= window * 0.5), None)
        if earlier is None or latest.t - earlier.t <= 0:
            return None
        body = max((latest.h + earlier.h) / 2, 1.0)
        distance = math.hypot(latest.cx - earlier.cx, latest.cy - earlier.cy) / body
        return distance / (latest.t - earlier.t)

    def _gap_closing_speed(self, a: int, b: int) -> float | None:
        ta, tb = self._history.get(a), self._history.get(b)
        if not ta or not tb or len(ta) < 2 or len(tb) < 2:
            return None
        if abs(ta[-1].t - tb[-1].t) > 1e-6 or abs(ta[-2].t - tb[-2].t) > 1e-6:
            return None
        dt = ta[-1].t - ta[-2].t
        if dt <= 0:
            return None
        body = max((ta[-1].h + tb[-1].h) / 2, 1.0)
        before = math.hypot(ta[-2].cx - tb[-2].cx, ta[-2].cy - tb[-2].cy) / body
        after = math.hypot(ta[-1].cx - tb[-1].cx, ta[-1].cy - tb[-1].cy) / body
        return (before - after) / dt

    # ---------------------------------------------------------------- scoring
    def update(self, t: float, detections: list[Detection], scene_motion: float) -> tuple[float, list[Signal]]:
        people = [d for d in detections if d.label == "person"]
        self._observe(t, people)
        signals: list[Signal] = []
        crowded = len(people) >= CROWD_MIN_PEOPLE

        coco_weapons = [d for d in detections if d.label in WEAPON_LIKE and d.source != "open-vocab"]
        vocab_weapons = [d for d in detections if d.label in WEAPON_LIKE and d.source == "open-vocab"]
        if coco_weapons and people:
            names = ", ".join(sorted({w.label for w in coco_weapons}))
            signals.append(Signal("weapon_like_object", WEIGHTS["weapon_like_object"], f"Detector sees {names} near people"))
        if vocab_weapons and people:
            best = max(vocab_weapons, key=lambda w: w.confidence)
            signals.append(Signal("weapon_open_vocab", WEIGHTS["weapon_open_vocab"],
                                  f"Open-vocabulary detector suggests a {best.label} ({best.confidence:.2f})"))

        while self._recent_upright and t - self._recent_upright[0][0] > UPRIGHT_MEMORY_S:
            self._recent_upright.popleft()
        down: list[Detection] = []
        for det in people:
            if det.track_id is None or not is_horizontal(det):
                continue
            # Only a person seen upright first counts as "down": a body that was
            # always horizontal is more likely sitting, lying on a bench, or noise.
            how = "torso is horizontal" if torso_angle(det) is not None else "box went horizontal"
            if self._max_upright_aspect.get(det.track_id) is not None:
                signals.append(Signal("person_down", WEIGHTS["person_down"], f"Person #{det.track_id} went from upright to down ({how})", (det.track_id,)))
                down.append(det)
            elif any(_overlap(box, det.box) >= UPRIGHT_OVERLAP for seen_t, box in self._recent_upright if seen_t < t):
                signals.append(Signal("person_down", WEIGHTS["person_down"], f"Person #{det.track_id} is down where someone stood {UPRIGHT_MEMORY_S:.0f}s ago", (det.track_id,)))
                down.append(det)

        for d in down:
            for other in people:
                if other is d or other.track_id is None or is_horizontal(other):
                    continue
                body = max(other.height, 1.0)
                if math.hypot(other.center[0] - d.center[0], other.center[1] - d.center[1]) / body <= OVER_DOWN_DISTANCE:
                    signals.append(Signal("standing_over_down_person", WEIGHTS["standing_over_down_person"],
                                          f"Person #{other.track_id} is standing over #{d.track_id} on the ground", (other.track_id, d.track_id)))
                    break

        for det in people:
            if det.track_id is None:
                continue
            if is_upright(det):
                self._max_upright_aspect[det.track_id] = det.width / max(det.height, 1.0)
                self._recent_upright.append((t, det.box))

            if hands_raised(det):
                signals.append(Signal("hands_raised", WEIGHTS["hands_raised"], f"Person #{det.track_id} has both hands above the head", (det.track_id,)))

            offsets = wrist_offsets(det)
            previous = self._wrists.get(det.track_id)
            if offsets is not None:
                if previous is not None and 0 < t - previous[0] <= STRIKE_MAX_DT:
                    moved = [math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(offsets, previous[1]) if a and b]
                    near = [o for o in people if o is not det and _gap(det, o) <= STRIKE_NEAR]
                    if moved and max(moved) >= STRIKE_WRIST_CHANGE and near:
                        signals.append(Signal("strike_motion", WEIGHTS["strike_motion"],
                                              f"Person #{det.track_id} swung an arm {max(moved):.1f} torso-lengths next to #{near[0].track_id}",
                                              (det.track_id, near[0].track_id or -1)))
                self._wrists[det.track_id] = (t, offsets)

            speed = self._speed(det.track_id, t)
            if speed is not None and speed >= RUNNING_SPEED:
                signals.append(Signal("running", WEIGHTS["running"], f"Person #{det.track_id} moving {speed:.1f} body-lengths/s", (det.track_id,)))

            first = self._first_seen.get(det.track_id, t)
            track = self._history[det.track_id]
            if t - first >= LOITER_SECONDS and len(track) >= 2:
                body = max(track[-1].h, 1.0)
                travel = math.hypot(track[-1].cx - track[0].cx, track[-1].cy - track[0].cy) / body
                if travel <= LOITER_MAX_TRAVEL:
                    signals.append(Signal("loitering", WEIGHTS["loitering"], f"Person #{det.track_id} stayed in place {t - first:.0f}s", (det.track_id,)))

        tracked = [d for d in people if d.track_id is not None]
        for i, a in enumerate(tracked):
            for b in tracked[i + 1 :]:
                body = max((a.height + b.height) / 2, 1.0)
                gap = math.hypot(a.center[0] - b.center[0], a.center[1] - b.center[1]) / body
                pair = (a.track_id, b.track_id)
                if gap <= CONTACT_DISTANCE and not crowded:
                    speeds = [s for s in (self._speed(a.track_id, t), self._speed(b.track_id, t)) if s is not None]
                    if scene_motion >= 0.03 or (speeds and max(speeds) >= 0.8):
                        signals.append(Signal("contact_with_motion", WEIGHTS["contact_with_motion"], f"Persons #{pair[0]} and #{pair[1]} in close contact while moving", pair))
                closing = self._gap_closing_speed(a.track_id, b.track_id)
                if closing is not None and closing >= FAST_APPROACH_SPEED and gap <= 2.5 and not crowded:
                    signals.append(Signal("fast_approach", WEIGHTS["fast_approach"], f"Person #{pair[0]} and #{pair[1]} closing distance fast ({closing:.1f} bl/s)", pair))

        vehicles = [d for d in detections if d.label in VEHICLES]
        for v in vehicles:
            for p in people:
                if _overlap(v.box, p.box) > 0.25 and p.height < v.height * 1.6:
                    signals.append(Signal("person_at_vehicle", WEIGHTS["person_at_vehicle"], f"Person{' #' + str(p.track_id) if p.track_id else ''} at a {v.label} door/window"))
                    break

        return _combine(signals), signals


# ------------------------------------------------------------------ pose helpers
def _mid(a, b):
    if a and b:
        return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    return a or b


def _torso(det: Detection):
    shoulder = _mid(det.point("l_shoulder"), det.point("r_shoulder"))
    hip = _mid(det.point("l_hip"), det.point("r_hip"))
    return (shoulder, hip) if shoulder and hip else None


def torso_angle(det: Detection) -> float | None:
    """Degrees between the shoulder-to-hip line and vertical; None without keypoints."""
    torso = _torso(det)
    if torso is None:
        return None
    (sx, sy), (hx, hy) = torso
    if math.hypot(hx - sx, hy - sy) < 4:
        return None
    return math.degrees(math.atan2(abs(hx - sx), abs(hy - sy)))


def torso_length(det: Detection) -> float:
    torso = _torso(det)
    if torso is not None:
        length = math.hypot(torso[1][0] - torso[0][0], torso[1][1] - torso[0][1])
        if length >= 4:
            return length
    return max(det.height * 0.3, 1.0)


def is_horizontal(det: Detection) -> bool:
    """Lying down needs evidence of a horizontal body.

    With keypoints, that evidence is the torso. If the pose model ran but
    saw no torso, the box is a partial person (crowd, frame edge) and its
    shape says nothing about posture. Box aspect is used only when no pose
    model ran at all.
    """
    angle = torso_angle(det)
    if angle is not None:
        return angle >= HORIZONTAL_TORSO_DEG
    if det.keypoints is not None:
        return False
    return det.width / max(det.height, 1.0) >= DOWN_ASPECT


def is_upright(det: Detection) -> bool:
    angle = torso_angle(det)
    if angle is not None:
        return angle <= UPRIGHT_TORSO_DEG
    return det.width / max(det.height, 1.0) < 0.8


def hands_raised(det: Detection) -> bool:
    nose = det.point("nose")
    wrists = [det.point("l_wrist"), det.point("r_wrist")]
    if not nose or not all(wrists) or not is_upright(det):
        return False
    margin = 0.15 * torso_length(det)
    return all(w[1] < nose[1] - margin for w in wrists)


def wrist_offsets(det: Detection) -> list | None:
    """Each wrist's position relative to the shoulders, in torso lengths."""
    shoulder = _mid(det.point("l_shoulder"), det.point("r_shoulder"))
    if shoulder is None:
        return None
    unit = torso_length(det)
    out = []
    for name in ("l_wrist", "r_wrist"):
        w = det.point(name)
        out.append(((w[0] - shoulder[0]) / unit, (w[1] - shoulder[1]) / unit) if w else None)
    return out if any(out) else None


def _gap(a: Detection, b: Detection) -> float:
    body = max(a.height, b.height, 1.0)
    return math.hypot(a.center[0] - b.center[0], a.center[1] - b.center[1]) / body


def _overlap(a: tuple, b: tuple) -> float:
    """Intersection area divided by the smaller box's area."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / smaller if smaller > 0 else 0.0


def _combine(signals: list[Signal]) -> float:
    """Each signal type counts once; the score saturates towards 100.

    Probabilistic OR (1 - prod(1 - w)) keeps two weak signals below one strong
    one, and no amount of weak evidence reaches 100.
    """
    best: dict[str, float] = {}
    for s in signals:
        best[s.name] = max(best.get(s.name, 0.0), s.weight)
    remaining = 1.0
    for weight in best.values():
        remaining *= 1.0 - weight / 100.0
    return round(100.0 * (1.0 - remaining), 1)
