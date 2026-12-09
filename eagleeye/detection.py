"""Person tracking with pose, object detection, and open-vocabulary weapons.

Three open models, one call per sampled frame:

* **YOLOv8-pose + ByteTrack** for people: a track id plus 17 body keypoints, so
  signals can use body geometry (torso angle, raised hands, arm extension)
  instead of box shape alone.
* **YOLOv8 (COCO)** for objects: vehicles, bags, knives, bats.
* **YOLO-World v2** (optional) for words COCO lacks: "gun", "pistol", "rifle",
  "machete", "crowbar". Zero-shot, so its hits are a weaker signal than COCO's.

The hackathon repo shipped ``yolov8n.pt`` but never loaded it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

# COCO object classes worth watching (people come from the pose model).
WATCHED_CLASSES: dict[int, str] = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    24: "backpack",
    26: "handbag",
    28: "suitcase",
    34: "baseball bat",
    43: "knife",
    67: "cell phone",
    76: "scissors",
}
# Prompts for the open-vocabulary detector; each maps to the label shown.
OPEN_VOCAB_WEAPONS: dict[str, str] = {
    "gun": "gun",
    "handgun": "gun",
    "pistol": "gun",
    "rifle": "gun",
    "machete": "machete",
    "crowbar": "crowbar",
}
WEAPON_LIKE = {"knife", "baseball bat", "scissors", "gun", "machete", "crowbar"}
VEHICLES = {"car", "motorcycle", "bus", "truck", "bicycle"}

# COCO-17 keypoint indices.
KP = {"nose": 0, "l_shoulder": 5, "r_shoulder": 6, "l_elbow": 7, "r_elbow": 8, "l_wrist": 9, "r_wrist": 10,
      "l_hip": 11, "r_hip": 12, "l_knee": 13, "r_knee": 14, "l_ankle": 15, "r_ankle": 16}
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]

_COLORS = {
    "person": (80, 200, 255),
    "weapon": (40, 40, 255),
    "vehicle": (255, 180, 60),
    "other": (180, 180, 180),
}


@dataclass
class Detection:
    track_id: int | None
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    keypoints: list[list[float]] | None = None  # 17 x [x, y, confidence], people only
    source: str = "coco"  # "pose" | "coco" | "open-vocab"

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]

    @property
    def center(self) -> tuple[float, float]:
        return ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)

    def point(self, name: str, min_conf: float = 0.4) -> tuple[float, float] | None:
        """A keypoint's (x, y) when the model is confident about it."""
        if not self.keypoints:
            return None
        x, y, c = self.keypoints[KP[name]]
        return (x, y) if c >= min_conf else None

    def to_dict(self) -> dict:
        return asdict(self)


class Detector:
    """One detector per video: the tracker's identities must not leak across sources."""

    def __init__(self, weights: str, confidence: float, pose_weights: str | None = None,
                 world_weights: str | None = None, weapon_confidence: float = 0.25) -> None:
        import torch
        from ultralytics import YOLO  # imported lazily: heavy, and tests stub it

        self.device = 0 if torch.cuda.is_available() else "cpu"
        self._confidence = confidence
        self._objects = YOLO(ensure_weights(weights))
        self._people = YOLO(ensure_weights(pose_weights)) if pose_weights else None
        self._weapon_confidence = weapon_confidence
        self._world = None
        if world_weights:
            self._world = YOLO(ensure_weights(world_weights))
            self._world.set_classes(list(OPEN_VOCAB_WEAPONS))

    def __call__(self, image: np.ndarray) -> list[Detection]:
        detections: list[Detection] = []

        tracker = self._people or self._objects
        people = tracker.track(image, persist=True, conf=self._confidence, classes=[0], tracker="bytetrack.yaml",
                               device=self.device, verbose=False)[0]
        if people.boxes is not None and len(people.boxes):
            ids = people.boxes.id.int().tolist() if people.boxes.id is not None else [None] * len(people.boxes)
            kps = people.keypoints.data.tolist() if getattr(people, "keypoints", None) is not None else [None] * len(ids)
            for track_id, conf, xyxy, kp in zip(ids, people.boxes.conf.tolist(), people.boxes.xyxy.tolist(), kps):
                detections.append(Detection(track_id, "person", round(float(conf), 3), tuple(round(v, 1) for v in xyxy),
                                            [[round(v, 3) for v in point] for point in kp] if kp else None,
                                            "pose" if self._people else "coco"))

        objects = self._objects.predict(image, conf=self._confidence, classes=list(WATCHED_CLASSES), device=self.device, verbose=False)[0]
        for cls, conf, xyxy in zip(objects.boxes.cls.int().tolist(), objects.boxes.conf.tolist(), objects.boxes.xyxy.tolist()):
            detections.append(Detection(None, WATCHED_CLASSES[cls], round(float(conf), 3), tuple(round(v, 1) for v in xyxy)))

        if self._world is not None:
            found = self._world.predict(image, conf=self._weapon_confidence, device=self.device, verbose=False)[0]
            names = list(OPEN_VOCAB_WEAPONS)
            for cls, conf, xyxy in zip(found.boxes.cls.int().tolist(), found.boxes.conf.tolist(), found.boxes.xyxy.tolist()):
                detections.append(Detection(None, OPEN_VOCAB_WEAPONS[names[cls]], round(float(conf), 3),
                                            tuple(round(v, 1) for v in xyxy), source="open-vocab"))
        return detections


ASSETS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"


def ensure_weights(path: str) -> str:
    """Download official Ultralytics weights ourselves when missing.

    Ultralytics writes a long temporary ``.part`` file next to the target,
    which fails on Windows when the project sits in a deep folder.
    """
    from pathlib import Path

    target = Path(path)
    if target.exists() or target.parent == Path("."):
        return str(target)  # bare names ("yolov8n.pt") keep Ultralytics' own lookup
    import urllib.request

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".download")
    urllib.request.urlretrieve(ASSETS_URL + target.name, tmp)
    tmp.replace(target)
    return str(target)


def gpu_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def _color_for(label: str) -> tuple[int, int, int]:
    if label == "person":
        return _COLORS["person"]
    if label in WEAPON_LIKE:
        return _COLORS["weapon"]
    if label in VEHICLES:
        return _COLORS["vehicle"]
    return _COLORS["other"]


def annotate(image: np.ndarray, detections: list[Detection], banner: str | None = None) -> np.ndarray:
    """Draw boxes and track ids; the ids match the ones the language model is told about."""
    canvas = image.copy()
    scale = max(canvas.shape[1] / 960, 0.6)
    thickness = max(int(2 * scale), 1)
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det.box)
        color = _color_for(det.label)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        if det.keypoints:
            for a, b in SKELETON:
                pa, pb = det.keypoints[a], det.keypoints[b]
                if pa[2] >= 0.4 and pb[2] >= 0.4:
                    cv2.line(canvas, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (120, 255, 120), max(thickness - 1, 1), cv2.LINE_AA)
        tag = f"#{det.track_id} {det.label}" if det.track_id is not None else det.label
        if det.source == "open-vocab":
            tag += f"? {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, 1)
        cv2.rectangle(canvas, (x1, max(y1 - th - 6, 0)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(canvas, tag, (x1 + 3, max(y1 - 4, th)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, (0, 0, 0), 1, cv2.LINE_AA)
    if banner:
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], int(28 * scale)), (20, 20, 20), -1)
        cv2.putText(canvas, banner, (8, int(20 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def crop(image: np.ndarray, det: Detection, pad: float = 0.05) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = det.box
    px, py = det.width * pad, det.height * pad
    x1, y1 = max(int(x1 - px), 0), max(int(y1 - py), 0)
    x2, y2 = min(int(x2 + px), w), min(int(y2 + py), h)
    return image[y1:y2, x1:x2].copy()
