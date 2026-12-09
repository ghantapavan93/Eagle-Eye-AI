"""Privacy redaction: pixelate heads before footage is shared.

Heads come from the pose model's face keypoints (nose, eyes, ears), so no face
detector or face model is involved. When those points are not visible the top
of the person box is pixelated instead. Pixelation (a coarse mosaic) is used
rather than a Gaussian blur, which can be partly reversed.

Limits, stated where they matter: a person the pose model misses is not
redacted. Video redaction therefore runs the pose model on every frame at a
low confidence. Saved frames and crops are redacted from the detections stored
with the run *and* from a fresh low-confidence pose pass, because the stored
detections come from a stricter threshold and can merge two people into one
box (seen in kidnap1, where a victim's face was missed). The showcase still
says redaction is automatic.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

HEAD_POINTS = range(5)  # COCO: nose, left eye, right eye, left ear, right ear
SHOULDERS = (5, 6)
POINT_CONF = 0.3
MOSAIC_BLOCKS = 7
CROP_NAME = re.compile(r"p(\d+)_f(\d+)\.jpg$")

Box = tuple[float, float, float, float]


def head_box(box: Sequence[float], keypoints: Sequence[Sequence[float]] | None, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Pixel box around a person's head, clipped to the image."""
    x1, y1, x2, y2 = box
    height, width = max(y2 - y1, 1.0), max(x2 - x1, 1.0)
    points = [(p[0], p[1]) for i, p in enumerate(keypoints or []) if i in HEAD_POINTS and p[2] >= POINT_CONF]
    if points:
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        spread = max(max(xs) - min(xs), max(ys) - min(ys))
        shoulders = [keypoints[i] for i in SHOULDERS if keypoints[i][2] >= POINT_CONF]
        shoulder_w = abs(shoulders[0][0] - shoulders[1][0]) if len(shoulders) == 2 else 0.0
        # Generous on purpose: a head tilted back or turned puts the chin and
        # mouth well away from the eye/ear points (kidnap1 at 3.7 s).
        radius = max(spread * 1.5, shoulder_w * 0.5, height * 0.1, 8.0)
        hx1, hy1, hx2, hy2 = cx - radius * 1.15, cy - radius * 1.35, cx + radius * 1.15, cy + radius * 1.25
    else:
        hx1, hy1, hx2, hy2 = x1 + width * 0.05, y1, x2 - width * 0.05, y1 + min(height * 0.3, width * 1.2)
    h, w = shape[:2]
    return (max(int(hx1), 0), max(int(hy1), 0), min(int(hx2), w), min(int(hy2), h))


Fraction = tuple[float, float, float, float]


def mask_regions(masks: Sequence[Fraction], shape: tuple[int, ...]) -> list[tuple[int, int, int, int]]:
    """Fixed regions given as fractions of the frame, in pixels."""
    h, w = shape[:2]
    return [(int(x1 * w), int(y1 * h), int(np.ceil(x2 * w)), int(np.ceil(y2 * h))) for x1, y1, x2, y2 in masks]


def pixelate(image: np.ndarray, regions: Iterable[tuple[int, int, int, int]]) -> np.ndarray:
    out = image.copy()
    for x1, y1, x2, y2 in regions:
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        patch = out[y1:y2, x1:x2]
        blocks = max(min(MOSAIC_BLOCKS, x2 - x1, y2 - y1), 1)
        small = cv2.resize(patch, (blocks, max(int(blocks * (y2 - y1) / (x2 - x1)), 1)), interpolation=cv2.INTER_AREA)
        out[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    return out


def redact_people(image: np.ndarray, people: Iterable[dict]) -> np.ndarray:
    """``people``: detection dicts with ``box`` and optional ``keypoints`` (as stored in run.json)."""
    return pixelate(image, [head_box(p["box"], p.get("keypoints"), image.shape) for p in people])


def _people(detections: list[dict]) -> list[dict]:
    return [d for d in detections if d.get("label") == "person"]


class PeopleFinder:
    """Fresh pose pass used to catch people the stored detections missed."""

    def __init__(self, pose_weights: str, confidence: float = 0.1) -> None:
        import torch
        from ultralytics import YOLO

        self.model = YOLO(pose_weights)
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.confidence = confidence

    def __call__(self, image: np.ndarray) -> list[dict]:
        result = self.model.predict(image, conf=self.confidence, classes=[0], device=self.device, verbose=False)[0]
        if result.boxes is None or not len(result.boxes):
            return []
        kps = result.keypoints.data.tolist() if result.keypoints is not None else [None] * len(result.boxes)
        return [{"box": box, "keypoints": kp} for box, kp in zip(result.boxes.xyxy.tolist(), kps)]


def _fresh_heads(finder: PeopleFinder | None, image: np.ndarray) -> list[tuple[int, int, int, int]]:
    return [head_box(p["box"], p.get("keypoints"), image.shape) for p in finder(image)] if finder else []


# ------------------------------------------------------------------ saved runs
def redact_run_images(run: dict, pose_weights: str | None = None, confidence: float = 0.1,
                      masks: Sequence[Fraction] = ()) -> dict:
    """Pixelate heads in a run's saved frames and person crops, in place.

    Always uses the detections stored with each frame. With ``pose_weights``
    it also runs a fresh pose pass at ``confidence`` on every frame and crop
    and pixelates those heads too (the union), which catches people the
    stored detections merged or missed. ``masks`` (fractions of the frame)
    are pixelated on every saved frame, not on crops. Returns counts.
    """
    finder = PeopleFinder(pose_weights, confidence) if pose_weights else None
    by_index = {f["frame_index"]: f for f in run.get("frames", [])}
    frames = crops = 0
    for frame in run.get("frames", []):
        path = Path(frame["image_path"])
        image = cv2.imread(str(path))
        if image is None:
            continue
        regions = [head_box(p["box"], p.get("keypoints"), image.shape) for p in _people(frame["detections"])]
        regions += _fresh_heads(finder, image) + mask_regions(masks, image.shape)
        cv2.imwrite(str(path), pixelate(image, regions), [cv2.IMWRITE_JPEG_QUALITY, 82])
        frames += 1
    for item in run.get("gallery", []):
        path = Path(item["path"])
        match = CROP_NAME.search(path.name)
        image = cv2.imread(str(path))
        if image is None:
            continue
        fresh = _fresh_heads(finder, image)
        people = _people(by_index.get(int(match.group(2)), {}).get("detections", [])) if match else []
        det = next((d for d in people if d.get("track_id") == int(match.group(1))), None) if match else None
        if det is None:
            # Fail closed: with no stored detection, pixelate where a head would be.
            h, w = image.shape[:2]
            cv2.imwrite(str(path), pixelate(image, [(0, 0, w, max(int(h * 0.28), 2)), *fresh]))
            crops += 1
            continue
        # Every head that falls inside the crop, not only its owner's: a crop
        # of one person often shows the face of someone next to them.
        cv2.imwrite(str(path), pixelate(image, _crop_heads(det, people, image.shape) + fresh))
        crops += 1
    return {"frames": frames, "crops": crops}


def _crop_heads(det: dict, people: list[dict], crop_shape: tuple[int, ...], pad: float = 0.05) -> list[tuple[int, int, int, int]]:
    """Head boxes of everyone in the frame, in the coordinates of ``det``'s crop
    (same padding as detection.crop), clipped to the crop."""
    x1, y1, x2, y2 = det["box"]
    ox, oy = max(int(x1 - (x2 - x1) * pad), 0), max(int(y1 - (y2 - y1) * pad), 0)
    height, width = crop_shape[:2]
    boxes = []
    for person in people:
        bx1, by1, bx2, by2 = person["box"]
        shifted_box = (bx1 - ox, by1 - oy, bx2 - ox, by2 - oy)
        shifted_kps = [[p[0] - ox, p[1] - oy, p[2]] for p in person["keypoints"]] if person.get("keypoints") else None
        hx1, hy1, hx2, hy2 = head_box(shifted_box, shifted_kps, (10**6, 10**6))
        hx1, hy1, hx2, hy2 = max(hx1, 0), max(hy1, 0), min(hx2, width), min(hy2, height)
        if hx2 - hx1 >= 2 and hy2 - hy1 >= 2:
            boxes.append((hx1, hy1, hx2, hy2))
    return boxes


# ----------------------------------------------------------------------- video
def smear(per_frame: Sequence[list[tuple[int, int, int, int]]], window: int) -> list[list[tuple[int, int, int, int]]]:
    """Each frame gets the head boxes of every frame within ``window`` frames of it.

    The pose model drops a person on single frames (motion blur, occlusion);
    without this a face flashes up unpixelated for those frames.
    """
    n = len(per_frame)
    return [[b for j in range(max(0, i - window), min(n, i + window + 1)) for b in per_frame[j]] for i in range(n)]


def redact_video(source: str | Path, target: str | Path, pose_weights: str, max_width: int = 960,
                 confidence: float = 0.1, window_s: float = 0.2, masks: Sequence[Fraction] = ()) -> dict:
    """Write a browser-playable (H.264) copy of ``source`` with every detected head pixelated.

    Two passes: find head boxes on every frame, then pixelate each frame with
    the boxes from ``window_s`` seconds either side of it as well as its own.
    ``masks`` (fractions of the frame) are pixelated on every frame.
    """
    import imageio_ffmpeg

    finder = PeopleFinder(pose_weights, confidence)
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    per_frame: list[list[tuple[int, int, int, int]]] = []
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            per_frame.append([head_box(p["box"], p.get("keypoints"), image.shape) for p in finder(image)])
    finally:
        capture.release()
    regions = smear(per_frame, int(round(window_s * fps)))

    scale = min(max_width / width, 1.0) if width else 1.0
    size = (int(width * scale) // 2 * 2, int(height * scale) // 2 * 2)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(str(target), size, fps=fps, codec="libx264", quality=None,
                                         output_params=["-crf", "26", "-preset", "medium", "-movflags", "+faststart"],
                                         macro_block_size=2)
    writer.send(None)
    capture = cv2.VideoCapture(str(source))
    frames = 0
    try:
        while frames < len(regions):
            ok, image = capture.read()
            if not ok:
                break
            redacted = pixelate(image, regions[frames] + mask_regions(masks, image.shape))
            if scale != 1.0 or redacted.shape[1::-1] != size:
                redacted = cv2.resize(redacted, size, interpolation=cv2.INTER_AREA)
            writer.send(np.ascontiguousarray(cv2.cvtColor(redacted, cv2.COLOR_BGR2RGB)))
            frames += 1
    finally:
        capture.release()
        writer.close()
    if frames != len(regions):
        raise RuntimeError(f"{source}: read {len(regions)} frames on the first pass but {frames} on the second")
    return {"frames": frames, "heads": sum(len(b) for b in per_frame), "size": size}
