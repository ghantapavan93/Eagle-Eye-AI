import numpy as np

from eagleeye.redact import _crop_heads, head_box, pixelate, redact_people


def kps(head=((50, 20), (46, 18), (54, 18), (42, 20), (58, 20)), conf=0.9):
    points = [[x, y, conf] for x, y in head] + [[30, 40, 0.9], [70, 40, 0.9]] + [[0, 0, 0.0]] * 10
    return points


def test_head_box_from_face_points_covers_the_face():
    x1, y1, x2, y2 = head_box((20, 5, 80, 200), kps(), (240, 320, 3))
    assert x1 <= 42 and x2 >= 58 and y1 <= 18 and y2 >= 20
    assert y2 < 60  # does not swallow the torso


def test_head_box_falls_back_to_top_of_box():
    box = head_box((20, 10, 80, 210), kps(conf=0.0), (240, 320, 3))
    assert box[1] == 10 and box[3] <= 10 + 0.24 * 200 + 1


def test_pixelate_destroys_detail_only_inside_region():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)
    out = pixelate(image, [(10, 10, 50, 50)])
    assert np.array_equal(out[60:, 60:], image[60:, 60:])
    assert len(np.unique(out[10:50, 10:50].reshape(-1, 3), axis=0)) <= 7 * 7


def test_redact_people_changes_head_pixels():
    rng = np.random.default_rng(1)
    image = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    out = redact_people(image, [{"box": (20, 5, 80, 200), "keypoints": kps()}])
    assert not np.array_equal(out[15:25, 45:55], image[15:25, 45:55])


def test_crop_head_shifts_into_crop_coordinates():
    det = {"box": (100, 100, 160, 300), "keypoints": [[p[0] + 80, p[1] + 95, p[2]] for p in kps()]}
    neighbour = {"box": (150, 90, 220, 300), "keypoints": [[p[0] + 125, p[1] + 85, p[2]] for p in kps()]}
    far_away = {"box": (400, 90, 460, 300), "keypoints": None}
    boxes = _crop_heads(det, [det, neighbour, far_away], (220, 66, 3))
    assert len(boxes) == 2  # owner and the neighbour whose face enters the crop
    for x1, y1, x2, y2 in boxes:
        assert 0 <= x1 < x2 <= 66 and 0 <= y1 < y2 < 80


def test_crop_without_detection_is_pixelated_anyway(tmp_path):
    import cv2

    from eagleeye.redact import redact_run_images

    rng = np.random.default_rng(2)
    crop = rng.integers(0, 255, (100, 40, 3), dtype=np.uint8)
    path = tmp_path / "orphan.jpg"
    cv2.imwrite(str(path), crop)
    counts = redact_run_images({"frames": [], "gallery": [{"path": str(path)}]})
    out = cv2.imread(str(path))
    assert counts["crops"] == 1
    def roughness(a):  # mean change between neighbouring pixels; JPEG-safe
        return np.abs(np.diff(a.astype(int), axis=1)).mean()

    assert roughness(out[:20]) < 0.3 * roughness(crop[:20])
    assert roughness(out[60:]) > 0.6 * roughness(crop[60:])  # body untouched (up to JPEG loss)
