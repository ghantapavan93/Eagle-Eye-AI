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
    assert box[1] == 10 and box[3] <= 10 + 0.3 * 200 + 1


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


def roughness(a):  # mean change between neighbouring pixels; JPEG-safe
    return np.abs(np.diff(a.astype(int), axis=1)).mean()


def test_fresh_pose_pass_catches_a_person_the_stored_detections_missed(tmp_path, monkeypatch):
    """Regression: in kidnap1 the stored detections merged two people into one
    box, so the second person's face stayed visible in the shared frame."""
    import cv2

    from eagleeye import redact

    rng = np.random.default_rng(3)
    frame = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    path = tmp_path / "f000112.jpg"
    cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 100])
    stored = {"label": "person", "box": (20, 5, 80, 200), "keypoints": kps()}
    # A second person, at x 200-260, that only the fresh pass sees.
    missed = {"box": (200, 5, 260, 200), "keypoints": [[p[0] + 180, p[1], p[2]] for p in kps()]}

    class FakeFinder:
        def __init__(self, weights, confidence):
            assert weights == "pose.pt" and confidence == 0.1

        def __call__(self, image):
            return [missed]

    monkeypatch.setattr(redact, "PeopleFinder", FakeFinder)
    original = cv2.imread(str(path))
    redact.redact_run_images({"frames": [{"frame_index": 112, "image_path": str(path), "detections": [stored]}],
                              "gallery": []}, pose_weights="pose.pt")
    out = cv2.imread(str(path))
    assert roughness(out[12:26, 222:238]) < 0.3 * roughness(original[12:26, 222:238])  # missed face now pixelated
    assert roughness(out[12:26, 42:58]) < 0.3 * roughness(original[12:26, 42:58])  # stored face still pixelated
    assert roughness(out[150:, 120:180]) > 0.6 * roughness(original[150:, 120:180])  # rest untouched


def test_without_pose_weights_no_model_is_loaded(tmp_path, monkeypatch):
    from eagleeye import redact

    def boom(*args, **kwargs):
        raise AssertionError("PeopleFinder must not load without pose weights")

    monkeypatch.setattr(redact, "PeopleFinder", boom)
    assert redact.redact_run_images({"frames": [], "gallery": []}) == {"frames": 0, "crops": 0}


def test_smear_covers_frames_where_the_detector_dropped_the_person():
    from eagleeye.redact import smear

    box = (10, 10, 30, 30)
    per_frame = [[box], [], [], [box], [], [], [], []]
    out = smear(per_frame, window=2)
    assert out[1] and out[2] and out[4] and out[5]  # gaps next to a detection are covered
    assert out[6] == [] and out[7] == []  # nothing invented far from any detection


def test_mask_regions_scale_with_the_frame():
    from eagleeye.redact import mask_regions

    assert mask_regions([(0.14, 0.15, 0.29, 0.2)], (1080, 1920, 3)) == [(268, 162, 557, 216)]
    assert mask_regions([(0.0, 0.0, 0.5, 0.5)], (100, 200)) == [(0, 0, 100, 50)]
