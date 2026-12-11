"""The public replay player's data: honest verdicts, no face points, stable files."""
from __future__ import annotations

import json

from eagleeye.config import SHOWCASE_DIR, SHOWCASE_RUNS
from eagleeye.evaluate import load_labels
from eagleeye.pipeline import load_runs
from eagleeye.showcase_ui import (BODY_POINTS, media_slug, player_payload, publish_media, publish_payload,
                                  verdict)


def _run(incidents=(), scores=(10, 20), people=1):
    frames = [{"t": i * 0.25, "fused_score": s, "people": people} for i, s in enumerate(scores)]
    return {"incidents": list(incidents), "frames": frames, "settings": {"alert_threshold": 55}}


def test_media_slug_is_url_safe():
    assert media_slug("videoplayback (3).mp4") == "videoplayback-3.mp4"
    assert media_slug("normal video.MP4") == "normal-video.mp4"


def test_verdict_covers_all_four_outcomes():
    incident = {"start_t": 1.6, "flag_latency_ms": 133}
    assert verdict(_run([incident]), {"incident": True}).status == "caught"
    assert verdict(_run(), {"incident": False}).status == "quiet"
    assert verdict(_run([incident]), {"incident": False}).status == "false_alarm"
    missed = verdict(_run(scores=(54,)), {"incident": True})
    assert missed.status == "missed" and "one step under" in missed.note


def test_miss_with_no_visible_person_says_so():
    v = verdict(_run(scores=(0, 0), people=0), {"incident": True})
    assert v.status == "missed" and "No person" in v.note


def test_payload_from_saved_runs_has_no_face_keypoints(tmp_path):
    runs = load_runs(SHOWCASE_RUNS)
    urls = publish_media(SHOWCASE_DIR / "videos", tmp_path, [r["video"] for r in runs])
    payload = player_payload(runs, load_labels(), urls)
    assert payload["clips"] and payload["default"] == payload["clips"][0]["id"]
    assert payload["clips"][0]["status"] == "caught"
    for clip in payload["clips"]:
        assert (tmp_path / "media" / clip["url"].rsplit("/", 1)[-1]).is_file()
        for frame in clip["frames"]:
            for det in frame["d"]:
                assert det[6] is None or len(det[6]) == len(BODY_POINTS)


def test_published_payload_is_content_addressed(tmp_path):
    first = publish_payload({"clips": [{"id": "a"}]}, tmp_path)
    assert publish_payload({"clips": [{"id": "a"}]}, tmp_path) == first
    second = publish_payload({"clips": [{"id": "b"}]}, tmp_path)
    assert second != first
    files = list((tmp_path / "media").glob("replay-*.json"))
    assert [f.name for f in files] == [second.rsplit("/", 1)[-1]]
    assert json.loads(files[0].read_text())["clips"][0]["id"] == "b"


def test_upload_verdict_never_claims_a_label():
    from eagleeye.showcase_ui import upload_verdict

    assert upload_verdict(_run([{"start_t": 2.0}])).status == "alerted"
    assert upload_verdict(_run()).status == "no_alert"


def test_publish_upload_plays_in_browsers_and_rejects_bad_tokens(tmp_path):
    import pytest

    from eagleeye.pipeline import read_run
    from eagleeye.showcase_ui import publish_upload

    run = read_run(SHOWCASE_RUNS / "rob_trim" / "run.json")
    video = SHOWCASE_DIR / "videos" / "rob_trim.mp4"
    with pytest.raises(ValueError):
        publish_upload(run, video, tmp_path, "../../etc", "x", 20)
    url = publish_upload(run, video, tmp_path, "0" * 32, "My clip", 20)
    payload = json.loads((tmp_path / url.removeprefix("app/static/")).read_text())
    clip = payload["clips"][0]
    assert clip["title"] == "My clip" and clip["origin"] == "upload"
    assert (tmp_path / clip["url"].removeprefix("app/static/")).stat().st_size > 1000


def test_account_errors_are_not_shown_to_visitors():
    from eagleeye.showcase_ui import _short_error

    billing = "APIStatusError: Error code: 402 - {'error': 'Purchase pre-paid credits to continue'}"
    assert "credit" not in _short_error(billing)
    assert _short_error("Vision model paused: the account has no inference credit") == _short_error(billing)
    assert "timed out" in _short_error("APITimeoutError: Request timed out.")


def test_content_box_trims_baked_in_borders(tmp_path):
    import cv2
    import numpy as np

    from eagleeye.showcase_ui import _border_box, content_box, evidence_image

    rng = np.random.default_rng(0)
    frame = np.full((120, 200), 255, np.uint8)  # white padding
    frame[20:100, 30:170] = 0  # black letterbox inside it
    frame[30:90, 30:170] = rng.integers(40, 220, (60, 140))  # the picture
    assert _border_box([frame]) == (30, 90, 30, 170)

    dark = rng.integers(0, 40, (120, 200)).astype(np.uint8)  # a night scene, no borders
    assert _border_box([dark])[0] == 0

    video = tmp_path / "v.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5, (200, 120))
    for _ in range(10):
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()
    box = content_box(video)
    assert box and abs(box[1] - 0.25) < 0.05 and abs(box[3] - 0.5) < 0.06

    evidence = np.vstack([np.zeros((10, 200), np.uint8), frame])  # caption strip on top
    evidence[2:8, 5:60] = 255
    path = tmp_path / "e.jpg"
    cv2.imwrite(str(path), evidence)
    image = evidence_image(path)
    assert image is not None and image.shape[0] < 70 and image.shape[1] < 150
