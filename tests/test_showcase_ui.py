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
