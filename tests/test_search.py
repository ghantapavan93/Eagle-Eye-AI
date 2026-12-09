"""Suspect search without the vector index: colours + the model's words."""

import cv2
import numpy as np

import eagleeye.search as search


def crop_file(tmp_path, name, top_bgr, bottom_bgr):
    img = np.zeros((120, 50, 3), np.uint8)
    img[:60] = top_bgr
    img[60:] = bottom_bgr
    path = tmp_path / name
    cv2.imwrite(str(path), img)
    return str(path)


def test_people_ranked_by_colours_and_words(tmp_path, monkeypatch):
    # raising=True (default): fails if text_similarity stops existing.
    monkeypatch.setattr(search, "text_similarity", lambda q, texts: [0.7 if "red" in t else 0.1 for t in texts])
    red = crop_file(tmp_path, "red.jpg", (0, 0, 220), (120, 60, 20))
    green = crop_file(tmp_path, "green.jpg", (0, 200, 0), (40, 40, 40))
    run = {"video": "clip.mp4", "gallery": [
        {"track_id": 1, "t": 0.0, "path": red, "description": "adult in a red top and blue jeans"},
        {"track_id": 2, "t": 1.0, "path": green, "description": "adult in a green jacket"},
    ]}
    results = search.search_people("red top and blue jeans", [run])
    assert [r["track_id"] for r in results] == [1, 2]
    assert set(results[0]["signals_used"]) == {"colors", "words"}


def test_alert_match_uses_words(monkeypatch):
    monkeypatch.setattr(search, "text_similarity", lambda q, texts: [0.6] * len(texts))
    run = {"video": "clip.mp4", "incidents": [{"id": 1, "summary": "a man snatched a chain", "categories": ["robbery_theft"], "reasons": []}]}
    hits = search.match_alert("chain snatching reported near the library", [run])
    assert hits[0]["shared_categories"] == ["robbery_theft"]
