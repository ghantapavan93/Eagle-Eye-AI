"""Unique-person grouping and the vector index (Qdrant local mode in a temp dir)."""

import importlib

import numpy as np
import pytest

from eagleeye.people import group_people


def unit(*v):
    v = np.array(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def item(track, t, frame):
    return {"track_id": track, "t": t, "frame_index": frame, "path": f"p{track}_{frame}.jpg", "area": 100}


def test_split_track_of_one_person_is_merged():
    gallery = [item(1, 0.0, 0), item(1, 1.0, 30), item(5, 3.0, 90)]
    vectors = np.stack([unit(1, 0.1), unit(1, 0.12), unit(1, 0.09)])
    people, mapping = group_people(gallery, vectors, {1: {0, 30}, 5: {90}})
    assert len(people) == 1 and mapping[1] == mapping[5]


def test_lookalikes_seen_together_stay_apart():
    # Identical appearance, but both visible in frame 30: two people.
    gallery = [item(1, 1.0, 30), item(2, 1.0, 30)]
    vectors = np.stack([unit(1, 0.1), unit(1, 0.1)])
    people, mapping = group_people(gallery, vectors, {1: {30}, 2: {30}})
    assert len(people) == 2 and mapping[1] != mapping[2]


def test_different_people_are_not_merged():
    gallery = [item(1, 0.0, 0), item(2, 3.0, 90)]
    vectors = np.stack([unit(1, 0), unit(0, 1)])
    people, _ = group_people(gallery, vectors, {1: {0}, 2: {90}})
    assert len(people) == 2


def test_index_round_trip_and_reindex_replaces(tmp_path, monkeypatch):
    pytest.importorskip("qdrant_client")
    import eagleeye.config as config

    monkeypatch.setattr(config, "RUNS_DIR", tmp_path)
    import eagleeye.index as index_module

    index_module = importlib.reload(index_module)
    run_dir = tmp_path / "clip"
    run_dir.mkdir()
    gallery = [dict(item(1, 0.0, 0), person_id=1, description="", confidence=0.9),
               dict(item(2, 1.0, 30), person_id=2, description="", confidence=0.9)]
    frames = [{"t": 0.0, "frame_index": 0, "image_path": "f0.jpg", "fused_score": 0, "flagged": False}]
    np.save(run_dir / "people.npy", np.stack([unit(1, 0, 0), unit(0, 1, 0)]))
    np.save(run_dir / "scenes.npy", np.stack([unit(0, 0, 1)]))
    run = {"video": "clip.mp4", "created": "t1", "gallery": gallery, "frames": frames, "run_dir": str(run_dir)}

    idx = index_module.Index()
    assert idx.sync([run]) == 1
    assert idx.sync([run]) == 0  # unchanged run is skipped
    hits = idx.search("people", unit(0, 1, 0), limit=2)
    assert hits[0]["track_id"] == 2 and hits[0]["video"] == "clip.mp4"

    run["created"] = "t2"  # re-analysed: points replaced, not duplicated
    idx.sync([run])
    assert idx.count("people") == 2 and idx.count("scenes") == 1
    idx.client.close()


def test_read_run_reroots_windows_paths(tmp_path, monkeypatch):
    import json as _json

    from eagleeye import pipeline

    run_dir = tmp_path / "kidnap1"
    (run_dir / "frames").mkdir(parents=True)
    old = r"C:\Users\someone\eagle\runs\kidnap1"
    run = {"run_dir": old, "source": r"C:\Users\someone\eagle\data\videos\kidnap1.mp4",
           "frames": [{"image_path": old + r"\frames\f000001.jpg"}], "gallery": [{"path": old + r"\crops\p1.jpg"}]}
    (run_dir / "run.json").write_text(_json.dumps(run), encoding="utf-8")
    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "kidnap1.mp4").write_bytes(b"")
    monkeypatch.setattr(pipeline, "VIDEO_DIR", videos)
    loaded = pipeline.read_run(run_dir / "run.json")
    assert loaded["frames"][0]["image_path"] == str(run_dir / "frames" / "f000001.jpg")
    assert loaded["gallery"][0]["path"] == str(run_dir / "crops" / "p1.jpg")
    assert loaded["source"] == str(videos / "kidnap1.mp4")


def test_hf_provider_request_has_schema_in_prompt():
    from eagleeye.vlm import HuggingFaceProvider, make_provider

    provider = make_provider("hf", api_key="hf_test")
    assert isinstance(provider, HuggingFaceProvider) and provider.enabled
    body = provider.request("Describe.", [b"jpg"])
    assert "response_format" not in body and "threat_category" in body["messages"][0]["content"][0]["text"]
    assert body["model"] == "Qwen/Qwen3.5-9B"


def test_reroot_matches_whole_components_only():
    from eagleeye.pipeline import _reroot

    sep = chr(92)  # a Windows backslash
    old = sep.join(["C:", "runs", "kidnap1"])
    sibling = sep.join(["C:", "runs", "kidnap1_trim", "f.jpg"])
    assert _reroot(sibling, old, "/app/runs/kidnap1") == sibling
    inside = sep.join([old, "f.jpg"])
    assert _reroot(inside, old, "/app/runs/kidnap1").replace(sep, "/") == "/app/runs/kidnap1/f.jpg"
    assert _reroot("runs/kidnap1/crops/p1.jpg", "runs/kidnap1", "/srv/x").replace(sep, "/") == "/srv/x/crops/p1.jpg"


def test_run_dir_never_points_at_runs_folder(tmp_path):
    from eagleeye.pipeline import public_source, run_dir_for

    for name in ("..mp4", "..", ". .mp4", ".mp4"):
        assert run_dir_for(str(tmp_path / name), root=tmp_path) != tmp_path
    assert public_source("rtsp://admin:hunter2@10.0.0.5/stream1") == "rtsp://10.0.0.5/stream1"
    assert "hunter2" not in str(run_dir_for("rtsp://admin:hunter2@10.0.0.5/stream1"))


def test_account_failure_pauses_the_provider(monkeypatch):
    import time as _time

    from eagleeye import vlm

    provider = vlm.make_provider("hf", api_key="hf_test")
    monkeypatch.setitem(vlm._account_failures, provider._account_key(), (_time.time() + 60, "the account has no inference credit"))
    ok, message = provider.available()
    assert not ok and "no inference credit" in message
    report = provider.describe([], 0.25)
    assert report.error and "paused" in report.error
    monkeypatch.setitem(vlm._account_failures, provider._account_key(), (_time.time() - 1, "expired"))
    assert provider.paused() is None


def test_probe_pauses_on_billing_failure(monkeypatch):
    import httpx
    import openai

    from eagleeye import vlm

    provider = vlm.make_provider("hf", api_key="hf_probe_test")
    key = provider._account_key()
    monkeypatch.delitem(vlm._account_failures, key, raising=False)
    monkeypatch.delitem(vlm._probed, key, raising=False)
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        request = httpx.Request("POST", "https://router.huggingface.co/v1/chat/completions")
        raise openai.APIStatusError("no credit", response=httpx.Response(402, request=request), body=None)

    class Fake:
        def __init__(self, **_):
            self.chat = type("C", (), {"completions": type("X", (), {"create": staticmethod(create)})()})()

    monkeypatch.setattr(openai, "OpenAI", Fake)
    provider.probe()
    provider.probe()  # cached: no second call
    assert len(calls) == 1 and calls[0]["max_tokens"] == 1
    ok, message = provider.available()
    assert not ok and "credit" in message
