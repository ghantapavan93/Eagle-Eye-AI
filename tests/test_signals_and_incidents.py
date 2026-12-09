"""Deterministic signals, fusion and incident grouping."""

from eagleeye.detection import Detection
from eagleeye.incidents import FrameResult, IncidentBuilder, fuse
from eagleeye.search import ColorQuery, color_score, parse_colors
from eagleeye.signals import SignalEngine, _combine, Signal
from eagleeye.threats import assess


def person(track_id, x, y, w=40, h=100):
    return Detection(track_id, "person", 0.9, (x, y, x + w, y + h))


def test_running_person_is_flagged_and_walking_is_not():
    engine = SignalEngine()
    # 100 px tall person; walking ~0.5 body-lengths/s, running ~3 bl/s.
    for i in range(5):
        _, walk = engine.update(i * 0.25, [person(1, 100 + i * 12, 100)], 0.05)
    assert not any(s.name == "running" for s in walk)

    engine = SignalEngine()
    for i in range(5):
        _, run = engine.update(i * 0.25, [person(1, 100 + i * 80, 100)], 0.05)
    assert any(s.name == "running" for s in run)


def test_person_down_requires_having_been_upright():
    engine = SignalEngine()
    _, s = engine.update(0.0, [Detection(1, "person", 0.9, (0, 0, 120, 60))], 0.0)
    assert not any(x.name == "person_down" for x in s)  # always wide: sitting / artefact

    engine = SignalEngine()
    engine.update(0.0, [person(2, 0, 0)], 0.0)
    _, s = engine.update(0.5, [Detection(2, "person", 0.9, (0, 60, 120, 120))], 0.0)
    assert any(x.name == "person_down" for x in s)


def test_person_down_survives_a_tracker_id_switch():
    engine = SignalEngine()
    engine.update(0.0, [person(1, 100, 100, w=60, h=160)], 0.0)
    # Same place, new id, now horizontal.
    _, s = engine.update(1.0, [Detection(8, "person", 0.9, (60, 190, 230, 270))], 0.0)
    assert any(x.name == "person_down" for x in s)
    # Control: a horizontal box far from any recent upright person.
    engine = SignalEngine()
    engine.update(0.0, [person(1, 100, 100, w=60, h=160)], 0.0)
    _, s = engine.update(1.0, [Detection(8, "person", 0.9, (600, 190, 770, 270))], 0.0)
    assert not any(x.name == "person_down" for x in s)
    # Control: the memory expires.
    engine = SignalEngine()
    engine.update(0.0, [person(1, 100, 100, w=60, h=160)], 0.0)
    _, s = engine.update(5.0, [Detection(8, "person", 0.9, (60, 190, 230, 270))], 0.0)
    assert not any(x.name == "person_down" for x in s)


def test_contact_is_ignored_in_crowds():
    engine = SignalEngine()
    pair = [person(1, 100, 100), person(2, 120, 100)]
    _, small = engine.update(0.0, pair, 0.1)
    assert any(s.name == "contact_with_motion" for s in small)

    engine = SignalEngine()
    crowd = pair + [person(i, 300 + i * 60, 100) for i in range(3, 12)]
    _, big = engine.update(0.0, crowd, 0.1)
    assert not any(s.name == "contact_with_motion" for s in big)


def test_combined_score_counts_each_signal_type_once_and_stays_below_100():
    many = [Signal("running", 18, "x")] * 10
    assert _combine(many) == 18.0
    everything = [Signal(n, w, "x") for n, w in [("a", 45), ("b", 30), ("c", 25), ("d", 18)]]
    assert 45 < _combine(everything) < 100


def test_fusion_signals_set_the_floor_and_model_raises():
    assert fuse(70.0, None, None).score == 70.0
    both = fuse(30.0, assess("A man punches a woman."), "assault", 0.9)
    assert both.corroborated and both.score > 30 and both.basis == "signals+model"


def test_model_only_alerts_are_capped_below_high():
    strongest = fuse(0.0, assess("A man fires a gun and stabs a victim."), "weapon", 1.0)
    assert strongest.basis == "model only" and 55 <= strongest.score <= 69


def test_uncorroborated_model_cannot_alert_alone():
    label_only = fuse(0.0, assess("Two people stand near a car."), "assault", 0.95)
    words_only = fuse(0.0, assess("A man grabs a bag."), "none", 0.9)
    assert not label_only.corroborated and label_only.score < 55
    assert not words_only.corroborated and words_only.score < 55


def test_negated_words_add_nothing():
    assert fuse(30.0, assess("No fight is happening."), "none", 0.9).score == 30.0


def frame(t, flagged, score=70.0):
    return FrameResult(int(t * 30), t, 0.1, 2, [], score, [], None, {"summary": f"s{t}", "threat_category": "none"},
                       score, False, "signals", flagged, f"f{t}.jpg")


def test_incidents_merge_within_gap_and_split_after():
    builder = IncidentBuilder(gap_s=2.0, threshold=55)
    opened = [builder.add(frame(t, True), 100) for t in (1.0, 1.5, 3.0)]
    assert opened[0] is not None and opened[1] is None and opened[2] is None
    assert builder.add(frame(6.0, True), 100) is not None
    assert builder.add(frame(6.5, False), 100) is None
    assert len(builder.incidents) == 2
    assert builder.incidents[0].end_t == 3.0


def test_incident_evidence_starts_with_peak_frame():
    builder = IncidentBuilder(gap_s=2.0, threshold=55)
    builder.add(frame(1.0, True, 60), 1)
    builder.add(frame(1.5, True, 90), 1)
    builder.add(frame(2.0, True, 70), 1)
    incident = builder.incidents[0]
    assert incident.evidence_frames[0] == "f1.5.jpg"
    assert incident.severity == "critical" and incident.peak_t == 1.5


def test_colour_query_parsing_and_scoring():
    q = parse_colors("A woman in a black tank top and grey pants, white shoes")
    assert q.upper == {"black"} and q.lower == {"grey"}
    good = {"upper": [("black", 0.6)], "lower": [("grey", 0.5)]}
    bad = {"upper": [("red", 0.7)], "lower": [("blue", 0.6)]}
    assert color_score(q, good) > 0.9 > 0.1 > color_score(q, bad)
    assert color_score(ColorQuery(), good) is None


def test_without_model_drops_model_only_alerts():
    from eagleeye.evaluate import without_model

    def frame(i, signal, fused, report):
        return {"frame_index": i, "t": i * 0.25, "motion": 0.1, "people": 2, "detections": [], "signal_score": signal,
                "signals": [], "threat": {"categories": {"assault": 80.0}} if report else None,
                "report": {"threat_category": "assault"} if report else None, "fused_score": fused,
                "corroborated": report, "basis": "model only" if report else "signals", "flagged": fused >= 55,
                "image_path": f"f{i}.jpg", "latency_ms": {"detect": 20.0, "describe": 900.0 if report else 0.0, "frame_to_decision": 1000.0}}

    run = {"settings": {"incident_gap_s": 2.0, "alert_threshold": 55}, "stats": {"vlm_calls": 1, "incidents": 1},
           "frames": [frame(0, 10.0, 60.0, True), frame(1, 70.0, 70.0, False)], "incidents": [{}]}
    replay = without_model(run)
    assert replay["stats"]["vlm_calls"] == 0
    assert len(replay["incidents"]) == 1 and replay["incidents"][0]["start_t"] == 0.25


def test_heldout_set_labels_from_folders(tmp_path):
    from eagleeye.evaluate import heldout_set

    for folder, name in (("fight", "fi001.mp4"), ("noFight", "nofi001.mp4"), ("noFight", "notes.txt")):
        (tmp_path / folder).mkdir(exist_ok=True)
        (tmp_path / folder / name).write_bytes(b"")
    labels, paths = heldout_set(tmp_path)
    assert labels == {"fi001": {"incident": True, "accept": ["assault", "weapon"]},
                      "nofi001": {"incident": False, "accept": []}}
    assert paths["fi001"].name == "fi001.mp4"
