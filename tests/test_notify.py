import json

import pytest

from eagleeye.incidents import FrameResult, IncidentBuilder
from eagleeye.notify import (
    DISCLAIMER,
    Dispatcher,
    EmailChannel,
    NtfyChannel,
    WebhookChannel,
    alert_from_incident,
    channels_from_env,
    read_log,
    webhook_style,
)
from eagleeye.packet import evidence_packet


def incident(severity="high", score=72.0, **extra):
    return {"id": 1, "severity": severity, "peak_score": score, "start_t": 3.0, "end_t": 5.5, "peak_t": 4.0,
            "categories": ["assault"], "reasons": ["#1 strikes #2"], "summary": "Two people fight.",
            "basis": ["signals+model"], "evidence_frames": [extra.pop("frame", "missing.jpg")], **extra}


class Recorder:
    def __init__(self, status=200):
        self.calls, self.status = [], status

    def __call__(self, url, body, headers):
        self.calls.append((url, body, headers))
        return self.status, "ok"


def test_alert_carries_disclaimer_and_reasons():
    alert = alert_from_incident({"video": "kidnap1.mp4"}, incident(), camera="Gate 3")
    text = alert.text()
    assert alert.title() == "[HIGH] assault at Gate 3"
    assert "#1 strikes #2" in text and DISCLAIMER in text


@pytest.mark.parametrize("url,style", [
    ("https://hooks.slack.com/services/T/B/x", "slack"),
    ("https://discord.com/api/webhooks/1/abc", "discord"),
    ("https://acme.webhook.office.com/webhookb2/x", "teams"),
    ("https://cad.example.org/hook", "json"),
])
def test_webhook_style_by_host(url, style):
    assert webhook_style(url) == style


def test_webhook_sends_service_shaped_payload():
    post = Recorder()
    channel = WebhookChannel("https://hooks.slack.com/services/T/B/x", transport=post)
    result = channel.send(alert_from_incident({"video": "v.mp4"}, incident()))
    assert result.ok
    body = json.loads(post.calls[0][1])
    assert body["text"].startswith(":warning: *[HIGH]")


def test_webhook_failure_is_reported_not_raised():
    def boom(*_):
        raise ConnectionError("no route")

    result = WebhookChannel("https://x.example/hook", transport=boom).send(alert_from_incident({"video": "v"}, incident()))
    assert not result.ok and "no route" in result.detail


def test_ntfy_never_uploads_image_unless_asked(tmp_path):
    frame = tmp_path / "f.jpg"
    frame.write_bytes(b"jpg")
    post = Recorder()
    NtfyChannel("eagle-demo", transport=post).send(alert_from_incident({"video": "v"}, incident(frame=str(frame))))
    assert len(post.calls) == 1
    body = json.loads(post.calls[0][1])
    assert body["topic"] == "eagle-demo" and body["priority"] == 4
    post_with_image = Recorder()
    NtfyChannel("eagle-demo", attach_image=True, transport=post_with_image).send(
        alert_from_incident({"video": "v"}, incident(frame=str(frame))))
    assert post_with_image.calls[1][0].endswith("/eagle-demo") and post_with_image.calls[1][1] == b"jpg"


def test_email_attaches_evidence(tmp_path):
    frame = tmp_path / "f.jpg"
    frame.write_bytes(b"\xff\xd8jpg")
    sent = []

    class FakeSMTP:
        def __init__(self, *a, **k): ...
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def ehlo(self): ...
        def has_extn(self, name): return True
        def starttls(self): ...
        def login(self, *a): ...
        def send_message(self, msg): sent.append(msg)

    channel = EmailChannel("smtp.example.org", 587, "eye@x.org", ["duty@x.org"], smtp_factory=FakeSMTP)
    assert channel.send(alert_from_incident({"video": "v"}, incident(frame=str(frame)))).ok
    assert [p.get_filename() for p in sent[0].iter_attachments()] == ["f.jpg"]


def test_dispatcher_gates_dedupes_and_logs(tmp_path):
    post = Recorder()
    log = tmp_path / "log.jsonl"
    dispatcher = Dispatcher([WebhookChannel("https://x.example/h", transport=post)], "high", log)
    run = {"video": "v.mp4"}
    assert dispatcher.consider(alert_from_incident(run, incident("elevated", 60))) == []
    assert len(dispatcher.consider(alert_from_incident(run, incident("high", 72)))) == 1
    assert dispatcher.consider(alert_from_incident(run, incident("high", 75))) == []  # same incident, same severity
    assert len(dispatcher.consider(alert_from_incident(run, incident("critical", 90)))) == 1  # escalation goes out
    assert len(dispatcher.send(alert_from_incident(run, incident("elevated", 60)))) == 1  # operator override
    rows = read_log(log)
    assert len(rows) == 3 and rows[0]["manual"] is True and rows[-1]["severity"] == "high"


def test_channels_from_env():
    env = {"EAGLE_EYE_WEBHOOK_URL": "https://discord.com/api/webhooks/1/a", "EAGLE_EYE_NTFY_TOPIC": "t",
           "EAGLE_EYE_SMTP_HOST": "smtp.x", "EAGLE_EYE_EMAIL_TO": "a@x, b@x"}
    names = [c.name for c in channels_from_env(env)]
    assert names == ["webhook (discord)", "ntfy", "email"]
    assert channels_from_env({}) == []


def frame(t, score, flagged=True):
    return FrameResult(frame_index=int(t * 10), t=t, motion=0.1, people=2, detections=[], signal_score=score,
                       signals=[], threat=None, report=None, fused_score=score, corroborated=True,
                       basis="signals+model", flagged=flagged, image_path=f"f{t}.jpg", latency_ms={})


def test_builder_reports_escalation_once():
    builder = IncidentBuilder(gap_s=2.0, threshold=55)
    assert builder.add(frame(1.0, 60), 10) is not None and builder.escalated is None
    builder.add(frame(1.5, 65), 10)
    assert builder.escalated is None  # still elevated
    builder.add(frame(2.0, 74), 10)
    assert builder.escalated is not None and builder.escalated.severity == "high"
    builder.add(frame(2.5, 71), 10)
    assert builder.escalated is None


def test_evidence_packet_embeds_frames_and_hashes(tmp_path):
    img = tmp_path / "f1.jpg"
    img.write_bytes(b"\xff\xd8frame")
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")
    run = {"video": "clip.mp4", "source": str(source), "created": "now", "settings": {"alert_threshold": 55},
           "provider": {"name": "ollama", "model": "qwen3.5:4b"},
           "frames": [{"image_path": str(img), "t": 4.0, "fused_score": 72, "signal_score": 50}]}
    page = evidence_packet(run, incident(frame=str(img)), review={"verdict": "confirmed", "at": "t"},
                           dispatches=[{"at": "t", "channel": "ntfy", "ok": True, "manual": True, "detail": "HTTP 200"}])
    assert "data:image/jpeg;base64," in page
    assert "Source SHA-256" in page
    import hashlib
    assert hashlib.sha256(b"video").hexdigest() in page
    assert DISCLAIMER in page and "operator" in page


def test_dedup_is_per_run_so_new_segments_still_alert():
    post = Recorder()
    dispatcher = Dispatcher([WebhookChannel("https://x.example/h", transport=post)], "high")
    first = alert_from_incident("rtsp://cam/1", incident("high", 72), run_id="seg1")
    second = alert_from_incident("rtsp://cam/1", incident("high", 72), run_id="seg2")
    assert len(dispatcher.consider(first)) == 1
    assert len(dispatcher.consider(second)) == 1


def test_chat_payloads_cannot_mass_ping():
    alert = alert_from_incident({"video": "v"}, incident(summary="@everyone <!channel> run"))
    slack = WebhookChannel("https://hooks.slack.com/services/T/B/x").payload(alert)
    discord = WebhookChannel("https://discord.com/api/webhooks/1/a").payload(alert)
    assert "<!channel>" not in slack["text"] and "&lt;!channel&gt;" in slack["text"]
    assert discord["allowed_mentions"] == {"parse": []}


def test_email_refuses_password_without_tls():
    class PlainSMTP:
        def __init__(self, *a, **k): ...
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def ehlo(self): ...
        def has_extn(self, name): return False
        def login(self, *a): raise AssertionError("must not log in without TLS")
        def send_message(self, msg): raise AssertionError("must not send")

    channel = EmailChannel("relay.local", 25, "a@x", ["b@x"], "user", "secret", smtp_factory=PlainSMTP)
    result = channel.send(alert_from_incident({"video": "v"}, incident()))
    assert not result.ok and "TLS" in result.detail
