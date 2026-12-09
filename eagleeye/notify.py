"""Responder notifications: turn an incident into an alert and send it.

An alert is a short packet a dispatcher or patrol officer can act on from a
phone lock screen: what (category, severity), where (camera), when (clip time
and wall-clock time), why (the measurable reasons), and one evidence frame.
Every alert says it is AI-flagged and must be verified on the footage.

Channels, all optional and configured by environment variables so secrets
never live in code or in the Streamlit session:

=====================  ===============================================  ==========================
Channel                Variables                                        Notes
=====================  ===============================================  ==========================
Webhook                ``EAGLE_EYE_WEBHOOK_URL``                        Slack, Discord and Teams
                                                                        URLs get their own format;
                                                                        anything else gets JSON.
ntfy (phone push)      ``EAGLE_EYE_NTFY_TOPIC``, ``EAGLE_EYE_NTFY_URL``  No image by default: a
                       (default https://ntfy.sh), ``EAGLE_EYE_NTFY_     topic on the public server
                       TOKEN``                                          is readable by anyone who
                                                                        knows its name.
Email (SMTP)           ``EAGLE_EYE_SMTP_HOST``, ``_PORT`` (587),        Evidence frame attached.
                       ``_USER``, ``_PASSWORD``, ``EAGLE_EYE_EMAIL_
                       FROM``, ``EAGLE_EYE_EMAIL_TO`` (comma list)
=====================  ===============================================  ==========================

``EAGLE_EYE_NOTIFY_MIN_SEVERITY`` (default ``high``) gates automatic sends;
an operator's "Send to responders" click bypasses the gate. Every attempt,
sent or failed, is appended to a JSON-lines audit log.
"""

from __future__ import annotations

import json
import mimetypes
import os
import smtplib
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Callable, Protocol
from urllib.parse import urlparse

SEVERITY_ORDER = ["normal", "elevated", "high", "critical"]
DISCLAIMER = "AI-flagged. Verify on the footage before acting."
NTFY_PRIORITY = {"critical": "urgent", "high": "high", "elevated": "default", "normal": "low"}
SLACK_EMOJI = {"critical": ":rotating_light:", "high": ":warning:", "elevated": ":eyes:", "normal": ":white_check_mark:"}
TIMEOUT_S = 10


# ---------------------------------------------------------------------- packet
@dataclass
class Alert:
    camera: str
    video: str
    incident_id: int
    severity: str
    peak_score: float
    start_t: float
    end_t: float
    peak_t: float
    categories: list[str]
    reasons: list[str]
    summary: str
    basis: list[str]
    evidence_frame: str
    raised_at: str = field(default_factory=lambda: _now())
    link: str = ""
    # Incident ids restart at 1 in every run, so the run is part of the identity.
    run_id: str = ""

    @property
    def key(self) -> str:
        """Identity for de-duplication: one incident of one run at one severity is sent once."""
        return f"{self.run_id}|{self.camera}|{self.video}|{self.incident_id}|{self.severity}"

    @property
    def what(self) -> str:
        return ", ".join(c.replace("_", " ") for c in self.categories) or "unusual activity"

    def title(self) -> str:
        return f"[{self.severity.upper()}] {self.what} at {self.camera}"

    def lines(self) -> list[str]:
        when = f"{_clock(self.start_t)}-{_clock(self.end_t)} in {self.video} (peak {_clock(self.peak_t)}, risk {self.peak_score:.0f}/100)"
        out = [f"When: {when}", f"Raised: {self.raised_at}"]
        if self.reasons:
            out.append("Why: " + "; ".join(self.reasons[:4]))
        if self.summary:
            out.append("Seen: " + _clip(self.summary, 300))
        out.append("Basis: " + (", ".join(self.basis) or "n/a"))
        if self.link:
            out.append("Review: " + self.link)
        out.append(DISCLAIMER)
        return out

    def text(self) -> str:
        return "\n".join([self.title(), *self.lines()])

    def to_dict(self) -> dict:
        return {**asdict(self), "title": self.title(), "disclaimer": DISCLAIMER}


def alert_from_incident(run_or_source: dict | str, incident, camera: str | None = None, link: str = "",
                        run_id: str = "") -> Alert:
    """Build an alert from a saved run (dict) or a live source name plus an Incident.

    ``run_id`` must differ between runs of the same source (the run folder plus
    its start time); for a saved run it defaults to its folder and creation time.
    """
    data = incident if isinstance(incident, dict) else incident.to_dict()
    raised_at = _now()
    if isinstance(run_or_source, dict):
        video = run_or_source.get("video", "")
        default_camera = Path(video).stem or "camera"
        # A saved run's alert was raised when the run was made, not now.
        raised_at = run_or_source.get("created") or raised_at
        run_id = run_id or f"{run_or_source.get('run_dir', '')}@{run_or_source.get('created', '')}"
    else:
        video = Path(str(run_or_source)).name
        default_camera = Path(video).stem or str(run_or_source)
    return Alert(
        camera=camera or os.getenv("EAGLE_EYE_CAMERA_NAME") or default_camera,
        video=video,
        incident_id=int(data["id"]),
        severity=data["severity"],
        peak_score=float(data["peak_score"]),
        start_t=float(data["start_t"]),
        end_t=float(data["end_t"]),
        peak_t=float(data["peak_t"]),
        categories=list(data.get("categories", [])),
        reasons=list(data.get("reasons", [])),
        summary=data.get("summary", ""),
        basis=list(data.get("basis", [])),
        evidence_frame=(data.get("evidence_frames") or [""])[0],
        link=link or os.getenv("EAGLE_EYE_PUBLIC_URL", ""),
        raised_at=raised_at,
        run_id=run_id,
    )


def _now() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S UTC%z")


def _clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


# --------------------------------------------------------------------- results
@dataclass
class DispatchResult:
    channel: str
    ok: bool
    detail: str
    alert_key: str
    at: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
    manual: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


# A transport posts bytes and returns (status code, response text). Injected so
# tests and dry runs never touch the network.
Transport = Callable[[str, bytes, dict], tuple[int, str]]


def http_post(url: str, body: bytes, headers: dict) -> tuple[int, str]:
    import requests

    response = requests.post(url, data=body, headers=headers, timeout=TIMEOUT_S)
    return response.status_code, response.text[:300]


class Channel(Protocol):
    name: str

    def describe(self) -> str: ...

    def payload(self, alert: Alert) -> dict: ...

    def send(self, alert: Alert) -> DispatchResult: ...


# -------------------------------------------------------------------- webhooks
class WebhookChannel:
    """One URL. Slack, Discord and Microsoft Teams get the shape they render;
    any other URL receives the full alert as JSON (for CAD systems, n8n, Zapier)."""

    def __init__(self, url: str, transport: Transport = http_post) -> None:
        self.url = url
        self.style = webhook_style(url)
        self.name = f"webhook ({self.style})"
        self._post = transport

    def describe(self) -> str:
        return f"{self.style} webhook at {urlparse(self.url).netloc or 'unknown host'}"

    def payload(self, alert: Alert) -> dict:
        # Alert text includes model output, so it must not be able to ping a
        # whole channel (@everyone, <!channel>) or inject markup.
        if self.style == "slack":
            emoji = SLACK_EMOJI.get(alert.severity, "")
            return {"text": _slack_escape(f"{emoji} *{alert.title()}*\n" + "\n".join(alert.lines()))}
        if self.style == "discord":
            return {"content": _clip(f"**{alert.title()}**\n" + "\n".join(alert.lines()), 1900),
                    "allowed_mentions": {"parse": []}}
        if self.style == "teams":
            return {"type": "message", "attachments": [{
                "contentType": "application/vnd.microsoft.card.adaptive",
                "content": {"type": "AdaptiveCard", "version": "1.4", "$schema": "http://adaptivecards.io/schemas/adaptive-card.json",
                            "body": [{"type": "TextBlock", "text": alert.title(), "weight": "Bolder", "wrap": True},
                                     *({"type": "TextBlock", "text": line, "wrap": True} for line in alert.lines())]},
            }]}
        return {"event": "eagle_eye.incident", **alert.to_dict()}

    def send(self, alert: Alert) -> DispatchResult:
        try:
            status, text = self._post(self.url, json.dumps(self.payload(alert)).encode(), {"Content-Type": "application/json"})
        except Exception as exc:  # network errors must not stop the pipeline
            return DispatchResult(self.name, False, f"{type(exc).__name__}: {exc}", alert.key)
        return DispatchResult(self.name, 200 <= status < 300, f"HTTP {status} {text[:120]}".strip(), alert.key)


def _slack_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def webhook_style(url: str) -> str:
    host = urlparse(url).netloc.lower()
    if host.endswith("hooks.slack.com"):
        return "slack"
    if host.endswith(("discord.com", "discordapp.com")) and "/api/webhooks/" in url:
        return "discord"
    if host.endswith(("webhook.office.com", "logic.azure.com")) or "powerautomate" in host:
        return "teams"
    return "json"


# ------------------------------------------------------------------------ ntfy
class NtfyChannel:
    """Phone push through ntfy (https://ntfy.sh or a self-hosted server).

    The free public server needs no account, which makes it ideal for a demo
    and wrong for real footage: anyone who guesses the topic can read it. So
    the evidence image is only attached when ``attach_image`` is set, which
    should only be done on a self-hosted or access-controlled server.
    """

    def __init__(self, topic: str, server: str = "https://ntfy.sh", token: str | None = None,
                 attach_image: bool = False, transport: Transport = http_post) -> None:
        self.topic = topic
        self.server = server.rstrip("/")
        self.token = token
        self.attach_image = attach_image
        self.name = "ntfy"
        self._post = transport

    def describe(self) -> str:
        return f"ntfy topic '{self.topic}' on {urlparse(self.server).netloc}" + (" (with image)" if self.attach_image else "")

    def payload(self, alert: Alert) -> dict:
        body = {"topic": self.topic, "title": alert.title(), "message": "\n".join(alert.lines()),
                "priority": {"urgent": 5, "high": 4, "default": 3, "low": 2}[NTFY_PRIORITY.get(alert.severity, "default")],
                "tags": ["rotating_light" if alert.severity == "critical" else "warning", *alert.categories[:3]]}
        if alert.link:
            body["click"] = alert.link
        return body

    def send(self, alert: Alert) -> DispatchResult:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        try:
            status, text = self._post(self.server, json.dumps(self.payload(alert)).encode(), headers)
            if 200 <= status < 300 and self.attach_image and Path(alert.evidence_frame).exists():
                # HTTP headers must be Latin-1; the title is already in the text push.
                title = ("Evidence: " + alert.title()).encode("ascii", "replace").decode()
                image_headers = {**headers, "Content-Type": "image/jpeg", "Filename": Path(alert.evidence_frame).name,
                                 "Title": title}
                status, text = self._post(f"{self.server}/{self.topic}", Path(alert.evidence_frame).read_bytes(), image_headers)
        except Exception as exc:
            return DispatchResult(self.name, False, f"{type(exc).__name__}: {exc}", alert.key)
        return DispatchResult(self.name, 200 <= status < 300, f"HTTP {status}", alert.key)


# ----------------------------------------------------------------------- email
class EmailChannel:
    def __init__(self, host: str, port: int, sender: str, recipients: list[str], user: str | None = None,
                 password: str | None = None, smtp_factory: Callable[..., smtplib.SMTP] | None = None) -> None:
        self.host, self.port = host, port
        self.sender, self.recipients = sender, recipients
        self.user, self.password = user, password
        self.name = "email"
        # Port 465 is TLS from the first byte; every other port upgrades with STARTTLS.
        self._smtp = smtp_factory or (smtplib.SMTP_SSL if port == 465 else smtplib.SMTP)

    def describe(self) -> str:
        return f"email via {self.host}:{self.port} to {len(self.recipients)} recipient(s)"

    def payload(self, alert: Alert) -> dict:
        return {"subject": alert.title(), "to": self.recipients, "body": alert.text(),
                "attachment": Path(alert.evidence_frame).name if alert.evidence_frame else None}

    def message(self, alert: Alert) -> EmailMessage:
        msg = EmailMessage()
        msg["Subject"] = alert.title()
        msg["From"] = self.sender
        msg["To"] = ", ".join(self.recipients)
        msg.set_content(alert.text())
        frame = Path(alert.evidence_frame) if alert.evidence_frame else None
        if frame and frame.exists():
            kind = (mimetypes.guess_type(frame.name)[0] or "image/jpeg").split("/")
            msg.add_attachment(frame.read_bytes(), maintype=kind[0], subtype=kind[1], filename=frame.name)
        return msg

    def send(self, alert: Alert) -> DispatchResult:
        try:
            with self._smtp(self.host, self.port, timeout=TIMEOUT_S) as smtp:
                encrypted = self.port == 465
                if not encrypted:
                    smtp.ehlo()
                    if smtp.has_extn("starttls"):
                        smtp.starttls()
                        encrypted = True
                if self.user and self.password:
                    if not encrypted:  # never send a password in clear text
                        return DispatchResult(self.name, False, "server offers no TLS; refusing to log in", alert.key)
                    smtp.login(self.user, self.password)
                smtp.send_message(self.message(alert))
        except Exception as exc:
            return DispatchResult(self.name, False, f"{type(exc).__name__}: {exc}", alert.key)
        return DispatchResult(self.name, True, f"sent to {len(self.recipients)}", alert.key)


# ------------------------------------------------------------------ dispatcher
class Dispatcher:
    """Decides whether an alert goes out, sends it on every channel, logs it.

    Automatic sends need ``severity >= min_severity`` and are de-duplicated: an
    incident that escalates from high to critical is sent again, an incident
    that stays high is not. Manual sends (an operator's click) skip both checks.
    """

    def __init__(self, channels: list[Channel], min_severity: str = "high", log_path: Path | None = None) -> None:
        if min_severity not in SEVERITY_ORDER:
            raise ValueError(f"min_severity must be one of {SEVERITY_ORDER}")
        self.channels = channels
        self.min_severity = min_severity
        self.log_path = log_path
        self._sent: set[str] = set()

    @property
    def enabled(self) -> bool:
        return bool(self.channels)

    def qualifies(self, alert: Alert) -> bool:
        return SEVERITY_ORDER.index(alert.severity) >= SEVERITY_ORDER.index(self.min_severity)

    def consider(self, alert: Alert) -> list[DispatchResult]:
        """Automatic path: called for every opened or escalated incident."""
        if not self.channels or not self.qualifies(alert) or alert.key in self._sent:
            return []
        return self._send(alert, manual=False)

    def send(self, alert: Alert) -> list[DispatchResult]:
        """Manual path: an operator chose to notify responders."""
        return self._send(alert, manual=True)

    def _send(self, alert: Alert, manual: bool) -> list[DispatchResult]:
        self._sent.add(alert.key)
        results = []
        for channel in self.channels:
            result = channel.send(alert)
            result.manual = manual
            results.append(result)
        self._log(alert, results)
        return results

    def _log(self, alert: Alert, results: list[DispatchResult]) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            for result in results:
                handle.write(json.dumps({**result.to_dict(), "title": alert.title(), "severity": alert.severity,
                                         "camera": alert.camera, "video": alert.video, "incident": alert.incident_id}) + "\n")


def read_log(path: Path, limit: int = 200) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines()[-limit:]:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return list(reversed(rows))


def channels_from_env(env: dict | None = None) -> list[Channel]:
    env = os.environ if env is None else env
    channels: list[Channel] = []
    if env.get("EAGLE_EYE_WEBHOOK_URL"):
        channels.append(WebhookChannel(env["EAGLE_EYE_WEBHOOK_URL"]))
    if env.get("EAGLE_EYE_NTFY_TOPIC"):
        channels.append(NtfyChannel(env["EAGLE_EYE_NTFY_TOPIC"], env.get("EAGLE_EYE_NTFY_URL", "https://ntfy.sh"),
                                    env.get("EAGLE_EYE_NTFY_TOKEN") or None,
                                    attach_image=env.get("EAGLE_EYE_NTFY_ATTACH_IMAGE", "").lower() in {"1", "true", "yes"}))
    if env.get("EAGLE_EYE_SMTP_HOST") and env.get("EAGLE_EYE_EMAIL_TO"):
        channels.append(EmailChannel(
            env["EAGLE_EYE_SMTP_HOST"], int(env.get("EAGLE_EYE_SMTP_PORT", "587")),
            env.get("EAGLE_EYE_EMAIL_FROM") or env.get("EAGLE_EYE_SMTP_USER") or "eagle-eye@localhost",
            [a.strip() for a in env["EAGLE_EYE_EMAIL_TO"].split(",") if a.strip()],
            env.get("EAGLE_EYE_SMTP_USER") or None, env.get("EAGLE_EYE_SMTP_PASSWORD") or None,
        ))
    return channels


def dispatcher_from_env(log_path: Path | None = None, env: dict | None = None) -> Dispatcher:
    env = os.environ if env is None else env
    return Dispatcher(channels_from_env(env), env.get("EAGLE_EYE_NOTIFY_MIN_SEVERITY", "high"), log_path)
