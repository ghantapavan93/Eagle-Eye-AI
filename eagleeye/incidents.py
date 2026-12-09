"""Fuse evidence into one score per frame, then group flagged frames into incidents.

The fusion rule, written out so a reviewer can check it by hand:

    words = keyword score of the model's summary + evidence (negation-aware)
    label = severity of the model's structured category x its confidence
    text  = max(words, label)        if both see a threat   (corroborated)
          = 0.6 x whichever one does  otherwise              (uncorroborated)

    fused = max(signals,
                0.55 x signals + 0.45 x text,
                min(0.8 x text, 69) if corroborated)          # "model-only" path

    flagged when fused >= alert_threshold AND the detector sees a person

Why the model-only path exists: on real CCTV the detector often misses a
person lying on the ground, so motion signals alone under-call assaults. The
model may raise an alert from what it sees, but only when its label and its
own wording agree, and never above "elevated" (69). "High" and "critical"
always need deterministic evidence. Each frame records which basis applied.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .threats import TAXONOMY, ThreatAssessment

SIGNAL_WEIGHT = 0.55
TEXT_WEIGHT = 0.45
UNCORROBORATED_FACTOR = 0.6
MODEL_ONLY_FACTOR = 0.8
MODEL_ONLY_CAP = 69.0


@dataclass
class Fusion:
    score: float
    corroborated: bool  # model label and model wording both name a threat
    basis: str  # "signals" | "signals+model" | "model only" | "none"


def fuse(signal_score: float, threat: ThreatAssessment | None, model_category: str | None,
         model_confidence: float = 0.0) -> Fusion:
    words = threat.score if threat else 0.0
    label = TAXONOMY[model_category][0] * model_confidence if model_category in TAXONOMY else 0.0
    corroborated = words > 0 and label > 0
    text = max(words, label) if corroborated else UNCORROBORATED_FACTOR * max(words, label)

    blended = SIGNAL_WEIGHT * signal_score + TEXT_WEIGHT * text
    model_only = min(MODEL_ONLY_FACTOR * text, MODEL_ONLY_CAP) if corroborated else 0.0
    score = round(min(max(signal_score, blended, model_only), 100.0), 1)

    if score == 0:
        basis = "none"
    elif text == 0:
        basis = "signals"
    elif signal_score == 0:
        basis = "model only"
    else:
        basis = "signals+model"
    return Fusion(score, corroborated, basis)


def severity_label(score: float, threshold: float) -> str:
    if score >= 85:
        return "critical"
    if score >= 70:
        return "high"
    if score >= threshold:
        return "elevated"
    return "normal"


@dataclass
class FrameResult:
    frame_index: int
    t: float
    motion: float
    people: int
    detections: list[dict]
    signal_score: float
    signals: list[dict]
    threat: dict | None
    report: dict | None
    fused_score: float
    corroborated: bool
    basis: str  # see Fusion.basis
    flagged: bool
    image_path: str  # annotated evidence frame
    latency_ms: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Incident:
    id: int
    start_t: float
    end_t: float
    peak_t: float
    peak_score: float
    severity: str
    categories: list[str]
    reasons: list[str]
    summary: str
    evidence_frames: list[str]  # annotated frames, peak first
    frame_indices: list[int]
    flag_latency_ms: float  # frame decoded -> incident opened, wall clock
    basis: list[str] = field(default_factory=list)  # what the flags rested on

    @property
    def duration_s(self) -> float:
        return self.end_t - self.start_t

    def to_dict(self) -> dict:
        return {**asdict(self), "duration_s": round(self.duration_s, 2)}


class IncidentBuilder:
    """Opens an incident on the first flagged frame and extends it while flags keep coming."""

    def __init__(self, gap_s: float, threshold: float) -> None:
        self.gap_s = gap_s
        self.threshold = threshold
        self.incidents: list[Incident] = []
        self._open: Incident | None = None
        # Set by every add(): the open incident when this frame raised its
        # severity (e.g. high -> critical), so notifiers can send an update.
        self.escalated: Incident | None = None

    def add(self, frame: FrameResult, flag_latency_ms: float) -> Incident | None:
        """Feed one frame. Returns the incident when one is newly opened."""
        self.escalated = None
        if not frame.flagged:
            return None
        reasons = [s["reason"] for s in frame.signals]
        categories = list((frame.threat or {}).get("categories", {}).keys())
        report = frame.report or {}
        if report.get("threat_category") not in (None, "none") and report["threat_category"] not in categories:
            categories.append(report["threat_category"])

        current = self._open
        if current is not None and frame.t - current.end_t <= self.gap_s:
            current.end_t = frame.t
            current.frame_indices.append(frame.frame_index)
            current.categories = sorted(set(current.categories) | set(categories))
            current.reasons = list(dict.fromkeys(current.reasons + reasons))
            current.basis = sorted(set(current.basis) | {frame.basis})
            if frame.fused_score > current.peak_score:
                severity = severity_label(frame.fused_score, self.threshold)
                if severity != current.severity:
                    self.escalated = current
                current.peak_score = frame.fused_score
                current.peak_t = frame.t
                current.severity = severity
                current.evidence_frames.insert(0, frame.image_path)
                if report.get("summary"):
                    current.summary = report["summary"]
            else:
                current.evidence_frames.append(frame.image_path)
            if not current.summary and report.get("summary"):
                current.summary = report["summary"]
            return None

        incident = Incident(
            id=len(self.incidents) + 1,
            start_t=frame.t,
            end_t=frame.t,
            peak_t=frame.t,
            peak_score=frame.fused_score,
            severity=severity_label(frame.fused_score, self.threshold),
            categories=sorted(set(categories)),
            reasons=reasons,
            summary=report.get("summary", ""),
            evidence_frames=[frame.image_path],
            frame_indices=[frame.frame_index],
            flag_latency_ms=round(flag_latency_ms, 1),
            basis=[frame.basis],
        )
        self.incidents.append(incident)
        self._open = incident
        return incident
