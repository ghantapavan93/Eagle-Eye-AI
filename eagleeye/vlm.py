"""Vision-language model providers that describe a short run of frames.

The model's job is to *explain*, not to decide: it returns a structured scene
report, and the keyword engine plus deterministic signals decide severity.

Providers:
* ``ollama`` - local and free (default ``qwen3.5:4b``, which has vision).
* ``openai`` - ``gpt-4o-mini`` as in the hackathon build; needs OPENAI_API_KEY.
* ``hf``     - open vision models served by Hugging Face Inference Providers
  through their OpenAI-compatible router (default ``Qwen/Qwen3.5-9B``, the family of the local default);
  needs HF_TOKEN. For hosted demos with no GPU. Frames leave the machine.
* ``none``   - detector-only mode; no summaries.

Reports are cached on disk by image content, so re-running a video or the
evaluation costs nothing extra.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import CACHE_DIR
from .threats import TAXONOMY

CATEGORIES = [*TAXONOMY.keys(), "none"]

PROMPT = """You review CCTV for campus first responders. The images are consecutive \
frames from one camera, oldest first, about {spacing:.1f}s apart. Boxes labelled #N are \
tracked people; the same #N is the same person in every frame.

Report only what is visible. Do not guess identity, race, ethnicity or exact age \
(say adult or child). Describe each tracked person by clothing colours, garments, \
hair and carried items, so a responder could recognise them.

Use the motion across frames: someone grabbing, pushing, falling, running off or \
being pulled is a change between frames. If nothing harmful is happening, set \
threat_category to "none" - ordinary walking, talking or standing is "none".
{context}
Return JSON only."""

SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "description": "At most 60 words: who is present and what happens across the frames."},
        "people": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "track_id": {"type": ["integer", "null"]},
                    "description": {"type": "string"},
                    "action": {"type": "string"},
                },
                "required": ["track_id", "description", "action"],
                "additionalProperties": False,
            },
        },
        "threat_category": {"type": "string", "enum": CATEGORIES},
        "confidence": {"type": "number", "description": "0 to 1"},
        "evidence": {"type": "string", "description": "The visible detail that supports threat_category."},
    },
    "required": ["summary", "people", "threat_category", "confidence", "evidence"],
    "additionalProperties": False,
}


@dataclass
class SceneReport:
    summary: str = ""
    people: list[dict] = field(default_factory=list)
    threat_category: str = "none"
    confidence: float = 0.0
    evidence: str = ""
    model: str = ""
    latency_ms: float = 0.0
    cached: bool = False
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def ok(self) -> bool:
        return self.error is None


def _encode(image: np.ndarray, max_width: int = 640) -> bytes:
    h, w = image.shape[:2]
    if w > max_width:
        image = cv2.resize(image, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()


def _parse(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start : end + 1])


def _coerce(data: dict) -> SceneReport:
    category = str(data.get("threat_category", "none")).strip().lower()
    if category not in CATEGORIES:
        category = "none"
    try:
        confidence = min(max(float(data.get("confidence", 0.0)), 0.0), 1.0)
    except (TypeError, ValueError):
        confidence = 0.0
    people = [p for p in data.get("people", []) if isinstance(p, dict)]
    return SceneReport(
        summary=str(data.get("summary", "")).strip(),
        people=people,
        threat_category=category,
        confidence=confidence,
        evidence=str(data.get("evidence", "")).strip(),
    )


class Provider:
    name = "none"

    def __init__(self, model: str = "") -> None:
        self.model = model

    @property
    def enabled(self) -> bool:
        return False

    def available(self) -> tuple[bool, str]:
        return False, "Detector-only mode: no scene summaries"

    def describe(self, frames: list[np.ndarray], spacing_s: float, context: str = "") -> SceneReport:
        return SceneReport(error="No vision model configured")

    # -------------------------------------------------------------- caching
    def _cached(self, images: list[bytes], prompt: str, call) -> SceneReport:
        digest = hashlib.sha1()
        for part in (self.name, self.model, prompt, *images):
            digest.update(part if isinstance(part, bytes) else part.encode())
        path = Path(CACHE_DIR) / "vlm" / f"{digest.hexdigest()}.json"
        if path.exists():
            report = SceneReport(**json.loads(path.read_text(encoding="utf-8")))
            report.cached = True
            return report
        started = time.perf_counter()
        try:
            report = _coerce(_parse(call()))
        except Exception as exc:  # network, parse or model errors surface in the UI
            return SceneReport(model=self.model, error=f"{type(exc).__name__}: {exc}", latency_ms=(time.perf_counter() - started) * 1000)
        report.model = self.model
        report.latency_ms = round((time.perf_counter() - started) * 1000, 1)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report.to_dict()), encoding="utf-8")
        return report


class OllamaProvider(Provider):
    name = "ollama"

    def __init__(self, model: str = "qwen3.5:4b", host: str | None = None, timeout_s: float = 120.0) -> None:
        super().__init__(model)
        self.host = (host or os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.timeout_s = timeout_s

    @property
    def enabled(self) -> bool:
        return True

    def available(self) -> tuple[bool, str]:
        import requests

        try:
            tags = requests.get(f"{self.host}/api/tags", timeout=3).json()
        except Exception as exc:
            return False, f"Ollama not reachable at {self.host} ({type(exc).__name__})"
        names = {m.get("name") for m in tags.get("models", [])}
        if self.model not in names and f"{self.model}:latest" not in names:
            return False, f"Model {self.model} not pulled. Run: ollama pull {self.model}"
        return True, "ready"

    def describe(self, frames: list[np.ndarray], spacing_s: float, context: str = "") -> SceneReport:
        import requests

        images = [_encode(f) for f in frames]
        prompt = PROMPT.format(spacing=spacing_s, context=context)

        def call() -> str:
            response = requests.post(
                f"{self.host}/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    "think": False,
                    "format": SCHEMA,
                    # Ollama defaults to a 4k context; three frames plus the schema can
                    # exceed it for some vision models (qwen3-vl), which truncates the JSON.
                    "options": {"temperature": 0, "num_ctx": 8192},
                    "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(i).decode() for i in images]}],
                },
                timeout=self.timeout_s,
            )
            response.raise_for_status()
            return response.json()["message"]["content"]

        return self._cached(images, prompt, call)


# Account-level failures (no credit, bad or revoked key) will not fix
# themselves within a run, so the provider stops calling for a while instead
# of failing every frame for every visitor. Keyed by endpoint and key.
ACCOUNT_FAILURE_CODES = {401, 402, 403}
ACCOUNT_FAILURE_PAUSE_S = 600
_account_failures: dict[tuple[str, str], tuple[float, str]] = {}
_probed: dict[tuple[str, str], float] = {}  # last probe time per endpoint and key
_ACCOUNT_FAILURE_TEXT = {401: "the API key was rejected", 402: "the account has no inference credit",
                         403: "the API key may not call this model"}


class OpenAIProvider(Provider):
    name = "openai"
    key_env = "OPENAI_API_KEY"
    base_url: str | None = None
    # OpenAI enforces the JSON schema; other OpenAI-compatible servers vary, so
    # they get the schema in the prompt only and _parse finds the JSON object.
    strict_schema = True
    image_detail = "low"

    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None) -> None:
        super().__init__(model)
        self.api_key = api_key or os.getenv(self.key_env)

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def _account_key(self) -> tuple[str, str]:
        return (self.base_url or "openai", hashlib.sha1((self.api_key or "").encode()).hexdigest())

    def paused(self) -> str | None:
        """Why calls are paused after an account-level failure, or None."""
        failure = _account_failures.get(self._account_key())
        if failure and time.time() < failure[0]:
            return failure[1]
        return None

    def probe(self) -> None:
        """One one-token call, at most every ten minutes per key, to learn early
        whether the account can call the model at all. A billing or key failure
        pauses the provider like a failed frame would; anything else is left for
        the real calls to report."""
        key = self._account_key()
        if self.paused() or time.time() - _probed.get(key, 0) < ACCOUNT_FAILURE_PAUSE_S:
            return
        _probed[key] = time.time()
        try:
            from openai import APIStatusError, OpenAI

            client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=15, max_retries=0)
            client.chat.completions.create(model=self.model, max_tokens=1,
                                           messages=[{"role": "user", "content": "ok"}])
        except APIStatusError as exc:
            if exc.status_code in ACCOUNT_FAILURE_CODES:
                _account_failures[key] = (time.time() + ACCOUNT_FAILURE_PAUSE_S, _ACCOUNT_FAILURE_TEXT[exc.status_code])
        except Exception:  # network trouble or a missing package: the real calls will say so
            pass

    def available(self) -> tuple[bool, str]:
        if not self.api_key:
            return False, f"Set {self.key_env} or paste a key in the sidebar"
        reason = self.paused()
        if reason:
            return False, f"Vision model paused: {reason}"
        try:
            import openai  # noqa: F401  (the client for every OpenAI-compatible server)
        except ImportError:
            return False, "The openai package is not installed: pip install openai"
        return True, "ready"

    def request(self, prompt: str, images: list[bytes]) -> dict:
        """The chat-completions request body (separate so it can be tested offline)."""
        if not self.strict_schema:
            prompt += "\nThe JSON object must match this JSON Schema:\n" + json.dumps(SCHEMA)
        content = [{"type": "text", "text": prompt}] + [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(i).decode(), "detail": self.image_detail}}
            for i in images
        ]
        body = {"model": self.model, "temperature": 0, "messages": [{"role": "user", "content": content}]}
        if self.strict_schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "scene_report", "schema": SCHEMA, "strict": True}}
        else:
            body["max_tokens"] = 900
        return body

    def describe(self, frames: list[np.ndarray], spacing_s: float, context: str = "") -> SceneReport:
        reason = self.paused()
        if reason:
            return SceneReport(model=self.model, error=f"Vision model paused: {reason}")
        images = [_encode(f) for f in frames]
        prompt = PROMPT.format(spacing=spacing_s, context=context)

        def call() -> str:
            # Imported and built inside the call so a missing package or bad
            # configuration becomes an error report, not a crashed run.
            from openai import APIStatusError, OpenAI

            client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=90)
            try:
                response = client.chat.completions.create(**self.request(prompt, images))
            except APIStatusError as exc:
                if exc.status_code in ACCOUNT_FAILURE_CODES:
                    _account_failures[self._account_key()] = (
                        time.time() + ACCOUNT_FAILURE_PAUSE_S, _ACCOUNT_FAILURE_TEXT[exc.status_code])
                raise
            return response.choices[0].message.content or "{}"

        return self._cached(images, prompt, call)


class HuggingFaceProvider(OpenAIProvider):
    """Open models through Hugging Face Inference Providers (pay-per-use, free monthly credit)."""

    name = "hf"
    key_env = "HF_TOKEN"
    base_url = os.getenv("EAGLE_EYE_HF_BASE_URL", "https://router.huggingface.co/v1")
    strict_schema = False
    image_detail = "auto"


def make_provider(name: str, model: str = "", api_key: str | None = None) -> Provider:
    if name == "ollama":
        return OllamaProvider(model or "qwen3.5:4b")
    if name == "openai":
        return OpenAIProvider(model or "gpt-4o-mini", api_key=api_key)
    if name == "hf":
        return HuggingFaceProvider(model or "Qwen/Qwen3.5-9B", api_key=api_key)
    return Provider()
