"""Suspect search and alert matching over analysed runs.

Suspect search ranks every saved person crop against a witness description
with up to three independent signals, each shown separately in the UI:

* **colours**  - deterministic: colour words tied to upper/lower garments in
  the query ("black tank top", "grey pants") are checked against the dominant
  colour of the crop's upper and lower body.
* **words**    - MiniLM similarity between the query and the vision model's
  description of that person (only when a description exists).
* **visual**   - Marqo-FashionSigLIP similarity from the vector index, for a
  text description or a photo of the person; works with no language model.

The hackathon version compared one hard-coded description against whole-video
summaries with a 0.15 cosine cut-off, which matches almost anything.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np

from .threats import assess

UPPER_GARMENTS = {"shirt", "t-shirt", "tshirt", "top", "tank", "jacket", "hoodie", "sweater", "sweatshirt", "coat", "blouse",
                  "vest", "saree", "sari", "kurta", "dress", "jersey", "uniform", "cardigan", "blazer"}
LOWER_GARMENTS = {"pants", "jeans", "trousers", "shorts", "skirt", "leggings", "joggers", "slacks", "sweatpants", "dress", "saree", "sari"}

# Colour names -> HSV rule. Achromatic colours are decided by value/saturation.
COLOR_WORDS = {"black", "white", "grey", "gray", "red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "navy", "maroon", "beige"}
COLOR_ALIASES = {"gray": "grey", "navy": "blue", "maroon": "red", "beige": "brown"}


def _hsv_name(h: float, s: float, v: float) -> str:
    """OpenCV HSV (h 0-179, s/v 0-255) to a coarse colour name."""
    if v < 50:
        return "black"
    if s < 40:
        return "white" if v > 190 else "grey"
    if v < 90 and s < 120:
        return "grey" if s < 70 else "brown"
    if h < 8 or h >= 170:
        return "pink" if s < 120 and v > 150 else "red"
    if h < 20:
        return "brown" if v < 160 else "orange"
    if h < 33:
        return "yellow"
    if h < 85:
        return "green"
    if h < 130:
        return "blue"
    if h < 150:
        return "purple"
    return "pink"


def dominant_colors(region: np.ndarray, top: int = 2) -> list[tuple[str, float]]:
    """Most common colour names in a region, with their pixel shares."""
    if region.size == 0:
        return []
    small = cv2.resize(region, (24, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    counts: dict[str, int] = {}
    for h, s, v in hsv:
        name = _hsv_name(float(h), float(s), float(v))
        counts[name] = counts.get(name, 0) + 1
    total = sum(counts.values())
    return sorted(((k, c / total) for k, c in counts.items()), key=lambda kv: -kv[1])[:top]


def body_colors(person_crop: np.ndarray) -> dict[str, list[tuple[str, float]]]:
    """Dominant colours of the torso and the legs (skipping head and feet)."""
    h, w = person_crop.shape[:2]
    margin = int(w * 0.2)
    torso = person_crop[int(h * 0.18) : int(h * 0.5), margin : w - margin]
    legs = person_crop[int(h * 0.55) : int(h * 0.9), margin : w - margin]
    return {"upper": dominant_colors(torso), "lower": dominant_colors(legs)}


@dataclass
class ColorQuery:
    upper: set[str] = field(default_factory=set)
    lower: set[str] = field(default_factory=set)

    @property
    def empty(self) -> bool:
        return not self.upper and not self.lower


def parse_colors(text: str) -> ColorQuery:
    """Tie each colour word to the next garment word within four words."""
    words = re.findall(r"[a-z-]+", text.lower())
    query = ColorQuery()
    for i, word in enumerate(words):
        if word not in COLOR_WORDS:
            continue
        colour = COLOR_ALIASES.get(word, word)
        for follower in words[i + 1 : i + 5]:
            if follower in UPPER_GARMENTS:
                query.upper.add(colour)
            if follower in LOWER_GARMENTS:
                query.lower.add(colour)
            if follower in UPPER_GARMENTS or follower in LOWER_GARMENTS:
                break
    return query


def color_score(query: ColorQuery, colors: dict[str, list[tuple[str, float]]]) -> float | None:
    if query.empty:
        return None
    checks = []
    for part, wanted in (("upper", query.upper), ("lower", query.lower)):
        if not wanted:
            continue
        found = dict(colors.get(part, []))
        # A colour counts if it covers a fair share of the region.
        checks.append(max(min(found.get(c, 0.0) / 0.35, 1.0) for c in wanted))
    return float(np.mean(checks)) if checks else None


@lru_cache(maxsize=1)
def _text_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


def text_similarity(query: str, texts: list[str]) -> list[float]:
    """MiniLM cosine between one query and each text."""
    from sentence_transformers import util

    model = _text_model()
    q = model.encode(query, convert_to_tensor=True, normalize_embeddings=True)
    d = model.encode(texts, convert_to_tensor=True, normalize_embeddings=True)
    return util.cos_sim(q, d)[0].tolist()


# FashionSigLIP similarity bands, measured on chainsnatch_trim (3 people,
# 17 crops). Text -> crop: the right person 0.05-0.16, others -0.09-0.08.
# Crop -> crop: same person 0.82-0.95 (p10-p90), different 0.76-0.85.
# Stretched to 0-1 so they blend with the colour and word votes.
TEXT_VISUAL_FLOOR, TEXT_VISUAL_SPAN = 0.0, 0.15
IMAGE_VISUAL_FLOOR, IMAGE_VISUAL_SPAN = 0.75, 0.20


@lru_cache(maxsize=None)
def _crop_colors(path: str) -> dict:
    """Garment colours of a saved crop; crops never change once written."""
    img = cv2.imread(path)
    return body_colors(img) if img is not None else {}


def _stretch(value: float, floor: float, span: float) -> float:
    return float(np.clip((value - floor) / span, 0, 1))


def search_people(query: str, runs: list[dict], index=None, image=None, videos: list[str] | None = None,
                  top_k: int = 12) -> list[dict]:
    """Rank saved person crops against a description and/or a photo.

    Signals (each shown separately): ``visual`` = FashionSigLIP similarity
    from the vector index; ``colors`` = garment colours checked on pixels;
    ``words`` = the vision model's description of that person. Results are
    one card per unique person (falls back to per track).
    """
    by_path = {item["path"]: dict(item, video=run["video"]) for run in runs
               if not videos or run["video"] in videos for item in run.get("gallery", [])}
    if not by_path or (not query.strip() and image is None):
        return []

    visual: dict[str, float] = {}
    if index is not None:
        from .embeddings import person_embedder

        model = person_embedder()
        if image is not None:
            vector, floor, span = model.embed_images([image])[0], IMAGE_VISUAL_FLOOR, IMAGE_VISUAL_SPAN
        else:
            vector, floor, span = model.embed_text([query])[0], TEXT_VISUAL_FLOOR, TEXT_VISUAL_SPAN
        # Score every crop: a crop left out of the visual vote would be ranked
        # on its other votes alone and could outrank a real visual match.
        for hit in index.search("people", vector, limit=max(len(by_path), 1), videos=videos):
            visual[hit["path"]] = _stretch(hit["similarity"], floor, span)

    candidates = list(by_path.values())
    colours = parse_colors(query) if query else ColorQuery()
    described = [c for c in candidates if c.get("description")] if query.strip() else []
    word_scores = text_similarity(query, [c["description"] for c in described]) if described else []
    for c, sim in zip(described, word_scores):
        # MiniLM cosine for related sentences sits around 0.3-0.7.
        c["score_words"] = _stretch(sim, 0.15, 0.55)
    for c in candidates:
        if c["path"] in visual:
            c["score_visual"] = visual[c["path"]]
        if not colours.empty:
            c["colors"] = c.get("colors") or _crop_colors(c["path"])
            c["score_colors"] = color_score(colours, c["colors"])

    weights = {"score_visual": 0.5, "score_colors": 0.3, "score_words": 0.2}
    for c in candidates:
        parts = {k: c[k] for k in weights if c.get(k) is not None}
        total = sum(weights[k] for k in parts)
        c["score"] = round(sum(weights[k] * v for k, v in parts.items()) / total, 3) if total else 0.0
        c["signals_used"] = sorted(k.removeprefix("score_") for k in parts)

    best: dict[tuple, dict] = {}
    for c in candidates:
        key = (c["video"], c.get("person_id") or f"t{c['track_id']}")
        if key not in best or c["score"] > best[key]["score"]:
            best[key] = c
    return sorted(best.values(), key=lambda c: -c["score"])[:top_k]


def search_moments(query: str, index, videos: list[str] | None = None, top_k: int = 12) -> list[dict]:
    """Free-text search over every sampled frame (SigLIP 2 scene embeddings)."""
    from .embeddings import scene_embedder

    if not query.strip():
        return []
    vector = scene_embedder().embed_text([query])[0]
    hits = index.search("scenes", vector, limit=top_k * 4, videos=videos)
    # Neighbouring frames of one moment look alike; keep one per 2 s per video.
    kept: list[dict] = []
    for hit in hits:
        if any(k["video"] == hit["video"] and abs(k["t"] - hit["t"]) < 2.0 for k in kept):
            continue
        kept.append(hit)
        if len(kept) == top_k:
            break
    return kept


def match_alert(alert_text: str, runs: list[dict], top_k: int = 10) -> list[dict]:
    """Rank incidents against a campus alert: shared threat category + wording."""
    incidents = [dict(i, video=run["video"]) for run in runs for i in run.get("incidents", [])]
    if not incidents or not alert_text.strip():
        return []
    alert_threat = assess(alert_text)
    texts = [f"{i.get('summary', '')} {' '.join(i.get('categories', []))} {' '.join(i.get('reasons', []))}" for i in incidents]
    sims = text_similarity(alert_text, texts)
    for incident, sim in zip(incidents, sims):
        shared = sorted(set(alert_threat.categories) & set(incident.get("categories", [])))
        incident["shared_categories"] = shared
        incident["score_words"] = round(float(np.clip((sim - 0.1) / 0.6, 0, 1)), 3)
        incident["match"] = round(0.6 * incident["score_words"] + (0.4 if shared else 0.0), 3)
    return sorted(incidents, key=lambda i: -i["match"])[:top_k]
