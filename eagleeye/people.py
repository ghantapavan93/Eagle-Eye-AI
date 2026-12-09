"""Unique people per video: merge tracker ids that belong to one person.

Trackers split one person into several ids (occlusion, a fall, leaving and
re-entering). Lookout de-duplicated with "IoU > 0.3 or colour histogram > 0.9
against anyone seen before", which also merges two different people who stand
in the same spot or wear similar colours.

Here two tracks merge only when:
1. their mean re-ID embeddings (OSNet, trained to tell people apart) are
   close - FashionSigLIP was tried first and could not separate people in
   similar clothes on this footage, and
2. they were never visible in the same frame - one person cannot be in two
   boxes at once. This constraint is what keeps look-alikes apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# OSNet cosine, calibrated on the 10 sample clips (docs/OPEN_MODELS.md).
# Pairs: halves of one track (n=90, same person) vs tracks seen side by side
# (n=2191, different people). At 0.82: 68% of same pairs merge, 15% of
# different pairs would. Errs toward splitting one person into two cards,
# the safer mistake for an investigator. Pose changes (bending over a
# victim) defeat every appearance model tried, so treat counts as estimates.
SAME_PERSON_SIMILARITY = 0.82


@dataclass
class Person:
    id: int
    track_ids: list[int]
    first_t: float
    last_t: float
    frames: set[int] = field(default_factory=set)
    centroid: np.ndarray | None = None
    best_crop: str = ""
    best_area: float = 0.0
    crops: int = 0

    def to_dict(self) -> dict:
        return {"id": self.id, "track_ids": self.track_ids, "first_t": self.first_t, "last_t": self.last_t,
                "best_crop": self.best_crop, "crops": self.crops}


def group_people(gallery: list[dict], vectors: np.ndarray, frames_by_track: dict[int, set[int]],
                 threshold: float = SAME_PERSON_SIMILARITY) -> tuple[list[Person], dict[int, int]]:
    """Return unique people and a track_id -> person_id map.

    ``gallery`` items need track_id, t, path and (optionally) area; ``vectors``
    is aligned with ``gallery``; ``frames_by_track`` lists every frame index in
    which each track was detected (not only frames that produced a crop).
    """
    tracks: dict[int, list[int]] = {}
    for i, item in enumerate(gallery):
        tracks.setdefault(item["track_id"], []).append(i)

    summaries = []
    for track_id, idx in tracks.items():
        mean = vectors[idx].mean(axis=0)
        mean /= max(np.linalg.norm(mean), 1e-8)
        times = [gallery[i]["t"] for i in idx]
        best = max(idx, key=lambda i: gallery[i].get("area", 0.0))
        summaries.append((min(times), track_id, idx, mean, best))
    summaries.sort()

    people: list[Person] = []
    mapping: dict[int, int] = {}
    for first_t, track_id, idx, mean, best in summaries:
        frames = frames_by_track.get(track_id, set())
        match, best_sim = None, threshold
        for person in people:
            if person.frames & frames:
                continue  # seen together: different people
            sim = float(mean @ person.centroid)
            if sim >= best_sim:
                match, best_sim = person, sim
        if match is None:
            match = Person(id=len(people) + 1, track_ids=[], first_t=first_t, last_t=first_t)
            people.append(match)
        n = match.crops
        centroid = mean if match.centroid is None else (match.centroid * n + mean * len(idx)) / (n + len(idx))
        match.centroid = centroid / max(np.linalg.norm(centroid), 1e-8)
        match.track_ids.append(track_id)
        match.frames |= frames
        match.crops += len(idx)
        match.first_t = min(match.first_t, first_t)
        match.last_t = max(match.last_t, max(gallery[i]["t"] for i in idx))
        area = gallery[best].get("area", 0.0)
        if area >= match.best_area:
            match.best_area, match.best_crop = area, gallery[best]["path"]
        mapping[track_id] = match.id
    return people, mapping


def regroup_run(run_dir, threshold: float = SAME_PERSON_SIMILARITY) -> dict:
    """Recompute unique people for a saved run from its crops (no re-analysis).

    Writes reid.npy, person_id on each gallery item, run["people"] and the
    unique_people stat back into run.json; returns the updated run.
    """
    import json
    from pathlib import Path

    from .embeddings import reid_embedder

    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    gallery = run.get("gallery", [])
    if not gallery:
        return run
    vectors = reid_embedder().embed_images([item["path"] for item in gallery])
    frames_by_track: dict[int, set[int]] = {}
    for frame in run["frames"]:
        for det in frame["detections"]:
            if det["label"] == "person" and det["track_id"] is not None:
                frames_by_track.setdefault(det["track_id"], set()).add(frame["frame_index"])
    people, mapping = group_people(gallery, vectors, frames_by_track, threshold)
    for item in gallery:
        item["person_id"] = mapping.get(item["track_id"])
    run["people"] = [p.to_dict() for p in people]
    run["stats"]["unique_people"] = len(people)
    run["stats"]["tracks"] = len(frames_by_track)
    np.save(run_dir / "reid.npy", vectors)
    (run_dir / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    return run


if __name__ == "__main__":
    from .config import RUNS_DIR

    for path in sorted(RUNS_DIR.glob("*/run.json")):
        result = regroup_run(path.parent)
        print(f"{result['video']}: {result['stats'].get('tracks')} tracker ids -> {len(result.get('people', []))} people")
