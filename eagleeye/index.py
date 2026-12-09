"""Vector index over every analysed video (Qdrant).

Files are the source of truth: each run writes ``people.npy`` (aligned with its
gallery) and ``scenes.npy`` (aligned with its frames). The index is rebuilt
from them whenever a run changes, so a crash or a schema change never loses data.

* Laptop: Qdrant **local mode** (an on-disk folder, no Docker, no server).
* Scale: set ``QDRANT_URL`` and the same code talks to a Qdrant server.

Point ids are UUID5 of (video, frame, track), so re-indexing a video replaces
its points instead of colliding with another video's - Lookout used
``enumerate`` ids, which overwrote earlier uploads.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import numpy as np

from .config import RUNS_DIR

INDEX_DIR = RUNS_DIR / ".qdrant"
MANIFEST = RUNS_DIR / ".index_manifest.json"
PEOPLE = "people"
SCENES = "scenes"
_NAMESPACE = uuid.UUID("6f1f4c2a-1f7e-4b8e-9d55-1b0c2b3a4e11")


def _client():
    from qdrant_client import QdrantClient

    url = os.getenv("QDRANT_URL")
    if url:
        return QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY"))
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(INDEX_DIR))


class Index:
    """Open once per process (local mode holds a file lock)."""

    def __init__(self) -> None:
        from qdrant_client import models

        self.models = models
        self.client = _client()

    def _ensure(self, name: str, dim: int) -> None:
        if not self.client.collection_exists(name):
            self.client.create_collection(name, vectors_config=self.models.VectorParams(size=dim, distance=self.models.Distance.COSINE))
            if os.getenv("QDRANT_URL"):  # payload indexes are a no-op in local mode
                self.client.create_payload_index(name, "video", self.models.PayloadSchemaType.KEYWORD)

    def _delete_video(self, name: str, video: str) -> None:
        if self.client.collection_exists(name):
            self.client.delete(name, points_selector=self.models.FilterSelector(filter=self._video_filter([video])))

    def _video_filter(self, videos: list[str] | None):
        if not videos:
            return None
        m = self.models
        return m.Filter(must=[m.FieldCondition(key="video", match=m.MatchAny(any=videos))])

    # ---------------------------------------------------------------- sync
    def sync(self, runs: list[dict]) -> int:
        """Re-index runs that changed since the last sync. Returns how many."""
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
        changed = 0
        for run in runs:
            key, stamp = run["video"], run["created"]
            run_dir = Path(run.get("run_dir", ""))
            if manifest.get(key) == stamp or not (run_dir / "people.npy").exists():
                continue
            self.index_run(run, run_dir)
            manifest[key] = stamp
            changed += 1
        MANIFEST.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        return changed

    def index_run(self, run: dict, run_dir: Path) -> None:
        m = self.models
        video = run["video"]
        people = np.load(run_dir / "people.npy")
        scenes = np.load(run_dir / "scenes.npy")
        for name, vectors in ((PEOPLE, people), (SCENES, scenes)):
            self._delete_video(name, video)
            if len(vectors):
                self._ensure(name, vectors.shape[1])

        points = []
        for item, vec in zip(run["gallery"], people):
            pid = uuid.uuid5(_NAMESPACE, f"{video}|p|{item['frame_index']}|{item['track_id']}")
            payload = {k: item.get(k) for k in ("track_id", "person_id", "t", "frame_index", "path", "description", "confidence")}
            points.append(m.PointStruct(id=str(pid), vector=vec.tolist(), payload={**payload, "video": video}))
        if points:
            self.client.upsert(PEOPLE, points=points)

        points = []
        for frame, vec in zip(run["frames"], scenes):
            pid = uuid.uuid5(_NAMESPACE, f"{video}|s|{frame['frame_index']}")
            payload = {"video": video, "t": frame["t"], "frame_index": frame["frame_index"], "path": frame["image_path"],
                       "fused_score": frame["fused_score"], "flagged": frame["flagged"]}
            points.append(m.PointStruct(id=str(pid), vector=vec.tolist(), payload=payload))
        if points:
            self.client.upsert(SCENES, points=points)

    # -------------------------------------------------------------- search
    def search(self, collection: str, vector: np.ndarray, limit: int = 50, videos: list[str] | None = None) -> list[dict]:
        if not self.client.collection_exists(collection):
            return []
        hits = self.client.query_points(collection, query=vector.tolist(), limit=limit,
                                        query_filter=self._video_filter(videos), with_payload=True).points
        return [{**h.payload, "similarity": float(h.score)} for h in hits]

    def count(self, collection: str) -> int:
        return self.client.count(collection).count if self.client.collection_exists(collection) else 0
