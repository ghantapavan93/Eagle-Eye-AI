"""Run the real search functions over the showcase runs and save the results.

The static showcase page cannot run models, so it shows what the app returned
for a fixed set of typed prompts. This script produces those results with the
same code the Streamlit tabs call (``search_moments``, ``search_people``,
``match_alert``) and writes them to ``deploy/static_search.json``.

Usage:
    python deploy/static_search.py

The vector index is built in a temporary folder, so the project's own
``runs/.qdrant`` is never touched.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deploy" / "static_search.json"

MOMENT_QUERIES = [
    "a person lying on the ground",
    "two people fighting",
    "a man holding a woman by the neck",
    "a busy street with many people walking",
]
PEOPLE_QUERIES = [
    "woman in a blue top",
    "man in a dark shirt",
    "person in a white shirt",
]
ALERT_QUERIES = [
    "Campus alert: a man grabbed a woman from behind and pulled her away. "
    "Suspect wearing a dark shirt.",
]
TOP_K = 4


def _relative(path: str) -> str:
    """Path inside the showcase bundle, e.g. runs/kidnap1/frames/f000048.jpg."""
    text = str(path).replace("\\", "/")
    marker = "/showcase/"
    return text.split(marker, 1)[1] if marker in text else text


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="eagle-static-") as scratch:
        # Must be set before eagleeye.config is imported.
        os.environ["EAGLE_EYE_RUNS_DIR"] = scratch
        sys.path.insert(0, str(ROOT))
        from eagleeye.config import SHOWCASE_RUNS
        from eagleeye.index import Index
        from eagleeye.pipeline import load_runs
        from eagleeye.search import match_alert, search_moments, search_people

        runs = load_runs(SHOWCASE_RUNS)
        if not runs:
            print(f"No runs found in {SHOWCASE_RUNS}")
            return 1
        index = Index()
        index.sync(runs)

        moments = []
        for query in MOMENT_QUERIES:
            hits = search_moments(query, index, top_k=TOP_K)
            moments.append({"query": query, "results": [
                {"video": h["video"], "t": round(h["t"], 2), "path": _relative(h["path"]),
                 "similarity": round(h["similarity"], 3), "flagged": bool(h.get("flagged"))}
                for h in hits]})
            print(f"moments  {query!r}: {[(h['video'], round(h['t'], 1)) for h in hits]}")

        people = []
        for query in PEOPLE_QUERIES:
            hits = search_people(query, runs, index=index, top_k=TOP_K)
            people.append({"query": query, "results": [
                {"video": h["video"], "t": round(h["t"], 2), "path": _relative(h["path"]),
                 "score": h["score"], "signals": h.get("signals_used", []),
                 "description": h.get("description") or ""}
                for h in hits]})
            print(f"people   {query!r}: {[(h['video'], h['score']) for h in hits]}")

        alerts = []
        for query in ALERT_QUERIES:
            hits = match_alert(query, runs, top_k=2)
            alerts.append({"query": query, "results": [
                {"video": h["video"], "incident_id": h["id"], "match": h["match"],
                 "shared_categories": h["shared_categories"], "summary": h.get("summary", ""),
                 "path": _relative((h.get("evidence_frames") or [""])[0])}
                for h in hits]})
            print(f"alert    {query[:40]!r}: {[(h['video'], h['match']) for h in hits]}")

        index.client.close()

    OUT.write_text(json.dumps({"moments": moments, "people": people, "alerts": alerts}, indent=1),
                   encoding="utf-8")
    print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
