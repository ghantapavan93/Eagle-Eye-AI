"""Headless camera watcher: analyse a stream or file and notify responders.

Runs without the Streamlit console, for a machine in a control room or next
to an NVR. Each segment is saved as a normal run, so an operator can open it in
the console afterwards and see exactly what was sent and why.

    python -m eagleeye.watch rtsp://user:pass@10.0.0.5/stream1 --camera "Lobby east" --forever
    python -m eagleeye.watch data/videos/kidnap1.mp4 --camera "Demo cam" --dry-run

Channels come from environment variables (see eagleeye/notify.py). With
``--dry-run`` alerts are printed and logged, never sent.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from .config import RUNS_DIR, Settings
from .notify import Alert, DispatchResult, Dispatcher, alert_from_incident, dispatcher_from_env
from .pipeline import analyze, public_source, run_dir_for
from .vlm import make_provider

DISPATCH_LOG = RUNS_DIR / "dispatch_log.jsonl"


class DryRunChannel:
    """Prints what would be sent. Used by --dry-run and the console's preview."""

    name = "dry-run"

    def describe(self) -> str:
        return "print only (nothing leaves this machine)"

    def payload(self, alert: Alert) -> dict:
        return alert.to_dict()

    def send(self, alert: Alert) -> DispatchResult:
        print("\n" + alert.text() + "\n", flush=True)
        return DispatchResult(self.name, True, "printed", alert.key)


def watch_once(source: str | int, settings: Settings, dispatcher: Dispatcher, camera: str,
               out_dir: Path | None = None) -> dict | None:
    provider = make_provider(settings.vlm_provider, settings.vlm_model)
    ok, message = provider.available()
    if provider.enabled and not ok:
        print(f"vision model unavailable ({message}); continuing detector-only", flush=True)
        provider = make_provider("none")
    run = None
    run_id = ""
    for event in analyze(source, settings, provider, out_dir=out_dir):
        if event.kind == "start":
            # Incident ids restart in every segment; the run id keeps them apart.
            run_id = f"{event.payload['out_dir']}@{time.time():.0f}"
        elif event.kind in ("incident", "incident_update"):
            incident = event.payload["incident"]
            alert = alert_from_incident(public_source(source), incident, camera=camera, run_id=run_id)
            for result in dispatcher.consider(alert):
                state = "sent" if result.ok else "FAILED"
                print(f"[{result.at}] {state} via {result.channel}: {alert.title()} ({result.detail})", flush=True)
        elif event.kind == "done":
            run = event.payload
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="file path, webcam index or rtsp:// / http:// stream")
    parser.add_argument("--camera", default="", help="name shown in alerts, e.g. 'Platform 2 north'")
    parser.add_argument("--provider", default="ollama", choices=["ollama", "openai", "hf", "none"])
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--segment", type=float, default=60.0, help="seconds per saved segment on live sources")
    parser.add_argument("--forever", action="store_true", help="keep watching a live source segment after segment")
    parser.add_argument("--min-severity", default=None, help="override EAGLE_EYE_NOTIFY_MIN_SEVERITY")
    parser.add_argument("--dry-run", action="store_true", help="print alerts instead of sending them")
    args = parser.parse_args()

    source: str | int = int(args.source) if args.source.isdigit() else args.source
    camera = args.camera or (f"camera {source}" if isinstance(source, int) else Path(str(source)).stem)
    dispatcher = dispatcher_from_env(DISPATCH_LOG)
    if args.dry_run:
        dispatcher.channels = [DryRunChannel()]
    if args.min_severity:
        dispatcher = Dispatcher(dispatcher.channels, args.min_severity, DISPATCH_LOG)
    if not dispatcher.channels:
        print("No notification channel configured (EAGLE_EYE_WEBHOOK_URL, EAGLE_EYE_NTFY_TOPIC or EAGLE_EYE_SMTP_*). "
              "Alerts will only be saved. Use --dry-run to print them.", flush=True)
    print(f"Watching {camera}: notify at severity >= {dispatcher.min_severity} via "
          f"{', '.join(c.describe() for c in dispatcher.channels) or 'nothing'}", flush=True)

    settings = Settings(vlm_provider=args.provider, vlm_model=args.model, live_max_seconds=args.segment,
                        embeddings=False)
    while True:
        out_dir = None
        if args.forever:
            safe = re.sub(r"[^A-Za-z0-9_-]+", "_", camera)
            out_dir = RUNS_DIR / f"watch_{safe}_{time.strftime('%Y%m%d_%H%M%S')}"
        try:
            run = watch_once(source, settings, dispatcher, camera, out_dir or run_dir_for(source))
        except RuntimeError as exc:  # stream dropped: wait and reconnect
            print(f"source error: {exc}; retrying in 5 s", flush=True)
            if not args.forever:
                raise
            time.sleep(5)
            continue
        if run:
            print(json.dumps({"run": run["run_dir"], "incidents": run["stats"]["incidents"],
                              "frames": run["stats"]["frames_sampled"]}), flush=True)
        if not args.forever:
            break


if __name__ == "__main__":
    main()
