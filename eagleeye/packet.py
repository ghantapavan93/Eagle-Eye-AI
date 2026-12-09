"""Evidence packet: one self-contained HTML file per incident.

Made for the person who has to act on, or later defend, an alert: the frames
are embedded (no broken links when the file is emailed), every file carries a
SHA-256 so anyone can check the copy they hold matches the original, and the
settings and model versions that produced the alert are written down.
"""

from __future__ import annotations

import base64
import hashlib
import html
from datetime import datetime
from pathlib import Path

from .notify import DISCLAIMER

MAX_FRAMES = 6


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _img(path: str) -> str:
    data = Path(path).read_bytes() if Path(path).is_file() else b""
    return "data:image/jpeg;base64," + base64.b64encode(data).decode() if data else ""


def _clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:05.2f}"


def evidence_packet(run: dict, incident: dict, review: dict | None = None, dispatches: list[dict] | None = None,
                    author: str = "") -> str:
    """Return the packet as an HTML string."""
    e = html.escape
    frames = incident.get("evidence_frames", [])[:MAX_FRAMES]
    by_path = {f["image_path"]: f for f in run.get("frames", [])}
    source_hash = sha256_file(run.get("source", ""))
    settings = run.get("settings", {})
    provider = run.get("provider", {})

    frame_cards = []
    for path in frames:
        info = by_path.get(path, {})
        caption = f"t={info.get('t', 0):.2f}s · risk {info.get('fused_score', '?')} · signals {info.get('signal_score', '?')}"
        frame_cards.append(
            f"<figure><img src='{_img(path)}' alt='Evidence frame at {e(caption)}'>"
            f"<figcaption>{e(caption)}<br><code>{e(Path(path).name)}</code> sha256 <code>{e((sha256_file(path) or 'missing')[:16])}…</code>"
            f"</figcaption></figure>")

    rows = [
        ("Video", run.get("video", "")),
        ("Source SHA-256", source_hash or "source file not available on this machine"),
        ("Clip time", f"{_clock(incident['start_t'])} to {_clock(incident['end_t'])}, peak {_clock(incident['peak_t'])}"),
        ("Severity", f"{incident['severity']} (peak risk {incident['peak_score']:.0f}/100, alert threshold {settings.get('alert_threshold', '?')})"),
        ("Categories", ", ".join(incident.get("categories", [])) or "none named"),
        ("Basis", ", ".join(incident.get("basis", [])) or "n/a"),
        ("Analysed", f"{run.get('created', '')} with {provider.get('name', '')} {provider.get('model', '')}"),
        ("Detectors", ", ".join(Path(w).name for w in (settings.get("pose_weights"), settings.get("yolo_weights"),
                                                         settings.get("world_weights") if settings.get("open_vocab_weapons") else None) if w)),
        ("Flag latency", f"{incident.get('flag_latency_ms', 0):.0f} ms from frame decode to incident"),
    ]
    if review:
        rows.append(("Reviewer", f"{review.get('verdict', '').replace('_', ' ')} at {review.get('at', '')}" +
                     (f": {review['note']}" if review.get("note") else "")))
    table = "".join(f"<tr><th>{e(k)}</th><td>{e(str(v))}</td></tr>" for k, v in rows)
    reasons = "".join(f"<li>{e(r)}</li>" for r in incident.get("reasons", [])) or "<li>No rule fired: model description only.</li>"
    sent = "".join(f"<tr><td>{e(d.get('at', ''))}</td><td>{e(d.get('channel', ''))}</td><td>{'sent' if d.get('ok') else 'failed'}</td>"
                   f"<td>{'operator' if d.get('manual') else 'automatic'}</td><td>{e(d.get('detail', ''))}</td></tr>"
                   for d in dispatches or [])

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evidence packet: {e(run.get('video', ''))} incident {incident['id']}</title>
<style>
body{{font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;margin:0;background:#f6f7f9;color:#14181f}}
main{{max-width:980px;margin:0 auto;padding:32px 20px}}
h1{{font-size:24px;margin:0 0 4px}} h2{{font-size:17px;margin:28px 0 8px}}
.warn{{background:#fff4e5;border-left:4px solid #f46036;padding:10px 14px;margin:16px 0}}
table{{border-collapse:collapse;width:100%;background:#fff}} th,td{{text-align:left;padding:7px 10px;border-bottom:1px solid #e3e6ea;vertical-align:top}}
th{{width:170px;color:#4a5361;font-weight:600}} code{{font-size:12px}}
.frames{{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:14px}}
figure{{margin:0;background:#fff;border:1px solid #e3e6ea;border-radius:8px;overflow:hidden}} figure img{{width:100%;display:block}}
figcaption{{padding:8px 10px;font-size:13px;color:#4a5361}} footer{{margin-top:32px;font-size:13px;color:#4a5361}}
</style></head><body><main>
<h1>Incident {incident['id']}: {e(', '.join(incident.get('categories', [])) or 'unusual activity')}</h1>
<div>{e(run.get('video', ''))} · {e(incident['severity'].upper())} · generated {e(datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S UTC%z'))}</div>
<div class="warn"><strong>{e(DISCLAIMER)}</strong> This packet records what an automated system flagged and why. It is not a finding of fact
and does not identify anyone.</div>
<h2>Summary</h2><table>{table}</table>
<h2>What the vision model said</h2><p>{e(incident.get('summary') or 'No model description for this incident.')}</p>
<h2>Measured reasons</h2><ul>{reasons}</ul>
<h2>Evidence frames (peak first)</h2><div class="frames">{''.join(frame_cards)}</div>
{f'<h2>Notifications</h2><table><tr><th>At</th><th>Channel</th><th>Result</th><th>Trigger</th><th>Detail</th></tr>{sent}</table>' if sent else ''}
<footer>Eagle Eye AI{(' · ' + e(author)) if author else ''}. Hashes are SHA-256; check a copy with
<code>certutil -hashfile file SHA256</code> (Windows) or <code>sha256sum file</code>.</footer>
</main></body></html>"""
