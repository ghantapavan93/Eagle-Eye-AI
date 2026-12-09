"""Streamlit Community Cloud entry point: the app in public, lite mode.

Set this file as the app's main file. Community Cloud installs
cloud/requirements.txt (the entry point's folder wins over the repository
root), which leaves out SigLIP, open_clip and Qdrant so the app fits the free
tier's memory. Any variable set in the app's secrets takes precedence.
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULTS = {
    "EAGLE_EYE_PUBLIC": "1",
    "EAGLE_EYE_LITE": "1",
    "EAGLE_EYE_RUNS_DIR": str(ROOT / "showcase" / "runs"),
    "EAGLE_EYE_VIDEO_DIR": str(ROOT / "showcase" / "videos"),
}
for name, value in DEFAULTS.items():
    os.environ.setdefault(name, value)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# Streamlit reloads changed modules only inside this file's folder or on
# PYTHONPATH. Without this, a push that changes eagleeye/ keeps running the
# old code until the app is rebooted.
_paths = os.environ.get("PYTHONPATH", "").split(os.pathsep)
if str(ROOT) not in _paths:
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in [str(ROOT), *_paths] if p)

# run_path, not import: Streamlit re-executes this file on every interaction,
# and a cached import of app.py would render the page only once.
runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
