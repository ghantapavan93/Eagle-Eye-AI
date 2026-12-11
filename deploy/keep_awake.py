"""Visit the public demo in a real browser so Streamlit Cloud does not put it to sleep.

Streamlit Community Cloud sleeps an app after a stretch with no visitors, and a
plain HTTP request does not count as one: the page has to open its websocket.
This opens the page in headless Chromium, presses the wake-up button if the app
is already asleep, and waits until the hero text renders.

    python deploy/keep_awake.py https://eagle-eye-ai.streamlit.app/
"""

from __future__ import annotations

import sys

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

READY_TEXT = "CCTV that tells responders"
WAKE_BUTTON = "Yes, get this app back up"
POLL_MS = 5000


def keep_awake(url: str, timeout_s: int = 240) -> bool:
    """True once the app has rendered; False if it did not within ``timeout_s``."""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=60_000)
            for _ in range(timeout_s * 1000 // POLL_MS):
                # On the share URL the app runs inside an iframe, so check every frame.
                for frame in page.frames:
                    try:
                        if frame.get_by_text(READY_TEXT).count():
                            print("awake")
                            return True
                        button = frame.get_by_role("button", name=WAKE_BUTTON)
                        if button.count():
                            print("asleep: pressing the wake-up button")
                            button.first.click()
                    except PlaywrightError:
                        continue  # the frame navigated away mid-check; look again next round
                page.wait_for_timeout(POLL_MS)
            print("the app did not render in time", file=sys.stderr)
            return False
        finally:
            browser.close()


if __name__ == "__main__":
    sys.exit(0 if keep_awake(sys.argv[1] if len(sys.argv) > 1 else "https://eagle-eye-ai.streamlit.app/") else 1)
