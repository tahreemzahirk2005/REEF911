"""Capture README screenshots of a running REEF911 app (developer utility).

    streamlit run app.py --server.port 8611 --server.headless true
    python scripts/capture_screenshots.py [--port 8611] [--out docs/screenshots] [--full]

Needs `pip install playwright`. It drives the locally installed Google Chrome
(channel="chrome"), so no browser download is required.
"""
import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

PAGES = [("", "01-observatory"), ("simulator", "02-simulator"),
         ("intelligence", "03-intelligence"), ("laboratory", "04-laboratory"), ("science", "05-science")]


def settle(page):
    page.wait_for_selector('[data-testid="stAppViewContainer"]', timeout=60000)
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"] [data-testid=\"stSpinner\"]')",
                           timeout=60000)
    page.wait_for_timeout(9000)  # let Plotly and the entrance animations finish


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=8611, type=int)
    ap.add_argument("--out", default="docs/screenshots")
    ap.add_argument("--full", action="store_true", help="capture the full scrolling page")
    ap.add_argument("--only", default="")
    ap.add_argument("--width", default=1440, type=int)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": args.width, "height": 900}, device_scale_factor=1)
        for slug, name in PAGES:
            if args.only and args.only not in name:
                continue
            page.goto(f"http://localhost:{args.port}/{slug}", wait_until="networkidle")
            settle(page)
            if args.full:  # Streamlit scrolls an inner container, so grow the viewport until it fits
                last = 0
                for _ in range(6):
                    height = page.evaluate("() => Math.max(...[...document.querySelectorAll('section, div')]"
                                           ".map(e => e.scrollHeight))")
                    if height <= last:
                        break
                    last = height
                    page.set_viewport_size({"width": args.width, "height": min(int(height) + 40, 16000)})
                    page.wait_for_timeout(3000)
            page.screenshot(path=str(out / f"{name}.png"))
            page.set_viewport_size({"width": args.width, "height": 900})
            print("saved", out / f"{name}.png")
        browser.close()


if __name__ == "__main__":
    main()
