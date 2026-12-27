"""Capture monitoring/API screenshots with headless Chromium (used in CI).

Usage:
    python scripts/capture_screenshots.py --api http://<lb-ip> \
        --grafana http://localhost:3000 --prometheus http://localhost:9090 --out ci-screenshots
"""
import argparse
from pathlib import Path
from urllib.parse import quote

from playwright.sync_api import sync_playwright

PROM_QUERY = "sum by (path, status) (rate(api_requests_total[1m]))"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--grafana", required=True)
    ap.add_argument("--prometheus", required=True)
    ap.add_argument("--out", default="ci-screenshots")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    shots = [
        ("grafana_dashboard.png",
         f"{args.grafana}/d/heart-disease-api/?orgId=1&from=now-10m&to=now&kiosk", 8000),
        ("prometheus_targets.png", f"{args.prometheus}/targets", 3000),
        ("prometheus_query.png",
         f"{args.prometheus}/graph?g0.expr={quote(PROM_QUERY)}&g0.tab=0&g0.range_input=10m", 4000),
        ("swagger_ui.png", f"{args.api}/docs", 3000),
    ]
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1600, "height": 1000})
        for name, url, wait_ms in shots:
            page.goto(url, wait_until="networkidle")
            page.wait_for_timeout(wait_ms)
            page.screenshot(path=str(out / name), full_page=name != "grafana_dashboard.png")
            print("captured", name, "<-", url)
        browser.close()


if __name__ == "__main__":
    main()
