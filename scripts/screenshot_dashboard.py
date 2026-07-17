import time
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT_DIR = Path(__file__).resolve().parent.parent / "scratch_screenshots"
OUT_DIR.mkdir(exist_ok=True)

TABS = ["Operacional", "Pacientes", "O que dá para prever", "Sobre os dados"]

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    page.goto("http://localhost:8501", wait_until="networkidle", timeout=30000)
    page.wait_for_timeout(4000)
    page.wait_for_selector(".js-plotly-plot", timeout=15000)
    page.wait_for_timeout(1500)

    page.screenshot(path=str(OUT_DIR / "00_top.png"))
    print("captured top")

    for i, tab_text in enumerate(TABS):
        tab = page.get_by_role("tab", name=tab_text, exact=False)
        tab.click()
        page.wait_for_timeout(1000)
        try:
            page.wait_for_selector(".js-plotly-plot", timeout=8000)
        except Exception:
            pass
        page.wait_for_timeout(2000)
        height = page.evaluate("""
            () => {
                const candidates = [document.body, document.documentElement,
                    document.querySelector('[data-testid="stMain"]'),
                    document.querySelector('.main'),
                    document.querySelector('[data-testid="stAppViewContainer"]')];
                return Math.max(...candidates.filter(Boolean).map(el => el.scrollHeight));
            }
        """)
        page.set_viewport_size({"width": 1440, "height": min(height + 100, 9000)})
        page.wait_for_timeout(500)
        page.screenshot(path=str(OUT_DIR / f"{i+1:02d}_{tab_text[:15].replace(' ', '_')}.png"))
        print(f"captured tab: {tab_text} (height={height})")

    browser.close()

print("done")
