"""Smoke test a fresh build. Run with Python Playwright and Chromium installed.

python tests/check_viewer.py ./holo-studio
"""
import functools
import http.server
import json
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright


def check(project: Path) -> None:
    root = project / "dist"
    manifest = json.loads((root / "cards/cards.json").read_text())
    assert manifest["cards"]
    assert not (project / ".holo-debug").exists()
    assert not (root / ".holo-cache").exists()
    for card in manifest["cards"]:
        folder = root / "cards" / card["id"]
        expected = [card["artUrl"], card["surfaceUrl"], *card["videos"].values()]
        assert set(card["videos"]) == {"feed", "story", "feed-white", "story-white"}
        assert set(folder.iterdir()) == {root / name for name in expected}
        assert all((root / name).stat().st_size for name in expected)

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, sync_playwright() as pw:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(args=["--enable-unsafe-swiftshader"])
        try:
            page = browser.new_page(viewport={"width": 390, "height": 844})
            page.set_default_timeout(15000)
            card = manifest["cards"][0]
            page.goto(f"http://127.0.0.1:{server.server_port}/?card={card['id']}")
            page.wait_for_selector("canvas.ready")
            for key in "123456":
                page.keyboard.press(key)
            # Previous builds hid Share after 3.5 seconds.
            page.wait_for_timeout(4000)
            assert page.locator("main").inner_text().strip() == "Share"
            button = page.get_by_role("button", name="Share", exact=True)
            assert button.evaluate("el => getComputedStyle(el).opacity") == "1"
            assert button.bounding_box()["height"] >= 44
            for background in ("art", "white"):
                page.locator(f'[data-bg="{background}"]').click()
                page.reload()
                page.wait_for_selector(f'[data-bg="{background}"][aria-pressed=true]')
                button.click()
                for fmt in ("feed", "story"):
                    page.locator(f'[data-format="{fmt}"]').click()
                    key = fmt if background == "art" else fmt + "-white"
                    with page.expect_download() as download:
                        page.locator("#save").click()
                    expected_video = root / card["videos"][key]
                    assert download.value.suggested_filename == expected_video.name
                    assert download.value.path().read_bytes() == expected_video.read_bytes()
                page.keyboard.press("Escape")
        finally:
            browser.close()
            server.shutdown()


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
