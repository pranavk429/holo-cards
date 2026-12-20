#!/usr/bin/env python3
"""Deterministic 60fps seamless 4:5 (1080x1350) loop video exporter for Parallax Card Studio.

Reads card definitions from `<project>/public/cards/cards.json`, renders each card in full
3D over a lush color-matched ambient art-blur backdrop (zero HUD, zero black/white bars),
and pipes lossless PNG frames straight from headless Chromium WebGL 2 into ffmpeg H.264 MP4.
"""

from __future__ import annotations

import argparse
import functools
import glob
import http.server
import json
import os
import platform
import shutil
import socketserver
import subprocess
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright


def even(n: float) -> int:
    v = int(round(n))
    return v if v % 2 == 0 else v + 1


def find_chromium_executable(explicit: str | None = None) -> str | None:
    """Locate Playwright's bundled headless shell or a system Chromium/Chrome binary."""
    if explicit and Path(explicit).exists():
        return explicit

    home = Path.home()
    patterns = [
        str(home / "Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-*/chrome-headless-shell"),
        str(home / "Library/Caches/ms-playwright/chromium-*/chrome-mac*/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"),
        str(home / ".cache/ms-playwright/chromium_headless_shell-*/chrome-*/chrome-headless-shell"),
        str(home / ".cache/ms-playwright/chromium-*/chrome-linux/chrome"),
    ]
    for pat in patterns:
        matches = sorted(glob.glob(pat), reverse=True)
        if matches:
            return matches[0]

    for candidate in (
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        shutil.which("chromium"),
        shutil.which("google-chrome"),
        shutil.which("google-chrome-stable"),
    ):
        if candidate and Path(candidate).exists():
            return candidate
    return None


def launch_browser(p: Any, executable_path: str | None) -> Any:
    """Try hardware-accelerated WebGL first (Metal on macOS), falling back to SwiftShader."""
    is_mac = platform.system() == "Darwin"
    arg_sets = []
    if is_mac:
        arg_sets.append(
            [
                "--use-gl=angle",
                "--use-angle=metal",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
            ]
        )
    else:
        arg_sets.append(
            [
                "--enable-webgl",
                "--ignore-gpu-blocklist",
            ]
        )
    arg_sets.append(
        [
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-webgl",
            "--ignore-gpu-blocklist",
            "--enable-unsafe-swiftshader",
        ]
    )

    last_err: Exception | None = None
    for args in arg_sets:
        try:
            kwargs: dict[str, Any] = {"headless": True, "args": args}
            if executable_path:
                kwargs["executable_path"] = executable_path
            return p.chromium.launch(**kwargs)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Unable to launch headless Chromium for WebGL 2 export: {last_err}")


def render_single_card(
    stem: str,
    card_id: str,
    port: int,
    fps: int,
    duration: float,
    width: int,
    height: int,
    out_dir: Path,
    chromium_path: str | None,
) -> tuple[str, Path, float, tuple[int, int]]:
    t0 = time.perf_counter()
    w = even(width)
    h = even(height)
    total_frames = int(round(fps * duration))
    out_path = out_dir / f"{stem}.mp4"
    out_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-framerate",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-movflags",
        "+faststart",
        str(out_path),
    ]

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        with sync_playwright() as p:
            browser = launch_browser(p, chromium_path)
            ctx = browser.new_context(
                viewport={"width": w, "height": h},
                device_scale_factor=1,
            )
            page = ctx.new_page()
            url = f"http://127.0.0.1:{port}/?record=1&card={card_id}"
            page.goto(url, wait_until="networkidle")
            page.evaluate("() => window.__cardRecorder.ready")

            for i in range(total_frames):
                u = i / total_frames
                page.evaluate("(u) => window.__cardRecorder.renderLoopFrame(u)", u)
                png_bytes = page.screenshot(type="png")
                proc.stdin.write(png_bytes)

            ctx.close()
            browser.close()
    finally:
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed for {card_id} with exit code {ret}")

    elapsed = time.perf_counter() - t0
    return card_id, out_path, elapsed, (w, h)


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return


def load_cards_from_project(project_dir: Path) -> list[tuple[str, str]]:
    manifest_path = project_dir / "public" / "cards" / "cards.json"
    if not manifest_path.exists():
        raise SystemExit(f"Missing cards manifest: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    cards = data.get("cards", [])
    if not cards:
        raise SystemExit(f"No cards listed in {manifest_path}")
    return [(f"{idx + 1:02d}_{c['id']}", c["id"]) for idx, c in enumerate(cards)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export seamless 60fps 1080x1350 (4:5) loop MP4s for Parallax Card Studio."
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=Path.cwd(),
        help="Path to the built Parallax Card Studio project (must contain dist/ and public/cards/cards.json)",
    )
    parser.add_argument("--cards", type=str, default=None, help="Comma-separated card IDs (default: all)")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument("--height", type=int, default=1350)
    parser.add_argument("--workers", type=int, default=min(4, max(1, (os.cpu_count() or 2) // 2)))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path.home() / "Downloads" / "parallax-cards",
        help="Output folder for exported MP4s",
    )
    parser.add_argument("--chromium", type=str, default=None, help="Optional explicit Chromium/Chrome executable path")
    args = parser.parse_args()

    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found in PATH. Install ffmpeg first (e.g. brew install ffmpeg).")

    project_dir = args.project.resolve()
    dist_dir = project_dir / "dist"
    if not dist_dir.exists():
        raise SystemExit(f"Missing build output at {dist_dir}. Run `vite build` first.")

    selected = load_cards_from_project(project_dir)
    if args.cards:
        wanted = {c.strip() for c in args.cards.split(",") if c.strip()}
        selected = [c for c in selected if c[1] in wanted]
        if not selected:
            raise SystemExit(f"No matching cards for: {args.cards}")

    chromium_path = find_chromium_executable(args.chromium)

    handler = functools.partial(QuietHandler, directory=str(dist_dir))
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    print(
        f"Rendering {len(selected)} card(s) @ {args.width}x{args.height} {args.fps}fps x {args.duration:.1f}s "
        f"({int(round(args.fps * args.duration))} frames each) -> {args.out_dir}"
    )

    try:
        workers = max(1, min(args.workers, len(selected)))
        if workers == 1:
            for stem, card_id in selected:
                cid, out_path, elapsed, (w, h) = render_single_card(
                    stem, card_id, port, args.fps, args.duration, args.width, args.height, args.out_dir, chromium_path
                )
                size_mb = out_path.stat().st_size / (1024 * 1024)
                print(f"  [OK] {cid:16s} {w}x{h} -> {out_path.name} ({size_mb:.2f} MB) in {elapsed:.1f}s")
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futs = {
                    pool.submit(
                        render_single_card,
                        stem,
                        card_id,
                        port,
                        args.fps,
                        args.duration,
                        args.width,
                        args.height,
                        args.out_dir,
                        chromium_path,
                    ): card_id
                    for stem, card_id in selected
                }
                for fut in as_completed(futs):
                    cid, out_path, elapsed, (w, h) = fut.result()
                    size_mb = out_path.stat().st_size / (1024 * 1024)
                    print(f"  [OK] {cid:16s} {w}x{h} -> {out_path.name} ({size_mb:.2f} MB) in {elapsed:.1f}s")
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
