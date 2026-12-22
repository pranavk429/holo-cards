# parallax-cards

An Agent Skill that turns any flat image into an interactive 3D holographic WebGL 2 parallax trading card and seamless 60 fps 4:5 loop video — using local ONNX models, a 54 KB zero-build WebGL studio, and native OpenGL video export.

Works with Claude Code, Antigravity, Codex, Cursor, OpenCode, and any agent supporting the [Agent Skills (`SKILL.md`)](https://skills.sh) specification.

<p align="center">
  <a href="videos/moonlit-reach.mp4">
    <img src="videos/moonlit-reach.webp" width="380" alt="Moonlit Reach — 3D holographic parallax card loop" />
  </a>
  &nbsp;&nbsp;&nbsp;
  <a href="videos/where-morning-blooms.mp4">
    <img src="videos/where-morning-blooms.webp" width="380" alt="Where Morning Blooms — 3D holographic parallax card loop" />
  </a>
</p>

<p align="center">
  <sub>Click either preview for the full 1080×1350 60 fps H.264 MP4 (<a href="videos/moonlit-reach.mp4">Moonlit Reach</a> · <a href="videos/where-morning-blooms.mp4">Where Morning Blooms</a>).</sub>
</p>

---

## Install

```bash
npx skills add pranavk429/parallax-cards-skill
```

Install globally across all projects:

```bash
npx skills add pranavk429/parallax-cards-skill -g
```

### Claude Code Plugin Marketplace

```text
/plugin marketplace add pranavk429/parallax-cards-skill
/plugin install parallax-cards@parallax-cards-marketplace
```

### Manual

Copy `skills/parallax-cards` into your agent's skills folder:

- **Claude Code:** `~/.claude/skills/parallax-cards`
- **Antigravity:** `~/.gemini/antigravity/skills/parallax-cards`
- **Project-local:** `.agents/skills/parallax-cards`

---

## Usage

Attach one or more images in your agent session and ask:

- *"Turn this image into a 3D holographic parallax trading card"*
- *"Build parallax cards for these 4 artworks"*
- *"Export 60 fps loop videos for each card"*

The agent runs a single CLI entry point (`scripts/parallax.py`):

```bash
# Build cards + 3-angle GPU previews (+ optional 60 fps 4:5 MP4s)
uv run skills/parallax-cards/scripts/parallax.py build art1.png art2.png \
  --out ./parallax-studio \
  --video --export-dir ./exports

# Serve the interactive WebGL 2 studio locally (no Node.js required)
uv run skills/parallax-cards/scripts/parallax.py serve --out ./parallax-studio
```

If a card has specific foreground props you want popped onto their own closest plane (held weapons, flowers, hands, bubbles), read coordinates off the `0.1–0.9` ruler grid on `.parallax-debug/debug_<slug>.png` and run a cached SlimSAM refinement:

```bash
uv run skills/parallax-cards/scripts/parallax.py refine <slug> --out ./parallax-studio \
  --clear-fg \
  --fg-box 0.23,0.56,0.85,0.98
```

---

## How It Works

Original artwork pixels are never edited or repainted. Instead, the pipeline packs all spatial data into a single companion RGB image (`data.png`) alongside the untouched artwork:

| Channel | Source | Purpose |
| --- | --- | --- |
| **R** | [BiRefNet-lite ONNX](https://huggingface.co/onnx-community/BiRefNet_lite-ONNX) (FP16) | Hero subject silhouette with hair-strand alpha matting |
| **G** | Depth-plane clustering + optional [SlimSAM ONNX](https://huggingface.co/Xenova/slimsam-77-uniform) | Closest foreground pop-out elements |
| **B** | [Depth Anything V2 Small ONNX](https://huggingface.co/onnx-community/depth-anything-v2-small) (FP16) | Continuous near-to-far relative depth ramp |

At render time, the WebGL 2 engine (`assets/dist/`, 54 KB pre-built):

1. **Builds GPU visibility pyramids (`uDistant`, `uMiddle`)** via two WebGL 2 MRT framebuffer passes (<0.5 ms), punching out foreground regions and generating premultiplied mipmaps so disoccluded gaps fill from nearest background neighbors with no color halo.
2. **Renders physical 3D parallax & optics** in one fragment shader: ray-slab card thickness with cardstock fiber sheen, telephoto macro projection (`FOCAL = 3100`), 4-frequency enamel foil (satin sheen, knife-edge gloss, prism dispersion, 37×37 micro-fleck starbursts), corner lens flares, and a flipping close-up reverse face.
3. **Exports seamless 60 fps MP4s** via offscreen native OpenGL (`moderngl`) piped straight into `ffmpeg` (`h264_videotoolbox` on macOS, `libx264` elsewhere) — no headless browser required.

### Studio Controls

- **Pointer / touch** — tilt card
- **Click / `F` / `Space`** — flip between front and living close-up reverse
- **`←` / `→`** — switch cards
- **`1`–`6`** — inspect `Card`, `RGB Data`, `R Hero`, `G Front`, `B Depth`, and live `Hole Fill` X-ray
- **`O`** — toggle idle orbit

---

## Prerequisites & First-Run Downloads

- **[uv](https://docs.astral.sh/uv/)** (Python 3.11+) — required. `parallax.py` declares inline PEP 723 dependencies (`onnxruntime`, `huggingface-hub`, `numpy`, `pillow`, `scipy`, `moderngl`), so `uv run` sets up an isolated environment automatically with zero `pip install` steps and no PyTorch.
- **[ffmpeg](https://ffmpeg.org/)** — required only when exporting MP4 loop videos (`--video` / `export`).
- **Node.js 18+** — not required for normal use (only needed if you pass `--with-source` to edit the TypeScript/GLSL source).

On first run, two public FP16 ONNX models (~156 MB total) are downloaded once and cached in `~/.cache/huggingface`:
- `onnx-community/BiRefNet_lite-ONNX` (~109 MB)
- `onnx-community/depth-anything-v2-small` (~47 MB)

SlimSAM ONNX (~20 MB) is downloaded lazily only if you run `refine`. Pass `--fast` on `build` to use smaller INT8 models (~70 MB total) for quick drafts.

---

## CLI Reference

| Command | Description |
| --- | --- |
| `parallax.py build <images...> --out <dir>` | Scaffold studio, pack `data.png`, auto-extract metadata, render debug + 3-angle GPU preview |
| `parallax.py refine <slug> --out <dir>` | Surgical Tier-2 `R`/`G` mask tweaks (`--fg-box`, `--hero-add-box`, `--hero-sub-box`, `--prompts`) |
| `parallax.py export --out <dir>` | Export `1080×1350` 60 fps H.264 seamless loop MP4s + 3-frame verify contact sheets |
| `parallax.py serve --out <dir> --port 5173` | Start local static HTTP server for interactive viewing |
| `parallax.py doctor` | Print ONNX providers, OpenGL GPU renderer, and `ffmpeg` encoder status |

---

## Repository Structure

```text
parallax-cards-skill/
├── .claude-plugin/
│   ├── marketplace.json
│   └── plugin.json
├── skills/
│   └── parallax-cards/
│       ├── SKILL.md
│       ├── scripts/
│       │   ├── parallax.py          # Unified ONNX + native OpenGL CLI (PEP 723)
│       │   ├── pack_card_data.py    # Optional PyTorch SAM ViT-B fallback
│       │   └── record_loops.py      # Optional Playwright Chromium export fallback
│       ├── assets/
│       │   ├── dist/                # 54 KB pre-built static WebGL 2 studio
│       │   └── template/            # Editable Vite + TypeScript + GLSL source
│       └── references/
│           ├── prompting-sam-masks.md
│           └── shader-and-export-notes.md
├── videos/
│   ├── moonlit-reach.webp           # Inline README preview (24 fps animated WebP)
│   ├── moonlit-reach.mp4            # Full 1080×1350 60 fps loop
│   ├── where-morning-blooms.webp    # Inline README preview (24 fps animated WebP)
│   └── where-morning-blooms.mp4     # Full 1080×1350 60 fps loop
├── LICENSE
└── README.md
```

---

## Credits & License

Shader technique inspired by Justin Finkelman's (`@crtvTeknologist`) open MIT parallax card breakdown ([parallax-cards-jade.vercel.app](https://parallax-cards-jade.vercel.app)).

Released under the [MIT License](./LICENSE).
