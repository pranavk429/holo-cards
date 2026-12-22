# Parallax Cards — Agent Skill (v2)

Turn **any flat image** into an interactive **3D holographic WebGL 2 parallax trading card** and **seamless 60 fps 4:5 loop video** — without cutting a single layer by hand, without `node_modules`, and without manual SAM coordinate guessing.

Built as an open-source Agent Skill compatible with **Claude Code**, **Antigravity**, **Codex**, **Cursor**, **OpenCode**, and any agent supporting the [`SKILL.md`](https://skills.sh) standard — engineered so both frontier models and lightweight/Flash models ship flawless cards in **2–3 turns**.

---

## Card Videos

Two seamless 6-second, 60 fps, 1080×1350 loops showing each card hovering and tilting in 3D:

| Card | Video |
| --- | --- |
| **Moonlit Reach** | [▶ Watch loop](videos/moonlit-reach.mp4) |
| **Where Morning Blooms** | [▶ Watch loop](videos/where-morning-blooms.mp4) |

---

## What's New in v2

- **One-command unified engine (`scripts/parallax.py`)**: Replaces 16–25 fragile tool calls with a single PEP 723 `uv run` command (`build`, `refine`, `export`, `serve`, `doctor`).
- **Zero-prompt ONNX matting + depth**: Runs local **BiRefNet-lite FP16 ONNX** (hair-strand alpha, zero pale-face holes) + **Depth Anything V2 Small FP16 ONNX** with zero PyTorch/Transformers overhead (~9s/card HQ, or ~2.1s/card with `--fast`).
- **Sub-second Tier-2 surgical refinement**: Bakes a `0.1–0.9` coordinate ruler grid onto the debug sheet so any model can snap custom foreground props (`--fg-box`) or hero edits (`--hero-add-box` / `--hero-sub-box`) via cached **SlimSAM ONNX** embeddings (~2.2s, ~300 MB RAM).
- **54 KB zero-build studio (`assets/dist/`)**: Pre-compiled static WebGL 2 studio — zero `pnpm install`, zero `node_modules`, zero `vite build` per project (`--with-source` still scaffolds editable Vite + TypeScript source on demand).
- **GPU-accelerated runtime**: Two-pass WebGL 2 MRT FBO visibility pyramids replace main-thread JS dilation loops (<0.5 ms on GPU), exact early-out shader culling cuts per-frame GPU load by ~60%, and tab-visibility pause saves battery when backgrounded.
- **Native OpenGL 60 fps MP4 export (~2–3s/card, ~135 MB RAM)**: Renders the canonical `FRAGMENT_SHADER` offscreen via `moderngl` directly to `ffmpeg` (`h264_videotoolbox` hardware encoder on macOS, `libx264` elsewhere) and auto-generates a 3-frame (`0`, `90`, `359`) contact sheet—no headless Chromium needed.

---

## Install

### One-line install (recommended — works across Claude Code, Cursor, Codex, Antigravity, OpenCode)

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

### Manual install

Clone and copy `skills/parallax-cards` into your agent's skills directory:
- **Claude Code**: `~/.claude/skills/parallax-cards`
- **Antigravity**: `~/.gemini/antigravity/skills/parallax-cards`
- **Project-local**: `.agents/skills/parallax-cards`

---

## Usage

Once installed, drop one or more images into your chat and ask your agent:

- *"Turn this image into a 3D holographic parallax trading card"*
- *"Make parallax cards for all 4 of these artworks"*
- *"Export seamless 60fps loop videos for each card so I can post them on X"*

Under the hood, the agent runs a single command:

```bash
uv run skills/parallax-cards/scripts/parallax.py build image1.png image2.png \
  --out ./parallax-studio \
  --video --export-dir ~/Downloads/parallax-cards
```

1. Scaffolds the **54 KB static WebGL 2 studio** into `./parallax-studio` (no Node/Vite required).
2. Copies untouched source pixels into `cards/<slug>/art.<ext>` and packs **one RGB data PNG** per card (`R` = hero matte, `G` = foreground pop-outs, `B` = continuous relative depth).
3. Auto-extracts `aspect`, `closeupAnchor`, 3 specular `glintPoints`, and luminous `sparkColor` into `cards/cards.json`.
4. Renders a gridded 5-panel debug sheet + 3-angle GPU preview sheet (plus `1080×1350` 60 fps H.264 MP4s and 3-frame verify sheets when `--video` is set).
5. Serves the live interactive studio with `parallax.py serve --out ./parallax-studio`.

---

## What's Inside the Bundled Engine

- **Untouched source art**: Original artwork pixels are never repainted or modified.
- **GPU FBO premultiplied visibility pyramids**: `uDistant` and `uMiddle` pyramids built in two WebGL 2 MRT passes fill disoccluded gaps purely from nearest background neighbors — zero foreground color halo or double-ghosting.
- **True 3D extruded cardstock**: Ray-slab intersection with metallic paper-fiber edge thickness, telephoto macro lens (`FOCAL = 3100`), grounded 14-tap softbox studio floor shadow, and quintic flip lift revealing a living parallax close-up back.
- **4-frequency enamel foil**: Broad satin sheen + knife-edge specular gloss + chromatic prism dispersion + rotated `37×37` micro-fleck glitter grid with 4-point cross starbursts and optical corner lens flares — all driven by the exact same tilt angle.
- **DPR & zoom resilient**: Canonical studio coordinates + `gl.drawingBufferWidth` viewport clamping keep cards dead-center on 1×, 2× Retina, 4K, mobile, and zoomed-out browsers.
- **Layer inspector**: Press `1`–`6` to inspect `Card`, `RGB Data`, `R Hero`, `G Front`, `B Depth`, and live `Hole Fill` X-ray; `←`/`→` to switch cards; click or `F` to flip.

---

## Requirements

- **[uv](https://docs.astral.sh/uv/)** (Python 3.11+) — auto-installs lightweight ONNX + OpenGL deps via PEP 723 metadata (no PyTorch, no Node.js required!)
- **ffmpeg** (only needed for MP4 loop video export)
- **Node.js 18+** (optional — only needed if you pass `--with-source` to edit the TypeScript/GLSL source)

---

## Repository Structure

```text
parallax-cards-skill/
├── .claude-plugin/
│   ├── plugin.json
│   └── marketplace.json
├── skills/
│   └── parallax-cards/
│       ├── SKILL.md
│       ├── scripts/
│       │   ├── parallax.py          # Unified v2 ONNX + native GPU engine (PEP 723)
│       │   ├── pack_card_data.py    # Legacy SAM ViT-B fallback (with cached encoder)
│       │   └── record_loops.py      # Legacy Playwright Chromium export fallback
│       ├── assets/
│       │   ├── dist/                # 54 KB pre-built zero-dependency WebGL 2 studio
│       │   └── template/            # Editable Vite + TypeScript + WebGL 2 source
│       └── references/
│           ├── prompting-sam-masks.md
│           └── shader-and-export-notes.md
├── videos/
├── LICENSE
└── README.md
```

---

## Credits & License

Technique inspired by Justin Finkelman's (`@crtvTeknologist`) open MIT parallax card breakdown ([parallax-cards-jade.vercel.app](https://parallax-cards-jade.vercel.app)).

Released under the [MIT License](./LICENSE).
