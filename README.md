# Parallax Cards — Agent Skill

Turn **any flat image** into an interactive **3D holographic WebGL 2 parallax trading card** and **seamless 60 fps 4:5 loop video** — without cutting a single layer by hand.

Built as an open-source Agent Skill compatible with **Claude Code**, **Antigravity**, **Codex**, **Cursor**, **OpenCode**, and any agent supporting the [`SKILL.md`](https://skills.sh) standard.

---

## Live Showcase

Two finished cards — **Moonlit Reach** and **Where Morning Blooms** — are live in the interactive WebGL 2 studio:

### ▶ [Open the Parallax Card Studio →](https://pranavk429.github.io/parallax-cards-skill/)

| Moonlit Reach | Where Morning Blooms |
| --- | --- |
| ![Moonlit Reach parallax card](showcase/preview-moonlit.png) | ![Where Morning Blooms parallax card](showcase/preview-blooms.png) |

Move your pointer to tilt the card, click (or press `F`) to flip it, press `←`/`→` to switch cards, and press `1`–`6` to inspect the packed RGB channels and hole-fill X-ray. Source, prompt configs, and rebuild instructions live in [`showcase/`](showcase/README.md).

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
- *"Make parallax cards for all 4 of these artworks using subagents"*
- *"Export seamless 60fps loop videos for each card so I can post them on X"*

The agent automatically:
1. Scaffolds the bundled **WebGL 2 Parallax Card Studio** (Vite + TypeScript, zero runtime UI framework bloat).
2. Runs **SAM ViT-B** (`facebook/sam-vit-base`) + **Depth Anything V2** (`depth-anything/Depth-Anything-V2-Small-hf`) locally (MPS / CUDA / CPU via `uv`) and packs **one RGB data PNG** per card:
   - **R** → hero subject silhouette (SAM)
   - **G** → foreground pop-out elements (SAM)
   - **B** → continuous relative depth (Depth Anything V2)
3. Visually inspects the 5-panel debug sheet and refines SAM masks if any holes or bleed appear.
4. Registers the card(s) in `public/cards/cards.json` with tuned close-up anchors, glint points, and ambient mote colors.
5. Serves the live interactive studio and (optionally) exports **`1080×1350` (4:5) 60 fps H.264 seamless loop MP4s** framed edge-to-edge for X/Twitter and Instagram.

---

## What's Inside the Bundled Engine

- **Untouched source art**: Original artwork pixels are never repainted or modified.
- **Premultiplied mip-pyramid hole fill**: Client-side `uDistant` and `uMiddle` visibility pyramids fill disoccluded gaps purely from nearest background neighbors — zero foreground color halo or double-ghosting.
- **True 3D extruded cardstock**: Ray-slab intersection with metallic paper-fiber edge thickness, telephoto macro lens (`FOCAL = 3100`), grounded 14-tap softbox studio floor shadow, and quintic flip lift revealing a living parallax close-up back.
- **4-frequency enamel foil**: Broad satin sheen + knife-edge specular gloss + chromatic prism dispersion + rotated `37×37` micro-fleck glitter grid with 4-point cross starbursts and optical corner lens flares — all driven by the exact same tilt angle.
- **DPR & zoom resilient**: Canonical studio coordinates + `gl.drawingBufferWidth` viewport clamping keep cards dead-center on 1×, 2× Retina, 4K, mobile, and zoomed-out browsers.
- **Layer inspector**: Press `1`–`6` to inspect `Card`, `RGB Data`, `R Hero`, `G Front`, `B Depth`, and live `Hole Fill` X-ray; `←`/`→` to switch cards; click or `F` to flip.

---

## Requirements

- **Node.js 18+** (`pnpm` or `npm`) for the WebGL 2 studio
- **[uv](https://docs.astral.sh/uv/)** (Python 3.12) for zero-setup local SAM + Depth Anything V2 & Playwright execution
- **ffmpeg** (only needed for MP4 loop video export)

---

## Repository Structure

```text
parallax-cards-skill/
├── .github/
│   └── workflows/
│       └── deploy-showcase.yml     # Builds & publishes showcase/ to GitHub Pages
├── showcase/                       # Live two-card Parallax Card Studio (Vite + TS)
│   ├── pipeline/                   # Checked-in packer + SAM prompt configs
│   ├── public/cards/               # Untouched source art + packed data.png per card
│   └── src/                        # WebGL 2 studio, shaders, HUD
├── .claude-plugin/
│   ├── plugin.json
│   └── marketplace.json
├── skills/
│   └── parallax-cards/
│       ├── SKILL.md
│       ├── scripts/
│       │   ├── pack_card_data.py
│       │   └── record_loops.py
│       ├── assets/
│       │   └── template/          # Complete data-driven WebGL 2 Vite + TS studio
│       └── references/
│           ├── prompting-sam-masks.md
│           └── shader-and-export-notes.md
├── LICENSE
└── README.md
```

---

## Credits & License

Technique inspired by Justin Finkelman's (`@crtvTeknologist`) open MIT parallax card breakdown ([parallax-cards-jade.vercel.app](https://parallax-cards-jade.vercel.app)).

Released under the [MIT License](./LICENSE).
