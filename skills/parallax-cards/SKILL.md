---
name: parallax-cards
description: >
  Turn any flat image or artwork into an interactive 3D holographic WebGL 2 parallax
  trading card and seamless 60fps loop video using local SAM + Depth Anything V2 —
  with zero manual Photoshop layer cutting. Activate whenever the user shares one or
  more images and asks to "make a parallax card", "turn this into a holographic trading
  card", "create a 3D foil card", "add parallax depth to this image", "make a TCG card
  from this art", "build a parallax card viewer", or "export a looping card video".
  Also activate when adding more cards to an existing Parallax Card Studio project.
  DO NOT use for generic CSS hover tilt cards without depth segmentation, 3D model
  rigging, or standard photo editing.
metadata:
  author: pranavk429
  version: 1.0.0
  license: MIT
---

# Parallax Cards

Build physical-feeling 3D holographic trading cards from flat artwork without cutting a single layer by hand. One flat image goes in; local **SAM ViT-B** + **Depth Anything V2** pack a single RGB data PNG; a bundled **WebGL 2** shader renders premultiplied mip-pyramid hole fill, extruded 3D card thickness, 4-frequency enamel foil with starburst flecks, corner lens flares, a living close-up reverse face, and optional `1080×1350` (4:5) 60 fps loop videos ready for X/Instagram.

All bundled paths below are relative to this skill's directory (`<SKILL_DIR>`).

---

## Core Workflow

### Step 1 — Scaffold the WebGL 2 Studio (once per project)

Check whether the target workspace already contains `src/gl/cardRenderer.ts` and `public/cards/cards.json`.
If not, copy the bundled template verbatim so you never re-introduce shader, DPR, or viewport bugs:

```bash
cp -R "<SKILL_DIR>/assets/template/." ./
mkdir -p pipeline
cp "<SKILL_DIR>/scripts/pack_card_data.py" "<SKILL_DIR>/scripts/record_loops.py" ./pipeline/
```

Install the lightweight frontend dependencies (Vite + TypeScript only):

```bash
pnpm install   # or: npm install
```

*(If `pnpm` v10+ ignores `esbuild` build scripts, run `./node_modules/.bin/tsc --noEmit && ./node_modules/.bin/vite build` directly or approve `esbuild`.)*

---

### Step 2 — Inspect Each Source Image & Copy Untouched

For every image the user provides:
1. Inspect the image visually (view/read the image file) and note its pixel dimensions (`width`, `height`, `aspect = width / height`).
2. Copy the **exact unmodified source image** into `public/cards/<slug>/art.<ext>` (never repaint, crop, or recompress the original pixels).
3. Identify the **3 depth planes** visually before writing prompts:
   - **Background** (recedes): sky, walls, bokeh, giant distant portraits, scenery.
   - **Hero (`R` channel — SAM)**: primary character/subject silhouette.
   - **Foreground pop-out (`G` channel — SAM)**: 1–6 crisp foreground elements closest to the viewer (held props, flowers, bubbles, flying doves, glass shards, foreground hands, ribbons, weapons, orbs).
   - **Continuous depth (`B` channel — Depth Anything V2)**: automatic relative depth ramp.

Read `<SKILL_DIR>/references/prompting-sam-masks.md` for exact prompt patterns that prevent holes, face cutouts, and background bleed.

---

### Step 3 — Generate & Visually Verify Packed RGB Data PNGs

If the user provides **2 or more images**, delegate one parallel subagent per card so mask generation and visual inspection happen concurrently without file conflicts (each subagent owns only `pipeline/<slug>.prompts.json` and `public/cards/<slug>/data.png`).

For each card:
1. Write `pipeline/<slug>.prompts.json` with tight `hero_parts` and `fg_parts` box + point prompts in normalized `[0..1]` coordinates.
2. Run the local packer via `uv` (uses MPS on Apple Silicon, CUDA on NVIDIA, or CPU automatically; casts float64 tensors to float32 for MPS safety):

```bash
uv run --python 3.12 \
  --with torch --with transformers --with pillow --with numpy --with scipy \
  python pipeline/pack_card_data.py \
  public/cards/<slug>/art.<ext> \
  public/cards/<slug>/data.png \
  --config pipeline/<slug>.prompts.json \
  --debug /tmp/debug_<slug>.png \
  --feather 1.5
```

*(Use `--feather 1.1` for small `400px` images and `--feather 1.6–2.0` for `1000px+` lossless art. Pass `--cpu` only if GPU memory contention occurs.)*

3. **Mandatory visual check:** Inspect `/tmp/debug_<slug>.png`. Verify:
   - `R` covers the full hero cleanly with no cutout holes on pale faces/skin and no background flood-fill.
   - `G` isolates only true foreground pop-outs cleanly.
   - `B` has a smooth near-to-far depth gradient.
4. If any mask has holes, clipped limbs, or bleed, refine `pipeline/<slug>.prompts.json` and re-run once, then re-inspect the debug sheet.

---

### Step 4 — Register Cards in `public/cards/cards.json`

Add each card entry to `public/cards/cards.json` (no TypeScript edits required):

```json
{
  "defaultCard": "my-card",
  "cards": [
    {
      "id": "my-card",
      "title": "Card Title",
      "subtitle": "SAM ViT-B + Depth Anything V2 · 736×1104 lossless PNG · enamel foil",
      "series": "Series I",
      "number": "No. 001",
      "rarity": "Holographic Foil",
      "artUrl": "/cards/my-card/art.png",
      "dataUrl": "/cards/my-card/data.png",
      "aspect": 0.6667,
      "closeupAnchor": [0.50, 0.34],
      "glintPoints": [
        [0.48, 0.28],
        [0.52, 0.50],
        [0.65, 0.36]
      ],
      "sparkColor": [0.45, 0.86, 1.0]
    }
  ]
}
```

- `closeupAnchor`: normalized `[x, y]` of the face/focal detail shown on the flipped reverse face.
- `glintPoints`: 3 normalized `[x, y]` highlight coordinates (eyes, gems, metallic accents).
- `sparkColor`: normalized `[r, g, b]` in `[0..1]` for drifting ambient motes and export backdrop tint.

---

### Step 5 — Build, Verify, and Preview

1. Typecheck and build:

```bash
./node_modules/.bin/tsc --noEmit && ./node_modules/.bin/vite build
```

2. Visually verify the rendered card(s) in headless Chromium (zero console/shader errors, card dead-center at `1440×900` with `device_scale_factor=2`, full head-to-toe visibility).
3. Start the local dev server when the user wants to interact with the cards:

```bash
./node_modules/.bin/vite --port 5173 --host 127.0.0.1
```

---

### Step 6 — Export Seamless 60 fps Social Loop Videos (When Requested)

When the user asks for loop videos to post on X/Twitter, Instagram, or TikTok:

1. Build `dist/` first (`./node_modules/.bin/vite build`).
2. Run the deterministic 60 fps loop recorder (defaults to `1080×1350` 4:5 native portrait feed ratio, 6.0 s = 360 frames, H.264 `yuv420p` `bt709` `+faststart`, full 3D card over a lush color-matched ambient blur backdrop — zero HUD, zero black/white pillarbox bars):

```bash
uv run --python 3.12 --with playwright \
  python pipeline/record_loops.py \
  --project . \
  --out-dir ~/Downloads/parallax-cards \
  --fps 60 --duration 6.0 --width 1080 --height 1350
```

3. **Mandatory visual verification:** Extract frame `0`, peak-tilt frame `90`, and frame `359` into a contact sheet via `ffmpeg` and inspect visually to confirm:
   - The **entire physical 3D card** (head-to-toe + all 4 corners + foil lip) is visible — never zoomed/cropped into torsos.
   - Zero HUD, zero black/white bars, and frame `0` matches frame `359` seamlessly.

---

## Critical Rules (Never Violate)

- **Never modify source art pixels.** All depth/mask data lives exclusively in `data.png` (`R` = hero, `G` = foreground, `B` = depth).
- **Always inspect debug sheets before shipping masks.** Blind SAM prompts frequently drop pale faces or grab background regions.
- **Never skip premultiplied visibility pyramids.** `src/gl/layerBuilder.ts` punches out `R` and `G` client-side so `revealed()` fills disoccluded holes purely from background neighbors without foreground color halos.
- **Never hardcode raw pixel camera/viewport sizes.** Keep the canonical studio-unit camera (`STUDIO_HEIGHT = 1350`) and `gl.drawingBufferWidth` / `gl.drawingBufferHeight` clamping in `cardRenderer.ts` intact so HiDPI Retina displays and zoomed-out browsers never clip or shift off-center.
- **Never zoom/overscan export videos past the card silhouette.** Always keep the entire 3D card visible inside `1080×1350` (4:5) over the art-matched ambient backdrop so X/Twitter fills the player edge-to-edge without black pillarboxes.

Read `<SKILL_DIR>/references/shader-and-export-notes.md` before modifying any WebGL 2 shader or camera math.
