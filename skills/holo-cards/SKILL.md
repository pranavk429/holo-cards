---
name: holo-cards
description: >
  Turn any flat image or artwork into an interactive 3D holographic WebGL 2 trading
  card and seamless 60fps 4:5 loop video using local ONNX BiRefNet-lite + Depth
  Anything V2 + SlimSAM — with zero manual Photoshop layer cutting, zero
  node_modules, and zero coordinate guessing. Activate whenever the user shares one
  or more images and asks to "make a holo card", "turn this into a holographic
  trading card", "create a 3D foil card", "make a parallax card", "add depth to
  this image", "make a TCG card from this art", "build a holographic card viewer",
  or "export a looping card video". Also activate when adding more cards to an
  existing Holo Card Studio project. DO NOT use for generic CSS hover tilt cards
  without depth segmentation, 3D model rigging, or standard photo editing.
metadata:
  author: pranavk429
  version: 2.0.0
  license: MIT
---

# Holo Cards (v2)

Turn flat artwork into physical-feeling 3D holographic WebGL 2 trading cards and seamless `1080×1350` (4:5) 60fps loop videos in **one command**.

- **Zero-prompt matting & depth:** Local ONNX **BiRefNet-lite** (hair-strand alpha, zero pale-face cutouts) + **Depth Anything V2 Small** pack `data.png` (`R` = hero, `G` = foreground pop-out, `B` = continuous depth) while leaving source art pixels untouched.
- **Zero-build studio:** Copies a pre-built 54 KB static WebGL 2 bundle (GPU FBO visibility pyramids + early-out 4-frequency enamel foil shader). No `pnpm install`, no `node_modules`, no `vite build`.
- **Native GPU export:** Offscreen OpenGL renders both 3-angle verification previews and 60fps H.264 loop MP4s directly to `ffmpeg` (~3–4s/card, ~135 MB RAM) without Chromium.

All paths below use `<SKILL_DIR>` = this skill's directory.

---

## Workflow (2 Steps)

### Step 1 — Build Card(s) in One Command

Run `holo.py build` with **all** user images in a single invocation (models load once per batch; never spawn separate subagents per image). Add `--video` whenever the user wants loop MP4s:

```bash
uv run "<SKILL_DIR>/scripts/holo.py" build <image1> [image2 ...] \
  --out ./holo-studio \
  [--slug my-card --title "Card Title"] \
  [--video --export-dir ~/Downloads/holo-cards]
```

*(Always pass a short human-readable `--slug` and `--title` when input filenames are UUIDs or generic names like `image.png`.)*

What this automatically does and reports as JSON on stdout:
1. Scaffolds the 54 KB static WebGL 2 studio in `--out` (pass `--with-source` only if the user explicitly wants editable Vite/TypeScript source).
2. Copies untouched source art into `cards/<slug>/art.<ext>` and packs `cards/<slug>/data.png`.
3. Auto-extracts `aspect`, `closeupAnchor`, 3 `glintPoints`, and `sparkColor`, and registers every card in `cards/cards.json`.
4. Saves `.holo-debug/debug_<slug>.png` (5 panels + `0.1–0.9` coordinate ruler grid) and `.holo-debug/preview_<slug>.png` (3-angle GPU render).
5. If `--video`: exports `1080×1350` 60fps H.264 MP4(s) + 3-frame (`0`, `90`, `359`) verify sheet(s).

*(Use `--fast` only when the user asks for rapid drafts; default uses full FP16 BiRefNet-lite + Depth Anything V2 for maximum quality.)*

---

### Step 2 — Visually Inspect & Refine Only If Needed

1. **Mandatory visual check:** View `debug_sheet` and `preview_sheet` (plus `verify_sheet` if `--video`) from the JSON output. Confirm:
   - `R` cleanly covers the full hero (no pale-face holes, no background bleed; for dual-portrait collages where `R` grabbed giant background faces, isolate the central character with `--hero-only-box x1,y1,x2,y2`).
   - `G` never slices across a character's body, dress, head, or limbs (keep each character intact on `R`; use `G` only for detached foreground props or cleanly separated foreground items).
   - `preview_sheet` / `verify_sheet` shows the entire 3D card (all 4 corners + foil lip + ambient art-blur backdrop, zero black/white bars, Frame `0` matches Frame `359`).
2. **If `qa.status == "PASS"` and visuals look clean:** Done. Skip refinement.
3. **If a foreground prop should pop out cleanly in `G` or hero `R` needs a surgical fix:** Read exact `[0..1]` box coordinates directly off the `0.1–0.9` grid in Panel 1 of `debug_<slug>.png` and run one `refine` command (uses cached depth/matte + SlimSAM ONNX):

```bash
uv run "<SKILL_DIR>/scripts/holo.py" refine <slug> --out ./holo-studio \
  --clear-fg \
  --fg-box x1,y1,x2,y2 \
  [--hero-only-box x1,y1,x2,y2] \
  [--hero-add-box x1,y1,x2,y2] \
  [--hero-sub-box x1,y1,x2,y2] \
  [--closeup x,y] \
  [--video]
```

Re-inspect the updated `debug_sheet` and `preview_sheet` once.

---

### Step 3 — Serve or Export Later (When Requested)

- **Interactive local viewer** (no Node/Vite needed):
  ```bash
  uv run "<SKILL_DIR>/scripts/holo.py" serve --out ./holo-studio --port 5173
  ```
- **Export videos later** for already-built cards:
  ```bash
  uv run "<SKILL_DIR>/scripts/holo.py" export --out ./holo-studio --export-dir ~/Downloads/holo-cards
  ```
- **Environment check:** `uv run "<SKILL_DIR>/scripts/holo.py" doctor`

---

## Critical Rules (Never Violate)

- **Never modify source art pixels.** All mask/depth data lives solely in `data.png`.
- **Always visually inspect `debug_sheet` and `preview_sheet`** (and `verify_sheet` for videos) before reporting completion.
- **Stay strictly inside `holo.py` (max 2 `refine` calls per card).** Never install extra ML libraries (`rembg`, `opencv`, `torch`), never download alternate models, and never write ad-hoc crop/overlay scripts — `debug_<slug>.png` and `preview_<slug>.png` already provide everything needed.
- **Never skip GPU visibility pyramids or overscan export framing.** The full 3D card (head-to-toe + all 4 corners + thin foil lip) must stay visible inside `1080×1350` (4:5) over the ambient art-blur backdrop.
- **Keep multi-card builds in a single `holo.py build` call** so ONNX models load once instead of competing for memory.

For multi-part JSON prompts or legacy SAM ViT-B fallback, read `<SKILL_DIR>/references/prompting-sam-masks.md`.
For WebGL 2 shader/camera internals, read `<SKILL_DIR>/references/shader-and-export-notes.md`.
