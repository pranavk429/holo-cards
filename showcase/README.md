# Parallax Card Studio — Showcase

Two complete collector cards built from flat illustrations with the `parallax-cards` skill: local **SAM ViT-B** + **Depth Anything V2** masks packed into one RGB data PNG per card, rendered live by the bundled **WebGL 2** foil/holo engine.

**Live:** https://pranavk429.github.io/parallax-cards-skill/

| Moonlit Reach | Where Morning Blooms |
| --- | --- |
| ![Moonlit Reach](preview-moonlit.png) | ![Where Morning Blooms](preview-blooms.png) |

| Living close-up reverse | |
| --- | --- |
| ![Close-up reverse face](preview-closeup.png) | Hover to tilt the planes, click (or press `F`) to flip the card, press `←`/`→` to switch cards, and press `1`–`6` to inspect the packed data channels and hole-fill X-ray. |

## Cards

| # | Card | Source art | Close-up anchor | Spark tint |
| --- | --- | --- | --- | --- |
| 001 | **Moonlit Reach** | `public/cards/moonlit-reach/art.png` | `[0.60, 0.265]` | cool moonlit blue |
| 002 | **Where Morning Blooms** | `public/cards/where-morning-blooms/art.png` | `[0.70, 0.315]` | warm sunrise coral |

Source art files are byte-for-byte copies of the originals (`941×1672` PNG). All depth and cut-out data lives separately in each card's `data.png`:

- **R** — hero silhouette (SAM ViT-B)
- **G** — foreground pop-outs (SAM ViT-B)
- **B** — relative depth (Depth Anything V2, near = bright)

## Run Locally

```bash
npm install
npm run dev        # http://localhost:5173
npm run build      # type-check + production build into dist/
npm run preview    # serve dist/
```

The Vite build uses `base: './'` and manifest-relative asset URLs, so `dist/` works at a domain root, under a subpath, or on GitHub Pages.

## Regenerate the Packed Depth Data

The prompt configs used for each card are checked in under `pipeline/`. From `showcase/`:

```bash
uv run --python 3.12 \
  --with torch --with transformers --with pillow --with numpy --with scipy \
  python pipeline/pack_card_data.py \
  public/cards/moonlit-reach/art.png \
  public/cards/moonlit-reach/data.png \
  --config pipeline/moonlit-reach.prompts.json \
  --debug /tmp/debug_moonlit-reach.png \
  --feather 1.6
```

```bash
uv run --python 3.12 \
  --with torch --with transformers --with pillow --with numpy --with scipy \
  python pipeline/pack_card_data.py \
  public/cards/where-morning-blooms/art.png \
  public/cards/where-morning-blooms/data.png \
  --config pipeline/where-morning-blooms.prompts.json \
  --debug /tmp/debug_where-morning-blooms.png \
  --feather 1.6
```

Inspect the 5-panel debug sheets (`Art + prompts | R Hero | G Foreground | B Depth | Packed RGB`) after any prompt change. The packer uses MPS on Apple Silicon, CUDA on NVIDIA, or CPU automatically.

## Deploy

`.github/workflows/deploy-showcase.yml` installs, type-checks, builds, and publishes `showcase/dist/` to GitHub Pages on every push to `main` that touches the showcase. You can also run **Deploy showcase to GitHub Pages** manually from the Actions tab.
