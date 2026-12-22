# Tier-2 Mask Refinement Guide (Gridded SlimSAM + Legacy SAM ViT-B)

In v2, `parallax.py build` handles ~90% of cards automatically via **BiRefNet-lite ONNX + Depth Anything V2 Small ONNX** fusion (zero face holes, crisp hair strands, automatic depth-based foreground pop-outs, and automatic metadata).

Use this reference **only** when the gridded debug sheet (`debug_<slug>.png`) shows a card needs surgical foreground pop-outs (`G`) or hero edits (`R`).

---

## 1. Fast CLI Refinement (Recommended — Uses Cached Depth/Matte + SlimSAM ONNX)

Read exact normalized `[0..1]` box coordinates directly off the `0.1–0.9` ruler grid printed on Panel 1 of `debug_<slug>.png`, then run:

```bash
# Snap specific foreground props (flower, weapon, bubble, held box, hands) into G:
uv run "<SKILL_DIR>/scripts/parallax.py" refine <slug> --out <studio_dir> \
  --clear-fg \
  --fg-box x1,y1,x2,y2 \
  --fg-box x1,y1,x2,y2

# Add a missed limb/wing to R or subtract a giant background statue/portrait from R:
uv run "<SKILL_DIR>/scripts/parallax.py" refine <slug> --out <studio_dir> \
  --hero-add-box x1,y1,x2,y2 \
  --hero-sub-box x1,y1,x2,y2

# Override reverse close-up face anchor or card title:
uv run "<SKILL_DIR>/scripts/parallax.py" refine <slug> --out <studio_dir> \
  --closeup 0.50,0.32 --title "Custom Title"
```

- SlimSAM vision embeddings are cached in `<studio_dir>/.parallax-cache/<slug>.sam.npz` so repeat tweaks run in ~1–2 seconds without re-running BiRefNet or Depth Anything V2.
- Pass `--video` on `refine` to immediately re-export the updated MP4 + 3-frame verify sheet.

---

## 2. Full Multi-Part Prompt JSON (`--prompts config.json`)

For ultra-complex collector artworks (e.g., 5+ overlapping foreground props + intricate dual-portrait masking), `parallax.py refine --prompts <slug>.prompts.json` supports the exact V1 JSON schema:

```json
{
  "hero_parts": [
    {
      "name": "character_body",
      "box": [0.15, 0.15, 0.85, 0.90],
      "pos": [[0.50, 0.35], [0.50, 0.55], [0.45, 0.75]],
      "neg": [[0.18, 0.20], [0.82, 0.20]],
      "mask_idx": 2
    }
  ],
  "depth_hero_threshold": null,
  "fg_parts": [
    {
      "name": "floating_prop",
      "box": [0.20, 0.28, 0.42, 0.42],
      "pos": [[0.31, 0.35]],
      "neg": [[0.22, 0.30], [0.40, 0.40]],
      "mask_idx": 1
    }
  ]
}
```

- `mask_idx`: `0` = tightest sub-part, `1` = medium object, `2` = whole connected region (omit for highest IoU).
- Always create **one `fg_parts` entry per distinct foreground object** with its own tight box so SAM never bridges two far-apart props.
- For **dual-portrait / giant background shadow** art, keep the giant upper portrait **OUT of `R`** (leave it in the background + Depth Anything `B` channel).

---

## 3. Legacy Full SAM ViT-B Fallback (`pack_card_data.py`)

If an edge-case artwork specifically requires full `facebook/sam-vit-base` (PyTorch), `scripts/pack_card_data.py` is still bundled and now caches `get_image_embeddings()` once per image (5–7× faster than v1).
