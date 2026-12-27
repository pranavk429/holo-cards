# Refining a card

Use these options only if the finished card shows unwanted movement or a missing detail. Read positions from the original artwork. Divide x by its width and y by its height, using the top left as the origin. Each box is left, top, right, bottom.

```bash
# Separate a detached foreground object:
uv run "<SKILL_DIR>/scripts/holo.py" refine <slug> --out <studio_dir> \
  --clear-fg \
  --fg-box x1,y1,x2,y2 \
  --fg-box x1,y1,x2,y2

# Restore a missed limb or exclude a background portrait:
uv run "<SKILL_DIR>/scripts/holo.py" refine <slug> --out <studio_dir> \
  --hero-add-box x1,y1,x2,y2 \
  --hero-sub-box x1,y1,x2,y2

# Override reverse close-up face anchor or card title:
uv run "<SKILL_DIR>/scripts/holo.py" refine <slug> --out <studio_dir> \
  --closeup 0.50,0.32 --title "Custom Title"
```

- SlimSAM vision embeddings are cached in `<studio_dir>/.holo-cache/<slug>.sam.npz` so repeat tweaks run in ~1–2 seconds without re-running BiRefNet or Depth Anything V2.
- Refine refreshes the four downloads automatically. Check the finished motion.

---

## Multi-part prompt JSON (`--prompts config.json`)

For ultra-complex collector artworks (e.g., 5+ overlapping foreground props + intricate dual-portrait masking), `holo.py refine --prompts <slug>.prompts.json` supports the exact V1 JSON schema:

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
- For **dual-portrait / giant background shadow** art, keep the distant portrait in the background using `--hero-only-box` around the main figure.

---
