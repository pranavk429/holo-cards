# Prompting SAM + Depth Anything V2 for Clean Parallax Masks

The parallax illusion lives or dies on the quality of `data.png` (`R` = hero subject, `G` = foreground pop-outs, `B` = relative depth). Follow these patterns when authoring `pipeline/<slug>.prompts.json`.

---

## 1. JSON Schema for `pack_card_data.py`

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

- All coordinates in `0.0..1.0` are normalized (`[x, y]` or `[x1, y1, x2, y2]`, origin top-left).
- `mask_idx`: SAM predicts 3 nested masks: `0` = tightest sub-part, `1` = medium object, `2` = whole connected region. Omit to pick highest IoU automatically.
- Multiple `hero_parts` are unioned together (`np.maximum`), then morphologically closed (`binary_closing`) and hole-filled (`binary_fill_holes`). Same for `fg_parts`.

---

## 2. Proven Patterns That Prevent Common Failure Modes

### Pale anime faces & skin get punched out of `R`
- **Why:** SAM often splits dark/colored hair from a bright pale face in a single whole-body prompt.
- **Fix:** Add a dedicated small `hero_parts` box around the face + neck + shoulders with 2–3 `pos` points directly on the cheek, chin, and neck (`mask_idx: 1` or `2`), plus `neg` points just outside the hairline.

### Separate foreground items merge into the hero when prompted together
- **Why:** Putting points on two far-apart foreground props (e.g., a bubble at top-right and a hand at bottom-right) inside ONE SAM prompt forces SAM to grab everything between them.
- **Fix:** Always create **one `fg_parts` entry per distinct foreground object** with its own tight bounding `box` and 1–2 local `neg` points right outside its boundary.

### Dramatic dual-portrait / shadow-twin compositions
- **Why:** Many collector artworks feature a giant background portrait/statue/shadow looming above the main character.
- **Fix:** Keep the giant upper portrait **OUT of `R`** (leave it in the background + Depth Anything `B` channel). Only put the central hero in `R` and the closest props (butterflies, doves, weapons, shards, bubbles, hands, lightning) in `G`. This produces a striking 3–4 plane diorama effect on tilt.

### `depth_hero_threshold` — when to use vs. skip
- **Use** (`0.42–0.46`) only on tight close-up portraits where the character fills ~65–85% of the frame against clean bokeh (Depth Anything V2 cleanly separates hair strands from bokeh).
- **Omit** (`null` / absent) on full-body scenes with busy foregrounds, frames, or ground planes — pure multi-part SAM boxes produce much cleaner silhouettes.

---

## 3. Visual QA Checklist on the Debug Sheet

Always inspect `--debug /tmp/debug_<slug>.png` (5 panels: `Art + prompts | R Hero | G Foreground | B Depth | Packed RGB`):

- [ ] No holes or notches inside the hero's face, torso, limbs, or shoes.
- [ ] No accidental flood-fill into the sky, chandelier, frame, or backdrop.
- [ ] Every foreground pop-out in `G` has a crisp silhouette without grabbing chunks of the hero's face or clothes behind it.
- [ ] Feather radius matches resolution: `1.0–1.2` for `~400px` art, `1.5–2.0` for `700–1200px+` art.
