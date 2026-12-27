---
name: holo-cards
description: Turn artwork into interactive 3D holographic trading cards with foil, parallax, a choice of backgrounds and shareable MP4 loops. Use for holo cards, TCG artwork, card viewers, adding or refining a card, or exporting a card for social media.
metadata:
  author: pranavk429
  version: "3.0.0"
  license: MIT
---

# Holo Cards

Deliver the finished card. The only viewer controls are the artwork and white background swatches and a clearly visible, persistent **Share** button. Keep the exported videos free of interface elements.

## Build and serve

Run the bundled CLI with all requested images in one batch. For a single image with a machine-generated filename, add a short human-readable `--slug` and `--title`. Use a dedicated output folder.

```bash
uv run "<SKILL_DIR>/scripts/holo.py" build <image> --out ./holo-studio
uv run "<SKILL_DIR>/scripts/holo.py" serve --out ./holo-studio --port 5174
```

- Use an available port, verify the server responds, and give the user the working local link. For a batch, link each card with `?card=<slug>`. Serve or deploy only `dist/`. Publish externally only on request.
- The viewer starts with an artwork-matched background and remembers a switch to white. Preserve tilt, tap to flip, and the foil effect. Never hide Share on idle or require hover to discover it.
- Build and refine prepare four six-second 60 fps MP4s per card. Feed is 1080×1350 and Story/Reel is 1080×1920, each with both backgrounds. Share passes the selected file to the device or offers a download. Use the current background for direct file links. Never share localhost as a public URL.
- Check that the four videos exist. If missing, run `holo.py doctor`, resolve missing ffmpeg or OpenGL where possible, and retry. Report any remaining limitation. Use `--no-video` only for an explicitly requested viewer-only build. Use `--with-source` for editable Vite/TypeScript source.
- Never generate, display, attach, or link RGB maps, separate layer images, inspection sheets, or diagnostic controls. Do not add channel shortcuts, telemetry, sliders, technical captions, or debug panels. The renderer reads a binary surface internally. Keep it and all working files out of the response.

## Check the finished result

Inspect the rendered card or sample the actual videos at rest and peak tilt. Check that all four corners remain in frame, the subject moves together, and the loop returns smoothly. Check Share at rest, both backgrounds, and the selected download. Keep the reply focused on the viewer and requested media.

Preserve the source pixels. If the finished card shows a visible problem, use `holo.py refine <slug> --out ./holo-studio` with targeted options from [the refinement guide](references/prompting-sam-masks.md). Base normalized coordinates on the original artwork. Keep attached limbs and clothing together. Check the finished card again after each pass, up to two passes.

## Existing projects

- To add cards, run `build` again with the same output directory and distinct slugs.
- To keep refinements from a v2 studio, use `holo.py upgrade --source <old-studio> --out <new-empty-directory>`. Serve the new output.
- For a separate custom export use `holo.py export --out ./holo-studio --cards <slug> --height 1920 --background white --export-dir ./exports`. The default is an artwork-matched feed export.
- For renderer maintenance see [shader and export notes](references/shader-and-export-notes.md).
