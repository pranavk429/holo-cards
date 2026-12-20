# Shader, Camera, and Export Architecture Notes

Reference for agents extending or troubleshooting the bundled WebGL 2 engine (`src/gl/`).

---

## 1. Premultiplied Visibility Pyramids (`layerBuilder.ts` + `revealed()`)

Sampling `textureLod(uArt, uv, 3.6)` directly from the raw image causes foreground subject colors (hair, clothing, props) to bleed into disoccluded background gaps when tilting.

Instead, `layerBuilder.ts` builds two client-side RGBA textures from `art` + `data.png` with a small mask dilation (`~2–4 px`):
- **`uDistant`**: `alpha = 0` wherever `max(R, G)` covers the image.
- **`uMiddle`**: `alpha = 0` wherever `G` covers the image.

Both upload with `gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL = 1` and `gl.generateMipmap(gl.TEXTURE_2D)`. In `shaders.ts`, `revealed(layer, uv)` walks coarse-to-fine mip levels (`8.5 → 1.0`) and unpremultiplies (`avg.rgb / max(0.002, avg.a)`), pulling pure background or hero paint into vacated holes with zero color halo.

---

## 2. DPR & Browser Zoom Safety (`cardRenderer.ts`)

Two subtle WebGL bugs break card centering on Retina Macs or zoomed-out browser tabs if violated:
1. **Never fix `FOCAL` in raw pixels while scaling `uPaperWidth` by DPR.** All camera, ray, shadow, and flare math runs in canonical studio units (`STUDIO_HEIGHT = 1350`, `uStudioSize = [1350 * aspect, 1350]`).
2. **Never pass `canvas.width` / `canvas.height` directly to `gl.viewport()`.** At extreme browser zoom-out (e.g., 33%), `cssW * dpr` can exceed Chrome's `MAX_VIEWPORT_DIMS` or `4096` drawing buffer cap, causing Chrome to silently clamp `drawingBufferWidth` and shove the card into the top-right quadrant. Always cap backing-store pixels (`<= 4.2M px`, `<= 4096`) and pass `gl.drawingBufferWidth` / `gl.drawingBufferHeight` to `gl.viewport()`.

---

## 3. 4-Frequency Enamel Foil & Exact Loop Periodicity

The foil sheen is keyed to the same `uAngle` tilt vector that drives parallax:

```glsl
float v = 0.79 * p.x + 0.52 * p.y - 0.695
        + 0.93 * uAngle.x - 0.42 * uAngle.y + 0.12 * sin(uPhase);
```

Four optical layers combine with shadow-preserving `(1.0 - ink * 0.77)`:
1. Broad satin band: `gauss(v * 4.1)`
2. Knife-edge gloss specular: `gauss((v - 0.117) * 30.0)`
3. Secondary chromatic dispersion: `gauss(6.5 * (v + 0.54))`
4. Rotated `37×37` micro-fleck lattice with 4-point cross starbursts (`burst()`) on the brightest 15% of facets (`seed > 0.85`).

**Loop safety:** Every time-varying term in `shaders.ts` uses exact integer multiples of `uPhase ∈ [0, 2π)` (including `floatingMotes` wrapping `mod(tile.y, 6.0)` across `6.0 * (uPhase / TAU)`). Keep any new shader animation strictly `2π`-periodic so frame `0` and frame `N-1` loop seamlessly.

---

## 4. Social Video Export (`record_loops.py`)

- **Why `1080×1350` (4:5):** X/Twitter and Instagram timeline players pillarbox tall `9:16` videos with black sidebars. Native `4:5` fills the video player edge-to-edge on both desktop and mobile.
- **Full-card framing:** Keep `maxCardH = studioH * 0.86`, `maxCardW = studioW * 0.84` so the entire 3D card (head-to-toe, all 4 rounded corners, thin double-hairline foil lip, extruded cardstock edge, and corner flares) remains visible at peak tilt.
- **Backdrop:** `uExportMode = 1` renders a softly breathing, saturated mip-blur pulled from the card's own artwork plus a floating 3D drop shadow — eliminating both dead `#000` black voids and harsh `#fff` backgrounds.
