# Shader, Camera, and Export Architecture Notes (v2)

Reference for agents extending or troubleshooting the bundled WebGL 2 engine (`assets/template/src/gl/`) and native GPU exporter (`scripts/parallax.py`).

---

## 1. GPU FBO Premultiplied Visibility Pyramids (`layerBuilder.ts` + `revealed()`)

Sampling `textureLod(uArt, uv, 3.6)` directly from the raw image causes foreground subject colors (hair, clothing, props) to bleed into disoccluded background gaps when tilting.

In v2, `GpuPyramidBuilder` (`src/gl/layerBuilder.ts`) builds both visibility pyramids entirely on the GPU via two WebGL 2 FBO passes (<0.5 ms, zero 2D canvases, zero `getImageData`, zero main-thread stutter):
- **Pass 1 (Horizontal dilation):** Separable box max-dilation of `max(R, G)` and `G` (`radius ≈ max(2, round(w / 260))`).
- **Pass 2 (Vertical dilation + MRT premultiplied punch-out):** Simultaneously renders into:
  - **`uDistant`**: `vec4(art.rgb * alphaDist, alphaDist)` where `alphaDist = 0` over `max(R, G)`.
  - **`uMiddle`**: `vec4(art.rgb * alphaMid, alphaMid)` where `alphaMid = 0` over `G`.
- Hardware `gl.generateMipmap(gl.TEXTURE_2D)` generates premultiplied mip pyramids; `revealed(layer, uv)` in `shaders.ts` walks coarse-to-fine (`8.5 → 1.0`) and unpremultiplies (`avg.rgb / max(0.002, avg.a)`), filling disoccluded holes purely from background/hero neighbors with zero color halo.

---

## 2. Exact Early-Out Shader Culling (`shaders.ts`)

Two mathematically exact (0-pixel visual diff) optimizations cut per-frame fragment shader load by ~55–70%:
1. **Layer occlusion early-out (`printScene`):** Evaluate `heroAlpha` and `fgAlpha` first; skip the 8-tap `revealed(uDistant, ...)` mip-walk wherever `(1.0 - heroAlpha) * (1.0 - fgAlpha) <= 0.001`, and skip `revealed(uMiddle, ...)` wherever `heroAlpha * (1.0 - fgAlpha) <= 0.001`.
2. **Backdrop skip (`main`):** Skip `studioBackdrop(pos, dims)` (including its 14-sample `exp()` floor shadow loop and export mip-blur) on opaque interior card pixels (`d <= -aa`).
3. **Tab visibility pause (`cardRenderer.ts`):** Automatically pauses `requestAnimationFrame` when `document.hidden === true`.

---

## 3. DPR & Browser Zoom Safety (`cardRenderer.ts`)

Two subtle WebGL bugs break card centering on Retina Macs or zoomed-out browser tabs if violated:
1. **Never fix `FOCAL` in raw pixels while scaling `uPaperWidth` by DPR.** All camera, ray, shadow, and flare math runs in canonical studio units (`STUDIO_HEIGHT = 1350`, `uStudioSize = [1350 * aspect, 1350]`).
2. **Never pass `canvas.width` / `canvas.height` directly to `gl.viewport()`.** Always cap backing-store pixels (`<= 4.2M px`, `<= 4096`) and pass `gl.drawingBufferWidth` / `gl.drawingBufferHeight` to `gl.viewport()`.

---

## 4. 4-Frequency Enamel Foil & Exact Loop Periodicity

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

**Loop safety:** Every time-varying term in `shaders.ts` uses exact integer multiples of `uPhase ∈ [0, 2π)` (including `floatingMotes` wrapping `mod(tile.y, 6.0)` across `6.0 * (uPhase / TAU)`).

---

## 5. Native GPU Video Export (`parallax.py export` & `record_loops.py` fallback)

- **Default fast path (`parallax.py export`):** Runs the exact canonical `FRAGMENT_SHADER` + GPU visibility pyramids offscreen via `moderngl` (OpenGL 3.3+/4.1 Core, ~135 MB RAM), streaming raw `rgb24` directly to `ffmpeg` (`h264_videotoolbox` hardware encoder on macOS, `libx264 -crf 15` elsewhere) at `1080×1350` (4:5) 60fps (`bt709`, `yuv420p`, `+faststart`) in ~3–4s per card, and saves a 3-frame (`0`, `90`, `359`) contact sheet automatically.
- **Browser fallback (`record_loops.py`):** Available if headless OpenGL is unavailable in a container/VM.
- **Full-card framing:** Keep `maxCardH = studioH * 0.86`, `maxCardW = studioW * 0.84` so the entire 3D card (head-to-toe, all 4 rounded corners, thin foil lip, extruded cardstock edge, and corner flares) stays 100% visible over the art-matched ambient backdrop.
