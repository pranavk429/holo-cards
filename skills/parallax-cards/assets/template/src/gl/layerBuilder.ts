/**
 * Builds premultiplied RGBA visibility textures from untouched art + packed RGB data PNG.
 *
 * - `distant`: art with hero (R) and foreground (G) punched out (alpha = 0 where covered).
 *   When uploaded with UNPACK_PREMULTIPLY_ALPHA_WEBGL + generateMipmap, the shader's
 *   mip-pyramid walk fills disoccluded holes purely from nearest background pixels
 *   with zero foreground color bleeding.
 *
 * - `middle`: art with foreground pop-out (G) punched out (alpha = 0 where covered).
 *   Lets the foreground flower / bubble float cleanly off the hero without leaving
 *   any ghost halo behind it.
 */
export interface VisibilityPyramids {
  distant: HTMLCanvasElement;
  middle: HTMLCanvasElement;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/**
 * Dilates a single-channel [0..1] mask slightly by a small box radius so soft dark/bright
 * anti-aliased fringe pixels along subject edges are also excluded from background fill.
 */
function dilateMask(src: Float32Array, w: number, h: number, radius: number): Float32Array {
  if (radius <= 0) return src;
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);

  // Horizontal max pass
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let m = 0;
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(w - 1, x + radius);
      for (let k = x0; k <= x1; k++) {
        const v = src[row + k];
        if (v > m) m = v;
      }
      tmp[row + x] = m;
    }
  }

  // Vertical max pass
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(h - 1, y + radius);
    for (let x = 0; x < w; x++) {
      let m = 0;
      for (let k = y0; k <= y1; k++) {
        const v = tmp[k * w + x];
        if (v > m) m = v;
      }
      out[y * w + x] = m;
    }
  }
  return out;
}

export function buildVisibilityPyramids(
  artImg: HTMLImageElement,
  dataImg: HTMLImageElement,
): VisibilityPyramids {
  const w = artImg.naturalWidth;
  const h = artImg.naturalHeight;

  const artCanvas = document.createElement('canvas');
  artCanvas.width = w;
  artCanvas.height = h;
  const artCtx = artCanvas.getContext('2d', { willReadFrequently: true });
  if (!artCtx) throw new Error('2D canvas context unavailable.');
  artCtx.drawImage(artImg, 0, 0, w, h);
  const artPixels = artCtx.getImageData(0, 0, w, h).data;

  const dataCanvas = document.createElement('canvas');
  dataCanvas.width = w;
  dataCanvas.height = h;
  const dataCtx = dataCanvas.getContext('2d', { willReadFrequently: true });
  if (!dataCtx) throw new Error('2D canvas context unavailable.');
  dataCtx.drawImage(dataImg, 0, 0, w, h);
  const dataPixels = dataCtx.getImageData(0, 0, w, h).data;

  const total = w * h;
  const heroAndFg = new Float32Array(total);
  const fgOnly = new Float32Array(total);

  for (let i = 0; i < total; i++) {
    const o = i * 4;
    const r = dataPixels[o] / 255;
    const g = dataPixels[o + 1] / 255;
    heroAndFg[i] = Math.max(r, g);
    fgOnly[i] = g;
  }

  // Expand punch-out slightly (~2–3 px scaled by image width) to eliminate edge color bleed
  const dilatePx = Math.max(2, Math.round(w / 260));
  const dilatedHero = dilateMask(heroAndFg, w, h, dilatePx);
  const dilatedFg = dilateMask(fgOnly, w, h, Math.max(2, Math.round(w / 280)));

  const distantCanvas = document.createElement('canvas');
  distantCanvas.width = w;
  distantCanvas.height = h;
  const distantCtx = distantCanvas.getContext('2d');
  if (!distantCtx) throw new Error('2D canvas context unavailable.');
  const distantImgData = distantCtx.createImageData(w, h);
  const dstD = distantImgData.data;

  const middleCanvas = document.createElement('canvas');
  middleCanvas.width = w;
  middleCanvas.height = h;
  const middleCtx = middleCanvas.getContext('2d');
  if (!middleCtx) throw new Error('2D canvas context unavailable.');
  const middleImgData = middleCtx.createImageData(w, h);
  const dstM = middleImgData.data;

  for (let i = 0; i < total; i++) {
    const o = i * 4;
    const r = artPixels[o];
    const g = artPixels[o + 1];
    const b = artPixels[o + 2];

    const alphaDist = 1 - smoothstep(0.08, 0.42, dilatedHero[i]);
    const alphaMid = 1 - smoothstep(0.08, 0.42, dilatedFg[i]);

    dstD[o] = r;
    dstD[o + 1] = g;
    dstD[o + 2] = b;
    dstD[o + 3] = Math.round(alphaDist * 255);

    dstM[o] = r;
    dstM[o + 1] = g;
    dstM[o + 2] = b;
    dstM[o + 3] = Math.round(alphaMid * 255);
  }

  distantCtx.putImageData(distantImgData, 0, 0);
  middleCtx.putImageData(middleImgData, 0, 0);

  return { distant: distantCanvas, middle: middleCanvas };
}
