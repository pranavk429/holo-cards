import {
  FRAME_MODE_INDEX,
  type CardAsset,
  type CardParams,
  VIEW_MODE_INDEX,
} from '../types/card';
import { GpuPyramidBuilder } from './layerBuilder';
import { FRAGMENT_SHADER, VERTEX_SHADER } from './shaders';

interface Uniforms {
  uArt: WebGLUniformLocation | null;
  uData: WebGLUniformLocation | null;
  uDistant: WebGLUniformLocation | null;
  uMiddle: WebGLUniformLocation | null;
  uAngle: WebGLUniformLocation | null;
  uPhase: WebGLUniformLocation | null;
  uTime: WebGLUniformLocation | null;
  uParallax: WebGLUniformLocation | null;
  uFoil: WebGLUniformLocation | null;
  uViewMode: WebGLUniformLocation | null;
  uFrameMode: WebGLUniformLocation | null;
  uTheme: WebGLUniformLocation | null;
  uExportMode: WebGLUniformLocation | null;
  uStudioSize: WebGLUniformLocation | null;
  uAxes: WebGLUniformLocation | null;
  uAxis: WebGLUniformLocation | null;
  uPaperWidth: WebGLUniformLocation | null;
  uCardAspect: WebGLUniformLocation | null;
  uRise: WebGLUniformLocation | null;
  uFlares: WebGLUniformLocation | null;
  uCloseupAnchor: WebGLUniformLocation | null;
  uGlintA: WebGLUniformLocation | null;
  uGlintB: WebGLUniformLocation | null;
  uGlintC: WebGLUniformLocation | null;
  uSparkColor: WebGLUniformLocation | null;
}

export interface TelemetrySnapshot {
  angleX: number;
  angleY: number;
  foilBand: number;
  fps: number;
}

const TAU = Math.PI * 2;
const FOCAL = 3100;
const STUDIO_HEIGHT = 1350;

function compileShader(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) throw new Error('Failed to create WebGL shader.');
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader) ?? 'Unknown shader error';
    gl.deleteShader(shader);
    throw new Error(`Shader compilation failed:\n${info}`);
  }
  return shader;
}

function createProgram(gl: WebGL2RenderingContext): WebGLProgram {
  const vs = compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER);
  const program = gl.createProgram();
  if (!program) throw new Error('Failed to create WebGL program.');
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(program) ?? 'Unknown link error';
    gl.deleteProgram(program);
    throw new Error(`Program link failed:\n${info}`);
  }
  return program;
}

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.decoding = 'async';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load image: ${url}`));
    img.src = url;
  });
}

function uploadTexture(
  gl: WebGL2RenderingContext,
  source: HTMLImageElement | HTMLCanvasElement,
  withMipmaps: boolean,
  premultiplyAlpha: boolean,
): WebGLTexture {
  const tex = gl.createTexture();
  if (!tex) throw new Error('Failed to create WebGL texture.');
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, premultiplyAlpha ? 1 : 0);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

  if (withMipmaps) {
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  } else {
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  }
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, 0);
  gl.bindTexture(gl.TEXTURE_2D, null);
  return tex;
}

/** Column-major 3x3 rotation matrix matching the reference card Euler angles (degrees). */
function buildAxes(pitchDeg: number, yawDeg: number, rollDeg: number): Float32Array {
  const toRad = Math.PI / 180;
  const a = pitchDeg * toRad;
  const b = yawDeg * toRad;
  const c = rollDeg * toRad;
  const cx = Math.cos(a), sx = Math.sin(a);
  const cy = Math.cos(b), sy = Math.sin(b);
  const cz = Math.cos(c), sz = Math.sin(c);
  return new Float32Array([
    cz * cy,
    sz * cy,
    -sy,
    cz * sy * sx - sz * cx,
    sz * sy * sx + cz * cx,
    cy * sx,
    cz * sy * cx + sz * sx,
    sz * sy * cx - cz * sx,
    cy * cx,
  ]);
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export class CardRenderer {
  private readonly canvas: HTMLCanvasElement;
  private readonly gl: WebGL2RenderingContext;
  private readonly program: WebGLProgram;
  private readonly uniforms: Uniforms;
  private readonly vao: WebGLVertexArrayObject | null;
  private readonly pyramidBuilder: GpuPyramidBuilder;

  private artTex: WebGLTexture | null = null;
  private dataTex: WebGLTexture | null = null;
  private distantTex: WebGLTexture | null = null;
  private middleTex: WebGLTexture | null = null;

  private params: CardParams;
  private activeAsset: CardAsset | null = null;
  private cardAspect = 2 / 3;

  private px = 0;
  private py = 0;
  private target: [number, number] | null = null;
  private turnRaw = 0;
  private themeProgress = 1;
  private age = 0;

  private rafId: number | null = null;
  private running = false;
  private lastTime = 0;
  private fpsSamples: number[] = [];
  private lastTelemetryTime = 0;
  private readonly onTelemetry?: (snapshot: TelemetrySnapshot) => void;
  private readonly recordMode: boolean;
  private readonly onVisibilityChange: () => void;

  constructor(
    canvas: HTMLCanvasElement,
    initialParams: CardParams,
    onTelemetry?: (snapshot: TelemetrySnapshot) => void,
    options?: { recordMode?: boolean },
  ) {
    this.canvas = canvas;
    this.params = { ...initialParams };
    this.themeProgress = initialParams.theme === 'light' ? 1 : 0;
    this.onTelemetry = onTelemetry;
    this.recordMode = options?.recordMode ?? false;

    const gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: true,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: this.recordMode,
    });
    if (!gl) throw new Error('WebGL 2 is not available in this browser.');
    this.gl = gl;

    this.program = createProgram(gl);
    this.vao = gl.createVertexArray();
    this.pyramidBuilder = new GpuPyramidBuilder(gl);
    gl.useProgram(this.program);

    this.onVisibilityChange = () => {
      if (!this.running) return;
      if (document.hidden) {
        if (this.rafId !== null) {
          cancelAnimationFrame(this.rafId);
          this.rafId = null;
        }
      } else if (this.rafId === null) {
        this.lastTime = performance.now();
        this.scheduleTick();
      }
    };
    document.addEventListener('visibilitychange', this.onVisibilityChange);

    this.uniforms = {
      uArt: gl.getUniformLocation(this.program, 'uArt'),
      uData: gl.getUniformLocation(this.program, 'uData'),
      uDistant: gl.getUniformLocation(this.program, 'uDistant'),
      uMiddle: gl.getUniformLocation(this.program, 'uMiddle'),
      uAngle: gl.getUniformLocation(this.program, 'uAngle'),
      uPhase: gl.getUniformLocation(this.program, 'uPhase'),
      uTime: gl.getUniformLocation(this.program, 'uTime'),
      uParallax: gl.getUniformLocation(this.program, 'uParallax'),
      uFoil: gl.getUniformLocation(this.program, 'uFoil'),
      uViewMode: gl.getUniformLocation(this.program, 'uViewMode'),
      uFrameMode: gl.getUniformLocation(this.program, 'uFrameMode'),
      uTheme: gl.getUniformLocation(this.program, 'uTheme'),
      uExportMode: gl.getUniformLocation(this.program, 'uExportMode'),
      uStudioSize: gl.getUniformLocation(this.program, 'uStudioSize'),
      uAxes: gl.getUniformLocation(this.program, 'uAxes'),
      uAxis: gl.getUniformLocation(this.program, 'uAxis'),
      uPaperWidth: gl.getUniformLocation(this.program, 'uPaperWidth'),
      uCardAspect: gl.getUniformLocation(this.program, 'uCardAspect'),
      uRise: gl.getUniformLocation(this.program, 'uRise'),
      uFlares: gl.getUniformLocation(this.program, 'uFlares'),
      uCloseupAnchor: gl.getUniformLocation(this.program, 'uCloseupAnchor'),
      uGlintA: gl.getUniformLocation(this.program, 'uGlintA'),
      uGlintB: gl.getUniformLocation(this.program, 'uGlintB'),
      uGlintC: gl.getUniformLocation(this.program, 'uGlintC'),
      uSparkColor: gl.getUniformLocation(this.program, 'uSparkColor'),
    };

    gl.uniform1i(this.uniforms.uArt, 0);
    gl.uniform1i(this.uniforms.uData, 1);
    gl.uniform1i(this.uniforms.uDistant, 2);
    gl.uniform1i(this.uniforms.uMiddle, 3);
  }

  public async loadCard(asset: CardAsset): Promise<void> {
    const [artImg, dataImg] = await Promise.all([
      loadImage(asset.artUrl),
      loadImage(asset.dataUrl),
    ]);

    if (this.artTex) this.gl.deleteTexture(this.artTex);
    if (this.dataTex) this.gl.deleteTexture(this.dataTex);
    if (this.distantTex) this.gl.deleteTexture(this.distantTex);
    if (this.middleTex) this.gl.deleteTexture(this.middleTex);

    this.artTex = uploadTexture(this.gl, artImg, true, false);
    this.dataTex = uploadTexture(this.gl, dataImg, false, false);
    const pyramids = this.pyramidBuilder.build(
      this.artTex,
      this.dataTex,
      artImg.naturalWidth,
      artImg.naturalHeight,
    );
    this.distantTex = pyramids.distant;
    this.middleTex = pyramids.middle;

    this.activeAsset = asset;
    this.cardAspect =
      artImg.naturalHeight > 0 ? artImg.naturalWidth / artImg.naturalHeight : asset.aspect;
    this.renderFrame(performance.now());
  }

  public setParams(next: Partial<CardParams>): void {
    this.params = { ...this.params, ...next };
  }

  /**
   * Computes the card's approximate CSS pixel bounding rect so pointer tilt maps directly
   * onto the physical card surface (just like holding the card in your hand).
   */
  public getCardScreenRect(): { left: number; top: number; width: number; height: number } {
    const rect = this.canvas.getBoundingClientRect();
    const aspect = rect.width / Math.max(1, rect.height);
    const layout = this.computeStudioLayout(aspect);
    const cssScale = rect.height / STUDIO_HEIGHT;
    const cardW = layout.paperWidth * cssScale;
    const cardH = (layout.paperWidth / Math.max(0.4, this.cardAspect)) * cssScale;
    return {
      left: rect.left + layout.centerX * cssScale - cardW * 0.5,
      top: rect.top + layout.centerY * cssScale - cardH * 0.5,
      width: cardW,
      height: cardH,
    };
  }

  public setPointerTilt(nx: number, ny: number, active: boolean): void {
    if (active) {
      this.target = [clamp(nx, -0.98, 0.98), clamp(ny, -0.94, 0.94)];
    } else {
      this.target = null;
    }
  }

  public resize(): void {
    const gl = this.gl;
    const rect = this.canvas.getBoundingClientRect();
    const cssW = Math.max(1, rect.width);
    const cssH = Math.max(1, rect.height);

    // Cap backing store by DPR, safe GPU pixel budget (~4.2M px), and WebGL viewport limits
    // so extreme browser zoom-out (e.g. 25–33%) can never overflow drawingBufferWidth.
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const maxViewport = gl.getParameter(gl.MAX_VIEWPORT_DIMS) as Int32Array | number[] | null;
    const maxDim = Math.min(
      4096,
      maxViewport ? Math.min(maxViewport[0], maxViewport[1]) : 4096,
    );
    const pixelBudgetScale = Math.sqrt(4_200_000 / (cssW * cssH));
    const dimLimitScale = maxDim / Math.max(cssW, cssH);
    const scale = Math.min(dpr, pixelBudgetScale, dimLimitScale);

    const width = Math.max(1, Math.round(cssW * scale));
    const height = Math.max(1, Math.round(cssH * scale));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    // Always bind viewport to the ACTUAL WebGL drawing buffer dimensions, never requested canvas size
    gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
  }

  /** Exact periodic pose used by the loop exporter (integer harmonics of 2π keep the loop seamless). */
  private recordPose(u: number): {
    x: number;
    y: number;
    pitch: number;
    yaw: number;
    roll: number;
    co: number;
    si: number;
    pitchRad: number;
    phase: number;
    flareNear: number;
    flareFar: number;
  } {
    const phase = u * TAU;
    const x = 0.68 * Math.sin(phase);
    const y = 0.34 * Math.sin(2 * phase);
    const pitch = -14.5 * y;
    const yaw = 22.0 * x;
    const roll = 2.6 * x + 0.7 * Math.sin(phase);
    const yawRad = (yaw * Math.PI) / 180;
    const pitchRad = (pitch * Math.PI) / 180;
    return {
      x,
      y,
      pitch,
      yaw,
      roll,
      co: Math.cos(yawRad),
      si: Math.sin(yawRad),
      pitchRad,
      phase,
      flareNear: 0.92 * Math.exp(-(((x - 0.37) / 0.075) ** 2)),
      flareFar: 0.86 * Math.exp(-(((x + 0.48) / 0.072) ** 2)),
    };
  }

  /**
   * Deterministic single-frame render for seamless 60fps 4:5 (1080x1350) social loop export.
   * Shows the ENTIRE physical 3D card (~87% of frame height, zero head/edge cropping)
   * floating over a lush color-matched ambient art-blur backdrop (zero black/white void).
   */
  public renderRecordFrame(u: number): void {
    const gl = this.gl;
    const bufW = Math.max(1, gl.drawingBufferWidth);
    const bufH = Math.max(1, gl.drawingBufferHeight);
    gl.viewport(0, 0, bufW, bufH);

    const viewportAspect = bufW / bufH;
    const studioH = STUDIO_HEIGHT;
    const studioW = STUDIO_HEIGHT * Math.max(0.4, viewportAspect);

    // Frame the ENTIRE 3D card prominently (~86% height, <=84% width) so all 4 rounded corners,
    // thin foil lip, 3D paper-fiber edge, and optical corner flares stay 100% visible at peak tilt.
    const maxCardH = studioH * 0.86;
    const maxCardW = studioW * 0.84;
    const w = Math.min(maxCardW, maxCardH * this.cardAspect);
    const centerX = studioW * 0.5;
    const centerY = studioH * 0.5;

    const pose = this.recordPose(u);
    const { x, y, pitch, yaw, roll, co, si, pitchRad, phase, flareNear, flareFar } = pose;

    const axisX = centerX + ((w * w) / (4 * FOCAL)) * co * si;
    const axisY = centerY - ((w * w) / (2 * FOCAL)) * Math.sin(pitchRad) * co;

    gl.useProgram(this.program);
    gl.bindVertexArray(this.vao);
    if (this.artTex) {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.artTex);
    }
    if (this.dataTex) {
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.dataTex);
    }
    if (this.distantTex) {
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.distantTex);
    }
    if (this.middleTex) {
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.middleTex);
    }

    gl.uniform2f(this.uniforms.uAngle, x, y);
    gl.uniform1f(this.uniforms.uPhase, phase);
    gl.uniform1f(this.uniforms.uTime, u * 6.0);
    gl.uniform1f(this.uniforms.uParallax, this.params.parallax);
    gl.uniform1f(this.uniforms.uFoil, this.params.foil);
    gl.uniform1i(this.uniforms.uViewMode, VIEW_MODE_INDEX[this.params.viewMode]);
    gl.uniform1i(this.uniforms.uFrameMode, FRAME_MODE_INDEX[this.params.frameMode]);
    gl.uniform1f(this.uniforms.uTheme, 0);
    gl.uniform1f(this.uniforms.uExportMode, 1);
    gl.uniform2f(this.uniforms.uStudioSize, studioW, studioH);
    gl.uniformMatrix3fv(this.uniforms.uAxes, false, buildAxes(pitch, yaw, roll));
    gl.uniform2f(this.uniforms.uAxis, axisX, axisY);
    gl.uniform1f(this.uniforms.uPaperWidth, w);
    gl.uniform1f(this.uniforms.uCardAspect, this.cardAspect);
    gl.uniform1f(this.uniforms.uRise, 0);
    gl.uniform2f(this.uniforms.uFlares, flareNear, flareFar);

    if (this.activeAsset) {
      const [cx, cy] = this.activeAsset.closeupAnchor;
      const [gA, gB, gC] = this.activeAsset.glintPoints;
      const [sr, sg, sb] = this.activeAsset.sparkColor;
      gl.uniform2f(this.uniforms.uCloseupAnchor, cx, cy);
      gl.uniform2f(this.uniforms.uGlintA, gA[0], gA[1]);
      gl.uniform2f(this.uniforms.uGlintB, gB[0], gB[1]);
      gl.uniform2f(this.uniforms.uGlintC, gC[0], gC[1]);
      gl.uniform3f(this.uniforms.uSparkColor, sr, sg, sb);
    }

    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.finish();
  }

  private scheduleTick(): void {
    const tick = (now: number) => {
      if (!this.running || document.hidden) {
        this.rafId = null;
        return;
      }
      this.renderFrame(now);
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  public start(): void {
    this.running = true;
    if (this.rafId !== null || document.hidden) return;
    this.lastTime = performance.now();
    this.scheduleTick();
  }

  public stop(): void {
    this.running = false;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  public dispose(): void {
    this.stop();
    document.removeEventListener('visibilitychange', this.onVisibilityChange);
    this.pyramidBuilder.dispose();
    if (this.artTex) this.gl.deleteTexture(this.artTex);
    if (this.dataTex) this.gl.deleteTexture(this.dataTex);
    if (this.distantTex) this.gl.deleteTexture(this.distantTex);
    if (this.middleTex) this.gl.deleteTexture(this.middleTex);
    if (this.vao) this.gl.deleteVertexArray(this.vao);
    this.gl.deleteProgram(this.program);
  }

  /**
   * Computes DPR-independent card placement in canonical studio units (height = 1350).
   * Guarantees identical centered framing on 1x monitors, 2x Retina Macs, 4K, and mobile.
   */
  private computeStudioLayout(viewportAspect: number): {
    studioW: number;
    studioH: number;
    paperWidth: number;
    centerX: number;
    centerY: number;
  } {
    const studioH = STUDIO_HEIGHT;
    const studioW = STUDIO_HEIGHT * Math.max(0.45, viewportAspect);
    const maxCardH = this.cardAspect >= 0.92 ? 780 : 860;
    const maxCardW = studioW * 0.68;
    const paperWidth = Math.min(maxCardW, maxCardH * this.cardAspect);
    const centerX = studioW * 0.5;
    const centerY = studioH * 0.455;
    return { studioW, studioH, paperWidth, centerX, centerY };
  }

  private renderFrame(now: number): void {
    const dt = clamp((now - this.lastTime) / 1000, 0.001, 0.06);
    this.lastTime = now;
    if (this.params.autoTilt || this.target !== null) {
      this.age += dt;
    } else {
      this.age += dt * 0.35;
    }

    // Idle gentle figure-8 breathing when pointer isn't hovering
    const goal: [number, number] = this.target
      ? this.target
      : this.params.autoTilt
        ? [0.46 * Math.sin(0.77 * this.age + 0.33), 0.24 * Math.cos(0.91 * this.age - 0.33)]
        : [0, 0];

    // Snappy exponential follow (14 on active hover, 6.7 smooth settle on release)
    const follow = 1 - Math.exp(-dt * (this.target ? 14.0 : 6.7));
    this.px += follow * (goal[0] - this.px);
    this.py += follow * (goal[1] - this.py);

    // Smooth quintic flip with vertical lift toward the macro camera
    const flipDir = this.params.flipped ? 1 : -1;
    this.turnRaw = clamp(this.turnRaw + (flipDir * dt) / 0.76, 0, 1);
    const turn = this.turnRaw ** 3 * (10 + this.turnRaw * (-15 + 6 * this.turnRaw));
    const lift = Math.sin(Math.PI * turn);

    const themeGoal = this.params.theme === 'light' ? 1 : 0;
    this.themeProgress += (themeGoal - this.themeProgress) * Math.min(1, dt * 8);

    const frontWeight = 1 - turn * 0.18;
    const x = this.px * frontWeight;
    const y = this.py * frontWeight;

    const pitch = -15.0 * y;
    const yaw = 23.0 * x - 180.0 * turn;
    const roll = 3.2 * x + (this.params.autoTilt ? 1.03 * Math.sin(this.age * 0.85 - 1.47) : 0);

    const gl = this.gl;
    const bufW = Math.max(1, gl.drawingBufferWidth);
    const bufH = Math.max(1, gl.drawingBufferHeight);
    gl.viewport(0, 0, bufW, bufH);

    const viewportAspect = bufW / bufH;
    const {
      studioW,
      studioH,
      paperWidth: baseW,
      centerX,
      centerY,
    } = this.computeStudioLayout(viewportAspect);
    const scaleRatio = baseW / 640;
    const w = baseW - 58 * scaleRatio * lift;
    const yawRad = (yaw * Math.PI) / 180;
    const pitchRad = (pitch * Math.PI) / 180;
    const co = Math.cos(yawRad);
    const si = Math.sin(yawRad);

    // Subtle levitation bob + optical pivot compensation in canonical studio units
    const bob = this.params.autoTilt ? 7.0 * scaleRatio * Math.sin(this.age * 1.4) : 0;
    const axisX = centerX + ((w * w) / (4 * FOCAL)) * co * si;
    const axisY =
      centerY - 22 * scaleRatio * lift - bob - ((w * w) / (2 * FOCAL)) * Math.sin(pitchRad) * co;

    // Corner optical star flares that flash as tilt sweeps past +0.37 and -0.48
    const flareNear = 0.88 * Math.exp(-(((x - 0.37) / 0.075) ** 2));
    const flareFar = 0.81 * Math.exp(-(((x + 0.48) / 0.072) ** 2));

    gl.useProgram(this.program);
    gl.bindVertexArray(this.vao);

    if (this.artTex) {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.artTex);
    }
    if (this.dataTex) {
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.dataTex);
    }
    if (this.distantTex) {
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.distantTex);
    }
    if (this.middleTex) {
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.middleTex);
    }

    const phase = (this.age * TAU) / 15;
    gl.uniform2f(this.uniforms.uAngle, x, y);
    gl.uniform1f(this.uniforms.uPhase, phase);
    gl.uniform1f(this.uniforms.uTime, this.age);
    gl.uniform1f(this.uniforms.uParallax, this.params.parallax);
    gl.uniform1f(this.uniforms.uFoil, this.params.foil);
    gl.uniform1i(this.uniforms.uViewMode, VIEW_MODE_INDEX[this.params.viewMode]);
    gl.uniform1i(this.uniforms.uFrameMode, FRAME_MODE_INDEX[this.params.frameMode]);
    gl.uniform1f(this.uniforms.uTheme, this.themeProgress);
    gl.uniform1f(this.uniforms.uExportMode, 0);
    gl.uniform2f(this.uniforms.uStudioSize, studioW, studioH);
    gl.uniformMatrix3fv(this.uniforms.uAxes, false, buildAxes(pitch, yaw, roll));
    gl.uniform2f(this.uniforms.uAxis, axisX, axisY);
    gl.uniform1f(this.uniforms.uPaperWidth, w);
    gl.uniform1f(this.uniforms.uCardAspect, this.cardAspect);
    gl.uniform1f(this.uniforms.uRise, lift);
    gl.uniform2f(this.uniforms.uFlares, flareNear, flareFar);

    if (this.activeAsset) {
      const [cx, cy] = this.activeAsset.closeupAnchor;
      const [gA, gB, gC] = this.activeAsset.glintPoints;
      const [sr, sg, sb] = this.activeAsset.sparkColor;
      gl.uniform2f(this.uniforms.uCloseupAnchor, cx, cy);
      gl.uniform2f(this.uniforms.uGlintA, gA[0], gA[1]);
      gl.uniform2f(this.uniforms.uGlintB, gB[0], gB[1]);
      gl.uniform2f(this.uniforms.uGlintC, gC[0], gC[1]);
      gl.uniform3f(this.uniforms.uSparkColor, sr, sg, sb);
    }

    gl.drawArrays(gl.TRIANGLES, 0, 3);

    if (this.onTelemetry) {
      this.fpsSamples.push(1 / dt);
      if (this.fpsSamples.length > 20) this.fpsSamples.shift();
      if (now - this.lastTelemetryTime > 90) {
        this.lastTelemetryTime = now;
        const avgFps =
          this.fpsSamples.reduce((acc, v) => acc + v, 0) / this.fpsSamples.length;
        const foilBand =
          0.79 * 0.5 + 0.52 * 0.5 - 0.695 + 0.93 * x - 0.42 * y + 0.12 * Math.sin(phase);
        this.onTelemetry({
          angleX: x,
          angleY: y,
          foilBand,
          fps: Math.round(avgFps),
        });
      }
    }
  }
}
